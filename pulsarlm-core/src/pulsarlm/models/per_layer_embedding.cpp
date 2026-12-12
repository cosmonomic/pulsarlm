#include "pulsarlm/models/per_layer_embedding.hpp"

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/cuda/causal_conv.hpp"
#include "pulsarlm/ops/cuda/hyper_connection.hpp"

#include <ATen/ATen.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace pulsarlm::models {

per_layer_embedding::per_layer_embedding(
    weights&& layer_weights,
    std::int64_t hc_count,
    double eps,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::uint32_t layout_id,
    std::vector<block_descriptor>& descriptors
)
: layer_weights(std::move(layer_weights)),
  hc_count(hc_count),
  ngram_size(this->layer_weights.hash.multipliers.size(0)),
  eps(eps),
  page_size(page_size),
  max_decode_tokens(max_decode_tokens),
  row(static_cast<std::int64_t>(descriptors.size())) {
    const std::int64_t channels = this->layer_weights.conv.size(0);
    const std::int64_t window = (this->layer_weights.conv.size(2) - 1) * this->ngram_size;
    assert(window <= ops::cuda::max_causal_conv_window);
    const std::array<std::size_t, 3> offsets = block_offsets(
        {static_cast<std::size_t>(this->ngram_size - 1) * sizeof(std::int64_t),
         static_cast<std::size_t>(channels * window) * c10::elementSize(dtype)}
    );
    this->token_window_offset = static_cast<std::int64_t>(offsets[0]);
    this->conv_window_offset = static_cast<std::int64_t>(offsets[1]);
    descriptors.emplace_back(recurrent_state_block_descriptor{.bytes = offsets[2], .layout_id = layout_id});
}

at::Tensor per_layer_embedding::operator()(const at::Tensor& streams, const batch& b, const communicator& comm) const {
    const weights& w = this->layer_weights;
    const std::int64_t tokens = streams.size(0);
    const std::int64_t hidden = streams.size(1) / this->hc_count;
    const ops::cuda::recurrent_state_block_list blocks{
        .request_offsets = b.request_offsets,
        .request_history_positions = b.request_history_positions,
        .sequence_block_ptrs = b.sequence_block_ptrs,
        .sequence_offsets = b.sequence_offsets.narrow(0, this->row, 1),
        .page_size = this->page_size,
        .max_decode_tokens = this->max_decode_tokens,
    };
    const at::Tensor ids = ops::cuda::ngram_ids(b.request_token_ids, w.hash, blocks, this->token_window_offset);
    const at::Tensor embeddings = w.table(ids.flatten(), comm).view({tokens, -1});
    const at::Tensor
        keys = ops::cuda::stream_rmsnorm(at::linear(embeddings, w.key_proj), w.norm_key, this->hc_count, this->eps)
                   .view({tokens, this->hc_count, hidden});
    const at::Tensor queries = ops::cuda::stream_rmsnorm(streams.contiguous(), w.norm_query, this->hc_count, this->eps)
                                   .view({tokens, this->hc_count, hidden});
    at::Tensor gate = (keys * queries).sum(-1, true) / std::sqrt(static_cast<double>(hidden));
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign();
    const at::Tensor gated = (at::sigmoid(gate) * at::linear(embeddings, w.value_proj).unsqueeze(1)).flatten(1);
    const at::Tensor normed = ops::cuda::stream_rmsnorm(gated, w.norm_conv, this->hc_count, this->eps);
    return gated + ops::cuda::causal_conv(normed, w.conv, blocks, this->conv_window_offset, this->ngram_size);
}

}  // namespace pulsarlm::models
