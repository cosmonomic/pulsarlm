#include "pulsarlm/models/gated_delta_net.hpp"

#include "pulsarlm/ops/cuda/causal_conv.hpp"
#include "pulsarlm/ops/cuda/gated_deltanet.hpp"

#include <array>
#include <cstddef>
#include <utility>

namespace pulsarlm::models {

template <ops::activation gate_activation>
gated_delta_net<gate_activation>::gated_delta_net(
    weights&& layer_weights,
    std::int64_t local_key_heads,
    std::int64_t key_head_dim,
    std::int64_t local_value_heads,
    std::int64_t value_head_dim,
    double eps,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::uint32_t layout_id,
    std::vector<block_descriptor>& descriptors
)
: layer_weights(std::move(layer_weights)),
  local_key_heads(local_key_heads),
  eps(eps),
  page_size(page_size),
  max_decode_tokens(max_decode_tokens),
  row(static_cast<std::int64_t>(descriptors.size())) {
    const std::int64_t channels = this->layer_weights.conv.size(0);
    const std::int64_t window = this->layer_weights.conv.size(2) - 1;
    const std::size_t state_bytes = static_cast<std::size_t>(local_value_heads * key_head_dim * value_head_dim) *
        sizeof(float);
    const std::size_t window_bytes = static_cast<std::size_t>(channels * window) * c10::elementSize(dtype);
    const std::array<std::size_t, 3> offsets = block_offsets({state_bytes, window_bytes});
    this->state_offset = static_cast<std::int64_t>(offsets[0]);
    this->window_offset = static_cast<std::int64_t>(offsets[1]);
    descriptors.emplace_back(recurrent_state_block_descriptor{.bytes = offsets[2], .layout_id = layout_id});
}

template <ops::activation gate_activation>
at::Tensor
gated_delta_net<gate_activation>::operator()(const at::Tensor& h, const batch& b, at::Tensor& counters) const {
    const weights& w = this->layer_weights;
    const ops::cuda::recurrent_state_block_list blocks{
        .request_offsets = b.request_offsets,
        .request_history_positions = b.request_history_positions,
        .sequence_block_ptrs = b.sequence_block_ptrs,
        .sequence_offsets = b.sequence_offsets.narrow(0, this->row, 1),
        .page_size = this->page_size,
        .max_decode_tokens = this->max_decode_tokens,
    };
    const at::Tensor convolved = ops::cuda::causal_conv(w.in_proj_qkv.apply(h), w.conv, blocks, this->window_offset, 1);
    return ops::cuda::gated_delta_rule<gate_activation>(
        convolved,
        w.in_proj_a.apply(h),
        w.in_proj_b.apply(h),
        w.dt_bias,
        w.neg_a,
        blocks,
        this->state_offset,
        this->local_key_heads,
        w.in_proj_z.apply(h),
        w.norm,
        this->eps,
        counters
    );
}

template class gated_delta_net<ops::activation::silu>;
template class gated_delta_net<ops::activation::sigmoid>;

}  // namespace pulsarlm::models
