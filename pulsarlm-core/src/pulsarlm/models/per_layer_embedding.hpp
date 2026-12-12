#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"
#include "pulsarlm/ops/cuda/ngram_ids.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The per-layer embedding of one Gated DeltaNet layer: the embedding of the n-grams that end at each input
 * token, gated per stream against the streams of the residual, plus a dilated causal convolution of the gated
 * embedding. One recurrent state layout holds the token window of the n-gram hash and the input window of the
 * convolution.
 *
 * With more than one GPU, each GPU holds the n-gram table rows of its rank and every other weight whole.
 */
class per_layer_embedding {
  public:
    struct weights {
        vocab_parallel_embedding table;  // the n-gram table rows of this GPU, [rows, table dim]
        ops::cuda::ngram_hash hash;
        at::Tensor key_proj;  // [hc_count × hidden, ids × table dim]
        at::Tensor value_proj;  // [hidden, ids × table dim]
        at::Tensor norm_key;  // fp32 [hc_count × hidden], 1 + weight, one RMSNorm per stream
        at::Tensor norm_query;  // fp32 [hc_count × hidden], 1 + weight, one RMSNorm per stream
        at::Tensor norm_conv;  // fp32 [hc_count × hidden], 1 + weight, one RMSNorm per stream
        at::Tensor conv;  // [hc_count × hidden, 1, kernel], with its taps ngram_size tokens apart
    };

    /*!
     * @brief Appends one recurrent state layout with layout_id to descriptors. The row of the layout in the batch
     * tensors that have one row per layout is its position in descriptors.
     *
     * @pre (kernel - 1) × ngram_size is at most ops::cuda::max_causal_conv_window, where ngram_size is the size of
     * layer_weights.hash.multipliers.
     */
    per_layer_embedding(
        weights&& layer_weights,
        std::int64_t hc_count,
        double eps,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::int64_t max_decode_tokens,
        std::uint32_t layout_id,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @param streams [input tokens, hc_count × hidden], the streams of the residual before the layer.
     * @param comm The communicator whose ranks split the n-gram table.
     * @return [input tokens, hc_count × hidden], the term that the layer adds to the streams.
     */
    at::Tensor operator()(const at::Tensor& streams, const batch& b, const communicator& comm) const;

  private:
    weights layer_weights;
    std::int64_t hc_count;
    std::int64_t ngram_size;
    double eps;
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
    std::int64_t row;
    std::int64_t token_window_offset;
    std::int64_t conv_window_offset;
};

}  // namespace pulsarlm::models
