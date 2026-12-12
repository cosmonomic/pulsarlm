#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/ops/activation.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief A Gated DeltaNet layer over one recurrent state layout, whose block holds the delta rule state and the input
 * window of the convolution, with the key heads and the value heads of this GPU, and gate_activation as the activation
 * of the output gate.
 */
template <ops::activation gate_activation> class gated_delta_net {
  public:
    struct weights {
        linear in_proj_qkv;  // [local conv channels, hidden dim], the local query, key and value rows
        linear in_proj_z;  // [local value heads × value head dim, hidden dim]
        linear in_proj_a;  // [local value heads, hidden dim]
        linear in_proj_b;  // [local value heads, hidden dim]
        at::Tensor conv;  // [local conv channels, 1, kernel]
        at::Tensor dt_bias;  // fp32 [local value heads]
        at::Tensor neg_a;  // fp32 [local value heads], -exp(A_log)
        at::Tensor norm;  // [value head dim]
    };

    /*!
     * @brief Appends one recurrent state layout with layout_id to descriptors. The row of the layout in the batch
     * tensors that have one row per layout is its position in descriptors.
     */
    gated_delta_net(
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
    );

    /*!
     * @param h [input tokens, hidden dim], the normed input of the layer.
     * @param counters int32 [at least ops::cuda::gated_delta_rule_counters(max_running_requests, local value heads)]
     * zeros. The call leaves the counters zero.
     * @return [input tokens, local value heads × value head dim], the gated output before out_proj.
     */
    at::Tensor operator()(const at::Tensor& h, const batch& b, at::Tensor& counters) const;

  private:
    weights layer_weights;
    std::int64_t local_key_heads;
    double eps;
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
    std::int64_t row;
    std::int64_t state_offset;
    std::int64_t window_offset;
};

extern template class gated_delta_net<ops::activation::silu>;
extern template class gated_delta_net<ops::activation::sigmoid>;

}  // namespace pulsarlm::models
