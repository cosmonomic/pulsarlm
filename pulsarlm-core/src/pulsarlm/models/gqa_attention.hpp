#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The grouped-query attention of one layer over a kv layout group.
 */
class gqa_attention {
  public:
    /*!
     * @brief Registers this layer as a reader of layouts.
     *
     * @param descriptors The descriptors of layouts.
     * @param scale The factor of the dot product of a query and a key.
     * @param k_norm_weight [head_dim], the weight that multiplies each key when it is read. Values-only layouts need
     * it.
     */
    gqa_attention(
        kv_layout_group& layouts,
        std::vector<block_descriptor>& descriptors,
        const ops::rope_parameters& rope,
        double scale,
        const std::optional<at::Tensor>& k_norm_weight,
        std::int64_t max_decode_tokens,
        std::int64_t max_context_window
    );

    /*!
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param layouts The layouts of the constructor, which contain the keys and the values of the step.
     * @param counters int32 [at least ops::cuda::attention::gqa_counters(blocks)] zeros, where blocks is the largest
     * number of blocks that the local KV heads of one layer list together in a batch. The call leaves the counters
     * zero.
     * @param sequence_mass model_output::sequence_mass, whose columns of this reader the call fills.
     * @param sequence_mass_norm model_output::sequence_mass_norm, which every reader of layouts fills with the same
     * values.
     * @return [input tokens, local query heads, head_dim], the attention output of this GPU, before the output
     * projection.
     */
    at::Tensor operator()(
        const at::Tensor& q,
        const kv_layout_group& layouts,
        const batch& b,
        at::Tensor& counters,
        at::Tensor& sequence_mass,
        at::Tensor& sequence_mass_norm
    ) const;

  private:
    ops::rope_parameters rope;
    double scale;
    std::optional<at::Tensor> k_norm_weight;  // [head_dim]
    std::int64_t max_decode_tokens;
    std::int64_t max_context_window;
    std::int64_t reader;
};

}  // namespace pulsarlm::models
