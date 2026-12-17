#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/index_key_layout.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The query-sparse attention of one layer over a kv layout group and the index key layout of the layer.
 */
class qsa_attention {
  public:
    /*!
     * @brief Registers this layer as a reader of layouts.
     *
     * @param descriptors The descriptors of layouts.
     * @param scale The factor of the dot product of a query and a key.
     * @param index_rope_turns The result of ops::make_rope_turns for the RoPE of the index queries and the key
     * groups and for index_head_dim.
     * @param index_scale The factor of the scores of the key groups.
     * @param top_key_groups The largest number of complete key groups that one input token selects.
     */
    qsa_attention(
        kv_layout_group& layouts,
        std::vector<block_descriptor>& descriptors,
        const at::Tensor& rope_turns,
        double scale,
        const at::Tensor& index_rope_turns,
        double index_scale,
        std::int64_t top_key_groups,
        std::int64_t max_decode_tokens,
        std::int64_t max_context_window
    );

    /*!
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param index_queries [input tokens, index heads, index_head_dim], normalized and unrotated.
     * @param layouts The layouts of the constructor, which contain the keys and the values of the step.
     * @param index_layout The index key layout of the layer, which contains the key groups of the step.
     * @param counters int32 [at least ops::cuda::attention::qsa_counters(blocks)] zeros, where blocks is the largest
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
        const at::Tensor& index_queries,
        const kv_layout_group& layouts,
        const index_key_layout& index_layout,
        const batch& b,
        at::Tensor& counters,
        at::Tensor& sequence_mass,
        at::Tensor& sequence_mass_norm
    ) const;

  private:
    at::Tensor rope_turns;  // int64 [head_dim / 2]
    double scale;
    at::Tensor index_rope_turns;  // int64 [index_head_dim / 2]
    double index_scale;
    std::int64_t top_key_groups;
    std::int64_t max_decode_tokens;
    std::int64_t max_context_window;
    std::int64_t reader;
};

}  // namespace pulsarlm::models
