#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/index_key_layout.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The query-sparse attention of one draft layer over draft kv layouts and the draft index key layout of the
 * layer, without mass.
 */
class draft_qsa_attention {
  public:
    /*!
     * @param scale The factor of the dot product of a query and a key.
     * @param index_rope_turns The result of ops::make_rope_turns for the RoPE of the index queries and the key
     * groups and for index_head_dim.
     * @param index_scale The factor of the scores of the key groups.
     * @param top_key_groups The largest number of complete key groups that one input token selects.
     */
    draft_qsa_attention(
        const at::Tensor& rope_turns,
        double scale,
        const at::Tensor& index_rope_turns,
        double index_scale,
        std::int64_t top_key_groups,
        std::int64_t max_context_window
    );

    /*!
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param index_queries [input tokens, index heads, index_head_dim], normalized and unrotated.
     * @param layouts Draft layouts, which contain the keys and the values of the pass.
     * @param index_layout The draft index key layout of the layer, which contains the key groups of the pass.
     * @return [input tokens, local query heads, head_dim], the attention output of this GPU, before the output
     * projection.
     */
    at::Tensor operator()(
        const at::Tensor& q,
        const at::Tensor& index_queries,
        const kv_layout_group& layouts,
        const index_key_layout& index_layout,
        const batch& b
    ) const;

  private:
    at::Tensor rope_turns;  // int64 [head_dim / 2]
    double scale;
    at::Tensor index_rope_turns;  // int64 [index_head_dim / 2]
    double index_scale;
    std::int64_t top_key_groups;
    std::int64_t max_context_window;
};

}  // namespace pulsarlm::models
