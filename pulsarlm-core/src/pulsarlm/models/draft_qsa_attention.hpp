#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/index_key_layout.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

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
     * @param index_rope The RoPE of the index queries and the key groups.
     * @param index_scale The factor of the scores of the key groups.
     * @param top_key_groups The largest number of complete key groups that one input token selects.
     */
    draft_qsa_attention(
        const ops::rope_parameters& rope,
        double scale,
        const ops::rope_parameters& index_rope,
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
    ops::rope_parameters rope;
    double scale;
    ops::rope_parameters index_rope;
    double index_scale;
    std::int64_t top_key_groups;
    std::int64_t max_context_window;
};

}  // namespace pulsarlm::models
