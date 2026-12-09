#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The grouped-query attention of one draft layer over draft kv layouts, without mass.
 */
class draft_gqa_attention {
  public:
    /*!
     * @param scale The factor of the dot product of a query and a key.
     */
    draft_gqa_attention(const ops::rope_parameters& rope, double scale, std::int64_t max_context_window);

    /*!
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param layouts Draft layouts, which contain the keys and the values of the pass.
     * @return [input tokens, local query heads, head_dim], the attention output of this GPU, before the output
     * projection.
     */
    at::Tensor operator()(const at::Tensor& q, const kv_layout_group& layouts, const batch& b) const;

  private:
    ops::rope_parameters rope;
    double scale;
    std::int64_t max_context_window;
};

}  // namespace pulsarlm::models
