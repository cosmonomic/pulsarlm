#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/sliding_window_layout.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The sliding window attention of one layer over a sliding window layout, followed by the output projection.
 */
class swa_attention {
  public:
    /*!
     * @param o_proj [hidden dim, local query heads × head_dim].
     * @param scale The factor of the dot product of a query and a key.
     */
    swa_attention(
        const at::Tensor& o_proj,
        const ops::rope_parameters& rope,
        double scale,
        std::int64_t max_context_window
    );

    /*!
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param layout The layout that the layer reads, which contains the keys and the values of the step.
     * @return [input tokens, hidden dim], the output of the layer summed over the GPUs of comm.
     */
    at::Tensor operator()(
        const at::Tensor& q,
        const sliding_window_layout& layout,
        const batch& b,
        const communicator& comm
    ) const;

  private:
    at::Tensor o_proj;  // [hidden dim, local query heads × head_dim]
    ops::rope_parameters rope;
    double scale;
    std::int64_t max_context_window;
};

}  // namespace pulsarlm::models
