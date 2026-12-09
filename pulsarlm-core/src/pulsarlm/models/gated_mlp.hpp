#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/ops/activation.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::models {

/*!
 * @brief The MLP down_proj(activation(gate_proj(x)) × up_proj(x)), whose intermediate rows the GPUs of a communicator
 * split.
 */
template <ops::activation a> class gated_mlp {
  public:
    /*!
     * @param gate_up_proj [2 × local intermediate rows, hidden dim], the gate rows, then the up rows, dense or fp8.
     * @param down_proj [hidden dim, local intermediate rows], dense or fp8.
     */
    gated_mlp(linear&& gate_up_proj, linear&& down_proj);

    /*!
     * @param x [tokens, hidden dim].
     * @return [tokens, hidden dim], the output of the MLP summed over the GPUs of comm.
     */
    at::Tensor operator()(const at::Tensor& x, const communicator& comm) const;

  private:
    linear gate_up_proj;  // [2 × local intermediate rows, hidden dim], the gate rows, then the up rows
    row_parallel_linear down_proj;  // [hidden dim, local intermediate rows]
};

extern template class gated_mlp<ops::activation::silu>;
extern template class gated_mlp<ops::activation::gelu_tanh>;

}  // namespace pulsarlm::models
