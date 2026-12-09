#pragma once

#include "pulsarlm/communicator.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::models {

/*!
 * @brief The MLP down_proj(gelu_tanh(gate_proj(x)) × up_proj(x)), whose intermediate rows the GPUs of a communicator
 * split.
 */
class geglu_mlp {
  public:
    /*!
     * @param gate_proj [local intermediate rows, hidden dim].
     * @param up_proj [local intermediate rows, hidden dim].
     * @param down_proj [hidden dim, local intermediate rows].
     */
    geglu_mlp(const at::Tensor& gate_proj, const at::Tensor& up_proj, const at::Tensor& down_proj);

    /*!
     * @param x [tokens, hidden dim].
     * @return [tokens, hidden dim], the output of the MLP summed over the GPUs of comm.
     */
    at::Tensor operator()(const at::Tensor& x, const communicator& comm) const;

  private:
    at::Tensor gate_up_proj;  // [2 × local intermediate rows, hidden dim], the gate rows, then the up rows
    at::Tensor down_proj;  // [hidden dim, local intermediate rows]
};

}  // namespace pulsarlm::models
