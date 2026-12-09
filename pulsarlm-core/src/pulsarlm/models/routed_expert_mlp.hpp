#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/ops/cuda/routed_experts.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The top_k routed experts of each token, either split by intermediate rows or held whole by expert across
 * the GPUs of a communicator.
 */
class routed_expert_mlp {
  public:
    /*!
     * @param gate_up_proj [held experts, 2 × local intermediate rows, hidden dim], the gate rows, then the up rows.
     * @param down_proj [held experts, hidden dim, local intermediate rows].
     * @throws std::invalid_argument When the held experts are neither n_experts nor n_experts / size of comm.
     */
    routed_expert_mlp(
        const at::Tensor& gate_up_proj,
        const at::Tensor& down_proj,
        std::int64_t n_experts,
        std::int64_t top_k,
        ops::expert_activation activation,
        const communicator& comm
    );

    /*!
     * @param h [tokens, hidden dim].
     * @param router_logits [tokens, n_experts].
     * @param counters int32 [at least counters()] zeros. The call leaves the counters zero.
     * @return [tokens, hidden dim], the output of the experts summed over the GPUs of comm.
     */
    at::Tensor operator()(
        const at::Tensor& h,
        const at::Tensor& router_logits,
        at::Tensor& counters,
        const communicator& comm
    ) const;

    /*!
     * @return ops::cuda::routed_experts_max_counters of the held experts.
     */
    std::int64_t counters() const;

  private:
    at::Tensor gate_up_proj;  // [held experts, 2 × local intermediate rows, hidden dim]
    at::Tensor down_proj;  // [held experts, hidden dim, local intermediate rows]
    std::int64_t top_k;
    std::int64_t first_expert;
    ops::expert_activation activation;
};

}  // namespace pulsarlm::models
