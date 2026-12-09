#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/routed_expert_mlp.hpp"
#include "pulsarlm/ops/activation.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::models {

/*!
 * @brief The MoE MLP of Qwen3.5-MoE: the top num_experts_per_tok routed experts of each token, plus a shared SwiGLU
 * expert weighted by sigmoid(shared_expert_gate(x)).
 */
class qwen3_5_moe_mlp {
  public:
    /*!
     * @param router [experts, hidden dim], replicated on every GPU.
     * @param shared_expert_gate [1, hidden dim], replicated on every GPU.
     */
    qwen3_5_moe_mlp(
        const at::Tensor& router,
        routed_expert_mlp<ops::activation::silu>&& experts,
        gated_mlp<ops::activation::silu>&& shared_expert,
        const at::Tensor& shared_expert_gate
    );

    /*!
     * @param x [tokens, hidden dim].
     * @return [tokens, hidden dim], the output of the MLP summed over the GPUs of comm.
     */
    at::Tensor operator()(const at::Tensor& x, const communicator& comm) const;

  private:
    at::Tensor router;  // [experts, hidden dim]
    routed_expert_mlp<ops::activation::silu> experts;
    gated_mlp<ops::activation::silu> shared_expert;
    at::Tensor shared_expert_gate;  // [1, hidden dim]
    // int32, which the routed experts change during a call and leave zero.
    mutable at::Tensor counters;
};

}  // namespace pulsarlm::models
