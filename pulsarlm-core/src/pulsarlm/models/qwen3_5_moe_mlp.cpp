#include "pulsarlm/models/qwen3_5_moe_mlp.hpp"

#include "pulsarlm/ops/cuda/gating.hpp"

#include <ATen/ATen.h>

#include <utility>

namespace pulsarlm::models {

qwen3_5_moe_mlp::qwen3_5_moe_mlp(
    const at::Tensor& router,
    routed_expert_mlp<ops::activation::silu>&& experts,
    gated_mlp<ops::activation::silu>&& shared_expert,
    const at::Tensor& shared_expert_gate
)
: router(router),
  experts(std::move(experts)),
  shared_expert(std::move(shared_expert)),
  shared_expert_gate(shared_expert_gate),
  counters(at::zeros({this->experts.counters()}, router.options().dtype(at::kInt))) {}

at::Tensor qwen3_5_moe_mlp::operator()(const at::Tensor& x, const communicator& comm) const {
    const at::Tensor routed = this->experts(x, at::linear(x, this->router), this->counters, comm);
    return ops::cuda::sigmoid_gated_add(routed, at::linear(x, this->shared_expert_gate), this->shared_expert(x, comm));
}

}  // namespace pulsarlm::models
