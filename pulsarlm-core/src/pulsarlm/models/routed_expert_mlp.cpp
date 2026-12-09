#include "pulsarlm/models/routed_expert_mlp.hpp"

#include "pulsarlm/ops/cuda/routed_experts.hpp"

#include <ATen/ATen.h>

#include <cassert>
#include <format>
#include <stdexcept>

namespace pulsarlm::models {

template <ops::activation a>
routed_expert_mlp<a>::routed_expert_mlp(
    const at::Tensor& gate_up_proj,
    const at::Tensor& down_proj,
    std::int64_t n_experts,
    std::int64_t top_k,
    const communicator& comm
)
: gate_up_proj(gate_up_proj),
  down_proj(down_proj),
  top_k(top_k) {
    assert(gate_up_proj.dim() == 3 && down_proj.dim() == 3 && gate_up_proj.size(0) == down_proj.size(0));
    const std::int64_t held = gate_up_proj.size(0);
    const auto size = static_cast<std::int64_t>(comm.size());
    if (held == n_experts) {
        this->first_expert = 0;
    } else if (held * size == n_experts) {
        this->first_expert = static_cast<std::int64_t>(comm.rank()) * held;
    } else {
        throw std::invalid_argument(
            std::format(
                "{} held experts are neither all {} experts nor their share over {} GPUs",
                held,
                n_experts,
                size
            )
        );
    }
}

template <ops::activation a>
at::Tensor routed_expert_mlp<a>::operator()(
    const at::Tensor& h,
    const at::Tensor& router_logits,
    at::Tensor& counters,
    const communicator& comm
) const {
    at::Tensor output = ops::cuda::routed_experts<
        a>(h, router_logits, this->top_k, this->first_expert, this->gate_up_proj, this->down_proj, counters);
    comm.all_reduce(output);
    return output;
}

template <ops::activation a> std::int64_t routed_expert_mlp<a>::counters() const {
    return ops::cuda::routed_experts_max_counters(
        this->gate_up_proj.size(0),
        this->down_proj.size(2),
        this->down_proj.size(1)
    );
}

template class routed_expert_mlp<ops::activation::silu>;
template class routed_expert_mlp<ops::activation::gelu_tanh>;

}  // namespace pulsarlm::models
