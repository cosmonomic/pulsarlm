#include "pulsarlm/models/gated_mlp.hpp"

#include "pulsarlm/ops/cuda/gating.hpp"

#include <ATen/ATen.h>

#include <utility>

namespace pulsarlm::models {

template <ops::activation a>
gated_mlp<a>::gated_mlp(linear&& gate_up_proj, linear&& down_proj)
: gate_up_proj(std::move(gate_up_proj)),
  down_proj(std::move(down_proj)) {}

template <ops::activation a> at::Tensor gated_mlp<a>::operator()(const at::Tensor& x, const communicator& comm) const {
    return this->down_proj(ops::cuda::gated_mul<a>(this->gate_up_proj.apply(x)), comm);
}

template class gated_mlp<ops::activation::silu>;
template class gated_mlp<ops::activation::gelu_tanh>;

}  // namespace pulsarlm::models
