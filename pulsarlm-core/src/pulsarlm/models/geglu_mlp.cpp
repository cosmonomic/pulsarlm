#include "pulsarlm/models/geglu_mlp.hpp"

#include "pulsarlm/ops/cuda/gating.hpp"

#include <ATen/ATen.h>

#include <cassert>

namespace pulsarlm::models {

geglu_mlp::geglu_mlp(const at::Tensor& gate_proj, const at::Tensor& up_proj, const at::Tensor& down_proj)
: gate_up_proj(at::cat({gate_proj, up_proj})),
  down_proj(down_proj) {
    assert(gate_proj.dim() == 2 && gate_proj.sizes() == up_proj.sizes());
    assert(down_proj.dim() == 2 && down_proj.size(0) == gate_proj.size(1) && down_proj.size(1) == gate_proj.size(0));
}

at::Tensor geglu_mlp::operator()(const at::Tensor& x, const communicator& comm) const {
    at::Tensor output = at::linear(ops::cuda::gelu_tanh_mul(at::linear(x, this->gate_up_proj)), this->down_proj);
    comm.all_reduce(output);
    return output;
}

}  // namespace pulsarlm::models
