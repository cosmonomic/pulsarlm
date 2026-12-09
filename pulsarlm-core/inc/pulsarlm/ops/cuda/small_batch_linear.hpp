#pragma once

#include "pulsarlm/ops/activation.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::ops::cuda {

// x [tokens, in] times weight^T [out, in] in x's dtype, as at::linear; batches of 1 to 4 fp16 or bf16 tokens run as one
// matrix-vector kernel, others through cuBLAS.
at::Tensor small_batch_linear(const at::Tensor& x, const at::Tensor& weight);

// activation(x gate^T) * (x up^T) for gate_up [2 * out, in], the gate rows first, as
// ops::cuda::gated_mul<a>(at::linear(x, gate_up)); batches of 1 to 4 fp16 or bf16 tokens run as one kernel, others
// through cuBLAS and ops::cuda::gated_mul.
template <activation a> at::Tensor small_batch_gated_linear(const at::Tensor& x, const at::Tensor& gate_up);
template <> at::Tensor small_batch_gated_linear<activation::silu>(const at::Tensor& x, const at::Tensor& gate_up);
template <> at::Tensor small_batch_gated_linear<activation::gelu_tanh>(const at::Tensor& x, const at::Tensor& gate_up);

}  // namespace pulsarlm::ops::cuda
