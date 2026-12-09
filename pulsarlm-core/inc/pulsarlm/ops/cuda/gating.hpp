#pragma once

#include "pulsarlm/ops/activation.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::ops::cuda {

// x + sigmoid(gate_logits) * y for x and y contiguous [rows, columns] and gate_logits [rows, 1], whose rows may lie
// apart, each operation rounded to the dtype as the ATen ops round it.
at::Tensor sigmoid_gated_add(const at::Tensor& x, const at::Tensor& gate_logits, const at::Tensor& y);

// y * sigmoid(gate_logits) for y contiguous [rows, columns] or [rows, middle, columns] and gate_logits of its sizes
// with a contiguous last axis, each operation rounded to the dtype as the ATen ops round it.
at::Tensor sigmoid_gated(const at::Tensor& y, const at::Tensor& gate_logits);

// activation(x[:, :n]) * x[:, n:] for contiguous x [tokens, 2 * n], the activation rounded to the dtype before the
// product.
template <activation a> at::Tensor gated_mul(const at::Tensor& x);
template <> at::Tensor gated_mul<activation::silu>(const at::Tensor& x);
template <> at::Tensor gated_mul<activation::gelu_tanh>(const at::Tensor& x);

}  // namespace pulsarlm::ops::cuda
