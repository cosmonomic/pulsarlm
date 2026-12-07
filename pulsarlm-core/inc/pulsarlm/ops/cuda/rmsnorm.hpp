#pragma once

#include <ATen/core/Tensor.h>

namespace pulsarlm::ops::cuda {

// RMSNorm over x's last axis, in fp32. weight is in x's dtype or fp32.
at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps);

}  // namespace pulsarlm::ops::cuda
