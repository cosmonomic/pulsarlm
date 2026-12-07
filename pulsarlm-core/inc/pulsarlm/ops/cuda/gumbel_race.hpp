#pragma once

#include <ATen/core/Tensor.h>

namespace pulsarlm::ops::cuda {

// int64 [rows]: per row of scores [rows, vocab], argmax(x / T + g) with each g drawn from Gumbel(0, 1), which is
// index i with probability softmax(x / T)_i; a row with T <= 0 takes argmax(x). temperatures is fp32 [rows]; draws is
// int64 [2, rows], each row's seed and draw count, of which the noise is a function.
at::Tensor gumbel_race(const at::Tensor& scores, const at::Tensor& temperatures, const at::Tensor& draws);

}  // namespace pulsarlm::ops::cuda
