#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @param draws int64 [2, rows], the seed of each row, then its draw count.
 * @return fp32 [rows], one uniform draw in (0, 1) per row, a function of the row's seed and draw count and of
 * noise_stream.
 */
at::Tensor draw_uniforms(const at::Tensor& draws, std::int64_t noise_stream);

}  // namespace pulsarlm::ops::cuda
