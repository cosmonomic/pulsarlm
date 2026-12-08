#pragma once

#include <cstdint>

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @brief Adds to sums[t] the dot product of the 8 consecutive values at row with the 8 consecutive values at
 * x + t * x_stride, for each t below tokens.
 * @pre row and each x + t * x_stride are 16-byte aligned.
 */
template <typename scalar_type, int tokens>
__device__ __forceinline__ void add_dots(
    const scalar_type* __restrict__ row,
    const scalar_type* __restrict__ x,
    std::int64_t x_stride,
    float (&sums)[tokens]
) {
    const uint4 loaded = *reinterpret_cast<const uint4*>(row);
    const auto* weights = reinterpret_cast<const scalar_type*>(&loaded);
#pragma unroll
    for (int t = 0; t < tokens; t++) {
        const uint4 x_vector = *reinterpret_cast<const uint4*>(x + t * x_stride);
        const auto* values = reinterpret_cast<const scalar_type*>(&x_vector);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            sums[t] += static_cast<float>(weights[i]) * static_cast<float>(values[i]);
        }
    }
}

}  // namespace pulsarlm::ops::cuda::kernel
