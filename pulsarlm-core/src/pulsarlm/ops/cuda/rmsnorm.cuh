#pragma once

#include "pulsarlm/ops/cuda/reductions.cuh"

#include <cstdint>

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @brief Sets y[i] to x[i] / sqrt(mean(x^2) + eps) * weight[i] for each i below dim, computed in fp32 and rounded once
 * to scalar_type. The threads of the current CTA normalize the row.
 * @pre dim is at most INT_MAX, blockDim.x is a power of two, sums spans blockDim.x floats of shared memory, and every
 * thread of the CTA calls normalize_row.
 */
template <typename scalar_type, typename weight_type>
__device__ __forceinline__ void normalize_row(
    const scalar_type* __restrict__ x,
    const weight_type* __restrict__ weight,
    scalar_type* __restrict__ y,
    std::int64_t dim,
    float eps,
    float* sums
) {
    float squares = 0.0f;
    for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = static_cast<float>(x[i]);
        squares += v * v;
    }
    // The conversion of an int to float is faster than the conversion of an int64.
    const float inv_rms = rsqrtf(cta_sum(squares, sums) / static_cast<float>(static_cast<int>(dim)) + eps);
    for (std::int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = static_cast<scalar_type>(static_cast<float>(x[i]) * inv_rms * static_cast<float>(weight[i]));
    }
}

}  // namespace pulsarlm::ops::cuda::kernel
