#pragma once

namespace pulsarlm::ops::cuda::kernel {

// value rounded to scalar_type, as ATen rounds an operation's fp32 result to its dtype.
template <typename scalar_type> __device__ __forceinline__ float rounded(float value) {
    return static_cast<float>(static_cast<scalar_type>(value));
}

__device__ __forceinline__ float sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float silu(float value) {
    return value / (1.0f + expf(-value));
}

/*!
 * @return at::gelu(value, "tanh") in fp32.
 */
__device__ __forceinline__ float gelu_tanh(float value) {
    constexpr float beta = M_SQRT2 * M_2_SQRTPI * 0.5f;
    constexpr float kappa = 0.044715f;
    const float cube = value * value * value;
    return 0.5f * value * (1.0f + tanhf(beta * (value + kappa * cube)));
}

/*!
 * @return sigmoid(value) rounded to scalar_type.
 */
template <typename scalar_type> __device__ __forceinline__ float rounded_sigmoid(float value) {
    return rounded<scalar_type>(sigmoid(value));
}

}  // namespace pulsarlm::ops::cuda::kernel
