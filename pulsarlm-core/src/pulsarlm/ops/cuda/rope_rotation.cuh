#pragma once

#include "pulsarlm/ops/cuda/device_math.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::kernel {

// cos/sin of the RoPE angle position * turns_per_position, rounded to fp32.
//
// The product wraps mod 2^64, which drops the whole turns exactly and leaves the
// angle's fraction of a turn to 2^-64. Its top 32 bits split into the nearest quarter
// turn and a remainder within an eighth of a turn of it, and only that remainder goes
// through the hardware __sincosf, whose absolute error on it is under 2^-21.
__device__ __forceinline__ void
rope_sincos_turns(int position, uint64_t turns_per_position, float& cos_out, float& sin_out) {
    constexpr float radians_per_unit = 1.46291807926715968e-9f;  // 2 pi / 2^32
    const uint64_t turns = static_cast<uint64_t>(static_cast<int64_t>(position)) * turns_per_position;
    const uint32_t top = static_cast<uint32_t>(turns >> 32);
    const uint32_t quadrant = (top + (1u << 29)) >> 30;
    const int32_t remainder = static_cast<int32_t>(top - (quadrant << 30));

    float sine, cosine;
    __sincosf(static_cast<float>(remainder) * radians_per_unit, &sine, &cosine);
    // Quadrants 1 and 3 swap cosine and sine; cos is negative in quadrants 1 and 2, sin in 2 and 3.
    const bool swapped = quadrant & 1;
    const uint32_t cos_sign = ((quadrant + 1) & 2) << 30;
    const uint32_t sin_sign = (quadrant & 2) << 30;
    cos_out = __uint_as_float(__float_as_uint(swapped ? sine : cosine) ^ cos_sign);
    sin_out = __uint_as_float(__float_as_uint(swapped ? cosine : sine) ^ sin_sign);
}

template <typename scalar_type> struct rotated_pair {
    scalar_type lo;
    scalar_type hi;
};

// The rotate_half rotation of one frequency pair (x[i], x[i + head_dim/2]), rounded to
// the pool dtype. The rounding modes are explicit so that every kernel holding the
// same key computes the same bits.
template <typename scalar_type>
__device__ __forceinline__ rotated_pair<scalar_type> rope_rotate(float lo, float hi, float cos_a, float sin_a) {
    return rotated_pair<scalar_type>{
        static_cast<scalar_type>(__fsub_rn(__fmul_rn(lo, cos_a), __fmul_rn(hi, sin_a))),
        static_cast<scalar_type>(__fadd_rn(__fmul_rn(hi, cos_a), __fmul_rn(lo, sin_a))),
    };
}

/*!
 * @brief Sets out_lo and out_hi to the pair (lo, hi) rotated to position, as rope_rotate rotates it, except that cos,
 * sin, each product and the sum round to scalar_type, as in the eager path of Hugging Face. qsa rotates the index keys
 * and the index queries with this function.
 */
template <typename scalar_type>
__device__ __forceinline__ void
index_rotate(float lo, float hi, int64_t position, uint64_t turns, float& out_lo, float& out_hi) {
    float cos_a, sin_a;
    rope_sincos_turns(static_cast<int>(position), turns, cos_a, sin_a);
    const float c = rounded<scalar_type>(cos_a);
    const float s = rounded<scalar_type>(sin_a);
    out_lo = rounded<scalar_type>(rounded<scalar_type>(lo * c) + rounded<scalar_type>(-hi * s));
    out_hi = rounded<scalar_type>(rounded<scalar_type>(hi * c) + rounded<scalar_type>(lo * s));
}

}  // namespace pulsarlm::ops::cuda::kernel
