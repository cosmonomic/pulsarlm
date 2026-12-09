#pragma once

#include <cuda_runtime.h>
#include <curand_philox4x32_x.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @return The four Philox4x32-10 words that seed and count draw for the columns 4 × quad to 4 × quad + 3 of
 * noise_stream, with seed as the key and (quad, noise_stream, count) as the counter.
 */
__device__ __forceinline__ uint4
philox_draw(std::uint64_t seed, std::uint64_t count, std::uint32_t quad, std::uint32_t noise_stream) {
    const uint2 key = make_uint2(static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
    const uint4 counter = make_uint4(
        quad,
        noise_stream,
        static_cast<std::uint32_t>(count),
        static_cast<std::uint32_t>(count >> 32)
    );
    return curand_Philox4x32_10(counter, key);
}

/*!
 * @return A uniform draw in (0, 1) from the high 23 bits of bits, whose largest value lies below 1 by half a step, so
 * that -log(-log(uniform)) is finite.
 */
__device__ __forceinline__ float open_uniform(std::uint32_t bits) {
    return (static_cast<float>(bits >> 9) + 0.5f) * 0x1.0p-23f;
}

}  // namespace pulsarlm::ops::cuda::kernel
