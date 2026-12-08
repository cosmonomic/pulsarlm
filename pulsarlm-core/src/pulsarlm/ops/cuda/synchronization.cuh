#pragma once

#include <cstdint>

namespace pulsarlm::ops::cuda {

// Counters by which the CTAs sharing a piece of work find the last of them to finish it, so that it can finish the work
// alone within the same kernel. An op taking counters takes int32 zeros on its tensors' device, at least as many as its
// count function gives, and leaves them zero; the ordered calls of one stream may share them.

// Whether this CTA is the last of arrivals CTAs to reach counter, every thread of the CTA calling it once. The global
// writes the CTAs made before arriving are visible to the last, which returns counter to zero.
__device__ __forceinline__ bool last_to_arrive(int32_t* counter, int arrivals) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        last = atomicAdd(counter, 1) == arrivals - 1;
        if (last) {
            *counter = 0;
        }
    }
    __syncthreads();
    if (last) {
        __threadfence();
    }
    return last;
}

// The int load orders at the scope of the device, the uint64 load at the scope of the system.
__device__ __forceinline__ int load_acquire(const int* address) {
    int value;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ __forceinline__ std::uint64_t load_acquire(const std::uint64_t* address) {
    std::uint64_t value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
    return value;
}

/*!
 * @brief Adds value to the integer at address after the earlier writes of the thread are visible to the device.
 */
__device__ __forceinline__ void add_release(int* address, int value) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

// Stores value at address after the earlier writes of the thread are visible to the system.
__device__ __forceinline__ void store_release(std::uint64_t* address, std::uint64_t value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(address), "l"(value) : "memory");
}

/*!
 * @return The index of this CTA in the order in which the CTAs start, taken from counters[0].
 */
__device__ __forceinline__ int claim_cta(std::int32_t* counters) {
    __shared__ int place;
    if (threadIdx.x == 0) {
        place = atomicAdd(counters, 1);
    }
    __syncthreads();
    return place;
}

/*!
 * @brief Counts this CTA as finished in counters[1]. The last CTA to finish sets counters[0] and counters[1] to 0.
 *
 * The counters pass no data between CTAs, so this function omits the fences of last_to_arrive, which cost the
 * attention kernels about 1 us per decode launch.
 */
__device__ __forceinline__ void release_cta(std::int32_t* counters) {
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counters + 1, 1) == static_cast<int>(gridDim.x) - 1) {
        counters[0] = 0;
        counters[1] = 0;
    }
}

}  // namespace pulsarlm::ops::cuda
