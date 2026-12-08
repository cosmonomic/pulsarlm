#pragma once

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @return The sum of value over the aligned group of lanes lanes that contains the current lane.
 * @pre lanes is a power of two of at most 32, and every lane of the warp is active.
 */
template <int lanes> __device__ __forceinline__ float lane_sum(float value) {
#pragma unroll
    for (int offset = lanes / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

/*!
 * @return The largest value over the aligned group of lanes lanes that contains the current lane.
 * @pre lanes is a power of two of at most 32, and every lane of the warp is active.
 */
template <int lanes> __device__ __forceinline__ float lane_max(float value) {
#pragma unroll
    for (int offset = lanes / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

/*!
 * @return The sum of value over the 32 lanes of the warp.
 * @pre Every lane of the warp is active.
 */
__device__ __forceinline__ float warp_sum(float value) {
    return lane_sum<32>(value);
}

/*!
 * @return The sum of value over the threads of the current CTA, in every thread.
 * @pre blockDim.x is a power of two, sums spans blockDim.x floats of shared memory, and every thread of the CTA calls
 * cta_sum.
 */
__device__ __forceinline__ float cta_sum(float value, float* sums) {
    sums[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        }
        __syncthreads();
    }
    return sums[0];
}

/*!
 * @return The sum of value over the lanes of the warp up to and including the current lane.
 * @pre Every lane of the warp is active.
 */
__device__ __forceinline__ int warp_inclusive_scan(int value) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, value, offset);
        if (static_cast<int>(threadIdx.x % 32) >= offset) {
            value += other;
        }
    }
    return value;
}

/*!
 * @return The sum of value over the threads [0, threadIdx.x) of the CTA, where sums holds threads / 32 entries.
 * @pre blockDim.x is threads, and every thread of the CTA calls cta_exclusive_sum.
 */
template <int threads> __device__ int cta_exclusive_sum(int value, int* sums) {
    static_assert(threads % 32 == 0 && threads / 32 <= 32, "one warp scans the warp sums");
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int inclusive = warp_inclusive_scan(value);
    if (lane == 31) {
        sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        const int warp_total = warp_inclusive_scan(lane < threads / 32 ? sums[lane] : 0);
        if (lane < threads / 32) {
            sums[lane] = warp_total;
        }
    }
    __syncthreads();
    const int result = inclusive - value + (warp > 0 ? sums[warp - 1] : 0);
    __syncthreads();
    return result;
}

}  // namespace pulsarlm::ops::cuda::kernel
