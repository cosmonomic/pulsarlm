#pragma once

#include "pulsarlm/ops/cuda/device.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

// On compute capability 9.0 and later, a dependent launch may begin while the kernels ahead of it in its stream are
// still running, so that its launch overlaps their tail.

namespace pulsarlm::ops::cuda {

// Blocks until the kernels ahead in the stream have completed and their writes are visible.
__device__ __forceinline__ void wait_for_prior_kernels() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Lets the next kernel in the stream begin launching before this one completes.
__device__ __forceinline__ void allow_next_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

/*!
 * @brief The CTAs of a launch along x, y and z.
 */
struct cta_grid {
    /*!
     * @pre x is between 1 and 2^31 - 1.
     */
    cta_grid(std::int64_t x)
    : xyz(static_cast<unsigned>(x)) {
        assert(x >= 1 && x <= std::numeric_limits<std::int32_t>::max());
    }

    /*!
     * @pre xyz.x is between 1 and 2^31 - 1, and xyz.y and xyz.z are between 1 and 65535.
     */
    cta_grid(dim3 xyz)
    : xyz(xyz) {
        assert(xyz.x >= 1 && xyz.x <= static_cast<unsigned>(std::numeric_limits<std::int32_t>::max()));
        assert(xyz.y >= 1 && xyz.y <= 65535 && xyz.z >= 1 && xyz.z <= 65535);
    }

    dim3 xyz;
};

/*!
 * @brief The threads and the bytes of dynamic shared memory of one CTA.
 */
struct cta_shape {
    unsigned threads;
    std::size_t smem;
};

struct dependent_tag {};

/*!
 * @brief The constant that selects the launch overload whose kernel may start before the kernels ahead of it in the
 * stream complete.
 */
inline constexpr dependent_tag dependent;

/*!
 * @brief Prepares function for CTAs of shape on the current device. The dynamic shared memory limit of function on the
 * device becomes the largest shape.smem passed so far, and the limit never goes down.
 *
 * @pre shape.threads is at most the maximum number of threads of a CTA of function, and shape.smem passes
 * fits_shared_memory.
 * @return The number of CTAs of function with shape that the current device holds at once.
 */
template <auto function> std::int64_t resident_ctas(const cta_shape& shape) {
    assert(fits_shared_memory(shape.smem));
    using key_type = std::tuple<c10::DeviceIndex, unsigned, std::size_t>;
    static std::mutex guard;
    static std::map<c10::DeviceIndex, std::size_t> smem_limits;
    static std::map<key_type, std::int64_t> resident_counts;
    const std::lock_guard lock(guard);
    const c10::DeviceIndex device = at::cuda::current_device();
    const auto [entry, inserted] = resident_counts.try_emplace(key_type{device, shape.threads, shape.smem});
    if (inserted) {
        cudaFuncAttributes attributes{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, function));
        assert(shape.threads <= static_cast<unsigned>(attributes.maxThreadsPerBlock));
        std::size_t& smem_limit = smem_limits[device];
        if (shape.smem > smem_limit) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                function,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shape.smem)
            ));
            smem_limit = shape.smem;
        }
        int per_sm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm,
            function,
            static_cast<int>(shape.threads),
            shape.smem
        ));
        entry->second = static_cast<std::int64_t>(per_sm) * sm_count();
    }
    return entry->second;
}

/*!
 * @return The configuration of a launch of grid CTAs of threads threads and smem bytes of dynamic shared memory on the
 * current stream.
 */
inline cudaLaunchConfig_t current_stream_config(dim3 grid, unsigned threads, std::size_t smem) {
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = threads;
    config.dynamicSmemBytes = smem;
    config.stream = at::cuda::getCurrentCUDAStream();
    return config;
}

/*!
 * @brief Queues function with args on grid CTAs of threads threads without dynamic shared memory on the current
 * stream.
 *
 * @pre threads is at most the maximum number of threads of a CTA of function.
 */
template <auto function, typename... args_type>
void launch(const cta_grid& grid, unsigned threads, const args_type&... args) {
    cudaLaunchConfig_t config = current_stream_config(grid.xyz, threads, 0);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, function, args...));
}

/*!
 * @brief launch, except that function may start before the kernels ahead of it in the stream complete, where the
 * current device supports it.
 *
 * @pre threads is at most the maximum number of threads of a CTA of function.
 * @pre function calls wait_for_prior_kernels before it reads memory that the kernels ahead of it in the stream write.
 */
template <auto function, typename... args_type>
void launch(dependent_tag, const cta_grid& grid, unsigned threads, const args_type&... args) {
    cudaLaunchConfig_t config = current_stream_config(grid.xyz, threads, 0);
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    if (supports_dependent_launch(at::cuda::current_device())) {
        config.attrs = &attribute;
        config.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, function, args...));
}

/*!
 * @brief Prepares function for shape on the current device, and queues function with args on grid CTAs of shape on
 * the current stream.
 *
 * @pre shape.threads is at most the maximum number of threads of a CTA of function, and shape.smem passes
 * fits_shared_memory.
 */
template <auto function, typename... args_type>
void launch(const cta_grid& grid, const cta_shape& shape, const args_type&... args) {
    resident_ctas<function>(shape);
    cudaLaunchConfig_t config = current_stream_config(grid.xyz, shape.threads, shape.smem);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, function, args...));
}

/*!
 * @brief launch, except that function may start before the kernels ahead of it in the stream complete, where the
 * current device supports it.
 *
 * @pre shape.threads is at most the maximum number of threads of a CTA of function, and shape.smem passes
 * fits_shared_memory.
 * @pre function calls wait_for_prior_kernels before it reads memory that the kernels ahead of it in the stream write.
 */
template <auto function, typename... args_type>
void launch(dependent_tag, const cta_grid& grid, const cta_shape& shape, const args_type&... args) {
    resident_ctas<function>(shape);
    cudaLaunchConfig_t config = current_stream_config(grid.xyz, shape.threads, shape.smem);
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    if (supports_dependent_launch(at::cuda::current_device())) {
        config.attrs = &attribute;
        config.numAttrs = 1;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, function, args...));
}

}  // namespace pulsarlm::ops::cuda
