#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/driver_api.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace pulsarlm::core::testing {

inline const at::Device device(at::kCUDA, 0);
inline const at::Device host_device(at::kCPU);

inline std::size_t slab_bytes() {
    at::empty({1}, at::device(device));
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = device.index();
    std::size_t granularity = 0;
    REQUIRE(
        c10::cuda::DriverAPI::get()
            ->cuMemGetAllocationGranularity_(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) ==
        CUDA_SUCCESS
    );
    return granularity;
}

inline std::size_t host_slab_bytes() {
    at::empty({1}, at::device(device));
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_HOST;
    properties.location.id = 0;
    std::size_t granularity = 0;
    REQUIRE(
        c10::cuda::DriverAPI::get()
            ->cuMemGetAllocationGranularity_(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) ==
        CUDA_SUCCESS
    );
    return granularity;
}

inline std::size_t free_device_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    REQUIRE(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    return free_bytes;
}

inline void fill(std::uintptr_t ptr, std::size_t bytes, std::int64_t value) {
    at::Tensor tensor = at::from_blob(
        reinterpret_cast<void*>(ptr),
        {static_cast<std::int64_t>(bytes)},
        at::device(device).dtype(at::kByte)
    );
    tensor.fill_(value);
    REQUIRE(at::all(tensor.cpu() == value).item<bool>());
}

template <typename function_type> class replaced_driver_function {
  public:
    replaced_driver_function(function_type& replaced_slot, function_type replacement)
    : slot(replaced_slot),
      original(replaced_slot) {
        this->slot = replacement;
    }
    replaced_driver_function(const replaced_driver_function&) = delete;
    replaced_driver_function& operator=(const replaced_driver_function&) = delete;
    ~replaced_driver_function() {
        this->slot = this->original;
    }

  private:
    function_type& slot;
    function_type original;
};

using map_function = decltype(&cuMemMap);
using set_access_function = decltype(&cuMemSetAccess);
using unmap_function = decltype(&cuMemUnmap);

inline map_function original_map = nullptr;
inline std::size_t maps_before_failure = 0;

inline CUresult map_failing_after_count(
    CUdeviceptr ptr,
    std::size_t bytes,
    std::size_t offset,
    CUmemGenericAllocationHandle handle,
    unsigned long long flags
) {
    if (maps_before_failure == 0) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    maps_before_failure--;
    return original_map(ptr, bytes, offset, handle, flags);
}

inline CUresult failing_set_access(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) {
    return CUDA_ERROR_INVALID_VALUE;
}

/*!
 * @brief Makes every cuMemMap call after the first successful_maps calls return CUDA_ERROR_OUT_OF_MEMORY, until the
 * returned object goes out of scope.
 */
inline replaced_driver_function<map_function> fail_map_after(std::size_t successful_maps) {
    original_map = c10::cuda::DriverAPI::get()->cuMemMap_;
    maps_before_failure = successful_maps;
    return replaced_driver_function<map_function>(c10::cuda::DriverAPI::get()->cuMemMap_, map_failing_after_count);
}

/*!
 * @brief Makes every cuMemSetAccess call return CUDA_ERROR_INVALID_VALUE, until the returned object goes out of scope.
 */
inline replaced_driver_function<set_access_function> fail_set_access() {
    return replaced_driver_function<set_access_function>(
        c10::cuda::DriverAPI::get()->cuMemSetAccess_,
        failing_set_access
    );
}

inline CUresult failing_unmap(CUdeviceptr, std::size_t) {
    return CUDA_ERROR_INVALID_VALUE;
}

/*!
 * @brief Makes every cuMemUnmap call return CUDA_ERROR_INVALID_VALUE, until the returned object goes out of scope.
 */
inline replaced_driver_function<unmap_function> fail_unmap() {
    return replaced_driver_function<unmap_function>(c10::cuda::DriverAPI::get()->cuMemUnmap_, failing_unmap);
}

}  // namespace pulsarlm::core::testing
