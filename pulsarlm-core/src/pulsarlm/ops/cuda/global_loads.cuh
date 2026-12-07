#pragma once

#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @brief The value at address, loaded through the read-only data cache.
 * @pre No kernel writes the memory at address while the current kernel runs.
 */
template <typename value_type> __device__ __forceinline__ value_type ldg(const value_type* address) {
    if constexpr (std::is_same_v<value_type, c10::Half> || std::is_same_v<value_type, c10::BFloat16>) {
        return value_type(__ldg(reinterpret_cast<const unsigned short*>(address)), value_type::from_bits());
    } else {
        return __ldg(address);
    }
}

}  // namespace pulsarlm::ops::cuda::kernel
