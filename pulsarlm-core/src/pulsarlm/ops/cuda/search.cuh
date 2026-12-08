#pragma once

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @return The largest i below count with values[i] <= key, or 0 when no i is.
 * @pre count >= 1, and values is sorted.
 */
template <typename value_type, typename key_type>
__device__ __forceinline__ int find_last_at_most(const value_type* values, int count, key_type key) {
    int low = 0;
    int high = count;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (values[middle] <= key) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

}  // namespace pulsarlm::ops::cuda::kernel
