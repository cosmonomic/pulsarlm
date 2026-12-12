#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/Device.h>

#include <cstddef>
#include <type_traits>

namespace pulsarlm::core {

/*!
 * @brief An array of trivially copyable values in the memory of a GPU. The array frees the memory when the array is
 * destroyed.
 */
template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
class device_array {
  public:
    /*!
     * @brief An array without memory and with size 0.
     */
    device_array() = default;

    /*!
     * @brief Allocates memory for size values on device. The values have undefined contents.
     *
     * @pre device is a GPU.
     * @throws c10::Error When the allocator of the device cannot allocate the memory.
     */
    device_array(c10::Device device, std::size_t size);

    /*!
     * @brief The value at index in the memory of the GPU. Code on the host takes the address of the value and does
     * not read or write the value.
     *
     * @pre index is less than size().
     */
    value_type& operator[](std::size_t index) const noexcept;
    /*!
     * @return The address of the first value, or null for an array without memory.
     */
    value_type* data() const noexcept;
    std::size_t size() const noexcept;

  private:
    c10::DataPtr memory;
    std::size_t value_count = 0;
};

}  // namespace pulsarlm::core
