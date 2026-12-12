#pragma once

#include <ATen/Context.h>
#include <c10/core/Allocator.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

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
     * @brief Takes the memory of other. Afterwards other is an array without memory and with size 0.
     */
    device_array(device_array&& other) noexcept;
    /*!
     * @brief Frees the memory of this array and takes the memory of other. Afterwards other is an array without
     * memory and with size 0.
     */
    device_array& operator=(device_array&& other) noexcept;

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

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
device_array<value_type>::device_array(c10::Device device, std::size_t size)
: value_count(size) {
    assert(device.is_cuda());
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    const c10::cuda::CUDAGuard guard(device);
    this->memory = c10::cuda::CUDACachingAllocator::get()->allocate(size * sizeof(value_type));
}

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
device_array<value_type>::device_array(device_array&& other) noexcept
: memory(std::move(other.memory)),
  value_count(std::exchange(other.value_count, 0)) {
    other.memory.clear();
}

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
device_array<value_type>& device_array<value_type>::operator=(device_array&& other) noexcept {
    this->memory = std::move(other.memory);
    other.memory.clear();
    this->value_count = std::exchange(other.value_count, 0);
    return *this;
}

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
value_type& device_array<value_type>::operator[](std::size_t index) const noexcept {
    assert(index < this->value_count);
    return this->data()[index];
}

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
value_type* device_array<value_type>::data() const noexcept {
    return static_cast<value_type*>(this->memory.get());
}

template <typename value_type>
    requires std::is_trivially_copyable_v<value_type>
std::size_t device_array<value_type>::size() const noexcept {
    return this->value_count;
}

}  // namespace pulsarlm::core
