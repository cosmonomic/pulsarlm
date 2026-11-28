#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace pulsarlm::core {

/*!
 * @brief An LRU list over the indices [0, capacity), doubly linked so that an index leaves from anywhere in O(1).
 */
class free_list {
  public:
    explicit free_list(std::uint32_t capacity);

    bool empty() const;
    std::size_t size() const;
    std::uint32_t capacity() const;
    /*!
     * @return The index at the front; the list must not be empty.
     */
    std::uint32_t front() const;
    /*!
     * @pre index is below the capacity.
     */
    bool contains(std::uint32_t index) const;

    void push_back(std::uint32_t index);
    void push_front(std::uint32_t index);
    /*!
     * @brief Removes index from wherever it sits in the list.
     */
    void erase(std::uint32_t index);
    /*!
     * @brief Extends the indices to [0, capacity); the new indices are not in the list.
     */
    void grow(std::uint32_t capacity);

  private:
    static constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();

    std::vector<std::uint32_t> previous;
    std::vector<std::uint32_t> next;
    std::uint32_t first;
    std::uint32_t last;
    std::size_t count;
};

}  // namespace pulsarlm::core
