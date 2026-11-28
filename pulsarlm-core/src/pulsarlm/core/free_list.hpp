#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace pulsarlm::core {

/*!
 * @brief A list of distinct indices in [0, capacity).
 *
 * The list is doubly linked, so erase removes an index from any place in the list in constant time.
 */
class free_list {
  public:
    explicit free_list(std::uint32_t capacity);

    bool empty() const;
    std::size_t size() const;
    std::uint32_t capacity() const;
    /*!
     * @return The index at the front of the list.
     * @pre The list is not empty.
     */
    std::uint32_t front() const;
    /*!
     * @pre index is below the capacity.
     */
    bool contains(std::uint32_t index) const;

    void push_back(std::uint32_t index);
    void push_front(std::uint32_t index);
    /*!
     * @brief Removes index from the list, wherever index is in the list.
     * @pre The list contains index.
     */
    void erase(std::uint32_t index);
    /*!
     * @brief Extends the range of indices to [0, capacity). The list does not contain the new indices.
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
