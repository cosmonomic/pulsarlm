#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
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
    /*!
     * @brief A forward iterator over the indices of the list, from the front of the list to the back.
     *
     * An iterator stays valid until a call changes the list.
     */
    class iterator {
      public:
        using value_type = std::uint32_t;
        using difference_type = std::ptrdiff_t;

        iterator();

        std::uint32_t operator*() const;
        iterator& operator++();
        iterator operator++(int);

        friend bool operator==(const iterator& a, const iterator& b) noexcept = default;

      private:
        friend class free_list;

        iterator(const free_list* iterated_list, std::uint32_t current_index);

        const free_list* list;
        std::uint32_t index;
    };

    explicit free_list(std::uint32_t capacity);

    iterator begin() const;
    iterator end() const;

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
