#include "pulsarlm/core/free_list.hpp"

#include <cassert>

namespace pulsarlm::core {

free_list::free_list(std::uint32_t capacity)
    : previous(capacity, none), next(capacity, none), first(none), last(none), count(0) {}

bool free_list::empty() const {
    return count == 0;
}

std::size_t free_list::size() const {
    return count;
}

std::uint32_t free_list::capacity() const {
    return static_cast<std::uint32_t>(next.size());
}

std::uint32_t free_list::front() const {
    assert(!empty());
    return first;
}

bool free_list::contains(std::uint32_t index) const {
    assert(index < next.size());
    return index == first || previous[index] != none;
}

void free_list::push_back(std::uint32_t index) {
    assert(index < next.size());
    assert(!contains(index));
    previous[index] = last;
    next[index] = none;
    if (last == none) {
        first = index;
    } else {
        next[last] = index;
    }
    last = index;
    count++;
}

void free_list::push_front(std::uint32_t index) {
    assert(index < next.size());
    assert(!contains(index));
    previous[index] = none;
    next[index] = first;
    if (first == none) {
        last = index;
    } else {
        previous[first] = index;
    }
    first = index;
    count++;
}

void free_list::erase(std::uint32_t index) {
    assert(index < next.size());
    assert(contains(index));
    if (previous[index] == none) {
        first = next[index];
    } else {
        next[previous[index]] = next[index];
    }
    if (next[index] == none) {
        last = previous[index];
    } else {
        previous[next[index]] = previous[index];
    }
    previous[index] = none;
    next[index] = none;
    count--;
}

void free_list::grow(std::uint32_t capacity) {
    assert(capacity >= next.size());
    previous.resize(capacity, none);
    next.resize(capacity, none);
}

}  // namespace pulsarlm::core
