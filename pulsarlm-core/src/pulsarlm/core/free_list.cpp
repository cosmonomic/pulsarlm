#include "pulsarlm/core/free_list.hpp"

#include <cassert>

namespace pulsarlm::core {

free_list::free_list(std::uint32_t capacity)
    : previous(capacity, none), next(capacity, none), first(none), last(none), count(0) {}

bool free_list::empty() const {
    return this->count == 0;
}

std::size_t free_list::size() const {
    return this->count;
}

std::uint32_t free_list::capacity() const {
    return static_cast<std::uint32_t>(this->next.size());
}

std::uint32_t free_list::front() const {
    assert(!this->empty());
    return this->first;
}

bool free_list::contains(std::uint32_t index) const {
    assert(index < this->next.size());
    return index == this->first || this->previous[index] != none;
}

void free_list::push_back(std::uint32_t index) {
    assert(index < this->next.size());
    assert(!this->contains(index));
    this->previous[index] = this->last;
    this->next[index] = none;
    if (this->last == none) {
        this->first = index;
    } else {
        this->next[this->last] = index;
    }
    this->last = index;
    this->count++;
}

void free_list::push_front(std::uint32_t index) {
    assert(index < this->next.size());
    assert(!this->contains(index));
    this->previous[index] = none;
    this->next[index] = this->first;
    if (this->first == none) {
        this->last = index;
    } else {
        this->previous[this->first] = index;
    }
    this->first = index;
    this->count++;
}

void free_list::erase(std::uint32_t index) {
    assert(index < this->next.size());
    assert(this->contains(index));
    if (this->previous[index] == none) {
        this->first = this->next[index];
    } else {
        this->next[this->previous[index]] = this->next[index];
    }
    if (this->next[index] == none) {
        this->last = this->previous[index];
    } else {
        this->previous[this->next[index]] = this->previous[index];
    }
    this->previous[index] = none;
    this->next[index] = none;
    this->count--;
}

void free_list::grow(std::uint32_t capacity) {
    assert(capacity >= this->next.size());
    this->previous.resize(capacity, none);
    this->next.resize(capacity, none);
}

}  // namespace pulsarlm::core
