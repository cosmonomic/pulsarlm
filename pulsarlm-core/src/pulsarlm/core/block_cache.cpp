#include "pulsarlm/core/block_cache.hpp"

#include <algorithm>
#include <cassert>
#include <variant>

namespace pulsarlm::core {

namespace {

/*!
 * @brief The smallest size of the form 2^n, 1.25 × 2^n, 1.5 × 2^n or 1.75 × 2^n, for some n ≥ 7, that is at least
 * bytes.
 */
std::size_t size_class_bytes(std::size_t bytes) {
    std::size_t power = 128;
    while (true) {
        for (const std::size_t quarters : {4, 5, 6, 7}) {
            const std::size_t size = power / 4 * quarters;
            if (size >= bytes) {
                return size;
            }
        }
        power *= 2;
    }
}

std::size_t descriptor_bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.bytes; }, descriptor);
}

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

std::vector<std::size_t> layout_block_bytes_of(std::span<const block_descriptor> descriptors) {
    std::vector<std::size_t> layout_block_bytes;
    for (const block_descriptor& descriptor : descriptors) {
        assert(descriptor_bytes(descriptor) > 0);
        layout_block_bytes.push_back(size_class_bytes(descriptor_bytes(descriptor)));
    }
    return layout_block_bytes;
}

std::vector<std::size_t> distinct_sizes(std::vector<std::size_t> sizes) {
    std::ranges::sort(sizes);
    const auto duplicates = std::ranges::unique(sizes);
    sizes.erase(duplicates.begin(), duplicates.end());
    return sizes;
}

}  // namespace

block_cache::block_cache(at::Device device, std::span<const block_descriptor> descriptors, std::size_t capacity_bytes)
: allocator(
      device,
      distinct_sizes(layout_block_bytes_of(descriptors)),
      capacity_bytes,
      [this](slab_allocator::ptr_range_type evicted_blocks) { this->erase_keys(evicted_blocks); }
  ),
  layout_positions(),
  layout_block_bytes(layout_block_bytes_of(descriptors)),
  blocks(),
  index(),
  counters{
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      std::vector<std::uint64_t>(descriptors.size(), 0),
      0,
      0,
      0,
      0,
      slab_allocator::statistics_type{0, 0, {}},
  } {
    assert(!descriptors.empty());
    for (std::size_t position = 0; position < descriptors.size(); position++) {
        [[maybe_unused]] const bool
            inserted = this->layout_positions.try_emplace(descriptor_layout_id(descriptors[position]), position).second;
        assert(inserted);
    }
}

block_cache::allocation_result block_cache::allocate(std::uint32_t layout_id) {
    const std::size_t position = this->layout_position(layout_id);
    const slab_allocator::allocation_result block = this->allocator.allocate(this->layout_block_bytes[position]);
    if (!block.has_value()) {
        if (block.error().cause == slab_allocator::allocation_error::cause_type::no_free_slab) {
            this->counters.failed_allocations[position]++;
            return std::unexpected(allocation_error{allocation_error::cause_type::no_free_block, block.error().result});
        }
        this->counters.driver_errors++;
        return std::unexpected(allocation_error{allocation_error::cause_type::driver_error, block.error().result});
    }
    [[maybe_unused]] const bool inserted = this->blocks.try_emplace(*block, 1, std::nullopt).second;
    assert(inserted);
    this->counters.allocations[position]++;
    this->counters.referenced_blocks++;
    return *block;
}

std::optional<block_cache::ptr_type> block_cache::find(const block_key& key) {
    const std::size_t position = this->layout_position(key.layout_id);
    const auto entry = this->index.find(key);
    if (entry == this->index.end()) {
        this->counters.cache_misses[position]++;
        return std::nullopt;
    }
    const ptr_type block = entry->second;
    block_state_type& state = this->blocks.at(block);
    if (state.first == 0) {
        [[maybe_unused]] const bool reclaimed = this->allocator.reclaim(block);
        assert(reclaimed);
        this->counters.cache_reclaims[position]++;
        this->counters.referenced_blocks++;
    }
    state.first++;
    this->counters.cache_hits[position]++;
    return block;
}

bool block_cache::insert(const block_key& key, ptr_type block) {
    const std::size_t position = this->layout_position(key.layout_id);
    block_state_type& state = this->blocks.at(block);
    assert(state.first > 0 && !state.second.has_value());
    if (!this->index.try_emplace(key, block).second) {
        this->counters.insert_conflicts[position]++;
        return false;
    }
    state.second = key;
    return true;
}

void block_cache::acquire(ptr_type block) {
    block_state_type& state = this->blocks.at(block);
    assert(state.first > 0);
    state.first++;
}

void block_cache::release(ptr_type block) {
    const auto entry = this->blocks.find(block);
    assert(entry != this->blocks.end() && entry->second.first > 0);
    if (--entry->second.first > 0) {
        return;
    }
    this->counters.referenced_blocks--;
    this->allocator.free(block);
    if (!entry->second.second.has_value()) {
        this->blocks.erase(entry);
    }
}

block_cache::statistics_type block_cache::statistics() const {
    statistics_type statistics = this->counters;
    statistics.keyed_blocks = this->index.size();
    statistics.allocator = this->allocator.statistics();
    return statistics;
}

std::size_t block_cache::layout_position(std::uint32_t layout_id) const {
    const auto entry = this->layout_positions.find(layout_id);
    assert(entry != this->layout_positions.end());
    return entry->second;
}

void block_cache::erase_keys(slab_allocator::ptr_range_type evicted_blocks) {
    for (const ptr_type block : evicted_blocks) {
        this->counters.evicted_blocks++;
        const auto entry = this->blocks.find(block);
        if (entry == this->blocks.end()) {
            continue;
        }
        assert(entry->second.first == 0);
        if (entry->second.second.has_value()) {
            this->index.erase(*entry->second.second);
            this->counters.evicted_keys[this->layout_position(entry->second.second->layout_id)]++;
        }
        this->blocks.erase(entry);
    }
}

}  // namespace pulsarlm::core
