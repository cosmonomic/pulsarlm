#include "pulsarlm/core/block_cache.hpp"

#include <cassert>

namespace pulsarlm::core {

block_cache::block_cache(at::Device device, const block_layout& layout, std::size_t capacity_bytes) :
    allocator(
        device,
        layout.size_class_bytes,
        capacity_bytes,
        [this](slab_allocator::ptr_range_type evicted_blocks) { this->erase_keys(evicted_blocks); }
    ),
    layer_block_bytes(),
    blocks(),
    index(),
    counters{
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        std::vector<std::uint64_t>(layout.layers.size(), 0),
        0,
        0,
        0,
        0,
        slab_allocator::statistics_type{0, 0, {}},
    } {
    for (const block_offsets& layer : layout.layers) {
        this->layer_block_bytes.push_back(layout.size_class_bytes[layer.size_class]);
    }
}

block_cache::allocation_result block_cache::allocate(std::uint16_t cache_layer) {
    assert(cache_layer < this->layer_block_bytes.size());
    const slab_allocator::allocation_result block = this->allocator.allocate(this->layer_block_bytes[cache_layer]);
    if (!block.has_value()) {
        if (block.error().cause == slab_allocator::allocation_error::cause_type::no_free_slab) {
            this->counters.failed_allocations[cache_layer]++;
            return std::unexpected(allocation_error{allocation_error::cause_type::no_free_block, block.error().result});
        }
        this->counters.driver_errors++;
        return std::unexpected(allocation_error{allocation_error::cause_type::driver_error, block.error().result});
    }
    [[maybe_unused]] const bool inserted = this->blocks.try_emplace(*block, 1, std::nullopt).second;
    assert(inserted);
    this->counters.allocations[cache_layer]++;
    this->counters.referenced_blocks++;
    return *block;
}

std::optional<block_cache::ptr_type> block_cache::find(const block_key& key) {
    assert(key.cache_layer < this->layer_block_bytes.size());
    const auto entry = this->index.find(key);
    if (entry == this->index.end()) {
        this->counters.cache_misses[key.cache_layer]++;
        return std::nullopt;
    }
    const ptr_type block = entry->second;
    block_state_type& state = this->blocks.at(block);
    if (state.first == 0) {
        [[maybe_unused]] const bool reclaimed = this->allocator.reclaim(block);
        assert(reclaimed);
        this->counters.cache_reclaims[key.cache_layer]++;
        this->counters.referenced_blocks++;
    }
    state.first++;
    this->counters.cache_hits[key.cache_layer]++;
    return block;
}

bool block_cache::insert(const block_key& key, ptr_type block) {
    assert(key.cache_layer < this->layer_block_bytes.size());
    block_state_type& state = this->blocks.at(block);
    assert(state.first > 0 && !state.second.has_value());
    if (!this->index.try_emplace(key, block).second) {
        this->counters.insert_conflicts[key.cache_layer]++;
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
            this->counters.evicted_keys[entry->second.second->cache_layer]++;
        }
        this->blocks.erase(entry);
    }
}

}  // namespace pulsarlm::core
