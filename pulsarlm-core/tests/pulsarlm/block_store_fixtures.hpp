#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm::testing {

inline std::size_t block_bytes() {
    return core::testing::host_slab_bytes() / 2;
}

inline std::vector<block_descriptor> descriptors() {
    return {
        kv_block_descriptor{.bytes = block_bytes(), .layout_id = 0, .query_heads = 1},
        kv_block_descriptor{.bytes = block_bytes(), .layout_id = 1, .query_heads = 1},
    };
}

inline digest page_digest(std::uint64_t page) {
    return digest{.hi = page, .lo = page + 100};
}

inline block_key key(std::uint64_t page, std::uint32_t layout_id) {
    return block_key{.page_digest = page_digest(page), .layout_id = layout_id};
}

inline std::vector<std::byte> record(std::uint8_t value) {
    return std::vector<std::byte>(8, std::byte{value});
}

inline void fill(std::span<std::byte> memory, std::uint8_t value) {
    std::ranges::fill(memory, std::byte{value});
}

inline bool contains_only(std::span<const std::byte> memory, std::uint8_t value) {
    return memory.size() == block_bytes() &&
        std::ranges::all_of(memory, [value](std::byte b) { return b == std::byte{value}; });
}

inline void rethrow(std::exception_ptr thrown) {
    if (thrown != nullptr) {
        std::rethrow_exception(thrown);
    }
}

inline task<void> flush(block_store& store) {
    block_store::lease opened = co_await store.open_lease({});
    store.close_lease(opened.id);
}

class forwarding_block_store final : public block_store {
    block_store& target;

  public:
    explicit forwarding_block_store(block_store& target)
    : target(target) {}

    task<lease> open_lease(std::span<const digest> page_digests) override {
        return this->target.open_lease(page_digests);
    }

    task<std::vector<std::span<const std::byte>>>
    read_blocks(lease_id_type lease_id, std::span<const block_key> keys) override {
        return this->target.read_blocks(lease_id, keys);
    }

    void finish_read(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.finish_read(lease_id, keys);
    }

    std::vector<std::span<std::byte>> write_blocks(
        lease_id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes
    ) override {
        return this->target.write_blocks(lease_id, keys, block_bytes);
    }

    void finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.finish_write(lease_id, keys);
    }

    bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    ) override {
        return this->target.write_state(lease_id, head, std::move(record), block_keys);
    }

    void release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.release_blocks(lease_id, keys);
    }

    void close_lease(lease_id_type lease_id) noexcept override {
        this->target.close_lease(lease_id);
    }

    statistics_type statistics() const override {
        return this->target.statistics();
    }
};

class suspending_block_store final : public block_store {
    block_store& target;

  public:
    explicit suspending_block_store(block_store& target)
    : target(target) {}

    task<lease> open_lease(std::span<const digest> page_digests) override {
        return this->target.open_lease(page_digests);
    }

    task<std::vector<std::span<const std::byte>>>
    read_blocks(lease_id_type lease_id, std::span<const block_key> keys) override {
        co_await yield();
        co_return co_await this->target.read_blocks(lease_id, keys);
    }

    void finish_read(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.finish_read(lease_id, keys);
    }

    std::vector<std::span<std::byte>> write_blocks(
        lease_id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes
    ) override {
        return this->target.write_blocks(lease_id, keys, block_bytes);
    }

    void finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.finish_write(lease_id, keys);
    }

    bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    ) override {
        return this->target.write_state(lease_id, head, std::move(record), block_keys);
    }

    void release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        this->target.release_blocks(lease_id, keys);
    }

    void close_lease(lease_id_type lease_id) noexcept override {
        this->target.close_lease(lease_id);
    }

    statistics_type statistics() const override {
        return this->target.statistics();
    }
};

class memory_block_store final : public block_store {
    using key_set_type = std::unordered_set<block_key, block_key_hash>;
    using state_type = std::pair<std::vector<std::byte>, std::vector<block_key>>;

    struct stored_block {
        std::vector<std::byte> memory;
        bool finished;
        lease_id_type writer;
        std::size_t references;
    };

    lease_id_type next_lease_id;
    std::unordered_map<lease_id_type, key_set_type> leases;
    std::unordered_map<block_key, stored_block, block_key_hash> blocks;
    std::unordered_map<digest, state_type, digest_hash> states;
    statistics_type counters;
    std::size_t unfinished_read_count;

    void remove_reference(const block_key& k) {
        stored_block& block = this->blocks.at(k);
        block.references--;
        if (block.references == 0) {
            this->blocks.erase(k);
        }
    }

  public:
    memory_block_store()
    : next_lease_id(1),
      leases(),
      blocks(),
      states(),
      counters{
          .state_hits = 0,
          .state_misses = 0,
          .block_hits = 0,
          .block_misses = 0,
          .block_writes = 0,
          .duplicate_block_writes = 0,
          .failed_block_writes = 0,
          .state_writes = 0,
          .failed_state_writes = 0,
          .stored_blocks = 0,
          .stored_block_bytes = 0,
          .stored_states = 0,
          .open_leases = 0,
      },
      unfinished_read_count(0) {}

    task<lease> open_lease(std::span<const digest> page_digests) override {
        const lease_id_type id = this->next_lease_id;
        this->next_lease_id++;
        key_set_type& referenced = this->leases[id];
        for (std::size_t p = page_digests.size(); p > 0; p--) {
            const auto found = this->states.find(page_digests[p - 1]);
            if (found == this->states.end()) {
                continue;
            }
            const auto& [found_record, found_keys] = found->second;
            this->counters.state_hits++;
            for (const block_key& k : found_keys) {
                if (referenced.insert(k).second) {
                    this->blocks.at(k).references++;
                }
            }
            co_return lease{.id = id, .head_position = p - 1, .record = found_record, .block_keys = found_keys};
        }
        this->counters.state_misses++;
        co_return lease{.id = id, .head_position = std::nullopt, .record = {}, .block_keys = {}};
    }

    task<std::vector<std::span<const std::byte>>> read_blocks(lease_id_type, std::span<const block_key> keys) override {
        std::vector<std::span<const std::byte>> spans;
        for (const block_key& k : keys) {
            const auto found = this->blocks.find(k);
            if (found != this->blocks.end() && found->second.finished) {
                this->counters.block_hits++;
                this->unfinished_read_count++;
                spans.emplace_back(found->second.memory);
            } else {
                this->counters.block_misses++;
                spans.emplace_back();
            }
        }
        co_return spans;
    }

    void finish_read(lease_id_type, std::span<const block_key> keys) noexcept override {
        for (const block_key& k : keys) {
            if (this->blocks.contains(k)) {
                this->unfinished_read_count--;
            }
        }
    }

    std::vector<std::span<std::byte>> write_blocks(
        lease_id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes
    ) override {
        key_set_type& referenced = this->leases.at(lease_id);
        std::vector<std::span<std::byte>> spans;
        for (std::size_t i = 0; i < keys.size(); i++) {
            const auto found = this->blocks.find(keys[i]);
            if (found != this->blocks.end()) {
                this->counters.duplicate_block_writes++;
                if (referenced.insert(keys[i]).second) {
                    found->second.references++;
                }
                spans.emplace_back();
                continue;
            }
            stored_block& block = this->blocks
                                      .emplace(
                                          keys[i],
                                          stored_block{
                                              .memory = std::vector<std::byte>(block_bytes[i]),
                                              .finished = false,
                                              .writer = lease_id,
                                              .references = 1,
                                          }
                                      )
                                      .first->second;
            referenced.insert(keys[i]);
            this->counters.block_writes++;
            spans.emplace_back(block.memory);
        }
        return spans;
    }

    void finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        for (const block_key& k : keys) {
            const auto found = this->blocks.find(k);
            if (found != this->blocks.end() && !found->second.finished && found->second.writer == lease_id) {
                found->second.finished = true;
            }
        }
    }

    bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    ) override {
        const key_set_type& referenced = this->leases.at(lease_id);
        for (const block_key& k : block_keys) {
            if (!referenced.contains(k) || !this->blocks.at(k).finished) {
                this->counters.failed_state_writes++;
                return false;
            }
        }
        const key_set_type new_keys(block_keys.begin(), block_keys.end());
        for (const block_key& k : new_keys) {
            this->blocks.at(k).references++;
        }
        const auto found = this->states.find(head);
        if (found != this->states.end()) {
            const key_set_type old_keys(found->second.second.begin(), found->second.second.end());
            for (const block_key& k : old_keys) {
                this->remove_reference(k);
            }
        }
        this->states.insert_or_assign(
            head,
            state_type(std::move(record), std::vector<block_key>(block_keys.begin(), block_keys.end()))
        );
        this->counters.state_writes++;
        return true;
    }

    void release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept override {
        key_set_type& referenced = this->leases.at(lease_id);
        for (const block_key& k : keys) {
            if (referenced.erase(k) == 1) {
                this->remove_reference(k);
            }
        }
    }

    void close_lease(lease_id_type lease_id) noexcept override {
        for (const block_key& k : this->leases.at(lease_id)) {
            this->remove_reference(k);
        }
        this->leases.erase(lease_id);
    }

    statistics_type statistics() const override {
        statistics_type result = this->counters;
        result.stored_blocks = this->blocks.size();
        result.stored_block_bytes = 0;
        for (const auto& [k, block] : this->blocks) {
            result.stored_block_bytes += block.memory.size();
        }
        result.stored_states = this->states.size();
        result.open_leases = this->leases.size();
        return result;
    }

    std::size_t unfinished_reads() const {
        return this->unfinished_read_count;
    }
};

inline std::vector<std::span<std::byte>>
write(block_store& store, block_store::lease_id_type lease_id, const std::vector<block_key>& keys) {
    const std::vector<std::size_t> sizes(keys.size(), block_bytes());
    return store.write_blocks(lease_id, keys, sizes);
}

inline bool
write_finished_block(block_store& store, block_store::lease_id_type lease_id, const block_key& k, std::uint8_t value) {
    std::vector<std::span<std::byte>> spans = write(store, lease_id, {k});
    if (spans[0].empty()) {
        return false;
    }
    fill(spans[0], value);
    store.finish_write(lease_id, {&k, 1});
    return true;
}

}  // namespace pulsarlm::testing
