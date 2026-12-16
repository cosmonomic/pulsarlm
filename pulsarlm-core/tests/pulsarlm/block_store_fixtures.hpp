#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <expected>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm::testing {

inline digest page_digest(std::uint64_t page) {
    return digest{.hi = page, .lo = page + 100};
}

inline block_key key(std::uint64_t page, std::uint32_t layout_id) {
    return block_key{.page_digest = page_digest(page), .layout_id = layout_id};
}

inline std::vector<std::byte> record(std::uint8_t value) {
    return std::vector<std::byte>(8, std::byte{value});
}

inline std::size_t block_bytes() {
    return core::testing::host_slab_bytes() / 2;
}

inline std::vector<block_descriptor> descriptors() {
    return {
        kv_block_descriptor{.bytes = block_bytes(), .layout_id = 0, .query_heads = 1},
        kv_block_descriptor{.bytes = block_bytes(), .layout_id = 1, .query_heads = 1},
    };
}

inline void rethrow(std::exception_ptr thrown) {
    if (thrown != nullptr) {
        std::rethrow_exception(thrown);
    }
}

inline c10::cuda::CUDAStream gpu_stream() {
    return c10::cuda::getCurrentCUDAStream(core::testing::device.index());
}

inline at::Tensor gpu_block(std::uint8_t value) {
    return at::full(
        {static_cast<std::int64_t>(block_bytes())},
        value,
        at::device(core::testing::device).dtype(at::kByte)
    );
}

inline std::uintptr_t address(const at::Tensor& block) {
    return reinterpret_cast<std::uintptr_t>(block.data_ptr());
}

inline bool gpu_contains_only(const at::Tensor& block, std::uint8_t value) {
    return at::all(block == value).item<bool>();
}

inline task<bool>
write_block(block_store& store, const block_store::lease& writer, const block_key& k, std::uint8_t value) {
    const at::Tensor source = gpu_block(value);
    const std::vector<std::size_t> sizes{block_bytes()};
    const std::vector<std::uintptr_t> sources{address(source)};
    const std::expected<void, block_store::block_store_io_error> written = co_await store.write_blocks(
        writer,
        std::span<const block_key>(&k, 1),
        sizes,
        sources,
        gpu_stream(),
        std::stop_token{}
    );
    co_return written.has_value();
}

inline task<bool>
block_reads_as(block_store& store, const block_store::lease& reader, const block_key& k, std::uint8_t value) {
    const at::Tensor destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(destination)};
    const std::expected<void, block_store::block_store_io_error> read = co_await store.read_blocks(
        reader,
        std::span<const block_key>(&k, 1),
        destinations,
        gpu_stream(),
        std::stop_token{}
    );
    co_return read.has_value() && gpu_contains_only(destination, value);
}

/*!
 * @brief A store in host memory that every thread can call.
 */
class memory_block_store final : public block_store {
    using key_set_type = std::unordered_set<block_key, block_key_hash>;
    /*!
     * @brief The memory of a block and the number of leases and stored states that reference the block.
     */
    using stored_block_type = std::pair<std::vector<std::byte>, std::size_t>;
    /*!
     * @brief The record of a state and the keys of the blocks that the record names.
     */
    using state_type = std::pair<std::vector<std::byte>, std::vector<block_key>>;

    mutable std::mutex mutex;
    lease::id_type next_lease_id;
    std::unordered_map<lease::id_type, key_set_type> leases;
    std::unordered_map<block_key, stored_block_type, block_key_hash> blocks;
    std::unordered_map<digest, state_type, digest_hash> states;
    statistics_type counters;

    key_set_type& referenced_keys(const lease& l) {
        assert(l.store == this);
        const auto found = this->leases.find(l.id);
        assert(found != this->leases.end());
        return found->second;
    }

    bool contains_every_block(std::span<const block_key> keys) const {
        return std::ranges::all_of(keys, [this](const block_key& k) { return this->blocks.contains(k); });
    }

    /*!
     * @brief A block that lose_block erased has no entry, and adding or removing a reference to such a block changes
     * nothing.
     */
    void add_reference(const block_key& k) {
        const auto found = this->blocks.find(k);
        if (found != this->blocks.end()) {
            found->second.second++;
        }
    }

    void remove_reference(const block_key& k) {
        const auto found = this->blocks.find(k);
        if (found == this->blocks.end()) {
            return;
        }
        found->second.second--;
        if (found->second.second == 0) {
            this->blocks.erase(found);
        }
    }

  public:
    memory_block_store()
    : mutex(),
      next_lease_id(1),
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
      } {}

    lease open_lease() override {
        const std::lock_guard lock(this->mutex);
        const lease::id_type id = this->next_lease_id;
        this->next_lease_id++;
        this->leases.try_emplace(id);
        return lease(*this, id);
    }

    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token) override {
        const std::lock_guard lock(this->mutex);
        key_set_type& referenced = this->referenced_keys(finder);
        for (std::size_t p = page_digests.size(); p > 0; p--) {
            const auto found = this->states.find(page_digests[p - 1]);
            if (found == this->states.end()) {
                continue;
            }
            const auto& [found_record, found_keys] = found->second;
            if (!this->contains_every_block(found_keys)) {
                continue;
            }
            this->counters.state_hits++;
            for (const block_key& k : found_keys) {
                if (referenced.insert(k).second) {
                    this->add_reference(k);
                }
            }
            co_return std::optional<std::pair<std::size_t, std::vector<std::byte>>>(std::in_place, p - 1, found_record);
        }
        this->counters.state_misses++;
        co_return std::optional<std::pair<std::size_t, std::vector<std::byte>>>();
    }

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token
    ) override {
        const std::lock_guard lock(this->mutex);
        assert(reader.store == this);
        assert(!stream.has_value());
        assert(keys.size() == destinations.size());
        std::vector<block_key> missing_keys;
        for (std::size_t i = 0; i < keys.size(); i++) {
            const auto found = this->blocks.find(keys[i]);
            if (found == this->blocks.end()) {
                this->counters.block_misses++;
                missing_keys.push_back(keys[i]);
                continue;
            }
            const std::vector<std::byte>& memory = found->second.first;
            std::memcpy(reinterpret_cast<void*>(destinations[i]), memory.data(), memory.size());
            this->counters.block_hits++;
        }
        if (!missing_keys.empty()) {
            co_return std::unexpected(
                block_store_io_error{
                    .cause = block_store_io_error::cause_type::store_error,
                    .keys = std::move(missing_keys),
                }
            );
        }
        co_return {};
    }

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token
    ) override {
        const std::lock_guard lock(this->mutex);
        assert(!stream.has_value());
        assert(keys.size() == block_bytes.size() && keys.size() == sources.size());
        key_set_type& referenced = this->referenced_keys(writer);
        for (std::size_t i = 0; i < keys.size(); i++) {
            const auto found = this->blocks.find(keys[i]);
            if (found != this->blocks.end()) {
                this->counters.duplicate_block_writes++;
                if (referenced.insert(keys[i]).second) {
                    found->second.second++;
                }
                continue;
            }
            std::vector<std::byte> memory(block_bytes[i]);
            std::memcpy(memory.data(), reinterpret_cast<const void*>(sources[i]), block_bytes[i]);
            this->blocks.try_emplace(keys[i], std::move(memory), 1);
            referenced.insert(keys[i]);
            this->counters.block_writes++;
        }
        co_return {};
    }

    task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token
    ) override {
        const std::lock_guard lock(this->mutex);
        const key_set_type& referenced = this->referenced_keys(writer);
        std::vector<block_key> missing_keys;
        for (const block_key& k : block_keys) {
            if (!referenced.contains(k) || !this->blocks.contains(k)) {
                missing_keys.push_back(k);
            }
        }
        if (!missing_keys.empty()) {
            this->counters.failed_state_writes++;
            co_return std::unexpected(
                block_store_io_error{
                    .cause = block_store_io_error::cause_type::no_memory,
                    .keys = std::move(missing_keys),
                }
            );
        }
        for (const block_key& k : key_set_type(block_keys.begin(), block_keys.end())) {
            this->add_reference(k);
        }
        const auto found = this->states.find(last_page_digest);
        if (found != this->states.end()) {
            const std::vector<block_key>& old_keys = found->second.second;
            for (const block_key& k : key_set_type(old_keys.begin(), old_keys.end())) {
                this->remove_reference(k);
            }
        }
        this->states.insert_or_assign(
            last_page_digest,
            state_type(std::move(record), std::vector<block_key>(block_keys.begin(), block_keys.end()))
        );
        this->counters.state_writes++;
        co_return {};
    }

    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override {
        const std::lock_guard lock(this->mutex);
        key_set_type& referenced = this->referenced_keys(owner);
        for (const block_key& k : keys) {
            if (referenced.erase(k) == 1) {
                this->remove_reference(k);
            }
        }
    }

    statistics_type statistics() const override {
        const std::lock_guard lock(this->mutex);
        statistics_type result = this->counters;
        result.stored_blocks = this->blocks.size();
        result.stored_block_bytes = 0;
        for (const auto& [k, block] : this->blocks) {
            result.stored_block_bytes += block.first.size();
        }
        result.stored_states = this->states.size();
        result.open_leases = this->leases.size();
        return result;
    }

    /*!
     * @brief Erases the block of k without changing any lease or state, as a store that lost the block does.
     */
    void lose_block(const block_key& k) {
        const std::lock_guard lock(this->mutex);
        this->blocks.erase(k);
    }

  protected:
    void close_lease(lease::id_type lease_id) noexcept override {
        const std::lock_guard lock(this->mutex);
        const auto found = this->leases.find(lease_id);
        assert(found != this->leases.end());
        for (const block_key& k : found->second) {
            this->remove_reference(k);
        }
        this->leases.erase(found);
    }
};

class forwarding_block_store : public block_store {
    block_store& target;
    lease::id_type next_lease_id;
    std::unordered_map<lease::id_type, lease> target_leases;

  protected:
    const lease& target_lease(const lease& l) const {
        assert(l.store == this);
        const auto found = this->target_leases.find(l.id);
        assert(found != this->target_leases.end());
        return found->second;
    }

    void close_lease(lease::id_type lease_id) noexcept override {
        this->target_leases.erase(lease_id);
    }

  public:
    explicit forwarding_block_store(block_store& target)
    : target(target),
      next_lease_id(1),
      target_leases() {}

    lease open_lease() override {
        const lease::id_type id = this->next_lease_id;
        this->next_lease_id++;
        this->target_leases.try_emplace(id, this->target.open_lease());
        return lease(*this, id);
    }

    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) override {
        return this->target.find_state(this->target_lease(finder), page_digests, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        return this->target
            .read_blocks(this->target_lease(reader), keys, destinations, stream, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        return this->target
            .write_blocks(this->target_lease(writer), keys, block_bytes, sources, stream, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    ) override {
        return this->target.write_state(
            this->target_lease(writer),
            last_page_digest,
            std::move(record),
            block_keys,
            std::move(cancellation)
        );
    }

    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override {
        this->target.release_blocks(this->target_lease(owner), keys);
    }

    statistics_type statistics() const override {
        return this->target.statistics();
    }
};

class suspending_block_store final : public forwarding_block_store {
  public:
    using forwarding_block_store::forwarding_block_store;

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        co_await yield();
        co_return co_await forwarding_block_store::read_blocks(
            reader,
            keys,
            destinations,
            stream,
            std::move(cancellation)
        );
    }
};

class refusing_block_store final : public forwarding_block_store {
  public:
    using forwarding_block_store::forwarding_block_store;

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease&,
        std::span<const block_key> keys,
        std::span<const std::size_t>,
        std::span<const std::uintptr_t>,
        std::optional<c10::cuda::CUDAStream>,
        std::stop_token
    ) override {
        co_return std::unexpected(
            block_store_io_error{
                .cause = block_store_io_error::cause_type::no_memory,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
};

class refusing_once_block_store final : public forwarding_block_store {
    bool refused;

  public:
    explicit refusing_once_block_store(block_store& target)
    : forwarding_block_store(target),
      refused(false) {}

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        if (!this->refused) {
            this->refused = true;
            co_return std::unexpected(
                block_store_io_error{
                    .cause = block_store_io_error::cause_type::no_memory,
                    .keys = std::vector<block_key>(keys.begin(), keys.end()),
                }
            );
        }
        co_return co_await forwarding_block_store::write_blocks(
            writer,
            keys,
            block_bytes,
            sources,
            stream,
            std::move(cancellation)
        );
    }
};

/*!
 * @brief A forwarding store that appends the id of the calling thread to calling_threads at every call.
 */
class thread_recording_block_store final : public forwarding_block_store {
    std::vector<std::thread::id>& calling_threads;

  protected:
    void close_lease(lease::id_type lease_id) noexcept override {
        this->calling_threads.push_back(std::this_thread::get_id());
        forwarding_block_store::close_lease(lease_id);
    }

  public:
    thread_recording_block_store(block_store& target, std::vector<std::thread::id>& calling_threads)
    : forwarding_block_store(target),
      calling_threads(calling_threads) {}

    lease open_lease() override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::open_lease();
    }

    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::find_state(finder, page_digests, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::read_blocks(reader, keys, destinations, stream, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::write_blocks(
            writer,
            keys,
            block_bytes,
            sources,
            stream,
            std::move(cancellation)
        );
    }

    task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    ) override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::write_state(
            writer,
            last_page_digest,
            std::move(record),
            block_keys,
            std::move(cancellation)
        );
    }

    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override {
        this->calling_threads.push_back(std::this_thread::get_id());
        forwarding_block_store::release_blocks(owner, keys);
    }

    statistics_type statistics() const override {
        this->calling_threads.push_back(std::this_thread::get_id());
        return forwarding_block_store::statistics();
    }
};

/*!
 * @brief A forwarding store that appends the keys of every call of release_blocks to released_keys.
 */
class release_recording_block_store final : public forwarding_block_store {
    std::vector<block_key>& released_keys;

  public:
    release_recording_block_store(block_store& target, std::vector<block_key>& released_keys)
    : forwarding_block_store(target),
      released_keys(released_keys) {}

    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override {
        this->released_keys.insert(this->released_keys.end(), keys.begin(), keys.end());
        forwarding_block_store::release_blocks(owner, keys);
    }
};

/*!
 * @brief A forwarding store whose write_blocks waits until gate is set.
 */
class gated_block_store final : public forwarding_block_store {
    event& gate;

  public:
    gated_block_store(block_store& target, event& gate)
    : forwarding_block_store(target),
      gate(gate) {}

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override {
        co_await this->gate;
        co_return co_await forwarding_block_store::write_blocks(
            writer,
            keys,
            block_bytes,
            sources,
            stream,
            std::move(cancellation)
        );
    }
};

class stalling_block_store final : public forwarding_block_store {
  public:
    using forwarding_block_store::forwarding_block_store;

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease&,
        std::span<const block_key> keys,
        std::span<const std::size_t>,
        std::span<const std::uintptr_t>,
        std::optional<c10::cuda::CUDAStream>,
        std::stop_token cancellation
    ) override {
        while (!cancellation.stop_requested()) {
            co_await yield();
        }
        co_return std::unexpected(
            block_store_io_error{
                .cause = block_store_io_error::cause_type::cancelled,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
};

}  // namespace pulsarlm::testing
