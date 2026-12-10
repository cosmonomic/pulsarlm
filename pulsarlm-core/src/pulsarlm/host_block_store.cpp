#include "pulsarlm/host_block_store.hpp"

#include <c10/core/Device.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <deque>
#include <stop_token>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>

#include "pulsarlm/core/slab_allocator.hpp"
#include "pulsarlm/event_loop.hpp"

namespace pulsarlm {

namespace {

std::size_t descriptor_bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.bytes; }, descriptor);
}

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

std::unordered_map<std::uint32_t, std::size_t> layout_block_bytes_by_id(std::span<const block_descriptor> descriptors) {
    assert(!descriptors.empty());
    std::unordered_map<std::uint32_t, std::size_t> layout_block_bytes;
    for (const block_descriptor& descriptor : descriptors) {
        [[maybe_unused]] const auto [entry, inserted] = layout_block_bytes.try_emplace(
            descriptor_layout_id(descriptor),
            descriptor_bytes(descriptor)
        );
        assert(inserted || entry->second == descriptor_bytes(descriptor));
    }
    return layout_block_bytes;
}

std::vector<std::size_t> distinct_sizes(const std::unordered_map<std::uint32_t, std::size_t>& layout_block_bytes) {
    std::vector<std::size_t> sizes;
    for (const auto& [layout_id, bytes] : layout_block_bytes) {
        sizes.push_back(bytes);
    }
    std::ranges::sort(sizes);
    const auto duplicates = std::ranges::unique(sizes);
    sizes.erase(duplicates.begin(), duplicates.end());
    return sizes;
}

}  // namespace

class host_block_store::implementation_type {
  public:
    implementation_type(
        std::span<const block_descriptor> descriptors,
        std::size_t capacity_bytes,
        std::unique_ptr<block_store>&& backing_store
    );
    implementation_type(const implementation_type&) = delete;
    implementation_type& operator=(const implementation_type&) = delete;

    lease::id_type open_lease();
    task<std::expected<std::optional<std::vector<std::byte>>, block_store_io_error>>
    find_state(lease::id_type lease_id, std::span<const digest> page_digests, std::stop_token cancellation);
    task<std::expected<void, block_store_io_error>> read_blocks(
        lease::id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<std::expected<void, block_store_io_error>> write_blocks(
        lease::id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<std::expected<void, block_store_io_error>> write_state(
        lease::id_type lease_id,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    );
    void release_blocks(lease::id_type lease_id, std::span<const block_key> keys);
    void close_lease(lease::id_type lease_id);
    statistics_type statistics() const;
    host_statistics_type host_statistics() const;

  private:
    using ptr_type = core::slab_allocator::ptr_type;
    using key_set_type = std::unordered_set<block_key, block_key_hash>;
    using cause_type = block_store_io_error::cause_type;

    struct block_type {
        ptr_type ptr;
        std::size_t bytes;
        bool ready;
        /*!
         * @brief The allocator contains the block as allocated exactly when uses is above 0.
         */
        std::size_t uses;
    };

    struct lease_state_type {
        std::unique_ptr<block_store::lease> backing_lease;
        key_set_type written_keys;
    };

    struct block_write_operation {
        const block_store::lease* backing_lease;
        block_key key;
    };

    struct state_write_operation {
        const block_store::lease* backing_lease;
        digest last_page_digest;
        std::vector<std::byte> record;
        std::vector<block_key> block_keys;
        std::shared_ptr<std::expected<void, block_store_io_error>> result;
    };

    struct release_operation {
        const block_store::lease* backing_lease;
        std::vector<block_key> keys;
    };

    struct close_operation {
        std::unique_ptr<block_store::lease> backing_lease;
    };

    using operation_type = std::
        variant<block_write_operation, state_write_operation, release_operation, close_operation>;

    std::unordered_map<std::uint32_t, std::size_t> layout_block_bytes;
    core::slab_allocator allocator;
    std::unique_ptr<block_store> backing_store;
    std::size_t capacity_bytes;
    /*!
     * @brief The blocks whose content the host memory contains, including freed blocks whose memory no allocation has
     * reused yet.
     */
    std::unordered_map<block_key, block_type, block_key_hash> blocks;
    std::unordered_map<ptr_type, block_key> block_keys;
    std::unordered_map<lease::id_type, lease_state_type> leases;
    lease::id_type next_lease_id;
    std::deque<operation_type> operations;
    std::uint64_t queued_operations;
    std::uint64_t applied_operations;
    bool draining;
    std::size_t pending_block_writes;
    std::size_t host_block_bytes;
    statistics_type counters;
    std::uint64_t dropped_blocks;
    std::uint64_t backing_store_block_reads;

    lease_state_type& find_lease(lease::id_type lease_id);
    const block_store::lease* backing_lease(lease::id_type lease_id);
    block_type& find_block(const block_key& key);
    void add_use(block_type& block);
    void remove_use(block_type& block);
    void insert_block(const block_key& key, const block_type& block);
    void erase_block(const block_key& key);
    void erase_evicted_blocks(core::slab_allocator::ptr_range_type evicted_blocks);

    bool queue_copy(
        std::uintptr_t destination,
        std::uintptr_t source,
        std::size_t bytes,
        const std::optional<c10::cuda::CUDAStream>& stream
    );
    task<bool> wait_for_copies(const std::optional<c10::cuda::CUDAStream>& stream);

    void enqueue(operation_type&& operation);
    task<void> drain();
    task<bool> reach_backing_store(std::stop_token cancellation);
    task<void> apply(block_write_operation& operation);
    task<void> apply(state_write_operation& operation);
    task<void> apply(release_operation& operation);
    task<void> apply(close_operation& operation);
};

host_block_store::implementation_type::implementation_type(
    std::span<const block_descriptor> descriptors,
    std::size_t capacity_bytes,
    std::unique_ptr<block_store>&& backing_store
)
: layout_block_bytes(layout_block_bytes_by_id(descriptors)),
  allocator(
      at::Device(at::kCPU),
      distinct_sizes(this->layout_block_bytes),
      capacity_bytes,
      [this](core::slab_allocator::ptr_range_type evicted_blocks) { this->erase_evicted_blocks(evicted_blocks); }
  ),
  backing_store(std::move(backing_store)),
  capacity_bytes(capacity_bytes),
  blocks(),
  block_keys(),
  leases(),
  next_lease_id(1),
  operations(),
  queued_operations(0),
  applied_operations(0),
  draining(false),
  pending_block_writes(0),
  host_block_bytes(0),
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
  dropped_blocks(0),
  backing_store_block_reads(0) {
    assert(this->backing_store != nullptr);
}

block_store::lease::id_type host_block_store::implementation_type::open_lease() {
    const lease::id_type lease_id = this->next_lease_id;
    this->next_lease_id++;
    this->leases.try_emplace(
        lease_id,
        lease_state_type{
            .backing_lease = std::make_unique<block_store::lease>(this->backing_store->open_lease()),
            .written_keys = {},
        }
    );
    return lease_id;
}

task<std::expected<std::optional<std::vector<std::byte>>, block_store::block_store_io_error>>
host_block_store::implementation_type::find_state(
    lease::id_type lease_id,
    std::span<const digest> page_digests,
    std::stop_token cancellation
) {
    if (cancellation.stop_requested()) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    const bool reached = co_await this->reach_backing_store(cancellation);
    if (!reached) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    std::expected<std::optional<std::vector<std::byte>>, block_store_io_error>
        found = co_await this->backing_store
                    ->find_state(*this->backing_lease(lease_id), page_digests, std::move(cancellation));
    if (!found.has_value()) {
        co_return std::move(found);
    }
    if (found->has_value()) {
        this->counters.state_hits++;
    } else {
        this->counters.state_misses++;
    }
    co_return std::move(found);
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::implementation_type::read_blocks(
    lease::id_type lease_id,
    std::span<const block_key> keys,
    std::span<const std::uintptr_t> destinations,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(keys.size() == destinations.size());
    if (cancellation.stop_requested()) {
        this->counters.block_misses += keys.size();
        co_return std::unexpected(
            block_store_io_error{
                .cause = cause_type::cancelled,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
    std::optional<cause_type> first_cause;
    std::vector<block_key> failed_keys;
    const auto fail = [this, &first_cause, &failed_keys](const block_key& key, cause_type cause) {
        failed_keys.push_back(key);
        if (!first_cause.has_value()) {
            first_cause = cause;
        }
        this->counters.block_misses++;
    };

    std::vector<std::size_t> position_bytes;
    std::vector<block_key> used_keys;
    std::vector<block_key> copied_keys;
    std::vector<std::size_t> pending_positions;
    for (std::size_t position = 0; position < keys.size(); position++) {
        const auto layout = this->layout_block_bytes.find(keys[position].layout_id);
        assert(layout != this->layout_block_bytes.end());
        position_bytes.push_back(layout->second);
        const auto entry = this->blocks.find(keys[position]);
        if (entry == this->blocks.end() || !entry->second.ready) {
            pending_positions.push_back(position);
            continue;
        }
        this->add_use(entry->second);
        used_keys.push_back(keys[position]);
        if (!this->queue_copy(destinations[position], entry->second.ptr, entry->second.bytes, stream)) {
            fail(keys[position], cause_type::driver_error);
            continue;
        }
        this->counters.block_hits++;
        copied_keys.push_back(keys[position]);
    }
    const bool copies_succeeded = co_await this->wait_for_copies(stream);
    for (const block_key& key : used_keys) {
        this->remove_use(this->find_block(key));
    }
    if (!copies_succeeded) {
        for (const block_key& key : copied_keys) {
            this->counters.block_hits--;
            fail(key, cause_type::driver_error);
        }
    }

    std::size_t first_pending = 0;
    while (first_pending < pending_positions.size()) {
        std::vector<std::size_t> chunk_positions;
        std::vector<block_key> chunk_keys;
        std::vector<ptr_type> chunk_ptrs;
        bool driver_failed = false;
        for (std::size_t p = first_pending; p < pending_positions.size(); p++) {
            const std::size_t position = pending_positions[p];
            const core::slab_allocator::allocation_result ptr = this->allocator.allocate(position_bytes[position]);
            if (!ptr.has_value()) {
                driver_failed = ptr.error().cause == core::slab_allocator::allocation_error::cause_type::driver_error;
                break;
            }
            chunk_positions.push_back(position);
            chunk_keys.push_back(keys[position]);
            chunk_ptrs.push_back(*ptr);
        }
        if (driver_failed) {
            for (const ptr_type ptr : chunk_ptrs) {
                this->allocator.free(ptr);
            }
            for (std::size_t p = first_pending; p < pending_positions.size(); p++) {
                fail(keys[pending_positions[p]], cause_type::driver_error);
            }
            break;
        }
        if (chunk_positions.empty()) {
            if (cancellation.stop_requested()) {
                for (std::size_t p = first_pending; p < pending_positions.size(); p++) {
                    fail(keys[pending_positions[p]], cause_type::cancelled);
                }
                break;
            }
            co_await yield();
            continue;
        }

        const std::expected<void, block_store_io_error> read = co_await this->backing_store->read_blocks(
            *this->backing_lease(lease_id),
            chunk_keys,
            chunk_ptrs,
            std::nullopt,
            cancellation
        );
        key_set_type unread_keys;
        if (!read.has_value()) {
            unread_keys.insert(read.error().keys.begin(), read.error().keys.end());
        }
        std::vector<std::size_t> queued_chunk_indices;
        for (std::size_t c = 0; c < chunk_positions.size(); c++) {
            if (unread_keys.contains(chunk_keys[c])) {
                fail(chunk_keys[c], read.error().cause);
                this->allocator.free(chunk_ptrs[c]);
                continue;
            }
            this->backing_store_block_reads++;
            if (!this->queue_copy(
                    destinations[chunk_positions[c]],
                    chunk_ptrs[c],
                    position_bytes[chunk_positions[c]],
                    stream
                )) {
                fail(chunk_keys[c], cause_type::driver_error);
                continue;
            }
            queued_chunk_indices.push_back(c);
        }
        const bool chunk_copies_succeeded = co_await this->wait_for_copies(stream);
        for (const std::size_t c : queued_chunk_indices) {
            if (chunk_copies_succeeded) {
                this->counters.block_hits++;
            } else {
                fail(chunk_keys[c], cause_type::driver_error);
            }
        }

        for (std::size_t c = 0; c < chunk_positions.size(); c++) {
            if (unread_keys.contains(chunk_keys[c])) {
                continue;
            }
            if (this->blocks.contains(chunk_keys[c])) {
                this->allocator.free(chunk_ptrs[c]);
                continue;
            }
            this->insert_block(
                chunk_keys[c],
                block_type{
                    .ptr = chunk_ptrs[c],
                    .bytes = position_bytes[chunk_positions[c]],
                    .ready = true,
                    .uses = 1,
                }
            );
            this->remove_use(this->find_block(chunk_keys[c]));
        }
        first_pending += chunk_positions.size();
    }

    if (!failed_keys.empty()) {
        co_return std::unexpected(block_store_io_error{.cause = *first_cause, .keys = std::move(failed_keys)});
    }
    co_return {};
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::implementation_type::write_blocks(
    lease::id_type lease_id,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes,
    std::span<const std::uintptr_t> sources,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(keys.size() == block_bytes.size() && keys.size() == sources.size());
    if (cancellation.stop_requested()) {
        co_return std::unexpected(
            block_store_io_error{
                .cause = cause_type::cancelled,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
    std::optional<cause_type> first_cause;
    std::vector<block_key> failed_keys;
    const auto fail = [&first_cause, &failed_keys](const block_key& key, cause_type cause) {
        failed_keys.push_back(key);
        if (!first_cause.has_value()) {
            first_cause = cause;
        }
    };

    std::vector<block_key> new_keys;
    std::vector<block_key> duplicate_keys;
    bool copies_queued = true;
    for (std::size_t i = 0; i < keys.size(); i++) {
        [[maybe_unused]] const auto layout = this->layout_block_bytes.find(keys[i].layout_id);
        assert(layout != this->layout_block_bytes.end());
        assert(block_bytes[i] == layout->second);
        if (this->blocks.contains(keys[i])) {
            this->counters.duplicate_block_writes++;
            duplicate_keys.push_back(keys[i]);
            continue;
        }
        const core::slab_allocator::allocation_result ptr = this->allocator.allocate(block_bytes[i]);
        if (!ptr.has_value()) {
            this->counters.failed_block_writes++;
            if (ptr.error().cause == core::slab_allocator::allocation_error::cause_type::no_free_slab) {
                fail(keys[i], cause_type::no_memory);
            } else {
                fail(keys[i], cause_type::driver_error);
            }
            continue;
        }
        this->insert_block(keys[i], block_type{.ptr = *ptr, .bytes = block_bytes[i], .ready = false, .uses = 1});
        this->counters.block_writes++;
        new_keys.push_back(keys[i]);
        if (!this->queue_copy(*ptr, sources[i], block_bytes[i], stream)) {
            copies_queued = false;
        }
    }
    const bool copies_succeeded = co_await this->wait_for_copies(stream);

    if (copies_queued && copies_succeeded) {
        for (const block_key& key : new_keys) {
            this->find_block(key).ready = true;
            this->find_lease(lease_id).written_keys.insert(key);
            this->enqueue(block_write_operation{.backing_lease = this->backing_lease(lease_id), .key = key});
        }
    } else {
        for (const block_key& key : new_keys) {
            this->erase_block(key);
            fail(key, cause_type::driver_error);
        }
        this->counters.block_writes -= new_keys.size();
    }

    for (const block_key& key : duplicate_keys) {
        bool waiting_cancelled = false;
        while (true) {
            const auto entry = this->blocks.find(key);
            if (entry == this->blocks.end() || entry->second.ready) {
                break;
            }
            if (cancellation.stop_requested()) {
                waiting_cancelled = true;
                break;
            }
            co_await yield();
        }
        if (waiting_cancelled) {
            fail(key, cause_type::cancelled);
            continue;
        }
        const auto entry = this->blocks.find(key);
        if (entry == this->blocks.end()) {
            this->counters.failed_block_writes++;
            fail(key, cause_type::no_memory);
            continue;
        }
        if (this->find_lease(lease_id).written_keys.insert(key).second) {
            this->add_use(entry->second);
            this->enqueue(block_write_operation{.backing_lease = this->backing_lease(lease_id), .key = key});
        }
    }

    if (!failed_keys.empty()) {
        co_return std::unexpected(block_store_io_error{.cause = *first_cause, .keys = std::move(failed_keys)});
    }
    co_return {};
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::implementation_type::write_state(
    lease::id_type lease_id,
    const digest& last_page_digest,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys,
    std::stop_token cancellation
) {
    if (cancellation.stop_requested()) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    const std::shared_ptr<std::expected<void, block_store_io_error>>
        result = std::make_shared<std::expected<void, block_store_io_error>>();
    this->enqueue(
        state_write_operation{
            .backing_lease = this->backing_lease(lease_id),
            .last_page_digest = last_page_digest,
            .record = std::move(record),
            .block_keys = std::vector<block_key>(block_keys.begin(), block_keys.end()),
            .result = result,
        }
    );
    const bool reached = co_await this->reach_backing_store(std::move(cancellation));
    if (!reached) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    std::expected<void, block_store_io_error> written = std::move(*result);
    if (written.has_value()) {
        this->counters.state_writes++;
    } else {
        this->counters.failed_state_writes++;
    }
    co_return std::move(written);
}

void host_block_store::implementation_type::release_blocks(lease::id_type lease_id, std::span<const block_key> keys) {
    lease_state_type& lease_state = this->find_lease(lease_id);
    for (const block_key& key : keys) {
        lease_state.written_keys.erase(key);
    }
    this->enqueue(
        release_operation{
            .backing_lease = lease_state.backing_lease.get(),
            .keys = std::vector<block_key>(keys.begin(), keys.end()),
        }
    );
}

void host_block_store::implementation_type::close_lease(lease::id_type lease_id) {
    const auto entry = this->leases.find(lease_id);
    assert(entry != this->leases.end());
    this->enqueue(close_operation{.backing_lease = std::move(entry->second.backing_lease)});
    this->leases.erase(entry);
}

block_store::statistics_type host_block_store::implementation_type::statistics() const {
    statistics_type result = this->counters;
    const statistics_type backing_statistics = this->backing_store->statistics();
    result.stored_blocks = backing_statistics.stored_blocks;
    result.stored_block_bytes = backing_statistics.stored_block_bytes;
    result.stored_states = backing_statistics.stored_states;
    result.open_leases = this->leases.size();
    return result;
}

host_block_store::host_statistics_type host_block_store::implementation_type::host_statistics() const {
    return host_statistics_type{
        .capacity_bytes = this->capacity_bytes,
        .host_block_bytes = this->host_block_bytes,
        .dropped_blocks = this->dropped_blocks,
        .backing_store_block_reads = this->backing_store_block_reads,
        .pending_backing_store_writes = this->pending_block_writes,
    };
}

host_block_store::implementation_type::lease_state_type&
host_block_store::implementation_type::find_lease(lease::id_type lease_id) {
    const auto entry = this->leases.find(lease_id);
    assert(entry != this->leases.end());
    return entry->second;
}

const block_store::lease* host_block_store::implementation_type::backing_lease(lease::id_type lease_id) {
    return this->find_lease(lease_id).backing_lease.get();
}

host_block_store::implementation_type::block_type&
host_block_store::implementation_type::find_block(const block_key& key) {
    const auto entry = this->blocks.find(key);
    assert(entry != this->blocks.end());
    return entry->second;
}

void host_block_store::implementation_type::add_use(block_type& block) {
    if (block.uses == 0) {
        [[maybe_unused]] const bool reclaimed = this->allocator.reclaim(block.ptr);
        assert(reclaimed);
    }
    block.uses++;
}

void host_block_store::implementation_type::remove_use(block_type& block) {
    assert(block.uses > 0);
    block.uses--;
    if (block.uses == 0) {
        this->allocator.free(block.ptr);
    }
}

void host_block_store::implementation_type::insert_block(const block_key& key, const block_type& block) {
    this->host_block_bytes += block.bytes;
    [[maybe_unused]] const bool inserted = this->blocks.try_emplace(key, block).second;
    assert(inserted);
    [[maybe_unused]] const bool keyed = this->block_keys.try_emplace(block.ptr, key).second;
    assert(keyed);
}

void host_block_store::implementation_type::erase_block(const block_key& key) {
    const auto entry = this->blocks.find(key);
    assert(entry != this->blocks.end() && entry->second.uses == 1);
    this->host_block_bytes -= entry->second.bytes;
    this->allocator.free(entry->second.ptr);
    this->block_keys.erase(entry->second.ptr);
    this->blocks.erase(entry);
}

void host_block_store::implementation_type::erase_evicted_blocks(core::slab_allocator::ptr_range_type evicted_blocks) {
    for (const ptr_type ptr : evicted_blocks) {
        const auto key = this->block_keys.find(ptr);
        if (key == this->block_keys.end()) {
            continue;
        }
        const auto block = this->blocks.find(key->second);
        assert(block != this->blocks.end() && block->second.uses == 0);
        this->host_block_bytes -= block->second.bytes;
        this->dropped_blocks++;
        this->blocks.erase(block);
        this->block_keys.erase(key);
    }
}

bool host_block_store::implementation_type::queue_copy(
    std::uintptr_t destination,
    std::uintptr_t source,
    std::size_t bytes,
    const std::optional<c10::cuda::CUDAStream>& stream
) {
    if (!stream.has_value()) {
        std::memcpy(reinterpret_cast<void*>(destination), reinterpret_cast<const void*>(source), bytes);
        return true;
    }
    const c10::cuda::CUDAGuard guard(stream->device_index());
    const cudaError_t result = cudaMemcpyAsync(
        reinterpret_cast<void*>(destination),
        reinterpret_cast<const void*>(source),
        bytes,
        cudaMemcpyDefault,
        stream->stream()
    );
    return result == cudaSuccess;
}

task<bool> host_block_store::implementation_type::wait_for_copies(const std::optional<c10::cuda::CUDAStream>& stream) {
    if (!stream.has_value()) {
        co_return true;
    }
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(stream->stream());
    co_return synchronized.has_value();
}

void host_block_store::implementation_type::enqueue(operation_type&& operation) {
    if (std::holds_alternative<block_write_operation>(operation)) {
        this->pending_block_writes++;
    }
    this->operations.push_back(std::move(operation));
    this->queued_operations++;
    if (!this->draining && event_loop::current() != nullptr) {
        this->draining = true;
        event_loop::current()->spawn(this->drain());
    }
}

task<void> host_block_store::implementation_type::drain() {
    while (!this->operations.empty()) {
        operation_type operation = std::move(this->operations.front());
        this->operations.pop_front();
        co_await std::visit([this](auto& alternative) { return this->apply(alternative); }, operation);
        this->applied_operations++;
        co_await yield();
    }
    this->draining = false;
}

task<bool> host_block_store::implementation_type::reach_backing_store(std::stop_token cancellation) {
    const std::uint64_t target = this->queued_operations;
    while (this->applied_operations < target) {
        if (cancellation.stop_requested()) {
            co_return false;
        }
        co_await yield();
    }
    co_return true;
}

task<void> host_block_store::implementation_type::apply(block_write_operation& operation) {
    const block_type& block = this->find_block(operation.key);
    assert(block.uses > 0);
    const ptr_type ptr = block.ptr;
    const std::size_t bytes = block.bytes;
    co_await this->backing_store->write_blocks(
        *operation.backing_lease,
        std::span<const block_key>(&operation.key, 1),
        std::span<const std::size_t>(&bytes, 1),
        std::span<const std::uintptr_t>(&ptr, 1),
        std::nullopt,
        std::stop_token{}
    );
    this->pending_block_writes--;
    this->remove_use(this->find_block(operation.key));
}

task<void> host_block_store::implementation_type::apply(state_write_operation& operation) {
    *operation.result = co_await this->backing_store->write_state(
        *operation.backing_lease,
        operation.last_page_digest,
        std::move(operation.record),
        operation.block_keys,
        std::stop_token{}
    );
}

task<void> host_block_store::implementation_type::apply(release_operation& operation) {
    this->backing_store->release_blocks(*operation.backing_lease, operation.keys);
    co_return;
}

task<void> host_block_store::implementation_type::apply(close_operation& operation) {
    operation.backing_lease.reset();
    co_return;
}

host_block_store::host_block_store(
    std::span<const block_descriptor> descriptors,
    std::size_t capacity_bytes,
    std::unique_ptr<block_store>&& backing_store
)
: implementation(std::make_unique<implementation_type>(descriptors, capacity_bytes, std::move(backing_store))) {}

host_block_store::~host_block_store() = default;

block_store::lease host_block_store::open_lease() {
    return lease(*this, this->implementation->open_lease());
}

task<std::expected<std::optional<std::vector<std::byte>>, block_store::block_store_io_error>>
host_block_store::find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) {
    assert(finder.store == this);
    return this->implementation->find_state(finder.id, page_digests, std::move(cancellation));
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::read_blocks(
    const lease& reader,
    std::span<const block_key> keys,
    std::span<const std::uintptr_t> destinations,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(reader.store == this);
    return this->implementation->read_blocks(reader.id, keys, destinations, stream, std::move(cancellation));
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::write_blocks(
    const lease& writer,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes,
    std::span<const std::uintptr_t> sources,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    return this->implementation->write_blocks(writer.id, keys, block_bytes, sources, stream, std::move(cancellation));
}

task<std::expected<void, block_store::block_store_io_error>> host_block_store::write_state(
    const lease& writer,
    const digest& last_page_digest,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    return this->implementation
        ->write_state(writer.id, last_page_digest, std::move(record), block_keys, std::move(cancellation));
}

void host_block_store::release_blocks(const lease& owner, std::span<const block_key> keys) noexcept {
    assert(owner.store == this);
    this->implementation->release_blocks(owner.id, keys);
}

void host_block_store::close_lease(lease::id_type lease_id) noexcept {
    this->implementation->close_lease(lease_id);
}

block_store::statistics_type host_block_store::statistics() const {
    return this->implementation->statistics();
}

host_block_store::host_statistics_type host_block_store::host_statistics() const {
    return this->implementation->host_statistics();
}

}  // namespace pulsarlm
