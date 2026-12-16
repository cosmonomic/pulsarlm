#include "pulsarlm/default_block_store.hpp"

#include <c10/core/Device.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <exception>
#include <future>
#include <stop_token>
#include <thread>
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

class host_cache {
  public:
    using lease = block_store::lease;
    using block_store_io_error = block_store::block_store_io_error;
    using statistics_type = block_store::statistics_type;

    host_cache(
        std::span<const block_descriptor> descriptors,
        std::size_t capacity_bytes,
        std::unique_ptr<block_store>&& backing_store
    );
    host_cache(const host_cache&) = delete;
    host_cache& operator=(const host_cache&) = delete;

    void open_lease(lease::id_type lease_id);
    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(lease::id_type lease_id, std::vector<digest> page_digests, std::stop_token cancellation);
    task<std::expected<void, block_store_io_error>> read_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<std::expected<void, block_store_io_error>> write_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::size_t> block_bytes,
        std::vector<std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<std::expected<void, block_store_io_error>> write_state(
        lease::id_type lease_id,
        digest last_page_digest,
        std::vector<std::byte> record,
        std::vector<block_key> block_keys,
        std::stop_token cancellation
    );
    void release_blocks(lease::id_type lease_id, std::span<const block_key> keys);
    void close_lease(lease::id_type lease_id);
    statistics_type statistics() const;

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

    std::unordered_map<std::uint32_t, std::size_t> layout_block_bytes;
    core::slab_allocator allocator;
    std::unique_ptr<block_store> backing_store;
    /*!
     * @brief The blocks whose content the host memory contains, including freed blocks whose memory no allocation has
     * reused yet.
     */
    std::unordered_map<block_key, block_type, block_key_hash> blocks;
    std::unordered_map<ptr_type, block_key> block_keys;
    std::unordered_map<lease::id_type, block_store::lease> leases;
    statistics_type counters;

    const block_store::lease& backing_lease(lease::id_type lease_id) const;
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
};

host_cache::host_cache(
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
  blocks(),
  block_keys(),
  leases(),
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
  } {
    assert(this->backing_store != nullptr);
}

void host_cache::open_lease(lease::id_type lease_id) {
    [[maybe_unused]] const bool inserted = this->leases.try_emplace(lease_id, this->backing_store->open_lease()).second;
    assert(inserted);
}

task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store::block_store_io_error>>
host_cache::find_state(lease::id_type lease_id, std::vector<digest> page_digests, std::stop_token cancellation) {
    if (cancellation.stop_requested()) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>
        found = co_await this->backing_store
                    ->find_state(this->backing_lease(lease_id), page_digests, std::move(cancellation));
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

task<std::expected<void, block_store::block_store_io_error>> host_cache::read_blocks(
    lease::id_type lease_id,
    std::vector<block_key> keys,
    std::vector<std::uintptr_t> destinations,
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
            this->backing_lease(lease_id),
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

task<std::expected<void, block_store::block_store_io_error>> host_cache::write_blocks(
    lease::id_type lease_id,
    std::vector<block_key> keys,
    std::vector<std::size_t> block_bytes,
    std::vector<std::uintptr_t> sources,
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

    key_set_type call_keys;
    std::vector<block_key> new_keys;
    std::vector<block_key> present_keys;
    bool copies_queued = true;
    for (std::size_t i = 0; i < keys.size(); i++) {
        [[maybe_unused]] const auto layout = this->layout_block_bytes.find(keys[i].layout_id);
        assert(layout != this->layout_block_bytes.end());
        assert(block_bytes[i] == layout->second);
        if (!call_keys.insert(keys[i]).second) {
            this->counters.duplicate_block_writes++;
            continue;
        }
        if (this->blocks.contains(keys[i])) {
            this->counters.duplicate_block_writes++;
            present_keys.push_back(keys[i]);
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

    std::vector<block_key> used_keys;
    if (copies_queued && copies_succeeded) {
        for (const block_key& key : new_keys) {
            this->find_block(key).ready = true;
            used_keys.push_back(key);
        }
    } else {
        for (const block_key& key : new_keys) {
            this->erase_block(key);
            fail(key, cause_type::driver_error);
        }
        this->counters.block_writes -= new_keys.size();
    }

    for (const block_key& key : present_keys) {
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
        this->add_use(entry->second);
        used_keys.push_back(key);
    }

    if (!used_keys.empty()) {
        std::vector<std::size_t> used_bytes;
        std::vector<std::uintptr_t> used_addresses;
        for (const block_key& key : used_keys) {
            const block_type& block = this->find_block(key);
            used_bytes.push_back(block.bytes);
            used_addresses.push_back(block.ptr);
        }
        const std::expected<void, block_store_io_error> written = co_await this->backing_store->write_blocks(
            this->backing_lease(lease_id),
            used_keys,
            used_bytes,
            used_addresses,
            std::nullopt,
            std::move(cancellation)
        );
        if (!written.has_value()) {
            for (const block_key& key : written.error().keys) {
                this->counters.failed_block_writes++;
                fail(key, written.error().cause);
            }
        }
    }
    for (const block_key& key : used_keys) {
        this->remove_use(this->find_block(key));
    }

    if (!failed_keys.empty()) {
        co_return std::unexpected(block_store_io_error{.cause = *first_cause, .keys = std::move(failed_keys)});
    }
    co_return {};
}

task<std::expected<void, block_store::block_store_io_error>> host_cache::write_state(
    lease::id_type lease_id,
    digest last_page_digest,
    std::vector<std::byte> record,
    std::vector<block_key> block_keys,
    std::stop_token cancellation
) {
    if (cancellation.stop_requested()) {
        co_return std::unexpected(block_store_io_error{.cause = cause_type::cancelled, .keys = {}});
    }
    std::expected<void, block_store_io_error> written = co_await this->backing_store->write_state(
        this->backing_lease(lease_id),
        last_page_digest,
        std::move(record),
        block_keys,
        std::move(cancellation)
    );
    if (written.has_value()) {
        this->counters.state_writes++;
    } else if (written.error().cause != cause_type::cancelled) {
        this->counters.failed_state_writes++;
    }
    co_return std::move(written);
}

void host_cache::release_blocks(lease::id_type lease_id, std::span<const block_key> keys) {
    this->backing_store->release_blocks(this->backing_lease(lease_id), keys);
}

void host_cache::close_lease(lease::id_type lease_id) {
    [[maybe_unused]] const std::size_t erased = this->leases.erase(lease_id);
    assert(erased == 1);
}

block_store::statistics_type host_cache::statistics() const {
    statistics_type result = this->counters;
    const statistics_type backing_statistics = this->backing_store->statistics();
    result.stored_blocks = backing_statistics.stored_blocks;
    result.stored_block_bytes = backing_statistics.stored_block_bytes;
    result.stored_states = backing_statistics.stored_states;
    result.open_leases = this->leases.size();
    return result;
}

const block_store::lease& host_cache::backing_lease(lease::id_type lease_id) const {
    const auto entry = this->leases.find(lease_id);
    assert(entry != this->leases.end());
    return entry->second;
}

host_cache::block_type& host_cache::find_block(const block_key& key) {
    const auto entry = this->blocks.find(key);
    assert(entry != this->blocks.end());
    return entry->second;
}

void host_cache::add_use(block_type& block) {
    if (block.uses == 0) {
        [[maybe_unused]] const bool reclaimed = this->allocator.reclaim(block.ptr);
        assert(reclaimed);
    }
    block.uses++;
}

void host_cache::remove_use(block_type& block) {
    assert(block.uses > 0);
    block.uses--;
    if (block.uses == 0) {
        this->allocator.free(block.ptr);
    }
}

void host_cache::insert_block(const block_key& key, const block_type& block) {
    [[maybe_unused]] const bool inserted = this->blocks.try_emplace(key, block).second;
    assert(inserted);
    [[maybe_unused]] const bool keyed = this->block_keys.try_emplace(block.ptr, key).second;
    assert(keyed);
}

void host_cache::erase_block(const block_key& key) {
    const auto entry = this->blocks.find(key);
    assert(entry != this->blocks.end() && entry->second.uses == 1);
    this->allocator.free(entry->second.ptr);
    this->block_keys.erase(entry->second.ptr);
    this->blocks.erase(entry);
}

void host_cache::erase_evicted_blocks(core::slab_allocator::ptr_range_type evicted_blocks) {
    for (const ptr_type ptr : evicted_blocks) {
        const auto key = this->block_keys.find(ptr);
        if (key == this->block_keys.end()) {
            continue;
        }
        const auto block = this->blocks.find(key->second);
        assert(block != this->blocks.end() && block->second.uses == 0);
        this->blocks.erase(block);
        this->block_keys.erase(key);
    }
}

bool host_cache::queue_copy(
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

task<bool> host_cache::wait_for_copies(const std::optional<c10::cuda::CUDAStream>& stream) {
    if (!stream.has_value()) {
        co_return true;
    }
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(stream->stream());
    co_return synchronized.has_value();
}

}  // namespace

class default_block_store::implementation_type {
  public:
    implementation_type(
        std::span<const block_descriptor> descriptors,
        std::size_t capacity_bytes,
        std::unique_ptr<block_store>&& backing_store
    );
    implementation_type(const implementation_type&) = delete;
    implementation_type& operator=(const implementation_type&) = delete;
    ~implementation_type();

    std::atomic<lease::id_type> next_lease_id;
    event_loop loop;
    /*!
     * @brief Only this->store_thread reads and writes the members of the cache.
     */
    std::unique_ptr<host_cache> cache;
    std::thread store_thread;
};

default_block_store::implementation_type::implementation_type(
    std::span<const block_descriptor> descriptors,
    std::size_t capacity_bytes,
    std::unique_ptr<block_store>&& backing_store
)
: next_lease_id(1),
  loop(),
  cache(),
  store_thread() {
    std::promise<void> setup;
    std::future<void> setup_done = setup.get_future();
    this->store_thread = std::thread([this,
                                      descriptors,
                                      capacity_bytes,
                                      backing_store = std::move(backing_store),
                                      setup = std::move(setup)]() mutable {
        try {
            this->cache = std::make_unique<host_cache>(descriptors, capacity_bytes, std::move(backing_store));
        } catch (...) {
            setup.set_exception(std::current_exception());
            return;
        }
        setup.set_value();
        const std::exception_ptr panic = this->loop.run();
        this->cache.reset();
        if (panic != nullptr) {
            std::rethrow_exception(panic);
        }
    });
    try {
        setup_done.get();
    } catch (...) {
        this->store_thread.join();
        throw;
    }
}

default_block_store::implementation_type::~implementation_type() {
    this->loop.stop();
    this->store_thread.join();
}

default_block_store::default_block_store(
    std::span<const block_descriptor> descriptors,
    std::size_t capacity_bytes,
    std::unique_ptr<block_store>&& backing_store
)
: implementation(std::make_unique<implementation_type>(descriptors, capacity_bytes, std::move(backing_store))) {}

default_block_store::~default_block_store() = default;

block_store::lease default_block_store::open_lease() {
    const lease::id_type lease_id = this->implementation->next_lease_id.fetch_add(1, std::memory_order_relaxed);
    this->implementation->loop.spawn([](host_cache& cache, lease::id_type opened_lease_id) -> task<void> {
        cache.open_lease(opened_lease_id);
        co_return;
    }(*this->implementation->cache, lease_id));
    return lease(*this, lease_id);
}

task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store::block_store_io_error>>
default_block_store::find_state(
    const lease& finder,
    std::span<const digest> page_digests,
    std::stop_token cancellation
) {
    assert(finder.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->cache->find_state(
            finder.id,
            std::vector<digest>(page_digests.begin(), page_digests.end()),
            std::move(cancellation)
        )
    );
}

task<std::expected<void, block_store::block_store_io_error>> default_block_store::read_blocks(
    const lease& reader,
    std::span<const block_key> keys,
    std::span<const std::uintptr_t> destinations,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(reader.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->cache->read_blocks(
            reader.id,
            std::vector<block_key>(keys.begin(), keys.end()),
            std::vector<std::uintptr_t>(destinations.begin(), destinations.end()),
            stream,
            std::move(cancellation)
        )
    );
}

task<std::expected<void, block_store::block_store_io_error>> default_block_store::write_blocks(
    const lease& writer,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes,
    std::span<const std::uintptr_t> sources,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->cache->write_blocks(
            writer.id,
            std::vector<block_key>(keys.begin(), keys.end()),
            std::vector<std::size_t>(block_bytes.begin(), block_bytes.end()),
            std::vector<std::uintptr_t>(sources.begin(), sources.end()),
            stream,
            std::move(cancellation)
        )
    );
}

task<std::expected<void, block_store::block_store_io_error>> default_block_store::write_state(
    const lease& writer,
    const digest& last_page_digest,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->cache->write_state(
            writer.id,
            last_page_digest,
            std::move(record),
            std::vector<block_key>(block_keys.begin(), block_keys.end()),
            std::move(cancellation)
        )
    );
}

void default_block_store::release_blocks(const lease& owner, std::span<const block_key> keys) noexcept {
    assert(owner.store == this);
    this->implementation->loop.spawn(
        [](host_cache& cache, lease::id_type lease_id, std::vector<block_key> released_keys) -> task<void> {
            cache.release_blocks(lease_id, released_keys);
            co_return;
        }(*this->implementation->cache, owner.id, std::vector<block_key>(keys.begin(), keys.end()))
    );
}

void default_block_store::close_lease(lease::id_type lease_id) noexcept {
    this->implementation->loop.spawn([](host_cache& cache, lease::id_type closed_lease_id) -> task<void> {
        cache.close_lease(closed_lease_id);
        co_return;
    }(*this->implementation->cache, lease_id));
}

block_store::statistics_type default_block_store::statistics() const {
    assert(event_loop::current() != &this->implementation->loop);
    std::promise<statistics_type> answer;
    std::future<statistics_type> answered = answer.get_future();
    this->implementation->loop.spawn(
        [](const host_cache& cache, std::promise<statistics_type> answering) -> task<void> {
            answering.set_value(cache.statistics());
            co_return;
        }(*this->implementation->cache, std::move(answer))
    );
    return answered.get();
}

}  // namespace pulsarlm
