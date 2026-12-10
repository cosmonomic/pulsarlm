#include "pulsarlm/host_block_store.hpp"

#include <c10/core/Device.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <deque>
#include <optional>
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

    task<lease> open_lease(std::span<const digest> page_digests);
    task<std::vector<std::span<const std::byte>>> read_blocks(lease_id_type lease_id, std::span<const block_key> keys);
    void finish_read(lease_id_type lease_id, std::span<const block_key> keys);
    std::vector<std::span<std::byte>>
    write_blocks(lease_id_type lease_id, std::span<const block_key> keys, std::span<const std::size_t> block_bytes);
    void finish_write(lease_id_type lease_id, std::span<const block_key> keys);
    bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    );
    void release_blocks(lease_id_type lease_id, std::span<const block_key> keys);
    void close_lease(lease_id_type lease_id);
    statistics_type statistics() const;
    host_statistics_type host_statistics() const;

  private:
    using ptr_type = core::slab_allocator::ptr_type;
    using key_set_type = std::unordered_set<block_key, block_key_hash>;
    /*!
     * @brief The unfinished reads of a key that use host memory of this store, and the unfinished reads of the key
     * that use memory of the backing store.
     */
    using read_counts_type = std::pair<std::size_t, std::size_t>;

    struct block_type {
        ptr_type ptr;
        std::size_t bytes;
        bool finished;
        lease_id_type writer;
        /*!
         * @brief 1 while the write is unfinished, plus 1 for each queued write of the block to the backing store, plus
         * 1 for each unfinished read of the block. The allocator contains the block as allocated exactly when uses is
         * above 0.
         */
        std::size_t uses;
        /*!
         * @brief The leases that wrote the block as a duplicate while the write of the block was unfinished.
         */
        std::vector<lease_id_type> waiting_leases;

        std::span<std::byte> memory() const {
            return std::span<std::byte>(reinterpret_cast<std::byte*>(this->ptr), this->bytes);
        }
    };

    struct lease_state_type {
        lease_id_type backing_lease_id;
        key_set_type block_keys;
        std::unordered_map<block_key, read_counts_type, block_key_hash> reads;
    };

    struct block_write_operation {
        lease_id_type backing_lease_id;
        block_key key;
    };

    struct state_write_operation {
        lease_id_type backing_lease_id;
        digest head;
        std::vector<std::byte> record;
        std::vector<block_key> block_keys;
    };

    struct release_operation {
        lease_id_type backing_lease_id;
        std::vector<block_key> keys;
    };

    struct close_operation {
        lease_id_type backing_lease_id;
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
    std::unordered_map<lease_id_type, lease_state_type> leases;
    lease_id_type next_lease_id;
    std::deque<operation_type> operations;
    std::uint64_t queued_operations;
    std::uint64_t applied_operations;
    bool draining;
    std::size_t pending_block_writes;
    std::size_t host_block_bytes;
    statistics_type counters;
    std::uint64_t dropped_blocks;
    std::uint64_t backing_store_block_reads;

    lease_state_type& find_lease(lease_id_type lease_id);
    void add_use(block_type& block);
    void remove_use(block_type& block);
    void insert_block(const block_key& key, block_type&& block);
    void erase_evicted_blocks(core::slab_allocator::ptr_range_type evicted_blocks);

    /*!
     * @return The positions of keys whose blocks the host memory does not contain.
     */
    std::vector<std::size_t> read_host_blocks(
        lease_id_type lease_id,
        std::span<const block_key> keys,
        std::vector<std::span<const std::byte>>& memory
    );
    /*!
     * @return The host memory of the block of key, or nothing when the write of the block of key is unfinished or when
     * the host memory has no room for the block.
     */
    std::optional<std::span<const std::byte>>
    copy_to_host_memory(lease_id_type lease_id, const block_key& key, std::span<const std::byte> backing_memory);
    std::span<std::byte> write_block(lease_id_type lease_id, const block_key& key, std::size_t bytes);
    void reference_present_block(lease_id_type lease_id, const block_key& key);
    void finish_block_write(const lease_state_type& writer_lease, const block_key& key);

    void enqueue(operation_type&& operation);
    task<void> drain();
    void apply(block_write_operation& operation);
    void apply(state_write_operation& operation);
    void apply(release_operation& operation);
    void apply(close_operation& operation);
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

task<block_store::lease> host_block_store::implementation_type::open_lease(std::span<const digest> page_digests) {
    const std::uint64_t target = this->queued_operations;
    while (this->applied_operations < target) {
        co_await yield();
    }
    block_store::lease backing_lease = co_await this->backing_store->open_lease(page_digests);
    if (backing_lease.head_position.has_value()) {
        this->counters.state_hits++;
    } else {
        this->counters.state_misses++;
    }
    const lease_id_type lease_id = this->next_lease_id;
    this->next_lease_id++;
    this->leases.try_emplace(
        lease_id,
        lease_state_type{
            .backing_lease_id = backing_lease.id,
            .block_keys = key_set_type(backing_lease.block_keys.begin(), backing_lease.block_keys.end()),
            .reads = {},
        }
    );
    co_return lease{
        .id = lease_id,
        .head_position = backing_lease.head_position,
        .record = std::move(backing_lease.record),
        .block_keys = std::move(backing_lease.block_keys),
    };
}

task<std::vector<std::span<const std::byte>>>
host_block_store::implementation_type::read_blocks(lease_id_type lease_id, std::span<const block_key> keys) {
    std::vector<std::span<const std::byte>> memory(keys.size());
    const std::vector<std::size_t> missing_positions = this->read_host_blocks(lease_id, keys, memory);
    if (missing_positions.empty()) {
        co_return memory;
    }
    std::vector<block_key> missing_keys;
    for (const std::size_t position : missing_positions) {
        missing_keys.push_back(keys[position]);
    }
    const lease_id_type backing_lease_id = this->find_lease(lease_id).backing_lease_id;
    const std::vector<std::span<const std::byte>> backing_memory = co_await this->backing_store->read_blocks(
        backing_lease_id,
        missing_keys
    );
    assert(backing_memory.size() == missing_keys.size());

    std::vector<block_key> keys_read_into_host_memory;
    for (std::size_t i = 0; i < missing_positions.size(); i++) {
        const std::size_t position = missing_positions[i];
        const block_key& key = missing_keys[i];
        if (backing_memory[i].empty()) {
            this->counters.block_misses++;
            continue;
        }
        this->counters.block_hits++;
        this->backing_store_block_reads++;
        const std::optional<std::span<const std::byte>> host_memory = this->copy_to_host_memory(
            lease_id,
            key,
            backing_memory[i]
        );
        read_counts_type& read_counts = this->find_lease(lease_id).reads[key];
        if (host_memory.has_value()) {
            memory[position] = *host_memory;
            read_counts.first++;
            keys_read_into_host_memory.push_back(key);
        } else {
            memory[position] = backing_memory[i];
            read_counts.second++;
        }
    }
    if (!keys_read_into_host_memory.empty()) {
        this->backing_store->finish_read(backing_lease_id, keys_read_into_host_memory);
    }
    co_return memory;
}

void host_block_store::implementation_type::finish_read(lease_id_type lease_id, std::span<const block_key> keys) {
    lease_state_type& lease_state = this->find_lease(lease_id);
    std::vector<block_key> backing_keys;
    for (const block_key& key : keys) {
        const auto entry = lease_state.reads.find(key);
        if (entry == lease_state.reads.end()) {
            continue;
        }
        read_counts_type& read_counts = entry->second;
        if (read_counts.first > 0) {
            read_counts.first--;
            const auto block = this->blocks.find(key);
            assert(block != this->blocks.end());
            this->remove_use(block->second);
        } else {
            assert(read_counts.second > 0);
            read_counts.second--;
            backing_keys.push_back(key);
        }
        if (read_counts.first == 0 && read_counts.second == 0) {
            lease_state.reads.erase(entry);
        }
    }
    if (!backing_keys.empty()) {
        this->backing_store->finish_read(lease_state.backing_lease_id, backing_keys);
    }
}

std::vector<std::span<std::byte>> host_block_store::implementation_type::write_blocks(
    lease_id_type lease_id,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes
) {
    assert(keys.size() == block_bytes.size());
    std::vector<std::span<std::byte>> memory;
    for (std::size_t i = 0; i < keys.size(); i++) {
        assert(this->layout_block_bytes.contains(keys[i].layout_id));
        assert(block_bytes[i] == this->layout_block_bytes.at(keys[i].layout_id));
        memory.push_back(this->write_block(lease_id, keys[i], block_bytes[i]));
    }
    return memory;
}

void host_block_store::implementation_type::finish_write(lease_id_type lease_id, std::span<const block_key> keys) {
    for (const block_key& key : keys) {
        const auto entry = this->blocks.find(key);
        if (entry == this->blocks.end() || entry->second.finished || entry->second.writer != lease_id) {
            continue;
        }
        this->finish_block_write(this->find_lease(lease_id), key);
    }
}

bool host_block_store::implementation_type::write_state(
    lease_id_type lease_id,
    const digest& head,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys
) {
    const lease_state_type& lease_state = this->find_lease(lease_id);
    for (const block_key& key : block_keys) {
        const auto entry = this->blocks.find(key);
        if (!lease_state.block_keys.contains(key) || (entry != this->blocks.end() && !entry->second.finished)) {
            this->counters.failed_state_writes++;
            return false;
        }
    }
    this->enqueue(
        state_write_operation{
            .backing_lease_id = lease_state.backing_lease_id,
            .head = head,
            .record = std::move(record),
            .block_keys = std::vector<block_key>(block_keys.begin(), block_keys.end()),
        }
    );
    this->counters.state_writes++;
    return true;
}

void host_block_store::implementation_type::release_blocks(lease_id_type lease_id, std::span<const block_key> keys) {
    lease_state_type& lease_state = this->find_lease(lease_id);
    std::vector<block_key> released_keys;
    for (const block_key& key : keys) {
        if (lease_state.block_keys.erase(key) == 1) {
            released_keys.push_back(key);
        }
    }
    if (!released_keys.empty()) {
        this->enqueue(
            release_operation{.backing_lease_id = lease_state.backing_lease_id, .keys = std::move(released_keys)}
        );
    }
}

void host_block_store::implementation_type::close_lease(lease_id_type lease_id) {
    const lease_state_type& lease_state = this->find_lease(lease_id);
    assert(lease_state.reads.empty());
    this->enqueue(close_operation{.backing_lease_id = lease_state.backing_lease_id});
    this->leases.erase(lease_id);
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
host_block_store::implementation_type::find_lease(lease_id_type lease_id) {
    const auto entry = this->leases.find(lease_id);
    assert(entry != this->leases.end());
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

void host_block_store::implementation_type::insert_block(const block_key& key, block_type&& block) {
    const ptr_type ptr = block.ptr;
    this->host_block_bytes += block.bytes;
    [[maybe_unused]] const bool inserted = this->blocks.try_emplace(key, std::move(block)).second;
    assert(inserted);
    [[maybe_unused]] const bool keyed = this->block_keys.try_emplace(ptr, key).second;
    assert(keyed);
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

std::vector<std::size_t> host_block_store::implementation_type::read_host_blocks(
    lease_id_type lease_id,
    std::span<const block_key> keys,
    std::vector<std::span<const std::byte>>& memory
) {
    lease_state_type& lease_state = this->find_lease(lease_id);
    std::vector<std::size_t> missing_positions;
    for (std::size_t position = 0; position < keys.size(); position++) {
        const auto entry = this->blocks.find(keys[position]);
        if (entry == this->blocks.end()) {
            missing_positions.push_back(position);
            continue;
        }
        if (!entry->second.finished) {
            this->counters.block_misses++;
            continue;
        }
        this->add_use(entry->second);
        memory[position] = entry->second.memory();
        this->counters.block_hits++;
        lease_state.reads[keys[position]].first++;
    }
    return missing_positions;
}

std::optional<std::span<const std::byte>> host_block_store::implementation_type::copy_to_host_memory(
    lease_id_type lease_id,
    const block_key& key,
    std::span<const std::byte> backing_memory
) {
    const auto entry = this->blocks.find(key);
    if (entry != this->blocks.end()) {
        if (!entry->second.finished) {
            return std::nullopt;
        }
        this->add_use(entry->second);
        return entry->second.memory();
    }
    const core::slab_allocator::allocation_result ptr = this->allocator.allocate(backing_memory.size());
    if (!ptr.has_value()) {
        return std::nullopt;
    }
    std::memcpy(reinterpret_cast<void*>(*ptr), backing_memory.data(), backing_memory.size());
    this->insert_block(
        key,
        block_type{
            .ptr = *ptr,
            .bytes = backing_memory.size(),
            .finished = true,
            .writer = lease_id,
            .uses = 1,
            .waiting_leases = {},
        }
    );
    return this->blocks.at(key).memory();
}

std::span<std::byte>
host_block_store::implementation_type::write_block(lease_id_type lease_id, const block_key& key, std::size_t bytes) {
    if (this->blocks.contains(key)) {
        this->counters.duplicate_block_writes++;
        this->reference_present_block(lease_id, key);
        return {};
    }
    const core::slab_allocator::allocation_result ptr = this->allocator.allocate(bytes);
    if (!ptr.has_value()) {
        this->counters.failed_block_writes++;
        return {};
    }
    this->insert_block(
        key,
        block_type{
            .ptr = *ptr,
            .bytes = bytes,
            .finished = false,
            .writer = lease_id,
            .uses = 1,
            .waiting_leases = {},
        }
    );
    this->find_lease(lease_id).block_keys.insert(key);
    this->counters.block_writes++;
    return this->blocks.at(key).memory();
}

void host_block_store::implementation_type::reference_present_block(lease_id_type lease_id, const block_key& key) {
    lease_state_type& lease_state = this->find_lease(lease_id);
    if (!lease_state.block_keys.insert(key).second) {
        return;
    }
    block_type& block = this->blocks.at(key);
    if (block.finished) {
        this->add_use(block);
        this->enqueue(block_write_operation{.backing_lease_id = lease_state.backing_lease_id, .key = key});
    } else {
        block.waiting_leases.push_back(lease_id);
    }
}

void host_block_store::implementation_type::finish_block_write(
    const lease_state_type& writer_lease,
    const block_key& key
) {
    block_type& block = this->blocks.at(key);
    block.finished = true;
    this->enqueue(block_write_operation{.backing_lease_id = writer_lease.backing_lease_id, .key = key});
    for (const lease_id_type waiting_lease_id : block.waiting_leases) {
        const auto waiting_lease = this->leases.find(waiting_lease_id);
        if (waiting_lease == this->leases.end() || !waiting_lease->second.block_keys.contains(key)) {
            continue;
        }
        this->add_use(block);
        this->enqueue(block_write_operation{.backing_lease_id = waiting_lease->second.backing_lease_id, .key = key});
    }
    block.waiting_leases.clear();
}

void host_block_store::implementation_type::enqueue(operation_type&& operation) {
    assert(event_loop::current() != nullptr);
    if (std::holds_alternative<block_write_operation>(operation)) {
        this->pending_block_writes++;
    }
    this->operations.push_back(std::move(operation));
    this->queued_operations++;
    if (!this->draining) {
        this->draining = true;
        event_loop::current()->spawn(this->drain());
    }
}

task<void> host_block_store::implementation_type::drain() {
    while (!this->operations.empty()) {
        operation_type operation = std::move(this->operations.front());
        this->operations.pop_front();
        std::visit([this](auto& alternative) { this->apply(alternative); }, operation);
        this->applied_operations++;
        co_await yield();
    }
    this->draining = false;
}

void host_block_store::implementation_type::apply(block_write_operation& operation) {
    const auto entry = this->blocks.find(operation.key);
    assert(entry != this->blocks.end());
    block_type& block = entry->second;
    const std::span<const block_key> keys(&operation.key, 1);
    const std::vector<std::span<std::byte>> backing_memory = this->backing_store->write_blocks(
        operation.backing_lease_id,
        keys,
        std::span<const std::size_t>(&block.bytes, 1)
    );
    assert(backing_memory.size() == 1);
    if (!backing_memory[0].empty()) {
        assert(backing_memory[0].size() == block.bytes);
        std::memcpy(backing_memory[0].data(), block.memory().data(), block.bytes);
    }
    this->backing_store->finish_write(operation.backing_lease_id, keys);
    this->pending_block_writes--;
    this->remove_use(block);
}

void host_block_store::implementation_type::apply(state_write_operation& operation) {
    this->backing_store
        ->write_state(operation.backing_lease_id, operation.head, std::move(operation.record), operation.block_keys);
}

void host_block_store::implementation_type::apply(release_operation& operation) {
    this->backing_store->release_blocks(operation.backing_lease_id, operation.keys);
}

void host_block_store::implementation_type::apply(close_operation& operation) {
    this->backing_store->close_lease(operation.backing_lease_id);
}

host_block_store::host_block_store(
    std::span<const block_descriptor> descriptors,
    std::size_t capacity_bytes,
    std::unique_ptr<block_store>&& backing_store
)
: implementation(std::make_unique<implementation_type>(descriptors, capacity_bytes, std::move(backing_store))) {}

host_block_store::~host_block_store() = default;

task<block_store::lease> host_block_store::open_lease(std::span<const digest> page_digests) {
    return this->implementation->open_lease(page_digests);
}

task<std::vector<std::span<const std::byte>>>
host_block_store::read_blocks(lease_id_type lease_id, std::span<const block_key> keys) {
    return this->implementation->read_blocks(lease_id, keys);
}

void host_block_store::finish_read(lease_id_type lease_id, std::span<const block_key> keys) noexcept {
    this->implementation->finish_read(lease_id, keys);
}

std::vector<std::span<std::byte>> host_block_store::write_blocks(
    lease_id_type lease_id,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes
) {
    return this->implementation->write_blocks(lease_id, keys, block_bytes);
}

void host_block_store::finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept {
    this->implementation->finish_write(lease_id, keys);
}

bool host_block_store::write_state(
    lease_id_type lease_id,
    const digest& head,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys
) {
    return this->implementation->write_state(lease_id, head, std::move(record), block_keys);
}

void host_block_store::release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept {
    this->implementation->release_blocks(lease_id, keys);
}

void host_block_store::close_lease(lease_id_type lease_id) noexcept {
    this->implementation->close_lease(lease_id);
}

block_store::statistics_type host_block_store::statistics() const {
    return this->implementation->statistics();
}

host_block_store::host_statistics_type host_block_store::host_statistics() const {
    return this->implementation->host_statistics();
}

}  // namespace pulsarlm
