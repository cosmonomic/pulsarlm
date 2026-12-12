#include "pulsarlm/core/block_manager.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <utility>

namespace pulsarlm::core {

namespace {

std::size_t descriptor_bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.bytes; }, descriptor);
}

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

block_manager::allocation_error manager_allocation_error(const block_cache::allocation_error& error) {
    using cause_type = block_manager::allocation_error::cause_type;
    if (error.cause == block_cache::allocation_error::cause_type::no_free_block) {
        return block_manager::allocation_error{cause_type::no_free_block};
    }
    return block_manager::allocation_error{cause_type::driver_error};
}

/*!
 * @return The error of the last attempt of retry, or an error with the cause cancelled and the keys of the call when
 * retry made no attempt.
 */
block_store::block_store_io_error
last_store_error(retry_error<block_store::block_store_io_error>&& failure, std::span<const block_key> keys) {
    if (failure.errors.empty()) {
        return block_store::block_store_io_error{
            .cause = block_store::block_store_io_error::cause_type::cancelled,
            .keys = std::vector<block_key>(keys.begin(), keys.end()),
        };
    }
    return std::move(failure.errors.back());
}

}  // namespace

struct block_manager::implementation_type {
  public:
    implementation_type(
        at::Device device,
        std::span<const block_descriptor> descriptors,
        const engine_shape& shape,
        std::size_t capacity_bytes,
        block_store& store,
        c10::cuda::CUDAStream copy_stream,
        retry_policy store_retry_policy
    );

    task<std::expected<void, std::variant<allocation_error, block_store::block_store_io_error>>> add_request(
        request_id_type request_id,
        const block_store::lease& lease,
        std::span<const std::vector<block_key>> block_keys,
        std::uint64_t token_count,
        std::stop_token cancellation
    );
    task<std::expected<void, allocation_error>> grow_requests(
        std::span<const request_id_type> request_ids,
        std::span<const std::reference_wrapper<const block_store::lease>> leases,
        std::span<const std::uint64_t> history_positions,
        std::span<const std::uint64_t> input_token_counts,
        work_type work
    );
    task<std::expected<void, block_store::block_store_io_error>>
    store_blocks(request_id_type request_id, const block_store::lease& lease, std::stop_token cancellation);
    void remove_request(request_id_type request_id);
    std::span<const std::int64_t> block_ptrs(request_id_type request_id, std::uint32_t layout_id) const;
    std::span<const std::optional<block_key>> block_keys(request_id_type request_id, std::uint32_t layout_id) const;
    block_cache::statistics_type statistics() const;

  private:
    using ptr_type = block_cache::ptr_type;
    using growth_id_type = std::uint64_t;
    /*!
     * @brief The id of an open growth, and the pending page-end blocks of the growth for one request, one for each
     * recurrent state layout in the order of the descriptors, or none.
     */
    using growth_type = std::pair<growth_id_type, std::vector<ptr_type>>;
    /*!
     * @brief The position of a layout in the descriptors, and the index of an entry in the list of that layout.
     */
    using entry_position_type = std::pair<std::size_t, std::size_t>;

    /*!
     * @brief The entries of one list of a request. Entry i consists of element i of each vector.
     */
    struct block_list_type {
        std::vector<std::int64_t> block_ptrs;
        std::vector<std::optional<block_key>> block_keys;
        std::vector<std::optional<std::uint64_t>> pages;
        /*!
         * @brief Whether the store contains the block under its key, from a read or from a write of the manager.
         */
        std::vector<bool> stored;
    };

    struct request_type {
        std::vector<block_list_type> lists;  // [layouts]
        std::uint64_t complete_pages;
        /*!
         * @brief The page of the next block that a growth appends to the list of a page layout.
         */
        std::uint64_t next_page;
        /*!
         * @brief The open growths of the request, in the order in which they started.
         */
        std::deque<growth_type> open_growths;
        /*!
         * @brief The number of blocks that the manager removed from the front of the list of each sliding window
         * layout and that no call of work has received in new_block_list::dropped_block_counts yet.
         */
        std::vector<std::uint32_t> undelivered_dropped_block_counts;  // [sliding window layouts]
    };

    std::vector<std::uint32_t> layout_ids;  // [layouts]
    std::vector<std::size_t> layout_block_bytes;  // [layouts]
    std::vector<std::size_t> page_layout_positions;
    std::vector<std::size_t> recurrent_state_layout_positions;
    std::vector<std::size_t> sliding_window_layout_positions;
    std::vector<std::size_t> sliding_windows;  // [sliding window layouts]
    std::size_t page_size;
    std::size_t max_decode_tokens;
    block_cache cache;
    block_store& store;
    c10::cuda::CUDAStream copy_stream;
    retry_policy store_retry_policy;
    std::unordered_map<request_id_type, request_type> requests;
    growth_id_type next_growth_id;

    std::size_t layout_position(std::uint32_t layout_id) const;
    request_type& find_request(request_id_type request_id);
    const request_type& find_request(request_id_type request_id) const;
    void append_entry(
        block_list_type& list,
        ptr_type block,
        const std::optional<block_key>& key,
        const std::optional<std::uint64_t>& page,
        bool stored
    );
    /*!
     * @brief Gives the entry the key, marks the entry as not stored, and associates the key with the block of the
     * entry in the cache when no other block has the key.
     */
    void set_key(block_list_type& list, std::size_t index, const block_key& key);
    /*!
     * @brief Removes from each list of a layout with one block per page every entry whose block kept_block_ptrs of
     * the layout does not contain, releases the block of each removed entry, and releases the keys of the removed
     * entries in lease.
     */
    void remove_entries(
        request_type& request,
        const block_store::lease& lease,
        std::span<const std::vector<std::int64_t>> kept_block_ptrs
    );
    /*!
     * @brief Removes from the front of the list of each sliding window layout every entry whose page ends at or before
     * history_position minus the window of the layout, releases the block of each removed entry, releases the keys of
     * the removed entries in lease, and adds the numbers of removed entries to
     * request.undelivered_dropped_block_counts.
     */
    void drop_passed_entries(request_type& request, const block_store::lease& lease, std::uint64_t history_position);
    /*!
     * @brief Releases every block of the request and erases the request.
     */
    void discard_request(request_id_type request_id);
};

block_manager::implementation_type::implementation_type(
    at::Device device,
    std::span<const block_descriptor> descriptors,
    const engine_shape& shape,
    std::size_t capacity_bytes,
    block_store& store,
    c10::cuda::CUDAStream copy_stream,
    retry_policy store_retry_policy
)
: layout_ids(),
  layout_block_bytes(),
  page_layout_positions(),
  recurrent_state_layout_positions(),
  sliding_window_layout_positions(),
  sliding_windows(),
  page_size(shape.page_size),
  max_decode_tokens(shape.max_decode_tokens),
  cache(device, descriptors, capacity_bytes),
  store(store),
  copy_stream(copy_stream),
  store_retry_policy(store_retry_policy),
  requests(),
  next_growth_id(0) {
    for (std::size_t position = 0; position < descriptors.size(); position++) {
        this->layout_ids.push_back(descriptor_layout_id(descriptors[position]));
        this->layout_block_bytes.push_back(descriptor_bytes(descriptors[position]));
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptors[position])) {
            this->recurrent_state_layout_positions.push_back(position);
        } else {
            this->page_layout_positions.push_back(position);
        }
        if (const auto* window = std::get_if<sliding_window_block_descriptor>(&descriptors[position])) {
            this->sliding_window_layout_positions.push_back(position);
            this->sliding_windows.push_back(window->window);
        }
    }
}

std::size_t block_manager::implementation_type::layout_position(std::uint32_t layout_id) const {
    for (std::size_t position = 0; position < this->layout_ids.size(); position++) {
        if (this->layout_ids[position] == layout_id) {
            return position;
        }
    }
    assert(false);
    return 0;
}

block_manager::implementation_type::request_type&
block_manager::implementation_type::find_request(request_id_type request_id) {
    const auto found = this->requests.find(request_id);
    assert(found != this->requests.end());
    return found->second;
}

const block_manager::implementation_type::request_type&
block_manager::implementation_type::find_request(request_id_type request_id) const {
    const auto found = this->requests.find(request_id);
    assert(found != this->requests.end());
    return found->second;
}

void block_manager::implementation_type::append_entry(
    block_list_type& list,
    ptr_type block,
    const std::optional<block_key>& key,
    const std::optional<std::uint64_t>& page,
    bool stored
) {
    list.block_ptrs.push_back(static_cast<std::int64_t>(block));
    list.block_keys.push_back(key);
    list.pages.push_back(page);
    list.stored.push_back(stored);
}

void block_manager::implementation_type::set_key(block_list_type& list, std::size_t index, const block_key& key) {
    list.block_keys[index] = key;
    list.stored[index] = false;
    this->cache.insert(key, static_cast<ptr_type>(list.block_ptrs[index]));
}

void block_manager::implementation_type::remove_entries(
    request_type& request,
    const block_store::lease& lease,
    std::span<const std::vector<std::int64_t>> kept_block_ptrs
) {
    assert(kept_block_ptrs.size() == this->layout_ids.size());
    std::vector<block_key> released_keys;
    for (const std::size_t position : this->page_layout_positions) {
        block_list_type& list = request.lists[position];
        const std::vector<std::int64_t>& kept = kept_block_ptrs[position];
        std::size_t kept_count = 0;
        for (std::size_t index = 0; index < list.block_ptrs.size(); index++) {
            if (kept_count < kept.size() && list.block_ptrs[index] == kept[kept_count]) {
                list.block_ptrs[kept_count] = list.block_ptrs[index];
                list.block_keys[kept_count] = list.block_keys[index];
                list.pages[kept_count] = list.pages[index];
                list.stored[kept_count] = list.stored[index];
                kept_count++;
                continue;
            }
            this->cache.release(static_cast<ptr_type>(list.block_ptrs[index]));
            if (list.block_keys[index].has_value()) {
                released_keys.push_back(*list.block_keys[index]);
            }
        }
        assert(kept_count == kept.size());
        list.block_ptrs.resize(kept_count);
        list.block_keys.resize(kept_count);
        list.pages.resize(kept_count);
        list.stored.resize(kept_count);
    }
    if (!released_keys.empty()) {
        this->store.release_blocks(lease, released_keys);
    }
}

void block_manager::implementation_type::drop_passed_entries(
    request_type& request,
    const block_store::lease& lease,
    std::uint64_t history_position
) {
    std::vector<block_key> released_keys;
    for (std::size_t w = 0; w < this->sliding_window_layout_positions.size(); w++) {
        block_list_type& list = request.lists[this->sliding_window_layout_positions[w]];
        std::size_t dropped = 0;
        while (dropped < list.block_ptrs.size()) {
            assert(list.pages[dropped].has_value());
            if ((*list.pages[dropped] + 1) * this->page_size + this->sliding_windows[w] > history_position) {
                break;
            }
            this->cache.release(static_cast<ptr_type>(list.block_ptrs[dropped]));
            if (list.block_keys[dropped].has_value()) {
                released_keys.push_back(*list.block_keys[dropped]);
            }
            dropped++;
        }
        const auto dropped_end = static_cast<std::ptrdiff_t>(dropped);
        list.block_ptrs.erase(list.block_ptrs.begin(), list.block_ptrs.begin() + dropped_end);
        list.block_keys.erase(list.block_keys.begin(), list.block_keys.begin() + dropped_end);
        list.pages.erase(list.pages.begin(), list.pages.begin() + dropped_end);
        list.stored.erase(list.stored.begin(), list.stored.begin() + dropped_end);
        request.undelivered_dropped_block_counts[w] += static_cast<std::uint32_t>(dropped);
    }
    if (!released_keys.empty()) {
        this->store.release_blocks(lease, released_keys);
    }
}

void block_manager::implementation_type::discard_request(request_id_type request_id) {
    for (const block_list_type& list : this->find_request(request_id).lists) {
        for (const std::int64_t block : list.block_ptrs) {
            this->cache.release(static_cast<ptr_type>(block));
        }
    }
    this->requests.erase(request_id);
}

task<std::expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
block_manager::implementation_type::add_request(
    request_id_type request_id,
    const block_store::lease& lease,
    std::span<const std::vector<block_key>> block_keys,
    std::uint64_t token_count,
    std::stop_token cancellation
) {
    assert(!this->requests.contains(request_id));
    assert(token_count % this->page_size == 0);
    assert(block_keys.size() == this->layout_ids.size());
    const std::uint64_t pages = token_count / this->page_size;
    request_type& request = this->requests
                                .try_emplace(
                                    request_id,
                                    request_type{
                                        .lists = std::vector<block_list_type>(this->layout_ids.size()),
                                        .complete_pages = pages,
                                        .next_page = pages,
                                        .open_growths = {},
                                        .undelivered_dropped_block_counts = std::vector<std::uint32_t>(
                                            this->sliding_window_layout_positions.size(),
                                            0
                                        ),
                                    }
                                )
                                .first->second;

    std::vector<block_key> read_keys;
    std::vector<std::uintptr_t> read_destinations;
    std::vector<entry_position_type> read_entries;
    const auto add_stored_block = [this, &request, &read_keys, &read_destinations, &read_entries](
                                      std::size_t position,
                                      const block_key& key
                                  ) -> std::optional<allocation_error> {
        block_list_type& list = request.lists[position];
        const std::optional<ptr_type> found = this->cache.find(key);
        if (found.has_value()) {
            this->append_entry(list, *found, key, std::nullopt, true);
            return std::nullopt;
        }
        const block_cache::allocation_result block = this->cache.allocate(this->layout_ids[position]);
        if (!block.has_value()) {
            return manager_allocation_error(block.error());
        }
        read_entries.emplace_back(position, list.block_ptrs.size());
        this->append_entry(list, *block, std::nullopt, std::nullopt, false);
        read_keys.push_back(key);
        read_destinations.push_back(*block);
        return std::nullopt;
    };

    for (const std::size_t position : this->page_layout_positions) {
        for (const block_key& key : block_keys[position]) {
            const std::optional<allocation_error> failure = add_stored_block(position, key);
            if (failure.has_value()) {
                this->discard_request(request_id);
                co_return std::unexpected(*failure);
            }
        }
    }
    for (const std::size_t position : this->sliding_window_layout_positions) {
        block_list_type& list = request.lists[position];
        assert(list.pages.size() <= pages);
        for (std::size_t index = 0; index < list.pages.size(); index++) {
            list.pages[index] = pages - list.pages.size() + index;
        }
    }
    for (const std::size_t position : this->recurrent_state_layout_positions) {
        assert(block_keys[position].size() <= 1);
        for (std::size_t step_block = 0; step_block < this->max_decode_tokens; step_block++) {
            const block_cache::allocation_result block = this->cache.allocate(this->layout_ids[position]);
            if (!block.has_value()) {
                this->discard_request(request_id);
                co_return std::unexpected(manager_allocation_error(block.error()));
            }
            this->append_entry(request.lists[position], *block, std::nullopt, std::nullopt, false);
        }
        for (const block_key& key : block_keys[position]) {
            const std::optional<allocation_error> failure = add_stored_block(position, key);
            if (failure.has_value()) {
                this->discard_request(request_id);
                co_return std::unexpected(*failure);
            }
        }
    }

    if (read_keys.empty()) {
        co_return {};
    }
    std::expected<void, retry_error<block_store::block_store_io_error>> read = co_await retry(
        this->store_retry_policy,
        cancellation,
        [this, &lease, &read_keys, &read_destinations](std::stop_token attempt_cancellation) {
            return this->store
                .read_blocks(lease, read_keys, read_destinations, this->copy_stream, std::move(attempt_cancellation));
        }
    );
    if (!read.has_value()) {
        this->discard_request(request_id);
        co_return std::unexpected(last_store_error(std::move(read.error()), read_keys));
    }
    for (std::size_t i = 0; i < read_entries.size(); i++) {
        const auto [position, index] = read_entries[i];
        block_list_type& list = request.lists[position];
        list.block_keys[index] = read_keys[i];
        list.stored[index] = true;
        this->cache.insert(read_keys[i], static_cast<ptr_type>(list.block_ptrs[index]));
    }
    co_return {};
}

task<std::expected<void, block_manager::allocation_error>> block_manager::implementation_type::grow_requests(
    std::span<const request_id_type> request_ids,
    std::span<const std::reference_wrapper<const block_store::lease>> leases,
    std::span<const std::uint64_t> history_positions,
    std::span<const std::uint64_t> input_token_counts,
    work_type work
) {
    assert(request_ids.size() == history_positions.size());
    assert(request_ids.size() == input_token_counts.size());
    assert(request_ids.size() == leases.size());
    for (std::size_t i = 0; i < request_ids.size(); i++) {
        this->drop_passed_entries(this->find_request(request_ids[i]), leases[i].get(), history_positions[i]);
    }
    std::vector<std::uint64_t> token_counts;  // [requests]
    for (std::size_t i = 0; i < request_ids.size(); i++) {
        token_counts.push_back(history_positions[i] + input_token_counts[i]);
    }
    new_block_list new_blocks{};
    std::vector<std::uint64_t> needed_pages;  // [requests]
    std::optional<allocation_error> failure;
    for (std::size_t i = 0; i < request_ids.size() && !failure.has_value(); i++) {
        const request_type& request = this->find_request(request_ids[i]);
        needed_pages.push_back((token_counts[i] + this->page_size - 1) / this->page_size);
        for (std::uint64_t page = request.next_page; page < needed_pages[i] && !failure.has_value(); page++) {
            for (const std::size_t position : this->page_layout_positions) {
                const block_cache::allocation_result block = this->cache.allocate(this->layout_ids[position]);
                if (!block.has_value()) {
                    failure = manager_allocation_error(block.error());
                    break;
                }
                new_blocks.appended_request_indices.push_back(static_cast<std::uint32_t>(i));
                new_blocks.appended_layout_indices.push_back(static_cast<std::uint32_t>(position));
                new_blocks.appended_pages.push_back(page);
                new_blocks.appended_block_ptrs.push_back(static_cast<std::int64_t>(*block));
            }
        }
    }
    std::vector<std::vector<ptr_type>> pending_blocks(request_ids.size());  // [requests]
    for (std::size_t i = 0; i < request_ids.size() && !failure.has_value(); i++) {
        const request_type& request = this->find_request(request_ids[i]);
        if (token_counts[i] / this->page_size <= request.complete_pages) {
            continue;
        }
        for (const std::size_t position : this->recurrent_state_layout_positions) {
            const block_cache::allocation_result block = this->cache.allocate(this->layout_ids[position]);
            if (!block.has_value()) {
                failure = manager_allocation_error(block.error());
                break;
            }
            new_blocks.pending_request_indices.push_back(static_cast<std::uint32_t>(i));
            new_blocks.pending_layout_indices.push_back(static_cast<std::uint32_t>(position));
            new_blocks.pending_block_ptrs.push_back(static_cast<std::int64_t>(*block));
            pending_blocks[i].push_back(*block);
        }
    }
    if (failure.has_value()) {
        for (const std::int64_t block : new_blocks.appended_block_ptrs) {
            this->cache.release(static_cast<ptr_type>(block));
        }
        for (const std::int64_t block : new_blocks.pending_block_ptrs) {
            this->cache.release(static_cast<ptr_type>(block));
        }
        co_return std::unexpected(*failure);
    }

    for (std::size_t j = 0; j < new_blocks.appended_block_ptrs.size(); j++) {
        request_type& request = this->find_request(request_ids[new_blocks.appended_request_indices[j]]);
        this->append_entry(
            request.lists[new_blocks.appended_layout_indices[j]],
            static_cast<ptr_type>(new_blocks.appended_block_ptrs[j]),
            std::nullopt,
            new_blocks.appended_pages[j],
            false
        );
    }
    const growth_id_type growth_id = this->next_growth_id;
    this->next_growth_id++;
    for (std::size_t i = 0; i < request_ids.size(); i++) {
        request_type& request = this->find_request(request_ids[i]);
        request.next_page = std::max(request.next_page, needed_pages[i]);
        request.open_growths.emplace_back(growth_id, std::move(pending_blocks[i]));
        for (std::uint32_t& dropped : request.undelivered_dropped_block_counts) {
            new_blocks.dropped_block_counts.push_back(dropped);
            dropped = 0;
        }
    }

    const std::vector<request_change> changes = co_await work(new_blocks);

    assert(changes.size() == request_ids.size());
    for (std::size_t i = 0; i < request_ids.size(); i++) {
        request_type& request = this->find_request(request_ids[i]);
        assert(!request.open_growths.empty() && request.open_growths.front().first == growth_id);
        const std::vector<digest>& page_digests = changes[i].completed_page_digests;
        assert(request.complete_pages + page_digests.size() <= needed_pages[i]);
        for (std::size_t j = 0; j < page_digests.size(); j++) {
            const std::uint64_t page = request.complete_pages + j;
            for (const std::size_t position : this->page_layout_positions) {
                block_list_type& list = request.lists[position];
                std::size_t index = list.pages.size();
                while (index > 0 && list.pages[index - 1] != page) {
                    index--;
                }
                assert(index > 0);
                this->set_key(list, index - 1, block_key{page_digests[j], this->layout_ids[position]});
            }
        }
        request.complete_pages += page_digests.size();

        const std::vector<ptr_type>& growth_pending_blocks = request.open_growths.front().second;
        if (page_digests.empty()) {
            for (const ptr_type block : growth_pending_blocks) {
                this->cache.release(block);
            }
        } else {
            assert(growth_pending_blocks.size() == this->recurrent_state_layout_positions.size());
            for (std::size_t r = 0; r < growth_pending_blocks.size(); r++) {
                const std::size_t position = this->recurrent_state_layout_positions[r];
                block_list_type& list = request.lists[position];
                if (list.block_ptrs.size() > this->max_decode_tokens) {
                    this->cache.release(static_cast<ptr_type>(list.block_ptrs[this->max_decode_tokens]));
                    list.block_ptrs[this->max_decode_tokens] = static_cast<std::int64_t>(growth_pending_blocks[r]);
                    list.pages[this->max_decode_tokens] = std::nullopt;
                } else {
                    this->append_entry(list, growth_pending_blocks[r], std::nullopt, std::nullopt, false);
                }
                this->set_key(
                    list,
                    this->max_decode_tokens,
                    block_key{page_digests.back(), this->layout_ids[position]}
                );
            }
        }
        if (!changes[i].kept_block_ptrs.empty()) {
            this->remove_entries(request, leases[i].get(), changes[i].kept_block_ptrs);
        }
        request.open_growths.pop_front();
    }
    co_return {};
}

task<std::expected<void, block_store::block_store_io_error>> block_manager::implementation_type::store_blocks(
    request_id_type request_id,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    std::vector<block_key> keys;
    std::vector<std::size_t> block_bytes;
    std::vector<std::uintptr_t> sources;
    {
        const request_type& request = this->find_request(request_id);
        for (std::size_t position = 0; position < request.lists.size(); position++) {
            const block_list_type& list = request.lists[position];
            for (std::size_t index = 0; index < list.block_ptrs.size(); index++) {
                if (!list.block_keys[index].has_value() || list.stored[index]) {
                    continue;
                }
                keys.push_back(*list.block_keys[index]);
                block_bytes.push_back(this->layout_block_bytes[position]);
                sources.push_back(static_cast<std::uintptr_t>(list.block_ptrs[index]));
            }
        }
    }
    if (keys.empty()) {
        co_return {};
    }
    for (const std::uintptr_t source : sources) {
        this->cache.acquire(source);
    }
    std::expected<void, retry_error<block_store::block_store_io_error>> written = co_await retry(
        this->store_retry_policy,
        cancellation,
        [this, &lease, &keys, &block_bytes, &sources](std::stop_token attempt_cancellation) {
            return this->store
                .write_blocks(lease, keys, block_bytes, sources, this->copy_stream, std::move(attempt_cancellation));
        }
    );
    for (const std::uintptr_t source : sources) {
        this->cache.release(source);
    }
    if (!written.has_value()) {
        co_return std::unexpected(last_store_error(std::move(written.error()), keys));
    }
    request_type& request = this->find_request(request_id);
    std::unordered_map<std::int64_t, entry_position_type> entries;
    for (std::size_t position = 0; position < request.lists.size(); position++) {
        const block_list_type& list = request.lists[position];
        for (std::size_t index = 0; index < list.block_ptrs.size(); index++) {
            entries.try_emplace(list.block_ptrs[index], position, index);
        }
    }
    for (std::size_t i = 0; i < sources.size(); i++) {
        const auto found = entries.find(static_cast<std::int64_t>(sources[i]));
        if (found == entries.end()) {
            continue;
        }
        const auto [position, index] = found->second;
        block_list_type& list = request.lists[position];
        if (list.block_keys[index] == keys[i]) {
            list.stored[index] = true;
        }
    }
    co_return {};
}

void block_manager::implementation_type::remove_request(request_id_type request_id) {
    assert(this->find_request(request_id).open_growths.empty());
    this->discard_request(request_id);
}

std::span<const std::int64_t>
block_manager::implementation_type::block_ptrs(request_id_type request_id, std::uint32_t layout_id) const {
    return this->find_request(request_id).lists[this->layout_position(layout_id)].block_ptrs;
}

std::span<const std::optional<block_key>>
block_manager::implementation_type::block_keys(request_id_type request_id, std::uint32_t layout_id) const {
    return this->find_request(request_id).lists[this->layout_position(layout_id)].block_keys;
}

block_cache::statistics_type block_manager::implementation_type::statistics() const {
    return this->cache.statistics();
}

block_manager::block_manager(
    at::Device device,
    std::span<const block_descriptor> descriptors,
    const engine_shape& shape,
    std::size_t capacity_bytes,
    block_store& store,
    c10::cuda::CUDAStream copy_stream,
    retry_policy store_retry_policy
)
: implementation(
      std::make_unique<
          implementation_type>(device, descriptors, shape, capacity_bytes, store, copy_stream, store_retry_policy)
  ) {}

block_manager::~block_manager() = default;

task<std::expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
block_manager::add_request(
    request_id_type request_id,
    const block_store::lease& lease,
    std::span<const std::vector<block_key>> block_keys,
    std::uint64_t token_count,
    std::stop_token cancellation
) {
    return this->implementation->add_request(request_id, lease, block_keys, token_count, std::move(cancellation));
}

task<std::expected<void, block_manager::allocation_error>> block_manager::grow_requests(
    std::span<const request_id_type> request_ids,
    std::span<const std::reference_wrapper<const block_store::lease>> leases,
    std::span<const std::uint64_t> history_positions,
    std::span<const std::uint64_t> input_token_counts,
    work_type work
) {
    return this->implementation
        ->grow_requests(request_ids, leases, history_positions, input_token_counts, std::move(work));
}

task<std::expected<void, block_store::block_store_io_error>>
block_manager::store_blocks(request_id_type request_id, const block_store::lease& lease, std::stop_token cancellation) {
    return this->implementation->store_blocks(request_id, lease, std::move(cancellation));
}

void block_manager::remove_request(request_id_type request_id) {
    this->implementation->remove_request(request_id);
}

std::span<const std::int64_t> block_manager::block_ptrs(request_id_type request_id, std::uint32_t layout_id) const {
    return this->implementation->block_ptrs(request_id, layout_id);
}

std::span<const std::optional<block_key>>
block_manager::block_keys(request_id_type request_id, std::uint32_t layout_id) const {
    return this->implementation->block_keys(request_id, layout_id);
}

block_cache::statistics_type block_manager::statistics() const {
    return this->implementation->statistics();
}

}  // namespace pulsarlm::core
