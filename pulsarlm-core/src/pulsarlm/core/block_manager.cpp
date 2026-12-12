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

    task<std::expected<std::vector<std::uint32_t>, std::variant<allocation_error, block_store::block_store_io_error>>>
    add_request(
        request_id_type request_id,
        const block_store::lease& lease,
        std::span<const std::vector<block_key>> block_keys,
        std::uint64_t token_count,
        std::span<const digest> hot_page_digests,
        std::stop_token cancellation
    );
    void release_hot_pages(request_id_type request_id, std::uint32_t kept_page_count);
    std::expected<new_block_list, allocation_error> allocate_blocks(
        std::span<const request_id_type> request_ids,
        std::span<const std::uint64_t> history_position_bounds,
        std::span<const std::uint64_t> input_token_counts
    );
    void complete_step(const complete_step_params& params);
    task<std::expected<void, block_store::block_store_io_error>>
    store_blocks(request_id_type request_id, const block_store::lease& lease, std::stop_token cancellation);
    void remove_request(request_id_type request_id);
    std::span<const std::int64_t> block_ptrs(request_id_type request_id, std::uint32_t layout_id) const;
    std::span<const std::optional<block_key>> block_keys(request_id_type request_id, std::uint32_t layout_id) const;
    block_cache::statistics_type statistics() const;

  private:
    using ptr_type = block_cache::ptr_type;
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
         * @brief The page of the next block that allocate_blocks appends to the list of a page layout.
         */
        std::uint64_t next_page;
        /*!
         * @brief The pending page-end blocks of each call of allocate_blocks with the request that has no call
         * of complete_step yet, in the order of the calls, one block for each recurrent state layout in the order of
         * the descriptors, or none for a call whose step cannot end a page.
         */
        std::deque<std::vector<ptr_type>> open_steps;
    };

    std::vector<std::uint32_t> layout_ids;  // [layouts]
    std::vector<std::size_t> layout_block_bytes;  // [layouts]
    std::vector<std::size_t> page_layout_positions;
    /*!
     * @brief The positions of the layouts whose list has one block for every page of the request.
     */
    std::vector<std::size_t> every_page_layout_positions;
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
     * @brief Removes the first dropped_block_counts[w] entries from the list of each sliding window layout w,
     * releases the block of each removed entry, and releases the keys of the removed entries in lease.
     */
    void remove_front_entries(
        request_type& request,
        const block_store::lease& lease,
        std::span<const std::uint32_t> dropped_block_counts
    );
    /*!
     * @brief Releases every block of the request and erases the request.
     */
    void discard_request(request_id_type request_id);
    /*!
     * @brief Appends the hot blocks of the pages of page_digests, which start at the page first_page, to the lists of
     * the request, up to the first page for which a layout with one block per page has no hot block.
     * @return The number of pages whose blocks the request took.
     */
    std::uint32_t take_hot_pages(request_type& request, std::uint64_t first_page, std::span<const digest> page_digests);
    /*!
     * @brief Whether the request, which has taken hot pages after the page first_page, has the blocks to start at
     * page_count pages after the page first_page.
     */
    bool can_start(const request_type& request, std::uint64_t first_page, std::uint64_t page_count) const;
    /*!
     * @return The first page that ends after token_count minus window, which is the first page that an input token
     * at the history position token_count can attend in a sliding window layout with window tokens.
     */
    std::uint64_t first_window_page(std::uint64_t token_count, std::size_t window) const;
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
  every_page_layout_positions(),
  recurrent_state_layout_positions(),
  sliding_window_layout_positions(),
  sliding_windows(),
  page_size(shape.page_size),
  max_decode_tokens(shape.max_decode_tokens),
  cache(device, descriptors, capacity_bytes),
  store(store),
  copy_stream(copy_stream),
  store_retry_policy(store_retry_policy),
  requests() {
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
            this->sliding_windows.push_back(window->window_size);
        } else if (!std::holds_alternative<recurrent_state_block_descriptor>(descriptors[position])) {
            this->every_page_layout_positions.push_back(position);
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

void block_manager::implementation_type::remove_front_entries(
    request_type& request,
    const block_store::lease& lease,
    std::span<const std::uint32_t> dropped_block_counts
) {
    assert(dropped_block_counts.size() == this->sliding_window_layout_positions.size());
    std::vector<block_key> released_keys;
    for (std::size_t w = 0; w < this->sliding_window_layout_positions.size(); w++) {
        block_list_type& list = request.lists[this->sliding_window_layout_positions[w]];
        const std::size_t dropped = dropped_block_counts[w];
        assert(dropped <= list.block_ptrs.size());
        for (std::size_t index = 0; index < dropped; index++) {
            this->cache.release(static_cast<ptr_type>(list.block_ptrs[index]));
            if (list.block_keys[index].has_value()) {
                released_keys.push_back(*list.block_keys[index]);
            }
        }
        const auto dropped_end = static_cast<std::ptrdiff_t>(dropped);
        list.block_ptrs.erase(list.block_ptrs.begin(), list.block_ptrs.begin() + dropped_end);
        list.block_keys.erase(list.block_keys.begin(), list.block_keys.begin() + dropped_end);
        list.pages.erase(list.pages.begin(), list.pages.begin() + dropped_end);
        list.stored.erase(list.stored.begin(), list.stored.begin() + dropped_end);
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

std::uint32_t block_manager::implementation_type::take_hot_pages(
    request_type& request,
    std::uint64_t first_page,
    std::span<const digest> page_digests
) {
    std::uint32_t taken_pages = 0;
    for (const digest& page_digest : page_digests) {
        const std::uint64_t page = first_page + taken_pages;
        std::vector<ptr_type> page_blocks;
        for (const std::size_t position : this->every_page_layout_positions) {
            const std::optional<ptr_type> found = this->cache.find(block_key{page_digest, this->layout_ids[position]});
            if (!found.has_value()) {
                break;
            }
            page_blocks.push_back(*found);
        }
        if (page_blocks.size() < this->every_page_layout_positions.size()) {
            for (const ptr_type block : page_blocks) {
                this->cache.release(block);
            }
            break;
        }
        for (std::size_t i = 0; i < page_blocks.size(); i++) {
            const std::size_t position = this->every_page_layout_positions[i];
            const block_key key{page_digest, this->layout_ids[position]};
            this->append_entry(request.lists[position], page_blocks[i], key, page, false);
        }
        for (const std::size_t position : this->sliding_window_layout_positions) {
            const block_key key{page_digest, this->layout_ids[position]};
            const std::optional<ptr_type> found = this->cache.find(key);
            if (found.has_value()) {
                this->append_entry(request.lists[position], *found, key, page, false);
            }
        }
        for (const std::size_t position : this->recurrent_state_layout_positions) {
            const block_key key{page_digest, this->layout_ids[position]};
            const std::optional<ptr_type> found = this->cache.find(key);
            if (found.has_value()) {
                this->append_entry(request.lists[position], *found, key, page, false);
            }
        }
        taken_pages++;
    }
    return taken_pages;
}

std::uint64_t
block_manager::implementation_type::first_window_page(std::uint64_t token_count, std::size_t window) const {
    return token_count > window ? (token_count - window) / this->page_size : 0;
}

bool block_manager::implementation_type::can_start(
    const request_type& request,
    std::uint64_t first_page,
    std::uint64_t page_count
) const {
    const std::uint64_t start_page = first_page + page_count;
    for (std::size_t w = 0; w < this->sliding_window_layout_positions.size(); w++) {
        const block_list_type& list = request.lists[this->sliding_window_layout_positions[w]];
        for (std::uint64_t page = this->first_window_page(start_page * this->page_size, this->sliding_windows[w]);
             page < start_page;
             page++) {
            if (std::ranges::find(list.pages, std::optional<std::uint64_t>(page)) == list.pages.end()) {
                return false;
            }
        }
    }
    if (page_count == 0) {
        return true;
    }
    for (const std::size_t position : this->recurrent_state_layout_positions) {
        const block_list_type& list = request.lists[position];
        if (std::ranges::find(list.pages, std::optional<std::uint64_t>(start_page - 1)) == list.pages.end()) {
            return false;
        }
    }
    return true;
}

task<std::expected<
    std::vector<std::uint32_t>,
    std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
block_manager::implementation_type::add_request(
    request_id_type request_id,
    const block_store::lease& lease,
    std::span<const std::vector<block_key>> block_keys,
    std::uint64_t token_count,
    std::span<const digest> hot_page_digests,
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
                                        .open_steps = {},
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
        for (std::size_t decode_block = 0; decode_block < this->max_decode_tokens; decode_block++) {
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

    const std::uint32_t taken_pages = this->take_hot_pages(request, pages, hot_page_digests);
    std::vector<std::uint32_t> start_page_counts{0};
    for (std::uint32_t page_count = 1; page_count <= taken_pages; page_count++) {
        if (this->can_start(request, pages, page_count)) {
            start_page_counts.push_back(page_count);
        }
    }

    if (read_keys.empty()) {
        co_return start_page_counts;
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
    co_return start_page_counts;
}

void block_manager::implementation_type::release_hot_pages(request_id_type request_id, std::uint32_t kept_page_count) {
    request_type& request = this->find_request(request_id);
    assert(request.open_steps.empty());
    assert(request.complete_pages == request.next_page);
    const std::uint64_t start_page = request.complete_pages + kept_page_count;
    const auto remove_entries_if = [this](block_list_type& list, const auto& removed) {
        std::size_t kept_count = 0;
        for (std::size_t index = 0; index < list.block_ptrs.size(); index++) {
            if (removed(list.pages[index])) {
                this->cache.release(static_cast<ptr_type>(list.block_ptrs[index]));
                continue;
            }
            list.block_ptrs[kept_count] = list.block_ptrs[index];
            list.block_keys[kept_count] = list.block_keys[index];
            list.pages[kept_count] = list.pages[index];
            list.stored[kept_count] = list.stored[index];
            kept_count++;
        }
        list.block_ptrs.resize(kept_count);
        list.block_keys.resize(kept_count);
        list.pages.resize(kept_count);
        list.stored.resize(kept_count);
    };

    for (const std::size_t position : this->every_page_layout_positions) {
        remove_entries_if(request.lists[position], [start_page](const std::optional<std::uint64_t>& page) {
            return page.has_value() && *page >= start_page;
        });
    }
    for (std::size_t w = 0; w < this->sliding_window_layout_positions.size(); w++) {
        const std::uint64_t first_page = this->first_window_page(
            start_page * this->page_size,
            this->sliding_windows[w]
        );
        remove_entries_if(
            request.lists[this->sliding_window_layout_positions[w]],
            [start_page, first_page](const std::optional<std::uint64_t>& page) {
                return *page >= start_page || *page < first_page;
            }
        );
    }
    const std::optional<std::uint64_t> page_end_page = kept_page_count == 0
        ? std::nullopt
        : std::optional<std::uint64_t>(start_page - 1);
    for (const std::size_t position : this->recurrent_state_layout_positions) {
        block_list_type& list = request.lists[position];
        std::optional<std::size_t> kept_index;
        for (std::size_t index = this->max_decode_tokens; index < list.block_ptrs.size(); index++) {
            if (list.pages[index] == page_end_page) {
                kept_index = index;
            } else {
                this->cache.release(static_cast<ptr_type>(list.block_ptrs[index]));
            }
        }
        if (kept_index.has_value()) {
            list.block_ptrs[this->max_decode_tokens] = list.block_ptrs[*kept_index];
            list.block_keys[this->max_decode_tokens] = list.block_keys[*kept_index];
            list.pages[this->max_decode_tokens] = std::nullopt;
            list.stored[this->max_decode_tokens] = list.stored[*kept_index];
        }
        const std::size_t kept_count = this->max_decode_tokens + (kept_index.has_value() ? 1 : 0);
        list.block_ptrs.resize(kept_count);
        list.block_keys.resize(kept_count);
        list.pages.resize(kept_count);
        list.stored.resize(kept_count);
    }
    request.complete_pages = start_page;
    request.next_page = start_page;
}

std::expected<block_manager::new_block_list, block_manager::allocation_error>
block_manager::implementation_type::allocate_blocks(
    std::span<const request_id_type> request_ids,
    std::span<const std::uint64_t> history_position_bounds,
    std::span<const std::uint64_t> input_token_counts
) {
    assert(request_ids.size() == history_position_bounds.size());
    assert(request_ids.size() == input_token_counts.size());
    new_block_list new_blocks{};
    std::vector<std::uint64_t> needed_pages;  // [requests]
    std::optional<allocation_error> failure;
    for (std::size_t i = 0; i < request_ids.size() && !failure.has_value(); i++) {
        const request_type& request = this->find_request(request_ids[i]);
        const std::uint64_t token_count = history_position_bounds[i] + input_token_counts[i];
        needed_pages.push_back((token_count + this->page_size - 1) / this->page_size);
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
        const std::uint64_t token_count = history_position_bounds[i] + input_token_counts[i];
        if (token_count / this->page_size <= this->find_request(request_ids[i]).complete_pages) {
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
        return std::unexpected(*failure);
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
    for (std::size_t i = 0; i < request_ids.size(); i++) {
        request_type& request = this->find_request(request_ids[i]);
        request.next_page = std::max(request.next_page, needed_pages[i]);
        request.open_steps.push_back(std::move(pending_blocks[i]));
    }
    return new_blocks;
}

void block_manager::implementation_type::complete_step(const complete_step_params& params) {
    request_type& request = this->find_request(params.request_id);
    assert(!request.open_steps.empty());
    const std::span<const digest> page_digests = params.completed_page_digests;
    assert(request.complete_pages + page_digests.size() <= request.next_page);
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

    const std::vector<ptr_type>& step_pending_blocks = request.open_steps.front();
    if (page_digests.empty()) {
        for (const ptr_type block : step_pending_blocks) {
            this->cache.release(block);
        }
    } else {
        assert(step_pending_blocks.size() == this->recurrent_state_layout_positions.size());
        for (std::size_t r = 0; r < step_pending_blocks.size(); r++) {
            const std::size_t position = this->recurrent_state_layout_positions[r];
            block_list_type& list = request.lists[position];
            if (list.block_ptrs.size() > this->max_decode_tokens) {
                this->cache.release(static_cast<ptr_type>(list.block_ptrs[this->max_decode_tokens]));
                list.block_ptrs[this->max_decode_tokens] = static_cast<std::int64_t>(step_pending_blocks[r]);
                list.pages[this->max_decode_tokens] = std::nullopt;
            } else {
                this->append_entry(list, step_pending_blocks[r], std::nullopt, std::nullopt, false);
            }
            this->set_key(list, this->max_decode_tokens, block_key{page_digests.back(), this->layout_ids[position]});
        }
    }
    request.open_steps.pop_front();

    this->remove_front_entries(request, params.lease, params.dropped_block_counts);
    if (!params.kept_block_ptrs.empty()) {
        this->remove_entries(request, params.lease, params.kept_block_ptrs);
    }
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
    assert(this->find_request(request_id).open_steps.empty());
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

task<std::expected<
    std::vector<std::uint32_t>,
    std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
block_manager::add_request(
    request_id_type request_id,
    const block_store::lease& lease,
    std::span<const std::vector<block_key>> block_keys,
    std::uint64_t token_count,
    std::span<const digest> hot_page_digests,
    std::stop_token cancellation
) {
    return this->implementation
        ->add_request(request_id, lease, block_keys, token_count, hot_page_digests, std::move(cancellation));
}

void block_manager::release_hot_pages(request_id_type request_id, std::uint32_t kept_page_count) {
    this->implementation->release_hot_pages(request_id, kept_page_count);
}

std::expected<block_manager::new_block_list, block_manager::allocation_error> block_manager::allocate_blocks(
    std::span<const request_id_type> request_ids,
    std::span<const std::uint64_t> history_position_bounds,
    std::span<const std::uint64_t> input_token_counts
) {
    return this->implementation->allocate_blocks(request_ids, history_position_bounds, input_token_counts);
}

void block_manager::complete_step(const complete_step_params& params) {
    this->implementation->complete_step(params);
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
