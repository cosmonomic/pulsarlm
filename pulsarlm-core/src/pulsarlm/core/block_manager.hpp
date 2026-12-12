#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/core/block_cache.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief The blocks of one GPU: the block cache that contains them, the blocks that each running request uses, and
 * the transfer of blocks between the GPU and the block store.
 *
 * A request has one list of blocks for each layout. The list of a layout with one block per page contains the blocks of
 * the pages of the request in the order of the pages. The list of a sliding window layout contains the blocks of the
 * pages that an input token of the request can still attend, and the blocks that a step removed from the list of the
 * GPU until complete_step for that step. The list of a recurrent state layout contains the
 * decode blocks of the request, followed by the block of the state at the end of the latest complete page when the
 * request has a complete page. Every block of a list has one reference in the block cache, from the call that adds the
 * block until the call that removes the block from the list or remove_request. A block that the manager removes from a
 * list and that has a key remains in the block cache with its key and its content until the cache gives its memory to
 * another block.
 *
 * The manager reads no token and nothing of the request table. A request id is a label that the caller chooses, and
 * the shard passes the request slot of the request as its request id.
 *
 * @pre One thread calls every function, which is the thread of the shard that owns the manager.
 */
class block_manager {
  public:
    using request_id_type = std::uint32_t;

    struct allocation_error {
        enum class cause_type {
            /*!
             * @brief Blocks that have references take all the memory for a block of a layout.
             */
            no_free_block,
            /*!
             * @brief A CUDA driver call failed.
             */
            driver_error,
        };
        cause_type cause;
    };

    /*!
     * @brief The blocks that one call of allocate_blocks allocated.
     */
    struct new_block_list {
        /*!
         * @brief The blocks that the call appended to lists of layouts with one block per page and of sliding window
         * layouts. Entry i is a block of the request request_ids[appended_request_indices[i]] and of the layout at
         * the position appended_layout_indices[i] of the descriptors, for the page appended_pages[i] of the request.
         * The entries of one list are in the order of the pages.
         */
        std::vector<std::uint32_t> appended_request_indices;
        std::vector<std::uint32_t> appended_layout_indices;
        std::vector<std::uint64_t> appended_pages;
        std::vector<std::int64_t> appended_block_ptrs;
        /*!
         * @brief The pending page-end blocks. Entry i is the block that receives the state of a recurrent state
         * layout at the end of a page, when an input token of the request ends a page during the step.
         */
        std::vector<std::uint32_t> pending_request_indices;
        std::vector<std::uint32_t> pending_layout_indices;
        std::vector<std::int64_t> pending_block_ptrs;
    };

    /*!
     * @brief What one step did to the blocks of one request.
     */
    struct complete_step_params {
        request_id_type request_id;
        /*!
         * @brief The lease of the request in the store.
         */
        const block_store::lease& lease;
        /*!
         * @brief The digests of the pages that became complete during the step, in the order of the pages.
         */
        std::span<const digest> completed_page_digests;
        /*!
         * @brief The number of blocks that the step removed from the front of the list of each sliding window
         * layout of the request, in the order of the descriptors.
         */
        std::span<const std::uint32_t> dropped_block_counts;
        /*!
         * @brief The blocks of the request after an eviction, one list for each layout in the order of the
         * descriptors, in their order before the step and without the removed blocks. Empty for a request without
         * an eviction during the step.
         */
        std::span<const std::vector<std::int64_t>> kept_block_ptrs;
    };

    /*!
     * @param descriptors The descriptors of the block layouts of this GPU, of the model followed by the draft model.
     * @param capacity_bytes The largest amount of device memory that all blocks together can take.
     * @param store The block store of the engine.
     * @param copy_stream The stream of the transfers between the GPU and the store.
     * @param store_retry_policy The retry policy of every read and write of the store.
     * @pre The preconditions of block_cache::block_cache.
     * @pre store outlives the manager.
     * @throws std::runtime_error When the driver cannot reserve the memory.
     */
    block_manager(
        at::Device device,
        std::span<const block_descriptor> descriptors,
        const engine_shape& shape,
        std::size_t capacity_bytes,
        block_store& store,
        c10::cuda::CUDAStream copy_stream,
        retry_policy store_retry_policy
    );
    block_manager(const block_manager&) = delete;
    block_manager& operator=(const block_manager&) = delete;
    ~block_manager();

    /*!
     * @brief Adds a request with the blocks of a stored state. For each key, the request gets the block of the key
     * in the block cache when there is one, and otherwise a new block with the content that the manager reads from
     * the store. The request also gets the decode blocks of every recurrent state layout.
     *
     * The request then takes the hot blocks of the pages of hot_page_digests, which are the blocks of those pages
     * in the block cache. The request takes the pages in their order, up to the last page for which every layout
     * with one block per page has a hot block. The manager reads no block of these pages from the store. A block
     * that the request takes hot counts as not written to the store, so the next store_blocks of the request
     * writes the block, and the lease of the request references the block from then on.
     *
     * The request can start at n pages after the stored state when the request has taken the first n of these
     * pages, every sliding window layout has the blocks of the pages that an input token after those n pages can
     * still attend, and every recurrent state layout has a hot block of the state at the end of page n. The
     * request can always start at 0 pages.
     *
     * @param lease The lease of the request in the store.
     * @param block_keys The keys of the blocks of the stored state, one list for each layout in the order of the
     * descriptors. The list of a recurrent state layout has the key of the state at the end of the latest complete
     * page, or no key. Empty lists for a request without a stored state.
     * @param token_count The number of tokens of the request that the stored state contains.
     * @param hot_page_digests The digests of the pages directly after the stored state that the request can reuse,
     * in the order of the pages.
     * @pre No request has the id request_id.
     * @pre token_count is a multiple of shape.page_size.
     * @pre The keys of a sliding window layout are those of consecutive pages, the last of which ends at
     * token_count.
     * @return Once every block of the stored state has its content, the numbers of pages after the stored state at
     * which the request can start, in ascending order and with 0 first. Or the error of the first failed
     * allocation, or the error of the store. After an error the manager has no request with the id request_id.
     */
    task<std::expected<std::vector<std::uint32_t>, std::variant<allocation_error, block_store::block_store_io_error>>>
    add_request(
        request_id_type request_id,
        const block_store::lease& lease,
        std::span<const std::vector<block_key>> block_keys,
        std::uint64_t token_count,
        std::span<const digest> hot_page_digests,
        std::stop_token cancellation
    );

    /*!
     * @brief Releases the hot blocks that add_request took for the pages after the first kept_page_count pages of
     * its hot_page_digests. The request then has the blocks of a request that has computed the stored state and
     * those kept_page_count pages.
     *
     * @pre add_request for request_id returned a list that contains kept_page_count, and neither release_hot_pages
     * nor allocate_blocks was called with the request since.
     */
    void release_hot_pages(request_id_type request_id, std::uint32_t kept_page_count);

    /*!
     * @brief Allocates the blocks that each request can need for one step. For every layout with one block per page
     * and every sliding window layout, the call appends the blocks of the pages that the request does not have yet,
     * up to the page of the token at history_position_bounds[i] plus input_token_counts[i] minus 1. For every
     * recurrent state layout, the call allocates one pending page-end block when an input token of the step can end
     * a page, which is when history_position_bounds[i] plus input_token_counts[i] reaches the end of a page after
     * the pages whose digests complete_step has received for the request.
     *
     * A block that the step does not write stays in the list of the request as the block of a later page.
     *
     * @param history_position_bounds The largest number of tokens that each request can have computed before the
     * step, which is the number when every step of the request that has not completed keeps all of its input
     * tokens.
     * @param input_token_counts The number of input tokens of each request in the step.
     * @pre Every request of request_ids is a request of the manager, and no request is in request_ids twice.
     * @return The new blocks, or the error of the first failed allocation. After an error no request has a new
     * block.
     */
    std::expected<new_block_list, allocation_error> allocate_blocks(
        std::span<const request_id_type> request_ids,
        std::span<const std::uint64_t> history_position_bounds,
        std::span<const std::uint64_t> input_token_counts
    );

    /*!
     * @brief Applies what one step did to the blocks of one request. The call sets the keys of the blocks of the
     * pages that became complete. The pending page-end block of the step gets the key of its page when that page
     * became complete, and the manager releases the block otherwise. The call removes the dropped blocks from the
     * front of the lists of the sliding window layouts. For a request with kept_block_ptrs, the call removes from
     * the list of every layout with one block per page and every sliding window layout each block that
     * kept_block_ptrs of the layout does not contain. The manager releases each removed block in the block cache,
     * and releases the key of each removed block in the lease of the request. The blocks of a recurrent state layout
     * stay.
     *
     * @pre For one request, the calls are in the order of the calls of allocate_blocks with the request, one
     * call for each of them.
     * @pre No queued GPU work still writes a block of a page that became complete, and no queued GPU work still
     * reads a block that the call removes.
     * @pre For a request with kept_block_ptrs, no other step of the request has blocks from allocate_blocks
     * without its call of complete_step, and no task of store_blocks for the request is in progress.
     */
    void complete_step(const complete_step_params& params);

    /*!
     * @brief Writes every block of the request that has a key and that the manager has not written yet to the
     * store.
     *
     * @param lease The lease of the request in the store.
     * @pre No queued GPU work still writes a block of the request that has a key.
     */
    task<std::expected<void, block_store::block_store_io_error>>
    store_blocks(request_id_type request_id, const block_store::lease& lease, std::stop_token cancellation);

    /*!
     * @brief Releases every block of the request.
     * @pre No task of add_request or store_blocks for the request is in progress, and every call of
     * allocate_blocks with the request has its call of complete_step.
     */
    void remove_request(request_id_type request_id);

    /*!
     * @return The blocks of one list of the request.
     * @pre layout_id is the layout id of one of the descriptors.
     */
    std::span<const std::int64_t> block_ptrs(request_id_type request_id, std::uint32_t layout_id) const;

    /*!
     * @return The key of each block of block_ptrs(request_id, layout_id), or nothing for a block whose page is not
     * complete and for a decode block.
     */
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

}  // namespace pulsarlm::core
