#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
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
 * the pages of the request in the order of the pages. The list of a sliding window layout contains only the blocks of
 * the pages that an input token of the request can still attend. The list of a recurrent state layout contains the
 * draft slots of the request, followed by the block of the state at the end of the latest complete page when the
 * request has a complete page. Every block of a list has one reference in the block cache, from the call that adds the
 * block until the call that removes the block from the list or remove_request. A block that the manager removes from a
 * list and that has a key remains in the block cache with its key and its content until the cache gives its memory to
 * another block.
 *
 * The manager reads no token and no row of the request table. A request id is a label that the caller
 * chooses, and the shard passes the request id that the request has in the request table.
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
     * @brief The blocks that grow_requests allocated for one call of work.
     */
    struct new_block_list {
        /*!
         * @brief The blocks that the call appended to lists of layouts with one block per page. Entry i is a block
         * of the request request_ids[appended_request_indices[i]] and of the layout at the position
         * appended_layout_indices[i] of the descriptors, for the page appended_pages[i] of the request. The entries
         * of one list are in the order of the pages.
         */
        std::vector<std::uint32_t> appended_request_indices;
        std::vector<std::uint32_t> appended_layout_indices;
        std::vector<std::uint64_t> appended_pages;
        std::vector<std::int64_t> appended_block_ptrs;
        /*!
         * @brief The pending page-end blocks. Entry i is the block that receives the state of a recurrent state
         * layout at the end of a page, when an input token of the request ends a page during work.
         */
        std::vector<std::uint32_t> pending_request_indices;
        std::vector<std::uint32_t> pending_layout_indices;
        std::vector<std::int64_t> pending_block_ptrs;
        /*!
         * @brief The number of blocks that the call removed from the front of the list of each sliding window
         * layout of each request, the layouts of request_ids[0] first, in the order of the descriptors.
         */
        std::vector<std::uint32_t> dropped_block_counts;  // [requests x sliding window layouts]
    };

    /*!
     * @brief What one call of work did to the blocks of one request.
     */
    struct request_change {
        /*!
         * @brief The digests of the pages that became complete, in the order of the pages.
         */
        std::vector<digest> completed_page_digests;
        /*!
         * @brief The blocks of the request after an eviction, one list for each layout in the order of the
         * descriptors. Empty for a request without an eviction during work.
         */
        std::vector<std::vector<std::int64_t>> kept_block_ptrs;
    };

    /*!
     * @brief Receives the new blocks of a call of grow_requests, and returns the change of each request of the
     * call.
     */
    using work_type = std::move_only_function<task<std::vector<request_change>>(const new_block_list&)>;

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
     * the store. The request also gets the draft slots of every recurrent state layout.
     *
     * @param lease The lease of the request in the store.
     * @param block_keys The keys of the blocks of the stored state, one list for each layout in the order of the
     * descriptors. The list of a recurrent state layout has the key of the state at the end of the latest complete
     * page, or no key. Empty lists for a request without a stored state.
     * @param token_count The number of tokens of the request that the stored state contains.
     * @pre No request has the id request_id.
     * @pre token_count is a multiple of shape.page_size.
     * @pre The keys of a sliding window layout are those of consecutive pages, the last of which ends at
     * token_count.
     * @return Nothing once every block has its content, or the error of the first failed allocation, or the error
     * of the store. After an error the manager has no request with the id request_id.
     */
    task<std::expected<void, std::variant<allocation_error, block_store::block_store_io_error>>> add_request(
        request_id_type request_id,
        const block_store::lease& lease,
        std::span<const std::vector<block_key>> block_keys,
        std::uint64_t token_count,
        std::stop_token cancellation
    );

    /*!
     * @brief Grows requests for the time of work. The call first removes from the front of the list of each sliding
     * window layout the blocks whose pages end at or before history_positions[i] minus the window of the layout,
     * releases each of them in the block cache, and releases their keys in the lease of the request. The call then
     * allocates the blocks that each request needs to have history_positions[i] plus input_token_counts[i] tokens,
     * runs work with the new blocks, and sets the keys of the blocks of the pages that work
     * returns as complete. A pending page-end block gets the key of its page when work returns that page as
     * complete, and the manager releases the block otherwise.
     *
     * For a request whose change has kept_block_ptrs, the call then removes from the list of every layout with one
     * block per page each block that kept_block_ptrs of the layout does not contain. The manager releases each
     * removed block in the block cache, and releases the key of each removed block in the lease of the request. The
     * blocks of a recurrent state layout stay.
     *
     * The allocation runs when the returned task starts.
     *
     * @param leases The lease of each request in the store.
     * @param history_positions The number of tokens that each request has computed before work.
     * @param input_token_counts The number of input tokens of each request in the step that work runs.
     * @pre The returned tasks start in the order of the steps of the shard, and for one request the calls of work
     * complete in the order in which the tasks started.
     * @pre When the returned task starts, no queued GPU work still reads a sliding window block whose page ends at or
     * before history_positions[i] minus the window of its layout.
     * @pre When work completes, no queued GPU work still writes a block of a page that work returns as complete,
     * and no queued GPU work still reads a block that kept_block_ptrs leaves out.
     * @pre The lists of kept_block_ptrs contain the blocks of the request in their order before work, without the
     * removed blocks.
     * @pre For a request whose change has kept_block_ptrs, no other task of grow_requests and no task of
     * store_blocks for the request is in progress from the start of the returned task until it completes.
     * @return Nothing, or the error of the first failed allocation. After an error no request has grown, and work
     * did not run. The blocks that the call removed from sliding window lists stay removed, and the next call for
     * the request that completes without an error contains their number in new_block_list::dropped_block_counts.
     */
    task<std::expected<void, allocation_error>> grow_requests(
        std::span<const request_id_type> request_ids,
        std::span<const std::reference_wrapper<const block_store::lease>> leases,
        std::span<const std::uint64_t> history_positions,
        std::span<const std::uint64_t> input_token_counts,
        work_type work
    );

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
     * @pre No task of add_request, grow_requests or store_blocks for the request is in progress.
     */
    void remove_request(request_id_type request_id);

    /*!
     * @return The blocks of one list of the request.
     * @pre layout_id is the layout id of one of the descriptors.
     */
    std::span<const std::int64_t> block_ptrs(request_id_type request_id, std::uint32_t layout_id) const;

    /*!
     * @return The key of each block of block_ptrs(request_id, layout_id), or nothing for a block whose page is not
     * complete and for a draft slot.
     */
    std::span<const std::optional<block_key>> block_keys(request_id_type request_id, std::uint32_t layout_id) const;

    block_cache::statistics_type statistics() const;

  private:
    struct implementation_type;
    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm::core
