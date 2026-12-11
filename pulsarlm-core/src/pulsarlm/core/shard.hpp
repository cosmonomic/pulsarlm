#pragma once

#include <c10/core/Device.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <stop_token>
#include <variant>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/block_cache.hpp"
#include "pulsarlm/core/block_manager.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/sampling_params.hpp"

namespace pulsarlm::core {

/*!
 * @brief One step, as the coordinator sends it to every shard.
 *
 * A request that still has tokens to compute before it generates takes its next input_token_counts[i] of those
 * tokens as a prefill chunk. Another request decodes: with shape.draft_slots input tokens it drafts and verifies,
 * and with 1 input token it does not draft.
 */
struct step_plan {
    /*!
     * @brief The request slot of each request of the step, in the order of the requests.
     */
    std::vector<std::uint32_t> request_slot_ids;
    std::vector<std::uint32_t> input_token_counts;
};

/*!
 * @brief What a shard needs to add a request, after the coordinator found the stored state of the request.
 */
struct request_start {
    /*!
     * @brief The tokens of the request after the stored state, which the request computes before it generates.
     */
    std::vector<std::int64_t> tokens;
    sampling_params sampling;
    /*!
     * @brief The largest number of tokens that the request generates.
     */
    std::uint64_t max_generated_tokens;
    /*!
     * @brief The number of tokens that the stored state contains. 0 for a request without a stored state.
     */
    std::uint64_t token_count;
    /*!
     * @brief The RoPE position of the first token after the stored state.
     */
    std::int64_t rope_position;
    /*!
     * @brief The digest of the last page of the stored state, or the root digest of the engine for a request without
     * a stored state.
     */
    digest last_page_digest;
    /*!
     * @brief The keys of the blocks of the stored state, one list for each layout of this shard in the order of
     * block_descriptors(), as block_manager::add_request takes them.
     */
    std::vector<std::vector<block_key>> block_keys;
    /*!
     * @brief The RoPE position of the first token of each block of block_keys. Empty for a recurrent state layout.
     */
    std::vector<std::vector<std::int32_t>> block_rope_positions;
};

struct step_result {
    /*!
     * @brief The tokens that each request of the plan generated in the step, in the order of the requests. Empty for
     * a prefill chunk that does not complete the tokens that its request computes before it generates.
     */
    std::vector<std::vector<std::int64_t>> generated_tokens;
};

/*!
 * @brief Everything of one GPU: the model, the request table, the step graphs and the blocks, on one thread.
 *
 * Every task of the shard runs on loop(), through run_on. The tasks of one shard run in the order in which the
 * coordinator passes them to the loop.
 */
class shard {
  public:
    using request_slot_id_type = std::uint32_t;

    /*!
     * @brief Starts the thread of the shard, builds the modules on that thread, and captures the step graphs.
     * Returns when the shard can take tasks.
     *
     * The shards of an engine with more than one GPU capture collectives, so their constructors run at the same
     * time, each on its own thread.
     *
     * @param make_modules Builds the modules of this GPU. The shard calls it once, on its own thread.
     * @param comm The member of this GPU in the group of the GPUs of the engine.
     * @param stop_tokens The tokens after which a request accepts no more draft tokens.
     * @param block_capacity_bytes The largest amount of device memory that all blocks together can take.
     * @param store The block store of the engine, which every thread can call.
     * @pre store outlives the shard.
     * @throws std::invalid_argument When check_block_descriptors is false for the layouts of the modules.
     * @throws std::runtime_error When the driver cannot reserve the block memory or the capture of a graph fails.
     */
    shard(
        at::Device device,
        std::move_only_function<model_modules()> make_modules,
        communicator&& comm,
        const engine_shape& shape,
        std::span<const std::int64_t> stop_tokens,
        std::size_t block_capacity_bytes,
        block_store& store,
        retry_policy store_retry_policy
    );
    shard(const shard&) = delete;
    shard& operator=(const shard&) = delete;

    /*!
     * @brief Stops the thread.
     * @pre No task of the shard is incomplete.
     */
    ~shard();

    event_loop& loop() noexcept;

    /*!
     * @return The descriptors of the block layouts of this GPU, of the model followed by the draft model.
     */
    std::span<const block_descriptor> block_descriptors() const noexcept;

    /*!
     * @brief Adds a request to a free request slot: makes the blocks of its stored state present, and writes its
     * row of the request table.
     *
     * @param lease The lease of the request in the store.
     * @param cancellation The cancellation of the request, which every read and write of the store for the request
     * receives.
     * @pre No request has the request slot, and request_slot_id is less than shape.max_running_requests.
     * @pre start.tokens is not empty, and start.token_count is a multiple of shape.page_size.
     * @pre lease stays alive until remove_request for the request slot completed.
     * @return Nothing, or the error of block_manager::add_request. After an error the request slot is free.
     */
    task<std::expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
    add_request(
        request_slot_id_type request_slot_id,
        request_start start,
        const block_store::lease& lease,
        std::stop_token cancellation
    );

    /*!
     * @brief Runs one step and completes when the generated tokens are on the host.
     *
     * @pre The plan has at least one request, every request has at least one input token, and the input tokens of
     * the plan fit the largest size bucket of the shape.
     * @pre The input token count of a prefill chunk is at most the number of tokens that its request still computes
     * before it generates. The input token count of a decoding request is 1 or shape.draft_slots, and the request
     * can still generate a token.
     * @pre No request of the plan is in another step that has not completed.
     * @return The generated tokens, or the error of the first failed allocation. After an error the step did not
     * run, and the shard is as before the call.
     */
    task<std::expected<step_result, block_manager::allocation_error>> step(step_plan plan);

    /*!
     * @brief Writes the blocks of the request that have a key and are not in the store yet.
     *
     * @pre No step with the request has not completed.
     * @return The keys of the blocks of the complete pages of the request, one list for each layout in the order of
     * block_descriptors(), as request_start::block_keys takes them, or the error of the store.
     */
    task<std::expected<std::vector<std::vector<block_key>>, block_store::block_store_io_error>>
    store_blocks(request_slot_id_type request_slot_id);

    /*!
     * @brief Releases the blocks of the request and frees its request slot.
     * @pre No task of the shard for the request is incomplete.
     */
    task<void> remove_request(request_slot_id_type request_slot_id);

    /*!
     * @brief The statistics of the block cache of this GPU.
     * @pre The call runs on loop().
     */
    block_cache::statistics_type statistics() const;

  private:
    struct implementation_type;
    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm::core
