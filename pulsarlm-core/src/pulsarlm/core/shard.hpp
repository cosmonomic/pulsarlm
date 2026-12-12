#pragma once

#include <c10/core/Device.h>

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
#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/block_cache.hpp"
#include "pulsarlm/core/block_manager.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/eviction_policy.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/sampling_params.hpp"
#include "pulsarlm/state_record.hpp"

namespace pulsarlm::core {

/*!
 * @brief One step, as the coordinator sends it to every shard.
 *
 * A request that still has tokens to compute before it generates takes its next input_token_counts[i] of those
 * tokens as a prefill chunk. Another request decodes: with shape.max_decode_tokens input tokens it drafts and verifies,
 * and with 1 input token it does not draft.
 */
struct step_params {
    /*!
     * @brief The request slot of each request of the step, in the order of the requests.
     */
    std::vector<std::uint32_t> request_slots;
    std::vector<std::uint32_t> input_token_counts;
};

/*!
 * @brief The parameters of shard::add_request that describe the request, after the coordinator found the stored
 * state of the request.
 */
struct add_request_params {
    /*!
     * @brief The tokens of the request after the stored state, which the request computes before it generates.
     */
    std::vector<std::int64_t> tokens;
    sampling_params sampling;
    /*!
     * @brief The largest number of tokens that the request generates.
     */
    std::uint64_t max_generated_tokens;
    eviction_policy eviction;
    /*!
     * @brief The digest of the last page of the stored state, or the root digest of the request for a request without
     * a stored state.
     */
    digest last_page_digest;
    /*!
     * @brief The stored state of the request for this shard: one layout_state for each layout of the shard in the
     * order of block_descriptors(). The layout_state of a recurrent state layout has the page digest of the state
     * at the end of the latest complete page, or no page digest. The layout_state of a sliding window layout has
     * the complete pages that end after the token count minus the window, which are consecutive. The eviction state
     * of a kv layout has the query
     * heads of this GPU. A request without a stored state has the token count 0, the RoPE position 0 and no page
     * digest.
     */
    state_record state;
};

struct step_output {
    /*!
     * @brief The tokens that each request of the step generated, in the order of the requests. Empty for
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
     * @brief Adds a request in a request slot that no request has: makes the blocks of its stored state present, and
     * writes the request slot of the request in the request table.
     *
     * @param lease The lease of the request in the store.
     * @param cancellation The cancellation of the request, which every read and write of the store for the request
     * receives.
     * @pre No request has the request slot request_slot, and request_slot is less than shape.max_running_requests.
     * @pre params.tokens is not empty, and params.state.token_count is a multiple of shape.page_size.
     * @pre params.eviction is a policy that the engine accepts: cycle_tokens is a multiple of shape.page_size,
     * n_working is at least cycle_tokens and at least the window of every sliding window layout, and
     * max_context_capacity is not negative, is at most shape.max_context_window, and is 0 or at least n_sink plus
     * n_working plus cycle_tokens. A policy that evicts needs shape.max_evicting_requests above 0.
     * @pre params.state.token_count is a multiple of params.eviction.cycle_tokens when the policy evicts.
     * @pre lease stays alive until remove_request for request_slot completed.
     * @return Nothing, or the error of block_manager::add_request. After an error no request has the request
     * slot request_slot.
     */
    task<std::expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
    add_request(
        std::uint32_t request_slot,
        add_request_params params,
        const block_store::lease& lease,
        std::stop_token cancellation
    );

    /*!
     * @brief Runs one step and completes when the generated tokens are on the host.
     *
     * @pre The step has at least one request, every request has at least one input token, and the input tokens of
     * the step fit the largest size bucket of the shape.
     * @pre The input token count of a prefill chunk is at most the number of tokens that its request still computes
     * before it generates, without the input tokens of its steps that have not completed. The input token count of a
     * decoding request is 1 or shape.max_decode_tokens, and the request can still generate a token when each of its
     * steps that have not completed generates as many tokens as the step has input tokens of the request.
     * @pre A request can be in several steps that have not completed. The largest number of computed tokens of a
     * request is its number of computed tokens when each of its steps that have not completed keeps all of its
     * input tokens. A request whose largest number of computed tokens plus shape.max_decode_tokens is at or after
     * its next cycle end is in no other step that has not completed, and no task of store_blocks is in progress for
     * the request. A request in a step that has not completed and whose last input token is directly before a cycle
     * end is in no further step. The input tokens of a request in its steps that have not completed, with this step, are at most
     * the larger of shape.max_decode_tokens and shape.max_prefill_tokens.
     * @pre No request of the step has an input token after the next cycle end of the request. A decoding request
     * has 1 input token when its number of computed tokens plus shape.max_decode_tokens is at or after its next cycle
     * end. At most shape.max_evicting_requests requests of the step have their last input token directly before
     * a cycle end. The cycle ends of a request are the multiples of cycle_tokens of its policy in its history, for
     * a policy that evicts.
     * @return The generated tokens, or the error of the first failed allocation. After an error the step did not
     * run, and the shard is as before the call.
     */
    task<std::expected<step_output, block_manager::allocation_error>> step(step_params params);

    /*!
     * @brief Writes the blocks of the request that have a key and are not in the store yet, and returns the state
     * of the request for this shard that the coordinator can store.
     *
     * The state of a request whose policy evicts is the state at its last cycle end, after the eviction. The state
     * of another request is the state at the end of its latest complete page.
     *
     * @pre No step with the request has not completed.
     * @return The state in the form of add_request_params::state, or nothing when the request has no such state
     * that is later than the state it started with, or the error of the store.
     */
    task<std::expected<std::optional<state_record>, block_store::block_store_io_error>>
    store_blocks(std::uint32_t request_slot);

    /*!
     * @brief Releases the blocks of the request. Afterwards no request has the request slot request_slot.
     * @pre No task of the shard for the request is incomplete.
     */
    task<void> remove_request(std::uint32_t request_slot);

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
