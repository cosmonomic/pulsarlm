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
#include <thread>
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
 * @brief One step, as the scheduler sends it to every shard.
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
 * @brief The parameters of shard::add_request that describe the request, after the scheduler found the stored
 * state of the request.
 */
struct add_request_params {
    /*!
     * @brief The tokens of the request after the stored state. The request computes them before it generates,
     * without the tokens of the pages that the request reuses from hot blocks.
     */
    std::vector<std::int64_t> tokens;
    /*!
     * @brief The sampling of the request, with a seed.
     */
    sampling_params sampling;
    /*!
     * @brief The largest number of tokens that the request generates, at least 1 and at most 2^63 - 1.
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
     * of a kv layout has the query heads of this GPU. A request without a stored state has the token count 0, the
     * RoPE position 0, no tail token and no page digest.
     */
    state_record state;
};

struct step_output {
    /*!
     * @brief The tokens that each request of the step generated, in the order of the requests. Empty for
     * a prefill chunk that does not complete the tokens that its request computes before it generates, and for
     * a request that generated a stop token in an earlier step.
     */
    std::vector<std::vector<std::int64_t>> generated_tokens;
};

class shard_state;

/*!
 * @brief Everything of one GPU: the model, the request table, the step graphs and the blocks, on one thread.
 *
 * Every task of the shard runs on loop(), through run_on. The tasks of one shard run in the order in which the
 * scheduler passes them to the loop.
 *
 * The cycle ends of a request are the multiples of cycle_tokens of its policy in its history, for every policy.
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
     * @param stop_tokens The tokens that end a request. A stop token that a request generates is the last token of
     * its step, and a later step leaves the request as it is and generates no token for the request.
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
     * @brief Adds a request in a request slot that no request has. The call makes the blocks of the stored state of
     * the request present, and takes the hot blocks of the pages after the stored state that the request can
     * reuse.
     *
     * The request can reuse a complete page of params.tokens directly after the stored state and after the earlier
     * such pages, when at least one token of params.tokens follows the page. For a policy that evicts, the page
     * also ends before the next cycle end after the stored state. For a policy with an eviction_threshold above 0,
     * the page also ends at or before the start of the mass window of that cycle.
     *
     * @param lease The lease of the request in the store.
     * @param cancellation The cancellation of the request, which every read and write of the store for the request
     * receives.
     * @pre No request has the request slot request_slot, and request_slot is less than shape.max_running_requests.
     * @pre params.tokens is not empty, params.sampling.seed has a value, and params.state.token_count is a multiple
     * of shape.page_size.
     * @pre The first tokens of params.tokens are the tail tokens of params.state.
     * @pre params.eviction is a policy that the engine accepts: cycle_tokens is a multiple of shape.page_size,
     * n_working is at least cycle_tokens and at least the window of every sliding window layout, and
     * max_context_capacity is not negative, is at most shape.max_context_window, and is 0 or at least n_sink plus
     * n_working plus cycle_tokens.
     * @pre lease stays alive until remove_request for request_slot completed.
     * @return The numbers of pages after the stored state at which this shard can start the request, in ascending
     * order and with 0 first. Or the error of block_manager::add_request, after which no request has the request
     * slot request_slot.
     */
    task<std::expected<
        std::vector<std::uint32_t>,
        std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
    add_request(
        std::uint32_t request_slot,
        add_request_params params,
        const block_store::lease& lease,
        std::stop_token cancellation
    );

    /*!
     * @brief Starts a request at hot_page_count pages after its stored state. The call releases the hot blocks of
     * the later pages, and writes the request slot of the request in the request table. Afterwards the request can
     * be in a step.
     *
     * @pre add_request for request_slot returned a list that contains hot_page_count, and neither start_request
     * nor remove_request was called for request_slot since.
     */
    task<void> start_request(std::uint32_t request_slot, std::uint32_t hot_page_count);

    /*!
     * @brief Gives each request of the step the blocks that the step can need.
     *
     * A request that receives its blocks keeps them when the step does not run with the request. The blocks are
     * then the blocks of the next pages of the request.
     *
     * @pre The step has at least one request, every request has at least one input token, and the input tokens of
     * the step fit the largest size bucket of the shape.
     * @pre start_request completed for every request of the step, and no task of store_blocks is in progress for
     * a request of the step.
     * @pre The input token count of a prefill chunk is at most the number of tokens that its request still computes
     * before it generates, without the input tokens of its steps that have not completed. The input token count of a
     * decoding request is 1 or shape.max_decode_tokens, and the request can still generate a token when each of its
     * steps that have not completed generates as many tokens as the step has input tokens of the request.
     * @pre A request can be in several steps that have not completed. The largest number of computed tokens of a
     * request is its number of computed tokens when each of its steps that have not completed keeps all of its
     * input tokens. A request whose largest number of computed tokens plus shape.max_decode_tokens is at or after
     * its next cycle end is in no other step that has not completed. A request in a step that has not completed
     * and whose last input token is directly before a cycle end is in no further step. The input tokens of a
     * request in its steps that have not completed, with this step, are at most the larger of
     * shape.max_decode_tokens and shape.max_prefill_tokens.
     * @pre No request of the step has an input token after the next cycle end of the request. A decoding request
     * has 1 input token when its number of computed tokens plus shape.max_decode_tokens is at or after its next cycle
     * end.
     * @pre No input token of the step has a RoPE position at or after shape.max_context_window.
     * @pre No request of the step has generated a stop token in a step that has completed.
     * @pre The next task of the shard for a step is step with params of this call.
     * @return The request slots of the requests that did not receive their blocks, in the order of the requests.
     * Such a request has no new block.
     */
    task<std::vector<std::uint32_t>> prepare(step_params params);

    /*!
     * @brief Runs one step and completes when the generated tokens are on the host.
     *
     * @param params The params of the preceding call of prepare, without any number of its requests.
     * @pre No request of params is a request that the preceding call of prepare returned.
     * @return The generated tokens. Empty for params without a request, and the shard then runs no graph.
     */
    task<step_output> step(step_params params);

    /*!
     * @brief Writes the blocks of the request that have a key and are not in the store yet, and returns the state
     * of the request for this shard at its latest complete page.
     *
     * The state of a request at a cycle end is the state after the eviction of that cycle end, without a tail
     * token. The state of a request after its latest complete page has the tokens after that page as its tail
     * tokens when the state has an eviction state.
     *
     * @pre start_request completed for request_slot, and no step with the request has not completed.
     * @return The state in the form of add_request_params::state, or nothing when the request has no complete page
     * after the state that it started with and after the last state that store_blocks returned, or the error of
     * the store.
     */
    task<std::expected<std::optional<state_record>, block_store::block_store_io_error>>
    store_blocks(std::uint32_t request_slot);

    /*!
     * @brief Releases the blocks of the request. Afterwards no request has the request slot request_slot.
     * @pre add_request returned a list for request_slot, and no task of the shard for the request is incomplete.
     */
    task<void> remove_request(std::uint32_t request_slot);

    /*!
     * @brief The statistics of the block cache of this GPU.
     * @pre The call runs on loop().
     */
    block_cache::statistics_type statistics() const;

  private:
    event_loop shard_loop;
    std::thread shard_thread;
    std::unique_ptr<shard_state> state;
};

}  // namespace pulsarlm::core
