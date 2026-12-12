#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>

#include "pulsarlm/block_store.hpp"
#include "pulsarlm/core/shard.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/request_callbacks.hpp"
#include "pulsarlm/submit_params.hpp"

namespace pulsarlm::core {

/*!
 * @brief What make_step_params reads of one running request.
 */
struct request_progress {
    std::uint32_t request_slot;
    /*!
     * @brief The largest number of tokens that the request can have computed, which is the number when each of its
     * steps that have not completed keeps all of its input tokens.
     */
    std::uint64_t history_position_bound;
    /*!
     * @brief The largest RoPE position that the next input token of the request can have, by the same rule.
     */
    std::uint64_t rope_position_bound;
    /*!
     * @brief The history position at which the request starts to generate.
     */
    std::uint64_t prefill_end_position;
    /*!
     * @brief The largest number of tokens that the request generates.
     */
    std::uint64_t max_generated_tokens;
    /*!
     * @brief The number of tokens of one cycle of the request. The cycle ends of the request are the multiples of
     * cycle_tokens in its history.
     */
    std::uint64_t cycle_tokens;
    /*!
     * @brief The number of steps with the request that have not completed.
     */
    std::uint32_t unfinished_step_count;
    /*!
     * @brief The number of input tokens of the request in those steps.
     */
    std::uint64_t unfinished_input_token_count;
};

/*!
 * @brief Makes the params of the next step.
 *
 * Every request of requests takes part in the step when the preconditions of shard::prepare allow the request at
 * least one input token. A request at or after its prefill_end_position decodes, with shape.max_decode_tokens input
 * tokens when the preconditions allow that number, and with 1 input token otherwise. Another request takes a
 * prefill chunk. The prefill chunks of the step have at most shape.max_prefill_tokens input tokens together. The
 * requests receive those tokens in the order of requests, each as many as the preconditions and the rest of
 * shape.max_prefill_tokens allow.
 *
 * A request that has generated max_generated_tokens tokens at its history_position_bound takes no part, and neither
 * does a request whose rope_position_bound is at shape.max_context_window.
 *
 * @param requests The running requests that can be in a step, in the order in which they receive the prefill tokens
 * of the step.
 * @pre No request slot is in requests twice.
 * @return The params of the step, with the decoding requests before the prefill chunks, each group in the order of
 * requests. The params have no request when no request can take part.
 */
step_params make_step_params(std::span<const request_progress> requests, const engine_shape& shape);

/*!
 * @brief Runs the requests of the engine on its shards: the waiting requests, the start and the end of each
 * request, the steps, and the states in the store. The scheduler has its own thread.
 */
class scheduler {
  public:
    /*!
     * @brief Starts the thread of the scheduler.
     *
     * @param shards The shards of the engine in the order of the ranks of their GPUs.
     * @param store The block store of the engine, which every thread can call.
     * @param engine_digest The result of make_engine_digest for the model of the shards.
     * @param stop_tokens The tokens that end a request when the request generates one of them.
     * @param vocab_size The number of tokens of the model.
     * @param max_unfinished_steps The largest number of steps whose output the scheduler has not applied.
     * @param store_retry_policy The retry policy of every call of find_state and write_state.
     * @pre shards is not empty, every shard has the shape shape, and shards and store outlive the scheduler.
     * @pre max_unfinished_steps is at least 1.
     */
    scheduler(
        std::span<shard> shards,
        block_store& store,
        const engine_shape& shape,
        const digest& engine_digest,
        std::span<const std::int64_t> stop_tokens,
        std::size_t vocab_size,
        std::size_t max_unfinished_steps,
        retry_policy store_retry_policy
    );
    scheduler(const scheduler&) = delete;
    scheduler& operator=(const scheduler&) = delete;

    /*!
     * @brief Stops the thread.
     * @pre No request is waiting or running.
     */
    ~scheduler();

    /*!
     * @brief Adds a request. The request waits while shape.max_running_requests requests are running, and the
     * waiting requests start in the order of their calls of submit. Any thread can call the function.
     *
     * The engine accepts params when tokens is not empty, every token is at least 0 and less than vocab_size,
     * eviction is a policy that the engine accepts after a negative max_context_capacity became
     * shape.max_context_window, and, for params without an initial_digest and a policy without a
     * max_context_capacity, tokens has fewer than shape.max_context_window tokens.
     *
     * @param callbacks The output of the request. The scheduler calls on_end once for every request that submit
     * accepted.
     * @param cancellation Ends the request with request_error::cancelled when the caller requests a stop.
     * @throws std::invalid_argument When the engine does not accept params.
     */
    void submit(submit_params params, std::unique_ptr<request_callbacks>&& callbacks, std::stop_token cancellation);
};

}  // namespace pulsarlm::core
