#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "pulsarlm/block_store.hpp"
#include "pulsarlm/core/shard.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/request_callbacks.hpp"
#include "pulsarlm/state_record.hpp"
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
     * @pre shards is not empty, no element of shards is null, every shard has the shape shape, and the elements of
     * shards, the shards and store outlive the scheduler.
     * @pre max_unfinished_steps is at least 1.
     * @pre stop_tokens are the stop tokens of every shard of shards.
     */
    scheduler(
        std::span<const std::unique_ptr<shard>> shards,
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

  private:
    enum class request_phase {
        waiting,
        starting,
        running,
        /*!
         * @brief The request takes part in no plan, and the scheduler removes the request from the shards before
         * on_end.
         */
        ending,
        /*!
         * @brief The request takes part in no plan, and the scheduler removes the request from the shards before the
         * request waits again.
         */
        preempting,
    };

    /*!
     * @brief The stored state that a request starts from, the number of tokens of request_record::tokens that the
     * state contains, and the digest of the last page of the state.
     */
    using start_state_type = std::tuple<state_record, std::size_t, digest>;
    using store_result_type = std::expected<std::optional<state_record>, block_store::block_store_io_error>;

    /*!
     * @brief A request from submit until on_end.
     *
     * The tokens of a request are its submitted tokens followed by the tokens that on_step delivered. A position in
     * the tokens of the request plus history_offset is a position in the history of the request.
     */
    struct request_record {
        std::uint64_t request_id;
        std::optional<digest> initial_digest;
        digest root_digest;
        std::vector<std::int64_t> tokens;
        std::size_t submitted_token_count;
        sampling_params sampling;
        eviction_policy eviction;
        /*!
         * @brief The largest number of tokens that the request generates from submit to on_end, with the token
         * that a request with max_tokens 0 generates and does not deliver.
         */
        std::uint64_t max_generated_tokens;
        std::uint64_t generated_token_count;
        bool delivers_tokens;
        std::unique_ptr<request_callbacks> callbacks;
        std::stop_source cancellation;
        std::optional<std::stop_callback<std::function<void()>>> caller_cancellation;
        request_phase phase;
        /*!
         * @brief The error that ends the request, or nothing for a request that ends without an error.
         */
        std::optional<request_error> error;
        /*!
         * @brief The value of scheduler::slot_release_count when the latest attempt to start the request or the
         * latest preemption of the request began.
         */
        std::uint64_t attempt_release_count;
        /*!
         * @brief For a waiting request whose start failed for lack of blocks or that was preempted, the value of
         * scheduler::slot_release_count that the count must exceed before the request starts again, unless no
         * request has a request slot. Nothing for a request that has not tried to start.
         */
        std::optional<std::uint64_t> retry_release_count;
        std::optional<std::uint32_t> request_slot;
        std::optional<block_store::lease> lease;
        /*!
         * @brief The order of the latest start of the request among the starts of all requests.
         */
        std::uint64_t start_number;
        std::uint64_t history_offset;
        /*!
         * @brief The history position after the steps whose output the scheduler has applied.
         */
        std::uint64_t history_position;
        /*!
         * @brief The RoPE position of the next input token after the steps whose output the scheduler has applied.
         */
        std::uint64_t rope_position;
        std::uint64_t prefill_end_position;
        /*!
         * @brief The largest number of tokens that the request generates after its latest start.
         */
        std::uint64_t start_max_generated_tokens;
        std::uint32_t unfinished_step_count;
        std::uint64_t unfinished_input_token_count;
        /*!
         * @brief The number of the latest step whose prepare had the request.
         */
        std::optional<std::uint64_t> last_step_number;
        /*!
         * @brief Whether store_blocks for a cycle end of the request runs on the shards.
         */
        bool stores_blocks;
        /*!
         * @brief The store_blocks and write_state of the latest cycle end of the request.
         */
        std::optional<shared_task<void>> state_store;
        /*!
         * @brief The position in the tokens of the request that this->digested_page_digest ends at, a multiple of
         * the page size.
         */
        std::size_t digested_token_count;
        digest digested_page_digest;
        /*!
         * @brief The position in the tokens of the request up to which the request had computed its tokens before
         * its latest preemption.
         */
        std::size_t recomputed_token_end;
        bool started;
        request_statistics statistics;
    };

    std::span<const std::unique_ptr<shard>> shards;
    /*!
     * @brief The block descriptors of each shard, in the order of the shards.
     */
    std::vector<std::vector<block_descriptor>> shard_descriptors;
    block_store& store;
    engine_shape shape;
    digest engine_digest;
    std::vector<std::int64_t> stop_tokens;
    std::size_t vocab_size;
    retry_policy store_retry_policy;
    std::unordered_map<std::uint64_t, std::unique_ptr<request_record>> requests;
    std::deque<std::uint64_t> waiting_requests;
    /*!
     * @brief The request id of the request in each request slot.
     */
    std::vector<std::optional<std::uint64_t>> request_slots;
    std::uint64_t next_request_id;
    std::uint64_t next_start_number;
    /*!
     * @brief The number of times that a request released its request slot.
     */
    std::uint64_t slot_release_count;
    semaphore step_permits;
    /*!
     * @brief An event for each step whose output the scheduler has not applied, by step number. The scheduler sets
     * the event when the output of the step is applied.
     */
    std::map<std::uint64_t, event> unfinished_steps;
    std::uint64_t next_step_number;
    /*!
     * @brief The event that the step loop awaits while it has no step to make.
     */
    std::optional<event> change;
    /*!
     * @brief The number of steps with at least one request whose output the scheduler has not applied.
     */
    std::uint32_t unfinished_served_step_count;
    bool runs_steps;
    /*!
     * @brief The request slot from which the next plan starts to give prefill tokens.
     */
    std::uint32_t rotation_start;
    event_loop loop;
    std::thread thread;

    request_record* find_request(std::uint64_t request_id);
    request_record& slot_request(std::uint32_t request_slot);
    bool has_running_request() const;
    void notify_change();
    task<void> wait_for_change();
    void ensure_step_loop();
    void serve_waiting_requests();
    std::optional<std::uint32_t> free_request_slot() const;
    void release_request_slot(request_record& request);
    request_error store_failure(const request_record& request) const;
    digest page_digest_at(request_record& request, std::size_t token_count);
    request_end make_request_end(request_record& request);
    std::vector<request_progress> make_progress() const;
    void end_request(request_record& request, std::optional<request_error> error);
    void end_waiting_request(std::uint64_t request_id, request_error error);
    void end_starting_request(request_record& request, request_error error);
    void preempt_latest_request();

    task<void>
    accept_request(submit_params params, std::unique_ptr<request_callbacks> callbacks, std::stop_token cancellation);
    task<void> cancel_request(std::uint64_t request_id);
    task<void> start_request(std::uint64_t request_id);
    task<std::expected<std::optional<start_state_type>, request_error>> find_start_state(request_record& request);
    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, request_error>>
    find_state(request_record& request, std::span<const digest> page_digests);
    task<void> remove_from_shards(std::uint32_t request_slot, std::vector<bool> holding_shards);
    task<void> run_steps();
    task<void> apply_step(
        std::uint64_t step_number,
        step_params params,
        std::chrono::steady_clock::time_point step_start,
        std::vector<external_task<step_output>> outputs
    );
    void apply_request_output(
        request_record& request,
        std::uint32_t input_token_count,
        std::span<const std::int64_t> generated_tokens,
        std::chrono::steady_clock::duration step_duration
    );
    task<void> wait_for_request_steps(request_record& request);
    task<std::expected<std::optional<std::vector<state_record>>, request_error>>
    store_blocks_on_shards(request_record& request);
    task<std::optional<request_error>> write_state(request_record& request, std::span<const state_record> states);
    task<void> store_cycle_end_state(std::uint64_t request_id, std::optional<shared_task<void>> previous_store);
    task<void> finish_request(std::uint64_t request_id);
    task<void> preempt_request(std::uint64_t request_id);
};

}  // namespace pulsarlm::core
