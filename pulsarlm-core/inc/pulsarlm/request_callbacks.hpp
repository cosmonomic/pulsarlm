#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "pulsarlm/digest.hpp"

namespace pulsarlm {

/*!
 * @brief What one step did for one request.
 */
struct step_statistics {
    /*!
     * @brief The number of input tokens of the request that the step computed and kept.
     */
    std::size_t computed_token_count;
    /*!
     * @brief The number of draft tokens of the request that the step verified.
     */
    std::size_t drafted_token_count;
    /*!
     * @brief The number of those draft tokens that the step accepted and kept as input tokens of the request.
     */
    std::size_t accepted_draft_count;
    /*!
     * @brief The time from the call of the step to its output on the host.
     */
    std::chrono::steady_clock::duration step_duration;
};

/*!
 * @brief What a request did from its submission to its end.
 */
struct request_statistics {
    /*!
     * @brief The number of tokens in the params of the request plus the number of tokens that the request
     * generated.
     */
    std::size_t total_token_count;
    /*!
     * @brief The number of tokens of the request that the request did not compute, because a stored state or hot
     * blocks contain them.
     */
    std::size_t cached_token_count;
    /*!
     * @brief The number of tokens of cached_token_count that the request took from hot blocks after its stored
     * state.
     */
    std::size_t hot_token_count;
    std::size_t drafted_token_count;
    std::size_t accepted_draft_count;
    /*!
     * @brief The sum of the step_duration of every step of the request.
     */
    std::chrono::steady_clock::duration step_duration;
    /*!
     * @brief The number of times that the engine removed the request from its GPUs for lack of blocks and started
     * the request again later.
     */
    std::size_t preemption_count;
    /*!
     * @brief The number of tokens that the request computed again after those removals.
     */
    std::size_t recomputed_token_count;
};

enum class request_error {
    /*!
     * @brief The store has no state at the initial_digest of the request, or the tokens of the request differ from
     * the tail tokens of that state. The caller can submit the request again from an earlier digest with more
     * tokens.
     */
    missing_state,
    /*!
     * @brief The bytes of the stored state of the request are not a state record that this build reads, or the
     * record does not fit the block layouts of the model.
     */
    invalid_state,
    /*!
     * @brief The blocks of the request alone do not fit the block memory of a GPU.
     */
    oom,
    /*!
     * @brief The request starts from an initial_digest, and its stored state and its tokens together do not fit
     * the context window of the engine.
     */
    context_exceeded,
    cancelled,
    /*!
     * @brief A read or a write of the store for the request failed after its retries.
     */
    store_error,
};

/*!
 * @brief What a caller needs to continue the history of a request that ended without an error.
 */
struct request_end {
    /*!
     * @brief The digest of the latest complete page of the history of the request. The store has a state of the
     * request at this page. The root digest of the request for a request without a complete page.
     */
    digest last_page_digest;
    /*!
     * @brief The number of tokens after that page, counted from the end of the tokens in the params of the request
     * followed by the tokens that the request generated. A request that continues the history passes
     * last_page_digest as its initial_digest, and those tokens followed by its new tokens.
     */
    std::size_t tail_token_count;
};

/*!
 * @brief The output of one request. The scheduler calls every function from its own thread, one call at a time.
 * A function does not block.
 */
class request_callbacks {
  public:
    virtual ~request_callbacks() = default;

    /*!
     * @brief Called once for each step of the request whose output counts, in the order of the steps.
     * @param tokens The tokens that the request generated in the step, in their order. Empty for a prefill chunk
     * that does not complete the tokens that the request computes before it generates.
     */
    virtual void on_step(std::span<const std::int64_t> tokens, const step_statistics& statistics) noexcept = 0;

    /*!
     * @brief Called once, as the last call.
     * @param result The end of a request that ended by a stop token, by its token limit or by the context window
     * of the engine, or the error of the request.
     */
    virtual void
    on_end(std::expected<request_end, request_error> result, const request_statistics& statistics) noexcept = 0;
};

}  // namespace pulsarlm
