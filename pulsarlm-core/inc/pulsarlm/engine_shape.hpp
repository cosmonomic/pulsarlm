#pragma once

#include <cstddef>
#include <vector>

namespace pulsarlm {

/*!
 * @brief The sizes that an engine fixes at startup.
 */
struct engine_shape {
    /*!
     * @brief The number of tokens of a page.
     */
    std::size_t page_size;
    /*!
     * @brief The largest number of input tokens of a decode request in one step, which is the number of drafts plus 1.
     */
    std::size_t max_decode_tokens;
    std::size_t max_running_requests;
    /*!
     * @brief The largest number of tokens that a request attends.
     */
    std::size_t max_context_window;
    /*!
     * @brief The largest number of input tokens of all prefill chunks of one step together. A step can contain the
     * prefill chunks of several requests.
     */
    std::size_t max_prefill_tokens;
    /*!
     * @brief The largest number of requests whose eviction cycle ends in one step. 0 for an engine that evicts no
     * page.
     */
    std::size_t max_evicting_requests;
};

/*!
 * @brief The size buckets of the input tokens of a step, in ascending order.
 *
 * The buckets are every power of two and every 1.5 times a power of two below the largest bucket, then the largest
 * bucket, so that the padding of a step is at most one third of its bucket.
 *
 * @pre shape.max_decode_tokens, shape.max_running_requests and shape.max_prefill_tokens are at least 1.
 * @return The buckets. The last bucket is the largest number of input tokens of a step: every running request but one
 * with shape.max_decode_tokens input tokens, and one request with the larger of shape.max_decode_tokens and
 * shape.max_prefill_tokens.
 */
std::vector<std::size_t> make_input_size_buckets(const engine_shape& shape);

}  // namespace pulsarlm
