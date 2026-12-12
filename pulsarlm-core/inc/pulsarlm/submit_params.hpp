#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pulsarlm/digest.hpp"
#include "pulsarlm/eviction_policy.hpp"
#include "pulsarlm/sampling_params.hpp"

namespace pulsarlm {

/*!
 * @brief One request, as a caller passes it to submit.
 */
struct submit_params {
    /*!
     * @brief The digest that the history of the request continues from, which is the last_page_digest of the
     * request_end of an earlier request under the same eviction policy. Without a value, tokens is the whole
     * history of the request.
     */
    std::optional<digest> initial_digest;
    /*!
     * @brief The tokens of the request after initial_digest, at least one.
     */
    std::vector<std::int64_t> tokens;
    sampling_params sampling;
    /*!
     * @brief The largest number of tokens that the request generates. Without a value, the request generates until
     * a stop token or the context window of the engine. With 0, the request computes its tokens and generates
     * nothing.
     */
    std::optional<std::size_t> max_tokens;
    eviction_policy eviction;
};

}  // namespace pulsarlm
