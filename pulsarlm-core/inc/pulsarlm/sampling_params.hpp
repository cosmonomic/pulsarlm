#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace pulsarlm {

/*!
 * @brief How a request draws each token that it generates.
 *
 * A token passes top_k when top_k is 0 or the token is among the top_k most probable tokens. A token passes top_p
 * when top_p is outside (0, 1) or the probability of the tokens ranked above the token is at most top_p. The request
 * draws among the tokens that pass both.
 */
struct sampling_params {
    /*!
     * @brief The temperature of the distribution. With a value of 0 or below, the request takes the most probable
     * token.
     */
    double temperature;
    double top_p;
    std::size_t top_k;
    /*!
     * @brief The seed of the random numbers of the request. Without a value in the params of submit, the engine
     * chooses a seed.
     */
    std::optional<std::uint64_t> seed;
};

}  // namespace pulsarlm
