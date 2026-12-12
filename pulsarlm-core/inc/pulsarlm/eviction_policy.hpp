#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace pulsarlm {

/*!
 * @brief How one request evicts pages, with its counts in tokens.
 *
 * The cycle ends of a request are the multiples of cycle_tokens in its history. At a cycle end, each KV head evicts
 * the pages whose score is below the score at eviction_threshold among the scores that the head has sampled, and
 * the request then evicts its oldest pages until it fits max_context_capacity at the next cycle end. No page of the
 * first n_sink tokens and of the last n_working tokens before the cycle end leaves. The request has at most
 * max_context_capacity tokens at any time.
 *
 * A policy evicts when eviction_threshold is above 0 or max_context_capacity is above 0. The engine accepts a policy
 * when cycle_tokens is a positive multiple of the page size, mass_tokens is at least 1 and at most cycle_tokens,
 * n_working is at least cycle_tokens and at least the window of every sliding window layer of the model,
 * eviction_threshold is at least 0 and at most 1, attention_mass_decay is above 0 and at most 1, and
 * max_context_capacity is 0, or at least n_sink plus n_working plus cycle_tokens and at most the context window of
 * the engine.
 */
struct eviction_policy {
    std::size_t n_sink;
    std::size_t n_working;
    std::size_t cycle_tokens;
    /*!
     * @brief The number of tokens at the end of each cycle whose attention adds to the mass of the pages, or
     * cycle_tokens without a value.
     */
    std::optional<std::size_t> mass_tokens;
    /*!
     * @brief The largest number of tokens of the request, rounded up to whole pages, or 0 for a request that evicts
     * no page by its age. A negative value in the params of submit stands for the context window of the engine.
     */
    std::int64_t max_context_capacity;
    /*!
     * @brief The share of the sampled page scores below which a KV head evicts a page, or 0 for a request that
     * evicts no page by its score.
     */
    double eviction_threshold;
    /*!
     * @brief The number of cycles whose pages a KV head samples before it samples scores, and again before it
     * evicts by score.
     */
    std::size_t eviction_warmup;
    /*!
     * @brief The rate per token at which the mass of a page decays.
     */
    double attention_mass_decay;
};

}  // namespace pulsarlm
