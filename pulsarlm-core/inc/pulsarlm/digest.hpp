#pragma once

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "pulsarlm/eviction_policy.hpp"

namespace pulsarlm {

struct digest {
    std::uint64_t hi;
    std::uint64_t lo;

    friend bool operator==(const digest& a, const digest& b) noexcept = default;
};

struct digest_hash {
    std::size_t operator()(const digest& d) const noexcept {
        return d.lo;
    }
};

digest make_digest(std::span<const std::byte> seed) noexcept;
digest make_digest(const digest& parent, std::span<const std::int64_t> tokens) noexcept;

// The digest of each full page of tokens, chained from parent.
std::vector<digest>
make_page_digests(const digest& parent, std::span<const std::int64_t> tokens, std::size_t page_size);

/*!
 * @brief The digest of an engine, from which make_root_digest makes the root digest of each request.
 *
 * The engine digest covers everything that changes the content of a block without changing the layout id of the block.
 * The seed is digest_function() and model_hash, each as its length in 8 little-endian bytes followed by its bytes,
 * then page_size in 8 little-endian bytes, then the name of dtype as its length in 8 little-endian bytes followed by
 * its bytes.
 *
 * @param model_hash A hash of the files of the model, which is different for every model.
 * @param page_size The number of tokens of a page.
 * @param dtype The dtype of the keys and values in the blocks.
 */
digest make_engine_digest(std::string_view model_hash, std::size_t page_size, at::ScalarType dtype);

/*!
 * @brief The root digest of a request, which is the digest that the page chain of the request starts from.
 *
 * A policy that does not evict gives engine_digest itself, so requests that evict nothing find the pages of each
 * other. For a policy that evicts, the seed is engine_digest as hi then lo, the version 1 of the eviction rule,
 * n_sink, n_working, cycle_tokens, mass_tokens or cycle_tokens without a value, max_context_capacity, the bits of
 * eviction_threshold, eviction_warmup, and the bits of attention_mass_decay, each in 8 little-endian bytes.
 *
 * @param engine_digest The result of make_engine_digest for the engine.
 * @pre policy.max_context_capacity is not negative.
 */
digest make_root_digest(const digest& engine_digest, const eviction_policy& policy);

// The hash chosen at build time: "sha256" or "blake3".
constexpr std::string_view digest_function() noexcept {
    return PULSARLM_DIGEST_FUNCTION;
}

}  // namespace pulsarlm
