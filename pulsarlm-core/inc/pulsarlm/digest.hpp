#pragma once

#include <c10/core/ScalarType.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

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
 * @brief The digest that the page chains of an engine start from.
 *
 * The root digest covers everything that changes the content of a block without changing the layout id of the block.
 * The seed is digest_function(), model_name and model_hash, each as its length in 8 little-endian bytes followed by
 * its bytes, then page_size in 8 little-endian bytes, then the name of dtype as its length in 8 little-endian bytes
 * followed by its bytes.
 *
 * @param model_name The name of the model.
 * @param model_hash The version of the files of the model.
 * @param page_size The number of tokens of a page.
 * @param dtype The dtype of the keys and values in the blocks.
 */
digest
make_root_digest(std::string_view model_name, std::string_view model_hash, std::size_t page_size, at::ScalarType dtype);

// The hash chosen at build time: "sha256" or "blake3".
constexpr std::string_view digest_function() noexcept {
    return PULSARLM_DIGEST_FUNCTION;
}

}  // namespace pulsarlm
