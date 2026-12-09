#include "pulsarlm/digest.hpp"

#include <c10/core/ScalarType.h>

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace pulsarlm {

namespace {

static_assert(
    std::endian::native == std::endian::little,
    "append_u64 writes an integer in the byte order of the host, and the seed of a digest is little-endian"
);

void append_u64(std::vector<std::byte>& seed, std::uint64_t value) {
    auto bytes = std::bit_cast<std::array<std::byte, sizeof(value)>>(value);
    seed.insert(seed.end(), bytes.begin(), bytes.end());
}

void append_string(std::vector<std::byte>& seed, std::string_view value) {
    append_u64(seed, value.size());
    auto bytes = std::as_bytes(std::span(value));
    seed.insert(seed.end(), bytes.begin(), bytes.end());
}

}  // namespace

std::vector<digest>
make_page_digests(const digest& parent, std::span<const std::int64_t> tokens, std::size_t page_size) {
    assert(page_size > 0);
    std::vector<digest> digests;
    digests.reserve(tokens.size() / page_size);
    digest previous = parent;
    for (std::size_t begin = 0; tokens.size() - begin >= page_size; begin += page_size) {
        previous = make_digest(previous, tokens.subspan(begin, page_size));
        digests.push_back(previous);
    }
    return digests;
}

digest make_root_digest(
    std::string_view model_name,
    std::string_view model_hash,
    std::size_t page_size,
    at::ScalarType dtype
) {
    std::vector<std::byte> seed;
    append_string(seed, digest_function());
    append_string(seed, model_name);
    append_string(seed, model_hash);
    append_u64(seed, page_size);
    append_string(seed, c10::toString(dtype));
    return make_digest(seed);
}

}  // namespace pulsarlm
