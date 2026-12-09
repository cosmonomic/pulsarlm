#include "pulsarlm/digest.hpp"

#undef CHECK
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace {

using pulsarlm::digest;

const digest parent{.hi = 1, .lo = 2};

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

TEST_CASE("page digests chain each full page from the one before it") {
    std::vector<std::int64_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::span<const std::int64_t> all(tokens);

    std::vector<digest> digests = pulsarlm::make_page_digests(parent, all, 4);

    digest first = pulsarlm::make_digest(parent, all.subspan(0, 4));
    digest second = pulsarlm::make_digest(first, all.subspan(4, 4));
    REQUIRE(digests.size() == 2);
    REQUIRE(digests[0] == first);
    REQUIRE(digests[1] == second);
}

TEST_CASE("page digests of fewer tokens than a page are empty") {
    std::vector<std::int64_t> tokens{1, 2, 3};
    REQUIRE(pulsarlm::make_page_digests(parent, tokens, 4).empty());
    REQUIRE(pulsarlm::make_page_digests(parent, {}, 4).empty());
}

TEST_CASE(
    "the root digest is the digest of the digest function, the model name, the model hash, the page size and the dtype "
    "name"
) {
    std::vector<std::byte> seed;
    append_string(seed, pulsarlm::digest_function());
    append_string(seed, "qwen3-8b");
    append_string(seed, "1");
    append_u64(seed, 16);
    append_string(seed, "Half");

    REQUIRE(pulsarlm::make_root_digest("qwen3-8b", "1", 16, at::kHalf) == pulsarlm::make_digest(seed));
}

TEST_CASE("the root digest changes with the model name, the model hash, the page size and the dtype") {
    const digest root = pulsarlm::make_root_digest("qwen3-8b", "1", 16, at::kHalf);

    REQUIRE(pulsarlm::make_root_digest("qwen3-8b", "1", 16, at::kHalf) == root);
    REQUIRE(pulsarlm::make_root_digest("qwen3-9b", "1", 16, at::kHalf) != root);
    REQUIRE(pulsarlm::make_root_digest("qwen3-8b", "2", 16, at::kHalf) != root);
    REQUIRE(pulsarlm::make_root_digest("qwen3-8b1", "", 16, at::kHalf) != root);
    REQUIRE(pulsarlm::make_root_digest("qwen3-8b", "1", 32, at::kHalf) != root);
    REQUIRE(pulsarlm::make_root_digest("qwen3-8b", "1", 16, at::kBFloat16) != root);
}
