#include "pulsarlm/digest.hpp"

#undef CHECK
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace {

using pulsarlm::digest;
using pulsarlm::eviction_policy;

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

void append_double(std::vector<std::byte>& seed, double value) {
    append_u64(seed, std::bit_cast<std::uint64_t>(value));
}

const digest engine_digest{.hi = 3, .lo = 4};

eviction_policy policy_without_eviction() {
    return eviction_policy{
        .n_sink = 0,
        .n_working = 32,
        .cycle_tokens = 32,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 1.0 / 256,
    };
}

eviction_policy evicting_policy() {
    return eviction_policy{
        .n_sink = 16,
        .n_working = 64,
        .cycle_tokens = 32,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 1024,
        .eviction_threshold = 0.25,
        .eviction_warmup = 3,
        .attention_mass_decay = 1.0 / 256,
    };
}

digest root_digest(const eviction_policy& policy) {
    return pulsarlm::make_root_digest(engine_digest, policy);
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

TEST_CASE("the engine digest is the digest of the digest function, the model hash, the page size and the dtype name") {
    std::vector<std::byte> seed;
    append_string(seed, pulsarlm::digest_function());
    append_string(seed, "1");
    append_u64(seed, 16);
    append_string(seed, "Half");

    REQUIRE(pulsarlm::make_engine_digest("1", 16, at::kHalf) == pulsarlm::make_digest(seed));
}

TEST_CASE("the engine digest changes with the model hash, the page size and the dtype") {
    const digest engine_digest = pulsarlm::make_engine_digest("1", 16, at::kHalf);

    REQUIRE(pulsarlm::make_engine_digest("1", 16, at::kHalf) == engine_digest);
    REQUIRE(pulsarlm::make_engine_digest("2", 16, at::kHalf) != engine_digest);
    REQUIRE(pulsarlm::make_engine_digest("1", 32, at::kHalf) != engine_digest);
    REQUIRE(pulsarlm::make_engine_digest("1", 16, at::kBFloat16) != engine_digest);
}

TEST_CASE("the root digest of a policy that does not evict is the engine digest") {
    REQUIRE(root_digest(policy_without_eviction()) == engine_digest);

    eviction_policy policy = policy_without_eviction();
    policy.n_sink = 100;
    policy.n_working = 200;
    policy.cycle_tokens = 48;
    policy.mass_tokens = 8;
    policy.eviction_warmup = 7;
    policy.attention_mass_decay = 0.5;
    REQUIRE(root_digest(policy) == engine_digest);
}

TEST_CASE(
    "the root digest of a policy that evicts is the digest of the engine digest, the rule version and the values of "
    "the policy"
) {
    eviction_policy policy = evicting_policy();
    policy.n_sink = 20;
    policy.n_working = 70;
    policy.mass_tokens = 8;
    policy.max_context_capacity = 1000;

    std::vector<std::byte> seed;
    append_u64(seed, engine_digest.hi);
    append_u64(seed, engine_digest.lo);
    append_u64(seed, 1);
    append_u64(seed, 20);
    append_u64(seed, 70);
    append_u64(seed, 32);
    append_u64(seed, 8);
    append_u64(seed, 1000);
    append_double(seed, 0.25);
    append_u64(seed, 3);
    append_double(seed, 1.0 / 256);

    REQUIRE(root_digest(policy) == pulsarlm::make_digest(seed));
}

TEST_CASE("the root digest changes with the engine digest and with each value of a policy that evicts") {
    const eviction_policy policy = evicting_policy();
    const digest request_digest = root_digest(policy);
    REQUIRE(request_digest != engine_digest);

    REQUIRE(pulsarlm::make_root_digest(digest{.hi = 3, .lo = 5}, policy) != request_digest);

    eviction_policy changed = policy;
    changed.n_sink = 32;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.n_working = 80;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.cycle_tokens = 48;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.mass_tokens = 8;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.max_context_capacity = 1040;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.eviction_threshold = 0.5;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.eviction_warmup = 4;
    REQUIRE(root_digest(changed) != request_digest);

    changed = policy;
    changed.attention_mass_decay = 1.0 / 128;
    REQUIRE(root_digest(changed) != request_digest);
}

TEST_CASE("a policy without mass_tokens has the root digest of a policy with mass_tokens of cycle_tokens") {
    eviction_policy with_mass_tokens = evicting_policy();
    with_mass_tokens.mass_tokens = with_mass_tokens.cycle_tokens;

    REQUIRE(root_digest(evicting_policy()) == root_digest(with_mass_tokens));
}

TEST_CASE("a policy that evicts only by score and a policy that evicts only by capacity both change the root") {
    eviction_policy by_score = policy_without_eviction();
    by_score.eviction_threshold = 0.25;

    eviction_policy by_capacity = policy_without_eviction();
    by_capacity.max_context_capacity = 1024;

    REQUIRE(root_digest(by_score) != engine_digest);
    REQUIRE(root_digest(by_capacity) != engine_digest);
    REQUIRE(root_digest(by_score) != root_digest(by_capacity));
}
