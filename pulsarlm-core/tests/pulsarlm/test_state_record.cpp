#include "pulsarlm/state_record.hpp"

#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::testing {

namespace {

std::vector<std::byte> make_bytes(std::initializer_list<unsigned> values) {
    std::vector<std::byte> bytes;
    for (unsigned value : values) {
        bytes.push_back(static_cast<std::byte>(value));
    }
    return bytes;
}

std::vector<std::byte> concatenate(std::initializer_list<std::vector<std::byte>> parts) {
    std::vector<std::byte> bytes;
    for (const std::vector<std::byte>& part : parts) {
        bytes.insert(bytes.end(), part.begin(), part.end());
    }
    return bytes;
}

std::vector<std::uint32_t> bit_patterns(const std::vector<float>& values) {
    std::vector<std::uint32_t> patterns;
    for (float value : values) {
        patterns.push_back(std::bit_cast<std::uint32_t>(value));
    }
    return patterns;
}

std::vector<std::uint64_t> bit_patterns(const std::vector<double>& values) {
    std::vector<std::uint64_t> patterns;
    for (double value : values) {
        patterns.push_back(std::bit_cast<std::uint64_t>(value));
    }
    return patterns;
}

const std::vector<std::byte> mark_and_version = make_bytes({'P', 'L', 'S', 'R', 3, 0, 0, 0});
const std::vector<std::byte> token_count_and_rope_position = make_bytes({
    0x48,
    0x47,
    0x46,
    0x45,
    0x44,
    0x43,
    0x42,
    0x41,
    0x58,
    0x57,
    0x56,
    0x55,
    0x54,
    0x53,
    0x52,
    0x51,
});
const std::vector<std::byte> no_tail_tokens = make_bytes({0, 0, 0, 0});

state_record make_two_layout_record() {
    return state_record{
        .token_count = 48,
        .rope_position = 52,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 3,
                .page_digests = {digest{.hi = 1, .lo = 2}, digest{.hi = 3, .lo = 4}},
                .rope_positions = {0, 16},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 7,
                .page_digests = {digest{.hi = 5, .lo = 6}},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
        },
    };
}

state_record make_eviction_record() {
    return state_record{
        .token_count = 48,
        .rope_position = 52,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 3,
                .page_digests = {digest{.hi = 1, .lo = 2}, digest{.hi = 3, .lo = 4}},
                .rope_positions = {0, 16},
                .eviction = eviction_state{
                    .mass_sums = {1.0f, 2.0f, 0.5f, -1.0f},
                    .mass_norms = {4.0f, 0.25f},
                    .density_count = 5,
                    .density_means = {1.0, 2.0},
                    .density_m2s = {0.5, -2.0},
                    .score_count = 7,
                    .score_mean = 3.0,
                    .score_m2 = 8.0,
                },
            },
        },
    };
}

/*!
 * @return A record with 2 tail tokens and one layout with 1 page digest, whose eviction state has 1 query head and
 * the 2 block entries of the page and of the page of the tail tokens.
 */
state_record make_tail_record() {
    return state_record{
        .token_count = 48,
        .rope_position = 52,
        .tail_tokens = {9, -1},
        .layout_states = {
            layout_state{
                .layout_id = 3,
                .page_digests = {digest{.hi = 1, .lo = 2}},
                .rope_positions = {},
                .eviction = eviction_state{
                    .mass_sums = {1.0f, 0.5f},
                    .mass_norms = {4.0f, 0.25f},
                    .density_count = 5,
                    .density_means = {1.0},
                    .density_m2s = {-2.0},
                    .score_count = 7,
                    .score_mean = 3.0,
                    .score_m2 = 8.0,
                },
            },
        },
    };
}

const std::vector<std::byte> two_tail_tokens = concatenate({
    make_bytes({2, 0, 0, 0}),
    make_bytes({9, 0, 0, 0, 0, 0, 0, 0}),
    make_bytes({0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}),
});

/*!
 * @return The bytes of make_tail_record() before the block entries of its eviction state, with tail_tokens in place
 * of the bytes of its tail tokens.
 */
std::vector<std::byte> tail_record_bytes_before_entries(const std::vector<std::byte>& tail_tokens) {
    return concatenate({
        make_bytes({'P', 'L', 'S', 'R', 3, 0, 0, 0}),
        make_bytes({48, 0, 0, 0, 0, 0, 0, 0, 52, 0, 0, 0, 0, 0, 0, 0}),
        tail_tokens,
        make_bytes({1, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({1}),
        make_bytes({1, 0, 0, 0}),
        make_bytes({5, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({7, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0, 0, 0, 0, 0, 0, 0x08, 0x40}),
        make_bytes({0, 0, 0, 0, 0, 0, 0x20, 0x40}),
    });
}

const std::vector<std::byte> tail_record_density_moments = concatenate({
    make_bytes({0, 0, 0, 0, 0, 0, 0xF0, 0x3F}),
    make_bytes({0, 0, 0, 0, 0, 0, 0, 0xC0}),
});

}  // namespace

TEST_CASE("a record with several layouts is unchanged after encoding and decoding") {
    const state_record record{
        .token_count = 0x1'0000'0005ull,
        .rope_position = -17,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 0,
                .page_digests =
                    {
                        digest{.hi = 0x8000'0000'0000'0001ull, .lo = 0xFFFF'FFFF'FFFF'FFFFull},
                        digest{.hi = 0xF0E1'D2C3'B4A5'9687ull, .lo = 0x8000'0000'0000'0000ull},
                        digest{.hi = 0, .lo = 0},
                    },
                .rope_positions = {-32, 0, 2147483647},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 0xFFFF'FFFFu,
                .page_digests = {digest{.hi = 0xDEAD'BEEF'0000'0001ull, .lo = 0x1234'5678'9ABC'DEF0ull}},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 9,
                .page_digests = {},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("a record without layouts is unchanged after encoding and decoding") {
    const state_record record{.token_count = 0, .rope_position = 0, .tail_tokens = {}, .layout_states = {}};
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("a record whose layouts mix eviction states and no eviction state is unchanged after encoding and decoding") {
    const state_record record{
        .token_count = 0x1'0000'0005ull,
        .rope_position = -17,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 2,
                .page_digests = {digest{.hi = 1, .lo = 2}},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 5,
                .page_digests =
                    {
                        digest{.hi = 0x8000'0000'0000'0001ull, .lo = 0xFFFF'FFFF'FFFF'FFFFull},
                        digest{.hi = 0xF0E1'D2C3'B4A5'9687ull, .lo = 0x8000'0000'0000'0000ull},
                        digest{.hi = 0, .lo = 0},
                    },
                .rope_positions = {-32, 0, 2147483647},
                .eviction =
                    eviction_state{
                        .mass_sums = {0.125f, 3.5f, -7.25f, 1e-3f, 6e7f, 0.0f},
                        .mass_norms = {1.5f, 2.75f, 1e9f},
                        .density_count = 0xFFFF'FFFF'FFFF'FFFFull,
                        .density_means = {0.1, -0.2},
                        .density_m2s = {1e300, 3.25},
                        .score_count = 0x1'0000'0001ull,
                        .score_mean = -6.5,
                        .score_m2 = 1e-300,
                    },
            },
            layout_state{
                .layout_id = 9,
                .page_digests = {},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 11,
                .page_digests = {digest{.hi = 7, .lo = 8}},
                .rope_positions = {64},
                .eviction = eviction_state{
                    .mass_sums = {2.0f},
                    .mass_norms = {2.0f},
                    .density_count = 1,
                    .density_means = {0.75},
                    .density_m2s = {0.0},
                    .score_count = 2,
                    .score_mean = 0.5,
                    .score_m2 = 0.25,
                },
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE(
    "an eviction state with 0 query heads in a layout with 0 page digests is unchanged after encoding and "
    "decoding"
) {
    const state_record record{
        .token_count = 3,
        .rope_position = 4,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 1,
                .page_digests = {},
                .rope_positions = {},
                .eviction = eviction_state{
                    .mass_sums = {},
                    .mass_norms = {},
                    .density_count = 0,
                    .density_means = {},
                    .density_m2s = {},
                    .score_count = 0,
                    .score_mean = 0.0,
                    .score_m2 = 0.0,
                },
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("the bit patterns of the floating point numbers of an eviction state survive encoding and decoding") {
    const std::vector<float> floats = {
        std::bit_cast<float>(0x7FC1'2345u),
        std::bit_cast<float>(0x8000'0000u),
        std::bit_cast<float>(0x7F80'0000u),
        std::bit_cast<float>(0x0000'0001u),
    };
    const std::vector<double> doubles = {
        std::bit_cast<double>(0x7FF8'0000'0000'1234ull),
        std::bit_cast<double>(0x8000'0000'0000'0000ull),
        std::bit_cast<double>(0xFFF0'0000'0000'0000ull),
        std::bit_cast<double>(0x0000'0000'0000'0001ull),
    };
    const state_record record{
        .token_count = 1,
        .rope_position = 2,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 4,
                .page_digests = {digest{.hi = 1, .lo = 2}, digest{.hi = 3, .lo = 4}},
                .rope_positions = {},
                .eviction = eviction_state{
                    .mass_sums = floats,
                    .mass_norms = {floats[0], floats[3]},
                    .density_count = 6,
                    .density_means = {doubles[0], doubles[1]},
                    .density_m2s = {doubles[2], doubles[3]},
                    .score_count = 8,
                    .score_mean = doubles[0],
                    .score_m2 = doubles[3],
                },
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE(decoded->layout_states.size() == 1);
    REQUIRE(decoded->layout_states[0].eviction.has_value());
    const eviction_state& expected = *record.layout_states[0].eviction;
    const eviction_state& actual = *decoded->layout_states[0].eviction;
    REQUIRE((bit_patterns(actual.mass_sums) == bit_patterns(expected.mass_sums)));
    REQUIRE((bit_patterns(actual.mass_norms) == bit_patterns(expected.mass_norms)));
    REQUIRE((bit_patterns(actual.density_means) == bit_patterns(expected.density_means)));
    REQUIRE((bit_patterns(actual.density_m2s) == bit_patterns(expected.density_m2s)));
    REQUIRE(std::bit_cast<std::uint64_t>(actual.score_mean) == std::bit_cast<std::uint64_t>(expected.score_mean));
    REQUIRE(std::bit_cast<std::uint64_t>(actual.score_m2) == std::bit_cast<std::uint64_t>(expected.score_m2));
    REQUIRE(actual.density_count == expected.density_count);
    REQUIRE(actual.score_count == expected.score_count);
}

TEST_CASE("the bytes of a small record are little-endian fields in the documented order") {
    const state_record record{
        .token_count = 0x4142'4344'4546'4748ull,
        .rope_position = 0x5152'5354'5556'5758ll,
        .tail_tokens = {},
        .layout_states = {
            layout_state{
                .layout_id = 0x0102'0304u,
                .page_digests = {digest{.hi = 0x1112'1314'1516'1718ull, .lo = 0x2122'2324'2526'2728ull}},
                .rope_positions = {0x3132'3334},
                .eviction = std::nullopt,
            },
        },
    };
    const std::vector<std::byte> expected = make_bytes({
        'P',  'L',  'S',  'R',  0x03, 0x00, 0x00, 0x00, 0x48, 0x47, 0x46, 0x45, 0x44, 0x43, 0x42, 0x41, 0x58,
        0x57, 0x56, 0x55, 0x54, 0x53, 0x52, 0x51, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x03,
        0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12,
        0x11, 0x28, 0x27, 0x26, 0x25, 0x24, 0x23, 0x22, 0x21, 0x34, 0x33, 0x32, 0x31, 0x00,
    });
    REQUIRE((encode_state_record(record) == expected));
}

TEST_CASE("the bytes of a small record with an eviction state are little-endian fields in the documented order") {
    const std::vector<std::byte> expected = concatenate({
        make_bytes({'P', 'L', 'S', 'R', 3, 0, 0, 0}),
        make_bytes({48, 0, 0, 0, 0, 0, 0, 0, 52, 0, 0, 0, 0, 0, 0, 0}),
        no_tail_tokens,
        make_bytes({1, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0}),
        make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0, 0, 0, 0, 16, 0, 0, 0}),
        make_bytes({1}),
        make_bytes({2, 0, 0, 0}),
        make_bytes({5, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({7, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0, 0, 0, 0, 0, 0, 0x08, 0x40}),
        make_bytes({0, 0, 0, 0, 0, 0, 0x20, 0x40}),
        make_bytes({0, 0, 0x80, 0x40, 0, 0, 0x80, 0x3E}),
        make_bytes({0, 0, 0x80, 0x3F, 0, 0, 0, 0x40, 0, 0, 0, 0x3F, 0, 0, 0x80, 0xBF}),
        make_bytes({0, 0, 0, 0, 0, 0, 0xF0, 0x3F, 0, 0, 0, 0, 0, 0, 0, 0x40}),
        make_bytes({0, 0, 0, 0, 0, 0, 0xE0, 0x3F, 0, 0, 0, 0, 0, 0, 0, 0xC0}),
    });
    REQUIRE((encode_state_record(make_eviction_record()) == expected));
}

TEST_CASE("bytes that do not start with the mark are not a state record") {
    const std::vector<std::vector<std::byte>> inputs = {
        {},
        make_bytes({'P', 'L', 'S'}),
        make_bytes({'P', 'L', 'S', 'Q', 2, 0, 0, 0}),
        make_bytes({'R', 'S', 'L', 'P', 2, 0, 0, 0}),
    };
    for (const std::vector<std::byte>& input : inputs) {
        const auto decoded = decode_state_record(input);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::not_a_state_record);
    }
}

TEST_CASE("a record with format version 1, 2 or 4 has an unknown version") {
    for (unsigned version : {1u, 2u, 4u}) {
        std::vector<std::byte> bytes = encode_state_record(make_two_layout_record());
        bytes[4] = static_cast<std::byte>(version);
        const auto decoded = decode_state_record(bytes);
        INFO("version " << version);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::unknown_version);
    }
}

TEST_CASE("every proper prefix of a record that contains the mark is truncated") {
    const std::vector<std::byte> bytes = encode_state_record(make_two_layout_record());
    for (std::size_t length = 4; length < bytes.size(); length++) {
        const auto decoded = decode_state_record(std::span(bytes).first(length));
        INFO("length " << length);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
    }
}

TEST_CASE("every proper prefix of a record with an eviction state is truncated or not a state record") {
    const std::vector<std::byte> bytes = encode_state_record(make_eviction_record());
    for (std::size_t length = 0; length < bytes.size(); length++) {
        const auto decoded = decode_state_record(std::span(bytes).first(length));
        INFO("length " << length);
        REQUIRE_FALSE(decoded.has_value());
        const state_decode_error::cause_type expected = length < 4 ? state_decode_error::cause_type::not_a_state_record
                                                                   : state_decode_error::cause_type::truncated;
        REQUIRE(decoded.error().cause == expected);
    }
}

TEST_CASE("a record followed by one more byte is malformed") {
    std::vector<std::byte> bytes = encode_state_record(make_two_layout_record());
    bytes.push_back(std::byte{0});
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::malformed);
}

TEST_CASE("a layout with 2 page digests and 1 RoPE position is malformed") {
    const std::vector<std::byte> bytes = concatenate({
        mark_and_version,
        token_count_and_rope_position,
        no_tail_tokens,
        make_bytes({1, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0}),
        make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0, 0, 0, 0}),
        make_bytes({0}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::malformed);
}

TEST_CASE("a layout whose eviction state mark is 2 is malformed") {
    const std::vector<std::byte> bytes = concatenate({
        mark_and_version,
        token_count_and_rope_position,
        no_tail_tokens,
        make_bytes({1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({2}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::malformed);
}

TEST_CASE("a layout count of 0xFFFFFFFF without the layouts is truncated") {
    const std::vector<std::byte> bytes = concatenate({
        mark_and_version,
        token_count_and_rope_position,
        no_tail_tokens,
        make_bytes({0xFF, 0xFF, 0xFF, 0xFF}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
}

TEST_CASE("a digest count of 0xFFFFFFFF without the digests is truncated") {
    const std::vector<std::vector<std::byte>> rope_position_counts = {
        make_bytes({0, 0, 0, 0}),
        make_bytes({0xFF, 0xFF, 0xFF, 0xFF}),
    };
    for (const std::vector<std::byte>& rope_position_count : rope_position_counts) {
        const std::vector<std::byte> bytes = concatenate({
            mark_and_version,
            token_count_and_rope_position,
            no_tail_tokens,
            make_bytes({1, 0, 0, 0, 3, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF}),
            rope_position_count,
        });
        const auto decoded = decode_state_record(bytes);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
    }
}

TEST_CASE("a query head count of 0xFFFFFFFF without the entries of the eviction state is truncated") {
    const std::vector<std::vector<std::byte>> layouts = {
        concatenate({
            make_bytes({3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
            make_bytes({1}),
        }),
        concatenate({
            make_bytes({3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}),
            make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
            make_bytes({1}),
        }),
    };
    for (const std::vector<std::byte>& layout : layouts) {
        const std::vector<std::byte> bytes = concatenate({
            mark_and_version,
            token_count_and_rope_position,
            no_tail_tokens,
            make_bytes({1, 0, 0, 0}),
            layout,
            make_bytes({0xFF, 0xFF, 0xFF, 0xFF}),
            make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}),
            make_bytes({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
            make_bytes({0, 0, 0x80, 0x3F, 0, 0, 0x80, 0x3F}),
        });
        const auto decoded = decode_state_record(bytes);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
    }
}

TEST_CASE(
    "a record with tail tokens and one more block entry in its eviction states is unchanged after encoding and "
    "decoding"
) {
    const state_record record{
        .token_count = 0x1'0000'0008ull,
        .rope_position = -17,
        .tail_tokens = {0, -1, std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::min()},
        .layout_states = {
            layout_state{
                .layout_id = 2,
                .page_digests = {digest{.hi = 1, .lo = 2}},
                .rope_positions = {},
                .eviction = std::nullopt,
            },
            layout_state{
                .layout_id = 5,
                .page_digests = {digest{.hi = 3, .lo = 4}, digest{.hi = 5, .lo = 6}},
                .rope_positions = {0, 4},
                .eviction =
                    eviction_state{
                        .mass_sums = {0.125f, 3.5f, -7.25f, 1e-3f, 6e7f, 0.0f},
                        .mass_norms = {1.5f, 2.75f, 1e9f},
                        .density_count = 3,
                        .density_means = {0.1, -0.2},
                        .density_m2s = {1e300, 3.25},
                        .score_count = 4,
                        .score_mean = -6.5,
                        .score_m2 = 1e-300,
                    },
            },
            layout_state{
                .layout_id = 9,
                .page_digests = {},
                .rope_positions = {},
                .eviction = eviction_state{
                    .mass_sums = {2.0f},
                    .mass_norms = {0.5f},
                    .density_count = 1,
                    .density_means = {0.75},
                    .density_m2s = {0.0},
                    .score_count = 2,
                    .score_mean = 0.5,
                    .score_m2 = 0.25,
                },
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("the bytes of a record with tail tokens have the tail tokens after the RoPE position") {
    const std::vector<std::byte> expected = concatenate({
        tail_record_bytes_before_entries(two_tail_tokens),
        make_bytes({0, 0, 0x80, 0x40, 0, 0, 0x80, 0x3E}),
        make_bytes({0, 0, 0x80, 0x3F, 0, 0, 0, 0x3F}),
        tail_record_density_moments,
    });
    REQUIRE((encode_state_record(make_tail_record()) == expected));
}

TEST_CASE("a record of format version 2 has an unknown version") {
    const std::vector<std::byte> bytes = concatenate({
        make_bytes({'P', 'L', 'S', 'R', 2, 0, 0, 0}),
        token_count_and_rope_position,
        make_bytes({1, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::unknown_version);
}

TEST_CASE("every proper prefix of a record with tail tokens is truncated or not a state record") {
    const std::vector<std::byte> bytes = encode_state_record(make_tail_record());
    for (std::size_t length = 0; length < bytes.size(); length++) {
        const auto decoded = decode_state_record(std::span(bytes).first(length));
        INFO("length " << length);
        REQUIRE_FALSE(decoded.has_value());
        const state_decode_error::cause_type expected = length < 4 ? state_decode_error::cause_type::not_a_state_record
                                                                   : state_decode_error::cause_type::truncated;
        REQUIRE(decoded.error().cause == expected);
    }
}

TEST_CASE("a tail token count of 0xFFFFFFFF without the tail tokens is truncated") {
    const std::vector<std::byte> bytes = concatenate({
        mark_and_version,
        token_count_and_rope_position,
        make_bytes({0xFF, 0xFF, 0xFF, 0xFF}),
        make_bytes({0, 0, 0, 0}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
}

TEST_CASE("an eviction state without the block entry of the tail tokens in a record with tail tokens is truncated") {
    const std::vector<std::byte> bytes = concatenate({
        tail_record_bytes_before_entries(two_tail_tokens),
        make_bytes({0, 0, 0x80, 0x40}),
        make_bytes({0, 0, 0x80, 0x3F}),
        tail_record_density_moments,
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
}

TEST_CASE("an eviction state with the block entry of tail tokens in a record without tail tokens is malformed") {
    const std::vector<std::byte> bytes = concatenate({
        tail_record_bytes_before_entries(no_tail_tokens),
        make_bytes({0, 0, 0x80, 0x40, 0, 0, 0x80, 0x3E}),
        make_bytes({0, 0, 0x80, 0x3F, 0, 0, 0, 0x3F}),
        tail_record_density_moments,
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::malformed);
}

}  // namespace pulsarlm::testing
