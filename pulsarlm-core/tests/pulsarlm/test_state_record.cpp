#include "pulsarlm/state_record.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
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

const std::vector<std::byte> mark_and_version = make_bytes({'P', 'L', 'S', 'R', 1, 0, 0, 0});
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

state_record make_two_layout_record() {
    return state_record{
        .token_count = 48,
        .rope_position = 52,
        .layout_states = {
            layout_state{
                .layout_id = 3,
                .page_digests = {digest{.hi = 1, .lo = 2}, digest{.hi = 3, .lo = 4}},
                .rope_positions = {0, 16},
            },
            layout_state{
                .layout_id = 7,
                .page_digests = {digest{.hi = 5, .lo = 6}},
                .rope_positions = {},
            },
        },
    };
}

}  // namespace

TEST_CASE("a record with several layouts is unchanged after encoding and decoding") {
    const state_record record{
        .token_count = 0x1'0000'0005ull,
        .rope_position = -17,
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
            },
            layout_state{
                .layout_id = 0xFFFF'FFFFu,
                .page_digests = {digest{.hi = 0xDEAD'BEEF'0000'0001ull, .lo = 0x1234'5678'9ABC'DEF0ull}},
                .rope_positions = {},
            },
            layout_state{
                .layout_id = 9,
                .page_digests = {},
                .rope_positions = {},
            },
        },
    };
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("a record without layouts is unchanged after encoding and decoding") {
    const state_record record{.token_count = 0, .rope_position = 0, .layout_states = {}};
    const auto decoded = decode_state_record(encode_state_record(record));
    REQUIRE(decoded.has_value());
    REQUIRE((*decoded == record));
}

TEST_CASE("the bytes of a small record are little-endian fields in the documented order") {
    const state_record record{
        .token_count = 0x4142'4344'4546'4748ull,
        .rope_position = 0x5152'5354'5556'5758ll,
        .layout_states = {
            layout_state{
                .layout_id = 0x0102'0304u,
                .page_digests = {digest{.hi = 0x1112'1314'1516'1718ull, .lo = 0x2122'2324'2526'2728ull}},
                .rope_positions = {0x3132'3334},
            },
        },
    };
    const std::vector<std::byte> expected = make_bytes({
        'P',  'L',  'S',  'R',  0x01, 0x00, 0x00, 0x00, 0x48, 0x47, 0x46, 0x45, 0x44, 0x43, 0x42,
        0x41, 0x58, 0x57, 0x56, 0x55, 0x54, 0x53, 0x52, 0x51, 0x01, 0x00, 0x00, 0x00, 0x04, 0x03,
        0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x18, 0x17, 0x16, 0x15, 0x14,
        0x13, 0x12, 0x11, 0x28, 0x27, 0x26, 0x25, 0x24, 0x23, 0x22, 0x21, 0x34, 0x33, 0x32, 0x31,
    });
    REQUIRE((encode_state_record(record) == expected));
}

TEST_CASE("bytes that do not start with the mark are not a state record") {
    const std::vector<std::vector<std::byte>> inputs = {
        {},
        make_bytes({'P', 'L', 'S'}),
        make_bytes({'P', 'L', 'S', 'Q', 1, 0, 0, 0}),
        make_bytes({'R', 'S', 'L', 'P', 1, 0, 0, 0}),
    };
    for (const std::vector<std::byte>& input : inputs) {
        const auto decoded = decode_state_record(input);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::not_a_state_record);
    }
}

TEST_CASE("a record with format version 2 has an unknown version") {
    std::vector<std::byte> bytes = encode_state_record(make_two_layout_record());
    bytes[4] = std::byte{2};
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::unknown_version);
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
        make_bytes({1, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0}),
        make_bytes({1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0}),
        make_bytes({0, 0, 0, 0}),
    });
    const auto decoded = decode_state_record(bytes);
    REQUIRE_FALSE(decoded.has_value());
    REQUIRE(decoded.error().cause == state_decode_error::cause_type::malformed);
}

TEST_CASE("a layout count of 0xFFFFFFFF without the layouts is truncated") {
    const std::vector<std::byte> bytes = concatenate({
        mark_and_version,
        token_count_and_rope_position,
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
            make_bytes({1, 0, 0, 0, 3, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF}),
            rope_position_count,
        });
        const auto decoded = decode_state_record(bytes);
        REQUIRE_FALSE(decoded.has_value());
        REQUIRE(decoded.error().cause == state_decode_error::cause_type::truncated);
    }
}

}  // namespace pulsarlm::testing
