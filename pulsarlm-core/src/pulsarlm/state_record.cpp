#include "pulsarlm/state_record.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

namespace pulsarlm {

namespace {

constexpr std::array<std::byte, 4> mark{std::byte{'P'}, std::byte{'L'}, std::byte{'S'}, std::byte{'R'}};
constexpr std::uint32_t format_version = 1;
constexpr std::size_t digest_size = 2 * sizeof(std::uint64_t);
constexpr std::size_t record_header_size = sizeof(std::uint64_t) + sizeof(std::int64_t) + sizeof(std::uint32_t);
constexpr std::size_t layout_header_size = 3 * sizeof(std::uint32_t);

template <std::unsigned_integral value_type> void append(std::vector<std::byte>& bytes, value_type value) {
    for (std::size_t i = 0; i < sizeof(value_type); i++) {
        bytes.push_back(static_cast<std::byte>(static_cast<unsigned char>(value >> (8 * i))));
    }
}

std::uint32_t to_count(std::size_t size) {
    assert(size <= std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(size);
}

bool fits(std::span<const std::byte> bytes, std::size_t count, std::size_t element_size) {
    return count <= bytes.size() / element_size;
}

/*!
 * @pre bytes contains at least sizeof(value_type) bytes.
 */
template <std::unsigned_integral value_type> value_type read(std::span<const std::byte>& bytes) {
    assert(bytes.size() >= sizeof(value_type));
    value_type value = 0;
    for (std::size_t i = 0; i < sizeof(value_type); i++) {
        value |= std::to_integer<value_type>(bytes[i]) << (8 * i);
    }
    bytes = bytes.subspan(sizeof(value_type));
    return value;
}

std::unexpected<state_decode_error> failure(state_decode_error::cause_type cause) {
    return std::unexpected(state_decode_error{.cause = cause});
}

}  // namespace

std::vector<std::byte> encode_state_record(const state_record& record) {
    std::vector<std::byte> bytes(mark.begin(), mark.end());
    append(bytes, format_version);
    append(bytes, record.token_count);
    append(bytes, static_cast<std::uint64_t>(record.rope_position));
    append(bytes, to_count(record.layout_states.size()));
    for (const layout_state& layout : record.layout_states) {
        assert(layout.rope_positions.empty() || layout.rope_positions.size() == layout.page_digests.size());
        append(bytes, layout.layout_id);
        append(bytes, to_count(layout.page_digests.size()));
        append(bytes, to_count(layout.rope_positions.size()));
        for (const digest& page_digest : layout.page_digests) {
            append(bytes, page_digest.hi);
            append(bytes, page_digest.lo);
        }
        for (std::int32_t rope_position : layout.rope_positions) {
            append(bytes, static_cast<std::uint32_t>(rope_position));
        }
    }
    return bytes;
}

std::expected<state_record, state_decode_error> decode_state_record(std::span<const std::byte> bytes) {
    using cause_type = state_decode_error::cause_type;
    if (bytes.size() < mark.size() || !std::ranges::equal(bytes.first(mark.size()), mark)) {
        return failure(cause_type::not_a_state_record);
    }
    std::span<const std::byte> rest = bytes.subspan(mark.size());
    if (rest.size() < sizeof(format_version)) {
        return failure(cause_type::truncated);
    }
    if (read<std::uint32_t>(rest) != format_version) {
        return failure(cause_type::unknown_version);
    }
    if (rest.size() < record_header_size) {
        return failure(cause_type::truncated);
    }
    state_record record;
    record.token_count = read<std::uint64_t>(rest);
    record.rope_position = static_cast<std::int64_t>(read<std::uint64_t>(rest));
    const std::uint32_t layout_count = read<std::uint32_t>(rest);
    if (!fits(rest, layout_count, layout_header_size)) {
        return failure(cause_type::truncated);
    }
    record.layout_states.reserve(layout_count);
    for (std::uint32_t l = 0; l < layout_count; l++) {
        if (rest.size() < layout_header_size) {
            return failure(cause_type::truncated);
        }
        layout_state& layout = record.layout_states.emplace_back();
        layout.layout_id = read<std::uint32_t>(rest);
        const std::uint32_t digest_count = read<std::uint32_t>(rest);
        const std::uint32_t rope_position_count = read<std::uint32_t>(rest);
        if (rope_position_count != 0 && rope_position_count != digest_count) {
            return failure(cause_type::malformed);
        }
        if (!fits(rest, digest_count, digest_size)) {
            return failure(cause_type::truncated);
        }
        layout.page_digests.reserve(digest_count);
        for (std::uint32_t d = 0; d < digest_count; d++) {
            const std::uint64_t hi = read<std::uint64_t>(rest);
            const std::uint64_t lo = read<std::uint64_t>(rest);
            layout.page_digests.push_back(digest{.hi = hi, .lo = lo});
        }
        if (!fits(rest, rope_position_count, sizeof(std::int32_t))) {
            return failure(cause_type::truncated);
        }
        layout.rope_positions.reserve(rope_position_count);
        for (std::uint32_t p = 0; p < rope_position_count; p++) {
            layout.rope_positions.push_back(static_cast<std::int32_t>(read<std::uint32_t>(rest)));
        }
    }
    if (!rest.empty()) {
        return failure(cause_type::malformed);
    }
    return record;
}

}  // namespace pulsarlm
