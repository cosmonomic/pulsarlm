#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "pulsarlm/digest.hpp"

namespace pulsarlm {

/*!
 * @brief The state of one layout in a stored state: its blocks in the order of the block list of the layout.
 *
 * The key of block i is page_digests[i] with layout_id.
 */
struct layout_state {
    std::uint32_t layout_id;
    std::vector<digest> page_digests;
    /*!
     * @brief The RoPE position of the first token of each block. Empty for a recurrent state layout.
     */
    std::vector<std::int32_t> rope_positions;

    friend bool operator==(const layout_state& a, const layout_state& b) noexcept = default;
};

/*!
 * @brief What the engine stores for a request at the end of a page, for every GPU.
 *
 * The record names each layout once. A layout whose content is the same on several GPUs has one id and one list.
 */
struct state_record {
    /*!
     * @brief The number of tokens of the request that the state contains.
     */
    std::uint64_t token_count;
    /*!
     * @brief The RoPE position of the first token after the state.
     */
    std::int64_t rope_position;
    std::vector<layout_state> layout_states;

    friend bool operator==(const state_record& a, const state_record& b) noexcept = default;
};

struct state_decode_error {
    enum class cause_type {
        /*!
         * @brief The bytes do not start with the mark of a state record.
         */
        not_a_state_record,
        /*!
         * @brief The record has a format version that this build does not read.
         */
        unknown_version,
        /*!
         * @brief The bytes end before the end of the record.
         */
        truncated,
        /*!
         * @brief The record is complete and bytes follow it, or a list of RoPE positions is neither empty nor as long
         * as the list of page digests of its layout.
         */
        malformed,
    };
    cause_type cause;
};

/*!
 * @brief Encodes a record as bytes for block_store::write_state.
 *
 * Every number is little-endian. The bytes are the mark "PLSR", the format version 1 in 4 bytes, token_count in 8
 * bytes, rope_position in 8 bytes, the number of layouts in 4 bytes, and then for each layout its layout_id in 4
 * bytes, the number of page digests in 4 bytes, the number of RoPE positions in 4 bytes, each digest as hi then lo
 * in 8 bytes each, and each RoPE position in 4 bytes.
 *
 * @pre The RoPE positions of every layout are empty or as many as the page digests of the layout.
 * @pre The record has fewer than 2^32 layouts, and every layout has fewer than 2^32 page digests.
 */
std::vector<std::byte> encode_state_record(const state_record& record);

/*!
 * @brief Decodes the bytes of a state that block_store::find_state returned.
 * @return The record, or why the bytes are not a record that this build reads.
 */
std::expected<state_record, state_decode_error> decode_state_record(std::span<const std::byte> bytes);

}  // namespace pulsarlm
