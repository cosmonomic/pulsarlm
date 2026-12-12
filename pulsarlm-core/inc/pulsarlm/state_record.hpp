#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "pulsarlm/digest.hpp"

namespace pulsarlm {

/*!
 * @brief The accumulated mass and the moments of one kv layout of a request, by which the request evicts pages.
 *
 * The query heads are those of every GPU that has the layout, in the order of the ranks of the GPUs. The blocks
 * are the blocks of the layout in the state. In a state with tail tokens, one more block follows them, which is the
 * block of the page that the tail tokens are in.
 */
struct eviction_state {
    /*!
     * @brief The accumulated mass of each block in each query head, the query heads of block 0 first.
     */
    std::vector<float> mass_sums;  // [blocks x query heads]
    /*!
     * @brief The accumulated norm of the mass of each block.
     */
    std::vector<float> mass_norms;  // [blocks]
    /*!
     * @brief The number of pages whose densities the layout has sampled.
     */
    std::uint64_t density_count;
    std::vector<double> density_means;  // [query heads]
    /*!
     * @brief The sum of the squared differences between the sampled densities of each query head and their mean.
     */
    std::vector<double> density_m2s;  // [query heads]
    /*!
     * @brief The number of page scores that the layout has sampled.
     */
    std::uint64_t score_count;
    double score_mean;
    /*!
     * @brief The sum of the squared differences between the sampled scores and their mean.
     */
    double score_m2;

    friend bool operator==(const eviction_state& a, const eviction_state& b) noexcept = default;
};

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
    /*!
     * @brief The eviction state of a kv layout of a request that evicts pages by their score. Nothing for a layout
     * of another kind and for a request that evicts no page by its score.
     */
    std::optional<eviction_state> eviction;

    friend bool operator==(const layout_state& a, const layout_state& b) noexcept = default;
};

/*!
 * @brief What the engine stores for a request, for every GPU, at the end of a page: at each cycle end of the
 * request, and at its latest complete page when the request ends.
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
    /*!
     * @brief The tokens of the request directly after the state whose attention the eviction states already
     * contain, fewer than the tokens of one page. Empty for a state at a cycle end and for a state without an
     * eviction state.
     */
    std::vector<std::int64_t> tail_tokens;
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
         * as the list of page digests of its layout, or the mark of an eviction state is neither 0 nor 1.
         */
        malformed,
    };
    cause_type cause;
};

/*!
 * @brief Encodes a record as bytes for block_store::write_state.
 *
 * Every number is little-endian, and a floating point number is the bytes of its IEEE 754 value. The bytes are the
 * mark "PLSR", the format version 3 in 4 bytes, token_count in 8 bytes, rope_position in 8 bytes, the number of
 * tail tokens in 4 bytes, each tail token in 8 bytes, the number of layouts in 4 bytes, and then for each layout
 * its layout_id in 4 bytes, the number of page digests in 4 bytes, the number of RoPE positions in 4 bytes, each
 * digest as hi then lo in 8 bytes each, each RoPE position in 4 bytes, and one byte that is 1 when the layout has an
 * eviction state and 0 otherwise. An eviction state follows that byte as the number of query heads in 4 bytes,
 * density_count, score_count, score_mean and score_m2 in 8 bytes each, each entry of mass_norms in 4 bytes, each
 * entry of mass_sums in 4 bytes, and each entry of density_means and then of density_m2s in 8 bytes.
 *
 * @pre The RoPE positions of every layout are empty or as many as the page digests of the layout.
 * @pre An eviction state has one entry of mass_norms for each page digest of its layout, and one more when the
 * record has tail tokens. The eviction state has as many entries of density_m2s as of density_means, which is its
 * number of query heads, and that number of entries of mass_sums for each entry of mass_norms.
 * @pre The record has fewer than 2^32 tail tokens and fewer than 2^32 layouts, and every layout has fewer than 2^32
 * page digests.
 */
std::vector<std::byte> encode_state_record(const state_record& record);

/*!
 * @brief Decodes the bytes of a state that block_store::find_state returned. A record of the format
 * version 1 or 2 has an unknown version.
 * @return The record, or why the bytes are not a record that this build reads.
 */
std::expected<state_record, state_decode_error> decode_state_record(std::span<const std::byte> bytes);

}  // namespace pulsarlm
