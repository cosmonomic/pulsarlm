#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>

#include <cstddef>
#include <span>

#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief The state of the running requests on one GPU, one row per slot and one scratch row after them.
 *
 * A slot is the row of one running request, from the start of the request until its last step completes. The
 * scratch row is the slot shape.max_running_requests, which the entries of a step without a request name, so that
 * the graph of a step reads and writes them without a mask. The contents of the scratch row have no meaning. The host
 * writes the fields of the first group through the changes of a step. The GPU writes the fields of the second group
 * inside the graph of a step, after the host has set them once when a request takes the slot.
 */
struct request_table {
    /*!
     * @brief The blocks of every layout of each slot. The blocks of layout d of a slot are the entries
     * [layout_offsets[d], layout_offsets[d] + block_counts[slot, d]) of the row of the slot.
     */
    at::Tensor block_ptrs;  // int64 [slots + 1, slot_blocks]
    /*!
     * @brief The RoPE position of the first token of each block of block_ptrs.
     */
    at::Tensor block_rope_positions;  // int32 [slots + 1, slot_blocks]
    at::Tensor block_counts;  // int32 [slots + 1, layouts]
    at::Tensor temperatures;  // fp32 [slots + 1]
    at::Tensor top_k;  // int64 [slots + 1]
    at::Tensor top_p;  // fp32 [slots + 1]
    at::Tensor seeds;  // int64 [slots + 1]

    /*!
     * @brief The next input token of the request.
     */
    at::Tensor tokens;  // int64 [slots + 1]
    /*!
     * @brief The draft hidden state of the model for the last token of the request that is computed and accepted,
     * which the draft model reads for the next input token. Zeros at the start of a history. The tensor has no
     * columns when the engine has no draft model.
     */
    at::Tensor draft_hidden;  // [slots + 1, draft hidden dim]
    /*!
     * @brief The number of tokens of the request that are computed and accepted.
     */
    at::Tensor history_positions;  // int64 [slots + 1]
    /*!
     * @brief The RoPE position of the next input token of the request.
     */
    at::Tensor rope_positions;  // int64 [slots + 1]
    /*!
     * @brief The index of the next token that the request generates, which selects its random numbers.
     */
    at::Tensor draw_counts;  // int64 [slots + 1]
    /*!
     * @brief The number of tokens that the request can still generate.
     */
    at::Tensor remaining_tokens;  // int64 [slots + 1]

    /*!
     * @brief The offset of the blocks of each layout in a row of block_ptrs, in the order of the descriptors. The
     * last entry is slot_blocks. The shard never changes this tensor.
     */
    at::Tensor layout_offsets;  // int32 [layouts + 1]
    /*!
     * @brief For each layout, the number of entries of model_output::sequence_mass and of
     * model_output::sequence_mass_norm that one block of the layout has: draft_slots times query_heads, and
     * draft_slots, for a kv layout, and 0 for a layout of another kind. The shard never changes this tensor.
     */
    at::Tensor layout_mass_widths;  // int64 [layouts, 2]
    /*!
     * @brief The offset in a row of block_ptrs of the blocks of each recurrent state layout, in the order of the
     * descriptors. The shard never changes this tensor.
     */
    at::Tensor recurrent_layout_offsets;  // int64 [recurrent state layouts]
    /*!
     * @brief The largest number of input tokens of a request in a step that the step can generate from, which is
     * shape.draft_slots. The shard never changes this value.
     */
    std::size_t draft_slots;
};

/*!
 * @brief The largest number of blocks of a layout that one request has.
 *
 * A layout of blocks that contain one page each has one block for each page of shape.max_context_window, and a
 * sliding window layout at most one block for each page of its window plus one. A recurrent state layout has
 * shape.draft_slots blocks for the step, the block of the state at the end of the head page, and the block of the
 * state at the end of a page that a step writes.
 *
 * @pre shape.page_size is at least 1.
 */
std::size_t layout_block_capacity(const block_descriptor& descriptor, const engine_shape& shape);

/*!
 * @brief Makes the table of a GPU with every entry 0. slots is shape.max_running_requests.
 *
 * @param descriptors The descriptors of the block layouts of this GPU, of the model followed by the draft model.
 * @param draft_hidden_dim The number of entries of a draft hidden state, or 0 when the engine has no draft model.
 * @param hidden_dtype The dtype of the hidden states of the model.
 * @pre check_block_descriptors(descriptors) is true.
 * @pre shape.draft_slots and shape.max_running_requests are at least 1.
 */
request_table make_request_table(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t draft_hidden_dim,
    at::ScalarType hidden_dtype,
    at::Device device
);

}  // namespace pulsarlm::core
