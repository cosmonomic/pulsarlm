#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <span>

#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief What the host side of a shard adds to the request table for one step, and what the graph of the step needs
 * from the plan.
 *
 * Every other tensor is a part of buffer. The shard has one step_changes in pinned host memory, which it fills, and
 * one on the GPU, which the graph reads, and copies the buffer of the first to the buffer of the second.
 */
struct step_changes {
    at::Tensor buffer;  // uint8 [bytes]

    /*!
     * @brief The slot of each request of the step, in the order of the requests. The entries after the last request
     * are the scratch slot.
     */
    at::Tensor request_slot_ids;  // int32 [max_running_requests]
    /*!
     * @brief The number of input tokens of each request. 0 after the last request.
     */
    at::Tensor input_token_counts;  // int32 [max_running_requests]
    /*!
     * @brief Whether the input tokens of the request are tokens of the request table. Otherwise they are a prefill
     * chunk in prefill_tokens.
     */
    at::Tensor reads_table_tokens;  // bool [max_running_requests]
    /*!
     * @brief Whether the step samples the next token of the request. false for a prefill chunk that does not
     * complete the tokens that the request computes before it generates.
     */
    at::Tensor generates;  // bool [max_running_requests]
    /*!
     * @brief Whether the first input token of the request has no draft key yet, which is the case in the first step
     * of a request and in the first step after a resume.
     */
    at::Tensor reads_hidden_state_block;  // bool [max_running_requests]
    /*!
     * @brief The input tokens of the prefill chunks, each at the position of the input token in the step. The other
     * positions have undefined contents.
     */
    at::Tensor prefill_tokens;  // int64 [size bucket]
    /*!
     * @brief For a request that does not generate, the token that the request computes first in its next step.
     */
    at::Tensor next_prefill_tokens;  // int64 [max_running_requests]
    /*!
     * @brief The number of blocks at the end of the block list of each page layout of the request that the step
     * writes, from the block that contains the first input token of the request on.
     */
    at::Tensor written_block_counts;  // int32 [max_running_requests]

    /*!
     * @brief The blocks that the step appends to the block lists of page layouts. Entry i appends
     * appended_block_ptrs[i] to the blocks of layout appended_block_layouts[i] of slot appended_block_slots[i], in
     * the order of the entries. The entries after the last appended block name the scratch slot.
     */
    at::Tensor appended_block_slots;  // int32 [appended blocks]
    at::Tensor appended_block_layouts;  // int32 [appended blocks]
    /*!
     * @brief The position of each appended block after the end that its block list has before the step: 0 for the
     * first block that the step appends to the list, 1 for the second.
     */
    at::Tensor appended_block_offsets;  // int32 [appended blocks]
    at::Tensor appended_block_ptrs;  // int64 [appended blocks]
    at::Tensor appended_block_rope_positions;  // int32 [appended blocks]

    /*!
     * @brief The blocks that the step puts in place of blocks of recurrent state layouts. Entry i writes
     * replaced_block_ptrs[i] at replaced_block_indices[i] in the row of slot replaced_block_slots[i]. The entries
     * after the last replaced block name the scratch slot.
     */
    at::Tensor replaced_block_slots;  // int32 [replaced blocks]
    at::Tensor replaced_block_indices;  // int32 [replaced blocks]
    at::Tensor replaced_block_ptrs;  // int64 [replaced blocks]
};

/*!
 * @brief Queues the changes of a step on the request table: the appended blocks of page layouts with their counts,
 * and the replaced blocks of recurrent state layouts.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it. After the call, the scratch row of table has
 * no blocks.
 *
 * @param changes The changes on the GPU of table.
 * @pre Every entry of changes names a slot of table or the scratch slot, and every appended block fits in the
 * capacity of its layout.
 */
void apply_step_changes(request_table& table, const step_changes& changes, c10::cuda::CUDAStream stream);

/*!
 * @brief Makes the changes of a step of one size bucket with every entry 0.
 *
 * The appended blocks have room for ceil(size_bucket / shape.page_size) + shape.max_running_requests blocks for each
 * layout that is no recurrent state layout. The replaced blocks have room for 2 x shape.max_running_requests blocks
 * for each recurrent state layout.
 *
 * @param descriptors The descriptors of the block layouts of this GPU, of the model followed by the draft model.
 * @param size_bucket The number of input tokens of the size bucket.
 * @param device A GPU, or the CPU device, in which case pinned host memory contains the buffer.
 * @pre shape.page_size and shape.max_running_requests are at least 1.
 */
step_changes make_step_changes(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t size_bucket,
    at::Device device
);

}  // namespace pulsarlm::core
