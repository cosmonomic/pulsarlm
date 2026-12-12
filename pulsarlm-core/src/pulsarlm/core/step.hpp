#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief What the host side of a shard adds to the request table for one step, and what the graph of the step needs
 * from the plan.
 *
 * Every other tensor is a part of buffer. The shard has one step_change in pinned host memory, which it fills, and
 * one on the GPU, which the graph reads, and copies the buffer of the first to the buffer of the second.
 */
struct step_change {
    at::Tensor buffer;  // uint8 [bytes]

    /*!
     * @brief The request slot of each request of the step, in the order of the requests. The entries after the last
     * request name the scratch request slot.
     */
    at::Tensor request_slots;  // int32 [max_running_requests]
    /*!
     * @brief The number of input tokens of each request. 0 after the last request.
     */
    at::Tensor input_token_counts;  // int32 [max_running_requests]
    /*!
     * @brief The input tokens of the prefill chunks, each at the position of the input token in the step. The other
     * positions have undefined contents.
     */
    at::Tensor prefill_tokens;  // int64 [size bucket]
    /*!
     * @brief The number of blocks at the end of the block list of each page layout of the request that the step
     * writes, from the block that contains the first input token of the request on.
     */
    at::Tensor written_block_counts;  // int32 [max_running_requests]

    /*!
     * @brief The blocks that the step appends to the block lists of page layouts. Entry i appends
     * appended_block_ptrs[i] to the blocks of layout appended_block_layouts[i] of the request
     * appended_block_request_slots[i], in the order of the entries. The entries after the last appended block name the
     * scratch request slot.
     */
    at::Tensor appended_block_request_slots;  // int32 [appended blocks]
    at::Tensor appended_block_layouts;  // int32 [appended blocks]
    /*!
     * @brief The position of each appended block after the end that its block list has before the step: 0 for the
     * first block that the step appends to the list, 1 for the second.
     */
    at::Tensor appended_block_offsets;  // int32 [appended blocks]
    at::Tensor appended_block_ptrs;  // int64 [appended blocks]

    /*!
     * @brief The blocks that the step puts in place of blocks of recurrent state layouts. Entry i writes
     * replaced_block_ptrs[i] at replaced_block_indices[i] in the request slot replaced_block_request_slots[i]. The
     * entries after the last replaced block name the scratch request slot.
     */
    at::Tensor replaced_block_request_slots;  // int32 [replaced blocks]
    at::Tensor replaced_block_indices;  // int32 [replaced blocks]
    at::Tensor replaced_block_ptrs;  // int64 [replaced blocks]

    /*!
     * @brief The number of blocks that each request of the step removes from the front of its list of each sliding
     * window layout, before the step appends blocks. 0 after the last request.
     */
    at::Tensor dropped_block_counts;  // int32 [max_running_requests, sliding window layouts]
};

/*!
 * @brief Queues the change of a step on the request table: the blocks that leave the front of the lists of sliding
 * window layouts, then the appended blocks of page layouts with their counts and their RoPE positions, and the
 * replaced blocks of recurrent state layouts.
 *
 * The first block that the step appends to a list has the RoPE position of the last block of the list plus
 * table.page_size, where the list is the list before the step removes blocks from its front, or 0 for a list that
 * has no block before the step. Each further appended block of the list is table.page_size later.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it. After the call, the scratch request slot of
 * table has no blocks.
 *
 * @param change The change of the step on the GPU of table.
 * @pre Every entry of change names a request slot of table, and every appended block fits in the capacity of its
 * layout.
 */
void apply_step_change(request_table& table, const step_change& change, c10::cuda::CUDAStream stream);

/*!
 * @brief Makes the change of a step of one size bucket with every entry 0.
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
step_change make_step_change(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t size_bucket,
    at::Device device
);

/*!
 * @brief Queues the batch of a step from the request table and the change of the step.
 *
 * The tensors of the batch are in the order of the requests of the step. request_token_ids has the size of the size
 * bucket of change. sequence_block_ptrs and sequence_rope_positions have as many entries as the request slots of the
 * requests of table have blocks together.
 *
 * The mass weight of an input token is 0 when the request evicts no page by its score, and when the history position
 * of the token is before the start of the mass window of the cycle of the request, which is the mass_tokens of the
 * request before the next cycle end. Otherwise input token i of a prefill chunk of n input tokens has the weight
 * a x (1 - a)^(n - 1 - i), with a the attention_mass_decay of the request, and an input token of a request that
 * reads its token of the table has the weight 1.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * @param change The change of the step on the GPU of table.
 * @pre apply_step_change has queued change on stream.
 */
batch make_batch(const request_table& table, const step_change& change, c10::cuda::CUDAStream stream);

/*!
 * @brief What the graph of a step reports to the host, in the order of the requests of the step.
 */
struct step_output {
    /*!
     * @brief The tokens that each request generated in the step: its accepted draft tokens, then its next token. The
     * entries after generated_counts tokens have undefined contents.
     */
    at::Tensor generated_tokens;  // int64 [max_running_requests, max_decode_tokens]
    /*!
     * @brief The number of tokens of generated_tokens that are valid. 0 for a request that does not generate.
     */
    at::Tensor generated_counts;  // int32 [max_running_requests]
};

/*!
 * @brief Makes the tensors that receive the output of a step in pinned host memory, with every entry 0.
 */
step_output make_host_step_output(const engine_shape& shape);

/*!
 * @brief Queues one step on stream: the change of the step on the table, the draft passes, the batch, the model,
 * the head, the verification of the draft tokens, the mass of the kept tokens in the accumulated mass, the keys and
 * values of the draft model for the kept tokens, the new state of the requests of the step in the table, and the
 * eviction of the requests whose cycle ends with the step.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * The call derives the kind of each request of the step from table.history_positions and table.params before the
 * step, with h the history position of the request and n its input token count. A request with h below its prefill
 * end position takes a prefill chunk, whose input tokens are in change.prefill_tokens. Every other request reads its
 * token of the table as its first input token, and drafts when n is above 1. The step draws the next token of a
 * request when h plus n is at least its prefill end position. The cycle of a request ends with the step when the
 * request evicts and h plus n is a multiple of its cycle_tokens.
 *
 * A request that drafts has the draft tokens of the step after its token of the table. The step keeps the first
 * input token and the accepted draft tokens of such a request, and its next token is the token that the verification
 * draws. A request that reads its token of the table without drafts keeps that token. A prefill chunk keeps all of
 * its input tokens. The call writes the next token of each request whose next token the step draws, and for every
 * request of the step its positions and the draft hidden state of its last kept token, to table.
 *
 * For every recurrent state layout, the call also turns the step blocks of each request of the step, so that the
 * block of the state after the last kept input token is the last step block. The call changes no other block of a
 * recurrent state layout.
 *
 * @param change The change of the step on the GPU of table.
 * @param drafter The draft sampler, or null when the engine has no draft model.
 * @param comm The communicator of this GPU, for evict_pages.
 * @param stop_tokens int64 [stop tokens] on the GPU of table, the tokens after which a request accepts no more
 * tokens.
 * @param num_drafts The number of draft tokens that the step samples for each request that drafts.
 * @param max_evicting_requests The largest number of requests whose cycle ends with the step, which is
 * shape.max_evicting_requests.
 * @param filters Whether a request of the step samples from fewer tokens than the vocabulary.
 * @pre The step has at least one request, and every request of the step has at least one input token and has
 * generated fewer tokens than its max_generated_tokens.
 * @pre num_drafts is at most table.max_decode_tokens minus 1, and 0 when drafter is null. A request that drafts has
 * num_drafts plus 1 input tokens.
 * @pre A prefill chunk has no input token at or after the prefill end position of its request.
 * @pre No request of the step has an input token after its next cycle end.
 * @pre A request whose last input token is the last token before its next cycle end is a prefill chunk or has one
 * input token. At most max_evicting_requests requests of the step have such a last input token.
 * @pre The preconditions of evict_pages.
 */
step_output queue_step(
    request_table& table,
    const step_change& change,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const communicator& comm,
    const at::Tensor& stop_tokens,
    std::int64_t num_drafts,
    std::size_t max_evicting_requests,
    bool filters,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
