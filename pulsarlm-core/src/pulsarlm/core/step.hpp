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
 * @brief The request slots, the input tokens and the new blocks of one step, on the GPU of the request table.
 */
struct queue_step_params {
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
     * @brief The blocks that the host gives to the block lists of page layouts before the step. Entry i appends
     * appended_block_ptrs[i] to the blocks of layout appended_block_layouts[i] of the request slot
     * appended_block_request_slots[i], in the order of the entries. The entries after the last appended block name
     * the scratch request slot. A block that the step does not write stays in the list as the block of a later page
     * of the request.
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
     * @brief The blocks that the host puts in place of blocks of recurrent state layouts before the step. Entry i
     * writes replaced_block_ptrs[i] at replaced_block_indices[i] in the request slot
     * replaced_block_request_slots[i]. The entries after the last replaced block name the scratch request slot.
     */
    at::Tensor replaced_block_request_slots;  // int32 [replaced blocks]
    at::Tensor replaced_block_indices;  // int32 [replaced blocks]
    at::Tensor replaced_block_ptrs;  // int64 [replaced blocks]
};

/*!
 * @brief Queues the new blocks of a step on the request table: the appended blocks of page layouts with their
 * counts and their RoPE positions, and the replaced blocks of recurrent state layouts.
 *
 * The first block that the step appends to a list has the RoPE position of the last block of the list plus
 * table.page_size, or 0 for a list that has no block. Each further appended block of the list is table.page_size
 * later.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it. After the call, the scratch request slot of
 * table has no blocks.
 *
 * @pre Every entry of params names a request slot of table, and every appended block fits in the capacity of its
 * layout.
 */
void add_blocks(request_table& table, const queue_step_params& params, c10::cuda::CUDAStream stream);

/*!
 * @brief Queues the batch of a step from the request table and the params of the step.
 *
 * The tensors of the batch are in the order of the requests of the step. request_token_ids has the size of
 * params.prefill_tokens. sequence_block_ptrs and sequence_rope_positions have as many entries as the request slots
 * of the requests of table have blocks together.
 *
 * In a layout with one block per page and in a sliding window layout, the block that contains the first input token
 * of a request is the block whose RoPE position is the RoPE position of the request rounded down to a multiple of
 * table.page_size. The blocks after it in the list contain the later input tokens, one page per block.
 *
 * The mass weight of an input token is 0 when the request evicts no page by its score, when the history position
 * of the token is before the start of the mass window of the cycle of the request, which is the mass_tokens of the
 * request before the next cycle end, and when the history position of the token is before the mass_start_position
 * of the request. Otherwise input token i of a prefill chunk of n input tokens has the weight
 * a x (1 - a)^(n - 1 - i), with a the attention_mass_decay of the request, and an input token of a request that
 * reads its token of the table has the weight 1.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * @pre add_blocks has queued params on stream.
 * @pre Every list of a layout with one block per page and of a sliding window layout of each request of the step
 * has the block of every page that an input token of the request is in.
 */
batch make_batch(const request_table& table, const queue_step_params& params, c10::cuda::CUDAStream stream);

/*!
 * @brief What the graph of a step writes for the host, in the order of the requests of the step.
 */
struct queue_step_output {
    /*!
     * @brief The tokens that each request generated in the step: its accepted draft tokens, then its next token. The
     * entries after generated_counts tokens have undefined contents.
     */
    at::Tensor generated_tokens;  // int64 [max_running_requests, max_decode_tokens]
    /*!
     * @brief The number of tokens of generated_tokens that are valid. 0 for a request that does not generate.
     */
    at::Tensor generated_counts;  // int32 [max_running_requests]
    /*!
     * @brief The number of blocks that the step removed from the front of the list of each sliding window layout of
     * each request, the layouts in the order of the descriptors. 0 after the last request.
     */
    at::Tensor dropped_block_counts;  // int32 [max_running_requests, sliding window layouts]
};

/*!
 * @brief Queues one step on stream: the new blocks of the step on the table, the removal of the sliding window
 * blocks that the requests have passed, the draft passes, the batch, the model, the head, the verification of the
 * draft tokens, the mass of the kept tokens in the accumulated mass, the keys and values of the draft model for the
 * kept tokens, and the new state of the requests of the step in the table.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * The call derives the kind of each request of the step from table.history_positions and table.params before the
 * step, with h the history position of the request and n its input token count. A request with h below its prefill
 * end position takes a prefill chunk, whose input tokens are in params.prefill_tokens. Every other request reads its
 * token of the table as its first input token, and drafts when n is above 1. The step draws the next token of a
 * request when h plus n is at least its prefill end position.
 *
 * A request whose token of the table is a stop token, and that would read that token as its first input token,
 * takes no part in the step. The step computes no input token of such a request, generates no token for the
 * request, and leaves the state of the request in table as before the step. The blocks that params adds for the
 * request stay in the lists of the request.
 *
 * A request that drafts has the draft tokens of the step after its token of the table. The step keeps the first
 * input token and the accepted draft tokens of such a request, and its next token is the token that the verification
 * draws. A request that reads its token of the table without drafts keeps that token. A prefill chunk keeps all of
 * its input tokens. The call writes the next token of each request whose next token the step draws, and for every
 * request of the step its positions and the draft hidden state of its last kept token, to table.
 *
 * After the call has added the new blocks, the call removes from the front of the list of each sliding window
 * layout of each request of the step the blocks whose pages end at or before h minus the window of the layout, and
 * writes their number to the output.
 *
 * For every recurrent state layout, the call also turns the decode blocks of each request of the step, so that the
 * block of the state after the last kept input token is the last decode block. The call changes no other block of a
 * recurrent state layout.
 *
 * @param drafter The draft sampler, or null when the engine has no draft model.
 * @param stop_tokens int64 [stop tokens] on the GPU of table, the tokens that end a request. A stop token that a
 * request generates is the last token that the request generates, and no step computes that token as an input token.
 * @param num_drafts The number of draft tokens that the step samples for each request that drafts.
 * @param filters Whether a request of the step samples from fewer tokens than the vocabulary.
 * @pre The step has at least one request, and every request of the step has at least one input token and has
 * generated fewer tokens than its max_generated_tokens.
 * @pre num_drafts is at most table.max_decode_tokens minus 1, and 0 when drafter is null. A request that drafts has
 * num_drafts plus 1 input tokens.
 * @pre A prefill chunk has no input token at or after the prefill end position of its request.
 * @pre No request of the step has an input token after its next cycle end.
 * @pre A request whose last input token is the last token before its next cycle end is a prefill chunk or has one
 * input token.
 * @pre The preconditions of add_blocks and make_batch.
 */
queue_step_output queue_step(
    request_table& table,
    const queue_step_params& params,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const at::Tensor& stop_tokens,
    std::int64_t num_drafts,
    bool filters,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
