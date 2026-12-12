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
     * @brief The request id of each request of the step, in the order of the requests. The entries after the last
     * request name the scratch row.
     */
    at::Tensor request_ids;  // int32 [max_running_requests]
    /*!
     * @brief The number of input tokens of each request. 0 after the last request.
     */
    at::Tensor input_token_counts;  // int32 [max_running_requests]
    /*!
     * @brief Whether the first input token of the request is its token of the request table. The input tokens after
     * it are the draft tokens of the step. Otherwise the input tokens are a prefill chunk in prefill_tokens.
     */
    at::Tensor reads_table_tokens;  // bool [max_running_requests]
    /*!
     * @brief Whether the step drafts tokens for the request and verifies them. Such a request has reads_table_tokens
     * set and one input token more than the step has drafts.
     */
    at::Tensor drafts;  // bool [max_running_requests]
    /*!
     * @brief Whether the step samples the next token of the request. false for a prefill chunk that does not
     * complete the tokens that the request computes before it generates.
     */
    at::Tensor generates;  // bool [max_running_requests]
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
     * @brief The request ids of the requests of the step whose eviction cycle ends with the step. The step keeps every
     * input token of such a request, and the last of them is the last token before a cycle end of the request. The
     * entries after the last such request name the scratch row.
     */
    at::Tensor evicting_request_ids;  // int32 [max_evicting_requests]

    /*!
     * @brief The blocks that the step appends to the block lists of page layouts. Entry i appends
     * appended_block_ptrs[i] to the blocks of layout appended_block_layouts[i] of the request
     * appended_block_request_ids[i], in the order of the entries. The entries after the last appended block name the
     * scratch row.
     */
    at::Tensor appended_block_request_ids;  // int32 [appended blocks]
    at::Tensor appended_block_layouts;  // int32 [appended blocks]
    /*!
     * @brief The position of each appended block after the end that its block list has before the step: 0 for the
     * first block that the step appends to the list, 1 for the second.
     */
    at::Tensor appended_block_offsets;  // int32 [appended blocks]
    at::Tensor appended_block_ptrs;  // int64 [appended blocks]

    /*!
     * @brief The blocks that the step puts in place of blocks of recurrent state layouts. Entry i writes
     * replaced_block_ptrs[i] at replaced_block_indices[i] in the row of the request replaced_block_request_ids[i].
     * The entries after the last replaced block name the scratch row.
     */
    at::Tensor replaced_block_request_ids;  // int32 [replaced blocks]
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
 * The call reads nothing on the host, so a CUDA graph can capture it. After the call, the scratch row of table has
 * no blocks.
 *
 * @param change The change of the step on the GPU of table.
 * @pre Every entry of change names a row of table, and every appended block fits in the capacity of its layout.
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
 * bucket of change. sequence_block_ptrs and sequence_rope_positions have as many entries as the rows of the requests
 * of table have blocks together.
 *
 * The mass weight of an input token is 0 when the request evicts no page by its score, and when the history position
 * of the token is before the start of the mass window of the cycle of the request, which is table.mass_tokens before
 * the next cycle end. Otherwise input token i of a prefill chunk of n input tokens has the weight a x (1 - a)^(n - 1
 * - i), with a the entry of table.attention_mass_decays of the request, and an input token of a request that reads
 * its token of the table has the weight 1.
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
    at::Tensor generated_tokens;  // int64 [max_running_requests, draft_slots]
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
 * eviction of the requests that change.evicting_request_ids names.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * A request that drafts has its token of the table as its first input token and the draft tokens of the step after
 * it. The step keeps the first input token and the accepted draft tokens of such a request, and its next token is
 * the token that the verification draws. A request whose input token is its token of the table without drafts keeps
 * that token. A prefill chunk keeps all of its input tokens. The verification draws the next token of every request
 * that generates. The call writes the next token of each request that generates, and for every request of the step
 * its positions, its draw count, its remaining tokens and the draft hidden state of its last kept token, to the row
 * of the request in table.
 *
 * For every recurrent state layout, the call also turns the draft slots of each request of the step, so that the
 * block of the state after the last kept input token is the block of the last draft slot. The call changes no other
 * block of a recurrent state layout.
 *
 * @param change The change of the step on the GPU of table.
 * @param drafter The draft sampler, or null when the engine has no draft model.
 * @param comm The communicator of this GPU, for evict_pages.
 * @param stop_tokens int64 [stop tokens] on the GPU of table, the tokens after which a request accepts no more
 * tokens.
 * @param num_drafts The number of draft tokens that the step samples for each request that drafts.
 * @param filters Whether a request of the step samples from fewer tokens than the vocabulary.
 * @pre The step has at least one request, and every request of the step has at least one input token and at least
 * one remaining token.
 * @pre num_drafts is at most the draft slots of table minus 1, and 0 when drafter is null.
 * @pre No request of the step has an input token after its next cycle end.
 * @pre A request whose last input token is the last token before its next cycle end is a prefill chunk or has one input
 * token, and change.evicting_request_ids names its request id. change.evicting_request_ids names no other request id.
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
    bool filters,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
