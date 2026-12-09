#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief The input tokens of the requests of a batch.
 *
 * Input token i of request r is row request_offsets[r] + i of the input, with the RoPE position
 * request_rope_positions[r] + i. The input tokens past request_offsets[max_running_requests] are padding.
 */
struct token_list {
    at::Tensor request_offsets;  // int32 [max_running_requests + 1]
    at::Tensor request_rope_positions;  // int64 [max_running_requests]
};

/*!
 * @brief The blocks that an attention op reads, in rows of one KV head each.
 *
 * The blocks of row k and request r are sequence_block_ptrs[sequence_offsets[k, r] .. sequence_offsets[k, r + 1]),
 * in ascending order of RoPE position. The key at index t in block b has the RoPE position
 * sequence_rope_positions[b] + t. A block contains page_size positions.
 */
struct block_list {
    at::Tensor sequence_block_ptrs;  // int64 [sequence blocks]
    at::Tensor sequence_rope_positions;  // int32 [sequence blocks]
    at::Tensor sequence_offsets;  // int32 [rows, max_running_requests + 1]
    std::int64_t page_size;
};

/*!
 * @brief The blocks that a write op writes.
 *
 * The input tokens of request r lie in consecutive blocks of row d from sequence_block_ptrs[request_block_offsets[d,
 * r]] on, one block per page, and a block contains page_size positions. With j = request_rope_positions[r] mod
 * page_size, input token i of request r lies in row d in the block sequence_block_ptrs[request_block_offsets[d, r] +
 * (j + i) / page_size], at the index P mod page_size, where P is the RoPE position of the input token. An op that
 * writes a single row takes request_block_offsets as int32 [max_running_requests], and the row of each request r is
 * request_block_offsets[r].
 */
struct written_block_list {
    at::Tensor request_block_offsets;  // int32 [rows, max_running_requests]
    at::Tensor sequence_block_ptrs;  // int64 [sequence blocks]
    std::int64_t page_size;
};

/*!
 * @brief The blocks of a recurrent state layout that the input tokens of a batch read and write.
 *
 * Input token i of request r is row request_offsets[r] + i of the input, with the history position
 * request_history_positions[r] + i. The input tokens past request_offsets[max_running_requests] are padding. A page
 * contains page_size positions, and input token i ends a page when its history position plus 1 is a multiple of
 * page_size.
 *
 * The blocks of request r are sequence_block_ptrs[e .. sequence_offsets[r + 1]) with e = sequence_offsets[r]. The
 * blocks start with the draft_slots slots e .. e + draft_slots - 1 of the request, followed by the block of the head
 * page end at e + draft_slots. When the input tokens of the request cross the end of a page, the block of that page end
 * follows at e + draft_slots + 1. sequence_offsets is the row of the recurrent state layout of the layer.
 */
struct recurrent_state_block_list {
    at::Tensor request_offsets;  // int32 [max_running_requests + 1]
    at::Tensor request_history_positions;  // int64 [max_running_requests]
    at::Tensor sequence_block_ptrs;  // int64 [sequence blocks]
    at::Tensor sequence_offsets;  // int32 [max_running_requests + 1]
    std::int64_t page_size;
    std::int64_t draft_slots;
};

/*!
 * @brief The attention mass that an attention op writes for the blocks of a block_list.
 *
 * Column j of request r is input token j when the request has at most draft_slots input tokens, and column 0 for every
 * input token of a request with more input tokens. Each block has draft_slots mass columns, and one mass column of a
 * block starts mass_column_stride elements after the previous mass column. For row k of the block_list, the mass
 * segment starts at sequence_mass_offsets[k, 0] in sequence_mass and is [blocks, draft_slots, mass_column_stride], and
 * the norm segment starts at sequence_mass_offsets[k, 1] in sequence_mass_norm and is [blocks, draft_slots], with the
 * blocks of the segments in the order of the sequence_offsets of the block_list. The mass of query head g of KV head
 * k on this GPU, counted from 0, lies at index mass_head_offset + g of a mass column. The mass weight of input token t
 * is request_mass_weights[t], which is not negative.
 */
struct mass_output {
    at::Tensor request_mass_weights;  // fp32 [input tokens]
    at::Tensor sequence_mass_offsets;  // int64 [rows, 2]
    std::int64_t draft_slots;
    std::int64_t mass_head_offset;
    std::int64_t mass_column_stride;
    at::Tensor sequence_mass;  // fp32 [mass elements]
    at::Tensor sequence_mass_norm;  // fp32 [mass norm elements]
};

}  // namespace pulsarlm::ops::cuda
