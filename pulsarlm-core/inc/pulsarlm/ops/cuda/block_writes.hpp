#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream one kernel that writes the entry of each input token of a batch into the block
 * of each layout that contains the RoPE position of the input token.
 *
 * Input token i of request r has the RoPE position P = request_rope_positions[d, r] + i in row d. The block of the
 * input token in row d is the block b among sequence_block_ptrs[sequence_offsets[d, r] .. sequence_offsets[d, r + 1])
 * with sequence_rope_positions[b] <= P < sequence_rope_positions[b] + page_size. The op copies
 * source[request_offsets[r] + i, d] to the address sequence_block_ptrs[b] + offset + (P - sequence_rope_positions[b])
 * × entry bytes, where entry bytes is the number of bytes of source[0, 0]. The op writes nothing for the padding
 * tokens and nothing for requests without input tokens.
 *
 * @param source [input tokens, rows, ...]. Each entry source[t, d] is contiguous, and the row dimension can have the
 * stride 0, so that one entry per input token goes into every row.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [rows, max_running_requests], the rows of the layouts that the entries go into.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param sequence_rope_positions int32 [sequence blocks].
 * @param sequence_offsets int32 [rows, max_running_requests + 1], the rows of the layouts that the entries go into.
 * @param page_size The number of positions in one block.
 * @param offset The byte offset in a block of the tensor that the entries go into.
 * @pre The blocks of each request and row are in ascending order of RoPE position, and contain the RoPE position of
 * every input token of the request in that row.
 * @pre Every block pointer plus offset, and the entry bytes, are multiples of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or when an entry of source is not contiguous.
 */
void write_blocks(
    const at::Tensor& source,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t offset
);

}  // namespace pulsarlm::ops::cuda
