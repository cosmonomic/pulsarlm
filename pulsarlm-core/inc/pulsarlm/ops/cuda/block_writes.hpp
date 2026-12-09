#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream one kernel that writes the key and the value of each input token of a batch
 * into the block of each layout that contains the input token.
 *
 * Input token i of request r has the RoPE position P = request_rope_positions[r] + i. With j =
 * request_rope_positions[r] mod page_size, the block of the input token in row d is sequence_block_ptrs[
 * request_block_offsets[d, r] + (j + i) / page_size], and the index of the input token in the block is P mod
 * page_size. The op copies keys[request_offsets[r] + i, d] to the address block + key_offset + index × key bytes, and
 * values[request_offsets[r] + i, d] to the address block + value_offset + index × value bytes, where key bytes is the
 * number of bytes of keys[0, 0] and value bytes the number of bytes of values[0, 0]. The op writes nothing for the
 * padding tokens and nothing for requests without input tokens.
 *
 * @param keys [input tokens, rows, ...]. Each entry keys[t, d] is contiguous.
 * @param values [input tokens, rows, ...]. Each entry values[t, d] is contiguous.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests].
 * @param request_block_offsets int32 [rows, max_running_requests], the rows of the layouts that the keys and values
 * go into.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param page_size The number of positions in one block.
 * @param key_offset The byte offset of the keys in a block.
 * @param value_offset The byte offset of the values in a block.
 * @pre The input tokens of each request lie in consecutive blocks of each row from request_block_offsets[d, r] on,
 * one block per page.
 * @pre The keys and the values do not overlap in a block.
 * @pre Every block pointer plus key_offset and plus value_offset, and the bytes of keys[0, 0] and of values[0, 0], are
 * multiples of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or when an entry of keys or values is not
 * contiguous.
 */
void write_kvs(
    const at::Tensor& keys,
    const at::Tensor& values,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset
);

/*!
 * @brief Queues on the current stream one kernel that writes the key of each input token of a batch into the block of
 * each layout that contains the input token, for layouts whose keys are the values.
 *
 * The op writes the keys as ops::cuda::write_kvs writes them, and writes no values.
 *
 * @pre The preconditions of ops::cuda::write_kvs that concern the keys hold.
 * @throws c10::Error When a tensor has another dtype, shape or device, or when an entry of keys is not contiguous.
 */
void write_keys(
    const at::Tensor& keys,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t key_offset
);

/*!
 * @brief Queues on the current stream one kernel that writes the index key of each input token of a batch into the
 * block of the index key layout of a layer that contains the input token.
 *
 * The op finds the block and the index of an input token as ops::cuda::write_kvs finds them in a single row, and
 * copies index_keys[request_offsets[r] + i] to the address block + index_key_offset + index × index key bytes, where
 * index key bytes is the number of bytes of index_keys[0]. The op writes nothing for the padding tokens and nothing
 * for requests without input tokens.
 *
 * @param index_keys [input tokens, index_head_dim]. Each row is contiguous.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests].
 * @param request_block_offsets int32 [max_running_requests], the row of the index key layout.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param page_size The number of positions in one block.
 * @param index_key_offset The byte offset of the index keys in a block.
 * @pre The input tokens of each request lie in consecutive blocks from request_block_offsets[r] on, one block per page.
 * @pre Every block pointer plus index_key_offset, and the bytes of index_keys[0], are multiples of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or when a row of index_keys is not contiguous.
 */
void write_index_keys(
    const at::Tensor& index_keys,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t index_key_offset
);

/*!
 * @brief Queues on the current stream one kernel that writes the final hidden state of each input token of a batch at
 * the last position of a page into the block of the hidden state layout for that page.
 *
 * The op finds the block and the index of an input token as ops::cuda::write_kvs finds them in a single row. When the
 * index is page_size - 1, the op copies hidden_states[request_offsets[r] + i] to the address block + offset. The op
 * writes nothing for the other input tokens, nothing for the padding tokens and nothing for requests without input
 * tokens.
 *
 * @param hidden_states [input tokens, hidden dim]. Each row is contiguous.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests].
 * @param request_block_offsets int32 [max_running_requests], the row of the hidden state layout.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param page_size The number of positions in one page.
 * @param offset The byte offset of the hidden state in a block.
 * @pre The input tokens of each request lie in consecutive blocks from request_block_offsets[r] on, one block per page.
 * @pre Every block pointer plus offset, and the bytes of hidden_states[0], are multiples of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or when a row of hidden_states is not
 * contiguous.
 */
void write_hidden_states(
    const at::Tensor& hidden_states,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t offset
);

/*!
 * @brief Queues on the current stream one kernel that reads, for each request r with reads[r] set, the hidden state
 * at the position before its first input token from the block of the hidden state layout for that page.
 *
 * The block is sequence_block_ptrs[request_block_offsets[r] - 1], and the hidden state lies at offset bytes in it. A
 * request whose first input token is at RoPE position 0 reads zeros, and a request without reads[r] has undefined
 * contents.
 *
 * @param reads bool [max_running_requests].
 * @param request_rope_positions int64 [max_running_requests].
 * @param request_block_offsets int32 [max_running_requests], the row of the hidden state layout.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param offset The byte offset of the hidden state in a block.
 * @pre For each request r with reads[r] set and a first input token past position 0, that token starts a page, and
 * the block of the page before it lies right before request_block_offsets[r] in sequence_block_ptrs.
 * @pre Every block pointer plus offset is a multiple of 16 bytes.
 * @return [max_running_requests, hidden_dim] in dtype.
 * @throws c10::Error When a tensor has another dtype, shape or device.
 */
at::Tensor read_hidden_states(
    const at::Tensor& reads,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t offset,
    std::int64_t hidden_dim,
    at::ScalarType dtype
);

/*!
 * @brief Queues on the current stream one kernel that writes the key groups that the input tokens of a batch complete,
 * for the index key layout of a layer.
 *
 * A key group consists of ratio consecutive index keys of one block. For each input token whose RoPE position is the
 * last position of a key group, the op reads the ratio index keys of that key group from the block of the input token,
 * takes their mean x in fp32 rounded to dtype, computes x × rsqrt(mean(x²) + eps) × norm_weight in fp32 rounded to
 * dtype, and writes the result, unrotated, at key_group_offset + (index of the key group in the block) × index_head_dim
 * × element bytes. The op finds the block of an input token as ops::cuda::write_index_keys finds it. The op runs for
 * every such input token, including an input token at a position that an earlier step already wrote, so a key group
 * that rejected drafts completed is computed again from the corrected index keys.
 *
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests].
 * @param request_block_offsets int32 [max_running_requests], the row of the layer's index key layout.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param page_size The number of positions in one block.
 * @param ratio The number of index keys in one key group.
 * @param index_key_offset The byte offset of the index keys, [page_size, index_head_dim], in a block.
 * @param key_group_offset The byte offset of the key groups, [page_size / ratio, index_head_dim], in a block.
 * @param norm_weight fp32 [index_head_dim], the weight of the RMSNorm, which multiplies the normalized mean.
 * @param eps The epsilon of the RMSNorm.
 * @param dtype The dtype of the index keys and of the key groups, float16 or bfloat16.
 * @pre ratio divides page_size.
 * @pre The input tokens of each request lie in consecutive blocks from request_block_offsets[r] on, one block per page.
 * @pre ops::cuda::write_index_keys has written the index keys of the batch before this op runs on the stream, and qsa
 * reads the key groups after this op.
 * @pre Every block pointer plus index_key_offset and plus key_group_offset is a multiple of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
void write_key_groups(
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t ratio,
    std::int64_t index_key_offset,
    std::int64_t key_group_offset,
    const at::Tensor& norm_weight,
    double eps,
    at::ScalarType dtype
);

}  // namespace pulsarlm::ops::cuda
