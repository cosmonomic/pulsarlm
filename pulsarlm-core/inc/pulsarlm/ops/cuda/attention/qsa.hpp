#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues on the current stream the query-sparse attention of the input tokens of a batch, and writes the
 * attention mass of the input tokens on each block.
 *
 * Input token i of request r has the RoPE position P that tokens gives. For the local KV head k, the input token
 * scores every complete key group of request r in each block of the index key layout for a page that row k of
 * blocks.sequence_offsets also lists, that is, a block whose first RoPE position is the first RoPE position of a block
 * in row k. A key group is complete when its last RoPE position is at most P. The score of a key group is index_scale
 * times the sum over the index heads of relu(index query · key group), after the op rotates the index query and the key
 * group to P and to the RoPE position of the first index key of the key group, with index_rope_turns, the result of
 * ops::make_rope_turns for index_head_dim, with cos and sin rounded to the dtype of q. For KV head k, the input
 * token selects the min(top_key_groups, scored key groups) key groups with the highest scores, the key group with
 * the lower position first among equal scores, and the key group that contains P. The input token then attends the
 * keys of KV head k at most at P in the selected key groups as gqa attends keys, and the op writes the mass as gqa
 * writes it.
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param index_queries [input tokens, index heads, index_head_dim], normalized and unrotated, in the dtype of q,
 * with at most 64 index heads and an index_head_dim of 64, 128, 256 or 512.
 * @param tokens The input tokens of the batch.
 * @param blocks The blocks of the kv layouts of the layer, one row per local KV head.
 * @param index_sequence_offsets int32 [1, max_running_requests + 1], the row of the layer's index key layout, which
 * follows the kv layouts of the layer. The row indexes blocks.sequence_block_ptrs and blocks.sequence_rope_positions.
 * @param key_group_offset The byte offset of the key groups in a block of an index key layout.
 * @param ratio The number of positions in one key group.
 * @param top_key_groups The largest number of complete key groups that one input token selects.
 * @param max_context_window The bound on positions that make_model takes, which bounds the scratch memory of the op.
 * @param index_scale The factor of the scores, not negative.
 * @param counters int32 [at least qsa_counters(blocks)] zeros, where blocks is the number of blocks that the rows of
 * blocks.sequence_offsets list together. The op leaves the counters zero.
 * @pre The one row of index_sequence_offsets lists, in ascending order of RoPE position, a block for every page that a
 * row of blocks.sequence_offsets lists.
 * @pre write_key_groups has written every key group that an input token scores.
 * @pre ratio divides blocks.page_size.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre rope_turns is contiguous int64 [head_dim / 2] on the device of q.
 * @pre index_rope_turns is contiguous int64 [index_head_dim / 2] on the device of index_queries.
 * @pre The other parameters and preconditions are those of gqa.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
qsa(const at::Tensor& q,
    const at::Tensor& index_queries,
    const token_list& tokens,
    const block_list& blocks,
    const at::Tensor& index_sequence_offsets,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,  // int64 [head_dim / 2]
    double scale,
    const at::Tensor& index_rope_turns,  // int64 [index_head_dim / 2]
    double index_scale,
    mass_output& mass,
    at::Tensor& counters);

/*!
 * @return The number of counters that qsa needs for calls whose rows of blocks.sequence_offsets list at most
 * max_sequence_blocks blocks together.
 */
std::int64_t qsa_counters(std::int64_t max_sequence_blocks);

/*!
 * @brief Queues on the current stream the query-sparse attention of the input tokens of a batch over the blocks of a
 * draft head, without mass.
 *
 * The input tokens, the blocks, the selection and the result are those of qsa. The op measures no mass.
 *
 * @pre The preconditions of qsa that do not concern the mass hold.
 * @pre rope_turns is contiguous int64 [head_dim / 2] on the device of q.
 * @pre index_rope_turns is contiguous int64 [index_head_dim / 2] on the device of index_queries.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor draft_qsa(
    const at::Tensor& q,
    const at::Tensor& index_queries,
    const token_list& tokens,
    const block_list& blocks,
    const at::Tensor& index_sequence_offsets,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,  // int64 [head_dim / 2]
    double scale,
    const at::Tensor& index_rope_turns,  // int64 [index_head_dim / 2]
    double index_scale
);

}  // namespace pulsarlm::ops::cuda::attention
