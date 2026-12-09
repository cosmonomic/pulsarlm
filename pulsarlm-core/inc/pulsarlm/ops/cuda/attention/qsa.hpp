#pragma once

#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues on the current stream the query-sparse attention of the input tokens of a batch, and writes the
 * attention mass of the input tokens on each block.
 *
 * Input token i of request r has the RoPE position P = request_rope_positions[r] + i. For the local KV head k, the
 * input token scores every complete key group of request r in each block of the index key layout for a page that row k
 * of sequence_offsets also lists, that is, a block whose first RoPE position is the first RoPE position of a block in
 * row k. A key group is complete when its last RoPE position is at most P. The score of a key group is index_scale
 * times the sum over the index heads of relu(index query · key group), after the op rotates the index query and the key
 * group to P and to the RoPE position of the first index key of the key group, with index_theta and
 * index_partial_rotary_factor in the convention of ops::rope_parameters, with cos and sin rounded to the dtype of q.
 * For KV head k, the input token selects the min(top_key_groups, scored key groups) key groups with the highest scores,
 * the key group with the lower position first among equal scores, and the key group that contains P. The input token
 * then attends the keys of KV head k at most at P in the selected key groups as gqa attends keys, and the op writes the
 * mass as gqa writes it.
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param index_queries [input tokens, index heads, index_head_dim], normalized and unrotated, in the dtype of q,
 * with at most 64 index heads and an index_head_dim of 64, 128, 256 or 512.
 * @param request_rope_positions int64 [max_running_requests].
 * @param sequence_offsets int32 [local KV heads, max_running_requests + 1], the rows of the layer's kv layouts.
 * @param index_sequence_offsets int32 [max_running_requests + 1], the row of the layer's index key layout, which
 * follows the kv layouts of the layer.
 * @param key_group_offset The byte offset of the key groups in a block of an index key layout.
 * @param ratio The number of positions in one key group.
 * @param top_key_groups The largest number of complete key groups that one input token selects.
 * @param max_context_window The bound on positions that make_model takes, which bounds the scratch memory of the op.
 * @param index_scale The factor of the scores, not negative.
 * @param counters int32 [at least qsa_counters(blocks)] zeros, where blocks is the number of blocks that the rows of
 * sequence_offsets list together. The op leaves the counters zero.
 * @pre The row of index_sequence_offsets lists, in ascending order of RoPE position, a block for every page that a row
 * of sequence_offsets lists.
 * @pre write_key_groups has written every key group that an input token scores.
 * @pre ratio divides page_size.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The other parameters and preconditions are those of gqa.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
qsa(const at::Tensor& q,
    const at::Tensor& index_queries,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_mass_weights,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_sequence_offsets,
    const at::Tensor& sequence_mass_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale,
    std::int64_t draft_slots,
    std::int64_t mass_head_offset,
    std::int64_t mass_column_stride,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm);

/*!
 * @return The number of counters that qsa needs for calls whose rows of sequence_offsets list at most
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
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor draft_qsa(
    const at::Tensor& q,
    const at::Tensor& index_queries,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_sequence_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale
);

}  // namespace pulsarlm::ops::cuda::attention
