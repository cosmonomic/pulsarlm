#pragma once

#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues on the current stream the grouped-query attention of the input tokens of a batch over all earlier
 * keys of their requests, and writes the attention mass of the input tokens on each block.
 *
 * Input token i of request r is q[request_offsets[r] + i]. For the local KV head k, the RoPE position of the input
 * token is P = request_rope_positions[k, r] + i, and the input token attends every key of KV head k and request r
 * whose RoPE position is at most P. The blocks of KV head k and request r are sequence_block_ptrs[sequence_offsets[k,
 * r] .. sequence_offsets[k, r + 1]), in ascending order of RoPE position. The key at index t in block b has the RoPE
 * position sequence_rope_positions[b] + t. A block contains page_size unrotated keys, [page_size, head_dim] at
 * key_offset bytes, and page_size values, [page_size, head_dim] at value_offset bytes. The op reads no key whose RoPE
 * position is past the last input token of the request. The op multiplies each key by k_norm_weight when
 * k_norm_weight is given, and then rotates the query and the key to their RoPE positions with theta,
 * partial_rotary_factor and llama3_scaling, in the convention of ops::rope_parameters. Local query head h reads local
 * KV head h / (local query heads / local KV heads).
 *
 * Column j of request r is input token j when the request has at most draft_slots input tokens, and column 0 for
 * every input token of a request with more input tokens. An input token attends a block when the input token attends
 * a key of the block. For KV head k, the mass segment starts at sequence_mass_offsets[k, 0] and is [blocks,
 * draft_slots, mass_column_stride], and the norm segment starts at sequence_mass_offsets[k, 1] and is [blocks,
 * draft_slots], with the blocks of the segments in the order of sequence_offsets. For each block and each column of
 * an input token of the request, the op writes into the norm the sum of request_mass_weights over the input tokens of
 * the column that attend the block. For each block, each such column and each query head g of KV head k on this GPU,
 * counted from 0, the op writes into the mass at mass_head_offset + g the sum, over the same input tokens, of the mass
 * weight times the largest scaled score over the keys of the block that the input token attends. The scaled score is
 * the dot product of the rotated query and the rotated key times scale. The op writes nothing for a request whose mass
 * weights are all 0.
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float16 or bfloat16.
 * @param request_offsets int32 [max_running_requests + 1]. The input tokens past request_offsets[max_running_requests]
 * are padding.
 * @param request_rope_positions int64 [local KV heads, max_running_requests], the rows of the layer's kv layouts.
 * @param request_mass_weights fp32 [input tokens], non-negative.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param sequence_rope_positions int32 [sequence blocks].
 * @param sequence_offsets int32 [local KV heads, max_running_requests + 1], the rows of the layer's kv layouts.
 * @param sequence_mass_offsets int64 [local KV heads, 2], the rows of the layer's kv layouts.
 * @param page_size The number of positions in one block.
 * @param key_offset The byte offset of the keys in a block.
 * @param value_offset The byte offset of the values in a block, equal to key_offset when the keys are the values.
 * @param max_context_window The bound on positions that make_model takes. No position of the call is at or past it.
 * @param k_norm_weight fp32 [head_dim].
 * @param draft_slots The number of mass columns of a block.
 * @param mass_head_offset The index in a mass column of the first query head of each local KV head on this GPU.
 * @param mass_column_stride The number of elements from one mass column of a block to the next.
 * @param counters int32 [at least gqa_counters(blocks)] zeros, where blocks is the number of blocks that the rows of
 * sequence_offsets list together. The op leaves the counters zero.
 * @param sequence_mass fp32 [mass elements].
 * @param sequence_mass_norm fp32 [mass norm elements].
 * @pre Every block pointer plus key_offset and plus value_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The number of local query heads is a multiple of the number of local KV heads.
 * @pre mass_head_offset plus the number of query heads per local KV head is at most mass_column_stride.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
gqa(const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_mass_weights,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& sequence_mass_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    std::int64_t draft_slots,
    std::int64_t mass_head_offset,
    std::int64_t mass_column_stride,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm);

/*!
 * @return The number of counters that gqa needs for calls whose rows of sequence_offsets list at most
 * max_sequence_blocks blocks together.
 */
std::int64_t gqa_counters(std::int64_t max_sequence_blocks);

/*!
 * @brief Queues on the current stream the grouped-query attention of the input tokens of a batch over the keys of the
 * blocks of a draft head, without mass.
 *
 * The input tokens, the blocks, the keys and the result are those of gqa without k_norm_weight. The op measures no
 * mass.
 *
 * @pre Every block pointer plus key_offset and plus value_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The number of local query heads is a multiple of the number of local KV heads.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor draft_gqa(
    const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale
);

/*!
 * @brief Queues on the current stream the grouped-query attention of the input tokens of a batch over the keys in a
 * sliding window of their requests.
 *
 * Input token i of request r is q[request_offsets[r] + i], with the RoPE position P = request_rope_positions[r] + i,
 * and the input token attends the keys of request r whose RoPE positions lie in [P - window + 1, P]. The blocks of
 * request r are sequence_block_ptrs[sequence_offsets[r] .. sequence_offsets[r + 1]), in ascending order of RoPE
 * position. The key at index t in block b has the RoPE position sequence_rope_positions[b] + t. A block contains the
 * unrotated keys of every local KV head, [page_size, local_kv_heads, head_dim] at key_offset bytes, and the values,
 * [page_size, local_kv_heads, head_dim] at value_offset bytes. The op rotates the query and the key to their RoPE
 * positions with theta, partial_rotary_factor and llama3_scaling, in the convention of ops::rope_parameters. Local
 * query head h reads local KV head h / (local query heads / local_kv_heads).
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float16 or bfloat16.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests], the row of the layer's sliding window layout.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param sequence_rope_positions int32 [sequence blocks].
 * @param sequence_offsets int32 [max_running_requests + 1], the row of the layer's sliding window layout.
 * @param page_size The number of positions in one block.
 * @param local_kv_heads The number of KV heads of the layer on this GPU.
 * @param key_offset The byte offset of the keys in a block.
 * @param value_offset The byte offset of the values in a block.
 * @param max_context_window The bound on positions that make_model takes. No position of the call is at or past it.
 * @param window The number of RoPE positions that an input token attends, the position of the input token included.
 * @pre Every block pointer plus key_offset and plus value_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The number of local query heads is a multiple of local_kv_heads.
 * @pre window is at least 1.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
swa(const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t local_kv_heads,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    std::int64_t window);

/*!
 * @brief Queues on the current stream one kernel that writes the key groups that the input tokens of a batch complete,
 * for each index key layout of a layer.
 *
 * A key group consists of ratio consecutive index keys of one block. For each input token whose RoPE position in row d
 * is the last position of a key group, the op reads the ratio index keys of that key group from the block of the input
 * token in row d, takes their mean x in fp32 rounded to dtype, computes x × rsqrt(mean(x²) + eps) × norm_weight in fp32
 * rounded to dtype, and writes the result, unrotated, at key_group_offset + (index of the key group in
 * the block) × index_head_dim × element bytes. The op finds the block of an input token as ops::cuda::write_blocks
 * finds it. The op runs for every such input token, including an input token at a position that an earlier step
 * already wrote, so a key group that rejected drafts completed is computed again from the corrected index keys.
 *
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [rows, max_running_requests], the rows of the layer's index key layouts.
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param sequence_rope_positions int32 [sequence blocks].
 * @param sequence_offsets int32 [rows, max_running_requests + 1], the rows of the layer's index key layouts.
 * @param page_size The number of positions in one block.
 * @param ratio The number of index keys in one key group.
 * @param index_key_offset The byte offset of the index keys, [page_size, index_head_dim], in a block.
 * @param key_group_offset The byte offset of the key groups, [page_size / ratio, index_head_dim], in a block.
 * @param norm_weight fp32 [index_head_dim], the weight of the RMSNorm, which multiplies the normalized mean.
 * @param eps The epsilon of the RMSNorm.
 * @param dtype The dtype of the index keys and of the key groups, float16 or bfloat16.
 * @pre ratio divides page_size.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre ops::cuda::write_blocks has written the index keys of the batch before this op runs on the stream, and qsa
 * reads the key groups after this op.
 * @pre Every block pointer plus index_key_offset and plus key_group_offset is a multiple of 16 bytes.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
void write_key_groups(
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t ratio,
    std::int64_t index_key_offset,
    std::int64_t key_group_offset,
    const at::Tensor& norm_weight,
    double eps,
    at::ScalarType dtype
);

/*!
 * @brief Queues on the current stream the query-sparse attention of the input tokens of a batch, and writes the
 * attention mass of the input tokens on each block.
 *
 * For the local KV head k, input token i of request r at the RoPE position P = request_rope_positions[k, r] + i scores
 * every complete key group of request r in the index key layout of row k of index_sequence_offsets. A key group is
 * complete when its last RoPE position is at most P. The score of a key group is index_scale times the sum over the
 * index heads of relu(index query · key group), after the op rotates the index query and the key group to P and to
 * the RoPE position of the first index key of the key group, with index_theta and index_partial_rotary_factor in the
 * convention of ops::rope_parameters, with cos and sin rounded to the dtype of q. The input token selects the
 * min(top_key_groups, complete key groups) key groups with the highest scores, the key group with the lower position
 * first among equal scores, and the key group that contains P. The input token then attends the keys of KV head k at
 * most at P in the selected key groups as gqa attends keys, and the op writes the mass as gqa writes it.
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float16 or bfloat16.
 * @param index_queries [input tokens, index heads, index_head_dim], normalized and unrotated, in the dtype of q,
 * with at most 64 index heads and an index_head_dim that is a multiple of 16 and at most 512.
 * @param request_rope_positions int64 [local KV heads, max_running_requests], the rows of the layer's kv layouts.
 * @param sequence_offsets int32 [local KV heads, max_running_requests + 1], the rows of the layer's kv layouts.
 * @param index_sequence_offsets int32 [local KV heads, max_running_requests + 1], the rows of the layer's index key
 * layouts, where row k follows kv layout k.
 * @param key_group_offset The byte offset of the key groups in a block of an index key layout.
 * @param ratio The number of positions in one key group.
 * @param top_key_groups The largest number of complete key groups that one input token selects.
 * @param max_context_window The bound on positions that make_model takes, which bounds the scratch memory of the op.
 * @param index_scale The factor of the scores, not negative.
 * @param counters int32 [at least qsa_counters(blocks)] zeros, where blocks is the number of blocks that the rows of
 * sequence_offsets list together. The op leaves the counters zero.
 * @pre Row k of index_sequence_offsets lists the pages of row k of sequence_offsets in the same order and at the same
 * RoPE positions.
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
