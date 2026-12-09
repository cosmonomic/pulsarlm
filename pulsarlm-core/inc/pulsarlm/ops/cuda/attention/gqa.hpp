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
 * Input token i of request r is q[request_offsets[r] + i], with the RoPE position P = request_rope_positions[r] + i.
 * For the local KV head k, the input token attends every key of KV head k and request r whose RoPE position is at most
 * P. The blocks of KV head k and request r are sequence_block_ptrs[sequence_offsets[k,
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
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param request_offsets int32 [max_running_requests + 1]. The input tokens past request_offsets[max_running_requests]
 * are padding.
 * @param request_rope_positions int64 [max_running_requests].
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

}  // namespace pulsarlm::ops::cuda::attention
