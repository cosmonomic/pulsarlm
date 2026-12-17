#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues on the current stream the grouped-query attention of the input tokens of a batch over all earlier
 * keys of their requests, and writes the attention mass of the input tokens on each block.
 *
 * Input token i of request r is q[tokens.request_offsets[r] + i], with the RoPE position P that tokens gives. Row k
 * of blocks belongs to the local KV head k. For the local KV head k, the input token attends every key of KV head k
 * and request r whose RoPE position is at most P. A block contains blocks.page_size unrotated keys, [page_size,
 * head_dim] at key_offset bytes, and page_size values, [page_size, head_dim] at value_offset bytes. The op reads no
 * key whose RoPE position is past the last input token of the request. The op multiplies each key by k_norm_weight
 * when k_norm_weight is given, and then rotates the query and the key to their RoPE positions with rope_turns, the
 * result of ops::make_rope_turns for head_dim. Local query head h reads local KV head h / (local query heads / local KV heads).
 *
 * The columns, the segments and the positions of the query heads in the mass are those that mass describes. An input
 * token attends a block when the input token attends a key of the block. For each block and each column of an input
 * token of the request, the op writes into the norm the sum of mass.request_mass_weights over the input tokens of the
 * column that attend the block. For each block, each such column and each query head g of KV head k on this GPU,
 * counted from 0, the op writes into the mass at mass.mass_head_offset + g the sum, over the same input tokens, of the
 * mass weight times the largest scaled score over the keys of the block that the input token attends. The scaled
 * score is the dot product of the rotated query and the rotated key times scale. The op writes nothing for a request
 * whose mass weights are all 0.
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param tokens The input tokens of the batch.
 * @param blocks The blocks of the kv layouts of the layer, one row per local KV head.
 * @param key_offset The byte offset of the keys in a block.
 * @param value_offset The byte offset of the values in a block, equal to key_offset when the keys are the values.
 * @param max_context_window The bound on positions that make_model takes. No position of the call is at or past it.
 * @param k_norm_weight fp32 [head_dim].
 * @param mass The mass of the kv layouts of the layer, with one row of mass.sequence_mass_offsets per local KV head.
 * @param counters int32 [at least gqa_counters(blocks)] zeros, where blocks is the number of blocks that the rows of
 * blocks.sequence_offsets list together. The op leaves the counters zero.
 * @pre Every block pointer plus key_offset and plus value_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has blocks in every row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The number of local query heads is a multiple of the number of local KV heads.
 * @pre mass.mass_head_offset plus the number of query heads per local KV head is at most mass.mass_column_stride.
 * @pre rope_turns is contiguous int64 [head_dim / 2] on the device of q.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
gqa(const at::Tensor& q,
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,  // int64 [head_dim / 2]
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    mass_output& mass,
    at::Tensor& counters);

/*!
 * @return The number of counters that gqa needs for calls whose rows of blocks.sequence_offsets list at most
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
 * @pre rope_turns is contiguous int64 [head_dim / 2] on the device of q.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor draft_gqa(
    const at::Tensor& q,
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,  // int64 [head_dim / 2]
    double scale
);

}  // namespace pulsarlm::ops::cuda::attention
