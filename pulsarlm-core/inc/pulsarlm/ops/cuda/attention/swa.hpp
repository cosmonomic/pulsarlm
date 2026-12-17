#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues on the current stream the grouped-query attention of the input tokens of a batch over the keys in a
 * sliding window of their requests.
 *
 * Input token i of request r is q[tokens.request_offsets[r] + i], with the RoPE position P that tokens gives, and the
 * input token attends the keys of request r whose RoPE positions lie in [P - window + 1, P]. The blocks of request r
 * are those of row 0 of blocks.sequence_offsets for every local KV head. A block contains the unrotated keys of every local KV head,
 * [page_size, local_kv_heads, head_dim] at key_offset bytes, and the values, [page_size, local_kv_heads, head_dim] at
 * value_offset bytes. The op rotates the query and the key to their RoPE positions with rope_turns, the result of
 * ops::make_rope_turns for head_dim. Local query head h reads local KV head h / (local query heads / local_kv_heads).
 *
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param tokens The input tokens of the batch.
 * @param blocks The blocks of the sliding window layout of the layer.
 * @param local_kv_heads The number of KV heads of the layer on this GPU.
 * @param key_offset The byte offset of the keys in a block.
 * @param value_offset The byte offset of the values in a block.
 * @param max_context_window The bound on positions that make_model takes. No position of the call is at or past it.
 * @param window The number of RoPE positions that an input token attends, the position of the input token included.
 * @pre blocks.sequence_offsets has one row.
 * @pre Every block pointer plus key_offset and plus value_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has blocks in the row, and those blocks contain the RoPE positions of its
 * input tokens.
 * @pre The number of local query heads is a multiple of local_kv_heads.
 * @pre window is at least 1.
 * @pre rope_turns is contiguous int64 [head_dim / 2] on the device of q.
 * @return [input tokens, local query heads, head_dim], the attention output in the dtype of q. The rows of the padding
 * tokens have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor
swa(const at::Tensor& q,
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t local_kv_heads,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,  // int64 [head_dim / 2]
    double scale,
    std::int64_t window);

}  // namespace pulsarlm::ops::cuda::attention
