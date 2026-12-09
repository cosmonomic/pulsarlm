#pragma once

#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>

namespace pulsarlm::ops::cuda::attention {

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
 * @param q [input tokens, local query heads, head_dim], unrotated, float32, float16 or bfloat16.
 * @param request_offsets int32 [max_running_requests + 1].
 * @param request_rope_positions int64 [max_running_requests].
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

}  // namespace pulsarlm::ops::cuda::attention
