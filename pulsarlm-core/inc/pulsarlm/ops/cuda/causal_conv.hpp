#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream the silu of the causal depthwise convolution of the input tokens of a batch,
 * continuing from the input window of each request, and writes the input windows after the input tokens into the
 * blocks of the request.
 *
 * Input token i of request r is x[request_offsets[r] + i]. The blocks of request r are sequence_block_ptrs[e ..
 * sequence_offsets[r + 1]) with e = sequence_offsets[r]: the draft_slots slots e .. e + draft_slots - 1, then the
 * block of the head page end at e + draft_slots, and then, when the input tokens of the request cross the end of a
 * page, the block of that page end at e + draft_slots + 1. Each block contains one input window, [channels, window]
 * in the dtype of x at window_offset bytes, where window = (kernel - 1) × dilation. Entry window - 1 of an input
 * window is the newest input, and entry j is the input window - 1 - j tokens before it.
 *
 * Output i of request r is silu(sum over j of weight[c, 0, j] × input at i - (kernel - 1 - j) × dilation) for each
 * channel c, where the inputs before input token 0 come from the input window in slot draft_slots - 1, and are zero
 * when request_history_positions[r] is 0. The sum is in fp32 and rounded to the dtype of x before the silu.
 *
 * When the request has n_r input tokens and n_r is at most draft_slots, the op writes the input window after input
 * token t into slot draft_slots - n_r + t. When n_r is larger, the op writes only the input window after the last
 * input token, into slot draft_slots - 1. Input token i has the history position request_history_positions[r] + i,
 * and it ends a page when that position plus 1 is a multiple of page_size. When an input token of the request ends a
 * page, the op also writes the input window after the last such input token into block e + draft_slots + 1. The op
 * never writes block e + draft_slots, and writes nothing for requests without input tokens.
 *
 * @param x [input tokens, channels], float16, bfloat16 or float32. Each row is contiguous, and the rows can lie apart.
 * @param weight [channels, 1, kernel], contiguous, in the dtype of x.
 * @param request_offsets int32 [max_running_requests + 1]. The input tokens past request_offsets[max_running_requests]
 * are padding.
 * @param request_history_positions int64 [max_running_requests].
 * @param sequence_block_ptrs int64 [sequence blocks].
 * @param sequence_offsets int32 [max_running_requests + 1], the row of the layer's recurrent state layout.
 * @param page_size The number of positions in one page.
 * @param draft_slots The number of slots of a request.
 * @param window_offset The byte offset of the input window in a block.
 * @param dilation The number of tokens between two taps of the convolution.
 * @pre Every block pointer plus window_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has the blocks above in the row.
 * @pre window is at most 16.
 * @return [input tokens, channels], the outputs in the dtype of x. The rows of the padding tokens have undefined
 * contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous where required.
 */
at::Tensor causal_conv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& request_offsets,
    const at::Tensor& request_history_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t window_offset,
    std::int64_t dilation
);

}  // namespace pulsarlm::ops::cuda
