#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief The largest input window, (kernel - 1) × dilation, that causal_conv supports.
 */
inline constexpr std::int64_t max_causal_conv_window = 16;

/*!
 * @brief Queues on the current stream the silu of the causal depthwise convolution of the input tokens of a batch,
 * continuing from the input window of each request, and writes the input windows after the input tokens into the
 * blocks of the request.
 *
 * The input tokens and the blocks of each request are those that blocks describes, with input token i of request r
 * at x[blocks.request_offsets[r] + i] and e = blocks.sequence_offsets[0, r]. Each block contains one input window,
 * [channels, window] in the dtype of x at window_offset bytes, where window = (kernel - 1) × dilation. Entry window - 1
 * of an input window is the newest input, and entry j is the input window - 1 - j tokens before it.
 *
 * Output i of request r is silu(sum over j of weight[c, 0, j] × input at i - (kernel - 1 - j) × dilation) for each
 * channel c, where the inputs before input token 0 come from the input window in the decode block at index
 * blocks.max_decode_tokens - 1, and are zero when blocks.request_history_positions[r] is 0. The sum is in fp32 and
 * rounded to the dtype of x before the silu.
 *
 * When the request has n_r input tokens and n_r is at most blocks.max_decode_tokens, the op writes the input window
 * after input token t into the decode block at index blocks.max_decode_tokens - n_r + t. When n_r is larger, the op
 * writes only the input window after the last input token, into the decode block at index blocks.max_decode_tokens - 1.
 * When an input token of the request ends a page, the op also writes the input window after the last such input token
 * into block e + blocks.max_decode_tokens + 1. The op never writes block e + blocks.max_decode_tokens, and writes
 * nothing for requests without input tokens.
 *
 * @param x [input tokens, channels], float16, bfloat16 or float32. Each row is contiguous, and the rows can lie apart.
 * @param weight [channels, 1, kernel], contiguous, in the dtype of x.
 * @param blocks The blocks of the recurrent state layout of the layer.
 * @param window_offset The byte offset of the input window in a block.
 * @param dilation The number of tokens between two taps of the convolution.
 * @pre Every block pointer plus window_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has the blocks that blocks describes in the row.
 * @pre window is at most max_causal_conv_window.
 * @return [input tokens, channels], the outputs in the dtype of x. The rows of the padding tokens have undefined
 * contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous where required.
 */
at::Tensor causal_conv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const recurrent_state_block_list& blocks,
    std::int64_t window_offset,
    std::int64_t dilation
);

}  // namespace pulsarlm::ops::cuda
