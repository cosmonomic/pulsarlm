#pragma once

#include "pulsarlm/ops/activation.hpp"
#include "pulsarlm/ops/cuda/block_list.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream the gated delta rule over the input tokens of a batch, continuing from the
 * recurrent state of each request, and writes the recurrent states after the input tokens into the blocks of the
 * request.
 *
 * Input token i of request r is row blocks.request_offsets[r] + i of x, a, b and z. Each row of x contains the query
 * heads, the key heads and the value heads of the input token, [2 × key_heads × key dim + value heads × value dim].
 * Value head h reads key head h / (value heads / key_heads). The op normalizes the queries and the keys by their L2
 * norm, with 1e-6 added to the sum of squares, and scales the queries by 1 / sqrt(key dim). The state of value head h
 * decays by exp(neg_a[h] × softplus(a + dt_bias[h])) and learns at the rate sigmoid(b) rounded to the dtype of x. The
 * output o of each value head, rounded to the dtype of x, leaves as norm_weight × RMSNorm(o) × gate_activation(z),
 * where gate_activation(z) is the activation gate_activation of z, and where the normalized o and its product with
 * norm_weight are each rounded to the dtype of x.
 *
 * The blocks of each request are those that blocks describes, with e = blocks.sequence_offsets[0, r]. Each block
 * contains one recurrent state, fp32 [value heads, key dim, value dim] at state_offset bytes. The op starts from the
 * state in the decode block at index blocks.max_decode_tokens - 1, or from the zero state when
 * blocks.request_history_positions[r] is 0.
 *
 * When the request has n_r input tokens and n_r is at most blocks.max_decode_tokens, the op writes the state after
 * input token t into the decode block at index blocks.max_decode_tokens - n_r + t. When n_r is larger, the op writes
 * only the state after the last input token, into the decode block at index blocks.max_decode_tokens - 1. When an input
 * token of the request ends a page, the op also writes the state after the last such input token into block e +
 * blocks.max_decode_tokens + 1. The op never writes block e + blocks.max_decode_tokens, and writes nothing for requests
 * without input tokens.
 *
 * @param x [input tokens, 2 × key_heads × key dim + value heads × value dim], contiguous, float16, bfloat16 or float32.
 * @param a [input tokens, value heads] in the dtype of x, where value heads is the number of value heads on this GPU.
 * Each row is contiguous, and the rows of a and b lie equally far apart.
 * @param b [input tokens, value heads] in the dtype of x.
 * @param dt_bias fp32 [value heads].
 * @param neg_a fp32 [value heads].
 * @param blocks The blocks of the recurrent state layout of the layer.
 * @param state_offset The byte offset of the state in a block.
 * @param key_heads The number of key heads on this GPU.
 * @param z [input tokens, value heads × value dim] in the dtype of x. Each row is contiguous.
 * @param norm_weight [value dim], contiguous, in the dtype of x.
 * @param eps The epsilon of the RMSNorm.
 * @param counters int32 [at least gated_delta_rule_counters(max_running_requests, value heads)] zeros. The op leaves
 * the counters zero.
 * @pre Every block pointer plus state_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has the blocks that blocks describes in the row.
 * @pre The number of value heads is a multiple of key_heads.
 * @return [input tokens, value heads × value dim], the gated outputs in the dtype of x. The rows of the padding tokens
 * have undefined contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous where required, or when
 * the key dim or the value dim is not supported, or when max_running_requests is too large for the shared memory of
 * a CTA.
 */
template <activation gate_activation>
at::Tensor gated_delta_rule(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const recurrent_state_block_list& blocks,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
);
template <>
at::Tensor gated_delta_rule<activation::silu>(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const recurrent_state_block_list& blocks,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
);
template <>
at::Tensor gated_delta_rule<activation::sigmoid>(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const recurrent_state_block_list& blocks,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
);

/*!
 * @return The number of counters that gated_delta_rule needs for max_running_requests requests and value_heads value
 * heads on this GPU.
 */
std::int64_t gated_delta_rule_counters(std::int64_t max_running_requests, std::int64_t value_heads);

}  // namespace pulsarlm::ops::cuda
