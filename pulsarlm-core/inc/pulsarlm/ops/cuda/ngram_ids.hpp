#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief The hash that maps the context tokens of an input token to n-gram embedding ids.
 *
 * The ids split into ngram_size - 1 groups of equal size, and group n - 2 belongs to order n.
 */
struct ngram_hash {
    at::Tensor multipliers;  // int64 [ngram_size]
    at::Tensor head_vocab_sizes;  // int64 [ids]
    at::Tensor head_offsets;  // int64 [ids]
    std::int64_t eos_token_id;
};

/*!
 * @brief Queues on the current stream the n-gram embedding ids of the input tokens of a batch, continuing from the
 * token window of each request, and writes the token windows after the input tokens into the blocks of the request.
 *
 * The input tokens and the blocks of each request are those that blocks describes, with input token i of request r
 * at tokens[blocks.request_offsets[r] + i] and e = blocks.sequence_offsets[0, r]. Each block contains one token
 * window, int64 [ngram_size - 1] at window_offset bytes. Entry ngram_size - 2 of a token window is the newest token,
 * and entry j is the token ngram_size - 2 - j tokens before it.
 *
 * Context token 0 of an input token is the input token itself. For k from 1 to ngram_size - 1, context token k is the
 * token k positions before the input token, or hash.eos_token_id when one of the k tokens before the input token is
 * hash.eos_token_id or lies before history position 0. The tokens before input token 0 come from the token window in
 * the decode block at index blocks.max_decode_tokens - 1, and the op reads no token window when
 * blocks.request_history_positions[r] is 0.
 *
 * The mix of order n is the XOR over k below n of context token k times hash.multipliers[k], with the products
 * wrapping modulo 2^64. Id h of group n - 2 is the remainder of the mix divided by hash.head_vocab_sizes[h], rounded
 * towards negative infinity so that the remainder is not negative, plus hash.head_offsets[h].
 *
 * When the request has n_r input tokens and n_r is at most blocks.max_decode_tokens, the op writes the token window
 * after input token t into the decode block at index blocks.max_decode_tokens - n_r + t. When n_r is larger, the op
 * writes only the token window after the last input token, into the decode block at index blocks.max_decode_tokens - 1.
 * When an input token of the request ends a page, the op also writes the token window after the last such input token
 * into block e + blocks.max_decode_tokens + 1. The op never writes block e + blocks.max_decode_tokens, and writes
 * nothing for requests without input tokens.
 *
 * @param tokens [input tokens], contiguous int64.
 * @param hash The hash of the layer, with contiguous int64 tensors on the device of tokens.
 * @param blocks The blocks of the recurrent state layout of the layer.
 * @param window_offset The byte offset of the token window in a block.
 * @pre Every block pointer plus window_offset is a multiple of 16 bytes.
 * @pre Every request with input tokens has the blocks that blocks describes in the row.
 * @pre Every entry of hash.head_vocab_sizes is positive.
 * @pre ids is a multiple of ngram_size - 1.
 * @return int64 [input tokens, ids], the ids of the input tokens. The rows of the padding tokens have undefined
 * contents.
 * @throws c10::Error When a tensor has another dtype, shape or device, or is not contiguous.
 */
at::Tensor ngram_ids(
    const at::Tensor& tokens,
    const ngram_hash& hash,
    const recurrent_state_block_list& blocks,
    std::int64_t window_offset
);

}  // namespace pulsarlm::ops::cuda
