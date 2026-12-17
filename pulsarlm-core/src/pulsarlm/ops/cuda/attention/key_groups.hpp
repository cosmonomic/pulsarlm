#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues the scores of the key groups of the index key row for every input token, and the selection of the key
 * groups of every input token for each row of blocks.sequence_offsets.
 * @pre The inputs passed check_attention_inputs and check_index_inputs, and the batch has at least one request and one
 * input token.
 * @return The selected key groups, int32 [input tokens, rows, top_key_groups + 1], and their counts, int32
 * [input tokens, rows], in the layout of kernel::key_group_selection.
 */
std::pair<at::Tensor, at::Tensor> select_key_groups(
    const char* op,
    const at::Tensor& index_queries,
    const token_list& tokens,
    const block_list& blocks,
    const at::Tensor& index_sequence_offsets,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    const at::Tensor& index_rope_turns,  // int64 [index_head_dim / 2]
    double index_scale
);

}  // namespace pulsarlm::ops::cuda::attention
