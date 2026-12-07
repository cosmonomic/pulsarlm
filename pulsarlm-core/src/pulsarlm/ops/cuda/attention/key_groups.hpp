#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::ops::cuda::attention {

/*!
 * @brief Queues the scores of the key groups of the index key row for every input token, and the selection of the key
 * groups of every input token for each row of sequence_offsets.
 * @pre The inputs passed check_attention_inputs and check_index_inputs, and the batch has at least one request and one
 * input token.
 * @return The selected key groups, int32 [input tokens, rows, top_key_groups + 1], and their counts, int32
 * [input tokens, rows], in the layout of kernel::key_group_selection.
 */
std::pair<at::Tensor, at::Tensor> select_key_groups(
    const char* op,
    const at::Tensor& index_queries,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_sequence_offsets,
    std::int64_t page_size,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale
);

}  // namespace pulsarlm::ops::cuda::attention
