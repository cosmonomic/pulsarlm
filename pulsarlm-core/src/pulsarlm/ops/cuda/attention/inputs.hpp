#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/dispatch.hpp"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>

namespace pulsarlm::ops::cuda::attention::kernel {

/*!
 * @brief The largest number of query heads per KV head.
 */
constexpr int max_query_heads_per_kv_head = 16;

constexpr int max_index_heads = 64;

}  // namespace pulsarlm::ops::cuda::attention::kernel

namespace pulsarlm::ops::cuda::attention {

using supported_dtypes = cuda::dtype_list<"dtype", float, at::Half, at::BFloat16>;
using supported_page_dims = cuda::dim_list<"page size", 16, 32>;
using supported_head_dims = cuda::dim_list<"head dim", 64, 128, 256, 512>;
using supported_index_head_dims = cuda::dim_list<"index head dim", 64, 128, 256, 512>;

/*!
 * @brief Checks the tensors of tokens and blocks of op, with the rows of blocks.sequence_offsets given as a 2-D tensor.
 */
inline void check_request_blocks(const char* op, const token_list& tokens, const block_list& blocks) {
    const at::Tensor& request_offsets = tokens.request_offsets;
    const at::Tensor& request_rope_positions = tokens.request_rope_positions;
    const at::Tensor& sequence_block_ptrs = blocks.sequence_block_ptrs;
    const at::Tensor& sequence_rope_positions = blocks.sequence_rope_positions;
    const at::Tensor& sequence_offsets = blocks.sequence_offsets;
    TORCH_CHECK(
        on_cuda(request_offsets) && on_cuda(request_rope_positions) && on_cuda(sequence_block_ptrs) &&
            on_cuda(sequence_rope_positions) && on_cuda(sequence_offsets),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {request_offsets, request_rope_positions, sequence_block_ptrs, sequence_rope_positions, sequence_offsets}
    );
    TORCH_CHECK(
        contiguous_of(request_offsets, at::kInt, 1) && request_offsets.size(0) >= 1,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t rows = sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0;
    TORCH_CHECK(
        contiguous_of(sequence_offsets, at::kInt, 2) && sequence_offsets.size(1) == requests + 1 && rows >= 1,
        op,
        ": sequence_offsets must be contiguous int32 [rows, max_running_requests + 1]"
    );
    TORCH_CHECK(
        contiguous_of(request_rope_positions, at::kLong, 1) && request_rope_positions.size(0) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1) && contiguous_of(sequence_rope_positions, at::kInt, 1) &&
            sequence_rope_positions.size(0) == sequence_block_ptrs.size(0),
        op,
        ": sequence_block_ptrs and sequence_rope_positions must be contiguous int64 and int32 [sequence blocks]"
    );
}

/*!
 * @brief Checks the queries q of op, with n_kv_heads local KV heads.
 */
inline void check_queries(const char* op, const at::Tensor& q, std::int64_t n_kv_heads) {
    TORCH_CHECK(on_cuda(q), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {q});
    TORCH_CHECK(
        (q.scalar_type() == at::kFloat || q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16) &&
            q.dim() == 3 && q.is_contiguous(),
        op,
        ": q must be contiguous float32, float16 or bfloat16 [input tokens, local query heads, head_dim]"
    );
    const std::int64_t n_q_heads = q.size(1);
    const std::int64_t head_dim = q.size(2);
    TORCH_CHECK(
        n_kv_heads >= 1 && n_q_heads % n_kv_heads == 0 && n_q_heads / n_kv_heads <= kernel::max_query_heads_per_kv_head,
        op,
        ": the local query heads must be a multiple of the local KV heads, at most 16 per KV head"
    );
    TORCH_CHECK(
        head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512,
        op,
        ": head_dim must be 64, 128, 256 or 512"
    );
}

/*!
 * @brief Checks the inputs that every attention op shares, with the rows of blocks.sequence_offsets given as a 2-D
 * tensor.
 */
inline void check_attention_inputs(
    const char* op,
    const at::Tensor& q,
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t n_kv_heads,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window
) {
    check_request_blocks(op, tokens, blocks);
    check_queries(op, q, n_kv_heads);
    TORCH_CHECK(blocks.page_size == 16 || blocks.page_size == 32, op, ": page_size must be 16 or 32");
    TORCH_CHECK(key_offset >= 0 && value_offset >= 0, op, ": the offsets in a block must not be negative");
    TORCH_CHECK(
        q.size(0) <= int32_max && blocks.sequence_block_ptrs.size(0) <= int32_max &&
            tokens.request_offsets.size(0) - 1 <= int32_max,
        op,
        ": the input tokens, sequence blocks and requests must each fit a 32-bit index"
    );
    TORCH_CHECK(
        max_context_window >= 1 && max_context_window <= int32_max,
        op,
        ": max_context_window must be positive and fit a 32-bit index"
    );
}

/*!
 * @brief Checks the mass inputs of op, whose queries q have n_kv_heads local KV heads and whose blocks have one row per
 * KV head.
 */
inline void check_mass(
    const char* op,
    const at::Tensor& q,
    std::int64_t n_kv_heads,
    const mass_output& mass,
    const at::Tensor& counters
) {
    const at::Tensor& request_mass_weights = mass.request_mass_weights;
    const at::Tensor& sequence_mass_offsets = mass.sequence_mass_offsets;
    const at::Tensor& sequence_mass = mass.sequence_mass;
    const at::Tensor& sequence_mass_norm = mass.sequence_mass_norm;
    TORCH_CHECK(
        on_cuda(request_mass_weights) && on_cuda(sequence_mass_offsets) && on_cuda(counters) &&
            on_cuda(sequence_mass) && on_cuda(sequence_mass_norm),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {request_mass_weights, sequence_mass_offsets, counters, sequence_mass, sequence_mass_norm}
    );
    TORCH_CHECK(
        contiguous_of(request_mass_weights, at::kFloat, 1) && request_mass_weights.size(0) == q.size(0),
        op,
        ": request_mass_weights must be contiguous fp32 [input tokens]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_mass_offsets, at::kLong, 2) && sequence_mass_offsets.size(0) == n_kv_heads &&
            sequence_mass_offsets.size(1) == 2,
        op,
        ": sequence_mass_offsets must be contiguous int64 [local KV heads, 2]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_mass, at::kFloat, 1) && contiguous_of(sequence_mass_norm, at::kFloat, 1),
        op,
        ": sequence_mass and sequence_mass_norm must be contiguous fp32 vectors"
    );
    TORCH_CHECK(
        contiguous_of(counters, at::kInt, 1) && counters.size(0) >= 2,
        op,
        ": counters must be contiguous int32 [counters]"
    );
    const std::int64_t group = q.size(1) / n_kv_heads;
    TORCH_CHECK(mass.max_decode_tokens >= 1, op, ": max_decode_tokens must be at least 1");
    TORCH_CHECK(
        mass.mass_head_offset >= 0 && mass.mass_head_offset + group <= mass.mass_column_stride,
        op,
        ": the query heads of a KV head must lie in a mass column"
    );
}

/*!
 * @brief Checks the inputs of op that select key groups, for the queries q and the blocks of the attention.
 */
inline void check_index_inputs(
    const char* op,
    const at::Tensor& q,
    const block_list& blocks,
    const at::Tensor& index_queries,
    const at::Tensor& index_sequence_offsets,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double index_scale
) {
    TORCH_CHECK(on_cuda(index_queries) && on_cuda(index_sequence_offsets), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {index_queries, index_sequence_offsets});
    TORCH_CHECK(
        index_queries.scalar_type() == q.scalar_type() && index_queries.dim() == 3 && index_queries.is_contiguous() &&
            index_queries.size(0) == q.size(0),
        op,
        ": index_queries must be contiguous [input tokens, index heads, index_head_dim] in the dtype of q"
    );
    const std::int64_t index_heads = index_queries.size(1);
    TORCH_CHECK(
        index_heads >= 1 && index_heads <= kernel::max_index_heads,
        op,
        ": index_queries must have 1 to ",
        kernel::max_index_heads,
        " heads"
    );
    TORCH_CHECK(
        contiguous_of(index_sequence_offsets, at::kInt, 2) && index_sequence_offsets.size(0) == 1 &&
            index_sequence_offsets.size(1) == blocks.sequence_offsets.size(1),
        op,
        ": index_sequence_offsets must be contiguous int32 [1, max_running_requests + 1]"
    );
    TORCH_CHECK(ratio >= 1 && blocks.page_size % ratio == 0, op, ": ratio must divide page_size");
    TORCH_CHECK(top_key_groups >= 0 && top_key_groups < int32_max, op, ": top_key_groups must not be negative");
    TORCH_CHECK(key_group_offset >= 0, op, ": key_group_offset must not be negative");
    TORCH_CHECK(index_scale >= 0.0, op, ": index_scale must not be negative");
    TORCH_CHECK(max_context_window >= 1, op, ": max_context_window must be positive");
}

/*!
 * @brief Throws c10::Error unless the attention tiles of page size page_size and head dim head_dim, which span smem
 * bytes of shared memory per CTA, fit the shared memory of the current device.
 */
inline void check_attention_tiles(const char* op, std::size_t smem, std::int64_t page_size, std::int64_t head_dim) {
    TORCH_CHECK(
        fits_shared_memory(smem),
        op,
        ": the tiles of page size ",
        page_size,
        " and head dim ",
        head_dim,
        " exceed the shared memory of the device"
    );
}

}  // namespace pulsarlm::ops::cuda::attention
