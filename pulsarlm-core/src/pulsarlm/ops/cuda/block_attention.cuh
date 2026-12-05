#pragma once

#include "pulsarlm/ops/cuda/attn_params.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::attention::kernel {

/*!
 * @brief The inputs of one call of the attention kernels on block pointers.
 *
 * Each row of sequence_offsets and request_rope_positions belongs to one layout. When rows is n_kv_heads, KV head g
 * reads row g and head_stride is 0. When rows is 1, one block contains every KV head, and KV head g starts at
 * g × head_stride elements in each position of the block. mass is null when the call measures no mass.
 */
template <typename scalar_t> struct block_attention_params {
    const scalar_t* q;  // [input tokens, n_q_heads, head_dim], unrotated
    scalar_t* o;  // [input tokens, n_q_heads, head_dim]
    const std::int32_t* request_offsets;  // [requests + 1]
    const std::int64_t* request_rope_positions;  // [rows, requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    const std::int32_t* block_rope_positions;  // [sequence blocks]
    const std::int32_t* sequence_offsets;  // [rows, requests + 1]
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    const float* k_norm_weight;  // [head_dim] or null
    std::int64_t key_offset;
    std::int64_t value_offset;
    int requests;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int group;
    int rows;
    int token_stride;
    int head_stride;
    int window;
    float scale;
    const float* mass_weights;  // [input tokens]
    float* mass;
    float* mass_norm;
    const std::int64_t* mass_offsets;  // [rows, 2]
    int draft_slots;
    int mass_head_offset;
    int mass_column_stride;
};

/*!
 * @brief The blocks and the input tokens of one request in the row of one KV head.
 *
 * Key j of the request, counted over its blocks in order, is at index j % page_size of block j / page_size, and
 * key_count is the number of keys up to the last input token of the request.
 */
struct request_blocks {
    const std::int64_t* ptrs;
    const std::int32_t* positions;
    int blocks;
    int row;
    int segment_block;
    int first_token;
    int tokens;
    std::int64_t first_position;
    int key_count;
};

template <int page_size> __device__ __forceinline__ int key_position(const request_blocks& request, int key) {
    return request.positions[key / page_size] + key % page_size;
}

/*!
 * @return The key of the request at position, which lies in one of the blocks of the request.
 */
template <int page_size> __device__ __forceinline__ int key_at(const request_blocks& request, std::int64_t position) {
    int low = 0;
    int high = request.blocks;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (request.positions[middle] <= position) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low * page_size + static_cast<int>(position - request.positions[low]);
}

/*!
 * @return The first key of the request whose position is at least position, or key_count when no key is.
 */
template <int page_size>
__device__ __forceinline__ int first_key_from(const request_blocks& request, std::int64_t position) {
    int low = 0;
    int high = request.blocks;
    while (low < high) {
        const int middle = (low + high) / 2;
        if (request.positions[middle] + page_size - 1 < position) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low == request.blocks) {
        return request.key_count;
    }
    const std::int64_t start = request.positions[low];
    const int key = low * page_size + (position > start ? static_cast<int>(position - start) : 0);
    return key < request.key_count ? key : request.key_count;
}

template <typename scalar_t, int page_size>
__device__ __forceinline__ request_blocks find_request_blocks(const block_attention_params<scalar_t>& p, int r, int g) {
    request_blocks request;
    request.row = p.rows == 1 ? 0 : g;
    const std::int32_t* offsets = p.sequence_offsets + static_cast<std::int64_t>(request.row) * (p.requests + 1);
    request.ptrs = p.block_ptrs + offsets[r];
    request.positions = p.block_rope_positions + offsets[r];
    request.blocks = offsets[r + 1] - offsets[r];
    request.segment_block = offsets[r] - offsets[0];
    request.first_token = p.request_offsets[r];
    request.tokens = p.request_offsets[r + 1] - request.first_token;
    request.first_position = p.request_rope_positions[static_cast<std::int64_t>(request.row) * p.requests + r];
    request.key_count = request.tokens > 0 && request.blocks > 0
        ? key_at<page_size>(request, request.first_position + request.tokens - 1) + 1
        : 0;
    return request;
}

/*!
 * @return The first key that the input token at position attends.
 */
template <typename scalar_t, int page_size>
__device__ __forceinline__ int
first_attended_key(const block_attention_params<scalar_t>& p, const request_blocks& request, std::int64_t position) {
    return p.window > 0 ? first_key_from<page_size>(request, position - p.window + 1) : 0;
}

/*!
 * @return The element d of KV head g at key in the tensor at byte offset of each block.
 */
template <typename scalar_t, int page_size>
__device__ __forceinline__ const scalar_t* key_element(
    const block_attention_params<scalar_t>& p,
    const request_blocks& request,
    std::int64_t offset,
    int key,
    int g
) {
    const auto block = reinterpret_cast<const scalar_t*>(request.ptrs[key / page_size] + offset);
    return block + static_cast<std::int64_t>(key % page_size) * p.token_stride +
        static_cast<std::int64_t>(g) * p.head_stride;
}

template <typename scalar_t>
__device__ __forceinline__ float*
mass_entries(const block_attention_params<scalar_t>& p, const request_blocks& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return p.mass + p.mass_offsets[request.row * 2] + (segment_block * p.draft_slots + column) * p.mass_column_stride +
        p.mass_head_offset;
}

template <typename scalar_t>
__device__ __forceinline__ float*
norm_entry(const block_attention_params<scalar_t>& p, const request_blocks& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return p.mass_norm + p.mass_offsets[request.row * 2 + 1] + segment_block * p.draft_slots + column;
}

/*!
 * @brief Sets lo and hi to the elements pair and pair + head_dim / 2 of the query of head h of token, rotated to
 * position and rounded to scalar_t.
 */
template <typename scalar_t>
__device__ __forceinline__ void rotate_query(
    const block_attention_params<scalar_t>& p,
    int token,
    int h,
    std::int64_t position,
    int pair,
    scalar_t& lo,
    scalar_t& hi
) {
    const int half = p.head_dim / 2;
    const scalar_t* row = p.q + (static_cast<std::int64_t>(token) * p.n_q_heads + h) * p.head_dim;
    float cos_a, sin_a;
    attn::rope_sincos_turns(static_cast<int>(position), p.rope_turns[pair], cos_a, sin_a);
    const auto rotated = attn::rope_rotate<scalar_t>(
        static_cast<float>(row[pair]),
        static_cast<float>(row[pair + half]),
        cos_a,
        sin_a
    );
    lo = rotated.lo;
    hi = rotated.hi;
}

}  // namespace pulsarlm::ops::cuda::attention::kernel
