#pragma once

#include "pulsarlm/ops/cuda/attn_params.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace pulsarlm::ops::cuda::attention::kernel {

/*!
 * @brief The input tokens of the requests of a call: the input tokens of request r are [offsets[r], offsets[r + 1]),
 * and the first of them is at RoPE position rope_positions[k × requests + r] in row k.
 */
struct token_list {
    const std::int32_t* offsets;  // [requests + 1]
    const std::int64_t* rope_positions;  // [rows, requests]
    int requests;
};

/*!
 * @brief The blocks of the requests of a call in each of rows rows: the blocks of request r in row k are the sequence
 * blocks [offsets[k × (requests + 1) + r], offsets[k × (requests + 1) + r + 1]), and sequence block b starts at RoPE
 * position rope_positions[b].
 */
struct block_list {
    const std::int64_t* block_ptrs;  // [sequence blocks]
    const std::int32_t* rope_positions;  // [sequence blocks]
    const std::int32_t* offsets;  // [rows, requests + 1]
    int rows;
};

/*!
 * @brief The mass and the norm that gqa and qsa write for each block, the weights of the input tokens in the mass, and
 * the counters that order the CTAs and the contributions of the query tiles to each block.
 */
struct mass_output {
    const float* weights;  // [input tokens]
    float* values;
    float* norm;
    const std::int64_t* offsets;  // [rows, 2]
    std::int32_t* counters;  // [2 + blocks of all rows]
    int draft_slots;
    int head_offset;
    int column_stride;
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
 * @return The request of token, the largest r with request_offsets[r] at most token.
 * @pre requests is at least 1, and request_offsets[0] is at most token.
 */
__device__ __forceinline__ int find_request(const std::int32_t* request_offsets, int requests, int token) {
    int low = 0;
    int high = requests;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (request_offsets[middle] <= token) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

/*!
 * @return The last of the blocks [0, blocks) that starts at most at position, or 0 when none does, where block b
 * starts at positions[b] and the starts ascend.
 * @pre blocks is at least 1.
 */
__device__ __forceinline__ int find_block(const std::int32_t* positions, int blocks, std::int64_t position) {
    int low = 0;
    int high = blocks;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (positions[middle] <= position) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

/*!
 * @brief Sets block to the index in the sequence blocks of the block that holds the RoPE position of token in row
 * row, and index to the position minus the start of that block.
 * @pre token is below request_offsets[requests], and the blocks of its request in row row hold its position.
 */
__device__ __forceinline__ void find_token_block(
    const std::int32_t* request_offsets,
    const std::int64_t* request_rope_positions,
    const std::int32_t* block_rope_positions,
    const std::int32_t* sequence_offsets,
    int requests,
    int row,
    int token,
    int& block,
    int& index
) {
    const int r = find_request(request_offsets, requests, token);
    const std::int32_t* offsets = sequence_offsets + static_cast<std::int64_t>(row) * (requests + 1);
    const std::int64_t position = request_rope_positions[static_cast<std::int64_t>(row) * requests + r] +
        (token - request_offsets[r]);
    const std::int32_t* positions = block_rope_positions + offsets[r];
    const int block_in_request = find_block(positions, offsets[r + 1] - offsets[r], position);
    block = offsets[r] + block_in_request;
    index = static_cast<int>(position - positions[block_in_request]);
}

/*!
 * @return The key of the request at position, which lies in one of the blocks of the request.
 */
template <int page_size> __device__ __forceinline__ int key_at(const request_blocks& request, std::int64_t position) {
    const int block = find_block(request.positions, request.blocks, position);
    return block * page_size + static_cast<int>(position - request.positions[block]);
}

/*!
 * @return The first key of the request whose position is at least position, or key_count when no key is.
 */
template <int page_size>
__device__ __forceinline__ int first_key_from(const request_blocks& request, std::int64_t position) {
    if (request.blocks == 0) {
        return request.key_count;
    }
    int block = find_block(request.positions, request.blocks, position);
    if (request.positions[block] + page_size - 1 < position) {
        ++block;
    }
    if (block == request.blocks) {
        return request.key_count;
    }
    const std::int64_t start = request.positions[block];
    const int key = block * page_size + (position > start ? static_cast<int>(position - start) : 0);
    return key < request.key_count ? key : request.key_count;
}

/*!
 * @return The blocks and the input tokens of request r in the row of KV head g, where row g belongs to KV head g when
 * blocks.rows is above 1, and row 0 belongs to every KV head when blocks.rows is 1.
 */
template <int page_size>
__device__ __forceinline__ request_blocks
find_request_blocks(const token_list& tokens, const block_list& blocks, int r, int g) {
    request_blocks request;
    request.row = blocks.rows == 1 ? 0 : g;
    const std::int32_t* offsets = blocks.offsets + static_cast<std::int64_t>(request.row) * (tokens.requests + 1);
    request.ptrs = blocks.block_ptrs + offsets[r];
    request.positions = blocks.rope_positions + offsets[r];
    request.blocks = offsets[r + 1] - offsets[r];
    request.segment_block = offsets[r] - offsets[0];
    request.first_token = tokens.offsets[r];
    request.tokens = tokens.offsets[r + 1] - request.first_token;
    request.first_position = tokens.rope_positions[static_cast<std::int64_t>(request.row) * tokens.requests + r];
    request.key_count = request.tokens > 0 && request.blocks > 0
        ? key_at<page_size>(request, request.first_position + request.tokens - 1) + 1
        : 0;
    return request;
}

/*!
 * @brief Sets request and tile_in_request to the request and the index within the request of query tile tile, where
 * the n input tokens of request r in [first_token, end_token) form ceil(n / tokens_per_tile) query tiles and the query
 * tiles follow the request order. Every thread of the CTA calls it and receives the same results.
 * @return false past the last query tile.
 */
__device__ __forceinline__ bool find_tile(
    const std::int32_t* request_offsets,
    int requests,
    int first_token,
    int end_token,
    int tokens_per_tile,
    int tile,
    int& request,
    int& tile_in_request
) {
    __shared__ int place[2];
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        if (lane == 0) {
            place[0] = -1;
        }
        int before = 0;
        for (int base = 0; base < requests; base += 32) {
            const int r = base + lane;
            const int tokens = r < requests
                ? max(0, min(request_offsets[r + 1], end_token) - max(request_offsets[r], first_token))
                : 0;
            const int tiles = (tokens + tokens_per_tile - 1) / tokens_per_tile;
            int inclusive = tiles;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
                if (lane >= offset) {
                    inclusive += other;
                }
            }
            const int total = __shfl_sync(0xffffffffu, inclusive, 31);
            if (tile < before + total) {
                const int found = __ffs(__ballot_sync(0xffffffffu, before + inclusive > tile)) - 1;
                const int earlier = __shfl_sync(0xffffffffu, inclusive - tiles, found);
                if (lane == 0) {
                    place[0] = base + found;
                    place[1] = tile - before - earlier;
                }
                break;
            }
            before += total;
        }
    }
    __syncthreads();
    request = place[0];
    tile_in_request = place[1];
    return request >= 0;
}

/*!
 * @return The first key that the input token at position attends, with a sliding window of window keys when window is
 * positive.
 */
template <int page_size>
__device__ __forceinline__ int first_attended_key(const request_blocks& request, int window, std::int64_t position) {
    return window > 0 ? first_key_from<page_size>(request, position - window + 1) : 0;
}

/*!
 * @return The first element of KV head g at key in the tensor at byte offset of each block, where a position of the
 * tensor spans token_stride elements and KV head g starts at g × head_stride elements in a position.
 */
template <typename scalar_type, int page_size>
__device__ __forceinline__ const scalar_type*
key_element(const request_blocks& request, std::int64_t offset, int token_stride, int head_stride, int key, int g) {
    const auto block = reinterpret_cast<const scalar_type*>(request.ptrs[key / page_size] + offset);
    return block + static_cast<std::int64_t>(key % page_size) * token_stride +
        static_cast<std::int64_t>(g) * head_stride;
}

__device__ __forceinline__ float*
mass_entries(const mass_output& output, const request_blocks& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return output.values + output.offsets[request.row * 2] +
        (segment_block * output.draft_slots + column) * output.column_stride + output.head_offset;
}

__device__ __forceinline__ float*
norm_entry(const mass_output& output, const request_blocks& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return output.norm + output.offsets[request.row * 2 + 1] + segment_block * output.draft_slots + column;
}

/*!
 * @brief Sets lo and hi to the elements pair and pair + head_dim / 2 of the query of head h of token in q, rotated to
 * position by rope_turns and rounded to scalar_type.
 */
template <typename scalar_type, int head_dim>
__device__ __forceinline__ void rotate_query(
    const scalar_type* q,
    int n_q_heads,
    const std::uint64_t* rope_turns,
    int token,
    int h,
    std::int64_t position,
    int pair,
    scalar_type& lo,
    scalar_type& hi
) {
    constexpr int half = head_dim / 2;
    const scalar_type* row = q + (static_cast<std::int64_t>(token) * n_q_heads + h) * head_dim;
    float cos_a, sin_a;
    attn::rope_sincos_turns(static_cast<int>(position), rope_turns[pair], cos_a, sin_a);
    const auto rotated = attn::rope_rotate<scalar_type>(
        static_cast<float>(row[pair]),
        static_cast<float>(row[pair + half]),
        cos_a,
        sin_a
    );
    lo = rotated.lo;
    hi = rotated.hi;
}

}  // namespace pulsarlm::ops::cuda::attention::kernel
