#pragma once

#include "pulsarlm/ops/cuda/attention/inputs.hpp"
#include "pulsarlm/ops/cuda/attention/tiles.cuh"
#include "pulsarlm/ops/cuda/mma.cuh"
#include "pulsarlm/ops/cuda/reductions.cuh"
#include "pulsarlm/ops/cuda/request_blocks.cuh"
#include "pulsarlm/ops/cuda/shared_memory_layout.cuh"
#include "pulsarlm/ops/cuda/rope_rotation.cuh"
#include "pulsarlm/ops/cuda/synchronization.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace pulsarlm::ops::cuda::attention::kernel {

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
    int max_decode_tokens;
    int head_offset;
    int column_stride;
};

/*!
 * @return The first element of KV head g at key in the tensor at byte offset of each block, where a position of the
 * tensor spans token_stride elements and KV head g starts at g × head_stride elements in a position.
 */
template <typename scalar_type, int page_size>
__device__ __forceinline__ const scalar_type* key_element(
    const cuda::kernel::request_block_list& request,
    std::int64_t offset,
    int token_stride,
    int head_stride,
    int key,
    int g
) {
    const auto block = reinterpret_cast<const scalar_type*>(request.ptrs[key / page_size] + offset);
    return block + static_cast<std::int64_t>(key % page_size) * token_stride +
        static_cast<std::int64_t>(g) * head_stride;
}

__device__ __forceinline__ float*
mass_entries(const mass_output& output, const cuda::kernel::request_block_list& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return output.values + output.offsets[request.row * 2] +
        (segment_block * output.max_decode_tokens + column) * output.column_stride + output.head_offset;
}

__device__ __forceinline__ float*
norm_entry(const mass_output& output, const cuda::kernel::request_block_list& request, int block, int column) {
    const std::int64_t segment_block = request.segment_block + block;
    return output.norm + output.offsets[request.row * 2 + 1] + segment_block * output.max_decode_tokens + column;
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
    cuda::kernel::rope_sincos_turns(static_cast<int>(position), rope_turns[pair], cos_a, sin_a);
    const auto rotated = cuda::kernel::rope_rotate<scalar_type>(
        static_cast<float>(row[pair]),
        static_cast<float>(row[pair + half]),
        cos_a,
        sin_a
    );
    lo = rotated.lo;
    hi = rotated.hi;
}

/*!
 * @brief The keys of a request in their order.
 */
struct all_keys {
    __device__ int operator()(int key) const {
        return key;
    }

    __device__ int segment_keys() const {
        return std::numeric_limits<int>::max();
    }

    /*!
     * @return The first listed key in block.
     */
    template <int page_size> __device__ int block_start(int block) const {
        return block * page_size;
    }
};

constexpr int attention_warps = 8;

constexpr int attention_threads = attention_warps * 32;

/*!
 * @return The 16-row MMA blocks of one query tile. More rows rotate each key tile for more queries, and fewer rows
 * keep the output accumulators of the larger head dims in registers.
 */
constexpr int attention_row_blocks(int head_dim) {
    return head_dim <= 64 ? 4 : head_dim <= 256 ? 2 : 1;
}

/*!
 * @return The keys of one key tile. The key tiles of rows longer than 512 bytes hold 16 keys, so that the tiles of the
 * larger head dims fit the shared memory of a CTA.
 */
template <typename scalar_type> constexpr int attention_key_tile(int head_dim) {
    return sizeof(scalar_type) * head_dim <= 512 ? 32 : 16;
}

/*!
 * @return The CTAs of the attention kernel that the registers of one SM hold. The tiles of 2-byte elements and head
 * dims up to 128 fit the shared memory of an SM twice.
 */
template <typename scalar_type> constexpr int attention_ctas_per_sm(int head_dim) {
    return sizeof(scalar_type) == 2 && head_dim <= 128 ? 2 : 1;
}

/*!
 * @brief The number of floats in the block maxima of the mass between two settlements.
 */
constexpr int block_maxima_floats = 2048;

/*!
 * @brief The shared memory of one CTA of the attention kernel.
 */
template <typename scalar_type, int head_dim, int row_blocks> struct attention_tiles {
    static constexpr int rows = 16 * row_blocks;
    static constexpr int key_tile = attention_key_tile<scalar_type>(head_dim);
    static constexpr int slots = block_maxima_floats / rows;
    static constexpr int row_lanes = attention_threads / rows;
    static constexpr int row_cols = key_tile / row_lanes;
    static_assert(attention_threads % rows == 0 && row_lanes <= 32 && key_tile % row_lanes == 0);

    scalar_type* sQ;  // [rows, head_dim], swizzled
    scalar_type* sK;  // [key_tile, head_dim], swizzled
    scalar_type* sV;  // [key_tile, head_dim], swizzled
    scalar_type* sP;  // [rows, key_tile]
    float* sS;  // [rows, key_tile]
    float* block_maxima;  // [slots, rows]
    float* Mrow;  // [rows]
    float* Lrow;  // [rows]
    float* row_rescale;  // [rows]
    float* token_weights;  // [rows]
    int* row_first_key;  // [rows]
    int* row_last_key;  // [rows]
    int* blocks;  // [slots]

    static constexpr std::size_t bytes() {
        return sizeof(scalar_type) * (rows * head_dim + 2 * key_tile * head_dim + rows * key_tile) +
            sizeof(float) * (rows * key_tile + slots * rows + 4 * rows) + sizeof(int) * (2 * rows + slots);
    }

    __device__ static attention_tiles carve(unsigned char* base) {
        attention_tiles tiles;
        tiles.sQ = reinterpret_cast<scalar_type*>(base);
        tiles.sK = tiles.sQ + rows * head_dim;
        tiles.sV = tiles.sK + key_tile * head_dim;
        tiles.sP = tiles.sV + key_tile * head_dim;
        tiles.sS = reinterpret_cast<float*>(tiles.sP + rows * key_tile);
        tiles.block_maxima = tiles.sS + rows * key_tile;
        tiles.Mrow = tiles.block_maxima + slots * rows;
        tiles.Lrow = tiles.Mrow + rows;
        tiles.row_rescale = tiles.Lrow + rows;
        tiles.token_weights = tiles.row_rescale + rows;
        tiles.row_first_key = reinterpret_cast<int*>(tiles.token_weights + rows);
        tiles.row_last_key = tiles.row_first_key + rows;
        tiles.blocks = tiles.row_last_key + rows;
        return tiles;
    }
};

/*!
 * @brief Fills the rows [0, rows) of a swizzled tile of row_elems columns. Columns pair and pair + row_elems / 2 of row
 * m contain the values that rotate(m, pair, lo, hi) sets for m below filled_rows, and 0 for the other rows.
 */
template <typename scalar_type, int row_elems, int threads, typename rotate_type>
__device__ __forceinline__ void
fill_rotated_rows(scalar_type* tile, int rows, int filled_rows, const rotate_type& rotate) {
    constexpr int half = row_elems / 2;
    for (int i = threadIdx.x; i < rows * half; i += threads) {
        const int row = i / half;
        const int pair = i % half;
        scalar_type lo = static_cast<scalar_type>(0);
        scalar_type hi = static_cast<scalar_type>(0);
        if (row < filled_rows) {
            rotate(row, pair, lo, hi);
        }
        tile[cuda::kernel::swizzled_offset<row_elems>(row, pair)] = lo;
        tile[cuda::kernel::swizzled_offset<row_elems>(row, pair + half)] = hi;
    }
}

/*!
 * @brief The source row of the asynchronous copies of 0 bytes, as long as the longest staged row.
 */
__device__ __align__(16) const unsigned char empty_row[2048] = {};

/*!
 * @brief Issues the asynchronous copies of the rows [0, tile_rows) of a swizzled tile of row_elems columns from global
 * memory, without a commit.
 *
 * Row m of the tile receives the row_elems elements of the row at source(m) when staged(m) holds, and 0 in every
 * column otherwise.
 * @pre Every source row starts at a multiple of 16 bytes.
 */
template <typename scalar_type, int row_elems, int tile_rows, int threads, typename staged_type, typename source_type>
__device__ __forceinline__ void stage_rows(scalar_type* tile, const staged_type& staged, const source_type& source) {
    constexpr int half = row_elems / 2;
    constexpr int half_chunks = half / 8;
    constexpr int copy_elems = 16 / sizeof(scalar_type);
    static_assert(8 % copy_elems == 0, "the 8 elements of a chunk must fill whole 16-byte copies");
    static_assert(row_elems * sizeof(scalar_type) <= sizeof(empty_row));
    for (int c = threadIdx.x; c < tile_rows * half_chunks; c += threads) {
        const int row = c / half_chunks;
        const int d = (c % half_chunks) * 8;
        const bool copied = staged(row);
        const scalar_type* row_source = copied ? source(row) : reinterpret_cast<const scalar_type*>(empty_row);
        const int bytes = copied ? 16 : 0;
#pragma unroll
        for (int e = 0; e < 8; e += copy_elems) {
            attention::cp_async_16(
                tile + cuda::kernel::swizzled_offset<row_elems>(row, d) + e,
                row_source + d + e,
                bytes
            );
            attention::cp_async_16(
                tile + cuda::kernel::swizzled_offset<row_elems>(row, d + half) + e,
                row_source + half + d + e,
                bytes
            );
        }
    }
}

/*!
 * @return The first of the 8 pairs that thread tid rotates in each row in rotate_rows.
 */
template <int row_elems> __device__ __forceinline__ int first_rotated_pair(int tid) {
    return tid % (row_elems / 16) * 8;
}

/*!
 * @brief Copies the 8 elements at source to destination, where both start at a multiple of 16 bytes.
 */
template <typename scalar_type>
__device__ __forceinline__ void copy_chunk(scalar_type* destination, const scalar_type* source) {
    static_assert(sizeof(scalar_type) == 2 || sizeof(scalar_type) == 4);
    *reinterpret_cast<uint4*>(destination) = *reinterpret_cast<const uint4*>(source);
    if constexpr (sizeof(scalar_type) == 4) {
        *reinterpret_cast<uint4*>(destination + 4) = *reinterpret_cast<const uint4*>(source + 4);
    }
}

/*!
 * @brief Rotates in place the rows m below tile_rows of a swizzled tile of row_elems columns for which rotated(m)
 * holds.
 *
 * Thread t calls rotate(m, lo, hi) on the columns [p, p + 8) in lo and [p + row_elems / 2, p + row_elems / 2 + 8) in
 * hi of its rows m, where p = first_rotated_pair<row_elems>(t) is the same in every row of the thread, and writes lo
 * and hi back.
 */
template <typename scalar_type, int row_elems, int tile_rows, int threads, typename rotated_type, typename rotate_type>
__device__ __forceinline__ void rotate_rows(scalar_type* tile, const rotated_type& rotated, const rotate_type& rotate) {
    constexpr int half = row_elems / 2;
    constexpr int half_chunks = half / 8;
    static_assert(threads % half_chunks == 0, "every chunk of a thread must hold the same pairs");
    const int pair = first_rotated_pair<row_elems>(threadIdx.x);
    for (int row = threadIdx.x / half_chunks; row < tile_rows; row += threads / half_chunks) {
        if (!rotated(row)) {
            continue;
        }
        const int lo_at = cuda::kernel::swizzled_offset<row_elems>(row, pair);
        const int hi_at = cuda::kernel::swizzled_offset<row_elems>(row, pair + half);
        alignas(16) scalar_type lo[8];
        alignas(16) scalar_type hi[8];
        copy_chunk(lo, tile + lo_at);
        copy_chunk(hi, tile + hi_at);
        rotate(row, lo, hi);
        copy_chunk(tile + lo_at, lo);
        copy_chunk(tile + hi_at, hi);
    }
}

/*!
 * @return sum plus the products of the 4 elements of a and b, added in order with fp32 FMAs.
 */
__device__ __forceinline__ float add_products(const float4& a, const float4& b, float sum) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, sum))));
}

/*!
 * @brief Adds to scores the dot products of the rows row and row + 8 of the swizzled float tile sQ with the rows key
 * and key + 1 of the swizzled float tile sK, in the order (row, key), (row, key + 1), (row + 8, key), (row + 8, key +
 * 1).
 */
template <int row_elems>
__device__ __forceinline__ void
add_float_scores(const float* sQ, const float* sK, int row, int key, float (&scores)[4]) {
#pragma unroll 8
    for (int d = 0; d < row_elems; d += 4) {
        const auto load = [&](const float* tile, int tile_row) {
            return *reinterpret_cast<const float4*>(&tile[cuda::kernel::swizzled_offset<row_elems>(tile_row, d)]);
        };
        const float4 low_query = load(sQ, row);
        const float4 high_query = load(sQ, row + 8);
        const float4 first_key = load(sK, key);
        const float4 second_key = load(sK, key + 1);
        scores[0] = add_products(low_query, first_key, scores[0]);
        scores[1] = add_products(low_query, second_key, scores[1]);
        scores[2] = add_products(high_query, first_key, scores[2]);
        scores[3] = add_products(high_query, second_key, scores[3]);
    }
}

/*!
 * @brief sS[row][key] = the dot product of the rows of sQ in the 16-row blocks below used_blocks with the keys of sK,
 * with the (row block, 8-key subtile) pairs striped across the warps. Tiles of 2-byte elements multiply on the tensor
 * cores, and float tiles multiply with fp32 FMAs.
 */
template <typename scalar_type, int key_tile, int row_elems, bool bf16, int nwarps>
__device__ __forceinline__ void
tile_scores(const scalar_type* sQ, const scalar_type* sK, float* sS, int used_blocks, int warp) {
    constexpr int subtiles = key_tile / 8;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int quad = lane >> 3;
    const int rin = lane & 7;
    const int arow = (quad & 1) * 8 + rin;
    const int acol = (quad >> 1) * 8;
    for (int task = warp; task < used_blocks * subtiles; task += nwarps) {
        const int block = task / subtiles;
        const int subtile = task % subtiles;
        float acc[4] = {0, 0, 0, 0};
        if constexpr (std::is_same_v<scalar_type, float>) {
            add_float_scores<row_elems>(sQ, sK, block * 16 + gid, subtile * 8 + tg * 2, acc);
        } else {
            const int chunk = subtile >> 1;
            const int within = subtile & 1;
#pragma unroll
            for (int dc = 0; dc < row_elems / 16; ++dc) {
                std::uint32_t ra[4];
                std::uint32_t kf[4];
                mma::ldmatrix_x4(ra, &sQ[cuda::kernel::swizzled_offset<row_elems>(block * 16 + arow, dc * 16 + acol)]);
                mma::ldmatrix_x4(kf, &sK[cuda::kernel::swizzled_offset<row_elems>(chunk * 16 + arow, dc * 16 + acol)]);
                std::uint32_t b[2] = {within ? kf[1] : kf[0], within ? kf[3] : kf[2]};
                mma::mma_m16n8k16<bf16>(acc, ra, b, acc);
            }
        }
        float* scores = sS + block * 16 * key_tile + subtile * 8 + tg * 2;
        scores[gid * key_tile] = acc[0];
        scores[gid * key_tile + 1] = acc[1];
        scores[(gid + 8) * key_tile] = acc[2];
        scores[(gid + 8) * key_tile + 1] = acc[3];
    }
}

/*!
 * @brief Writes the mass and the norm of the blocks [first_block, end_block) of one query tile, one block per thread.
 *
 * The maxima of block blocks[i] are block_maxima[i × rows + m] for row m of the tile, for i below emitted, and the
 * tile attends no key of the other blocks. A request with at most max_decode_tokens input tokens takes the mass of each
 * input token in its own column. Column 0 of a longer request takes the contribution of the tile to block b after
 * block_counters[b] reaches the number of earlier tiles that reach block b, and the last tile of the request sets
 * block_counters[b] to 0.
 */
template <int page_size>
__device__ __noinline__ void settle_mass(
    const mass_output& output,
    int group,
    const cuda::kernel::request_block_list& request,
    const float* block_maxima,
    int rows,
    const int* blocks,
    int emitted,
    const float* token_weights,
    int tile_first,
    int tile_tokens,
    int tile_in_request,
    int tokens_per_tile,
    std::int32_t* block_counters,
    int first_block,
    int end_block
) {
    const bool per_token = request.tokens <= output.max_decode_tokens;
    const int first_key_of_request = request.key_count - request.tokens;
    const int last_tile = (request.tokens - 1) / tokens_per_tile;
    for (int block = first_block + static_cast<int>(threadIdx.x); block < end_block; block += blockDim.x) {
        int slot = 0;
        int high = emitted;
        while (slot < high) {
            const int middle = (slot + high) / 2;
            if (blocks[middle] < block) {
                slot = middle + 1;
            } else {
                high = middle;
            }
        }
        const bool emitted_block = slot < emitted && blocks[slot] == block;
        const float* maxima = block_maxima + (emitted_block ? slot : 0) * rows;
        auto attends = [&](int token) { return emitted_block && maxima[token * group] > -CUDART_INF_F; };
        if (per_token) {
            for (int token = 0; token < tile_tokens; ++token) {
                const bool attended = attends(token);
                const float weight = token_weights[token];
                float* entries = mass_entries(output, request, block, tile_first + token);
                for (int m = 0; m < group; ++m) {
                    entries[m] = attended ? weight * maxima[token * group + m] : 0.0f;
                }
                *norm_entry(output, request, block, tile_first + token) = attended ? weight : 0.0f;
            }
            continue;
        }
        const int first_tile = max(0, block * page_size - first_key_of_request) / tokens_per_tile;
        assert(tile_in_request >= first_tile);
        int* counter = block_counters + block;
        if (tile_in_request > first_tile) {
            while (load_acquire(counter) != tile_in_request - first_tile) {
            }
        }
        bool attended = false;
        float norm = 0.0f;
        for (int token = 0; token < tile_tokens; ++token) {
            if (attends(token)) {
                norm = attended ? norm + token_weights[token] : token_weights[token];
                attended = true;
            }
        }
        const bool first = tile_in_request == first_tile;
        if (first || attended) {
            float* entries = mass_entries(output, request, block, 0);
            float* norm_at = norm_entry(output, request, block, 0);
            float earlier[max_query_heads_per_kv_head];
            float earlier_norm = 0.0f;
            if (!first) {
#pragma unroll
                for (int m = 0; m < max_query_heads_per_kv_head; ++m) {
                    earlier[m] = m < group ? __ldcg(entries + m) : 0.0f;
                }
                earlier_norm = __ldcg(norm_at);
            }
#pragma unroll
            for (int m = 0; m < max_query_heads_per_kv_head; ++m) {
                if (m >= group) {
                    break;
                }
                float contribution = 0.0f;
                bool started = false;
                for (int token = 0; token < tile_tokens; ++token) {
                    if (attends(token)) {
                        const float term = token_weights[token] * maxima[token * group + m];
                        contribution = started ? contribution + term : term;
                        started = true;
                    }
                }
                __stcg(entries + m, first ? contribution : earlier[m] + contribution);
            }
            __stcg(norm_at, first ? norm : earlier_norm + norm);
        }
        if (tile_in_request < last_tile) {
            add_release(counter, 1);
        } else if (!first) {
            atomicExch(counter, 0);
        }
    }
}

/*!
 * @return The value accumulators of one 16-row block of a query tile in each thread of an attention kernel.
 */
template <int head_dim> constexpr int value_accums() {
    return attention::pv_slabs_per_warp<head_dim, attention_warps>() * attention::pv_slab_accums;
}

/*!
 * @brief The input tokens [first, first + tokens) of a request that form one query tile, where row m of the tile is
 * input token m / group of the tile and query head m % group of its KV head.
 *
 * The rows below rows_used fill used_blocks 16-row blocks. Key first_key is the key of the first input token of the
 * request, and the first input token of the tile is at RoPE position position.
 */
struct query_tile {
    int in_request;
    int first;
    int tokens;
    int rows_used;
    int used_blocks;
    int first_key;
    std::int64_t position;
};

/*!
 * @return Query tile tile_in_request of request, where a query tile holds tokens_per_tile input tokens.
 */
__device__ __forceinline__ query_tile
find_query_tile(const cuda::kernel::request_block_list& request, int tokens_per_tile, int group, int tile_in_request) {
    query_tile tile;
    tile.in_request = tile_in_request;
    tile.first = tile_in_request * tokens_per_tile;
    tile.tokens = min(tokens_per_tile, request.tokens - tile.first);
    tile.rows_used = tile.tokens * group;
    tile.used_blocks = (tile.rows_used + 15) / 16;
    tile.first_key = request.key_count - request.tokens;
    tile.position = request.first_position + tile.first;
    return tile;
}

/*!
 * @brief Sets the softmax state of every row of the tiles to empty. Row m below rows_used attends the keys
 * [first_key(t), last_key(t)] of its input token t, and the other rows attend no key.
 */
template <typename scalar_type, int head_dim, int row_blocks, typename first_key_type, typename last_key_type>
__device__ __forceinline__ void start_rows(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    int rows_used,
    int group,
    const first_key_type& first_key,
    const last_key_type& last_key
) {
    for (int row = threadIdx.x; row < tiles.rows; row += attention_threads) {
        const bool used = row < rows_used;
        tiles.row_first_key[row] = used ? first_key(row / group) : std::numeric_limits<int>::max();
        tiles.row_last_key[row] = used ? last_key(row / group) : -1;
        tiles.Mrow[row] = -CUDART_INF_F;
        tiles.Lrow[row] = 0.0f;
        tiles.row_rescale[row] = 1.0f;
    }
}

/*!
 * @return The first and the last key that the row of this thread attends.
 */
template <typename scalar_type, int head_dim, int row_blocks>
__device__ __forceinline__ std::pair<int, int>
row_keys(const attention_tiles<scalar_type, head_dim, row_blocks>& tiles) {
    const int row = threadIdx.x / tiles.row_lanes;
    return {tiles.row_first_key[row], tiles.row_last_key[row]};
}

/*!
 * @brief Sets token_weights[m] to the mass weight of input token m of the tile, and to 0 past the input tokens of the
 * tile.
 */
template <typename scalar_type, int head_dim, int row_blocks>
__device__ __forceinline__ void load_token_weights(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const float* weights,
    const cuda::kernel::request_block_list& request,
    const query_tile& tile
) {
    for (int row = threadIdx.x; row < tiles.rows; row += attention_threads) {
        tiles.token_weights[row] = row < tile.tokens ? weights[request.first_token + tile.first + row] : 0.0f;
    }
}

/*!
 * @return Whether an input token of the request has a positive mass weight. Every thread of the CTA calls it and
 * receives the same result.
 */
__device__ __forceinline__ bool
has_weighted_token(const float* weights, const cuda::kernel::request_block_list& request) {
    bool weighted = false;
    for (int i = threadIdx.x; i < request.tokens && !weighted; i += attention_threads) {
        weighted = weights[request.first_token + i] > 0.0f;
    }
    return __syncthreads_or(weighted);
}

/*!
 * @brief Fills sQ with the queries of the rows of the tile for KV head g, rotated to the positions of their input
 * tokens.
 */
template <typename scalar_type, int head_dim>
__device__ __forceinline__ void load_queries(
    scalar_type* sQ,
    const scalar_type* q,
    int n_q_heads,
    const std::uint64_t* rope_turns,
    int group,
    const cuda::kernel::request_block_list& request,
    const query_tile& tile,
    int g
) {
    fill_rotated_rows<scalar_type, head_dim, attention_threads>(
        sQ,
        tile.used_blocks * 16,
        tile.rows_used,
        [&](int row, int pair, scalar_type& lo, scalar_type& hi) {
            const int token = row / group;
            rotate_query<scalar_type, head_dim>(
                q,
                n_q_heads,
                rope_turns,
                request.first_token + tile.first + token,
                g * group + row % group,
                tile.position + token,
                pair,
                lo,
                hi
            );
        }
    );
}

/*!
 * @return The listed keys [lo, hi) that split split of splits attends out of the listed keys [start_key, end_key).
 * Every split except the last spans the same multiple of key_tile keys, moved back to the start of its first block.
 */
template <int page_size, int key_tile, typename key_map_type>
__device__ __forceinline__ std::pair<int, int>
split_keys(const key_map_type& key_map, int start_key, int end_key, int splits, int split) {
    const int per_split = ((end_key - start_key + splits - 1) / splits + key_tile - 1) / key_tile * key_tile;
    auto boundary = [&](int s) {
        if (s == 0) {
            return start_key;
        }
        const std::int64_t nominal = start_key + static_cast<std::int64_t>(s) * per_split;
        if (nominal >= end_key) {
            return end_key;
        }
        return max(start_key, key_map.template block_start<page_size>(key_map(static_cast<int>(nominal)) / page_size));
    };
    return {boundary(split), boundary(split + 1)};
}

/*!
 * @brief The RoPE turns and the key norm weights of the 8 pairs that one thread rotates in each key row.
 */
struct key_rotation {
    std::uint64_t turns[8];
    float lo_weight[8];
    float hi_weight[8];
};

/*!
 * @return The rotation of the pairs of this thread, with weights of 1 when k_norm_weight is null.
 */
template <int head_dim>
__device__ __forceinline__ key_rotation load_key_rotation(const std::uint64_t* rope_turns, const float* k_norm_weight) {
    const int first_pair = first_rotated_pair<head_dim>(threadIdx.x);
    key_rotation rotation;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rotation.turns[j] = rope_turns[first_pair + j];
        rotation.lo_weight[j] = k_norm_weight ? k_norm_weight[first_pair + j] : 1.0f;
        rotation.hi_weight[j] = k_norm_weight ? k_norm_weight[first_pair + j + head_dim / 2] : 1.0f;
    }
    return rotation;
}

/*!
 * @brief Issues the copies of key tile t of the listed keys [lo, hi) of KV head g from the tensor at byte offset of
 * each block into tile, and commits them. At t = end_tile, it commits no copies.
 */
template <typename scalar_type, int page_size, int head_dim, int key_tile, typename key_map_type>
__device__ __forceinline__ void stage_key_tile(
    scalar_type* tile,
    const cuda::kernel::request_block_list& request,
    const key_map_type& key_map,
    int lo,
    int hi,
    std::int64_t offset,
    int token_stride,
    int head_stride,
    int g,
    int t,
    int end_tile
) {
    if (t < end_tile) {
        stage_rows<scalar_type, head_dim, key_tile, attention_threads>(
            tile,
            [&](int row) {
                const int key = t * key_tile + row;
                return key >= lo && key < hi;
            },
            [&](int row) {
                return key_element<scalar_type, page_size>(
                    request,
                    offset,
                    token_stride,
                    head_stride,
                    key_map(t * key_tile + row),
                    g
                );
            }
        );
    }
    attention::cp_async_commit();
}

/*!
 * @brief Multiplies the staged keys of key tile t in sK by the key norm weights and rotates them to their positions.
 */
template <typename scalar_type, int page_size, int head_dim, int key_tile, typename key_map_type>
__device__ __forceinline__ void rotate_key_tile(
    scalar_type* sK,
    const cuda::kernel::request_block_list& request,
    const key_map_type& key_map,
    int lo,
    int hi,
    const key_rotation& rotation,
    int t
) {
    rotate_rows<scalar_type, head_dim, key_tile, attention_threads>(
        sK,
        [&](int row) {
            const int key = t * key_tile + row;
            return key >= lo && key < hi;
        },
        [&](int row, scalar_type(&lo_values)[8], scalar_type(&hi_values)[8]) {
            const int position = cuda::kernel::key_position<page_size>(request, key_map(t * key_tile + row));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float cos_a;
                float sin_a;
                cuda::kernel::rope_sincos_turns(position, rotation.turns[j], cos_a, sin_a);
                const auto rotated = cuda::kernel::rope_rotate<scalar_type>(
                    __fmul_rn(static_cast<float>(lo_values[j]), rotation.lo_weight[j]),
                    __fmul_rn(static_cast<float>(hi_values[j]), rotation.hi_weight[j]),
                    cos_a,
                    sin_a
                );
                lo_values[j] = rotated.lo;
                hi_values[j] = rotated.hi;
            }
        }
    );
}

/*!
 * @brief Sets scores[j] to the score in sS of column j × row_lanes + row_lane of key tile t for the row of this thread,
 * times scale, or to -inf when the key lies outside [lo, hi) or outside [row_first_key, row_last_key].
 * @return The largest of scores.
 */
template <typename scalar_type, int head_dim, int row_blocks, int row_cols>
__device__ __forceinline__ float read_scores(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    int t,
    int lo,
    int hi,
    int row_first_key,
    int row_last_key,
    float scale,
    float (&scores)[row_cols]
) {
    const int row = threadIdx.x / tiles.row_lanes;
    const int row_lane = threadIdx.x % tiles.row_lanes;
    float largest = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < row_cols; ++j) {
        const int c = j * tiles.row_lanes + row_lane;
        const int key = t * tiles.key_tile + c;
        const bool attended = key >= lo && key < hi && key >= row_first_key && key <= row_last_key;
        scores[j] = attended ? scale * tiles.sS[row * tiles.key_tile + c] : -CUDART_INF_F;
        largest = fmaxf(largest, scores[j]);
    }
    return largest;
}

/*!
 * @brief One online softmax step of the row of this thread over the scores of a key tile, whose largest score in this
 * thread is lane_max. Writes the probabilities into sP and the factor of the earlier output into row_rescale, and
 * updates Mrow and Lrow.
 */
template <typename scalar_type, int head_dim, int row_blocks, int row_cols>
__device__ __forceinline__ void update_softmax(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const float (&scores)[row_cols],
    float lane_max
) {
    constexpr int row_lanes = attention_tiles<scalar_type, head_dim, row_blocks>::row_lanes;
    const int row = threadIdx.x / row_lanes;
    const int row_lane = threadIdx.x % row_lanes;
    const float tmax = cuda::kernel::lane_max<row_lanes>(lane_max);
    const float old_max = tiles.Mrow[row];
    const float new_max = fmaxf(old_max, tmax);
    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < row_cols; ++j) {
        const int c = j * row_lanes + row_lane;
        const float pw = scores[j] > -CUDART_INF_F ? __expf(scores[j] - new_max) : 0.0f;
        tiles.sP[row * tiles.key_tile + c] = static_cast<scalar_type>(pw);
        lsum += pw;
    }
    lsum = cuda::kernel::lane_sum<row_lanes>(lsum);
    if (row_lane == 0) {
        const float correction = new_max == -CUDART_INF_F ? 1.0f : __expf(old_max - new_max);
        tiles.row_rescale[row] = correction;
        tiles.Mrow[row] = new_max;
        tiles.Lrow[row] = tiles.Lrow[row] * correction + lsum;
    }
}

/*!
 * @brief Rescales the output of the used 16-row blocks by row_rescale and adds the product of sP and sV.
 */
template <bool bf16, typename scalar_type, int head_dim, int row_blocks, int accums>
__device__ __forceinline__ void accumulate_values(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    int used_blocks,
    float (&out)[row_blocks][accums]
) {
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int block = 0; block < row_blocks; ++block) {
        if (block >= used_blocks) {
            break;
        }
        attention::tile_pv_registers<
            scalar_type,
            attention_tiles<scalar_type, head_dim, row_blocks>::key_tile,
            head_dim,
            bf16,
            attention_warps,
            true>(tiles.sP + block * 16 * tiles.key_tile, tiles.sV, tiles.row_rescale + block * 16, out[block], warp);
    }
}

/*!
 * @return The number of entries of block_maxima that one key tile can add, one per segment of segment_keys keys.
 */
template <int page_size, int key_tile, typename key_map_type>
__device__ __forceinline__ int maxima_per_key_tile(const key_map_type& key_map) {
    return key_tile / min(min(page_size, key_tile), key_map.segment_keys());
}

/*!
 * @brief Writes run_max of the row of this thread and run_block as entry emitted of block_maxima and blocks, and
 * counts the entry.
 */
template <typename scalar_type, int head_dim, int row_blocks>
__device__ __forceinline__ void emit_block_maximum(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    int run_block,
    float run_max,
    int& emitted
) {
    if (threadIdx.x % tiles.row_lanes == 0) {
        tiles.block_maxima[emitted * tiles.rows + threadIdx.x / tiles.row_lanes] = run_max;
    }
    if (threadIdx.x == 0) {
        tiles.blocks[emitted] = run_block;
    }
    ++emitted;
}

/*!
 * @brief Adds the score maxima of the row of this thread over the segments of key tile t in [lo, hi) to the running
 * maximum run_max of block run_block. A segment in a later block first emits the running maximum and starts a new run.
 */
template <int page_size, typename scalar_type, int head_dim, int row_blocks, int row_cols, typename key_map_type>
__device__ __forceinline__ void add_segment_maxima(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const key_map_type& key_map,
    int t,
    int lo,
    int hi,
    const float (&scores)[row_cols],
    int& run_block,
    float& run_max,
    int& emitted
) {
    constexpr int key_tile = attention_tiles<scalar_type, head_dim, row_blocks>::key_tile;
    constexpr int row_lanes = attention_tiles<scalar_type, head_dim, row_blocks>::row_lanes;
    const int row_lane = threadIdx.x % row_lanes;
    const int segment = min(min(page_size, key_tile), key_map.segment_keys());
    const int segments = key_tile / segment;
    for (int k = 0; k < segments; ++k) {
        const int start = t * key_tile + k * segment;
        if (start + segment <= lo || start >= hi) {
            continue;
        }
        float segment_max = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < row_cols; ++j) {
            if ((j * row_lanes + row_lane) / segment == k) {
                segment_max = fmaxf(segment_max, scores[j]);
            }
        }
        segment_max = cuda::kernel::lane_max<row_lanes>(segment_max);
        const int block = key_map(max(start, lo)) / page_size;
        if (block != run_block) {
            if (run_block >= 0) {
                emit_block_maximum(tiles, run_block, run_max, emitted);
            }
            run_block = block;
            run_max = segment_max;
        } else {
            run_max = fmaxf(run_max, segment_max);
        }
    }
}

/*!
 * @brief Adds the attention of the rows of the tile on the listed keys [lo, hi) of KV head g to out, one key tile at a
 * time, and updates Mrow and Lrow. The keys and the values of a block start at byte offsets key_offset and
 * value_offset, and their tokens and their KV heads lie token_stride and head_stride elements apart. In each key tile
 * t, add_score_maxima(t, scores) runs after the scores of the rows are read, and settle_score_maxima() runs last.
 * @pre Every thread of the CTA calls attend_key_tiles after the queries and the row keys of the tile are loaded.
 */
template <
    bool bf16,
    int page_size,
    typename scalar_type,
    int head_dim,
    int row_blocks,
    int accums,
    typename key_map_type,
    typename add_score_maxima_type,
    typename settle_score_maxima_type>
__device__ __forceinline__ void attend_key_tiles(
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const cuda::kernel::request_block_list& request,
    const key_map_type& key_map,
    int lo,
    int hi,
    std::int64_t key_offset,
    std::int64_t value_offset,
    int token_stride,
    int head_stride,
    int g,
    const key_rotation& rotation,
    int used_blocks,
    float scale,
    float (&out)[row_blocks][accums],
    const add_score_maxima_type& add_score_maxima,
    const settle_score_maxima_type& settle_score_maxima
) {
    using tiles_type = attention_tiles<scalar_type, head_dim, row_blocks>;
    constexpr int key_tile = tiles_type::key_tile;
    const int first_tile = lo / key_tile;
    const int end_tile = lo < hi ? (hi + key_tile - 1) / key_tile : first_tile;
    auto stage = [&](scalar_type* destination, std::int64_t offset, int t) {
        stage_key_tile<scalar_type, page_size, head_dim, key_tile>(
            destination,
            request,
            key_map,
            lo,
            hi,
            offset,
            token_stride,
            head_stride,
            g,
            t,
            end_tile
        );
    };
    const auto [row_first_key, row_last_key] = row_keys(tiles);
    stage(tiles.sK, key_offset, first_tile);
    stage(tiles.sV, value_offset, first_tile);
    for (int t = first_tile; t < end_tile; ++t) {
        attention::cp_async_wait<1>();
        rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(tiles.sK, request, key_map, lo, hi, rotation, t);
        __syncthreads();
        tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
            tiles.sQ,
            tiles.sK,
            tiles.sS,
            used_blocks,
            threadIdx.x >> 5
        );
        __syncthreads();
        stage(tiles.sK, key_offset, t + 1);
        float scores[tiles_type::row_cols];
        const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, scale, scores);
        add_score_maxima(t, scores);
        update_softmax(tiles, scores, lane_max);
        attention::cp_async_wait<1>();
        __syncthreads();
        accumulate_values<bf16>(tiles, used_blocks, out);
        __syncthreads();
        stage(tiles.sV, value_offset, t + 1);
        settle_score_maxima();
    }
}

/*!
 * @return The first block that the split whose keys start at listed key key owns, where the listed keys end at
 * end_key in block last_block.
 */
template <int page_size, typename key_map_type>
__device__ __forceinline__ int first_owned_block(const key_map_type& key_map, int key, int end_key, int last_block) {
    return key >= end_key ? last_block + 1 : key_map(key) / page_size;
}

/*!
 * @return The index of the first block of the request in the counters of the blocks of all rows, where the counters
 * of row k follow the counters of the rows before it.
 */
__device__ __forceinline__ int block_counter_offset(
    const cuda::kernel::block_list& blocks,
    int requests,
    const cuda::kernel::request_block_list& request
) {
    int offset = request.segment_block;
    for (int k = 0; k < request.row; ++k) {
        const std::int32_t* offsets = blocks.offsets + static_cast<std::int64_t>(k) * (requests + 1);
        offset += offsets[requests] - offsets[0];
    }
    return offset;
}

/*!
 * @brief Settles the mass of the blocks [settled_until, end_block) from the emitted entries of block_maxima, then sets
 * settled_until to end_block and emitted to 0.
 */
template <int page_size, typename scalar_type, int head_dim, int row_blocks>
__device__ __forceinline__ void settle_tile_mass(
    const mass_output& output,
    int group,
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const cuda::kernel::request_block_list& request,
    const query_tile& tile,
    int tokens_per_tile,
    std::int32_t* block_counters,
    int& emitted,
    int& settled_until,
    int end_block
) {
    __syncthreads();
    settle_mass<page_size>(
        output,
        group,
        request,
        tiles.block_maxima,
        tiles.rows,
        tiles.blocks,
        emitted,
        tiles.token_weights,
        tile.first,
        tile.tokens,
        tile.in_request,
        tokens_per_tile,
        block_counters,
        settled_until,
        end_block
    );
    settled_until = end_block;
    emitted = 0;
    __syncthreads();
}

/*!
 * @brief Writes zero mass and norm in the columns of the tile for the blocks of the request after the blocks that the
 * tile reads, where the keys of the tile end in block last_block.
 */
template <int page_size>
__device__ __forceinline__ void clear_unread_mass(
    const mass_output& output,
    int group,
    const cuda::kernel::request_block_list& request,
    const query_tile& tile,
    int last_block
) {
    const bool per_token = request.tokens <= output.max_decode_tokens;
    const int first_unread = per_token ? last_block + 1 : (request.key_count - 1) / page_size + 1;
    const int columns = per_token ? tile.tokens : tile.in_request == 0 ? 1 : 0;
    for (int i = threadIdx.x; i < (request.blocks - first_unread) * columns; i += attention_threads) {
        const int block = first_unread + i / columns;
        const int column = per_token ? tile.first + i % columns : 0;
        float* entries = mass_entries(output, request, block, column);
        for (int m = 0; m < group; ++m) {
            entries[m] = 0.0f;
        }
        *norm_entry(output, request, block, column) = 0.0f;
    }
}

/*!
 * @brief Writes the output of the used rows of the tile for KV head g into o, divided by the row sums.
 */
template <typename scalar_type, int head_dim, int row_blocks, int accums>
__device__ __forceinline__ void store_output(
    scalar_type* o,
    int n_q_heads,
    int group,
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const cuda::kernel::request_block_list& request,
    const query_tile& tile,
    int g,
    const float (&out)[row_blocks][accums]
) {
    const int warp = threadIdx.x >> 5;
    const int gid = (threadIdx.x & 31) >> 2;
#pragma unroll
    for (int block = 0; block < row_blocks; ++block) {
        if (block >= tile.used_blocks) {
            break;
        }
        const float inv_low = 1.0f / tiles.Lrow[block * 16 + gid];
        const float inv_high = 1.0f / tiles.Lrow[block * 16 + gid + 8];
        attention::for_each_pv_register<head_dim, attention_warps>(out[block], warp, [&](int m, int col, float value) {
            const int tile_row = block * 16 + m;
            if (tile_row < tile.rows_used) {
                const std::int64_t token = request.first_token + tile.first + tile_row / group;
                const int h = g * group + tile_row % group;
                o[(token * n_q_heads + h) * head_dim + col] = static_cast<scalar_type>(
                    value * (m < 8 ? inv_low : inv_high)
                );
            }
        });
    }
}

/*!
 * @brief Writes the partial output, the row maxima and the row sums of the used rows of the tile at row cta × rows of
 * o_partial, m_partial and l_partial.
 */
template <typename scalar_type, int head_dim, int row_blocks, int accums>
__device__ __forceinline__ void store_partials(
    float* o_partial,
    float* m_partial,
    float* l_partial,
    int cta,
    const attention_tiles<scalar_type, head_dim, row_blocks>& tiles,
    const query_tile& tile,
    const float (&out)[row_blocks][accums]
) {
    const int warp = threadIdx.x >> 5;
    const std::int64_t base = static_cast<std::int64_t>(cta) * tiles.rows;
    for (int m = threadIdx.x; m < tile.rows_used; m += attention_threads) {
        m_partial[base + m] = tiles.Mrow[m];
        l_partial[base + m] = tiles.Lrow[m];
    }
#pragma unroll
    for (int block = 0; block < row_blocks; ++block) {
        if (block >= tile.used_blocks) {
            break;
        }
        attention::for_each_pv_register<head_dim, attention_warps>(out[block], warp, [&](int m, int col, float value) {
            const int tile_row = block * 16 + m;
            if (tile_row < tile.rows_used) {
                o_partial[(base + tile_row) * head_dim + col] = value;
            }
        });
    }
}

}  // namespace pulsarlm::ops::cuda::attention::kernel

namespace pulsarlm::ops::cuda::attention {

/*!
 * @return The device form of mass, with the counters that order the CTAs and the contributions of the query tiles.
 * @pre The tensors of mass and counters passed check_mass.
 */
inline kernel::mass_output make_mass_output(const mass_output& mass, at::Tensor& counters) {
    return kernel::mass_output{
        .weights = mass.request_mass_weights.data_ptr<float>(),
        .values = mass.sequence_mass.data_ptr<float>(),
        .norm = mass.sequence_mass_norm.data_ptr<float>(),
        .offsets = mass.sequence_mass_offsets.data_ptr<std::int64_t>(),
        .counters = counters.data_ptr<std::int32_t>(),
        .max_decode_tokens = static_cast<int>(mass.max_decode_tokens),
        .head_offset = static_cast<int>(mass.mass_head_offset),
        .column_stride = static_cast<int>(mass.mass_column_stride),
    };
}

}  // namespace pulsarlm::ops::cuda::attention
