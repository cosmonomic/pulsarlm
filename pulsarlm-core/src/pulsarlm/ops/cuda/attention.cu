#include "pulsarlm/ops/cuda/attention.hpp"

#include "pulsarlm/ops/cuda/block_attention.cuh"
#include "pulsarlm/ops/cuda/attn_common.cuh"
#include "pulsarlm/ops/cuda/attn_tiles.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/kernel.cuh"
#include "pulsarlm/ops/rope_tables.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <math_constants.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <tuple>
#include <utility>

namespace pulsarlm::ops::cuda::attention {
namespace kernel {

/*!
 * @brief The key groups that each input token selects for each KV head: the selected key groups of input token t and
 * KV head k are groups[(t × rows + k) × width + i] for i below counts[t × rows + k], in ascending order.
 */
struct key_group_selection {
    const std::int32_t* groups;
    const std::int32_t* counts;
    int width;
    int ratio;
};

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

/*!
 * @brief The keys of the count selected key groups of an input token, in ascending order: listed key k is key
 * groups[k / ratio] × ratio + k % ratio.
 */
struct selected_keys {
    const std::int32_t* groups;
    int count;
    int ratio;

    __device__ int operator()(int key) const {
        return this->groups[key / this->ratio] * this->ratio + key % this->ratio;
    }

    __device__ int segment_keys() const {
        return this->ratio;
    }

    /*!
     * @return The first listed key in block or in a later block.
     */
    template <int page_size> __device__ int block_start(int block) const {
        const int first_group = block * (page_size / this->ratio);
        int low = 0;
        int high = this->count;
        while (low < high) {
            const int middle = (low + high) / 2;
            if (this->groups[middle] < first_group) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        return low * this->ratio;
    }
};

constexpr int attention_warps = 8;
constexpr int attention_threads = attention_warps * 32;

/*!
 * @brief The largest number of query heads per KV head.
 */
constexpr int max_query_heads_per_kv_head = 16;

/*!
 * @return The 16-row MMA blocks of one query tile. More rows rotate each key tile for more queries, and fewer rows
 * keep the output accumulators of the larger head dims in registers.
 */
constexpr int attention_row_blocks(int head_dim) {
    return head_dim <= 64 ? 4 : head_dim <= 256 ? 2 : 1;
}

constexpr int attention_key_tile(int head_dim) {
    return head_dim <= 256 ? 32 : 16;
}

/*!
 * @return The CTAs of the attention kernel that the registers of one SM hold. The tiles of the head dims up to 128 fit
 * the shared memory of an SM twice.
 */
constexpr int attention_ctas_per_sm(int head_dim) {
    return head_dim <= 128 ? 2 : 1;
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
    static constexpr int key_tile = attention_key_tile(head_dim);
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

__device__ __forceinline__ int load_acquire(const int* address) {
    int value;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

/*!
 * @brief Adds value to the integer at address after the earlier writes of the thread are visible to the device.
 */
__device__ __forceinline__ void add_release(int* address, int value) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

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
        tile[attn::swizzled_offset<row_elems>(row, pair)] = lo;
        tile[attn::swizzled_offset<row_elems>(row, pair + half)] = hi;
    }
}

/*!
 * @brief The source row of the asynchronous copies of 0 bytes, as long as the longest staged row.
 */
__device__ __align__(16) const unsigned char empty_row[1024] = {};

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
    static_assert(sizeof(scalar_type) == 2, "the tile staging moves 8 elements at a time");
    constexpr int half = row_elems / 2;
    constexpr int half_chunks = half / 8;
    static_assert(row_elems * sizeof(scalar_type) <= sizeof(empty_row));
    for (int c = threadIdx.x; c < tile_rows * half_chunks; c += threads) {
        const int row = c / half_chunks;
        const int d = (c % half_chunks) * 8;
        const bool copied = staged(row);
        const scalar_type* row_source = copied ? source(row) : reinterpret_cast<const scalar_type*>(empty_row);
        const int bytes = copied ? 16 : 0;
        attn::cp_async_16(tile + attn::swizzled_offset<row_elems>(row, d), row_source + d, bytes);
        attn::cp_async_16(tile + attn::swizzled_offset<row_elems>(row, d + half), row_source + half + d, bytes);
    }
}

/*!
 * @return The first of the 8 pairs that thread tid rotates in each row in rotate_rows.
 */
template <int row_elems> __device__ __forceinline__ int first_rotated_pair(int tid) {
    return tid % (row_elems / 16) * 8;
}

/*!
 * @brief Rotates in place the rows m below tile_rows of a swizzled tile of row_elems columns for which rotated(m) holds.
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
        const int lo_at = attn::swizzled_offset<row_elems>(row, pair);
        const int hi_at = attn::swizzled_offset<row_elems>(row, pair + half);
        alignas(16) scalar_type lo[8];
        alignas(16) scalar_type hi[8];
        *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(tile + lo_at);
        *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(tile + hi_at);
        rotate(row, lo, hi);
        *reinterpret_cast<uint4*>(tile + lo_at) = *reinterpret_cast<const uint4*>(lo);
        *reinterpret_cast<uint4*>(tile + hi_at) = *reinterpret_cast<const uint4*>(hi);
    }
}

/*!
 * @brief sS[row][key] = the dot product of the rows of sQ in the 16-row blocks below used_blocks with the keys of sK,
 * with the (row block, 8-key subtile) pairs striped across the warps.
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
        const int chunk = subtile >> 1;
        const int within = subtile & 1;
        float acc[4] = {0, 0, 0, 0};
#pragma unroll
        for (int dc = 0; dc < row_elems / 16; ++dc) {
            std::uint32_t ra[4];
            std::uint32_t kf[4];
            mma::ldmatrix_x4(ra, &sQ[attn::swizzled_offset<row_elems>(block * 16 + arow, dc * 16 + acol)]);
            mma::ldmatrix_x4(kf, &sK[attn::swizzled_offset<row_elems>(chunk * 16 + arow, dc * 16 + acol)]);
            std::uint32_t b[2] = {within ? kf[1] : kf[0], within ? kf[3] : kf[2]};
            mma::mma_m16n8k16<bf16>(acc, ra, b, acc);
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
 * tile attends no key of the other blocks. A request with at most draft_slots input tokens takes the mass of each
 * input token in its own column. Column 0 of a longer request takes the contribution of the tile to block b after
 * block_counters[b] reaches the number of earlier tiles that reach block b, and the last tile of the request sets
 * block_counters[b] to 0.
 */
template <int page_size>
__device__ __noinline__ void settle_mass(
    const mass_output& output,
    int group,
    const request_blocks& request,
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
    const bool per_token = request.tokens <= output.draft_slots;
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
    return attn::pv_slabs_per_warp<head_dim, attention_warps>() * attn::pv_slab_accums;
}

/*!
 * @return The index of this CTA in the order in which the CTAs start, taken from counters[0].
 */
__device__ __forceinline__ int claim_cta(std::int32_t* counters) {
    __shared__ int place;
    if (threadIdx.x == 0) {
        place = atomicAdd(counters, 1);
    }
    __syncthreads();
    return place;
}

/*!
 * @brief Counts this CTA as finished in counters[1]. The last CTA to finish sets counters[0] and counters[1] to 0.
 */
__device__ __forceinline__ void release_cta(std::int32_t* counters) {
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counters + 1, 1) == static_cast<int>(gridDim.x) - 1) {
        counters[0] = 0;
        counters[1] = 0;
    }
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
find_query_tile(const request_blocks& request, int tokens_per_tile, int group, int tile_in_request) {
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
    const request_blocks& request,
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
__device__ __forceinline__ bool has_weighted_token(const float* weights, const request_blocks& request) {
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
    const request_blocks& request,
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
 * @return The keys of the key groups that input token token of the request selects for KV head g.
 */
__device__ __forceinline__ selected_keys
find_selected_keys(const key_group_selection& selection, int rows, const request_blocks& request, int token, int g) {
    const std::int64_t list = static_cast<std::int64_t>(request.first_token + token) * rows + g;
    return selected_keys{selection.groups + list * selection.width, selection.counts[list], selection.ratio};
}

/*!
 * @return The number of listed keys up to key last_key, which lies in the last selected key group.
 */
__device__ __forceinline__ int listed_key_count(const selected_keys& keys, int last_key) {
    return (keys.count - 1) * keys.ratio + (last_key - keys.groups[keys.count - 1] * keys.ratio + 1);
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
    const request_blocks& request,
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
    attn::cp_async_commit();
}

/*!
 * @brief Multiplies the staged keys of key tile t in sK by the key norm weights and rotates them to their positions.
 */
template <typename scalar_type, int page_size, int head_dim, int key_tile, typename key_map_type>
__device__ __forceinline__ void rotate_key_tile(
    scalar_type* sK,
    const request_blocks& request,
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
            const int position = key_position<page_size>(request, key_map(t * key_tile + row));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float cos_a;
                float sin_a;
                attn::rope_sincos_turns(position, rotation.turns[j], cos_a, sin_a);
                const auto rotated = attn::rope_rotate<scalar_type>(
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
    float tmax = lane_max;
#pragma unroll
    for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, lanes));
    }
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
#pragma unroll
    for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, lanes);
    }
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
        attn::tile_pv_registers<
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
#pragma unroll
        for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
            segment_max = fmaxf(segment_max, __shfl_xor_sync(0xffffffffu, segment_max, lanes));
        }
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
__device__ __forceinline__ int
block_counter_offset(const block_list& blocks, int requests, const request_blocks& request) {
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
    const request_blocks& request,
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
    const request_blocks& request,
    const query_tile& tile,
    int last_block
) {
    const bool per_token = request.tokens <= output.draft_slots;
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
    const request_blocks& request,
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
        attn::for_each_pv_register<head_dim, attention_warps>(out[block], warp, [&](int m, int col, float value) {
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
        attn::for_each_pv_register<head_dim, attention_warps>(out[block], warp, [&](int m, int col, float value) {
            const int tile_row = block * 16 + m;
            if (tile_row < tile.rows_used) {
                o_partial[(base + tile_row) * head_dim + col] = value;
            }
        });
    }
}

/*!
 * @brief The output of an attention kernel: o with one split, and with more splits the partials of each split, which
 * combine_splits combines into o.
 */
template <typename scalar_type> struct split_output {
    scalar_type* o;  // [input tokens, n_q_heads, head_dim]
    float* o_partial;  // fp32 [rows, head_dim], or nullptr with one split
    float* m_partial;  // fp32 [rows], or nullptr with one split
    float* l_partial;  // fp32 [rows], or nullptr with one split
    int splits;
    int tokens_per_tile;
};

/*!
 * @brief The inputs of one launch of gqa.
 *
 * Row g of tokens and blocks belongs to KV head g, and each block contains one KV head. With one split, gqa writes
 * output.o, and with more splits, gqa writes the partials of output.
 */
template <typename scalar_type> struct gqa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    token_list tokens;
    block_list blocks;
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    const float* k_norm_weight;  // [head_dim] or null
    std::int64_t key_offset;
    std::int64_t value_offset;
    int n_q_heads;
    int n_kv_heads;
    int group;
    float scale;
    mass_output mass;
};

/*!
 * @brief The causal attention of the input tokens of a batch and the mass of each query tile on the blocks of its
 * request, one CTA per (query tile, KV head, split).
 *
 * Query tile t of a request holds its input tokens [t × tokens_per_tile, (t + 1) × tokens_per_tile). Each CTA takes
 * its index i from claim_cta, and handles split i % splits of KV head i / splits % KV heads of query tile
 * i / splits / KV heads. A split owns the blocks between the blocks of its first and its end key, split 0 from block 0.
 * The mass of a column of one input token has one writer. The mass of column 0 of a request with more than draft_slots
 * input tokens takes the contributions of the tiles in tile order, through the counter of each block.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int row_blocks>
__global__ void
__launch_bounds__(attention_threads, attention_ctas_per_sm(head_dim)) gqa(const gqa_params<scalar_type> p) {
    using tiles_type = attention_tiles<scalar_type, head_dim, row_blocks>;
    constexpr int key_tile = tiles_type::key_tile;
    wait_for_prior_kernels();
    allow_next_kernel();
    const int cta = claim_cta(p.mass.counters);
    const int split = cta % p.output.splits;
    const int g = cta / p.output.splits % p.n_kv_heads;
    const int tile_index = cta / p.output.splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            p.output.tokens_per_tile,
            tile_index,
            r,
            tile_in_request
        )) {
        extern __shared__ __align__(16) unsigned char shared_memory[];
        const auto tiles = tiles_type::carve(shared_memory);
        const all_keys key_map;
        const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
        const query_tile tile = find_query_tile(request, p.output.tokens_per_tile, p.group, tile_in_request);
        const int end_key = tile.first_key + tile.first + tile.tokens;
        start_rows(
            tiles,
            tile.rows_used,
            p.group,
            [](int) { return 0; },
            [&](int token) { return tile.first_key + tile.first + token; }
        );
        load_token_weights(tiles, p.mass.weights, request, tile);
        load_queries<scalar_type, head_dim>(tiles.sQ, p.q, p.n_q_heads, p.rope_turns, p.group, request, tile, g);
        const bool weighted = has_weighted_token(p.mass.weights, request);
        const auto [lo, hi] = split_keys<page_size, key_tile>(
            key_map,
            tiles.row_first_key[0],
            end_key,
            p.output.splits,
            split
        );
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
                head_dim,
                0,
                g,
                t,
                end_tile
            );
        };
        const int last_block = key_map(end_key - 1) / page_size;
        int settled_until = split == 0 ? 0 : first_owned_block<page_size>(key_map, lo, end_key, last_block);
        const int owned_end = first_owned_block<page_size>(key_map, hi, end_key, last_block);
        std::int32_t* block_counters = p.mass.counters + 2 + block_counter_offset(p.blocks, p.tokens.requests, request);
        const int maxima_per_tile = maxima_per_key_tile<page_size, key_tile>(key_map);
        assert(!weighted || maxima_per_tile <= tiles_type::slots);
        int emitted = 0;
        int run_block = -1;
        float run_max = -CUDART_INF_F;
        const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, p.k_norm_weight);
        const auto [row_first_key, row_last_key] = row_keys(tiles);
        float out[row_blocks][value_accums<head_dim>()] = {};
        stage(tiles.sK, p.key_offset, first_tile);
        stage(tiles.sV, p.value_offset, first_tile);
        for (int t = first_tile; t < end_tile; ++t) {
            attn::cp_async_wait<1>();
            rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(
                tiles.sK,
                request,
                key_map,
                lo,
                hi,
                rotation,
                t
            );
            __syncthreads();
            tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
                tiles.sQ,
                tiles.sK,
                tiles.sS,
                tile.used_blocks,
                threadIdx.x >> 5
            );
            __syncthreads();
            stage(tiles.sK, p.key_offset, t + 1);
            float scores[tiles_type::row_cols];
            const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, p.scale, scores);
            if (weighted) {
                add_segment_maxima<page_size>(tiles, key_map, t, lo, hi, scores, run_block, run_max, emitted);
            }
            update_softmax(tiles, scores, lane_max);
            attn::cp_async_wait<1>();
            __syncthreads();
            accumulate_values<bf16>(tiles, tile.used_blocks, out);
            __syncthreads();
            stage(tiles.sV, p.value_offset, t + 1);
            if (weighted && emitted + maxima_per_tile > tiles_type::slots) {
                settle_tile_mass<page_size>(
                    p.mass,
                    p.group,
                    tiles,
                    request,
                    tile,
                    p.output.tokens_per_tile,
                    block_counters,
                    emitted,
                    settled_until,
                    tiles.blocks[emitted - 1] + 1
                );
            }
        }
        if (weighted) {
            if (run_block >= 0) {
                emit_block_maximum(tiles, run_block, run_max, emitted);
            }
            settle_tile_mass<page_size>(
                p.mass,
                p.group,
                tiles,
                request,
                tile,
                p.output.tokens_per_tile,
                block_counters,
                emitted,
                settled_until,
                owned_end
            );
            if (split == 0) {
                clear_unread_mass<page_size>(p.mass, p.group, request, tile, last_block);
            }
        }
        if (p.output.splits == 1) {
            store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
        } else {
            store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
        }
    }
    release_cta(p.mass.counters);
}

/*!
 * @brief The inputs of one launch of draft_gqa, laid out as gqa_params without the mass and the key norm.
 */
template <typename scalar_type> struct draft_gqa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    token_list tokens;
    block_list blocks;
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    std::int64_t key_offset;
    std::int64_t value_offset;
    int n_q_heads;
    int n_kv_heads;
    int group;
    float scale;
    float* l_partial;
};

/*!
 * @brief The causal attention of the input tokens of a batch, one CTA per (query tile, KV head, split), where CTA i
 * handles split i % splits of KV head i / splits % KV heads of query tile i / splits / KV heads.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int row_blocks>
__global__ void
__launch_bounds__(attention_threads, attention_ctas_per_sm(head_dim)) draft_gqa(const draft_gqa_params<scalar_type> p) {
    using tiles_type = attention_tiles<scalar_type, head_dim, row_blocks>;
    constexpr int key_tile = tiles_type::key_tile;
    wait_for_prior_kernels();
    allow_next_kernel();
    const int cta = static_cast<int>(blockIdx.x);
    const int split = cta % p.output.splits;
    const int g = cta / p.output.splits % p.n_kv_heads;
    const int tile_index = cta / p.output.splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            p.output.tokens_per_tile,
            tile_index,
            r,
            tile_in_request
        )) {
        return;
    }
    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const all_keys key_map;
    const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
    const query_tile tile = find_query_tile(request, p.output.tokens_per_tile, p.group, tile_in_request);
    const int end_key = tile.first_key + tile.first + tile.tokens;
    start_rows(
        tiles,
        tile.rows_used,
        p.group,
        [](int) { return 0; },
        [&](int token) { return tile.first_key + tile.first + token; }
    );
    load_queries<scalar_type, head_dim>(tiles.sQ, p.q, p.n_q_heads, p.rope_turns, p.group, request, tile, g);
    __syncthreads();
    const auto [lo, hi] = split_keys<page_size, key_tile>(
        key_map,
        tiles.row_first_key[0],
        end_key,
        p.output.splits,
        split
    );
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
            head_dim,
            0,
            g,
            t,
            end_tile
        );
    };
    const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, nullptr);
    const auto [row_first_key, row_last_key] = row_keys(tiles);
    float out[row_blocks][value_accums<head_dim>()] = {};
    stage(tiles.sK, p.key_offset, first_tile);
    stage(tiles.sV, p.value_offset, first_tile);
    for (int t = first_tile; t < end_tile; ++t) {
        attn::cp_async_wait<1>();
        rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(tiles.sK, request, key_map, lo, hi, rotation, t);
        __syncthreads();
        tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
            tiles.sQ,
            tiles.sK,
            tiles.sS,
            tile.used_blocks,
            threadIdx.x >> 5
        );
        __syncthreads();
        stage(tiles.sK, p.key_offset, t + 1);
        float scores[tiles_type::row_cols];
        const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, p.scale, scores);
        update_softmax(tiles, scores, lane_max);
        attn::cp_async_wait<1>();
        __syncthreads();
        accumulate_values<bf16>(tiles, tile.used_blocks, out);
        __syncthreads();
        stage(tiles.sV, p.value_offset, t + 1);
    }
    if (p.output.splits == 1) {
        store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
    } else {
        store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
    }
}

/*!
 * @brief The inputs of one launch of swa, laid out as draft_gqa_params with the window.
 *
 * The single row of tokens and blocks belongs to every KV head. One block contains every KV head: a position of the
 * block spans n_kv_heads × head_dim elements, and KV head g starts at g × head_dim elements in each position.
 */
template <typename scalar_type> struct swa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    token_list tokens;
    block_list blocks;
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    std::int64_t key_offset;
    std::int64_t value_offset;
    int n_q_heads;
    int n_kv_heads;
    int group;
    int window;
    float scale;
    float* l_partial;
};

/*!
 * @brief The attention of the input tokens of a batch on the window keys up to each input token, one CTA per
 * (query tile, KV head, split), where CTA i handles split i % splits of KV head i / splits % KV heads of query tile
 * i / splits / KV heads.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int row_blocks>
__global__ void
__launch_bounds__(attention_threads, attention_ctas_per_sm(head_dim)) swa(const swa_params<scalar_type> p) {
    using tiles_type = attention_tiles<scalar_type, head_dim, row_blocks>;
    constexpr int key_tile = tiles_type::key_tile;
    wait_for_prior_kernels();
    allow_next_kernel();
    const int cta = static_cast<int>(blockIdx.x);
    const int split = cta % p.output.splits;
    const int g = cta / p.output.splits % p.n_kv_heads;
    const int tile_index = cta / p.output.splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            p.output.tokens_per_tile,
            tile_index,
            r,
            tile_in_request
        )) {
        return;
    }
    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const all_keys key_map;
    const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
    const query_tile tile = find_query_tile(request, p.output.tokens_per_tile, p.group, tile_in_request);
    const int end_key = tile.first_key + tile.first + tile.tokens;
    start_rows(
        tiles,
        tile.rows_used,
        p.group,
        [&](int token) { return first_attended_key<page_size>(request, p.window, tile.position + token); },
        [&](int token) { return tile.first_key + tile.first + token; }
    );
    load_queries<scalar_type, head_dim>(tiles.sQ, p.q, p.n_q_heads, p.rope_turns, p.group, request, tile, g);
    __syncthreads();
    const auto [lo, hi] = split_keys<page_size, key_tile>(
        key_map,
        tiles.row_first_key[0],
        end_key,
        p.output.splits,
        split
    );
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
            p.n_kv_heads * head_dim,
            head_dim,
            g,
            t,
            end_tile
        );
    };
    const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, nullptr);
    const auto [row_first_key, row_last_key] = row_keys(tiles);
    float out[row_blocks][value_accums<head_dim>()] = {};
    stage(tiles.sK, p.key_offset, first_tile);
    stage(tiles.sV, p.value_offset, first_tile);
    for (int t = first_tile; t < end_tile; ++t) {
        attn::cp_async_wait<1>();
        rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(tiles.sK, request, key_map, lo, hi, rotation, t);
        __syncthreads();
        tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
            tiles.sQ,
            tiles.sK,
            tiles.sS,
            tile.used_blocks,
            threadIdx.x >> 5
        );
        __syncthreads();
        stage(tiles.sK, p.key_offset, t + 1);
        float scores[tiles_type::row_cols];
        const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, p.scale, scores);
        update_softmax(tiles, scores, lane_max);
        attn::cp_async_wait<1>();
        __syncthreads();
        accumulate_values<bf16>(tiles, tile.used_blocks, out);
        __syncthreads();
        stage(tiles.sV, p.value_offset, t + 1);
    }
    if (p.output.splits == 1) {
        store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
    } else {
        store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
    }
}

/*!
 * @brief The inputs of one launch of qsa, laid out as gqa_params without the key norm and with the key-group
 * selection.
 */
template <typename scalar_type> struct qsa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    token_list tokens;
    block_list blocks;
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    std::int64_t key_offset;
    std::int64_t value_offset;
    int n_q_heads;
    int n_kv_heads;
    int group;
    float scale;
    key_group_selection selection;
    mass_output mass;
};

/*!
 * @brief The attention of each input token of a batch on the keys of its selected key groups and the mass of each
 * input token on the blocks of its request, one CTA per (input token, KV head, split).
 *
 * Each CTA takes its index i from claim_cta, and handles split i % splits of KV head i / splits % KV heads of input
 * token i / splits / KV heads. The mass follows the rules of gqa with query tiles of one input token.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16>
__global__ void
__launch_bounds__(attention_threads, attention_ctas_per_sm(head_dim)) qsa(const qsa_params<scalar_type> p) {
    using tiles_type = attention_tiles<scalar_type, head_dim, 1>;
    constexpr int key_tile = tiles_type::key_tile;
    wait_for_prior_kernels();
    allow_next_kernel();
    const int cta = claim_cta(p.mass.counters);
    const int split = cta % p.output.splits;
    const int g = cta / p.output.splits % p.n_kv_heads;
    const int tile_index = cta / p.output.splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            1,
            tile_index,
            r,
            tile_in_request
        )) {
        extern __shared__ __align__(16) unsigned char shared_memory[];
        const auto tiles = tiles_type::carve(shared_memory);
        const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
        const query_tile tile = find_query_tile(request, 1, p.group, tile_in_request);
        const selected_keys key_map = find_selected_keys(p.selection, p.blocks.rows, request, tile.first, g);
        const int end_key = listed_key_count(key_map, tile.first_key + tile.first);
        start_rows(tiles, tile.rows_used, p.group, [](int) { return 0; }, [&](int) { return end_key - 1; });
        load_token_weights(tiles, p.mass.weights, request, tile);
        load_queries<scalar_type, head_dim>(tiles.sQ, p.q, p.n_q_heads, p.rope_turns, p.group, request, tile, g);
        const bool weighted = has_weighted_token(p.mass.weights, request);
        const auto [lo, hi] = split_keys<page_size, key_tile>(
            key_map,
            tiles.row_first_key[0],
            end_key,
            p.output.splits,
            split
        );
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
                head_dim,
                0,
                g,
                t,
                end_tile
            );
        };
        const int last_block = key_map(end_key - 1) / page_size;
        int settled_until = split == 0 ? 0 : first_owned_block<page_size>(key_map, lo, end_key, last_block);
        const int owned_end = first_owned_block<page_size>(key_map, hi, end_key, last_block);
        std::int32_t* block_counters = p.mass.counters + 2 + block_counter_offset(p.blocks, p.tokens.requests, request);
        const int maxima_per_tile = maxima_per_key_tile<page_size, key_tile>(key_map);
        assert(!weighted || maxima_per_tile <= tiles_type::slots);
        int emitted = 0;
        int run_block = -1;
        float run_max = -CUDART_INF_F;
        const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, nullptr);
        const auto [row_first_key, row_last_key] = row_keys(tiles);
        float out[1][value_accums<head_dim>()] = {};
        stage(tiles.sK, p.key_offset, first_tile);
        stage(tiles.sV, p.value_offset, first_tile);
        for (int t = first_tile; t < end_tile; ++t) {
            attn::cp_async_wait<1>();
            rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(
                tiles.sK,
                request,
                key_map,
                lo,
                hi,
                rotation,
                t
            );
            __syncthreads();
            tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
                tiles.sQ,
                tiles.sK,
                tiles.sS,
                tile.used_blocks,
                threadIdx.x >> 5
            );
            __syncthreads();
            stage(tiles.sK, p.key_offset, t + 1);
            float scores[tiles_type::row_cols];
            const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, p.scale, scores);
            if (weighted) {
                add_segment_maxima<page_size>(tiles, key_map, t, lo, hi, scores, run_block, run_max, emitted);
            }
            update_softmax(tiles, scores, lane_max);
            attn::cp_async_wait<1>();
            __syncthreads();
            accumulate_values<bf16>(tiles, tile.used_blocks, out);
            __syncthreads();
            stage(tiles.sV, p.value_offset, t + 1);
            if (weighted && emitted + maxima_per_tile > tiles_type::slots) {
                settle_tile_mass<page_size>(
                    p.mass,
                    p.group,
                    tiles,
                    request,
                    tile,
                    1,
                    block_counters,
                    emitted,
                    settled_until,
                    tiles.blocks[emitted - 1] + 1
                );
            }
        }
        if (weighted) {
            if (run_block >= 0) {
                emit_block_maximum(tiles, run_block, run_max, emitted);
            }
            settle_tile_mass<
                page_size>(p.mass, p.group, tiles, request, tile, 1, block_counters, emitted, settled_until, owned_end);
            if (split == 0) {
                clear_unread_mass<page_size>(p.mass, p.group, request, tile, last_block);
            }
        }
        if (p.output.splits == 1) {
            store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
        } else {
            store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
        }
    }
    release_cta(p.mass.counters);
}

/*!
 * @brief The inputs of one launch of draft_qsa, laid out as qsa_params without the mass.
 */
template <typename scalar_type> struct draft_qsa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    token_list tokens;
    block_list blocks;
    const std::uint64_t* rope_turns;  // [head_dim / 2]
    std::int64_t key_offset;
    std::int64_t value_offset;
    int n_q_heads;
    int n_kv_heads;
    int group;
    float scale;
    key_group_selection selection;
};

/*!
 * @brief The attention of each input token of a batch on the keys of its selected key groups, one CTA per
 * (input token, KV head, split), where CTA i handles split i % splits of KV head i / splits % KV heads of input token
 * i / splits / KV heads.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16>
__global__ void
__launch_bounds__(attention_threads, attention_ctas_per_sm(head_dim)) draft_qsa(const draft_qsa_params<scalar_type> p) {
    using tiles_type = attention_tiles<scalar_type, head_dim, 1>;
    constexpr int key_tile = tiles_type::key_tile;
    wait_for_prior_kernels();
    allow_next_kernel();
    const int cta = static_cast<int>(blockIdx.x);
    const int split = cta % p.output.splits;
    const int g = cta / p.output.splits % p.n_kv_heads;
    const int tile_index = cta / p.output.splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            1,
            tile_index,
            r,
            tile_in_request
        )) {
        return;
    }
    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
    const query_tile tile = find_query_tile(request, 1, p.group, tile_in_request);
    const selected_keys key_map = find_selected_keys(p.selection, p.blocks.rows, request, tile.first, g);
    const int end_key = listed_key_count(key_map, tile.first_key + tile.first);
    start_rows(tiles, tile.rows_used, p.group, [](int) { return 0; }, [&](int) { return end_key - 1; });
    load_queries<scalar_type, head_dim>(tiles.sQ, p.q, p.n_q_heads, p.rope_turns, p.group, request, tile, g);
    __syncthreads();
    const auto [lo, hi] = split_keys<page_size, key_tile>(
        key_map,
        tiles.row_first_key[0],
        end_key,
        p.output.splits,
        split
    );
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
            head_dim,
            0,
            g,
            t,
            end_tile
        );
    };
    const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, nullptr);
    const auto [row_first_key, row_last_key] = row_keys(tiles);
    float out[1][value_accums<head_dim>()] = {};
    stage(tiles.sK, p.key_offset, first_tile);
    stage(tiles.sV, p.value_offset, first_tile);
    for (int t = first_tile; t < end_tile; ++t) {
        attn::cp_async_wait<1>();
        rotate_key_tile<scalar_type, page_size, head_dim, key_tile>(tiles.sK, request, key_map, lo, hi, rotation, t);
        __syncthreads();
        tile_scores<scalar_type, key_tile, head_dim, bf16, attention_warps>(
            tiles.sQ,
            tiles.sK,
            tiles.sS,
            tile.used_blocks,
            threadIdx.x >> 5
        );
        __syncthreads();
        stage(tiles.sK, p.key_offset, t + 1);
        float scores[tiles_type::row_cols];
        const float lane_max = read_scores(tiles, t, lo, hi, row_first_key, row_last_key, p.scale, scores);
        update_softmax(tiles, scores, lane_max);
        attn::cp_async_wait<1>();
        __syncthreads();
        accumulate_values<bf16>(tiles, tile.used_blocks, out);
        __syncthreads();
        stage(tiles.sV, p.value_offset, t + 1);
    }
    if (p.output.splits == 1) {
        store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
    } else {
        store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
    }
}

/*!
 * @brief The inputs of one launch of combine_splits, where rows is the number of rows of a query tile of the attention
 * kernel.
 */
template <typename scalar_type> struct combine_splits_params {
    token_list tokens;
    split_output<scalar_type> output;
    int n_q_heads;
    int n_kv_heads;
    int group;
    int head_dim;
    int rows;
};

/*!
 * @brief The splits whose partials one thread of combine_splits loads together before it combines them. The splits
 * past the last full group of combined_splits splits load one at a time.
 */
constexpr int combined_splits = 16;

/*!
 * @brief One CTA per (query tile, KV head) of an attention kernel with several splits: the output of each row of the
 * tile from the partial outputs of the splits, combined in split order.
 */
template <typename scalar_type>
__global__ void __launch_bounds__(attn::cta_threads) combine_splits(const combine_splits_params<scalar_type> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int tid = threadIdx.x;
    const int g = blockIdx.x % p.n_kv_heads;
    const int tile = blockIdx.x / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            0,
            std::numeric_limits<int>::max(),
            p.output.tokens_per_tile,
            tile,
            r,
            tile_in_request
        )) {
        return;
    }
    const int tile_first = tile_in_request * p.output.tokens_per_tile;
    const int tokens = p.tokens.offsets[r + 1] - p.tokens.offsets[r];
    const int rows_used = min(p.output.tokens_per_tile, tokens - tile_first) * p.group;
    const std::int64_t first_row = static_cast<std::int64_t>(blockIdx.x) * p.output.splits * p.rows;
    for (int i = tid; i < rows_used * p.head_dim; i += attn::cta_threads) {
        const int m = i / p.head_dim;
        const int d = i % p.head_dim;
        const int batched = p.output.splits - p.output.splits % combined_splits;
        float largest = -CUDART_INF_F;
        for (int first = 0; first < batched; first += combined_splits) {
            float maxima[combined_splits];
#pragma unroll
            for (int j = 0; j < combined_splits; ++j) {
                maxima[j] = p.output.m_partial[first_row + (first + j) * p.rows + m];
            }
#pragma unroll
            for (int j = 0; j < combined_splits; ++j) {
                largest = fmaxf(largest, maxima[j]);
            }
        }
        for (int s = batched; s < p.output.splits; ++s) {
            largest = fmaxf(largest, p.output.m_partial[first_row + s * p.rows + m]);
        }
        float sum = 0.0f;
        float acc = 0.0f;
        for (int first = 0; first < batched; first += combined_splits) {
            float maxima[combined_splits];
            float sums[combined_splits];
            float outputs[combined_splits];
#pragma unroll
            for (int j = 0; j < combined_splits; ++j) {
                const std::int64_t at = first_row + (first + j) * p.rows + m;
                maxima[j] = p.output.m_partial[at];
                sums[j] = p.output.l_partial[at];
                outputs[j] = p.output.o_partial[at * p.head_dim + d];
            }
#pragma unroll
            for (int j = 0; j < combined_splits; ++j) {
                const float weight = maxima[j] > -CUDART_INF_F ? __expf(maxima[j] - largest) : 0.0f;
                sum += sums[j] * weight;
                acc += outputs[j] * weight;
            }
        }
        for (int s = batched; s < p.output.splits; ++s) {
            const std::int64_t at = first_row + s * p.rows + m;
            const float m_split = p.output.m_partial[at];
            const float weight = m_split > -CUDART_INF_F ? __expf(m_split - largest) : 0.0f;
            sum += p.output.l_partial[at] * weight;
            acc += p.output.o_partial[at * p.head_dim + d] * weight;
        }
        const std::int64_t token = p.tokens.offsets[r] + tile_first + m / p.group;
        const int h = g * p.group + m % p.group;
        p.output.o[(token * p.n_q_heads + h) * p.head_dim + d] = static_cast<scalar_type>(acc / sum);
    }
}

/*!
 * @brief The inputs of one launch of write_key_groups, where block_offsets are the request_block_offsets of the index
 * key layout.
 */
struct write_key_groups_params {
    token_list tokens;
    const std::int32_t* block_offsets;  // [requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    int page_size;
    int ratio;
    std::int64_t index_key_offset;
    std::int64_t key_group_offset;
    const float* norm_weight;  // [index_head_dim]
    float eps;
};

/*!
 * @brief Each CTA takes the input tokens blockIdx.x, blockIdx.x + gridDim.x, and so on, with one thread per index dim,
 * and writes the key group that the input token completes, when the input token is at the last position of a key
 * group.
 */
template <typename scalar_type> __global__ void write_key_groups(const write_key_groups_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float squares[];
    __shared__ float total;
    const int dim = blockDim.x;
    const int d = threadIdx.x;
    const int tokens = p.tokens.offsets[p.tokens.requests];
    for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
        std::int64_t block;
        int index;
        find_token_block(p.tokens, p.block_offsets, p.block_ptrs, p.page_size, token, block, index);
        if ((index + 1) % p.ratio != 0) {
            continue;
        }
        const int group = index / p.ratio;
        const auto keys = reinterpret_cast<const scalar_type*>(block + p.index_key_offset) +
            static_cast<std::int64_t>(group) * p.ratio * dim;
        float sum = 0.0f;
        for (int k = 0; k < p.ratio; ++k) {
            sum += static_cast<float>(keys[static_cast<std::int64_t>(k) * dim + d]);
        }
        const float mean = static_cast<float>(static_cast<scalar_type>(sum / static_cast<float>(p.ratio)));
        squares[d] = mean * mean;
        __syncthreads();
        if (d == 0) {
            float accumulated = 0.0f;
            for (int i = 0; i < dim; ++i) {
                accumulated += squares[i];
            }
            total = accumulated;
        }
        __syncthreads();
        const float inv_rms = rsqrtf(total / static_cast<float>(dim) + p.eps);
        reinterpret_cast<scalar_type*>(
            block + p.key_group_offset
        )[static_cast<std::int64_t>(group) * dim + d] = static_cast<scalar_type>(mean * inv_rms * p.norm_weight[d]);
        __syncthreads();
    }
}

constexpr int max_index_heads = 64;
constexpr int select_threads = 1024;

/*!
 * @brief Sets out_lo and out_hi to the pair (lo, hi) rotated to position as the indexer of Hugging Face rotates it,
 * with cos, sin, each product and the sum rounded to scalar_type.
 */
template <typename scalar_type>
__device__ __forceinline__ void
index_rotate(float lo, float hi, std::int64_t position, std::uint64_t turns, float& out_lo, float& out_hi) {
    float cos_a, sin_a;
    attn::rope_sincos_turns(static_cast<int>(position), turns, cos_a, sin_a);
    const float c = static_cast<float>(static_cast<scalar_type>(cos_a));
    const float s = static_cast<float>(static_cast<scalar_type>(sin_a));
    auto rounded = [](float x) { return static_cast<float>(static_cast<scalar_type>(x)); };
    out_lo = rounded(rounded(lo * c) + rounded(-hi * s));
    out_hi = rounded(rounded(hi * c) + rounded(lo * s));
}

constexpr int score_warps = 8;

/*!
 * @brief The rows of one tile of score_key_groups, which hold the index heads of at least one input token.
 */
constexpr int score_rows = 64;
static_assert(score_rows >= max_index_heads);

/*!
 * @brief The key groups that one CTA of score_key_groups scores.
 */
constexpr int score_groups_per_slice = 512;

/*!
 * @brief The shared memory of one CTA of score_key_groups. Each row of sQ and sK spans row_elems columns, which contain
 * the index dims and zeros.
 */
template <typename scalar_type, int row_elems> struct score_tiles {
    // The tiles of more than 16 key groups of 512 columns exceed the 99 KiB of shared memory of a CTA on sm_120.
    static constexpr int key_tile = row_elems <= 256 ? 64 : 16;
    static_assert(score_groups_per_slice % key_tile == 0);

    scalar_type* sQ;  // [score_rows, row_elems], swizzled
    scalar_type* sK;  // [key_tile, row_elems], swizzled
    float* sS;  // [score_rows, key_tile]
    int* complete_groups;  // [score_rows]

    static constexpr std::size_t bytes() {
        return sizeof(scalar_type) * (score_rows + key_tile) * row_elems + sizeof(float) * score_rows * key_tile +
            sizeof(int) * score_rows;
    }

    __device__ static score_tiles carve(unsigned char* base) {
        score_tiles tiles;
        tiles.sQ = reinterpret_cast<scalar_type*>(base);
        tiles.sK = tiles.sQ + score_rows * row_elems;
        tiles.sS = reinterpret_cast<float*>(tiles.sK + key_tile * row_elems);
        tiles.complete_groups = reinterpret_cast<int*>(tiles.sS + score_rows * key_tile);
        return tiles;
    }
};

/*!
 * @brief The inputs of one launch of score_key_groups, where the single row of blocks is the index key row.
 */
template <typename scalar_type> struct score_key_groups_params {
    token_list tokens;
    block_list blocks;
    const scalar_type* index_queries;  // [input tokens, index_heads, index_head_dim], unrotated
    int index_heads;
    const std::uint64_t* index_turns;  // [index_head_dim / 2]
    float index_scale;
    std::int64_t key_group_offset;
    int ratio;
    int first_token;
    int end_token;
    int max_groups;
    int slices;
    float* scores;  // [end_token - first_token, max_groups]
};

/*!
 * @brief One CTA per (query tile of the input tokens [first_token, end_token), slice of score_groups_per_slice key
 * groups): the scores of the complete key groups of the index key row in the slice for each input token of the tile,
 * into scores[(input token - first_token) × max_groups + key group].
 *
 * A query tile holds score_rows / index_heads input tokens of one request, and row m of the tile is index head
 * m % index_heads of input token m / index_heads of the tile.
 */
template <typename scalar_type, int page_size, int index_head_dim, bool bf16>
__global__ void __launch_bounds__(score_warps * 32) score_key_groups(const score_key_groups_params<scalar_type> p) {
    constexpr int row_elems = index_head_dim;
    using tiles_type = score_tiles<scalar_type, row_elems>;
    constexpr int key_tile = tiles_type::key_tile;
    constexpr int threads = score_warps * 32;
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const int tid = threadIdx.x;
    const int slice = blockIdx.x % p.slices;
    const int tile = blockIdx.x / p.slices;
    const int tokens_per_tile = score_rows / p.index_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.tokens.offsets,
            p.tokens.requests,
            p.first_token,
            p.end_token,
            tokens_per_tile,
            tile,
            r,
            tile_in_request
        )) {
        return;
    }
    const request_blocks request = find_request_blocks<page_size>(p.tokens, p.blocks, r, 0);
    const int tile_first = max(request.first_token, p.first_token) + tile_in_request * tokens_per_tile;
    const int tile_tokens = min(tokens_per_tile, min(request.first_token + request.tokens, p.end_token) - tile_first);
    const std::int64_t tile_position = request.first_position + (tile_first - request.first_token);
    const int last_complete = (key_at<page_size>(request, tile_position + tile_tokens - 1) + 1) / p.ratio;
    const int first_group = slice * score_groups_per_slice;
    const int end_group = min(first_group + score_groups_per_slice, last_complete);
    if (first_group >= end_group) {
        return;
    }
    for (int token = tid; token < tile_tokens; token += threads) {
        tiles.complete_groups[token] = (key_at<page_size>(request, tile_position + token) + 1) / p.ratio;
    }
    constexpr int pairs = index_head_dim / 2;
    const int rows_used = tile_tokens * p.index_heads;
    const int used_blocks = (rows_used + 15) / 16;
    fill_rotated_rows<scalar_type, row_elems, threads>(
        tiles.sQ,
        used_blocks * 16,
        rows_used,
        [&](int row, int pair, scalar_type& lo, scalar_type& hi) {
            const int token = row / p.index_heads;
            const scalar_type* query = p.index_queries +
                (static_cast<std::int64_t>(tile_first + token) * p.index_heads + row % p.index_heads) * index_head_dim;
            float rotated_lo;
            float rotated_hi;
            index_rotate<scalar_type>(
                static_cast<float>(query[pair]),
                static_cast<float>(query[pair + pairs]),
                tile_position + token,
                p.index_turns[pair],
                rotated_lo,
                rotated_hi
            );
            lo = static_cast<scalar_type>(rotated_lo);
            hi = static_cast<scalar_type>(rotated_hi);
        }
    );

    const int groups_per_block = page_size / p.ratio;
    const int first_pair = first_rotated_pair<row_elems>(tid);
    std::uint64_t turns[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        turns[j] = p.index_turns[first_pair + j];
    }
    auto stage = [&](int tile_group) {
        stage_rows<scalar_type, row_elems, key_tile, threads>(
            tiles.sK,
            [&](int row) { return tile_group + row < end_group; },
            [&](int row) {
                const int group = tile_group + row;
                return reinterpret_cast<const scalar_type*>(
                           request.ptrs[group / groups_per_block] + p.key_group_offset
                       ) +
                    static_cast<std::int64_t>(group % groups_per_block) * index_head_dim;
            }
        );
        attn::cp_async_commit();
    };
    float* tile_scores_out = p.scores + static_cast<std::int64_t>(tile_first - p.first_token) * p.max_groups;
    stage(first_group);
    for (int tile_group = first_group; tile_group < end_group; tile_group += key_tile) {
        attn::cp_async_wait<0>();
        __syncthreads();
        rotate_rows<scalar_type, row_elems, key_tile, threads>(
            tiles.sK,
            [&](int row) { return tile_group + row < end_group; },
            [&](int row, scalar_type(&lo)[8], scalar_type(&hi)[8]) {
                const int group = tile_group + row;
                const std::int64_t position = request.positions[group / groups_per_block] +
                    group % groups_per_block * p.ratio;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float rotated_lo;
                    float rotated_hi;
                    index_rotate<scalar_type>(
                        static_cast<float>(lo[j]),
                        static_cast<float>(hi[j]),
                        position,
                        turns[j],
                        rotated_lo,
                        rotated_hi
                    );
                    lo[j] = static_cast<scalar_type>(rotated_lo);
                    hi[j] = static_cast<scalar_type>(rotated_hi);
                }
            }
        );
        __syncthreads();
        tile_scores<scalar_type, key_tile, row_elems, bf16, score_warps>(
            tiles.sQ,
            tiles.sK,
            tiles.sS,
            used_blocks,
            tid / 32
        );
        __syncthreads();
        if (tile_group + key_tile < end_group) {
            stage(tile_group + key_tile);
        }
        for (int i = tid; i < tile_tokens * key_tile; i += threads) {
            const int token = i / key_tile;
            const int column = i % key_tile;
            const int group = tile_group + column;
            if (group >= tiles.complete_groups[token]) {
                continue;
            }
            const float* head_scores = tiles.sS + token * p.index_heads * key_tile + column;
            float score = 0.0f;
            for (int h = 0; h < p.index_heads; ++h) {
                score += fmaxf(head_scores[h * key_tile], 0.0f);
            }
            tile_scores_out[static_cast<std::int64_t>(token) * p.max_groups + group] = p.index_scale * score;
        }
    }
}

/*!
 * @brief A score as an unsigned key that orders as the score: the scores are not negative, and the bits of a float
 * that is not negative order as its value.
 */
__device__ __forceinline__ std::uint32_t score_key(float score) {
    return __float_as_uint(score) + 1u;
}

/*!
 * @return The sum of value over the threads [0, threadIdx.x) of the CTA, where sums holds select_threads / 32 entries.
 */
__device__ int block_exclusive_sum(int value, int* sums) {
    static_assert(select_threads % 32 == 0 && select_threads / 32 <= 32, "one warp scans the warp sums");
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    int inclusive = value;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) {
            inclusive += other;
        }
    }
    if (lane == 31) {
        sums[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0) {
        int warp_sum = lane < select_threads / 32 ? sums[lane] : 0;
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xffffffffu, warp_sum, offset);
            if (lane >= offset) {
                warp_sum += other;
            }
        }
        if (lane < select_threads / 32) {
            sums[lane] = warp_sum;
        }
    }
    __syncthreads();
    const int result = inclusive - value + (warp > 0 ? sums[warp - 1] : 0);
    __syncthreads();
    return result;
}

/*!
 * @brief The inputs of one launch of select_key_groups, where the single row of index_blocks is the index key row and
 * row k of kv_blocks belongs to KV head k.
 */
struct select_key_groups_params {
    token_list tokens;
    block_list index_blocks;
    block_list kv_blocks;
    const float* scores;  // [chunk tokens, max_groups]
    int first_token;
    int max_groups;
    int ratio;
    int top;
    int words;
    int block_words;
    std::int32_t* groups;  // [input tokens, kv_blocks.rows, top + 1]
    std::int32_t* counts;  // [input tokens, kv_blocks.rows]
};

/*!
 * @brief Sets bit b of kept for each block b below blocks of index_request whose first RoPE position is the first RoPE
 * position of a block of kv_request, and sets kept_before[w] to the number of set bits in the words of kept before word
 * w. Every thread of the CTA calls it.
 * @pre kv_request has at least one block, and kept and kept_before hold (blocks + 31) / 32 words.
 */
__device__ void mark_kept_blocks(
    const request_blocks& index_request,
    const request_blocks& kv_request,
    int blocks,
    std::uint32_t* kept,
    int* kept_before,
    int* warp_sums
) {
    const int used_words = (blocks + 31) / 32;
    for (int w = threadIdx.x; w < used_words; w += select_threads) {
        kept[w] = 0;
    }
    __syncthreads();
    for (int b = threadIdx.x; b < blocks; b += select_threads) {
        const std::int32_t position = index_request.positions[b];
        const int kv_block = find_block(kv_request.positions, kv_request.blocks, position);
        if (kv_request.positions[kv_block] == position) {
            atomicOr(&kept[b / 32], 1u << (b % 32));
        }
    }
    __syncthreads();
    const int chunk = (used_words + select_threads - 1) / select_threads;
    const int first = threadIdx.x * chunk;
    const int end = min(first + chunk, used_words);
    int count = 0;
    for (int w = first; w < end; ++w) {
        count += __popc(kept[w]);
    }
    int before = block_exclusive_sum(count, warp_sums);
    for (int w = first; w < end; ++w) {
        kept_before[w] = before;
        before += __popc(kept[w]);
    }
    __syncthreads();
}

/*!
 * @return Whether the block of key group group of the index key row has its bit set in kept.
 */
__device__ __forceinline__ bool in_kept_block(const std::uint32_t* kept, int group, int groups_per_block) {
    const int block = group / groups_per_block;
    return (kept[block / 32] >> (block % 32)) & 1u;
}

/*!
 * @return The index among the key groups of the kv row of key group group of the index key row, whose block is kept,
 * where the kv row lists the kept blocks in their order.
 */
__device__ __forceinline__ int
kv_group(const std::uint32_t* kept, const int* kept_before, int group, int groups_per_block) {
    const int block = group / groups_per_block;
    const int word = block / 32;
    const int kv_block = kept_before[word] + __popc(kept[word] & ((1u << (block % 32)) - 1u));
    return kv_block * groups_per_block + group % groups_per_block;
}

/*!
 * @brief One CTA per (input token of the chunk, KV head): selects the top key groups by score among the complete key
 * groups of the blocks of the index key row whose pages the row of the KV head also lists, the lower key group first
 * among equal scores, and the key group that contains the position of the input token, and writes them in ascending
 * order into the selection of the input token, as indices among the key groups of the row of the KV head.
 *
 * The top-th largest score comes from four radix passes of 8 bits over the scores. Shared memory: the selection as a
 * bitmask over the key groups of the index key row of words words, and the kept blocks of the index key row as a
 * bitmask of block_words words with the set bits before each word.
 */
template <int page_size>
__global__ void __launch_bounds__(select_threads) select_key_groups(const select_key_groups_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ std::uint32_t shared_words[];
    std::uint32_t* bits = shared_words;
    std::uint32_t* kept = bits + p.words;
    int* kept_before = reinterpret_cast<int*>(kept + p.block_words);
    __shared__ std::uint32_t histogram[256];
    __shared__ std::uint32_t prefix;
    __shared__ int remaining;
    __shared__ int warp_sums[select_threads / 32];
    const int tid = threadIdx.x;
    const int local = blockIdx.x / p.kv_blocks.rows;
    const int k = blockIdx.x % p.kv_blocks.rows;
    const int token = p.first_token + local;
    if (token >= p.tokens.offsets[p.tokens.requests]) {
        return;
    }
    const int r = find_request(p.tokens.offsets, p.tokens.requests, token);
    const request_blocks request = find_request_blocks<page_size>(p.tokens, p.index_blocks, r, 0);
    const request_blocks kv_request = find_request_blocks<page_size>(p.tokens, p.kv_blocks, r, k);
    const std::int64_t position = request.first_position + (token - request.first_token);
    const int last_key = key_at<page_size>(request, position);
    const int complete = (last_key + 1) / p.ratio;
    const int groups_per_block = page_size / p.ratio;
    mark_kept_blocks(request, kv_request, last_key / page_size + 1, kept, kept_before, warp_sums);
    auto candidate = [&](int group) { return in_kept_block(kept, group, groups_per_block); };
    const float* row_scores = p.scores + static_cast<std::int64_t>(local) * p.max_groups;
    for (int w = tid; w < p.words; w += select_threads) {
        bits[w] = 0;
    }
    if (tid == 0) {
        prefix = 0;
        remaining = p.top;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += select_threads) {
            histogram[i] = 0;
        }
        __syncthreads();
        const std::uint32_t high_mask = shift == 24 ? 0u : ~0u << (shift + 8);
        for (int group = tid; group < complete; group += select_threads) {
            const std::uint32_t key = score_key(row_scores[group]);
            if (candidate(group) && (key & high_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        const int digit = 255 - tid;
        const int count = tid < 256 ? static_cast<int>(histogram[digit]) : 0;
        const int wanted = remaining;
        const int above = block_exclusive_sum(count, warp_sums);
        if (tid < 256 && (above + count >= wanted || digit == 0) && above < wanted) {
            remaining = wanted - above;
            prefix |= static_cast<std::uint32_t>(digit) << shift;
        }
        __syncthreads();
    }
    const std::uint32_t threshold = prefix;
    const int chunk = (complete + select_threads - 1) / select_threads;
    const int first = tid * chunk;
    const int end = min(first + chunk, complete);
    int ties = 0;
    for (int group = first; group < end; ++group) {
        ties += candidate(group) && score_key(row_scores[group]) == threshold;
    }
    int tie_rank = block_exclusive_sum(ties, warp_sums);
    for (int group = first; group < end; ++group) {
        if (!candidate(group)) {
            continue;
        }
        const std::uint32_t key = score_key(row_scores[group]);
        bool chosen = key > threshold;
        if (key == threshold) {
            chosen = tie_rank < remaining;
            ++tie_rank;
        }
        if (chosen && p.top > 0) {
            atomicOr(&bits[group / 32], 1u << (group % 32));
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int containing = last_key / p.ratio;
        assert(candidate(containing));
        bits[containing / 32] |= 1u << (containing % 32);
    }
    __syncthreads();
    const int word_chunk = (p.words + select_threads - 1) / select_threads;
    const int first_word = tid * word_chunk;
    const int end_word = min(first_word + word_chunk, p.words);
    int selected = 0;
    for (int w = first_word; w < end_word; ++w) {
        selected += __popc(bits[w]);
    }
    int at = block_exclusive_sum(selected, warp_sums);
    const std::int64_t list = static_cast<std::int64_t>(token) * p.kv_blocks.rows + k;
    std::int32_t* list_groups = p.groups + list * (p.top + 1);
    for (int w = first_word; w < end_word; ++w) {
        std::uint32_t word = bits[w];
        while (word != 0) {
            const int bit = __ffs(word) - 1;
            list_groups[at++] = kv_group(kept, kept_before, w * 32 + bit, groups_per_block);
            word &= word - 1;
        }
    }
    if (tid == select_threads - 1) {
        p.counts[list] = at;
    }
}

}  // namespace kernel

namespace {

bool on_cuda(const at::Tensor& t) {
    return t.is_cuda();
}

bool contiguous_of(const at::Tensor& t, at::ScalarType dtype, std::int64_t dims) {
    return t.scalar_type() == dtype && t.dim() == dims && t.is_contiguous();
}

/*!
 * @brief Checks the request and block tensors of op, with the rows of sequence_offsets given as a 2-D tensor.
 */
void check_request_blocks(
    const char* op,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets
) {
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
void check_queries(const char* op, const at::Tensor& q, std::int64_t n_kv_heads) {
    TORCH_CHECK(on_cuda(q), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {q});
    TORCH_CHECK(
        (q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16) && q.dim() == 3 && q.is_contiguous(),
        op,
        ": q must be contiguous float16 or bfloat16 [input tokens, local query heads, head_dim]"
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
 * @brief Checks the inputs that every attention op shares, with the rows of sequence_offsets given as a 2-D tensor.
 */
void check_attention_inputs(
    const char* op,
    const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t n_kv_heads,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window
) {
    check_request_blocks(
        op,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets
    );
    check_queries(op, q, n_kv_heads);
    TORCH_CHECK(page_size == 16 || page_size == 32, op, ": page_size must be 16 or 32");
    TORCH_CHECK(key_offset >= 0 && value_offset >= 0, op, ": the offsets in a block must not be negative");
    TORCH_CHECK(
        q.size(0) <= int32_max && sequence_block_ptrs.size(0) <= int32_max && request_offsets.size(0) - 1 <= int32_max,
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
 * @brief Checks the mass inputs of op, whose queries q have n_kv_heads local KV heads and whose sequence_offsets has
 * one row per KV head.
 */
void check_mass(
    const char* op,
    const at::Tensor& q,
    std::int64_t n_kv_heads,
    const at::Tensor& request_mass_weights,
    const at::Tensor& sequence_mass_offsets,
    std::int64_t draft_slots,
    std::int64_t mass_head_offset,
    std::int64_t mass_column_stride,
    const at::Tensor& counters,
    const at::Tensor& sequence_mass,
    const at::Tensor& sequence_mass_norm
) {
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
    TORCH_CHECK(draft_slots >= 1, op, ": draft_slots must be at least 1");
    TORCH_CHECK(
        mass_head_offset >= 0 && mass_head_offset + group <= mass_column_stride,
        op,
        ": the query heads of a KV head must lie in a mass column"
    );
}

/*!
 * @brief Checks the inputs of op that select key groups, for the queries q and the sequence_offsets of the attention.
 */
void check_index_inputs(
    const char* op,
    const at::Tensor& q,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_queries,
    const at::Tensor& index_sequence_offsets,
    std::int64_t page_size,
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
        contiguous_of(index_sequence_offsets, at::kInt, 1) &&
            index_sequence_offsets.size(0) == sequence_offsets.size(1),
        op,
        ": index_sequence_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    TORCH_CHECK(ratio >= 1 && page_size % ratio == 0, op, ": ratio must divide page_size");
    TORCH_CHECK(top_key_groups >= 0 && top_key_groups < int32_max, op, ": top_key_groups must not be negative");
    TORCH_CHECK(key_group_offset >= 0, op, ": key_group_offset must not be negative");
    TORCH_CHECK(index_scale >= 0.0, op, ": index_scale must not be negative");
    TORCH_CHECK(max_context_window >= 1, op, ": max_context_window must be positive");
}

constexpr int max_splits = 64;

/*!
 * @return The number of key splits, between 1 and max_splits, such that base_ctas × splits CTAs of function with shape
 * fill the CTAs that the current device holds at once.
 */
template <auto function> std::int64_t split_count(const cta_shape& shape, std::int64_t base_ctas) {
    return std::clamp<std::int64_t>(
        resident_ctas<function>(shape) / std::max<std::int64_t>(base_ctas, 1),
        1,
        max_splits
    );
}

/*!
 * @brief Throws c10::Error unless the attention tiles of page size page_size and head dim head_dim, which span smem
 * bytes of shared memory per CTA, fit the shared memory of the current device.
 */
void check_attention_tiles(const char* op, std::size_t smem, std::int64_t page_size, std::int64_t head_dim) {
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

/*!
 * @return The partial outputs fp32 [rows, head_dim], row maxima fp32 [rows] and row sums fp32 [rows] of the splits,
 * or undefined tensors with one split.
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor>
split_partials(const at::Tensor& q, std::int64_t splits, std::int64_t rows, std::int64_t head_dim) {
    if (splits == 1) {
        return {};
    }
    const auto options = q.options().dtype(at::kFloat);
    return {at::empty({rows, head_dim}, options), at::empty({rows}, options), at::empty({rows}, options)};
}

float* float_data(const at::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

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
) {
    const std::int64_t tokens = index_queries.size(0);
    const std::int64_t index_heads = index_queries.size(1);
    const std::int64_t dim = index_queries.size(2);
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t rows = sequence_offsets.size(0);
    const std::int64_t max_groups = max_context_window / ratio + 1;
    const std::int64_t words = max_groups / 32 + 1;
    const std::int64_t block_words = (max_context_window / page_size + 1) / 32 + 1;
    const std::size_t select_smem = static_cast<std::size_t>(words + 2 * block_words) * sizeof(std::uint32_t);
    TORCH_CHECK(
        fits_shared_memory(select_smem),
        op,
        ": the selection bitmask of max_context_window / ratio key groups must fit in shared memory"
    );
    const auto int_options = index_queries.options().dtype(at::kInt);
    at::Tensor groups = at::empty({tokens, rows, top_key_groups + 1}, int_options);
    at::Tensor counts = at::empty({tokens, rows}, int_options);
    constexpr std::int64_t score_budget = std::int64_t{1} << 26;
    const std::int64_t chunk_tokens = std::clamp<std::int64_t>(score_budget / max_groups, 1, tokens);
    at::Tensor scores = at::empty({chunk_tokens, max_groups}, index_queries.options().dtype(at::kFloat));
    const at::Tensor index_turns = rope_turns_per_position(
        rope_parameters{index_theta, index_partial_rotary_factor, std::nullopt},
        dim,
        index_queries.device()
    );
    const std::int64_t tokens_per_tile = kernel::score_rows / index_heads;
    const std::int64_t slices = (max_groups + kernel::score_groups_per_slice - 1) / kernel::score_groups_per_slice;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_index_head_dims>(
        op,
        {index_queries.scalar_type(), page_size, dim},
        [&](auto dtype, auto page_size, auto index_head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr bool bf16 = std::is_same_v<scalar_type, at::BFloat16>;
            constexpr std::size_t score_smem = kernel::score_tiles<scalar_type, index_head_dim>::bytes();
            TORCH_CHECK(fits_shared_memory(score_smem), op, ": the score tiles exceed the shared memory of the device");
            constexpr auto score_kernel = &kernel::score_key_groups<scalar_type, page_size, index_head_dim, bf16>;
            const cta_shape score_shape{.threads = kernel::score_warps * 32, .smem = score_smem};
            constexpr auto select_kernel = &kernel::select_key_groups<page_size>;
            const cta_shape select_shape{.threads = kernel::select_threads, .smem = select_smem};
            for (std::int64_t first = 0; first < tokens; first += chunk_tokens) {
                const std::int64_t chunk = std::min(chunk_tokens, tokens - first);
                const std::int64_t score_tiles = chunk / tokens_per_tile + requests;
                TORCH_CHECK(chunk * rows <= int32_max, op, ": the selection grid must fit a 32-bit index");
                TORCH_CHECK(score_tiles * slices <= int32_max, op, ": the score grid must fit a 32-bit index");
                launch<score_kernel>(
                    dependent,
                    score_tiles * slices,
                    score_shape,
                    kernel::score_key_groups_params<scalar_type>{
                        .tokens =
                            {
                                .offsets = request_offsets.data_ptr<std::int32_t>(),
                                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                                .requests = static_cast<int>(requests),
                            },
                        .blocks =
                            {
                                .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                                .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                                .offsets = index_sequence_offsets.data_ptr<std::int32_t>(),
                                .rows = 1,
                            },
                        .index_queries = index_queries.data_ptr<scalar_type>(),
                        .index_heads = static_cast<int>(index_heads),
                        .index_turns = static_cast<const std::uint64_t*>(index_turns.data_ptr()),
                        .index_scale = static_cast<float>(index_scale),
                        .key_group_offset = key_group_offset,
                        .ratio = static_cast<int>(ratio),
                        .first_token = static_cast<int>(first),
                        .end_token = static_cast<int>(first + chunk),
                        .max_groups = static_cast<int>(max_groups),
                        .slices = static_cast<int>(slices),
                        .scores = scores.data_ptr<float>(),
                    }
                );
                launch<select_kernel>(
                    dependent,
                    chunk * rows,
                    select_shape,
                    kernel::select_key_groups_params{
                        .tokens =
                            {
                                .offsets = request_offsets.data_ptr<std::int32_t>(),
                                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                                .requests = static_cast<int>(requests),
                            },
                        .index_blocks =
                            {
                                .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                                .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                                .offsets = index_sequence_offsets.data_ptr<std::int32_t>(),
                                .rows = 1,
                            },
                        .kv_blocks =
                            {
                                .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                                .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                                .offsets = sequence_offsets.data_ptr<std::int32_t>(),
                                .rows = static_cast<int>(rows),
                            },
                        .scores = scores.data_ptr<float>(),
                        .first_token = static_cast<int>(first),
                        .max_groups = static_cast<int>(max_groups),
                        .ratio = static_cast<int>(ratio),
                        .top = static_cast<int>(top_key_groups),
                        .words = static_cast<int>(words),
                        .block_words = static_cast<int>(block_words),
                        .groups = groups.data_ptr<std::int32_t>(),
                        .counts = counts.data_ptr<std::int32_t>(),
                    }
                );
            }
        }
    );
    return {groups, counts};
}

}  // namespace

at::Tensor
gqa(const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_mass_weights,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& sequence_mass_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    std::int64_t draft_slots,
    std::int64_t mass_head_offset,
    std::int64_t mass_column_stride,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm) {
    const std::int64_t n_kv_heads = sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0;
    check_attention_inputs(
        "gqa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        n_kv_heads,
        key_offset,
        value_offset,
        max_context_window
    );
    TORCH_CHECK(
        !k_norm_weight.has_value() ||
            (on_cuda(*k_norm_weight) && contiguous_of(*k_norm_weight, at::kFloat, 1) &&
             k_norm_weight->size(0) == q.size(2)),
        "gqa: k_norm_weight must be contiguous fp32 [head_dim] on CUDA"
    );
    check_mass(
        "gqa",
        q,
        n_kv_heads,
        request_mass_weights,
        sequence_mass_offsets,
        draft_slots,
        mass_head_offset,
        mass_column_stride,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    at::Tensor o = at::empty_like(q);
    const at::Tensor rope_turns = rope_turns_per_position(
        rope_parameters{theta, partial_rotary_factor, llama3_scaling},
        q.size(2),
        q.device()
    );
    if (request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "gqa",
        {q.scalar_type(), page_size, q.size(2)},
        [&](auto dtype, auto page_size, auto head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr int row_blocks = kernel::attention_row_blocks(head_dim);
            using tiles_type = kernel::attention_tiles<scalar_type, head_dim, row_blocks>;
            check_attention_tiles("gqa", tiles_type::bytes(), page_size, head_dim);
            constexpr auto attention_kernel = &kernel::gqa<
                scalar_type,
                page_size,
                head_dim,
                std::is_same_v<scalar_type, at::BFloat16>,
                row_blocks>;
            const cta_shape shape{.threads = kernel::attention_threads, .smem = tiles_type::bytes()};
            const std::int64_t tokens_per_tile = std::max<std::int64_t>(1, 16 * row_blocks / group);
            const std::int64_t base_ctas = (q.size(0) / tokens_per_tile + requests) * n_kv_heads;
            const std::int64_t splits = split_count<attention_kernel>(shape, base_ctas);
            TORCH_CHECK(base_ctas * splits <= int32_max, "gqa", ": the grid must fit a 32-bit index");
            const auto [o_partial, m_partial, l_partial] = split_partials(
                q,
                splits,
                base_ctas * splits * tiles_type::rows,
                head_dim
            );
            const kernel::token_list request_tokens{
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            };
            const kernel::split_output<scalar_type> output{
                .o = o.data_ptr<scalar_type>(),
                .o_partial = float_data(o_partial),
                .m_partial = float_data(m_partial),
                .l_partial = float_data(l_partial),
                .splits = static_cast<int>(splits),
                .tokens_per_tile = static_cast<int>(tokens_per_tile),
            };
            launch<attention_kernel>(
                dependent,
                base_ctas * splits,
                shape,
                kernel::gqa_params<scalar_type>{
                    .q = q.data_ptr<scalar_type>(),
                    .output = output,
                    .tokens = request_tokens,
                    .blocks =
                        {
                            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                            .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                            .offsets = sequence_offsets.data_ptr<std::int32_t>(),
                            .rows = static_cast<int>(sequence_offsets.size(0)),
                        },
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .k_norm_weight = k_norm_weight.has_value() ? k_norm_weight->data_ptr<float>() : nullptr,
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(n_kv_heads),
                    .group = static_cast<int>(group),
                    .scale = static_cast<float>(scale),
                    .mass = {
                        .weights = request_mass_weights.data_ptr<float>(),
                        .values = sequence_mass.data_ptr<float>(),
                        .norm = sequence_mass_norm.data_ptr<float>(),
                        .offsets = sequence_mass_offsets.data_ptr<std::int64_t>(),
                        .counters = counters.data_ptr<std::int32_t>(),
                        .draft_slots = static_cast<int>(draft_slots),
                        .head_offset = static_cast<int>(mass_head_offset),
                        .column_stride = static_cast<int>(mass_column_stride),
                    },
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attn::cta_threads,
                    kernel::combine_splits_params<scalar_type>{
                        .tokens = request_tokens,
                        .output = output,
                        .n_q_heads = static_cast<int>(q.size(1)),
                        .n_kv_heads = static_cast<int>(n_kv_heads),
                        .group = static_cast<int>(group),
                        .head_dim = head_dim,
                        .rows = tiles_type::rows,
                    }
                );
            }
        }
    );
    return o;
}

std::int64_t gqa_counters(std::int64_t max_sequence_blocks) {
    return max_sequence_blocks + 2;
}

at::Tensor draft_gqa(
    const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale
) {
    const std::int64_t n_kv_heads = sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0;
    check_attention_inputs(
        "draft_gqa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        n_kv_heads,
        key_offset,
        value_offset,
        max_context_window
    );
    at::Tensor o = at::empty_like(q);
    const at::Tensor rope_turns = rope_turns_per_position(
        rope_parameters{theta, partial_rotary_factor, llama3_scaling},
        q.size(2),
        q.device()
    );
    if (request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "draft_gqa",
        {q.scalar_type(), page_size, q.size(2)},
        [&](auto dtype, auto page_size, auto head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr int row_blocks = kernel::attention_row_blocks(head_dim);
            using tiles_type = kernel::attention_tiles<scalar_type, head_dim, row_blocks>;
            check_attention_tiles("draft_gqa", tiles_type::bytes(), page_size, head_dim);
            constexpr auto attention_kernel = &kernel::draft_gqa<
                scalar_type,
                page_size,
                head_dim,
                std::is_same_v<scalar_type, at::BFloat16>,
                row_blocks>;
            const cta_shape shape{.threads = kernel::attention_threads, .smem = tiles_type::bytes()};
            const std::int64_t tokens_per_tile = std::max<std::int64_t>(1, 16 * row_blocks / group);
            const std::int64_t base_ctas = (q.size(0) / tokens_per_tile + requests) * n_kv_heads;
            const std::int64_t splits = split_count<attention_kernel>(shape, base_ctas);
            TORCH_CHECK(base_ctas * splits <= int32_max, "draft_gqa", ": the grid must fit a 32-bit index");
            const auto [o_partial, m_partial, l_partial] = split_partials(
                q,
                splits,
                base_ctas * splits * tiles_type::rows,
                head_dim
            );
            const kernel::token_list request_tokens{
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            };
            const kernel::split_output<scalar_type> output{
                .o = o.data_ptr<scalar_type>(),
                .o_partial = float_data(o_partial),
                .m_partial = float_data(m_partial),
                .l_partial = float_data(l_partial),
                .splits = static_cast<int>(splits),
                .tokens_per_tile = static_cast<int>(tokens_per_tile),
            };
            launch<attention_kernel>(
                dependent,
                base_ctas * splits,
                shape,
                kernel::draft_gqa_params<scalar_type>{
                    .q = q.data_ptr<scalar_type>(),
                    .output = output,
                    .tokens = request_tokens,
                    .blocks =
                        {
                            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                            .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                            .offsets = sequence_offsets.data_ptr<std::int32_t>(),
                            .rows = static_cast<int>(sequence_offsets.size(0)),
                        },
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(n_kv_heads),
                    .group = static_cast<int>(group),
                    .scale = static_cast<float>(scale),
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attn::cta_threads,
                    kernel::combine_splits_params<scalar_type>{
                        .tokens = request_tokens,
                        .output = output,
                        .n_q_heads = static_cast<int>(q.size(1)),
                        .n_kv_heads = static_cast<int>(n_kv_heads),
                        .group = static_cast<int>(group),
                        .head_dim = head_dim,
                        .rows = tiles_type::rows,
                    }
                );
            }
        }
    );
    return o;
}

at::Tensor
swa(const at::Tensor& q,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t local_kv_heads,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    std::int64_t window) {
    TORCH_CHECK(window >= 1 && window <= int32_max, "swa: window must be at least 1 and fit a 32-bit index");
    TORCH_CHECK(sequence_offsets.dim() == 1, "swa: sequence_offsets must be the 1-D row of the layout");
    const at::Tensor sequence_offset_rows = sequence_offsets.unsqueeze(0);
    check_attention_inputs(
        "swa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offset_rows,
        page_size,
        local_kv_heads,
        key_offset,
        value_offset,
        max_context_window
    );
    at::Tensor o = at::empty_like(q);
    const at::Tensor rope_turns = rope_turns_per_position(
        rope_parameters{theta, partial_rotary_factor, llama3_scaling},
        q.size(2),
        q.device()
    );
    if (request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / local_kv_heads;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "swa",
        {q.scalar_type(), page_size, q.size(2)},
        [&](auto dtype, auto page_size, auto head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr int row_blocks = kernel::attention_row_blocks(head_dim);
            using tiles_type = kernel::attention_tiles<scalar_type, head_dim, row_blocks>;
            check_attention_tiles("swa", tiles_type::bytes(), page_size, head_dim);
            constexpr auto attention_kernel = &kernel::swa<
                scalar_type,
                page_size,
                head_dim,
                std::is_same_v<scalar_type, at::BFloat16>,
                row_blocks>;
            const cta_shape shape{.threads = kernel::attention_threads, .smem = tiles_type::bytes()};
            const std::int64_t tokens_per_tile = std::max<std::int64_t>(1, 16 * row_blocks / group);
            const std::int64_t base_ctas = (q.size(0) / tokens_per_tile + requests) * local_kv_heads;
            const std::int64_t splits = split_count<attention_kernel>(shape, base_ctas);
            TORCH_CHECK(base_ctas * splits <= int32_max, "swa", ": the grid must fit a 32-bit index");
            const auto [o_partial, m_partial, l_partial] = split_partials(
                q,
                splits,
                base_ctas * splits * tiles_type::rows,
                head_dim
            );
            const kernel::token_list request_tokens{
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            };
            const kernel::split_output<scalar_type> output{
                .o = o.data_ptr<scalar_type>(),
                .o_partial = float_data(o_partial),
                .m_partial = float_data(m_partial),
                .l_partial = float_data(l_partial),
                .splits = static_cast<int>(splits),
                .tokens_per_tile = static_cast<int>(tokens_per_tile),
            };
            launch<attention_kernel>(
                dependent,
                base_ctas * splits,
                shape,
                kernel::swa_params<scalar_type>{
                    .q = q.data_ptr<scalar_type>(),
                    .output = output,
                    .tokens = request_tokens,
                    .blocks =
                        {
                            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                            .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                            .offsets = sequence_offset_rows.data_ptr<std::int32_t>(),
                            .rows = static_cast<int>(sequence_offset_rows.size(0)),
                        },
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(local_kv_heads),
                    .group = static_cast<int>(group),
                    .window = static_cast<int>(window),
                    .scale = static_cast<float>(scale),
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attn::cta_threads,
                    kernel::combine_splits_params<scalar_type>{
                        .tokens = request_tokens,
                        .output = output,
                        .n_q_heads = static_cast<int>(q.size(1)),
                        .n_kv_heads = static_cast<int>(local_kv_heads),
                        .group = static_cast<int>(group),
                        .head_dim = head_dim,
                        .rows = tiles_type::rows,
                    }
                );
            }
        }
    );
    return o;
}

void write_key_groups(
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t ratio,
    std::int64_t index_key_offset,
    std::int64_t key_group_offset,
    const at::Tensor& norm_weight,
    double eps,
    at::ScalarType dtype
) {
    const char* op = "write_key_groups";
    TORCH_CHECK(
        on_cuda(request_offsets) && on_cuda(request_rope_positions) && on_cuda(request_block_offsets) &&
            on_cuda(sequence_block_ptrs) && on_cuda(norm_weight),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {request_offsets, request_rope_positions, request_block_offsets, sequence_block_ptrs, norm_weight}
    );
    TORCH_CHECK(
        contiguous_of(request_offsets, at::kInt, 1) && request_offsets.size(0) >= 1 &&
            request_offsets.size(0) - 1 <= int32_max,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    TORCH_CHECK(
        contiguous_of(request_rope_positions, at::kLong, 1) && request_rope_positions.size(0) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(request_block_offsets, at::kInt, 1) && request_block_offsets.size(0) == requests,
        op,
        ": request_block_offsets must be contiguous int32 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1),
        op,
        ": sequence_block_ptrs must be contiguous int64 [sequence blocks]"
    );
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, op, ": dtype must be float16 or bfloat16");
    const std::int64_t dim = norm_weight.dim() == 1 ? norm_weight.size(0) : 0;
    TORCH_CHECK(
        contiguous_of(norm_weight, at::kFloat, 1) && dim >= 1 && dim <= 1024 && (dim & (dim - 1)) == 0,
        op,
        ": norm_weight must be contiguous fp32 [index_head_dim], a power of two up to 1024"
    );
    TORCH_CHECK(
        ratio >= 1 && page_size % ratio == 0 && page_size <= int32_max,
        op,
        ": ratio must divide page_size, and page_size must fit 32 bits"
    );
    TORCH_CHECK(index_key_offset >= 0 && key_group_offset >= 0, op, ": the offsets must not be negative");
    if (requests == 0) {
        return;
    }
    dispatch<reduced_floating_dtypes>(op, {dtype}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::write_key_groups<scalar_type>>(
            dependent,
            sm_count() * 8,
            cta_shape{.threads = static_cast<unsigned>(dim), .smem = static_cast<std::size_t>(dim) * sizeof(float)},
            kernel::write_key_groups_params{
                .tokens =
                    {
                        .offsets = request_offsets.data_ptr<std::int32_t>(),
                        .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                        .requests = static_cast<int>(requests),
                    },
                .block_offsets = request_block_offsets.data_ptr<std::int32_t>(),
                .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                .page_size = static_cast<int>(page_size),
                .ratio = static_cast<int>(ratio),
                .index_key_offset = index_key_offset,
                .key_group_offset = key_group_offset,
                .norm_weight = norm_weight.data_ptr<float>(),
                .eps = static_cast<float>(eps),
            }
        );
    });
}

at::Tensor
qsa(const at::Tensor& q,
    const at::Tensor& index_queries,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_mass_weights,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_sequence_offsets,
    const at::Tensor& sequence_mass_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale,
    std::int64_t draft_slots,
    std::int64_t mass_head_offset,
    std::int64_t mass_column_stride,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm) {
    const std::int64_t n_kv_heads = sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0;
    check_attention_inputs(
        "qsa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        n_kv_heads,
        key_offset,
        value_offset,
        max_context_window
    );
    check_mass(
        "qsa",
        q,
        n_kv_heads,
        request_mass_weights,
        sequence_mass_offsets,
        draft_slots,
        mass_head_offset,
        mass_column_stride,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    check_index_inputs(
        "qsa",
        q,
        sequence_offsets,
        index_queries,
        index_sequence_offsets,
        page_size,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_scale
    );
    at::Tensor o = at::empty_like(q);
    const at::Tensor rope_turns = rope_turns_per_position(
        rope_parameters{theta, partial_rotary_factor, llama3_scaling},
        q.size(2),
        q.device()
    );
    if (request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const auto [groups, counts] = select_key_groups(
        "qsa",
        index_queries,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        index_sequence_offsets,
        page_size,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_theta,
        index_partial_rotary_factor,
        index_scale
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "qsa",
        {q.scalar_type(), page_size, q.size(2)},
        [&](auto dtype, auto page_size, auto head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr int row_blocks = 1;
            using tiles_type = kernel::attention_tiles<scalar_type, head_dim, row_blocks>;
            check_attention_tiles("qsa", tiles_type::bytes(), page_size, head_dim);
            constexpr auto
                attention_kernel = &kernel::
                                       qsa<scalar_type, page_size, head_dim, std::is_same_v<scalar_type, at::BFloat16>>;
            const cta_shape shape{.threads = kernel::attention_threads, .smem = tiles_type::bytes()};
            const std::int64_t tokens_per_tile = 1;
            const std::int64_t base_ctas = (q.size(0) / tokens_per_tile + requests) * n_kv_heads;
            const std::int64_t splits = split_count<attention_kernel>(shape, base_ctas);
            TORCH_CHECK(base_ctas * splits <= int32_max, "qsa", ": the grid must fit a 32-bit index");
            const auto [o_partial, m_partial, l_partial] = split_partials(
                q,
                splits,
                base_ctas * splits * tiles_type::rows,
                head_dim
            );
            const kernel::token_list request_tokens{
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            };
            const kernel::split_output<scalar_type> output{
                .o = o.data_ptr<scalar_type>(),
                .o_partial = float_data(o_partial),
                .m_partial = float_data(m_partial),
                .l_partial = float_data(l_partial),
                .splits = static_cast<int>(splits),
                .tokens_per_tile = static_cast<int>(tokens_per_tile),
            };
            launch<attention_kernel>(
                dependent,
                base_ctas * splits,
                shape,
                kernel::qsa_params<scalar_type>{
                    .q = q.data_ptr<scalar_type>(),
                    .output = output,
                    .tokens = request_tokens,
                    .blocks =
                        {
                            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                            .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                            .offsets = sequence_offsets.data_ptr<std::int32_t>(),
                            .rows = static_cast<int>(sequence_offsets.size(0)),
                        },
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(n_kv_heads),
                    .group = static_cast<int>(group),
                    .scale = static_cast<float>(scale),
                    .selection =
                        {
                            .groups = groups.data_ptr<std::int32_t>(),
                            .counts = counts.data_ptr<std::int32_t>(),
                            .width = static_cast<int>(top_key_groups + 1),
                            .ratio = static_cast<int>(ratio),
                        },
                    .mass = {
                        .weights = request_mass_weights.data_ptr<float>(),
                        .values = sequence_mass.data_ptr<float>(),
                        .norm = sequence_mass_norm.data_ptr<float>(),
                        .offsets = sequence_mass_offsets.data_ptr<std::int64_t>(),
                        .counters = counters.data_ptr<std::int32_t>(),
                        .draft_slots = static_cast<int>(draft_slots),
                        .head_offset = static_cast<int>(mass_head_offset),
                        .column_stride = static_cast<int>(mass_column_stride),
                    },
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attn::cta_threads,
                    kernel::combine_splits_params<scalar_type>{
                        .tokens = request_tokens,
                        .output = output,
                        .n_q_heads = static_cast<int>(q.size(1)),
                        .n_kv_heads = static_cast<int>(n_kv_heads),
                        .group = static_cast<int>(group),
                        .head_dim = head_dim,
                        .rows = tiles_type::rows,
                    }
                );
            }
        }
    );
    return o;
}

std::int64_t qsa_counters(std::int64_t max_sequence_blocks) {
    return max_sequence_blocks + 2;
}

at::Tensor draft_qsa(
    const at::Tensor& q,
    const at::Tensor& index_queries,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    const at::Tensor& index_sequence_offsets,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale
) {
    const std::int64_t n_kv_heads = sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0;
    check_attention_inputs(
        "draft_qsa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        n_kv_heads,
        key_offset,
        value_offset,
        max_context_window
    );
    check_index_inputs(
        "draft_qsa",
        q,
        sequence_offsets,
        index_queries,
        index_sequence_offsets,
        page_size,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_scale
    );
    at::Tensor o = at::empty_like(q);
    const at::Tensor rope_turns = rope_turns_per_position(
        rope_parameters{theta, partial_rotary_factor, llama3_scaling},
        q.size(2),
        q.device()
    );
    if (request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const auto [groups, counts] = select_key_groups(
        "draft_qsa",
        index_queries,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        index_sequence_offsets,
        page_size,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_theta,
        index_partial_rotary_factor,
        index_scale
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "draft_qsa",
        {q.scalar_type(), page_size, q.size(2)},
        [&](auto dtype, auto page_size, auto head_dim) {
            using scalar_type = typename decltype(dtype)::type;
            constexpr int row_blocks = 1;
            using tiles_type = kernel::attention_tiles<scalar_type, head_dim, row_blocks>;
            check_attention_tiles("draft_qsa", tiles_type::bytes(), page_size, head_dim);
            constexpr auto attention_kernel = &kernel::draft_qsa<
                scalar_type,
                page_size,
                head_dim,
                std::is_same_v<scalar_type, at::BFloat16>>;
            const cta_shape shape{.threads = kernel::attention_threads, .smem = tiles_type::bytes()};
            const std::int64_t tokens_per_tile = 1;
            const std::int64_t base_ctas = (q.size(0) / tokens_per_tile + requests) * n_kv_heads;
            const std::int64_t splits = split_count<attention_kernel>(shape, base_ctas);
            TORCH_CHECK(base_ctas * splits <= int32_max, "draft_qsa", ": the grid must fit a 32-bit index");
            const auto [o_partial, m_partial, l_partial] = split_partials(
                q,
                splits,
                base_ctas * splits * tiles_type::rows,
                head_dim
            );
            const kernel::token_list request_tokens{
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            };
            const kernel::split_output<scalar_type> output{
                .o = o.data_ptr<scalar_type>(),
                .o_partial = float_data(o_partial),
                .m_partial = float_data(m_partial),
                .l_partial = float_data(l_partial),
                .splits = static_cast<int>(splits),
                .tokens_per_tile = static_cast<int>(tokens_per_tile),
            };
            launch<attention_kernel>(
                dependent,
                base_ctas * splits,
                shape,
                kernel::draft_qsa_params<scalar_type>{
                    .q = q.data_ptr<scalar_type>(),
                    .output = output,
                    .tokens = request_tokens,
                    .blocks =
                        {
                            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                            .rope_positions = sequence_rope_positions.data_ptr<std::int32_t>(),
                            .offsets = sequence_offsets.data_ptr<std::int32_t>(),
                            .rows = static_cast<int>(sequence_offsets.size(0)),
                        },
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(n_kv_heads),
                    .group = static_cast<int>(group),
                    .scale = static_cast<float>(scale),
                    .selection = {
                        .groups = groups.data_ptr<std::int32_t>(),
                        .counts = counts.data_ptr<std::int32_t>(),
                        .width = static_cast<int>(top_key_groups + 1),
                        .ratio = static_cast<int>(ratio),
                    },
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attn::cta_threads,
                    kernel::combine_splits_params<scalar_type>{
                        .tokens = request_tokens,
                        .output = output,
                        .n_q_heads = static_cast<int>(q.size(1)),
                        .n_kv_heads = static_cast<int>(n_kv_heads),
                        .group = static_cast<int>(group),
                        .head_dim = head_dim,
                        .rows = tiles_type::rows,
                    }
                );
            }
        }
    );
    return o;
}

}  // namespace pulsarlm::ops::cuda::attention
