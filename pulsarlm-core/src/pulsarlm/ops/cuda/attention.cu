#include "pulsarlm/ops/cuda/attention.hpp"

#include "pulsarlm/ops/cuda/block_attention.cuh"
#include "pulsarlm/ops/cuda/attn_common.cuh"
#include "pulsarlm/ops/cuda/attn_tiles.cuh"
#include "pulsarlm/ops/cuda/dependent_launch.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/rope_tables.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <math_constants.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace pulsarlm::ops::cuda::attention {
namespace kernel {

/*!
 * @brief The key groups that each input token selects for each KV head: the selected key groups of input token t and
 * KV head k are groups[(t × rows + k) × width + i] for i below counts[t × rows + k], in ascending order. groups is
 * null when every input token attends all its earlier keys.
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
template <typename scalar_type, int page_size>
__device__ __noinline__ void settle_mass(
    const block_attention_params<scalar_type>& p,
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
    const bool per_token = request.tokens <= p.draft_slots;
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
        auto attends = [&](int token) { return emitted_block && maxima[token * p.group] > -CUDART_INF_F; };
        if (per_token) {
            for (int token = 0; token < tile_tokens; ++token) {
                const bool attended = attends(token);
                const float weight = token_weights[token];
                float* mass = mass_entries(p, request, block, tile_first + token);
                for (int m = 0; m < p.group; ++m) {
                    mass[m] = attended ? weight * maxima[token * p.group + m] : 0.0f;
                }
                *norm_entry(p, request, block, tile_first + token) = attended ? weight : 0.0f;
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
            float* mass = mass_entries(p, request, block, 0);
            float* norm_at = norm_entry(p, request, block, 0);
            float earlier[max_query_heads_per_kv_head];
            float earlier_norm = 0.0f;
            if (!first) {
#pragma unroll
                for (int m = 0; m < max_query_heads_per_kv_head; ++m) {
                    earlier[m] = m < p.group ? __ldcg(mass + m) : 0.0f;
                }
                earlier_norm = __ldcg(norm_at);
            }
#pragma unroll
            for (int m = 0; m < max_query_heads_per_kv_head; ++m) {
                if (m >= p.group) {
                    break;
                }
                float contribution = 0.0f;
                bool started = false;
                for (int token = 0; token < tile_tokens; ++token) {
                    if (attends(token)) {
                        const float term = token_weights[token] * maxima[token * p.group + m];
                        contribution = started ? contribution + term : term;
                        started = true;
                    }
                }
                __stcg(mass + m, first ? contribution : earlier[m] + contribution);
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
 * @brief The attention of one (query tile, KV head, split) and the mass of its rows on the blocks that the split owns.
 *
 * Row m of the tile is input token m / group of the tile and query head m % group of KV head g. The split attends the
 * listed keys [lo, hi) of the tile, which start and end at block starts, and owns the blocks between the blocks of lo
 * and hi, split 0 from block 0. The mass of a column of one input token has one writer. The mass of column 0 of a
 * request with more than draft_slots input tokens takes the contributions of the tiles in tile order, through the
 * counter of each block.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int nwarps, int row_blocks, bool selected>
__device__ __forceinline__ void attend_tile(
    const block_attention_params<scalar_type>& p,
    const key_group_selection& selection,
    int tokens_per_tile,
    int splits,
    int cta,
    int r,
    int tile_in_request,
    int g,
    int split,
    std::int32_t* counters,
    float* o_partial,
    float* m_partial,
    float* l_partial
) {
    using tiles_type = attention_tiles<scalar_type, head_dim, row_blocks>;
    using key_map_type = std::conditional_t<selected, selected_keys, all_keys>;
    constexpr int rows = tiles_type::rows;
    constexpr int key_tile = tiles_type::key_tile;
    constexpr int threads = nwarps * 32;
    constexpr int half = head_dim / 2;
    constexpr int row_lanes = threads / rows;
    static_assert(threads % rows == 0 && row_lanes <= 32 && key_tile % row_lanes == 0, "rows must split the threads");
    constexpr int row_cols = key_tile / row_lanes;
    constexpr int slabs = attn::pv_slabs_per_warp<head_dim, nwarps>();

    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    const request_blocks request = find_request_blocks<scalar_type, page_size>(p, r, g);
    const int tile_first = tile_in_request * tokens_per_tile;
    const int tile_tokens = min(tokens_per_tile, request.tokens - tile_first);
    const int rows_used = tile_tokens * p.group;
    const int used_blocks = (rows_used + 15) / 16;
    const int first_key_of_request = request.key_count - request.tokens;
    const std::int64_t tile_position = request.first_position + tile_first;

    key_map_type key_map;
    int end_key;
    if constexpr (selected) {
        const std::int64_t list = static_cast<std::int64_t>(request.first_token + tile_first) * p.rows + g;
        const int count = selection.counts[list];
        key_map = selected_keys{selection.groups + list * selection.width, count, selection.ratio};
        const int last_key = first_key_of_request + tile_first;
        end_key = (count - 1) * selection.ratio + (last_key - key_map.groups[count - 1] * selection.ratio + 1);
    } else {
        end_key = first_key_of_request + tile_first + tile_tokens;
    }

    for (int row = tid; row < rows; row += threads) {
        const bool used = row < rows_used;
        const int token = row / p.group;
        int first_key = std::numeric_limits<int>::max();
        if (used) {
            first_key = selected ? 0 : first_attended_key<scalar_type, page_size>(p, request, tile_position + token);
        }
        tiles.row_first_key[row] = first_key;
        tiles.row_last_key[row] = !used ? -1 : selected ? end_key - 1 : first_key_of_request + tile_first + token;
        tiles.Mrow[row] = -CUDART_INF_F;
        tiles.Lrow[row] = 0.0f;
        tiles.row_rescale[row] = 1.0f;
        tiles.token_weights[row] = p.mass != nullptr && row < tile_tokens
            ? p.mass_weights[request.first_token + tile_first + row]
            : 0.0f;
    }
    fill_rotated_rows<scalar_type, head_dim, threads>(
        tiles.sQ,
        used_blocks * 16,
        rows_used,
        [&](int row, int pair, scalar_type& lo, scalar_type& hi) {
            const int token = row / p.group;
            rotate_query(
                p,
                request.first_token + tile_first + token,
                g * p.group + row % p.group,
                tile_position + token,
                pair,
                lo,
                hi
            );
        }
    );
    bool weighted = false;
    if (p.mass != nullptr) {
        for (int i = tid; i < request.tokens && !weighted; i += threads) {
            weighted = p.mass_weights[request.first_token + i] > 0.0f;
        }
    }
    weighted = __syncthreads_or(weighted);

    const int start_key = tiles.row_first_key[0];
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
    const int lo = boundary(split);
    const int hi = boundary(split + 1);
    const int t_first = lo / key_tile;
    const int t_end = lo < hi ? (hi + key_tile - 1) / key_tile : t_first;

    const bool per_token = request.tokens <= p.draft_slots;
    const int last_block = key_map(end_key - 1) / page_size;
    auto owned_start = [&](int key) { return key >= end_key ? last_block + 1 : key_map(key) / page_size; };
    int settled_until = split == 0 ? 0 : owned_start(lo);
    const int owned_end = owned_start(hi);
    int counter_base = request.segment_block;
    for (int k = 0; k < request.row; ++k) {
        const std::int32_t* offsets = p.sequence_offsets + static_cast<std::int64_t>(k) * (p.requests + 1);
        counter_base += offsets[p.requests] - offsets[0];
    }

    int emitted = 0;
    auto settle_blocks = [&](int end_block) {
        __syncthreads();
        settle_mass<scalar_type, page_size>(
            p,
            request,
            tiles.block_maxima,
            rows,
            tiles.blocks,
            emitted,
            tiles.token_weights,
            tile_first,
            tile_tokens,
            tile_in_request,
            tokens_per_tile,
            counters + 2 + counter_base,
            settled_until,
            end_block
        );
        settled_until = end_block;
        emitted = 0;
        __syncthreads();
    };

    auto staged = [&](int key) { return key >= lo && key < hi; };
    auto stage = [&](std::int64_t offset, scalar_type* tile, int t) {
        if (t < t_end) {
            stage_rows<scalar_type, head_dim, key_tile, threads>(
                tile,
                [&](int row) { return staged(t * key_tile + row); },
                [&](int row) {
                    return key_element<scalar_type, page_size>(p, request, offset, key_map(t * key_tile + row), g);
                }
            );
        }
        attn::cp_async_commit();
    };
    const int first_pair = first_rotated_pair<head_dim>(tid);
    std::uint64_t turns[8];
    float lo_weight[8];
    float hi_weight[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        turns[j] = p.rope_turns[first_pair + j];
        lo_weight[j] = p.k_norm_weight ? p.k_norm_weight[first_pair + j] : 1.0f;
        hi_weight[j] = p.k_norm_weight ? p.k_norm_weight[first_pair + j + half] : 1.0f;
    }
    auto rotate_keys = [&](int t) {
        rotate_rows<scalar_type, head_dim, key_tile, threads>(
            tiles.sK,
            [&](int row) { return staged(t * key_tile + row); },
            [&](int row, scalar_type(&lo)[8], scalar_type(&hi)[8]) {
                const int position = key_position<page_size>(request, key_map(t * key_tile + row));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float cos_a;
                    float sin_a;
                    attn::rope_sincos_turns(position, turns[j], cos_a, sin_a);
                    const auto rotated = attn::rope_rotate<scalar_type>(
                        __fmul_rn(static_cast<float>(lo[j]), lo_weight[j]),
                        __fmul_rn(static_cast<float>(hi[j]), hi_weight[j]),
                        cos_a,
                        sin_a
                    );
                    lo[j] = rotated.lo;
                    hi[j] = rotated.hi;
                }
            }
        );
    };

    const int row = tid / row_lanes;
    const int row_lane = tid % row_lanes;
    const int row_first_key = tiles.row_first_key[row];
    const int row_last_key = tiles.row_last_key[row];
    const int segment = min(min(page_size, key_tile), key_map.segment_keys());
    const int segment_emissions = key_tile / segment;
    assert(!weighted || segment_emissions <= tiles_type::slots);
    int run_block = -1;
    float run_max = -CUDART_INF_F;
    auto emit = [&]() {
        if (row_lane == 0) {
            tiles.block_maxima[emitted * rows + row] = run_max;
        }
        if (tid == 0) {
            tiles.blocks[emitted] = run_block;
        }
        ++emitted;
    };

    float out[row_blocks][slabs * attn::pv_slab_accums] = {};
    stage(p.key_offset, tiles.sK, t_first);
    stage(p.value_offset, tiles.sV, t_first);
    for (int t = t_first; t < t_end; ++t) {
        const int tile_base = t * key_tile;
        attn::cp_async_wait<1>();
        rotate_keys(t);
        __syncthreads();
        tile_scores<scalar_type, key_tile, head_dim, bf16, nwarps>(tiles.sQ, tiles.sK, tiles.sS, used_blocks, warp);
        __syncthreads();
        stage(p.key_offset, tiles.sK, t + 1);

        float scores[row_cols];
        float tmax = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < row_cols; ++j) {
            const int c = j * row_lanes + row_lane;
            const int key = tile_base + c;
            const bool attended = staged(key) && key >= row_first_key && key <= row_last_key;
            scores[j] = attended ? p.scale * tiles.sS[row * key_tile + c] : -CUDART_INF_F;
            tmax = fmaxf(tmax, scores[j]);
        }
        if (weighted) {
            for (int k = 0; k < segment_emissions; ++k) {
                const int start = tile_base + k * segment;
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
                        emit();
                    }
                    run_block = block;
                    run_max = segment_max;
                } else {
                    run_max = fmaxf(run_max, segment_max);
                }
            }
        }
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
            tiles.sP[row * key_tile + c] = static_cast<scalar_type>(pw);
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
        attn::cp_async_wait<1>();
        __syncthreads();

#pragma unroll
        for (int block = 0; block < row_blocks; ++block) {
            if (block >= used_blocks) {
                break;
            }
            attn::tile_pv_registers<scalar_type, key_tile, head_dim, bf16, nwarps, true>(
                tiles.sP + block * 16 * key_tile,
                tiles.sV,
                tiles.row_rescale + block * 16,
                out[block],
                warp
            );
        }
        __syncthreads();
        stage(p.value_offset, tiles.sV, t + 1);
        if (weighted && emitted + segment_emissions > tiles_type::slots) {
            settle_blocks(tiles.blocks[emitted - 1] + 1);
        }
    }
    if (weighted) {
        if (run_block >= 0) {
            emit();
        }
        settle_blocks(owned_end);
        if (split == 0) {
            const int first_unread = per_token ? last_block + 1 : (request.key_count - 1) / page_size + 1;
            const int columns = per_token ? tile_tokens : tile_in_request == 0 ? 1 : 0;
            for (int i = tid; i < (request.blocks - first_unread) * columns; i += threads) {
                const int block = first_unread + i / columns;
                const int column = per_token ? tile_first + i % columns : 0;
                float* mass = mass_entries(p, request, block, column);
                for (int m = 0; m < p.group; ++m) {
                    mass[m] = 0.0f;
                }
                *norm_entry(p, request, block, column) = 0.0f;
            }
        }
    }

    const int gid = (tid & 31) >> 2;
    if (splits == 1) {
#pragma unroll
        for (int block = 0; block < row_blocks; ++block) {
            if (block >= used_blocks) {
                break;
            }
            const float inv_low = 1.0f / tiles.Lrow[block * 16 + gid];
            const float inv_high = 1.0f / tiles.Lrow[block * 16 + gid + 8];
            attn::for_each_pv_register<head_dim, nwarps>(out[block], warp, [&](int m, int col, float value) {
                const int tile_row = block * 16 + m;
                if (tile_row < rows_used) {
                    const std::int64_t token = request.first_token + tile_first + tile_row / p.group;
                    const int h = g * p.group + tile_row % p.group;
                    p.o[(token * p.n_q_heads + h) * head_dim + col] = static_cast<scalar_type>(
                        value * (m < 8 ? inv_low : inv_high)
                    );
                }
            });
        }
        return;
    }
    const std::int64_t base = static_cast<std::int64_t>(cta) * rows;
    for (int m = tid; m < rows_used; m += threads) {
        m_partial[base + m] = tiles.Mrow[m];
        l_partial[base + m] = tiles.Lrow[m];
    }
#pragma unroll
    for (int block = 0; block < row_blocks; ++block) {
        if (block >= used_blocks) {
            break;
        }
        attn::for_each_pv_register<head_dim, nwarps>(out[block], warp, [&](int m, int col, float value) {
            const int tile_row = block * 16 + m;
            if (tile_row < rows_used) {
                o_partial[(base + tile_row) * head_dim + col] = value;
            }
        });
    }
}

/*!
 * @brief The attention of the input tokens of a batch, one CTA per (query tile, KV head, split).
 *
 * Query tile t of a request holds its input tokens [t × tokens_per_tile, (t + 1) × tokens_per_tile). With counters,
 * each CTA takes its index from counters[0] when it starts, so that every CTA with a lower index has started, and the
 * last CTA to finish sets counters[0] and counters[1] to 0. Without counters, the index of a CTA is blockIdx.x. CTA i
 * handles split i % splits of KV head i / splits % KV heads of query tile i / splits / KV heads. With one split, the
 * CTA writes the output. With more splits, the CTA writes its partial output, row maxima and row sums at row
 * i × rows of o_partial, m_partial and l_partial.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int nwarps, int row_blocks, bool selected>
__global__ void __launch_bounds__(nwarps * 32, attention_ctas_per_sm(head_dim)) attend(
    const block_attention_params<scalar_type> p,
    const key_group_selection selection,
    int tokens_per_tile,
    int splits,
    std::int32_t* __restrict__ counters,
    float* __restrict__ o_partial,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    __shared__ int place;
    const int tid = threadIdx.x;
    if (tid == 0) {
        place = counters != nullptr ? atomicAdd(counters, 1) : static_cast<int>(blockIdx.x);
    }
    __syncthreads();
    const int cta = place;
    const int split = cta % splits;
    const int g = cta / splits % p.n_kv_heads;
    const int tile = cta / splits / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (find_tile(
            p.request_offsets,
            p.requests,
            0,
            std::numeric_limits<int>::max(),
            tokens_per_tile,
            tile,
            r,
            tile_in_request
        )) {
        attend_tile<scalar_type, page_size, head_dim, bf16, nwarps, row_blocks, selected>(
            p,
            selection,
            tokens_per_tile,
            splits,
            cta,
            r,
            tile_in_request,
            g,
            split,
            counters,
            o_partial,
            m_partial,
            l_partial
        );
    }
    if (counters != nullptr) {
        __syncthreads();
        if (tid == 0 && atomicAdd(counters + 1, 1) == static_cast<int>(gridDim.x) - 1) {
            counters[0] = 0;
            counters[1] = 0;
        }
    }
}

/*!
 * @brief One CTA per (query tile, KV head) of attend with several splits: the output of each row of the tile from the
 * partial outputs of the splits.
 */
template <typename scalar_type>
__global__ void __launch_bounds__(attn::cta_threads) combine_splits(
    const block_attention_params<scalar_type> p,
    int tokens_per_tile,
    int rows,
    int splits,
    const float* __restrict__ o_partial,
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int tid = threadIdx.x;
    const int g = blockIdx.x % p.n_kv_heads;
    const int tile = blockIdx.x / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            p.request_offsets,
            p.requests,
            0,
            std::numeric_limits<int>::max(),
            tokens_per_tile,
            tile,
            r,
            tile_in_request
        )) {
        return;
    }
    const int tile_first = tile_in_request * tokens_per_tile;
    const int tokens = p.request_offsets[r + 1] - p.request_offsets[r];
    const int rows_used = min(tokens_per_tile, tokens - tile_first) * p.group;
    const std::int64_t first_row = static_cast<std::int64_t>(blockIdx.x) * splits * rows;
    for (int i = tid; i < rows_used * p.head_dim; i += attn::cta_threads) {
        const int m = i / p.head_dim;
        const int d = i % p.head_dim;
        float largest = -CUDART_INF_F;
        for (int s = 0; s < splits; ++s) {
            largest = fmaxf(largest, m_partial[first_row + s * rows + m]);
        }
        float sum = 0.0f;
        float acc = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const std::int64_t at = first_row + s * rows + m;
            const float m_split = m_partial[at];
            const float weight = m_split > -CUDART_INF_F ? __expf(m_split - largest) : 0.0f;
            sum += l_partial[at] * weight;
            acc += o_partial[at * p.head_dim + d] * weight;
        }
        const std::int64_t token = p.request_offsets[r] + tile_first + m / p.group;
        const int h = g * p.group + m % p.group;
        p.o[(token * p.n_q_heads + h) * p.head_dim + d] = static_cast<scalar_type>(acc / sum);
    }
}

/*!
 * @brief Each CTA takes the (input token, row) pairs blockIdx.x, blockIdx.x + gridDim.x, and so on, with one thread
 * per index dim, and writes the key group that the input token completes in the row, when the input token is at the
 * last position of a key group.
 */
template <typename scalar_type>
__global__ void write_key_groups(
    const std::int32_t* __restrict__ request_offsets,
    const std::int64_t* __restrict__ request_rope_positions,
    const std::int64_t* __restrict__ block_ptrs,
    const std::int32_t* __restrict__ block_rope_positions,
    const std::int32_t* __restrict__ sequence_offsets,
    int requests,
    int rows,
    int ratio,
    std::int64_t index_key_offset,
    std::int64_t key_group_offset,
    const float* __restrict__ norm_weight,
    float eps
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float squares[];
    __shared__ float total;
    const int dim = blockDim.x;
    const int d = threadIdx.x;
    const std::int64_t entries = static_cast<std::int64_t>(request_offsets[requests]) * rows;
    for (std::int64_t entry = blockIdx.x; entry < entries; entry += gridDim.x) {
        const int token = static_cast<int>(entry / rows);
        const int row = static_cast<int>(entry % rows);
        int block_index;
        int index;
        find_token_block(
            request_offsets,
            request_rope_positions,
            block_rope_positions,
            sequence_offsets,
            requests,
            row,
            token,
            block_index,
            index
        );
        if ((index + 1) % ratio != 0) {
            continue;
        }
        const int group = index / ratio;
        const std::int64_t block = block_ptrs[block_index];
        const auto keys = reinterpret_cast<const scalar_type*>(block + index_key_offset) +
            static_cast<std::int64_t>(group) * ratio * dim;
        float sum = 0.0f;
        for (int k = 0; k < ratio; ++k) {
            sum += static_cast<float>(keys[static_cast<std::int64_t>(k) * dim + d]);
        }
        const float mean = static_cast<float>(static_cast<scalar_type>(sum / static_cast<float>(ratio)));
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
        const float inv_rms = rsqrtf(total / static_cast<float>(dim) + eps);
        reinterpret_cast<scalar_type*>(
            block + key_group_offset
        )[static_cast<std::int64_t>(group) * dim + d] = static_cast<scalar_type>(mean * inv_rms * norm_weight[d]);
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
 * @brief One CTA per (query tile of the input tokens [first_token, end_token), index key row, slice of
 * score_groups_per_slice key groups): the scores of the complete key groups of the slice for each input token of the
 * tile, into scores[((input token - first_token) × rows + row) × max_groups + key group].
 *
 * A query tile holds score_rows / index_heads input tokens of one request, and row m of the tile is index head
 * m % index_heads of input token m / index_heads of the tile.
 */
template <typename scalar_type, int page_size, int index_head_dim, bool bf16>
__global__ void __launch_bounds__(score_warps * 32) score_key_groups(
    const block_attention_params<scalar_type> index,
    const scalar_type* __restrict__ index_queries,
    int index_heads,
    const std::uint64_t* __restrict__ index_turns,
    float index_scale,
    std::int64_t key_group_offset,
    int ratio,
    int first_token,
    int end_token,
    int max_groups,
    int slices,
    float* __restrict__ scores
) {
    constexpr int row_elems = index_head_dim;
    using tiles_type = score_tiles<scalar_type, row_elems>;
    constexpr int key_tile = tiles_type::key_tile;
    constexpr int threads = score_warps * 32;
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = tiles_type::carve(shared_memory);
    const int tid = threadIdx.x;
    const int slice = blockIdx.x % slices;
    const int k = blockIdx.x / slices % index.rows;
    const int tile = blockIdx.x / slices / index.rows;
    const int tokens_per_tile = score_rows / index_heads;
    int r;
    int tile_in_request;
    if (!find_tile(
            index.request_offsets,
            index.requests,
            first_token,
            end_token,
            tokens_per_tile,
            tile,
            r,
            tile_in_request
        )) {
        return;
    }
    const request_blocks request = find_request_blocks<scalar_type, page_size>(index, r, k);
    const int tile_first = max(request.first_token, first_token) + tile_in_request * tokens_per_tile;
    const int tile_tokens = min(tokens_per_tile, min(request.first_token + request.tokens, end_token) - tile_first);
    const std::int64_t tile_position = request.first_position + (tile_first - request.first_token);
    const int last_complete = (key_at<page_size>(request, tile_position + tile_tokens - 1) + 1) / ratio;
    const int first_group = slice * score_groups_per_slice;
    const int end_group = min(first_group + score_groups_per_slice, last_complete);
    if (first_group >= end_group) {
        return;
    }
    for (int token = tid; token < tile_tokens; token += threads) {
        tiles.complete_groups[token] = (key_at<page_size>(request, tile_position + token) + 1) / ratio;
    }
    constexpr int pairs = index_head_dim / 2;
    const int rows_used = tile_tokens * index_heads;
    const int used_blocks = (rows_used + 15) / 16;
    fill_rotated_rows<scalar_type, row_elems, threads>(
        tiles.sQ,
        used_blocks * 16,
        rows_used,
        [&](int row, int pair, scalar_type& lo, scalar_type& hi) {
            const int token = row / index_heads;
            const scalar_type* query = index_queries +
                (static_cast<std::int64_t>(tile_first + token) * index_heads + row % index_heads) * index_head_dim;
            float rotated_lo;
            float rotated_hi;
            index_rotate<scalar_type>(
                static_cast<float>(query[pair]),
                static_cast<float>(query[pair + pairs]),
                tile_position + token,
                index_turns[pair],
                rotated_lo,
                rotated_hi
            );
            lo = static_cast<scalar_type>(rotated_lo);
            hi = static_cast<scalar_type>(rotated_hi);
        }
    );

    const int groups_per_block = page_size / ratio;
    const int first_pair = first_rotated_pair<row_elems>(tid);
    std::uint64_t turns[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        turns[j] = index_turns[first_pair + j];
    }
    auto stage = [&](int tile_group) {
        stage_rows<scalar_type, row_elems, key_tile, threads>(
            tiles.sK,
            [&](int row) { return tile_group + row < end_group; },
            [&](int row) {
                const int group = tile_group + row;
                return reinterpret_cast<const scalar_type*>(request.ptrs[group / groups_per_block] + key_group_offset) +
                    static_cast<std::int64_t>(group % groups_per_block) * index_head_dim;
            }
        );
        attn::cp_async_commit();
    };
    float* tile_scores_out = scores +
        (static_cast<std::int64_t>(tile_first - first_token) * index.rows + k) * max_groups;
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
                    group % groups_per_block * ratio;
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
            const float* head_scores = tiles.sS + token * index_heads * key_tile + column;
            float score = 0.0f;
            for (int h = 0; h < index_heads; ++h) {
                score += fmaxf(head_scores[h * key_tile], 0.0f);
            }
            tile_scores_out[static_cast<std::int64_t>(token) * index.rows * max_groups + group] = index_scale * score;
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
 * @brief One CTA per (input token of the chunk, index key row): selects the top key groups by score, the lower key
 * group first among equal scores, and the key group that contains the position of the input token, and writes them
 * in ascending order into the selection of the input token.
 *
 * The top-th largest score comes from four radix passes of 8 bits over the scores. Shared memory: the selection as a
 * bitmask of words words.
 */
template <typename scalar_type, int page_size>
__global__ void __launch_bounds__(select_threads) select_key_groups(
    const block_attention_params<scalar_type> index,
    const float* __restrict__ scores,
    int first_token,
    int max_groups,
    int ratio,
    int top,
    int words,
    std::int32_t* __restrict__ groups,
    std::int32_t* __restrict__ counts
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ std::uint32_t bits[];
    __shared__ std::uint32_t histogram[256];
    __shared__ std::uint32_t prefix;
    __shared__ int remaining;
    __shared__ int warp_sums[select_threads / 32];
    const int tid = threadIdx.x;
    const int local = blockIdx.x / index.rows;
    const int k = blockIdx.x % index.rows;
    const int token = first_token + local;
    if (token >= index.request_offsets[index.requests]) {
        return;
    }
    const int r = find_request(index.request_offsets, index.requests, token);
    const request_blocks request = find_request_blocks<scalar_type, page_size>(index, r, k);
    const std::int64_t position = request.first_position + (token - request.first_token);
    const int last_key = key_at<page_size>(request, position);
    const int complete = (last_key + 1) / ratio;
    const float* row_scores = scores + (static_cast<std::int64_t>(local) * index.rows + k) * max_groups;
    for (int w = tid; w < words; w += select_threads) {
        bits[w] = 0;
    }
    if (tid == 0) {
        prefix = 0;
        remaining = top;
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
            if ((key & high_mask) == prefix) {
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
        ties += score_key(row_scores[group]) == threshold;
    }
    int tie_rank = block_exclusive_sum(ties, warp_sums);
    for (int group = first; group < end; ++group) {
        const std::uint32_t key = score_key(row_scores[group]);
        bool chosen = key > threshold;
        if (key == threshold) {
            chosen = tie_rank < remaining;
            ++tie_rank;
        }
        if (chosen && top > 0) {
            atomicOr(&bits[group / 32], 1u << (group % 32));
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int containing = last_key / ratio;
        bits[containing / 32] |= 1u << (containing % 32);
    }
    __syncthreads();
    const int word_chunk = (words + select_threads - 1) / select_threads;
    const int first_word = tid * word_chunk;
    const int end_word = min(first_word + word_chunk, words);
    int selected = 0;
    for (int w = first_word; w < end_word; ++w) {
        selected += __popc(bits[w]);
    }
    int at = block_exclusive_sum(selected, warp_sums);
    const std::int64_t list = static_cast<std::int64_t>(token) * index.rows + k;
    std::int32_t* list_groups = groups + list * (top + 1);
    for (int w = first_word; w < end_word; ++w) {
        std::uint32_t word = bits[w];
        while (word != 0) {
            const int bit = __ffs(word) - 1;
            list_groups[at++] = w * 32 + bit;
            word &= word - 1;
        }
    }
    if (tid == select_threads - 1) {
        counts[list] = at;
    }
}

}  // namespace kernel

namespace {

using kernel::block_attention_params;

/*!
 * @brief The tensors of one call, checked, and the scalars that the kernels take.
 */
struct block_attention_call {
    at::Tensor q;
    at::Tensor o;
    at::Tensor request_offsets;
    at::Tensor request_rope_positions;
    at::Tensor block_ptrs;
    at::Tensor block_rope_positions;
    at::Tensor sequence_offsets;
    at::Tensor rope_turns;
    at::Tensor k_norm_weight;
    at::Tensor mass_weights;
    at::Tensor mass;
    at::Tensor mass_norm;
    at::Tensor mass_offsets;
    at::Tensor counters;
    std::int64_t key_offset;
    std::int64_t value_offset;
    std::int64_t requests;
    std::int64_t n_q_heads;
    std::int64_t n_kv_heads;
    std::int64_t head_dim;
    std::int64_t page_size;
    std::int64_t rows;
    std::int64_t window;
    double scale;
    std::int64_t draft_slots;
    std::int64_t mass_head_offset;
    std::int64_t mass_column_stride;

    template <typename scalar_type> block_attention_params<scalar_type> params() const {
        auto data = [](const at::Tensor& t) { return t.defined() ? t.data_ptr() : nullptr; };
        const bool shared_block = this->rows == 1 && this->n_kv_heads > 1;
        return block_attention_params<scalar_type>{
            static_cast<const scalar_type*>(data(this->q)),
            static_cast<scalar_type*>(data(this->o)),
            static_cast<const std::int32_t*>(data(this->request_offsets)),
            static_cast<const std::int64_t*>(data(this->request_rope_positions)),
            static_cast<const std::int64_t*>(data(this->block_ptrs)),
            static_cast<const std::int32_t*>(data(this->block_rope_positions)),
            static_cast<const std::int32_t*>(data(this->sequence_offsets)),
            static_cast<const std::uint64_t*>(data(this->rope_turns)),
            static_cast<const float*>(data(this->k_norm_weight)),
            this->key_offset,
            this->value_offset,
            static_cast<int>(this->requests),
            static_cast<int>(this->n_q_heads),
            static_cast<int>(this->n_kv_heads),
            static_cast<int>(this->head_dim),
            static_cast<int>(this->n_q_heads / this->n_kv_heads),
            static_cast<int>(this->rows),
            static_cast<int>(shared_block ? this->n_kv_heads * this->head_dim : this->head_dim),
            static_cast<int>(shared_block ? this->head_dim : 0),
            static_cast<int>(this->window),
            static_cast<float>(this->scale),
            static_cast<const float*>(data(this->mass_weights)),
            static_cast<float*>(data(this->mass)),
            static_cast<float*>(data(this->mass_norm)),
            static_cast<const std::int64_t*>(data(this->mass_offsets)),
            static_cast<int>(this->draft_slots),
            static_cast<int>(this->mass_head_offset),
            static_cast<int>(this->mass_column_stride),
        };
    }
};

bool on_cuda(const at::Tensor& t) {
    return t.is_cuda();
}

bool contiguous_of(const at::Tensor& t, at::ScalarType dtype, std::int64_t dims) {
    return t.scalar_type() == dtype && t.dim() == dims && t.is_contiguous();
}

/*!
 * @brief Checks the arguments that every attention op shares, with rows rows of sequence_offsets and
 * request_rope_positions given as 2-D tensors.
 */
block_attention_call make_call(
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
    std::int64_t max_context_window,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling,
    double scale,
    std::int64_t window
) {
    TORCH_CHECK(
        on_cuda(q) && on_cuda(request_offsets) && on_cuda(request_rope_positions) && on_cuda(sequence_block_ptrs) &&
            on_cuda(sequence_rope_positions) && on_cuda(sequence_offsets),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {q, request_offsets, request_rope_positions, sequence_block_ptrs, sequence_rope_positions, sequence_offsets}
    );
    TORCH_CHECK(
        (q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16) && q.dim() == 3 && q.is_contiguous(),
        op,
        ": q must be contiguous float16 or bfloat16 [input tokens, local query heads, head_dim]"
    );
    TORCH_CHECK(
        contiguous_of(request_offsets, at::kInt, 1) && request_offsets.size(0) >= 1,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t rows = sequence_offsets.size(0);
    TORCH_CHECK(
        contiguous_of(sequence_offsets, at::kInt, 2) && sequence_offsets.size(1) == requests + 1 && rows >= 1,
        op,
        ": sequence_offsets must be contiguous int32 [rows, max_running_requests + 1]"
    );
    TORCH_CHECK(
        contiguous_of(request_rope_positions, at::kLong, 2) && request_rope_positions.size(0) == rows &&
            request_rope_positions.size(1) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [rows, max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1) && contiguous_of(sequence_rope_positions, at::kInt, 1) &&
            sequence_rope_positions.size(0) == sequence_block_ptrs.size(0),
        op,
        ": sequence_block_ptrs and sequence_rope_positions must be contiguous int64 and int32 [sequence blocks]"
    );
    const std::int64_t head_dim = q.size(2);
    const std::int64_t n_q_heads = q.size(1);
    TORCH_CHECK(
        n_kv_heads >= 1 && n_q_heads % n_kv_heads == 0 && n_q_heads / n_kv_heads <= kernel::max_query_heads_per_kv_head,
        op,
        ": the local query heads must be a multiple of the local KV heads, at most 16 per KV head"
    );
    TORCH_CHECK(page_size == 16 || page_size == 32, op, ": page_size must be 16 or 32");
    TORCH_CHECK(
        head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512,
        op,
        ": head_dim must be 64, 128, 256 or 512"
    );
    TORCH_CHECK(key_offset >= 0 && value_offset >= 0, op, ": the offsets in a block must not be negative");
    TORCH_CHECK(
        q.size(0) <= int32_max && sequence_block_ptrs.size(0) <= int32_max && requests <= int32_max,
        op,
        ": the input tokens, sequence blocks and requests must each fit a 32-bit index"
    );

    block_attention_call call;
    call.q = q;
    call.o = at::empty_like(q);
    call.request_offsets = request_offsets;
    call.request_rope_positions = request_rope_positions;
    call.block_ptrs = sequence_block_ptrs;
    call.block_rope_positions = sequence_rope_positions;
    call.sequence_offsets = sequence_offsets;
    TORCH_CHECK(
        max_context_window >= 1 && max_context_window <= int32_max,
        op,
        ": max_context_window must be positive and fit a 32-bit index"
    );
    const rope_parameters rope{theta, partial_rotary_factor, llama3_scaling};
    call.rope_turns = rope_turns_per_position(rope, head_dim, q.device());
    call.key_offset = key_offset;
    call.value_offset = value_offset;
    call.requests = requests;
    call.n_q_heads = n_q_heads;
    call.n_kv_heads = n_kv_heads;
    call.head_dim = head_dim;
    call.page_size = page_size;
    call.rows = rows;
    call.window = window;
    call.scale = scale;
    call.draft_slots = 0;
    call.mass_head_offset = 0;
    call.mass_column_stride = 0;
    return call;
}

void attach_mass(
    const char* op,
    block_attention_call& call,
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
        contiguous_of(request_mass_weights, at::kFloat, 1) && request_mass_weights.size(0) == call.q.size(0),
        op,
        ": request_mass_weights must be contiguous fp32 [input tokens]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_mass_offsets, at::kLong, 2) && sequence_mass_offsets.size(0) == call.rows &&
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
    const std::int64_t group = call.n_q_heads / call.n_kv_heads;
    TORCH_CHECK(draft_slots >= 1, op, ": draft_slots must be at least 1");
    TORCH_CHECK(
        mass_head_offset >= 0 && mass_head_offset + group <= mass_column_stride,
        op,
        ": the query heads of a KV head must lie in a mass column"
    );
    call.mass_weights = request_mass_weights;
    call.mass = sequence_mass;
    call.mass_norm = sequence_mass_norm;
    call.mass_offsets = sequence_mass_offsets;
    call.draft_slots = draft_slots;
    call.mass_head_offset = mass_head_offset;
    call.mass_column_stride = mass_column_stride;
    call.counters = counters;
}

constexpr int max_splits = 64;

/*!
 * @brief Queues the attention of a call: attend with the splits that fill the resident CTAs of the device, and
 * combine_splits when there are several.
 */
template <typename scalar_type, bool bf16, int page_size, int head_dim, int row_blocks, bool selected>
void launch_attention(
    const block_attention_call& call,
    const kernel::key_group_selection& selection,
    std::int64_t tokens_per_tile,
    cudaStream_t stream
) {
    constexpr int nwarps = kernel::attention_warps;
    constexpr int rows = kernel::attention_tiles<scalar_type, head_dim, row_blocks>::rows;
    constexpr std::size_t smem = kernel::attention_tiles<scalar_type, head_dim, row_blocks>::bytes();
    const auto attention_kernel = kernel::attend<scalar_type, page_size, head_dim, bf16, nwarps, row_blocks, selected>;
    TORCH_CHECK(
        fits_shared_memory(smem),
        "attention: the tiles of page size ",
        page_size,
        " and head dim ",
        head_dim,
        " exceed the shared memory of the device"
    );
    static std::unordered_map<c10::DeviceIndex, std::int64_t> device_resident_ctas;
    static std::mutex device_resident_ctas_mutex;
    std::int64_t resident = 0;
    {
        const std::lock_guard lock(device_resident_ctas_mutex);
        const auto [entry, inserted] = device_resident_ctas.try_emplace(at::cuda::current_device());
        if (inserted) {
            allow_shared_memory(attention_kernel, smem);
            int per_sm = 0;
            C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, attention_kernel, nwarps * 32, smem));
            entry->second = static_cast<std::int64_t>(per_sm) * sm_count();
        }
        resident = entry->second;
    }
    const std::int64_t tiles = call.q.size(0) / tokens_per_tile + call.requests;
    const std::int64_t base_ctas = tiles * call.n_kv_heads;
    const std::int64_t splits = std::clamp<std::int64_t>(
        resident / std::max<std::int64_t>(base_ctas, 1),
        1,
        max_splits
    );
    TORCH_CHECK(base_ctas * splits <= int32_max, "attention: the grid must fit a 32-bit index");
    std::int32_t* counters = call.counters.defined() ? call.counters.data_ptr<std::int32_t>() : nullptr;
    const auto p = call.params<scalar_type>();
    allow_shared_memory(attention_kernel, smem);
    if (splits == 1) {
        launch_dependent(
            attention_kernel,
            static_cast<int>(base_ctas),
            nwarps * 32,
            smem,
            stream,
            p,
            selection,
            static_cast<int>(tokens_per_tile),
            1,
            counters,
            static_cast<float*>(nullptr),
            static_cast<float*>(nullptr),
            static_cast<float*>(nullptr)
        );
        return;
    }
    const auto options = call.q.options().dtype(at::kFloat);
    at::Tensor o_partial = at::empty({base_ctas * splits * rows, call.head_dim}, options);
    at::Tensor m_partial = at::empty({base_ctas * splits * rows}, options);
    at::Tensor l_partial = at::empty({base_ctas * splits * rows}, options);
    launch_dependent(
        attention_kernel,
        static_cast<int>(base_ctas * splits),
        nwarps * 32,
        smem,
        stream,
        p,
        selection,
        static_cast<int>(tokens_per_tile),
        static_cast<int>(splits),
        counters,
        o_partial.data_ptr<float>(),
        m_partial.data_ptr<float>(),
        l_partial.data_ptr<float>()
    );
    launch_dependent(
        kernel::combine_splits<scalar_type>,
        static_cast<int>(base_ctas),
        attn::cta_threads,
        0,
        stream,
        p,
        static_cast<int>(tokens_per_tile),
        rows,
        static_cast<int>(splits),
        static_cast<const float*>(o_partial.data_ptr<float>()),
        static_cast<const float*>(m_partial.data_ptr<float>()),
        static_cast<const float*>(l_partial.data_ptr<float>())
    );
}

void run(const block_attention_call& call) {
    if (call.requests == 0 || call.q.size(0) == 0) {
        return;
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dispatch<reduced_floating_dtypes, attn::supported_page_dims, attn::supported_head_dims>(
        "attention",
        {call.q.scalar_type(), call.page_size, call.head_dim},
        [&](auto dtype_tag, auto page_tag, auto head_tag) {
            using scalar_type = typename decltype(dtype_tag)::type;
            constexpr bool bf16 = std::is_same_v<scalar_type, at::BFloat16>;
            constexpr int page_size = decltype(page_tag)::value;
            constexpr int head_dim = decltype(head_tag)::value;
            constexpr int row_blocks = kernel::attention_row_blocks(head_dim);
            const std::int64_t group = call.n_q_heads / call.n_kv_heads;
            launch_attention<scalar_type, bf16, page_size, head_dim, row_blocks, false>(
                call,
                kernel::key_group_selection{nullptr, nullptr, 0, 1},
                std::max<std::int64_t>(1, 16 * row_blocks / group),
                stream
            );
        }
    );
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
    block_attention_call call = make_call(
        "gqa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0,
        key_offset,
        value_offset,
        max_context_window,
        theta,
        partial_rotary_factor,
        llama3_scaling,
        scale,
        0
    );
    if (k_norm_weight.has_value()) {
        TORCH_CHECK(
            on_cuda(*k_norm_weight) && contiguous_of(*k_norm_weight, at::kFloat, 1) &&
                k_norm_weight->size(0) == call.head_dim,
            "gqa: k_norm_weight must be contiguous fp32 [head_dim] on CUDA"
        );
        call.k_norm_weight = *k_norm_weight;
    }
    attach_mass(
        "gqa",
        call,
        request_mass_weights,
        sequence_mass_offsets,
        draft_slots,
        mass_head_offset,
        mass_column_stride,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    run(call);
    return call.o;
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
    const block_attention_call call = make_call(
        "draft_gqa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0,
        key_offset,
        value_offset,
        max_context_window,
        theta,
        partial_rotary_factor,
        llama3_scaling,
        scale,
        0
    );
    run(call);
    return call.o;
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
    TORCH_CHECK(
        request_rope_positions.dim() == 1 && sequence_offsets.dim() == 1,
        "swa: request_rope_positions and sequence_offsets must be the 1-D rows of the layout"
    );
    const block_attention_call call = make_call(
        "swa",
        q,
        request_offsets,
        request_rope_positions.unsqueeze(0),
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets.unsqueeze(0),
        page_size,
        local_kv_heads,
        key_offset,
        value_offset,
        max_context_window,
        theta,
        partial_rotary_factor,
        llama3_scaling,
        scale,
        window
    );
    run(call);
    return call.o;
}

void write_key_groups(
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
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
        on_cuda(request_offsets) && on_cuda(request_rope_positions) && on_cuda(sequence_block_ptrs) &&
            on_cuda(sequence_rope_positions) && on_cuda(sequence_offsets) && on_cuda(norm_weight),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {request_offsets,
         request_rope_positions,
         sequence_block_ptrs,
         sequence_rope_positions,
         sequence_offsets,
         norm_weight}
    );
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, op, ": dtype must be float16 or bfloat16");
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
        contiguous_of(request_rope_positions, at::kLong, 2) && request_rope_positions.size(0) == rows &&
            request_rope_positions.size(1) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [rows, max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1) && contiguous_of(sequence_rope_positions, at::kInt, 1) &&
            sequence_rope_positions.size(0) == sequence_block_ptrs.size(0),
        op,
        ": sequence_block_ptrs and sequence_rope_positions must be contiguous int64 and int32 [sequence blocks]"
    );
    const std::int64_t dim = norm_weight.dim() == 1 ? norm_weight.size(0) : 0;
    TORCH_CHECK(
        contiguous_of(norm_weight, at::kFloat, 1) && dim >= 1 && dim <= 1024 && (dim & (dim - 1)) == 0,
        op,
        ": norm_weight must be contiguous fp32 [index_head_dim], a power of two up to 1024"
    );
    TORCH_CHECK(ratio >= 1 && page_size % ratio == 0, op, ": ratio must divide page_size");
    TORCH_CHECK(index_key_offset >= 0 && key_group_offset >= 0, op, ": the offsets must not be negative");
    if (requests == 0) {
        return;
    }
    dispatch<reduced_floating_dtypes>(op, {dtype}, [&](auto dtype_tag) {
        using scalar_type = typename decltype(dtype_tag)::type;
        launch_dependent(
            kernel::write_key_groups<scalar_type>,
            sm_count() * 8,
            static_cast<int>(dim),
            static_cast<std::size_t>(dim) * sizeof(float),
            at::cuda::getCurrentCUDAStream(),
            request_offsets.data_ptr<std::int32_t>(),
            request_rope_positions.data_ptr<std::int64_t>(),
            sequence_block_ptrs.data_ptr<std::int64_t>(),
            sequence_rope_positions.data_ptr<std::int32_t>(),
            sequence_offsets.data_ptr<std::int32_t>(),
            static_cast<int>(requests),
            static_cast<int>(rows),
            static_cast<int>(ratio),
            index_key_offset,
            key_group_offset,
            norm_weight.data_ptr<float>(),
            static_cast<float>(eps)
        );
    });
}

namespace {

/*!
 * @brief Selects the key groups of every input token and KV head of a qsa call, and attends them.
 */
at::Tensor run_selected(
    const char* op,
    const block_attention_call& call,
    const at::Tensor& index_queries,
    const at::Tensor& index_sequence_offsets,
    std::int64_t key_group_offset,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window,
    double index_theta,
    double index_partial_rotary_factor,
    double index_scale
) {
    TORCH_CHECK(on_cuda(index_queries) && on_cuda(index_sequence_offsets), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {index_queries, index_sequence_offsets});
    TORCH_CHECK(
        index_queries.scalar_type() == call.q.scalar_type() && index_queries.dim() == 3 &&
            index_queries.is_contiguous() && index_queries.size(0) == call.q.size(0),
        op,
        ": index_queries must be contiguous [input tokens, index heads, index_head_dim] in the dtype of q"
    );
    const std::int64_t index_heads = index_queries.size(1);
    const std::int64_t dim = index_queries.size(2);
    TORCH_CHECK(
        index_heads >= 1 && index_heads <= kernel::max_index_heads,
        op,
        ": index_queries must have 1 to ",
        kernel::max_index_heads,
        " heads"
    );
    TORCH_CHECK(
        index_sequence_offsets.sizes() == call.sequence_offsets.sizes() &&
            contiguous_of(index_sequence_offsets, at::kInt, 2),
        op,
        ": index_sequence_offsets must be contiguous int32 shaped as sequence_offsets"
    );
    TORCH_CHECK(ratio >= 1 && call.page_size % ratio == 0, op, ": ratio must divide page_size");
    TORCH_CHECK(top_key_groups >= 0 && top_key_groups < int32_max, op, ": top_key_groups must not be negative");
    TORCH_CHECK(key_group_offset >= 0, op, ": key_group_offset must not be negative");
    TORCH_CHECK(index_scale >= 0.0, op, ": index_scale must not be negative");
    TORCH_CHECK(max_context_window >= 1, op, ": max_context_window must be positive");

    const std::int64_t tokens = call.q.size(0);
    if (call.requests == 0 || tokens == 0) {
        return call.o;
    }
    const std::int64_t rows = call.rows;
    const std::int64_t max_groups = max_context_window / ratio + 1;
    const std::int64_t words = max_groups / 32 + 1;
    const std::int64_t width = top_key_groups + 1;
    TORCH_CHECK(
        fits_shared_memory(static_cast<std::size_t>(words) * sizeof(std::uint32_t)),
        op,
        ": the selection bitmask of max_context_window / ratio key groups must fit in shared memory"
    );
    const auto int_options = call.q.options().dtype(at::kInt);
    at::Tensor groups = at::empty({tokens, rows, width}, int_options);
    at::Tensor counts = at::empty({tokens, rows}, int_options);
    constexpr std::int64_t score_budget = std::int64_t{1} << 26;
    const std::int64_t chunk_tokens = std::clamp<std::int64_t>(score_budget / (rows * max_groups), 1, tokens);
    at::Tensor scores = at::empty({chunk_tokens, rows, max_groups}, call.q.options().dtype(at::kFloat));
    const at::Tensor index_turns = rope_turns_per_position(
        rope_parameters{index_theta, index_partial_rotary_factor, std::nullopt},
        dim,
        call.q.device()
    );
    block_attention_call index_call = call;
    index_call.sequence_offsets = index_sequence_offsets;
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const kernel::key_group_selection selection{
        groups.data_ptr<std::int32_t>(),
        counts.data_ptr<std::int32_t>(),
        static_cast<int>(width),
        static_cast<int>(ratio),
    };
    const std::int64_t tokens_per_tile = kernel::score_rows / index_heads;
    const std::int64_t slices = (max_groups + kernel::score_groups_per_slice - 1) / kernel::score_groups_per_slice;
    dispatch<reduced_floating_dtypes>(op, {call.q.scalar_type()}, [&](auto dtype_tag) {
        using scalar_type = typename decltype(dtype_tag)::type;
        constexpr bool bf16 = std::is_same_v<scalar_type, at::BFloat16>;
        const auto index_params = index_call.params<scalar_type>();
        dispatch<attn::supported_page_dims, attn::supported_index_head_dims>(
            op,
            {call.page_size, dim},
            [&](auto page_tag, auto dim_tag) {
                constexpr int page_size = decltype(page_tag)::value;
                constexpr int index_head_dim = decltype(dim_tag)::value;
                const auto score_kernel = kernel::score_key_groups<scalar_type, page_size, index_head_dim, bf16>;
                constexpr std::size_t score_smem = kernel::score_tiles<scalar_type, index_head_dim>::bytes();
                TORCH_CHECK(
                    fits_shared_memory(score_smem),
                    op,
                    ": the score tiles exceed the shared memory of the device"
                );
                allow_shared_memory(score_kernel, score_smem);
                const auto select_kernel = kernel::select_key_groups<scalar_type, page_size>;
                const std::size_t select_smem = static_cast<std::size_t>(words) * sizeof(std::uint32_t);
                allow_shared_memory(select_kernel, select_smem);
                for (std::int64_t first = 0; first < tokens; first += chunk_tokens) {
                    const std::int64_t chunk = std::min(chunk_tokens, tokens - first);
                    const std::int64_t score_tiles = chunk / tokens_per_tile + call.requests;
                    TORCH_CHECK(chunk * rows <= int32_max, op, ": the selection grid must fit a 32-bit index");
                    TORCH_CHECK(
                        score_tiles * rows * slices <= int32_max,
                        op,
                        ": the score grid must fit a 32-bit index"
                    );
                    launch_dependent(
                        score_kernel,
                        static_cast<int>(score_tiles * rows * slices),
                        kernel::score_warps * 32,
                        score_smem,
                        stream,
                        index_params,
                        index_queries.data_ptr<scalar_type>(),
                        static_cast<int>(index_heads),
                        static_cast<const std::uint64_t*>(index_turns.data_ptr()),
                        static_cast<float>(index_scale),
                        key_group_offset,
                        static_cast<int>(ratio),
                        static_cast<int>(first),
                        static_cast<int>(first + chunk),
                        static_cast<int>(max_groups),
                        static_cast<int>(slices),
                        scores.data_ptr<float>()
                    );
                    launch_dependent(
                        select_kernel,
                        static_cast<int>(chunk * rows),
                        kernel::select_threads,
                        select_smem,
                        stream,
                        index_params,
                        scores.data_ptr<float>(),
                        static_cast<int>(first),
                        static_cast<int>(max_groups),
                        static_cast<int>(ratio),
                        static_cast<int>(top_key_groups),
                        static_cast<int>(words),
                        groups.data_ptr<std::int32_t>(),
                        counts.data_ptr<std::int32_t>()
                    );
                }
            }
        );
        dispatch<attn::supported_page_dims, attn::supported_head_dims>(
            op,
            {call.page_size, call.head_dim},
            [&](auto page_tag, auto head_tag) {
                constexpr int page_size = decltype(page_tag)::value;
                constexpr int head_dim = decltype(head_tag)::value;
                launch_attention<scalar_type, bf16, page_size, head_dim, 1, true>(call, selection, 1, stream);
            }
        );
    });
    return call.o;
}

}  // namespace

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
    block_attention_call call = make_call(
        "qsa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0,
        key_offset,
        value_offset,
        max_context_window,
        theta,
        partial_rotary_factor,
        llama3_scaling,
        scale,
        0
    );
    attach_mass(
        "qsa",
        call,
        request_mass_weights,
        sequence_mass_offsets,
        draft_slots,
        mass_head_offset,
        mass_column_stride,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    return run_selected(
        "qsa",
        call,
        index_queries,
        index_sequence_offsets,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_theta,
        index_partial_rotary_factor,
        index_scale
    );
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
    const block_attention_call call = make_call(
        "draft_qsa",
        q,
        request_offsets,
        request_rope_positions,
        sequence_block_ptrs,
        sequence_rope_positions,
        sequence_offsets,
        page_size,
        sequence_offsets.dim() == 2 ? sequence_offsets.size(0) : 0,
        key_offset,
        value_offset,
        max_context_window,
        theta,
        partial_rotary_factor,
        llama3_scaling,
        scale,
        0
    );
    return run_selected(
        "draft_qsa",
        call,
        index_queries,
        index_sequence_offsets,
        key_group_offset,
        ratio,
        top_key_groups,
        max_context_window,
        index_theta,
        index_partial_rotary_factor,
        index_scale
    );
}

}  // namespace pulsarlm::ops::cuda::attention
