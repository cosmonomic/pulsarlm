#include "pulsarlm/ops/cuda/attention.hpp"

#include "pulsarlm/ops/cuda/block_attention.cuh"
#include "pulsarlm/ops/cuda/attn_common.cuh"
#include "pulsarlm/ops/cuda/attn_tiles.cuh"
#include "pulsarlm/ops/cuda/attn_tuning.hpp"
#include "pulsarlm/ops/cuda/dependent_launch.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/rope_tables.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace pulsarlm::ops::cuda::attention {
namespace kernel {

constexpr int decode_key_tile(int head_dim) {
    return 4096 / head_dim > 16 ? 4096 / head_dim : 16;
}

constexpr int decode_tiles_per_page(int page_size, int head_dim) {
    return page_size > decode_key_tile(head_dim) ? page_size / decode_key_tile(head_dim) : 1;
}

template <typename scalar_t, int head_dim, int nwarps> struct decode_tiles {
    static constexpr int key_tile = decode_key_tile(head_dim);
    static constexpr int qkt_parts = attn::qkt_parts<key_tile, nwarps>();
    static constexpr int tile_elems = key_tile * head_dim;

    scalar_t* sQ;  // [16, head_dim]
    scalar_t* ring;  // [2][K, V][key_tile, head_dim]
    scalar_t* sP;  // [16, key_tile]
    float* sS;  // [qkt_parts][16, key_tile]
    float* Mrow;  // [16]
    float* Lrow;  // [16]
    float* row_rescale;  // [16]

    static constexpr std::size_t bytes() {
        return sizeof(scalar_t) * (16 * head_dim + 2 * 2 * tile_elems + 16 * key_tile) +
            sizeof(float) * (qkt_parts * 16 * key_tile + 3 * 16);
    }

    __device__ static decode_tiles carve(unsigned char* base) {
        decode_tiles tiles;
        tiles.sQ = reinterpret_cast<scalar_t*>(base);
        tiles.ring = tiles.sQ + 16 * head_dim;
        tiles.sP = tiles.ring + 2 * 2 * tile_elems;
        tiles.sS = reinterpret_cast<float*>(tiles.sP + 16 * key_tile);
        tiles.Mrow = tiles.sS + qkt_parts * 16 * key_tile;
        tiles.Lrow = tiles.Mrow + 16;
        tiles.row_rescale = tiles.Lrow + 16;
        return tiles;
    }

    __device__ scalar_t* keys(int slot) const {
        return this->ring + slot * 2 * tile_elems;
    }

    __device__ scalar_t* values(int slot) const {
        return this->ring + slot * 2 * tile_elems + tile_elems;
    }
};

template <typename scalar_t, int head_dim, int nwarps>
__device__ __forceinline__ void begin_group(
    const block_attention_params<scalar_t>& p,
    int token,
    std::int64_t position,
    int g,
    scalar_t* sQ,
    float* Mrow,
    float* Lrow
) {
    constexpr int half = head_dim / 2;
    for (int i = threadIdx.x; i < 16 * half; i += nwarps * 32) {
        const int row = i / half;
        const int pair = i % half;
        scalar_t lo = static_cast<scalar_t>(0);
        scalar_t hi = static_cast<scalar_t>(0);
        if (row < p.group) {
            rotate_query(p, token, g * p.group + row, position, pair, lo, hi);
        }
        sQ[attn::swizzled_offset<head_dim>(row, pair)] = lo;
        sQ[attn::swizzled_offset<head_dim>(row, pair + half)] = hi;
    }
    if (threadIdx.x < 16) {
        Mrow[threadIdx.x] = -CUDART_INF_F;
        Lrow[threadIdx.x] = 0.0f;
    }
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
};

/*!
 * @brief The keys of the selected key groups of an input token, in ascending order: listed key k is key
 * groups[k / ratio] × ratio + k % ratio.
 */
struct selected_keys {
    const std::int32_t* groups;
    int ratio;

    __device__ int operator()(int key) const {
        return this->groups[key / this->ratio] * this->ratio + key % this->ratio;
    }

    __device__ int segment_keys() const {
        return this->ratio;
    }
};

/*!
 * @brief The online softmax of one input token over the listed keys [first, key_count) in the key tiles [t_start,
 * t_end), where listed key k is key key_map(k) of request, and the mass of the input token in column on each block of
 * those tiles when weight is above 0. Every key_map.segment_keys() consecutive listed keys lie in one block.
 */
template <typename scalar_t, int page_size, int head_dim, bool bf16, int nwarps, typename key_map_type>
__device__ __forceinline__ void attend_key_tiles(
    const block_attention_params<scalar_t>& p,
    const request_blocks& request,
    const key_map_type& key_map,
    int key_count,
    int g,
    int first,
    float weight,
    int column,
    int t_start,
    int t_end,
    const decode_tiles<scalar_t, head_dim, nwarps>& tiles,
    float* out
) {
    using tiles_type = decode_tiles<scalar_t, head_dim, nwarps>;
    constexpr int key_tile = tiles_type::key_tile;
    constexpr int threads = nwarps * 32;
    constexpr int half = head_dim / 2;
    static_assert(sizeof(scalar_t) == 2, "the tile staging moves 8 elements at a time");
    constexpr int chunk_elems = 16 / sizeof(scalar_t);
    constexpr int pair_chunks = key_tile * half / chunk_elems;
    constexpr int row_lanes = threads / 16;
    static_assert(row_lanes <= 32 && key_tile % row_lanes == 0, "a row's lanes must share a warp and split the tile");
    constexpr int row_cols = key_tile / row_lanes;
    constexpr int page_keys = key_tile < page_size ? key_tile : page_size;

    scalar_t* sP = tiles.sP;
    float* sS = tiles.sS;
    float* Mrow = tiles.Mrow;
    float* Lrow = tiles.Lrow;
    float* row_rescale = tiles.row_rescale;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const bool keys_are_values = p.key_offset == p.value_offset;
    const int t_first = max(t_start, first / key_tile);
    const int t_last = min(t_end, (key_count + key_tile - 1) / key_tile);
    const bool measures_mass = p.mass != nullptr && weight > 0.0f;

    auto attended = [&](int key) { return key >= first && key < key_count; };
    auto stage = [&](std::int64_t offset, scalar_t* dst, int t) {
        if (t < t_last) {
            for (int c = tid; c < pair_chunks; c += threads) {
                const int off = c / (half / chunk_elems);
                const int d = (c % (half / chunk_elems)) * chunk_elems;
                const int key = t * key_tile + off;
                const bool copied = attended(key);
                const scalar_t* source = copied ? key_element<scalar_t, page_size>(p, request, offset, key_map(key), g)
                                                : reinterpret_cast<const scalar_t*>(p.rope_turns);
                const int bytes = copied ? 16 : 0;
                attn::cp_async_16(dst + attn::swizzled_offset<head_dim>(off, d), source + d, bytes);
                attn::cp_async_16(dst + attn::swizzled_offset<head_dim>(off, d + half), source + d + half, bytes);
            }
        }
        attn::cp_async_commit();
    };
    auto stage_keys = [&](int t) { stage(p.key_offset, tiles.keys((t - t_first) % 2), keys_are_values ? t_last : t); };
    auto stage_values = [&](int t) { stage(p.value_offset, tiles.values((t - t_first) % 2), t); };
    static_assert(threads % (half / chunk_elems) == 0, "every chunk of a thread must hold the same pairs");
    const int pair0 = (tid % (half / chunk_elems)) * chunk_elems;
    std::uint64_t turns[chunk_elems];
    float lo_weight[chunk_elems];
    float hi_weight[chunk_elems];
#pragma unroll
    for (int j = 0; j < chunk_elems; ++j) {
        turns[j] = p.rope_turns[pair0 + j];
        lo_weight[j] = p.k_norm_weight ? p.k_norm_weight[pair0 + j] : 1.0f;
        hi_weight[j] = p.k_norm_weight ? p.k_norm_weight[pair0 + j + half] : 1.0f;
    }
    auto rotate = [&](int t) {
        const int slot = (t - t_first) % 2;
        scalar_t* sK = tiles.keys(slot);
        const scalar_t* raw = keys_are_values ? tiles.values(slot) : sK;
        for (int c = tid; c < pair_chunks; c += threads) {
            const int off = c / (half / chunk_elems);
            const int key = t * key_tile + off;
            const int lo_at = attn::swizzled_offset<head_dim>(off, pair0);
            const int hi_at = attn::swizzled_offset<head_dim>(off, pair0 + half);
            alignas(16) scalar_t lo[chunk_elems];
            alignas(16) scalar_t hi[chunk_elems];
            *reinterpret_cast<uint4*>(lo) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(hi) = make_uint4(0, 0, 0, 0);
            if (attended(key)) {
                *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(raw + lo_at);
                *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(raw + hi_at);
                const int position = key_position<page_size>(request, key_map(key));
#pragma unroll
                for (int j = 0; j < chunk_elems; ++j) {
                    float cos_a, sin_a;
                    attn::rope_sincos_turns(position, turns[j], cos_a, sin_a);
                    const auto k = attn::rope_rotate<scalar_t>(
                        __fmul_rn(static_cast<float>(lo[j]), lo_weight[j]),
                        __fmul_rn(static_cast<float>(hi[j]), hi_weight[j]),
                        cos_a,
                        sin_a
                    );
                    lo[j] = k.lo;
                    hi[j] = k.hi;
                }
            }
            *reinterpret_cast<uint4*>(sK + lo_at) = *reinterpret_cast<const uint4*>(lo);
            *reinterpret_cast<uint4*>(sK + hi_at) = *reinterpret_cast<const uint4*>(hi);
        }
    };

    stage_keys(t_first);
    stage_values(t_first);
    stage_keys(t_first + 1);
    const int row = tid / row_lanes;
    const int row_lane = tid % row_lanes;
    int run_page = -1;
    float run_max = -CUDART_INF_F;
    auto flush_page = [&]() {
        if (run_page >= 0 && row_lane == 0 && row < p.group) {
            mass_entries(p, request, run_page, column)[row] = weight * run_max;
            if (row == 0) {
                *norm_entry(p, request, run_page, column) = weight;
            }
        }
    };
    for (int t = t_first; t < t_last; ++t) {
        const int slot = (t - t_first) % 2;
        const int tile_base = t * key_tile;
        attn::cp_async_wait<1>();
        rotate(t);
        __syncthreads();
        stage_values(t + 1);

        attn::tile_qkt_parts<scalar_t, key_tile, head_dim, bf16, nwarps>(tiles.sQ, tiles.keys(slot), sS, warp);
        __syncthreads();
        stage_keys(t + 2);

        float scores[row_cols];
        float tmax = -CUDART_INF_F;
#pragma unroll
        for (int j = 0; j < row_cols; ++j) {
            const int c = j * row_lanes + row_lane;
            float raw_score = 0.0f;
#pragma unroll
            for (int part = 0; part < tiles_type::qkt_parts; ++part) {
                raw_score += sS[(part * 16 + row) * key_tile + c];
            }
            scores[j] = attended(tile_base + c) ? p.scale * raw_score : -CUDART_INF_F;
            tmax = fmaxf(tmax, scores[j]);
        }
        if (measures_mass) {
            const int segment = min(page_keys, key_map.segment_keys());
            for (int k = 0; k < key_tile / segment; ++k) {
                float page_max = -CUDART_INF_F;
#pragma unroll
                for (int j = 0; j < row_cols; ++j) {
                    if ((j * row_lanes + row_lane) / segment == k) {
                        page_max = fmaxf(page_max, scores[j]);
                    }
                }
#pragma unroll
                for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
                    page_max = fmaxf(page_max, __shfl_xor_sync(0xffffffffu, page_max, lanes));
                }
                if (page_max > -CUDART_INF_F) {
                    const int page = key_map(tile_base + k * segment) / page_size;
                    if (page != run_page) {
                        flush_page();
                        run_page = page;
                        run_max = page_max;
                    } else {
                        run_max = fmaxf(run_max, page_max);
                    }
                }
            }
        }
#pragma unroll
        for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, lanes));
        }
        const float old_max = Mrow[row];
        const float new_max = fmaxf(old_max, tmax);
        float lsum = 0.0f;
#pragma unroll
        for (int j = 0; j < row_cols; ++j) {
            const int c = j * row_lanes + row_lane;
            const bool kept = scores[j] > -CUDART_INF_F;
            const float pw = kept ? __expf(scores[j] - new_max) : 0.0f;
            sP[row * key_tile + c] = static_cast<scalar_t>(pw);
            lsum += pw;
        }
#pragma unroll
        for (int lanes = row_lanes / 2; lanes > 0; lanes >>= 1) {
            lsum += __shfl_xor_sync(0xffffffffu, lsum, lanes);
        }
        if (row_lane == 0) {
            const float correction = __expf(old_max - new_max);
            row_rescale[row] = correction;
            Mrow[row] = new_max;
            Lrow[row] = Lrow[row] * correction + lsum;
        }
        __syncthreads();

        attn::tile_pv_registers<scalar_t, key_tile, head_dim, bf16, nwarps, true>(
            sP,
            tiles.values(slot),
            row_rescale,
            out,
            warp
        );
    }
    if (measures_mass) {
        flush_page();
    }
}

/*!
 * @brief Writes mass 0 and norm 0 for the blocks of request past its last key, in the column of its input token.
 */
template <typename scalar_t, int page_size>
__device__ __forceinline__ void
clear_unattended_blocks(const block_attention_params<scalar_t>& p, const request_blocks& request, int threads) {
    const int first_block = (request.key_count + page_size - 1) / page_size;
    const int entries = (request.blocks - first_block) * p.group;
    for (int i = threadIdx.x; i < entries; i += threads) {
        const int block = first_block + i / p.group;
        const int m = i % p.group;
        mass_entries(p, request, block, 0)[m] = 0.0f;
        if (m == 0) {
            *norm_entry(p, request, block, 0) = 0.0f;
        }
    }
}

template <typename scalar_t, int page_size>
__device__ __forceinline__ float
decode_mass_weight(const block_attention_params<scalar_t>& p, const request_blocks& request) {
    return p.mass ? p.mass_weights[request.first_token] : 0.0f;
}

template <typename scalar_t, int page_size, int head_dim, bool bf16, int nwarps>
__global__ void __launch_bounds__(nwarps * 32) decode(const block_attention_params<scalar_t> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int r = blockIdx.x / p.n_kv_heads;
    const int g = blockIdx.x % p.n_kv_heads;
    const request_blocks request = find_request_blocks<scalar_t, page_size>(p, r, g);
    if (request.tokens != 1) {
        return;
    }
    const int first = first_attended_key<scalar_t, page_size>(p, request, request.first_position);
    const float weight = decode_mass_weight<scalar_t, page_size>(p, request);

    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = decode_tiles<scalar_t, head_dim, nwarps>::carve(shared_memory);
    float out[attn::pv_slabs_per_warp<head_dim, nwarps>() * attn::pv_slab_accums] = {};
    begin_group<scalar_t, head_dim, nwarps>(
        p,
        request.first_token,
        request.first_position,
        g,
        tiles.sQ,
        tiles.Mrow,
        tiles.Lrow
    );
    __syncthreads();
    attend_key_tiles<scalar_t, page_size, head_dim, bf16, nwarps>(
        p,
        request,
        all_keys{},
        request.key_count,
        g,
        first,
        weight,
        0,
        0,
        std::numeric_limits<int>::max(),
        tiles,
        out
    );
    if (weight > 0.0f) {
        clear_unattended_blocks<scalar_t, page_size>(p, request, nwarps * 32);
    }

    const int gid = (threadIdx.x & 31) >> 2;
    const float inv_low = 1.0f / tiles.Lrow[gid];
    const float inv_high = 1.0f / tiles.Lrow[gid + 8];
    scalar_t* o_group = p.o + (static_cast<std::int64_t>(request.first_token) * p.n_q_heads + g * p.group) * head_dim;
    attn::for_each_pv_register<head_dim, nwarps>(out, threadIdx.x >> 5, [&](int row, int col, float value) {
        if (row < p.group) {
            o_group[row * head_dim + col] = static_cast<scalar_t>(value * (row < 8 ? inv_low : inv_high));
        }
    });
}

template <typename scalar_t, int page_size, int head_dim, bool bf16, int nwarps>
__global__ void __launch_bounds__(nwarps * 32) decode_split(
    const block_attention_params<scalar_t> p,
    float* __restrict__ o_partial,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    int splits
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int tid = threadIdx.x;
    const int split = blockIdx.x % splits;
    const int rg = blockIdx.x / splits;
    const int g = rg % p.n_kv_heads;
    const int r = rg / p.n_kv_heads;
    const request_blocks request = find_request_blocks<scalar_t, page_size>(p, r, g);
    if (request.tokens != 1) {
        return;
    }
    const int first = first_attended_key<scalar_t, page_size>(p, request, request.first_position);
    const float weight = decode_mass_weight<scalar_t, page_size>(p, request);

    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = decode_tiles<scalar_t, head_dim, nwarps>::carve(shared_memory);
    float out[attn::pv_slabs_per_warp<head_dim, nwarps>() * attn::pv_slab_accums] = {};
    begin_group<scalar_t, head_dim, nwarps>(
        p,
        request.first_token,
        request.first_position,
        g,
        tiles.sQ,
        tiles.Mrow,
        tiles.Lrow
    );
    __syncthreads();
    constexpr int tiles_per_page = decode_tiles_per_page(page_size, head_dim);
    constexpr int key_tile = decode_tiles<scalar_t, head_dim, nwarps>::key_tile;
    const int first_tile = first / key_tile / tiles_per_page * tiles_per_page;
    const int attended_tiles = request.key_count == 0 ? 0 : (request.key_count - 1) / key_tile + 1 - first_tile;
    const int tiles_per_split = ((attended_tiles + splits - 1) / splits + tiles_per_page - 1) / tiles_per_page *
        tiles_per_page;
    const int t_start = first_tile + split * tiles_per_split;
    attend_key_tiles<scalar_t, page_size, head_dim, bf16, nwarps>(
        p,
        request,
        all_keys{},
        request.key_count,
        g,
        first,
        weight,
        0,
        t_start,
        t_start + tiles_per_split,
        tiles,
        out
    );
    if (weight > 0.0f && split == 0) {
        clear_unattended_blocks<scalar_t, page_size>(p, request, nwarps * 32);
    }
    __syncthreads();

    const std::int64_t base = (static_cast<std::int64_t>(rg) * splits + split) * p.group;
    if (tid < p.group) {
        m_partial[base + tid] = tiles.Mrow[tid];
        l_partial[base + tid] = tiles.Lrow[tid];
    }
    float* o_slice = o_partial + base * head_dim;
    attn::for_each_pv_register<head_dim, nwarps>(out, tid >> 5, [&](int row, int col, float value) {
        if (row < p.group) {
            o_slice[row * head_dim + col] = value;
        }
    });
}

template <typename scalar_t, int page_size>
__global__ void decode_combine(
    const block_attention_params<scalar_t> p,
    const float* __restrict__ o_partial,
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    int splits
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    constexpr int threads = attn::cta_threads;
    extern __shared__ float combine_shared[];
    float* scratch = combine_shared;
    float* weight = combine_shared + threads;
    const int tid = threadIdx.x;
    const int h = blockIdx.x % p.n_q_heads;
    const int r = blockIdx.x / p.n_q_heads;
    if (p.request_offsets[r + 1] - p.request_offsets[r] != 1) {
        return;
    }
    const int group = p.group;
    const int m = h % group;
    const std::int64_t row = (static_cast<std::int64_t>(r) * p.n_kv_heads + h / group) * splits * group + m;
    const float* mp = m_partial + row;
    const float* lp = l_partial + row;
    const float* op = o_partial + row * p.head_dim;

    float local_max = -CUDART_INF_F;
    for (int i = tid; i < splits; i += threads) {
        local_max = fmaxf(local_max, mp[i * group]);
    }
    const float block_max = attn::block_reduce_max<threads>(scratch, tid, local_max);
    float local_l = 0.0f;
    for (int i = tid; i < splits; i += threads) {
        const float mi = mp[i * group];
        weight[i] = mi > -CUDART_INF_F ? __expf(mi - block_max) : 0.0f;
        local_l += lp[i * group] * weight[i];
    }
    const float l = attn::block_reduce_sum<threads>(scratch, tid, local_l);
    const bool empty = l == 0.0f || !isfinite(block_max);
    const float inv_l = empty ? 0.0f : 1.0f / l;

    scalar_t* o_row = p.o + (static_cast<std::int64_t>(p.request_offsets[r]) * p.n_q_heads + h) * p.head_dim;
    const std::int64_t split_stride = static_cast<std::int64_t>(group) * p.head_dim;
    for (int d = tid; d < p.head_dim; d += threads) {
        float acc = 0.0f;
        if (!empty) {
            for (int i = 0; i < splits; ++i) {
                acc += op[i * split_stride + d] * weight[i];
            }
        }
        o_row[d] = static_cast<scalar_t>(acc * inv_l);
    }
}

/*!
 * @return The 16-row MMA blocks of one query tile of the prefill kernel. More rows rotate each key tile for more
 * queries, and fewer rows keep the output accumulators of the larger head dims in registers.
 */
constexpr int prefill_row_blocks(int head_dim) {
    return head_dim <= 128 ? 4 : head_dim <= 256 ? 2 : 1;
}

/*!
 * @return The factor of the tuned prefill warps for one query tile. Only head dims up to 128 gain from more warps per
 * tile, because their output accumulators then fit the registers at full occupancy.
 */
constexpr int prefill_warp_factor(int head_dim) {
    return head_dim <= 128 ? 4 : 1;
}

template <typename scalar_t, int page_size, int head_dim, int key_pages> constexpr std::size_t prefill_tile_bytes() {
    constexpr std::size_t key_tile = static_cast<std::size_t>(page_size) * key_pages;
    constexpr std::size_t rows = 16 * prefill_row_blocks(head_dim);
    return sizeof(scalar_t) * (rows * head_dim + 2 * key_tile * head_dim + rows * key_tile) +
        sizeof(float) * rows * (key_tile + 1);
}

/*!
 * @brief Sets r and first_row to the request and the first input token of query tile tile, where the query tiles
 * are the groups of rows input tokens of the requests with at least 2 input tokens, in request order. Returns false
 * past the last query tile.
 */
template <typename scalar_t>
__device__ __forceinline__ bool
find_query_tile(const block_attention_params<scalar_t>& p, int rows, int tile, int& r, int& first_row) {
    for (r = 0; r < p.requests; ++r) {
        const int tokens = p.request_offsets[r + 1] - p.request_offsets[r];
        const int tiles = tokens >= 2 ? (tokens + rows - 1) / rows : 0;
        if (tile < tiles) {
            first_row = tile * rows;
            return true;
        }
        tile -= tiles;
    }
    return false;
}

template <typename scalar_t, int page_size, int head_dim, bool bf16, int nwarps, int key_pages, int ctas_per_sm>
__global__ void __launch_bounds__(nwarps * 32, ctas_per_sm) prefill(const block_attention_params<scalar_t> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    constexpr int key_tile = page_size * key_pages;
    constexpr int score_stride = key_tile + 1;
    constexpr int row_blocks = prefill_row_blocks(head_dim);
    constexpr int rows = 16 * row_blocks;
    constexpr int sweep_lanes = 4;
    constexpr int sweep_cols = key_tile / sweep_lanes;
    constexpr int threads = nwarps * 32;
    constexpr int sweep_rows = threads / sweep_lanes;
    static_assert(rows % 8 == 0 && threads % 32 == 0, "the sweep groups of a warp must lie in one pass");
    static_assert(key_tile % sweep_lanes == 0, "key tile must split over a group");
    constexpr int half = head_dim / 2;
    static_assert(sizeof(scalar_t) == 2, "the tile staging copies 8 elements at a time");
    constexpr int chunk_elems = 16 / sizeof(scalar_t);
    constexpr int row_chunks = head_dim / chunk_elems;
    constexpr int page_chunks = page_size * row_chunks;
    constexpr int pair_chunks_per_key = half / chunk_elems;
    constexpr int page_pair_chunks = page_size * pair_chunks_per_key;
    static_assert(threads % pair_chunks_per_key == 0, "every key chunk of a thread must hold the same pairs");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sweep_lane = tid % sweep_lanes;
    const int h = blockIdx.x % p.n_q_heads;
    const int g = h / p.group;
    int r;
    int first_row;
    if (!find_query_tile(p, rows, blockIdx.x / p.n_q_heads, r, first_row)) {
        return;
    }
    const request_blocks request = find_request_blocks<scalar_t, page_size>(p, r, g);
    const int key_count = request.key_count;
    const int first_key_of_request = key_count - request.tokens;
    const int tile_rows = min(rows, request.tokens - first_row);
    const int last_key = first_key_of_request + first_row + tile_rows - 1;
    const int key_tiles = last_key / key_tile + 1;

    extern __shared__ __align__(16) unsigned char shared_memory[];
    scalar_t* sQ = reinterpret_cast<scalar_t*>(shared_memory);
    scalar_t* sK = sQ + rows * head_dim;
    scalar_t* sV = sK + key_tile * head_dim;
    scalar_t* sP = sV + key_tile * head_dim;
    float* sS = reinterpret_cast<float*>(sP + rows * key_tile);
    __shared__ float Mrow[rows];
    __shared__ float Lrow[rows];
    __shared__ float row_rescale[rows];
    __shared__ int row_key[rows];
    __shared__ int row_first_key[rows];

    for (int i = tid; i < rows * half; i += threads) {
        const int row = i / half;
        const int pair = i % half;
        scalar_t lo = static_cast<scalar_t>(0);
        scalar_t hi = static_cast<scalar_t>(0);
        if (row < tile_rows) {
            const int token = first_row + row;
            rotate_query(p, request.first_token + token, h, request.first_position + token, pair, lo, hi);
        }
        sQ[attn::swizzled_offset<head_dim>(row, pair)] = lo;
        sQ[attn::swizzled_offset<head_dim>(row, pair + half)] = hi;
    }
    constexpr int slabs = attn::pv_slabs_per_warp<head_dim, nwarps>();
    float out_acc[row_blocks][slabs * attn::pv_slab_accums] = {};
    for (int i = tid; i < rows * key_tile; i += threads) {
        sP[i] = static_cast<scalar_t>(0);
    }
    for (int row = tid; row < rows; row += threads) {
        Mrow[row] = -CUDART_INF_F;
        Lrow[row] = 0.0f;
        row_rescale[row] = 1.0f;
        const int token = first_row + row;
        row_key[row] = row < tile_rows ? first_key_of_request + token : -1;
        row_first_key[row] = row < tile_rows
            ? first_attended_key<scalar_t, page_size>(p, request, request.first_position + token)
            : std::numeric_limits<int>::max();
    }
    __syncthreads();
    const int tile_first_key = row_first_key[0];
    const int first_key_tile = tile_first_key / key_tile;

    const int pair0 = (tid % pair_chunks_per_key) * chunk_elems;
    std::uint64_t turns[chunk_elems];
    float lo_weight[chunk_elems];
    float hi_weight[chunk_elems];
#pragma unroll
    for (int j = 0; j < chunk_elems; ++j) {
        turns[j] = p.rope_turns[pair0 + j];
        lo_weight[j] = p.k_norm_weight ? p.k_norm_weight[pair0 + j] : 1.0f;
        hi_weight[j] = p.k_norm_weight ? p.k_norm_weight[pair0 + j + half] : 1.0f;
    }
    auto page_valid_keys = [&](int page_base) {
        return page_base + page_size > tile_first_key ? min(page_size, key_count - page_base) : 0;
    };
    auto stage_keys = [&](int t) {
        if (t < key_tiles) {
#pragma unroll
            for (int kp = 0; kp < key_pages; ++kp) {
                const int page_base = t * key_tile + kp * page_size;
                const int valid = page_valid_keys(page_base);
                for (int c = tid; c < page_pair_chunks; c += threads) {
                    const int off = c / pair_chunks_per_key;
                    const int d = (c % pair_chunks_per_key) * chunk_elems;
                    const bool copied = off < valid;
                    const scalar_t* source = copied
                        ? key_element<scalar_t, page_size>(p, request, p.key_offset, page_base + off, g)
                        : reinterpret_cast<const scalar_t*>(p.rope_turns);
                    const int bytes = copied ? 16 : 0;
                    attn::cp_async_16(sK + attn::swizzled_offset<head_dim>(kp * page_size + off, d), source + d, bytes);
                    attn::cp_async_16(
                        sK + attn::swizzled_offset<head_dim>(kp * page_size + off, d + half),
                        source + d + half,
                        bytes
                    );
                }
            }
        }
        attn::cp_async_commit();
    };
    auto rotate_keys = [&](int t) {
#pragma unroll
        for (int kp = 0; kp < key_pages; ++kp) {
            const int page_base = t * key_tile + kp * page_size;
            const int valid = page_valid_keys(page_base);
            for (int c = tid; c < page_pair_chunks; c += threads) {
                const int off = c / pair_chunks_per_key;
                if (off >= valid) {
                    continue;
                }
                const int lo_at = attn::swizzled_offset<head_dim>(kp * page_size + off, pair0);
                const int hi_at = attn::swizzled_offset<head_dim>(kp * page_size + off, pair0 + half);
                alignas(16) scalar_t lo[chunk_elems];
                alignas(16) scalar_t hi[chunk_elems];
                *reinterpret_cast<uint4*>(lo) = *reinterpret_cast<const uint4*>(sK + lo_at);
                *reinterpret_cast<uint4*>(hi) = *reinterpret_cast<const uint4*>(sK + hi_at);
                const int position = key_position<page_size>(request, page_base + off);
#pragma unroll
                for (int j = 0; j < chunk_elems; ++j) {
                    float cos_a;
                    float sin_a;
                    attn::rope_sincos_turns(position, turns[j], cos_a, sin_a);
                    const auto k = attn::rope_rotate<scalar_t>(
                        __fmul_rn(static_cast<float>(lo[j]), lo_weight[j]),
                        __fmul_rn(static_cast<float>(hi[j]), hi_weight[j]),
                        cos_a,
                        sin_a
                    );
                    lo[j] = k.lo;
                    hi[j] = k.hi;
                }
                *reinterpret_cast<uint4*>(sK + lo_at) = *reinterpret_cast<const uint4*>(lo);
                *reinterpret_cast<uint4*>(sK + hi_at) = *reinterpret_cast<const uint4*>(hi);
            }
        }
    };
    auto stage_values = [&](int t) {
        if (t < key_tiles) {
#pragma unroll
            for (int kp = 0; kp < key_pages; ++kp) {
                const int page_base = t * key_tile + kp * page_size;
                const int valid = page_valid_keys(page_base);
                for (int c = tid; c < page_chunks; c += threads) {
                    const int off = c / row_chunks;
                    const int d = (c % row_chunks) * chunk_elems;
                    const bool copied = off < valid;
                    const scalar_t* source = copied
                        ? key_element<scalar_t, page_size>(p, request, p.value_offset, page_base + off, g)
                        : reinterpret_cast<const scalar_t*>(p.rope_turns);
                    attn::cp_async_16(
                        sV + attn::swizzled_offset<head_dim>(kp * page_size + off, d),
                        source + d,
                        copied ? 16 : 0
                    );
                }
            }
        }
        attn::cp_async_commit();
    };
    auto attends = [&](int m, int key) { return key >= row_first_key[m] && key <= row_key[m]; };

    stage_keys(first_key_tile);
    stage_values(first_key_tile);

    for (int t = first_key_tile; t < key_tiles; ++t) {
        const int tile_base = t * key_tile;
        attn::cp_async_wait<1>();
        rotate_keys(t);
        __syncthreads();

#pragma unroll
        for (int block = 0; block < row_blocks; ++block) {
            if (block * 16 >= tile_rows) {
                break;
            }
            attn::tile_qkt<scalar_t, key_tile, head_dim, bf16, score_stride, true>(
                sQ + block * 16 * head_dim,
                sK,
                sS + block * 16 * score_stride,
                warp,
                nwarps
            );
        }
        __syncthreads();
        stage_keys(t + 1);

        for (int base = 0; base < rows; base += sweep_rows) {
            const int sweep_row = base + tid / sweep_lanes;
            if (sweep_row >= rows) {
                break;
            }
            float tmax = -CUDART_INF_F;
#pragma unroll
            for (int j = 0; j < sweep_cols; ++j) {
                const int c = sweep_lane * sweep_cols + j;
                if (attends(sweep_row, tile_base + c)) {
                    tmax = fmaxf(tmax, p.scale * sS[sweep_row * score_stride + c]);
                }
            }
#pragma unroll
            for (int off = sweep_lanes / 2; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            }
            if (sweep_lane == 0 && sweep_row < tile_rows) {
                const float new_max = fmaxf(Mrow[sweep_row], tmax);
                row_rescale[sweep_row] = new_max == -CUDART_INF_F ? 1.0f : __expf(Mrow[sweep_row] - new_max);
                Mrow[sweep_row] = new_max;
            }
        }
        __syncthreads();

        for (int i = tid; i < min(rows, (tile_rows + 15) / 16 * 16) * key_tile; i += threads) {
            const int m = i / key_tile;
            const int c = i % key_tile;
            float& score = sS[m * score_stride + c];
            const float pw = attends(m, tile_base + c) ? __expf(p.scale * score - Mrow[m]) : 0.0f;
            score = pw;
            sP[i] = static_cast<scalar_t>(pw);
        }
        __syncthreads();

        for (int base = 0; base < rows; base += sweep_rows) {
            const int sweep_row = base + tid / sweep_lanes;
            if (sweep_row >= rows) {
                break;
            }
            float lsum = 0.0f;
#pragma unroll
            for (int j = 0; j < sweep_cols; ++j) {
                lsum += sS[sweep_row * score_stride + sweep_lane * sweep_cols + j];
            }
#pragma unroll
            for (int off = sweep_lanes / 2; off > 0; off >>= 1) {
                lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
            }
            if (sweep_lane == 0 && sweep_row < tile_rows) {
                Lrow[sweep_row] = Lrow[sweep_row] * row_rescale[sweep_row] + lsum;
            }
        }
        attn::cp_async_wait<1>();
        __syncthreads();

#pragma unroll
        for (int block = 0; block < row_blocks; ++block) {
            if (block * 16 >= tile_rows) {
                break;
            }
            attn::tile_pv_registers<scalar_t, key_tile, head_dim, bf16, nwarps, true>(
                sP + block * 16 * key_tile,
                sV,
                row_rescale + block * 16,
                out_acc[block],
                warp
            );
        }
        __syncthreads();
        stage_values(t + 1);
    }

    const int gid = lane >> 2;
#pragma unroll
    for (int block = 0; block < row_blocks; ++block) {
        const float inv_low = 1.0f / Lrow[block * 16 + gid];
        const float inv_high = 1.0f / Lrow[block * 16 + gid + 8];
        attn::for_each_pv_register<head_dim, nwarps>(out_acc[block], warp, [&](int row, int col, float value) {
            if (block * 16 + row < tile_rows) {
                const std::int64_t token = request.first_token + first_row + block * 16 + row;
                p.o[(token * p.n_q_heads + h) * head_dim + col] = static_cast<scalar_t>(
                    value * (row < 8 ? inv_low : inv_high)
                );
            }
        });
    }
}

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
 * @return The keys of one chunk of tile_mass: at least one block, and about 16 KiB of keys.
 */
constexpr int mass_chunk_keys(int page_size, int head_dim) {
    return 8192 / head_dim > page_size ? 8192 / head_dim : page_size;
}

constexpr int mass_warps = 4;
constexpr int max_mass_columns = 16;

/*!
 * @brief Shared memory of tile_mass: sQ [16, head_dim] and sK [chunk keys, head_dim] in scalar_t, sS [16, chunk keys
 * + 1] in fp32, the flags of the keys each row attends [16, chunk keys], and the largest scores [16, chunk blocks].
 */
template <typename scalar_t, int page_size, int head_dim> constexpr std::size_t tile_mass_bytes() {
    constexpr int chunk_keys = mass_chunk_keys(page_size, head_dim);
    return sizeof(scalar_t) * (16 + chunk_keys) * head_dim + sizeof(float) * 16 * (chunk_keys + 1) + 16 * chunk_keys +
        sizeof(float) * 16 * (chunk_keys / page_size);
}

/*!
 * @brief Writes the mass and the norm of the requests with at least min_tokens input tokens, one chunk of blocks per
 * CTA at a time, for every query head of the KV head of the chunk.
 *
 * A CTA rotates the keys of its chunk once, then takes the query tiles of the request in order, with the query
 * tensor cores, and adds the weighted largest scores of each block in token order, so each mass entry has one writer
 * and a fixed order of additions.
 */
template <typename scalar_t, int page_size, int head_dim, bool bf16>
__global__ void __launch_bounds__(mass_warps * 32) tile_mass(
    const block_attention_params<scalar_t> p,
    int min_tokens,
    const key_group_selection selection,
    const std::int32_t* __restrict__ chunk_offsets
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    constexpr int threads = mass_warps * 32;
    constexpr int chunk_keys = mass_chunk_keys(page_size, head_dim);
    constexpr int chunk_blocks = chunk_keys / page_size;
    constexpr int score_stride = chunk_keys + 1;
    constexpr int half = head_dim / 2;
    extern __shared__ __align__(16) unsigned char shared_memory[];
    scalar_t* sQ = reinterpret_cast<scalar_t*>(shared_memory);
    scalar_t* sK = sQ + 16 * head_dim;
    float* sS = reinterpret_cast<float*>(sK + chunk_keys * head_dim);
    bool* attends = reinterpret_cast<bool*>(sS + 16 * score_stride);
    float* block_max = reinterpret_cast<float*>(attends + 16 * chunk_keys);
    __shared__ float column_mass[chunk_blocks][max_mass_columns];
    __shared__ float column_norm[chunk_blocks][max_mass_columns];
    __shared__ float row_weight[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int entries = p.rows * p.requests;
    const int chunks = chunk_offsets[entries];

    for (int chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
        int low = 0;
        int high = entries - 1;
        while (low < high) {
            const int middle = (low + high) / 2;
            if (chunk_offsets[middle + 1] > chunk) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        const int k = low / p.requests;
        const request_blocks request = find_request_blocks<scalar_t, page_size>(p, low % p.requests, k);
        const int first_chunk_block = (chunk - chunk_offsets[low]) * chunk_blocks;
        const int blocks = min(chunk_blocks, request.blocks - first_chunk_block);
        const int first_key = first_chunk_block * page_size;
        const int valid_keys = min(blocks * page_size, max(0, request.key_count - first_key));
        const int first_key_of_request = request.key_count - request.tokens;
        const bool per_token = request.tokens <= p.draft_slots;
        const int columns = per_token ? request.tokens : 1;
        const int first_token = max(0, first_key - first_key_of_request);
        bool chunk_selected = selection.groups == nullptr;
        if (!chunk_selected) {
            const int first_group = first_key / selection.ratio;
            const int end_group = (first_key + valid_keys + selection.ratio - 1) / selection.ratio;
            for (int i = tid; i < (request.tokens - first_token) * selection.width && !chunk_selected; i += threads) {
                const int token = first_token + i / selection.width;
                const int entry = i % selection.width;
                const std::int64_t list = static_cast<std::int64_t>(request.first_token + token) * p.rows + k;
                if (entry < selection.counts[list]) {
                    const int group = selection.groups[list * selection.width + entry];
                    chunk_selected = group >= first_group && group < end_group;
                }
            }
        }
        if (!__syncthreads_or(chunk_selected)) {
            for (int i = tid; i < blocks * columns * p.group; i += threads) {
                const int block = i / (columns * p.group);
                const int column = i / p.group % columns;
                const int m = i % p.group;
                mass_entries(p, request, first_chunk_block + block, column)[m] = 0.0f;
                if (m == 0) {
                    *norm_entry(p, request, first_chunk_block + block, column) = 0.0f;
                }
            }
            continue;
        }
        for (int i = tid; i < chunk_keys * half; i += threads) {
            const int key = i / half;
            const int pair = i % half;
            scalar_t lo = static_cast<scalar_t>(0);
            scalar_t hi = static_cast<scalar_t>(0);
            if (key < valid_keys) {
                const scalar_t* raw = key_element<scalar_t, page_size>(p, request, p.key_offset, first_key + key, k);
                const float lo_weight = p.k_norm_weight ? p.k_norm_weight[pair] : 1.0f;
                const float hi_weight = p.k_norm_weight ? p.k_norm_weight[pair + half] : 1.0f;
                float cos_a, sin_a;
                attn::rope_sincos_turns(
                    key_position<page_size>(request, first_key + key),
                    p.rope_turns[pair],
                    cos_a,
                    sin_a
                );
                const auto rotated = attn::rope_rotate<scalar_t>(
                    __fmul_rn(static_cast<float>(raw[pair]), lo_weight),
                    __fmul_rn(static_cast<float>(raw[pair + half]), hi_weight),
                    cos_a,
                    sin_a
                );
                lo = rotated.lo;
                hi = rotated.hi;
            }
            sK[attn::swizzled_offset<head_dim>(key, pair)] = lo;
            sK[attn::swizzled_offset<head_dim>(key, pair + half)] = hi;
        }
        for (int m = 0; m < p.group; ++m) {
            for (int i = tid; i < chunk_blocks * max_mass_columns; i += threads) {
                column_mass[i / max_mass_columns][i % max_mass_columns] = 0.0f;
                column_norm[i / max_mass_columns][i % max_mass_columns] = 0.0f;
            }
            for (int tile = first_token / 16; tile * 16 < request.tokens; ++tile) {
                __syncthreads();
                if (tid < 16) {
                    const int token = tile * 16 + tid;
                    row_weight[tid] = token < request.tokens ? p.mass_weights[request.first_token + token] : 0.0f;
                }
                __syncthreads();
                bool tile_weighted = tid < 16 && row_weight[tid] > 0.0f;
                if (!__syncthreads_or(tile_weighted)) {
                    continue;
                }
                for (int i = tid; i < 16 * half; i += threads) {
                    const int row = i / half;
                    const int pair = i % half;
                    const int token = tile * 16 + row;
                    scalar_t lo = static_cast<scalar_t>(0);
                    scalar_t hi = static_cast<scalar_t>(0);
                    if (token < request.tokens) {
                        rotate_query(
                            p,
                            request.first_token + token,
                            k * p.group + m,
                            request.first_position + token,
                            pair,
                            lo,
                            hi
                        );
                    }
                    sQ[attn::swizzled_offset<head_dim>(row, pair)] = lo;
                    sQ[attn::swizzled_offset<head_dim>(row, pair + half)] = hi;
                }
                for (int i = tid; i < 16 * chunk_keys; i += threads) {
                    const int row = i / chunk_keys;
                    const int key = i % chunk_keys;
                    const int token = tile * 16 + row;
                    attends[i] = token < request.tokens && key < valid_keys &&
                        first_key + key <= first_key_of_request + token && selection.groups == nullptr;
                }
                if (selection.groups != nullptr) {
                    __syncthreads();
                    for (int row = 0; row < 16; ++row) {
                        const int token = tile * 16 + row;
                        if (token >= request.tokens) {
                            break;
                        }
                        const std::int64_t list = static_cast<std::int64_t>(request.first_token + token) * p.rows + k;
                        const std::int32_t* groups = selection.groups + list * selection.width;
                        const int count = selection.counts[list];
                        for (int i = tid; i < count * selection.ratio; i += threads) {
                            const int key = groups[i / selection.ratio] * selection.ratio + i % selection.ratio -
                                first_key;
                            if (key >= 0 && key < valid_keys && first_key + key <= first_key_of_request + token) {
                                attends[row * chunk_keys + key] = true;
                            }
                        }
                    }
                }
                __syncthreads();
                attn::tile_qkt<scalar_t, chunk_keys, head_dim, bf16, score_stride, true>(sQ, sK, sS, warp, mass_warps);
                __syncthreads();
                for (int i = tid; i < 16 * blocks; i += threads) {
                    const int row = i / blocks;
                    const int block = i % blocks;
                    float largest = -CUDART_INF_F;
                    for (int key = block * page_size; key < (block + 1) * page_size; ++key) {
                        if (attends[row * chunk_keys + key]) {
                            largest = fmaxf(largest, p.scale * sS[row * score_stride + key]);
                        }
                    }
                    block_max[row * chunk_blocks + block] = largest;
                }
                __syncthreads();
                if (per_token) {
                    for (int i = tid; i < 16 * blocks; i += threads) {
                        const int row = i / blocks;
                        const int block = i % blocks;
                        const float largest = block_max[row * chunk_blocks + block];
                        const int token = tile * 16 + row;
                        if (largest > -CUDART_INF_F && row_weight[row] > 0.0f) {
                            column_mass[block][token] = row_weight[row] * largest;
                            column_norm[block][token] = row_weight[row];
                        }
                    }
                } else {
                    for (int block = tid; block < blocks; block += threads) {
                        for (int row = 0; row < 16; ++row) {
                            const float largest = block_max[row * chunk_blocks + block];
                            if (largest > -CUDART_INF_F && row_weight[row] > 0.0f) {
                                column_mass[block][0] += row_weight[row] * largest;
                                column_norm[block][0] += row_weight[row];
                            }
                        }
                    }
                }
            }
            __syncthreads();
            for (int i = tid; i < blocks * columns; i += threads) {
                const int block = i / columns;
                const int column = i % columns;
                mass_entries(p, request, first_chunk_block + block, column)[m] = column_mass[block][column];
                if (m == 0) {
                    *norm_entry(p, request, first_chunk_block + block, column) = column_norm[block][column];
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

/*!
 * @return The request of token, the largest r with request_offsets[r] <= token.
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
 * @return The block among positions[0 .. blocks) that contains position, whose positions ascend.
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
 * @brief Each CTA takes the (input token, row) pairs blockIdx.x, blockIdx.x + gridDim.x, and so on, with one thread
 * per index dim, and writes the key group that the input token completes in the row, when the input token is at the
 * last position of a key group.
 */
template <typename scalar_t>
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
        const int r = find_request(request_offsets, requests, token);
        const std::int32_t* offsets = sequence_offsets + static_cast<std::int64_t>(row) * (requests + 1);
        const std::int64_t position = request_rope_positions[static_cast<std::int64_t>(row) * requests + r] +
            (token - request_offsets[r]);
        const std::int32_t* positions = block_rope_positions + offsets[r];
        const int block_index = find_block(positions, offsets[r + 1] - offsets[r], position);
        const int index = static_cast<int>(position - positions[block_index]);
        if ((index + 1) % ratio != 0) {
            continue;
        }
        const int group = index / ratio;
        const std::int64_t block = block_ptrs[offsets[r] + block_index];
        const auto keys = reinterpret_cast<const scalar_t*>(block + index_key_offset) +
            static_cast<std::int64_t>(group) * ratio * dim;
        float sum = 0.0f;
        for (int k = 0; k < ratio; ++k) {
            sum += static_cast<float>(keys[static_cast<std::int64_t>(k) * dim + d]);
        }
        const float mean = static_cast<float>(static_cast<scalar_t>(sum / static_cast<float>(ratio)));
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
        reinterpret_cast<scalar_t*>(
            block + key_group_offset
        )[static_cast<std::int64_t>(group) * dim + d] = static_cast<scalar_t>(mean * inv_rms * norm_weight[d]);
        __syncthreads();
    }
}

constexpr int max_index_heads = 64;
constexpr int select_threads = 1024;

/*!
 * @brief Sets out_lo and out_hi to the pair (lo, hi) rotated to position as the indexer of Hugging Face rotates it,
 * with cos, sin, each product and the sum rounded to scalar_t.
 */
template <typename scalar_t>
__device__ __forceinline__ void
index_rotate(float lo, float hi, std::int64_t position, std::uint64_t turns, float& out_lo, float& out_hi) {
    float cos_a, sin_a;
    attn::rope_sincos_turns(static_cast<int>(position), turns, cos_a, sin_a);
    const float c = static_cast<float>(static_cast<scalar_t>(cos_a));
    const float s = static_cast<float>(static_cast<scalar_t>(sin_a));
    auto rounded = [](float x) { return static_cast<float>(static_cast<scalar_t>(x)); };
    out_lo = rounded(rounded(lo * c) + rounded(-hi * s));
    out_hi = rounded(rounded(hi * c) + rounded(lo * s));
}

constexpr int score_warps = 8;
constexpr int max_index_dim = 512;
constexpr int max_lane_pairs = max_index_dim / 64;
constexpr int score_groups_per_warp = 16;
constexpr int score_groups_per_cta = score_warps * score_groups_per_warp;

/*!
 * @brief One CTA per (input token of the chunk, index key row, slice of score_groups_per_cta key groups), one warp
 * per key group: the score of every complete key group of the slice in the request of the input token, into
 * scores[(local token × rows + row) × max_groups + key group].
 *
 * Shared memory: the rotated index queries of the input token, fp32 [index_heads, dim].
 */
template <typename scalar_t, int page_size>
__global__ void __launch_bounds__(score_warps * 32) score_key_groups(
    const block_attention_params<scalar_t> index,
    const scalar_t* __restrict__ index_queries,
    int index_heads,
    int dim,
    const std::uint64_t* __restrict__ index_turns,
    float index_scale,
    std::int64_t key_group_offset,
    int ratio,
    int first_token,
    int max_groups,
    int slices,
    float* __restrict__ scores
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float rotated_queries[];
    const int slice = blockIdx.x % slices;
    const int local = blockIdx.x / slices / index.rows;
    const int k = blockIdx.x / slices % index.rows;
    const int token = first_token + local;
    if (token >= index.request_offsets[index.requests]) {
        return;
    }
    const int r = find_request(index.request_offsets, index.requests, token);
    const request_blocks request = find_request_blocks<scalar_t, page_size>(index, r, k);
    const std::int64_t position = request.first_position + (token - request.first_token);
    const int complete = (key_at<page_size>(request, position) + 1) / ratio;
    const int first_group = slice * score_groups_per_cta;
    if (first_group >= complete) {
        return;
    }
    const int half = dim / 2;
    for (int i = threadIdx.x; i < index_heads * half; i += score_warps * 32) {
        const int h = i / half;
        const int pair = i % half;
        const scalar_t* row = index_queries + (static_cast<std::int64_t>(token) * index_heads + h) * dim;
        float lo;
        float hi;
        index_rotate<scalar_t>(
            static_cast<float>(row[pair]),
            static_cast<float>(row[pair + half]),
            position,
            index_turns[pair],
            lo,
            hi
        );
        rotated_queries[h * dim + pair] = lo;
        rotated_queries[h * dim + pair + half] = hi;
    }
    __syncthreads();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int groups_per_block = page_size / ratio;
    float* row_scores = scores + (static_cast<std::int64_t>(local) * index.rows + k) * max_groups;
    const int end_group = min(complete, first_group + score_groups_per_cta);
    for (int group = first_group + warp; group < end_group; group += score_warps) {
        const int block = group / groups_per_block;
        const int index_in_block = group % groups_per_block;
        const scalar_t* values = reinterpret_cast<const scalar_t*>(request.ptrs[block] + key_group_offset) +
            index_in_block * dim;
        const std::int64_t group_position = request.positions[block] + index_in_block * ratio;
        float lo[max_lane_pairs];
        float hi[max_lane_pairs];
#pragma unroll
        for (int i = 0; i < max_lane_pairs; ++i) {
            const int pair = lane + 32 * i;
            lo[i] = 0.0f;
            hi[i] = 0.0f;
            if (pair < half) {
                index_rotate<scalar_t>(
                    static_cast<float>(values[pair]),
                    static_cast<float>(values[pair + half]),
                    group_position,
                    index_turns[pair],
                    lo[i],
                    hi[i]
                );
            }
        }
        float score = 0.0f;
        for (int h = 0; h < index_heads; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < max_lane_pairs; ++i) {
                const int pair = lane + 32 * i;
                if (pair < half) {
                    dot += rotated_queries[h * dim + pair] * lo[i] + rotated_queries[h * dim + pair + half] * hi[i];
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            score += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            row_scores[group] = index_scale * score;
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
template <typename scalar_t, int page_size>
__global__ void __launch_bounds__(select_threads) select_key_groups(
    const block_attention_params<scalar_t> index,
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
    const request_blocks request = find_request_blocks<scalar_t, page_size>(index, r, k);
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

/*!
 * @brief One CTA per (input token, KV head): the attention of the input token over the keys of its selected key
 * groups that lie at most at its position, and the mass of the input token in its own column when its request has at
 * most draft_slots input tokens.
 */
template <typename scalar_t, int page_size, int head_dim, bool bf16, int nwarps>
__global__ void __launch_bounds__(
    nwarps * 32
) selected_attention(const block_attention_params<scalar_t> p, const key_group_selection selection) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x / p.n_kv_heads;
    const int g = blockIdx.x % p.n_kv_heads;
    if (token >= p.request_offsets[p.requests]) {
        return;
    }
    const int r = find_request(p.request_offsets, p.requests, token);
    const request_blocks request = find_request_blocks<scalar_t, page_size>(p, r, g);
    const std::int64_t position = request.first_position + (token - request.first_token);
    const std::int64_t list = static_cast<std::int64_t>(token) * p.rows + g;
    const std::int32_t* groups = selection.groups + list * selection.width;
    const int count = selection.counts[list];
    const int last_key = key_at<page_size>(request, position);
    const int key_count = (count - 1) * selection.ratio + (last_key - groups[count - 1] * selection.ratio + 1);

    const int column = token - request.first_token;
    const float weight = p.mass != nullptr && request.tokens <= p.draft_slots ? p.mass_weights[token] : 0.0f;
    if (weight > 0.0f) {
        for (int i = threadIdx.x; i < request.blocks * p.group; i += nwarps * 32) {
            const int block = i / p.group;
            const int m = i % p.group;
            mass_entries(p, request, block, column)[m] = 0.0f;
            if (m == 0) {
                *norm_entry(p, request, block, column) = 0.0f;
            }
        }
    }

    extern __shared__ __align__(16) unsigned char shared_memory[];
    const auto tiles = decode_tiles<scalar_t, head_dim, nwarps>::carve(shared_memory);
    float out[attn::pv_slabs_per_warp<head_dim, nwarps>() * attn::pv_slab_accums] = {};
    begin_group<scalar_t, head_dim, nwarps>(p, token, position, g, tiles.sQ, tiles.Mrow, tiles.Lrow);
    __syncthreads();
    attend_key_tiles<scalar_t, page_size, head_dim, bf16, nwarps>(
        p,
        request,
        selected_keys{groups, selection.ratio},
        key_count,
        g,
        0,
        weight,
        column,
        0,
        std::numeric_limits<int>::max(),
        tiles,
        out
    );

    const int gid = (threadIdx.x & 31) >> 2;
    const float inv_low = 1.0f / tiles.Lrow[gid];
    const float inv_high = 1.0f / tiles.Lrow[gid + 8];
    scalar_t* o_group = p.o + (static_cast<std::int64_t>(token) * p.n_q_heads + g * p.group) * head_dim;
    attn::for_each_pv_register<head_dim, nwarps>(out, threadIdx.x >> 5, [&](int row, int col, float value) {
        if (row < p.group) {
            o_group[row * head_dim + col] = static_cast<scalar_t>(value * (row < 8 ? inv_low : inv_high));
        }
    });
}

/*!
 * @brief One CTA of select_threads threads: chunk_offsets[k × requests + r] is the number of chunks of chunk_blocks
 * blocks that tile_mass measures before the request r of row k, and chunk_offsets[rows × requests] is their total. A
 * request has chunks when it has at least min_tokens input tokens and a mass weight above 0.
 */
template <typename scalar_t>
__global__ void __launch_bounds__(select_threads) count_mass_chunks(
    const block_attention_params<scalar_t> p,
    int min_tokens,
    int chunk_blocks,
    std::int32_t* __restrict__ chunk_offsets
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    __shared__ int warp_sums[select_threads / 32];
    __shared__ int carried;
    const int entries = p.rows * p.requests;
    if (threadIdx.x == 0) {
        carried = 0;
    }
    __syncthreads();
    for (int first = 0; first < entries; first += select_threads) {
        const int entry = first + static_cast<int>(threadIdx.x);
        int chunks = 0;
        if (entry < entries) {
            const int k = entry / p.requests;
            const int r = entry % p.requests;
            const int first_token = p.request_offsets[r];
            const int tokens = p.request_offsets[r + 1] - first_token;
            bool weighted = false;
            for (int t = 0; t < tokens && tokens >= min_tokens && !weighted; ++t) {
                weighted = p.mass_weights[first_token + t] > 0.0f;
            }
            const std::int32_t* offsets = p.sequence_offsets + static_cast<std::int64_t>(k) * (p.requests + 1);
            const int blocks = offsets[r + 1] - offsets[r];
            chunks = weighted ? (blocks + chunk_blocks - 1) / chunk_blocks : 0;
        }
        const int before = block_exclusive_sum(chunks, warp_sums);
        if (entry < entries) {
            chunk_offsets[entry] = carried + before;
        }
        __syncthreads();
        if (threadIdx.x == select_threads - 1) {
            carried += before + chunks;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        chunk_offsets[entries] = carried;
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

    template <typename scalar_t> block_attention_params<scalar_t> params() const {
        auto data = [](const at::Tensor& t) { return t.defined() ? t.data_ptr() : nullptr; };
        const bool shared_block = this->rows == 1 && this->n_kv_heads > 1;
        return block_attention_params<scalar_t>{
            static_cast<const scalar_t*>(data(this->q)),
            static_cast<scalar_t*>(data(this->o)),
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
        n_kv_heads >= 1 && n_q_heads % n_kv_heads == 0 && n_q_heads / n_kv_heads <= 16,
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
    TORCH_CHECK(contiguous_of(counters, at::kInt, 1), op, ": counters must be contiguous int32 [counters]");
    const std::int64_t group = call.n_q_heads / call.n_kv_heads;
    TORCH_CHECK(
        draft_slots >= 1 && draft_slots <= kernel::max_mass_columns,
        op,
        ": draft_slots must lie in [1, ",
        kernel::max_mass_columns,
        "]"
    );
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
}

constexpr int max_splits = 64;

template <typename scalar_t, bool bf16, int page_size, int head_dim, int nwarps> std::int64_t resident_split_ctas() {
    constexpr std::size_t smem = kernel::decode_tiles<scalar_t, head_dim, nwarps>::bytes();
    static std::unordered_map<c10::DeviceIndex, std::int64_t> device_resident_ctas;
    static std::mutex device_resident_ctas_mutex;
    const std::lock_guard lock(device_resident_ctas_mutex);
    const auto [entry, inserted] = device_resident_ctas.try_emplace(at::cuda::current_device());
    if (inserted) {
        const auto split_kernel = kernel::decode_split<scalar_t, page_size, head_dim, bf16, nwarps>;
        allow_shared_memory(split_kernel, smem);
        int per_sm = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, split_kernel, nwarps * 32, smem));
        entry->second = static_cast<std::int64_t>(per_sm) * sm_count();
    }
    return entry->second;
}

template <typename scalar_t, bool bf16, int page_size, int head_dim>
void launch_decode(const block_attention_call& call, cudaStream_t stream) {
    attn::dispatch_attn_tuning([&](auto row_tag) {
        constexpr int nwarps = attn::attn_tuning_table[decltype(row_tag)::value].decode_warps;
        constexpr std::size_t smem = kernel::decode_tiles<scalar_t, head_dim, nwarps>::bytes();
        const auto p = call.params<scalar_t>();
        const std::int64_t base_ctas = call.requests * call.n_kv_heads;
        const std::int64_t resident = resident_split_ctas<scalar_t, bf16, page_size, head_dim, nwarps>();
        const std::int64_t splits = std::clamp<std::int64_t>(
            resident / std::max<std::int64_t>(base_ctas, 1),
            1,
            max_splits
        );
        if (splits == 1) {
            const auto decode_kernel = kernel::decode<scalar_t, page_size, head_dim, bf16, nwarps>;
            allow_shared_memory(decode_kernel, smem);
            launch_dependent(decode_kernel, static_cast<int>(base_ctas), nwarps * 32, smem, stream, p);
            return;
        }
        TORCH_CHECK(base_ctas * splits <= int32_max, "attention: the decode grid must fit a 32-bit index");
        const std::int64_t group = call.n_q_heads / call.n_kv_heads;
        const auto options = call.q.options().dtype(at::kFloat);
        at::Tensor o_partial = at::empty({call.requests, call.n_kv_heads, splits, group, head_dim}, options);
        at::Tensor m_partial = at::empty({call.requests, call.n_kv_heads, splits, group}, options);
        at::Tensor l_partial = at::empty({call.requests, call.n_kv_heads, splits, group}, options);
        const auto split_kernel = kernel::decode_split<scalar_t, page_size, head_dim, bf16, nwarps>;
        allow_shared_memory(split_kernel, smem);
        launch_dependent(
            split_kernel,
            static_cast<int>(base_ctas * splits),
            nwarps * 32,
            smem,
            stream,
            p,
            o_partial.data_ptr<float>(),
            m_partial.data_ptr<float>(),
            l_partial.data_ptr<float>(),
            static_cast<int>(splits)
        );
        const std::size_t combine_smem = static_cast<std::size_t>(attn::cta_threads + splits) * sizeof(float);
        launch_dependent(
            kernel::decode_combine<scalar_t, page_size>,
            static_cast<int>(call.requests * call.n_q_heads),
            attn::cta_threads,
            combine_smem,
            stream,
            p,
            o_partial.data_ptr<float>(),
            m_partial.data_ptr<float>(),
            l_partial.data_ptr<float>(),
            static_cast<int>(splits)
        );
    });
}

template <typename scalar_t, bool bf16, int page_size, int head_dim>
void launch_prefill(const block_attention_call& call, cudaStream_t stream) {
    attn::dispatch_attn_tuning([&](auto row_tag) {
        constexpr attn::attn_tuning tuning = attn::attn_tuning_table[decltype(row_tag)::value];
        constexpr int nwarps = tuning.prefill_warps * kernel::prefill_warp_factor(head_dim);
        constexpr int tuned_key_pages = tuning.prefill_key_pages;
        constexpr std::size_t
            tuned_bytes = kernel::prefill_tile_bytes<scalar_t, page_size, head_dim, tuned_key_pages>();
        constexpr int key_pages = tuned_bytes + 1024 <= shared_memory_without_opt_in ? tuned_key_pages : 1;
        constexpr std::size_t smem = kernel::prefill_tile_bytes<scalar_t, page_size, head_dim, key_pages>();
        const std::int64_t tiles = call.q.size(0) / (16 * kernel::prefill_row_blocks(head_dim)) + call.requests;
        const std::int64_t grid = tiles * call.n_q_heads;
        TORCH_CHECK(grid <= int32_max, "attention: the prefill grid must fit a 32-bit index");
        if (grid == 0) {
            return;
        }
        TORCH_CHECK(
            fits_shared_memory(smem + 1024),
            "attention: the prefill tiles of page size ",
            page_size,
            " and head dim ",
            head_dim,
            " exceed the shared memory of the device"
        );
        const auto prefill_kernel = kernel::
            prefill<scalar_t, page_size, head_dim, bf16, nwarps, key_pages, tuning.prefill_ctas_per_sm>;
        allow_shared_memory(prefill_kernel, smem);
        launch_dependent(prefill_kernel, static_cast<int>(grid), nwarps * 32, smem, stream, call.params<scalar_t>());
    });
}

template <typename scalar_t, bool bf16, int page_size, int head_dim>
void launch_tile_mass(
    const block_attention_call& call,
    int min_tokens,
    const kernel::key_group_selection& selection,
    cudaStream_t stream
) {
    constexpr std::size_t smem = kernel::tile_mass_bytes<scalar_t, page_size, head_dim>();
    constexpr int chunk_blocks = kernel::mass_chunk_keys(page_size, head_dim) / page_size;
    const at::Tensor chunk_offsets = at::empty({call.rows * call.requests + 1}, call.q.options().dtype(at::kInt));
    launch_dependent(
        kernel::count_mass_chunks<scalar_t>,
        1,
        kernel::select_threads,
        0,
        stream,
        call.params<scalar_t>(),
        min_tokens,
        chunk_blocks,
        chunk_offsets.data_ptr<std::int32_t>()
    );
    const auto mass_kernel = kernel::tile_mass<scalar_t, page_size, head_dim, bf16>;
    allow_shared_memory(mass_kernel, smem);
    launch_dependent(
        mass_kernel,
        sm_count() * 8,
        kernel::mass_warps * 32,
        smem,
        stream,
        call.params<scalar_t>(),
        min_tokens,
        selection,
        static_cast<const std::int32_t*>(chunk_offsets.data_ptr<std::int32_t>())
    );
}

void run(const block_attention_call& call) {
    if (call.requests == 0 || call.q.size(0) == 0) {
        return;
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    attn::dispatch_tensor_core_dtype(call.q.scalar_type(), [&](auto type_tag, auto bf16_tag) {
        using scalar_t = typename decltype(type_tag)::type;
        constexpr bool bf16 = decltype(bf16_tag)::value;
        attn::dispatch_page_head("attention", call.page_size, call.head_dim, [&](auto page_tag, auto head_tag) {
            constexpr int page_size = decltype(page_tag)::value;
            constexpr int head_dim = decltype(head_tag)::value;
            launch_decode<scalar_t, bf16, page_size, head_dim>(call, stream);
            launch_prefill<scalar_t, bf16, page_size, head_dim>(call, stream);
            if (call.mass.defined()) {
                launch_tile_mass<scalar_t, bf16, page_size, head_dim>(
                    call,
                    2,
                    kernel::key_group_selection{nullptr, nullptr, 0, 1},
                    stream
                );
            }
        });
    });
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

std::int64_t gqa_counters(std::int64_t) {
    return 0;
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
    attn::dispatch_tensor_core_dtype(dtype, [&](auto type_tag, auto) {
        using scalar_t = typename decltype(type_tag)::type;
        launch_dependent(
            kernel::write_key_groups<scalar_t>,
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
        index_heads >= 1 && index_heads <= kernel::max_index_heads && dim >= 2 && dim % 2 == 0 &&
            dim <= kernel::max_index_dim &&
            fits_shared_memory(static_cast<std::size_t>(index_heads * dim) * sizeof(float)),
        op,
        ": index_queries must have 1 to ",
        kernel::max_index_heads,
        " heads of an even dim whose fp32 rows fit in shared memory"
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
    attn::dispatch_tensor_core_dtype(call.q.scalar_type(), [&](auto type_tag, auto bf16_tag) {
        using scalar_t = typename decltype(type_tag)::type;
        constexpr bool bf16 = decltype(bf16_tag)::value;
        attn::dispatch_page_head(op, call.page_size, call.head_dim, [&](auto page_tag, auto head_tag) {
            constexpr int page_size = decltype(page_tag)::value;
            constexpr int head_dim = decltype(head_tag)::value;
            const auto index_params = index_call.params<scalar_t>();
            const auto score_kernel = kernel::score_key_groups<scalar_t, page_size>;
            const std::size_t score_smem = static_cast<std::size_t>(index_heads * dim) * sizeof(float);
            const std::int64_t slices = (max_groups + kernel::score_groups_per_cta - 1) / kernel::score_groups_per_cta;
            allow_shared_memory(score_kernel, score_smem);
            const auto select_kernel = kernel::select_key_groups<scalar_t, page_size>;
            const std::size_t select_smem = static_cast<std::size_t>(words) * sizeof(std::uint32_t);
            allow_shared_memory(select_kernel, select_smem);
            for (std::int64_t first = 0; first < tokens; first += chunk_tokens) {
                const std::int64_t chunk = std::min(chunk_tokens, tokens - first);
                TORCH_CHECK(chunk * rows <= int32_max, op, ": the selection grid must fit a 32-bit index");
                TORCH_CHECK(chunk * rows * slices <= int32_max, op, ": the score grid must fit a 32-bit index");
                launch_dependent(
                    score_kernel,
                    static_cast<int>(chunk * rows * slices),
                    kernel::score_warps * 32,
                    score_smem,
                    stream,
                    index_params,
                    index_queries.data_ptr<scalar_t>(),
                    static_cast<int>(index_heads),
                    static_cast<int>(dim),
                    static_cast<const std::uint64_t*>(index_turns.data_ptr()),
                    static_cast<float>(index_scale),
                    key_group_offset,
                    static_cast<int>(ratio),
                    static_cast<int>(first),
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
            attn::dispatch_attn_tuning([&](auto row_tag) {
                constexpr int nwarps = attn::attn_tuning_table[decltype(row_tag)::value].decode_warps;
                constexpr std::size_t smem = kernel::decode_tiles<scalar_t, head_dim, nwarps>::bytes();
                const auto attention_kernel = kernel::selected_attention<scalar_t, page_size, head_dim, bf16, nwarps>;
                allow_shared_memory(attention_kernel, smem);
                TORCH_CHECK(tokens * rows <= int32_max, op, ": the attention grid must fit a 32-bit index");
                launch_dependent(
                    attention_kernel,
                    static_cast<int>(tokens * rows),
                    nwarps * 32,
                    smem,
                    stream,
                    call.params<scalar_t>(),
                    selection
                );
            });
            if (call.mass.defined()) {
                launch_tile_mass<scalar_t, bf16, page_size, head_dim>(
                    call,
                    static_cast<int>(call.draft_slots + 1),
                    selection,
                    stream
                );
            }
        });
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

std::int64_t qsa_counters(std::int64_t) {
    return 0;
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
