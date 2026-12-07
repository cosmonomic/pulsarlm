#include "pulsarlm/ops/cuda/attention/key_groups.hpp"

#include "pulsarlm/ops/cuda/attention/attention_kernel.cuh"
#include "pulsarlm/ops/cuda/attention/inputs.hpp"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/rope_tables.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace pulsarlm::ops::cuda::attention {
namespace kernel {

constexpr int select_threads = 1024;

/*!
 * @brief Sets out_lo and out_hi to the pair (lo, hi) rotated to position as the indexer of Hugging Face rotates it,
 * with cos, sin, each product and the sum rounded to scalar_type.
 */
template <typename scalar_type>
__device__ __forceinline__ void
index_rotate(float lo, float hi, std::int64_t position, std::uint64_t turns, float& out_lo, float& out_hi) {
    float cos_a, sin_a;
    cuda::kernel::rope_sincos_turns(static_cast<int>(position), turns, cos_a, sin_a);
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
    cuda::kernel::token_list tokens;
    cuda::kernel::block_list blocks;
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
    if (!cuda::kernel::find_tile(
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
    const cuda::kernel::request_blocks request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.blocks, r, 0);
    const int tile_first = max(request.first_token, p.first_token) + tile_in_request * tokens_per_tile;
    const int tile_tokens = min(tokens_per_tile, min(request.first_token + request.tokens, p.end_token) - tile_first);
    const std::int64_t tile_position = request.first_position + (tile_first - request.first_token);
    const int last_complete = (cuda::kernel::key_at<page_size>(request, tile_position + tile_tokens - 1) + 1) / p.ratio;
    const int first_group = slice * score_groups_per_slice;
    const int end_group = min(first_group + score_groups_per_slice, last_complete);
    if (first_group >= end_group) {
        return;
    }
    for (int token = tid; token < tile_tokens; token += threads) {
        tiles.complete_groups[token] = (cuda::kernel::key_at<page_size>(request, tile_position + token) + 1) / p.ratio;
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
        attention::cp_async_commit();
    };
    float* tile_scores_out = p.scores + static_cast<std::int64_t>(tile_first - p.first_token) * p.max_groups;
    stage(first_group);
    for (int tile_group = first_group; tile_group < end_group; tile_group += key_tile) {
        attention::cp_async_wait<0>();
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
    cuda::kernel::token_list tokens;
    cuda::kernel::block_list index_blocks;
    cuda::kernel::block_list kv_blocks;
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
    const cuda::kernel::request_blocks& index_request,
    const cuda::kernel::request_blocks& kv_request,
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
        const int kv_block = cuda::kernel::find_block(kv_request.positions, kv_request.blocks, position);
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
    const int r = cuda::kernel::find_request(p.tokens.offsets, p.tokens.requests, token);
    const cuda::kernel::request_blocks
        request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.index_blocks, r, 0);
    const cuda::kernel::request_blocks
        kv_request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.kv_blocks, r, k);
    const std::int64_t position = request.first_position + (token - request.first_token);
    const int last_key = cuda::kernel::key_at<page_size>(request, position);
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
    dispatch<reduced_floating_dtypes, attention::supported_page_dims, attention::supported_index_head_dims>(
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

}  // namespace pulsarlm::ops::cuda::attention
