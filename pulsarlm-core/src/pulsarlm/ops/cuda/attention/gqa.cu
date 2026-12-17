#include "pulsarlm/ops/cuda/attention/gqa.hpp"

#include "pulsarlm/ops/cuda/attention/attention_kernel.cuh"
#include "pulsarlm/ops/cuda/attention/inputs.hpp"
#include "pulsarlm/ops/cuda/attention/splits.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"

#include <ATen/ATen.h>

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
 * @brief The inputs of one launch of gqa.
 *
 * Row g of tokens and blocks belongs to KV head g, and each block contains one KV head. With one split, gqa writes
 * output.o, and with more splits, gqa writes the partials of output.
 */
template <typename scalar_type> struct gqa_params {
    const scalar_type* q;  // [input tokens, n_q_heads, head_dim], unrotated
    split_output<scalar_type> output;
    cuda::kernel::token_list tokens;
    cuda::kernel::block_list blocks;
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
 * Query tile t of a request holds its input tokens [t × tokens_per_tile, (t + 1) × tokens_per_tile). Each CTA takes its
 * index i from claim_cta, and handles split i % splits of KV head i / splits % KV heads of query tile i / splits / KV
 * heads. A split owns the blocks between the blocks of its first and its end key, split 0 from block 0. The mass of a
 * column of one input token has one writer. The mass of column 0 of a request with more than max_decode_tokens input
 * tokens takes the contributions of the tiles in tile order, through the counter of each block.
 */
template <typename scalar_type, int page_size, int head_dim, bool bf16, int row_blocks>
__global__ void __launch_bounds__(attention_threads, attention_ctas_per_sm<scalar_type>(head_dim)) gqa(
    const gqa_params<scalar_type> p
) {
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
    if (cuda::kernel::find_tile(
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
        const cuda::kernel::request_block_list
            request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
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
        float out[row_blocks][value_accums<head_dim>()] = {};
        attend_key_tiles<bf16, page_size>(
            tiles,
            request,
            key_map,
            lo,
            hi,
            p.key_offset,
            p.value_offset,
            head_dim,
            0,
            g,
            rotation,
            tile.used_blocks,
            p.scale,
            out,
            [&](int t, const float (&scores)[tiles_type::row_cols]) {
                if (weighted) {
                    add_segment_maxima<page_size>(tiles, key_map, t, lo, hi, scores, run_block, run_max, emitted);
                }
            },
            [&] {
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
        );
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
    cuda::kernel::token_list tokens;
    cuda::kernel::block_list blocks;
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
__global__ void __launch_bounds__(attention_threads, attention_ctas_per_sm<scalar_type>(head_dim)) draft_gqa(
    const draft_gqa_params<scalar_type> p
) {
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
    if (!cuda::kernel::find_tile(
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
    const cuda::kernel::request_block_list
        request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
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
    const key_rotation rotation = load_key_rotation<head_dim>(p.rope_turns, nullptr);
    float out[row_blocks][value_accums<head_dim>()] = {};
    attend_key_tiles<bf16, page_size>(
        tiles,
        request,
        key_map,
        lo,
        hi,
        p.key_offset,
        p.value_offset,
        head_dim,
        0,
        g,
        rotation,
        tile.used_blocks,
        p.scale,
        out,
        [](int, const float (&)[tiles_type::row_cols]) {},
        [] {}
    );
    if (p.output.splits == 1) {
        store_output(p.output.o, p.n_q_heads, p.group, tiles, request, tile, g, out);
    } else {
        store_partials(p.output.o_partial, p.output.m_partial, p.output.l_partial, cta, tiles, tile, out);
    }
}

}  // namespace kernel

at::Tensor
gqa(const at::Tensor& q,
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    mass_output& mass,
    at::Tensor& counters) {
    const std::int64_t n_kv_heads = blocks.sequence_offsets.dim() == 2 ? blocks.sequence_offsets.size(0) : 0;
    check_attention_inputs("gqa", q, tokens, blocks, n_kv_heads, key_offset, value_offset, max_context_window);
    assert(
        rope_turns.scalar_type() == at::kLong && rope_turns.dim() == 1 && rope_turns.size(0) == q.size(2) / 2 &&
        rope_turns.device() == q.device() && rope_turns.is_contiguous()
    );
    TORCH_CHECK(
        !k_norm_weight.has_value() ||
            (on_cuda(*k_norm_weight) && contiguous_of(*k_norm_weight, at::kFloat, 1) &&
             k_norm_weight->size(0) == q.size(2)),
        "gqa: k_norm_weight must be contiguous fp32 [head_dim] on CUDA"
    );
    check_mass("gqa", q, n_kv_heads, mass, counters);
    at::Tensor o = at::empty_like(q);
    if (tokens.request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const std::int64_t requests = tokens.request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<attention::supported_dtypes, attention::supported_page_dims, attention::supported_head_dims>(
        "gqa",
        {q.scalar_type(), blocks.page_size, q.size(2)},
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
            const cuda::kernel::token_list request_tokens = make_token_list(tokens);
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
                    .blocks = make_block_list(blocks),
                    .rope_turns = static_cast<const std::uint64_t*>(rope_turns.data_ptr()),
                    .k_norm_weight = k_norm_weight.has_value() ? k_norm_weight->data_ptr<float>() : nullptr,
                    .key_offset = key_offset,
                    .value_offset = value_offset,
                    .n_q_heads = static_cast<int>(q.size(1)),
                    .n_kv_heads = static_cast<int>(n_kv_heads),
                    .group = static_cast<int>(group),
                    .scale = static_cast<float>(scale),
                    .mass = make_mass_output(mass, counters),
                }
            );
            if (splits > 1) {
                launch<&kernel::combine_splits<scalar_type>>(
                    dependent,
                    base_ctas,
                    attention::cta_threads,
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
    const token_list& tokens,
    const block_list& blocks,
    std::int64_t key_offset,
    std::int64_t value_offset,
    std::int64_t max_context_window,
    const at::Tensor& rope_turns,
    double scale
) {
    const std::int64_t n_kv_heads = blocks.sequence_offsets.dim() == 2 ? blocks.sequence_offsets.size(0) : 0;
    check_attention_inputs("draft_gqa", q, tokens, blocks, n_kv_heads, key_offset, value_offset, max_context_window);
    assert(
        rope_turns.scalar_type() == at::kLong && rope_turns.dim() == 1 && rope_turns.size(0) == q.size(2) / 2 &&
        rope_turns.device() == q.device() && rope_turns.is_contiguous()
    );
    at::Tensor o = at::empty_like(q);
    if (tokens.request_offsets.size(0) == 1 || q.size(0) == 0) {
        return o;
    }
    const std::int64_t requests = tokens.request_offsets.size(0) - 1;
    const std::int64_t group = q.size(1) / n_kv_heads;
    dispatch<attention::supported_dtypes, attention::supported_page_dims, attention::supported_head_dims>(
        "draft_gqa",
        {q.scalar_type(), blocks.page_size, q.size(2)},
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
            const cuda::kernel::token_list request_tokens = make_token_list(tokens);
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
                    .blocks = make_block_list(blocks),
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
                    attention::cta_threads,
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
