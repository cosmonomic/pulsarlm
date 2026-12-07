#include "pulsarlm/ops/cuda/attention/qsa.hpp"

#include "pulsarlm/ops/cuda/attention/attention_kernel.cuh"
#include "pulsarlm/ops/cuda/attention/inputs.hpp"
#include "pulsarlm/ops/cuda/attention/key_groups.hpp"
#include "pulsarlm/ops/cuda/attention/splits.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/rope_tables.hpp"

#include <ATen/ATen.h>

#include <math_constants.h>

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

/*!
 * @return The keys of the key groups that input token token of the request selects for KV head g.
 */
__device__ __forceinline__ selected_keys find_selected_keys(
    const key_group_selection& selection,
    int rows,
    const cuda::kernel::request_blocks& request,
    int token,
    int g
) {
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
 * @brief The inputs of one launch of qsa, laid out as gqa_params without the key norm and with the key-group
 * selection.
 */
template <typename scalar_type> struct qsa_params {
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
    if (cuda::kernel::find_tile(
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
        const cuda::kernel::request_blocks
            request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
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
            attention::cp_async_wait<1>();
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
            attention::cp_async_wait<1>();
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
    cuda::kernel::token_list tokens;
    cuda::kernel::block_list blocks;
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
    if (!cuda::kernel::find_tile(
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
    const cuda::kernel::request_blocks request = cuda::kernel::find_request_blocks<page_size>(p.tokens, p.blocks, r, g);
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
        attention::cp_async_wait<1>();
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
        attention::cp_async_wait<1>();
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

}  // namespace kernel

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
    dispatch<reduced_floating_dtypes, attention::supported_page_dims, attention::supported_head_dims>(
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
            const cuda::kernel::token_list request_tokens{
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
    dispatch<reduced_floating_dtypes, attention::supported_page_dims, attention::supported_head_dims>(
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
            const cuda::kernel::token_list request_tokens{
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
