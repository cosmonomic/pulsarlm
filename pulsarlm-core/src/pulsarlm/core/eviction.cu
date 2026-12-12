#include "pulsarlm/core/eviction.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <cstddef>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>
#include <variant>
#include <vector>

namespace pulsarlm::core {
namespace {

constexpr int eviction_threads = 256;

template <typename kind_type, std::size_t index = 0> constexpr std::uint8_t kind_index() {
    if constexpr (std::is_same_v<std::variant_alternative_t<index, block_descriptor>, kind_type>) {
        return static_cast<std::uint8_t>(index);
    } else {
        return kind_index<kind_type, index + 1>();
    }
}

constexpr std::uint8_t kv_kind = kind_index<kv_block_descriptor>();
constexpr std::uint8_t sliding_window_kind = kind_index<sliding_window_block_descriptor>();
constexpr std::uint8_t recurrent_state_kind = kind_index<recurrent_state_block_descriptor>();

constexpr std::int64_t sample_part = 0;
constexpr std::int64_t eviction_part = 1;

struct maximum {
    __device__ double operator()(double a, double b) const {
        return fmax(a, b);
    }
};

__device__ int find_kv_layout(const std::uint8_t* layout_kinds, int layouts, int kv_index) {
    int kv_layouts_before = 0;
    for (int d = 0; d < layouts; d++) {
        if (layout_kinds[d] == kv_kind) {
            if (kv_layouts_before == kv_index) {
                return d;
            }
            kv_layouts_before++;
        }
    }
    return -1;
}

__device__ double head_score(double density, double mean, double m2, std::int64_t samples) {
    return (density - mean) / sqrt(m2 / static_cast<double>(samples - 1));
}

/*!
 * @return The largest head_score over the query heads with m2s above 0 of the block whose mass is sums and whose
 * norm is norm, or minus infinity when no query head has m2s above 0.
 */
__device__ double block_score(
    const float* sums,
    float norm,
    const double* means,
    const double* m2s,
    std::int64_t heads,
    std::int64_t samples
) {
    double best = -INFINITY;
    for (std::int64_t q = 0; q < heads; q++) {
        if (m2s[q] > 0.0) {
            const double density = static_cast<double>(sums[q]) / static_cast<double>(norm);
            best = fmax(best, head_score(density, means[q], m2s[q], samples));
        }
    }
    return best;
}

/*!
 * @return The largest score of part of block i of kv layout k of request r over the ranks that have a replica of
 * the layout. The kv layouts form groups of group_layouts consecutive layouts, the last of which can have fewer
 * layouts, and scores contains the groups one after another, each as [score_ranks, layouts of the group, requests, 2,
 * pages]. With one score rank, scores contains the scores of this GPU only.
 */
__device__ double replica_score(
    const double* scores,
    const std::int64_t* replica_layout_indices,
    int ranks,
    int own_rank,
    int score_ranks,
    int group_layouts,
    int requests,
    int kv_layouts,
    int pages,
    int r,
    std::int64_t part,
    int k,
    std::int64_t i
) {
    double best = -INFINITY;
    for (int g = 0; g < ranks; g++) {
        const std::int64_t replica = replica_layout_indices[k * ranks + g];
        if (replica < 0 || (score_ranks == 1 && g != own_rank)) {
            continue;
        }
        const std::int64_t score_rank = score_ranks == 1 ? 0 : g;
        const std::int64_t group_start = replica / group_layouts * group_layouts;
        const std::int64_t group_size = min(static_cast<std::int64_t>(group_layouts), kv_layouts - group_start);
        const std::int64_t layout_row = group_start * score_ranks + score_rank * group_size + replica - group_start;
        best = fmax(best, scores[((layout_row * requests + r) * 2 + part) * pages + i]);
    }
    return best;
}

/*!
 * @brief The inputs of sample_densities on the GPU.
 */
struct sample_densities_params {
    std::int64_t* density_counts;  // [max_running_requests + 1, kv_layouts]
    double* density_means;  // [max_running_requests + 1, request query heads]
    double* density_m2s;  // [max_running_requests + 1, request query heads]
    double* scores;  // [kv_layouts, requests, 2, pages]
    const float* mass_sums;  // [max_running_requests + 1, mass_columns]
    const float* mass_norms;  // [max_running_requests + 1, kv_blocks]
    const std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    const std::int64_t* layout_mass_offsets;  // [layouts + 1, 2]
    const std::int64_t* layout_head_offsets;  // [layouts + 1]
    const std::uint8_t* layout_kinds;  // [layouts]
    const std::int64_t* cycle_tokens;  // [max_running_requests + 1]
    const std::int32_t* sink_pages;  // [max_running_requests + 1]
    const double* threshold_quantiles;  // [max_running_requests + 1]
    const std::int64_t* min_samples;  // [max_running_requests + 1]
    const std::int32_t* evicting_request_ids;  // [requests]
    std::int64_t page_size;
    std::int64_t mass_columns;
    std::int64_t kv_blocks;
    std::int64_t request_query_heads;
    int layouts;
    int kv_layouts;
    int pages;
    int requests;
    int scratch_request_id;
};

// One CTA per evicting request along x and kv layout along y. The CTA adds the sampled blocks to the density moments
// in the order of the blocks, and writes the sample score of each sampled block and the eviction score of every block.
__global__ void __launch_bounds__(eviction_threads) sample_densities(const sample_densities_params p) {
    using block_reduce = cub::BlockReduce<double, eviction_threads>;
    __shared__ typename block_reduce::TempStorage reduce_storage;
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.evicting_request_ids[r];
    if (request_id == p.scratch_request_id || !(p.threshold_quantiles[request_id] > -INFINITY)) {
        return;
    }
    const int d = find_kv_layout(p.layout_kinds, p.layouts, k);
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    const std::int64_t cycle_pages = p.cycle_tokens[request_id] / p.page_size;
    const std::int64_t first_sampled = max(
        static_cast<std::int64_t>(p.sink_pages[request_id]),
        blocks - 2 * cycle_pages
    );
    const std::int64_t sampled_end = blocks - cycle_pages;
    const std::int64_t min_samples = p.min_samples[request_id];
    const std::int64_t heads = p.layout_head_offsets[d + 1] - p.layout_head_offsets[d];
    const float* sums = p.mass_sums + request_id * p.mass_columns + p.layout_mass_offsets[d * 2];
    const float* norms = p.mass_norms + request_id * p.kv_blocks + p.layout_mass_offsets[d * 2 + 1];
    double* means = p.density_means + request_id * p.request_query_heads + p.layout_head_offsets[d];
    double* m2s = p.density_m2s + request_id * p.request_query_heads + p.layout_head_offsets[d];
    std::int64_t* count = p.density_counts + request_id * p.kv_layouts + k;
    const std::int64_t score_row = static_cast<std::int64_t>(k) * p.requests + r;
    double* sample_scores = p.scores + (score_row * 2 + sample_part) * p.pages;
    double* eviction_scores = p.scores + (score_row * 2 + eviction_part) * p.pages;

    std::int64_t samples = *count;
    for (std::int64_t i = first_sampled; i < sampled_end; i++) {
        const float norm = norms[i];
        if (norm == 0.0F) {
            continue;
        }
        samples++;
        double best = -INFINITY;
        for (std::int64_t q = threadIdx.x; q < heads; q += eviction_threads) {
            const double density = static_cast<double>(sums[i * heads + q]) / static_cast<double>(norm);
            const double delta = density - means[q];
            means[q] += delta / static_cast<double>(samples);
            m2s[q] += delta * (density - means[q]);
            if (samples >= min_samples && m2s[q] > 0.0) {
                best = fmax(best, head_score(density, means[q], m2s[q], samples));
            }
        }
        best = block_reduce(reduce_storage).Reduce(best, maximum{});
        if (threadIdx.x == 0) {
            sample_scores[i] = best;
        }
        __syncthreads();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *count = samples;
    }
    if (samples < min_samples) {
        return;
    }
    for (std::int64_t i = threadIdx.x; i < blocks; i += eviction_threads) {
        if (norms[i] > 0.0F) {
            eviction_scores[i] = block_score(sums + i * heads, norms[i], means, m2s, heads, samples);
        }
    }
}

/*!
 * @brief The inputs of evict_by_score on the GPU.
 */
struct evict_by_score_params {
    std::int64_t* score_counts;  // [max_running_requests + 1, kv_layouts]
    double* score_means;  // [max_running_requests + 1, kv_layouts]
    double* score_m2s;  // [max_running_requests + 1, kv_layouts]
    bool* page_presence;  // [requests, layouts, pages]
    const double* scores;  // groups of [score_ranks, layouts of the group, requests, 2, pages]
    const std::int64_t* replica_layout_indices;  // [kv_layouts, ranks]
    const float* mass_norms;  // [max_running_requests + 1, kv_blocks]
    const std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    const std::int32_t* block_rope_positions;  // [max_running_requests + 1, request_blocks]
    const std::int32_t* layout_offsets;  // [layouts + 1]
    const std::int64_t* layout_mass_offsets;  // [layouts + 1, 2]
    const std::uint8_t* layout_kinds;  // [layouts]
    const std::int64_t* cycle_tokens;  // [max_running_requests + 1]
    const std::int32_t* sink_pages;  // [max_running_requests + 1]
    const std::int32_t* working_pages;  // [max_running_requests + 1]
    const double* threshold_quantiles;  // [max_running_requests + 1]
    const std::int64_t* min_samples;  // [max_running_requests + 1]
    const std::int32_t* evicting_request_ids;  // [requests]
    std::int64_t page_size;
    std::int64_t kv_blocks;
    std::int64_t request_blocks;
    int layouts;
    int kv_layouts;
    int pages;
    int ranks;
    int own_rank;
    int score_ranks;
    int group_layouts;
    int requests;
    int scratch_request_id;
};

// One CTA per evicting request along x and kv layout along y. Thread 0 adds the sample scores to the score moments in
// the order of the blocks, and then every thread marks the pages of the blocks that the layout keeps.
__global__ void __launch_bounds__(eviction_threads) evict_by_score(const evict_by_score_params p) {
    __shared__ bool evicts;
    __shared__ double threshold;
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.evicting_request_ids[r];
    if (request_id == p.scratch_request_id) {
        return;
    }
    const int d = find_kv_layout(p.layout_kinds, p.layouts, k);
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    const std::int64_t page_size = p.page_size;
    const std::int64_t sink_pages = p.sink_pages[request_id];
    const std::int64_t working_pages = p.working_pages[request_id];
    const double quantile = p.threshold_quantiles[request_id];
    const std::int64_t min_samples = p.min_samples[request_id];

    if (threadIdx.x == 0) {
        std::int64_t& count = p.score_counts[request_id * p.kv_layouts + k];
        double& mean = p.score_means[request_id * p.kv_layouts + k];
        double& m2 = p.score_m2s[request_id * p.kv_layouts + k];
        if (quantile > -INFINITY) {
            const std::int64_t cycle_pages = p.cycle_tokens[request_id] / page_size;
            for (std::int64_t i = max(sink_pages, blocks - 2 * cycle_pages); i < blocks - cycle_pages; i++) {
                const double score = replica_score(
                    p.scores,
                    p.replica_layout_indices,
                    p.ranks,
                    p.own_rank,
                    p.score_ranks,
                    p.group_layouts,
                    p.requests,
                    p.kv_layouts,
                    p.pages,
                    r,
                    sample_part,
                    k,
                    i
                );
                if (score > -INFINITY) {
                    count++;
                    const double delta = score - mean;
                    mean += delta / static_cast<double>(count);
                    m2 += delta * (score - mean);
                }
            }
        }
        evicts = quantile > -INFINITY && blocks > sink_pages + working_pages && count >= min_samples;
        threshold = evicts && quantile < INFINITY ? mean + quantile * sqrt(m2 / static_cast<double>(count - 1))
                                                  : INFINITY;
    }
    __syncthreads();

    const float* norms = p.mass_norms + request_id * p.kv_blocks + p.layout_mass_offsets[d * 2 + 1];
    const std::int32_t* positions = p.block_rope_positions + request_id * p.request_blocks + p.layout_offsets[d];
    bool* presence = p.page_presence + (static_cast<std::int64_t>(r) * p.layouts + d) * p.pages;
    for (std::int64_t i = threadIdx.x; i < blocks; i += eviction_threads) {
        bool kept = true;
        if (evicts && i >= sink_pages && i < blocks - working_pages) {
            const double score = replica_score(
                p.scores,
                p.replica_layout_indices,
                p.ranks,
                p.own_rank,
                p.score_ranks,
                p.group_layouts,
                p.requests,
                p.kv_layouts,
                p.pages,
                r,
                eviction_part,
                k,
                i
            );
            kept = norms[i] != 0.0F && !(score > -INFINITY && score < threshold);
        }
        presence[positions[i] / page_size] = kept;
    }
}

/*!
 * @brief The inputs of mark_every_page and mark_follower_pages on the GPU.
 */
struct mark_pages_params {
    bool* page_presence;  // [requests, layouts, pages]
    const bool* followed_layouts;  // [layouts, layouts]
    const std::uint8_t* layout_kinds;  // [layouts]
    const std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    const std::int32_t* block_rope_positions;  // [max_running_requests + 1, request_blocks]
    const std::int32_t* layout_offsets;  // [layouts + 1]
    const std::int32_t* evicting_request_ids;  // [requests]
    std::int64_t page_size;
    std::int64_t request_blocks;
    int layouts;
    int pages;
    int scratch_request_id;
};

__device__ bool follows_layouts(const bool* followed_layouts, int layouts, int d) {
    bool follows = false;
    for (int e = 0; e < layouts; e++) {
        follows = follows || followed_layouts[static_cast<std::int64_t>(d) * layouts + e];
    }
    return follows;
}

// One CTA per evicting request along x and layout along y. A layout of another kind than kv and recurrent state that
// follows no layout, such as a sliding window layout, keeps every block.
__global__ void __launch_bounds__(eviction_threads) mark_every_page(const mark_pages_params p) {
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.evicting_request_ids[r];
    const std::uint8_t kind = p.layout_kinds[d];
    if (request_id == p.scratch_request_id || kind == kv_kind || kind == recurrent_state_kind ||
        follows_layouts(p.followed_layouts, p.layouts, d)) {
        return;
    }
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    const std::int64_t page_size = p.page_size;
    const std::int32_t* positions = p.block_rope_positions + request_id * p.request_blocks + p.layout_offsets[d];
    bool* presence = p.page_presence + (static_cast<std::int64_t>(r) * p.layouts + d) * p.pages;
    for (std::int64_t i = threadIdx.x; i < blocks; i += eviction_threads) {
        presence[positions[i] / page_size] = true;
    }
}

// One CTA per evicting request along x and layout along y. A layout that follows other layouts keeps a block when a
// kv or sliding window layout that it follows keeps the page of the block.
__global__ void __launch_bounds__(eviction_threads) mark_follower_pages(const mark_pages_params p) {
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.evicting_request_ids[r];
    const bool* followed = p.followed_layouts + static_cast<std::int64_t>(d) * p.layouts;
    if (request_id == p.scratch_request_id || !follows_layouts(p.followed_layouts, p.layouts, d)) {
        return;
    }
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    const std::int64_t page_size = p.page_size;
    const std::int32_t* positions = p.block_rope_positions + request_id * p.request_blocks + p.layout_offsets[d];
    bool* request_presence = p.page_presence + static_cast<std::int64_t>(r) * p.layouts * p.pages;
    for (std::int64_t i = threadIdx.x; i < blocks; i += eviction_threads) {
        const std::int64_t page = positions[i] / page_size;
        bool kept = false;
        for (int e = 0; e < p.layouts; e++) {
            const bool page_layout = p.layout_kinds[e] == kv_kind || p.layout_kinds[e] == sliding_window_kind;
            kept = kept ||
                (followed[e] && page_layout && request_presence[static_cast<std::int64_t>(e) * p.pages + page]);
        }
        request_presence[static_cast<std::int64_t>(d) * p.pages + page] = kept;
    }
}

/*!
 * @brief The inputs of compact_lists on the GPU.
 */
struct compact_lists_params {
    std::int64_t* block_ptrs;  // [max_running_requests + 1, request_blocks]
    std::int32_t* block_rope_positions;  // [max_running_requests + 1, request_blocks]
    std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    float* mass_sums;  // [max_running_requests + 1, mass_columns]
    float* mass_norms;  // [max_running_requests + 1, kv_blocks]
    std::int64_t* rope_positions;  // [max_running_requests + 1]
    const std::int64_t* source_block_ptrs;  // [requests, request_blocks]
    const std::int32_t* source_rope_positions;  // [requests, request_blocks]
    const float* source_mass_sums;  // [requests, mass_columns]
    const float* source_mass_norms;  // [requests, kv_blocks]
    const bool* page_presence;  // [requests, layouts, pages]
    const std::int64_t* page_ranks;  // [requests, pages]
    const std::int64_t* page_counts;  // [requests]
    const std::int32_t* layout_offsets;  // [layouts + 1]
    const std::int64_t* layout_mass_offsets;  // [layouts + 1, 2]
    const std::int64_t* layout_head_offsets;  // [layouts + 1]
    const std::uint8_t* layout_kinds;  // [layouts]
    const std::int32_t* evicting_request_ids;  // [requests]
    std::int64_t page_size;
    std::int64_t request_blocks;
    std::int64_t mass_columns;
    std::int64_t kv_blocks;
    int layouts;
    int pages;
    int scratch_request_id;
};

// One CTA per evicting request along x and layout along y. The CTA moves the kept blocks of the layout up in the order
// of the blocks, in chunks of eviction_threads blocks, and gives each kept block the RoPE position of its page.
__global__ void __launch_bounds__(eviction_threads) compact_lists(const compact_lists_params p) {
    using block_scan = cub::BlockScan<int, eviction_threads>;
    __shared__ typename block_scan::TempStorage scan_storage;
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.evicting_request_ids[r];
    if (request_id == p.scratch_request_id) {
        return;
    }
    const std::int64_t page_size = p.page_size;
    if (d == 0 && threadIdx.x == 0) {
        p.rope_positions[request_id] = p.page_counts[r] * page_size;
    }
    if (p.layout_kinds[d] == recurrent_state_kind) {
        return;
    }
    const bool kv_layout = p.layout_kinds[d] == kv_kind;
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    const std::int64_t heads = p.layout_head_offsets[d + 1] - p.layout_head_offsets[d];
    const std::int64_t list_offset = p.layout_offsets[d];
    const std::int64_t sums_offset = p.layout_mass_offsets[d * 2];
    const std::int64_t norms_offset = p.layout_mass_offsets[d * 2 + 1];
    const bool* presence = p.page_presence + (static_cast<std::int64_t>(r) * p.layouts + d) * p.pages;
    const std::int64_t* page_ranks = p.page_ranks + static_cast<std::int64_t>(r) * p.pages;
    const std::int64_t* source_ptrs = p.source_block_ptrs + r * p.request_blocks + list_offset;
    const std::int32_t* source_positions = p.source_rope_positions + r * p.request_blocks + list_offset;
    const float* source_sums = p.source_mass_sums + r * p.mass_columns + sums_offset;
    const float* source_norms = p.source_mass_norms + r * p.kv_blocks + norms_offset;
    std::int64_t* ptrs = p.block_ptrs + request_id * p.request_blocks + list_offset;
    std::int32_t* positions = p.block_rope_positions + request_id * p.request_blocks + list_offset;
    float* sums = p.mass_sums + request_id * p.mass_columns + sums_offset;
    float* norms = p.mass_norms + request_id * p.kv_blocks + norms_offset;

    std::int64_t kept_count = 0;
    for (std::int64_t chunk = 0; chunk < blocks; chunk += eviction_threads) {
        const std::int64_t i = chunk + threadIdx.x;
        std::int64_t page_rank = -1;
        int kept = 0;
        if (i < blocks) {
            const std::int64_t page = source_positions[i] / page_size;
            page_rank = page_ranks[page];
            kept = presence[page] && page_rank >= 0 ? 1 : 0;
        }
        int kept_before = 0;
        int chunk_kept = 0;
        block_scan(scan_storage).ExclusiveSum(kept, kept_before, chunk_kept);
        if (kept != 0) {
            const std::int64_t j = kept_count + kept_before;
            ptrs[j] = source_ptrs[i];
            positions[j] = static_cast<std::int32_t>(page_rank * page_size);
            if (kv_layout) {
                norms[j] = source_norms[i];
                for (std::int64_t q = 0; q < heads; q++) {
                    sums[j * heads + q] = source_sums[i * heads + q];
                }
            }
        }
        kept_count += chunk_kept;
        __syncthreads();
    }
    if (kv_layout) {
        for (std::int64_t j = kept_count + threadIdx.x; j < blocks; j += eviction_threads) {
            norms[j] = 0.0F;
            for (std::int64_t q = 0; q < heads; q++) {
                sums[j * heads + q] = 0.0F;
            }
        }
    }
    if (threadIdx.x == 0) {
        p.block_counts[request_id * p.layouts + d] = static_cast<std::int32_t>(kept_count);
    }
}

/*!
 * @return int64 [requests, pages], the rank of each page of each evicting request that stays after the capacity
 * rule among the pages that stay, or -1 for a page that does not stay.
 */
at::Tensor rank_kept_pages(const request_table& table, const at::Tensor& request_ids, const at::Tensor& listed_pages) {
    const at::Tensor sink_pages = table.sink_pages.index_select(0, request_ids).to(at::kLong).unsqueeze(1);
    const at::Tensor working_pages = table.working_pages.index_select(0, request_ids).to(at::kLong).unsqueeze(1);
    const at::Tensor capacity_pages = table.capacity_pages.index_select(0, request_ids).to(at::kLong).unsqueeze(1);
    const at::Tensor cycle_pages = at::div(
                                       table.cycle_tokens.index_select(0, request_ids),
                                       static_cast<std::int64_t>(table.page_size),
                                       "floor"
    )
                                       .unsqueeze(1);

    const at::Tensor listed_counts = listed_pages.sum(1, true, at::kLong);
    const at::Tensor listed_ranks = at::cumsum(listed_pages, 1, at::kLong) - 1;
    const at::Tensor unprotected = listed_pages & listed_ranks.ge(sink_pages) &
        listed_ranks.lt(listed_counts - working_pages);
    const at::Tensor excess = at::where(
        capacity_pages.gt(0),
        (listed_counts - (capacity_pages - cycle_pages)).clamp_min(0),
        at::zeros_like(capacity_pages)
    );
    const at::Tensor removed = unprotected & at::cumsum(unprotected, 1, at::kLong).le(excess);
    const at::Tensor kept_pages = listed_pages & removed.logical_not();
    return at::where(kept_pages, at::cumsum(kept_pages, 1, at::kLong) - 1, -1);
}

/*!
 * @return The largest number of kv layouts whose scores comm.captures_all_gather accepts in one tensor, at most
 * kv_layouts, or 0 when not even the scores of one kv layout fit.
 */
std::int64_t find_gather_group_layouts(const communicator& comm, std::int64_t kv_layouts, std::size_t layout_bytes) {
    for (std::int64_t group_layouts = kv_layouts; group_layouts > 0; group_layouts--) {
        if (comm.captures_all_gather(static_cast<std::size_t>(group_layouts) * layout_bytes)) {
            return group_layouts;
        }
    }
    return 0;
}

/*!
 * @param scores fp64 [kv_layouts, requests, 2, pages], the scores of this GPU.
 * @return The scores of every rank, one all_gather for each group of group_layouts consecutive kv layouts, the groups
 * one after another.
 */
at::Tensor gather_scores(const at::Tensor& scores, std::int64_t group_layouts, const communicator& comm) {
    const std::int64_t kv_layouts = scores.size(0);
    std::vector<at::Tensor> groups;
    for (std::int64_t group_start = 0; group_start < kv_layouts; group_start += group_layouts) {
        const at::Tensor group = scores.narrow(0, group_start, std::min(group_layouts, kv_layouts - group_start));
        // The NCCL path of communicator::all_gather has no fp64 type, and a gather copies the bytes unchanged.
        groups.push_back(comm.all_gather(group.view(at::kLong)).view(at::kDouble));
    }
    return at::cat(groups);
}

}  // namespace

void evict_pages(
    request_table& table,
    const step_change& change,
    const communicator& comm,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t requests = change.evicting_request_ids.size(0);
    const std::int64_t layouts = table.block_counts.size(1);
    if (requests == 0 || layouts == 0) {
        return;
    }
    const std::int64_t kv_layouts = table.density_counts.size(1);
    const std::int64_t kv_blocks = table.mass_norms.size(1);
    const auto pages = static_cast<std::int64_t>(table.context_pages);
    const auto page_size = static_cast<std::int64_t>(table.page_size);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t mass_columns = table.mass_sums.size(1);
    const auto ranks = static_cast<std::int64_t>(comm.size());
    const auto scratch_request_id = static_cast<int>(table.block_counts.size(0) - 1);
    const at::Tensor request_ids = change.evicting_request_ids.to(at::kLong);
    const at::Tensor source_positions = table.block_rope_positions.index_select(0, request_ids);
    const at::TensorOptions options = table.block_ptrs.options();
    const dim3 kv_grid(static_cast<unsigned>(requests), static_cast<unsigned>(kv_layouts));
    const dim3 layout_grid(static_cast<unsigned>(requests), static_cast<unsigned>(layouts));

    at::Tensor page_presence = at::zeros({requests, layouts, pages}, options.dtype(at::kBool));
    if (kv_layouts > 0) {
        at::Tensor scores = at::full(
            {kv_layouts, requests, 2, pages},
            -std::numeric_limits<double>::infinity(),
            options.dtype(at::kDouble)
        );
        ops::cuda::launch<&sample_densities>(
            ops::cuda::dependent,
            ops::cuda::cta_grid(kv_grid),
            eviction_threads,
            sample_densities_params{
                .density_counts = table.density_counts.data_ptr<std::int64_t>(),
                .density_means = table.density_means.data_ptr<double>(),
                .density_m2s = table.density_m2s.data_ptr<double>(),
                .scores = scores.data_ptr<double>(),
                .mass_sums = table.mass_sums.const_data_ptr<float>(),
                .mass_norms = table.mass_norms.const_data_ptr<float>(),
                .block_counts = table.block_counts.const_data_ptr<std::int32_t>(),
                .layout_mass_offsets = table.layout_mass_offsets.const_data_ptr<std::int64_t>(),
                .layout_head_offsets = table.layout_head_offsets.const_data_ptr<std::int64_t>(),
                .layout_kinds = table.layout_kinds.const_data_ptr<std::uint8_t>(),
                .cycle_tokens = table.cycle_tokens.const_data_ptr<std::int64_t>(),
                .sink_pages = table.sink_pages.const_data_ptr<std::int32_t>(),
                .threshold_quantiles = table.threshold_quantiles.const_data_ptr<double>(),
                .min_samples = table.min_samples.const_data_ptr<std::int64_t>(),
                .evicting_request_ids = change.evicting_request_ids.const_data_ptr<std::int32_t>(),
                .page_size = page_size,
                .mass_columns = mass_columns,
                .kv_blocks = kv_blocks,
                .request_query_heads = table.density_means.size(1),
                .layouts = static_cast<int>(layouts),
                .kv_layouts = static_cast<int>(kv_layouts),
                .pages = static_cast<int>(pages),
                .requests = static_cast<int>(requests),
                .scratch_request_id = scratch_request_id,
            }
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const bool gathers = table.has_replica_layouts && ranks > 1;
        const std::int64_t group_layouts = gathers ? find_gather_group_layouts(
                                                         comm,
                                                         kv_layouts,
                                                         static_cast<std::size_t>(requests * 2 * pages) * sizeof(double)
                                                     )
                                                   : kv_layouts;
        assert(group_layouts >= 1);
        const at::Tensor gathered_scores = gathers ? gather_scores(scores, group_layouts, comm) : scores;
        ops::cuda::launch<&evict_by_score>(
            ops::cuda::dependent,
            ops::cuda::cta_grid(kv_grid),
            eviction_threads,
            evict_by_score_params{
                .score_counts = table.score_counts.data_ptr<std::int64_t>(),
                .score_means = table.score_means.data_ptr<double>(),
                .score_m2s = table.score_m2s.data_ptr<double>(),
                .page_presence = page_presence.data_ptr<bool>(),
                .scores = gathered_scores.const_data_ptr<double>(),
                .replica_layout_indices = table.replica_layout_indices.const_data_ptr<std::int64_t>(),
                .mass_norms = table.mass_norms.const_data_ptr<float>(),
                .block_counts = table.block_counts.const_data_ptr<std::int32_t>(),
                .block_rope_positions = table.block_rope_positions.const_data_ptr<std::int32_t>(),
                .layout_offsets = table.layout_offsets.const_data_ptr<std::int32_t>(),
                .layout_mass_offsets = table.layout_mass_offsets.const_data_ptr<std::int64_t>(),
                .layout_kinds = table.layout_kinds.const_data_ptr<std::uint8_t>(),
                .cycle_tokens = table.cycle_tokens.const_data_ptr<std::int64_t>(),
                .sink_pages = table.sink_pages.const_data_ptr<std::int32_t>(),
                .working_pages = table.working_pages.const_data_ptr<std::int32_t>(),
                .threshold_quantiles = table.threshold_quantiles.const_data_ptr<double>(),
                .min_samples = table.min_samples.const_data_ptr<std::int64_t>(),
                .evicting_request_ids = change.evicting_request_ids.const_data_ptr<std::int32_t>(),
                .page_size = page_size,
                .kv_blocks = kv_blocks,
                .request_blocks = request_blocks,
                .layouts = static_cast<int>(layouts),
                .kv_layouts = static_cast<int>(kv_layouts),
                .pages = static_cast<int>(pages),
                .ranks = static_cast<int>(ranks),
                .own_rank = static_cast<int>(comm.rank()),
                .score_ranks = gathers ? static_cast<int>(ranks) : 1,
                .group_layouts = static_cast<int>(group_layouts),
                .requests = static_cast<int>(requests),
                .scratch_request_id = scratch_request_id,
            }
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const mark_pages_params mark_params{
        .page_presence = page_presence.data_ptr<bool>(),
        .followed_layouts = table.followed_layouts.const_data_ptr<bool>(),
        .layout_kinds = table.layout_kinds.const_data_ptr<std::uint8_t>(),
        .block_counts = table.block_counts.const_data_ptr<std::int32_t>(),
        .block_rope_positions = table.block_rope_positions.const_data_ptr<std::int32_t>(),
        .layout_offsets = table.layout_offsets.const_data_ptr<std::int32_t>(),
        .evicting_request_ids = change.evicting_request_ids.const_data_ptr<std::int32_t>(),
        .page_size = page_size,
        .request_blocks = request_blocks,
        .layouts = static_cast<int>(layouts),
        .pages = static_cast<int>(pages),
        .scratch_request_id = scratch_request_id,
    };
    ops::cuda::launch<&mark_every_page>(
        ops::cuda::dependent,
        ops::cuda::cta_grid(layout_grid),
        eviction_threads,
        mark_params
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    ops::cuda::launch<&mark_follower_pages>(
        ops::cuda::dependent,
        ops::cuda::cta_grid(layout_grid),
        eviction_threads,
        mark_params
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor listed_pages = page_presence.any(1).to(at::kFloat);
    if (ranks > 1) {
        // p2p_group reduces only rows of a multiple of 16 bytes, which is 4 fp32 pages.
        const std::int64_t padded_pages = (pages + 3) / 4 * 4;
        at::Tensor padded_listed_pages = at::constant_pad_nd(listed_pages, {0, padded_pages - pages});
        comm.all_reduce(padded_listed_pages);
        listed_pages = padded_listed_pages.narrow(1, 0, pages);
    }
    const at::Tensor page_ranks = rank_kept_pages(table, request_ids, listed_pages.gt(0));
    const at::Tensor page_counts = page_ranks.amax(1) + 1;

    const at::Tensor source_block_ptrs = table.block_ptrs.index_select(0, request_ids);
    const at::Tensor source_mass_sums = table.mass_sums.index_select(0, request_ids);
    const at::Tensor source_mass_norms = table.mass_norms.index_select(0, request_ids);
    ops::cuda::launch<&compact_lists>(
        ops::cuda::dependent,
        ops::cuda::cta_grid(layout_grid),
        eviction_threads,
        compact_lists_params{
            .block_ptrs = table.block_ptrs.data_ptr<std::int64_t>(),
            .block_rope_positions = table.block_rope_positions.data_ptr<std::int32_t>(),
            .block_counts = table.block_counts.data_ptr<std::int32_t>(),
            .mass_sums = table.mass_sums.data_ptr<float>(),
            .mass_norms = table.mass_norms.data_ptr<float>(),
            .rope_positions = table.rope_positions.data_ptr<std::int64_t>(),
            .source_block_ptrs = source_block_ptrs.const_data_ptr<std::int64_t>(),
            .source_rope_positions = source_positions.const_data_ptr<std::int32_t>(),
            .source_mass_sums = source_mass_sums.const_data_ptr<float>(),
            .source_mass_norms = source_mass_norms.const_data_ptr<float>(),
            .page_presence = page_presence.const_data_ptr<bool>(),
            .page_ranks = page_ranks.const_data_ptr<std::int64_t>(),
            .page_counts = page_counts.const_data_ptr<std::int64_t>(),
            .layout_offsets = table.layout_offsets.const_data_ptr<std::int32_t>(),
            .layout_mass_offsets = table.layout_mass_offsets.const_data_ptr<std::int64_t>(),
            .layout_head_offsets = table.layout_head_offsets.const_data_ptr<std::int64_t>(),
            .layout_kinds = table.layout_kinds.const_data_ptr<std::uint8_t>(),
            .evicting_request_ids = change.evicting_request_ids.const_data_ptr<std::int32_t>(),
            .page_size = page_size,
            .request_blocks = request_blocks,
            .mass_columns = mass_columns,
            .kv_blocks = kv_blocks,
            .layouts = static_cast<int>(layouts),
            .pages = static_cast<int>(pages),
            .scratch_request_id = scratch_request_id,
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

double normal_quantile(double probability) noexcept {
    assert(probability >= 0.0 && probability <= 1.0);
    if (probability == 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (probability == 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    constexpr double a[] = {
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00
    };
    constexpr double b[] = {
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01
    };
    constexpr double c[] = {
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00
    };
    constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    constexpr double tail_probability = 0.02425;
    double x = 0.0;
    if (probability < tail_probability || probability > 1.0 - tail_probability) {
        const double q = std::sqrt(-2.0 * std::log(probability < tail_probability ? probability : 1.0 - probability));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
        if (probability > 1.0 - tail_probability) {
            x = -x;
        }
    } else {
        const double q = probability - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const double e = 0.5 * std::erfc(-x / std::numbers::sqrt2) - probability;
    const double u = e * std::sqrt(2.0 * std::numbers::pi) * std::exp(x * x / 2.0);
    return x - u / (1.0 + x * u / 2.0);
}

}  // namespace pulsarlm::core
