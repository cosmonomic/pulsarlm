#pragma once

#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/request_blocks.cuh"

#include <ATen/ATen.h>

#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

namespace pulsarlm::ops::cuda::attention {

// CTA width of the combine kernel.
constexpr int cta_threads = 128;

}  // namespace pulsarlm::ops::cuda::attention

namespace pulsarlm::ops::cuda::attention::kernel {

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
 * @brief The inputs of one launch of combine_splits, where rows is the number of rows of a query tile of the attention
 * kernel.
 */
template <typename scalar_type> struct combine_splits_params {
    cuda::kernel::token_list tokens;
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
__global__ void __launch_bounds__(attention::cta_threads) combine_splits(const combine_splits_params<scalar_type> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int tid = threadIdx.x;
    const int g = blockIdx.x % p.n_kv_heads;
    const int tile = blockIdx.x / p.n_kv_heads;
    int r;
    int tile_in_request;
    if (!cuda::kernel::find_tile(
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
    for (int i = tid; i < rows_used * p.head_dim; i += attention::cta_threads) {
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

}  // namespace pulsarlm::ops::cuda::attention::kernel

namespace pulsarlm::ops::cuda::attention {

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
 * @return The partial outputs fp32 [rows, head_dim], row maxima fp32 [rows] and row sums fp32 [rows] of the splits,
 * or undefined tensors with one split.
 */
inline std::tuple<at::Tensor, at::Tensor, at::Tensor>
split_partials(const at::Tensor& q, std::int64_t splits, std::int64_t rows, std::int64_t head_dim) {
    if (splits == 1) {
        return {};
    }
    const auto options = q.options().dtype(at::kFloat);
    return {at::empty({rows, head_dim}, options), at::empty({rows}, options), at::empty({rows}, options)};
}

inline float* float_data(const at::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

}  // namespace pulsarlm::ops::cuda::attention
