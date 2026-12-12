#include "pulsarlm/core/mass.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
#include <cstdint>

namespace pulsarlm::core {
namespace {

constexpr int mass_threads = 256;

/*!
 * @brief The inputs of accumulate_mass on the GPU.
 */
struct accumulate_mass_params {
    float* mass_sums;  // [max_running_requests + 1, mass_columns]
    float* mass_norms;  // [max_running_requests + 1, kv_blocks]
    const std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    const std::int64_t* layout_mass_offsets;  // [layouts + 1, 2]
    const std::int64_t* layout_mass_widths;  // [layouts, 2]
    const std::int64_t* history_positions;  // [max_running_requests + 1]
    const std::int64_t* cycle_tokens;  // [max_running_requests + 1]
    const std::int64_t* mass_tokens;  // [max_running_requests + 1]
    const double* threshold_quantiles;  // [max_running_requests + 1]
    const double* attention_mass_decays;  // [max_running_requests + 1]
    const std::int32_t* request_ids;  // [requests]
    const std::int32_t* input_token_counts;  // [requests]
    const bool* reads_table_tokens;  // [requests]
    const std::int32_t* kept_counts;  // [requests]
    const std::int32_t* sequence_offsets;  // [layouts, requests + 1]
    const std::int64_t* sequence_mass_offsets;  // [layouts + 1, 2]
    const float* sequence_mass;  // [mass elements]
    const float* sequence_mass_norm;  // [mass norm elements]
    std::int64_t mass_columns;
    std::int64_t kv_blocks;
    int layouts;
    int requests;
    int max_decode_tokens;
};

// One CTA per layout along x and request of the step along y. The dynamic shared memory contains the coefficient of
// each column of the output, [max_decode_tokens].
__global__ void __launch_bounds__(mass_threads) accumulate_mass_blocks(const accumulate_mass_params p) {
    extern __shared__ float coefficients[];
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int d = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const std::int64_t request_id = p.request_ids[r];
    const std::int64_t blocks = p.block_counts[request_id * p.layouts + d];
    if (p.layout_mass_widths[d * 2] == 0 || blocks == 0) {
        return;
    }
    const std::int64_t h = p.history_positions[request_id];
    const std::int64_t c = p.cycle_tokens[request_id];
    const std::int64_t k = p.kept_counts[r];
    const std::int64_t cycle_end = (h / c + 1) * c;
    const std::int64_t window_start = cycle_end - p.mass_tokens[request_id];
    if (!(p.threshold_quantiles[request_id] > -INFINITY) || h + k <= window_start) {
        return;
    }

    const double a = p.attention_mass_decays[request_id];
    const bool reads_table_token = p.reads_table_tokens[r];
    const std::int64_t n = p.input_token_counts[r];
    const std::int64_t columns = reads_table_token ? k : (n <= p.max_decode_tokens ? n : 1);
    for (std::int64_t j = threadIdx.x; j < columns; j += mass_threads) {
        coefficients[j] = reads_table_token ? static_cast<float>(a * pow(1.0 - a, static_cast<double>(k - 1 - j)))
                                            : 1.0F;
    }
    __syncthreads();

    const std::int64_t t = h + k - (h > window_start ? h : cycle_end - c);
    const auto factor = static_cast<float>(pow(1.0 - a, static_cast<double>(t)));
    const std::int64_t query_heads = p.layout_mass_widths[d * 2] / p.max_decode_tokens;
    const std::int64_t mass_entries = blocks * query_heads;
    const std::int32_t* layout_sequence_offsets = p.sequence_offsets + d * (p.requests + 1);
    const std::int64_t first_segment_block = layout_sequence_offsets[r] - layout_sequence_offsets[0];
    float* sums = p.mass_sums + request_id * p.mass_columns + p.layout_mass_offsets[d * 2];
    float* norms = p.mass_norms + request_id * p.kv_blocks + p.layout_mass_offsets[d * 2 + 1];

    for (std::int64_t entry = threadIdx.x; entry < mass_entries + blocks; entry += mass_threads) {
        const bool norm = entry >= mass_entries;
        const std::int64_t i = norm ? entry - mass_entries : entry / query_heads;
        const std::int64_t q = norm ? 0 : entry % query_heads;
        const std::int64_t segment_block = first_segment_block + i;
        const float* values = norm
            ? p.sequence_mass_norm + p.sequence_mass_offsets[d * 2 + 1] + segment_block * p.max_decode_tokens
            : p.sequence_mass + p.sequence_mass_offsets[d * 2] + segment_block * p.max_decode_tokens * query_heads + q;
        const std::int64_t column_stride = norm ? 1 : query_heads;
        float step = 0.0F;
        for (std::int64_t j = 0; j < columns; j++) {
            step += coefficients[j] * values[j * column_stride];
        }
        float* cell = norm ? norms + i : sums + entry;
        *cell = *cell * factor + step;
    }
}

}  // namespace

void accumulate_mass(
    request_table& table,
    const step_change& change,
    const batch& b,
    const model_output& output,
    const at::Tensor& kept_counts,
    c10::cuda::CUDAStream stream
) {
    assert(kept_counts.scalar_type() == at::kInt && kept_counts.is_contiguous());
    assert(kept_counts.size(0) == change.request_ids.size(0));
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t mass_columns = table.mass_sums.size(1);
    const std::int64_t kv_blocks = table.mass_norms.size(1);
    const std::int64_t requests = change.request_ids.size(0);
    const std::int64_t layouts = table.block_counts.size(1);
    if (mass_columns + kv_blocks == 0) {
        return;
    }
    ops::cuda::launch<&accumulate_mass_blocks>(
        ops::cuda::dependent,
        ops::cuda::cta_grid(dim3(static_cast<unsigned>(layouts), static_cast<unsigned>(requests))),
        ops::cuda::cta_shape{.threads = mass_threads, .smem = table.max_decode_tokens * sizeof(float)},
        accumulate_mass_params{
            .mass_sums = table.mass_sums.data_ptr<float>(),
            .mass_norms = table.mass_norms.data_ptr<float>(),
            .block_counts = table.block_counts.const_data_ptr<std::int32_t>(),
            .layout_mass_offsets = table.layout_mass_offsets.const_data_ptr<std::int64_t>(),
            .layout_mass_widths = table.layout_mass_widths.const_data_ptr<std::int64_t>(),
            .history_positions = table.history_positions.const_data_ptr<std::int64_t>(),
            .cycle_tokens = table.cycle_tokens.const_data_ptr<std::int64_t>(),
            .mass_tokens = table.mass_tokens.const_data_ptr<std::int64_t>(),
            .threshold_quantiles = table.threshold_quantiles.const_data_ptr<double>(),
            .attention_mass_decays = table.attention_mass_decays.const_data_ptr<double>(),
            .request_ids = change.request_ids.const_data_ptr<std::int32_t>(),
            .input_token_counts = change.input_token_counts.const_data_ptr<std::int32_t>(),
            .reads_table_tokens = change.reads_table_tokens.const_data_ptr<bool>(),
            .kept_counts = kept_counts.const_data_ptr<std::int32_t>(),
            .sequence_offsets = b.sequence_offsets.const_data_ptr<std::int32_t>(),
            .sequence_mass_offsets = b.sequence_mass_offsets.const_data_ptr<std::int64_t>(),
            .sequence_mass = output.sequence_mass.const_data_ptr<float>(),
            .sequence_mass_norm = output.sequence_mass_norm.const_data_ptr<float>(),
            .mass_columns = mass_columns,
            .kv_blocks = kv_blocks,
            .layouts = static_cast<int>(layouts),
            .requests = static_cast<int>(requests),
            .max_decode_tokens = static_cast<int>(table.max_decode_tokens),
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace pulsarlm::core
