#include "pulsarlm/core/request_table.hpp"

#include "pulsarlm/ops/cuda/launch.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
#include <cstdint>

namespace pulsarlm::core {
namespace {

constexpr int gather_threads = 128;

/*!
 * @brief The inputs of gather_values on the GPU.
 */
struct gather_values_params {
    float* temperatures;  // [requests]
    float* top_p;  // [requests]
    std::int64_t* top_k;  // [requests]
    std::int64_t* seeds;  // [requests]
    std::int64_t* prefill_end_positions;  // [requests]
    std::int64_t* max_generated_tokens;  // [requests]
    std::int64_t* cycle_tokens;  // [requests]
    std::int64_t* mass_tokens;  // [requests]
    std::int64_t* mass_start_positions;  // [requests]
    std::int64_t* min_samples;  // [requests]
    double* threshold_quantiles;  // [requests]
    double* attention_mass_decays;  // [requests]
    std::int32_t* sink_pages;  // [requests]
    std::int32_t* working_pages;  // [requests]
    std::int32_t* capacity_pages;  // [requests]
    const request_params* params;  // [max_running_requests + 1]
    const std::int32_t* request_slots;  // [requests]
    int requests;
};

// One thread per request slot of request_slots.
__global__ void __launch_bounds__(gather_threads) gather_values(const gather_values_params p) {
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int r = static_cast<int>(blockIdx.x) * gather_threads + static_cast<int>(threadIdx.x);
    if (r >= p.requests) {
        return;
    }
    const request_params params = p.params[p.request_slots[r]];
    p.temperatures[r] = params.temperature;
    p.top_p[r] = params.top_p;
    p.top_k[r] = static_cast<std::int64_t>(params.top_k);
    p.seeds[r] = static_cast<std::int64_t>(params.seed);
    p.prefill_end_positions[r] = static_cast<std::int64_t>(params.prefill_end_position);
    p.max_generated_tokens[r] = static_cast<std::int64_t>(params.max_generated_tokens);
    p.cycle_tokens[r] = static_cast<std::int64_t>(params.cycle_tokens);
    p.mass_tokens[r] = static_cast<std::int64_t>(params.mass_tokens);
    p.mass_start_positions[r] = static_cast<std::int64_t>(params.mass_start_position);
    p.min_samples[r] = static_cast<std::int64_t>(params.min_samples);
    p.threshold_quantiles[r] = params.threshold_quantile;
    p.attention_mass_decays[r] = params.attention_mass_decay;
    p.sink_pages[r] = static_cast<std::int32_t>(params.sink_pages);
    p.working_pages[r] = static_cast<std::int32_t>(params.working_pages);
    p.capacity_pages[r] = static_cast<std::int32_t>(params.capacity_pages);
}

}  // namespace

step_request_params
gather_request_params(const request_table& table, const at::Tensor& request_slots, c10::cuda::CUDAStream stream) {
    assert(request_slots.scalar_type() == at::kInt && request_slots.is_contiguous());
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t requests = request_slots.size(0);
    const at::TensorOptions options = request_slots.options();
    step_request_params gathered{
        .temperatures = at::empty({requests}, options.dtype(at::kFloat)),
        .top_p = at::empty({requests}, options.dtype(at::kFloat)),
        .top_k = at::empty({requests}, options.dtype(at::kLong)),
        .seeds = at::empty({requests}, options.dtype(at::kLong)),
        .prefill_end_positions = at::empty({requests}, options.dtype(at::kLong)),
        .max_generated_tokens = at::empty({requests}, options.dtype(at::kLong)),
        .cycle_tokens = at::empty({requests}, options.dtype(at::kLong)),
        .mass_tokens = at::empty({requests}, options.dtype(at::kLong)),
        .mass_start_positions = at::empty({requests}, options.dtype(at::kLong)),
        .min_samples = at::empty({requests}, options.dtype(at::kLong)),
        .threshold_quantiles = at::empty({requests}, options.dtype(at::kDouble)),
        .attention_mass_decays = at::empty({requests}, options.dtype(at::kDouble)),
        .sink_pages = at::empty({requests}, options.dtype(at::kInt)),
        .working_pages = at::empty({requests}, options.dtype(at::kInt)),
        .capacity_pages = at::empty({requests}, options.dtype(at::kInt)),
    };
    if (requests == 0) {
        return gathered;
    }
    ops::cuda::launch<&gather_values>(
        ops::cuda::dependent,
        ops::cuda::cta_grid((requests + gather_threads - 1) / gather_threads),
        gather_threads,
        gather_values_params{
            .temperatures = gathered.temperatures.data_ptr<float>(),
            .top_p = gathered.top_p.data_ptr<float>(),
            .top_k = gathered.top_k.data_ptr<std::int64_t>(),
            .seeds = gathered.seeds.data_ptr<std::int64_t>(),
            .prefill_end_positions = gathered.prefill_end_positions.data_ptr<std::int64_t>(),
            .max_generated_tokens = gathered.max_generated_tokens.data_ptr<std::int64_t>(),
            .cycle_tokens = gathered.cycle_tokens.data_ptr<std::int64_t>(),
            .mass_tokens = gathered.mass_tokens.data_ptr<std::int64_t>(),
            .mass_start_positions = gathered.mass_start_positions.data_ptr<std::int64_t>(),
            .min_samples = gathered.min_samples.data_ptr<std::int64_t>(),
            .threshold_quantiles = gathered.threshold_quantiles.data_ptr<double>(),
            .attention_mass_decays = gathered.attention_mass_decays.data_ptr<double>(),
            .sink_pages = gathered.sink_pages.data_ptr<std::int32_t>(),
            .working_pages = gathered.working_pages.data_ptr<std::int32_t>(),
            .capacity_pages = gathered.capacity_pages.data_ptr<std::int32_t>(),
            .params = table.params.data(),
            .request_slots = request_slots.const_data_ptr<std::int32_t>(),
            .requests = static_cast<int>(requests),
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return gathered;
}

}  // namespace pulsarlm::core
