#pragma once

#include "pulsarlm/core/request_table.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace pulsarlm::core::testing {

/*!
 * @return The params of a request that samples the most likely token, without filters, without a seed and without
 * eviction.
 */
inline request_params make_greedy_params(std::uint64_t prefill_end_position, std::uint64_t max_generated_tokens) {
    return request_params{
        .temperature = 0.0F,
        .top_p = 2.0F,
        .top_k = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
        .seed = 0,
        .prefill_end_position = prefill_end_position,
        .max_generated_tokens = max_generated_tokens,
        .cycle_tokens = 1,
        .mass_tokens = 0,
        .mass_start_position = 0,
        .min_samples = 0,
        .threshold_quantile = -std::numeric_limits<double>::infinity(),
        .attention_mass_decay = 0.0,
        .sink_pages = 0,
        .working_pages = 0,
        .capacity_pages = 0,
    };
}

/*!
 * @brief Writes params to the request slot request_slot of table with write_request_params on the current stream, and
 * waits until the copy completes.
 */
inline void upload_request_params(request_table& table, std::uint32_t request_slot, const request_params& params) {
    const at::Tensor pinned = at::empty(
        {static_cast<std::int64_t>(sizeof(request_params))},
        at::TensorOptions().dtype(at::kByte).pinned_memory(true)
    );
    std::memcpy(pinned.data_ptr(), &params, sizeof(request_params));
    const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
    write_request_params(table, request_slot, *static_cast<const request_params*>(pinned.data_ptr()), stream);
    stream.synchronize();
}

/*!
 * @return The params of every request slot of table, the scratch request slot last, once the work that the current
 * stream has queued completes. Empty for a table without params.
 */
inline std::vector<request_params> download_request_params(const request_table& table) {
    std::vector<request_params> params(table.params.size());
    const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemcpyAsync(
        params.data(),
        table.params.data(),
        params.size() * sizeof(request_params),
        cudaMemcpyDeviceToHost,
        stream.stream()
    ));
    stream.synchronize();
    return params;
}

inline bool equal_request_params(const request_params& first, const request_params& second) {
    return first.temperature == second.temperature && first.top_p == second.top_p && first.top_k == second.top_k &&
        first.seed == second.seed && first.prefill_end_position == second.prefill_end_position &&
        first.max_generated_tokens == second.max_generated_tokens && first.cycle_tokens == second.cycle_tokens &&
        first.mass_tokens == second.mass_tokens && first.mass_start_position == second.mass_start_position &&
        first.min_samples == second.min_samples && first.threshold_quantile == second.threshold_quantile &&
        first.attention_mass_decay == second.attention_mass_decay && first.sink_pages == second.sink_pages &&
        first.working_pages == second.working_pages && first.capacity_pages == second.capacity_pages;
}

inline bool equal_request_params(std::span<const request_params> first, std::span<const request_params> second) {
    if (first.size() != second.size()) {
        return false;
    }
    for (std::size_t i = 0; i < first.size(); i++) {
        if (!equal_request_params(first[i], second[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace pulsarlm::core::testing
