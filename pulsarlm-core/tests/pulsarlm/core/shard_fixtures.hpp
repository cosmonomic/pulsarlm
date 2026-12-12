#pragma once

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/shard.hpp"
#include "pulsarlm/core/step_fixtures.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/eviction_policy.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/sampling_params.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::core::testing {

inline constexpr std::int64_t agreeing_draft_step = 1;
inline constexpr std::int64_t disagreeing_draft_step = 2;
inline constexpr std::size_t page_size = 4;

inline engine_shape shard_shape() {
    return engine_shape{
        .page_size = page_size,
        .max_decode_tokens = 2,
        .max_running_requests = 3,
        .max_context_window = 32,
        .max_prefill_tokens = 8,
    };
}

inline retry_policy single_attempt() {
    return retry_policy{
        .attempts = 1,
        .attempt_timeout = std::chrono::seconds(10),
        .first_delay = std::chrono::milliseconds(0),
        .max_delay = std::chrono::milliseconds(0),
    };
}

inline std::vector<block_descriptor>
successor_descriptors(model_layouts layouts, bool has_draft_model, std::size_t block_bytes) {
    std::vector<block_descriptor> descriptors = make_model_descriptors(layouts, block_bytes);
    if (has_draft_model) {
        const successor_draft_model draft_model(agreeing_draft_step);
        const std::span<const block_descriptor> draft_descriptors = draft_model.block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    return descriptors;
}

inline std::move_only_function<model_modules()>
successor_modules(model_layouts layouts, std::optional<std::int64_t> draft_step, std::size_t block_bytes) {
    return [layouts, draft_step, block_bytes]() {
        return model_modules{
            .model = std::make_unique<successor_model>(layouts, block_bytes),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = draft_step.has_value() ? std::make_unique<successor_draft_model>(*draft_step) : nullptr,
        };
    };
}

/*!
 * @brief A policy that evicts no page, whose first cycle end at shape.max_context_window tokens is after every input
 * token of the tests.
 */
inline eviction_policy policy_without_eviction() {
    const std::size_t context_window = shard_shape().max_context_window;
    return eviction_policy{
        .n_sink = 0,
        .n_working = context_window,
        .cycle_tokens = context_window,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 1.0 / 256,
    };
}

inline sampling_params greedy_sampling() {
    return sampling_params{.temperature = 0.0, .top_p = 1.0, .top_k = 0, .seed = 0};
}

inline eviction_policy capacity_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 4,
        .cycle_tokens = 4,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 16,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief A policy that evicts no page, with cycles of 2 pages.
 */
inline eviction_policy cycle_policy_without_eviction() {
    return eviction_policy{
        .n_sink = 0,
        .n_working = 8,
        .cycle_tokens = 8,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 1.0 / 256,
    };
}

inline constexpr std::int64_t mass_table_pages = 16;

/*!
 * @brief Sets the mass of the page at each RoPE position to 1 + (page % 3) with the norm 1, and to 0 with the norm 0
 * for the pages that start at cold_positions.
 */
inline void set_page_masses(
    const at::Tensor& page_masses,
    const at::Tensor& page_norms,
    const std::vector<std::int32_t>& cold_positions
) {
    std::vector<float> masses;
    std::vector<float> norms;
    for (std::int64_t page = 0; page < mass_table_pages; page++) {
        const bool cold = std::ranges::contains(cold_positions, static_cast<std::int32_t>(page * page_size));
        masses.push_back(cold ? 0.0F : static_cast<float>(1 + page % 3));
        norms.push_back(cold ? 0.0F : 1.0F);
    }
    page_masses.copy_(at::tensor(masses, at::kFloat).to(device));
    page_norms.copy_(at::tensor(norms, at::kFloat).to(device));
    c10::cuda::device_synchronize();
}

inline at::Tensor make_page_table() {
    return at::zeros({mass_table_pages}, at::device(device).dtype(at::kFloat));
}

inline std::move_only_function<model_modules()>
page_mass_modules(const at::Tensor& page_masses, const at::Tensor& page_norms, std::size_t max_decode_tokens) {
    return [page_masses, page_norms, max_decode_tokens]() {
        return model_modules{
            .model = std::make_unique<page_mass_model>(page_masses, page_norms, page_size, max_decode_tokens),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = nullptr,
        };
    };
}

inline std::move_only_function<model_modules()>
page_mass_modules(const at::Tensor& page_masses, const at::Tensor& page_norms) {
    return page_mass_modules(page_masses, page_norms, shard_shape().max_decode_tokens);
}

inline std::vector<std::int64_t> successors(std::int64_t first, std::size_t count) {
    std::vector<std::int64_t> tokens;
    for (std::size_t i = 0; i < count; i++) {
        tokens.push_back((first + static_cast<std::int64_t>(i)) % vocabulary);
    }
    return tokens;
}

}  // namespace pulsarlm::core::testing
