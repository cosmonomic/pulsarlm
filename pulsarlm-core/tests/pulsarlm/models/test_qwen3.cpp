#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::models::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr std::int64_t n_layers = 2;
constexpr std::int64_t n_heads = 4;
constexpr std::int64_t n_kv_heads = 2;
constexpr std::int64_t group = n_heads / n_kv_heads;
constexpr std::int64_t head_dim = 64;
constexpr std::int64_t hidden_dim = 128;
constexpr std::int64_t intermediate = 256;
constexpr std::int64_t vocab_size = 300;
constexpr std::int64_t page_size = 16;
constexpr std::int64_t history = 40;
constexpr std::int64_t requests = 2;
constexpr std::int64_t draft_slots = 1;
constexpr std::int64_t max_running_requests = 3;
constexpr std::int64_t max_context_window = 48;
constexpr double norm_tolerance = 1e-5;

const dense_config config{
    .vocab_size = vocab_size,
    .n_layers = n_layers,
    .n_heads = n_heads,
    .n_kv_heads = n_kv_heads,
    .head_dim = head_dim,
    .rope = {.theta = 1e6},
    .rms_norm_eps = 1e-6,
    .tie_word_embeddings = true,
};

std::string layer_prefix(std::int64_t layer) {
    return "model.layers." + std::to_string(layer) + ".";
}

/*!
 * @brief Random weights of a Qwen3 model with tied embeddings, with the names of Hugging Face, in dtype on the GPU.
 */
weight_map make_weights(at::ScalarType dtype) {
    at::manual_seed(11);
    weight_map weights;
    auto add = [&](const std::string& name, const at::Tensor& weight) {
        weights.emplace(name, weight.to(at::device(device).dtype(dtype)));
    };
    auto projection = [](std::int64_t rows, std::int64_t columns) {
        return at::randn({rows, columns}) / std::sqrt(static_cast<double>(columns));
    };
    auto norm = [](std::int64_t size) { return 1.0 + 0.1 * at::randn({size}); };
    add("model.embed_tokens.weight", at::randn({vocab_size, hidden_dim}));
    add("model.norm.weight", norm(hidden_dim));
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        const std::string prefix = layer_prefix(layer);
        add(prefix + "input_layernorm.weight", norm(hidden_dim));
        add(prefix + "post_attention_layernorm.weight", norm(hidden_dim));
        add(prefix + "self_attn.q_proj.weight", projection(n_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.k_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.v_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.o_proj.weight", projection(hidden_dim, n_heads * head_dim));
        add(prefix + "self_attn.q_norm.weight", norm(head_dim));
        add(prefix + "self_attn.k_norm.weight", norm(head_dim));
        add(prefix + "mlp.gate_proj.weight", projection(intermediate, hidden_dim));
        add(prefix + "mlp.up_proj.weight", projection(intermediate, hidden_dim));
        add(prefix + "mlp.down_proj.weight", projection(hidden_dim, intermediate));
    }
    return weights;
}

/*!
 * @brief Two requests of history tokens each, which both run the prefill chunks [0, 21) and [21, 37) and then the
 * single-token decodes at 37, 38 and 39.
 */
model_schedule make_schedule() {
    at::manual_seed(17);
    model_schedule schedule{
        .tokens = {},
        .steps = {},
        .page_size = page_size,
        .draft_slots = draft_slots,
        .max_running_requests = max_running_requests,
        .max_context_window = max_context_window,
    };
    for (std::int64_t request = 0; request < requests; request++) {
        const at::Tensor tokens = at::randint(vocab_size, {history}, at::dtype(at::kLong));
        schedule.tokens.emplace_back(tokens.data_ptr<std::int64_t>(), tokens.data_ptr<std::int64_t>() + history);
    }
    for (const request_chunk& chunk : {request_chunk{0, 21}, {21, 37}, {37, 38}, {38, 39}, {39, 40}}) {
        schedule.steps.emplace_back(static_cast<std::size_t>(requests), chunk);
    }
    return schedule;
}

dense_output dense_qwen3(const weight_map& weights, const std::vector<std::int64_t>& tokens) {
    auto weight = [&](const std::string& name) { return weights.at(name).to(at::kFloat); };
    const auto count = static_cast<std::int64_t>(tokens.size());
    const double eps = config.rms_norm_eps;
    const at::ScalarType dtype = weights.at("model.embed_tokens.weight").scalar_type();
    auto rounded = [&](const at::Tensor& tensor) { return tensor.to(dtype).to(at::kFloat); };
    dense_output dense;
    at::Tensor x = weight("model.embed_tokens.weight").index_select(0, ops::testing::int64_device(tokens));
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        const std::string prefix = layer_prefix(layer);
        const at::Tensor h = rms_norm(x, weight(prefix + "input_layernorm.weight"), eps);
        const at::Tensor q = rounded(rms_norm(
            at::linear(h, weight(prefix + "self_attn.q_proj.weight")).view({count, n_heads, head_dim}),
            weight(prefix + "self_attn.q_norm.weight"),
            eps
        ));
        const at::Tensor k = rounded(rms_norm(
            at::linear(h, weight(prefix + "self_attn.k_proj.weight")).view({count, n_kv_heads, head_dim}),
            weight(prefix + "self_attn.k_norm.weight"),
            eps
        ));
        const at::Tensor v = at::linear(h, weight(prefix + "self_attn.v_proj.weight"))
                                 .view({count, n_kv_heads, head_dim});
        const auto [output, scores] = causal_attention(q, k, v, config.rope);
        dense.keys.push_back(k);
        dense.values.push_back(v);
        dense.scores.push_back(scores);
        x = x + at::linear(output, weight(prefix + "self_attn.o_proj.weight"));
        x = x +
            swiglu_mlp(
                rms_norm(x, weight(prefix + "post_attention_layernorm.weight"), eps),
                weight(prefix + "mlp.gate_proj.weight"),
                weight(prefix + "mlp.up_proj.weight"),
                weight(prefix + "mlp.down_proj.weight")
            );
    }
    dense.hidden = x;
    dense.logits = at::linear(rms_norm(x, weight("model.norm.weight"), eps), weight("model.embed_tokens.weight"));
    return dense;
}

/*!
 * @brief The byte offsets of the keys and of the values in a block, followed by the bytes of a block.
 */
std::array<std::size_t, 3> kv_block_offsets(at::ScalarType dtype) {
    const std::size_t tensor_bytes = static_cast<std::size_t>(page_size * head_dim) * c10::elementSize(dtype);
    return block_offsets({tensor_bytes, tensor_bytes});
}

/*!
 * @brief The layer and the global KV head of each layout of a rank, in the order of the descriptors.
 */
std::vector<std::pair<std::int64_t, std::int64_t>>
check_descriptors(const rank_result& result, std::int64_t rank, std::int64_t size, at::ScalarType dtype) {
    const auto [first_kv_head, last_kv_head] = local_kv_heads(config, rank, size);
    std::vector<std::uint32_t> expected_ids;
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
            expected_ids.push_back(static_cast<std::uint32_t>(layer * n_kv_heads + head));
        }
    }
    std::vector<std::uint32_t> ids;
    std::vector<std::pair<std::int64_t, std::int64_t>> layer_heads;
    for (const block_descriptor& descriptor : result.descriptors) {
        const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
        REQUIRE(kv != nullptr);
        CHECK(kv->bytes == kv_block_offsets(dtype)[2]);
        CHECK(kv->query_heads == static_cast<std::size_t>(group));
        ids.push_back(kv->layout_id);
        layer_heads.emplace_back(kv->layout_id / n_kv_heads, kv->layout_id % n_kv_heads);
    }
    std::sort(ids.begin(), ids.end());
    REQUIRE(ids == expected_ids);
    return layer_heads;
}

void check_hidden(
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<dense_output>& dense,
    double tolerance
) {
    std::vector<at::Tensor> actual;
    std::vector<at::Tensor> expected;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        actual.push_back(
            step.hidden.slice(0, step.batch.request_offsets[request], step.batch.request_offsets[request + 1])
        );
        expected.push_back(dense[request].hidden.slice(0, first, last).cpu());
    }
    CHECK(max_relative_error(at::cat(actual), at::cat(expected)) < tolerance);
}

void check_logits(
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<dense_output>& dense,
    const std::pair<std::int64_t, std::int64_t>& vocab_rows,
    double tolerance
) {
    const auto [first_token_id, last_token_id] = vocab_rows;
    std::vector<at::Tensor> expected;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        const std::int64_t rows = std::min(last - first, draft_slots);
        expected.push_back(
            dense[request].logits.slice(0, last - rows, last).slice(1, first_token_id, last_token_id).cpu()
        );
    }
    const at::Tensor expected_logits = at::cat(expected);
    REQUIRE(step.logits.size(0) == expected_logits.size(0));
    REQUIRE(step.logits.size(1) >= last_token_id - first_token_id);
    CHECK(max_relative_error(step.logits.slice(1, 0, last_token_id - first_token_id), expected_logits) < tolerance);
}

void check_mass(
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<dense_output>& dense,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& layer_heads,
    std::int64_t rank,
    std::int64_t size,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layer_heads.size(); layout++) {
        const auto [layer, kv_head] = layer_heads[layout];
        const auto [first_column, last_column] = mass_columns(config, rank, size, kv_head);
        CAPTURE(layer, kv_head);
        std::vector<at::Tensor> actual_mass;
        std::vector<at::Tensor> expected_mass;
        std::vector<at::Tensor> actual_norm;
        std::vector<at::Tensor> expected_norm;
        for (std::size_t request = 0; request < chunks.size(); request++) {
            const std::int64_t columns = defined_mass_columns(chunks[request], draft_slots);
            const at::Tensor scores = dense[request].scores[static_cast<std::size_t>(layer)].slice(
                0,
                kv_head * group + first_column,
                kv_head * group + last_column
            );
            const auto [mass, norm] = reference_block_mass(
                scores,
                chunks[request],
                step.batch.blocks(layout, request),
                page_size,
                draft_slots
            );
            actual_mass.push_back(step.batch.request_mass(step.sequence_mass, layout, request, draft_slots, group)
                                      .slice(1, 0, columns)
                                      .slice(2, first_column, last_column)
                                      .flatten());
            expected_mass.push_back(mass.slice(1, 0, columns).flatten());
            actual_norm.push_back(step.batch.request_mass_norm(step.sequence_mass_norm, layout, request, draft_slots)
                                      .slice(1, 0, columns)
                                      .flatten());
            expected_norm.push_back(norm.slice(1, 0, columns).flatten());
        }
        CHECK(max_relative_error(at::cat(actual_mass), at::cat(expected_mass)) < tolerance);
        CHECK(max_relative_error(at::cat(actual_norm), at::cat(expected_norm)) < norm_tolerance);
    }
}

/*!
 * @brief Checks the keys and the values in the blocks of the rank after the last step, which contain every position
 * of every request.
 */
void check_stored_keys_and_values(
    const rank_result& result,
    const std::vector<dense_output>& dense,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& layer_heads,
    at::ScalarType dtype,
    double tolerance
) {
    const std::array<std::size_t, 3> offsets = kv_block_offsets(dtype);
    for (std::size_t layout = 0; layout < layer_heads.size(); layout++) {
        const auto [layer, kv_head] = layer_heads[layout];
        CAPTURE(layer, kv_head);
        std::vector<at::Tensor> keys;
        std::vector<at::Tensor> expected_keys;
        std::vector<at::Tensor> values;
        std::vector<at::Tensor> expected_values;
        for (std::size_t request = 0; request < static_cast<std::size_t>(requests); request++) {
            for (const auto& [block_offset, start] : result.lists[layout][request]) {
                const std::int64_t positions = std::min(page_size, history - start);
                if (positions <= 0) {
                    continue;
                }
                auto stored = [&](std::size_t offset) {
                    return ops::testing::view_bytes(
                               result.memory,
                               block_offset + static_cast<std::int64_t>(offset),
                               dtype,
                               {page_size, head_dim}
                    )
                        .slice(0, 0, positions)
                        .to(at::kFloat);
                };
                auto reference = [&](const std::vector<at::Tensor>& per_layer) {
                    return per_layer[static_cast<std::size_t>(layer)]
                        .slice(0, start, start + positions)
                        .select(1, kv_head)
                        .cpu();
                };
                keys.push_back(stored(offsets[0]));
                expected_keys.push_back(reference(dense[request].keys));
                values.push_back(stored(offsets[1]));
                expected_values.push_back(reference(dense[request].values));
            }
        }
        CHECK(max_relative_error(at::cat(keys), at::cat(expected_keys)) < tolerance);
        CHECK(max_relative_error(at::cat(values), at::cat(expected_values)) < tolerance);
    }
}

void check_rank(
    const rank_result& result,
    const model_schedule& schedule,
    const std::vector<dense_output>& dense,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype,
    double tolerance
) {
    CAPTURE(rank);
    CHECK_FALSE(result.has_draft_model);
    const std::int64_t rows = local_vocab_rows(vocab_size, size);
    const std::pair<std::int64_t, std::int64_t> vocab_rows{rank * rows, std::min((rank + 1) * rows, vocab_size)};
    REQUIRE(result.vocab_rows == vocab_rows);
    const std::vector<std::pair<std::int64_t, std::int64_t>> layer_heads = check_descriptors(result, rank, size, dtype);
    for (std::size_t step = 0; step < schedule.steps.size(); step++) {
        const std::vector<request_chunk>& chunks = schedule.steps[step];
        CAPTURE(chunks[0].first, chunks[0].second);
        check_hidden(result.steps[step], chunks, dense, tolerance);
        check_logits(result.steps[step], chunks, dense, vocab_rows, tolerance);
        check_mass(result.steps[step], chunks, dense, layer_heads, rank, size, tolerance);
    }
    check_stored_keys_and_values(result, dense, layer_heads, dtype, tolerance);
}

void check_against_dense(at::ScalarType dtype, double tolerance, std::int64_t size) {
    const weight_map weights = make_weights(dtype);
    const model_schedule schedule = make_schedule();
    std::vector<dense_output> dense;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        dense.push_back(dense_qwen3(weights, tokens));
    }
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, config, rank, size));
    }
    c10::cuda::device_synchronize();
    const std::vector<rank_result> results = run_schedule(model_config{"qwen3", config}, sliced, schedule);
    for (std::int64_t rank = 0; rank < size; rank++) {
        check_rank(results[static_cast<std::size_t>(rank)], schedule, dense, rank, size, dtype, tolerance);
    }
}

}  // namespace

TEST_CASE("qwen3 on 1, 2 and 4 ranks matches a dense reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_dense(at::kHalf, 4e-3, size);
}

TEST_CASE("qwen3 on 1, 2 and 4 ranks matches a dense reference in bf16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_dense(at::kBFloat16, 1e-2, size);
}

}  // namespace pulsarlm::models::testing
