#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::models::testing {

/*!
 * @brief The sizes of the dense models under test, with 4 query heads and 2 KV heads, so that 4 ranks repeat each KV
 * head.
 */
namespace dense_sizes {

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
constexpr std::int64_t max_decode_tokens = 1;
constexpr std::int64_t max_running_requests = 3;
constexpr std::int64_t max_context_window = 48;
constexpr double norm_tolerance = 1e-5;

}  // namespace dense_sizes

inline dense_config make_dense_config(const ops::rope_parameters& rope, bool tie_word_embeddings) {
    return dense_config{
        .vocab_size = dense_sizes::vocab_size,
        .n_layers = dense_sizes::n_layers,
        .n_heads = dense_sizes::n_heads,
        .n_kv_heads = dense_sizes::n_kv_heads,
        .head_dim = dense_sizes::head_dim,
        .rope = rope,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = tie_word_embeddings,
    };
}

inline std::string layer_prefix(std::int64_t layer) {
    return "model.layers." + std::to_string(layer) + ".";
}

/*!
 * @brief Adds weight to weights under name, in dtype on the GPU.
 */
inline void add_weight(weight_map& weights, const std::string& name, const at::Tensor& weight, at::ScalarType dtype) {
    weights.emplace(name, weight.to(at::device(device).dtype(dtype)));
}

inline at::Tensor random_projection(std::int64_t rows, std::int64_t columns) {
    return at::randn({rows, columns}) / std::sqrt(static_cast<double>(columns));
}

inline at::Tensor random_norm(std::int64_t size) {
    return 1.0 + 0.1 * at::randn({size});
}

/*!
 * @brief Random weights with the names of Hugging Face of a dense model without q/k norms and biases, in dtype on the
 * GPU. lm_head.weight is present when config does not tie the embeddings.
 */
inline weight_map make_dense_weights(const dense_config& config, at::ScalarType dtype) {
    using namespace dense_sizes;
    weight_map weights;
    add_weight(weights, "model.embed_tokens.weight", at::randn({vocab_size, hidden_dim}), dtype);
    add_weight(weights, "model.norm.weight", random_norm(hidden_dim), dtype);
    if (!config.tie_word_embeddings) {
        add_weight(weights, "lm_head.weight", random_projection(vocab_size, hidden_dim), dtype);
    }
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        const std::string prefix = layer_prefix(layer);
        add_weight(weights, prefix + "input_layernorm.weight", random_norm(hidden_dim), dtype);
        add_weight(weights, prefix + "post_attention_layernorm.weight", random_norm(hidden_dim), dtype);
        add_weight(
            weights,
            prefix + "self_attn.q_proj.weight",
            random_projection(n_heads * head_dim, hidden_dim),
            dtype
        );
        add_weight(
            weights,
            prefix + "self_attn.k_proj.weight",
            random_projection(n_kv_heads * head_dim, hidden_dim),
            dtype
        );
        add_weight(
            weights,
            prefix + "self_attn.v_proj.weight",
            random_projection(n_kv_heads * head_dim, hidden_dim),
            dtype
        );
        add_weight(
            weights,
            prefix + "self_attn.o_proj.weight",
            random_projection(hidden_dim, n_heads * head_dim),
            dtype
        );
        add_weight(weights, prefix + "mlp.gate_proj.weight", random_projection(intermediate, hidden_dim), dtype);
        add_weight(weights, prefix + "mlp.up_proj.weight", random_projection(intermediate, hidden_dim), dtype);
        add_weight(weights, prefix + "mlp.down_proj.weight", random_projection(hidden_dim, intermediate), dtype);
    }
    return weights;
}

/*!
 * @brief Two requests of history tokens each, which both run the prefill chunks [0, 21) and [21, 37) and then the
 * single-token decodes at 37, 38 and 39.
 */
inline model_schedule make_dense_schedule() {
    using namespace dense_sizes;
    at::manual_seed(17);
    model_schedule schedule{
        .tokens = {},
        .steps = {},
        .page_size = page_size,
        .max_decode_tokens = max_decode_tokens,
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

/*!
 * @brief The fp32 reference of a dense model over one sequence, for the weights of make_dense_weights plus the
 * optional weights q_proj.bias, k_proj.bias, v_proj.bias, q_norm.weight and k_norm.weight of each layer. The
 * reference applies each optional weight that weights contains.
 *
 * The queries and the keys are rounded to the dtype of the weights after the q/k norm, as the model holds them.
 */
inline dense_output
dense_reference(const dense_config& config, const weight_map& weights, const std::vector<std::int64_t>& tokens) {
    using namespace dense_sizes;
    auto weight = [&](const std::string& name) { return weights.at(name).to(at::kFloat); };
    auto optional_weight = [&](const std::string& name) {
        return weights.contains(name) ? std::optional<at::Tensor>(weight(name)) : std::nullopt;
    };
    const auto count = static_cast<std::int64_t>(tokens.size());
    const double eps = config.rms_norm_eps;
    const at::ScalarType dtype = weights.at("model.embed_tokens.weight").scalar_type();
    auto rounded = [&](const at::Tensor& tensor) { return tensor.to(dtype).to(at::kFloat); };
    auto projection = [&](const at::Tensor& h, const std::string& prefix, std::int64_t heads) {
        return at::linear(h, weight(prefix + ".weight"), optional_weight(prefix + ".bias"))
            .view({count, heads, head_dim});
    };
    auto head_norm = [&](const at::Tensor& x, const std::string& name) {
        const std::optional<at::Tensor> norm = optional_weight(name);
        return norm ? rms_norm(x, *norm, eps) : x;
    };
    dense_output dense;
    at::Tensor x = weight("model.embed_tokens.weight").index_select(0, ops::testing::int64_device(tokens));
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        const std::string prefix = layer_prefix(layer);
        const at::Tensor h = rms_norm(x, weight(prefix + "input_layernorm.weight"), eps);
        const at::Tensor q = rounded(
            head_norm(projection(h, prefix + "self_attn.q_proj", n_heads), prefix + "self_attn.q_norm.weight")
        );
        const at::Tensor k = rounded(
            head_norm(projection(h, prefix + "self_attn.k_proj", n_kv_heads), prefix + "self_attn.k_norm.weight")
        );
        const at::Tensor v = projection(h, prefix + "self_attn.v_proj", n_kv_heads);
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
    dense.hidden = rms_norm(x, weight("model.norm.weight"), eps);
    const std::string head = config.tie_word_embeddings ? "model.embed_tokens.weight" : "lm_head.weight";
    dense.logits = at::linear(dense.hidden, weight(head));
    return dense;
}

/*!
 * @brief The byte offsets of the keys and of the values in a block, followed by the bytes of a block.
 */
inline std::array<std::size_t, 3> kv_block_offsets(at::ScalarType dtype) {
    using namespace dense_sizes;
    const std::size_t tensor_bytes = static_cast<std::size_t>(page_size * head_dim) * c10::elementSize(dtype);
    return block_offsets({tensor_bytes, tensor_bytes});
}

/*!
 * @brief The layer and the global KV head of each layout of a rank, in the order of the descriptors.
 */
inline std::vector<std::pair<std::int64_t, std::int64_t>> check_descriptors(
    const dense_config& config,
    const rank_result& result,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype
) {
    using namespace dense_sizes;
    const auto [first_kv_head, last_kv_head] = local_kv_heads(config.n_kv_heads, rank, size);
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
        const auto [first_column, last_column] = mass_columns(
            config.n_heads,
            config.n_kv_heads,
            rank,
            size,
            kv->layout_id % n_kv_heads
        );
        CHECK(kv->query_heads == static_cast<std::size_t>(last_column - first_column));
        ids.push_back(kv->layout_id);
        layer_heads.emplace_back(kv->layout_id / n_kv_heads, kv->layout_id % n_kv_heads);
    }
    std::sort(ids.begin(), ids.end());
    REQUIRE(ids == expected_ids);
    return layer_heads;
}

inline void check_hidden(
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

inline void check_logits(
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
        const std::int64_t rows = std::min(last - first, dense_sizes::max_decode_tokens);
        expected.push_back(
            dense[request].logits.slice(0, last - rows, last).slice(1, first_token_id, last_token_id).cpu()
        );
    }
    const at::Tensor expected_logits = at::cat(expected);
    REQUIRE(step.logits.size(0) == expected_logits.size(0));
    REQUIRE(step.logits.size(1) >= last_token_id - first_token_id);
    CHECK(max_relative_error(step.logits.slice(1, 0, last_token_id - first_token_id), expected_logits) < tolerance);
}

inline void check_mass(
    const dense_config& config,
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<dense_output>& dense,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& layer_heads,
    std::int64_t rank,
    std::int64_t size,
    double tolerance
) {
    using namespace dense_sizes;
    for (std::size_t layout = 0; layout < layer_heads.size(); layout++) {
        const auto [layer, kv_head] = layer_heads[layout];
        const auto [first_column, last_column] = mass_columns(config.n_heads, config.n_kv_heads, rank, size, kv_head);
        CAPTURE(layer, kv_head);
        std::vector<at::Tensor> actual_mass;
        std::vector<at::Tensor> expected_mass;
        std::vector<at::Tensor> actual_norm;
        std::vector<at::Tensor> expected_norm;
        for (std::size_t request = 0; request < chunks.size(); request++) {
            const std::int64_t columns = defined_mass_columns(chunks[request], max_decode_tokens);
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
                max_decode_tokens
            );
            actual_mass.push_back(
                step.batch
                    .request_mass(step.sequence_mass, layout, request, max_decode_tokens, last_column - first_column)
                    .slice(1, 0, columns)
                    .flatten()
            );
            expected_mass.push_back(mass.slice(1, 0, columns).flatten());
            actual_norm.push_back(step.batch
                                      .request_mass_norm(step.sequence_mass_norm, layout, request, max_decode_tokens)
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
inline void check_stored_keys_and_values(
    const rank_result& result,
    const std::vector<dense_output>& dense,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& layer_heads,
    at::ScalarType dtype,
    double tolerance
) {
    using namespace dense_sizes;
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

inline void check_dense_rank(
    const dense_config& config,
    const rank_result& result,
    const model_schedule& schedule,
    const std::vector<dense_output>& dense,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype,
    double tolerance
) {
    using namespace dense_sizes;
    CAPTURE(rank);
    CHECK_FALSE(result.has_draft_model);
    const std::int64_t rows = local_vocab_rows(vocab_size, size);
    const std::pair<std::int64_t, std::int64_t> vocab_rows{rank * rows, std::min((rank + 1) * rows, vocab_size)};
    REQUIRE(result.vocab_rows == vocab_rows);
    const std::vector<std::pair<std::int64_t, std::int64_t>>
        layer_heads = check_descriptors(config, result, rank, size, dtype);
    for (std::size_t step = 0; step < schedule.steps.size(); step++) {
        const std::vector<request_chunk>& chunks = schedule.steps[step];
        CAPTURE(chunks[0].first, chunks[0].second);
        check_hidden(result.steps[step], chunks, dense, tolerance);
        check_logits(result.steps[step], chunks, dense, vocab_rows, tolerance);
        check_mass(config, result.steps[step], chunks, dense, layer_heads, rank, size, tolerance);
    }
    check_stored_keys_and_values(result, dense, layer_heads, dtype, tolerance);
}

/*!
 * @brief Runs the dense model architecture with weights on size ranks over make_dense_schedule, and checks every rank
 * against dense_reference.
 */
inline void check_against_dense_reference(
    const std::string& architecture,
    const dense_config& config,
    const weight_map& weights,
    at::ScalarType dtype,
    double tolerance,
    std::int64_t size
) {
    const model_schedule schedule = make_dense_schedule();
    std::vector<dense_output> dense;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        dense.push_back(dense_reference(config, weights, tokens));
    }
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, config, rank, size));
    }
    c10::cuda::device_synchronize();
    const std::vector<rank_result> results = run_schedule(model_config{architecture, config}, sliced, schedule);
    for (std::int64_t rank = 0; rank < size; rank++) {
        check_dense_rank(
            config,
            results[static_cast<std::size_t>(rank)],
            schedule,
            dense,
            rank,
            size,
            dtype,
            tolerance
        );
    }
}

}  // namespace pulsarlm::models::testing
