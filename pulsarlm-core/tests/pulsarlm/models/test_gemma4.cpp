#include "pulsarlm/model.hpp"
#include "pulsarlm/models/gemma4_config.hpp"
#include "pulsarlm/models/model_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::models::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr auto sliding = gemma4_layer_type::sliding_attention;
constexpr auto full = gemma4_layer_type::full_attention;
constexpr std::int64_t hidden_dim = 128;
constexpr std::int64_t intermediate = 256;
constexpr std::int64_t vocab_size = 300;
constexpr std::int64_t n_experts = 8;
constexpr std::int64_t moe_intermediate = 32;
constexpr std::int64_t page_size = 16;
constexpr std::int64_t history = 40;
constexpr std::int64_t requests = 2;
constexpr std::int64_t draft_slots = 1;
constexpr std::int64_t max_running_requests = 3;
constexpr std::int64_t max_context_window = 48;
constexpr double norm_tolerance = 1e-5;
// The mass is the largest score of a block at the attention scale 1, so bf16 rounding of the queries and the keys
// reaches it unscaled, and at 4 ranks each rank checks a single query head of a KV head.
constexpr double mass_tolerance_bf16 = 5e-2;
// The hidden state after the final norm has the same scale in every row, so its largest value is close to its typical
// value, and the rounding error that the gates and norms of each layer accumulate is a larger fraction of it.
constexpr double hidden_tolerance_fp16 = 1e-2;
constexpr double hidden_tolerance_bf16 = 5e-2;
const std::string text_prefix = "model.language_model.";

gemma4_config base_config() {
    return gemma4_config{
        .vocab_size = vocab_size,
        .hidden_size = hidden_dim,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 64,
        .global_n_kv_heads = 2,
        .global_head_dim = 128,
        .attention_k_eq_v = false,
        .layer_types = {},
        .sliding_window = 6,
        .sliding_rope = {.theta = 1e4},
        .full_rope = {.theta = 1e6, .partial_rotary_factor = 0.25},
        .rms_norm_eps = 1e-6,
        .final_logit_softcapping = 30.0,
        .num_kv_shared_layers = 0,
        .hidden_size_per_layer_input = 0,
        .enable_moe_block = false,
        .top_k_experts = 0,
    };
}

/*!
 * @brief Per-layer inputs, and a sliding window layer and a full attention layer that read the layouts of earlier
 * layers, with MLPs of twice the width.
 */
gemma4_config shared_kv_config() {
    gemma4_config config = base_config();
    config.layer_types = {sliding, sliding, full, sliding, full};
    config.num_kv_shared_layers = 2;
    config.hidden_size_per_layer_input = 16;
    return config;
}

/*!
 * @brief Full attention layers that store one KV head as values only, and sliding window layers with two KV heads.
 */
gemma4_config values_only_config() {
    gemma4_config config = base_config();
    config.layer_types = {sliding, sliding, full, sliding, sliding, full};
    config.attention_k_eq_v = true;
    config.global_n_kv_heads = 1;
    config.sliding_window = 20;
    return config;
}

/*!
 * @brief Routed experts beside every MLP, over values-only full attention layers.
 */
gemma4_config moe_config(std::int64_t top_k_experts) {
    gemma4_config config = values_only_config();
    config.layer_types = {sliding, sliding, full};
    config.global_n_kv_heads = 2;
    config.enable_moe_block = true;
    config.top_k_experts = top_k_experts;
    return config;
}

std::int64_t n_layers(const gemma4_config& config) {
    return static_cast<std::int64_t>(config.layer_types.size());
}

bool is_sliding(const gemma4_config& config, std::int64_t layer) {
    return config.layer_types[static_cast<std::size_t>(layer)] == sliding;
}

bool writes_layouts(const gemma4_config& config, std::int64_t layer) {
    return layer < n_layers(config) - config.num_kv_shared_layers;
}

std::int64_t layer_head_dim(const gemma4_config& config, std::int64_t layer) {
    return is_sliding(config, layer) ? config.head_dim : config.global_head_dim;
}

std::int64_t layer_kv_heads(const gemma4_config& config, std::int64_t layer) {
    return is_sliding(config, layer) ? config.n_kv_heads : config.global_n_kv_heads;
}

bool values_only(const gemma4_config& config, std::int64_t layer) {
    return config.attention_k_eq_v && !is_sliding(config, layer);
}

/*!
 * @brief The layer whose layouts layer reads: layer itself, or for a KV-shared layer the last earlier layer of its
 * kind that writes layouts.
 */
std::int64_t source_layer(const gemma4_config& config, std::int64_t layer) {
    if (writes_layouts(config, layer)) {
        return layer;
    }
    std::int64_t source = n_layers(config) - config.num_kv_shared_layers - 1;
    while (is_sliding(config, source) != is_sliding(config, layer)) {
        source--;
    }
    return source;
}

/*!
 * @brief The layers that read the layouts of source, source first, in layer order.
 */
std::vector<std::int64_t> readers(const gemma4_config& config, std::int64_t source) {
    std::vector<std::int64_t> layers;
    for (std::int64_t layer = 0; layer < n_layers(config); layer++) {
        if (source_layer(config, layer) == source) {
            layers.push_back(layer);
        }
    }
    return layers;
}

std::string layer_prefix(std::int64_t layer) {
    return "layers." + std::to_string(layer) + ".";
}

/*!
 * @brief Random weights of a Gemma 4 model with the names of Hugging Face under model.language_model, in dtype on the
 * GPU.
 */
weight_map make_weights(const gemma4_config& config, at::ScalarType dtype) {
    at::manual_seed(11);
    weight_map weights;
    auto add = [&](const std::string& name, const at::Tensor& weight) {
        weights.emplace(text_prefix + name, weight.to(at::device(device).dtype(dtype)));
    };
    auto projection = [](std::int64_t rows, std::int64_t columns) {
        return at::randn({rows, columns}) / std::sqrt(static_cast<double>(columns));
    };
    auto norm = [](std::int64_t size) { return 1.0 + 0.1 * at::randn({size}); };
    add("embed_tokens.weight", at::randn({vocab_size, hidden_dim}) / std::sqrt(static_cast<double>(hidden_dim)));
    add("norm.weight", norm(hidden_dim));
    const std::int64_t width = config.hidden_size_per_layer_input;
    if (width > 0) {
        add("embed_tokens_per_layer.weight",
            at::randn({vocab_size, n_layers(config) * width}) / std::sqrt(static_cast<double>(width)));
        add("per_layer_model_projection.weight", projection(n_layers(config) * width, hidden_dim));
        add("per_layer_projection_norm.weight", norm(width));
    }
    for (std::int64_t layer = 0; layer < n_layers(config); layer++) {
        const std::string prefix = layer_prefix(layer);
        const std::int64_t head_dim = layer_head_dim(config, layer);
        const std::int64_t kv_heads = layer_kv_heads(config, layer);
        const std::int64_t mlp = writes_layouts(config, layer) ? intermediate : 2 * intermediate;
        add(prefix + "input_layernorm.weight", norm(hidden_dim));
        add(prefix + "post_attention_layernorm.weight", norm(hidden_dim));
        add(prefix + "pre_feedforward_layernorm.weight", norm(hidden_dim));
        add(prefix + "post_feedforward_layernorm.weight", norm(hidden_dim));
        add(prefix + "self_attn.q_proj.weight", projection(config.n_heads * head_dim, hidden_dim));
        // At the attention scale 1, unit-norm queries and keys give scores of deviation sqrt(head_dim), and the
        // rounding of a key to bf16 then moves the softmax past any tolerance. Norms of a quarter scale avoid that.
        add(prefix + "self_attn.q_norm.weight", 0.25 * norm(head_dim));
        add(prefix + "self_attn.k_proj.weight", projection(kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.k_norm.weight", 0.25 * norm(head_dim));
        if (!values_only(config, layer)) {
            add(prefix + "self_attn.v_proj.weight", projection(kv_heads * head_dim, hidden_dim));
        }
        add(prefix + "self_attn.o_proj.weight", projection(hidden_dim, config.n_heads * head_dim));
        add(prefix + "mlp.gate_proj.weight", projection(mlp, hidden_dim));
        add(prefix + "mlp.up_proj.weight", projection(mlp, hidden_dim));
        add(prefix + "mlp.down_proj.weight", projection(hidden_dim, mlp));
        add(prefix + "layer_scalar", at::full({1}, 0.5 + 0.1 * static_cast<double>(layer)));
        if (width > 0) {
            add(prefix + "per_layer_input_gate.weight", projection(width, hidden_dim));
            add(prefix + "per_layer_projection.weight", projection(hidden_dim, width));
            add(prefix + "post_per_layer_input_norm.weight", norm(hidden_dim));
        }
        if (config.enable_moe_block) {
            add(prefix + "router.proj.weight", projection(n_experts, hidden_dim));
            add(prefix + "router.scale", norm(hidden_dim));
            add(prefix + "router.per_expert_scale", norm(n_experts));
            add(prefix + "experts.gate_up_proj",
                at::randn({n_experts, 2 * moe_intermediate, hidden_dim}) / std::sqrt(static_cast<double>(hidden_dim)));
            add(prefix + "experts.down_proj",
                at::randn({n_experts, hidden_dim, moe_intermediate}) /
                    std::sqrt(static_cast<double>(moe_intermediate)));
            add(prefix + "pre_feedforward_layernorm_2.weight", norm(hidden_dim));
            add(prefix + "post_feedforward_layernorm_1.weight", norm(hidden_dim));
            add(prefix + "post_feedforward_layernorm_2.weight", norm(hidden_dim));
        }
    }
    return weights;
}

/*!
 * @brief The index of the layer that a weight name under model.language_model.layers names, or -1.
 */
std::int64_t weight_layer(const std::string& name) {
    const std::string layers = text_prefix + "layers.";
    if (name.compare(0, layers.size(), layers) != 0) {
        return -1;
    }
    return std::stoll(name.substr(layers.size()));
}

/*!
 * @brief Splits the gate rows and the up rows of gate_up_proj [experts, 2 × intermediate, hidden] evenly, each kept
 * in its half.
 */
at::Tensor split_gate_up(const at::Tensor& gate_up_proj, std::int64_t rank, std::int64_t size) {
    const std::int64_t rows = gate_up_proj.size(1) / 2;
    return at::cat(
        {split_evenly(gate_up_proj.narrow(1, 0, rows), 1, rank, size),
         split_evenly(gate_up_proj.narrow(1, rows, rows), 1, rank, size)},
        1
    );
}

/*!
 * @brief The slice of rank among size ranks of a Gemma 4 weight.
 *
 * q_proj splits its rows by query heads, k_proj and v_proj split their rows by the KV heads of the kind of the layer
 * as local_kv_heads gives, and o_proj splits its columns by query heads. gate_proj and up_proj split their rows
 * evenly, and down_proj splits its columns evenly. With expert_parallel, the experts split evenly by expert.
 * Otherwise the gate rows and the up rows of each expert split evenly, and down_proj splits its columns evenly.
 * embed_tokens and embed_tokens_per_layer take local_vocab_rows rows each, and the rows past the vocabulary are zero.
 * Every other weight is replicated.
 */
at::Tensor slice_weight(
    const std::string& name,
    const at::Tensor& weight,
    const gemma4_config& config,
    std::int64_t rank,
    std::int64_t size,
    bool expert_parallel
) {
    at::Tensor slice = weight;
    const std::int64_t layer = weight_layer(name);
    if (layer >= 0) {
        const std::int64_t head_dim = layer_head_dim(config, layer);
        const auto [first_query_head, last_query_head] = local_query_heads(config.n_heads, rank, size);
        const auto [first_kv_head, last_kv_head] = local_kv_heads(layer_kv_heads(config, layer), rank, size);
        if (ends_with(name, "self_attn.q_proj.weight")) {
            slice = weight.narrow(0, first_query_head * head_dim, (last_query_head - first_query_head) * head_dim);
        } else if (ends_with(name, "self_attn.k_proj.weight") || ends_with(name, "self_attn.v_proj.weight")) {
            slice = weight.narrow(0, first_kv_head * head_dim, (last_kv_head - first_kv_head) * head_dim);
        } else if (ends_with(name, "self_attn.o_proj.weight")) {
            slice = weight.narrow(1, first_query_head * head_dim, (last_query_head - first_query_head) * head_dim);
        } else if (ends_with(name, "mlp.gate_proj.weight") || ends_with(name, "mlp.up_proj.weight")) {
            slice = split_evenly(weight, 0, rank, size);
        } else if (ends_with(name, "mlp.down_proj.weight")) {
            slice = split_evenly(weight, 1, rank, size);
        } else if (ends_with(name, "experts.gate_up_proj")) {
            slice = expert_parallel ? split_evenly(weight, 0, rank, size) : split_gate_up(weight, rank, size);
        } else if (ends_with(name, "experts.down_proj")) {
            slice = expert_parallel ? split_evenly(weight, 0, rank, size) : split_evenly(weight, 2, rank, size);
        }
    } else if (name == text_prefix + "embed_tokens.weight" || name == text_prefix + "embed_tokens_per_layer.weight") {
        const std::int64_t rows = local_vocab_rows(weight.size(0), size);
        const at::Tensor padded = at::cat(
            {weight, at::zeros({rows * size - weight.size(0), weight.size(1)}, weight.options())}
        );
        slice = padded.narrow(0, rank * rows, rows);
    }
    return slice.clone(at::MemoryFormat::Contiguous);
}

/*!
 * @brief The fp32 reference of Gemma 4 over one sequence.
 */
struct gemma4_output {
    at::Tensor hidden;  // [tokens, hidden dim], after the final norm
    at::Tensor logits;  // [tokens, vocabulary], softcapped
    // By layer that writes layouts, [tokens, KV heads, head_dim]. keys are unrotated and absent for values-only
    // layers, whose keys are the values times k_norm.
    std::map<std::int64_t, at::Tensor> keys;
    std::map<std::int64_t, at::Tensor> values;
    std::vector<at::Tensor> scores;  // [layers] of [query heads, tokens, tokens], -inf for the keys not attended
};

at::Tensor reference_rms_norm(const at::Tensor& x, double eps) {
    return x * at::rsqrt(x.pow(2).mean(-1, true) + eps);
}

/*!
 * @brief The value of scale rounded to dtype.
 */
double rounded_scale(double scale, at::ScalarType dtype) {
    return at::scalar_tensor(scale, at::dtype(dtype)).item<double>();
}

gemma4_output
reference_gemma4(const gemma4_config& config, const weight_map& weights, const std::vector<std::int64_t>& tokens) {
    auto weight = [&](const std::string& name) { return weights.at(text_prefix + name).to(at::kFloat); };
    auto layer_weight = [&](std::int64_t layer, const std::string& name) { return weight(layer_prefix(layer) + name); };
    const at::ScalarType dtype = weights.at(text_prefix + "embed_tokens.weight").scalar_type();
    auto rounded = [&](const at::Tensor& tensor) { return tensor.to(dtype).to(at::kFloat); };
    const auto count = static_cast<std::int64_t>(tokens.size());
    const double eps = config.rms_norm_eps;
    const at::Tensor token_ids = ops::testing::int64_device(tokens);
    gemma4_output output;
    at::Tensor x = weight("embed_tokens.weight").index_select(0, token_ids) *
        rounded_scale(std::sqrt(static_cast<double>(hidden_dim)), dtype);
    at::Tensor per_layer;
    const std::int64_t width = config.hidden_size_per_layer_input;
    if (width > 0) {
        const at::Tensor by_token = (weight("embed_tokens_per_layer.weight").index_select(0, token_ids) *
                                     rounded_scale(std::sqrt(static_cast<double>(width)), dtype))
                                        .view({count, n_layers(config), width});
        const at::Tensor projected = rms_norm(
            (at::linear(x, weight("per_layer_model_projection.weight")) *
             std::pow(static_cast<double>(hidden_dim), -0.5))
                .view({count, n_layers(config), width}),
            weight("per_layer_projection_norm.weight"),
            eps
        );
        per_layer = (projected + by_token) * std::pow(2.0, -0.5);
    }
    const at::Tensor positions = at::arange(count, at::device(device).dtype(at::kLong));
    const at::Tensor distance = positions.unsqueeze(1) - positions.unsqueeze(0);
    for (std::int64_t layer = 0; layer < n_layers(config); layer++) {
        const std::int64_t head_dim = layer_head_dim(config, layer);
        const std::int64_t kv_heads = layer_kv_heads(config, layer);
        const std::int64_t source = source_layer(config, layer);
        const ops::rope_parameters& rope = is_sliding(config, layer) ? config.sliding_rope : config.full_rope;

        const at::Tensor h = rms_norm(x, layer_weight(layer, "input_layernorm.weight"), eps);
        const at::Tensor q = rounded(rms_norm(
            at::linear(h, layer_weight(layer, "self_attn.q_proj.weight")).view({count, config.n_heads, head_dim}),
            layer_weight(layer, "self_attn.q_norm.weight"),
            eps
        ));
        if (writes_layouts(config, layer)) {
            const at::Tensor raw_k = at::linear(h, layer_weight(layer, "self_attn.k_proj.weight"))
                                         .view({count, kv_heads, head_dim});
            const at::Tensor raw_v = values_only(config, layer)
                ? raw_k
                : at::linear(h, layer_weight(layer, "self_attn.v_proj.weight")).view({count, kv_heads, head_dim});
            output.values[layer] = rounded(reference_rms_norm(raw_v, eps));
            if (!values_only(config, layer)) {
                output.keys[layer] = rounded(rms_norm(raw_k, layer_weight(layer, "self_attn.k_norm.weight"), eps));
            }
        }
        const at::Tensor k = values_only(config, source)
            ? output.values[source] * layer_weight(source, "self_attn.k_norm.weight")
            : output.keys[source];
        const at::Tensor& v = output.values[source];
        const std::int64_t group = config.n_heads / kv_heads;
        const at::Tensor q_heads = rotate(q, rope).transpose(0, 1);
        const at::Tensor k_heads = rotate(k, rope).repeat_interleave(group, 1).transpose(0, 1);
        const at::Tensor v_heads = v.repeat_interleave(group, 1).transpose(0, 1);
        at::Tensor attended = distance >= 0;
        if (is_sliding(config, layer)) {
            attended = attended.logical_and(distance < config.sliding_window);
        }
        const at::Tensor scores = at::matmul(q_heads, k_heads.transpose(1, 2))
                                      .masked_fill(attended.logical_not(), -INFINITY);
        output.scores.push_back(scores);
        const at::Tensor o = at::matmul(at::softmax(scores, -1), v_heads)
                                 .transpose(0, 1)
                                 .reshape({count, config.n_heads * head_dim});
        x = x +
            rms_norm(
                at::linear(o, layer_weight(layer, "self_attn.o_proj.weight")),
                layer_weight(layer, "post_attention_layernorm.weight"),
                eps
            );

        const at::Tensor h2 = rms_norm(x, layer_weight(layer, "pre_feedforward_layernorm.weight"), eps);
        const at::Tensor gate = at::gelu(at::linear(h2, layer_weight(layer, "mlp.gate_proj.weight")), "tanh");
        at::Tensor mlp = at::linear(
            gate * at::linear(h2, layer_weight(layer, "mlp.up_proj.weight")),
            layer_weight(layer, "mlp.down_proj.weight")
        );
        if (config.enable_moe_block) {
            const at::Tensor routed = reference_rms_norm(x, eps) * layer_weight(layer, "router.scale") *
                std::pow(static_cast<double>(hidden_dim), -0.5);
            const at::Tensor probabilities = at::softmax(
                at::linear(routed, layer_weight(layer, "router.proj.weight")),
                -1
            );
            auto [top_weights, top_experts] = at::topk(probabilities, config.top_k_experts, -1);
            top_weights = top_weights / top_weights.sum(-1, true) *
                layer_weight(layer, "router.per_expert_scale")
                    .index_select(0, top_experts.flatten())
                    .view(top_experts.sizes());
            const at::Tensor expert_input = rms_norm(x, layer_weight(layer, "pre_feedforward_layernorm_2.weight"), eps);
            const at::Tensor gate_up = layer_weight(layer, "experts.gate_up_proj");
            const at::Tensor down = layer_weight(layer, "experts.down_proj");
            at::Tensor expert_output = at::zeros_like(x);
            for (std::int64_t expert = 0; expert < n_experts; expert++) {
                const at::Tensor chosen = top_experts.eq(expert);
                const at::Tensor expert_tokens = chosen.any(-1).nonzero().flatten();
                if (expert_tokens.numel() == 0) {
                    continue;
                }
                const at::Tensor expert_weight = (top_weights * chosen).sum(-1).index_select(0, expert_tokens);
                const std::vector<at::Tensor>
                    halves = at::linear(expert_input.index_select(0, expert_tokens), gate_up[expert]).chunk(2, -1);
                const at::Tensor out = at::linear(at::gelu(halves[0], "tanh") * halves[1], down[expert]);
                expert_output.index_add_(0, expert_tokens, out * expert_weight.unsqueeze(1));
            }
            mlp = rms_norm(mlp, layer_weight(layer, "post_feedforward_layernorm_1.weight"), eps) +
                rms_norm(expert_output, layer_weight(layer, "post_feedforward_layernorm_2.weight"), eps);
        }
        x = x + rms_norm(mlp, layer_weight(layer, "post_feedforward_layernorm.weight"), eps);
        if (width > 0) {
            const at::Tensor gated = at::gelu(
                                         at::linear(x, layer_weight(layer, "per_layer_input_gate.weight")),
                                         "tanh"
                                     ) *
                per_layer.select(1, layer);
            x = x +
                rms_norm(
                    at::linear(gated, layer_weight(layer, "per_layer_projection.weight")),
                    layer_weight(layer, "post_per_layer_input_norm.weight"),
                    eps
                );
        }
        x = x * layer_weight(layer, "layer_scalar");
    }
    output.hidden = rms_norm(x, weight("norm.weight"), eps);
    const double softcap = *config.final_logit_softcapping;
    const at::Tensor logits = at::linear(output.hidden, weight("embed_tokens.weight"));
    output.logits = at::tanh(logits / softcap) * softcap;
    return output;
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

/*!
 * @brief One layout of a rank as the test expects it: the layer that writes it, and its first KV head and number of
 * KV heads.
 */
struct expected_layout {
    std::int64_t layer;
    std::int64_t first_kv_head;
    std::int64_t kv_heads;
};

std::size_t tensor_bytes(std::int64_t elements, at::ScalarType dtype) {
    return static_cast<std::size_t>(elements) * c10::elementSize(dtype);
}

/*!
 * @brief Checks the descriptors of a rank against the layouts and the id rule of gemma4::block_descriptors, and
 * returns the layouts in the order of the descriptors.
 */
std::vector<expected_layout> check_descriptors(
    const gemma4_config& config,
    const rank_result& result,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype
) {
    std::vector<expected_layout> layouts;
    std::uint32_t base = 0;
    std::size_t index = 0;
    for (std::int64_t layer = 0; layer < n_layers(config); layer++) {
        if (!writes_layouts(config, layer)) {
            continue;
        }
        CAPTURE(layer);
        const std::int64_t head_dim = layer_head_dim(config, layer);
        const std::int64_t n_kv = layer_kv_heads(config, layer);
        const auto [first_kv_head, last_kv_head] = local_kv_heads(n_kv, rank, size);
        if (is_sliding(config, layer)) {
            const std::int64_t count = last_kv_head - first_kv_head;
            REQUIRE(index < result.descriptors.size());
            const auto* window = std::get_if<sliding_window_block_descriptor>(&result.descriptors[index]);
            REQUIRE(window != nullptr);
            const std::size_t bytes = tensor_bytes(page_size * count * head_dim, dtype);
            CHECK(window->bytes == block_offsets({bytes, bytes})[2]);
            CHECK(window->layout_id == base + static_cast<std::uint32_t>((count - 1) * n_kv + first_kv_head));
            CHECK(window->window == static_cast<std::size_t>(config.sliding_window));
            layouts.push_back(expected_layout{.layer = layer, .first_kv_head = first_kv_head, .kv_heads = count});
            index++;
        } else {
            const std::size_t bytes = tensor_bytes(page_size * head_dim, dtype);
            const std::size_t block_bytes = values_only(config, layer) ? block_offsets({bytes})[1]
                                                                       : block_offsets({bytes, bytes})[2];
            const auto layer_readers = static_cast<std::int64_t>(readers(config, layer).size());
            for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
                const auto [first_column, last_column] = mass_columns(config.n_heads, n_kv, rank, size, head);
                const auto query_heads = static_cast<std::size_t>((last_column - first_column) * layer_readers);
                REQUIRE(index < result.descriptors.size());
                const auto* kv = std::get_if<kv_block_descriptor>(&result.descriptors[index]);
                REQUIRE(kv != nullptr);
                CHECK(kv->bytes == block_bytes);
                CHECK(kv->layout_id == base + static_cast<std::uint32_t>(head));
                CHECK(kv->query_heads == query_heads);
                layouts.push_back(expected_layout{.layer = layer, .first_kv_head = head, .kv_heads = 1});
                index++;
            }
        }
        base += static_cast<std::uint32_t>(n_kv * n_kv);
    }
    CHECK(index == result.descriptors.size());
    return layouts;
}

void check_hidden_and_logits(
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<gemma4_output>& reference,
    const std::pair<std::int64_t, std::int64_t>& vocab_rows,
    double hidden_tolerance,
    double tolerance
) {
    const auto [first_token_id, last_token_id] = vocab_rows;
    std::vector<at::Tensor> hidden;
    std::vector<at::Tensor> expected_hidden;
    std::vector<at::Tensor> expected_logits;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        hidden.push_back(
            step.hidden.slice(0, step.batch.request_offsets[request], step.batch.request_offsets[request + 1])
        );
        expected_hidden.push_back(reference[request].hidden.slice(0, first, last).cpu());
        const std::int64_t rows = std::min(last - first, draft_slots);
        expected_logits.push_back(
            reference[request].logits.slice(0, last - rows, last).slice(1, first_token_id, last_token_id).cpu()
        );
    }
    CHECK(max_relative_error(at::cat(hidden), at::cat(expected_hidden)) < hidden_tolerance);
    const at::Tensor logits = at::cat(expected_logits);
    REQUIRE(step.logits.size(0) == logits.size(0));
    REQUIRE(step.logits.size(1) >= last_token_id - first_token_id);
    CHECK(max_relative_error(step.logits.slice(1, 0, last_token_id - first_token_id), logits) < tolerance);
}

/*!
 * @brief Checks the mass and the norm of every kv layout. Reader k of a layout fills the columns [k × n, (k + 1) × n)
 * of each block, where n is the number of query heads of this rank that read one local KV head.
 */
void check_mass(
    const gemma4_config& config,
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<gemma4_output>& reference,
    const std::vector<expected_layout>& layouts,
    std::int64_t rank,
    std::int64_t size,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        if (is_sliding(config, expected.layer)) {
            continue;
        }
        CAPTURE(expected.layer, expected.first_kv_head);
        const std::int64_t n_kv = layer_kv_heads(config, expected.layer);
        const std::int64_t group = config.n_heads / n_kv;
        const std::vector<std::int64_t> layers = readers(config, expected.layer);
        const auto [first_column, last_column] = mass_columns(config.n_heads, n_kv, rank, size, expected.first_kv_head);
        const std::int64_t local_query_heads_per_kv_head = last_column - first_column;
        const auto query_heads = local_query_heads_per_kv_head * static_cast<std::int64_t>(layers.size());
        std::vector<at::Tensor> actual_mass;
        std::vector<at::Tensor> expected_mass;
        std::vector<at::Tensor> actual_norm;
        std::vector<at::Tensor> expected_norm;
        for (std::size_t request = 0; request < chunks.size(); request++) {
            const std::int64_t columns = defined_mass_columns(chunks[request], draft_slots);
            const at::Tensor mass = step.batch
                                        .request_mass(step.sequence_mass, layout, request, draft_slots, query_heads)
                                        .slice(1, 0, columns);
            for (std::size_t reader = 0; reader < layers.size(); reader++) {
                const std::int64_t first_head = expected.first_kv_head * group;
                const at::Tensor scores = reference[request].scores[static_cast<std::size_t>(layers[reader])].slice(
                    0,
                    first_head + first_column,
                    first_head + last_column
                );
                const auto [reader_mass, norm] = reference_block_mass(
                    scores,
                    chunks[request],
                    step.batch.blocks(layout, request),
                    page_size,
                    draft_slots
                );
                const auto first = static_cast<std::int64_t>(reader) * local_query_heads_per_kv_head;
                actual_mass.push_back(mass.slice(2, first, first + local_query_heads_per_kv_head).flatten());
                expected_mass.push_back(reader_mass.slice(1, 0, columns).flatten());
                if (reader == 0) {
                    actual_norm.push_back(step.batch
                                              .request_mass_norm(step.sequence_mass_norm, layout, request, draft_slots)
                                              .slice(1, 0, columns)
                                              .flatten());
                    expected_norm.push_back(norm.slice(1, 0, columns).flatten());
                }
            }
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
    const gemma4_config& config,
    const rank_result& result,
    const std::vector<gemma4_output>& reference,
    const std::vector<expected_layout>& layouts,
    at::ScalarType dtype,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        CAPTURE(expected.layer, expected.first_kv_head);
        const std::int64_t head_dim = layer_head_dim(config, expected.layer);
        const std::int64_t entry = expected.kv_heads * head_dim;
        const std::size_t bytes = tensor_bytes(page_size * entry, dtype);
        const bool keys_stored = !values_only(config, expected.layer);
        const std::array<std::size_t, 3> offsets = keys_stored ? block_offsets({bytes, bytes})
                                                               : std::array<std::size_t, 3>{0, 0, 0};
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
                               {page_size, entry}
                    )
                        .slice(0, 0, positions)
                        .to(at::kFloat);
                };
                auto stored_reference = [&](const at::Tensor& per_token) {
                    return per_token.slice(0, start, start + positions)
                        .slice(1, expected.first_kv_head, expected.first_kv_head + expected.kv_heads)
                        .reshape({positions, entry})
                        .cpu();
                };
                values.push_back(stored(offsets[1]));
                expected_values.push_back(stored_reference(reference[request].values.at(expected.layer)));
                if (keys_stored) {
                    keys.push_back(stored(offsets[0]));
                    expected_keys.push_back(stored_reference(reference[request].keys.at(expected.layer)));
                }
            }
        }
        CHECK(max_relative_error(at::cat(values), at::cat(expected_values)) < tolerance);
        if (keys_stored) {
            CHECK(max_relative_error(at::cat(keys), at::cat(expected_keys)) < tolerance);
        }
    }
}

void check_against_reference(
    const gemma4_config& config,
    at::ScalarType dtype,
    double tolerance,
    double mass_tolerance,
    std::int64_t size,
    bool expert_parallel
) {
    const weight_map weights = make_weights(config, dtype);
    const model_schedule schedule = make_schedule();
    std::vector<gemma4_output> reference;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        reference.push_back(reference_gemma4(config, weights, tokens));
    }
    std::vector<weight_map> sliced(static_cast<std::size_t>(size));
    for (std::int64_t rank = 0; rank < size; rank++) {
        for (const auto& [name, weight] : weights) {
            sliced[static_cast<std::size_t>(rank)].emplace(
                name,
                slice_weight(name, weight, config, rank, size, expert_parallel)
            );
        }
    }
    c10::cuda::device_synchronize();
    const std::vector<rank_result> results = run_schedule(config, sliced, schedule);
    for (std::int64_t rank = 0; rank < size; rank++) {
        CAPTURE(rank);
        const rank_result& result = results[static_cast<std::size_t>(rank)];
        CHECK_FALSE(result.has_draft_model);
        const std::int64_t rows = local_vocab_rows(vocab_size, size);
        const std::pair<std::int64_t, std::int64_t> vocab_rows{rank * rows, std::min((rank + 1) * rows, vocab_size)};
        REQUIRE(result.vocab_rows == vocab_rows);
        const std::vector<expected_layout> layouts = check_descriptors(config, result, rank, size, dtype);
        for (std::size_t step = 0; step < schedule.steps.size(); step++) {
            const std::vector<request_chunk>& chunks = schedule.steps[step];
            CAPTURE(chunks[0].first, chunks[0].second);
            check_hidden_and_logits(
                result.steps[step],
                chunks,
                reference,
                vocab_rows,
                dtype == at::kFloat ? tolerance : (dtype == at::kHalf ? hidden_tolerance_fp16 : hidden_tolerance_bf16),
                tolerance
            );
            check_mass(config, result.steps[step], chunks, reference, layouts, rank, size, mass_tolerance);
        }
        check_stored_keys_and_values(config, result, reference, layouts, dtype, tolerance);
    }
}

}  // namespace

TEST_CASE(
    "gemma4 with per-layer inputs and KV-shared layers matches a reference on 1, 2 and 4 ranks",
    "[models][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    SECTION("fp32") {
        check_against_reference(shared_kv_config(), at::kFloat, 1e-4, 1e-4, size, false);
    }
    SECTION("fp16") {
        check_against_reference(shared_kv_config(), at::kHalf, 4e-3, 4e-3, size, false);
    }
    SECTION("bf16") {
        check_against_reference(shared_kv_config(), at::kBFloat16, 3e-2, mass_tolerance_bf16, size, false);
    }
}

TEST_CASE("gemma4 with values-only full attention layers matches a reference on 1, 2 and 4 ranks", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    SECTION("fp32") {
        check_against_reference(values_only_config(), at::kFloat, 1e-4, 1e-4, size, false);
    }
    SECTION("fp16") {
        check_against_reference(values_only_config(), at::kHalf, 4e-3, 4e-3, size, false);
    }
    SECTION("bf16") {
        check_against_reference(values_only_config(), at::kBFloat16, 3e-2, mass_tolerance_bf16, size, false);
    }
}

TEST_CASE("gemma4 with experts split by intermediate rows matches a reference on 1, 2 and 4 ranks", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    SECTION("fp32") {
        check_against_reference(moe_config(2), at::kFloat, 1e-4, 1e-4, size, false);
    }
    SECTION("fp16") {
        check_against_reference(moe_config(2), at::kHalf, 4e-3, 4e-3, size, false);
    }
    // The rounding of the router logits to bf16 changes the top experts of some tokens, so in bf16 every token takes
    // every expert.
    SECTION("bf16") {
        check_against_reference(moe_config(n_experts), at::kBFloat16, 3e-2, mass_tolerance_bf16, size, false);
    }
}

TEST_CASE("gemma4 with experts held whole by expert matches a reference on 2 and 4 ranks", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(2, 4);
    CAPTURE(size);
    SECTION("fp32") {
        check_against_reference(moe_config(2), at::kFloat, 1e-4, 1e-4, size, true);
    }
    SECTION("fp16") {
        check_against_reference(moe_config(2), at::kHalf, 4e-3, 4e-3, size, true);
    }
    // The rounding of the router logits to bf16 changes the top experts of some tokens, so in bf16 every token takes
    // every expert.
    SECTION("bf16") {
        check_against_reference(moe_config(n_experts), at::kBFloat16, 3e-2, mass_tolerance_bf16, size, true);
    }
}

}  // namespace pulsarlm::models::testing
