#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/gemma4_config.hpp"
#include "pulsarlm/models/model_fixtures.hpp"

#include <ATen/ATen.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pulsarlm::models::testing::gemma4_fixtures {

inline constexpr auto sliding = gemma4_layer_type::sliding_attention;
inline constexpr auto full = gemma4_layer_type::full_attention;
inline constexpr std::int64_t hidden_dim = 128;
inline constexpr std::int64_t intermediate = 256;
inline constexpr std::int64_t vocab_size = 300;
inline constexpr std::int64_t n_experts = 8;
inline constexpr std::int64_t moe_intermediate = 32;
inline constexpr std::int64_t page_size = 16;
inline constexpr std::int64_t history = 40;
inline constexpr std::int64_t requests = 2;
inline constexpr std::int64_t max_decode_tokens = 1;
inline constexpr std::int64_t max_running_requests = 3;
inline constexpr std::int64_t max_context_window = 48;
inline constexpr double norm_tolerance = 1e-5;
inline const std::string text_prefix = "model.language_model.";

inline gemma4_config base_config() {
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
inline gemma4_config shared_kv_config() {
    gemma4_config config = base_config();
    config.layer_types = {sliding, sliding, full, sliding, full};
    config.num_kv_shared_layers = 2;
    config.hidden_size_per_layer_input = 16;
    return config;
}

/*!
 * @brief Full attention layers that store one KV head as values only, and sliding window layers with two KV heads.
 */
inline gemma4_config values_only_config() {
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
inline gemma4_config moe_config(std::int64_t top_k_experts) {
    gemma4_config config = values_only_config();
    config.layer_types = {sliding, sliding, full};
    config.global_n_kv_heads = 2;
    config.enable_moe_block = true;
    config.top_k_experts = top_k_experts;
    return config;
}

inline std::int64_t n_layers(const gemma4_config& config) {
    return static_cast<std::int64_t>(config.layer_types.size());
}

inline bool is_sliding(const gemma4_config& config, std::int64_t layer) {
    return config.layer_types[static_cast<std::size_t>(layer)] == sliding;
}

inline bool writes_layouts(const gemma4_config& config, std::int64_t layer) {
    return layer < n_layers(config) - config.num_kv_shared_layers;
}

inline std::int64_t layer_head_dim(const gemma4_config& config, std::int64_t layer) {
    return is_sliding(config, layer) ? config.head_dim : config.global_head_dim;
}

inline std::int64_t layer_kv_heads(const gemma4_config& config, std::int64_t layer) {
    return is_sliding(config, layer) ? config.n_kv_heads : config.global_n_kv_heads;
}

inline bool values_only(const gemma4_config& config, std::int64_t layer) {
    return config.attention_k_eq_v && !is_sliding(config, layer);
}

/*!
 * @brief The layer whose layouts layer reads: layer itself, or for a KV-shared layer the last earlier layer of its
 * kind that writes layouts.
 */
inline std::int64_t source_layer(const gemma4_config& config, std::int64_t layer) {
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
inline std::vector<std::int64_t> readers(const gemma4_config& config, std::int64_t source) {
    std::vector<std::int64_t> layers;
    for (std::int64_t layer = 0; layer < n_layers(config); layer++) {
        if (source_layer(config, layer) == source) {
            layers.push_back(layer);
        }
    }
    return layers;
}

inline std::string layer_prefix(std::int64_t layer) {
    return "layers." + std::to_string(layer) + ".";
}

/*!
 * @brief Random weights of a Gemma 4 model with the names of Hugging Face under model.language_model, in dtype on the
 * GPU.
 */
inline weight_map make_weights(const gemma4_config& config, at::ScalarType dtype) {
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
inline std::int64_t weight_layer(const std::string& name) {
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
inline at::Tensor split_gate_up(const at::Tensor& gate_up_proj, std::int64_t rank, std::int64_t size) {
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
inline at::Tensor slice_weight(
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

}  // namespace pulsarlm::models::testing::gemma4_fixtures
