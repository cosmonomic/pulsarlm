#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"

#include <ATen/ATen.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/*!
 * @brief The sizes, weights, slicing and schedule of the Qwen3.5 models under test.
 */
namespace pulsarlm::models::testing::qwen3_5_fixtures {

inline constexpr auto linear_layer = qwen3_5_layer_type::linear_attention;
inline constexpr auto full_layer = qwen3_5_layer_type::full_attention;
inline constexpr std::int64_t hidden_dim = 64;
inline constexpr std::int64_t intermediate = 128;
inline constexpr std::int64_t vocab_size = 300;
inline constexpr std::int64_t n_heads = 4;
inline constexpr std::int64_t n_kv_heads = 2;
inline constexpr std::int64_t group = n_heads / n_kv_heads;
inline constexpr std::int64_t head_dim = 64;
inline constexpr double rope_theta = 1e6;
inline constexpr double partial_rotary_factor = 0.25;
inline constexpr std::int64_t rotary_dim = 16;
inline constexpr std::int64_t key_heads = 4;
inline constexpr std::int64_t value_heads = 8;
inline constexpr std::int64_t key_head_dim = 32;
inline constexpr std::int64_t value_head_dim = 32;
inline constexpr std::int64_t key_dim = key_heads * key_head_dim;
inline constexpr std::int64_t value_dim = value_heads * value_head_dim;
inline constexpr std::int64_t channels = 2 * key_dim + value_dim;
inline constexpr std::int64_t conv_kernel = 4;
inline constexpr double eps = 1e-6;
inline constexpr std::int64_t page_size = 16;
inline constexpr std::int64_t history = 40;
inline constexpr std::int64_t requests = 2;
inline constexpr std::int64_t max_decode_tokens = 2;
inline constexpr std::int64_t max_running_requests = 3;
inline constexpr std::int64_t max_context_window = 48;
inline constexpr double norm_tolerance = 1e-5;
inline constexpr std::int64_t expert_intermediate = 32;
inline constexpr std::int64_t shared_intermediate = 64;
inline const std::string text_prefix = "model.language_model.";

/*!
 * @brief The layers of a model under test, whether it has an MTP layer, and the number of routed experts of its MoE
 * MLPs and how many each token takes, or 0 for SwiGLU MLPs.
 */
struct test_model {
    std::vector<qwen3_5_layer_type> layer_types;
    bool drafts;
    std::int64_t experts;
    std::int64_t top_k;
};

/*!
 * @brief Gated DeltaNet layers around a full attention layer, with an MTP layer.
 */
inline const test_model full_model{
    .layer_types = {linear_layer, linear_layer, full_layer, linear_layer},
    .drafts = true,
    .experts = 0,
    .top_k = 0,
};

/*!
 * @brief The layers of full_model with MoE MLPs of 8 routed experts, of which each token takes 2.
 */
inline const test_model full_moe_model{
    .layer_types = {linear_layer, linear_layer, full_layer, linear_layer},
    .drafts = true,
    .experts = 8,
    .top_k = 2,
};

inline bool is_full(const test_model& model, std::size_t layer) {
    return model.layer_types[layer] == full_layer;
}

/*!
 * @brief The config of a model with SwiGLU MLPs, whose linears are fp8 with block.
 */
inline qwen3_5_config make_dense_config(const test_model& model, const std::optional<fp8_block>& block) {
    return qwen3_5_config{
        .vocab_size = vocab_size,
        .hidden_size = hidden_dim,
        .layer_types = model.layer_types,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .rope_theta = rope_theta,
        .partial_rotary_factor = partial_rotary_factor,
        .linear_n_key_heads = key_heads,
        .linear_n_value_heads = value_heads,
        .linear_key_head_dim = key_head_dim,
        .linear_value_head_dim = value_head_dim,
        .linear_conv_kernel = conv_kernel,
        .rms_norm_eps = eps,
        .fp8_weight_block = block,
    };
}

/*!
 * @brief The config of model: a qwen3_5_config, or a qwen3_5_moe_config when the model has MoE MLPs, which have no fp8
 * linears.
 */
inline any_model_config make_config(const test_model& model, const std::optional<fp8_block>& block) {
    const qwen3_5_config dense = make_dense_config(model, block);
    if (model.experts == 0) {
        return dense;
    }
    return qwen3_5_moe_config{
        .vocab_size = dense.vocab_size,
        .hidden_size = dense.hidden_size,
        .layer_types = dense.layer_types,
        .n_heads = dense.n_heads,
        .n_kv_heads = dense.n_kv_heads,
        .head_dim = dense.head_dim,
        .rope_theta = dense.rope_theta,
        .partial_rotary_factor = dense.partial_rotary_factor,
        .linear_n_key_heads = dense.linear_n_key_heads,
        .linear_n_value_heads = dense.linear_n_value_heads,
        .linear_key_head_dim = dense.linear_key_head_dim,
        .linear_value_head_dim = dense.linear_value_head_dim,
        .linear_conv_kernel = dense.linear_conv_kernel,
        .rms_norm_eps = dense.rms_norm_eps,
        .num_experts_per_tok = model.top_k,
    };
}

inline std::string layer_prefix(std::size_t layer) {
    return text_prefix + "layers." + std::to_string(layer) + ".";
}

inline const std::string mtp_prefix = "mtp.layers.0.";

/*!
 * @brief Random weights of a Qwen3.5 model, with an MTP layer when the model drafts, with the names of Hugging Face, in
 * fp32 on the GPU.
 */
inline weight_map make_weights(const test_model& model) {
    at::manual_seed(13);
    weight_map weights;
    auto add = [&](const std::string& name, const at::Tensor& weight) {
        weights.emplace(name, weight.to(at::device(device).dtype(at::kFloat)));
    };
    auto projection = [](std::int64_t rows, std::int64_t columns) {
        return at::randn({rows, columns}) / std::sqrt(static_cast<double>(columns));
    };
    auto norm = [](std::int64_t size) { return 0.1 * at::randn({size}); };
    auto add_attention = [&](const std::string& prefix) {
        add(prefix + "self_attn.q_proj.weight", projection(2 * n_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.k_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.v_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.o_proj.weight", projection(hidden_dim, n_heads * head_dim));
        add(prefix + "self_attn.q_norm.weight", norm(head_dim));
        add(prefix + "self_attn.k_norm.weight", norm(head_dim));
    };
    auto add_mlp = [&](const std::string& prefix) {
        add(prefix + "input_layernorm.weight", norm(hidden_dim));
        add(prefix + "post_attention_layernorm.weight", norm(hidden_dim));
        if (model.experts == 0) {
            add(prefix + "mlp.gate_proj.weight", projection(intermediate, hidden_dim));
            add(prefix + "mlp.up_proj.weight", projection(intermediate, hidden_dim));
            add(prefix + "mlp.down_proj.weight", projection(hidden_dim, intermediate));
            return;
        }
        add(prefix + "mlp.gate.weight", projection(model.experts, hidden_dim));
        add(prefix + "mlp.experts.gate_up_proj",
            at::randn({model.experts, 2 * expert_intermediate, hidden_dim}) /
                std::sqrt(static_cast<double>(hidden_dim)));
        add(prefix + "mlp.experts.down_proj",
            at::randn({model.experts, hidden_dim, expert_intermediate}) /
                std::sqrt(static_cast<double>(expert_intermediate)));
        add(prefix + "mlp.shared_expert.gate_proj.weight", projection(shared_intermediate, hidden_dim));
        add(prefix + "mlp.shared_expert.up_proj.weight", projection(shared_intermediate, hidden_dim));
        add(prefix + "mlp.shared_expert.down_proj.weight", projection(hidden_dim, shared_intermediate));
        add(prefix + "mlp.shared_expert_gate.weight", projection(1, hidden_dim));
    };
    add(text_prefix + "embed_tokens.weight", at::randn({vocab_size, hidden_dim}));
    add(text_prefix + "norm.weight", norm(hidden_dim));
    add("lm_head.weight", projection(vocab_size, hidden_dim));
    for (std::size_t layer = 0; layer < model.layer_types.size(); layer++) {
        const std::string prefix = layer_prefix(layer);
        add_mlp(prefix);
        if (is_full(model, layer)) {
            add_attention(prefix);
            continue;
        }
        const std::string l = prefix + "linear_attn.";
        add(l + "in_proj_qkv.weight", projection(channels, hidden_dim));
        add(l + "in_proj_z.weight", projection(value_dim, hidden_dim));
        add(l + "in_proj_b.weight", projection(value_heads, hidden_dim));
        add(l + "in_proj_a.weight", projection(value_heads, hidden_dim));
        add(l + "conv1d.weight", at::randn({channels, 1, conv_kernel}) / 2.0);
        add(l + "dt_bias", at::randn({value_heads}));
        add(l + "A_log", at::log(at::rand({value_heads}) * 15.0 + 0.5));
        add(l + "norm.weight", 1.0 + 0.1 * at::randn({value_head_dim}));
        add(l + "out_proj.weight", projection(hidden_dim, value_dim));
    }
    if (!model.drafts) {
        return weights;
    }
    add("mtp.pre_fc_norm_embedding.weight", norm(hidden_dim));
    add("mtp.pre_fc_norm_hidden.weight", norm(hidden_dim));
    add("mtp.fc.weight", projection(hidden_dim, 2 * hidden_dim));
    add("mtp.norm.weight", norm(hidden_dim));
    add_mlp(mtp_prefix);
    add_attention(mtp_prefix);
    return weights;
}

/*!
 * @brief Whether the linear weight named name is quantized in Qwen's fp8 checkpoints, where in_proj_a and in_proj_b
 * stay dense.
 */
inline bool quantized_name(const std::string& name) {
    return name.ends_with("proj.weight") && !name.ends_with("in_proj_a.weight") &&
        !name.ends_with("in_proj_b.weight") && name != "lm_head.weight";
}

/*!
 * @brief The fp8 weight and its scales of weight, one scale per block, the largest magnitude of a block mapped to the
 * largest finite e4m3 value 448.
 */
std::pair<at::Tensor, at::Tensor> quantized(const at::Tensor& weight, const fp8_block& block) {
    const std::int64_t rows = weight.size(0);
    const std::int64_t columns = weight.size(1);
    const at::Tensor scale = weight.view({rows / block.n, block.n, columns / block.k, block.k}).abs().amax({1, 3}) /
        448.0;
    const at::Tensor expanded = scale.clamp_min(1e-12).repeat_interleave(block.n, 0).repeat_interleave(block.k, 1);
    return {(weight / expanded).to(at::kFloat8_e4m3fn), scale.clamp_min(1e-12)};
}

/*!
 * @brief The model's weights in dtype from the fp32 weights: with block, the quantized linears in fp8 beside their
 * scales. Also returns the reference weights, which are the dequantized values of the quantized linears.
 */
inline std::pair<weight_map, weight_map>
model_weights(const weight_map& weights, at::ScalarType dtype, const std::optional<fp8_block>& block) {
    weight_map model;
    weight_map reference;
    for (const auto& [name, weight] : weights) {
        if (block && quantized_name(name)) {
            const auto [quantized_weight, scale] = quantized(weight, *block);
            const at::Tensor expanded = scale.repeat_interleave(block->n, 0).repeat_interleave(block->k, 1);
            reference.emplace(name, quantized_weight.to(at::kFloat) * expanded);
            model.emplace(name, quantized_weight);
            model.emplace(name + "_scale_inv", scale);
            continue;
        }
        const at::Tensor rounded = weight.to(dtype);
        model.emplace(name, rounded);
        reference.emplace(name, rounded.to(at::kFloat));
    }
    return {model, reference};
}

/*!
 * @brief The ranges [first, last) of dim of tensor, concatenated in order, an fp8 tensor cut as bytes.
 */
inline at::Tensor
cut(const at::Tensor& tensor, std::int64_t dim, const std::vector<std::pair<std::int64_t, std::int64_t>>& ranges) {
    const bool fp8 = tensor.scalar_type() == at::kFloat8_e4m3fn;
    const at::Tensor source = fp8 ? tensor.view(at::kByte) : tensor;
    std::vector<at::Tensor> parts;
    for (const auto& [first, last] : ranges) {
        parts.push_back(source.narrow(dim, first, last - first));
    }
    const at::Tensor joined = at::cat(parts, dim).contiguous();
    return fp8 ? joined.view(at::kFloat8_e4m3fn) : joined;
}

using ranges = std::vector<std::pair<std::int64_t, std::int64_t>>;

/*!
 * @brief The dim and the ranges of the slice of rank among size ranks of the weight named name, as sharding.py cuts
 * Qwen3.5, or no value for a weight every rank holds whole.
 */
inline std::optional<std::pair<std::int64_t, ranges>> weight_cut(
    const std::string& name,
    const at::Tensor& weight,
    std::int64_t rank,
    std::int64_t size,
    bool expert_parallel
) {
    auto part = [&](std::int64_t count, std::int64_t unit, std::int64_t first) {
        const std::int64_t share = count / size;
        return std::pair{first + rank * share * unit, first + (rank + 1) * share * unit};
    };
    const auto [first_kv_head, last_kv_head] = local_kv_heads(n_kv_heads, rank, size);
    const std::pair<std::int64_t, std::int64_t> kv_rows{first_kv_head * head_dim, last_kv_head * head_dim};
    if (name.ends_with("self_attn.q_proj.weight")) {
        return std::pair{0, ranges{part(n_heads, 2 * head_dim, 0)}};
    }
    if (name.ends_with("self_attn.k_proj.weight") || name.ends_with("self_attn.v_proj.weight")) {
        return std::pair{0, ranges{kv_rows}};
    }
    if (name.ends_with("self_attn.o_proj.weight")) {
        return std::pair{1, ranges{part(n_heads, head_dim, 0)}};
    }
    if (name.ends_with("linear_attn.in_proj_qkv.weight") || name.ends_with("linear_attn.conv1d.weight")) {
        return std::pair{
            0,
            ranges{
                part(key_heads, key_head_dim, 0),
                part(key_heads, key_head_dim, key_dim),
                part(value_heads, value_head_dim, 2 * key_dim),
            }
        };
    }
    if (name.ends_with("linear_attn.in_proj_z.weight")) {
        return std::pair{0, ranges{part(value_heads, value_head_dim, 0)}};
    }
    if (name.ends_with("linear_attn.in_proj_b.weight") || name.ends_with("linear_attn.in_proj_a.weight") ||
        name.ends_with("linear_attn.dt_bias") || name.ends_with("linear_attn.A_log")) {
        return std::pair{0, ranges{part(value_heads, 1, 0)}};
    }
    if (name.ends_with("linear_attn.out_proj.weight")) {
        return std::pair{1, ranges{part(value_heads, value_head_dim, 0)}};
    }
    if (name.ends_with("mlp.gate_proj.weight") || name.ends_with("mlp.up_proj.weight") ||
        name.ends_with("shared_expert.gate_proj.weight") || name.ends_with("shared_expert.up_proj.weight")) {
        return std::pair{0, ranges{part(weight.size(0), 1, 0)}};
    }
    if (name.ends_with("mlp.down_proj.weight") || name.ends_with("shared_expert.down_proj.weight")) {
        return std::pair{1, ranges{part(weight.size(1), 1, 0)}};
    }
    if (expert_parallel && (name.ends_with("experts.gate_up_proj") || name.ends_with("experts.down_proj"))) {
        return std::pair{0, ranges{part(weight.size(0), 1, 0)}};
    }
    if (name.ends_with("experts.gate_up_proj")) {
        const std::int64_t rows = weight.size(1) / 2;
        return std::pair{1, ranges{part(rows, 1, 0), part(rows, 1, rows)}};
    }
    if (name.ends_with("experts.down_proj")) {
        return std::pair{2, ranges{part(weight.size(2), 1, 0)}};
    }
    return std::nullopt;
}

/*!
 * @brief The weights of rank among size ranks, with the routed experts held whole by expert when expert_parallel is
 * set: each weight cut by weight_cut, its fp8 scales cut along the same ranges in blocks of block, and embed_tokens and
 * lm_head with local_vocab_rows rows each, the rows past the vocabulary zero.
 */
inline weight_map rank_weights(
    const weight_map& weights,
    std::int64_t rank,
    std::int64_t size,
    const std::optional<fp8_block>& block,
    bool expert_parallel
) {
    weight_map sliced;
    for (const auto& [name, weight] : weights) {
        const std::string base = name.ends_with("_scale_inv") ? name.substr(0, name.size() - 10) : name;
        at::Tensor slice = weight;
        if (base == text_prefix + "embed_tokens.weight" || base == "lm_head.weight") {
            const std::int64_t rows = local_vocab_rows(weight.size(0), size);
            const at::Tensor padded = at::cat(
                {weight, at::zeros({rows * size - weight.size(0), weight.size(1)}, weight.options())}
            );
            slice = padded.narrow(0, rank * rows, rows);
        } else if (const auto weight_ranges = weight_cut(base, weights.at(base), rank, size, expert_parallel)) {
            const auto& [dim, cut_ranges] = *weight_ranges;
            if (base == name) {
                slice = cut(weight, dim, cut_ranges);
            } else {
                const std::int64_t unit = dim == 0 ? block->n : block->k;
                ranges scale_ranges;
                for (const auto& [first, last] : cut_ranges) {
                    scale_ranges.emplace_back(first / unit, last / unit);
                }
                slice = cut(weight, dim, scale_ranges);
            }
        }
        sliced.emplace(name, slice.contiguous());
    }
    return sliced;
}

inline model_schedule make_schedule() {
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

}  // namespace pulsarlm::models::testing::qwen3_5_fixtures
