#include "pulsarlm/models/qwen3_5_weights.hpp"

#include "pulsarlm/models/partial_rope.hpp"
#include "pulsarlm/models/weights.hpp"

#include <ATen/ATen.h>

#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen3_5";

std::int64_t rotary_dim(const qwen3_5_config& config) {
    return std::llround(config.partial_rotary_factor * static_cast<double>(config.head_dim));
}

/*!
 * @brief A tensor whose fp8 elements are viewed as bytes, so that index_select and cat apply to it.
 */
at::Tensor as_bytes(const at::Tensor& tensor) {
    return tensor.scalar_type() == at::kFloat8_e4m3fn ? tensor.view(at::kByte) : tensor;
}

/*!
 * @brief The rows of the parts in order, each part in the dtype of the first.
 */
at::Tensor cat_rows(const std::vector<at::Tensor>& parts) {
    std::vector<at::Tensor> bytes;
    for (const at::Tensor& part : parts) {
        bytes.push_back(as_bytes(part));
    }
    const at::Tensor joined = at::cat(bytes);
    return parts.front().scalar_type() == at::kFloat8_e4m3fn ? joined.view(at::kFloat8_e4m3fn) : joined;
}

/*!
 * @brief The scales of an fp8 weight of rows rows, one per row instead of one per block of block_n rows.
 */
at::Tensor row_scales(const at::Tensor& scale, std::int64_t block_n, std::int64_t rows) {
    return scale.repeat_interleave(block_n, 0).narrow(0, 0, rows);
}

/*!
 * @brief The linear of parts stacked by rows. The fp8 scales of the parts are expanded to one per row first, so that the
 * stacked rows can cross the blocks of the scales.
 *
 * @throws std::invalid_argument When some parts have fp8 scales and others do not, or when the parts have scales and
 * block has no value.
 */
linear stacked_linear(
    const std::vector<std::pair<at::Tensor, std::optional<at::Tensor>>>& parts,
    const std::optional<fp8_block>& block
) {
    std::vector<at::Tensor> weights;
    std::vector<at::Tensor> scales;
    for (const auto& [weight, scale] : parts) {
        weights.push_back(weight);
        if (scale) {
            if (!block) {
                throw std::invalid_argument(
                    std::format("{}: an fp8 weight needs the fp8 block of its scales", model_name)
                );
            }
            scales.push_back(row_scales(*scale, block->n, weight.size(0)));
        }
    }
    if (scales.empty()) {
        return linear::dense(cat_rows(weights));
    }
    if (scales.size() != weights.size()) {
        throw std::invalid_argument(std::format("{}: stacked weights must all be fp8 or all be dense", model_name));
    }
    return linear::make(cat_rows(weights), at::cat(scales), fp8_block{.n = 1, .k = block->k});
}

std::pair<at::Tensor, std::optional<at::Tensor>>
on_device(std::pair<at::Tensor, std::optional<at::Tensor>>&& weight, at::Device device) {
    return {
        weight.first.to(device),
        weight.second ? std::optional<at::Tensor>(weight.second->to(device)) : std::nullopt,
    };
}

}  // namespace

qwen3_5_config qwen3_5_base_config(const qwen3_5_moe_config& config) {
    return qwen3_5_config{
        .vocab_size = config.vocab_size,
        .hidden_size = config.hidden_size,
        .layer_types = config.layer_types,
        .n_heads = config.n_heads,
        .n_kv_heads = config.n_kv_heads,
        .head_dim = config.head_dim,
        .rope_theta = config.rope_theta,
        .partial_rotary_factor = config.partial_rotary_factor,
        .linear_n_key_heads = config.linear_n_key_heads,
        .linear_n_value_heads = config.linear_n_value_heads,
        .linear_key_head_dim = config.linear_key_head_dim,
        .linear_value_head_dim = config.linear_value_head_dim,
        .linear_conv_kernel = config.linear_conv_kernel,
        .rms_norm_eps = config.rms_norm_eps,
        .fp8_weight_block = std::nullopt,
    };
}

at::Tensor zero_centered(const at::Tensor& weight) {
    return weight.to(at::kFloat) + 1.0;
}

ops::rope_parameters qwen3_5_rope(const qwen3_5_config& config) {
    const auto rotated = static_cast<double>(rotary_dim(config));
    const auto head_dim = static_cast<double>(config.head_dim);
    return ops::rope_parameters{
        .theta = std::pow(config.rope_theta, head_dim / rotated),
        .partial_rotary_factor = rotated / head_dim,
    };
}

at::Tensor qwen3_5_rope_permutation(const qwen3_5_config& config, at::Device device) {
    const std::int64_t rotated = rotary_dim(config);
    if (rotated % 2 != 0 || rotated <= 0 || rotated > config.head_dim || config.head_dim % 2 != 0) {
        throw std::invalid_argument(
            std::format("{}: the rotated dims must be an even part of an even head dim", model_name)
        );
    }
    return rope_permutation(config.head_dim, rotated, device);
}

linear device_linear(
    std::pair<at::Tensor, std::optional<at::Tensor>>&& weight,
    const std::optional<fp8_block>& block,
    at::Device device
) {
    const auto [tensor, scale] = on_device(std::move(weight), device);
    return linear::make(tensor, scale, block);
}

linear gated_query_qkv_proj(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen3_5_config& config,
    const attention_heads& heads,
    std::int64_t hidden_dim,
    const at::Tensor& permutation
) {
    const at::Device device = permutation.device();
    const std::int64_t head_dim = config.head_dim;
    const std::int64_t query_rows = heads.local_query_heads * 2 * head_dim;
    const std::int64_t kv_rows = heads.local_kv_heads * head_dim;
    auto [q_proj, q_scale] = on_device(
        linear_weight(weights, model_name, prefix + "q_proj.weight", {query_rows, hidden_dim}),
        device
    );
    auto [k_proj, k_scale] = on_device(
        linear_weight(weights, model_name, prefix + "k_proj.weight", {kv_rows, hidden_dim}),
        device
    );
    auto [v_proj, v_scale] = on_device(
        linear_weight(weights, model_name, prefix + "v_proj.weight", {kv_rows, hidden_dim}),
        device
    );
    auto permuted_queries = [&](const at::Tensor& rows) {
        return permute_queries(as_bytes(rows), heads.local_query_heads, permutation);
    };
    auto permuted_keys = [&](const at::Tensor& rows) {
        return permute_heads(as_bytes(rows), heads.local_kv_heads, permutation);
    };
    auto restored = [](const at::Tensor& rows, const at::Tensor& like) {
        return like.scalar_type() == at::kFloat8_e4m3fn ? rows.view(at::kFloat8_e4m3fn) : rows;
    };
    const std::optional<fp8_block>& block = config.fp8_weight_block;
    std::optional<at::Tensor> q_rows_scale;
    std::optional<at::Tensor> k_rows_scale;
    std::optional<at::Tensor> v_rows_scale;
    if (q_scale || k_scale || v_scale) {
        if (!block || !q_scale || !k_scale || !v_scale) {
            throw std::invalid_argument(
                std::format("{}: {}q_proj, k_proj and v_proj must all be fp8 with an fp8 block", model_name, prefix)
            );
        }
        q_rows_scale = permute_queries(
            row_scales(*q_scale, block->n, query_rows),
            heads.local_query_heads,
            permutation
        );
        k_rows_scale = permute_heads(row_scales(*k_scale, block->n, kv_rows), heads.local_kv_heads, permutation);
        v_rows_scale = row_scales(*v_scale, block->n, kv_rows);
    }
    const std::vector<std::pair<at::Tensor, std::optional<at::Tensor>>> parts{
        {restored(permuted_queries(q_proj), q_proj), q_rows_scale},
        {restored(permuted_keys(k_proj), k_proj), k_rows_scale},
        {v_proj, v_rows_scale},
    };
    if (!q_rows_scale) {
        return stacked_linear(parts, std::nullopt);
    }
    return stacked_linear(parts, fp8_block{.n = 1, .k = block->k});
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gated_query_projections(const at::Tensor& qkv, const qwen3_5_config& config, const attention_heads& heads) {
    const std::int64_t tokens = qkv.size(0);
    const std::int64_t head_dim = config.head_dim;
    const std::int64_t query_rows = heads.local_query_heads * 2 * head_dim;
    const std::int64_t kv_rows = heads.local_kv_heads * head_dim;
    const at::Tensor query_gate = qkv.narrow(1, 0, query_rows).view({tokens, heads.local_query_heads, 2 * head_dim});
    return {
        query_gate.narrow(2, 0, head_dim),
        query_gate.narrow(2, head_dim, head_dim),
        qkv.narrow(1, query_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim}),
        qkv.narrow(1, query_rows + kv_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim}),
    };
}

gated_mlp<ops::activation::silu> swiglu_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const std::optional<fp8_block>& block,
    std::int64_t hidden_dim,
    at::Device device
) {
    const at::Tensor gate_proj = required_weight(weights, model_name, prefix + "gate_proj.weight");
    const std::int64_t intermediate_rows = gate_proj.dim() == 2 ? gate_proj.size(0) : 0;
    const std::vector<std::pair<at::Tensor, std::optional<at::Tensor>>> parts{
        on_device(
            linear_weight(weights, model_name, prefix + "gate_proj.weight", {intermediate_rows, hidden_dim}),
            device
        ),
        on_device(
            linear_weight(weights, model_name, prefix + "up_proj.weight", {intermediate_rows, hidden_dim}),
            device
        ),
    };
    return gated_mlp<ops::activation::silu>(
        stacked_linear(parts, block),
        device_linear(
            linear_weight(weights, model_name, prefix + "down_proj.weight", {hidden_dim, intermediate_rows}),
            block,
            device
        )
    );
}

qwen3_5_moe_mlp moe_mlp(
    std::string_view model_name,
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    std::int64_t top_k,
    std::int64_t hidden_dim,
    const communicator& comm
) {
    const at::Tensor router = required_weight(weights, model_name, prefix + "gate.weight");
    const std::int64_t experts = router.dim() == 2 ? router.size(0) : 0;
    const at::Tensor stored_gate_up = required_weight(weights, model_name, prefix + "experts.gate_up_proj");
    const std::int64_t held = stored_gate_up.dim() == 3 ? stored_gate_up.size(0) : 0;
    const std::int64_t expert_rows = stored_gate_up.dim() == 3 ? stored_gate_up.size(1) / 2 : 0;
    const at::Tensor shared_gate = required_weight(weights, model_name, prefix + "shared_expert.gate_proj.weight");
    const std::int64_t shared_rows = shared_gate.dim() == 2 ? shared_gate.size(0) : 0;
    auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
        return shaped_weight(weights, model_name, prefix + name, sizes);
    };
    return qwen3_5_moe_mlp(
        weight("gate.weight", {experts, hidden_dim}),
        routed_expert_mlp<ops::activation::silu>(
            weight("experts.gate_up_proj", {held, 2 * expert_rows, hidden_dim}),
            weight("experts.down_proj", {held, hidden_dim, expert_rows}),
            experts,
            top_k,
            comm
        ),
        gated_mlp<ops::activation::silu>(
            linear::dense(
                at::cat(
                    {weight("shared_expert.gate_proj.weight", {shared_rows, hidden_dim}),
                     weight("shared_expert.up_proj.weight", {shared_rows, hidden_dim})}
                )
            ),
            linear::dense(weight("shared_expert.down_proj.weight", {hidden_dim, shared_rows}))
        ),
        weight("shared_expert_gate.weight", {1, hidden_dim})
    );
}

}  // namespace pulsarlm::models
