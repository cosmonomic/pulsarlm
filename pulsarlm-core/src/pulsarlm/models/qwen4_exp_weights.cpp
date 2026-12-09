#include "pulsarlm/models/qwen4_exp_weights.hpp"

#include "pulsarlm/models/partial_rope.hpp"
#include "pulsarlm/models/qwen3_5_weights.hpp"
#include "pulsarlm/models/weights.hpp"

#include <ATen/ATen.h>

#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen4_exp";

std::int64_t rotary_dim(const qwen4_exp_config& config) {
    return std::llround(config.partial_rotary_factor * static_cast<double>(config.head_dim));
}

ops::rope_parameters rope_over(const qwen4_exp_config& config, std::int64_t head_dim) {
    const auto rotated = static_cast<double>(rotary_dim(config));
    const auto dims = static_cast<double>(head_dim);
    return ops::rope_parameters{
        .theta = std::pow(config.rope_theta, dims / rotated),
        .partial_rotary_factor = rotated / dims,
    };
}

at::Tensor permutation_over(const qwen4_exp_config& config, std::int64_t head_dim, at::Device device) {
    const std::int64_t rotated = rotary_dim(config);
    if (rotated % 2 != 0 || rotated <= 0 || rotated > head_dim || head_dim % 2 != 0) {
        throw std::invalid_argument(
            std::format("{}: the rotated dims must be an even part of an even head dim", model_name)
        );
    }
    return rope_permutation(head_dim, rotated, device);
}

}  // namespace

ops::rope_parameters qwen4_exp_rope(const qwen4_exp_config& config) {
    return rope_over(config, config.head_dim);
}

ops::rope_parameters qwen4_exp_index_rope(const qwen4_exp_config& config) {
    return rope_over(config, config.indexer_head_dim);
}

at::Tensor qwen4_exp_rope_permutation(const qwen4_exp_config& config, at::Device device) {
    return permutation_over(config, config.head_dim, device);
}

at::Tensor qwen4_exp_index_rope_permutation(const qwen4_exp_config& config, at::Device device) {
    return permutation_over(config, config.indexer_head_dim, device);
}

hyper_connection make_hyper_connection(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config
) {
    const std::int64_t streams_dim = config.hc_count * config.hidden_size;
    const at::Tensor down = required_weight(weights, model_name, prefix + "input_mix_weight_down.weight");
    const std::int64_t rank = down.dim() == 2 ? down.size(0) : 0;
    auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
        return shaped_weight(weights, model_name, prefix + name, sizes);
    };
    return hyper_connection(
        hyper_connection::weights{
            .hc_norm = zero_centered(weight("hc_norm.weight", {streams_dim})),
            .input_mix_weight_down = weight("input_mix_weight_down.weight", {rank, streams_dim}),
            .block_inject_weight = weight("block_inject_weight.weight", {config.hc_count, streams_dim}),
            .input_mix_weight_up = weight("input_mix_weight_up.weight", {streams_dim, rank}),
        },
        config.hc_count,
        config.rms_norm_eps
    );
}

hyper_connection_mixer make_hyper_connection_mixer(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config
) {
    const std::int64_t streams_dim = config.hc_count * config.hidden_size;
    const at::Tensor down = required_weight(weights, model_name, prefix + "input_mix_weight_down.weight");
    const std::int64_t rank = down.dim() == 2 ? down.size(0) : 0;
    auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
        return shaped_weight(weights, model_name, prefix + name, sizes);
    };
    return hyper_connection_mixer(
        hyper_connection_mixer::weights{
            .hc_norm = zero_centered(weight("hc_norm.weight", {streams_dim})),
            .input_mix_weight_down = weight("input_mix_weight_down.weight", {rank, streams_dim}),
            .input_mix_weight_up = weight("input_mix_weight_up.weight", {streams_dim, rank}),
        },
        config.hc_count,
        config.rms_norm_eps
    );
}

linear indexed_qkv_proj(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config,
    const attention_heads& heads,
    const at::Tensor& permutation,
    const at::Tensor& index_permutation
) {
    const std::int64_t hidden_dim = config.hidden_size;
    const std::int64_t kv_rows = heads.local_kv_heads * config.head_dim;
    auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
        return shaped_weight(weights, model_name, prefix + name, sizes).to(permutation.device());
    };
    return linear::dense(
        at::cat(
            {permute_queries(
                 weight("self_attn.q_proj.weight", {heads.local_query_heads * 2 * config.head_dim, hidden_dim}),
                 heads.local_query_heads,
                 permutation
             ),
             permute_heads(weight("self_attn.k_proj.weight", {kv_rows, hidden_dim}), heads.local_kv_heads, permutation),
             weight("self_attn.v_proj.weight", {kv_rows, hidden_dim}),
             permute_heads(
                 weight(
                     "self_attn.indexer.index_qk_proj.weight",
                     {(config.indexer_n_heads + 1) * config.indexer_head_dim, hidden_dim}
                 ),
                 config.indexer_n_heads + 1,
                 index_permutation
             )}
        )
    );
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
indexed_projections(const at::Tensor& qkv, const qwen4_exp_config& config, const attention_heads& heads) {
    const std::int64_t tokens = qkv.size(0);
    const std::int64_t head_dim = config.head_dim;
    const std::int64_t query_rows = heads.local_query_heads * 2 * head_dim;
    const std::int64_t kv_rows = heads.local_kv_heads * head_dim;
    const std::int64_t index_query_rows = config.indexer_n_heads * config.indexer_head_dim;
    const std::int64_t index_offset = query_rows + 2 * kv_rows;
    const at::Tensor query_gate = qkv.narrow(1, 0, query_rows).view({tokens, heads.local_query_heads, 2 * head_dim});
    return {
        query_gate.narrow(2, 0, head_dim),
        query_gate.narrow(2, head_dim, head_dim),
        qkv.narrow(1, query_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim}),
        qkv.narrow(1, query_rows + kv_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim}),
        qkv.narrow(1, index_offset, index_query_rows).view({tokens, config.indexer_n_heads, config.indexer_head_dim}),
        qkv.narrow(1, index_offset + index_query_rows, config.indexer_head_dim),
    };
}

}  // namespace pulsarlm::models
