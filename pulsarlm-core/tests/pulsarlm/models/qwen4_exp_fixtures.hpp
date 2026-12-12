#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"
#include "pulsarlm/ops/activation.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pulsarlm::models::testing::qwen4_exp_fixtures {

inline constexpr auto linear_layer = qwen4_exp_layer_type::linear_attention;
inline constexpr auto indexed_layer = qwen4_exp_layer_type::indexed_attention;
inline constexpr std::int64_t hidden_dim = 64;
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
inline constexpr std::int64_t experts = 8;
inline constexpr std::int64_t expert_intermediate = 32;
inline constexpr std::int64_t shared_intermediate = 64;
inline constexpr std::int64_t hc_count = 4;
inline constexpr std::int64_t streams_dim = hc_count * hidden_dim;
inline constexpr std::int64_t hc_rank = 16;
inline constexpr std::size_t ple_layer = 1;
inline constexpr std::int64_t eos_token_id = 7;
inline constexpr std::int64_t table_dim = 16;
inline constexpr std::int64_t table_rows = 432;
inline constexpr std::int64_t table_shards = 2;
inline constexpr std::int64_t index_heads = 4;
inline constexpr std::int64_t index_head_dim = 64;
inline constexpr std::int64_t ratio = 4;
inline constexpr std::int64_t page_size = 16;
inline constexpr std::int64_t history = 40;
inline constexpr std::int64_t requests = 2;
inline constexpr std::int64_t max_decode_tokens = 2;
inline constexpr std::int64_t max_running_requests = 3;
inline constexpr std::int64_t max_context_window = 48;
inline constexpr double norm_tolerance = 1e-5;
inline const std::string text_prefix = "model.language_model.";
inline const std::string mtp_prefix = "mtp.layers.0.";

/*!
 * @brief The vocabulary size of each n-gram id. The ids split into ngram_size - 1 groups of equal size.
 */
inline const std::vector<std::int64_t> head_vocab_sizes{101, 103, 107, 109};

/*!
 * @brief The multipliers of the n-gram hash. The first one wraps the products modulo 2^64, so some mixes are negative.
 */
inline const std::vector<std::int64_t> hash_multipliers{(std::int64_t{1} << 62) + 3, 999983, 12345679, 1000003};

/*!
 * @brief The history positions of the EOS tokens of each request.
 */
inline const std::vector<std::vector<std::int64_t>> eos_positions{{5, 20, 21, 33}, {12, 31}};

/*!
 * @brief The model under test: the gate of its Gated DeltaNet layers, how many experts each token takes, the indexer
 * budget, and the n-gram size and the convolution kernel of its per-layer embedding.
 */
struct test_model {
    ops::activation gate;
    std::int64_t top_k;
    std::int64_t indexer_budget;
    std::int64_t ngram_size;
    std::int64_t ple_conv_kernel;
};

/*!
 * @brief Gated DeltaNet layers with a sigmoid gate around an indexed attention layer, the second with a per-layer
 * embedding, whose tokens each take 2 of 8 experts and select 3 complete key groups.
 */
inline const test_model full_model{
    .gate = ops::activation::sigmoid,
    .top_k = 2,
    .indexer_budget = 12,
    .ngram_size = 3,
    .ple_conv_kernel = 4,
};

inline const std::vector<qwen4_exp_layer_type> layer_types{linear_layer, linear_layer, indexed_layer, linear_layer};

inline bool is_indexed(std::size_t layer) {
    return layer_types[layer] == indexed_layer;
}

inline std::int64_t ple_window(const test_model& model) {
    return (model.ple_conv_kernel - 1) * model.ngram_size;
}

inline std::vector<std::int64_t> head_offsets() {
    std::vector<std::int64_t> offsets{0};
    for (std::size_t head = 0; head + 1 < head_vocab_sizes.size(); head++) {
        offsets.push_back(offsets.back() + head_vocab_sizes[head]);
    }
    return offsets;
}

inline qwen4_exp_config make_config(const test_model& model) {
    return qwen4_exp_config{
        .vocab_size = vocab_size,
        .hidden_size = hidden_dim,
        .layer_types = layer_types,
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
        .linear_output_gate = model.gate,
        .rms_norm_eps = eps,
        .num_experts_per_tok = model.top_k,
        .hc_count = hc_count,
        .ple_layers = {static_cast<std::int64_t>(ple_layer)},
        .ngram_size = model.ngram_size,
        .eos_token_id = eos_token_id,
        .indexer_n_heads = index_heads,
        .indexer_head_dim = index_head_dim,
        .indexer_budget = model.indexer_budget,
        .indexer_compress_ratio = ratio,
    };
}

inline std::string layer_prefix(std::size_t layer) {
    return text_prefix + "layers." + std::to_string(layer) + ".";
}

inline std::string ple_prefix() {
    return layer_prefix(ple_layer) + "ple.";
}

inline std::string table_prefix() {
    return ple_prefix() + "ple_embedding.ngram_embedding.";
}

/*!
 * @brief Random weights of a Qwen4-Exp model with an MTP layer, with the names of Hugging Face, the floating weights in
 * fp32 on the GPU and the n-gram hash buffers in int64. The n-gram table lies in table_shards shards of rows.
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
    auto add_connection = [&](const std::string& prefix, bool injects) {
        add(prefix + "hc_norm.weight", norm(streams_dim));
        add(prefix + "input_mix_weight_down.weight", projection(hc_rank, streams_dim));
        add(prefix + "input_mix_weight_up.weight", projection(streams_dim, hc_rank));
        if (injects) {
            add(prefix + "block_inject_weight.weight", projection(hc_count, streams_dim));
        }
    };
    auto add_mlp = [&](const std::string& prefix) {
        add(prefix + "mlp.gate.weight", projection(experts, hidden_dim));
        add(prefix + "mlp.experts.gate_up_proj",
            at::randn({experts, 2 * expert_intermediate, hidden_dim}) / std::sqrt(static_cast<double>(hidden_dim)));
        add(prefix + "mlp.experts.down_proj",
            at::randn({experts, hidden_dim, expert_intermediate}) /
                std::sqrt(static_cast<double>(expert_intermediate)));
        add(prefix + "mlp.shared_expert.gate_proj.weight", projection(shared_intermediate, hidden_dim));
        add(prefix + "mlp.shared_expert.up_proj.weight", projection(shared_intermediate, hidden_dim));
        add(prefix + "mlp.shared_expert.down_proj.weight", projection(hidden_dim, shared_intermediate));
        add(prefix + "mlp.shared_expert_gate.weight", projection(1, hidden_dim));
    };
    auto add_attention = [&](const std::string& prefix) {
        add(prefix + "self_attn.q_proj.weight", projection(2 * n_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.k_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.v_proj.weight", projection(n_kv_heads * head_dim, hidden_dim));
        add(prefix + "self_attn.o_proj.weight", projection(hidden_dim, n_heads * head_dim));
        add(prefix + "self_attn.q_norm.weight", norm(head_dim));
        add(prefix + "self_attn.k_norm.weight", norm(head_dim));
        add(prefix + "self_attn.indexer.index_qk_proj.weight",
            projection((index_heads + 1) * index_head_dim, hidden_dim));
        add(prefix + "self_attn.indexer.q_layernorm.weight", norm(index_head_dim));
        add(prefix + "self_attn.indexer.k_layernorm.weight", norm(index_head_dim));
    };
    add(text_prefix + "embed_tokens.weight", at::randn({vocab_size, hidden_dim}));
    add("lm_head.weight", projection(vocab_size, hidden_dim));
    add_connection(text_prefix + "hyper_connection_mixer.", false);
    for (std::size_t layer = 0; layer < layer_types.size(); layer++) {
        const std::string prefix = layer_prefix(layer);
        add_connection(prefix + "attn_hyper_connection.", true);
        add_connection(prefix + "mlp_hyper_connection.", true);
        add_mlp(prefix);
        if (is_indexed(layer)) {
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
        if (layer != ple_layer) {
            continue;
        }
        const std::string p = ple_prefix();
        const auto ids = static_cast<std::int64_t>(head_vocab_sizes.size());
        add(p + "key_proj.weight", projection(streams_dim, ids * table_dim));
        add(p + "value_proj.weight", projection(hidden_dim, ids * table_dim));
        add(p + "norm_key.weight", norm(streams_dim));
        add(p + "norm_query.weight", norm(streams_dim));
        add(p + "norm_conv.weight", norm(streams_dim));
        add(p + "conv1d.weight", at::randn({streams_dim, 1, model.ple_conv_kernel}) / 2.0);
        const std::string e = p + "ple_embedding.";
        const std::vector<std::int64_t> multipliers(
            hash_multipliers.begin(),
            hash_multipliers.begin() + model.ngram_size
        );
        weights.emplace(e + "layer_multipliers", ops::testing::int64_device(multipliers));
        weights.emplace(e + "ngram_heads_vocab_sizes", ops::testing::int64_device(head_vocab_sizes));
        weights.emplace(e + "ngram_heads_offsets", ops::testing::int64_device(head_offsets()));
        const at::Tensor table = at::randn({table_rows, table_dim});
        for (std::int64_t shard = 0; shard < table_shards; shard++) {
            add(std::format("{}shard_{}.weight", table_prefix(), shard),
                table.chunk(table_shards)[static_cast<std::size_t>(shard)]);
        }
    }
    add("mtp.pre_fc_norm_embedding.weight", norm(hidden_dim));
    add("mtp.pre_fc_norm_hidden.weight", norm(streams_dim));
    add("mtp.fc_embedding.weight", projection(hidden_dim, hidden_dim));
    add("mtp.fc_hidden.weight", projection(hidden_dim, hidden_dim));
    add_connection("mtp.hyper_connection_mixer.", false);
    add_connection(mtp_prefix + "attn_hyper_connection.", true);
    add_connection(mtp_prefix + "mlp_hyper_connection.", true);
    add_mlp(mtp_prefix);
    add_attention(mtp_prefix);
    return weights;
}

/*!
 * @brief The model's weights in dtype from the fp32 weights, with the integer buffers unchanged. Also returns the
 * reference weights, which are those values in fp32.
 */
inline std::pair<weight_map, weight_map> model_weights(const weight_map& weights, at::ScalarType dtype) {
    weight_map model;
    weight_map reference;
    for (const auto& [name, weight] : weights) {
        if (!at::isFloatingType(weight.scalar_type())) {
            model.emplace(name, weight);
            reference.emplace(name, weight);
            continue;
        }
        const at::Tensor rounded = weight.to(dtype);
        model.emplace(name, rounded);
        reference.emplace(name, rounded.to(at::kFloat));
    }
    return {model, reference};
}

/*!
 * @brief The whole n-gram table: its shards concatenated in order.
 */
inline at::Tensor whole_table(const weight_map& weights) {
    std::vector<at::Tensor> shards;
    for (std::int64_t shard = 0; shard < table_shards; shard++) {
        shards.push_back(weights.at(std::format("{}shard_{}.weight", table_prefix(), shard)));
    }
    return at::cat(shards);
}

using ranges = std::vector<std::pair<std::int64_t, std::int64_t>>;

/*!
 * @brief The ranges [first, last) of dim of tensor, concatenated in order.
 */
inline at::Tensor cut(const at::Tensor& tensor, std::int64_t dim, const ranges& kept) {
    std::vector<at::Tensor> parts;
    for (const auto& [first, last] : kept) {
        parts.push_back(tensor.narrow(dim, first, last - first));
    }
    return at::cat(parts, dim).contiguous();
}

/*!
 * @brief The dim and the ranges of the slice of rank among size ranks of the weight named name, as sharding.py cuts
 * Qwen4-Exp, or no value for a weight every rank holds whole.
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
    if (name.ends_with("self_attn.q_proj.weight")) {
        return std::pair{0, ranges{part(n_heads, 2 * head_dim, 0)}};
    }
    if (name.ends_with("self_attn.k_proj.weight") || name.ends_with("self_attn.v_proj.weight")) {
        return std::pair{0, ranges{{first_kv_head * head_dim, last_kv_head * head_dim}}};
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
    if (name.ends_with("shared_expert.gate_proj.weight") || name.ends_with("shared_expert.up_proj.weight")) {
        return std::pair{0, ranges{part(weight.size(0), 1, 0)}};
    }
    if (name.ends_with("shared_expert.down_proj.weight")) {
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
 * set: each weight cut by weight_cut, embed_tokens and lm_head with local_vocab_rows rows each, the rows past the
 * vocabulary zero, and the n-gram table as one shard_0 of the rows of rank of the whole table.
 */
inline weight_map rank_weights(const weight_map& weights, std::int64_t rank, std::int64_t size, bool expert_parallel) {
    weight_map sliced;
    for (const auto& [name, weight] : weights) {
        if (name.starts_with(table_prefix())) {
            continue;
        }
        at::Tensor slice = weight;
        if (name == text_prefix + "embed_tokens.weight" || name == "lm_head.weight") {
            const std::int64_t rows = local_vocab_rows(weight.size(0), size);
            const at::Tensor padded = at::cat(
                {weight, at::zeros({rows * size - weight.size(0), weight.size(1)}, weight.options())}
            );
            slice = padded.narrow(0, rank * rows, rows);
        } else if (const auto weight_ranges = weight_cut(name, weight, rank, size, expert_parallel)) {
            slice = cut(weight, weight_ranges->first, weight_ranges->second);
        }
        sliced.emplace(name, slice.contiguous());
    }
    const at::Tensor table = whole_table(weights);
    const std::int64_t rows = table.size(0) / size;
    sliced.emplace(table_prefix() + "shard_0.weight", table.narrow(0, rank * rows, rows).contiguous());
    return sliced;
}

/*!
 * @brief The tokens of every request, with EOS at eos_positions, and the steps of a prefill in two chunks followed by
 * three decode steps.
 */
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
        std::vector<std::int64_t> request_tokens(
            tokens.data_ptr<std::int64_t>(),
            tokens.data_ptr<std::int64_t>() + history
        );
        for (std::int64_t& token : request_tokens) {
            if (token == eos_token_id) {
                token = eos_token_id + 1;
            }
        }
        for (std::int64_t position : eos_positions[static_cast<std::size_t>(request)]) {
            request_tokens[static_cast<std::size_t>(position)] = eos_token_id;
        }
        schedule.tokens.push_back(std::move(request_tokens));
    }
    for (const request_chunk& chunk : {request_chunk{0, 21}, {21, 37}, {37, 38}, {38, 39}, {39, 40}}) {
        schedule.steps.emplace_back(static_cast<std::size_t>(requests), chunk);
    }
    return schedule;
}

/*!
 * @brief Index i of a stored head of dim dims holds Hugging Face's dim permutation[i]: the rotated pairs of a partial
 * RoPE over the first rotary_dim dims spread over both halves of the head.
 */
inline at::Tensor rope_permutation(std::int64_t dim) {
    std::vector<std::int64_t> permutation;
    const std::int64_t half = dim / 2;
    std::int64_t next_unrotated = rotary_dim;
    for (std::int64_t i = 0; i < dim; i++) {
        const std::int64_t pair = i % half;
        permutation.push_back(pair < rotary_dim / 2 ? pair + (i >= half ? rotary_dim / 2 : 0) : next_unrotated++);
    }
    return ops::testing::int64_device(permutation);
}

/*!
 * @brief The n-gram ids of every token of tokens, as Hugging Face hashes them: the context tokens of a token are the
 * token and the ngram_size - 1 tokens before it, each EOS when it lies before position 0 or when an EOS lies between it
 * and the token, and the mix of order n is the XOR of context token k times multiplier k over k below n, wrapping
 * modulo 2^64. An id is the floor remainder of the mix of its order by its vocabulary size, plus its offset.
 *
 * @return int64 [tokens, ids] on the host.
 */
inline at::Tensor ngram_ids(const test_model& model, const std::vector<std::int64_t>& tokens) {
    const std::int64_t context = model.ngram_size - 1;
    std::vector<std::int64_t> extended(static_cast<std::size_t>(context), eos_token_id);
    extended.insert(extended.end(), tokens.begin(), tokens.end());
    auto context_token = [&](std::int64_t position, std::int64_t k) {
        for (std::int64_t j = 1; j <= k; j++) {
            if (extended[static_cast<std::size_t>(position - j)] == eos_token_id) {
                return eos_token_id;
            }
        }
        return extended[static_cast<std::size_t>(position - k)];
    };
    const auto ids = static_cast<std::int64_t>(head_vocab_sizes.size());
    const std::int64_t ids_per_order = ids / context;
    const std::vector<std::int64_t> offsets = head_offsets();
    at::Tensor result = at::empty({static_cast<std::int64_t>(tokens.size()), ids}, at::dtype(at::kLong));
    auto values = result.accessor<std::int64_t, 2>();
    for (std::int64_t t = 0; t < static_cast<std::int64_t>(tokens.size()); t++) {
        for (std::int64_t n = 2; n <= model.ngram_size; n++) {
            std::uint64_t mixed = 0;
            for (std::int64_t k = 0; k < n; k++) {
                mixed ^= static_cast<std::uint64_t>(context_token(context + t, k)) *
                    static_cast<std::uint64_t>(hash_multipliers[static_cast<std::size_t>(k)]);
            }
            const auto signed_mix = static_cast<std::int64_t>(mixed);
            for (std::int64_t id = (n - 2) * ids_per_order; id < (n - 1) * ids_per_order; id++) {
                const std::int64_t divisor = head_vocab_sizes[static_cast<std::size_t>(id)];
                const std::int64_t remainder = ((signed_mix % divisor) + divisor) % divisor;
                values[t][id] = remainder + offsets[static_cast<std::size_t>(id)];
            }
        }
    }
    return result;
}

inline at::Tensor zero_centered_norm(const at::Tensor& x, const at::Tensor& weight) {
    return rms_norm(x, 1.0 + weight, eps);
}

/*!
 * @brief The RMSNorm of each stream of x [tokens, hc_count × hidden] by its part of the zero-centered weight.
 */
inline at::Tensor stream_norm(const at::Tensor& x, const at::Tensor& weight) {
    const at::Tensor streams = x.view({x.size(0), hc_count, -1});
    return (streams * at::rsqrt(streams.pow(2).mean(-1, true) + eps)).flatten(1) * (1.0 + weight);
}

/*!
 * @brief The block input and the injection weights of the hyper-connection named with prefix, or only the block input
 * for a mixer, which has no block_inject_weight.
 */
inline std::pair<at::Tensor, at::Tensor>
mix(const weight_map& w, const std::string& prefix, const at::Tensor& streams) {
    const at::Tensor normed = stream_norm(streams, w.at(prefix + "hc_norm.weight"));
    const at::Tensor logits = at::silu(
        at::linear(normed, w.at(prefix + "input_mix_weight_down.weight")) / static_cast<double>(hc_count)
    );
    const at::Tensor mix_weights = at::sigmoid(at::linear(logits, w.at(prefix + "input_mix_weight_up.weight")))
                                       .view({streams.size(0), hc_count, hidden_dim});
    const at::Tensor input = (mix_weights * normed.view({streams.size(0), hc_count, hidden_dim})).mean(1);
    if (!w.contains(prefix + "block_inject_weight.weight")) {
        return {input, at::Tensor()};
    }
    return {
        input,
        2.0 *
            at::sigmoid(at::linear(normed, w.at(prefix + "block_inject_weight.weight")) / static_cast<double>(hc_count))
    };
}

/*!
 * @brief streams plus, in each stream, block_output times the injection weight of the stream.
 */
inline at::Tensor inject(const at::Tensor& streams, const at::Tensor& block_output, const at::Tensor& injection) {
    return streams + (block_output.unsqueeze(1) * injection.unsqueeze(-1)).flatten(1);
}

/*!
 * @brief Hugging Face's partial RoPE over the first rotary_dim dims of x [tokens, heads, dim], at the positions of
 * the tokens, with the angles in fp64.
 */
inline at::Tensor attention_rope(const at::Tensor& x) {
    const at::Tensor exponents = at::arange(0, rotary_dim, 2, at::device(device).dtype(at::kDouble)) /
        static_cast<double>(rotary_dim);
    at::Tensor angles = at::outer(
        at::arange(x.size(0), at::device(device).dtype(at::kDouble)),
        at::pow(rope_theta, -exponents)
    );
    angles = at::cat({angles, angles}, -1).unsqueeze(1);
    const at::Tensor rotated = x.narrow(-1, 0, rotary_dim);
    const std::int64_t half = rotary_dim / 2;
    const at::Tensor halves = at::cat({-rotated.narrow(-1, half, half), rotated.narrow(-1, 0, half)}, -1);
    return at::cat(
        {rotated * angles.cos().to(at::kFloat) + halves * angles.sin().to(at::kFloat),
         x.narrow(-1, rotary_dim, x.size(-1) - rotary_dim)},
        -1
    );
}

/*!
 * @brief Hugging Face's indexer RoPE over the first rotary_dim dims of x [rows, heads, dim] at positions [rows]: the
 * frequencies and the angles in fp32, and the cosines and sines rounded to dtype.
 */
inline at::Tensor index_rope(const at::Tensor& x, const at::Tensor& positions, at::ScalarType dtype) {
    const at::Tensor inv_freq = 1.0 /
        at::pow(rope_theta,
                at::arange(0, rotary_dim, 2, at::device(device).dtype(at::kLong)).to(at::kFloat) /
                    static_cast<double>(rotary_dim));
    const at::Tensor freqs = positions.to(at::kFloat).unsqueeze(-1) * inv_freq;
    const at::Tensor angles = at::cat({freqs, freqs}, -1).unsqueeze(1);
    const at::Tensor cos = angles.cos().to(dtype).to(at::kFloat);
    const at::Tensor sin = angles.sin().to(dtype).to(at::kFloat);
    const at::Tensor rotated = x.narrow(-1, 0, rotary_dim);
    const std::int64_t half = rotary_dim / 2;
    const at::Tensor halves = at::cat({-rotated.narrow(-1, half, half), rotated.narrow(-1, 0, half)}, -1);
    return at::cat({rotated * cos + halves * sin, x.narrow(-1, rotary_dim, x.size(-1) - rotary_dim)}, -1);
}

/*!
 * @brief The reference of one indexed attention layer over one sequence.
 */
struct indexed_attention_output {
    at::Tensor output;  // [tokens, hidden dim], after o_proj
    at::Tensor keys;  // [tokens, KV heads, head_dim], unrotated
    at::Tensor values;  // [tokens, KV heads, head_dim]
    at::Tensor scores;  // [query heads, tokens, tokens], -inf for the keys that a token does not attend
    at::Tensor attends;  // bool [tokens, tokens], whether token i attends key j
    at::Tensor index_keys;  // [tokens, index_head_dim], unnormalized and unrotated
    at::Tensor key_groups;  // [complete key groups, index_head_dim], unrotated
};

/*!
 * @brief The gated indexed attention of the layer named with prefix over the input h of one sequence. Each token
 * scores the complete key groups before it by the sum over the index heads of relu(index query · key group), selects
 * the min(indexer_budget / ratio, complete key groups) with the highest scores, the lower position first among equal
 * scores, adds the key group that contains its position, and attends the keys of those key groups at most at its
 * position. Queries, keys, index queries, index keys and key groups are rounded to dtype, as the model holds them.
 */
inline indexed_attention_output indexed_attention(
    const test_model& model,
    const weight_map& w,
    const std::string& prefix,
    const at::Tensor& h,
    at::ScalarType dtype
) {
    const std::int64_t count = h.size(0);
    auto rounded = [&](const at::Tensor& tensor) { return tensor.to(dtype).to(at::kFloat); };
    const at::Tensor query_gate = at::linear(h, w.at(prefix + "self_attn.q_proj.weight"))
                                      .view({count, n_heads, 2 * head_dim});
    const at::Tensor q = rounded(
        zero_centered_norm(query_gate.narrow(-1, 0, head_dim), w.at(prefix + "self_attn.q_norm.weight"))
    );
    const at::Tensor gate = query_gate.narrow(-1, head_dim, head_dim).reshape({count, n_heads * head_dim});
    const at::Tensor k = rounded(zero_centered_norm(
        at::linear(h, w.at(prefix + "self_attn.k_proj.weight")).view({count, n_kv_heads, head_dim}),
        w.at(prefix + "self_attn.k_norm.weight")
    ));
    const at::Tensor v = at::linear(h, w.at(prefix + "self_attn.v_proj.weight")).view({count, n_kv_heads, head_dim});

    const at::Tensor index_qk = at::linear(h, w.at(prefix + "self_attn.indexer.index_qk_proj.weight"));
    const at::Tensor index_queries = rounded(zero_centered_norm(
        index_qk.narrow(1, 0, index_heads * index_head_dim).view({count, index_heads, index_head_dim}),
        w.at(prefix + "self_attn.indexer.q_layernorm.weight")
    ));
    const at::Tensor index_keys = rounded(index_qk.narrow(1, index_heads * index_head_dim, index_head_dim));
    const std::int64_t complete_groups = count / ratio;
    const at::Tensor key_groups = rounded(zero_centered_norm(
        index_keys.narrow(0, 0, complete_groups * ratio).view({complete_groups, ratio, index_head_dim}).mean(1),
        w.at(prefix + "self_attn.indexer.k_layernorm.weight")
    ));
    const at::Tensor positions = at::arange(count, at::device(device).dtype(at::kLong));
    const at::Tensor rotated_queries = index_rope(index_queries, positions, dtype);
    const at::Tensor rotated_groups = index_rope(
                                          key_groups.unsqueeze(1),
                                          at::arange(complete_groups, positions.options()) * ratio,
                                          dtype
    )
                                          .squeeze(1);
    const at::Tensor group_scores = at::relu(at::matmul(rotated_queries, rotated_groups.t())).sum(1).cpu();
    at::Tensor attends = at::zeros({count, count}, at::dtype(at::kBool));
    for (std::int64_t i = 0; i < count; i++) {
        const std::int64_t complete = (i + 1) / ratio;
        const auto [sorted, order] = at::sort(group_scores[i].narrow(0, 0, complete), true, 0, true);
        const std::int64_t taken = std::min(model.indexer_budget / ratio, complete);
        for (std::int64_t t = 0; t < taken; t++) {
            attends[i].narrow(0, order[t].item<std::int64_t>() * ratio, ratio).fill_(true);
        }
        attends[i].narrow(0, i / ratio * ratio, i % ratio + 1).fill_(true);
    }
    attends = attends.to(device);

    const at::Tensor q_heads = attention_rope(q).transpose(0, 1);
    const at::Tensor k_heads = attention_rope(k).repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor v_heads = v.repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor scores = (at::matmul(q_heads, k_heads.transpose(1, 2)) / std::sqrt(static_cast<double>(head_dim)))
                                  .masked_fill(attends.logical_not(), -INFINITY);
    const at::Tensor
        o = at::matmul(at::softmax(scores, -1), v_heads).transpose(0, 1).reshape({count, n_heads * head_dim});
    return indexed_attention_output{
        .output = at::linear(o * at::sigmoid(gate), w.at(prefix + "self_attn.o_proj.weight")),
        .keys = k,
        .values = v,
        .scores = scores,
        .attends = attends,
        .index_keys = index_keys,
        .key_groups = key_groups,
    };
}

/*!
 * @brief The MoE MLP of the layer named with prefix: the top_k routed experts of each token by the softmax of the
 * router, weighted by their probabilities divided by their sum, plus the shared expert weighted by
 * sigmoid(shared_expert_gate(x)).
 */
inline at::Tensor
moe_mlp(const test_model& model, const weight_map& w, const std::string& prefix, const at::Tensor& x) {
    const at::Tensor probabilities = at::softmax(at::linear(x, w.at(prefix + "mlp.gate.weight")), -1);
    auto [top_weights, top_experts] = at::topk(probabilities, model.top_k, -1);
    top_weights = top_weights / top_weights.sum(-1, true);
    const at::Tensor gate_up = w.at(prefix + "mlp.experts.gate_up_proj");
    const at::Tensor down = w.at(prefix + "mlp.experts.down_proj");
    at::Tensor routed = at::zeros_like(x);
    for (std::int64_t expert = 0; expert < experts; expert++) {
        const at::Tensor expert_weight = (top_weights * top_experts.eq(expert)).sum(-1, true);
        const std::vector<at::Tensor> halves = at::linear(x, gate_up[expert]).chunk(2, -1);
        routed = routed + expert_weight * at::linear(at::silu(halves[0]) * halves[1], down[expert]);
    }
    const at::Tensor shared = swiglu_mlp(
        x,
        w.at(prefix + "mlp.shared_expert.gate_proj.weight"),
        w.at(prefix + "mlp.shared_expert.up_proj.weight"),
        w.at(prefix + "mlp.shared_expert.down_proj.weight")
    );
    return routed + at::sigmoid(at::linear(x, w.at(prefix + "mlp.shared_expert_gate.weight"))) * shared;
}

/*!
 * @brief The Gated DeltaNet layer named with prefix, with the delta rule run token by token and the output gated by
 * the activation of model.gate.
 *
 * @param states The state after each token, [tokens, value heads, key head dim, value head dim].
 * @param conv_inputs The inputs of the convolution, [tokens, channels].
 */
inline at::Tensor delta_net(
    const test_model& model,
    const weight_map& w,
    const std::string& prefix,
    const at::Tensor& h,
    at::Tensor& states,
    at::Tensor& conv_inputs
) {
    const std::string l = prefix + "linear_attn.";
    const std::int64_t count = h.size(0);
    const at::Tensor mixed = at::linear(h, w.at(l + "in_proj_qkv.weight"));
    conv_inputs = mixed;
    const at::Tensor padded = at::cat({at::zeros({channels, conv_kernel - 1}, mixed.options()), mixed.t()}, 1);
    const at::Tensor convolved = at::silu(
                                     at::conv1d(
                                         padded.unsqueeze(0),
                                         w.at(l + "conv1d.weight"),
                                         std::nullopt,
                                         at::IntArrayRef{1},
                                         at::IntArrayRef{0},
                                         at::IntArrayRef{1},
                                         channels
                                     )
    )
                                     .squeeze(0)
                                     .t();
    auto l2_normalized = [](const at::Tensor& x) { return x * at::rsqrt(x.pow(2).sum(-1, true) + 1e-6); };
    const at::Tensor q = l2_normalized(convolved.narrow(1, 0, key_dim)
                                           .view({count, key_heads, key_head_dim})
                                           .repeat_interleave(value_heads / key_heads, 1)) /
        std::sqrt(static_cast<double>(key_head_dim));
    const at::Tensor k = l2_normalized(convolved.narrow(1, key_dim, key_dim)
                                           .view({count, key_heads, key_head_dim})
                                           .repeat_interleave(value_heads / key_heads, 1));
    const at::Tensor v = convolved.narrow(1, 2 * key_dim, value_dim).view({count, value_heads, value_head_dim});
    const at::Tensor beta = at::sigmoid(at::linear(h, w.at(l + "in_proj_b.weight")));
    const at::Tensor decay = -w.at(l + "A_log").exp() *
        at::softplus(at::linear(h, w.at(l + "in_proj_a.weight")) + w.at(l + "dt_bias"));
    at::Tensor state = at::zeros({value_heads, key_head_dim, value_head_dim}, h.options());
    std::vector<at::Tensor> outputs;
    std::vector<at::Tensor> all_states;
    for (std::int64_t t = 0; t < count; t++) {
        state = state * decay[t].exp().view({value_heads, 1, 1});
        const at::Tensor remembered = (state * k[t].unsqueeze(-1)).sum(-2);
        const at::Tensor delta = (v[t] - remembered) * beta[t].unsqueeze(-1);
        state = state + k[t].unsqueeze(-1) * delta.unsqueeze(-2);
        outputs.push_back((state * q[t].unsqueeze(-1)).sum(-2));
        all_states.push_back(state);
    }
    states = at::stack(all_states);
    const at::Tensor core = at::stack(outputs);
    const at::Tensor normed = core * at::rsqrt(core.pow(2).mean(-1, true) + eps) * w.at(l + "norm.weight");
    const at::Tensor z = at::linear(h, w.at(l + "in_proj_z.weight")).view({count, value_heads, value_head_dim});
    const at::Tensor gated = model.gate == ops::activation::sigmoid ? at::sigmoid(z) : at::silu(z);
    return at::linear((normed * gated).reshape({count, value_dim}), w.at(l + "out_proj.weight"));
}

/*!
 * @brief The per-layer embedding of the layer ple_layer over the streams of one sequence.
 *
 * @param conv_inputs The inputs of the convolution, [tokens, hc_count × hidden].
 * @return [tokens, hc_count × hidden], the term that the layer adds to the streams.
 */
inline at::Tensor per_layer_embedding(
    const test_model& model,
    const weight_map& w,
    const at::Tensor& streams,
    const std::vector<std::int64_t>& tokens,
    at::Tensor& conv_inputs
) {
    const std::string p = ple_prefix();
    const std::int64_t count = streams.size(0);
    const at::Tensor ids = ngram_ids(model, tokens).to(device);
    const at::Tensor embeddings = whole_table(w).index_select(0, ids.flatten()).view({count, -1});
    const at::Tensor keys = stream_norm(
                                at::linear(embeddings, w.at(p + "key_proj.weight")),
                                w.at(p + "norm_key.weight")
    )
                                .view({count, hc_count, hidden_dim});
    const at::Tensor queries = stream_norm(streams, w.at(p + "norm_query.weight")).view({count, hc_count, hidden_dim});
    at::Tensor gate = (keys * queries).sum(-1, true) / std::sqrt(static_cast<double>(hidden_dim));
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign();
    const at::Tensor value = at::linear(embeddings, w.at(p + "value_proj.weight"));
    const at::Tensor gated = (at::sigmoid(gate) * value.unsqueeze(1)).flatten(1);
    conv_inputs = stream_norm(gated, w.at(p + "norm_conv.weight"));
    const at::Tensor padded = at::cat(
        {at::zeros({streams_dim, ple_window(model)}, gated.options()), conv_inputs.t()},
        1
    );
    const at::Tensor convolved = at::silu(
                                     at::conv1d(
                                         padded.unsqueeze(0),
                                         w.at(p + "conv1d.weight"),
                                         std::nullopt,
                                         at::IntArrayRef{1},
                                         at::IntArrayRef{0},
                                         at::IntArrayRef{model.ngram_size},
                                         streams_dim
                                     )
    )
                                     .squeeze(0)
                                     .t();
    return gated + convolved;
}

/*!
 * @brief The fp32 reference of one sequence.
 */
struct qwen4_exp_output {
    at::Tensor hidden;  // [tokens, hidden dim], the output of the final mixer
    at::Tensor draft_hidden;  // [tokens, hc_count × hidden dim], the streams before the final mixer
    at::Tensor logits;  // [tokens, vocabulary]
    std::map<std::size_t, indexed_attention_output> attention;  // by indexed attention layer
    std::map<std::size_t, at::Tensor> states;  // by linear layer, the state after each token, [tokens, v, k dim, v dim]
    std::map<std::size_t, at::Tensor> conv_inputs;  // by linear layer, [tokens, channels]
    at::Tensor ple_conv_inputs;  // [tokens, hc_count × hidden dim]
    /*!
     * @brief The output of the mixer of the MTP layer at each token, with the streams of the model at the token
     * before it, or zeros at position 0.
     */
    at::Tensor mtp_hidden;  // [tokens, hidden dim]
    at::Tensor mtp_draft_hidden;  // [tokens, hc_count × hidden dim], the streams of the MTP layer before its mixer
    at::Tensor mtp_logits;  // [tokens, vocabulary]
    indexed_attention_output mtp_attention;
};

/*!
 * @brief The reference of the model over one sequence, and of its MTP layer at each token.
 */
inline qwen4_exp_output reference_qwen4_exp(
    const test_model& model,
    const weight_map& w,
    const std::vector<std::int64_t>& tokens,
    at::ScalarType dtype
) {
    const at::Tensor token_ids = ops::testing::int64_device(tokens);
    const at::Tensor embedded = w.at(text_prefix + "embed_tokens.weight").index_select(0, token_ids);
    qwen4_exp_output output;
    at::Tensor streams = embedded.repeat({1, hc_count});
    for (std::size_t layer = 0; layer < layer_types.size(); layer++) {
        const std::string prefix = layer_prefix(layer);
        if (layer == ple_layer) {
            streams = streams + per_layer_embedding(model, w, streams, tokens, output.ple_conv_inputs);
        }
        auto [input, injection] = mix(w, prefix + "attn_hyper_connection.", streams);
        if (is_indexed(layer)) {
            output.attention[layer] = indexed_attention(model, w, prefix, input, dtype);
            streams = inject(streams, output.attention[layer].output, injection);
        } else {
            streams = inject(
                streams,
                delta_net(model, w, prefix, input, output.states[layer], output.conv_inputs[layer]),
                injection
            );
        }
        std::tie(input, injection) = mix(w, prefix + "mlp_hyper_connection.", streams);
        streams = inject(streams, moe_mlp(model, w, prefix, input), injection);
    }
    output.draft_hidden = streams;
    output.hidden = mix(w, text_prefix + "hyper_connection_mixer.", streams).first;
    output.logits = at::linear(output.hidden, w.at("lm_head.weight"));

    const std::int64_t count = streams.size(0);
    const at::Tensor previous = at::cat(
        {at::zeros({1, streams_dim}, streams.options()), streams.narrow(0, 0, count - 1)}
    );
    const at::Tensor fc_embedded = at::linear(
        zero_centered_norm(embedded, w.at("mtp.pre_fc_norm_embedding.weight")),
        w.at("mtp.fc_embedding.weight")
    );
    at::Tensor mtp_streams = at::linear(
                                 zero_centered_norm(previous, w.at("mtp.pre_fc_norm_hidden.weight"))
                                     .view({count, hc_count, hidden_dim}),
                                 w.at("mtp.fc_hidden.weight")
                             )
                                 .flatten(1) +
        fc_embedded.repeat({1, hc_count});
    auto [input, injection] = mix(w, mtp_prefix + "attn_hyper_connection.", mtp_streams);
    output.mtp_attention = indexed_attention(model, w, mtp_prefix, input, dtype);
    mtp_streams = inject(mtp_streams, output.mtp_attention.output, injection);
    std::tie(input, injection) = mix(w, mtp_prefix + "mlp_hyper_connection.", mtp_streams);
    mtp_streams = inject(mtp_streams, moe_mlp(model, w, mtp_prefix, input), injection);
    output.mtp_draft_hidden = mtp_streams;
    output.mtp_hidden = mix(w, "mtp.hyper_connection_mixer.", mtp_streams).first;
    output.mtp_logits = at::linear(output.mtp_hidden, w.at("lm_head.weight"));
    return output;
}

/*!
 * @brief The expected mass fp64 [blocks, max_decode_tokens, query heads] and norm fp64 [blocks, max_decode_tokens] of
 * the blocks of one request in one kv layout of an indexed attention layer, where block b starts at position b ×
 * page_size.
 *
 * An input token attends a block when it attends a key of the block. For each block it attends, the input token adds
 * its chunk_mass_weight times its largest score over the keys of the block that it attends into the mass of its
 * column, and its weight into the norm of its column.
 *
 * @param scores fp32 [query heads, history, history], the scores of the query heads that read the layout, -inf for the
 * keys that a token does not attend.
 * @param attends bool [history, history].
 */
inline std::pair<at::Tensor, at::Tensor> indexed_block_mass(
    const at::Tensor& scores,
    const at::Tensor& attends,
    const request_chunk& chunk,
    std::int64_t blocks
) {
    const at::Tensor host_scores = scores.cpu().to(at::kDouble);
    const at::Tensor host_attends = attends.cpu();
    const auto [first, last] = chunk;
    at::Tensor mass = at::zeros({blocks, max_decode_tokens, host_scores.size(0)}, at::dtype(at::kDouble));
    at::Tensor norm = at::zeros({blocks, max_decode_tokens}, at::dtype(at::kDouble));
    const bool per_token = last - first <= max_decode_tokens;
    for (std::int64_t position = first; position < last; position++) {
        const std::int64_t column = per_token ? position - first : 0;
        const double weight = chunk_mass_weight(position, last);
        for (std::int64_t block = 0; block < blocks && block * page_size <= position; block++) {
            const std::int64_t start = block * page_size;
            const std::int64_t end = std::min(start + page_size, position + 1);
            if (!host_attends[position].slice(0, start, end).any().item<bool>()) {
                continue;
            }
            const at::Tensor block_max = host_scores.select(1, position).slice(1, start, end).amax(1);
            mass.select(0, block).select(0, column).add_(block_max * weight);
            norm.select(0, block).select(0, column).add_(weight);
        }
    }
    return {mass, norm};
}

}  // namespace pulsarlm::models::testing::qwen4_exp_fixtures
