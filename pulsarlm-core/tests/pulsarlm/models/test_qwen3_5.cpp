#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"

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

constexpr auto linear_layer = qwen3_5_layer_type::linear_attention;
constexpr auto full_layer = qwen3_5_layer_type::full_attention;
constexpr std::int64_t hidden_dim = 64;
constexpr std::int64_t intermediate = 128;
constexpr std::int64_t vocab_size = 300;
constexpr std::int64_t n_heads = 4;
constexpr std::int64_t n_kv_heads = 2;
constexpr std::int64_t group = n_heads / n_kv_heads;
constexpr std::int64_t head_dim = 64;
constexpr double rope_theta = 1e6;
constexpr double partial_rotary_factor = 0.25;
constexpr std::int64_t rotary_dim = 16;
constexpr std::int64_t key_heads = 4;
constexpr std::int64_t value_heads = 8;
constexpr std::int64_t key_head_dim = 32;
constexpr std::int64_t value_head_dim = 32;
constexpr std::int64_t key_dim = key_heads * key_head_dim;
constexpr std::int64_t value_dim = value_heads * value_head_dim;
constexpr std::int64_t channels = 2 * key_dim + value_dim;
constexpr std::int64_t conv_kernel = 4;
constexpr double eps = 1e-6;
constexpr std::int64_t page_size = 16;
constexpr std::int64_t history = 40;
constexpr std::int64_t requests = 2;
constexpr std::int64_t draft_slots = 2;
constexpr std::int64_t max_running_requests = 3;
constexpr std::int64_t max_context_window = 48;
constexpr double norm_tolerance = 1e-5;
const std::string text_prefix = "model.language_model.";

/*!
 * @brief The layers of a model under test, and whether it has an MTP layer.
 */
struct test_model {
    std::vector<qwen3_5_layer_type> layer_types;
    bool drafts;
};

/*!
 * @brief Gated DeltaNet layers around a full attention layer, with an MTP layer.
 */
const test_model full_model{.layer_types = {linear_layer, linear_layer, full_layer, linear_layer}, .drafts = true};

/*!
 * @brief Gated DeltaNet layers only, without an MTP layer, which runs in fp32, since the attention ops have no fp32
 * path.
 */
const test_model delta_net_model{.layer_types = {linear_layer, linear_layer}, .drafts = false};

bool is_full(const test_model& model, std::size_t layer) {
    return model.layer_types[layer] == full_layer;
}

qwen3_5_config make_config(const test_model& model, const std::optional<fp8_block>& block) {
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

std::string layer_prefix(std::size_t layer) {
    return text_prefix + "layers." + std::to_string(layer) + ".";
}

const std::string mtp_prefix = "mtp.layers.0.";

/*!
 * @brief Random weights of a Qwen3.5 model, with an MTP layer when the model drafts, with the names of Hugging Face, in
 * fp32 on the GPU.
 */
weight_map make_weights(const test_model& model) {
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
        add(prefix + "mlp.gate_proj.weight", projection(intermediate, hidden_dim));
        add(prefix + "mlp.up_proj.weight", projection(intermediate, hidden_dim));
        add(prefix + "mlp.down_proj.weight", projection(hidden_dim, intermediate));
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
bool quantized_name(const std::string& name) {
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
std::pair<weight_map, weight_map>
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
at::Tensor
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
std::optional<std::pair<std::int64_t, ranges>>
weight_cut(const std::string& name, const at::Tensor& weight, std::int64_t rank, std::int64_t size) {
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
    if (name.ends_with("mlp.gate_proj.weight") || name.ends_with("mlp.up_proj.weight")) {
        return std::pair{0, ranges{part(weight.size(0), 1, 0)}};
    }
    if (name.ends_with("mlp.down_proj.weight")) {
        return std::pair{1, ranges{part(weight.size(1), 1, 0)}};
    }
    return std::nullopt;
}

/*!
 * @brief The weights of rank among size ranks: each weight cut by weight_cut, its fp8 scales cut along the same ranges
 * in blocks of block, and embed_tokens and lm_head with local_vocab_rows rows each, the rows past the vocabulary zero.
 */
weight_map
rank_weights(const weight_map& weights, std::int64_t rank, std::int64_t size, const std::optional<fp8_block>& block) {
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
        } else if (const auto weight_ranges = weight_cut(base, weights.at(base), rank, size)) {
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

at::Tensor zero_centered_norm(const at::Tensor& x, const at::Tensor& weight) {
    return rms_norm(x, 1.0 + weight, eps);
}

/*!
 * @brief Hugging Face's partial RoPE: the first rotary_dim dims rotate among themselves. x is [tokens, heads,
 * head_dim], and token i is at position i.
 */
at::Tensor hugging_face_rope(const at::Tensor& x) {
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
         x.narrow(-1, rotary_dim, head_dim - rotary_dim)},
        -1
    );
}

/*!
 * @brief The fp32 reference of one sequence.
 */
struct qwen3_5_output {
    at::Tensor hidden;  // [tokens, hidden dim], after the final norm
    at::Tensor logits;  // [tokens, vocabulary]
    std::map<std::size_t, at::Tensor> keys;  // by full layer, [tokens, KV heads, head_dim], unrotated
    std::map<std::size_t, at::Tensor> values;  // by full layer, [tokens, KV heads, head_dim]
    std::map<std::size_t, at::Tensor> scores;  // by full layer, [query heads, tokens, tokens]
    std::map<std::size_t, at::Tensor> states;  // by linear layer, the state after each token, [tokens, v, k dim, v dim]
    std::map<std::size_t, at::Tensor> conv_inputs;  // by linear layer, [tokens, channels]
    at::Tensor draft_hidden;  // [tokens, hidden dim], of the MTP layer at each token with H of the token before
    at::Tensor draft_logits;  // [tokens, vocabulary]
    at::Tensor draft_keys;  // [tokens, KV heads, head_dim], unrotated
    at::Tensor draft_values;  // [tokens, KV heads, head_dim]
};

struct attention_output {
    at::Tensor output;  // [tokens, hidden dim], after o_proj
    at::Tensor keys;
    at::Tensor values;
    at::Tensor scores;
};

/*!
 * @brief The gated attention of the layer named with prefix. Queries and keys are rounded to dtype after their norms,
 * as the model holds them.
 */
attention_output
gated_attention(const weight_map& w, const std::string& prefix, const at::Tensor& h, at::ScalarType dtype) {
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
    const at::Tensor q_heads = hugging_face_rope(q).transpose(0, 1);
    const at::Tensor k_heads = hugging_face_rope(k).repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor v_heads = v.repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor causal = at::ones({count, count}, at::device(device).dtype(at::kBool)).tril();
    const at::Tensor scores = (at::matmul(q_heads, k_heads.transpose(1, 2)) / std::sqrt(static_cast<double>(head_dim)))
                                  .masked_fill(causal.logical_not(), -INFINITY);
    const at::Tensor
        o = at::matmul(at::softmax(scores, -1), v_heads).transpose(0, 1).reshape({count, n_heads * head_dim});
    return {at::linear(o * at::sigmoid(gate), w.at(prefix + "self_attn.o_proj.weight")), k, v, scores};
}

at::Tensor swiglu(const weight_map& w, const std::string& prefix, const at::Tensor& x) {
    return swiglu_mlp(
        x,
        w.at(prefix + "mlp.gate_proj.weight"),
        w.at(prefix + "mlp.up_proj.weight"),
        w.at(prefix + "mlp.down_proj.weight")
    );
}

/*!
 * @brief The Gated DeltaNet layer named with prefix, with the delta rule run token by token.
 */
at::Tensor delta_net(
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
    return at::linear((normed * at::silu(z)).reshape({count, value_dim}), w.at(l + "out_proj.weight"));
}

/*!
 * @brief The reference of the model over one sequence, and of its MTP layer at each token when the model drafts.
 */
qwen3_5_output reference_qwen3_5(
    const test_model& model,
    const weight_map& w,
    const std::vector<std::int64_t>& tokens,
    at::ScalarType dtype
) {
    const at::Tensor token_ids = ops::testing::int64_device(tokens);
    qwen3_5_output output;
    at::Tensor x = w.at(text_prefix + "embed_tokens.weight").index_select(0, token_ids);
    for (std::size_t layer = 0; layer < model.layer_types.size(); layer++) {
        const std::string prefix = layer_prefix(layer);
        const at::Tensor h = zero_centered_norm(x, w.at(prefix + "input_layernorm.weight"));
        if (is_full(model, layer)) {
            const attention_output attention = gated_attention(w, prefix, h, dtype);
            output.keys[layer] = attention.keys;
            output.values[layer] = attention.values;
            output.scores[layer] = attention.scores;
            x = x + attention.output;
        } else {
            x = x + delta_net(w, prefix, h, output.states[layer], output.conv_inputs[layer]);
        }
        x = x + swiglu(w, prefix, zero_centered_norm(x, w.at(prefix + "post_attention_layernorm.weight")));
    }
    output.hidden = zero_centered_norm(x, w.at(text_prefix + "norm.weight"));
    output.logits = at::linear(output.hidden, w.at("lm_head.weight"));
    if (!model.drafts) {
        return output;
    }

    const at::Tensor previous = at::cat(
        {at::zeros({1, hidden_dim}, output.hidden.options()), output.hidden.narrow(0, 0, output.hidden.size(0) - 1)}
    );
    at::Tensor y = at::linear(
        at::cat(
            {zero_centered_norm(
                 w.at(text_prefix + "embed_tokens.weight").index_select(0, token_ids),
                 w.at("mtp.pre_fc_norm_embedding.weight")
             ),
             zero_centered_norm(previous, w.at("mtp.pre_fc_norm_hidden.weight"))},
            -1
        ),
        w.at("mtp.fc.weight")
    );
    const attention_output attention = gated_attention(
        w,
        mtp_prefix,
        zero_centered_norm(y, w.at(mtp_prefix + "input_layernorm.weight")),
        dtype
    );
    output.draft_keys = attention.keys;
    output.draft_values = attention.values;
    y = y + attention.output;
    y = y + swiglu(w, mtp_prefix, zero_centered_norm(y, w.at(mtp_prefix + "post_attention_layernorm.weight")));
    output.draft_hidden = zero_centered_norm(y, w.at("mtp.norm.weight"));
    output.draft_logits = at::linear(output.draft_hidden, w.at("lm_head.weight"));
    return output;
}

/*!
 * @brief Head dim i of the stored keys holds Hugging Face's head dim permutation[i].
 */
at::Tensor key_permutation() {
    std::vector<std::int64_t> permutation;
    const std::int64_t half = head_dim / 2;
    std::int64_t next_unrotated = rotary_dim;
    for (std::int64_t i = 0; i < head_dim; i++) {
        const std::int64_t pair = i % half;
        permutation.push_back(pair < rotary_dim / 2 ? pair + (i >= half ? rotary_dim / 2 : 0) : next_unrotated++);
    }
    return ops::testing::int64_device(permutation);
}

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
 * @brief What a layout of a rank holds: the layer that writes it, or hidden_state_layer or draft_layer, and its first
 * head and number of heads.
 */
struct expected_layout {
    std::int64_t layer;
    std::int64_t first_head;
    std::int64_t heads;
};

constexpr std::int64_t hidden_state_layer = -1;
constexpr std::int64_t draft_layer = -2;

std::size_t element_bytes(at::ScalarType dtype) {
    return c10::elementSize(dtype);
}

std::vector<expected_layout> check_descriptors(
    const test_model& model,
    const rank_result& result,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype
) {
    std::vector<expected_layout> layouts;
    std::vector<std::uint32_t> kv_ids;
    std::uint32_t base = 0;
    std::size_t index = 0;
    const auto [first_kv_head, last_kv_head] = local_kv_heads(n_kv_heads, rank, size);
    const std::size_t kv_bytes = static_cast<std::size_t>(page_size * head_dim) * element_bytes(dtype);
    for (std::size_t layer = 0; layer < model.layer_types.size(); layer++) {
        CAPTURE(layer);
        if (is_full(model, layer)) {
            for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
                REQUIRE(index < result.descriptors.size());
                const auto* kv = std::get_if<kv_block_descriptor>(&result.descriptors[index]);
                REQUIRE(kv != nullptr);
                CHECK(kv->bytes == block_offsets({kv_bytes, kv_bytes})[2]);
                CHECK(kv->layout_id == base + static_cast<std::uint32_t>(head));
                CHECK(kv->query_heads == static_cast<std::size_t>(group));
                kv_ids.push_back(kv->layout_id);
                layouts.push_back({static_cast<std::int64_t>(layer), head, 1});
                index++;
            }
            base += static_cast<std::uint32_t>(n_kv_heads * n_kv_heads);
            continue;
        }
        const std::int64_t local_value_heads = value_heads / size;
        const std::int64_t local_channels = channels / size;
        REQUIRE(index < result.descriptors.size());
        const auto* recurrent = std::get_if<recurrent_state_block_descriptor>(&result.descriptors[index]);
        REQUIRE(recurrent != nullptr);
        const std::size_t state_bytes = static_cast<std::size_t>(local_value_heads * key_head_dim * value_head_dim) * 4;
        const std::size_t window_bytes = static_cast<std::size_t>(local_channels * (conv_kernel - 1)) *
            element_bytes(dtype);
        CHECK(recurrent->bytes == block_offsets({state_bytes, window_bytes})[2]);
        CHECK(
            recurrent->layout_id ==
            base + static_cast<std::uint32_t>((local_value_heads - 1) * value_heads + rank * local_value_heads)
        );
        layouts.push_back({static_cast<std::int64_t>(layer), rank * local_value_heads, local_value_heads});
        index++;
        base += static_cast<std::uint32_t>(value_heads * value_heads);
    }
    if (!model.drafts) {
        CHECK(index == result.descriptors.size());
        return layouts;
    }
    REQUIRE(index < result.descriptors.size());
    const auto* hidden_state = std::get_if<hidden_state_block_descriptor>(&result.descriptors[index]);
    REQUIRE(hidden_state != nullptr);
    CHECK(hidden_state->bytes == static_cast<std::size_t>(hidden_dim) * element_bytes(dtype));
    CHECK(hidden_state->layout_id == base);
    CHECK(hidden_state->followed_layout_ids == kv_ids);
    layouts.push_back({hidden_state_layer, 0, 0});
    index++;
    for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
        REQUIRE(index < result.descriptors.size());
        const auto* draft = std::get_if<draft_kv_block_descriptor>(&result.descriptors[index]);
        REQUIRE(draft != nullptr);
        CHECK(draft->bytes == block_offsets({kv_bytes, kv_bytes})[2]);
        CHECK(draft->layout_id == base + 1 + static_cast<std::uint32_t>(head));
        CHECK(draft->followed_layout_ids == kv_ids);
        layouts.push_back({draft_layer, head, 1});
        index++;
    }
    CHECK(index == result.descriptors.size());
    return layouts;
}

/*!
 * @brief The rows of the input tokens of each request of a step, from per-token tensors of the reference.
 */
at::Tensor step_rows(const std::vector<request_chunk>& chunks, const std::vector<at::Tensor>& per_request) {
    std::vector<at::Tensor> rows;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        rows.push_back(per_request[request].slice(0, chunks[request].first, chunks[request].second).cpu());
    }
    return at::cat(rows);
}

at::Tensor actual_rows(const step_result& step, const at::Tensor& per_token, std::size_t requests_count) {
    return per_token.slice(0, 0, step.batch.request_offsets[requests_count]);
}

/*!
 * @brief The logit rows of the reference: the last min(n_r, draft_slots) input tokens of each request.
 */
at::Tensor logit_reference(
    const std::vector<request_chunk>& chunks,
    const std::vector<at::Tensor>& logits,
    const std::pair<std::int64_t, std::int64_t>& vocab_rows
) {
    std::vector<at::Tensor> rows;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        const std::int64_t count = std::min(last - first, draft_slots);
        rows.push_back(
            logits[request].slice(0, last - count, last).slice(1, vocab_rows.first, vocab_rows.second).cpu()
        );
    }
    return at::cat(rows);
}

void check_logits(const at::Tensor& actual, const at::Tensor& expected, double tolerance) {
    REQUIRE(actual.size(0) == expected.size(0));
    CHECK(max_relative_error(actual.slice(1, 0, expected.size(1)), expected) < tolerance);
}

void check_mass(
    const test_model& model,
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<qwen3_5_output>& reference,
    const std::vector<expected_layout>& layouts,
    std::int64_t rank,
    std::int64_t size,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        if (expected.layer < 0 || expected.layer == draft_layer ||
            !is_full(model, static_cast<std::size_t>(expected.layer))) {
            continue;
        }
        CAPTURE(expected.layer, expected.first_head);
        const auto [first_column, last_column] = mass_columns(n_heads, n_kv_heads, rank, size, expected.first_head);
        std::vector<at::Tensor> actual_mass;
        std::vector<at::Tensor> expected_mass;
        std::vector<at::Tensor> actual_norm;
        std::vector<at::Tensor> expected_norm;
        for (std::size_t request = 0; request < chunks.size(); request++) {
            const std::int64_t columns = defined_mass_columns(chunks[request], draft_slots);
            const std::int64_t first_head = expected.first_head * group;
            const at::Tensor scores = reference[request]
                                          .scores.at(static_cast<std::size_t>(expected.layer))
                                          .slice(0, first_head + first_column, first_head + last_column);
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

at::Tensor stored(
    const rank_result& result,
    std::int64_t block_offset,
    std::size_t offset,
    at::ScalarType dtype,
    at::IntArrayRef sizes
) {
    return ops::testing::view_bytes(result.memory, block_offset + static_cast<std::int64_t>(offset), dtype, sizes)
        .to(at::kFloat);
}

/*!
 * @brief Checks the blocks of the rank after the last step: the keys and values of the full layers and of the draft
 * layer, the hidden states at the page ends, and the state and conv window of each Gated DeltaNet layer after the
 * last token and after the last page end.
 */
void check_blocks(
    const test_model& model,
    const rank_result& result,
    const std::vector<qwen3_5_output>& reference,
    const std::vector<expected_layout>& layouts,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype,
    double tolerance
) {
    const at::Tensor permutation = key_permutation();
    const std::size_t kv_bytes = static_cast<std::size_t>(page_size * head_dim) * element_bytes(dtype);
    const std::array<std::size_t, 3> kv_offsets = block_offsets({kv_bytes, kv_bytes});
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        CAPTURE(expected.layer, expected.first_head);
        std::vector<at::Tensor> actual;
        std::vector<at::Tensor> wanted;
        for (std::size_t request = 0; request < static_cast<std::size_t>(requests); request++) {
            const auto& blocks = result.lists[layout][request];
            const qwen3_5_output& ref = reference[request];
            if (expected.layer == hidden_state_layer) {
                for (std::int64_t page = 0; (page + 1) * page_size <= history; page++) {
                    actual.push_back(
                        stored(result, blocks[static_cast<std::size_t>(page)].first, 0, dtype, {hidden_dim})
                    );
                    wanted.push_back(ref.hidden[(page + 1) * page_size - 1].cpu());
                }
                continue;
            }
            const bool draft = expected.layer == draft_layer;
            if (draft || is_full(model, static_cast<std::size_t>(expected.layer))) {
                const at::Tensor keys = draft ? ref.draft_keys : ref.keys.at(static_cast<std::size_t>(expected.layer));
                const at::Tensor values = draft ? ref.draft_values
                                                : ref.values.at(static_cast<std::size_t>(expected.layer));
                for (const auto& [block_offset, start] : blocks) {
                    const std::int64_t positions = std::min(page_size, history - start);
                    if (positions <= 0) {
                        continue;
                    }
                    actual.push_back(
                        stored(result, block_offset, kv_offsets[0], dtype, {page_size, head_dim}).slice(0, 0, positions)
                    );
                    wanted.push_back(keys.slice(0, start, start + positions)
                                         .select(1, expected.first_head)
                                         .index_select(-1, permutation)
                                         .cpu());
                    actual.push_back(
                        stored(result, block_offset, kv_offsets[1], dtype, {page_size, head_dim}).slice(0, 0, positions)
                    );
                    wanted.push_back(values.slice(0, start, start + positions).select(1, expected.first_head).cpu());
                }
                continue;
            }
            const auto layer = static_cast<std::size_t>(expected.layer);
            const std::int64_t local_value_heads = expected.heads;
            const std::int64_t local_channels = channels / size;
            const std::size_t state_bytes = static_cast<std::size_t>(
                                                local_value_heads * key_head_dim * value_head_dim
                                            ) *
                4;
            const std::size_t window_bytes = static_cast<std::size_t>(local_channels * (conv_kernel - 1)) *
                element_bytes(dtype);
            const std::array<std::size_t, 3> offsets = block_offsets({state_bytes, window_bytes});
            const at::Tensor local_inputs = cut(
                ref.conv_inputs.at(layer),
                1,
                ranges{
                    {rank * key_dim / size, (rank + 1) * key_dim / size},
                    {key_dim + rank * key_dim / size, key_dim + (rank + 1) * key_dim / size},
                    {2 * key_dim + rank * value_dim / size, 2 * key_dim + (rank + 1) * value_dim / size},
                }
            );
            // Slot draft_slots - 1 holds the state after the last token, and the block after the head page end block
            // holds the state after token 31, the last that ends a page.
            for (const auto& [slot, token] :
                 {std::pair<std::size_t, std::int64_t>{draft_slots - 1, history - 1}, {draft_slots + 1, 31}}) {
                const std::int64_t block_offset = blocks[slot].first;
                actual.push_back(stored(
                                     result,
                                     block_offset,
                                     offsets[0],
                                     at::kFloat,
                                     {local_value_heads, key_head_dim, value_head_dim}
                )
                                     .flatten());
                wanted.push_back(
                    ref.states.at(layer)[token].narrow(0, expected.first_head, local_value_heads).cpu().flatten()
                );
                actual.push_back(
                    stored(result, block_offset, offsets[1], dtype, {local_channels, conv_kernel - 1}).flatten()
                );
                wanted.push_back(
                    local_inputs.narrow(0, token - (conv_kernel - 2), conv_kernel - 1).t().cpu().flatten()
                );
            }
        }
        CHECK(max_relative_error(at::cat(actual), at::cat(wanted)) < tolerance);
    }
}

void check_against_reference(
    const test_model& model,
    at::ScalarType dtype,
    double tolerance,
    std::int64_t size,
    const std::optional<fp8_block>& block
) {
    const qwen3_5_config config = make_config(model, block);
    const auto [weights, reference_weights] = model_weights(make_weights(model), dtype, block);
    const model_schedule schedule = make_schedule();
    std::vector<qwen3_5_output> reference;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        reference.push_back(reference_qwen3_5(model, reference_weights, tokens, dtype));
    }
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, rank, size, block));
    }
    c10::cuda::device_synchronize();
    const std::vector<rank_result> results = run_schedule(config, sliced, schedule);
    std::vector<at::Tensor> hidden;
    std::vector<at::Tensor> logits;
    std::vector<at::Tensor> draft_hidden;
    std::vector<at::Tensor> draft_logits;
    for (const qwen3_5_output& output : reference) {
        hidden.push_back(output.hidden);
        logits.push_back(output.logits);
        draft_hidden.push_back(output.draft_hidden);
        draft_logits.push_back(output.draft_logits);
    }
    for (std::int64_t rank = 0; rank < size; rank++) {
        CAPTURE(rank);
        const rank_result& result = results[static_cast<std::size_t>(rank)];
        REQUIRE(result.has_draft_model == model.drafts);
        const std::int64_t rows = local_vocab_rows(vocab_size, size);
        const std::pair<std::int64_t, std::int64_t> vocab_rows{rank * rows, std::min((rank + 1) * rows, vocab_size)};
        REQUIRE(result.vocab_rows == vocab_rows);
        const std::vector<expected_layout> layouts = check_descriptors(model, result, rank, size, dtype);
        for (std::size_t step = 0; step < schedule.steps.size(); step++) {
            const std::vector<request_chunk>& chunks = schedule.steps[step];
            const step_result& actual = result.steps[step];
            CAPTURE(chunks[0].first, chunks[0].second);
            CHECK(
                max_relative_error(actual_rows(actual, actual.hidden, chunks.size()), step_rows(chunks, hidden)) <
                tolerance
            );
            check_logits(actual.logits, logit_reference(chunks, logits, vocab_rows), tolerance);
            if (model.drafts) {
                CHECK(
                    max_relative_error(
                        actual_rows(actual, actual.draft_hidden, chunks.size()),
                        step_rows(chunks, draft_hidden)
                    ) < tolerance
                );
                check_logits(actual.draft_logits, logit_reference(chunks, draft_logits, vocab_rows), tolerance);
            }
            check_mass(model, actual, chunks, reference, layouts, rank, size, tolerance);
        }
        check_blocks(model, result, reference, layouts, rank, size, dtype, tolerance);
    }
}

}  // namespace

TEST_CASE("qwen3_5 with Gated DeltaNet layers only on 1, 2 and 4 ranks matches a reference in fp32", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(delta_net_model, at::kFloat, 1e-4, size, std::nullopt);
}

// The recurrent layers carry the rounding of their inputs to fp16 through the state over every token, so the model
// differs from the fp32 reference by up to about 0.008.
TEST_CASE("qwen3_5 with its MTP layer on 1, 2 and 4 ranks matches a reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(full_model, at::kHalf, 1e-2, size, std::nullopt);
}

TEST_CASE(
    "qwen3_5 with fp8 linears on 1, 2 and 4 ranks matches a reference of the dequantized weights in fp16",
    "[models][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(full_model, at::kHalf, 1e-2, size, fp8_block{.n = 32, .k = 32});
}

}  // namespace pulsarlm::models::testing
