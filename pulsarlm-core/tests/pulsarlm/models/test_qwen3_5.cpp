#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"
#include "pulsarlm/ops/cuda/causal_conv.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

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

using namespace qwen3_5_fixtures;

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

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

/*!
 * @brief The MLP of the layer named with prefix: a SwiGLU MLP, or for a model with experts, the top_k routed experts of
 * each token by the softmax of the router, weighted by their probabilities divided by their sum, plus the shared expert
 * weighted by sigmoid(shared_expert_gate(x)).
 */
at::Tensor mlp(const test_model& model, const weight_map& w, const std::string& prefix, const at::Tensor& x) {
    if (model.experts == 0) {
        return swiglu_mlp(
            x,
            w.at(prefix + "mlp.gate_proj.weight"),
            w.at(prefix + "mlp.up_proj.weight"),
            w.at(prefix + "mlp.down_proj.weight")
        );
    }
    const at::Tensor probabilities = at::softmax(at::linear(x, w.at(prefix + "mlp.gate.weight")), -1);
    auto [top_weights, top_experts] = at::topk(probabilities, model.top_k, -1);
    top_weights = top_weights / top_weights.sum(-1, true);
    const at::Tensor gate_up = w.at(prefix + "mlp.experts.gate_up_proj");
    const at::Tensor down = w.at(prefix + "mlp.experts.down_proj");
    at::Tensor routed = at::zeros_like(x);
    for (std::int64_t expert = 0; expert < model.experts; expert++) {
        const at::Tensor chosen = top_experts.eq(expert);
        const at::Tensor expert_weight = (top_weights * chosen).sum(-1, true);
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
        x = x + mlp(model, w, prefix, zero_centered_norm(x, w.at(prefix + "post_attention_layernorm.weight")));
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
    y = y + mlp(model, w, mtp_prefix, zero_centered_norm(y, w.at(mtp_prefix + "post_attention_layernorm.weight")));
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
                const auto [first_column, last_column] = mass_columns(n_heads, n_kv_heads, rank, size, head);
                CHECK(kv->query_heads == static_cast<std::size_t>(last_column - first_column));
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
 * @brief The logit rows of the reference: the last min(n_r, max_decode_tokens) input tokens of each request.
 */
at::Tensor logit_reference(
    const std::vector<request_chunk>& chunks,
    const std::vector<at::Tensor>& logits,
    const std::pair<std::int64_t, std::int64_t>& vocab_rows
) {
    std::vector<at::Tensor> rows;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        const std::int64_t count = std::min(last - first, max_decode_tokens);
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
            const std::int64_t columns = defined_mass_columns(chunks[request], max_decode_tokens);
            const std::int64_t first_head = expected.first_head * group;
            const at::Tensor scores = reference[request]
                                          .scores.at(static_cast<std::size_t>(expected.layer))
                                          .slice(0, first_head + first_column, first_head + last_column);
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
            // Decode block max_decode_tokens - 1 holds the state after the last token, and the block after the head
            // page end block holds the state after token 31, the last that ends a page.
            for (const auto& [decode_block, token] :
                 {std::pair<std::size_t, std::int64_t>{max_decode_tokens - 1, history - 1},
                  {max_decode_tokens + 1, 31}}) {
                const std::int64_t block_offset = blocks[decode_block].first;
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
    const std::optional<fp8_block>& block,
    bool expert_parallel
) {
    const any_model_config config = make_config(model, block);
    const auto [weights, reference_weights] = model_weights(make_weights(model), dtype, block);
    const model_schedule schedule = make_schedule();
    std::vector<qwen3_5_output> reference;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        reference.push_back(reference_qwen3_5(model, reference_weights, tokens, dtype));
    }
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, rank, size, block, expert_parallel));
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

/*!
 * @brief Builds full_model on one GPU with Gated DeltaNet convolutions of conv_kernel taps.
 */
model_module_set make_model_with_conv_kernel(std::int64_t conv_kernel) {
    qwen3_5_config config = make_dense_config(full_model, std::nullopt);
    config.linear_conv_kernel = conv_kernel;
    weight_map weights = make_weights(full_model);
    for (auto& [name, weight] : weights) {
        if (name.ends_with("linear_attn.conv1d.weight")) {
            weight = at::randn({channels, 1, conv_kernel}, weight.options());
        }
    }
    return make_model(
        config,
        weights,
        communicator(),
        static_cast<std::size_t>(page_size),
        static_cast<std::size_t>(max_decode_tokens),
        static_cast<std::size_t>(max_running_requests),
        static_cast<std::size_t>(max_context_window)
    );
}

}  // namespace

TEST_CASE("qwen3_5 with its MTP layer on 1, 2 and 4 ranks matches a reference in fp32", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(full_model, at::kFloat, 1e-4, size, std::nullopt, false);
}

// The recurrent layers carry the rounding of their inputs to fp16 through the state over every token, so the model
// differs from the fp32 reference by up to about 0.008.
TEST_CASE("qwen3_5 with its MTP layer on 1, 2 and 4 ranks matches a reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(full_model, at::kHalf, 1e-2, size, std::nullopt, false);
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
    check_against_reference(full_model, at::kHalf, 1e-2, size, fp8_block{.n = 32, .k = 32}, false);
}

TEST_CASE("qwen3_5_moe with its MTP layer on 1, 2 and 4 ranks matches a reference in fp32", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_reference(full_moe_model, at::kFloat, 1e-4, size, std::nullopt, false);
}

TEST_CASE(
    "qwen3_5_moe with experts held whole by expert on 2 and 4 ranks matches a reference in fp32",
    "[models][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(2, 4);
    CAPTURE(size);
    check_against_reference(full_moe_model, at::kFloat, 1e-4, size, std::nullopt, true);
}

// The rounding of the router logits to fp16 changes the top experts of some tokens, so in fp16 every token takes every
// expert. Some tokens of this model meet a Gated DeltaNet head whose output nearly cancels, about 400 times smaller
// than a typical head's, which the gated RMSNorm scales back up, so the fp16 rounding of the layer's input reaches the
// hidden state at up to about 0.02.
TEST_CASE("qwen3_5_moe with its MTP layer on 1, 2 and 4 ranks matches a reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    test_model model = full_moe_model;
    model.top_k = model.experts;
    check_against_reference(model, at::kHalf, 3e-2, size, std::nullopt, false);
}

TEST_CASE("qwen3_5 throws when its convolution window exceeds the largest causal_conv window", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    REQUIRE_NOTHROW(make_model_with_conv_kernel(ops::cuda::max_causal_conv_window + 1));
    REQUIRE_THROWS_WITH(
        make_model_with_conv_kernel(ops::cuda::max_causal_conv_window + 2),
        Catch::Matchers::ContainsSubstring("convolution window")
    );
}

}  // namespace pulsarlm::models::testing
