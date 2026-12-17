#include "pulsarlm/models/qwen4_exp.hpp"

#include "pulsarlm/models/qwen3_5_weights.hpp"
#include "pulsarlm/models/qwen4_exp_weights.hpp"
#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/attention/qsa.hpp"
#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/cuda/block_writes.hpp"
#include "pulsarlm/ops/cuda/causal_conv.hpp"
#include "pulsarlm/ops/cuda/gated_deltanet.hpp"
#include "pulsarlm/ops/cuda/gating.hpp"
#include "pulsarlm/ops/cuda/hyper_connection.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/StringUtil.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen4_exp";

std::string text_weight_name(const std::string& name) {
    return "model.language_model." + name;
}

std::string layer_weight_name(std::int64_t layer, const std::string& name) {
    return text_weight_name(std::format("layers.{}.{}", layer, name));
}

std::int64_t local_share(std::int64_t total, std::int64_t size, std::string_view what) {
    if (total % size != 0) {
        throw std::invalid_argument(
            std::format("{}: {} {} do not split across {} GPUs", model_name, total, what, size)
        );
    }
    return total / size;
}

void check_convolution_window(std::int64_t window) {
    if (window > ops::cuda::max_causal_conv_window) {
        throw std::invalid_argument(
            std::format(
                "{}: the convolution window of {} inputs exceeds the largest supported window of {}",
                model_name,
                window,
                ops::cuda::max_causal_conv_window
            )
        );
    }
}

/*!
 * @throws std::invalid_argument When the embedding is missing, or when its rows on every GPU together do not cover the
 * vocabulary.
 */
at::Tensor embedding_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::int64_t vocab_size,
    const communicator& comm
) {
    const std::string name = text_weight_name("embed_tokens.weight");
    const at::Tensor weight = required_weight(weights, model_name, name);
    if (weight.dim() != 2 || weight.size(0) * static_cast<std::int64_t>(comm.size()) < vocab_size) {
        throw std::invalid_argument(std::format("{}: {} has the sizes {}", model_name, name, c10::str(weight.sizes())));
    }
    return weight;
}

/*!
 * @brief The n-gram table rows of this GPU, in the single shard named with prefix.
 *
 * @throws std::invalid_argument When shard_0 is missing or another shard is present.
 */
at::Tensor ngram_table(const std::unordered_map<std::string, at::Tensor>& weights, const std::string& prefix) {
    if (weights.contains(prefix + "shard_1.weight")) {
        throw std::invalid_argument(
            std::format("{}: the n-gram table {} must be the single shard_0", model_name, prefix)
        );
    }
    return required_weight(weights, model_name, prefix + "shard_0.weight");
}

/*!
 * @brief The window of the convolution of the per-layer embedding of the layer named with prefix.
 */
std::int64_t per_layer_embedding_window(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config
) {
    const at::Tensor conv = required_weight(weights, model_name, prefix + "ple.conv1d.weight");
    if (conv.dim() != 3) {
        throw std::invalid_argument(
            std::format("{}: {}ple.conv1d.weight has the sizes {}", model_name, prefix, c10::str(conv.sizes()))
        );
    }
    return (conv.size(2) - 1) * config.ngram_size;
}

per_layer_embedding::weights per_layer_embedding_weights(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config,
    const communicator& comm,
    at::Device device
) {
    const std::string p = prefix + "ple.";
    const std::string e = p + "ple_embedding.";
    const std::int64_t streams_dim = config.hc_count * config.hidden_size;
    const at::Tensor table = ngram_table(weights, e + "ngram_embedding.");
    const at::Tensor multipliers = required_weight(weights, model_name, e + "layer_multipliers").to(device, at::kLong);
    const at::Tensor head_vocab_sizes = required_weight(weights, model_name, e + "ngram_heads_vocab_sizes")
                                            .to(device, at::kLong);
    const at::Tensor head_offsets = required_weight(weights, model_name, e + "ngram_heads_offsets")
                                        .to(device, at::kLong);
    const std::int64_t ids = head_vocab_sizes.size(0);
    if (multipliers.dim() != 1 || multipliers.size(0) != config.ngram_size || head_vocab_sizes.dim() != 1 ||
        ids % (config.ngram_size - 1) != 0 || head_offsets.sizes() != head_vocab_sizes.sizes()) {
        throw std::invalid_argument(std::format("{}: the n-gram buffers of {} must match ngram_size", model_name, p));
    }
    if (table.dim() != 2 ||
        (head_offsets + head_vocab_sizes).max().item<std::int64_t>() >
            table.size(0) * static_cast<std::int64_t>(comm.size())) {
        throw std::invalid_argument(
            std::format("{}: the n-gram table rows of every GPU together do not cover the ids of {}", model_name, p)
        );
    }
    const std::int64_t embedding_dim = ids * table.size(1);
    const std::int64_t kernel = per_layer_embedding_window(weights, prefix, config) / config.ngram_size + 1;
    auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
        return shaped_weight(weights, model_name, p + name, sizes);
    };
    return per_layer_embedding::weights{
        .table = vocab_parallel_embedding(table, comm),
        .hash =
            ops::cuda::ngram_hash{
                .multipliers = multipliers,
                .head_vocab_sizes = head_vocab_sizes,
                .head_offsets = head_offsets,
                .eos_token_id = config.eos_token_id,
            },
        .key_proj = weight("key_proj.weight", {streams_dim, embedding_dim}),
        .value_proj = weight("value_proj.weight", {config.hidden_size, embedding_dim}),
        .norm_key = zero_centered(weight("norm_key.weight", {streams_dim})),
        .norm_query = zero_centered(weight("norm_query.weight", {streams_dim})),
        .norm_conv = zero_centered(weight("norm_conv.weight", {streams_dim})),
        .conv = weight("conv1d.weight", {streams_dim, 1, kernel}),
    };
}

void inject(at::Tensor& streams, std::optional<std::pair<at::Tensor, at::Tensor>>& pending) {
    if (pending) {
        streams = ops::cuda::hyper_connection_inject(streams, pending->first.contiguous(), pending->second);
        pending.reset();
    }
}

}  // namespace

qwen4_exp::qwen4_exp(
    const qwen4_exp_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::int64_t max_running_requests,
    std::int64_t max_context_window,
    bool writes_hidden_states
)
: config(config),
  comm(std::move(comm)),
  heads(config.n_heads, config.n_kv_heads, this->comm),
  page_size(page_size),
  max_decode_tokens(max_decode_tokens),
  embed_tokens(embedding_weight(weights, config.vocab_size, this->comm), this->comm),
  final_mixer(make_hyper_connection_mixer(weights, text_weight_name("hyper_connection_mixer."), config)) {
    const at::Tensor embedding = weights.at(text_weight_name("embed_tokens.weight"));
    const at::ScalarType dtype = embedding.scalar_type();
    const at::Device device = embedding.device();
    const std::int64_t hidden_dim = config.hidden_size;
    const auto size = static_cast<std::int64_t>(this->comm.size());
    const auto rank = static_cast<std::int64_t>(this->comm.rank());
    const std::int64_t local_key_heads = local_share(config.linear_n_key_heads, size, "key heads");
    const std::int64_t local_value_heads = local_share(config.linear_n_value_heads, size, "value heads");
    if (local_value_heads % local_key_heads != 0) {
        throw std::invalid_argument(std::format("{}: the value heads must be a multiple of the key heads", model_name));
    }
    if (config.linear_output_gate != ops::activation::silu && config.linear_output_gate != ops::activation::sigmoid) {
        throw std::invalid_argument(std::format("{}: the output gate must be silu or sigmoid", model_name));
    }
    if (config.indexer_compress_ratio < 1 || page_size % config.indexer_compress_ratio != 0) {
        throw std::invalid_argument(
            std::format("{}: the indexer compress ratio must divide the page size", model_name)
        );
    }
    check_convolution_window(config.linear_conv_kernel - 1);
    for (const std::int64_t layer : config.ple_layers) {
        if (layer < 0 || layer >= static_cast<std::int64_t>(config.layer_types.size()) ||
            config.layer_types[static_cast<std::size_t>(layer)] != qwen4_exp_layer_type::linear_attention) {
            throw std::invalid_argument(
                std::format("{}: the per-layer embedding layer {} is not a Gated DeltaNet layer", model_name, layer)
            );
        }
        check_convolution_window(per_layer_embedding_window(weights, layer_weight_name(layer, ""), config));
    }
    const std::int64_t local_channels = 2 * local_key_heads * config.linear_key_head_dim +
        local_value_heads * config.linear_value_head_dim;
    const at::Tensor permutation = qwen4_exp_rope_permutation(config, device);
    const at::Tensor index_permutation = qwen4_exp_index_rope_permutation(config, device);
    const at::Tensor rope_turns = ops::make_rope_turns(qwen4_exp_rope(config), config.head_dim, device);
    const at::Tensor index_rope_turns = ops::make_rope_turns(
        qwen4_exp_index_rope(config),
        config.indexer_head_dim,
        device
    );

    std::vector<std::uint32_t> kv_layout_ids;
    std::uint32_t layout_id_base = 0;
    for (std::int64_t layer_index = 0; layer_index < static_cast<std::int64_t>(config.layer_types.size());
         layer_index++) {
        const std::string prefix = layer_weight_name(layer_index, "");
        auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
            return shaped_weight(weights, model_name, prefix + name, sizes);
        };
        auto dense = [&](const std::string& name, at::IntArrayRef sizes) { return linear::dense(weight(name, sizes)); };
        std::variant<indexed_attention, linear_attention> mixer =
            [&]() -> std::variant<indexed_attention, linear_attention> {
            if (config.layer_types[static_cast<std::size_t>(layer_index)] == qwen4_exp_layer_type::indexed_attention) {
                kv_layout_group layouts = kv_layout_group::keys_and_values(
                    this->heads,
                    config.head_dim,
                    dtype,
                    page_size,
                    layout_id_base,
                    this->descriptors
                );
                std::vector<std::uint32_t> layer_ids;
                for (std::int64_t head = 0; head < this->heads.local_kv_heads; head++) {
                    layer_ids.push_back(layout_id_base + static_cast<std::uint32_t>(this->heads.first_kv_head + head));
                }
                kv_layout_ids.insert(kv_layout_ids.end(), layer_ids.begin(), layer_ids.end());
                index_key_layout index_layout(
                    config.indexer_head_dim,
                    config.indexer_compress_ratio,
                    zero_centered(weight("self_attn.indexer.k_layernorm.weight", {config.indexer_head_dim}))
                        .index_select(0, index_permutation),
                    config.rms_norm_eps,
                    dtype,
                    page_size,
                    layout_id_base + static_cast<std::uint32_t>(config.n_kv_heads * config.n_kv_heads),
                    layer_ids,
                    this->descriptors
                );
                layout_id_base += static_cast<std::uint32_t>(config.n_kv_heads * config.n_kv_heads + 1);
                qsa_attention attention(
                    layouts,
                    this->descriptors,
                    rope_turns,
                    1.0 / std::sqrt(static_cast<double>(config.head_dim)),
                    index_rope_turns,
                    1.0 / std::sqrt(static_cast<double>(config.indexer_head_dim)),
                    config.indexer_budget / config.indexer_compress_ratio,
                    max_decode_tokens,
                    max_context_window
                );
                return indexed_attention{
                    .qkv_proj = indexed_qkv_proj(weights, prefix, config, this->heads, permutation, index_permutation),
                    .q_norm = zero_centered(weight("self_attn.q_norm.weight", {config.head_dim}))
                                  .index_select(0, permutation),
                    .k_norm = zero_centered(weight("self_attn.k_norm.weight", {config.head_dim}))
                                  .index_select(0, permutation),
                    .index_q_norm = zero_centered(
                                        weight("self_attn.indexer.q_layernorm.weight", {config.indexer_head_dim})
                    )
                                        .index_select(0, index_permutation),
                    .layouts = std::move(layouts),
                    .index_layout = std::move(index_layout),
                    .attention = std::move(attention),
                    .o_proj = row_parallel_linear(
                        dense("self_attn.o_proj.weight", {hidden_dim, this->heads.local_query_heads * config.head_dim})
                    ),
                };
            }
            const std::uint32_t layout_id = layout_id_base +
                static_cast<std::uint32_t>((local_value_heads - 1) * config.linear_n_value_heads +
                                           rank * local_value_heads);
            const std::int64_t value_rows = local_value_heads * config.linear_value_head_dim;
            auto delta_net = [&]<ops::activation gate_activation>() {
                return gated_delta_net<gate_activation>(
                    typename gated_delta_net<gate_activation>::weights{
                        .in_proj_qkv = dense("linear_attn.in_proj_qkv.weight", {local_channels, hidden_dim}),
                        .in_proj_z = dense("linear_attn.in_proj_z.weight", {value_rows, hidden_dim}),
                        .in_proj_a = dense("linear_attn.in_proj_a.weight", {local_value_heads, hidden_dim}),
                        .in_proj_b = dense("linear_attn.in_proj_b.weight", {local_value_heads, hidden_dim}),
                        .conv = weight("linear_attn.conv1d.weight", {local_channels, 1, config.linear_conv_kernel}),
                        .dt_bias = weight("linear_attn.dt_bias", {local_value_heads}).to(at::kFloat),
                        .neg_a = -weight("linear_attn.A_log", {local_value_heads}).to(at::kFloat).exp(),
                        .norm = weight("linear_attn.norm.weight", {config.linear_value_head_dim}),
                    },
                    local_key_heads,
                    config.linear_key_head_dim,
                    local_value_heads,
                    config.linear_value_head_dim,
                    config.rms_norm_eps,
                    dtype,
                    page_size,
                    max_decode_tokens,
                    layout_id,
                    this->descriptors
                );
            };
            linear_attention attention{
                .delta_net = config.linear_output_gate == ops::activation::sigmoid
                    ? decltype(linear_attention::delta_net)(delta_net.template operator()<ops::activation::sigmoid>())
                    : decltype(linear_attention::delta_net)(delta_net.template operator()<ops::activation::silu>()),
                .out_proj = row_parallel_linear(dense("linear_attn.out_proj.weight", {hidden_dim, value_rows})),
                .embedding = std::nullopt,
            };
            if (std::ranges::contains(config.ple_layers, layer_index)) {
                attention.embedding.emplace(
                    per_layer_embedding_weights(weights, prefix, config, this->comm, device),
                    config.hc_count,
                    config.rms_norm_eps,
                    dtype,
                    page_size,
                    max_decode_tokens,
                    layout_id_base +
                        static_cast<std::uint32_t>(config.linear_n_value_heads * config.linear_n_value_heads),
                    this->descriptors
                );
                layout_id_base += 1;
            }
            layout_id_base += static_cast<std::uint32_t>(config.linear_n_value_heads * config.linear_n_value_heads);
            return attention;
        }();
        this->layers.push_back(
            layer{
                .attention_connection = make_hyper_connection(weights, prefix + "attn_hyper_connection.", config),
                .mixer = std::move(mixer),
                .mlp_connection = make_hyper_connection(weights, prefix + "mlp_hyper_connection.", config),
                .mlp = moe_mlp(
                    model_name,
                    weights,
                    prefix + "mlp.",
                    config.num_experts_per_tok,
                    hidden_dim,
                    this->comm
                ),
            }
        );
    }

    if (writes_hidden_states) {
        this->hidden_state_row = static_cast<std::int64_t>(this->descriptors.size());
        const std::size_t bytes = static_cast<std::size_t>(config.hc_count * hidden_dim) * c10::elementSize(dtype);
        this->descriptors.emplace_back(
            hidden_state_block_descriptor{
                .bytes = block_offsets({bytes})[1],
                .layout_id = layout_id_base,
                .followed_layout_ids = kv_layout_ids,
            }
        );
    }

    const std::int64_t pages = (max_context_window + page_size - 1) / page_size;
    this->qsa_counters = at::zeros(
        {ops::cuda::attention::qsa_counters(this->heads.local_kv_heads * max_running_requests * pages)},
        at::device(device).dtype(at::kInt)
    );
    this->delta_rule_counters = at::zeros(
        {ops::cuda::gated_delta_rule_counters(max_running_requests, local_value_heads)},
        at::device(device).dtype(at::kInt)
    );
}

std::span<const block_descriptor> qwen4_exp::block_descriptors() const {
    return this->descriptors;
}

model_output qwen4_exp::operator()(const batch& b, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const qwen4_exp_config& c = this->config;
    const double eps = c.rms_norm_eps;
    const std::int64_t sequence_blocks = b.sequence_block_ptrs.size(0);
    at::Tensor sequence_mass = at::empty(
        {sequence_blocks * this->max_decode_tokens * this->heads.local_query_heads_per_kv_head},
        b.request_mass_weights.options()
    );
    at::Tensor sequence_mass_norm = at::empty(
        {sequence_blocks * this->max_decode_tokens},
        b.request_mass_weights.options()
    );

    at::Tensor streams = this->embed_tokens(b.request_token_ids, this->comm).repeat({1, c.hc_count});
    std::optional<std::pair<at::Tensor, at::Tensor>> pending;
    for (const layer& weights : this->layers) {
        const auto* delta = std::get_if<linear_attention>(&weights.mixer);
        if (delta != nullptr && delta->embedding) {
            inject(streams, pending);
            streams = streams + (*delta->embedding)(streams, b, this->comm);
        }
        auto [input, injection_weights] = pending
            ? weights.attention_connection.mix(streams, pending->first, pending->second)
            : weights.attention_connection.mix(streams);
        at::Tensor block_output;
        if (delta != nullptr) {
            const at::Tensor gated = std::visit(
                [&](const auto& net) { return net(input, b, this->delta_rule_counters); },
                delta->delta_net
            );
            block_output = delta->out_proj(gated, this->comm);
        } else {
            const indexed_attention& attention = std::get<indexed_attention>(weights.mixer);
            const auto [q, gate, k, v, index_queries, index_keys] = indexed_projections(
                attention.qkv_proj.apply(input),
                c,
                this->heads
            );
            attention.layouts.write(ops::cuda::rmsnorm(k, attention.k_norm, eps), v, b);
            attention.index_layout.write(index_keys, b);
            const at::Tensor o = attention.attention(
                ops::cuda::rmsnorm(q, attention.q_norm, eps),
                ops::cuda::rmsnorm(index_queries, attention.index_q_norm, eps),
                attention.layouts,
                attention.index_layout,
                b,
                this->qsa_counters,
                sequence_mass,
                sequence_mass_norm
            );
            const at::Tensor gated = ops::cuda::sigmoid_gated(o, gate);
            block_output = attention.o_proj(gated.view({o.size(0), -1}), this->comm);
        }
        pending.emplace(std::move(block_output), std::move(injection_weights));
        std::tie(input, injection_weights) = weights.mlp_connection.mix(streams, pending->first, pending->second);
        pending.emplace(weights.mlp(input, this->comm), std::move(injection_weights));
    }
    inject(streams, pending);
    if (this->hidden_state_row) {
        ops::cuda::write_hidden_states(
            streams,
            ops::cuda::token_list{
                .request_offsets = b.request_offsets,
                .request_rope_positions = b.request_rope_positions,
            },
            ops::cuda::written_block_list{
                .request_block_offsets = b.request_block_offsets.narrow(0, *this->hidden_state_row, 1),
                .sequence_block_ptrs = b.sequence_block_ptrs,
                .page_size = this->page_size,
            },
            0
        );
    }
    return model_output{
        .hidden = this->final_mixer(streams),
        .draft_hidden = streams,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
}

}  // namespace pulsarlm::models
