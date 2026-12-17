#include "pulsarlm/models/qwen3_5.hpp"

#include "pulsarlm/models/partial_rope.hpp"
#include "pulsarlm/models/qwen3_5_weights.hpp"
#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/attention/gqa.hpp"
#include "pulsarlm/ops/cuda/block_writes.hpp"
#include "pulsarlm/ops/cuda/causal_conv.hpp"
#include "pulsarlm/ops/cuda/gated_deltanet.hpp"
#include "pulsarlm/ops/cuda/gating.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/StringUtil.h>

#include <cmath>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen3_5";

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

const qwen3_5_config& base_config(const qwen3_5_config& config) {
    return config;
}

qwen3_5_config base_config(const qwen3_5_moe_config& config) {
    return qwen3_5_base_config(config);
}

gated_mlp<ops::activation::silu> layer_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen3_5_config& config,
    std::int64_t hidden_dim,
    at::Device device,
    const communicator&
) {
    return swiglu_mlp(weights, prefix, config.fp8_weight_block, hidden_dim, device);
}

qwen3_5_moe_mlp layer_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen3_5_moe_config& config,
    std::int64_t hidden_dim,
    at::Device,
    const communicator& comm
) {
    return moe_mlp(model_name, weights, prefix, config.num_experts_per_tok, hidden_dim, comm);
}

}  // namespace

template <typename config_type>
qwen3_5_model<config_type>::qwen3_5_model(
    const config_type& model_config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::int64_t max_running_requests,
    std::int64_t max_context_window,
    bool writes_hidden_states
)
: config(base_config(model_config)),
  comm(std::move(comm)),
  heads(this->config.n_heads, this->config.n_kv_heads, this->comm),
  page_size(page_size),
  max_decode_tokens(max_decode_tokens),
  embed_tokens(embedding_weight(weights, this->config.vocab_size, this->comm), this->comm) {
    const qwen3_5_config& config = this->config;
    const at::Tensor embedding = weights.at(text_weight_name("embed_tokens.weight"));
    const at::ScalarType dtype = embedding.scalar_type();
    const at::Device device = embedding.device();
    const std::int64_t hidden_dim = embedding.size(1);
    const auto size = static_cast<std::int64_t>(this->comm.size());
    const auto rank = static_cast<std::int64_t>(this->comm.rank());
    const std::int64_t local_key_heads = local_share(config.linear_n_key_heads, size, "key heads");
    const std::int64_t local_value_heads = local_share(config.linear_n_value_heads, size, "value heads");
    if (local_value_heads % local_key_heads != 0) {
        throw std::invalid_argument(std::format("{}: the value heads must be a multiple of the key heads", model_name));
    }
    if (config.linear_conv_kernel - 1 > ops::cuda::max_causal_conv_window) {
        throw std::invalid_argument(
            std::format(
                "{}: the convolution window of {} inputs exceeds the largest supported window of {}",
                model_name,
                config.linear_conv_kernel - 1,
                ops::cuda::max_causal_conv_window
            )
        );
    }
    const std::int64_t local_channels = 2 * local_key_heads * config.linear_key_head_dim +
        local_value_heads * config.linear_value_head_dim;
    const at::Tensor permutation = qwen3_5_rope_permutation(config, device);
    const at::Tensor rope_turns = ops::make_rope_turns(qwen3_5_rope(config), config.head_dim, device);
    this->norm = zero_centered(shaped_weight(weights, model_name, text_weight_name("norm.weight"), {hidden_dim}));

    std::vector<std::uint32_t> kv_layout_ids;
    std::uint32_t layout_id_base = 0;
    for (std::int64_t layer_index = 0; layer_index < static_cast<std::int64_t>(config.layer_types.size());
         layer_index++) {
        const std::string prefix = layer_weight_name(layer_index, "");
        auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
            return shaped_weight(weights, model_name, prefix + name, sizes);
        };
        auto linear_part = [&](const std::string& name, at::IntArrayRef sizes) {
            return linear_weight(weights, model_name, prefix + name, sizes);
        };
        std::variant<full_attention, linear_attention> mixer = [&]() -> std::variant<full_attention, linear_attention> {
            if (config.layer_types[static_cast<std::size_t>(layer_index)] == qwen3_5_layer_type::full_attention) {
                kv_layout_group layouts = kv_layout_group::keys_and_values(
                    this->heads,
                    config.head_dim,
                    dtype,
                    page_size,
                    layout_id_base,
                    this->descriptors
                );
                for (std::int64_t head = 0; head < this->heads.local_kv_heads; head++) {
                    kv_layout_ids.push_back(
                        layout_id_base + static_cast<std::uint32_t>(this->heads.first_kv_head + head)
                    );
                }
                layout_id_base += static_cast<std::uint32_t>(config.n_kv_heads * config.n_kv_heads);
                gqa_attention attention(
                    layouts,
                    this->descriptors,
                    rope_turns,
                    1.0 / std::sqrt(static_cast<double>(config.head_dim)),
                    std::nullopt,
                    max_decode_tokens,
                    max_context_window
                );
                return full_attention{
                    .qkv_proj = gated_query_qkv_proj(
                        weights,
                        prefix + "self_attn.",
                        config,
                        this->heads,
                        hidden_dim,
                        permutation
                    ),
                    .q_norm = zero_centered(weight("self_attn.q_norm.weight", {config.head_dim}))
                                  .index_select(0, permutation),
                    .k_norm = zero_centered(weight("self_attn.k_norm.weight", {config.head_dim}))
                                  .index_select(0, permutation),
                    .layouts = std::move(layouts),
                    .attention = std::move(attention),
                    .o_proj = row_parallel_linear(device_linear(
                        linear_part(
                            "self_attn.o_proj.weight",
                            {hidden_dim, this->heads.local_query_heads * config.head_dim}
                        ),
                        config.fp8_weight_block,
                        device
                    )),
                };
            }
            const std::uint32_t layout_id = layout_id_base +
                static_cast<std::uint32_t>((local_value_heads - 1) * config.linear_n_value_heads +
                                           rank * local_value_heads);
            layout_id_base += static_cast<std::uint32_t>(config.linear_n_value_heads * config.linear_n_value_heads);
            const std::int64_t value_rows = local_value_heads * config.linear_value_head_dim;
            return linear_attention{
                .delta_net = gated_delta_net<ops::activation::silu>(
                    gated_delta_net<ops::activation::silu>::weights{
                        .in_proj_qkv = device_linear(
                            linear_part("linear_attn.in_proj_qkv.weight", {local_channels, hidden_dim}),
                            config.fp8_weight_block,
                            device
                        ),
                        .in_proj_z = device_linear(
                            linear_part("linear_attn.in_proj_z.weight", {value_rows, hidden_dim}),
                            config.fp8_weight_block,
                            device
                        ),
                        .in_proj_a = device_linear(
                            linear_part("linear_attn.in_proj_a.weight", {local_value_heads, hidden_dim}),
                            config.fp8_weight_block,
                            device
                        ),
                        .in_proj_b = device_linear(
                            linear_part("linear_attn.in_proj_b.weight", {local_value_heads, hidden_dim}),
                            config.fp8_weight_block,
                            device
                        ),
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
                ),
                .out_proj = row_parallel_linear(device_linear(
                    linear_part("linear_attn.out_proj.weight", {hidden_dim, value_rows}),
                    config.fp8_weight_block,
                    device
                )),
            };
        }();
        this->layers.push_back(
            layer{
                .input_layernorm = zero_centered(weight("input_layernorm.weight", {hidden_dim})),
                .post_attention_layernorm = zero_centered(weight("post_attention_layernorm.weight", {hidden_dim})),
                .mixer = std::move(mixer),
                .mlp = layer_mlp(weights, prefix + "mlp.", model_config, hidden_dim, device, this->comm),
            }
        );
    }

    if (writes_hidden_states) {
        this->hidden_state_row = static_cast<std::int64_t>(this->descriptors.size());
        const std::size_t bytes = static_cast<std::size_t>(hidden_dim) * c10::elementSize(dtype);
        this->descriptors.emplace_back(
            hidden_state_block_descriptor{
                .bytes = block_offsets({bytes})[1],
                .layout_id = layout_id_base,
                .followed_layout_ids = kv_layout_ids,
            }
        );
    }

    const std::int64_t pages = (max_context_window + page_size - 1) / page_size;
    this->gqa_counters = at::zeros(
        {ops::cuda::attention::gqa_counters(this->heads.local_kv_heads * max_running_requests * pages)},
        at::device(device).dtype(at::kInt)
    );
    this->delta_rule_counters = at::zeros(
        {ops::cuda::gated_delta_rule_counters(max_running_requests, local_value_heads)},
        at::device(device).dtype(at::kInt)
    );
}

template <typename config_type>
std::span<const block_descriptor> qwen3_5_model<config_type>::block_descriptors() const {
    return this->descriptors;
}

template <typename config_type>
model_output qwen3_5_model<config_type>::operator()(const batch& b, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const qwen3_5_config& c = this->config;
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

    at::Tensor x = this->embed_tokens(b.request_token_ids, this->comm);
    for (const layer& weights : this->layers) {
        const at::Tensor h = ops::cuda::rmsnorm(x, weights.input_layernorm, eps);
        at::Tensor mixed;
        if (const auto* attention = std::get_if<full_attention>(&weights.mixer)) {
            const auto [q, gate, k, v] = gated_query_projections(attention->qkv_proj.apply(h), c, this->heads);
            const at::Tensor normed_k = ops::cuda::rmsnorm(k, attention->k_norm, eps);
            attention->layouts.write(normed_k, v, b);
            const at::Tensor o = attention->attention(
                ops::cuda::rmsnorm(q, attention->q_norm, eps),
                attention->layouts,
                b,
                this->gqa_counters,
                sequence_mass,
                sequence_mass_norm
            );
            const at::Tensor gated = ops::cuda::sigmoid_gated(o, gate);
            mixed = attention->o_proj(gated.view({o.size(0), -1}), this->comm);
        } else {
            const linear_attention& delta = std::get<linear_attention>(weights.mixer);
            mixed = delta.out_proj(delta.delta_net(h, b, this->delta_rule_counters), this->comm);
        }
        x = x + mixed;
        x = x + weights.mlp(ops::cuda::rmsnorm(x, weights.post_attention_layernorm, eps), this->comm);
    }
    at::Tensor hidden = ops::cuda::rmsnorm(x, this->norm, eps);
    if (this->hidden_state_row) {
        ops::cuda::write_hidden_states(
            hidden,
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
        .hidden = hidden,
        .draft_hidden = hidden,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
}

template class qwen3_5_model<qwen3_5_config>;
template class qwen3_5_model<qwen3_5_moe_config>;

}  // namespace pulsarlm::models
