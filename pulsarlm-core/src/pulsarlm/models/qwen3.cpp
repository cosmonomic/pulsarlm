#include "pulsarlm/models/qwen3.hpp"

#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/attention/gqa.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/StringUtil.h>

#include <cmath>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen3";

std::string layer_weight_name(std::int64_t layer, const std::string& name) {
    return std::format("model.layers.{}.{}", layer, name);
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
    const at::Tensor weight = required_weight(weights, model_name, "model.embed_tokens.weight");
    if (weight.dim() != 2 || weight.size(0) * static_cast<std::int64_t>(comm.size()) < vocab_size) {
        throw std::invalid_argument(
            std::format("{}: model.embed_tokens.weight has the sizes {}", model_name, c10::str(weight.sizes()))
        );
    }
    return weight;
}

}  // namespace

qwen3::qwen3(
    const dense_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::int64_t max_running_requests,
    std::int64_t max_context_window
)
: config(config),
  comm(std::move(comm)),
  heads(config.n_heads, config.n_kv_heads, this->comm),
  max_decode_tokens(max_decode_tokens),
  embed_tokens(embedding_weight(weights, config.vocab_size, this->comm), this->comm) {
    const at::Tensor embedding = weights.at("model.embed_tokens.weight");
    const std::int64_t hidden_dim = embedding.size(1);
    this->norm = shaped_weight(weights, model_name, "model.norm.weight", {hidden_dim});
    const std::int64_t query_rows = this->heads.local_query_heads * config.head_dim;
    const std::int64_t kv_rows = this->heads.local_kv_heads * config.head_dim;
    const at::Tensor rope_turns = ops::make_rope_turns(config.rope, config.head_dim, embedding.device());

    for (std::int64_t layer_index = 0; layer_index < config.n_layers; layer_index++) {
        auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
            return shaped_weight(weights, model_name, layer_weight_name(layer_index, name), sizes);
        };
        const at::Tensor gate_proj = required_weight(
            weights,
            model_name,
            layer_weight_name(layer_index, "mlp.gate_proj.weight")
        );
        const std::int64_t intermediate_rows = gate_proj.dim() == 2 ? gate_proj.size(0) : 0;
        kv_layout_group layouts = kv_layout_group::keys_and_values(
            this->heads,
            config.head_dim,
            embedding.scalar_type(),
            page_size,
            static_cast<std::uint32_t>(layer_index * config.n_kv_heads),
            this->descriptors
        );
        gqa_attention attention(
            layouts,
            this->descriptors,
            rope_turns,
            1.0 / std::sqrt(static_cast<double>(config.head_dim)),
            std::nullopt,
            max_decode_tokens,
            max_context_window
        );
        this->layers.push_back(
            layer{
                .input_layernorm = weight("input_layernorm.weight", {hidden_dim}),
                .post_attention_layernorm = weight("post_attention_layernorm.weight", {hidden_dim}),
                .qkv_proj = at::cat(
                    {weight("self_attn.q_proj.weight", {query_rows, hidden_dim}),
                     weight("self_attn.k_proj.weight", {kv_rows, hidden_dim}),
                     weight("self_attn.v_proj.weight", {kv_rows, hidden_dim})}
                ),
                .q_norm = weight("self_attn.q_norm.weight", {config.head_dim}),
                .k_norm = weight("self_attn.k_norm.weight", {config.head_dim}),
                .layouts = std::move(layouts),
                .attention = std::move(attention),
                .o_proj = row_parallel_linear(
                    linear::dense(weight("self_attn.o_proj.weight", {hidden_dim, query_rows}))
                ),
                .mlp = gated_mlp<ops::activation::silu>(
                    linear::dense(
                        at::cat(
                            {weight("mlp.gate_proj.weight", {intermediate_rows, hidden_dim}),
                             weight("mlp.up_proj.weight", {intermediate_rows, hidden_dim})}
                        )
                    ),
                    linear::dense(weight("mlp.down_proj.weight", {hidden_dim, intermediate_rows}))
                ),
            }
        );
    }

    const std::int64_t pages = (max_context_window + page_size - 1) / page_size;
    this->counters = at::zeros(
        {ops::cuda::attention::gqa_counters(this->heads.local_kv_heads * max_running_requests * pages)},
        at::device(embedding.device()).dtype(at::kInt)
    );
}

std::span<const block_descriptor> qwen3::block_descriptors() const {
    return this->descriptors;
}

model_output qwen3::operator()(const batch& b, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const dense_config& c = this->config;
    const std::int64_t tokens = b.request_token_ids.size(0);
    const std::int64_t query_rows = this->heads.local_query_heads * c.head_dim;
    const std::int64_t kv_rows = this->heads.local_kv_heads * c.head_dim;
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
        const at::Tensor h = ops::cuda::rmsnorm(x, weights.input_layernorm, c.rms_norm_eps);
        const at::Tensor qkv = at::linear(h, weights.qkv_proj);
        const at::Tensor q = ops::cuda::rmsnorm(
            qkv.narrow(1, 0, query_rows).view({tokens, this->heads.local_query_heads, c.head_dim}),
            weights.q_norm,
            c.rms_norm_eps
        );
        const at::Tensor k = ops::cuda::rmsnorm(
            qkv.narrow(1, query_rows, kv_rows).view({tokens, this->heads.local_kv_heads, c.head_dim}),
            weights.k_norm,
            c.rms_norm_eps
        );
        const at::Tensor v = qkv.narrow(1, query_rows + kv_rows, kv_rows)
                                 .view({tokens, this->heads.local_kv_heads, c.head_dim});
        weights.layouts.write(k, v, b);
        const at::Tensor o = weights
                                 .attention(q, weights.layouts, b, this->counters, sequence_mass, sequence_mass_norm);
        x = x + weights.o_proj(o.view({tokens, query_rows}), this->comm);
        x = x + weights.mlp(ops::cuda::rmsnorm(x, weights.post_attention_layernorm, c.rms_norm_eps), this->comm);
    }
    const at::Tensor hidden = ops::cuda::rmsnorm(x, this->norm, c.rms_norm_eps);
    return model_output{
        .hidden = hidden,
        .draft_hidden = hidden,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
}

}  // namespace pulsarlm::models
