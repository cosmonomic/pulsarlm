#include "pulsarlm/models/qwen3_5_mtp.hpp"

#include "pulsarlm/models/qwen3_5_weights.hpp"
#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/gating.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <string_view>
#include <utility>
#include <variant>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen3_5_mtp";
const std::string layer_prefix = "mtp.layers.0.";

/*!
 * @brief The layout ids of the kv layouts among descriptors, which the draft layouts follow.
 */
std::vector<std::uint32_t> kv_layout_ids(std::span<const block_descriptor> descriptors) {
    std::vector<std::uint32_t> ids;
    for (const block_descriptor& descriptor : descriptors) {
        if (const auto* kv = std::get_if<kv_block_descriptor>(&descriptor)) {
            ids.push_back(kv->layout_id);
        }
    }
    return ids;
}

/*!
 * @brief The layout id after the largest layout id among descriptors.
 */
std::uint32_t first_free_layout_id(std::span<const block_descriptor> descriptors) {
    std::uint32_t next = 0;
    for (const block_descriptor& descriptor : descriptors) {
        next = std::max(next, std::visit([](const auto& kind) { return kind.layout_id; }, descriptor) + 1);
    }
    return next;
}

at::Tensor embedding_weight(const std::unordered_map<std::string, at::Tensor>& weights) {
    return required_weight(weights, model_name, "model.language_model.embed_tokens.weight");
}

const qwen3_5_config& base_config(const qwen3_5_config& config) {
    return config;
}

qwen3_5_config base_config(const qwen3_5_moe_config& config) {
    return qwen3_5_base_config(config);
}

gated_mlp<ops::activation::silu> layer_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const qwen3_5_config& config,
    at::Device device,
    const communicator&
) {
    return swiglu_mlp(weights, layer_prefix + "mlp.", config.fp8_weight_block, config.hidden_size, device);
}

qwen3_5_moe_mlp layer_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const qwen3_5_moe_config& config,
    at::Device,
    const communicator& comm
) {
    return moe_mlp(model_name, weights, layer_prefix + "mlp.", config.num_experts_per_tok, config.hidden_size, comm);
}

}  // namespace

template <typename config_type>
qwen3_5_mtp_model<config_type>::qwen3_5_mtp_model(
    const config_type& model_config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::span<const block_descriptor> model_descriptors,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_context_window
)
: config(base_config(model_config)),
  comm(std::move(comm)),
  heads(this->config.n_heads, this->config.n_kv_heads, this->comm),
  descriptors(model_descriptors.begin(), model_descriptors.end()),
  model_layouts(model_descriptors.size()),
  embed_tokens(embedding_weight(weights), this->comm),
  pre_fc_norm_embedding(
      zero_centered(shaped_weight(weights, model_name, "mtp.pre_fc_norm_embedding.weight", {this->config.hidden_size}))
  ),
  pre_fc_norm_hidden(
      zero_centered(shaped_weight(weights, model_name, "mtp.pre_fc_norm_hidden.weight", {this->config.hidden_size}))
  ),
  fc(shaped_weight(weights, model_name, "mtp.fc.weight", {this->config.hidden_size, 2 * this->config.hidden_size})),
  input_layernorm(zero_centered(
      shaped_weight(weights, model_name, layer_prefix + "input_layernorm.weight", {this->config.hidden_size})
  )),
  post_attention_layernorm(zero_centered(
      shaped_weight(weights, model_name, layer_prefix + "post_attention_layernorm.weight", {this->config.hidden_size})
  )),
  qkv_proj(gated_query_qkv_proj(
      weights,
      layer_prefix + "self_attn.",
      this->config,
      this->heads,
      this->config.hidden_size,
      qwen3_5_rope_permutation(this->config, embedding_weight(weights).device())
  )),
  q_norm(zero_centered(
             shaped_weight(weights, model_name, layer_prefix + "self_attn.q_norm.weight", {this->config.head_dim})
  )
             .index_select(0, qwen3_5_rope_permutation(this->config, embedding_weight(weights).device()))),
  k_norm(zero_centered(
             shaped_weight(weights, model_name, layer_prefix + "self_attn.k_norm.weight", {this->config.head_dim})
  )
             .index_select(0, qwen3_5_rope_permutation(this->config, embedding_weight(weights).device()))),
  layouts(
      kv_layout_group::draft(
          this->heads,
          this->config.head_dim,
          embedding_weight(weights).scalar_type(),
          page_size,
          first_free_layout_id(model_descriptors),
          kv_layout_ids(model_descriptors),
          this->descriptors
      )
  ),
  attention(
      ops::make_rope_turns(qwen3_5_rope(this->config), this->config.head_dim, embedding_weight(weights).device()),
      1.0 / std::sqrt(static_cast<double>(this->config.head_dim)),
      max_context_window
  ),
  o_proj(device_linear(
      linear_weight(
          weights,
          model_name,
          layer_prefix + "self_attn.o_proj.weight",
          {this->config.hidden_size, this->heads.local_query_heads * this->config.head_dim}
      ),
      this->config.fp8_weight_block,
      embedding_weight(weights).device()
  )),
  mlp(layer_mlp(weights, model_config, embedding_weight(weights).device(), this->comm)),
  norm(zero_centered(shaped_weight(weights, model_name, "mtp.norm.weight", {this->config.hidden_size}))) {}

template <typename config_type>
std::span<const block_descriptor> qwen3_5_mtp_model<config_type>::block_descriptors() const {
    return std::span<const block_descriptor>(this->descriptors).subspan(this->model_layouts);
}

template <typename config_type> std::size_t qwen3_5_mtp_model<config_type>::draft_hidden_dim() const {
    return static_cast<std::size_t>(this->config.hidden_size);
}

template <typename config_type> at::ScalarType qwen3_5_mtp_model<config_type>::draft_hidden_dtype() const {
    return this->fc.scalar_type();
}

template <typename config_type>
model_output
qwen3_5_mtp_model<config_type>::operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const double eps = this->config.rms_norm_eps;
    const at::Tensor embedded = ops::cuda::rmsnorm(
        this->embed_tokens(pass.request_token_ids, this->comm),
        this->pre_fc_norm_embedding,
        eps
    );
    const at::Tensor previous = ops::cuda::rmsnorm(hidden, this->pre_fc_norm_hidden, eps);
    at::Tensor x = at::linear(at::cat({embedded, previous}, -1), this->fc);

    const at::Tensor h = ops::cuda::rmsnorm(x, this->input_layernorm, eps);
    const auto [q, gate, k, v] = gated_query_projections(this->qkv_proj.apply(h), this->config, this->heads);
    this->layouts.write(ops::cuda::rmsnorm(k, this->k_norm, eps), v, pass);
    const at::Tensor o = this->attention(ops::cuda::rmsnorm(q, this->q_norm, eps), this->layouts, pass);
    const at::Tensor gated = ops::cuda::sigmoid_gated(o, gate);
    x = x + this->o_proj(gated.view({o.size(0), -1}), this->comm);
    x = x + this->mlp(ops::cuda::rmsnorm(x, this->post_attention_layernorm, eps), this->comm);
    const at::Tensor normed = ops::cuda::rmsnorm(x, this->norm, eps);
    return model_output{
        .hidden = normed,
        .draft_hidden = normed,
        .sequence_mass = at::Tensor(),
        .sequence_mass_norm = at::Tensor(),
    };
}

template class qwen3_5_mtp_model<qwen3_5_config>;
template class qwen3_5_mtp_model<qwen3_5_moe_config>;

}  // namespace pulsarlm::models
