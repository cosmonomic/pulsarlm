#include "pulsarlm/models/qwen4_exp_mtp.hpp"

#include "pulsarlm/models/qwen3_5_weights.hpp"
#include "pulsarlm/models/qwen4_exp_weights.hpp"
#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/gating.hpp"
#include "pulsarlm/ops/cuda/hyper_connection.hpp"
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

constexpr std::string_view model_name = "qwen4_exp_mtp";
const std::string layer_prefix = "mtp.layers.0.";

/*!
 * @brief The layout ids of the kv layouts among descriptors, which the draft kv layouts follow.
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

/*!
 * @brief The layout ids of the draft kv layouts of the local KV heads of heads, which start at first_layout_id.
 */
std::vector<std::uint32_t> draft_layout_ids(const attention_heads& heads, std::uint32_t first_layout_id) {
    std::vector<std::uint32_t> ids;
    for (std::int64_t head = heads.first_kv_head; head < heads.first_kv_head + heads.local_kv_heads; head++) {
        ids.push_back(first_layout_id + static_cast<std::uint32_t>(head));
    }
    return ids;
}

}  // namespace

qwen4_exp_mtp::qwen4_exp_mtp(
    const qwen4_exp_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::span<const block_descriptor> model_descriptors,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_context_window
)
: config(config),
  comm(std::move(comm)),
  heads(config.n_heads, config.n_kv_heads, this->comm),
  descriptors(model_descriptors.begin(), model_descriptors.end()),
  model_layouts(model_descriptors.size()),
  embed_tokens(embedding_weight(weights), this->comm),
  pre_fc_norm_embedding(
      zero_centered(shaped_weight(weights, model_name, "mtp.pre_fc_norm_embedding.weight", {config.hidden_size}))
  ),
  pre_fc_norm_hidden(zero_centered(
      shaped_weight(weights, model_name, "mtp.pre_fc_norm_hidden.weight", {config.hc_count * config.hidden_size})
  )),
  fc_embedding(shaped_weight(weights, model_name, "mtp.fc_embedding.weight", {config.hidden_size, config.hidden_size})),
  fc_hidden(shaped_weight(weights, model_name, "mtp.fc_hidden.weight", {config.hidden_size, config.hidden_size})),
  attention_connection(make_hyper_connection(weights, layer_prefix + "attn_hyper_connection.", config)),
  qkv_proj(indexed_qkv_proj(
      weights,
      layer_prefix,
      config,
      this->heads,
      qwen4_exp_rope_permutation(config, embedding_weight(weights).device()),
      qwen4_exp_index_rope_permutation(config, embedding_weight(weights).device())
  )),
  q_norm(zero_centered(shaped_weight(weights, model_name, layer_prefix + "self_attn.q_norm.weight", {config.head_dim}))
             .index_select(0, qwen4_exp_rope_permutation(config, embedding_weight(weights).device()))),
  k_norm(zero_centered(shaped_weight(weights, model_name, layer_prefix + "self_attn.k_norm.weight", {config.head_dim}))
             .index_select(0, qwen4_exp_rope_permutation(config, embedding_weight(weights).device()))),
  index_q_norm(zero_centered(shaped_weight(
                                 weights,
                                 model_name,
                                 layer_prefix + "self_attn.indexer.q_layernorm.weight",
                                 {config.indexer_head_dim}
                             ))
                   .index_select(0, qwen4_exp_index_rope_permutation(config, embedding_weight(weights).device()))),
  layouts(
      kv_layout_group::draft(
          this->heads,
          config.head_dim,
          embedding_weight(weights).scalar_type(),
          page_size,
          first_free_layout_id(model_descriptors),
          kv_layout_ids(model_descriptors),
          this->descriptors
      )
  ),
  index_layout(
      config.indexer_head_dim,
      config.indexer_compress_ratio,
      zero_centered(shaped_weight(
                        weights,
                        model_name,
                        layer_prefix + "self_attn.indexer.k_layernorm.weight",
                        {config.indexer_head_dim}
                    ))
          .index_select(0, qwen4_exp_index_rope_permutation(config, embedding_weight(weights).device())),
      config.rms_norm_eps,
      embedding_weight(weights).scalar_type(),
      page_size,
      first_free_layout_id(model_descriptors) + static_cast<std::uint32_t>(config.n_kv_heads * config.n_kv_heads),
      draft_layout_ids(this->heads, first_free_layout_id(model_descriptors)),
      this->descriptors
  ),
  attention(
      ops::make_rope_turns(qwen4_exp_rope(config), config.head_dim, embedding_weight(weights).device()),
      1.0 / std::sqrt(static_cast<double>(config.head_dim)),
      ops::make_rope_turns(qwen4_exp_index_rope(config), config.indexer_head_dim, embedding_weight(weights).device()),
      1.0 / std::sqrt(static_cast<double>(config.indexer_head_dim)),
      config.indexer_budget / config.indexer_compress_ratio,
      max_context_window
  ),
  o_proj(
      linear::dense(shaped_weight(
          weights,
          model_name,
          layer_prefix + "self_attn.o_proj.weight",
          {config.hidden_size, this->heads.local_query_heads * config.head_dim}
      ))
  ),
  mlp_connection(make_hyper_connection(weights, layer_prefix + "mlp_hyper_connection.", config)),
  mlp(moe_mlp(model_name, weights, layer_prefix + "mlp.", config.num_experts_per_tok, config.hidden_size, this->comm)),
  mixer(make_hyper_connection_mixer(weights, "mtp.hyper_connection_mixer.", config)) {}

std::span<const block_descriptor> qwen4_exp_mtp::block_descriptors() const {
    return std::span<const block_descriptor>(this->descriptors).subspan(this->model_layouts);
}

std::size_t qwen4_exp_mtp::draft_hidden_dim() const {
    return static_cast<std::size_t>(this->config.hc_count * this->config.hidden_size);
}

at::ScalarType qwen4_exp_mtp::draft_hidden_dtype() const {
    return this->fc_hidden.scalar_type();
}

model_output qwen4_exp_mtp::operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const qwen4_exp_config& c = this->config;
    const double eps = c.rms_norm_eps;
    const std::int64_t tokens = hidden.size(0);
    const at::Tensor embedded = at::linear(
        ops::cuda::rmsnorm(this->embed_tokens(pass.request_token_ids, this->comm), this->pre_fc_norm_embedding, eps),
        this->fc_embedding
    );
    at::Tensor streams = at::linear(
                             ops::cuda::rmsnorm(hidden.contiguous(), this->pre_fc_norm_hidden, eps)
                                 .view({tokens, c.hc_count, c.hidden_size}),
                             this->fc_hidden
    )
                             .view({tokens, c.hc_count * c.hidden_size});
    const at::Tensor whole = at::ones({tokens, c.hc_count}, embedded.options());
    auto [input, injection_weights] = this->attention_connection.mix(streams, embedded, whole);
    const auto [q, gate, k, v, index_queries, index_keys] = indexed_projections(
        this->qkv_proj.apply(input),
        c,
        this->heads
    );
    this->layouts.write(ops::cuda::rmsnorm(k, this->k_norm, eps), v, pass);
    this->index_layout.write(index_keys, pass);
    const at::Tensor o = this->attention(
        ops::cuda::rmsnorm(q, this->q_norm, eps),
        ops::cuda::rmsnorm(index_queries, this->index_q_norm, eps),
        this->layouts,
        this->index_layout,
        pass
    );
    const at::Tensor gated = ops::cuda::sigmoid_gated(o, gate);
    const at::Tensor attended = this->o_proj(gated.view({o.size(0), -1}), this->comm);
    std::tie(input, injection_weights) = this->mlp_connection.mix(streams, attended, injection_weights);
    streams = ops::cuda::hyper_connection_inject(streams, this->mlp(input, this->comm), injection_weights);
    return model_output{
        .hidden = this->mixer(streams),
        .draft_hidden = streams,
        .sequence_mass = at::Tensor(),
        .sequence_mass_norm = at::Tensor(),
    };
}

}  // namespace pulsarlm::models
