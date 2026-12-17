#include "pulsarlm/models/gemma4.hpp"

#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/attention/gqa.hpp"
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

constexpr std::string_view model_name = "gemma4";

std::string text_weight_name(const std::string& name) {
    return "model.language_model." + name;
}

std::string layer_weight_name(std::int64_t layer, const std::string& name) {
    return text_weight_name(std::format("layers.{}.{}", layer, name));
}

/*!
 * @throws std::invalid_argument When the table is missing, or when its rows on every GPU together do not cover the
 * vocabulary.
 */
at::Tensor vocabulary_table(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& name,
    std::int64_t vocab_size,
    const communicator& comm
) {
    const at::Tensor table = required_weight(weights, model_name, name);
    if (table.dim() != 2 || table.size(0) * static_cast<std::int64_t>(comm.size()) < vocab_size) {
        throw std::invalid_argument(std::format("{}: {} has the sizes {}", model_name, name, c10::str(table.sizes())));
    }
    return table;
}

/*!
 * @return x times scale, with scale rounded to the dtype of x first, as Hugging Face scales the embeddings.
 */
at::Tensor scaled(const at::Tensor& x, double scale) {
    return x * at::scalar_tensor(scale, x.options());
}

}  // namespace

gemma4::gemma4(
    const gemma4_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t max_decode_tokens,
    std::int64_t max_running_requests,
    std::int64_t max_context_window
)
: config(config),
  comm(std::move(comm)),
  sliding_heads(config.n_heads, config.n_kv_heads, this->comm),
  full_heads(config.n_heads, config.global_n_kv_heads, this->comm),
  max_decode_tokens(max_decode_tokens),
  embed_tokens(
      vocabulary_table(weights, text_weight_name("embed_tokens.weight"), config.vocab_size, this->comm),
      this->comm
  ) {
    const auto n_layers = static_cast<std::int64_t>(config.layer_types.size());
    if (config.num_kv_shared_layers < 0 || config.num_kv_shared_layers >= n_layers) {
        throw std::invalid_argument(
            std::format("{}: num_kv_shared_layers must leave a layer that writes layouts", model_name)
        );
    }
    const at::Tensor embedding = weights.at(text_weight_name("embed_tokens.weight"));
    const at::ScalarType dtype = embedding.scalar_type();
    const std::int64_t hidden_dim = embedding.size(1);
    if (hidden_dim != config.hidden_size) {
        throw std::invalid_argument(
            std::format(
                "{}: the embedding has {} columns, not hidden_size {}",
                model_name,
                hidden_dim,
                config.hidden_size
            )
        );
    }
    this->norm = shaped_weight(weights, model_name, text_weight_name("norm.weight"), {hidden_dim});
    const std::int64_t width = config.hidden_size_per_layer_input;
    if (width > 0) {
        this->embed_tokens_per_layer.emplace(
            vocabulary_table(weights, text_weight_name("embed_tokens_per_layer.weight"), config.vocab_size, this->comm),
            this->comm
        );
        this->per_layer_model_projection = shaped_weight(
            weights,
            model_name,
            text_weight_name("per_layer_model_projection.weight"),
            {n_layers * width, hidden_dim}
        );
        this->per_layer_projection_norm = shaped_weight(
            weights,
            model_name,
            text_weight_name("per_layer_projection_norm.weight"),
            {width}
        );
    }
    const auto options = embedding.options();
    this->sliding_ones = at::ones({config.head_dim}, options);
    this->full_ones = at::ones({config.global_head_dim}, options);
    this->hidden_ones = at::ones({hidden_dim}, options);
    const at::Tensor sliding_rope_turns = ops::make_rope_turns(
        config.sliding_rope,
        config.head_dim,
        embedding.device()
    );
    const at::Tensor full_rope_turns = ops::make_rope_turns(
        config.full_rope,
        config.global_head_dim,
        embedding.device()
    );

    const std::int64_t first_shared = n_layers - config.num_kv_shared_layers;
    const auto size = static_cast<std::int64_t>(this->comm.size());
    std::uint32_t layout_id_base = 0;
    for (std::int64_t layer_index = 0; layer_index < n_layers; layer_index++) {
        auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
            return shaped_weight(weights, model_name, layer_weight_name(layer_index, name), sizes);
        };
        auto required = [&](const std::string& name) {
            return required_weight(weights, model_name, layer_weight_name(layer_index, name));
        };
        const bool sliding = config.layer_types[static_cast<std::size_t>(layer_index)] ==
            gemma4_layer_type::sliding_attention;
        const attention_heads& heads = sliding ? this->sliding_heads : this->full_heads;
        const std::int64_t head_dim = sliding ? config.head_dim : config.global_head_dim;
        const std::int64_t query_rows = heads.local_query_heads * head_dim;
        const std::int64_t kv_rows = heads.local_kv_heads * head_dim;
        const bool writes_layouts = layer_index < first_shared;
        const bool values_only = config.attention_k_eq_v && !sliding;

        std::int64_t source = layer_index;
        if (!writes_layouts) {
            source = first_shared - 1;
            while (source >= 0 &&
                   (config.layer_types[static_cast<std::size_t>(source)] == gemma4_layer_type::sliding_attention) !=
                       sliding) {
                source--;
            }
            if (source < 0) {
                throw std::invalid_argument(
                    std::format("{}: KV-shared layer {} has no earlier layer of its kind", model_name, layer_index)
                );
            }
        }

        std::vector<at::Tensor> projections{weight("self_attn.q_proj.weight", {query_rows, hidden_dim})};
        std::optional<at::Tensor> k_norm;
        if (writes_layouts) {
            projections.push_back(weight("self_attn.k_proj.weight", {kv_rows, hidden_dim}));
            k_norm = weight("self_attn.k_norm.weight", {head_dim});
            if (!values_only) {
                projections.push_back(weight("self_attn.v_proj.weight", {kv_rows, hidden_dim}));
            }
        }

        std::size_t layout_index = 0;
        if (!writes_layouts) {
            layout_index = this->layers[static_cast<std::size_t>(source)].layout_index;
        } else if (sliding) {
            layout_index = this->sliding_layouts.size();
            this->sliding_layouts.emplace_back(
                heads,
                head_dim,
                dtype,
                page_size,
                config.sliding_window,
                layout_id_base +
                    static_cast<std::uint32_t>((heads.local_kv_heads - 1) * heads.n_kv_heads + heads.first_kv_head),
                this->descriptors
            );
        } else {
            layout_index = this->full_layouts.size();
            this->full_layouts.push_back(
                values_only
                    ? kv_layout_group::values_only(heads, head_dim, dtype, page_size, layout_id_base, this->descriptors)
                    : kv_layout_group::keys_and_values(
                          heads,
                          head_dim,
                          dtype,
                          page_size,
                          layout_id_base,
                          this->descriptors
                      )
            );
        }
        if (writes_layouts) {
            layout_id_base += static_cast<std::uint32_t>(heads.n_kv_heads * heads.n_kv_heads);
        }

        std::variant<gqa_attention, swa_attention> attention = sliding
            ? std::variant<gqa_attention, swa_attention>(
                  std::in_place_type<swa_attention>,
                  sliding_rope_turns,
                  1.0,
                  max_context_window
              )
            : std::variant<gqa_attention, swa_attention>(
                  std::in_place_type<gqa_attention>,
                  this->full_layouts[layout_index],
                  this->descriptors,
                  full_rope_turns,
                  1.0,
                  values_only
                      ? std::optional<at::Tensor>(
                            required_weight(weights, model_name, layer_weight_name(source, "self_attn.k_norm.weight"))
                                .to(at::kFloat)
                        )
                      : std::nullopt,
                  max_decode_tokens,
                  max_context_window
              );

        const at::Tensor gate_proj = required("mlp.gate_proj.weight");
        const std::int64_t intermediate_rows = gate_proj.dim() == 2 ? gate_proj.size(0) : 0;

        std::optional<moe_block> moe;
        if (config.enable_moe_block) {
            const at::Tensor router_proj = required("router.proj.weight");
            const std::int64_t n_experts = router_proj.dim() == 2 ? router_proj.size(0) : 0;
            const at::Tensor stored_gate_up_proj = required("experts.gate_up_proj");
            const std::int64_t held = stored_gate_up_proj.dim() == 3 ? stored_gate_up_proj.size(0) : 0;
            const std::int64_t expert_rows = stored_gate_up_proj.dim() == 3 ? stored_gate_up_proj.size(1) / 2 : 0;
            const at::Tensor gate_up_proj = weight("experts.gate_up_proj", {held, 2 * expert_rows, hidden_dim});
            const at::Tensor down_proj = weight("experts.down_proj", {held, hidden_dim, expert_rows});
            at::Tensor held_scale = weight("router.per_expert_scale", {n_experts});
            if (held != n_experts && held * size == n_experts) {
                held_scale = held_scale.narrow(0, static_cast<std::int64_t>(this->comm.rank()) * held, held);
            }
            // With another number of held experts, routed_expert_mlp throws.
            const at::Tensor scaled_down_proj = held_scale.size(0) == held ? down_proj * held_scale.view({held, 1, 1})
                                                                           : down_proj;
            moe.emplace(
                moe_block{
                    .router_proj = weight("router.proj.weight", {n_experts, hidden_dim}),
                    .router_scale = weight("router.scale", {hidden_dim}),
                    .pre_feedforward_layernorm_2 = weight("pre_feedforward_layernorm_2.weight", {hidden_dim}),
                    .post_feedforward_layernorm_1 = weight("post_feedforward_layernorm_1.weight", {hidden_dim}),
                    .post_feedforward_layernorm_2 = weight("post_feedforward_layernorm_2.weight", {hidden_dim}),
                    .experts = routed_expert_mlp<ops::activation::gelu_tanh>(
                        gate_up_proj,
                        scaled_down_proj,
                        n_experts,
                        config.top_k_experts,
                        this->comm
                    ),
                }
            );
        }

        std::optional<per_layer_input> per_layer;
        if (width > 0) {
            per_layer.emplace(
                per_layer_input{
                    .gate = weight("per_layer_input_gate.weight", {width, hidden_dim}),
                    .projection = weight("per_layer_projection.weight", {hidden_dim, width}),
                    .norm = weight("post_per_layer_input_norm.weight", {hidden_dim}),
                }
            );
        }

        this->layers.push_back(
            layer{
                .input_layernorm = weight("input_layernorm.weight", {hidden_dim}),
                .post_attention_layernorm = weight("post_attention_layernorm.weight", {hidden_dim}),
                .pre_feedforward_layernorm = weight("pre_feedforward_layernorm.weight", {hidden_dim}),
                .post_feedforward_layernorm = weight("post_feedforward_layernorm.weight", {hidden_dim}),
                .layer_scalar = weight("layer_scalar", {1}),
                .qkv_proj = at::cat(projections),
                .q_norm = weight("self_attn.q_norm.weight", {head_dim}),
                .k_norm = values_only ? std::nullopt : k_norm,
                .layout_index = layout_index,
                .writes_layouts = writes_layouts,
                .attention = std::move(attention),
                .o_proj = row_parallel_linear(
                    linear::dense(weight("self_attn.o_proj.weight", {hidden_dim, query_rows}))
                ),
                .mlp = gated_mlp<ops::activation::gelu_tanh>(
                    linear::dense(
                        at::cat(
                            {weight("mlp.gate_proj.weight", {intermediate_rows, hidden_dim}),
                             weight("mlp.up_proj.weight", {intermediate_rows, hidden_dim})}
                        )
                    ),
                    linear::dense(weight("mlp.down_proj.weight", {hidden_dim, intermediate_rows}))
                ),
                .moe = std::move(moe),
                .per_layer = std::move(per_layer),
            }
        );
    }

    const std::int64_t pages = (max_context_window + page_size - 1) / page_size;
    this->gqa_counters = at::zeros(
        {ops::cuda::attention::gqa_counters(this->full_heads.local_kv_heads * max_running_requests * pages)},
        at::device(embedding.device()).dtype(at::kInt)
    );
    if (config.enable_moe_block) {
        std::int64_t counters = 0;
        for (const layer& layer : this->layers) {
            counters = std::max(counters, layer.moe->experts.counters());
        }
        this->expert_counters = at::zeros({counters}, at::device(embedding.device()).dtype(at::kInt));
    }
}

std::span<const block_descriptor> gemma4::block_descriptors() const {
    return this->descriptors;
}

model_output gemma4::operator()(const batch& b, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const gemma4_config& c = this->config;
    const double eps = c.rms_norm_eps;
    const std::int64_t tokens = b.request_token_ids.size(0);
    const auto n_layers = static_cast<std::int64_t>(this->layers.size());

    std::size_t max_query_heads = 0;
    for (const block_descriptor& descriptor : this->descriptors) {
        if (const auto* kv = std::get_if<kv_block_descriptor>(&descriptor)) {
            max_query_heads = std::max(max_query_heads, kv->query_heads);
        }
    }
    const std::int64_t sequence_blocks = b.sequence_block_ptrs.size(0);
    at::Tensor sequence_mass = at::empty(
        {sequence_blocks * this->max_decode_tokens * static_cast<std::int64_t>(max_query_heads)},
        b.request_mass_weights.options()
    );
    at::Tensor sequence_mass_norm = at::empty(
        {sequence_blocks * this->max_decode_tokens},
        b.request_mass_weights.options()
    );

    at::Tensor x = scaled(
        this->embed_tokens(b.request_token_ids, this->comm),
        std::sqrt(static_cast<double>(c.hidden_size))
    );
    at::Tensor per_layer_inputs;
    if (this->embed_tokens_per_layer) {
        const std::int64_t width = c.hidden_size_per_layer_input;
        const at::Tensor by_token = scaled(
                                        (*this->embed_tokens_per_layer)(b.request_token_ids, this->comm),
                                        std::sqrt(static_cast<double>(width))
        )
                                        .view({tokens, n_layers, width});
        const at::Tensor projected = ops::cuda::rmsnorm(
            (at::linear(x, this->per_layer_model_projection) * std::pow(static_cast<double>(c.hidden_size), -0.5))
                .view({tokens, n_layers, width}),
            this->per_layer_projection_norm,
            eps
        );
        per_layer_inputs = (projected + by_token) * std::pow(2.0, -0.5);
    }

    for (std::int64_t layer_index = 0; layer_index < n_layers; layer_index++) {
        const layer& weights = this->layers[static_cast<std::size_t>(layer_index)];
        const bool sliding = std::holds_alternative<swa_attention>(weights.attention);
        const attention_heads& heads = sliding ? this->sliding_heads : this->full_heads;
        const std::int64_t head_dim = sliding ? c.head_dim : c.global_head_dim;
        const at::Tensor& ones = sliding ? this->sliding_ones : this->full_ones;
        const std::int64_t query_rows = heads.local_query_heads * head_dim;
        const std::int64_t kv_rows = heads.local_kv_heads * head_dim;

        const at::Tensor h = ops::cuda::rmsnorm(x, weights.input_layernorm, eps);
        const at::Tensor qkv = at::linear(h, weights.qkv_proj);
        const at::Tensor q = ops::cuda::rmsnorm(
            qkv.narrow(1, 0, query_rows).view({tokens, heads.local_query_heads, head_dim}),
            weights.q_norm,
            eps
        );
        if (weights.writes_layouts) {
            const at::Tensor raw_k = qkv.narrow(1, query_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim});
            if (!weights.k_norm) {
                this->full_layouts[weights.layout_index].write(ops::cuda::rmsnorm(raw_k, ones, eps), b);
            } else {
                const at::Tensor k = ops::cuda::rmsnorm(raw_k, *weights.k_norm, eps);
                const at::Tensor v = ops::cuda::rmsnorm(
                    qkv.narrow(1, query_rows + kv_rows, kv_rows).view({tokens, heads.local_kv_heads, head_dim}),
                    ones,
                    eps
                );
                if (sliding) {
                    this->sliding_layouts[weights.layout_index].write(k, v, b);
                } else {
                    this->full_layouts[weights.layout_index].write(k, v, b);
                }
            }
        }
        const at::Tensor attention_output = sliding
            ? std::get<swa_attention>(weights.attention)(q, this->sliding_layouts[weights.layout_index], b)
            : std::get<gqa_attention>(weights.attention)(
                  q,
                  this->full_layouts[weights.layout_index],
                  b,
                  this->gqa_counters,
                  sequence_mass,
                  sequence_mass_norm
              );
        const at::Tensor projected = weights.o_proj(attention_output.view({tokens, query_rows}), this->comm);
        x = x + ops::cuda::rmsnorm(projected, weights.post_attention_layernorm, eps);

        at::Tensor mlp = weights.mlp(ops::cuda::rmsnorm(x, weights.pre_feedforward_layernorm, eps), this->comm);
        if (weights.moe) {
            const moe_block& moe = *weights.moe;
            const at::Tensor routed = ops::cuda::rmsnorm(x, this->hidden_ones, eps) * moe.router_scale *
                std::pow(static_cast<double>(c.hidden_size), -0.5);
            const at::Tensor experts = moe.experts(
                ops::cuda::rmsnorm(x, moe.pre_feedforward_layernorm_2, eps),
                at::linear(routed, moe.router_proj),
                this->expert_counters,
                this->comm
            );
            mlp = ops::cuda::rmsnorm(mlp, moe.post_feedforward_layernorm_1, eps) +
                ops::cuda::rmsnorm(experts, moe.post_feedforward_layernorm_2, eps);
        }
        x = x + ops::cuda::rmsnorm(mlp, weights.post_feedforward_layernorm, eps);

        if (weights.per_layer) {
            const per_layer_input& input = *weights.per_layer;
            const at::Tensor gated = at::gelu(at::linear(x, input.gate), "tanh") *
                per_layer_inputs.select(1, layer_index);
            x = x + ops::cuda::rmsnorm(at::linear(gated, input.projection), input.norm, eps);
        }
        x = x * weights.layer_scalar;
    }
    const at::Tensor hidden = ops::cuda::rmsnorm(x, this->norm, eps);
    return model_output{
        .hidden = hidden,
        .draft_hidden = hidden,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
}

}  // namespace pulsarlm::models
