#include "pulsarlm/models/qwen3.hpp"

#include "pulsarlm/models/weights.hpp"
#include "pulsarlm/ops/cuda/attention/gqa.hpp"
#include "pulsarlm/ops/cuda/block_writes.hpp"
#include "pulsarlm/ops/cuda/gating.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/StringUtil.h>

#include <array>
#include <cmath>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>

namespace pulsarlm::models {

namespace {

constexpr std::string_view model_name = "qwen3";

std::string layer_weight_name(std::int64_t layer, const std::string& name) {
    return std::format("model.layers.{}.{}", layer, name);
}

/*!
 * @brief The weight named name.
 *
 * @throws std::invalid_argument When the weight is missing or has other sizes than sizes.
 */
at::Tensor shaped_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& name,
    at::IntArrayRef sizes
) {
    at::Tensor weight = required_weight(weights, model_name, name);
    if (weight.sizes() != sizes) {
        throw std::invalid_argument(
            std::format(
                "{}: weight {:?} has the sizes {}, not {}",
                model_name,
                name,
                c10::str(weight.sizes()),
                c10::str(sizes)
            )
        );
    }
    return weight;
}

/*!
 * @brief The byte offsets of the keys and of the values in a block, followed by the bytes of a block.
 */
std::array<std::size_t, 3> kv_block_offsets(std::int64_t page_size, std::int64_t head_dim, at::ScalarType dtype) {
    const std::size_t tensor_bytes = static_cast<std::size_t>(page_size * head_dim) * c10::elementSize(dtype);
    return block_offsets({tensor_bytes, tensor_bytes});
}

}  // namespace

qwen3::qwen3(
    const dense_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t max_running_requests,
    std::int64_t max_context_window
)
: config(config),
  comm(std::move(comm)),
  page_size(page_size),
  draft_slots(draft_slots),
  max_context_window(max_context_window) {
    const auto size = static_cast<std::int64_t>(this->comm.size());
    const auto rank = static_cast<std::int64_t>(this->comm.rank());
    if (config.n_heads % size != 0) {
        throw std::invalid_argument(
            std::format("{}: {} query heads do not split across {} GPUs", model_name, config.n_heads, size)
        );
    }
    this->local_query_heads = config.n_heads / size;
    if (size <= config.n_kv_heads) {
        if (config.n_kv_heads % size != 0) {
            throw std::invalid_argument(
                std::format("{}: {} KV heads do not split across {} GPUs", model_name, config.n_kv_heads, size)
            );
        }
        this->local_kv_heads = config.n_kv_heads / size;
        this->first_kv_head = rank * this->local_kv_heads;
    } else {
        if (size % config.n_kv_heads != 0) {
            throw std::invalid_argument(
                std::format("{}: {} KV heads do not repeat over {} GPUs", model_name, config.n_kv_heads, size)
            );
        }
        this->local_kv_heads = 1;
        this->first_kv_head = rank / (size / config.n_kv_heads);
    }

    this->embed_tokens = required_weight(weights, model_name, "model.embed_tokens.weight");
    if (this->embed_tokens.dim() != 2 || this->embed_tokens.size(0) * size < config.vocab_size) {
        throw std::invalid_argument(
            std::format(
                "{}: model.embed_tokens.weight has the sizes {}",
                model_name,
                c10::str(this->embed_tokens.sizes())
            )
        );
    }
    this->first_vocab_row = rank * this->embed_tokens.size(0);
    const std::int64_t hidden_dim = this->embed_tokens.size(1);
    const std::int64_t query_rows = this->local_query_heads * config.head_dim;
    const std::int64_t kv_rows = this->local_kv_heads * config.head_dim;

    for (std::int64_t layer_index = 0; layer_index < config.n_layers; layer_index++) {
        auto weight = [&](const std::string& name, at::IntArrayRef sizes) {
            return shaped_weight(weights, layer_weight_name(layer_index, name), sizes);
        };
        const at::Tensor gate_proj = required_weight(
            weights,
            model_name,
            layer_weight_name(layer_index, "mlp.gate_proj.weight")
        );
        const std::int64_t intermediate_rows = gate_proj.dim() == 2 ? gate_proj.size(0) : 0;
        this->layers.push_back(
            layer{
                .input_layernorm = weight("input_layernorm.weight", {hidden_dim}),
                .post_attention_layernorm = weight("post_attention_layernorm.weight", {hidden_dim}),
                .q_proj = weight("self_attn.q_proj.weight", {query_rows, hidden_dim}),
                .k_proj = weight("self_attn.k_proj.weight", {kv_rows, hidden_dim}),
                .v_proj = weight("self_attn.v_proj.weight", {kv_rows, hidden_dim}),
                .o_proj = weight("self_attn.o_proj.weight", {hidden_dim, query_rows}),
                .q_norm = weight("self_attn.q_norm.weight", {config.head_dim}),
                .k_norm = weight("self_attn.k_norm.weight", {config.head_dim}),
                .gate_up_proj = at::cat(
                    {weight("mlp.gate_proj.weight", {intermediate_rows, hidden_dim}),
                     weight("mlp.up_proj.weight", {intermediate_rows, hidden_dim})}
                ),
                .down_proj = weight("mlp.down_proj.weight", {hidden_dim, intermediate_rows}),
            }
        );
    }

    const std::size_t block_bytes = kv_block_offsets(page_size, config.head_dim, this->embed_tokens.scalar_type())[2];
    for (std::int64_t layer_index = 0; layer_index < config.n_layers; layer_index++) {
        for (std::int64_t head = this->first_kv_head; head < this->first_kv_head + this->local_kv_heads; head++) {
            this->descriptors.emplace_back(
                kv_block_descriptor{
                    .bytes = block_bytes,
                    .layout_id = static_cast<std::uint32_t>(layer_index * config.n_kv_heads + head),
                    .query_heads = static_cast<std::size_t>(config.n_heads / config.n_kv_heads),
                }
            );
        }
    }

    const std::int64_t pages = (max_context_window + page_size - 1) / page_size;
    this->counters = at::zeros(
        {ops::cuda::attention::gqa_counters(this->local_kv_heads * max_running_requests * pages)},
        at::device(this->embed_tokens.device()).dtype(at::kInt)
    );
}

std::span<const block_descriptor> qwen3::block_descriptors() const {
    return this->descriptors;
}

model_output qwen3::operator()(const batch& b, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const dense_config& c = this->config;
    const std::int64_t tokens = b.request_token_ids.size(0);
    const std::int64_t group = c.n_heads / c.n_kv_heads;
    const std::int64_t mass_head_offset = static_cast<std::int64_t>(this->comm.rank()) * this->local_query_heads -
        this->first_kv_head * group;
    const std::array<std::size_t, 3> offsets = kv_block_offsets(
        this->page_size,
        c.head_dim,
        this->embed_tokens.scalar_type()
    );
    const auto key_offset = static_cast<std::int64_t>(offsets[0]);
    const auto value_offset = static_cast<std::int64_t>(offsets[1]);
    const double scale = 1.0 / std::sqrt(static_cast<double>(c.head_dim));
    const std::int64_t sequence_blocks = b.sequence_block_ptrs.size(0);
    at::Tensor sequence_mass = at::empty(
        {sequence_blocks * this->draft_slots * group},
        b.request_mass_weights.options()
    );
    at::Tensor sequence_mass_norm = at::empty({sequence_blocks * this->draft_slots}, b.request_mass_weights.options());

    const std::int64_t vocab_rows = this->embed_tokens.size(0);
    const at::Tensor local_token_ids = b.request_token_ids - this->first_vocab_row;
    const at::Tensor local_tokens = (local_token_ids >= 0) & (local_token_ids < vocab_rows);
    at::Tensor x = at::where(
        local_tokens.unsqueeze(1),
        this->embed_tokens.index_select(0, local_token_ids.clamp(0, vocab_rows - 1)),
        0
    );
    this->comm.all_reduce(x);

    for (std::size_t layer_index = 0; layer_index < this->layers.size(); layer_index++) {
        const layer& weights = this->layers[layer_index];
        const std::int64_t first_row = static_cast<std::int64_t>(layer_index) * this->local_kv_heads;
        const at::Tensor h = ops::cuda::rmsnorm(x, weights.input_layernorm, c.rms_norm_eps);
        const at::Tensor q = ops::cuda::rmsnorm(
            at::linear(h, weights.q_proj).view({tokens, this->local_query_heads, c.head_dim}),
            weights.q_norm,
            c.rms_norm_eps
        );
        const at::Tensor k = ops::cuda::rmsnorm(
            at::linear(h, weights.k_proj).view({tokens, this->local_kv_heads, c.head_dim}),
            weights.k_norm,
            c.rms_norm_eps
        );
        const at::Tensor v = at::linear(h, weights.v_proj).view({tokens, this->local_kv_heads, c.head_dim});
        ops::cuda::write_kvs(
            k,
            v,
            b.request_offsets,
            b.request_rope_positions,
            b.request_block_offsets.narrow(0, first_row, this->local_kv_heads),
            b.sequence_block_ptrs,
            this->page_size,
            key_offset,
            value_offset
        );
        const at::Tensor o = ops::cuda::attention::gqa(
            q,
            b.request_offsets,
            b.request_rope_positions,
            b.request_mass_weights,
            b.sequence_block_ptrs,
            b.sequence_rope_positions,
            b.sequence_offsets.narrow(0, first_row, this->local_kv_heads),
            b.sequence_mass_offsets.narrow(0, first_row, this->local_kv_heads),
            this->page_size,
            key_offset,
            value_offset,
            this->max_context_window,
            c.rope.theta,
            c.rope.partial_rotary_factor,
            c.rope.llama3_scaling,
            scale,
            std::nullopt,
            this->draft_slots,
            mass_head_offset,
            group,
            this->counters,
            sequence_mass,
            sequence_mass_norm
        );
        at::Tensor attention_output = at::linear(
            o.view({tokens, this->local_query_heads * c.head_dim}),
            weights.o_proj
        );
        this->comm.all_reduce(attention_output);
        x = x + attention_output;
        const at::Tensor mlp_input = ops::cuda::rmsnorm(x, weights.post_attention_layernorm, c.rms_norm_eps);
        at::Tensor mlp_output = at::linear(
            ops::cuda::silu_mul(at::linear(mlp_input, weights.gate_up_proj)),
            weights.down_proj
        );
        this->comm.all_reduce(mlp_output);
        x = x + mlp_output;
    }
    return model_output{
        .hidden = x,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
}

}  // namespace pulsarlm::models
