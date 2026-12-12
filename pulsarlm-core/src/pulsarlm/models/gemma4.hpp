#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/gemma4_config.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/gqa_attention.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/routed_expert_mlp.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/sliding_window_layout.hpp"
#include "pulsarlm/models/swa_attention.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief Gemma 4: an embedding scaled by the square root of the hidden size, sliding window layers and full attention
 * layers with an RMSNorm over each query head, key head and value head, norms before and after the attention and the
 * GeGLU MLP, and a scalar per layer.
 *
 * Full attention layers can store only the values, which are also the keys. The last num_kv_shared_layers layers read
 * the layouts of the last earlier layer of their kind. With hidden_size_per_layer_input above 0, each layer adds a
 * gated input per token and layer. With enable_moe_block, each layer adds the output of routed experts to its MLP.
 *
 * With more than one GPU, each GPU holds the query heads, the KV heads, the intermediate rows and the vocabulary rows
 * of its rank, and either the intermediate rows of every expert or the experts of its rank. The GPUs sum the
 * embeddings, the attention outputs, the MLP outputs and the expert outputs with an all-reduce.
 */
class gemma4 final : public model {
  public:
    /*!
     * @param weights The weights with the names of Hugging Face under model.language_model, sliced for the rank of
     * comm.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give, or when a KV-shared layer has no earlier layer of its kind.
     */
    gemma4(
        const gemma4_config& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_decode_tokens,
        std::int64_t max_running_requests,
        std::int64_t max_context_window
    );

    /*!
     * @return For each layer that is not KV-shared, in layer order, one kv layout per local KV head of a full attention
     * layer, or one sliding window layout of a sliding window layer. The layout over the KV heads [first, first +
     * count) of the l-th such layer has the layout id base(l) + (count - 1) × n(l) + first, where n(l) is the number
     * of KV heads of the layer and base(l) is the sum of n(l')² over the earlier such layers l'.
     */
    std::span<const block_descriptor> block_descriptors() const override;
    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override;

  private:
    struct moe_block {
        at::Tensor router_proj;  // [experts, hidden dim]
        at::Tensor router_scale;  // [hidden dim]
        at::Tensor pre_feedforward_layernorm_2;  // [hidden dim]
        at::Tensor post_feedforward_layernorm_1;  // [hidden dim]
        at::Tensor post_feedforward_layernorm_2;  // [hidden dim]
        routed_expert_mlp<ops::activation::gelu_tanh> experts;
    };

    struct per_layer_input {
        at::Tensor gate;  // [per-layer input size, hidden dim]
        at::Tensor projection;  // [hidden dim, per-layer input size]
        at::Tensor norm;  // [hidden dim]
    };

    struct layer {
        at::Tensor input_layernorm;  // [hidden dim]
        at::Tensor post_attention_layernorm;  // [hidden dim]
        at::Tensor pre_feedforward_layernorm;  // [hidden dim]
        at::Tensor post_feedforward_layernorm;  // [hidden dim]
        at::Tensor layer_scalar;  // [1]
        // [(local query heads + 2 × local KV heads) × head_dim, hidden dim], q, then k, then v. A KV-shared layer has
        // only the q rows, and a values-only layer has no v rows.
        at::Tensor qkv_proj;
        at::Tensor q_norm;  // [head_dim]
        std::optional<at::Tensor> k_norm;  // [head_dim], for a layer that writes keys and values
        std::size_t layout_index;  // into full_layouts or sliding_layouts
        bool writes_layouts;
        std::variant<gqa_attention, swa_attention> attention;
        row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
        gated_mlp<ops::activation::gelu_tanh> mlp;
        std::optional<moe_block> moe;
        std::optional<per_layer_input> per_layer;
    };

    gemma4_config config;
    communicator comm;
    attention_heads sliding_heads;
    attention_heads full_heads;
    std::int64_t max_decode_tokens;
    std::vector<block_descriptor> descriptors;
    std::vector<kv_layout_group> full_layouts;
    std::vector<sliding_window_layout> sliding_layouts;
    vocab_parallel_embedding embed_tokens;
    at::Tensor norm;  // [hidden dim], the weight of the final RMSNorm
    std::optional<vocab_parallel_embedding> embed_tokens_per_layer;
    at::Tensor per_layer_model_projection;  // [layers × per-layer input size, hidden dim], undefined without them
    at::Tensor per_layer_projection_norm;  // [per-layer input size], undefined without per-layer inputs
    at::Tensor sliding_ones;  // [head_dim], the weight of the RMSNorm of the values of a sliding window layer
    at::Tensor full_ones;  // [global_head_dim], the weight of the RMSNorm of the values of a full attention layer
    at::Tensor hidden_ones;  // [hidden dim], the weight of the RMSNorm of the router input
    std::vector<layer> layers;
    at::Tensor gqa_counters;  // int32, zero between the calls of gqa_attention
    at::Tensor expert_counters;  // int32, zero between the calls of routed_expert_mlp, undefined without experts
};

}  // namespace pulsarlm::models
