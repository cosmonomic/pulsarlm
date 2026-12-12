#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/gated_delta_net.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/gqa_attention.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_mlp.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief Qwen3.5 and Qwen3.5-MoE: Gated DeltaNet layers and full attention layers with a gated query, zero-centered
 * RMSNorms, and a SwiGLU MLP with dense or fp8 linears for qwen3_5_config or a qwen3_5_moe_mlp for qwen3_5_moe_config.
 *
 * With more than one GPU, each GPU holds the query heads, the KV heads, the key heads and value heads of the Gated
 * DeltaNet layers, the intermediate rows and the vocabulary rows of its rank, and either the intermediate rows of every
 * expert or the experts of its rank.
 */
template <typename config_type> class qwen3_5_model final : public model {
  public:
    using mlp_type = std::conditional_t<
        std::is_same_v<config_type, qwen3_5_moe_config>,
        qwen3_5_moe_mlp,
        gated_mlp<ops::activation::silu>>;

    /*!
     * @param weights The weights with the names of Hugging Face under model.language_model, sliced for the rank of
     * comm. An fp8 linear has its scales beside it, named with the suffix _scale_inv.
     * @param writes_hidden_states Whether the model reports a hidden_state_block_descriptor and writes the hidden state
     * at each page end into it, which make_model sets when it builds a draft model and max_decode_tokens is above 1.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give, when an fp8 weight has no fp8_weight_block in config, or when linear_conv_kernel - 1 exceeds
     * ops::cuda::max_causal_conv_window.
     */
    qwen3_5_model(
        const config_type& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_decode_tokens,
        std::int64_t max_running_requests,
        std::int64_t max_context_window,
        bool writes_hidden_states
    );

    /*!
     * @return Per layer, in layer order, one kv layout per local KV head of a full attention layer, or one recurrent
     * state layout of a Gated DeltaNet layer. The layout over the heads [first, first + count) of layer l has the
     * layout id base(l) + (count - 1) × n(l) + first, where n(l) is the number of KV heads of a full attention layer
     * or of value heads of a Gated DeltaNet layer, and base(l) is the sum of n(l')² over the earlier layers l'. With
     * writes_hidden_states, then one hidden state layout with the id after those of the layers.
     */
    std::span<const block_descriptor> block_descriptors() const override;
    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override;

  private:
    struct full_attention {
        // [local query heads × 2 × head_dim + 2 × local KV heads × head_dim, hidden dim]: for each query head its
        // query rows, with the rotated dims permuted, then its gate rows; then the key rows, permuted; then the value
        // rows.
        linear qkv_proj;
        at::Tensor q_norm;  // fp32 [head_dim], 1 + weight, permuted
        at::Tensor k_norm;  // fp32 [head_dim], 1 + weight, permuted
        kv_layout_group layouts;
        gqa_attention attention;
        row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
    };

    struct linear_attention {
        gated_delta_net<ops::activation::silu> delta_net;
        row_parallel_linear out_proj;  // [hidden dim, local value heads × value head dim]
    };

    struct layer {
        at::Tensor input_layernorm;  // fp32 [hidden dim], 1 + weight
        at::Tensor post_attention_layernorm;  // fp32 [hidden dim], 1 + weight
        std::variant<full_attention, linear_attention> mixer;
        mlp_type mlp;
    };

    qwen3_5_config config;
    communicator comm;
    attention_heads heads;
    ops::rope_parameters rope;
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
    std::vector<block_descriptor> descriptors;
    std::optional<std::int64_t> hidden_state_row;  // the position of the hidden state layout in descriptors
    vocab_parallel_embedding embed_tokens;
    at::Tensor norm;  // fp32 [hidden dim], 1 + weight
    std::vector<layer> layers;
    at::Tensor gqa_counters;  // int32, zero between the calls of gqa_attention
    at::Tensor delta_rule_counters;  // int32, zero between the calls of gated_delta_net
};

extern template class qwen3_5_model<qwen3_5_config>;
extern template class qwen3_5_model<qwen3_5_moe_config>;

using qwen3_5 = qwen3_5_model<qwen3_5_config>;
using qwen3_5_moe = qwen3_5_model<qwen3_5_moe_config>;

}  // namespace pulsarlm::models
