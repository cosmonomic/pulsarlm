#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/gated_delta_net.hpp"
#include "pulsarlm/models/hyper_connection.hpp"
#include "pulsarlm/models/hyper_connection_mixer.hpp"
#include "pulsarlm/models/index_key_layout.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/per_layer_embedding.hpp"
#include "pulsarlm/models/qsa_attention.hpp"
#include "pulsarlm/models/qwen3_5_moe_mlp.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"
#include "pulsarlm/ops/activation.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief Qwen4-Exp: hyper-connections over hc_count streams, Gated DeltaNet layers with a silu or sigmoid output gate
 * and with a per-layer embedding in the layers of ple_layers, indexed attention layers with a gated query, and a
 * qwen3_5_moe_mlp in every layer.
 *
 * With more than one GPU, each GPU holds the query heads, the KV heads, the key heads and value heads of the Gated
 * DeltaNet layers, the vocabulary rows and the n-gram table rows of its rank, and either the intermediate rows of every
 * expert or the experts of its rank. Every GPU holds the index projections, the hyper-connections and the other
 * weights of the per-layer embeddings whole.
 */
class qwen4_exp final : public model {
  public:
    /*!
     * @param weights The weights with the names of Hugging Face under model.language_model, sliced for the rank of
     * comm.
     * @param writes_hidden_states Whether the model reports a hidden_state_block_descriptor and writes the draft hidden
     * state at each page end into it, which make_model sets when it builds a draft model and max_decode_tokens is above
     * 1.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give, when the value heads are not a multiple of the key heads, or when linear_conv_kernel - 1 or the
     * convolution window of a per-layer embedding exceeds ops::cuda::max_causal_conv_window.
     */
    qwen4_exp(
        const qwen4_exp_config& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_decode_tokens,
        std::int64_t max_running_requests,
        std::int64_t max_context_window,
        bool writes_hidden_states
    );

    /*!
     * @return Per layer, in layer order: for an indexed attention layer, one kv layout per local KV head and then its
     * index key layout; for a Gated DeltaNet layer, its recurrent state layout and then, in a layer of ple_layers, the
     * layout of its per-layer embedding. The layout over the heads [first, first + count) of layer l has the layout id
     * base(l) + (count - 1) × n(l) + first, and the index key layout or the per-layer embedding layout of layer l has
     * the id base(l) + n(l)², where n(l) is the number of KV heads of an indexed attention layer or of value heads of a
     * Gated DeltaNet layer. base(l) is the sum over the earlier layers l' of n(l')², plus 1 for each earlier layer with
     * an index key layout or a per-layer embedding layout. With writes_hidden_states, then one hidden state layout with
     * the id after those of the layers.
     */
    std::span<const block_descriptor> block_descriptors() const override;
    /*!
     * @return The output of the final mixer as hidden, and the streams before the final mixer as draft_hidden.
     */
    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override;

  private:
    struct indexed_attention {
        // [local query heads × 2 × head_dim + 2 × local KV heads × head_dim + (index heads + 1) × index_head_dim,
        // hidden dim]: for each query head its query rows, with the rotated dims permuted, then its gate rows; then the
        // key rows, permuted; then the value rows; then the index query rows and the index key rows, each head with
        // its rotated dims permuted.
        linear qkv_proj;
        at::Tensor q_norm;  // fp32 [head_dim], 1 + weight, permuted
        at::Tensor k_norm;  // fp32 [head_dim], 1 + weight, permuted
        at::Tensor index_q_norm;  // fp32 [index_head_dim], 1 + weight, permuted
        kv_layout_group layouts;
        index_key_layout index_layout;
        qsa_attention attention;
        row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
    };

    struct linear_attention {
        std::variant<gated_delta_net<ops::activation::silu>, gated_delta_net<ops::activation::sigmoid>> delta_net;
        row_parallel_linear out_proj;  // [hidden dim, local value heads × value head dim]
        std::optional<per_layer_embedding> embedding;
    };

    struct layer {
        hyper_connection attention_connection;
        std::variant<indexed_attention, linear_attention> mixer;
        hyper_connection mlp_connection;
        qwen3_5_moe_mlp mlp;
    };

    qwen4_exp_config config;
    communicator comm;
    attention_heads heads;
    ops::rope_parameters rope;
    ops::rope_parameters index_rope;
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
    std::vector<block_descriptor> descriptors;
    std::optional<std::int64_t> hidden_state_row;  // the position of the hidden state layout in descriptors
    vocab_parallel_embedding embed_tokens;
    std::vector<layer> layers;
    hyper_connection_mixer final_mixer;
    at::Tensor qsa_counters;  // int32, zero between the calls of qsa_attention
    at::Tensor delta_rule_counters;  // int32, zero between the calls of gated_delta_net
};

}  // namespace pulsarlm::models
