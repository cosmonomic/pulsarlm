#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/draft_gqa_attention.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/qwen3_5.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_config.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The multi-token prediction layer of Qwen3.5 and Qwen3.5-MoE: the normed embedding of the input token and the
 * normed hidden state before it through fc, one gated full attention layer over draft kv layouts, the MLP of the model
 * and a final norm.
 */
template <typename config_type> class qwen3_5_mtp_model final : public draft_model {
  public:
    using mlp_type = typename qwen3_5_model<config_type>::mlp_type;

    /*!
     * @param weights The weights named mtp.*, and model.language_model.embed_tokens.weight, which the draft model
     * shares with the model, sliced for the rank of comm.
     * @param model_descriptors The block descriptors of the model. The draft layouts follow every kv layout among them,
     * and their layout ids start after the largest id among them.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give.
     */
    qwen3_5_mtp_model(
        const config_type& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        std::span<const block_descriptor> model_descriptors,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_context_window
    );

    std::span<const block_descriptor> block_descriptors() const override;
    std::size_t draft_hidden_dim() const override;
    at::ScalarType draft_hidden_dtype() const override;
    model_output operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) override;

  private:
    qwen3_5_config config;
    communicator comm;
    attention_heads heads;
    // The descriptors of the model, then those of the draft model, so that a position in this vector is the row of a
    // draft layout in the batch.
    std::vector<block_descriptor> descriptors;
    std::size_t model_layouts;
    vocab_parallel_embedding embed_tokens;
    at::Tensor pre_fc_norm_embedding;  // fp32 [hidden dim], 1 + weight
    at::Tensor pre_fc_norm_hidden;  // fp32 [hidden dim], 1 + weight
    at::Tensor fc;  // [hidden dim, 2 × hidden dim], the columns of the embedding, then those of the hidden state
    at::Tensor input_layernorm;  // fp32 [hidden dim], 1 + weight
    at::Tensor post_attention_layernorm;  // fp32 [hidden dim], 1 + weight
    linear qkv_proj;  // as qwen3_5's full attention layers
    at::Tensor q_norm;  // fp32 [head_dim], 1 + weight, permuted
    at::Tensor k_norm;  // fp32 [head_dim], 1 + weight, permuted
    kv_layout_group layouts;
    draft_gqa_attention attention;
    row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
    mlp_type mlp;
    at::Tensor norm;  // fp32 [hidden dim], 1 + weight
};

extern template class qwen3_5_mtp_model<qwen3_5_config>;
extern template class qwen3_5_mtp_model<qwen3_5_moe_config>;

using qwen3_5_mtp = qwen3_5_mtp_model<qwen3_5_config>;
using qwen3_5_moe_mtp = qwen3_5_mtp_model<qwen3_5_moe_config>;

}  // namespace pulsarlm::models
