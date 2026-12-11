#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/draft_qsa_attention.hpp"
#include "pulsarlm/models/hyper_connection.hpp"
#include "pulsarlm/models/hyper_connection_mixer.hpp"
#include "pulsarlm/models/index_key_layout.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/qwen3_5_moe_mlp.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The multi-token prediction layer of Qwen4-Exp: the normed embedding of the input token through fc_embedding,
 * added to every stream of the normed streams before it through fc_hidden, then one indexed attention layer over draft
 * layouts and the MoE MLP, each behind a hyper-connection, and its own final mixer.
 */
class qwen4_exp_mtp final : public draft_model {
  public:
    /*!
     * @param weights The weights named mtp.*, and model.language_model.embed_tokens.weight, which the draft model
     * shares with the model, sliced for the rank of comm.
     * @param model_descriptors The block descriptors of the model. The draft kv layouts follow every kv layout among
     * them, the draft index key layout follows the draft kv layouts, and their layout ids start after the largest id
     * among them.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give.
     */
    qwen4_exp_mtp(
        const qwen4_exp_config& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        std::span<const block_descriptor> model_descriptors,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_context_window
    );

    std::span<const block_descriptor> block_descriptors() const override;
    std::size_t draft_hidden_dim() const override;
    at::ScalarType draft_hidden_dtype() const override;
    /*!
     * @return The output of the mixer of the layer as hidden, and the streams before that mixer as draft_hidden.
     */
    model_output operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) override;

  private:
    qwen4_exp_config config;
    communicator comm;
    attention_heads heads;
    // The descriptors of the model, then those of the draft model, so that a position in this vector is the row of a
    // draft layout in the batch.
    std::vector<block_descriptor> descriptors;
    std::size_t model_layouts;
    vocab_parallel_embedding embed_tokens;
    at::Tensor pre_fc_norm_embedding;  // fp32 [hidden dim], 1 + weight
    at::Tensor pre_fc_norm_hidden;  // fp32 [hc_count × hidden dim], 1 + weight, one RMSNorm over every stream
    at::Tensor fc_embedding;  // [hidden dim, hidden dim]
    at::Tensor fc_hidden;  // [hidden dim, hidden dim], applied to each stream
    hyper_connection attention_connection;
    linear qkv_proj;  // as qwen4_exp's indexed attention layers
    at::Tensor q_norm;  // fp32 [head_dim], 1 + weight, permuted
    at::Tensor k_norm;  // fp32 [head_dim], 1 + weight, permuted
    at::Tensor index_q_norm;  // fp32 [index_head_dim], 1 + weight, permuted
    kv_layout_group layouts;
    index_key_layout index_layout;
    draft_qsa_attention attention;
    row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
    hyper_connection mlp_connection;
    qwen3_5_moe_mlp mlp;
    hyper_connection_mixer mixer;
};

}  // namespace pulsarlm::models
