#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/dense_config.hpp"
#include "pulsarlm/models/gqa_attention.hpp"
#include "pulsarlm/models/kv_layout_group.hpp"
#include "pulsarlm/models/row_parallel_linear.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/vocab_parallel_embedding.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief Qwen3: pre-norm RMSNorm, bias-free attention projections, an RMSNorm over each query head and each key head
 * before RoPE, and a SwiGLU MLP.
 *
 * With more than one GPU, each GPU holds the query heads, the KV heads, the intermediate rows and the vocabulary rows
 * of its rank, and the GPUs sum the embedding, the attention output and the MLP output with an all-reduce.
 */
class qwen3 final : public model {
  public:
    /*!
     * @param weights The weights with the names of Hugging Face, sliced for the rank of comm.
     * @throws std::invalid_argument When a weight is missing or has another shape than config and the size of comm
     * give.
     */
    qwen3(
        const dense_config& config,
        const std::unordered_map<std::string, at::Tensor>& weights,
        communicator&& comm,
        std::int64_t page_size,
        std::int64_t max_decode_tokens,
        std::int64_t max_running_requests,
        std::int64_t max_context_window
    );

    /*!
     * @return One kv layout per layer and local KV head, whose layout id is the layer × n_kv_heads plus the index of
     * the KV head among all KV heads.
     */
    std::span<const block_descriptor> block_descriptors() const override;
    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override;

  private:
    struct layer {
        at::Tensor input_layernorm;  // [hidden dim]
        at::Tensor post_attention_layernorm;  // [hidden dim]
        at::Tensor qkv_proj;  // [(local query heads + 2 × local KV heads) × head_dim, hidden dim], q, then k, then v
        at::Tensor q_norm;  // [head_dim]
        at::Tensor k_norm;  // [head_dim]
        kv_layout_group layouts;
        gqa_attention attention;
        row_parallel_linear o_proj;  // [hidden dim, local query heads × head_dim]
        gated_mlp<ops::activation::silu> mlp;
    };

    dense_config config;
    communicator comm;
    attention_heads heads;
    std::int64_t max_decode_tokens;
    std::vector<block_descriptor> descriptors;
    vocab_parallel_embedding embed_tokens;
    at::Tensor norm;  // [hidden dim], the weight of the final RMSNorm
    std::vector<layer> layers;
    at::Tensor counters;  // int32 [gqa_counters], zero between the calls of gqa_attention
};

}  // namespace pulsarlm::models
