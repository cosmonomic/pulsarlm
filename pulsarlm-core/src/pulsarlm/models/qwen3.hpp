#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/dense_config.hpp"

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
        std::int64_t draft_slots,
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
        at::Tensor q_proj;  // [local query heads × head_dim, hidden dim]
        at::Tensor k_proj;  // [local KV heads × head_dim, hidden dim]
        at::Tensor v_proj;  // [local KV heads × head_dim, hidden dim]
        at::Tensor o_proj;  // [hidden dim, local query heads × head_dim]
        at::Tensor q_norm;  // [head_dim]
        at::Tensor k_norm;  // [head_dim]
        at::Tensor gate_up_proj;  // [2 × local intermediate rows, hidden dim], the gate rows, then the up rows
        at::Tensor down_proj;  // [hidden dim, local intermediate rows]
    };

    dense_config config;
    communicator comm;
    std::int64_t page_size;
    std::int64_t draft_slots;
    std::int64_t max_context_window;
    std::int64_t local_query_heads;
    std::int64_t local_kv_heads;
    std::int64_t first_kv_head;
    std::int64_t first_vocab_row;
    std::vector<block_descriptor> descriptors;
    at::Tensor embed_tokens;  // [local vocabulary rows, hidden dim]
    std::vector<layer> layers;
    at::Tensor counters;  // int32 [gqa_counters], zero between the calls of gqa
};

}  // namespace pulsarlm::models
