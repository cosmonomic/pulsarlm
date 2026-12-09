#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/fp8_block.hpp"
#include "pulsarlm/models/gated_mlp.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_mlp.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace pulsarlm::models {

/*!
 * @return The fields of config that Qwen3.5 and Qwen3.5-MoE share, as a qwen3_5_config without fp8 linears.
 */
qwen3_5_config qwen3_5_base_config(const qwen3_5_moe_config& config);

/*!
 * @return fp32 1 + weight, the scale of a zero-centered RMSNorm.
 */
at::Tensor zero_centered(const at::Tensor& weight);

/*!
 * @return The RoPE of config in the convention of ops::rope_parameters, for the head dims in the order of
 * qwen3_5_rope_permutation.
 */
ops::rope_parameters qwen3_5_rope(const qwen3_5_config& config);

/*!
 * @return int64 [head_dim], the Hugging Face head dim that each head dim of the attention ops holds.
 * @throws std::invalid_argument When the rotated dims are not an even part of an even head dim.
 */
at::Tensor qwen3_5_rope_permutation(const qwen3_5_config& config, at::Device device);

/*!
 * @brief The linear of a weight and its optional fp8 scales, moved to device.
 */
linear device_linear(
    std::pair<at::Tensor, std::optional<at::Tensor>>&& weight,
    const std::optional<fp8_block>& block,
    at::Device device
);

/*!
 * @brief The query, gate, key and value projections of a gated-query attention layer named with prefix, stacked into
 * one linear. The query and key rows are permuted by permutation, and fp8 scales are expanded to one per row.
 */
linear gated_query_qkv_proj(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen3_5_config& config,
    const attention_heads& heads,
    std::int64_t hidden_dim,
    const at::Tensor& permutation
);

/*!
 * @brief The query and the gate [input tokens, local query heads, head_dim], the key and the value [input tokens,
 * local KV heads, head_dim], as views of the output of gated_query_qkv_proj.
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
gated_query_projections(const at::Tensor& qkv, const qwen3_5_config& config, const attention_heads& heads);

/*!
 * @brief The SwiGLU MLP named with prefix: gate_proj and up_proj stacked, then down_proj, dense or fp8.
 */
gated_mlp<ops::activation::silu> swiglu_mlp(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const std::optional<fp8_block>& block,
    std::int64_t hidden_dim,
    at::Device device
);

/*!
 * @brief The MoE MLP named with prefix: the router gate, the routed experts experts.gate_up_proj and experts.down_proj,
 * the shared expert shared_expert.* and its gate shared_expert_gate, with dense weights.
 *
 * @param model_name The name of the model in the messages of the exceptions.
 * @throws std::invalid_argument When a weight is missing or has other sizes than hidden_dim and the router give, or when
 * the held experts are neither all experts nor their share over the GPUs of comm.
 */
qwen3_5_moe_mlp moe_mlp(
    std::string_view model_name,
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    std::int64_t top_k,
    std::int64_t hidden_dim,
    const communicator& comm
);

}  // namespace pulsarlm::models
