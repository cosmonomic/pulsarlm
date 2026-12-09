#pragma once

#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/models/hyper_connection.hpp"
#include "pulsarlm/models/hyper_connection_mixer.hpp"
#include "pulsarlm/models/linear.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>

#include <string>
#include <tuple>
#include <unordered_map>

namespace pulsarlm::models {

/*!
 * @return The RoPE of the attention heads of config in the convention of ops::rope_parameters, for the head dims in
 * the order of qwen4_exp_rope_permutation.
 */
ops::rope_parameters qwen4_exp_rope(const qwen4_exp_config& config);

/*!
 * @return The RoPE of the index heads of config, which rotates the rotated dims of the attention heads, for the index
 * head dims in the order of qwen4_exp_index_rope_permutation.
 */
ops::rope_parameters qwen4_exp_index_rope(const qwen4_exp_config& config);

/*!
 * @return int64 [head_dim], the Hugging Face head dim that each head dim of the attention ops holds.
 * @throws std::invalid_argument When the rotated dims are not an even part of an even head dim.
 */
at::Tensor qwen4_exp_rope_permutation(const qwen4_exp_config& config, at::Device device);

/*!
 * @return int64 [indexer_head_dim], the Hugging Face index head dim that each index head dim of qsa holds.
 * @throws std::invalid_argument When the rotated dims are not an even part of an even index head dim.
 */
at::Tensor qwen4_exp_index_rope_permutation(const qwen4_exp_config& config, at::Device device);

/*!
 * @brief The hyper-connection named with prefix.
 *
 * @throws std::invalid_argument When a weight is missing or has other sizes than config gives.
 */
hyper_connection make_hyper_connection(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config
);

/*!
 * @brief The hyper-connection mixer named with prefix.
 *
 * @throws std::invalid_argument When a weight is missing or has other sizes than config gives.
 */
hyper_connection_mixer make_hyper_connection_mixer(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config
);

/*!
 * @brief The query, gate, key, value, index query and index key projections of an indexed attention layer named with
 * prefix, stacked into one dense linear. The query and key rows are permuted by permutation, and the rows of every
 * index head by index_permutation.
 *
 * @throws std::invalid_argument When a weight is missing or has other sizes than config and heads give.
 */
linear indexed_qkv_proj(
    const std::unordered_map<std::string, at::Tensor>& weights,
    const std::string& prefix,
    const qwen4_exp_config& config,
    const attention_heads& heads,
    const at::Tensor& permutation,
    const at::Tensor& index_permutation
);

/*!
 * @brief The query and the gate [input tokens, local query heads, head_dim], the key and the value [input tokens,
 * local KV heads, head_dim], the index queries [input tokens, index heads, index_head_dim] and the index keys [input
 * tokens, index_head_dim], as views of the output of indexed_qkv_proj.
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
indexed_projections(const at::Tensor& qkv, const qwen4_exp_config& config, const attention_heads& heads);

}  // namespace pulsarlm::models
