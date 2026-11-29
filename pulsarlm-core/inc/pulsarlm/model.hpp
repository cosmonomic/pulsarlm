#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pulsarlm/engine/communicator.hpp"
#include "pulsarlm/engine/model/config.hpp"

namespace pulsarlm {

/*!
 * @brief The shape and the dtype of one tensor that each block of a cache layer contains.
 *
 * The shape covers all GPUs together. layer_cache_descriptor::shard_ranges gives the part of the tensor that is on
 * this GPU.
 */
struct tensor_descriptor {
    std::vector<std::int64_t> sizes;
    at::ScalarType dtype;
};

/*!
 * @brief The tensors that each block of one cache layer contains, for all GPUs together.
 *
 * A tensor that the layer does not store is empty.
 */
struct layer_cache_descriptor {
    std::optional<tensor_descriptor> keys;  // [page_size, KV heads, head_dim]
    /*!
     * @brief Empty when the layer uses the keys as the values too.
     */
    std::optional<tensor_descriptor> values;  // [page_size, KV heads, head_dim]
    /*!
     * @brief The keys of indexed attention. Empty when the layer does not use indexed attention.
     */
    std::optional<tensor_descriptor> index_keys;  // [page_size, index_head_dim]
    /*!
     * @brief Only for the draft layer. The hidden state of the target model at the latest position that
     * model::forward wrote into the block. model::forward writes this tensor.
     */
    std::optional<tensor_descriptor> last_hidden;  // [hidden dim]
    /*!
     * @brief Only for a recurrent layer. A recurrent layer stores no other tensor.
     */
    std::optional<tensor_descriptor> states;  // [state sizes...]
    /*!
     * @brief When the window is set, each input token attends only to the last window KVs.
     */
    std::optional<std::size_t> window;
    /*!
     * @brief The number of query heads of each attention layer that reads these KVs, or 0 for a recurrent layer.
     */
    std::size_t n_query_heads;
    /*!
     * @brief The number of attention layers that read these KVs, or 0 for a recurrent layer. The number is more than
     * one when several attention layers share the same KVs.
     */
    std::size_t n_attention_layers;
    /*!
     * @brief For each stored tensor, the range [first, last) of the tensor's first sharded dimension that is on this
     * GPU. The first sharded dimension is the KV heads for keys and values, and the first size for a state.
     */
    std::vector<std::pair<std::size_t, std::size_t>> shard_ranges;
};

/*!
 * @throws std::invalid_argument When descriptor describes a combination of tensors that no layer can have, for
 * example a state together with keys, or values without keys.
 */
void validate(const layer_cache_descriptor& descriptor);

struct batch {
    /*!
     * @brief The input tokens of all requests. The tensor has padding at the end, up to the size bucket.
     */
    at::Tensor request_token_ids;  // int64 [input tokens]
    /*!
     * @brief The weight of each input token in the attention mass. The weight is the mass window mask, and for the
     * input tokens of a prefill chunk, the weight is the mass window mask times the EMA weight.
     */
    at::Tensor request_mass_weights;  // fp32 [input tokens]
    /*!
     * @brief The input tokens of request r are [request_offsets[r], request_offsets[r + 1]). The last entry is the
     * position where the padding starts.
     */
    at::Tensor request_offsets;  // int32 [requests + 1]
    /*!
     * @brief The history position of each request's first input token.
     */
    at::Tensor request_history_positions;  // int64 [requests]
    /*!
     * @brief The RoPE position of each request's first input token. The RoPE position of input token i of the
     * request is this position plus i.
     */
    at::Tensor request_rope_positions;  // int64 [requests]

    /*!
     * @brief The blocks of every request and every cache layer, which sequence_offsets splits.
     *
     * For an attention layer, the blocks contain the KVs in page order. The last blocks can lie past the end of the
     * request, and the kernels stop at the end of the request. For a recurrent layer, the blocks are the draft_slots
     * states, then the state at the end of the head page, and then the state at the end of a page that a step writes
     * when the step crosses the end of a page.
     */
    at::Tensor sequence_block_ptrs;  // int64 [sequence blocks]
    /*!
     * @brief The RoPE position of the first KV in each block.
     */
    at::Tensor sequence_rope_positions;  // int32 [sequence blocks]
    /*!
     * @brief The offsets that split sequence_block_ptrs by request and by cache layer. The cache layers are in the
     * order of model::layer_cache_descriptors(), followed by the draft layer when there is a draft layer.
     */
    at::Tensor sequence_offsets;  // int32 [requests, cache layers + 1]
};

struct batch_output {
    /*!
     * @brief The logits of the last min(n_r, draft_slots) input tokens of each request, in request order, where n_r
     * is the number of input tokens of request r.
     */
    at::Tensor logits;  // [sum over requests of min(n_r, draft_slots), vocab]
    /*!
     * @brief The hidden state of each input token, including the padding tokens. The draft passes of the step read
     * this tensor.
     */
    at::Tensor hidden;  // [input tokens, hidden dim]
    /*!
     * @brief Column j contains the mass from input token j of a decode request. For a prefill chunk, the mass from
     * all input tokens adds into column 0.
     */
    at::Tensor sequence_mass;  // fp32 [sequence blocks, draft_slots, attention layers × query heads]
    at::Tensor sequence_mass_norm;  // fp32 [sequence blocks, draft_slots]
};

class draft_head {
  public:
    virtual ~draft_head() = default;

    /*!
     * @brief The descriptor of the draft layer, with last_hidden set.
     *
     * The draft layer contains exactly the pages that the attention layers of the model contain, and the draft layer
     * measures no mass. The draft layer is not one of model::layer_cache_descriptors().
     */
    virtual pulsarlm::layer_cache_descriptor layer_cache_descriptor() const = 0;
    virtual std::int64_t hidden_dim() const = 0;
    /*!
     * @brief Queues one draft pass on stream.
     *
     * Input token i of b reads hidden[i], which is the hidden state of the target model at the position before input
     * token i. The draft pass writes the KVs of the pass into the blocks of the draft layer, and returns the logits of
     * the pass.
     */
    virtual batch_output draft(const batch& b, const at::Tensor& hidden, c10::cuda::CUDAStream stream) = 0;
};

class model {
  public:
    virtual ~model() = default;

    /*!
     * @brief One per cache layer of the target, without the draft layer.
     */
    virtual std::span<const pulsarlm::layer_cache_descriptor> layer_cache_descriptors() const = 0;
    /*!
     * @brief Queues the work of the batch on stream, and returns before the work runs, without suspending.
     *
     * forward reads nothing on the host, so the shard can capture the whole forward in one CUDA graph per size
     * bucket. When the model has a draft head, forward also writes last_hidden into the blocks of the draft layer.
     */
    virtual batch_output forward(const batch& b, c10::cuda::CUDAStream stream) = 0;
    /*!
     * @return The draft head of the model, or null for a model without a draft head.
     */
    virtual pulsarlm::draft_head* draft_head() const = 0;
};

std::unique_ptr<model> make_model(
    const any_model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator comm,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t max_running_requests
);

}  // namespace pulsarlm
