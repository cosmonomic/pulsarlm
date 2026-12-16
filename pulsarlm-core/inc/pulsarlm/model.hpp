#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/models/dense_config.hpp"
#include "pulsarlm/models/gemma4_config.hpp"
#include "pulsarlm/models/qwen3_5_config.hpp"
#include "pulsarlm/models/qwen3_5_moe_config.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"

namespace pulsarlm {

/*!
 * @brief A layout of blocks that contain the keys and values of one KV head, one page per block.
 *
 * The engine measures the attention mass of each block of this layout and evicts the blocks by that mass.
 */
struct kv_block_descriptor {
    /*!
     * @brief The number of bytes of one block on this GPU.
     */
    std::size_t bytes;
    /*!
     * @brief The global id of the layout. A page digest and a layout id identify the same block content on every GPU
     * and in the block store, so a layout whose content depends on the tensor-parallel degree or rank has an id that
     * depends on them too.
     */
    std::uint32_t layout_id;
    /*!
     * @brief The number of query heads of this GPU that read a block of this layout, over every attention layer that
     * reads it.
     */
    std::size_t query_heads;
};

/*!
 * @brief A layout of blocks that contain one page each, where each input token attends only to the last window_size
 * positions.
 *
 * The engine releases a block once the history position of the request is at least the end of the block plus
 * window_size.
 */
struct sliding_window_block_descriptor {
    std::size_t bytes;
    std::uint32_t layout_id;
    /*!
     * @brief The number of positions that an input token attends, which includes the position of the input token.
     */
    std::size_t window_size;
};

/*!
 * @brief A layout of blocks that contain one recurrent state or one input window of a request.
 *
 * A request has max_decode_tokens blocks of this layout for the step, the block of the state at the end of the head
 * page, and the block of the state at the end of a page that a step crossing that page end writes.
 */
struct recurrent_state_block_descriptor {
    std::size_t bytes;
    std::uint32_t layout_id;
};

/*!
 * @brief A layout of blocks that contain the index keys of one page.
 *
 * A block of this layout stays as long as a block of one of followed_layout_ids for the same page stays.
 */
struct index_key_block_descriptor {
    std::size_t bytes;
    std::uint32_t layout_id;
    std::vector<std::uint32_t> followed_layout_ids;
};

/*!
 * @brief A layout of blocks of the draft model that contain the keys and values of one KV head, one page per block.
 *
 * A block of this layout stays as long as a block of one of followed_layout_ids for the same page stays.
 */
struct draft_kv_block_descriptor {
    std::size_t bytes;
    std::uint32_t layout_id;
    std::vector<std::uint32_t> followed_layout_ids;
};

/*!
 * @brief A layout of blocks that contain the model_output::draft_hidden of the model at the last position of one page,
 * which the draft model reads. The row starts at byte 0 of the block.
 *
 * The model reports this layout only when make_model builds it with a draft model and max_decode_tokens is above 1. A
 * block of this layout stays as long as a block of one of followed_layout_ids for the same page stays.
 */
struct hidden_state_block_descriptor {
    std::size_t bytes;
    std::uint32_t layout_id;
    std::vector<std::uint32_t> followed_layout_ids;
};

/*!
 * @brief The layout of the blocks of one kind. The bytes of every kind are a positive multiple of 16, so that every
 * block starts at a multiple of 16 bytes.
 */
using block_descriptor = std::variant<
    kv_block_descriptor,
    sliding_window_block_descriptor,
    recurrent_state_block_descriptor,
    index_key_block_descriptor,
    draft_kv_block_descriptor,
    hidden_state_block_descriptor>;

/*!
 * @brief Checks the block descriptors that a model and its draft model report on one GPU.
 *
 * @param descriptors The descriptors of the model followed by the descriptors of the draft model.
 * @return true when the bytes of every descriptor are a positive multiple of 16, every layout id belongs to one
 * descriptor only, every followed layout id names a descriptor of descriptors, and every chain of followed layouts
 * has at most 2 links. A cycle of followed layouts is a chain with more than 2 links.
 */
bool check_block_descriptors(std::span<const block_descriptor> descriptors);

/*!
 * @brief Places tensors one after another in a block. Each tensor starts at the smallest multiple of 16 bytes that is
 * not before the end of the previous tensor.
 *
 * @param tensor_bytes The number of bytes of each tensor, in the order of the tensors in the block.
 * @return The byte offset of each tensor in the block, followed by the number of bytes of the block, which is the end
 * of the last tensor rounded up to a multiple of 16.
 */
template <std::size_t tensors>
constexpr std::array<std::size_t, tensors + 1> block_offsets(const std::size_t (&tensor_bytes)[tensors]) {
    constexpr std::size_t alignment = 16;
    std::array<std::size_t, tensors + 1> offsets{};
    std::size_t end = 0;
    for (std::size_t tensor = 0; tensor < tensors; tensor++) {
        offsets[tensor] = (end + alignment - 1) / alignment * alignment;
        end = offsets[tensor] + tensor_bytes[tensor];
    }
    offsets[tensors] = (end + alignment - 1) / alignment * alignment;
    return offsets;
}

struct batch {
    /*!
     * @brief The input tokens of all requests. The tensor has padding at the end, up to the size bucket.
     */
    at::Tensor request_token_ids;  // int64 [input tokens]
    /*!
     * @brief The weight of each input token in the attention mass. The weight is the mass window mask, and for the
     * input tokens of a prefill chunk, the weight is the mass window mask times the EMA weight. A prefill chunk with
     * at most max_decode_tokens input tokens also has these weights.
     */
    at::Tensor request_mass_weights;  // fp32 [input tokens]
    /*!
     * @brief The input tokens of request r are [request_offsets[r], request_offsets[r + 1]). The requests after the
     * last request of the step have no input tokens, and the model writes nothing for them. The last entry is the
     * position where the padding starts.
     */
    at::Tensor request_offsets;  // int32 [max_running_requests + 1]
    /*!
     * @brief The history position of each request's first input token.
     */
    at::Tensor request_history_positions;  // int64 [max_running_requests]
    /*!
     * @brief The RoPE position of each request's first input token. The RoPE position of input token i of request r
     * is request_rope_positions[r] + i in every layout.
     */
    at::Tensor request_rope_positions;  // int64 [max_running_requests]
    /*!
     * @brief The index in sequence_block_ptrs of the block of layout d that contains the first input token of request
     * r, which is the first block that the step writes for request r in layout d. No layout evicts a block that the
     * step writes, so the input tokens of request r lie in consecutive blocks of layout d from that block on, one
     * block per page. The entry has undefined contents for a request without input tokens and for a recurrent state
     * layout. The layouts are in the order of sequence_offsets.
     */
    at::Tensor request_block_offsets;  // int32 [layouts, max_running_requests]
    /*!
     * @brief The blocks of every layout and every request, which sequence_offsets splits.
     *
     * The blocks of a page layout are in page order. The last blocks can lie past the end of the request, and the
     * kernels stop at the end of the request. The blocks of a recurrent state layout are the max_decode_tokens blocks
     * of the step, then the block of the state at the end of the head page, and then the block of the state at the end
     * of the page that the step crosses, when the step crosses the end of a page. The tensor has padding at the end.
     */
    at::Tensor sequence_block_ptrs;  // int64 [sequence blocks]
    /*!
     * @brief The RoPE position of the first token in each block.
     *
     * RoPE positions belong to tokens, so a page has the same RoPE positions in every layout that lists a block for
     * it. A RoPE position stays as long as a block of some layout contains it, and the engine removes the RoPE
     * positions of a page only when no layout contains the page, so the RoPE positions of a request start at 0 and
     * every page starts at a multiple of page_size. A layout without a block for a page skips the RoPE positions of
     * that page.
     */
    at::Tensor sequence_rope_positions;  // int32 [sequence blocks]
    /*!
     * @brief The blocks of layout d and request r are [sequence_offsets[d, r], sequence_offsets[d, r + 1]). The
     * layouts are in the order of model::block_descriptors().
     */
    at::Tensor sequence_offsets;  // int32 [layouts, max_running_requests + 1]
    /*!
     * @brief Row d contains the start of the segment of layout d in model_output::sequence_mass and the start of the
     * segment of layout d in model_output::sequence_mass_norm. A layout of another kind than kv has an empty segment
     * at that place. The last row contains the end of the last segment.
     */
    at::Tensor sequence_mass_offsets;  // int64 [layouts + 1, 2]
};

struct model_output {
    /*!
     * @brief The hidden state of each input token that lm_head reads, including the padding tokens.
     */
    at::Tensor hidden;  // [input tokens, hidden dim]
    /*!
     * @brief The state of each input token that the draft model reads, including the padding tokens. The tensor is
     * hidden itself unless the architecture gives the draft model another state.
     */
    at::Tensor draft_hidden;  // [input tokens, draft hidden dim]
    /*!
     * @brief The mass of the blocks of every kv layout, one segment per kv layout in the order of the layouts.
     *
     * The segment of kv layout d starts at batch::sequence_mass_offsets[d, 0] and is [blocks of d, max_decode_tokens,
     * query_heads of d], and its blocks are in the order of sequence_offsets. A layout of another kind has no segment.
     * Column j contains the mass from input token j of a request with at most max_decode_tokens input tokens. For a
     * request with more input tokens, the mass from all input tokens adds into column 0. A block after the page of the last input token of
     * a request has the mass 0. When every input token of a request has the mass weight 0, the rows of the request
     * have undefined contents. The tensor has padding at the end.
     */
    at::Tensor sequence_mass;  // fp32 [mass elements]
    /*!
     * @brief The norm of the mass, one segment [blocks of d, max_decode_tokens] per kv layout d, which starts at
     * batch::sequence_mass_offsets[d, 1]. The norm of a block in a column is the sum of the mass weights of the input
     * tokens of that column that attend the block.
     */
    at::Tensor sequence_mass_norm;  // fp32 [mass norm elements]
};

class model {
  public:
    virtual ~model() = default;

    /*!
     * @brief The layouts of the blocks of the model on this GPU.
     *
     * The followed_layout_ids of a descriptor can name a layout that itself follows other layouts, of the model or of
     * the draft model. A chain of followed layouts has at most 2 links, for example from the index keys of the draft
     * model to its keys and values, and from those to the keys and values of the model. The engine throws
     * std::invalid_argument at construction when a chain is longer or when a followed layout id names no layout on
     * this GPU. The engine also throws std::invalid_argument at construction when the bytes of a descriptor are not a
     * positive multiple of 16, or when two descriptors of the model and the draft model have the same layout id.
     */
    virtual std::span<const block_descriptor> block_descriptors() const = 0;
    /*!
     * @brief Queues the work of the batch on stream, and returns before the work runs.
     *
     * The call reads nothing on the host, so the shard can capture it in one CUDA graph per size bucket. When the
     * model reports a hidden_state_block_descriptor, the call also writes the draft_hidden of each input token
     * at the last position of a page into the block of that layout for the page. The call can queue work on streams
     * of the model, and joins all of that work into stream before it returns.
     */
    virtual model_output operator()(const batch& b, c10::cuda::CUDAStream stream) = 0;
};

class lm_head {
  public:
    virtual ~lm_head() = default;

    /*!
     * @brief Queues the logits of the rows of hidden on stream: the head matrix and the transformations of the
     * architecture after it.
     *
     * @param hidden [input tokens, hidden dim], a model_output::hidden of the model or of the draft model.
     * @param rows int64 [logit rows], the indices in hidden of the rows that the call computes logits for.
     * @return [logit rows, vocabulary rows of this GPU], the logits of the token ids that vocab_rows() returns in the
     * columns 0 to last - first, and padding columns with undefined contents after those.
     */
    virtual at::Tensor operator()(const at::Tensor& hidden, const at::Tensor& rows, c10::cuda::CUDAStream stream) = 0;
    /*!
     * @return [first, last), the token ids of the columns 0 to last - first of the logits on this GPU.
     */
    virtual std::pair<std::int64_t, std::int64_t> vocab_rows() const = 0;
};

class draft_model {
  public:
    virtual ~draft_model() = default;

    /*!
     * @brief The layouts of the blocks of the draft model on this GPU, which follow the layouts of the model in the
     * order of the batch.
     */
    virtual std::span<const block_descriptor> block_descriptors() const = 0;
    /*!
     * @brief The number of entries of one row of the model_output::draft_hidden that this draft model reads.
     */
    virtual std::size_t draft_hidden_dim() const = 0;
    /*!
     * @brief The dtype of the model_output::draft_hidden that this draft model reads.
     */
    virtual at::ScalarType draft_hidden_dtype() const = 0;
    /*!
     * @brief Queues one draft pass on stream, and returns before the work runs.
     *
     * The pass writes its keys and values into the blocks of the draft model, and reads nothing on the host. The mass
     * weights of pass are empty and the pass measures no mass, so the mass and the norm in the result are undefined.
     *
     * @param pass One input token per request with a draft, with the block tensors of the step.
     * @param hidden [input tokens of pass, draft hidden dim], the model_output::draft_hidden at the position before
     * each input token of pass, from the model or from the previous pass of the draft model.
     * @return The hidden state of each input token that lm_head reads, the state that the next pass reads, and
     * undefined mass.
     */
    virtual model_output operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) = 0;
};

/*!
 * @brief architecture is "qwen2", "qwen3" or "llama".
 */
struct model_config {
    std::string architecture;
    models::dense_config dense_model;
};

using any_model_config = std::variant<
    model_config,
    models::gemma4_config,
    models::qwen3_5_config,
    models::qwen3_5_moe_config,
    models::qwen4_exp_config>;

std::size_t vocab_size(const any_model_config& config);

/*!
 * @brief The modules of one architecture, which share the tensors of the weights that they have in common.
 */
struct model_module_set {
    std::unique_ptr<pulsarlm::model> model;
    std::unique_ptr<pulsarlm::lm_head> lm_head;
    std::unique_ptr<pulsarlm::draft_model> draft_model;  // null for an architecture without draft layers
};

/*!
 * @brief The block descriptors of the modules of one GPU.
 * @return The descriptors of modules.model, followed by the descriptors of modules.draft_model when the modules
 * contain a draft model.
 */
std::vector<block_descriptor> block_descriptors(const model_module_set& modules);

/*!
 * @param weights The weights with the names of Hugging Face, on the device of the model. When comm has more than one
 * rank, the weights are the slices of the rank of comm.
 * @param max_decode_tokens The largest number of input tokens of one decode request, which is the pending token plus
 * the drafts.
 * @param max_running_requests The largest number of requests in one batch.
 * @param max_context_window The largest number of tokens in the history of one request. No step computes, writes or
 * lists a position at or past max_context_window, so a request has at most ceil(max_context_window / page_size)
 * blocks of a page layout in one step.
 */
model_module_set make_model(
    const any_model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
);

}  // namespace pulsarlm
