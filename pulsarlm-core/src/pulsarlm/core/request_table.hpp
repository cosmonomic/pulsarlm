#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/device_array.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief The values of a request that do not change after the request starts.
 */
struct request_params {
    float temperature;
    float top_p;
    std::uint64_t top_k;
    std::uint64_t seed;
    /*!
     * @brief The history position at which the request starts to generate, which is the number of tokens of its
     * stored state plus the number of tokens that the request computes before it generates. A request whose history
     * position is below this value takes a prefill chunk. The step that reaches this value draws the first next
     * token.
     */
    std::uint64_t prefill_end_position;
    /*!
     * @brief The largest number of tokens that the request generates. The number of tokens that the request has
     * generated is 0 while its history position is below prefill_end_position, and its history position minus
     * prefill_end_position plus 1 afterwards. That number is also the index of the next token that the request
     * generates, which selects its random numbers.
     */
    std::uint64_t max_generated_tokens;
    /*!
     * @brief The number of tokens of one eviction cycle of the request. The cycle ends of a request are the multiples
     * of cycle_tokens in its history.
     */
    std::uint64_t cycle_tokens;
    /*!
     * @brief The number of tokens at the end of each cycle whose attention adds to the accumulated mass.
     */
    std::uint64_t mass_tokens;
    /*!
     * @brief The history position of the first token of the request whose attention adds to the accumulated mass,
     * which is the number of tokens of the stored state of the request plus the number of its tail tokens. An
     * input token before this position has the mass weight 0.
     */
    std::uint64_t mass_start_position;
    /*!
     * @brief The number of samples that the density moments of a kv layout have before the layout samples scores,
     * and that its score moments have before the layout evicts by score. At least 2 for a running request.
     */
    std::uint64_t min_samples;
    /*!
     * @brief The quantile of the standard normal distribution at the eviction threshold of the request. A kv layout
     * evicts a page whose score is below the mean of the scores of the layout plus this value times their standard
     * deviation. Minus infinity for a request that evicts no page by its score, which also measures no mass.
     */
    double threshold_quantile;
    /*!
     * @brief The rate per token at which the accumulated mass decays, above 0 and at most 1 for a running request.
     */
    double attention_mass_decay;
    /*!
     * @brief The number of pages at the start of the history that the request never evicts.
     */
    std::uint32_t sink_pages;
    /*!
     * @brief The number of pages before a cycle end that the eviction at that cycle end does not evict.
     */
    std::uint32_t working_pages;
    /*!
     * @brief The largest number of pages that the request has at a cycle end before the eviction, or 0 for a request
     * without a capacity.
     */
    std::uint32_t capacity_pages;
};

static_assert(std::is_trivially_copyable_v<request_params>);

/*!
 * @brief The state of the running requests on one GPU, one request slot per running request and the scratch request
 * slot after them.
 *
 * Request slot r of each field contains the state of the running request that occupies request slot r, from the start
 * of the request until its last step completes. The scratch request slot is the request slot
 * shape.max_running_requests, which the entries of a step without a request name, so that the graph of a step reads and
 * writes them without a mask. The contents of the scratch request slot have no meaning. The host writes params once
 * when the request starts, and adds blocks to the block fields through the params of a step. The graph of a step
 * writes every field but params, after the host has set the fields once when the request starts.
 *
 * A table can move and cannot be copied.
 */
struct request_table {
    device_array<request_params> params;  // [max_running_requests + 1]

    /*!
     * @brief The blocks of every layout of each request. The blocks of layout d of a request are the entries
     * [layout_offsets[d], layout_offsets[d] + block_counts[request_slot, d]) of the request slot of the request.
     */
    at::Tensor block_ptrs;  // int64 [max_running_requests + 1, request_blocks]
    /*!
     * @brief The RoPE position of the first token of each block of block_ptrs.
     */
    at::Tensor block_rope_positions;  // int32 [max_running_requests + 1, request_blocks]
    at::Tensor block_counts;  // int32 [max_running_requests + 1, layouts]

    /*!
     * @brief The next input token of a request whose history position is at least its prefill end position.
     */
    at::Tensor tokens;  // int64 [max_running_requests + 1]
    /*!
     * @brief The draft hidden state of the model for the last token of the request that is computed and accepted,
     * which the draft model reads for the next input token. Zeros at the start of a history. The tensor has no
     * columns when the engine has no draft model.
     */
    at::Tensor draft_hidden;  // [max_running_requests + 1, draft hidden dim]
    /*!
     * @brief The number of tokens of the request that are computed and accepted.
     */
    at::Tensor history_positions;  // int64 [max_running_requests + 1]
    /*!
     * @brief The RoPE position of the next input token of the request.
     */
    at::Tensor rope_positions;  // int64 [max_running_requests + 1]
    /*!
     * @brief The accumulated mass of every block of each kv layout, one entry for each query head of the layout. The
     * entries of block i of layout d of a request start at layout_mass_offsets[d, 0] + i x query_heads of d in the
     * request slot of the request, and the blocks are in the order of block_ptrs. The entries of a block that the
     * request does not have are 0.
     */
    at::Tensor mass_sums;  // fp32 [max_running_requests + 1, request mass columns]
    /*!
     * @brief The accumulated norm of the mass of every block of each kv layout. The entry of block i of layout d of a
     * request is at layout_mass_offsets[d, 1] + i in the request slot of the request. The density of a block in a query
     * head is its entry of mass_sums divided by its entry of mass_norms.
     */
    at::Tensor mass_norms;  // fp32 [max_running_requests + 1, request kv blocks]
    /*!
     * @brief The number of pages whose densities each kv layout of the request has sampled.
     */
    at::Tensor density_counts;  // int64 [max_running_requests + 1, kv layouts]
    /*!
     * @brief The mean of the sampled densities of each query head of each kv layout. The entries of layout d start
     * at layout_head_offsets[d] in the request slot of the request.
     */
    at::Tensor density_means;  // fp64 [max_running_requests + 1, request query heads]
    /*!
     * @brief The sum of the squared differences between the sampled densities of each query head and their mean, at
     * the place of the query head in density_means.
     */
    at::Tensor density_m2s;  // fp64 [max_running_requests + 1, request query heads]
    /*!
     * @brief The number of page scores that each kv layout of the request has sampled.
     */
    at::Tensor score_counts;  // int64 [max_running_requests + 1, kv layouts]
    at::Tensor score_means;  // fp64 [max_running_requests + 1, kv layouts]
    /*!
     * @brief The sum of the squared differences between the sampled scores of each kv layout and their mean.
     */
    at::Tensor score_m2s;  // fp64 [max_running_requests + 1, kv layouts]

    /*!
     * @brief The offset of the blocks of each layout in one request slot of block_ptrs, in the order of the
     * descriptors. The last entry is request_blocks. The shard never changes this tensor.
     */
    at::Tensor layout_offsets;  // int32 [layouts + 1]
    /*!
     * @brief For each layout, the number of entries of model_output::sequence_mass and of
     * model_output::sequence_mass_norm that one block of the layout has: max_decode_tokens times query_heads, and
     * max_decode_tokens, for a kv layout, and 0 for a layout of another kind. The shard never changes this tensor.
     */
    at::Tensor layout_mass_widths;  // int64 [layouts, 2]
    /*!
     * @brief Row d contains the offset of the entries of layout d in one request slot of mass_sums and in one request
     * slot of mass_norms. A layout of another kind than kv has no entries at that place. The last row contains the
     * numbers of entries of one request slot of mass_sums and of one request slot of mass_norms. The shard never
     * changes this tensor.
     */
    at::Tensor layout_mass_offsets;  // int64 [layouts + 1, 2]
    /*!
     * @brief The offset of the query heads of each layout in one request slot of density_means. A layout of another
     * kind than kv has no query heads at that place. The last entry is the number of entries of one request slot of
     * density_means. The shard never changes this tensor.
     */
    at::Tensor layout_head_offsets;  // int64 [layouts + 1]
    /*!
     * @brief The offset in one request slot of block_ptrs of the blocks of each recurrent state layout, in the order of
     * the descriptors. The shard never changes this tensor.
     */
    at::Tensor recurrent_layout_offsets;  // int64 [recurrent state layouts]
    /*!
     * @brief The position among the layouts of each sliding window layout, in the order of the descriptors. The
     * shard never changes this tensor.
     */
    at::Tensor sliding_window_layouts;  // int64 [sliding window layouts]
    /*!
     * @brief The number of tokens of the window of each sliding window layout, in the order of
     * sliding_window_layouts. The shard never changes this tensor.
     */
    at::Tensor sliding_window_sizes;  // int64 [sliding window layouts]
    /*!
     * @brief The kind of each layout, which is the index of the alternative of its descriptor in block_descriptor.
     * The shard never changes this tensor.
     */
    at::Tensor layout_kinds;  // uint8 [layouts]
    /*!
     * @brief Entry [d, e] states whether a block of layout d stays as long as layout e has a block for the same
     * page, because layout d follows layout e, or follows a layout that follows layout e. The shard never changes
     * this tensor.
     */
    at::Tensor followed_layouts;  // bool [layouts, layouts]
    /*!
     * @brief Entry [k, g] is the position among the kv layouts of rank g of the communicator of the layout that has
     * the layout id of kv layout k of this GPU, or -1 when rank g has no such layout. The shard never changes this
     * tensor.
     */
    at::Tensor replica_layout_indices;  // int64 [kv layouts, ranks]
    /*!
     * @brief The largest number of input tokens of a request in a step that the step can generate from, which is
     * shape.max_decode_tokens. The shard never changes this value.
     */
    std::size_t max_decode_tokens;
    /*!
     * @brief The number of tokens of a page, which is shape.page_size. The shard never changes this value.
     */
    std::size_t page_size;
    /*!
     * @brief The number of pages of shape.max_context_window, which is the largest number of blocks that one request
     * has in a kv layout. The shard never changes this value.
     */
    std::size_t context_pages;
    /*!
     * @brief Whether at least two GPUs of the communicator have a kv layout with the same layout id. The value is
     * the same on every GPU of the communicator. The shard never changes this value.
     */
    bool has_replica_layouts;
};

/*!
 * @brief The largest number of blocks of a layout that one request has.
 *
 * A layout of blocks that contain one page each has one block for each page of shape.max_context_window. A sliding
 * window layout has one block for each page of its window and of the largest number of input tokens of one request in a
 * step together, which is the larger of shape.max_decode_tokens and shape.max_prefill_tokens, plus one, and at most one
 * block for each page of shape.max_context_window. A recurrent state layout has shape.max_decode_tokens blocks for the
 * step, the block of the state at the end of the head page, and the block of the state at the end of a page that a step
 * writes.
 *
 * @pre shape.page_size is at least 1.
 */
std::size_t layout_block_capacity(const block_descriptor& descriptor, const engine_shape& shape);

/*!
 * @brief Makes the table of a GPU.
 *
 * Every entry of every tensor is 0. Every value of params is 0, except that threshold_quantile is minus infinity and
 * cycle_tokens is 1, so that a request slot whose params the host has not written measures no mass.
 *
 * @param descriptors The descriptors of the block layouts of this GPU, of the model followed by the draft model.
 * @param draft_hidden_dim The number of entries of a draft hidden state, or 0 when the engine has no draft model.
 * @param hidden_dtype The dtype of the hidden states of the model.
 * @param comm The communicator of this GPU. The call gathers the ids of the kv layouts of every GPU of comm once.
 * @pre check_block_descriptors(descriptors) is true.
 * @pre Every GPU of comm calls make_request_table at the same time with as many kv layouts, and no GPU queues
 * another collective of comm meanwhile.
 * @pre shape.max_decode_tokens and shape.max_running_requests are at least 1.
 */
request_table make_request_table(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t draft_hidden_dim,
    at::ScalarType hidden_dtype,
    const communicator& comm,
    at::Device device
);

/*!
 * @brief Queues the copy of params to table.params[request_slot] on stream.
 *
 * @pre request_slot is less than shape.max_running_requests of table.
 * @pre params is in pinned host memory, and stays unchanged until the copy completes.
 */
void write_request_params(
    request_table& table,
    std::uint32_t request_slot,
    const request_params& params,
    c10::cuda::CUDAStream stream
);

/*!
 * @brief The params of some requests as tensors. Each tensor has the values of the field of request_params with the
 * same name in the singular.
 */
struct step_request_params {
    at::Tensor temperatures;  // fp32 [request_slots]
    at::Tensor top_p;  // fp32 [request_slots]
    at::Tensor top_k;  // int64 [request_slots]
    at::Tensor seeds;  // int64 [request_slots]
    at::Tensor prefill_end_positions;  // int64 [request_slots]
    at::Tensor max_generated_tokens;  // int64 [request_slots]
    at::Tensor cycle_tokens;  // int64 [request_slots]
    at::Tensor mass_tokens;  // int64 [request_slots]
    at::Tensor mass_start_positions;  // int64 [request_slots]
    at::Tensor min_samples;  // int64 [request_slots]
    at::Tensor threshold_quantiles;  // fp64 [request_slots]
    at::Tensor attention_mass_decays;  // fp64 [request_slots]
    at::Tensor sink_pages;  // int32 [request_slots]
    at::Tensor working_pages;  // int32 [request_slots]
    at::Tensor capacity_pages;  // int32 [request_slots]
};

/*!
 * @brief Queues one kernel on stream that reads table.params of each request slot of request_slots.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * Each tensor of the result has one value for each value of request_slots, in the order of request_slots. A seed has
 * the same bits in its int64 value.
 *
 * @param request_slots int32 on the GPU of table. Every value is less than or equal to shape.max_running_requests of
 * table.
 * @pre No value of table.params that the call reads, other than a seed, is above the largest value of the dtype of
 * its tensor.
 */
step_request_params
gather_request_params(const request_table& table, const at::Tensor& request_slots, c10::cuda::CUDAStream stream);

}  // namespace pulsarlm::core
