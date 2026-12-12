#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/request_table.hpp"

namespace pulsarlm::core {

/*!
 * @brief The quantile of the standard normal distribution at probability, which is the value of
 * request_params::threshold_quantile for an eviction threshold.
 *
 * @pre probability is at least 0 and at most 1.
 * @return Minus infinity at 0, plus infinity at 1.
 */
double normal_quantile(double probability) noexcept;

/*!
 * @brief Queues the eviction at the cycle end of each request that evicting_request_slots names.
 *
 * For each such request, the call does the following in this order. cycle_tokens, sink_pages, working_pages,
 * capacity_pages, min_samples and threshold_quantile are the values of table.params of the request.
 *
 * Each kv layout samples the pages whose last token is at least cycle_tokens and less than twice
 * cycle_tokens before the cycle end, after the first sink_pages pages, in the order of the pages. A page
 * whose entry of table.mass_norms is 0 adds no sample. For every other page, the density of the page in each query head
 * adds one sample to the density moments of the query head. The score of a page is the largest value over the query
 * heads of the density of the page minus the mean of the densities of the query head, divided by their standard
 * deviation. A query head whose samples are all equal has no value. A page has no score when no query head has a value,
 * and when the layout has fewer than min_samples density samples. Once a layout has min_samples density
 * samples, the score of each sampled page that has a score adds one sample to the score moments of the layout. The GPUs
 * that have the same kv layout take the largest value over the query heads of all of them, so that they have the same
 * scores.
 *
 * Each kv layout then evicts pages by score, among its pages after the first sink_pages pages and before its
 * last working_pages pages. The layout evicts a page whose score is below the mean of the score moments plus
 * threshold_quantile times their standard deviation, and a page whose entry of table.mass_norms is 0. A page
 * without a score stays. A layout whose score moments have fewer than min_samples samples evicts no page by
 * score.
 *
 * A block of an index key layout, a draft kv layout or a hidden state layout then goes when no layout that its
 * layout follows has a block for the same page. A layout that follows no layout keeps its blocks.
 *
 * The pages of the request are the pages that at least one layout of at least one GPU has a block for. When
 * capacity_pages is above 0, the oldest pages of the request, after its first sink_pages pages and
 * before its last working_pages pages, go from every layout until the request has at most
 * capacity_pages minus the pages of cycle_tokens tokens.
 *
 * The call then removes the blocks that went from table.block_ptrs, table.block_rope_positions, table.mass_sums and
 * table.mass_norms, and the later blocks of each list move up. The pages of the request get consecutive RoPE
 * positions in the order of the pages, in table.block_rope_positions of every layout, and table.rope_positions of
 * the request becomes the RoPE position after the last page.
 *
 * A sliding window layout evicts no page by score, and loses only the blocks of the pages that the request evicts by
 * age. A recurrent state layout loses no block. The call changes nothing for a request that evicting_request_slots
 * does not name, and queues nothing when evicting_request_slots has no entry. The call reads nothing on the host,
 * so a CUDA graph can capture it.
 *
 * @param evicting_request_slots int32 [shape.max_evicting_requests] on the GPU of table, the request slots of the
 * requests whose eviction cycle ends. The entries after the last such request name the scratch request slot.
 * @param comm The communicator of this GPU. Every GPU of the communicator queues the call for the same requests in
 * the same order.
 * @pre table.history_positions of each named request is a multiple of its cycle_tokens, and the
 * request has no draft token and no token of an incomplete page.
 * @pre working_pages of each named request is at least the pages of cycle_tokens tokens, and covers the
 * window of every sliding window layout.
 * @pre comm.captures_all_reduce accepts the size of an fp32 tensor with one entry for each entry of
 * evicting_request_slots and each of table.context_pages pages, with the pages rounded up to a multiple of 4.
 * @pre When table.has_replica_layouts is true, comm.captures_all_gather accepts the size of two fp64 tensors with
 * one entry for each entry of evicting_request_slots and each of table.context_pages pages.
 */
void evict_pages(
    request_table& table,
    const at::Tensor& evicting_request_slots,
    const communicator& comm,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
