#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/mass.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/row_ranges.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core {

void add_blocks(request_table& table, const queue_step_params& params, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t scratch_request_slot = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    at::Tensor block_ptrs = table.block_ptrs.view({-1});
    at::Tensor block_rope_positions = table.block_rope_positions.view({-1});
    at::Tensor block_counts = table.block_counts.view({-1});

    const at::Tensor appended_request_slots = params.appended_block_request_slots.to(at::kLong);
    const at::Tensor appended_layouts = params.appended_block_layouts.to(at::kLong);
    const at::Tensor count_indices = appended_request_slots * layouts + appended_layouts;
    const at::Tensor list_starts = appended_request_slots * request_blocks +
        table.layout_offsets.index_select(0, appended_layouts);
    const at::Tensor counts_before = block_counts.index_select(0, count_indices);
    const at::Tensor last_rope_positions = block_rope_positions.index_select(
        0,
        list_starts + (counts_before - 1).clamp_min(0)
    );
    const auto page_size = static_cast<std::int64_t>(table.page_size);
    const at::Tensor appended_rope_positions = at::where(
        counts_before.gt(0),
        last_rope_positions + (params.appended_block_offsets + 1) * page_size,
        params.appended_block_offsets * page_size
    );

    const at::Tensor appended_cells = list_starts + counts_before + params.appended_block_offsets;
    block_ptrs.scatter_(0, appended_cells, params.appended_block_ptrs);
    block_rope_positions.scatter_(0, appended_cells, appended_rope_positions.to(at::kInt));
    block_counts.scatter_add_(0, count_indices, at::ones_like(params.appended_block_request_slots));

    const at::Tensor replaced_cells = params.replaced_block_request_slots.to(at::kLong) * request_blocks +
        params.replaced_block_indices;
    block_ptrs.scatter_(0, replaced_cells, params.replaced_block_ptrs);

    table.block_counts[scratch_request_slot].zero_();
}

namespace {

constexpr int removal_threads = 128;

/*!
 * @brief The inputs of remove_passed_blocks on the GPU.
 */
struct remove_passed_blocks_params {
    std::int64_t* block_ptrs;  // [max_running_requests + 1, request_blocks]
    std::int32_t* block_rope_positions;  // [max_running_requests + 1, request_blocks]
    std::int32_t* block_counts;  // [max_running_requests + 1, layouts]
    std::int32_t* dropped_block_counts;  // [requests, window_layouts]
    const std::int64_t* rope_positions;  // [max_running_requests + 1]
    const std::int32_t* layout_offsets;  // [layouts + 1]
    const std::int64_t* sliding_window_layouts;  // [window_layouts]
    const std::int64_t* sliding_window_sizes;  // [window_layouts]
    const std::int32_t* request_slots;  // [requests]
    const std::int32_t* input_token_counts;  // [requests]
    std::int64_t page_size;
    std::int64_t request_blocks;
    int layouts;
    int window_layouts;
};

// One CTA per sliding window layout along x and request of the step along y. The RoPE positions of a list increase,
// so the passed blocks of a list are the blocks at its front.
__global__ void __launch_bounds__(removal_threads) remove_passed_blocks(const remove_passed_blocks_params p) {
    ops::cuda::wait_for_prior_kernels();
    ops::cuda::allow_next_kernel();
    const int w = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    std::int32_t* dropped = p.dropped_block_counts + static_cast<std::int64_t>(r) * p.window_layouts + w;
    if (p.input_token_counts[r] == 0) {
        if (threadIdx.x == 0) {
            *dropped = 0;
        }
        return;
    }
    const std::int64_t request_slot = p.request_slots[r];
    const std::int64_t d = p.sliding_window_layouts[w];
    std::int32_t* count = p.block_counts + request_slot * p.layouts + d;
    const std::int64_t blocks = *count;
    const std::int64_t window_start = p.rope_positions[request_slot] - p.sliding_window_sizes[w];
    std::int64_t* ptrs = p.block_ptrs + request_slot * p.request_blocks + p.layout_offsets[d];
    std::int32_t* positions = p.block_rope_positions + request_slot * p.request_blocks + p.layout_offsets[d];

    std::int64_t passed = 0;
    for (std::int64_t chunk = 0; chunk < blocks; chunk += removal_threads) {
        const std::int64_t i = chunk + threadIdx.x;
        passed += __syncthreads_count(i < blocks && positions[i] + p.page_size <= window_start);
    }
    const std::int64_t kept = blocks - passed;
    if (passed > 0) {
        for (std::int64_t chunk = 0; chunk < kept; chunk += removal_threads) {
            const std::int64_t i = chunk + threadIdx.x;
            const std::int64_t ptr = i < kept ? ptrs[i + passed] : 0;
            const std::int32_t position = i < kept ? positions[i + passed] : 0;
            __syncthreads();
            if (i < kept) {
                ptrs[i] = ptr;
                positions[i] = position;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        *count = static_cast<std::int32_t>(kept);
        *dropped = static_cast<std::int32_t>(passed);
    }
}

/*!
 * @brief Removes from the front of the list of each sliding window layout of each request of the step the blocks
 * whose pages end at or before the RoPE position of the request minus the window of the layout, as queue_step
 * describes it.
 *
 * @return int32 [max_running_requests, sliding window layouts], the number of blocks that the call removed.
 */
at::Tensor remove_passed_sliding_window_blocks(
    request_table& table,
    const queue_step_params& params,
    c10::cuda::CUDAStream stream
) {
    const std::int64_t requests = params.request_slots.size(0);
    const std::int64_t window_layouts = table.sliding_window_layouts.size(0);
    at::Tensor dropped_block_counts = at::empty({requests, window_layouts}, params.request_slots.options());
    if (window_layouts == 0) {
        return dropped_block_counts;
    }
    ops::cuda::launch<&remove_passed_blocks>(
        ops::cuda::dependent,
        ops::cuda::cta_grid(dim3(static_cast<unsigned>(window_layouts), static_cast<unsigned>(requests))),
        removal_threads,
        remove_passed_blocks_params{
            .block_ptrs = table.block_ptrs.data_ptr<std::int64_t>(),
            .block_rope_positions = table.block_rope_positions.data_ptr<std::int32_t>(),
            .block_counts = table.block_counts.data_ptr<std::int32_t>(),
            .dropped_block_counts = dropped_block_counts.data_ptr<std::int32_t>(),
            .rope_positions = table.rope_positions.const_data_ptr<std::int64_t>(),
            .layout_offsets = table.layout_offsets.const_data_ptr<std::int32_t>(),
            .sliding_window_layouts = table.sliding_window_layouts.const_data_ptr<std::int64_t>(),
            .sliding_window_sizes = table.sliding_window_sizes.const_data_ptr<std::int64_t>(),
            .request_slots = params.request_slots.const_data_ptr<std::int32_t>(),
            .input_token_counts = params.input_token_counts.const_data_ptr<std::int32_t>(),
            .page_size = static_cast<std::int64_t>(table.page_size),
            .request_blocks = table.block_ptrs.size(1),
            .layouts = static_cast<int>(table.block_counts.size(1)),
            .window_layouts = static_cast<int>(window_layouts),
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dropped_block_counts;
}

}  // namespace

namespace {

at::Tensor prepend_zero_row(const at::Tensor& running_sum) {
    std::vector<std::int64_t> zero_row_shape = running_sum.sizes().vec();
    zero_row_shape[0] = 1;
    return at::cat({at::zeros(zero_row_shape, running_sum.options()), running_sum});
}

/*!
 * @brief Whether each request of a step reads its token of the table, as queue_step describes it.
 *
 * @param history_positions int64 [max_running_requests], the history position of each request before the step.
 */
at::Tensor find_table_token_readers(
    const queue_step_params& queue_params,
    const step_request_params& params,
    const at::Tensor& history_positions
) {
    return queue_params.input_token_counts.gt(0) & history_positions.ge(params.prefill_end_positions);
}

/*!
 * @brief The mass weight of each input token of a step, as make_batch describes it.
 *
 * @param params The params of the requests of the step.
 * @param history_positions int64 [max_running_requests], the history position of each request before the step.
 * @param token_requests The index among the requests of the step of the request of each input token.
 * @param token_indices The index of each input token among the input tokens of its request.
 * @param token_input_counts The number of input tokens of the request of each input token.
 * @param reads_table_tokens Whether the request of each input token reads its token of the table.
 * @param inside_requests Whether each input token belongs to a request of the step, and is no padding.
 */
at::Tensor make_mass_weights(
    const step_request_params& params,
    const at::Tensor& history_positions,
    const at::Tensor& token_requests,
    const at::Tensor& token_indices,
    const at::Tensor& token_input_counts,
    const at::Tensor& reads_table_tokens,
    const at::Tensor& inside_requests
) {
    const at::Tensor first_positions = history_positions.index_select(0, token_requests);
    const at::Tensor cycle_tokens = params.cycle_tokens.index_select(0, token_requests);
    const at::Tensor cycle_ends = (at::div(first_positions, cycle_tokens, "floor") + 1) * cycle_tokens;
    const at::Tensor window_starts = cycle_ends - params.mass_tokens.index_select(0, token_requests);
    const at::Tensor token_positions = first_positions + token_indices;
    const at::Tensor measured = inside_requests &
        params.threshold_quantiles.index_select(0, token_requests).gt(-std::numeric_limits<double>::infinity()) &
        token_positions.ge(window_starts) &
        token_positions.ge(params.mass_start_positions.index_select(0, token_requests));

    const at::Tensor decays = params.attention_mass_decays.index_select(0, token_requests);
    const at::Tensor later_tokens = (token_input_counts - 1 - token_indices).to(at::kDouble);
    const at::Tensor prefill_weights = decays * at::pow(1.0 - decays, later_tokens);
    const at::Tensor weights = at::where(reads_table_tokens, at::ones_like(prefill_weights), prefill_weights);
    return at::where(measured, weights, at::zeros_like(weights)).to(at::kFloat);
}

}  // namespace

batch make_batch(const request_table& table, const queue_step_params& queue_params, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t tokens = queue_params.prefill_tokens.size(0);
    const at::Tensor& request_slots = queue_params.request_slots;

    at::Tensor request_offsets = prepend_zero_row(at::cumsum(queue_params.input_token_counts, 0, at::kInt));

    const at::Tensor positions = at::arange(tokens, request_offsets.options());
    const at::Tensor token_requests = at::searchsorted(request_offsets.narrow(0, 1, requests), positions, false, true)
                                          .clamp_max(requests - 1);
    const at::Tensor token_indices = positions - request_offsets.index_select(0, token_requests);
    const at::Tensor table_tokens = table.tokens.index_select(0, request_slots).index_select(0, token_requests);
    const step_request_params params = gather_request_params(table, request_slots, stream);
    at::Tensor request_history_positions = table.history_positions.index_select(0, request_slots);
    const at::Tensor reads_table_tokens = find_table_token_readers(queue_params, params, request_history_positions)
                                              .index_select(0, token_requests);
    at::Tensor request_token_ids = at::where(
        reads_table_tokens,
        at::where(token_indices.eq(0), table_tokens, at::zeros_like(table_tokens)),
        queue_params.prefill_tokens
    );

    at::Tensor request_mass_weights = make_mass_weights(
        params,
        request_history_positions,
        token_requests,
        token_indices,
        queue_params.input_token_counts.index_select(0, token_requests),
        reads_table_tokens,
        positions.lt(request_offsets.select(0, requests))
    );

    const at::Tensor counts = table.block_counts.index_select(0, request_slots).t();
    const at::Tensor flat_offsets = prepend_zero_row(at::cumsum(counts.reshape({-1}), 0, at::kInt));
    at::Tensor sequence_offsets = flat_offsets.unfold(0, requests + 1, requests).contiguous();

    const at::Tensor range_rows = request_slots.unsqueeze(0).expand({layouts, requests}).contiguous().view({-1});
    const at::Tensor range_columns = table.layout_offsets.narrow(0, 0, layouts)
                                         .unsqueeze(1)
                                         .expand({layouts, requests})
                                         .contiguous()
                                         .view({-1});
    at::Tensor sequence_block_ptrs = ops::cuda::gather_row_ranges(
        table.block_ptrs,
        range_rows,
        range_columns,
        flat_offsets,
        requests * request_blocks
    );
    at::Tensor sequence_rope_positions = ops::cuda::gather_row_ranges(
        table.block_rope_positions,
        range_rows,
        range_columns,
        flat_offsets,
        requests * request_blocks
    );

    at::Tensor request_rope_positions = table.rope_positions.index_select(0, request_slots);
    const auto page_size = static_cast<std::int64_t>(table.page_size);
    const at::Tensor first_block_rope_positions = at::div(request_rope_positions, page_size, "floor") * page_size;
    const at::Tensor last_block_rope_positions = sequence_rope_positions
                                                     .index_select(
                                                         0,
                                                         (flat_offsets.narrow(0, 1, layouts * requests) - 1)
                                                             .clamp_min(0)
                                                     )
                                                     .view({layouts, requests});
    const at::Tensor later_blocks = at::div(
        last_block_rope_positions - first_block_rope_positions.unsqueeze(0),
        page_size,
        "floor"
    );
    at::Tensor request_block_offsets = (sequence_offsets.narrow(1, 1, requests) - 1 - later_blocks).to(at::kInt);

    const at::Tensor layout_blocks = (sequence_offsets.select(1, requests) - sequence_offsets.select(1, 0))
                                         .to(at::kLong);
    at::Tensor sequence_mass_offsets = prepend_zero_row(
        at::cumsum(layout_blocks.unsqueeze(1) * table.layout_mass_widths, 0)
    );

    return batch{
        .request_token_ids = std::move(request_token_ids),
        .request_mass_weights = std::move(request_mass_weights),
        .request_offsets = std::move(request_offsets),
        .request_history_positions = std::move(request_history_positions),
        .request_rope_positions = std::move(request_rope_positions),
        .request_block_offsets = std::move(request_block_offsets),
        .sequence_block_ptrs = std::move(sequence_block_ptrs),
        .sequence_rope_positions = std::move(sequence_rope_positions),
        .sequence_offsets = std::move(sequence_offsets),
        .sequence_mass_offsets = std::move(sequence_mass_offsets),
    };
}

namespace {

at::Tensor make_logit_offsets(const at::Tensor& logit_row_counts) {
    return at::cat({at::zeros({1}, logit_row_counts.options()), at::cumsum(logit_row_counts, 0, at::kInt)});
}

at::Tensor make_logit_rows(
    const at::Tensor& request_offsets,
    const at::Tensor& logit_offsets,
    const at::Tensor& logit_row_counts,
    std::int64_t max_decode_tokens,
    std::int64_t tokens
) {
    const std::int64_t requests = logit_row_counts.size(0);
    const std::int64_t row_count = std::min(tokens, requests * max_decode_tokens);
    const at::Tensor logit_row_ids = at::arange(row_count, logit_offsets.options());
    const at::Tensor row_requests = at::searchsorted(logit_offsets.narrow(0, 1, requests), logit_row_ids, false, true)
                                        .clamp_max(requests - 1);
    const at::Tensor row_indices = logit_row_ids - logit_offsets.index_select(0, row_requests);
    const at::Tensor first_positions = request_offsets.narrow(0, 1, requests).index_select(0, row_requests) -
        logit_row_counts.index_select(0, row_requests);
    return (first_positions + row_indices).clamp(0, tokens - 1).to(at::kLong);
}

/*!
 * @param draw_counts int64 [max_running_requests], the number of tokens that each request has generated before the
 * step.
 */
sampling_inputs
make_step_sampling_inputs(const step_request_params& params, const at::Tensor& draw_counts, bool filters) {
    return sampling_inputs{
        .temperatures = params.temperatures,
        .top_k = params.top_k,
        .top_p = params.top_p,
        .draws = at::stack({params.seeds, draw_counts}),
        .filters = filters,
    };
}

/*!
 * @brief The draft tokens and draft logits of a step without drafts, which have no columns.
 */
draft_output make_empty_drafts(std::int64_t requests, const pulsarlm::lm_head& head, at::Device device) {
    const auto [first_token_id, last_token_id] = head.vocab_rows();
    return draft_output{
        .draft_tokens = at::zeros({requests, 0}, at::device(device).dtype(at::kLong)),
        .draft_logits = at::zeros({requests, 0, last_token_id - first_token_id}, at::device(device).dtype(at::kFloat)),
    };
}

/*!
 * @brief The input tokens of b with draft token j of each request r that drafts at input token j + 1 of r.
 */
at::Tensor insert_draft_tokens(const batch& b, const at::Tensor& draft_tokens, const at::Tensor& drafts) {
    const std::int64_t requests = draft_tokens.size(0);
    const std::int64_t num_drafts = draft_tokens.size(1);
    const std::int64_t tokens = b.request_token_ids.size(0);
    const at::Tensor offsets = b.request_offsets.to(at::kLong);
    const at::Tensor positions = at::arange(tokens, offsets.options());
    const at::Tensor owners = at::searchsorted(offsets.narrow(0, 1, requests), positions, false, true)
                                  .clamp_max(requests - 1);
    const at::Tensor input_indices = positions - offsets.index_select(0, owners);
    const at::Tensor at_draft = drafts.index_select(0, owners) & input_indices.ge(1) & input_indices.le(num_drafts);
    const at::Tensor draft_cells = owners * num_drafts + (input_indices - 1).clamp(0, num_drafts - 1);
    return at::where(at_draft, draft_tokens.reshape({-1}).index_select(0, draft_cells), b.request_token_ids);
}

void turn_decode_blocks(
    request_table& table,
    const at::Tensor& request_slots,
    const at::Tensor& input_token_counts,
    const at::Tensor& kept_counts,
    std::int64_t max_decode_tokens
) {
    if (table.recurrent_layout_offsets.size(0) == 0) {
        return;
    }
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const at::Tensor counts = input_token_counts.to(at::kLong);
    const at::Tensor shifts = at::where(
        counts <= max_decode_tokens,
        counts - kept_counts.to(at::kLong),
        at::zeros_like(counts)
    );

    const at::Tensor columns = at::arange(max_decode_tokens, counts.options());
    const at::Tensor source_columns = at::remainder(columns.unsqueeze(0) - shifts.unsqueeze(1), max_decode_tokens);

    const at::Tensor row_starts = (request_slots.to(at::kLong) * request_blocks).view({-1, 1, 1});
    const at::Tensor layout_starts = row_starts + table.recurrent_layout_offsets.view({1, -1, 1});
    const at::Tensor sources = (layout_starts + source_columns.unsqueeze(1)).view({-1});
    const at::Tensor destinations = (layout_starts + columns.view({1, 1, -1})).view({-1});
    at::Tensor flat_block_ptrs = table.block_ptrs.view({-1});
    flat_block_ptrs.index_copy_(0, destinations, flat_block_ptrs.index_select(0, sources));
}

void write_draft_hidden_to_table(
    request_table& table,
    const at::Tensor& request_slots,
    const at::Tensor& draft_hidden,
    const at::Tensor& request_offsets,
    const at::Tensor& kept_counts
) {
    const std::int64_t requests = kept_counts.size(0);
    const std::int64_t tokens = draft_hidden.size(0);
    const at::Tensor last_kept_rows = (request_offsets.narrow(0, 0, requests).to(at::kLong) + kept_counts - 1)
                                          .clamp(0, tokens - 1);
    table.draft_hidden.index_copy_(0, request_slots.to(at::kLong), draft_hidden.index_select(0, last_kept_rows));
}

void write_requests_to_table(
    request_table& table,
    const at::Tensor& request_slots,
    const at::Tensor& tokens,
    const at::Tensor& kept_counts
) {
    const at::Tensor request_slot_indices = request_slots.to(at::kLong);
    const at::Tensor kept = kept_counts.to(at::kLong);
    table.tokens.index_copy_(0, request_slot_indices, tokens);
    table.history_positions.index_add_(0, request_slot_indices, kept);
    table.rope_positions.index_add_(0, request_slot_indices, kept);
}

/*!
 * @brief The params of a step in which each request that would read a stop token of the table as its first input
 * token is an entry without a request, which names the scratch request slot and has the input token count 0.
 */
queue_step_params without_stopped_requests(
    const request_table& table,
    const queue_step_params& params,
    const at::Tensor& stop_tokens,
    c10::cuda::CUDAStream stream
) {
    if (stop_tokens.numel() == 0) {
        return params;
    }
    const step_request_params request_slot_params = gather_request_params(table, params.request_slots, stream);
    const at::Tensor history_positions = table.history_positions.index_select(0, params.request_slots);
    const at::Tensor stopped = find_table_token_readers(params, request_slot_params, history_positions) &
        at::isin(table.tokens.index_select(0, params.request_slots), stop_tokens);
    const auto scratch_request_slot = static_cast<std::int32_t>(table.block_counts.size(0) - 1);
    queue_step_params running_params = params;
    running_params.request_slots = at::where(stopped, scratch_request_slot, params.request_slots).to(at::kInt);
    running_params.input_token_counts = at::where(stopped, 0, params.input_token_counts).to(at::kInt);

    const std::int64_t requests = params.request_slots.size(0);
    const std::int64_t tokens = params.prefill_tokens.size(0);
    const at::Tensor planned_offsets = prepend_zero_row(at::cumsum(params.input_token_counts, 0, at::kInt));
    const at::Tensor running_offsets = prepend_zero_row(at::cumsum(running_params.input_token_counts, 0, at::kInt));
    const at::Tensor positions = at::arange(tokens, running_offsets.options());
    const at::Tensor
        position_requests = at::searchsorted(running_offsets.narrow(0, 1, requests), positions, false, true)
                                .clamp_max(requests - 1);
    const at::Tensor planned_positions = planned_offsets.index_select(0, position_requests) + positions -
        running_offsets.index_select(0, position_requests);
    running_params.prefill_tokens = params.prefill_tokens.index_select(0, planned_positions.clamp(0, tokens - 1));
    return running_params;
}

}  // namespace

queue_step_output queue_step(
    request_table& table,
    const queue_step_params& params,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const at::Tensor& stop_tokens,
    std::int64_t num_drafts,
    bool filters,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const queue_step_params queue_params = without_stopped_requests(table, params, stop_tokens, stream);
    const auto max_decode_tokens = static_cast<std::int64_t>(table.max_decode_tokens);
    const std::int64_t tokens = queue_params.prefill_tokens.size(0);
    const std::int64_t requests = queue_params.request_slots.size(0);
    const at::Tensor& request_slots = queue_params.request_slots;
    const at::Tensor& input_token_counts = queue_params.input_token_counts;
    assert(num_drafts >= 0 && num_drafts <= max_decode_tokens - 1);
    assert(num_drafts == 0 || drafter != nullptr);

    const step_request_params request_slot_params = gather_request_params(table, request_slots, stream);
    add_blocks(table, queue_params, stream);
    const at::Tensor dropped_block_counts = remove_passed_sliding_window_blocks(table, queue_params, stream);
    batch b = make_batch(table, queue_params, stream);

    const at::Tensor& history_positions = b.request_history_positions;
    const at::Tensor inside_requests = input_token_counts.gt(0);
    const at::Tensor reads_table_tokens = find_table_token_readers(
        queue_params,
        request_slot_params,
        history_positions
    );
    const at::Tensor drafts = reads_table_tokens & input_token_counts.gt(1);
    const at::Tensor draws = inside_requests &
        (history_positions + input_token_counts.to(at::kLong)).ge(request_slot_params.prefill_end_positions);
    const at::Tensor draw_counts = (history_positions - request_slot_params.prefill_end_positions + 1).clamp_min(0);

    const sampling_inputs sampling = make_step_sampling_inputs(request_slot_params, draw_counts, filters);
    const at::Tensor first_tokens = table.tokens.index_select(0, request_slots);
    const at::Tensor hidden_before = table.draft_hidden.index_select(0, request_slots);
    const at::Tensor max_accepted = (request_slot_params.max_generated_tokens - draw_counts)
                                        .clamp_max(max_decode_tokens)
                                        .to(at::kInt);

    const draft_output drafted = num_drafts > 0
        ? drafter->draft(b, first_tokens, hidden_before, drafts, sampling, num_drafts, stream)
        : make_empty_drafts(requests, head, stream.device());
    if (num_drafts > 0) {
        b.request_token_ids = insert_draft_tokens(b, drafted.draft_tokens, drafts);
    }

    const model_output output = model(b, stream);
    const at::Tensor logit_row_counts = input_token_counts.clamp_max(max_decode_tokens);
    const at::Tensor logit_offsets = make_logit_offsets(logit_row_counts);
    const at::Tensor
        rows = make_logit_rows(b.request_offsets, logit_offsets, logit_row_counts, max_decode_tokens, tokens);
    const at::Tensor logits = head(output.hidden, rows, stream);

    const verification_output verification = verifier(
        verification_inputs{
            .logits = logits,
            .logit_offsets = logit_offsets,
            .draft_tokens = drafted.draft_tokens,
            .draft_logits = drafted.draft_logits,
            .draft_counts = at::where(drafts, num_drafts, 0).to(at::kInt),
            .stop_tokens = stop_tokens,
            .max_accepted = max_accepted,
        },
        sampling,
        stream
    );

    const at::Tensor zero_counts = at::zeros_like(input_token_counts);
    const at::Tensor accepted_counts = at::where(drafts, verification.accepted_count, zero_counts);
    const at::Tensor kept_counts = at::where(reads_table_tokens, accepted_counts + 1, input_token_counts);
    const at::Tensor generated_counts = at::where(draws, accepted_counts + 1, zero_counts);

    accumulate_mass(table, queue_params, b, output, kept_counts, stream);

    at::Tensor generated_tokens = at::cat(
        {drafted.draft_tokens, at::zeros({requests, max_decode_tokens - num_drafts}, drafted.draft_tokens.options())},
        1
    );
    generated_tokens.scatter_(1, accepted_counts.to(at::kLong).unsqueeze(1), verification.next_tokens.unsqueeze(1));

    turn_decode_blocks(table, request_slots, input_token_counts, kept_counts, max_decode_tokens);

    if (drafter != nullptr) {
        drafter->write_keys(b, output.draft_hidden, hidden_before, kept_counts, stream);
    }

    if (table.draft_hidden.size(1) > 0) {
        write_draft_hidden_to_table(table, request_slots, output.draft_hidden, b.request_offsets, kept_counts);
    }
    write_requests_to_table(
        table,
        request_slots,
        at::where(draws, verification.next_tokens, first_tokens),
        kept_counts
    );

    return queue_step_output{
        .generated_tokens = std::move(generated_tokens),
        .generated_counts = generated_counts,
        .dropped_block_counts = dropped_block_counts,
    };
}

}  // namespace pulsarlm::core
