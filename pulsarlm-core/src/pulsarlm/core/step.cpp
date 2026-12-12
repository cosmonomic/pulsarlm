#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/eviction.hpp"
#include "pulsarlm/core/mass.hpp"

#include "pulsarlm/ops/cuda/row_ranges.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core {

namespace {

at::Tensor make_zero_buffer(std::int64_t bytes, at::Device device) {
    if (device.is_cpu()) {
        return at::zeros({bytes}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    }
    return at::zeros({bytes}, at::device(device).dtype(at::kByte));
}

/*!
 * @brief Removes the first change.dropped_block_counts[r, w] blocks of the list of sliding window layout w of each
 * request r of the step, and moves the remaining blocks of the list to its front.
 */
void remove_dropped_blocks(request_table& table, const step_change& change) {
    if (change.dropped_block_counts.size(1) == 0) {
        return;
    }
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const at::Tensor request_slots = change.request_slots.to(at::kLong);
    const at::Tensor dropped_counts = change.dropped_block_counts.to(at::kLong);
    const at::Tensor& window_layouts = table.sliding_window_layouts;
    const at::Tensor list_starts = table.layout_offsets.index_select(0, window_layouts).to(at::kLong);
    const at::Tensor
        counts = table.block_counts.index_select(0, request_slots).index_select(1, window_layouts).to(at::kLong);
    const at::Tensor kept_ends = list_starts.unsqueeze(0) + counts - dropped_counts;

    const at::Tensor columns = at::arange(request_blocks, request_slots.options());
    const at::Tensor moved = columns.view({1, 1, -1}).ge(list_starts.view({1, -1, 1})) &
        columns.view({1, 1, -1}).lt(kept_ends.unsqueeze(2));
    const at::Tensor source_columns = columns.unsqueeze(0) + (moved * dropped_counts.unsqueeze(2)).sum(1);
    table.block_ptrs
        .index_copy_(0, request_slots, table.block_ptrs.index_select(0, request_slots).gather(1, source_columns));
    table.block_rope_positions.index_copy_(
        0,
        request_slots,
        table.block_rope_positions.index_select(0, request_slots).gather(1, source_columns)
    );

    const at::Tensor count_indices = request_slots.unsqueeze(1) * layouts + window_layouts.unsqueeze(0);
    table.block_counts.view({-1}).scatter_add_(0, count_indices.view({-1}), -change.dropped_block_counts.reshape({-1}));
}

}  // namespace

void apply_step_change(request_table& table, const step_change& change, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t scratch_request_slot = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    at::Tensor block_ptrs = table.block_ptrs.view({-1});
    at::Tensor block_rope_positions = table.block_rope_positions.view({-1});
    at::Tensor block_counts = table.block_counts.view({-1});

    const at::Tensor appended_request_slots = change.appended_block_request_slots.to(at::kLong);
    const at::Tensor appended_layouts = change.appended_block_layouts.to(at::kLong);
    const at::Tensor count_indices = appended_request_slots * layouts + appended_layouts;
    const at::Tensor list_starts = appended_request_slots * request_blocks +
        table.layout_offsets.index_select(0, appended_layouts);
    // The RoPE positions of the appended blocks come from the lists before the removal of the dropped blocks, because
    // a removal that empties a list leaves no last block to continue from.
    const at::Tensor counts_before_removal = block_counts.index_select(0, count_indices);
    const at::Tensor last_rope_positions = block_rope_positions.index_select(
        0,
        list_starts + (counts_before_removal - 1).clamp_min(0)
    );
    const auto page_size = static_cast<std::int64_t>(table.page_size);
    const at::Tensor appended_rope_positions = at::where(
        counts_before_removal.gt(0),
        last_rope_positions + (change.appended_block_offsets + 1) * page_size,
        change.appended_block_offsets * page_size
    );

    remove_dropped_blocks(table, change);

    const at::Tensor counts_before = block_counts.index_select(0, count_indices);
    const at::Tensor appended_cells = list_starts + counts_before + change.appended_block_offsets;
    block_ptrs.scatter_(0, appended_cells, change.appended_block_ptrs);
    block_rope_positions.scatter_(0, appended_cells, appended_rope_positions.to(at::kInt));
    block_counts.scatter_add_(0, count_indices, at::ones_like(change.appended_block_request_slots));

    const at::Tensor replaced_cells = change.replaced_block_request_slots.to(at::kLong) * request_blocks +
        change.replaced_block_indices;
    block_ptrs.scatter_(0, replaced_cells, change.replaced_block_ptrs);

    table.block_counts[scratch_request_slot].zero_();
}

step_change make_step_change(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t size_bucket,
    at::Device device
) {
    assert(shape.page_size >= 1);
    assert(shape.max_running_requests >= 1);

    std::size_t recurrent_state_layouts = 0;
    std::size_t sliding_window_layouts = 0;
    for (const block_descriptor& descriptor : descriptors) {
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            recurrent_state_layouts++;
        }
        if (std::holds_alternative<sliding_window_block_descriptor>(descriptor)) {
            sliding_window_layouts++;
        }
    }
    const std::size_t paged_layouts = descriptors.size() - recurrent_state_layouts;
    const std::size_t bucket_pages = (size_bucket + shape.page_size - 1) / shape.page_size;

    const std::int64_t requests = static_cast<std::int64_t>(shape.max_running_requests);
    const std::int64_t prefill_token_count = static_cast<std::int64_t>(size_bucket);
    const std::int64_t appended_blocks = static_cast<std::int64_t>(
        paged_layouts * (bucket_pages + shape.max_running_requests)
    );
    const std::int64_t replaced_blocks = static_cast<std::int64_t>(
        2 * recurrent_state_layouts * shape.max_running_requests
    );
    const auto window_layouts = static_cast<std::int64_t>(sliding_window_layouts);

    const std::int64_t used_bytes = 8 * (prefill_token_count + appended_blocks + replaced_blocks) +
        4 * (3 * requests + 3 * appended_blocks + 2 * replaced_blocks + requests * window_layouts);
    const std::int64_t buffer_bytes = (used_bytes + 15) / 16 * 16;
    at::Tensor buffer = make_zero_buffer(buffer_bytes, device);

    std::int64_t end = 0;
    const auto take_part = [&buffer, &end](std::int64_t elements, at::ScalarType dtype) {
        const std::int64_t bytes = elements * static_cast<std::int64_t>(at::elementSize(dtype));
        at::Tensor part = buffer.narrow(0, end, bytes).view(dtype);
        end += bytes;
        return part;
    };

    at::Tensor prefill_tokens = take_part(prefill_token_count, at::kLong);
    at::Tensor appended_block_ptrs = take_part(appended_blocks, at::kLong);
    at::Tensor replaced_block_ptrs = take_part(replaced_blocks, at::kLong);
    at::Tensor request_slots = take_part(requests, at::kInt);
    at::Tensor input_token_counts = take_part(requests, at::kInt);
    at::Tensor written_block_counts = take_part(requests, at::kInt);
    at::Tensor appended_block_request_slots = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_layouts = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_offsets = take_part(appended_blocks, at::kInt);
    at::Tensor replaced_block_request_slots = take_part(replaced_blocks, at::kInt);
    at::Tensor replaced_block_indices = take_part(replaced_blocks, at::kInt);
    at::Tensor dropped_block_counts = take_part(requests * window_layouts, at::kInt).view({requests, window_layouts});
    assert(end == used_bytes);

    return step_change{
        .buffer = std::move(buffer),
        .request_slots = std::move(request_slots),
        .input_token_counts = std::move(input_token_counts),
        .prefill_tokens = std::move(prefill_tokens),
        .written_block_counts = std::move(written_block_counts),
        .appended_block_request_slots = std::move(appended_block_request_slots),
        .appended_block_layouts = std::move(appended_block_layouts),
        .appended_block_offsets = std::move(appended_block_offsets),
        .appended_block_ptrs = std::move(appended_block_ptrs),
        .replaced_block_request_slots = std::move(replaced_block_request_slots),
        .replaced_block_indices = std::move(replaced_block_indices),
        .replaced_block_ptrs = std::move(replaced_block_ptrs),
        .dropped_block_counts = std::move(dropped_block_counts),
    };
}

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
    const step_change& change,
    const step_request_params& params,
    const at::Tensor& history_positions
) {
    return change.input_token_counts.gt(0) & history_positions.ge(params.prefill_end_positions);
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
    const at::Tensor measured = inside_requests &
        params.threshold_quantiles.index_select(0, token_requests).gt(-std::numeric_limits<double>::infinity()) &
        (first_positions + token_indices).ge(window_starts);

    const at::Tensor decays = params.attention_mass_decays.index_select(0, token_requests);
    const at::Tensor later_tokens = (token_input_counts - 1 - token_indices).to(at::kDouble);
    const at::Tensor prefill_weights = decays * at::pow(1.0 - decays, later_tokens);
    const at::Tensor weights = at::where(reads_table_tokens, at::ones_like(prefill_weights), prefill_weights);
    return at::where(measured, weights, at::zeros_like(weights)).to(at::kFloat);
}

}  // namespace

batch make_batch(const request_table& table, const step_change& change, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t tokens = change.prefill_tokens.size(0);
    const at::Tensor& request_slots = change.request_slots;

    at::Tensor request_offsets = prepend_zero_row(at::cumsum(change.input_token_counts, 0, at::kInt));

    const at::Tensor positions = at::arange(tokens, request_offsets.options());
    const at::Tensor token_requests = at::searchsorted(request_offsets.narrow(0, 1, requests), positions, false, true)
                                          .clamp_max(requests - 1);
    const at::Tensor token_indices = positions - request_offsets.index_select(0, token_requests);
    const at::Tensor table_tokens = table.tokens.index_select(0, request_slots).index_select(0, token_requests);
    const step_request_params params = gather_request_params(table, request_slots, stream);
    at::Tensor request_history_positions = table.history_positions.index_select(0, request_slots);
    const at::Tensor reads_table_tokens = find_table_token_readers(change, params, request_history_positions)
                                              .index_select(0, token_requests);
    at::Tensor request_token_ids = at::where(
        reads_table_tokens,
        at::where(token_indices.eq(0), table_tokens, at::zeros_like(table_tokens)),
        change.prefill_tokens
    );

    at::Tensor request_mass_weights = make_mass_weights(
        params,
        request_history_positions,
        token_requests,
        token_indices,
        change.input_token_counts.index_select(0, token_requests),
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

    at::Tensor request_block_offsets = sequence_offsets.narrow(1, 1, requests) -
        change.written_block_counts.unsqueeze(0);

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
        .request_rope_positions = table.rope_positions.index_select(0, request_slots),
        .request_block_offsets = std::move(request_block_offsets),
        .sequence_block_ptrs = std::move(sequence_block_ptrs),
        .sequence_rope_positions = std::move(sequence_rope_positions),
        .sequence_offsets = std::move(sequence_offsets),
        .sequence_mass_offsets = std::move(sequence_mass_offsets),
    };
}

step_output make_host_step_output(const engine_shape& shape) {
    const auto requests = static_cast<std::int64_t>(shape.max_running_requests);
    const auto max_decode_tokens = static_cast<std::int64_t>(shape.max_decode_tokens);
    return step_output{
        .generated_tokens = at::zeros(
            {requests, max_decode_tokens},
            at::TensorOptions().dtype(at::kLong).pinned_memory(true)
        ),
        .generated_counts = at::zeros({requests}, at::TensorOptions().dtype(at::kInt).pinned_memory(true)),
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
 * @brief The request slots of the requests of a step whose cycle ends with the step, in the order of the requests,
 * followed by the scratch request slot, as queue_step describes it.
 *
 * @param history_positions int64 [max_running_requests], the history position of each request before the step.
 * @param evicting_requests The number of request slots of the result.
 */
at::Tensor find_evicting_request_slots(
    const step_change& change,
    const step_request_params& params,
    const at::Tensor& history_positions,
    std::int64_t evicting_requests,
    std::int32_t scratch_request_slot
) {
    const at::Tensor end_positions = history_positions + change.input_token_counts.to(at::kLong);
    const at::Tensor evicts = params.threshold_quantiles.gt(-std::numeric_limits<double>::infinity()) |
        params.capacity_pages.gt(0);
    const at::Tensor evicting = change.input_token_counts.gt(0) & evicts &
        at::remainder(end_positions, params.cycle_tokens).eq(0);
    const at::Tensor destinations = at::where(
        evicting,
        (at::cumsum(evicting, 0, at::kLong) - 1).clamp_max(evicting_requests),
        evicting_requests
    );
    at::Tensor request_slots = at::full({evicting_requests + 1}, scratch_request_slot, change.request_slots.options());
    request_slots.scatter_(0, destinations, change.request_slots);
    return request_slots.narrow(0, 0, evicting_requests);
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

void turn_step_blocks(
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

}  // namespace

step_output queue_step(
    request_table& table,
    const step_change& change,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const communicator& comm,
    const at::Tensor& stop_tokens,
    std::int64_t num_drafts,
    std::size_t max_evicting_requests,
    bool filters,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto max_decode_tokens = static_cast<std::int64_t>(table.max_decode_tokens);
    const std::int64_t tokens = change.prefill_tokens.size(0);
    const std::int64_t requests = change.request_slots.size(0);
    const at::Tensor& request_slots = change.request_slots;
    const at::Tensor& input_token_counts = change.input_token_counts;
    assert(num_drafts >= 0 && num_drafts <= max_decode_tokens - 1);
    assert(num_drafts == 0 || drafter != nullptr);

    const step_request_params params = gather_request_params(table, request_slots, stream);
    apply_step_change(table, change, stream);
    batch b = make_batch(table, change, stream);

    const at::Tensor& history_positions = b.request_history_positions;
    const at::Tensor inside_requests = input_token_counts.gt(0);
    const at::Tensor reads_table_tokens = find_table_token_readers(change, params, history_positions);
    const at::Tensor drafts = reads_table_tokens & input_token_counts.gt(1);
    const at::Tensor draws = inside_requests &
        (history_positions + input_token_counts.to(at::kLong)).ge(params.prefill_end_positions);
    const at::Tensor draw_counts = (history_positions - params.prefill_end_positions + 1).clamp_min(0);
    const at::Tensor evicting_request_slots = find_evicting_request_slots(
        change,
        params,
        history_positions,
        static_cast<std::int64_t>(max_evicting_requests),
        static_cast<std::int32_t>(table.block_counts.size(0) - 1)
    );

    const sampling_inputs sampling = make_step_sampling_inputs(params, draw_counts, filters);
    const at::Tensor first_tokens = table.tokens.index_select(0, request_slots);
    const at::Tensor hidden_before = table.draft_hidden.index_select(0, request_slots);
    const at::Tensor
        max_accepted = (params.max_generated_tokens - draw_counts).clamp_max(max_decode_tokens).to(at::kInt);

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

    accumulate_mass(table, change, b, output, kept_counts, stream);

    at::Tensor generated_tokens = at::cat(
        {drafted.draft_tokens, at::zeros({requests, max_decode_tokens - num_drafts}, drafted.draft_tokens.options())},
        1
    );
    generated_tokens.scatter_(1, accepted_counts.to(at::kLong).unsqueeze(1), verification.next_tokens.unsqueeze(1));

    turn_step_blocks(table, request_slots, input_token_counts, kept_counts, max_decode_tokens);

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
    evict_pages(table, evicting_request_slots, comm, stream);

    return step_output{
        .generated_tokens = std::move(generated_tokens),
        .generated_counts = generated_counts,
    };
}

}  // namespace pulsarlm::core
