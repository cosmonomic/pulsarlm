#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/step_batch.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cassert>
#include <utility>

namespace pulsarlm::core {

namespace {

at::Tensor make_logit_offsets(const at::Tensor& logit_row_counts) {
    return at::cat({at::zeros({1}, logit_row_counts.options()), at::cumsum(logit_row_counts, 0, at::kInt)});
}

at::Tensor make_logit_rows(
    const at::Tensor& request_offsets,
    const at::Tensor& logit_offsets,
    const at::Tensor& logit_row_counts,
    std::int64_t draft_slots,
    std::int64_t tokens
) {
    const std::int64_t requests = logit_row_counts.size(0);
    const std::int64_t row_count = std::min(tokens, requests * draft_slots);
    const at::Tensor logit_row_ids = at::arange(row_count, logit_offsets.options());
    const at::Tensor row_requests = at::searchsorted(logit_offsets.narrow(0, 1, requests), logit_row_ids, false, true)
                                        .clamp_max(requests - 1);
    const at::Tensor row_indices = logit_row_ids - logit_offsets.index_select(0, row_requests);
    const at::Tensor first_positions = request_offsets.narrow(0, 1, requests).index_select(0, row_requests) -
        logit_row_counts.index_select(0, row_requests);
    return (first_positions + row_indices).clamp(0, tokens - 1).to(at::kLong);
}

sampling_inputs gather_sampling_inputs(const request_table& table, const at::Tensor& slots, bool filters) {
    return sampling_inputs{
        .temperatures = table.temperatures.index_select(0, slots),
        .top_k = table.top_k.index_select(0, slots),
        .top_p = table.top_p.index_select(0, slots),
        .draws = at::stack({table.seeds.index_select(0, slots), table.draw_counts.index_select(0, slots)}),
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

void turn_draft_slots(
    request_table& table,
    const at::Tensor& slots,
    const at::Tensor& input_token_counts,
    const at::Tensor& kept_counts,
    std::int64_t draft_slots
) {
    if (table.recurrent_layout_offsets.size(0) == 0) {
        return;
    }
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    const at::Tensor counts = input_token_counts.to(at::kLong);
    const at::Tensor shifts = at::where(
        counts <= draft_slots,
        counts - kept_counts.to(at::kLong),
        at::zeros_like(counts)
    );

    const at::Tensor columns = at::arange(draft_slots, counts.options());
    const at::Tensor source_columns = at::remainder(columns.unsqueeze(0) - shifts.unsqueeze(1), draft_slots);

    const at::Tensor row_starts = (slots.to(at::kLong) * slot_blocks).view({-1, 1, 1});
    const at::Tensor layout_starts = row_starts + table.recurrent_layout_offsets.view({1, -1, 1});
    const at::Tensor sources = (layout_starts + source_columns.unsqueeze(1)).view({-1});
    const at::Tensor destinations = (layout_starts + columns.view({1, 1, -1})).view({-1});
    at::Tensor flat_block_ptrs = table.block_ptrs.view({-1});
    flat_block_ptrs.index_copy_(0, destinations, flat_block_ptrs.index_select(0, sources));
}

void write_draft_hidden_to_table(
    request_table& table,
    const at::Tensor& slots,
    const at::Tensor& draft_hidden,
    const at::Tensor& request_offsets,
    const at::Tensor& kept_counts
) {
    const std::int64_t requests = kept_counts.size(0);
    const std::int64_t tokens = draft_hidden.size(0);
    const at::Tensor last_kept_rows = (request_offsets.narrow(0, 0, requests).to(at::kLong) + kept_counts - 1)
                                          .clamp(0, tokens - 1);
    table.draft_hidden.index_copy_(0, slots.to(at::kLong), draft_hidden.index_select(0, last_kept_rows));
}

void write_requests_to_table(
    request_table& table,
    const at::Tensor& slots,
    const at::Tensor& tokens,
    const at::Tensor& kept_counts,
    const at::Tensor& generated_counts
) {
    const at::Tensor slot_indices = slots.to(at::kLong);
    const at::Tensor kept = kept_counts.to(at::kLong);
    const at::Tensor generated = generated_counts.to(at::kLong);
    table.tokens.index_copy_(0, slot_indices, tokens);
    table.history_positions.index_add_(0, slot_indices, kept);
    table.rope_positions.index_add_(0, slot_indices, kept);
    table.draw_counts.index_add_(0, slot_indices, generated);
    table.remaining_tokens.index_add_(0, slot_indices, -generated);
}

}  // namespace

step_output queue_step(
    request_table& table,
    const step_changes& changes,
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
    const auto draft_slots = static_cast<std::int64_t>(table.draft_slots);
    const std::int64_t tokens = changes.prefill_tokens.size(0);
    const std::int64_t requests = changes.request_slot_ids.size(0);
    const at::Tensor& slots = changes.request_slot_ids;
    const at::Tensor& input_token_counts = changes.input_token_counts;
    assert(num_drafts >= 0 && num_drafts <= draft_slots - 1);
    assert(num_drafts == 0 || drafter != nullptr);

    apply_step_changes(table, changes, stream);
    batch b = make_batch(table, changes, stream);

    const sampling_inputs sampling = gather_sampling_inputs(table, slots, filters);
    const at::Tensor first_tokens = table.tokens.index_select(0, slots);
    const at::Tensor hidden_before = table.draft_hidden.index_select(0, slots);
    const at::Tensor max_accepted = table.remaining_tokens.index_select(0, slots).clamp_max(draft_slots).to(at::kInt);

    const draft_output drafted = num_drafts > 0
        ? drafter->draft(b, first_tokens, hidden_before, changes.drafts, sampling, num_drafts, stream)
        : make_empty_drafts(requests, head, stream.device());
    if (num_drafts > 0) {
        b.request_token_ids = insert_draft_tokens(b, drafted.draft_tokens, changes.drafts);
    }

    const model_output output = model(b, stream);
    const at::Tensor logit_row_counts = input_token_counts.clamp_max(draft_slots);
    const at::Tensor logit_offsets = make_logit_offsets(logit_row_counts);
    const at::Tensor rows = make_logit_rows(b.request_offsets, logit_offsets, logit_row_counts, draft_slots, tokens);
    const at::Tensor logits = head(output.hidden, rows, stream);

    const verification_output verification = verifier(
        verification_inputs{
            .logits = logits,
            .logit_offsets = logit_offsets,
            .draft_tokens = drafted.draft_tokens,
            .draft_logits = drafted.draft_logits,
            .draft_counts = at::where(changes.drafts, num_drafts, 0).to(at::kInt),
            .stop_tokens = stop_tokens,
            .max_accepted = max_accepted,
        },
        sampling,
        stream
    );

    const at::Tensor zero_counts = at::zeros_like(input_token_counts);
    const at::Tensor accepted_counts = at::where(changes.drafts, verification.accepted_count, zero_counts);
    const at::Tensor kept_counts = at::where(changes.reads_table_tokens, accepted_counts + 1, input_token_counts);
    const at::Tensor generated_counts = at::where(changes.generates, accepted_counts + 1, zero_counts);

    at::Tensor generated_tokens = at::cat(
        {drafted.draft_tokens, at::zeros({requests, draft_slots - num_drafts}, drafted.draft_tokens.options())},
        1
    );
    generated_tokens.scatter_(1, accepted_counts.to(at::kLong).unsqueeze(1), verification.next_tokens.unsqueeze(1));

    turn_draft_slots(table, slots, input_token_counts, kept_counts, draft_slots);

    if (drafter != nullptr) {
        drafter->write_keys(b, output.draft_hidden, hidden_before, kept_counts, stream);
    }

    if (table.draft_hidden.size(1) > 0) {
        write_draft_hidden_to_table(table, slots, output.draft_hidden, b.request_offsets, kept_counts);
    }
    write_requests_to_table(
        table,
        slots,
        at::where(changes.generates, verification.next_tokens, first_tokens),
        kept_counts,
        generated_counts
    );

    return step_output{
        .generated_tokens = std::move(generated_tokens),
        .generated_counts = generated_counts,
    };
}

}  // namespace pulsarlm::core
