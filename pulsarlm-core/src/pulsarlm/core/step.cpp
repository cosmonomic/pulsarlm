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

at::Tensor make_draft_counts(const step_changes& changes) {
    const at::Tensor& counts = changes.input_token_counts;
    return at::where(changes.reads_table_tokens & (counts >= 1), counts - 1, at::zeros_like(counts));
}

at::Tensor make_kept_page_ends(
    const at::Tensor& history_positions,
    const at::Tensor& input_token_counts,
    const at::Tensor& advanced_counts,
    std::int64_t page_size
) {
    const at::Tensor counts = input_token_counts.to(at::kLong);
    const at::Tensor last_page_ends = (history_positions + counts).div(page_size, "floor") * page_size - 1;
    return (counts > 0) & (last_page_ends >= history_positions) &
        (last_page_ends < history_positions + advanced_counts.to(at::kLong));
}

void order_recurrent_blocks(
    request_table& table,
    const at::Tensor& slots,
    const at::Tensor& history_positions,
    const at::Tensor& input_token_counts,
    const at::Tensor& advanced_counts,
    std::int64_t page_size
) {
    if (table.recurrent_layout_offsets.size(0) == 0) {
        return;
    }
    const std::int64_t draft_slots = table.tokens.size(1);
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    const at::Tensor counts = input_token_counts.to(at::kLong);
    const at::Tensor shifts = at::where(
        counts <= draft_slots,
        counts - advanced_counts.to(at::kLong),
        at::zeros_like(counts)
    );
    const at::Tensor
        kept_page_ends = make_kept_page_ends(history_positions, input_token_counts, advanced_counts, page_size);

    const at::Tensor columns = at::arange(draft_slots + 2, counts.options());
    const at::Tensor rotated_columns = at::remainder(columns.unsqueeze(0) - shifts.unsqueeze(1), draft_slots);
    const at::Tensor head_columns = draft_slots + kept_page_ends.to(at::kLong).unsqueeze(1);
    const at::Tensor source_columns = at::where(
        columns < draft_slots,
        rotated_columns,
        at::where(columns == draft_slots, head_columns, columns)
    );

    const at::Tensor row_starts = (slots.to(at::kLong) * slot_blocks).view({-1, 1, 1});
    const at::Tensor layout_starts = row_starts + table.recurrent_layout_offsets.view({1, -1, 1});
    const at::Tensor sources = (layout_starts + source_columns.unsqueeze(1)).view({-1});
    const at::Tensor destinations = (layout_starts + columns.view({1, 1, -1})).view({-1});
    at::Tensor flat_block_ptrs = table.block_ptrs.view({-1});
    flat_block_ptrs.index_copy_(0, destinations, flat_block_ptrs.index_select(0, sources));
}

void write_drafts_to_table(request_table& table, const at::Tensor& slots, const draft_output& drafts) {
    const std::int64_t num_drafts = drafts.draft_tokens.size(1);
    const at::Tensor slot_indices = slots.to(at::kLong);
    table.tokens.narrow(1, 1, num_drafts).index_copy_(0, slot_indices, drafts.draft_tokens);
    table.draft_logits.narrow(1, 0, num_drafts).index_copy_(0, slot_indices, drafts.draft_logits);
}

void write_requests_to_table(
    request_table& table,
    const at::Tensor& slots,
    const at::Tensor& next_tokens,
    const at::Tensor& draft_counts,
    const at::Tensor& advanced_counts,
    const at::Tensor& generated_counts
) {
    const at::Tensor slot_indices = slots.to(at::kLong);
    const at::Tensor advanced = advanced_counts.to(at::kLong);
    const at::Tensor generated = generated_counts.to(at::kLong);
    table.tokens.select(1, 0).index_copy_(0, slot_indices, next_tokens);
    table.draft_counts.index_copy_(0, slot_indices, draft_counts);
    table.history_positions.index_add_(0, slot_indices, advanced);
    table.rope_positions.index_add_(0, slot_indices, advanced);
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
    std::int64_t page_size,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t draft_slots = table.tokens.size(1);
    const std::int64_t tokens = changes.prefill_tokens.size(0);
    const at::Tensor& slots = changes.request_slot_ids;
    const at::Tensor& input_token_counts = changes.input_token_counts;
    const at::Tensor& reads_table_tokens = changes.reads_table_tokens;
    const at::Tensor& generates = changes.generates;
    assert(num_drafts >= 0 && num_drafts <= draft_slots - 1);
    assert(num_drafts == 0 || drafter != nullptr);
    assert(page_size >= draft_slots);

    apply_step_changes(table, changes, stream);
    const batch b = make_batch(table, changes, stream);
    const model_output output = model(b, stream);

    const at::Tensor logit_row_counts = input_token_counts.clamp_max(draft_slots);
    const at::Tensor logit_offsets = make_logit_offsets(logit_row_counts);
    const at::Tensor rows = make_logit_rows(b.request_offsets, logit_offsets, logit_row_counts, draft_slots, tokens);
    const at::Tensor logits = head(output.hidden, rows, stream);

    const at::Tensor draft_tokens = table.tokens.index_select(0, slots).narrow(1, 1, draft_slots - 1);
    const sampling_inputs sampling = gather_sampling_inputs(table, slots, filters);
    const verification_output verification = verifier(
        verification_inputs{
            .logits = logits,
            .logit_offsets = logit_offsets,
            .draft_tokens = draft_tokens,
            .draft_logits = table.draft_logits.index_select(0, slots),
            .draft_counts = make_draft_counts(changes),
            .stop_tokens = stop_tokens,
            .max_accepted = table.remaining_tokens.index_select(0, slots).clamp_max(draft_slots).to(at::kInt),
        },
        sampling,
        stream
    );

    const at::Tensor zero_counts = at::zeros_like(input_token_counts);
    const at::Tensor next_tokens = at::where(generates, verification.next_tokens, changes.next_prefill_tokens);
    const at::Tensor accepted_counts = at::where(reads_table_tokens, verification.accepted_count, zero_counts);
    const at::Tensor generated_counts = at::where(generates, accepted_counts + 1, zero_counts);
    const at::Tensor advanced_counts = at::where(reads_table_tokens, accepted_counts + 1, input_token_counts);

    at::Tensor generated_tokens = at::cat(
        {draft_tokens, at::zeros({draft_tokens.size(0), 1}, draft_tokens.options())},
        1
    );
    generated_tokens.scatter_(1, accepted_counts.to(at::kLong).unsqueeze(1), next_tokens.unsqueeze(1));

    order_recurrent_blocks(table, slots, b.request_history_positions, input_token_counts, advanced_counts, page_size);

    if (num_drafts > 0) {
        const draft_output drafts = (*drafter)(
            b,
            draft_inputs{
                .draft_hidden = output.draft_hidden,
                .next_tokens = next_tokens,
                .accepted_count = (advanced_counts - 1).clamp_min(0).to(at::kInt),
                .reads_hidden_state_block = changes.reads_hidden_state_block,
            },
            sampling,
            num_drafts,
            stream
        );
        write_drafts_to_table(table, slots, drafts);
    }

    const at::Tensor draft_counts = at::where(generates, num_drafts, 0).to(at::kInt);
    write_requests_to_table(table, slots, next_tokens, draft_counts, advanced_counts, generated_counts);

    return step_output{
        .generated_tokens = std::move(generated_tokens),
        .generated_counts = generated_counts,
    };
}

}  // namespace pulsarlm::core
