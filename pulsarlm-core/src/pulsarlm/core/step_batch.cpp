#include "pulsarlm/core/step_batch.hpp"

#include "pulsarlm/ops/cuda/row_ranges.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace pulsarlm::core {

namespace {

at::Tensor prepend_zero_row(const at::Tensor& running_sum) {
    std::vector<std::int64_t> zero_row_shape = running_sum.sizes().vec();
    zero_row_shape[0] = 1;
    return at::cat({at::zeros(zero_row_shape, running_sum.options()), running_sum});
}

}  // namespace

batch make_batch(const request_table& table, const step_changes& changes, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    const std::int64_t draft_slots = table.tokens.size(1);
    const std::int64_t tokens = changes.prefill_tokens.size(0);
    const at::Tensor& slots = changes.request_slot_ids;

    at::Tensor request_offsets = prepend_zero_row(at::cumsum(changes.input_token_counts, 0, at::kInt));

    const at::Tensor positions = at::arange(tokens, request_offsets.options());
    const at::Tensor token_requests = at::searchsorted(request_offsets.narrow(0, 1, requests), positions, false, true)
                                          .clamp_max(requests - 1);
    const at::Tensor token_indices = positions - request_offsets.index_select(0, token_requests);
    const at::Tensor table_token_cells = slots.index_select(0, token_requests).to(at::kLong) * draft_slots +
        token_indices.clamp(0, draft_slots - 1);
    at::Tensor request_token_ids = at::where(
        changes.reads_table_tokens.index_select(0, token_requests),
        table.tokens.view({-1}).index_select(0, table_token_cells),
        changes.prefill_tokens
    );

    const at::Tensor counts = table.block_counts.index_select(0, slots).t();
    const at::Tensor flat_offsets = prepend_zero_row(at::cumsum(counts.reshape({-1}), 0, at::kInt));
    at::Tensor sequence_offsets = flat_offsets.unfold(0, requests + 1, requests).contiguous();

    const at::Tensor range_rows = slots.unsqueeze(0).expand({layouts, requests}).contiguous().view({-1});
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
        requests * slot_blocks
    );
    at::Tensor sequence_rope_positions = ops::cuda::gather_row_ranges(
        table.block_rope_positions,
        range_rows,
        range_columns,
        flat_offsets,
        requests * slot_blocks
    );

    at::Tensor request_block_offsets = sequence_offsets.narrow(1, 1, requests) -
        changes.written_block_counts.unsqueeze(0);

    const at::Tensor layout_blocks = (sequence_offsets.select(1, requests) - sequence_offsets.select(1, 0))
                                         .to(at::kLong);
    at::Tensor sequence_mass_offsets = prepend_zero_row(
        at::cumsum(layout_blocks.unsqueeze(1) * table.layout_mass_widths, 0)
    );

    return batch{
        .request_token_ids = std::move(request_token_ids),
        .request_mass_weights = at::zeros({tokens}, at::device(stream.device()).dtype(at::kFloat)),
        .request_offsets = std::move(request_offsets),
        .request_history_positions = table.history_positions.index_select(0, slots),
        .request_rope_positions = table.rope_positions.index_select(0, slots),
        .request_block_offsets = std::move(request_block_offsets),
        .sequence_block_ptrs = std::move(sequence_block_ptrs),
        .sequence_rope_positions = std::move(sequence_rope_positions),
        .sequence_offsets = std::move(sequence_offsets),
        .sequence_mass_offsets = std::move(sequence_mass_offsets),
    };
}

}  // namespace pulsarlm::core
