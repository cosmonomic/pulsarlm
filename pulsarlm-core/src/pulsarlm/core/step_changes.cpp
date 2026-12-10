#include "pulsarlm/core/step_changes.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
#include <cstdint>
#include <utility>
#include <variant>

namespace pulsarlm::core {

namespace {

at::Tensor make_zero_buffer(std::int64_t bytes, at::Device device) {
    if (device.is_cpu()) {
        return at::zeros({bytes}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    }
    return at::zeros({bytes}, at::device(device).dtype(at::kByte));
}

}  // namespace

void apply_step_changes(request_table& table, const step_changes& changes, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t scratch_row = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    at::Tensor block_ptrs = table.block_ptrs.view({-1});
    at::Tensor block_rope_positions = table.block_rope_positions.view({-1});
    at::Tensor block_counts = table.block_counts.view({-1});

    const at::Tensor appended_slots = changes.appended_block_slots.to(at::kLong);
    const at::Tensor appended_layouts = changes.appended_block_layouts.to(at::kLong);
    const at::Tensor count_indices = appended_slots * layouts + appended_layouts;
    const at::Tensor appended_columns = table.layout_offsets.index_select(0, appended_layouts) +
        block_counts.index_select(0, count_indices) + changes.appended_block_offsets;
    const at::Tensor appended_cells = appended_slots * slot_blocks + appended_columns;
    block_ptrs.scatter_(0, appended_cells, changes.appended_block_ptrs);
    block_rope_positions.scatter_(0, appended_cells, changes.appended_block_rope_positions);
    block_counts.scatter_add_(0, count_indices, at::ones_like(changes.appended_block_slots));

    const at::Tensor replaced_cells = changes.replaced_block_slots.to(at::kLong) * slot_blocks +
        changes.replaced_block_indices;
    block_ptrs.scatter_(0, replaced_cells, changes.replaced_block_ptrs);

    table.block_counts[scratch_row].zero_();
}

step_changes make_step_changes(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t size_bucket,
    at::Device device
) {
    assert(shape.page_size >= 1);
    assert(shape.max_running_requests >= 1);

    std::size_t recurrent_state_layouts = 0;
    for (const block_descriptor& descriptor : descriptors) {
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            recurrent_state_layouts++;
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

    const std::int64_t used_bytes = 8 * (prefill_token_count + requests + appended_blocks + replaced_blocks) +
        4 * (3 * requests + 4 * appended_blocks + 2 * replaced_blocks) + 3 * requests;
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
    at::Tensor next_prefill_tokens = take_part(requests, at::kLong);
    at::Tensor appended_block_ptrs = take_part(appended_blocks, at::kLong);
    at::Tensor replaced_block_ptrs = take_part(replaced_blocks, at::kLong);
    at::Tensor request_slot_ids = take_part(requests, at::kInt);
    at::Tensor input_token_counts = take_part(requests, at::kInt);
    at::Tensor written_block_counts = take_part(requests, at::kInt);
    at::Tensor appended_block_slots = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_layouts = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_offsets = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_rope_positions = take_part(appended_blocks, at::kInt);
    at::Tensor replaced_block_slots = take_part(replaced_blocks, at::kInt);
    at::Tensor replaced_block_indices = take_part(replaced_blocks, at::kInt);
    at::Tensor reads_table_tokens = take_part(requests, at::kBool);
    at::Tensor generates = take_part(requests, at::kBool);
    at::Tensor reads_hidden_state_block = take_part(requests, at::kBool);
    assert(end == used_bytes);

    return step_changes{
        .buffer = std::move(buffer),
        .request_slot_ids = std::move(request_slot_ids),
        .input_token_counts = std::move(input_token_counts),
        .reads_table_tokens = std::move(reads_table_tokens),
        .generates = std::move(generates),
        .reads_hidden_state_block = std::move(reads_hidden_state_block),
        .prefill_tokens = std::move(prefill_tokens),
        .next_prefill_tokens = std::move(next_prefill_tokens),
        .written_block_counts = std::move(written_block_counts),
        .appended_block_slots = std::move(appended_block_slots),
        .appended_block_layouts = std::move(appended_block_layouts),
        .appended_block_offsets = std::move(appended_block_offsets),
        .appended_block_ptrs = std::move(appended_block_ptrs),
        .appended_block_rope_positions = std::move(appended_block_rope_positions),
        .replaced_block_slots = std::move(replaced_block_slots),
        .replaced_block_indices = std::move(replaced_block_indices),
        .replaced_block_ptrs = std::move(replaced_block_ptrs),
    };
}

}  // namespace pulsarlm::core
