#include "pulsarlm/core/step_changes.hpp"

#include <ATen/ATen.h>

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
        4 * (3 * requests + 4 * appended_blocks + 2 * replaced_blocks) + 2 * requests;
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
    assert(end == used_bytes);

    return step_changes{
        .buffer = std::move(buffer),
        .request_slot_ids = std::move(request_slot_ids),
        .input_token_counts = std::move(input_token_counts),
        .reads_table_tokens = std::move(reads_table_tokens),
        .generates = std::move(generates),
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
