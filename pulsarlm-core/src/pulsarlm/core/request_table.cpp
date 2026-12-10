#include "pulsarlm/core/request_table.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <variant>
#include <vector>

namespace pulsarlm::core {

std::size_t layout_block_capacity(const block_descriptor& descriptor, const engine_shape& shape) {
    assert(shape.page_size >= 1);
    const std::size_t context_pages = (shape.max_context_window + shape.page_size - 1) / shape.page_size;
    return std::visit(
        [&](const auto& kind) -> std::size_t {
            using kind_type = std::decay_t<decltype(kind)>;
            if constexpr (std::is_same_v<kind_type, sliding_window_block_descriptor>) {
                const std::size_t window_pages = (kind.window + shape.page_size - 1) / shape.page_size;
                return std::min(context_pages, window_pages + 1);
            } else if constexpr (std::is_same_v<kind_type, recurrent_state_block_descriptor>) {
                return shape.draft_slots + 2;
            } else {
                return context_pages;
            }
        },
        descriptor
    );
}

request_table make_request_table(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t vocabulary_rows,
    at::ScalarType logits_dtype,
    at::Device device
) {
    assert(shape.draft_slots >= 1);
    assert(shape.max_running_requests >= 1);
    assert(check_block_descriptors(descriptors));

    std::vector<std::int32_t> layout_offsets{0};
    for (const block_descriptor& descriptor : descriptors) {
        const std::size_t capacity = layout_block_capacity(descriptor, shape);
        layout_offsets.push_back(layout_offsets.back() + static_cast<std::int32_t>(capacity));
    }

    const std::int64_t slots = static_cast<std::int64_t>(shape.max_running_requests);
    const std::int64_t slot_blocks = layout_offsets.back();
    const std::int64_t layouts = static_cast<std::int64_t>(descriptors.size());
    const std::int64_t draft_slots = static_cast<std::int64_t>(shape.draft_slots);
    const std::int64_t rows = static_cast<std::int64_t>(vocabulary_rows);
    const at::TensorOptions options = at::device(device);

    return request_table{
        .block_ptrs = at::zeros({slots, slot_blocks}, options.dtype(at::kLong)),
        .block_rope_positions = at::zeros({slots, slot_blocks}, options.dtype(at::kInt)),
        .block_counts = at::zeros({slots, layouts}, options.dtype(at::kInt)),
        .temperatures = at::zeros({slots}, options.dtype(at::kFloat)),
        .top_k = at::zeros({slots}, options.dtype(at::kLong)),
        .top_p = at::zeros({slots}, options.dtype(at::kFloat)),
        .seeds = at::zeros({slots}, options.dtype(at::kLong)),
        .tokens = at::zeros({slots, draft_slots}, options.dtype(at::kLong)),
        .draft_counts = at::zeros({slots}, options.dtype(at::kInt)),
        .draft_logits = at::zeros({slots, draft_slots - 1, rows}, options.dtype(logits_dtype)),
        .history_positions = at::zeros({slots}, options.dtype(at::kLong)),
        .rope_positions = at::zeros({slots}, options.dtype(at::kLong)),
        .draw_counts = at::zeros({slots}, options.dtype(at::kLong)),
        .remaining_tokens = at::zeros({slots}, options.dtype(at::kLong)),
        .layout_offsets = at::tensor(layout_offsets, at::dtype(at::kInt)).to(device),
    };
}

}  // namespace pulsarlm::core
