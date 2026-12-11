#include "pulsarlm/core/request_table.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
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
    std::size_t draft_hidden_dim,
    at::ScalarType hidden_dtype,
    at::Device device
) {
    assert(shape.draft_slots >= 1);
    assert(shape.max_running_requests >= 1);
    assert(check_block_descriptors(descriptors));

    std::vector<std::int32_t> layout_offsets{0};
    std::vector<std::int64_t> layout_mass_widths;
    std::vector<std::int64_t> recurrent_layout_offsets;
    std::vector<std::int64_t> layout_mass_offsets{0, 0};
    std::vector<std::int64_t> layout_head_offsets{0};
    std::int64_t mass_columns = 0;
    std::int64_t kv_blocks = 0;
    std::int64_t query_heads = 0;
    std::int64_t kv_layouts = 0;
    for (const block_descriptor& descriptor : descriptors) {
        const std::size_t capacity = layout_block_capacity(descriptor, shape);
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            recurrent_layout_offsets.push_back(layout_offsets.back());
        }
        layout_offsets.push_back(layout_offsets.back() + static_cast<std::int32_t>(capacity));
        if (const auto* kv = std::get_if<kv_block_descriptor>(&descriptor)) {
            const auto layout_query_heads = static_cast<std::int64_t>(kv->query_heads);
            layout_mass_widths.push_back(static_cast<std::int64_t>(shape.draft_slots) * layout_query_heads);
            layout_mass_widths.push_back(static_cast<std::int64_t>(shape.draft_slots));
            mass_columns += static_cast<std::int64_t>(capacity) * layout_query_heads;
            kv_blocks += static_cast<std::int64_t>(capacity);
            query_heads += layout_query_heads;
            kv_layouts++;
        } else {
            layout_mass_widths.push_back(0);
            layout_mass_widths.push_back(0);
        }
        layout_mass_offsets.push_back(mass_columns);
        layout_mass_offsets.push_back(kv_blocks);
        layout_head_offsets.push_back(query_heads);
    }

    const std::int64_t table_rows = static_cast<std::int64_t>(shape.max_running_requests) + 1;
    const std::int64_t slot_blocks = layout_offsets.back();
    const std::int64_t layouts = static_cast<std::int64_t>(descriptors.size());
    const std::int64_t hidden_columns = static_cast<std::int64_t>(draft_hidden_dim);
    const at::TensorOptions options = at::device(device);

    return request_table{
        .block_ptrs = at::zeros({table_rows, slot_blocks}, options.dtype(at::kLong)),
        .block_rope_positions = at::zeros({table_rows, slot_blocks}, options.dtype(at::kInt)),
        .block_counts = at::zeros({table_rows, layouts}, options.dtype(at::kInt)),
        .temperatures = at::zeros({table_rows}, options.dtype(at::kFloat)),
        .top_k = at::zeros({table_rows}, options.dtype(at::kLong)),
        .top_p = at::zeros({table_rows}, options.dtype(at::kFloat)),
        .seeds = at::zeros({table_rows}, options.dtype(at::kLong)),
        .cycle_tokens = at::ones({table_rows}, options.dtype(at::kLong)),
        .mass_tokens = at::zeros({table_rows}, options.dtype(at::kLong)),
        .sink_pages = at::zeros({table_rows}, options.dtype(at::kInt)),
        .working_pages = at::zeros({table_rows}, options.dtype(at::kInt)),
        .capacity_pages = at::zeros({table_rows}, options.dtype(at::kInt)),
        .threshold_quantiles = at::full(
            {table_rows},
            -std::numeric_limits<double>::infinity(),
            options.dtype(at::kDouble)
        ),
        .min_samples = at::zeros({table_rows}, options.dtype(at::kLong)),
        .attention_mass_decays = at::zeros({table_rows}, options.dtype(at::kDouble)),
        .tokens = at::zeros({table_rows}, options.dtype(at::kLong)),
        .draft_hidden = at::zeros({table_rows, hidden_columns}, options.dtype(hidden_dtype)),
        .history_positions = at::zeros({table_rows}, options.dtype(at::kLong)),
        .rope_positions = at::zeros({table_rows}, options.dtype(at::kLong)),
        .draw_counts = at::zeros({table_rows}, options.dtype(at::kLong)),
        .remaining_tokens = at::zeros({table_rows}, options.dtype(at::kLong)),
        .mass_sums = at::zeros({table_rows, mass_columns}, options.dtype(at::kFloat)),
        .mass_norms = at::zeros({table_rows, kv_blocks}, options.dtype(at::kFloat)),
        .density_counts = at::zeros({table_rows, kv_layouts}, options.dtype(at::kLong)),
        .density_means = at::zeros({table_rows, query_heads}, options.dtype(at::kDouble)),
        .density_m2s = at::zeros({table_rows, query_heads}, options.dtype(at::kDouble)),
        .score_counts = at::zeros({table_rows, kv_layouts}, options.dtype(at::kLong)),
        .score_means = at::zeros({table_rows, kv_layouts}, options.dtype(at::kDouble)),
        .score_m2s = at::zeros({table_rows, kv_layouts}, options.dtype(at::kDouble)),
        .layout_offsets = at::tensor(layout_offsets, at::dtype(at::kInt)).to(device),
        .layout_mass_widths = at::tensor(layout_mass_widths, at::dtype(at::kLong)).view({layouts, 2}).to(device),
        .layout_mass_offsets = at::tensor(layout_mass_offsets, at::dtype(at::kLong)).view({layouts + 1, 2}).to(device),
        .layout_head_offsets = at::tensor(layout_head_offsets, at::dtype(at::kLong)).to(device),
        .recurrent_layout_offsets = at::tensor(recurrent_layout_offsets, at::dtype(at::kLong)).to(device),
        .draft_slots = shape.draft_slots,
    };
}

}  // namespace pulsarlm::core
