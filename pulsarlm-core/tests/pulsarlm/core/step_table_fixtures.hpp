#pragma once

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_params_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

inline constexpr std::size_t size_bucket = 8;
inline constexpr std::int32_t scratch_request_slot = 3;

/*!
 * @brief A kv layout with two query heads, a recurrent state layout and a kv layout with one query head, each with a
 * capacity of 4 blocks in a table of step_shape().
 */
inline std::vector<block_descriptor> make_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 1},
        kv_block_descriptor{.bytes = 64, .layout_id = 2, .query_heads = 1},
    };
}

inline const std::vector<std::int64_t> layout_offsets{0, 4, 8, 12};

inline request_table make_table() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    return make_request_table(step_shape(), descriptors, 5, at::kFloat, communicator(), device);
}

template <typename element_type> std::vector<element_type> first_entries(const at::Tensor& tensor, std::int64_t count) {
    return host_copy<element_type>(tensor.reshape({-1}).narrow(0, 0, count));
}

inline void write_blocks(
    const request_table& table,
    std::int64_t request_slot,
    std::int64_t layout,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(ptrs.size());
    assign(table.block_ptrs[request_slot].narrow(0, layout_offsets[layout], blocks), ptrs);
    assign(table.block_rope_positions[request_slot].narrow(0, layout_offsets[layout], blocks), rope_positions);
    table.block_counts[request_slot][layout].fill_(blocks);
}

/*!
 * @return The params on the GPU of a step of make_descriptors() in the size bucket size_bucket, without requests and
 * without new blocks.
 */
inline queue_step_params make_table_padding_params() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    return make_padding_params(step_shape(), descriptors, size_bucket, device);
}

inline void write_appended_blocks(
    const queue_step_params& params,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& layouts,
    const std::vector<std::int32_t>& offsets,
    const std::vector<std::int64_t>& ptrs
) {
    const std::int64_t blocks = static_cast<std::int64_t>(request_slots.size());
    assign(params.appended_block_request_slots.narrow(0, 0, blocks), request_slots);
    assign(params.appended_block_layouts.narrow(0, 0, blocks), layouts);
    assign(params.appended_block_offsets.narrow(0, 0, blocks), offsets);
    assign(params.appended_block_ptrs.narrow(0, 0, blocks), ptrs);
}

inline void write_replaced_blocks(
    const queue_step_params& params,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& indices,
    const std::vector<std::int64_t>& ptrs
) {
    const std::int64_t blocks = static_cast<std::int64_t>(request_slots.size());
    assign(params.replaced_block_request_slots.narrow(0, 0, blocks), request_slots);
    assign(params.replaced_block_indices.narrow(0, 0, blocks), indices);
    assign(params.replaced_block_ptrs.narrow(0, 0, blocks), ptrs);
}

inline void write_requests(
    const queue_step_params& params,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& input_token_counts
) {
    assign(params.request_slots, request_slots);
    assign(params.input_token_counts, input_token_counts);
}

inline const std::vector<std::vector<std::int64_t>> decode_block_counts{{1, 4, 1}, {2, 4, 2}, {3, 4, 2}};

/*!
 * @brief The RoPE position of the first block of each kv layout of the requests in the request slots 0, 1 and 2 of
 * make_step_table(). The later blocks of a list are one page apart.
 */
inline const std::vector<std::vector<std::int32_t>> step_first_block_rope_positions{
    {8, 0, 8},
    {16, 0, 16},
    {24, 0, 28}
};

inline std::int64_t decode_block_ptr(std::int64_t request_slot, std::int64_t layout, std::int64_t j) {
    return 1000 + 100 * request_slot + 10 * layout + j;
}

inline std::int32_t decode_block_rope_position(std::int64_t request_slot, std::int64_t layout, std::int64_t j) {
    if (std::holds_alternative<recurrent_state_block_descriptor>(make_descriptors()[layout])) {
        return static_cast<std::int32_t>(500 + 100 * request_slot + 10 * layout + j);
    }
    return step_first_block_rope_positions[request_slot][layout] + static_cast<std::int32_t>(4 * j);
}

/*!
 * @brief A table in which the requests in the request slots 0, 1 and 2 have decode_block_counts blocks and the history
 * positions 10, 20 and 30, the RoPE positions 11, 21 and 31 and the tokens of the table 100, 101 and 102.
 */
inline request_table make_step_table() {
    request_table table = make_table();
    for (std::int64_t request_slot = 0; request_slot < 3; request_slot++) {
        for (std::int64_t layout = 0; layout < 3; layout++) {
            std::vector<std::int64_t> ptrs;
            std::vector<std::int32_t> rope_positions;
            for (std::int64_t j = 0; j < decode_block_counts[request_slot][layout]; j++) {
                ptrs.push_back(decode_block_ptr(request_slot, layout, j));
                rope_positions.push_back(decode_block_rope_position(request_slot, layout, j));
            }
            write_blocks(table, request_slot, layout, ptrs, rope_positions);
        }
    }
    assign(table.history_positions, std::vector<std::int64_t>{10, 20, 30, 0});
    assign(table.rope_positions, std::vector<std::int64_t>{11, 21, 31, 0});
    assign(table.tokens, std::vector<std::int64_t>{100, 101, 102, 0});
    upload_request_params(table, 0, make_greedy_params(10, 100));
    upload_request_params(table, 1, make_greedy_params(20, 100));
    upload_request_params(table, 2, make_greedy_params(40, 100));
    return table;
}

/*!
 * @brief A kv layout, a sliding window layout with a window of 4 tokens, a recurrent state layout and a sliding window
 * layout with a window of 10 tokens, each with a capacity of 4 blocks.
 */
inline std::vector<block_descriptor> make_window_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 4},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 3, .window_size = 10},
    };
}

inline constexpr std::int64_t window_request_blocks = 16;

inline request_table make_window_table() {
    const std::vector<block_descriptor> descriptors = make_window_descriptors();
    return make_request_table(step_shape(), descriptors, 5, at::kFloat, communicator(), device);
}

inline void write_window_blocks(
    const request_table& table,
    std::int64_t request_slot,
    std::int64_t layout,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(ptrs.size());
    assign(table.block_ptrs[request_slot].narrow(0, 4 * layout, blocks), ptrs);
    assign(table.block_rope_positions[request_slot].narrow(0, 4 * layout, blocks), rope_positions);
    table.block_counts[request_slot][layout].fill_(blocks);
}

/*!
 * @brief A table of the window descriptors in which the requests in the request slots 0 and 1 have three blocks in each
 * layout, at the RoPE positions 20, 24 and 28.
 */
inline request_table make_filled_window_table() {
    request_table table = make_window_table();
    for (std::int64_t request_slot = 0; request_slot < 2; request_slot++) {
        for (std::int64_t layout = 0; layout < 4; layout++) {
            const std::int64_t first = 100 * (request_slot + 1) + 10 * layout;
            write_window_blocks(table, request_slot, layout, {first, first + 1, first + 2}, {20, 24, 28});
        }
    }
    return table;
}

/*!
 * @brief The params on the GPU of a step of the window descriptors whose requests are in the request slots
 * request_slots, followed by padding requests, without new blocks.
 */
inline queue_step_params make_window_params(const std::vector<std::int32_t>& request_slots) {
    const std::vector<block_descriptor> descriptors = make_window_descriptors();
    queue_step_params params = make_padding_params(step_shape(), descriptors, size_bucket, device);
    std::vector<std::int32_t> padded_request_slots(3, scratch_request_slot);
    std::ranges::copy(request_slots, padded_request_slots.begin());
    assign(params.request_slots, padded_request_slots);
    return params;
}

inline std::vector<std::int64_t>
window_list(const request_table& table, std::int64_t request_slot, std::int64_t layout) {
    const std::int64_t count = host_copy<std::int32_t>(table.block_counts[request_slot])[layout];
    return host_copy<std::int64_t>(table.block_ptrs[request_slot].narrow(0, 4 * layout, count));
}

inline std::vector<std::int32_t>
window_rope_positions(const request_table& table, std::int64_t request_slot, std::int64_t layout) {
    const std::int64_t count = host_copy<std::int32_t>(table.block_counts[request_slot])[layout];
    return host_copy<std::int32_t>(table.block_rope_positions[request_slot].narrow(0, 4 * layout, count));
}

}  // namespace pulsarlm::core::testing
