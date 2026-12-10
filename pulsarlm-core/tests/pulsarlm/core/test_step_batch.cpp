#include "pulsarlm/core/step_batch.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_changes.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

engine_shape make_shape() {
    return engine_shape{
        .page_size = 4,
        .draft_slots = 2,
        .max_running_requests = 3,
        .max_context_window = 16,
        .max_prefill_tokens = 8,
    };
}

std::vector<block_descriptor> make_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 1},
        kv_block_descriptor{.bytes = 64, .layout_id = 2, .query_heads = 1},
    };
}

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_slot = 3;
const std::vector<std::int64_t> layout_offsets{0, 4, 8, 12};

template <typename element_type> std::vector<element_type> host_copy(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

std::vector<bool> host_flags(const at::Tensor& tensor) {
    const std::vector<std::uint8_t> bytes = host_copy<std::uint8_t>(tensor.to(at::kByte));
    return std::vector<bool>(bytes.begin(), bytes.end());
}

template <typename element_type> std::vector<element_type> first_entries(const at::Tensor& tensor, std::int64_t count) {
    return host_copy<element_type>(tensor.reshape({-1}).narrow(0, 0, count));
}

template <typename element_type> void assign(const at::Tensor& part, const std::vector<element_type>& values) {
    part.copy_(at::tensor(values).view(part.sizes()).to(part.device()));
}

request_table make_table() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    return make_request_table(make_shape(), descriptors, 5, at::kFloat, device);
}

void write_blocks(
    const request_table& table,
    std::int64_t slot,
    std::int64_t layout,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(ptrs.size());
    assign(table.block_ptrs[slot].narrow(0, layout_offsets[layout], blocks), ptrs);
    assign(table.block_rope_positions[slot].narrow(0, layout_offsets[layout], blocks), rope_positions);
    table.block_counts[slot][layout].fill_(blocks);
}

step_changes make_padding_changes() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_changes changes = make_step_changes(make_shape(), descriptors, size_bucket, device);
    changes.request_slot_ids.fill_(scratch_slot);
    changes.appended_block_slots.fill_(scratch_slot);
    changes.replaced_block_slots.fill_(scratch_slot);
    return changes;
}

void write_appended_blocks(
    const step_changes& changes,
    const std::vector<std::int32_t>& slots,
    const std::vector<std::int32_t>& layouts,
    const std::vector<std::int32_t>& offsets,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(slots.size());
    assign(changes.appended_block_slots.narrow(0, 0, blocks), slots);
    assign(changes.appended_block_layouts.narrow(0, 0, blocks), layouts);
    assign(changes.appended_block_offsets.narrow(0, 0, blocks), offsets);
    assign(changes.appended_block_ptrs.narrow(0, 0, blocks), ptrs);
    assign(changes.appended_block_rope_positions.narrow(0, 0, blocks), rope_positions);
}

void write_replaced_blocks(
    const step_changes& changes,
    const std::vector<std::int32_t>& slots,
    const std::vector<std::int32_t>& indices,
    const std::vector<std::int64_t>& ptrs
) {
    const std::int64_t blocks = static_cast<std::int64_t>(slots.size());
    assign(changes.replaced_block_slots.narrow(0, 0, blocks), slots);
    assign(changes.replaced_block_indices.narrow(0, 0, blocks), indices);
    assign(changes.replaced_block_ptrs.narrow(0, 0, blocks), ptrs);
}

void write_requests(
    const step_changes& changes,
    const std::vector<std::int32_t>& slots,
    const std::vector<std::int32_t>& input_token_counts,
    const std::vector<std::uint8_t>& reads_table_tokens,
    const std::vector<std::int32_t>& written_block_counts
) {
    assign(changes.request_slot_ids, slots);
    assign(changes.input_token_counts, input_token_counts);
    assign(changes.reads_table_tokens, reads_table_tokens);
    changes.generates.fill_(true);
    assign(changes.written_block_counts, written_block_counts);
}

void apply_reference(
    std::vector<std::int64_t>& block_ptrs,
    std::vector<std::int32_t>& block_rope_positions,
    std::vector<std::int32_t>& block_counts,
    const request_table& table,
    const step_changes& changes
) {
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    const std::int64_t scratch_row = table.block_counts.size(0) - 1;
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);

    const std::vector<std::int32_t> appended_slots = host_copy<std::int32_t>(changes.appended_block_slots);
    const std::vector<std::int32_t> appended_layouts = host_copy<std::int32_t>(changes.appended_block_layouts);
    const std::vector<std::int32_t> appended_offsets = host_copy<std::int32_t>(changes.appended_block_offsets);
    const std::vector<std::int64_t> appended_ptrs = host_copy<std::int64_t>(changes.appended_block_ptrs);
    const std::vector<std::int32_t> appended_rope_positions = host_copy<std::int32_t>(
        changes.appended_block_rope_positions
    );
    const std::vector<std::int32_t> counts_before = block_counts;
    for (std::size_t i = 0; i < appended_slots.size(); i++) {
        const std::int64_t slot = appended_slots[i];
        const std::int64_t layout = appended_layouts[i];
        const std::int64_t column = offsets[layout] + counts_before[slot * layouts + layout] + appended_offsets[i];
        block_ptrs[slot * slot_blocks + column] = appended_ptrs[i];
        block_rope_positions[slot * slot_blocks + column] = appended_rope_positions[i];
    }
    for (std::size_t i = 0; i < appended_slots.size(); i++) {
        block_counts[appended_slots[i] * layouts + appended_layouts[i]] += 1;
    }

    const std::vector<std::int32_t> replaced_slots = host_copy<std::int32_t>(changes.replaced_block_slots);
    const std::vector<std::int32_t> replaced_indices = host_copy<std::int32_t>(changes.replaced_block_indices);
    const std::vector<std::int64_t> replaced_ptrs = host_copy<std::int64_t>(changes.replaced_block_ptrs);
    for (std::size_t i = 0; i < replaced_slots.size(); i++) {
        block_ptrs[replaced_slots[i] * slot_blocks + replaced_indices[i]] = replaced_ptrs[i];
    }

    for (std::int64_t layout = 0; layout < layouts; layout++) {
        block_counts[scratch_row * layouts + layout] = 0;
    }
}

batch make_reference_batch(const request_table& table, const step_changes& changes) {
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t slot_blocks = table.block_ptrs.size(1);
    const std::int64_t draft_slots = table.tokens.size(1);
    const std::int64_t tokens = changes.prefill_tokens.size(0);

    const std::vector<std::int64_t> block_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> block_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> block_counts = host_copy<std::int32_t>(table.block_counts);
    const std::vector<std::int64_t> table_tokens = host_copy<std::int64_t>(table.tokens);
    const std::vector<std::int64_t> history_positions = host_copy<std::int64_t>(table.history_positions);
    const std::vector<std::int64_t> rope_positions = host_copy<std::int64_t>(table.rope_positions);
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);
    const std::vector<std::int64_t> mass_widths = host_copy<std::int64_t>(table.layout_mass_widths);

    const std::vector<std::int32_t> slots = host_copy<std::int32_t>(changes.request_slot_ids);
    const std::vector<std::int32_t> input_token_counts = host_copy<std::int32_t>(changes.input_token_counts);
    const std::vector<bool> reads_table_tokens = host_flags(changes.reads_table_tokens);
    const std::vector<std::int64_t> prefill_tokens = host_copy<std::int64_t>(changes.prefill_tokens);
    const std::vector<std::int32_t> written_block_counts = host_copy<std::int32_t>(changes.written_block_counts);

    std::vector<std::int32_t> request_offsets{0};
    for (std::int64_t r = 0; r < requests; r++) {
        request_offsets.push_back(request_offsets.back() + input_token_counts[r]);
    }

    std::vector<std::int64_t> request_history_positions;
    std::vector<std::int64_t> request_rope_positions;
    for (std::int64_t r = 0; r < requests; r++) {
        request_history_positions.push_back(history_positions[slots[r]]);
        request_rope_positions.push_back(rope_positions[slots[r]]);
    }

    std::vector<std::int64_t> request_token_ids;
    for (std::int64_t p = 0; p < tokens; p++) {
        std::int64_t r = 0;
        for (std::int64_t k = 1; k <= requests; k++) {
            if (request_offsets[k] <= p) {
                r++;
            }
        }
        r = std::min(r, requests - 1);
        const std::int64_t i = p - request_offsets[r];
        if (reads_table_tokens[r]) {
            const std::int64_t column = std::min(std::max(i, std::int64_t{0}), draft_slots - 1);
            request_token_ids.push_back(table_tokens[slots[r] * draft_slots + column]);
        } else {
            request_token_ids.push_back(prefill_tokens[p]);
        }
    }

    std::vector<std::int32_t> flat{0};
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            flat.push_back(flat.back() + block_counts[slots[r] * layouts + d]);
        }
    }
    std::vector<std::int32_t> sequence_offsets;
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r <= requests; r++) {
            sequence_offsets.push_back(flat[d * requests + r]);
        }
    }

    std::vector<std::int64_t> sequence_block_ptrs(requests * slot_blocks, 0);
    std::vector<std::int32_t> sequence_rope_positions(requests * slot_blocks, 0);
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            const std::int64_t k = d * requests + r;
            for (std::int64_t j = 0; j < flat[k + 1] - flat[k]; j++) {
                const std::int64_t cell = slots[r] * slot_blocks + offsets[d] + j;
                sequence_block_ptrs[flat[k] + j] = block_ptrs[cell];
                sequence_rope_positions[flat[k] + j] = block_rope_positions[cell];
            }
        }
    }

    std::vector<std::int32_t> request_block_offsets;
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            request_block_offsets.push_back(sequence_offsets[d * (requests + 1) + r + 1] - written_block_counts[r]);
        }
    }

    std::vector<std::int64_t> sequence_mass_offsets{0, 0};
    for (std::int64_t d = 0; d < layouts; d++) {
        const std::int64_t blocks = sequence_offsets[d * (requests + 1) + requests] -
            sequence_offsets[d * (requests + 1)];
        sequence_mass_offsets.push_back(sequence_mass_offsets[2 * d] + blocks * mass_widths[2 * d]);
        sequence_mass_offsets.push_back(sequence_mass_offsets[2 * d + 1] + blocks * mass_widths[2 * d + 1]);
    }

    return batch{
        .request_token_ids = at::tensor(request_token_ids),
        .request_mass_weights = at::zeros({tokens}, at::kFloat),
        .request_offsets = at::tensor(request_offsets),
        .request_history_positions = at::tensor(request_history_positions),
        .request_rope_positions = at::tensor(request_rope_positions),
        .request_block_offsets = at::tensor(request_block_offsets).view({layouts, requests}),
        .sequence_block_ptrs = at::tensor(sequence_block_ptrs),
        .sequence_rope_positions = at::tensor(sequence_rope_positions),
        .sequence_offsets = at::tensor(sequence_offsets).view({layouts, requests + 1}),
        .sequence_mass_offsets = at::tensor(sequence_mass_offsets).view({layouts + 1, 2}),
    };
}

void require_equal_batches(const batch& actual, const batch& expected) {
    const std::vector<std::int32_t> request_offsets = host_copy<std::int32_t>(expected.request_offsets);
    const std::int64_t input_tokens = request_offsets.back();
    const std::vector<std::int32_t> sequence_offsets = host_copy<std::int32_t>(expected.sequence_offsets);
    const std::int64_t sequence_blocks = sequence_offsets.back();

    REQUIRE((host_copy<std::int32_t>(actual.request_offsets) == request_offsets));
    REQUIRE(
        (host_copy<std::int64_t>(actual.request_history_positions) ==
         host_copy<std::int64_t>(expected.request_history_positions))
    );
    REQUIRE(
        (host_copy<std::int64_t>(actual.request_rope_positions) ==
         host_copy<std::int64_t>(expected.request_rope_positions))
    );
    REQUIRE(
        (first_entries<std::int64_t>(actual.request_token_ids, input_tokens) ==
         first_entries<std::int64_t>(expected.request_token_ids, input_tokens))
    );
    REQUIRE((actual.request_token_ids.sizes() == expected.request_token_ids.sizes()));
    REQUIRE((host_copy<float>(actual.request_mass_weights) == host_copy<float>(expected.request_mass_weights)));
    REQUIRE((actual.sequence_offsets.sizes() == expected.sequence_offsets.sizes()));
    REQUIRE((host_copy<std::int32_t>(actual.sequence_offsets) == sequence_offsets));
    REQUIRE(
        (first_entries<std::int64_t>(actual.sequence_block_ptrs, sequence_blocks) ==
         first_entries<std::int64_t>(expected.sequence_block_ptrs, sequence_blocks))
    );
    REQUIRE(
        (first_entries<std::int32_t>(actual.sequence_rope_positions, sequence_blocks) ==
         first_entries<std::int32_t>(expected.sequence_rope_positions, sequence_blocks))
    );
    REQUIRE((actual.request_block_offsets.sizes() == expected.request_block_offsets.sizes()));
    REQUIRE((
        host_copy<std::int32_t>(actual.request_block_offsets) == host_copy<std::int32_t>(expected.request_block_offsets)
    ));
    REQUIRE((actual.sequence_mass_offsets.sizes() == expected.sequence_mass_offsets.sizes()));
    REQUIRE((
        host_copy<std::int64_t>(actual.sequence_mass_offsets) == host_copy<std::int64_t>(expected.sequence_mass_offsets)
    ));
}

request_table make_table_with_slot_1_blocks() {
    request_table table = make_table();
    write_blocks(table, 1, 0, {100, 101}, {0, 4});
    return table;
}

const std::vector<std::vector<std::int64_t>> step_block_counts{{1, 4, 1}, {2, 4, 2}, {3, 4, 2}};

std::int64_t step_block_ptr(std::int64_t slot, std::int64_t layout, std::int64_t j) {
    return 1000 + 100 * slot + 10 * layout + j;
}

std::int32_t step_block_rope_position(std::int64_t slot, std::int64_t layout, std::int64_t j) {
    return static_cast<std::int32_t>(500 + 100 * slot + 10 * layout + j);
}

request_table make_step_table() {
    request_table table = make_table();
    for (std::int64_t slot = 0; slot < 3; slot++) {
        for (std::int64_t layout = 0; layout < 3; layout++) {
            std::vector<std::int64_t> ptrs;
            std::vector<std::int32_t> rope_positions;
            for (std::int64_t j = 0; j < step_block_counts[slot][layout]; j++) {
                ptrs.push_back(step_block_ptr(slot, layout, j));
                rope_positions.push_back(step_block_rope_position(slot, layout, j));
            }
            write_blocks(table, slot, layout, ptrs, rope_positions);
        }
    }
    assign(table.history_positions, std::vector<std::int64_t>{10, 20, 30, 0});
    assign(table.rope_positions, std::vector<std::int64_t>{11, 21, 31, 0});
    assign(table.tokens, std::vector<std::int64_t>{100, 200, 101, 201, 102, 202, 0, 0});
    return table;
}

step_changes make_step_changes_of_three_requests() {
    step_changes changes = make_padding_changes();
    write_requests(changes, {2, 0, 1}, {5, 1, 2}, {0, 1, 1}, {2, 1, 1});
    assign(changes.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 0, 0, 0});
    return changes;
}

std::vector<std::int32_t> sequence_offsets_row(const batch& step_batch, std::int64_t layout) {
    return host_copy<std::int32_t>(step_batch.sequence_offsets[layout]);
}

}  // namespace

TEST_CASE("an appended block goes to the end of its block list and the count grows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table_with_slot_1_blocks();
    const step_changes changes = make_padding_changes();
    write_appended_blocks(changes, {1}, {0}, {0}, {102}, {8});

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[1], 3) == std::vector<std::int64_t>{100, 101, 102}));
    REQUIRE(host_copy<std::int32_t>(table.block_rope_positions[1])[2] == 8);
    std::vector<std::int32_t> expected_counts(12, 0);
    expected_counts[1 * 3 + 0] = 3;
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("two blocks appended to one list go to consecutive entries") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table_with_slot_1_blocks();
    const step_changes changes = make_padding_changes();
    write_appended_blocks(changes, {1, 1}, {0, 0}, {0, 1}, {102, 103}, {8, 12});

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[1], 4) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[1], 4) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(host_copy<std::int32_t>(table.block_counts[1])[0] == 4);
}

TEST_CASE("an appended block of another layout starts at the offset of that layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const step_changes changes = make_padding_changes();
    write_appended_blocks(changes, {0}, {2}, {0}, {500}, {0});

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE(host_copy<std::int64_t>(table.block_ptrs[0])[8] == 500);
    REQUIRE(host_copy<std::int32_t>(table.block_counts[0])[2] == 1);
}

TEST_CASE("a replaced block goes to its index in the row") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 2, 1, {10, 11, 12, 13}, {0, 0, 0, 0});
    const step_changes changes = make_padding_changes();
    write_replaced_blocks(changes, {2}, {6}, {99});

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE(
        (host_copy<std::int64_t>(table.block_ptrs[2].narrow(0, 4, 4)) == std::vector<std::int64_t>{10, 11, 99, 13})
    );
    REQUIRE(host_copy<std::int32_t>(table.block_counts[2])[1] == 4);
}

TEST_CASE("the padding of the changes leaves the scratch row without blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const step_changes changes = make_padding_changes();

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(table.block_counts) == std::vector<std::int32_t>(12, 0)));
}

TEST_CASE("the applied table equals the reference for mixed changes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const step_changes changes = make_padding_changes();
    write_appended_blocks(changes, {0, 2, 0, 1}, {0, 2, 0, 2}, {0, 0, 1, 0}, {900, 901, 902, 903}, {40, 41, 42, 43});
    write_replaced_blocks(changes, {1, 2}, {5, 7}, {950, 951});

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    apply_reference(expected_ptrs, expected_rope_positions, expected_counts, table, changes);

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(table.block_counts);
    REQUIRE(
        (std::vector<std::int64_t>(ptrs.begin(), ptrs.begin() + 3 * 12) ==
         std::vector<std::int64_t>(expected_ptrs.begin(), expected_ptrs.begin() + 3 * 12))
    );
    REQUIRE(
        (std::vector<std::int32_t>(rope_positions.begin(), rope_positions.begin() + 3 * 12) ==
         std::vector<std::int32_t>(expected_rope_positions.begin(), expected_rope_positions.begin() + 3 * 12))
    );
    REQUIRE((counts == expected_counts));
    REQUIRE((std::vector<std::int32_t>(counts.begin() + 3 * 3, counts.end()) == std::vector<std::int32_t>(3, 0)));
}

TEST_CASE("the batch of a step with a prefill chunk, a decode and a verify equals the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
    const step_changes changes = make_step_changes_of_three_requests();

    const batch step_batch = make_batch(table, changes, c10::cuda::getCurrentCUDAStream());

    require_equal_batches(step_batch, make_reference_batch(table, changes));
    REQUIRE((host_copy<std::int32_t>(step_batch.request_offsets) == std::vector<std::int32_t>{0, 5, 6, 8}));
    REQUIRE(
        (first_entries<std::int64_t>(step_batch.request_token_ids, 8) ==
         std::vector<std::int64_t>{1, 2, 3, 4, 5, 100, 101, 201})
    );
    REQUIRE((host_copy<std::int64_t>(step_batch.request_history_positions) == std::vector<std::int64_t>{30, 10, 20}));
    REQUIRE((sequence_offsets_row(step_batch, 0) == std::vector<std::int32_t>{0, 3, 4, 6}));
    REQUIRE((sequence_offsets_row(step_batch, 1) == std::vector<std::int32_t>{6, 10, 14, 18}));
    REQUIRE((sequence_offsets_row(step_batch, 2) == std::vector<std::int32_t>{18, 20, 21, 23}));
    REQUIRE((host_copy<std::int32_t>(step_batch.request_block_offsets[0]) == std::vector<std::int32_t>{1, 3, 5}));
    REQUIRE(
        (host_copy<std::int64_t>(step_batch.sequence_mass_offsets) ==
         std::vector<std::int64_t>{0, 0, 24, 12, 24, 12, 34, 22})
    );
    REQUIRE((host_copy<float>(step_batch.request_mass_weights) == std::vector<float>(8, 0.0F)));
}

TEST_CASE("the batch lists the blocks of each layout and request in step order") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
    const step_changes changes = make_step_changes_of_three_requests();

    const batch step_batch = make_batch(table, changes, c10::cuda::getCurrentCUDAStream());

    std::vector<std::int64_t> expected_ptrs;
    std::vector<std::int32_t> expected_rope_positions;
    for (std::int64_t layout = 0; layout < 3; layout++) {
        for (const std::int64_t slot : {2, 0, 1}) {
            for (std::int64_t j = 0; j < step_block_counts[slot][layout]; j++) {
                expected_ptrs.push_back(step_block_ptr(slot, layout, j));
                expected_rope_positions.push_back(step_block_rope_position(slot, layout, j));
            }
        }
    }
    REQUIRE(expected_ptrs.size() == 23);
    REQUIRE((first_entries<std::int64_t>(step_batch.sequence_block_ptrs, 23) == expected_ptrs));
    REQUIRE((first_entries<std::int32_t>(step_batch.sequence_rope_positions, 23) == expected_rope_positions));
}

TEST_CASE("a step with fewer requests than slots gives the missing requests no tokens and no blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
    const step_changes changes = make_padding_changes();
    write_requests(changes, {1, scratch_slot, scratch_slot}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0});

    const batch step_batch = make_batch(table, changes, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(step_batch.request_offsets) == std::vector<std::int32_t>{0, 1, 1, 1}));
    for (std::int64_t layout = 0; layout < 3; layout++) {
        const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, layout);
        REQUIRE(row[1] == row[2]);
        REQUIRE(row[2] == row[3]);
    }
    require_equal_batches(step_batch, make_reference_batch(table, changes));
}

TEST_CASE("the batch after applied changes contains the appended blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const step_changes changes = make_padding_changes();
    write_appended_blocks(changes, {1}, {0}, {0}, {7777}, {8});
    write_requests(changes, {1, scratch_slot, scratch_slot}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0});

    apply_step_changes(table, changes, c10::cuda::getCurrentCUDAStream());
    const batch step_batch = make_batch(table, changes, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, 0);
    REQUIRE(row[0] == 0);
    REQUIRE(row[1] == 3);
    REQUIRE(
        (first_entries<std::int64_t>(step_batch.sequence_block_ptrs, 3) ==
         std::vector<std::int64_t>{step_block_ptr(1, 0, 0), step_block_ptr(1, 0, 1), 7777})
    );
    require_equal_batches(step_batch, make_reference_batch(table, changes));
}

}  // namespace pulsarlm::core::testing
