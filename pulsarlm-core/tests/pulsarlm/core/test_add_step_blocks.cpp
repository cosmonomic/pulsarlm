#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_table_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

/*!
 * @brief Applies the appended and the replaced blocks of params to the block fields of table on the host, as
 * add_step_blocks describes it.
 */
void add_reference_blocks(
    std::vector<std::int64_t>& block_ptrs,
    std::vector<std::int32_t>& block_rope_positions,
    std::vector<std::int32_t>& block_counts,
    const request_table& table,
    const queue_step_params& params
) {
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);
    const auto page_size = static_cast<std::int32_t>(table.page_size);

    const std::vector<std::int32_t> appended_request_slots = host_copy<std::int32_t>(
        params.appended_block_request_slots
    );
    const std::vector<std::int32_t> appended_layouts = host_copy<std::int32_t>(params.appended_block_layouts);
    const std::vector<std::int32_t> appended_offsets = host_copy<std::int32_t>(params.appended_block_offsets);
    const std::vector<std::int64_t> appended_ptrs = host_copy<std::int64_t>(params.appended_block_ptrs);
    const std::vector<std::int32_t> counts_before = block_counts;
    const std::vector<std::int32_t> rope_positions_before = block_rope_positions;
    for (std::size_t i = 0; i < appended_request_slots.size(); i++) {
        const std::int64_t request_slot = appended_request_slots[i];
        const std::int64_t layout = appended_layouts[i];
        const std::int64_t list_start = request_slot * request_blocks + offsets[layout];
        const std::int32_t n = counts_before[request_slot * layouts + layout];
        const std::int32_t o = appended_offsets[i];
        block_ptrs[list_start + n + o] = appended_ptrs[i];
        if (n > 0) {
            block_rope_positions[list_start + n + o] = rope_positions_before[list_start + n - 1] + (o + 1) * page_size;
        } else {
            block_rope_positions[list_start + n + o] = o * page_size;
        }
    }
    for (std::size_t i = 0; i < appended_request_slots.size(); i++) {
        block_counts[appended_request_slots[i] * layouts + appended_layouts[i]] += 1;
    }

    const std::vector<std::int32_t> replaced_request_slots = host_copy<std::int32_t>(
        params.replaced_block_request_slots
    );
    const std::vector<std::int32_t> replaced_indices = host_copy<std::int32_t>(params.replaced_block_indices);
    const std::vector<std::int64_t> replaced_ptrs = host_copy<std::int64_t>(params.replaced_block_ptrs);
    for (std::size_t i = 0; i < replaced_request_slots.size(); i++) {
        block_ptrs[replaced_request_slots[i] * request_blocks + replaced_indices[i]] = replaced_ptrs[i];
    }

    for (std::int64_t layout = 0; layout < layouts; layout++) {
        block_counts[scratch_request_slot * layouts + layout] = 0;
    }
}

request_table make_table_with_request_1_blocks() {
    request_table table = make_table();
    write_blocks(table, 1, 0, {100, 101}, {0, 4});
    return table;
}

/*!
 * @brief Adds the blocks of params to table and requires that the request slots of the requests equal the request
 * slots that add_reference_blocks makes, for a table of the window descriptors.
 */
void require_reference_window_blocks(request_table& table, const queue_step_params& params) {
    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    add_reference_blocks(expected_ptrs, expected_rope_positions, expected_counts, table, params);

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(table.block_counts);
    REQUIRE((counts == expected_counts));
    for (std::int64_t request_slot = 0; request_slot < 3; request_slot++) {
        for (std::int64_t layout = 0; layout < 4; layout++) {
            const std::int64_t start = request_slot * window_request_blocks + 4 * layout;
            const std::int64_t end = start + counts[request_slot * 4 + layout];
            REQUIRE(
                (std::vector<std::int64_t>(ptrs.begin() + start, ptrs.begin() + end) ==
                 std::vector<std::int64_t>(expected_ptrs.begin() + start, expected_ptrs.begin() + end))
            );
            REQUIRE(
                (std::vector<std::int32_t>(rope_positions.begin() + start, rope_positions.begin() + end) ==
                 std::vector<std::int32_t>(
                     expected_rope_positions.begin() + start,
                     expected_rope_positions.begin() + end
                 ))
            );
        }
    }
}

}  // namespace

TEST_CASE("an appended block goes to the end of its block list and the count grows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table_with_request_1_blocks();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {1}, {0}, {0}, {102});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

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
    request_table table = make_table_with_request_1_blocks();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {1, 1}, {0, 0}, {0, 1}, {102, 103});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[1], 4) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[1], 4) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(host_copy<std::int32_t>(table.block_counts[1])[0] == 4);
}

TEST_CASE("an appended block of another layout starts at the offset of that layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {0}, {2}, {0}, {500});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE(host_copy<std::int64_t>(table.block_ptrs[0])[8] == 500);
    REQUIRE(host_copy<std::int32_t>(table.block_rope_positions[0])[8] == 0);
    REQUIRE(host_copy<std::int32_t>(table.block_counts[0])[2] == 1);
}

TEST_CASE("blocks appended to an empty list start at RoPE position 0 and are one page apart") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {2, 2, 2}, {0, 0, 0}, {0, 1, 2}, {300, 301, 302});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[2], 3) == std::vector<std::int64_t>{300, 301, 302}));
    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[2], 3) == std::vector<std::int32_t>{0, 4, 8}));
}

TEST_CASE("blocks appended after an eviction continue from the RoPE position of the last block of the list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 1, 0, {100, 101, 102}, {0, 4, 8});
    write_blocks(table, 1, 2, {110, 111}, {4, 8});
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {1, 1, 1}, {0, 2, 2}, {0, 0, 1}, {103, 112, 113});

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    add_reference_blocks(expected_ptrs, expected_rope_positions, expected_counts, table, params);

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[1], 4) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(
        (host_copy<std::int32_t>(table.block_rope_positions[1].narrow(0, 8, 4)) ==
         std::vector<std::int32_t>{4, 8, 12, 16})
    );
    REQUIRE((host_copy<std::int32_t>(table.block_rope_positions) == expected_rope_positions));
    REQUIRE((host_copy<std::int64_t>(table.block_ptrs) == expected_ptrs));
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("blocks appended to a list whose RoPE positions do not start at 0 continue from its last block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 0, 0, {100, 101}, {20, 24});
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {0, 0}, {0, 0}, {0, 1}, {102, 103});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE(
        (first_entries<std::int32_t>(table.block_rope_positions[0], 4) == std::vector<std::int32_t>{20, 24, 28, 32})
    );
}

TEST_CASE(
    "padding entries on the scratch request slot leave the request slots of the requests as the reference has them"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    table.block_rope_positions[scratch_request_slot].fill_(77);
    table.block_ptrs[scratch_request_slot].fill_(88);
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(
        params,
        {0, scratch_request_slot, scratch_request_slot, 1},
        {0, 2, 0, 2},
        {0, 0, 1, 0},
        {900, 0, 0, 903}
    );

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    add_reference_blocks(expected_ptrs, expected_rope_positions, expected_counts, table, params);

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    REQUIRE(
        (std::vector<std::int64_t>(ptrs.begin(), ptrs.begin() + 3 * 12) ==
         std::vector<std::int64_t>(expected_ptrs.begin(), expected_ptrs.begin() + 3 * 12))
    );
    REQUIRE(
        (std::vector<std::int32_t>(rope_positions.begin(), rope_positions.begin() + 3 * 12) ==
         std::vector<std::int32_t>(expected_rope_positions.begin(), expected_rope_positions.begin() + 3 * 12))
    );
    REQUIRE(rope_positions[0 * 12 + 1] == step_block_rope_position(0, 0, 0) + 4);
    REQUIRE(rope_positions[1 * 12 + 8 + 2] == step_block_rope_position(1, 2, 1) + 4);
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("a replaced block goes to its index in the request slot of the request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 2, 1, {10, 11, 12, 13}, {0, 0, 0, 0});
    const queue_step_params params = make_table_padding_params();
    write_replaced_blocks(params, {2}, {6}, {99});

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE(
        (host_copy<std::int64_t>(table.block_ptrs[2].narrow(0, 4, 4)) == std::vector<std::int64_t>{10, 11, 99, 13})
    );
    REQUIRE(host_copy<std::int32_t>(table.block_counts[2])[1] == 4);
}

TEST_CASE("the padding of the params of a step leaves the scratch request slot without blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const queue_step_params params = make_table_padding_params();

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(table.block_counts) == std::vector<std::int32_t>(12, 0)));
}

TEST_CASE("the table after add_step_blocks equals the reference for mixed params of a step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {0, 2, 0, 1}, {0, 2, 0, 2}, {0, 0, 1, 0}, {900, 901, 902, 903});
    write_replaced_blocks(params, {1, 2}, {5, 7}, {950, 951});

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    add_reference_blocks(expected_ptrs, expected_rope_positions, expected_counts, table, params);

    add_step_blocks(table, params, c10::cuda::getCurrentCUDAStream());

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

TEST_CASE("blocks appended to a sliding window list go after its blocks, and no block leaves its front") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    table.history_positions[0].fill_(30);
    table.rope_positions[0].fill_(30);
    const queue_step_params params = make_window_params({0});
    write_appended_blocks(params, {0, 0, 0}, {0, 1, 3}, {0, 0, 0}, {103, 113, 133});

    require_reference_window_blocks(table, params);

    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{110, 111, 112, 113}));
    REQUIRE((window_rope_positions(table, 0, 1) == std::vector<std::int32_t>{20, 24, 28, 32}));
    REQUIRE((window_list(table, 0, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((window_rope_positions(table, 0, 0) == std::vector<std::int32_t>{20, 24, 28, 32}));
    REQUIRE((window_list(table, 0, 3) == std::vector<std::int64_t>{130, 131, 132, 133}));
    REQUIRE((window_list(table, 1, 1) == std::vector<std::int64_t>{210, 211, 212}));
}

TEST_CASE("the padding requests of a step of sliding window layouts leave the scratch request slot without blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const queue_step_params params = make_window_params({});

    require_reference_window_blocks(table, params);

    REQUIRE((host_copy<std::int32_t>(table.block_counts[scratch_request_slot]) == std::vector<std::int32_t>(4, 0)));
    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{110, 111, 112}));
}

}  // namespace pulsarlm::core::testing
