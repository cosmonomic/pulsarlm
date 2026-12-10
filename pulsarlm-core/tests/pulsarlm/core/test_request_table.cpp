#include "pulsarlm/core/request_table.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

engine_shape make_shape() {
    return engine_shape{
        .page_size = 16,
        .draft_slots = 3,
        .max_running_requests = 4,
        .max_context_window = 100,
        .max_prefill_tokens = 8,
    };
}

const kv_block_descriptor kv_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2};

std::vector<block_descriptor> make_descriptors() {
    return std::vector<block_descriptor>{
        kv_descriptor,
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2},
        hidden_state_block_descriptor{.bytes = 64, .layout_id = 3, .followed_layout_ids = {0}},
    };
}

std::vector<at::Tensor> fields_that_start_as_zero(const request_table& table) {
    return std::vector<at::Tensor>{
        table.block_ptrs,
        table.block_rope_positions,
        table.block_counts,
        table.temperatures,
        table.top_k,
        table.top_p,
        table.seeds,
        table.tokens,
        table.draft_hidden,
        table.history_positions,
        table.rope_positions,
        table.draw_counts,
        table.remaining_tokens,
    };
}

}  // namespace

TEST_CASE("a layout of one page per block has one block for each page of the context window") {
    const engine_shape shape = make_shape();
    REQUIRE(layout_block_capacity(kv_descriptor, shape) == 7);
    REQUIRE(
        layout_block_capacity(
            index_key_block_descriptor{.bytes = 64, .layout_id = 1, .followed_layout_ids = {0}},
            shape
        ) == 7
    );
    REQUIRE(
        layout_block_capacity(
            draft_kv_block_descriptor{.bytes = 64, .layout_id = 2, .followed_layout_ids = {0}},
            shape
        ) == 7
    );
    REQUIRE(
        layout_block_capacity(
            hidden_state_block_descriptor{.bytes = 64, .layout_id = 3, .followed_layout_ids = {0}},
            shape
        ) == 7
    );
}

TEST_CASE("a sliding window layout has one block for each page of its window plus one") {
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
            make_shape()
        ) == 4
    );
}

TEST_CASE("a sliding window layout has no more blocks than the context window has pages") {
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 1000},
            make_shape()
        ) == 7
    );
}

TEST_CASE("a recurrent state layout has the draft slots and two page-end blocks") {
    REQUIRE(layout_block_capacity(recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2}, make_shape()) == 5);
}

TEST_CASE("a context window that is a multiple of the page size has no extra page") {
    engine_shape shape = make_shape();
    shape.max_context_window = 96;
    REQUIRE(layout_block_capacity(kv_descriptor, shape) == 6);
}

TEST_CASE("the table has one row per slot, one scratch row and the columns of its shape") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);

    REQUIRE((table.block_ptrs.sizes() == at::IntArrayRef{5, 23}));
    REQUIRE((table.block_rope_positions.sizes() == at::IntArrayRef{5, 23}));
    REQUIRE((table.block_counts.sizes() == at::IntArrayRef{5, 4}));
    REQUIRE((table.temperatures.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.top_k.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.top_p.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.seeds.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.tokens.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.draft_hidden.sizes() == at::IntArrayRef{5, 11}));
    REQUIRE((table.history_positions.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.rope_positions.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.draw_counts.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.remaining_tokens.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.layout_offsets.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.layout_mass_widths.sizes() == at::IntArrayRef{4, 2}));
    REQUIRE((table.recurrent_layout_offsets.sizes() == at::IntArrayRef{1}));

    REQUIRE(table.block_ptrs.scalar_type() == at::kLong);
    REQUIRE(table.block_rope_positions.scalar_type() == at::kInt);
    REQUIRE(table.block_counts.scalar_type() == at::kInt);
    REQUIRE(table.temperatures.scalar_type() == at::kFloat);
    REQUIRE(table.top_k.scalar_type() == at::kLong);
    REQUIRE(table.top_p.scalar_type() == at::kFloat);
    REQUIRE(table.seeds.scalar_type() == at::kLong);
    REQUIRE(table.tokens.scalar_type() == at::kLong);
    REQUIRE(table.draft_hidden.scalar_type() == at::kHalf);
    REQUIRE(table.history_positions.scalar_type() == at::kLong);
    REQUIRE(table.rope_positions.scalar_type() == at::kLong);
    REQUIRE(table.draw_counts.scalar_type() == at::kLong);
    REQUIRE(table.remaining_tokens.scalar_type() == at::kLong);
    REQUIRE(table.layout_offsets.scalar_type() == at::kInt);
    REQUIRE(table.layout_mass_widths.scalar_type() == at::kLong);
    REQUIRE(table.recurrent_layout_offsets.scalar_type() == at::kLong);
}

TEST_CASE("the layout offsets are the running sum of the layout capacities") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    const at::Tensor host_offsets = table.layout_offsets.cpu();
    const std::vector<std::int32_t> offsets(
        host_offsets.data_ptr<std::int32_t>(),
        host_offsets.data_ptr<std::int32_t>() + host_offsets.numel()
    );
    REQUIRE((offsets == std::vector<std::int32_t>{0, 7, 11, 16, 23}));
}

TEST_CASE("the recurrent layout offsets are the offsets of the recurrent state layouts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    const at::Tensor host_offsets = table.recurrent_layout_offsets.cpu();
    const std::vector<std::int64_t> offsets(
        host_offsets.data_ptr<std::int64_t>(),
        host_offsets.data_ptr<std::int64_t>() + host_offsets.numel()
    );
    REQUIRE((offsets == std::vector<std::int64_t>{11}));
}

TEST_CASE("every entry of a new table is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    for (const at::Tensor& field : fields_that_start_as_zero(table)) {
        REQUIRE_FALSE(at::any(field != 0).item<bool>());
    }
}

TEST_CASE("every tensor of the table is on the device of the shard") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    for (const at::Tensor& field : fields_that_start_as_zero(table)) {
        REQUIRE(field.device() == device);
    }
    REQUIRE(table.layout_offsets.device() == device);
    REQUIRE(table.layout_mass_widths.device() == device);
    REQUIRE(table.recurrent_layout_offsets.device() == device);
}

TEST_CASE("the mass widths of a kv layout are its query heads times the draft slots, and the draft slots") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    const at::Tensor host_widths = table.layout_mass_widths.cpu();
    std::vector<std::vector<std::int64_t>> widths;
    for (std::int64_t d = 0; d < host_widths.size(0); d++) {
        widths.push_back({host_widths[d][0].item<std::int64_t>(), host_widths[d][1].item<std::int64_t>()});
    }
    REQUIRE((widths == std::vector<std::vector<std::int64_t>>{{6, 3}, {0, 0}, {0, 0}, {0, 0}}));
}

TEST_CASE("a table of an engine without a draft model has no draft hidden states") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, device);
    REQUIRE(table.draft_hidden.size(1) == 0);
}

TEST_CASE("the table has the draft slots of its shape") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, device);
    REQUIRE(table.draft_slots == 3);
}

}  // namespace pulsarlm::core::testing
