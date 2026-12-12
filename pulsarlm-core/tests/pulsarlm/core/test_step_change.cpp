#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

engine_shape make_shape() {
    return engine_shape{
        .page_size = 16,
        .max_decode_tokens = 3,
        .max_running_requests = 4,
        .max_context_window = 100,
        .max_prefill_tokens = 8,
        .max_evicting_requests = 2,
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

std::vector<at::Tensor> parts_in_buffer_order(const step_change& change) {
    return std::vector<at::Tensor>{
        change.prefill_tokens,
        change.appended_block_ptrs,
        change.replaced_block_ptrs,
        change.request_ids,
        change.input_token_counts,
        change.written_block_counts,
        change.evicting_request_ids,
        change.appended_block_request_ids,
        change.appended_block_layouts,
        change.appended_block_offsets,
        change.replaced_block_request_ids,
        change.replaced_block_indices,
        change.dropped_block_counts,
        change.reads_table_tokens,
        change.drafts,
        change.generates,
    };
}

std::int64_t byte_offset(const at::Tensor& part, const at::Tensor& buffer) {
    return static_cast<const std::uint8_t*>(part.data_ptr()) - static_cast<const std::uint8_t*>(buffer.data_ptr());
}

}  // namespace

TEST_CASE("the parts of the change of a step have the sizes of their size bucket") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 24, device);

    REQUIRE((change.prefill_tokens.sizes() == at::IntArrayRef{24}));
    REQUIRE((change.request_ids.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.input_token_counts.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.written_block_counts.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.evicting_request_ids.sizes() == at::IntArrayRef{2}));
    REQUIRE((change.reads_table_tokens.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.drafts.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.generates.sizes() == at::IntArrayRef{4}));
    REQUIRE((change.appended_block_request_ids.sizes() == at::IntArrayRef{18}));
    REQUIRE((change.appended_block_layouts.sizes() == at::IntArrayRef{18}));
    REQUIRE((change.appended_block_offsets.sizes() == at::IntArrayRef{18}));
    REQUIRE((change.appended_block_ptrs.sizes() == at::IntArrayRef{18}));
    REQUIRE((change.replaced_block_request_ids.sizes() == at::IntArrayRef{8}));
    REQUIRE((change.replaced_block_indices.sizes() == at::IntArrayRef{8}));
    REQUIRE((change.replaced_block_ptrs.sizes() == at::IntArrayRef{8}));
    REQUIRE((change.dropped_block_counts.sizes() == at::IntArrayRef{4, 1}));
}

TEST_CASE("the parts of the change of a step have their dtypes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 24, device);

    REQUIRE(change.buffer.scalar_type() == at::kByte);
    REQUIRE(change.prefill_tokens.scalar_type() == at::kLong);
    REQUIRE(change.appended_block_ptrs.scalar_type() == at::kLong);
    REQUIRE(change.replaced_block_ptrs.scalar_type() == at::kLong);
    REQUIRE(change.request_ids.scalar_type() == at::kInt);
    REQUIRE(change.input_token_counts.scalar_type() == at::kInt);
    REQUIRE(change.written_block_counts.scalar_type() == at::kInt);
    REQUIRE(change.evicting_request_ids.scalar_type() == at::kInt);
    REQUIRE(change.appended_block_request_ids.scalar_type() == at::kInt);
    REQUIRE(change.appended_block_layouts.scalar_type() == at::kInt);
    REQUIRE(change.appended_block_offsets.scalar_type() == at::kInt);
    REQUIRE(change.replaced_block_request_ids.scalar_type() == at::kInt);
    REQUIRE(change.replaced_block_indices.scalar_type() == at::kInt);
    REQUIRE(change.dropped_block_counts.scalar_type() == at::kInt);
    REQUIRE(change.reads_table_tokens.scalar_type() == at::kBool);
    REQUIRE(change.drafts.scalar_type() == at::kBool);
    REQUIRE(change.generates.scalar_type() == at::kBool);
}

TEST_CASE("the buffer contains the parts one after another") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 24, device);

    std::vector<std::int64_t> offsets;
    for (const at::Tensor& part : parts_in_buffer_order(change)) {
        offsets.push_back(byte_offset(part, change.buffer));
    }
    REQUIRE(
        (offsets ==
         std::vector<std::int64_t>{0, 192, 336, 400, 416, 432, 448, 456, 528, 600, 672, 704, 736, 752, 756, 760})
    );
    REQUIRE(change.buffer.numel() == 768);
}

TEST_CASE("the buffer of a size bucket that does not end at a multiple of 16 has padding at its end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 1, device);

    REQUIRE(byte_offset(change.generates, change.buffer) + change.generates.numel() == 520);
    REQUIRE(change.buffer.numel() == 528);
    REQUIRE(change.buffer.numel() % 16 == 0);
}

TEST_CASE("every entry of a new change of a step is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 24, device);

    REQUIRE_FALSE(at::any(change.buffer != 0).item<bool>());
}

TEST_CASE("the change of a step on the host is in pinned host memory") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_change change = make_step_change(make_shape(), descriptors, 24, host_device);

    REQUIRE(change.buffer.is_pinned());
    for (const at::Tensor& part : parts_in_buffer_order(change)) {
        REQUIRE(part.device() == host_device);
    }
}

TEST_CASE("a write to a part changes the buffer") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_change change = make_step_change(make_shape(), descriptors, 24, host_device);

    change.input_token_counts.fill_(7);

    std::vector<std::int32_t> counts(4);
    std::memcpy(counts.data(), change.buffer.data_ptr<std::uint8_t>() + 416, counts.size() * sizeof(std::int32_t));
    REQUIRE((counts == std::vector<std::int32_t>{7, 7, 7, 7}));
    REQUIRE(at::any(change.buffer != 0).item<bool>());
}

TEST_CASE("a copy of the host buffer to the GPU buffer copies every part") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_change host = make_step_change(make_shape(), descriptors, 24, host_device);
    step_change gpu = make_step_change(make_shape(), descriptors, 24, device);

    host.prefill_tokens.fill_(5);
    host.appended_block_ptrs.fill_(9);
    host.request_ids.fill_(3);
    host.evicting_request_ids.fill_(4);
    host.drafts.fill_(true);
    gpu.buffer.copy_(host.buffer);

    REQUIRE(at::all(gpu.prefill_tokens == 5).item<bool>());
    REQUIRE(at::all(gpu.appended_block_ptrs == 9).item<bool>());
    REQUIRE(at::all(gpu.request_ids == 3).item<bool>());
    REQUIRE(at::all(gpu.evicting_request_ids == 4).item<bool>());
    REQUIRE(at::all(gpu.drafts).item<bool>());
    REQUIRE_FALSE(at::any(gpu.generates).item<bool>());
    REQUIRE(at::all(gpu.input_token_counts == 0).item<bool>());
}

TEST_CASE("the change of a step without recurrent state layouts has no replaced blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{kv_descriptor};
    const step_change change = make_step_change(make_shape(), descriptors, 24, device);

    REQUIRE((change.replaced_block_request_ids.sizes() == at::IntArrayRef{0}));
    REQUIRE((change.replaced_block_indices.sizes() == at::IntArrayRef{0}));
    REQUIRE((change.replaced_block_ptrs.sizes() == at::IntArrayRef{0}));
}

TEST_CASE("the change of a step has one column of dropped block counts for each sliding window layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> two_windows{
        kv_descriptor,
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 2, .window = 8},
    };
    const std::vector<block_descriptor> no_window{kv_descriptor};

    REQUIRE(
        (make_step_change(make_shape(), two_windows, 24, device).dropped_block_counts.sizes() == at::IntArrayRef{4, 2})
    );
    REQUIRE(
        (make_step_change(make_shape(), no_window, 24, device).dropped_block_counts.sizes() == at::IntArrayRef{4, 0})
    );
}

}  // namespace pulsarlm::core::testing
