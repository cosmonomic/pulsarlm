#include "pulsarlm/core/step_changes.hpp"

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

std::vector<at::Tensor> parts_in_buffer_order(const step_changes& changes) {
    return std::vector<at::Tensor>{
        changes.prefill_tokens,
        changes.next_prefill_tokens,
        changes.appended_block_ptrs,
        changes.replaced_block_ptrs,
        changes.request_slot_ids,
        changes.input_token_counts,
        changes.written_block_counts,
        changes.appended_block_slots,
        changes.appended_block_layouts,
        changes.appended_block_offsets,
        changes.appended_block_rope_positions,
        changes.replaced_block_slots,
        changes.replaced_block_indices,
        changes.reads_table_tokens,
        changes.generates,
        changes.reads_hidden_state_block,
    };
}

std::int64_t byte_offset(const at::Tensor& part, const at::Tensor& buffer) {
    return static_cast<const std::uint8_t*>(part.data_ptr()) - static_cast<const std::uint8_t*>(buffer.data_ptr());
}

}  // namespace

TEST_CASE("the parts of the changes have the sizes of their size bucket") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, device);

    REQUIRE((changes.prefill_tokens.sizes() == at::IntArrayRef{24}));
    REQUIRE((changes.next_prefill_tokens.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.request_slot_ids.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.input_token_counts.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.written_block_counts.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.reads_table_tokens.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.generates.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.reads_hidden_state_block.sizes() == at::IntArrayRef{4}));
    REQUIRE((changes.appended_block_slots.sizes() == at::IntArrayRef{18}));
    REQUIRE((changes.appended_block_layouts.sizes() == at::IntArrayRef{18}));
    REQUIRE((changes.appended_block_offsets.sizes() == at::IntArrayRef{18}));
    REQUIRE((changes.appended_block_ptrs.sizes() == at::IntArrayRef{18}));
    REQUIRE((changes.appended_block_rope_positions.sizes() == at::IntArrayRef{18}));
    REQUIRE((changes.replaced_block_slots.sizes() == at::IntArrayRef{8}));
    REQUIRE((changes.replaced_block_indices.sizes() == at::IntArrayRef{8}));
    REQUIRE((changes.replaced_block_ptrs.sizes() == at::IntArrayRef{8}));
}

TEST_CASE("the parts of the changes have their dtypes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, device);

    REQUIRE(changes.buffer.scalar_type() == at::kByte);
    REQUIRE(changes.prefill_tokens.scalar_type() == at::kLong);
    REQUIRE(changes.next_prefill_tokens.scalar_type() == at::kLong);
    REQUIRE(changes.appended_block_ptrs.scalar_type() == at::kLong);
    REQUIRE(changes.replaced_block_ptrs.scalar_type() == at::kLong);
    REQUIRE(changes.request_slot_ids.scalar_type() == at::kInt);
    REQUIRE(changes.input_token_counts.scalar_type() == at::kInt);
    REQUIRE(changes.written_block_counts.scalar_type() == at::kInt);
    REQUIRE(changes.appended_block_slots.scalar_type() == at::kInt);
    REQUIRE(changes.appended_block_layouts.scalar_type() == at::kInt);
    REQUIRE(changes.appended_block_offsets.scalar_type() == at::kInt);
    REQUIRE(changes.appended_block_rope_positions.scalar_type() == at::kInt);
    REQUIRE(changes.replaced_block_slots.scalar_type() == at::kInt);
    REQUIRE(changes.replaced_block_indices.scalar_type() == at::kInt);
    REQUIRE(changes.reads_table_tokens.scalar_type() == at::kBool);
    REQUIRE(changes.generates.scalar_type() == at::kBool);
    REQUIRE(changes.reads_hidden_state_block.scalar_type() == at::kBool);
}

TEST_CASE("the buffer contains the parts one after another") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, device);

    std::vector<std::int64_t> offsets;
    for (const at::Tensor& part : parts_in_buffer_order(changes)) {
        offsets.push_back(byte_offset(part, changes.buffer));
    }
    REQUIRE(
        (offsets ==
         std::vector<std::int64_t>{0, 192, 224, 368, 432, 448, 464, 480, 552, 624, 696, 768, 800, 832, 836, 840})
    );
    REQUIRE(changes.buffer.numel() == 848);
}

TEST_CASE("the buffer of a size bucket that does not end at a multiple of 16 has padding at its end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 1, device);

    REQUIRE(
        byte_offset(changes.reads_hidden_state_block, changes.buffer) + changes.reads_hidden_state_block.numel() == 588
    );
    REQUIRE(changes.buffer.numel() == 592);
    REQUIRE(changes.buffer.numel() % 16 == 0);
}

TEST_CASE("every entry of new changes is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, device);

    REQUIRE_FALSE(at::any(changes.buffer != 0).item<bool>());
}

TEST_CASE("the changes of the host are in pinned host memory") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, host_device);

    REQUIRE(changes.buffer.is_pinned());
    for (const at::Tensor& part : parts_in_buffer_order(changes)) {
        REQUIRE(part.device() == host_device);
    }
}

TEST_CASE("a write to a part changes the buffer") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_changes changes = make_step_changes(make_shape(), descriptors, 24, host_device);

    changes.input_token_counts.fill_(7);

    std::vector<std::int32_t> counts(4);
    std::memcpy(counts.data(), changes.buffer.data_ptr<std::uint8_t>() + 448, counts.size() * sizeof(std::int32_t));
    REQUIRE((counts == std::vector<std::int32_t>{7, 7, 7, 7}));
    REQUIRE(at::any(changes.buffer != 0).item<bool>());
}

TEST_CASE("a copy of the host buffer to the GPU buffer copies every part") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_changes host = make_step_changes(make_shape(), descriptors, 24, host_device);
    step_changes gpu = make_step_changes(make_shape(), descriptors, 24, device);

    host.prefill_tokens.fill_(5);
    host.appended_block_ptrs.fill_(9);
    host.request_slot_ids.fill_(3);
    host.generates.fill_(true);
    gpu.buffer.copy_(host.buffer);

    REQUIRE(at::all(gpu.prefill_tokens == 5).item<bool>());
    REQUIRE(at::all(gpu.appended_block_ptrs == 9).item<bool>());
    REQUIRE(at::all(gpu.request_slot_ids == 3).item<bool>());
    REQUIRE(at::all(gpu.generates).item<bool>());
    REQUIRE(at::all(gpu.input_token_counts == 0).item<bool>());
}

TEST_CASE("changes without recurrent state layouts have no replaced blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{kv_descriptor};
    const step_changes changes = make_step_changes(make_shape(), descriptors, 24, device);

    REQUIRE((changes.replaced_block_slots.sizes() == at::IntArrayRef{0}));
    REQUIRE((changes.replaced_block_indices.sizes() == at::IntArrayRef{0}));
    REQUIRE((changes.replaced_block_ptrs.sizes() == at::IntArrayRef{0}));
}

}  // namespace pulsarlm::core::testing
