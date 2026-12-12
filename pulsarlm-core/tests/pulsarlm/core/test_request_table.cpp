#include "pulsarlm/core/request_table.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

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
        table.mass_tokens,
        table.sink_pages,
        table.working_pages,
        table.capacity_pages,
        table.min_samples,
        table.attention_mass_decays,
        table.mass_sums,
        table.mass_norms,
        table.density_counts,
        table.density_means,
        table.density_m2s,
        table.score_counts,
        table.score_means,
        table.score_m2s,
    };
}

std::vector<block_descriptor> make_two_kv_descriptors() {
    return std::vector<block_descriptor>{
        kv_descriptor,
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
        kv_block_descriptor{.bytes = 64, .layout_id = 2, .query_heads = 3},
    };
}

/*!
 * @brief Two kv layouts, a sliding window layout, an index key layout that follows both kv layouts, a draft kv layout
 * that follows the first kv layout, and a hidden state layout that follows the draft kv layout.
 */
std::vector<block_descriptor>
make_follower_descriptors(std::uint32_t first_kv_layout_id, std::uint32_t second_kv_layout_id) {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = first_kv_layout_id, .query_heads = 2},
        kv_block_descriptor{.bytes = 64, .layout_id = second_kv_layout_id, .query_heads = 1},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 10, .window = 40},
        index_key_block_descriptor{
            .bytes = 64,
            .layout_id = 11,
            .followed_layout_ids = {first_kv_layout_id, second_kv_layout_id}
        },
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 12, .followed_layout_ids = {first_kv_layout_id}},
        hidden_state_block_descriptor{.bytes = 64, .layout_id = 13, .followed_layout_ids = {12}},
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

TEST_CASE("a sliding window layout has one block for each page of its window and the input tokens of a step plus one") {
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
            make_shape()
        ) == 4
    );
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 5},
            make_shape()
        ) == 2
    );
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 16},
            make_shape()
        ) == 3
    );
    engine_shape long_prefill_shape = make_shape();
    long_prefill_shape.max_prefill_tokens = 30;
    REQUIRE(
        layout_block_capacity(
            sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
            long_prefill_shape
        ) == 6
    );
}

TEST_CASE("a sliding window layout counts max_decode_tokens when it exceeds the prefill tokens") {
    engine_shape shape = make_shape();
    shape.max_decode_tokens = 20;
    REQUIRE(
        layout_block_capacity(sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 16}, shape) == 4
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

TEST_CASE("a recurrent state layout has the step blocks and two page-end blocks") {
    REQUIRE(layout_block_capacity(recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2}, make_shape()) == 5);
}

TEST_CASE("a context window that is a multiple of the page size has no extra page") {
    engine_shape shape = make_shape();
    shape.max_context_window = 96;
    REQUIRE(layout_block_capacity(kv_descriptor, shape) == 6);
}

TEST_CASE("the table has one row per request id, one scratch row and the columns of its shape") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);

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
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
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
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    const at::Tensor host_offsets = table.recurrent_layout_offsets.cpu();
    const std::vector<std::int64_t> offsets(
        host_offsets.data_ptr<std::int64_t>(),
        host_offsets.data_ptr<std::int64_t>() + host_offsets.numel()
    );
    REQUIRE((offsets == std::vector<std::int64_t>{11}));
}

TEST_CASE("the sliding window layouts are the positions of the sliding window layouts among the layouts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_descriptor,
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 40},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 3, .window = 8},
    };
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    REQUIRE(table.sliding_window_layouts.scalar_type() == at::kLong);
    REQUIRE(table.sliding_window_layouts.device() == device);
    const at::Tensor host_layouts = table.sliding_window_layouts.cpu();
    const std::vector<std::int64_t> layouts(
        host_layouts.data_ptr<std::int64_t>(),
        host_layouts.data_ptr<std::int64_t>() + host_layouts.numel()
    );
    REQUIRE((layouts == std::vector<std::int64_t>{1, 3}));
}

TEST_CASE("a table without a sliding window layout has no sliding window layouts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{kv_descriptor};
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    REQUIRE(table.sliding_window_layouts.numel() == 0);
}

TEST_CASE("every entry of a new table is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    for (const at::Tensor& field : fields_that_start_as_zero(table)) {
        REQUIRE_FALSE(at::any(field != 0).item<bool>());
    }
}

TEST_CASE("every tensor of the table is on the device of the shard") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    for (const at::Tensor& field : fields_that_start_as_zero(table)) {
        REQUIRE(field.device() == device);
    }
    REQUIRE(table.cycle_tokens.device() == device);
    REQUIRE(table.threshold_quantiles.device() == device);
    REQUIRE(table.layout_offsets.device() == device);
    REQUIRE(table.layout_mass_widths.device() == device);
    REQUIRE(table.layout_mass_offsets.device() == device);
    REQUIRE(table.layout_head_offsets.device() == device);
    REQUIRE(table.recurrent_layout_offsets.device() == device);
}

TEST_CASE("the mass widths of a kv layout are its query heads times max_decode_tokens, and max_decode_tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    const at::Tensor host_widths = table.layout_mass_widths.cpu();
    std::vector<std::vector<std::int64_t>> widths;
    for (std::int64_t d = 0; d < host_widths.size(0); d++) {
        widths.push_back({host_widths[d][0].item<std::int64_t>(), host_widths[d][1].item<std::int64_t>()});
    }
    REQUIRE((widths == std::vector<std::vector<std::int64_t>>{{6, 3}, {0, 0}, {0, 0}, {0, 0}}));
}

TEST_CASE("the eviction fields have the shapes of the kv layouts and their dtypes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_two_kv_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);

    REQUIRE((table.cycle_tokens.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.mass_tokens.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.sink_pages.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.working_pages.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.capacity_pages.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.threshold_quantiles.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.min_samples.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.attention_mass_decays.sizes() == at::IntArrayRef{5}));
    REQUIRE((table.mass_sums.sizes() == at::IntArrayRef{5, 35}));
    REQUIRE((table.mass_norms.sizes() == at::IntArrayRef{5, 14}));
    REQUIRE((table.density_counts.sizes() == at::IntArrayRef{5, 2}));
    REQUIRE((table.density_means.sizes() == at::IntArrayRef{5, 5}));
    REQUIRE((table.density_m2s.sizes() == at::IntArrayRef{5, 5}));
    REQUIRE((table.score_counts.sizes() == at::IntArrayRef{5, 2}));
    REQUIRE((table.score_means.sizes() == at::IntArrayRef{5, 2}));
    REQUIRE((table.score_m2s.sizes() == at::IntArrayRef{5, 2}));
    REQUIRE((table.layout_mass_offsets.sizes() == at::IntArrayRef{4, 2}));
    REQUIRE((table.layout_head_offsets.sizes() == at::IntArrayRef{4}));

    REQUIRE(table.cycle_tokens.scalar_type() == at::kLong);
    REQUIRE(table.mass_tokens.scalar_type() == at::kLong);
    REQUIRE(table.sink_pages.scalar_type() == at::kInt);
    REQUIRE(table.working_pages.scalar_type() == at::kInt);
    REQUIRE(table.capacity_pages.scalar_type() == at::kInt);
    REQUIRE(table.threshold_quantiles.scalar_type() == at::kDouble);
    REQUIRE(table.min_samples.scalar_type() == at::kLong);
    REQUIRE(table.attention_mass_decays.scalar_type() == at::kDouble);
    REQUIRE(table.mass_sums.scalar_type() == at::kFloat);
    REQUIRE(table.mass_norms.scalar_type() == at::kFloat);
    REQUIRE(table.density_counts.scalar_type() == at::kLong);
    REQUIRE(table.density_means.scalar_type() == at::kDouble);
    REQUIRE(table.density_m2s.scalar_type() == at::kDouble);
    REQUIRE(table.score_counts.scalar_type() == at::kLong);
    REQUIRE(table.score_means.scalar_type() == at::kDouble);
    REQUIRE(table.score_m2s.scalar_type() == at::kDouble);
    REQUIRE(table.layout_mass_offsets.scalar_type() == at::kLong);
    REQUIRE(table.layout_head_offsets.scalar_type() == at::kLong);
}

TEST_CASE("a new table has no threshold, cycles of one token and 0 in every other eviction field") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_two_kv_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);

    REQUIRE(at::all(table.threshold_quantiles == -std::numeric_limits<double>::infinity()).item<bool>());
    REQUIRE(at::all(table.cycle_tokens == 1).item<bool>());
    for (const at::Tensor& field : fields_that_start_as_zero(table)) {
        REQUIRE_FALSE(at::any(field != 0).item<bool>());
    }
}

TEST_CASE("the mass offsets of a layout are the mass entries and the norm entries of the kv layouts before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_two_kv_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);

    REQUIRE(
        (host_copy<std::int64_t>(table.layout_mass_offsets) == std::vector<std::int64_t>{0, 0, 14, 7, 14, 7, 35, 14})
    );
}

TEST_CASE("the head offsets of a layout are the query heads of the kv layouts before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_two_kv_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);

    REQUIRE((host_copy<std::int64_t>(table.layout_head_offsets) == std::vector<std::int64_t>{0, 2, 2, 5}));
}

TEST_CASE("a table of an engine without a draft model has no draft hidden states") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, communicator(), device);
    REQUIRE(table.draft_hidden.size(1) == 0);
}

TEST_CASE("the table has the max_decode_tokens of its shape") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_descriptors();
    const request_table table = make_request_table(make_shape(), descriptors, 11, at::kHalf, communicator(), device);
    REQUIRE(table.max_decode_tokens == 3);
}

}  // namespace pulsarlm::core::testing

namespace pulsarlm::core::testing {

TEST_CASE("the kind of a layout is the index of its descriptor in block_descriptor") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_follower_descriptors(0, 1);
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, communicator(), device);

    REQUIRE(table.layout_kinds.scalar_type() == at::kByte);
    REQUIRE(table.layout_kinds.device() == device);
    REQUIRE((host_copy<std::uint8_t>(table.layout_kinds) == std::vector<std::uint8_t>{0, 0, 1, 3, 4, 5}));
}

TEST_CASE("a layout follows the layouts that it names and the layouts that those follow") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_follower_descriptors(0, 1);
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, communicator(), device);

    REQUIRE(table.followed_layouts.scalar_type() == at::kBool);
    REQUIRE((table.followed_layouts.sizes() == at::IntArrayRef{6, 6}));
    REQUIRE(table.followed_layouts.device() == device);
    REQUIRE(
        (host_copy<std::uint8_t>(table.followed_layouts.to(at::kByte)) ==
         std::vector<std::uint8_t>{
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0,
         })
    );
}

TEST_CASE("with one rank, the replica of each kv layout is the layout itself") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_follower_descriptors(0, 1);
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, communicator(), device);

    REQUIRE(table.replica_layout_indices.scalar_type() == at::kLong);
    REQUIRE((table.replica_layout_indices.sizes() == at::IntArrayRef{2, 1}));
    REQUIRE(table.replica_layout_indices.device() == device);
    REQUIRE((host_copy<std::int64_t>(table.replica_layout_indices) == std::vector<std::int64_t>{0, 1}));
}

TEST_CASE("with two ranks, a kv layout has a replica on each rank that has a kv layout of the same id") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<block_descriptor>> descriptors{
        make_follower_descriptors(0, 1),
        make_follower_descriptors(5, 0),
    };
    std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<std::vector<std::int64_t>> indices(2);
    std::vector<std::vector<std::int64_t>> sizes(2);
    run_on_ranks(2, [&](std::size_t rank) {
        const request_table
            table = make_request_table(make_shape(), descriptors[rank], 0, at::kHalf, communicators[rank], device);
        sizes[rank] = table.replica_layout_indices.sizes().vec();
        indices[rank] = host_copy<std::int64_t>(table.replica_layout_indices);
    });

    REQUIRE((sizes[0] == std::vector<std::int64_t>{2, 2}));
    REQUIRE((sizes[1] == std::vector<std::int64_t>{2, 2}));
    REQUIRE((indices[0] == std::vector<std::int64_t>{0, 1, 1, -1}));
    REQUIRE((indices[1] == std::vector<std::int64_t>{-1, 0, 0, 1}));
}

TEST_CASE("the table has the page size, the pages of the context window and no replica with one rank") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = make_follower_descriptors(0, 1);
    const request_table table = make_request_table(make_shape(), descriptors, 0, at::kHalf, communicator(), device);

    REQUIRE(table.page_size == 16);
    REQUIRE(table.context_pages == 7);
    REQUIRE_FALSE(table.has_replica_layouts);
}

TEST_CASE("every rank has replica layouts when two ranks have a kv layout of the same id") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<std::vector<block_descriptor>>> rank_descriptors{
        {make_follower_descriptors(0, 1), make_follower_descriptors(5, 0)},
        {make_follower_descriptors(0, 1), make_follower_descriptors(5, 6)},
        {make_follower_descriptors(0, 1), make_follower_descriptors(5, 0), make_follower_descriptors(6, 7)},
    };
    const std::vector<bool> expected_replicas{true, false, true};
    for (std::size_t setup = 0; setup < rank_descriptors.size(); setup++) {
        const std::vector<std::vector<block_descriptor>>& descriptors = rank_descriptors[setup];
        std::vector<communicator> communicators = communicator::make_on_one_device(device, descriptors.size());
        std::vector<std::uint8_t> replicas(descriptors.size(), 2);
        run_on_ranks(descriptors.size(), [&](std::size_t rank) {
            const request_table
                table = make_request_table(make_shape(), descriptors[rank], 0, at::kHalf, communicators[rank], device);
            replicas[rank] = table.has_replica_layouts ? 1 : 0;
        });

        const std::uint8_t expected = expected_replicas[setup] ? 1 : 0;
        REQUIRE((replicas == std::vector<std::uint8_t>(descriptors.size(), expected)));
    }
}

}  // namespace pulsarlm::core::testing
