#include "pulsarlm/core/step_graph_set.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::int32_t scratch_slot = 3;
constexpr std::int64_t used_slots = 3;
constexpr std::size_t size_bucket = 8;

constexpr bool with_drafts = true;
constexpr bool without_drafts = false;
constexpr bool with_filters = true;
constexpr bool without_filters = false;

constexpr std::int64_t agreeing_draft_step = 1;
constexpr std::int64_t disagreeing_draft_step = 2;
constexpr std::int64_t recurrent_layout = 1;
constexpr std::int64_t recurrent_layout_offset = 4;
constexpr std::int64_t recurrent_layout_capacity = 4;

std::optional<successor_draft_model> make_draft_model(std::optional<std::int64_t> draft_step) {
    if (!draft_step.has_value()) {
        return std::nullopt;
    }
    return successor_draft_model(*draft_step);
}

std::optional<draft_sampler> make_drafter(std::optional<successor_draft_model>& draft_model, successor_head& head) {
    if (!draft_model.has_value()) {
        return std::nullopt;
    }
    return make_single_gpu_drafter(*draft_model, head);
}

std::vector<block_descriptor>
make_descriptors(const successor_model& model, const std::optional<successor_draft_model>& draft_model) {
    const std::span<const block_descriptor> model_descriptors = model.block_descriptors();
    std::vector<block_descriptor> descriptors(model_descriptors.begin(), model_descriptors.end());
    if (draft_model.has_value()) {
        const std::span<const block_descriptor> draft_descriptors = draft_model->block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    return descriptors;
}

request_table make_table(const std::vector<block_descriptor>& descriptors, bool has_draft_model) {
    request_table
        table = make_request_table(step_shape(), descriptors, has_draft_model ? vocabulary : 0, at::kFloat, device);
    table.top_k.narrow(0, 0, used_slots).fill_(std::numeric_limits<std::int64_t>::max());
    table.top_p.narrow(0, 0, used_slots).fill_(2.0);
    table.remaining_tokens.narrow(0, 0, used_slots).fill_(100);
    return table;
}

/*!
 * @brief Two tables with the same rows: the eager table, on which the test runs queue_step, and the replayed table,
 * on which the test runs a step_graph_set. Every tensor operation of the test runs on this->stream.
 */
class graph_setup {
  public:
    c10::cuda::CUDAStream stream;
    c10::cuda::CUDAStreamGuard stream_guard;
    successor_model model;
    successor_head head;
    rejection_sampler verifier = make_single_gpu_verifier();
    std::optional<successor_draft_model> draft_model;
    std::optional<draft_sampler> drafter;
    std::vector<block_descriptor> descriptors;
    request_table eager_table;
    request_table replayed_table;
    at::Tensor stop_tokens;
    std::vector<at::Tensor> blocks;
    std::vector<step_changes> eager_changes;
    std::optional<step_graph_set> graphs;

    graph_setup(model_layouts layouts, std::optional<std::int64_t> draft_step)
    : stream(c10::cuda::getStreamFromPool(false, device.index())),
      stream_guard(this->stream),
      model(layouts),
      draft_model(make_draft_model(draft_step)),
      drafter(make_drafter(this->draft_model, this->head)),
      descriptors(make_descriptors(this->model, this->draft_model)),
      eager_table(make_table(this->descriptors, this->draft_model.has_value())),
      replayed_table(make_table(this->descriptors, this->draft_model.has_value())),
      stop_tokens(at::empty({0}, at::device(device).dtype(at::kLong))) {}

    std::vector<request_table*> tables() {
        return std::vector<request_table*>{&this->eager_table, &this->replayed_table};
    }

    step_changes make_host_changes(std::size_t bucket) const {
        step_changes changes = make_step_changes(step_shape(), this->descriptors, bucket, host_device);
        changes.request_slot_ids.fill_(scratch_slot);
        changes.appended_block_slots.fill_(scratch_slot);
        changes.replaced_block_slots.fill_(scratch_slot);
        return changes;
    }

    void give_block(std::int64_t slot) {
        this->blocks.push_back(at::zeros({64}, at::device(device).dtype(at::kByte)));
        const auto block_ptr = reinterpret_cast<std::int64_t>(this->blocks.back().data_ptr());
        for (request_table* table : this->tables()) {
            table->block_ptrs[slot][0].fill_(block_ptr);
            table->block_rope_positions[slot][0].fill_(0);
            table->block_counts[slot][0].fill_(1);
        }
    }

    void set_recurrent_blocks(std::int64_t slot, const std::vector<std::int64_t>& block_ptrs) {
        for (request_table* table : this->tables()) {
            assign(table->block_ptrs[slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity), block_ptrs);
            table->block_counts[slot][recurrent_layout].fill_(recurrent_layout_capacity);
        }
    }

    void write_requests(
        const step_changes& changes,
        const std::vector<std::int32_t>& slots,
        const std::vector<std::int32_t>& input_token_counts,
        const std::vector<std::uint8_t>& reads_table_tokens,
        const std::vector<std::uint8_t>& drafts,
        const std::vector<std::uint8_t>& generates
    ) {
        const std::int64_t requests = static_cast<std::int64_t>(slots.size());
        assign(changes.request_slot_ids.narrow(0, 0, requests), slots);
        assign(changes.input_token_counts.narrow(0, 0, requests), input_token_counts);
        assign(changes.reads_table_tokens.narrow(0, 0, requests), reads_table_tokens);
        assign(changes.drafts.narrow(0, 0, requests), drafts);
        assign(changes.generates.narrow(0, 0, requests), generates);
        changes.written_block_counts.narrow(0, 0, requests).fill_(1);
        for (const std::int32_t slot : slots) {
            this->give_block(slot);
        }
    }

    void build_graphs() {
        this->graphs.emplace(
            this->replayed_table,
            this->model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            this->stop_tokens,
            step_shape(),
            this->descriptors,
            this->stream
        );
    }

    step_output run_eager(const step_changes& host_changes, bool drafts, bool filters) {
        step_changes& changes = this->eager_changes.emplace_back(make_step_changes(
            step_shape(),
            this->descriptors,
            static_cast<std::size_t>(host_changes.prefill_tokens.size(0)),
            device
        ));
        changes.buffer.copy_(host_changes.buffer);
        return queue_step(
            this->eager_table,
            changes,
            this->model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            this->stop_tokens,
            drafts ? static_cast<std::int64_t>(step_shape().draft_slots) - 1 : 0,
            filters,
            this->stream
        );
    }

    step_output run_replayed(const step_changes& host_changes, bool drafts, bool filters) {
        step_output output = make_host_step_output(step_shape());
        this->graphs->queue(host_changes, drafts, filters, output);
        return output;
    }

    void synchronize() const {
        REQUIRE(cudaStreamSynchronize(this->stream.stream()) == cudaSuccess);
    }
};

std::vector<at::Tensor> step_written_fields(const request_table& table) {
    return std::vector<at::Tensor>{
        table.tokens,
        table.draft_hidden,
        table.history_positions,
        table.rope_positions,
        table.draw_counts,
        table.remaining_tokens,
        table.block_ptrs,
        table.block_counts,
        table.block_rope_positions,
    };
}

/*!
 * @brief The rows of the slots of each field of step_written_fields on the host. The scratch row is left out, because
 * several padding entries of a step write the scratch row in an undefined order.
 */
std::vector<at::Tensor> slot_rows(const request_table& table) {
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : step_written_fields(table)) {
        rows.push_back(field.narrow(0, 0, used_slots).cpu());
    }
    return rows;
}

void require_equal_tables(const request_table& eager_table, const request_table& replayed_table) {
    const std::vector<at::Tensor> eager_rows = slot_rows(eager_table);
    const std::vector<at::Tensor> replayed_rows = slot_rows(replayed_table);
    for (std::size_t field = 0; field < eager_rows.size(); field++) {
        REQUIRE(at::equal(eager_rows[field], replayed_rows[field]));
    }
}

void require_equal_outputs(const step_output& eager_output, const step_output& replayed_output) {
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(eager_output.generated_counts);
    REQUIRE((host_copy<std::int32_t>(replayed_output.generated_counts) == counts));
    for (std::size_t request = 0; request < counts.size(); request++) {
        const auto row = static_cast<std::int64_t>(request);
        REQUIRE(
            (host_copy<std::int64_t>(replayed_output.generated_tokens[row].narrow(0, 0, counts[request])) ==
             host_copy<std::int64_t>(eager_output.generated_tokens[row].narrow(0, 0, counts[request])))
        );
    }
}

void require_equal_steps(
    graph_setup& setup,
    const step_changes& changes,
    bool drafts,
    bool filters,
    const std::vector<std::int32_t>& expected_counts
) {
    setup.build_graphs();

    const step_output eager_output = setup.run_eager(changes, drafts, filters);
    const step_output replayed_output = setup.run_replayed(changes, drafts, filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(replayed_output.generated_counts) == expected_counts));
    require_equal_outputs(eager_output, replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
}

void setup_drafting_slot_1(graph_setup& setup, const step_changes& changes) {
    setup.write_requests(changes, {1}, {2}, {true}, {true}, {true});
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
        table->history_positions[1].fill_(20);
    }
}

void setup_decoding_slot_1(graph_setup& setup, const step_changes& changes) {
    setup.write_requests(changes, {1}, {1}, {true}, {false}, {true});
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
        table->history_positions[1].fill_(20);
    }
}

void require_equal_sampling_steps(std::int64_t top_k, bool filters) {
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, changes);
    for (request_table* table : setup.tables()) {
        table->temperatures[1].fill_(1.0);
        table->top_k[1].fill_(top_k);
        table->seeds[1].fill_(1234);
    }
    setup.build_graphs();

    const step_output eager_output = setup.run_eager(changes, with_drafts, filters);
    const step_output replayed_output = setup.run_replayed(changes, with_drafts, filters);
    setup.synchronize();

    require_equal_outputs(eager_output, replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
}

}  // namespace

TEST_CASE("a replayed step whose draft is accepted equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, changes);

    require_equal_steps(setup, changes, with_drafts, without_filters, {2, 0, 0});
}

TEST_CASE("a replayed step whose draft is rejected equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, disagreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, changes);

    require_equal_steps(setup, changes, with_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step without drafts in a set with a draft sampler equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_decoding_slot_1(setup, changes);

    require_equal_steps(setup, changes, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a set without a draft sampler replays a step without drafts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, std::nullopt);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_decoding_slot_1(setup, changes);

    require_equal_steps(setup, changes, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step with a prefill chunk and a request that drafts equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup.write_requests(changes, {2, 0}, {2, 2}, {false, true}, {false, true}, {true, true});
    assign(changes.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    for (request_table* table : setup.tables()) {
        table->tokens[0].fill_(9);
    }

    require_equal_steps(setup, changes, with_drafts, without_filters, {1, 2, 0});
}

TEST_CASE("two steps queued without a wait between them equal two eager steps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes first_changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, first_changes);
    const step_changes second_changes = setup.make_host_changes(size_bucket);
    second_changes.buffer.copy_(first_changes.buffer);
    setup.build_graphs();

    const step_output first_eager_output = setup.run_eager(first_changes, with_drafts, without_filters);
    const step_output second_eager_output = setup.run_eager(second_changes, with_drafts, without_filters);
    const step_output first_replayed_output = setup.run_replayed(first_changes, with_drafts, without_filters);
    const step_output second_replayed_output = setup.run_replayed(second_changes, with_drafts, without_filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int64_t>(second_replayed_output.generated_tokens[0]) == std::vector<std::int64_t>{12, 13}));
    require_equal_outputs(first_eager_output, first_replayed_output);
    require_equal_outputs(second_eager_output, second_replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
}

TEST_CASE("a replayed step of the smallest size bucket equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(make_input_size_buckets(step_shape()).front());
    setup_decoding_slot_1(setup, changes);

    require_equal_steps(setup, changes, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step of the largest size bucket with an appended block equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(make_input_size_buckets(step_shape()).back());
    setup.write_requests(changes, {0, 1, 2}, {8, 2, 2}, {false, true, true}, {false, true, true}, {true, true, true});
    assign(changes.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0});
    changes.written_block_counts[0].fill_(2);
    changes.appended_block_slots[0].fill_(0);
    changes.appended_block_layouts[0].fill_(0);
    changes.appended_block_offsets[0].fill_(0);
    changes.appended_block_ptrs[0].fill_(4096);
    changes.appended_block_rope_positions[0].fill_(4);
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
        table->tokens[2].fill_(20);
    }

    require_equal_steps(setup, changes, with_drafts, without_filters, {1, 2, 2});
}

TEST_CASE("replayed steps with and without filters equal the eager steps with the same flag") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_equal_sampling_steps(3, with_filters);
    require_equal_sampling_steps(std::numeric_limits<std::int64_t>::max(), without_filters);
}

TEST_CASE("the host step output has the shapes of the shape, is pinned and contains zeros") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const step_output output = make_host_step_output(step_shape());

    REQUIRE((output.generated_tokens.sizes().vec() == std::vector<std::int64_t>{3, 2}));
    REQUIRE(output.generated_tokens.scalar_type() == at::kLong);
    REQUIRE(output.generated_tokens.is_cpu());
    REQUIRE(output.generated_tokens.is_pinned());
    REQUIRE(at::all(output.generated_tokens == 0).item<bool>());
    REQUIRE((output.generated_counts.sizes().vec() == std::vector<std::int64_t>{3}));
    REQUIRE(output.generated_counts.scalar_type() == at::kInt);
    REQUIRE(output.generated_counts.is_cpu());
    REQUIRE(output.generated_counts.is_pinned());
    REQUIRE(at::all(output.generated_counts == 0).item<bool>());
}

TEST_CASE(
    "a replayed step whose draft is rejected turns the draft slots of a recurrent state layout like the eager "
    "step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, changes);
    for (request_table* table : setup.tables()) {
        table->history_positions[1].fill_(5);
    }
    setup.set_recurrent_blocks(1, {700, 701, 702, 703});

    require_equal_steps(setup, changes, with_drafts, without_filters, {1, 0, 0});
    REQUIRE(
        (host_copy<std::int64_t>(
             setup.replayed_table.block_ptrs[1].narrow(0, recurrent_layout_offset, recurrent_layout_capacity)
         ) == std::vector<std::int64_t>{701, 700, 702, 703})
    );
}

TEST_CASE("the capture of the graphs leaves the table unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv_and_recurrent_state, agreeing_draft_step);
    const step_changes changes = setup.make_host_changes(size_bucket);
    setup_drafting_slot_1(setup, changes);
    setup.set_recurrent_blocks(1, {700, 701, 702, 703});
    const std::vector<at::Tensor> rows_before = slot_rows(setup.replayed_table);

    setup.build_graphs();
    setup.synchronize();

    const std::vector<at::Tensor> rows_after = slot_rows(setup.replayed_table);
    for (std::size_t field = 0; field < rows_before.size(); field++) {
        REQUIRE(at::equal(rows_after[field], rows_before[field]));
    }
}

TEST_CASE("two threads that capture their graphs at the same time both replay a step that equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constexpr std::size_t captures = 5;
    std::array<std::string, 2> failures;
    std::array<std::vector<std::int32_t>, 2> counts;
    std::array<bool, 2> tables_are_equal{false, false};
    std::barrier start(2);
    const auto capture_and_replay = [&](std::size_t thread) {
        try {
            graph_setup setup(model_layouts::kv, agreeing_draft_step);
            const step_changes changes = setup.make_host_changes(size_bucket);
            setup_drafting_slot_1(setup, changes);
            start.arrive_and_wait();
            for (std::size_t capture = 0; capture < captures; capture++) {
                setup.build_graphs();
            }
            const step_output eager_output = setup.run_eager(changes, with_drafts, without_filters);
            const step_output replayed_output = setup.run_replayed(changes, with_drafts, without_filters);
            if (cudaStreamSynchronize(setup.stream.stream()) != cudaSuccess) {
                failures[thread] = "the stream reported an error";
                return;
            }
            counts[thread] = host_copy<std::int32_t>(replayed_output.generated_counts);
            const std::vector<at::Tensor> eager_rows = slot_rows(setup.eager_table);
            const std::vector<at::Tensor> replayed_rows = slot_rows(setup.replayed_table);
            bool equal = host_copy<std::int32_t>(eager_output.generated_counts) == counts[thread];
            for (std::size_t field = 0; field < eager_rows.size(); field++) {
                equal = equal && at::equal(eager_rows[field], replayed_rows[field]);
            }
            tables_are_equal[thread] = equal;
        } catch (const std::exception& error) {
            failures[thread] = error.what();
        }
    };
    std::thread first(capture_and_replay, 0);
    std::thread second(capture_and_replay, 1);
    first.join();
    second.join();

    for (std::size_t thread = 0; thread < 2; thread++) {
        REQUIRE(failures[thread] == "");
        REQUIRE((counts[thread] == std::vector<std::int32_t>{2, 0, 0}));
        REQUIRE(tables_are_equal[thread]);
    }
}

}  // namespace pulsarlm::core::testing
