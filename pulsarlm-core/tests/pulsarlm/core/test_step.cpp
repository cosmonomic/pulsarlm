#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_slot = 3;
constexpr std::int64_t used_slots = 3;

constexpr std::int64_t no_drafts = 0;
constexpr std::int64_t one_draft = 1;
constexpr std::int64_t agreeing_draft_step = 1;
constexpr std::int64_t disagreeing_draft_step = 2;
constexpr std::size_t kv_layout = 0;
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
    return make_single_gpu_drafter(*draft_model, head, kv_layout);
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

class step_setup {
  public:
    successor_model model;
    successor_head head;
    rejection_sampler verifier = make_single_gpu_verifier();
    std::optional<successor_draft_model> draft_model;
    std::optional<draft_sampler> drafter;
    std::vector<block_descriptor> descriptors;
    request_table table;
    step_changes changes;
    at::Tensor stop_tokens;
    std::vector<at::Tensor> blocks;

    step_setup()
    : step_setup(model_layouts::kv, std::nullopt) {}

    step_setup(model_layouts layouts, std::optional<std::int64_t> draft_step)
    : model(layouts),
      draft_model(make_draft_model(draft_step)),
      drafter(make_drafter(this->draft_model, this->head)),
      descriptors(make_descriptors(this->model, this->draft_model)),
      table(make_request_table(step_shape(), this->descriptors, vocabulary, at::kFloat, device)),
      changes(make_step_changes(step_shape(), this->descriptors, size_bucket, device)),
      stop_tokens(at::empty({0}, at::device(device).dtype(at::kLong))) {
        this->changes.request_slot_ids.fill_(scratch_slot);
        this->changes.appended_block_slots.fill_(scratch_slot);
        this->changes.replaced_block_slots.fill_(scratch_slot);
        this->table.top_k.narrow(0, 0, used_slots).fill_(std::numeric_limits<std::int64_t>::max());
        this->table.top_p.narrow(0, 0, used_slots).fill_(2.0);
        this->table.remaining_tokens.narrow(0, 0, used_slots).fill_(100);
    }

    void give_block(std::int64_t slot) {
        this->blocks.push_back(at::zeros({64}, at::device(device).dtype(at::kByte)));
        this->table.block_ptrs[slot][0].fill_(reinterpret_cast<std::int64_t>(this->blocks.back().data_ptr()));
        this->table.block_rope_positions[slot][0].fill_(0);
        this->table.block_counts[slot][0].fill_(1);
    }

    void set_recurrent_blocks(std::int64_t slot, const std::vector<std::int64_t>& block_ptrs) {
        assign(this->table.block_ptrs[slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity), block_ptrs);
        this->table.block_counts[slot][recurrent_layout].fill_(recurrent_layout_capacity);
    }

    std::vector<std::int64_t> recurrent_blocks(std::int64_t slot) const {
        return host_copy<std::int64_t>(
            this->table.block_ptrs[slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity)
        );
    }

    void write_requests(
        const std::vector<std::int32_t>& slots,
        const std::vector<std::int32_t>& input_token_counts,
        const std::vector<std::uint8_t>& reads_table_tokens,
        const std::vector<std::uint8_t>& generates
    ) {
        const std::int64_t requests = static_cast<std::int64_t>(slots.size());
        assign(this->changes.request_slot_ids.narrow(0, 0, requests), slots);
        assign(this->changes.input_token_counts.narrow(0, 0, requests), input_token_counts);
        assign(this->changes.reads_table_tokens.narrow(0, 0, requests), reads_table_tokens);
        assign(this->changes.generates.narrow(0, 0, requests), generates);
        this->changes.written_block_counts.narrow(0, 0, requests).fill_(1);
        for (const std::int32_t slot : slots) {
            this->give_block(slot);
        }
    }

    step_output run(std::int64_t num_drafts) {
        return queue_step(
            this->table,
            this->changes,
            this->model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            this->stop_tokens,
            num_drafts,
            false,
            c10::cuda::getCurrentCUDAStream()
        );
    }
};

std::int64_t entry(const at::Tensor& tensor, std::int64_t row) {
    return tensor[row].item<std::int64_t>();
}

std::int64_t first_generated_token(const step_output& output, std::int64_t request) {
    return output.generated_tokens[request][0].item<std::int64_t>();
}

void setup_prefill_chunk_of_slot_0(step_setup& setup, std::uint8_t generates) {
    setup.write_requests({0}, {3}, {false}, {generates});
    assign(setup.changes.prefill_tokens, std::vector<std::int64_t>{5, 6, 7, 0, 0, 0, 0, 0});
    setup.table.history_positions[0].fill_(10);
    setup.table.rope_positions[0].fill_(10);
}

void setup_decoding_slot_1(step_setup& setup) {
    setup.write_requests({1}, {1}, {true}, {true});
    setup.table.tokens[1][0].fill_(9);
    setup.table.history_positions[1].fill_(20);
}

void setup_two_requests(step_setup& setup) {
    setup.write_requests({2, 0}, {2, 1}, {false, true}, {true, true});
    assign(setup.changes.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.table.tokens[0][0].fill_(9);
    setup.table.tokens[1][0].fill_(4);
    setup.table.history_positions[1].fill_(7);
    setup.table.rope_positions[1].fill_(7);
    setup.table.draw_counts[1].fill_(3);
    setup.table.remaining_tokens[1].fill_(50);
}

void set_input_token_count_of_first_request(step_setup& setup, std::int32_t input_token_count) {
    setup.changes.input_token_counts[0].fill_(input_token_count);
}

void decode_slot_1_and_verify_its_draft(
    step_setup& setup,
    std::int64_t first_history_position,
    std::int64_t second_history_position,
    const std::vector<std::int64_t>& recurrent_block_ptrs
) {
    setup_decoding_slot_1(setup);
    setup.table.history_positions[1].fill_(first_history_position);
    setup.set_recurrent_blocks(1, recurrent_block_ptrs);
    setup.run(one_draft);
    setup.set_recurrent_blocks(1, recurrent_block_ptrs);
    setup.table.history_positions[1].fill_(second_history_position);
    set_input_token_count_of_first_request(setup, 2);
    setup.run(one_draft);
}

std::vector<at::Tensor> per_slot_fields(const request_table& table) {
    return std::vector<at::Tensor>{
        table.block_ptrs,
        table.block_rope_positions,
        table.block_counts,
        table.temperatures,
        table.top_k,
        table.top_p,
        table.seeds,
        table.tokens,
        table.draft_counts,
        table.draft_logits,
        table.history_positions,
        table.rope_positions,
        table.draw_counts,
        table.remaining_tokens,
    };
}

const std::vector<std::int64_t> slots_outside_step{0, 2};

void fill_distinct_rows(const request_table& table) {
    const std::vector<at::Tensor> fields = per_slot_fields(table);
    for (std::size_t field = 0; field < fields.size(); field++) {
        for (const std::int64_t slot : slots_outside_step) {
            fields[field][slot].fill_(static_cast<std::int64_t>(1 + 10 * field) + slot);
        }
    }
}

std::vector<at::Tensor> rows_outside_step(const request_table& table) {
    const at::Tensor slots = at::tensor(slots_outside_step).to(device);
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : per_slot_fields(table)) {
        rows.push_back(field.index_select(0, slots).cpu());
    }
    return rows;
}

}  // namespace

TEST_CASE("a prefill chunk that completes generates the successor of its last token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_slot_0(setup, true);

    const step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 8);
    REQUIRE(setup.table.tokens[0][0].item<std::int64_t>() == 8);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
    REQUIRE(entry(setup.table.rope_positions, 0) == 13);
    REQUIRE(entry(setup.table.draw_counts, 0) == 1);
    REQUIRE(entry(setup.table.remaining_tokens, 0) == 99);
    REQUIRE(entry(setup.table.draft_counts, 0) == 0);
}

TEST_CASE("a prefill chunk that does not complete generates nothing and takes its next prefill token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_slot_0(setup, false);
    setup.changes.next_prefill_tokens[0].fill_(21);

    const step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 0);
    REQUIRE(setup.table.tokens[0][0].item<std::int64_t>() == 21);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
    REQUIRE(entry(setup.table.draw_counts, 0) == 0);
    REQUIRE(entry(setup.table.remaining_tokens, 0) == 100);
}

TEST_CASE("a decoding request generates the successor of its next input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_slot_1(setup);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
    REQUIRE(entry(setup.table.draw_counts, 1) == 1);
}

TEST_CASE("two steps on one table continue from the token of the first step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_slot_1(setup);

    setup.run(no_drafts);
    setup.run(no_drafts);

    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 11);
    REQUIRE(entry(setup.table.history_positions, 1) == 22);
    REQUIRE(entry(setup.table.draw_counts, 1) == 2);
    REQUIRE(entry(setup.table.remaining_tokens, 1) == 98);
}

TEST_CASE("the requests of a step report in step order and update their own slots") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_two_requests(setup);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 7);
    REQUIRE(first_generated_token(output, 1) == 10);
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(setup.table.tokens[2][0].item<std::int64_t>() == 7);
    REQUIRE(setup.table.tokens[0][0].item<std::int64_t>() == 10);
    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 4);
    REQUIRE(entry(setup.table.history_positions, 1) == 7);
    REQUIRE(entry(setup.table.rope_positions, 1) == 7);
    REQUIRE(entry(setup.table.draw_counts, 1) == 3);
    REQUIRE(entry(setup.table.remaining_tokens, 1) == 50);
}

TEST_CASE("the model receives the tokens of the table and of the prefill chunks in step order") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_two_requests(setup);

    setup.run(no_drafts);

    REQUIRE(
        (host_copy<std::int64_t>(setup.model.last_batch.request_token_ids.narrow(0, 0, 3)) ==
         std::vector<std::int64_t>{5, 6, 9})
    );
}

TEST_CASE("a token wraps around at the end of the vocabulary") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_slot_1(setup);
    setup.table.tokens[1][0].fill_(31);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 0);
}

TEST_CASE("the padding entries of a step change no other slot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_slot_1(setup);
    fill_distinct_rows(setup.table);
    const std::vector<at::Tensor> rows_before = rows_outside_step(setup.table);

    const step_output output = setup.run(no_drafts);

    const std::vector<at::Tensor> rows_after = rows_outside_step(setup.table);
    for (std::size_t field = 0; field < rows_before.size(); field++) {
        REQUIRE(at::equal(rows_after[field], rows_before[field]));
    }
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE(first_generated_token(output, 0) == 10);
}

TEST_CASE("a step that drafts writes the draft token and its count to the table") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_decoding_slot_1(setup);

    const step_output output = setup.run(one_draft);

    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 10);
    REQUIRE(setup.table.tokens[1][1].item<std::int64_t>() == 11);
    REQUIRE(entry(setup.table.draft_counts, 1) == 1);
}

TEST_CASE("the next step accepts a draft that the model agrees with") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_decoding_slot_1(setup);
    setup.run(one_draft);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
    set_input_token_count_of_first_request(setup, 2);

    const step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 2);
    REQUIRE(output.generated_tokens[0][0].item<std::int64_t>() == 11);
    REQUIRE(output.generated_tokens[0][1].item<std::int64_t>() == 12);
    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 12);
    REQUIRE(setup.table.tokens[1][1].item<std::int64_t>() == 13);
    REQUIRE(entry(setup.table.history_positions, 1) == 23);
    REQUIRE(entry(setup.table.draw_counts, 1) == 3);
}

TEST_CASE("the next step rejects a draft that the model disagrees with") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, disagreeing_draft_step);
    setup_decoding_slot_1(setup);
    setup.run(one_draft);
    REQUIRE(setup.table.tokens[1][1].item<std::int64_t>() == 12);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
    set_input_token_count_of_first_request(setup, 2);

    const step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 11);
    REQUIRE(setup.table.tokens[1][0].item<std::int64_t>() == 11);
    REQUIRE(entry(setup.table.history_positions, 1) == 22);
}

TEST_CASE("a prefill chunk that does not complete drafts nothing that the table keeps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup.write_requests({0}, {2}, {false}, {false});
    assign(setup.changes.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.changes.next_prefill_tokens[0].fill_(7);

    setup.run(one_draft);

    REQUIRE(entry(setup.table.draft_counts, 0) == 0);
}

TEST_CASE("a rejected draft moves the state after the kept token to the last draft slot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);

    decode_slot_1_and_verify_its_draft(setup, 0, 5, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{701, 700, 702, 703}));
}

TEST_CASE("an accepted draft leaves the draft slots in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, agreeing_draft_step);

    decode_slot_1_and_verify_its_draft(setup, 0, 5, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("a prefill chunk leaves every block of a recurrent state layout in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, std::nullopt);
    setup_prefill_chunk_of_slot_0(setup, true);
    setup.table.history_positions[0].fill_(1);
    setup.table.rope_positions[0].fill_(1);
    setup.set_recurrent_blocks(0, {700, 701, 702, 703});

    setup.run(no_drafts);

    REQUIRE((setup.recurrent_blocks(0) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("a rejected draft turns the draft slots and leaves the other blocks of the layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);

    decode_slot_1_and_verify_its_draft(setup, 2, 2, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{701, 700, 702, 703}));
}

TEST_CASE("an accepted draft at the end of a page leaves every block of a recurrent state layout in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, agreeing_draft_step);

    decode_slot_1_and_verify_its_draft(setup, 2, 2, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("the draft slots of a request outside the step stay in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);
    setup.set_recurrent_blocks(0, {700, 701, 702, 703});

    decode_slot_1_and_verify_its_draft(setup, 0, 5, {800, 801, 802, 803});

    REQUIRE((setup.recurrent_blocks(0) == std::vector<std::int64_t>{700, 701, 702, 703}));
    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{801, 800, 802, 803}));
}

}  // namespace pulsarlm::core::testing
