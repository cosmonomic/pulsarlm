#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/eviction.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_request_id = 3;
constexpr std::int64_t used_request_ids = 3;

constexpr std::int64_t no_drafts = 0;
constexpr std::int64_t one_draft = 1;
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

class step_setup {
  public:
    successor_model model;
    successor_head head;
    rejection_sampler verifier = make_single_gpu_verifier();
    std::optional<successor_draft_model> draft_model;
    std::optional<draft_sampler> drafter;
    std::vector<block_descriptor> descriptors;
    request_table table;
    step_change change;
    at::Tensor stop_tokens;
    std::vector<at::Tensor> blocks;

    step_setup()
    : step_setup(model_layouts::kv, std::nullopt) {}

    step_setup(model_layouts layouts, std::optional<std::int64_t> draft_step)
    : model(layouts),
      draft_model(make_draft_model(draft_step)),
      drafter(make_drafter(this->draft_model, this->head)),
      descriptors(make_descriptors(this->model, this->draft_model)),
      table(make_request_table(
          step_shape(),
          this->descriptors,
          this->draft_model.has_value() ? vocabulary : 0,
          at::kFloat,
          communicator(),
          device
      )),
      change(make_step_change(step_shape(), this->descriptors, size_bucket, device)),
      stop_tokens(at::empty({0}, at::device(device).dtype(at::kLong))) {
        this->change.request_ids.fill_(scratch_request_id);
        this->change.evicting_request_ids.fill_(scratch_request_id);
        this->change.appended_block_request_ids.fill_(scratch_request_id);
        this->change.replaced_block_request_ids.fill_(scratch_request_id);
        this->table.top_k.narrow(0, 0, used_request_ids).fill_(std::numeric_limits<std::int64_t>::max());
        this->table.top_p.narrow(0, 0, used_request_ids).fill_(2.0);
        this->table.remaining_tokens.narrow(0, 0, used_request_ids).fill_(100);
    }

    void give_block(std::int64_t request_id) {
        this->blocks.push_back(at::zeros({64}, at::device(device).dtype(at::kByte)));
        this->table.block_ptrs[request_id][0].fill_(reinterpret_cast<std::int64_t>(this->blocks.back().data_ptr()));
        this->table.block_rope_positions[request_id][0].fill_(0);
        this->table.block_counts[request_id][0].fill_(1);
    }

    void set_recurrent_blocks(std::int64_t request_id, const std::vector<std::int64_t>& block_ptrs) {
        assign(
            this->table.block_ptrs[request_id].narrow(0, recurrent_layout_offset, recurrent_layout_capacity),
            block_ptrs
        );
        this->table.block_counts[request_id][recurrent_layout].fill_(recurrent_layout_capacity);
    }

    std::vector<std::int64_t> recurrent_blocks(std::int64_t request_id) const {
        return host_copy<std::int64_t>(
            this->table.block_ptrs[request_id].narrow(0, recurrent_layout_offset, recurrent_layout_capacity)
        );
    }

    void write_requests(
        const std::vector<std::int32_t>& request_ids,
        const std::vector<std::int32_t>& input_token_counts,
        const std::vector<std::uint8_t>& reads_table_tokens,
        const std::vector<std::uint8_t>& drafts,
        const std::vector<std::uint8_t>& generates
    ) {
        const std::int64_t requests = static_cast<std::int64_t>(request_ids.size());
        assign(this->change.request_ids.narrow(0, 0, requests), request_ids);
        assign(this->change.input_token_counts.narrow(0, 0, requests), input_token_counts);
        assign(this->change.reads_table_tokens.narrow(0, 0, requests), reads_table_tokens);
        assign(this->change.drafts.narrow(0, 0, requests), drafts);
        assign(this->change.generates.narrow(0, 0, requests), generates);
        this->change.written_block_counts.narrow(0, 0, requests).fill_(1);
        for (const std::int32_t request_id : request_ids) {
            this->give_block(request_id);
        }
    }

    step_output run(std::int64_t num_drafts) {
        return this->run_model(this->model, num_drafts);
    }

    step_output run_model(pulsarlm::model& stepped_model, std::int64_t num_drafts) {
        return queue_step(
            this->table,
            this->change,
            stepped_model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            communicator(),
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

std::vector<std::int64_t> generated_tokens(const step_output& output, std::int64_t request, std::int64_t count) {
    return host_copy<std::int64_t>(output.generated_tokens[request].narrow(0, 0, count));
}

/*!
 * @brief The input tokens of every request in the last pass that the draft model received, in request order.
 */
std::vector<std::int64_t> last_pass_tokens(const successor_draft_model& draft_model) {
    const batch& pass = draft_model.passes.back();
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(pass.request_offsets);
    return host_copy<std::int64_t>(pass.request_token_ids.narrow(0, 0, offsets.back()));
}

at::Tensor one_hot_row(std::int64_t token) {
    return one_hot_tokens(at::tensor(std::vector<std::int64_t>{token})).squeeze(0);
}

void setup_prefill_chunk_of_request_0(step_setup& setup, std::uint8_t generates) {
    setup.write_requests({0}, {3}, {false}, {false}, {generates});
    assign(setup.change.prefill_tokens, std::vector<std::int64_t>{5, 6, 7, 0, 0, 0, 0, 0});
    setup.table.history_positions[0].fill_(10);
    setup.table.rope_positions[0].fill_(10);
}

void setup_decoding_request_1(step_setup& setup) {
    setup.write_requests({1}, {1}, {true}, {false}, {true});
    setup.table.tokens[1].fill_(9);
    setup.table.history_positions[1].fill_(20);
}

void setup_drafting_request_1(step_setup& setup) {
    setup.write_requests({1}, {2}, {true}, {true}, {true});
    setup.table.tokens[1].fill_(9);
    setup.table.history_positions[1].fill_(20);
}

void setup_two_requests(step_setup& setup) {
    setup.write_requests({2, 0}, {2, 1}, {false, true}, {false, false}, {true, true});
    assign(setup.change.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.table.tokens[0].fill_(9);
    setup.table.tokens[1].fill_(4);
    setup.table.history_positions[1].fill_(7);
    setup.table.rope_positions[1].fill_(7);
    setup.table.draw_counts[1].fill_(3);
    setup.table.remaining_tokens[1].fill_(50);
}

void draft_once_in_request_1(
    step_setup& setup,
    std::int64_t history_position,
    const std::vector<std::int64_t>& recurrent_block_ptrs
) {
    setup_drafting_request_1(setup);
    setup.table.history_positions[1].fill_(history_position);
    setup.set_recurrent_blocks(1, recurrent_block_ptrs);
    setup.run(one_draft);
}

/*!
 * @brief Sets the eviction policy of the request request_id to a policy that evicts by its score, with cycles of
 * cycle_tokens tokens, a mass window of mass_tokens tokens and the decay a, and sets the accumulated mass and norm of
 * the first block of layout 0 of the request.
 */
void set_mass_policy(
    step_setup& setup,
    std::int64_t request_id,
    std::int64_t cycle_tokens,
    std::int64_t mass_tokens,
    double a,
    float mass_sum,
    float mass_norm
) {
    setup.table.cycle_tokens[request_id].fill_(cycle_tokens);
    setup.table.mass_tokens[request_id].fill_(mass_tokens);
    setup.table.threshold_quantiles[request_id].fill_(0.0);
    setup.table.attention_mass_decays[request_id].fill_(a);
    setup.table.mass_sums[request_id][0].fill_(mass_sum);
    setup.table.mass_norms[request_id][0].fill_(mass_norm);
}

/*!
 * @brief A model that gives every block the mass 0.5 and the norm 1.5 in column 0, and NaN in column 1, which no
 * request of the tests reads.
 */
constant_mass_model make_column_0_mass_model() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return constant_mass_model(
        at::tensor(std::vector<float>{0.5F, nan}).to(device),
        at::tensor(std::vector<float>{1.5F, nan}).to(device)
    );
}

bool close_to(float actual, double expected) {
    return std::abs(static_cast<double>(actual) - expected) <= 1e-5 * std::abs(expected);
}

std::vector<at::Tensor> per_request_fields(const request_table& table) {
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

const std::vector<std::int64_t> request_ids_outside_step{0, 2};

void fill_distinct_rows(const request_table& table) {
    const std::vector<at::Tensor> fields = per_request_fields(table);
    for (std::size_t field = 0; field < fields.size(); field++) {
        for (const std::int64_t request_id : request_ids_outside_step) {
            fields[field][request_id].fill_(static_cast<std::int64_t>(1 + 10 * field) + request_id);
        }
    }
}

std::vector<at::Tensor> rows_outside_step(const request_table& table) {
    const at::Tensor request_ids = at::tensor(request_ids_outside_step).to(device);
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : per_request_fields(table)) {
        rows.push_back(field.index_select(0, request_ids).cpu());
    }
    return rows;
}

/*!
 * @return Whether the rows of the requests of first and second have the same bytes in every field, and every other
 * tensor too. The scratch row is left out, because its contents have no meaning.
 */
bool equal_request_rows(const request_table& first, const request_table& second) {
    const std::vector<at::Tensor> first_fields = table_fields(first);
    const std::vector<at::Tensor> second_fields = table_fields(second);
    for (std::size_t field = 0; field < first_fields.size(); field++) {
        at::Tensor first_field = first_fields[field].cpu();
        at::Tensor second_field = second_fields[field].cpu();
        if (first_field.dim() >= 1 && first_field.size(0) == first.block_counts.size(0)) {
            first_field = first_field.narrow(0, 0, used_request_ids);
            second_field = second_field.narrow(0, 0, used_request_ids);
        }
        if (!at::equal(
                first_field.contiguous().flatten().view(at::kByte),
                second_field.contiguous().flatten().view(at::kByte)
            )) {
            return false;
        }
    }
    return true;
}

/*!
 * @brief A prefill chunk of 4 tokens of the request with the request id 0 after pages 0 and 1, which ends a cycle of 4
 * tokens of a request with the capacity of 2 pages and without a threshold. The step appends the block 102 of page 2.
 */
void setup_prefill_chunk_at_cycle_end(step_setup& setup) {
    setup.write_requests({0}, {4}, {false}, {false}, {true});
    assign(setup.change.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 0, 0, 0, 0});
    assign(setup.table.block_ptrs[0].narrow(0, 0, 2), std::vector<std::int64_t>{100, 101});
    assign(setup.table.block_rope_positions[0].narrow(0, 0, 2), std::vector<std::int32_t>{0, 4});
    setup.table.block_counts[0][0].fill_(2);
    setup.change.appended_block_request_ids[0].fill_(0);
    setup.change.appended_block_layouts[0].fill_(0);
    setup.change.appended_block_offsets[0].fill_(0);
    setup.change.appended_block_ptrs[0].fill_(102);
    setup.table.history_positions[0].fill_(8);
    setup.table.rope_positions[0].fill_(8);
    setup.table.cycle_tokens[0].fill_(4);
    setup.table.mass_tokens[0].fill_(4);
    setup.table.working_pages[0].fill_(1);
    setup.table.capacity_pages[0].fill_(2);
    setup.table.min_samples[0].fill_(2);
}

}  // namespace

TEST_CASE("a prefill chunk that completes generates the successor of its last token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_request_0(setup, true);

    const step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 8);
    REQUIRE(entry(setup.table.tokens, 0) == 8);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
    REQUIRE(entry(setup.table.rope_positions, 0) == 13);
    REQUIRE(entry(setup.table.draw_counts, 0) == 1);
    REQUIRE(entry(setup.table.remaining_tokens, 0) == 99);
}

TEST_CASE("a prefill chunk that does not complete generates nothing and keeps the token of the table") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_request_0(setup, false);
    setup.table.tokens[0].fill_(77);

    const step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 0);
    REQUIRE(entry(setup.table.tokens, 0) == 77);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
    REQUIRE(entry(setup.table.draw_counts, 0) == 0);
    REQUIRE(entry(setup.table.remaining_tokens, 0) == 100);
}

TEST_CASE("a decoding request generates the successor of its next input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_request_1(setup);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(entry(setup.table.tokens, 1) == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
    REQUIRE(entry(setup.table.draw_counts, 1) == 1);
}

TEST_CASE("two steps on one table continue from the token of the first step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_request_1(setup);

    setup.run(no_drafts);
    setup.run(no_drafts);

    REQUIRE(entry(setup.table.tokens, 1) == 11);
    REQUIRE(entry(setup.table.history_positions, 1) == 22);
    REQUIRE(entry(setup.table.draw_counts, 1) == 2);
    REQUIRE(entry(setup.table.remaining_tokens, 1) == 98);
}

TEST_CASE("the requests of a step report in step order and update their own rows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_two_requests(setup);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 7);
    REQUIRE(first_generated_token(output, 1) == 10);
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(entry(setup.table.tokens, 2) == 7);
    REQUIRE(entry(setup.table.tokens, 0) == 10);
    REQUIRE(entry(setup.table.tokens, 1) == 4);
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
    setup_decoding_request_1(setup);
    setup.table.tokens[1].fill_(31);

    const step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 0);
}

TEST_CASE("the padding entries of a step change no other row") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_request_1(setup);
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

TEST_CASE("a request that drafts verifies its drafts in the same step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(setup);

    const step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 2);
    REQUIRE((generated_tokens(output, 0, 2) == std::vector<std::int64_t>{10, 11}));
    REQUIRE(entry(setup.table.tokens, 1) == 11);
    REQUIRE(entry(setup.table.history_positions, 1) == 22);
    REQUIRE(entry(setup.table.draw_counts, 1) == 2);
}

TEST_CASE("a wrong draft is rejected in the same step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, disagreeing_draft_step);
    setup_drafting_request_1(setup);

    const step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(setup.table.tokens, 1) == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
}

TEST_CASE("the model receives the draft tokens after the token of the table") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(setup);

    setup.run(one_draft);

    REQUIRE(
        (host_copy<std::int64_t>(setup.model.last_batch.request_token_ids.narrow(0, 0, 2)) ==
         std::vector<std::int64_t>{9, 10})
    );
}

TEST_CASE("a request that does not draft in a step with drafts generates one token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup.write_requests({0, 1}, {2, 1}, {true, true}, {true, false}, {true, true});
    setup.table.tokens[0].fill_(9);
    setup.table.tokens[1].fill_(4);

    const step_output output = setup.run(one_draft);

    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{2, 1, 0}));
    REQUIRE((generated_tokens(output, 0, 2) == std::vector<std::int64_t>{10, 11}));
    REQUIRE(first_generated_token(output, 1) == 5);
    REQUIRE(entry(setup.table.tokens, 0) == 11);
    REQUIRE(entry(setup.table.tokens, 1) == 5);
}

TEST_CASE("a prefill chunk and a request that drafts share one step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup.write_requests({2, 0}, {2, 2}, {false, true}, {false, true}, {true, true});
    assign(setup.change.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.table.tokens[0].fill_(9);

    const step_output output = setup.run(one_draft);

    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 2, 0}));
    REQUIRE(first_generated_token(output, 0) == 7);
    REQUIRE((generated_tokens(output, 1, 2) == std::vector<std::int64_t>{10, 11}));
    REQUIRE(
        (host_copy<std::int64_t>(setup.model.last_batch.request_token_ids.narrow(0, 0, 4)) ==
         std::vector<std::int64_t>{5, 6, 9, 10})
    );
}

TEST_CASE("the step stores the draft hidden state of the last kept token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup rejecting_setup(model_layouts::kv, disagreeing_draft_step);
    setup_drafting_request_1(rejecting_setup);
    step_setup accepting_setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(accepting_setup);

    rejecting_setup.run(one_draft);
    accepting_setup.run(one_draft);

    REQUIRE(at::equal(rejecting_setup.table.draft_hidden[1].cpu(), one_hot_row(9)));
    REQUIRE(at::equal(accepting_setup.table.draft_hidden[1].cpu(), one_hot_row(10)));
}

TEST_CASE("the draft model writes the keys of the kept tokens after the verification") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup rejecting_setup(model_layouts::kv, disagreeing_draft_step);
    setup_drafting_request_1(rejecting_setup);
    step_setup accepting_setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(accepting_setup);
    step_setup prefill_setup(model_layouts::kv, agreeing_draft_step);
    setup_prefill_chunk_of_request_0(prefill_setup, true);

    rejecting_setup.run(one_draft);
    accepting_setup.run(one_draft);
    prefill_setup.run(no_drafts);

    REQUIRE(rejecting_setup.draft_model->passes.size() == 2);
    REQUIRE((last_pass_tokens(*rejecting_setup.draft_model) == std::vector<std::int64_t>{9}));
    REQUIRE(accepting_setup.draft_model->passes.size() == 2);
    REQUIRE((last_pass_tokens(*accepting_setup.draft_model) == std::vector<std::int64_t>{9, 10}));
    REQUIRE(prefill_setup.draft_model->passes.size() == 1);
    REQUIRE((last_pass_tokens(*prefill_setup.draft_model) == std::vector<std::int64_t>{5, 6, 7}));
}

TEST_CASE("a rejected draft moves the state after the kept token to the last step block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);

    draft_once_in_request_1(setup, 5, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{701, 700, 702, 703}));
}

TEST_CASE("an accepted draft leaves the step blocks in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, agreeing_draft_step);

    draft_once_in_request_1(setup, 5, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("a prefill chunk leaves every block of a recurrent state layout in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, std::nullopt);
    setup_prefill_chunk_of_request_0(setup, true);
    setup.table.history_positions[0].fill_(1);
    setup.table.rope_positions[0].fill_(1);
    setup.set_recurrent_blocks(0, {700, 701, 702, 703});

    setup.run(no_drafts);

    REQUIRE((setup.recurrent_blocks(0) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("a rejected draft turns the step blocks and leaves the other blocks of the layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);

    draft_once_in_request_1(setup, 2, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{701, 700, 702, 703}));
}

TEST_CASE("an accepted draft at the end of a page leaves every block of a recurrent state layout in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, agreeing_draft_step);

    draft_once_in_request_1(setup, 2, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("the step blocks of a request outside the step stay in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);
    setup.set_recurrent_blocks(0, {700, 701, 702, 703});

    draft_once_in_request_1(setup, 5, {800, 801, 802, 803});

    REQUIRE((setup.recurrent_blocks(0) == std::vector<std::int64_t>{700, 701, 702, 703}));
    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{801, 800, 802, 803}));
}

TEST_CASE("a step on a table without eviction policies leaves the accumulated mass 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_request_0(setup, true);

    setup.run(no_drafts);

    REQUIRE_FALSE(at::any(setup.table.mass_sums != 0).item<bool>());
    REQUIRE_FALSE(at::any(setup.table.mass_norms != 0).item<bool>());
}

TEST_CASE("a prefill chunk inside its mass window adds the mass of column 0 to the decayed accumulated mass") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    constant_mass_model mass_model = make_column_0_mass_model();
    setup_prefill_chunk_of_request_0(setup, true);
    set_mass_policy(setup, 0, 16, 8, 0.25, 2.0F, 4.0F);

    setup.run_model(mass_model, no_drafts);

    const std::vector<float> sums = host_copy<float>(setup.table.mass_sums[0]);
    const std::vector<float> norms = host_copy<float>(setup.table.mass_norms[0]);
    REQUIRE(close_to(sums[0], 2.0 * std::pow(0.75, 3) + 0.5));
    REQUIRE(close_to(norms[0], 4.0 * std::pow(0.75, 3) + 1.5));
    REQUIRE((std::vector<float>(sums.begin() + 1, sums.end()) == std::vector<float>(sums.size() - 1, 0.0F)));
    REQUIRE((std::vector<float>(norms.begin() + 1, norms.end()) == std::vector<float>(norms.size() - 1, 0.0F)));
}

TEST_CASE("a request with a rejected draft adds the mass of its kept token to the decayed accumulated mass") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, disagreeing_draft_step);
    constant_mass_model mass_model = make_column_0_mass_model();
    setup_drafting_request_1(setup);
    set_mass_policy(setup, 1, 24, 8, 0.25, 2.0F, 4.0F);

    const step_output output = setup.run_model(mass_model, one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    const std::vector<float> sums = host_copy<float>(setup.table.mass_sums[1]);
    const std::vector<float> norms = host_copy<float>(setup.table.mass_norms[1]);
    REQUIRE(close_to(sums[0], 2.0 * 0.75 + 0.25 * 0.5));
    REQUIRE(close_to(norms[0], 4.0 * 0.75 + 0.25 * 1.5));
    REQUIRE((std::vector<float>(sums.begin() + 1, sums.end()) == std::vector<float>(sums.size() - 1, 0.0F)));
    REQUIRE((std::vector<float>(norms.begin() + 1, norms.end()) == std::vector<float>(norms.size() - 1, 0.0F)));
}

}  // namespace pulsarlm::core::testing

namespace pulsarlm::core::testing {

TEST_CASE("a step evicts the pages of a request whose cycle ends with the step, after the step writes its row") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_at_cycle_end(setup);
    setup.change.evicting_request_ids[0].fill_(0);
    step_setup eager_setup;
    setup_prefill_chunk_at_cycle_end(eager_setup);

    setup.run(no_drafts);
    eager_setup.run(no_drafts);
    eager_setup.change.evicting_request_ids[0].fill_(0);
    evict_pages(eager_setup.table, eager_setup.change, communicator(), c10::cuda::getCurrentCUDAStream());

    REQUIRE(entry(setup.table.history_positions, 0) == 12);
    REQUIRE(entry(setup.table.rope_positions, 0) == 4);
    REQUIRE(setup.table.block_counts[0][0].item<std::int32_t>() == 1);
    REQUIRE(setup.table.block_ptrs[0][0].item<std::int64_t>() == 102);
    REQUIRE(setup.table.block_rope_positions[0][0].item<std::int32_t>() == 0);
    REQUIRE(equal_request_rows(setup.table, eager_setup.table));
}

TEST_CASE("a step of an engine without evicting requests runs like a step with them") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    engine_shape shape = step_shape();
    shape.max_evicting_requests = 0;
    step_setup setup;
    setup.change = make_step_change(shape, setup.descriptors, size_bucket, device);
    setup.change.request_ids.fill_(scratch_request_id);
    setup.change.appended_block_request_ids.fill_(scratch_request_id);
    setup.change.replaced_block_request_ids.fill_(scratch_request_id);
    setup_decoding_request_1(setup);

    const step_output output = setup.run(no_drafts);

    REQUIRE(setup.change.evicting_request_ids.numel() == 0);
    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
}

}  // namespace pulsarlm::core::testing
