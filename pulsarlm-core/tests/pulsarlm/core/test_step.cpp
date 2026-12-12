#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/eviction.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_request_slot = 3;
constexpr std::int64_t used_request_slots = 3;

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
    queue_step_params queue_params;
    at::Tensor stop_tokens;
    std::vector<at::Tensor> blocks;
    /*!
     * @brief The params of the requests in the request slots 0, 1 and 2, as write_params last wrote them.
     */
    std::vector<request_params> params;

    step_setup()
    : step_setup(model_layouts::kv, std::nullopt) {}

    step_setup(model_layouts layouts, std::optional<std::int64_t> draft_step)
    : step_setup(successor_model(layouts), draft_step) {}

    /*!
     * @brief A setup without a draft model whose model has the block descriptors model_descriptors.
     */
    explicit step_setup(std::vector<block_descriptor> model_descriptors)
    : step_setup(successor_model(std::move(model_descriptors)), std::nullopt) {}

    void write_params(std::int64_t request_slot) {
        upload_request_params(this->table, static_cast<std::uint32_t>(request_slot), this->params[request_slot]);
    }

    /*!
     * @brief Gives the request in the request slot request_slot the history position history_position and the params of
     * a request that has generated draw_count tokens and can generate remaining_tokens more.
     *
     * @pre draw_count is at least 1, because a request that reads its token of the table has drawn that token.
     */
    void set_decoding(
        std::int64_t request_slot,
        std::int64_t history_position,
        std::uint64_t draw_count,
        std::uint64_t remaining_tokens
    ) {
        this->table.history_positions[request_slot].fill_(history_position);
        this->params[request_slot].prefill_end_position = static_cast<std::uint64_t>(history_position) + 1 - draw_count;
        this->params[request_slot].max_generated_tokens = remaining_tokens + draw_count;
        this->write_params(request_slot);
    }

    /*!
     * @brief Gives the request in the request slot request_slot the history position history_position and the params of
     * a request whose prefill chunk of input_token_count tokens draws the first next token when draws is true, and ends
     * before the prefill end position otherwise.
     */
    void
    set_prefill(std::int64_t request_slot, std::int64_t history_position, std::int64_t input_token_count, bool draws) {
        this->table.history_positions[request_slot].fill_(history_position);
        const auto chunk_end = static_cast<std::uint64_t>(history_position + input_token_count);
        this->params[request_slot].prefill_end_position = draws ? chunk_end : chunk_end + 1;
        this->params[request_slot].max_generated_tokens = 100;
        this->write_params(request_slot);
    }

    void give_block(std::int64_t request_slot) {
        this->blocks.push_back(at::zeros({64}, at::device(device).dtype(at::kByte)));
        this->table.block_ptrs[request_slot][0].fill_(reinterpret_cast<std::int64_t>(this->blocks.back().data_ptr()));
        this->table.block_rope_positions[request_slot][0].fill_(0);
        this->table.block_counts[request_slot][0].fill_(1);
    }

    void set_recurrent_blocks(std::int64_t request_slot, const std::vector<std::int64_t>& block_ptrs) {
        assign(
            this->table.block_ptrs[request_slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity),
            block_ptrs
        );
        this->table.block_counts[request_slot][recurrent_layout].fill_(recurrent_layout_capacity);
    }

    std::vector<std::int64_t> recurrent_blocks(std::int64_t request_slot) const {
        return host_copy<std::int64_t>(
            this->table.block_ptrs[request_slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity)
        );
    }

    /*!
     * @brief Writes the requests of the step and gives each of them one block of layout 0 at the RoPE position 0.
     */
    void write_requests(
        const std::vector<std::int32_t>& request_slots,
        const std::vector<std::int32_t>& input_token_counts
    ) {
        this->write_step_requests(request_slots, input_token_counts);
        for (const std::int32_t request_slot : request_slots) {
            this->give_block(request_slot);
        }
    }

    /*!
     * @brief Writes the requests of the step and leaves the blocks of the table as they are.
     */
    void write_step_requests(
        const std::vector<std::int32_t>& request_slots,
        const std::vector<std::int32_t>& input_token_counts
    ) {
        const std::int64_t requests = static_cast<std::int64_t>(request_slots.size());
        this->queue_params.request_slots.fill_(scratch_request_slot);
        this->queue_params.input_token_counts.zero_();
        assign(this->queue_params.request_slots.narrow(0, 0, requests), request_slots);
        assign(this->queue_params.input_token_counts.narrow(0, 0, requests), input_token_counts);
    }

    /*!
     * @brief Makes the appended blocks of the step the entries of the arguments, and names the scratch request slot in
     * every later entry.
     */
    void append_blocks(
        const std::vector<std::int32_t>& request_slots,
        const std::vector<std::int32_t>& layouts,
        const std::vector<std::int32_t>& offsets,
        const std::vector<std::int64_t>& block_ptrs
    ) {
        const std::int64_t blocks = static_cast<std::int64_t>(request_slots.size());
        this->queue_params.appended_block_request_slots.fill_(scratch_request_slot);
        this->queue_params.appended_block_layouts.zero_();
        this->queue_params.appended_block_offsets.zero_();
        this->queue_params.appended_block_ptrs.zero_();
        assign(this->queue_params.appended_block_request_slots.narrow(0, 0, blocks), request_slots);
        assign(this->queue_params.appended_block_layouts.narrow(0, 0, blocks), layouts);
        assign(this->queue_params.appended_block_offsets.narrow(0, 0, blocks), offsets);
        assign(this->queue_params.appended_block_ptrs.narrow(0, 0, blocks), block_ptrs);
    }

    std::int64_t layout_offset(std::int64_t layout) const {
        return this->table.layout_offsets[layout].item<std::int32_t>();
    }

    /*!
     * @brief Gives the request in the request slot request_slot the blocks block_ptrs at the RoPE positions
     * rope_positions in the layout at the position layout.
     */
    void set_blocks(
        std::int64_t request_slot,
        std::int64_t layout,
        const std::vector<std::int64_t>& block_ptrs,
        const std::vector<std::int32_t>& rope_positions
    ) {
        const std::int64_t start = this->layout_offset(layout);
        const std::int64_t blocks = static_cast<std::int64_t>(block_ptrs.size());
        assign(this->table.block_ptrs[request_slot].narrow(0, start, blocks), block_ptrs);
        assign(this->table.block_rope_positions[request_slot].narrow(0, start, blocks), rope_positions);
        this->table.block_counts[request_slot][layout].fill_(blocks);
    }

    std::vector<std::int64_t> blocks_of_list(std::int64_t request_slot, std::int64_t layout) const {
        const std::int64_t count = this->table.block_counts[request_slot][layout].item<std::int32_t>();
        return host_copy<std::int64_t>(
            this->table.block_ptrs[request_slot].narrow(0, this->layout_offset(layout), count)
        );
    }

    std::vector<std::int32_t> rope_positions_of_list(std::int64_t request_slot, std::int64_t layout) const {
        const std::int64_t count = this->table.block_counts[request_slot][layout].item<std::int32_t>();
        return host_copy<std::int32_t>(
            this->table.block_rope_positions[request_slot].narrow(0, this->layout_offset(layout), count)
        );
    }

    /*!
     * @brief Makes the request in the request slot request_slot a decoding request at the history position and the
     * RoPE position position, with the token 9 in the table.
     */
    void set_decoding_at(std::int64_t request_slot, std::int64_t position) {
        this->table.tokens[request_slot].fill_(9);
        this->table.rope_positions[request_slot].fill_(position);
        this->set_decoding(request_slot, position, 1, 100);
    }

    queue_step_output run(std::int64_t num_drafts) {
        return this->run_model(this->model, num_drafts);
    }

    queue_step_output run_model(pulsarlm::model& stepped_model, std::int64_t num_drafts) {
        return queue_step(
            this->table,
            this->queue_params,
            stepped_model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            this->stop_tokens,
            num_drafts,
            false,
            c10::cuda::getCurrentCUDAStream()
        );
    }

  private:
    step_setup(successor_model&& stepped_model, std::optional<std::int64_t> draft_step)
    : model(std::move(stepped_model)),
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
      queue_params(make_padding_params(step_shape(), this->descriptors, size_bucket, device)),
      stop_tokens(at::empty({0}, at::device(device).dtype(at::kLong))),
      params(used_request_slots, make_greedy_params(0, 100)) {
        for (std::int64_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
            this->write_params(request_slot);
        }
    }
};

std::int64_t entry(const at::Tensor& tensor, std::int64_t row) {
    return tensor[row].item<std::int64_t>();
}

std::int64_t first_generated_token(const queue_step_output& output, std::int64_t request) {
    return output.generated_tokens[request][0].item<std::int64_t>();
}

std::vector<std::int64_t> generated_tokens(const queue_step_output& output, std::int64_t request, std::int64_t count) {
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

void setup_prefill_chunk_of_request_0(step_setup& setup, bool draws) {
    setup.write_requests({0}, {3});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{5, 6, 7, 0, 0, 0, 0, 0});
    setup.set_prefill(0, 10, 3, draws);
    setup.table.rope_positions[0].fill_(10);
}

void setup_decoding_request_1(step_setup& setup) {
    setup.write_requests({1}, {1});
    setup.table.tokens[1].fill_(9);
    setup.set_decoding(1, 20, 1, 100);
}

void setup_drafting_request_1(step_setup& setup) {
    setup.write_requests({1}, {2});
    setup.table.tokens[1].fill_(9);
    setup.set_decoding(1, 20, 1, 100);
}

void setup_two_requests(step_setup& setup) {
    setup.write_requests({2, 0}, {2, 1});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.set_prefill(2, 0, 2, true);
    setup.set_decoding(0, 0, 1, 100);
    setup.table.tokens[0].fill_(9);
    setup.table.tokens[1].fill_(4);
    setup.set_decoding(1, 7, 3, 50);
    setup.table.rope_positions[1].fill_(7);
}

void draft_once_in_request_1(
    step_setup& setup,
    std::int64_t history_position,
    const std::vector<std::int64_t>& recurrent_block_ptrs
) {
    setup_drafting_request_1(setup);
    setup.set_decoding(1, history_position, 1, 100);
    setup.set_recurrent_blocks(1, recurrent_block_ptrs);
    setup.run(one_draft);
}

/*!
 * @brief Sets the eviction policy of the request in the request slot request_slot to a policy that evicts by its score,
 * with cycles of cycle_tokens tokens, a mass window of mass_tokens tokens and the decay a, and sets the accumulated
 * mass and norm of the first block of layout 0 of the request.
 */
void set_mass_policy(
    step_setup& setup,
    std::int64_t request_slot,
    std::uint64_t cycle_tokens,
    std::uint64_t mass_tokens,
    double a,
    float mass_sum,
    float mass_norm
) {
    setup.params[request_slot].cycle_tokens = cycle_tokens;
    setup.params[request_slot].mass_tokens = mass_tokens;
    setup.params[request_slot].threshold_quantile = 0.0;
    setup.params[request_slot].attention_mass_decay = a;
    setup.write_params(request_slot);
    setup.table.mass_sums[request_slot][0].fill_(mass_sum);
    setup.table.mass_norms[request_slot][0].fill_(mass_norm);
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
        table.tokens,
        table.draft_hidden,
        table.history_positions,
        table.rope_positions,
    };
}

const std::vector<std::int64_t> request_slots_outside_step{0, 2};

void fill_distinct_rows(const request_table& table) {
    const std::vector<at::Tensor> fields = per_request_fields(table);
    for (std::size_t field = 0; field < fields.size(); field++) {
        for (const std::int64_t request_slot : request_slots_outside_step) {
            fields[field][request_slot].fill_(static_cast<std::int64_t>(1 + 10 * field) + request_slot);
        }
    }
}

std::vector<at::Tensor> values_outside_step(const request_table& table) {
    const at::Tensor request_slots = at::tensor(request_slots_outside_step).to(device);
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : per_request_fields(table)) {
        rows.push_back(field.index_select(0, request_slots).cpu());
    }
    return rows;
}

/*!
 * @return Whether the request slots of the requests of first and second have the same bytes in every tensor and the
 * same params, and every other tensor of first has the bytes of the same tensor of second. The scratch request slot is
 * left out, because its contents have no meaning.
 */
bool equal_request_slots(const request_table& first, const request_table& second) {
    const std::vector<at::Tensor> first_fields = table_fields(first);
    const std::vector<at::Tensor> second_fields = table_fields(second);
    for (std::size_t field = 0; field < first_fields.size(); field++) {
        at::Tensor first_field = first_fields[field].cpu();
        at::Tensor second_field = second_fields[field].cpu();
        if (first_field.dim() >= 1 && first_field.size(0) == first.block_counts.size(0)) {
            first_field = first_field.narrow(0, 0, used_request_slots);
            second_field = second_field.narrow(0, 0, used_request_slots);
        }
        if (!at::equal(
                first_field.contiguous().flatten().view(at::kByte),
                second_field.contiguous().flatten().view(at::kByte)
            )) {
            return false;
        }
    }
    const std::vector<request_params> first_params = download_request_params(first);
    const std::vector<request_params> second_params = download_request_params(second);
    return equal_request_params(
        std::span(first_params).first(static_cast<std::size_t>(used_request_slots)),
        std::span(second_params).first(static_cast<std::size_t>(used_request_slots))
    );
}

/*!
 * @brief Gives the request in the request slot request_slot a prefill chunk of 4 tokens after pages 0 and 1 that draws
 * the first next token and ends a cycle of 4 tokens, without a threshold and with the capacity of capacity_pages pages.
 * Entry appended_index of the appended blocks of the step appends the block 102 of page 2.
 */
void set_chunk_at_cycle_end(
    step_setup& setup,
    std::int64_t request_slot,
    std::int64_t appended_index,
    std::uint32_t capacity_pages
) {
    assign(setup.table.block_ptrs[request_slot].narrow(0, 0, 2), std::vector<std::int64_t>{100, 101});
    assign(setup.table.block_rope_positions[request_slot].narrow(0, 0, 2), std::vector<std::int32_t>{0, 4});
    setup.table.block_counts[request_slot][0].fill_(2);
    setup.queue_params.appended_block_request_slots[appended_index].fill_(request_slot);
    setup.queue_params.appended_block_layouts[appended_index].fill_(0);
    setup.queue_params.appended_block_offsets[appended_index].fill_(0);
    setup.queue_params.appended_block_ptrs[appended_index].fill_(102);
    setup.table.rope_positions[request_slot].fill_(8);
    setup.params[request_slot].cycle_tokens = 4;
    setup.params[request_slot].mass_tokens = 4;
    setup.params[request_slot].working_pages = 1;
    setup.params[request_slot].capacity_pages = capacity_pages;
    setup.params[request_slot].min_samples = 2;
    setup.set_prefill(request_slot, 8, 4, true);
}

/*!
 * @brief A prefill chunk of 4 tokens of the request in request slot 0 as set_chunk_at_cycle_end describes it.
 */
void setup_prefill_chunk_at_cycle_end(step_setup& setup, std::uint32_t capacity_pages) {
    setup.write_requests({0}, {4});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 0, 0, 0, 0});
    set_chunk_at_cycle_end(setup, 0, 0, capacity_pages);
}

/*!
 * @brief Writes capacity_pages to the params of the requests in the request slots request_slots and queues queue_eviction
 * for them.
 */
void evict_eagerly(step_setup& setup, std::vector<std::int32_t> request_slots, std::uint32_t capacity_pages) {
    for (const std::int32_t request_slot : request_slots) {
        setup.params[request_slot].capacity_pages = capacity_pages;
        setup.write_params(request_slot);
    }
    queue_eviction(
        setup.table,
        at::tensor(request_slots).to(device),
        communicator(),
        c10::cuda::getCurrentCUDAStream()
    );
}

/*!
 * @brief A head whose logits are 0 for every token, so that a request that samples draws every token with the same
 * probability.
 */
class uniform_head final : public pulsarlm::lm_head {
  public:
    at::Tensor operator()(const at::Tensor& hidden, const at::Tensor& rows, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        return at::zeros({rows.size(0), vocabulary}, hidden.options());
    }

    std::pair<std::int64_t, std::int64_t> vocab_rows() const override {
        return {0, vocabulary};
    }
};

/*!
 * @brief Runs one step of the decoding requests in the request slots request_slots of setup, each with one input token,
 * with head.
 */
queue_step_output run_with_head(step_setup& setup, pulsarlm::lm_head& head) {
    return queue_step(
        setup.table,
        setup.queue_params,
        setup.model,
        head,
        setup.verifier,
        nullptr,
        setup.stop_tokens,
        no_drafts,
        false,
        c10::cuda::getCurrentCUDAStream()
    );
}

/*!
 * @brief Gives the request in the request slot request_slot the seed seed and the temperature 1, and makes it a
 * decoding request at the history position history_position that has generated draw_count tokens.
 */
void set_sampling_request(
    step_setup& setup,
    std::int64_t request_slot,
    std::uint64_t seed,
    std::int64_t history_position,
    std::uint64_t draw_count
) {
    setup.params[request_slot].seed = seed;
    setup.params[request_slot].temperature = 1.0F;
    setup.table.tokens[request_slot].fill_(9);
    setup.set_decoding(request_slot, history_position, draw_count, 100);
}

}  // namespace

TEST_CASE("a prefill chunk that completes generates the successor of its last token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_request_0(setup, true);

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 8);
    REQUIRE(entry(setup.table.tokens, 0) == 8);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
    REQUIRE(entry(setup.table.rope_positions, 0) == 13);
}

TEST_CASE("a prefill chunk that does not complete generates nothing and keeps the token of the table") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_of_request_0(setup, false);
    setup.table.tokens[0].fill_(77);

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(entry(output.generated_counts, 0) == 0);
    REQUIRE(entry(setup.table.tokens, 0) == 77);
    REQUIRE(entry(setup.table.history_positions, 0) == 13);
}

TEST_CASE("a decoding request generates the successor of its next input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_request_1(setup);

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(entry(setup.table.tokens, 1) == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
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
}

TEST_CASE("the requests of a step report in step order and update their own request slots") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_two_requests(setup);

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 7);
    REQUIRE(first_generated_token(output, 1) == 10);
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(entry(setup.table.tokens, 2) == 7);
    REQUIRE(entry(setup.table.tokens, 0) == 10);
    REQUIRE(entry(setup.table.tokens, 1) == 4);
    REQUIRE(entry(setup.table.history_positions, 1) == 7);
    REQUIRE(entry(setup.table.rope_positions, 1) == 7);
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

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(first_generated_token(output, 0) == 0);
}

TEST_CASE("the padding entries of a step change no other request slot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_decoding_request_1(setup);
    fill_distinct_rows(setup.table);
    const std::vector<at::Tensor> rows_before = values_outside_step(setup.table);
    const std::vector<request_params> params_before = download_request_params(setup.table);

    const queue_step_output output = setup.run(no_drafts);

    const std::vector<at::Tensor> rows_after = values_outside_step(setup.table);
    for (std::size_t field = 0; field < rows_before.size(); field++) {
        REQUIRE(at::equal(rows_after[field], rows_before[field]));
    }
    REQUIRE(equal_request_params(download_request_params(setup.table), params_before));
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE(first_generated_token(output, 0) == 10);
}

TEST_CASE("a request that drafts verifies its drafts in the same step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(setup);

    const queue_step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 2);
    REQUIRE((generated_tokens(output, 0, 2) == std::vector<std::int64_t>{10, 11}));
    REQUIRE(entry(setup.table.tokens, 1) == 11);
    REQUIRE(entry(setup.table.history_positions, 1) == 22);
}

TEST_CASE("a wrong draft is rejected in the same step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, disagreeing_draft_step);
    setup_drafting_request_1(setup);

    const queue_step_output output = setup.run(one_draft);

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
    setup.write_requests({0, 1}, {2, 1});
    setup.set_decoding(0, 0, 1, 100);
    setup.set_decoding(1, 0, 1, 100);
    setup.table.tokens[0].fill_(9);
    setup.table.tokens[1].fill_(4);

    const queue_step_output output = setup.run(one_draft);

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
    setup.write_requests({2, 0}, {2, 2});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.set_prefill(2, 0, 2, true);
    setup.set_decoding(0, 0, 1, 100);
    setup.table.tokens[0].fill_(9);

    const queue_step_output output = setup.run(one_draft);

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

TEST_CASE("a rejected draft moves the state after the kept token to the last decode block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);

    draft_once_in_request_1(setup, 5, {700, 701, 702, 703});

    REQUIRE((setup.recurrent_blocks(1) == std::vector<std::int64_t>{701, 700, 702, 703}));
}

TEST_CASE("an accepted draft leaves the decode blocks in place") {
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
    setup.set_prefill(0, 1, 3, true);
    setup.table.rope_positions[0].fill_(1);
    setup.set_recurrent_blocks(0, {700, 701, 702, 703});

    setup.run(no_drafts);

    REQUIRE((setup.recurrent_blocks(0) == std::vector<std::int64_t>{700, 701, 702, 703}));
}

TEST_CASE("a rejected draft turns the decode blocks and leaves the other blocks of the layout") {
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

TEST_CASE("the decode blocks of a request outside the step stay in place") {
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

    const queue_step_output output = setup.run_model(mass_model, one_draft);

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

TEST_CASE(
    "a step evicts the pages of a request whose cycle ends with the step, after the step writes its request slot"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_at_cycle_end(setup, 2);
    step_setup eager_setup;
    setup_prefill_chunk_at_cycle_end(eager_setup, 0);

    setup.run(no_drafts);
    eager_setup.run(no_drafts);
    evict_eagerly(setup, {0}, 2);
    evict_eagerly(eager_setup, {0}, 2);

    REQUIRE(entry(setup.table.history_positions, 0) == 12);
    REQUIRE(entry(setup.table.rope_positions, 0) == 4);
    REQUIRE(setup.table.block_counts[0][0].item<std::int32_t>() == 1);
    REQUIRE(setup.table.block_ptrs[0][0].item<std::int64_t>() == 102);
    REQUIRE(setup.table.block_rope_positions[0][0].item<std::int32_t>() == 0);
    REQUIRE(equal_request_slots(setup.table, eager_setup.table));
}

TEST_CASE("a step in which two requests end a cycle evicts both in the order of the requests of the step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    step_setup eager_setup;
    for (step_setup* each_setup : {&setup, &eager_setup}) {
        const std::uint32_t capacity_pages = each_setup == &setup ? 2 : 0;
        each_setup->write_requests({2, 0}, {4, 4});
        assign(each_setup->queue_params.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 6, 7, 8});
        set_chunk_at_cycle_end(*each_setup, 2, 0, capacity_pages);
        set_chunk_at_cycle_end(*each_setup, 0, 1, capacity_pages);
    }

    setup.run(no_drafts);
    eager_setup.run(no_drafts);
    evict_eagerly(setup, {2, 0}, 2);
    evict_eagerly(eager_setup, {2, 0}, 2);

    for (const std::int64_t request_slot : {2, 0}) {
        REQUIRE(entry(setup.table.history_positions, request_slot) == 12);
        REQUIRE(entry(setup.table.rope_positions, request_slot) == 4);
        REQUIRE(setup.table.block_counts[request_slot][0].item<std::int32_t>() == 1);
        REQUIRE(setup.table.block_ptrs[request_slot][0].item<std::int64_t>() == 102);
        REQUIRE(setup.table.block_rope_positions[request_slot][0].item<std::int32_t>() == 0);
    }
    REQUIRE(equal_request_slots(setup.table, eager_setup.table));
}

TEST_CASE("a step in which no request ends a cycle leaves the eviction fields of the table unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup_prefill_chunk_at_cycle_end(setup, 2);
    setup.params[0].cycle_tokens = 8;
    setup.write_params(0);
    setup.table.density_counts[0].fill_(7);
    setup.table.density_means[0].fill_(0.25);
    setup.table.density_m2s[0].fill_(0.5);
    setup.table.score_counts[0].fill_(9);
    setup.table.score_means[0].fill_(0.75);
    setup.table.score_m2s[0].fill_(1.5);
    setup.table.mass_norms[0].narrow(0, 0, 2).fill_(3.0F);
    const std::vector<at::Tensor> moments{
        setup.table.density_counts[0].clone(),
        setup.table.density_means[0].clone(),
        setup.table.density_m2s[0].clone(),
        setup.table.score_counts[0].clone(),
        setup.table.score_means[0].clone(),
        setup.table.score_m2s[0].clone(),
        setup.table.mass_norms[0].narrow(0, 0, 2).clone(),
    };

    setup.run(no_drafts);

    const std::vector<at::Tensor> moments_after{
        setup.table.density_counts[0],
        setup.table.density_means[0],
        setup.table.density_m2s[0],
        setup.table.score_counts[0],
        setup.table.score_means[0],
        setup.table.score_m2s[0],
        setup.table.mass_norms[0].narrow(0, 0, 2),
    };
    for (std::size_t field = 0; field < moments.size(); field++) {
        REQUIRE(at::equal(moments[field], moments_after[field]));
    }
    REQUIRE(entry(setup.table.history_positions, 0) == 12);
    REQUIRE(setup.table.block_counts[0][0].item<std::int32_t>() == 3);
    REQUIRE(
        (host_copy<std::int64_t>(setup.table.block_ptrs[0].narrow(0, 0, 3)) == std::vector<std::int64_t>{100, 101, 102})
    );
    REQUIRE(
        (host_copy<std::int32_t>(setup.table.block_rope_positions[0].narrow(0, 0, 3)) ==
         std::vector<std::int32_t>{0, 4, 8})
    );
}

TEST_CASE("a prefill chunk that ends before the prefill end position draws no token, and the next chunk draws one") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup.write_requests({0}, {3});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{5, 6, 7, 0, 0, 0, 0, 0});
    setup.params[0].prefill_end_position = 6;
    setup.write_params(0);
    setup.table.tokens[0].fill_(77);

    const queue_step_output first_output = setup.run(no_drafts);
    const std::vector<std::int32_t> first_counts = host_copy<std::int32_t>(first_output.generated_counts);
    const std::int64_t token_after_first_chunk = entry(setup.table.tokens, 0);
    const std::int64_t history_after_first_chunk = entry(setup.table.history_positions, 0);
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{12, 13, 14, 0, 0, 0, 0, 0});
    const queue_step_output second_output = setup.run(no_drafts);

    REQUIRE((first_counts == std::vector<std::int32_t>{0, 0, 0}));
    REQUIRE(token_after_first_chunk == 77);
    REQUIRE(history_after_first_chunk == 3);
    REQUIRE((host_copy<std::int32_t>(second_output.generated_counts) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE(first_generated_token(second_output, 0) == 15);
    REQUIRE(entry(setup.table.tokens, 0) == 15);
    REQUIRE(entry(setup.table.history_positions, 0) == 6);
}

TEST_CASE("a request at its prefill end position reads its token of the table and generates") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup;
    setup.write_requests({0}, {1});
    setup.set_decoding(0, 6, 1, 99);
    setup.table.tokens[0].fill_(15);
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{3, 0, 0, 0, 0, 0, 0, 0});

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE(setup.model.last_batch.request_token_ids[0].item<std::int64_t>() == 15);
    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 16);
    REQUIRE(entry(setup.table.tokens, 0) == 16);
    REQUIRE(entry(setup.table.history_positions, 0) == 7);
}

TEST_CASE("a request that has generated one token less than its limit accepts no draft") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_drafting_request_1(setup);
    setup.set_decoding(1, 20, 4, 1);

    const queue_step_output output = setup.run(one_draft);

    REQUIRE(entry(output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(entry(setup.table.tokens, 1) == 10);
    REQUIRE(entry(setup.table.history_positions, 1) == 21);
}

TEST_CASE("the draws of a request follow from the number of tokens that its positions say it has generated") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    uniform_head head;
    step_setup stepped_setup;
    stepped_setup.write_requests({0}, {1});
    set_sampling_request(stepped_setup, 0, 31, 5, 1);
    std::vector<std::int64_t> stepped_tokens;
    for (std::size_t step = 0; step < 4; step++) {
        stepped_tokens.push_back(first_generated_token(run_with_head(stepped_setup, head), 0));
    }
    step_setup placed_setup;
    placed_setup.write_requests({0, 1, 2}, {1, 1, 1});
    set_sampling_request(placed_setup, 0, 31, 40, 4);
    set_sampling_request(placed_setup, 1, 31, 12, 2);
    set_sampling_request(placed_setup, 2, 31, 7, 1);

    const queue_step_output placed_output = run_with_head(placed_setup, head);

    REQUIRE(first_generated_token(placed_output, 0) == stepped_tokens[3]);
    REQUIRE(first_generated_token(placed_output, 1) == stepped_tokens[1]);
    REQUIRE(first_generated_token(placed_output, 2) == stepped_tokens[0]);
}

namespace {

constexpr std::int64_t window_layout = 1;

std::vector<std::int32_t> dropped_block_counts(const queue_step_output& output) {
    return host_copy<std::int32_t>(output.dropped_block_counts);
}

/*!
 * @brief A kv layout, a sliding window layout with a window of 4 tokens and a sliding window layout with a window of
 * 10 tokens.
 */
std::vector<block_descriptor> make_two_window_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 1},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 4},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 3, .window_size = 10},
    };
}

/*!
 * @brief Gives the request in the request slot request_slot the blocks 100 x (request_slot + 1) + 10 x layout + j at
 * the RoPE positions rope_positions in each of the first layouts layouts.
 */
void set_numbered_blocks(
    step_setup& setup,
    std::int64_t request_slot,
    std::int64_t layouts,
    const std::vector<std::int32_t>& rope_positions
) {
    for (std::int64_t layout = 0; layout < layouts; layout++) {
        std::vector<std::int64_t> block_ptrs;
        for (std::size_t j = 0; j < rope_positions.size(); j++) {
            block_ptrs.push_back(100 * (request_slot + 1) + 10 * layout + static_cast<std::int64_t>(j));
        }
        setup.set_blocks(request_slot, layout, block_ptrs, rope_positions);
    }
}

}  // namespace

TEST_CASE("a step removes the sliding window blocks that a request has passed and writes their number to the output") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_sliding_window, std::nullopt);
    setup.set_decoding_at(0, 10);
    setup.set_decoding_at(1, 9);
    set_numbered_blocks(setup, 0, 2, {0, 4, 8});
    set_numbered_blocks(setup, 1, 2, {0, 4, 8});
    setup.write_step_requests({0, 1}, {1, 1});

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE((output.dropped_block_counts.sizes().vec() == std::vector<std::int64_t>{3, 1}));
    REQUIRE((dropped_block_counts(output) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE((setup.blocks_of_list(0, window_layout) == std::vector<std::int64_t>{111, 112}));
    REQUIRE((setup.rope_positions_of_list(0, window_layout) == std::vector<std::int32_t>{4, 8}));
    REQUIRE((setup.blocks_of_list(1, window_layout) == std::vector<std::int64_t>{210, 211, 212}));
    REQUIRE((setup.rope_positions_of_list(1, window_layout) == std::vector<std::int32_t>{0, 4, 8}));
    REQUIRE((setup.blocks_of_list(0, 0) == std::vector<std::int64_t>{100, 101, 102}));
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(first_generated_token(output, 0) == 10);
    REQUIRE(first_generated_token(output, 1) == 10);
}

TEST_CASE("a prefill chunk removes every sliding window block that its request has passed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_sliding_window, std::nullopt);
    setup.set_prefill(2, 14, 2, true);
    setup.table.rope_positions[2].fill_(14);
    set_numbered_blocks(setup, 2, 2, {0, 4, 8});
    setup.write_step_requests({2}, {2});
    setup.append_blocks({2, 2}, {0, window_layout}, {0, 0}, {303, 313});
    assign(setup.queue_params.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE((dropped_block_counts(output) == std::vector<std::int32_t>{2, 0, 0}));
    REQUIRE((setup.blocks_of_list(2, window_layout) == std::vector<std::int64_t>{312, 313}));
    REQUIRE((setup.rope_positions_of_list(2, window_layout) == std::vector<std::int32_t>{8, 12}));
    REQUIRE((setup.blocks_of_list(2, 0) == std::vector<std::int64_t>{300, 301, 302, 303}));
    REQUIRE(first_generated_token(output, 0) == 7);
    REQUIRE(entry(setup.table.history_positions, 2) == 16);
}

TEST_CASE("a block that the host gave ahead stays while the step removes the passed blocks before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv_and_sliding_window, std::nullopt);
    setup.set_decoding_at(0, 10);
    set_numbered_blocks(setup, 0, 2, {0, 4, 8, 12});
    setup.write_step_requests({0}, {1});

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE((dropped_block_counts(output) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE((setup.blocks_of_list(0, window_layout) == std::vector<std::int64_t>{111, 112, 113}));
    REQUIRE((setup.rope_positions_of_list(0, window_layout) == std::vector<std::int32_t>{4, 8, 12}));
    REQUIRE((setup.blocks_of_list(0, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
}

TEST_CASE("two sliding window layouts of two requests remove their own numbers of blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(make_two_window_descriptors());
    setup.set_decoding_at(0, 14);
    setup.set_decoding_at(1, 13);
    set_numbered_blocks(setup, 0, 3, {0, 4, 8, 12});
    set_numbered_blocks(setup, 1, 3, {0, 4, 8, 12});
    setup.write_step_requests({0, 1}, {1, 1});

    const queue_step_output output = setup.run(no_drafts);

    REQUIRE((output.dropped_block_counts.sizes().vec() == std::vector<std::int64_t>{3, 2}));
    REQUIRE((dropped_block_counts(output) == std::vector<std::int32_t>{2, 1, 2, 0, 0, 0}));
    REQUIRE((setup.blocks_of_list(0, 1) == std::vector<std::int64_t>{112, 113}));
    REQUIRE((setup.blocks_of_list(0, 2) == std::vector<std::int64_t>{121, 122, 123}));
    REQUIRE((setup.rope_positions_of_list(0, 2) == std::vector<std::int32_t>{4, 8, 12}));
    REQUIRE((setup.blocks_of_list(1, 1) == std::vector<std::int64_t>{212, 213}));
    REQUIRE((setup.blocks_of_list(1, 2) == std::vector<std::int64_t>{220, 221, 222, 223}));
    REQUIRE((setup.blocks_of_list(0, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((setup.blocks_of_list(1, 0) == std::vector<std::int64_t>{200, 201, 202, 203}));
}

TEST_CASE("a step with blocks given ahead produces the tokens and the table state of a step with the blocks it needs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model = make_column_0_mass_model();
    step_setup exact_setup;
    step_setup ahead_setup;
    for (step_setup* setup : {&exact_setup, &ahead_setup}) {
        setup->set_decoding_at(1, 6);
        setup->set_blocks(1, 0, {100, 101}, {0, 4});
        setup->write_step_requests({1}, {1});
        set_mass_policy(*setup, 1, 16, 16, 0.25, 2.0F, 4.0F);
    }
    ahead_setup.append_blocks({1, 1}, {0, 0}, {0, 1}, {102, 103});

    const queue_step_output exact_output = exact_setup.run_model(mass_model, no_drafts);
    const queue_step_output ahead_output = ahead_setup.run_model(mass_model, no_drafts);

    REQUIRE(entry(ahead_output.generated_counts, 0) == 1);
    REQUIRE(first_generated_token(ahead_output, 0) == first_generated_token(exact_output, 0));
    REQUIRE(first_generated_token(ahead_output, 0) == 10);
    for (const at::Tensor& field : std::vector<at::Tensor>{
             exact_setup.table.tokens,
             exact_setup.table.history_positions,
             exact_setup.table.rope_positions,
         }) {
        REQUIRE(entry(field, 1) >= 0);
    }
    REQUIRE(entry(ahead_setup.table.tokens, 1) == entry(exact_setup.table.tokens, 1));
    REQUIRE(entry(ahead_setup.table.history_positions, 1) == entry(exact_setup.table.history_positions, 1));
    REQUIRE(entry(ahead_setup.table.rope_positions, 1) == entry(exact_setup.table.rope_positions, 1));
    REQUIRE((exact_setup.blocks_of_list(1, 0) == std::vector<std::int64_t>{100, 101}));
    REQUIRE((ahead_setup.blocks_of_list(1, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((ahead_setup.rope_positions_of_list(1, 0) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(
        (host_copy<float>(ahead_setup.table.mass_sums[1].narrow(0, 0, 2)) ==
         host_copy<float>(exact_setup.table.mass_sums[1].narrow(0, 0, 2)))
    );
    REQUIRE(
        (host_copy<float>(ahead_setup.table.mass_norms[1].narrow(0, 0, 2)) ==
         host_copy<float>(exact_setup.table.mass_norms[1].narrow(0, 0, 2)))
    );
}

TEST_CASE(
    "two steps of one request whose first step received the blocks of both equal two steps with their own blocks"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup exact_setup;
    step_setup ahead_setup;
    for (step_setup* setup : {&exact_setup, &ahead_setup}) {
        setup->set_decoding_at(1, 7);
        setup->set_blocks(1, 0, {100, 101}, {0, 4});
        setup->write_step_requests({1}, {1});
    }

    ahead_setup.append_blocks({1}, {0}, {0}, {102});
    const queue_step_output first_ahead_output = ahead_setup.run(no_drafts);
    const std::int64_t first_ahead_token = first_generated_token(first_ahead_output, 0);
    ahead_setup.append_blocks({}, {}, {}, {});
    const queue_step_output second_ahead_output = ahead_setup.run(no_drafts);
    const queue_step_output first_exact_output = exact_setup.run(no_drafts);
    const std::int64_t first_exact_token = first_generated_token(first_exact_output, 0);
    exact_setup.append_blocks({1}, {0}, {0}, {102});
    const queue_step_output second_exact_output = exact_setup.run(no_drafts);

    REQUIRE(first_ahead_token == 10);
    REQUIRE(first_exact_token == 10);
    REQUIRE(first_generated_token(second_ahead_output, 0) == 11);
    REQUIRE(first_generated_token(second_exact_output, 0) == 11);
    REQUIRE((ahead_setup.blocks_of_list(1, 0) == std::vector<std::int64_t>{100, 101, 102}));
    REQUIRE(entry(ahead_setup.table.history_positions, 1) == 9);
    REQUIRE(equal_request_slots(ahead_setup.table, exact_setup.table));
}

TEST_CASE("a request that rejects all drafts keeps its unused block, and the next step uses that block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, disagreeing_draft_step);
    setup.set_decoding_at(1, 11);
    setup.set_blocks(1, 0, {100, 101, 102}, {0, 4, 8});
    setup.write_step_requests({1}, {2});
    setup.append_blocks({1}, {0}, {0}, {103});

    const queue_step_output first_output = setup.run(one_draft);
    const std::int64_t first_count = entry(first_output.generated_counts, 0);
    const std::int64_t first_token = first_generated_token(first_output, 0);
    const std::vector<std::int64_t> list_after_first_step = setup.blocks_of_list(1, 0);
    const std::int64_t history_after_first_step = entry(setup.table.history_positions, 1);
    setup.write_step_requests({1}, {1});
    setup.append_blocks({}, {}, {}, {});
    const queue_step_output second_output = setup.run(no_drafts);

    REQUIRE(first_count == 1);
    REQUIRE(first_token == 10);
    REQUIRE(history_after_first_step == 12);
    REQUIRE((list_after_first_step == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE(first_generated_token(second_output, 0) == 11);
    REQUIRE((setup.blocks_of_list(1, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
    const batch& last_batch = setup.model.last_batch;
    const std::int32_t first_block = last_batch.request_block_offsets[0][0].item<std::int32_t>();
    REQUIRE(first_block == 3);
    REQUIRE(last_batch.sequence_block_ptrs[first_block].item<std::int64_t>() == 103);
}

TEST_CASE("a block given ahead has no accumulated mass after its step and receives mass in the step that reaches it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model = make_column_0_mass_model();
    step_setup setup;
    setup.set_decoding_at(1, 7);
    setup.set_blocks(1, 0, {100, 101}, {0, 4});
    setup.write_step_requests({1}, {1});
    set_mass_policy(setup, 1, 16, 16, 0.25, 2.0F, 4.0F);
    setup.append_blocks({1}, {0}, {0}, {102});

    setup.run_model(mass_model, no_drafts);
    const std::vector<float> sums_after_first_step = host_copy<float>(setup.table.mass_sums[1].narrow(0, 0, 3));
    const std::vector<float> norms_after_first_step = host_copy<float>(setup.table.mass_norms[1].narrow(0, 0, 3));
    setup.append_blocks({}, {}, {}, {});
    setup.run_model(mass_model, no_drafts);

    REQUIRE(sums_after_first_step[1] > 0.0F);
    REQUIRE(sums_after_first_step[2] == 0.0F);
    REQUIRE(norms_after_first_step[2] == 0.0F);
    REQUIRE(close_to(setup.table.mass_sums[1][2].item<float>(), 0.25 * 0.5));
    REQUIRE(close_to(setup.table.mass_norms[1][2].item<float>(), 0.25 * 1.5));
}

namespace {

constexpr std::int64_t stop_token = 20;
constexpr std::int64_t stopped_request_slot = 1;

/*!
 * @brief Makes the request in request slot 0 a decoding request at the history position 5, the request in request slot
 * 1 a decoding request at the history position 10 whose token of the table is stop_token, and the request in request
 * slot 2 a prefill chunk of the tokens 5 and 6 at the history position 0 that draws. Each request has the blocks
 * 100 x (request_slot + 1) + 10 x layout + j of its pages in every kv and sliding window layout of the model, and the
 * blocks 700 + 10 x request_slot + j in a recurrent state layout. The step has the requests in request_slots in that
 * order, each decoding request with decode_tokens input tokens, and appends the block 203 to layout 0 of the request
 * in request slot 1. The stop tokens of the setup are 13 and stop_token.
 */
void setup_requests_around_stop_token(
    step_setup& setup,
    const std::vector<std::int32_t>& request_slots,
    std::int32_t decode_tokens
) {
    setup.stop_tokens = at::tensor(std::vector<std::int64_t>{13, stop_token}).to(device);
    setup.set_decoding_at(0, 5);
    setup.set_decoding_at(stopped_request_slot, 10);
    setup.table.tokens[stopped_request_slot].fill_(stop_token);
    setup.table.draft_hidden[stopped_request_slot].fill_(0.5F);
    setup.set_prefill(2, 0, 2, true);
    setup.table.rope_positions[2].fill_(0);
    const std::vector<std::vector<std::int32_t>> page_rope_positions{{0, 4}, {0, 4, 8}, {0}};
    for (std::size_t layout = 0; layout < setup.model.block_descriptors().size(); layout++) {
        const block_descriptor& descriptor = setup.model.block_descriptors()[layout];
        for (std::int64_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
            if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
                setup.set_recurrent_blocks(
                    request_slot,
                    {700 + 10 * request_slot, 701 + 10 * request_slot, 702 + 10 * request_slot, 703 + 10 * request_slot}
                );
            } else {
                const std::vector<std::int32_t>&
                    rope_positions = page_rope_positions[static_cast<std::size_t>(request_slot)];
                std::vector<std::int64_t> block_ptrs;
                for (std::size_t j = 0; j < rope_positions.size(); j++) {
                    block_ptrs.push_back(
                        100 * (request_slot + 1) + 10 * static_cast<std::int64_t>(layout) + static_cast<std::int64_t>(j)
                    );
                }
                setup.set_blocks(request_slot, static_cast<std::int64_t>(layout), block_ptrs, rope_positions);
            }
        }
    }

    std::vector<std::int32_t> input_token_counts;
    std::int64_t prefill_offset = 0;
    for (const std::int32_t request_slot : request_slots) {
        if (request_slot == 2) {
            prefill_offset = std::accumulate(input_token_counts.begin(), input_token_counts.end(), std::int64_t{0});
        }
        input_token_counts.push_back(request_slot == 2 ? 2 : decode_tokens);
    }
    setup.write_step_requests(request_slots, input_token_counts);
    std::vector<std::int64_t> prefill_tokens{25, 26, 27, 28, 29, 30, 31, 24};
    prefill_tokens[static_cast<std::size_t>(prefill_offset)] = 5;
    prefill_tokens[static_cast<std::size_t>(prefill_offset) + 1] = 6;
    assign(setup.queue_params.prefill_tokens, prefill_tokens);
    setup.append_blocks({stopped_request_slot}, {0}, {0}, {203});
}

/*!
 * @return The fields of the table other than the blocks, in the row of the request slot request_slot, on the host.
 */
std::vector<at::Tensor> state_rows(const request_table& table, std::int64_t request_slot) {
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : std::vector<at::Tensor>{
             table.tokens,
             table.draft_hidden,
             table.history_positions,
             table.rope_positions,
             table.mass_sums,
             table.mass_norms,
             table.density_counts,
             table.density_means,
             table.density_m2s,
             table.score_counts,
             table.score_means,
             table.score_m2s,
         }) {
        rows.push_back(field[request_slot].cpu().contiguous());
    }
    return rows;
}

bool equal_bytes(const at::Tensor& first, const at::Tensor& second) {
    return at::equal(first.contiguous().flatten().view(at::kByte), second.contiguous().flatten().view(at::kByte));
}

/*!
 * @brief The fields other than the blocks of one request slot, and the blocks and their RoPE positions in each layout.
 */
using request_slot_state_type = std::
    tuple<std::vector<at::Tensor>, std::vector<std::vector<std::int64_t>>, std::vector<std::vector<std::int32_t>>>;

request_slot_state_type request_slot_state(const step_setup& setup, std::int64_t request_slot) {
    std::vector<std::vector<std::int64_t>> block_lists;
    std::vector<std::vector<std::int32_t>> rope_position_lists;
    for (std::size_t layout = 0; layout < setup.descriptors.size(); layout++) {
        block_lists.push_back(setup.blocks_of_list(request_slot, static_cast<std::int64_t>(layout)));
        rope_position_lists.push_back(setup.rope_positions_of_list(request_slot, static_cast<std::int64_t>(layout)));
    }
    return request_slot_state_type{state_rows(setup.table, request_slot), block_lists, rope_position_lists};
}

/*!
 * @brief Requires that the request slot of the state after has every field of the state before, and the blocks of
 * before followed by appended_block_ptrs at appended_rope_positions in layout 0.
 */
void require_state_kept(
    const request_slot_state_type& before,
    const request_slot_state_type& after,
    const std::vector<std::int64_t>& appended_block_ptrs,
    const std::vector<std::int32_t>& appended_rope_positions
) {
    const auto& [rows_before, block_lists_before, rope_position_lists_before] = before;
    const auto& [rows_after, block_lists_after, rope_position_lists_after] = after;
    REQUIRE(rows_before.size() == rows_after.size());
    for (std::size_t field = 0; field < rows_before.size(); field++) {
        INFO("field " << field);
        REQUIRE(equal_bytes(rows_before[field], rows_after[field]));
    }
    std::vector<std::vector<std::int64_t>> expected_block_lists = block_lists_before;
    expected_block_lists[0]
        .insert(expected_block_lists[0].end(), appended_block_ptrs.begin(), appended_block_ptrs.end());
    std::vector<std::vector<std::int32_t>> expected_rope_position_lists = rope_position_lists_before;
    expected_rope_position_lists[0]
        .insert(expected_rope_position_lists[0].end(), appended_rope_positions.begin(), appended_rope_positions.end());
    REQUIRE((block_lists_after == expected_block_lists));
    REQUIRE((rope_position_lists_after == expected_rope_position_lists));
}

/*!
 * @brief Requires that the output of the step of stopped, whose requests are in the request slots 0, 1 and 2, has the
 * rows of the output of the step of reference, whose requests are in the request slots 0 and 2, for the requests in
 * the request slots 0 and 2, and no generated token and no dropped block for the request in request slot 1. Requires
 * that both models received the same input tokens, and that both tables have the same request slots.
 */
void require_step_without_stopped_request(
    const step_setup& stopped,
    const queue_step_output& stopped_output,
    const step_setup& reference,
    const queue_step_output& reference_output
) {
    const std::vector<std::int32_t> reference_counts = host_copy<std::int32_t>(reference_output.generated_counts);
    REQUIRE(
        (host_copy<std::int32_t>(stopped_output.generated_counts) ==
         std::vector<std::int32_t>{reference_counts[0], 0, reference_counts[1]})
    );
    REQUIRE(reference_counts[2] == 0);
    REQUIRE(
        (generated_tokens(stopped_output, 0, reference_counts[0]) ==
         generated_tokens(reference_output, 0, reference_counts[0]))
    );
    const at::Tensor stopped_dropped = stopped_output.dropped_block_counts.cpu();
    const at::Tensor reference_dropped = reference_output.dropped_block_counts.cpu();
    REQUIRE(at::equal(stopped_dropped[0], reference_dropped[0]));
    REQUIRE(at::equal(stopped_dropped[1], at::zeros_like(stopped_dropped[1])));
    REQUIRE(at::equal(stopped_dropped[2], reference_dropped[1]));
    REQUIRE(
        (generated_tokens(stopped_output, 2, reference_counts[1]) ==
         generated_tokens(reference_output, 1, reference_counts[1]))
    );

    const std::vector<std::int32_t> stopped_offsets = host_copy<std::int32_t>(stopped.model.last_batch.request_offsets);
    const std::vector<std::int32_t> reference_offsets = host_copy<std::int32_t>(
        reference.model.last_batch.request_offsets
    );
    REQUIRE(
        (host_copy<std::int64_t>(stopped.model.last_batch.request_token_ids.narrow(0, 0, stopped_offsets.back())) ==
         host_copy<std::int64_t>(reference.model.last_batch.request_token_ids.narrow(0, 0, reference_offsets.back())))
    );
    if (stopped.draft_model.has_value()) {
        REQUIRE(stopped.draft_model->passes.size() == reference.draft_model->passes.size());
        REQUIRE((last_pass_tokens(*stopped.draft_model) == last_pass_tokens(*reference.draft_model)));
    }
    REQUIRE(equal_request_slots(stopped.table, reference.table));
}

/*!
 * @brief Runs the step of setup_requests_around_stop_token with the requests in the request slots 0, 1 and 2, and the
 * same step without the request in request slot 1, and requires that the request in request slot 1 takes no part.
 */
void require_stop_token_request_left_out(model_layouts layouts, std::optional<std::int64_t> draft_step) {
    const std::int32_t decode_tokens = draft_step.has_value() ? 2 : 1;
    const std::int64_t num_drafts = draft_step.has_value() ? one_draft : no_drafts;
    step_setup stopped(layouts, draft_step);
    step_setup reference(layouts, draft_step);
    setup_requests_around_stop_token(stopped, {0, 1, 2}, decode_tokens);
    setup_requests_around_stop_token(reference, {0, 2}, decode_tokens);
    const request_slot_state_type before = request_slot_state(stopped, stopped_request_slot);

    const queue_step_output stopped_output = stopped.run(num_drafts);
    const queue_step_output reference_output = reference.run(num_drafts);

    require_state_kept(before, request_slot_state(stopped, stopped_request_slot), {203}, {12});
    REQUIRE(first_generated_token(stopped_output, 0) == 10);
    require_step_without_stopped_request(stopped, stopped_output, reference, reference_output);
    REQUIRE(first_generated_token(stopped_output, 2) == 7);
}

}  // namespace

TEST_CASE(
    "a request whose token of the table is a stop token takes no part in the step, keeps its state, and the other "
    "requests run as in a step without it"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("with drafts that the other decoding request accepts") {
        require_stop_token_request_left_out(model_layouts::kv, agreeing_draft_step);
    }
    SECTION("without drafts") {
        require_stop_token_request_left_out(model_layouts::kv, std::nullopt);
    }
    SECTION("with a recurrent state layout and drafts that the other decoding request rejects") {
        require_stop_token_request_left_out(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);
    }
    SECTION("with a sliding window layout whose first block the request has passed") {
        require_stop_token_request_left_out(model_layouts::kv_and_sliding_window, std::nullopt);
    }
}

TEST_CASE("a request whose token of the table is a stop token keeps its accumulated mass") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model = make_column_0_mass_model();
    step_setup stopped;
    step_setup reference;
    setup_requests_around_stop_token(stopped, {0, 1, 2}, 1);
    setup_requests_around_stop_token(reference, {0, 2}, 1);
    for (step_setup* setup : {&stopped, &reference}) {
        set_mass_policy(*setup, 0, 16, 16, 0.25, 2.0F, 4.0F);
        set_mass_policy(*setup, stopped_request_slot, 16, 16, 0.25, 2.0F, 4.0F);
    }
    const request_slot_state_type before = request_slot_state(stopped, stopped_request_slot);

    const queue_step_output stopped_output = stopped.run_model(mass_model, no_drafts);
    const queue_step_output reference_output = reference.run_model(mass_model, no_drafts);

    REQUIRE((host_copy<std::int32_t>(stopped_output.generated_counts) == std::vector<std::int32_t>{1, 0, 1}));
    REQUIRE((host_copy<std::int32_t>(reference_output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(first_generated_token(stopped_output, 0) == first_generated_token(reference_output, 0));
    require_state_kept(before, request_slot_state(stopped, stopped_request_slot), {203}, {12});
    REQUIRE(stopped.table.mass_sums[0][1].item<float>() > 0.0F);
    REQUIRE(first_generated_token(stopped_output, 2) == first_generated_token(reference_output, 1));
    REQUIRE(equal_request_slots(stopped.table, reference.table));
}

TEST_CASE(
    "a step whose only request has a stop token as its token of the table generates nothing and keeps every state"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    step_setup setup(model_layouts::kv, agreeing_draft_step);
    setup_requests_around_stop_token(setup, {stopped_request_slot}, 2);
    std::vector<request_slot_state_type> before;
    for (std::int64_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
        before.push_back(request_slot_state(setup, request_slot));
    }

    const queue_step_output output = setup.run(one_draft);

    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{0, 0, 0}));
    require_state_kept(before[0], request_slot_state(setup, 0), {}, {});
    require_state_kept(before[1], request_slot_state(setup, 1), {203}, {12});
    require_state_kept(before[2], request_slot_state(setup, 2), {}, {});
}

TEST_CASE("a prefill chunk whose token of the table is a stop token runs as without stop tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const bool draws = GENERATE(true, false);
    CAPTURE(draws);
    step_setup with_stop_token;
    step_setup without_stop_token;
    for (step_setup* setup : {&with_stop_token, &without_stop_token}) {
        setup_prefill_chunk_of_request_0(*setup, draws);
        setup->set_blocks(0, 0, {100, 101, 102, 103}, {0, 4, 8, 12});
        setup->table.tokens[0].fill_(stop_token);
    }
    with_stop_token.stop_tokens = at::tensor(std::vector<std::int64_t>{stop_token}).to(device);

    const queue_step_output output = with_stop_token.run(no_drafts);
    const queue_step_output reference_output = without_stop_token.run(no_drafts);

    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{draws ? 1 : 0, 0, 0}));
    REQUIRE(
        (host_copy<std::int32_t>(output.generated_counts) == host_copy<std::int32_t>(reference_output.generated_counts))
    );
    if (draws) {
        REQUIRE(first_generated_token(output, 0) == 8);
    }
    REQUIRE(entry(with_stop_token.table.tokens, 0) == (draws ? 8 : stop_token));
    REQUIRE(entry(with_stop_token.table.history_positions, 0) == 13);
    REQUIRE(equal_request_slots(with_stop_token.table, without_stop_token.table));
}

}  // namespace pulsarlm::core::testing
