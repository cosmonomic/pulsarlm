#include "pulsarlm/core/step_graph_set.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/eviction.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr std::int32_t scratch_request_slot = 3;
constexpr std::int64_t used_request_slots = 3;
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
    return make_request_table(
        step_shape(),
        descriptors,
        has_draft_model ? vocabulary : 0,
        at::kFloat,
        communicator(),
        device
    );
}

/*!
 * @return The first count values of a contiguous tensor in host memory.
 */
template <typename element_type>
std::span<const element_type> first_values(const at::Tensor& host, std::int64_t count) {
    return std::span<const element_type>(host.data_ptr<element_type>(), static_cast<std::size_t>(count));
}

/*!
 * @brief Two tables with the same request slots: the eager table, on which the test runs queue_step, and the replayed
 * table, on which the test runs a step_graph_set. Every tensor operation of the test runs on this->stream.
 */
class graph_setup {
  public:
    c10::cuda::CUDAStream stream;
    c10::cuda::CUDAStreamGuard stream_guard;
    successor_model model;
    pulsarlm::model& stepped_model;
    successor_head head;
    rejection_sampler verifier = make_single_gpu_verifier();
    std::optional<successor_draft_model> draft_model;
    std::optional<draft_sampler> drafter;
    std::vector<block_descriptor> descriptors;
    request_table eager_table;
    request_table replayed_table;
    at::Tensor stop_tokens;
    std::vector<at::Tensor> blocks;
    std::vector<queue_step_params> eager_params;
    std::optional<step_graph_set> graphs;
    /*!
     * @brief The params of the requests in the request slots 0, 1 and 2 in both tables, as write_params last wrote
     * them.
     */
    std::vector<request_params> params;

    graph_setup(model_layouts layouts, std::optional<std::int64_t> draft_step)
    : graph_setup(layouts, nullptr, draft_step) {}

    /*!
     * @brief A setup whose steps run stepped_model, which has the block descriptors of a successor_model of one kv
     * layout.
     */
    graph_setup(pulsarlm::model& stepped_model, std::optional<std::int64_t> draft_step)
    : graph_setup(model_layouts::kv, &stepped_model, draft_step) {}

    std::vector<request_table*> tables() {
        return std::vector<request_table*>{&this->eager_table, &this->replayed_table};
    }

    /*!
     * @return The params of a step without requests and without new blocks in host memory, with the capacities of the
     * size bucket bucket.
     */
    queue_step_params make_host_params(std::size_t bucket) const {
        return make_padding_params(step_shape(), this->descriptors, bucket, host_device);
    }

    void give_block(std::int64_t request_slot) {
        this->blocks.push_back(at::zeros({64}, at::device(device).dtype(at::kByte)));
        const auto block_ptr = reinterpret_cast<std::int64_t>(this->blocks.back().data_ptr());
        for (request_table* table : this->tables()) {
            table->block_ptrs[request_slot][0].fill_(block_ptr);
            table->block_rope_positions[request_slot][0].fill_(0);
            table->block_counts[request_slot][0].fill_(1);
        }
    }

    void set_recurrent_blocks(std::int64_t request_slot, const std::vector<std::int64_t>& block_ptrs) {
        for (request_table* table : this->tables()) {
            assign(
                table->block_ptrs[request_slot].narrow(0, recurrent_layout_offset, recurrent_layout_capacity),
                block_ptrs
            );
            table->block_counts[request_slot][recurrent_layout].fill_(recurrent_layout_capacity);
        }
    }

    void write_params(std::int64_t request_slot) {
        for (request_table* table : this->tables()) {
            upload_request_params(*table, static_cast<std::uint32_t>(request_slot), this->params[request_slot]);
        }
    }

    /*!
     * @brief Gives the request in the request slot request_slot the history position history_position in both tables
     * and the params of a request that reads its token of the table, has generated one token and can generate 100 more.
     */
    void set_decoding(std::int64_t request_slot, std::int64_t history_position) {
        for (request_table* table : this->tables()) {
            table->history_positions[request_slot].fill_(history_position);
        }
        this->params[request_slot].prefill_end_position = static_cast<std::uint64_t>(history_position);
        this->params[request_slot].max_generated_tokens = 101;
        this->write_params(request_slot);
    }

    /*!
     * @brief Gives the request in the request slot request_slot the history position history_position in both tables
     * and the params of a request whose prefill chunk of input_token_count tokens draws the first next token.
     */
    void set_prefill(std::int64_t request_slot, std::int64_t history_position, std::int64_t input_token_count) {
        for (request_table* table : this->tables()) {
            table->history_positions[request_slot].fill_(history_position);
        }
        this->params[request_slot].prefill_end_position = static_cast<std::uint64_t>(
            history_position + input_token_count
        );
        this->write_params(request_slot);
    }

    void write_requests(
        const queue_step_params& params,
        const std::vector<std::int32_t>& request_slots,
        const std::vector<std::int32_t>& input_token_counts
    ) {
        const std::int64_t requests = static_cast<std::int64_t>(request_slots.size());
        assign(params.request_slots.narrow(0, 0, requests), request_slots);
        assign(params.input_token_counts.narrow(0, 0, requests), input_token_counts);
        for (const std::int32_t request_slot : request_slots) {
            this->give_block(request_slot);
        }
    }

    void build_graphs() {
        this->graphs.emplace(
            this->replayed_table,
            this->stepped_model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            communicator(),
            this->stop_tokens,
            step_shape(),
            this->descriptors,
            this->stream
        );
    }

    /*!
     * @brief Gives the request in the request slot request_slot the blocks block_ptrs at the RoPE positions
     * rope_positions in the layout at the position layout, in both tables.
     */
    void set_blocks(
        std::int64_t request_slot,
        std::int64_t layout,
        const std::vector<std::int64_t>& block_ptrs,
        const std::vector<std::int32_t>& rope_positions
    ) {
        for (request_table* table : this->tables()) {
            const std::int64_t start = table->layout_offsets[layout].item<std::int32_t>();
            const std::int64_t blocks = static_cast<std::int64_t>(block_ptrs.size());
            assign(table->block_ptrs[request_slot].narrow(0, start, blocks), block_ptrs);
            assign(table->block_rope_positions[request_slot].narrow(0, start, blocks), rope_positions);
            table->block_counts[request_slot][layout].fill_(blocks);
        }
    }

    /*!
     * @brief Runs queue_step on the eager table with the params of host_params on the GPU, cut to the capacities of
     * the smallest size bucket that has room for the input tokens of host_params.
     */
    queue_step_output run_eager(const queue_step_params& host_params, bool drafts, bool filters) {
        const std::int64_t input_tokens = host_params.input_token_counts.sum().item<std::int64_t>();
        const std::vector<std::size_t> buckets = make_input_size_buckets(step_shape());
        const std::size_t bucket = *std::ranges::find_if(buckets, [input_tokens](std::size_t each) {
            return static_cast<std::int64_t>(each) >= input_tokens;
        });
        const queue_step_params capacities = make_padding_params(step_shape(), this->descriptors, bucket, host_device);
        const auto cut = [](const at::Tensor& host, const at::Tensor& capacity) {
            return host.narrow(0, 0, capacity.size(0)).to(device);
        };
        const queue_step_params& params = this->eager_params.emplace_back(
            queue_step_params{
                .request_slots = cut(host_params.request_slots, capacities.request_slots),
                .input_token_counts = cut(host_params.input_token_counts, capacities.input_token_counts),
                .prefill_tokens = cut(host_params.prefill_tokens, capacities.prefill_tokens),
                .appended_block_request_slots = cut(
                    host_params.appended_block_request_slots,
                    capacities.appended_block_request_slots
                ),
                .appended_block_layouts = cut(host_params.appended_block_layouts, capacities.appended_block_layouts),
                .appended_block_offsets = cut(host_params.appended_block_offsets, capacities.appended_block_offsets),
                .appended_block_ptrs = cut(host_params.appended_block_ptrs, capacities.appended_block_ptrs),
                .replaced_block_request_slots = cut(
                    host_params.replaced_block_request_slots,
                    capacities.replaced_block_request_slots
                ),
                .replaced_block_indices = cut(host_params.replaced_block_indices, capacities.replaced_block_indices),
                .replaced_block_ptrs = cut(host_params.replaced_block_ptrs, capacities.replaced_block_ptrs),
            }
        );
        return queue_step(
            this->eager_table,
            params,
            this->stepped_model,
            this->head,
            this->verifier,
            this->drafter.has_value() ? &*this->drafter : nullptr,
            this->stop_tokens,
            drafts ? static_cast<std::int64_t>(step_shape().max_decode_tokens) - 1 : 0,
            filters,
            this->stream
        );
    }

    /*!
     * @brief Queues the step of host_params on the set with spans that end after the last request, the last input
     * token, the last appended block and the last replaced block, and leaves the padding to the set.
     */
    queue_step_output run_replayed(const queue_step_params& host_params, bool drafts, bool filters) {
        const std::int64_t requests = host_params.input_token_counts.gt(0).sum().item<std::int64_t>();
        const std::int64_t input_tokens = host_params.input_token_counts.sum().item<std::int64_t>();
        const std::int64_t appended_blocks = host_params.appended_block_request_slots.ne(scratch_request_slot)
                                                 .sum()
                                                 .item<std::int64_t>();
        const std::int64_t replaced_blocks = host_params.replaced_block_request_slots.ne(scratch_request_slot)
                                                 .sum()
                                                 .item<std::int64_t>();
        return this->graphs->queue_step_graph({
            .request_slots = first_values<std::int32_t>(host_params.request_slots, requests),
            .input_token_counts = first_values<std::int32_t>(host_params.input_token_counts, requests),
            .prefill_tokens = first_values<std::int64_t>(host_params.prefill_tokens, input_tokens),
            .appended_block_request_slots = first_values<std::int32_t>(
                host_params.appended_block_request_slots,
                appended_blocks
            ),
            .appended_block_layouts = first_values<std::int32_t>(host_params.appended_block_layouts, appended_blocks),
            .appended_block_offsets = first_values<std::int32_t>(host_params.appended_block_offsets, appended_blocks),
            .appended_block_ptrs = first_values<std::int64_t>(host_params.appended_block_ptrs, appended_blocks),
            .replaced_block_request_slots = first_values<std::int32_t>(
                host_params.replaced_block_request_slots,
                replaced_blocks
            ),
            .replaced_block_indices = first_values<std::int32_t>(host_params.replaced_block_indices, replaced_blocks),
            .replaced_block_ptrs = first_values<std::int64_t>(host_params.replaced_block_ptrs, replaced_blocks),
            .drafts = drafts,
            .filters = filters,
        });
    }

    /*!
     * @brief Runs queue_eviction on the eager table for the request slots request_slots in one list.
     */
    void evict_eagerly(const std::vector<std::int32_t>& request_slots) {
        queue_eviction(this->eager_table, at::tensor(request_slots).to(device), communicator(), this->stream);
    }

    /*!
     * @brief Queues queue_eviction_graph on the set for each of the request slots request_slots, in order.
     */
    void evict_replayed(const std::vector<std::int32_t>& request_slots) {
        for (const std::int32_t request_slot : request_slots) {
            this->graphs->queue_eviction_graph(static_cast<std::uint32_t>(request_slot));
        }
    }

    void synchronize() const {
        REQUIRE(cudaStreamSynchronize(this->stream.stream()) == cudaSuccess);
    }

  private:
    graph_setup(model_layouts layouts, pulsarlm::model* stepped_model, std::optional<std::int64_t> draft_step)
    : stream(c10::cuda::getStreamFromPool(false, device.index())),
      stream_guard(this->stream),
      model(layouts),
      stepped_model(stepped_model != nullptr ? *stepped_model : this->model),
      draft_model(make_draft_model(draft_step)),
      drafter(make_drafter(this->draft_model, this->head)),
      descriptors(make_descriptors(this->model, this->draft_model)),
      eager_table(make_table(this->descriptors, this->draft_model.has_value())),
      replayed_table(make_table(this->descriptors, this->draft_model.has_value())),
      stop_tokens(at::empty({0}, at::device(device).dtype(at::kLong))),
      params(used_request_slots, make_greedy_params(0, 100)) {
        for (std::int64_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
            this->write_params(request_slot);
        }
    }
};

std::vector<at::Tensor> step_written_fields(const request_table& table) {
    return std::vector<at::Tensor>{
        table.tokens,
        table.draft_hidden,
        table.history_positions,
        table.rope_positions,
        table.block_ptrs,
        table.block_counts,
        table.block_rope_positions,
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

/*!
 * @brief The request slots of the requests of each field of step_written_fields on the host. The scratch request slot
 * is left out, because several padding entries of a step write the scratch request slot in an undefined order.
 */
std::vector<at::Tensor> request_slot_values(const request_table& table) {
    std::vector<at::Tensor> rows;
    for (const at::Tensor& field : step_written_fields(table)) {
        rows.push_back(field.narrow(0, 0, used_request_slots).cpu());
    }
    return rows;
}

void require_equal_tables(const request_table& eager_table, const request_table& replayed_table) {
    const std::vector<at::Tensor> eager_rows = request_slot_values(eager_table);
    const std::vector<at::Tensor> replayed_rows = request_slot_values(replayed_table);
    for (std::size_t field = 0; field < eager_rows.size(); field++) {
        REQUIRE(at::equal(eager_rows[field], replayed_rows[field]));
    }
}

void require_equal_outputs(const queue_step_output& eager_output, const queue_step_output& replayed_output) {
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(eager_output.generated_counts);
    REQUIRE((host_copy<std::int32_t>(replayed_output.generated_counts) == counts));
    REQUIRE((replayed_output.dropped_block_counts.sizes() == eager_output.dropped_block_counts.sizes()));
    REQUIRE(
        (host_copy<std::int32_t>(replayed_output.dropped_block_counts) ==
         host_copy<std::int32_t>(eager_output.dropped_block_counts))
    );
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
    const queue_step_params& params,
    bool drafts,
    bool filters,
    const std::vector<std::int32_t>& expected_counts
) {
    setup.build_graphs();

    const queue_step_output eager_output = setup.run_eager(params, drafts, filters);
    const queue_step_output replayed_output = setup.run_replayed(params, drafts, filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(replayed_output.generated_counts) == expected_counts));
    require_equal_outputs(eager_output, replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
}

/*!
 * @brief Gives each request in the request slots request_slots one input token at the history position 11 with the
 * blocks 100, 101 and 102 at the RoPE positions 0, 4 and 8, and a policy whose cycles have 4 tokens, so that the
 * request ends a cycle in a step.
 */
void setup_requests_at_cycle_end(
    graph_setup& setup,
    const queue_step_params& params,
    const std::vector<std::int32_t>& request_slots,
    std::int64_t history_position
) {
    setup.write_requests(params, request_slots, std::vector<std::int32_t>(request_slots.size(), 1));
    for (const std::int32_t request_slot : request_slots) {
        for (request_table* table : setup.tables()) {
            table->tokens[request_slot].fill_(9);
        }
        setup.params[request_slot].cycle_tokens = 4;
        setup.params[request_slot].mass_tokens = 4;
        setup.params[request_slot].working_pages = 1;
        setup.params[request_slot].capacity_pages = 2;
        setup.params[request_slot].threshold_quantile = 0.0;
        setup.params[request_slot].min_samples = 2;
        setup.params[request_slot].attention_mass_decay = 0.25;
        setup.set_decoding(request_slot, history_position);
        for (request_table* table : setup.tables()) {
            assign(table->block_ptrs[request_slot].narrow(0, 0, 3), std::vector<std::int64_t>{100, 101, 102});
            assign(table->block_rope_positions[request_slot].narrow(0, 0, 3), std::vector<std::int32_t>{0, 4, 8});
            assign(table->mass_sums[request_slot].narrow(0, 0, 3), std::vector<float>{2.0F, 1.0F, 0.5F});
            assign(table->mass_norms[request_slot].narrow(0, 0, 3), std::vector<float>{4.0F, 3.0F, 1.0F});
            table->block_counts[request_slot][0].fill_(3);
            table->rope_positions[request_slot].fill_(history_position);
        }
    }
}

/*!
 * @brief Runs one step eagerly and replayed, then the eviction of the request slots request_slots eagerly in one list
 * and replayed with one call of queue_eviction_graph for each request slot in the order of request_slots, and requires
 * equal outputs and tables.
 */
void require_equal_steps_with_eviction(
    graph_setup& setup,
    const queue_step_params& params,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& expected_counts
) {
    setup.build_graphs();

    const queue_step_output eager_output = setup.run_eager(params, without_drafts, without_filters);
    const queue_step_output replayed_output = setup.run_replayed(params, without_drafts, without_filters);
    setup.evict_eagerly(request_slots);
    setup.evict_replayed(request_slots);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(replayed_output.generated_counts) == expected_counts));
    require_equal_outputs(eager_output, replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
}

void setup_drafting_request_1(graph_setup& setup, const queue_step_params& params) {
    setup.write_requests(params, {1}, {2});
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
    }
    setup.set_decoding(1, 20);
}

void setup_decoding_request_1(graph_setup& setup, const queue_step_params& params) {
    setup.write_requests(params, {1}, {1});
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
    }
    setup.set_decoding(1, 20);
}

void require_equal_sampling_steps(std::int64_t top_k, bool filters) {
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);
    setup.params[1].temperature = 1.0F;
    setup.params[1].top_k = static_cast<std::uint64_t>(top_k);
    setup.params[1].seed = 1234;
    setup.write_params(1);
    setup.build_graphs();

    const queue_step_output eager_output = setup.run_eager(params, with_drafts, filters);
    const queue_step_output replayed_output = setup.run_replayed(params, with_drafts, filters);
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
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);

    require_equal_steps(setup, params, with_drafts, without_filters, {2, 0, 0});
}

TEST_CASE("a replayed step whose draft is rejected equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, disagreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);

    require_equal_steps(setup, params, with_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step without drafts in a set with a draft sampler equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_decoding_request_1(setup, params);

    require_equal_steps(setup, params, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a set without a draft sampler replays a step without drafts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_decoding_request_1(setup, params);

    require_equal_steps(setup, params, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step with a prefill chunk and a request that drafts equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup.write_requests(params, {2, 0}, {2, 2});
    assign(params.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    setup.set_prefill(2, 0, 2);
    setup.set_decoding(0, 0);
    for (request_table* table : setup.tables()) {
        table->tokens[0].fill_(9);
    }

    require_equal_steps(setup, params, with_drafts, without_filters, {1, 2, 0});
}

TEST_CASE("a replayed step that accumulates mass equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model(
        at::tensor(std::vector<float>{0.5F, 0.25F}).to(device),
        at::tensor(std::vector<float>{1.5F, 0.75F}).to(device)
    );
    graph_setup setup(mass_model, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup.write_requests(params, {2, 0}, {2, 2});
    assign(params.prefill_tokens, std::vector<std::int64_t>{5, 6, 0, 0, 0, 0, 0, 0});
    for (const std::int64_t request_slot : {0, 2}) {
        setup.params[request_slot].cycle_tokens = 16;
        setup.params[request_slot].mass_tokens = 16;
        setup.params[request_slot].threshold_quantile = 0.0;
        setup.params[request_slot].attention_mass_decay = 0.25;
    }
    setup.set_prefill(2, 0, 2);
    setup.set_decoding(0, 0);
    for (request_table* table : setup.tables()) {
        table->tokens[0].fill_(9);
        for (const std::int64_t request_slot : {0, 2}) {
            table->mass_sums[request_slot][0].fill_(2.0);
            table->mass_norms[request_slot][0].fill_(4.0);
        }
    }

    require_equal_steps(setup, params, with_drafts, without_filters, {1, 2, 0});
    const std::vector<float> sums = host_copy<float>(setup.replayed_table.mass_sums.select(1, 0));
    REQUIRE(std::abs(sums[0] - (2.0F * 0.5625F + 0.25F * 0.75F * 0.5F + 0.25F * 0.25F)) <= 1e-6F);
    REQUIRE(std::abs(sums[2] - (2.0F * 0.5625F + 0.5F + 0.25F)) <= 1e-6F);
}

TEST_CASE("the eviction graph of one request after a replayed step that ends its cycle equals the eager eviction") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model(
        at::tensor(std::vector<float>{0.5F, 0.25F}).to(device),
        at::tensor(std::vector<float>{1.5F, 0.75F}).to(device)
    );
    graph_setup setup(mass_model, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_requests_at_cycle_end(setup, params, {1}, 11);

    require_equal_steps_with_eviction(setup, params, {1}, {1, 0, 0});
    REQUIRE(setup.replayed_table.block_counts[1][0].item<std::int32_t>() == 1);
    REQUIRE(setup.replayed_table.block_ptrs[1][0].item<std::int64_t>() == 102);
    REQUIRE(setup.replayed_table.rope_positions[1].item<std::int64_t>() == 4);
    REQUIRE(setup.replayed_table.density_counts[1][0].item<std::int64_t>() == 1);
}

TEST_CASE("two calls of the eviction graph in the order of two requests equal the eager eviction of both in one list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model(
        at::tensor(std::vector<float>{0.5F, 0.25F}).to(device),
        at::tensor(std::vector<float>{1.5F, 0.75F}).to(device)
    );
    graph_setup setup(mass_model, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_requests_at_cycle_end(setup, params, {2, 0}, 11);

    require_equal_steps_with_eviction(setup, params, {2, 0}, {1, 1, 0});
    for (const std::int64_t request_slot : {2, 0}) {
        REQUIRE(setup.replayed_table.block_counts[request_slot][0].item<std::int32_t>() == 1);
        REQUIRE(setup.replayed_table.block_ptrs[request_slot][0].item<std::int64_t>() == 102);
        REQUIRE(setup.replayed_table.rope_positions[request_slot].item<std::int64_t>() == 4);
        REQUIRE(setup.replayed_table.density_counts[request_slot][0].item<std::int64_t>() == 1);
    }
}

TEST_CASE("a replayed step that ends no cycle and no call of the eviction graph leave the eviction fields unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constant_mass_model mass_model(
        at::tensor(std::vector<float>{0.5F, 0.25F}).to(device),
        at::tensor(std::vector<float>{1.5F, 0.75F}).to(device)
    );
    graph_setup setup(mass_model, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_requests_at_cycle_end(setup, params, {1}, 9);
    for (request_table* table : setup.tables()) {
        table->density_counts[1].fill_(7);
        table->density_means[1].fill_(0.25);
        table->density_m2s[1].fill_(0.5);
        table->score_counts[1].fill_(9);
        table->score_means[1].fill_(0.75);
        table->score_m2s[1].fill_(1.5);
    }
    const auto moments = [&setup] {
        return std::vector<at::Tensor>{
            setup.replayed_table.density_counts[1].clone(),
            setup.replayed_table.density_means[1].clone(),
            setup.replayed_table.density_m2s[1].clone(),
            setup.replayed_table.score_counts[1].clone(),
            setup.replayed_table.score_means[1].clone(),
            setup.replayed_table.score_m2s[1].clone(),
        };
    };
    const std::vector<at::Tensor> moments_before = moments();

    require_equal_steps(setup, params, without_drafts, without_filters, {1, 0, 0});

    const std::vector<at::Tensor> moments_after = moments();
    for (std::size_t field = 0; field < moments_before.size(); field++) {
        REQUIRE(at::equal(moments_before[field], moments_after[field]));
    }
    REQUIRE(setup.replayed_table.block_counts[1][0].item<std::int32_t>() == 3);
    REQUIRE(setup.replayed_table.block_ptrs[1][0].item<std::int64_t>() == 100);
    REQUIRE(setup.replayed_table.rope_positions[1].item<std::int64_t>() == 10);
}

TEST_CASE("two steps queued without a wait between them equal two eager steps and keep separate outputs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);
    setup.build_graphs();

    const queue_step_output first_eager_output = setup.run_eager(params, with_drafts, without_filters);
    const queue_step_output second_eager_output = setup.run_eager(params, with_drafts, without_filters);
    const queue_step_output first_replayed_output = setup.run_replayed(params, with_drafts, without_filters);
    const queue_step_output second_replayed_output = setup.run_replayed(params, with_drafts, without_filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int64_t>(first_replayed_output.generated_tokens[0]) == std::vector<std::int64_t>{10, 11}));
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
    const queue_step_params params = setup.make_host_params(make_input_size_buckets(step_shape()).front());
    setup_decoding_request_1(setup, params);

    require_equal_steps(setup, params, without_drafts, without_filters, {1, 0, 0});
}

TEST_CASE("a replayed step of the largest size bucket with an appended block equals the eager step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, agreeing_draft_step);
    const queue_step_params params = setup.make_host_params(make_input_size_buckets(step_shape()).back());
    setup.write_requests(params, {0, 1, 2}, {8, 2, 2});
    setup.set_prefill(0, 0, 8);
    setup.set_decoding(1, 0);
    setup.set_decoding(2, 0);
    assign(params.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0});
    params.appended_block_request_slots[0].fill_(0);
    params.appended_block_layouts[0].fill_(0);
    params.appended_block_offsets[0].fill_(0);
    params.appended_block_ptrs[0].fill_(4096);
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(9);
        table->tokens[2].fill_(20);
    }

    require_equal_steps(setup, params, with_drafts, without_filters, {1, 2, 2});
}

TEST_CASE("replayed steps with and without filters equal the eager steps with the same flag") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_equal_sampling_steps(3, with_filters);
    require_equal_sampling_steps(std::numeric_limits<std::int64_t>::max(), without_filters);
}

TEST_CASE("the output of a replayed step is in pinned host memory and has the shapes of the shape") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv_and_sliding_window, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_decoding_request_1(setup, params);
    setup.build_graphs();

    const queue_step_output output = setup.run_replayed(params, without_drafts, without_filters);
    setup.synchronize();

    REQUIRE((output.generated_tokens.sizes().vec() == std::vector<std::int64_t>{3, 2}));
    REQUIRE(output.generated_tokens.scalar_type() == at::kLong);
    REQUIRE(output.generated_tokens.is_cpu());
    REQUIRE(output.generated_tokens.is_pinned());
    REQUIRE((output.generated_counts.sizes().vec() == std::vector<std::int64_t>{3}));
    REQUIRE(output.generated_counts.scalar_type() == at::kInt);
    REQUIRE(output.generated_counts.is_cpu());
    REQUIRE(output.generated_counts.is_pinned());
    REQUIRE((output.dropped_block_counts.sizes().vec() == std::vector<std::int64_t>{3, 1}));
    REQUIRE(output.dropped_block_counts.scalar_type() == at::kInt);
    REQUIRE(output.dropped_block_counts.is_cpu());
    REQUIRE(output.dropped_block_counts.is_pinned());
    REQUIRE((host_copy<std::int32_t>(output.generated_counts) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE(output.generated_tokens[0][0].item<std::int64_t>() == 10);
}

TEST_CASE(
    "a replayed step whose draft is rejected turns the decode blocks of a recurrent state layout like the eager "
    "step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv_and_recurrent_state, disagreeing_draft_step);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);
    setup.set_decoding(1, 5);
    setup.set_recurrent_blocks(1, {700, 701, 702, 703});

    require_equal_steps(setup, params, with_drafts, without_filters, {1, 0, 0});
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
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup_drafting_request_1(setup, params);
    setup.set_recurrent_blocks(1, {700, 701, 702, 703});
    const std::vector<at::Tensor> rows_before = request_slot_values(setup.replayed_table);

    setup.build_graphs();
    setup.synchronize();

    const std::vector<at::Tensor> rows_after = request_slot_values(setup.replayed_table);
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
            const queue_step_params params = setup.make_host_params(size_bucket);
            setup_drafting_request_1(setup, params);
            start.arrive_and_wait();
            for (std::size_t capture = 0; capture < captures; capture++) {
                setup.build_graphs();
            }
            const queue_step_output eager_output = setup.run_eager(params, with_drafts, without_filters);
            const queue_step_output replayed_output = setup.run_replayed(params, with_drafts, without_filters);
            if (cudaStreamSynchronize(setup.stream.stream()) != cudaSuccess) {
                failures[thread] = "the stream reported an error";
                return;
            }
            counts[thread] = host_copy<std::int32_t>(replayed_output.generated_counts);
            const std::vector<at::Tensor> eager_rows = request_slot_values(setup.eager_table);
            const std::vector<at::Tensor> replayed_rows = request_slot_values(setup.replayed_table);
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

namespace {

/*!
 * @brief A successor_model of one kv layout that writes the number of entries of request_token_ids of every batch,
 * which is the size bucket of the step, to token_count.
 */
class bucket_recording_model final : public pulsarlm::model {
  public:
    /*!
     * @param token_count int64 [1] on the GPU of the step.
     */
    explicit bucket_recording_model(const at::Tensor& token_count)
    : successor(model_layouts::kv),
      token_count(token_count) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->successor.block_descriptors();
    }

    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        model_output output = this->successor(b, stream);
        this->token_count.fill_(b.request_token_ids.size(0));
        return output;
    }

  private:
    successor_model successor;
    at::Tensor token_count;  // int64 [1]
};

/*!
 * @return The size bucket of the replayed step of a prefill chunk of prefill_tokens input tokens of the request in
 * request slot 0, followed by decoding_requests decoding requests with one input token in the request slots 1 and 2.
 * The call requires that the replayed step equals the eager step.
 */
std::int64_t replayed_size_bucket(std::int32_t prefill_tokens, std::size_t decoding_requests) {
    const at::Tensor token_count = at::zeros({1}, at::device(device).dtype(at::kLong));
    bucket_recording_model recording_model(token_count);
    graph_setup setup(recording_model, std::nullopt);
    const queue_step_params params = setup.make_host_params(make_input_size_buckets(step_shape()).back());
    std::vector<std::int32_t> request_slots;
    std::vector<std::int32_t> input_token_counts;
    std::vector<std::int32_t> generated_counts(3, 0);
    if (prefill_tokens > 0) {
        request_slots.push_back(0);
        input_token_counts.push_back(prefill_tokens);
        generated_counts[0] = 1;
    }
    for (std::size_t request = 0; request < decoding_requests; request++) {
        generated_counts[request_slots.size()] = 1;
        request_slots.push_back(static_cast<std::int32_t>(1 + request));
        input_token_counts.push_back(1);
    }
    setup.write_requests(params, request_slots, input_token_counts);
    if (prefill_tokens > 0) {
        setup.set_prefill(0, 0, prefill_tokens);
        std::vector<std::int64_t> tokens(static_cast<std::size_t>(params.prefill_tokens.size(0)), 0);
        for (std::int32_t i = 0; i < prefill_tokens; i++) {
            tokens[static_cast<std::size_t>(i)] = 1 + i;
        }
        assign(params.prefill_tokens, tokens);
        if (prefill_tokens > static_cast<std::int32_t>(step_shape().page_size)) {
            params.appended_block_request_slots[0].fill_(0);
            params.appended_block_ptrs[0].fill_(4096);
        }
    }
    for (std::size_t request = 0; request < decoding_requests; request++) {
        const auto request_slot = static_cast<std::int64_t>(1 + request);
        setup.set_decoding(request_slot, 0);
        for (request_table* table : setup.tables()) {
            table->tokens[request_slot].fill_(9);
        }
    }

    require_equal_steps(setup, params, without_drafts, without_filters, generated_counts);
    return token_count.item<std::int64_t>();
}

}  // namespace

TEST_CASE("the set replays the graph of the smallest size bucket that has room for the input tokens of the step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::size_t> buckets = make_input_size_buckets(step_shape());
    const auto smallest_bucket = [&buckets](std::size_t input_tokens) {
        return static_cast<std::int64_t>(*std::ranges::find_if(buckets, [input_tokens](std::size_t bucket) {
            return bucket >= input_tokens;
        }));
    };

    REQUIRE(replayed_size_bucket(0, 1) == smallest_bucket(1));
    REQUIRE(replayed_size_bucket(3, 0) == smallest_bucket(3));
    REQUIRE(replayed_size_bucket(5, 0) == smallest_bucket(5));
    REQUIRE(replayed_size_bucket(8, 2) == smallest_bucket(10));
    REQUIRE(smallest_bucket(10) == static_cast<std::int64_t>(buckets.back()));
    REQUIRE(smallest_bucket(5) < static_cast<std::int64_t>(buckets.back()));
}

TEST_CASE("the output of a replayed step contains the numbers of the sliding window blocks that the step removed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv_and_sliding_window, std::nullopt);
    const queue_step_params params = setup.make_host_params(size_bucket);
    assign(params.request_slots, std::vector<std::int32_t>{1, 2, scratch_request_slot});
    assign(params.input_token_counts, std::vector<std::int32_t>{1, 1, 0});
    for (const std::int64_t request_slot : {1, 2}) {
        const std::int64_t position = request_slot == 1 ? 10 : 9;
        setup.set_decoding(request_slot, position);
        for (request_table* table : setup.tables()) {
            table->tokens[request_slot].fill_(9);
            table->rope_positions[request_slot].fill_(position);
        }
        for (const std::int64_t layout : {0, 1}) {
            const std::int64_t first = 100 * request_slot + 10 * layout;
            setup.set_blocks(request_slot, layout, {first, first + 1, first + 2}, {0, 4, 8});
        }
    }
    setup.build_graphs();

    const queue_step_output eager_output = setup.run_eager(params, without_drafts, without_filters);
    const queue_step_output replayed_output = setup.run_replayed(params, without_drafts, without_filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(replayed_output.dropped_block_counts) == std::vector<std::int32_t>{1, 0, 0}));
    require_equal_outputs(eager_output, replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
    REQUIRE(setup.replayed_table.block_counts[1][1].item<std::int32_t>() == 2);
    REQUIRE(setup.replayed_table.block_counts[2][1].item<std::int32_t>() == 3);
}

TEST_CASE("the set pads params whose spans end before the capacities, so that no entry of an earlier step remains") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, std::nullopt);
    const queue_step_params first_params = setup.make_host_params(2);
    setup.write_requests(first_params, {0, 1}, {1, 1});
    assign(first_params.appended_block_request_slots.narrow(0, 0, 2), std::vector<std::int32_t>{0, 1});
    assign(first_params.appended_block_ptrs.narrow(0, 0, 2), std::vector<std::int64_t>{500, 600});
    for (const std::int64_t request_slot : {0, 1}) {
        setup.set_decoding(request_slot, 1);
        for (request_table* table : setup.tables()) {
            table->tokens[request_slot].fill_(9);
            table->rope_positions[request_slot].fill_(1);
        }
    }
    const queue_step_params second_params = setup.make_host_params(2);
    setup.write_requests(second_params, {2}, {2});
    assign(second_params.prefill_tokens, std::vector<std::int64_t>{5, 6});
    setup.set_prefill(2, 0, 2);
    setup.build_graphs();

    const queue_step_output first_eager_output = setup.run_eager(first_params, without_drafts, without_filters);
    const queue_step_output second_eager_output = setup.run_eager(second_params, without_drafts, without_filters);
    const queue_step_output first_replayed_output = setup.run_replayed(first_params, without_drafts, without_filters);
    const queue_step_output second_replayed_output = setup.run_replayed(second_params, without_drafts, without_filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(first_replayed_output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE((host_copy<std::int32_t>(second_replayed_output.generated_counts) == std::vector<std::int32_t>{1, 0, 0}));
    REQUIRE(second_replayed_output.generated_tokens[0][0].item<std::int64_t>() == 7);
    require_equal_outputs(first_eager_output, first_replayed_output);
    require_equal_outputs(second_eager_output, second_replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
    for (const std::int64_t request_slot : {0, 1}) {
        REQUIRE(setup.replayed_table.history_positions[request_slot].item<std::int64_t>() == 2);
        REQUIRE(setup.replayed_table.block_counts[request_slot][0].item<std::int32_t>() == 2);
    }
    REQUIRE(setup.replayed_table.block_counts[2][0].item<std::int32_t>() == 1);
}

namespace {

/*!
 * @return The message of the std::runtime_error that the constructor of step_graph_set throws on each of two ranks
 * of one GPU with tables of shape, or an empty string for a rank whose constructor does not throw it.
 */
std::vector<std::string> construction_errors(const engine_shape& shape) {
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<std::string> errors(2);
    run_on_ranks(2, [&](std::size_t rank) {
        successor_model model(model_layouts::kv);
        successor_head head;
        rejection_sampler verifier = make_single_gpu_verifier();
        const std::span<const block_descriptor> descriptors = model.block_descriptors();
        request_table table = make_request_table(shape, descriptors, 0, at::kFloat, communicators[rank], device);
        const at::Tensor stop_tokens = at::empty({0}, at::device(device).dtype(at::kLong));
        try {
            step_graph_set graphs(
                table,
                model,
                head,
                verifier,
                nullptr,
                communicators[rank],
                stop_tokens,
                shape,
                descriptors,
                c10::cuda::getCurrentCUDAStream()
            );
        } catch (const std::runtime_error& error) {
            errors[rank] = error.what();
        }
    });
    return errors;
}

}  // namespace

TEST_CASE("the set of two ranks captures the eviction of one request with a number of pages that is no multiple of 4") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    engine_shape shape = step_shape();
    shape.max_context_window = 5 * shape.page_size;

    const std::vector<std::string> errors = construction_errors(shape);

    REQUIRE((errors == std::vector<std::string>(2)));
}

TEST_CASE("the set throws when a CUDA graph cannot capture the all-gather of the scores of one kv layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    engine_shape shape = step_shape();
    shape.max_context_window = 300000 * shape.page_size;

    const std::vector<std::string> errors = construction_errors(shape);

    for (const std::string& error : errors) {
        REQUIRE(error.find("all-gather") != std::string::npos);
    }
}

namespace {

constexpr std::int64_t stop_token = 20;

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

void require_equal_bytes(const std::vector<at::Tensor>& first, const std::vector<at::Tensor>& second) {
    REQUIRE(first.size() == second.size());
    for (std::size_t field = 0; field < first.size(); field++) {
        INFO("field " << field);
        REQUIRE(at::equal(first[field].flatten().view(at::kByte), second[field].flatten().view(at::kByte)));
    }
}

/*!
 * @brief Runs eagerly and replayed one step in which the request in request slot 0 decodes at the history position 0
 * with 2 input tokens, the request in request slot 1, whose token of the table is stop_token, would decode at the
 * history position 1 with 2 input tokens and receives the appended block 4096, and the request in request slot 2 takes
 * a prefill chunk of the tokens 5 and 6. Requires equal outputs and tables with the generated counts expected_counts,
 * that the prefill chunk generates 7, and that the request in request slot 1 keeps its state and its blocks, with the
 * appended block after its first block.
 */
void require_replayed_step_leaves_out_stop_token_request(
    model_layouts layouts,
    std::int64_t draft_step,
    const std::vector<std::int32_t>& expected_counts
) {
    graph_setup setup(layouts, draft_step);
    setup.stop_tokens = at::tensor(std::vector<std::int64_t>{13, stop_token}).to(device);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup.write_requests(params, {0, 1, 2}, {2, 2, 2});
    setup.set_decoding(0, 0);
    setup.set_decoding(1, 1);
    setup.set_prefill(2, 0, 2);
    for (request_table* table : setup.tables()) {
        table->tokens[0].fill_(9);
        table->tokens[1].fill_(stop_token);
        table->rope_positions[1].fill_(1);
        table->draft_hidden[1].fill_(0.5F);
    }
    assign(params.prefill_tokens, std::vector<std::int64_t>{25, 26, 27, 28, 5, 6, 0, 0});
    params.appended_block_request_slots[0].fill_(1);
    params.appended_block_layouts[0].fill_(0);
    params.appended_block_offsets[0].fill_(0);
    params.appended_block_ptrs[0].fill_(4096);
    const bool recurrent = layouts == model_layouts::kv_and_recurrent_state;
    if (recurrent) {
        setup.set_recurrent_blocks(0, {700, 701, 702, 703});
        setup.set_recurrent_blocks(1, {710, 711, 712, 713});
        setup.set_recurrent_blocks(2, {720, 721, 722, 723});
    }
    const std::vector<at::Tensor> rows_before = state_rows(setup.replayed_table, 1);
    const std::int64_t first_block = setup.replayed_table.block_ptrs[1][0].item<std::int64_t>();

    require_equal_steps(setup, params, with_drafts, without_filters, expected_counts);

    REQUIRE(setup.replayed_table.tokens[2].item<std::int64_t>() == 7);
    require_equal_bytes(state_rows(setup.replayed_table, 1), rows_before);
    REQUIRE(setup.replayed_table.block_counts[1][0].item<std::int32_t>() == 2);
    REQUIRE(
        (host_copy<std::int64_t>(setup.replayed_table.block_ptrs[1].narrow(0, 0, 2)) ==
         std::vector<std::int64_t>{first_block, 4096})
    );
    REQUIRE(
        (host_copy<std::int32_t>(setup.replayed_table.block_rope_positions[1].narrow(0, 0, 2)) ==
         std::vector<std::int32_t>{0, 4})
    );
    if (recurrent) {
        REQUIRE(
            (host_copy<std::int64_t>(
                 setup.replayed_table.block_ptrs[1].narrow(0, recurrent_layout_offset, recurrent_layout_capacity)
             ) == std::vector<std::int64_t>{710, 711, 712, 713})
        );
    }
}

}  // namespace

TEST_CASE(
    "a replayed step leaves out a request whose token of the table is a stop token like the eager step, and the "
    "request keeps its state"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("with a draft that the other decoding request accepts") {
        require_replayed_step_leaves_out_stop_token_request(model_layouts::kv, agreeing_draft_step, {2, 0, 1});
    }
    SECTION("with a recurrent state layout and a draft that the other decoding request rejects") {
        require_replayed_step_leaves_out_stop_token_request(
            model_layouts::kv_and_recurrent_state,
            disagreeing_draft_step,
            {1, 0, 1}
        );
    }
}

TEST_CASE(
    "a replayed step after the replayed step that generated a stop token leaves the request out like the eager step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    graph_setup setup(model_layouts::kv, std::nullopt);
    setup.stop_tokens = at::tensor(std::vector<std::int64_t>{stop_token}).to(device);
    const queue_step_params params = setup.make_host_params(size_bucket);
    setup.write_requests(params, {1, 0}, {1, 1});
    setup.set_decoding(1, 2);
    setup.set_decoding(0, 1);
    for (request_table* table : setup.tables()) {
        table->tokens[1].fill_(stop_token - 1);
        table->tokens[0].fill_(9);
        table->rope_positions[1].fill_(2);
        table->rope_positions[0].fill_(1);
    }
    setup.build_graphs();

    const queue_step_output first_eager_output = setup.run_eager(params, without_drafts, without_filters);
    const queue_step_output second_eager_output = setup.run_eager(params, without_drafts, without_filters);
    const queue_step_output first_replayed_output = setup.run_replayed(params, without_drafts, without_filters);
    const queue_step_output second_replayed_output = setup.run_replayed(params, without_drafts, without_filters);
    setup.synchronize();

    REQUIRE((host_copy<std::int32_t>(first_replayed_output.generated_counts) == std::vector<std::int32_t>{1, 1, 0}));
    REQUIRE(first_replayed_output.generated_tokens[0][0].item<std::int64_t>() == stop_token);
    REQUIRE(first_replayed_output.generated_tokens[1][0].item<std::int64_t>() == 10);
    REQUIRE((host_copy<std::int32_t>(second_replayed_output.generated_counts) == std::vector<std::int32_t>{0, 1, 0}));
    REQUIRE(second_replayed_output.generated_tokens[1][0].item<std::int64_t>() == 11);
    require_equal_outputs(first_eager_output, first_replayed_output);
    require_equal_outputs(second_eager_output, second_replayed_output);
    require_equal_tables(setup.eager_table, setup.replayed_table);
    REQUIRE(setup.replayed_table.tokens[1].item<std::int64_t>() == stop_token);
    REQUIRE(setup.replayed_table.history_positions[1].item<std::int64_t>() == 3);
    REQUIRE(setup.replayed_table.rope_positions[1].item<std::int64_t>() == 3);
    REQUIRE(setup.replayed_table.history_positions[0].item<std::int64_t>() == 3);
}

}  // namespace pulsarlm::core::testing
