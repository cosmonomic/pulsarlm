#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/split_vocabulary_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

using namespace models::testing;
using namespace models::testing::qwen3_5_fixtures;

constexpr std::int64_t max_decode_tokens = 3;
constexpr std::int64_t num_drafts = max_decode_tokens - 1;
constexpr double tolerance = 1e-2;

/*!
 * @brief The first input token of each request in the step after its prefix.
 */
const std::vector<std::int64_t> first_positions{21, 15, 24};

/*!
 * @brief A draft model that runs model and records every pass and its hidden states.
 */
class recording_draft_model final : public pulsarlm::draft_model {
  public:
    std::vector<std::pair<batch, at::Tensor>> passes;

    explicit recording_draft_model(pulsarlm::draft_model& model)
    : model(model) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->model.block_descriptors();
    }

    std::size_t draft_hidden_dim() const override {
        return this->model.draft_hidden_dim();
    }

    at::ScalarType draft_hidden_dtype() const override {
        return this->model.draft_hidden_dtype();
    }

    model_output operator()(const batch& pass, const at::Tensor& hidden, c10::cuda::CUDAStream stream) override {
        this->passes.emplace_back(pass, hidden);
        return this->model(pass, hidden, stream);
    }

  private:
    pulsarlm::draft_model& model;
};

/*!
 * @brief The draft tokens and draft logits of the drafting requests from draft_sampler::draft and from draft passes
 * that the test builds on the host, and the number of input tokens of each request in each recorded pass, on the
 * host.
 */
struct draft_result {
    at::Tensor draft_tokens;  // int64 [drafting requests, num_drafts]
    at::Tensor draft_logits;  // [drafting requests, num_drafts, vocabulary rows of this GPU]
    at::Tensor expected_tokens;
    at::Tensor expected_logits;
    std::vector<std::vector<std::int64_t>> pass_token_counts;  // [passes][max_running_requests]
};

/*!
 * @brief The inputs of the one pass of draft_sampler::write_keys and of the pass that the test builds on the host, on
 * the host.
 */
struct key_pass_result {
    std::size_t passes;
    std::vector<std::int32_t> request_offsets;
    std::vector<std::int32_t> expected_request_offsets;
    std::vector<std::int64_t> token_ids;
    std::vector<std::int64_t> expected_token_ids;
    at::Tensor hidden;  // [kept tokens, draft hidden dim]
    at::Tensor expected_hidden;
    at::Tensor positions;  // int64 [2, max_running_requests], the history and the RoPE positions
    at::Tensor expected_positions;
    at::Tensor request_block_offsets;
    at::Tensor expected_request_block_offsets;
};

sampling_inputs greedy_inputs() {
    std::vector<float> temperatures(max_running_requests, 0.0f);
    std::vector<std::int64_t> top_k(max_running_requests, std::numeric_limits<std::int64_t>::max());
    std::vector<float> top_p(max_running_requests, 2.0f);
    return make_inputs(temperatures, top_k, top_p, 1, 0);
}

model_schedule make_three_request_schedule() {
    model_schedule schedule = make_schedule();
    schedule.max_decode_tokens = max_decode_tokens;
    const at::Tensor tokens = at::randint(qwen3_5_fixtures::vocab_size, {history}, at::dtype(at::kLong));
    schedule.tokens.emplace_back(tokens.data_ptr<std::int64_t>(), tokens.data_ptr<std::int64_t>() + history);
    return schedule;
}

template <typename element_type> std::vector<element_type> host_vector(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

std::vector<std::int64_t> token_counts(const batch& pass) {
    const std::vector<std::int32_t> offsets = host_vector<std::int32_t>(pass.request_offsets);
    std::vector<std::int64_t> counts;
    for (std::size_t request = 0; request + 1 < offsets.size(); request++) {
        counts.push_back(offsets[request + 1] - offsets[request]);
    }
    return counts;
}

/*!
 * @brief Runs body(schedule, modules, descriptors, lists, memory, comm, stream) on the model of each of size ranks.
 */
template <typename body_type> void on_every_model_rank(std::int64_t size, body_type body) {
    const any_model_config config = make_config(full_model, std::nullopt);
    const weight_map weights = model_weights(make_weights(full_model), at::kHalf, std::nullopt).first;
    const model_schedule schedule = make_three_request_schedule();
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, rank, size, std::nullopt, false));
    }
    std::vector<communicator> communicators = make_communicators(size);
    c10::cuda::device_synchronize();
    on_every_rank(static_cast<std::size_t>(size), [&](std::size_t rank, c10::cuda::CUDAStream stream) {
        const communicator comm = communicators[rank];
        model_module_set modules = make_model(
            config,
            sliced[rank],
            std::move(communicators[rank]),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
        std::vector<block_descriptor> descriptors(
            modules.model->block_descriptors().begin(),
            modules.model->block_descriptors().end()
        );
        const auto draft_descriptors = modules.draft_model->block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
        const std::int64_t bytes = largest_block_bytes(descriptors);
        const ops::testing::block_lists
            lists = place_blocks(descriptors, schedule, bytes, static_cast<std::uint32_t>(rank) + 1);
        const ops::testing::block_memory memory(total_blocks(lists) * bytes);
        body(rank, schedule, modules, descriptors, lists, memory, comm, stream);
    });
}

/*!
 * @brief The model_output::draft_hidden of the model for the token before first_positions[r] of each request r,
 * after the model has run on the tokens before first_positions.
 */
at::Tensor run_prefixes(
    const model_schedule& schedule,
    model_module_set& modules,
    std::span<const block_descriptor> descriptors,
    const ops::testing::block_lists& lists,
    const ops::testing::block_memory& memory,
    c10::cuda::CUDAStream stream
) {
    std::vector<request_chunk> chunks;
    for (const std::int64_t position : first_positions) {
        chunks.emplace_back(0, position);
    }
    const model_batch prefix = make_model_batch(descriptors, memory, lists, schedule, chunks);
    const model_output output = (*modules.model)(prefix.b, stream);
    std::vector<std::int64_t> last_rows;
    for (std::size_t request = 0; request < first_positions.size(); request++) {
        last_rows.push_back(prefix.request_offsets[request + 1] - 1);
    }
    return output.draft_hidden.index_select(0, ops::testing::int64_device(last_rows));
}

std::vector<draft_result> run_drafts(std::int64_t size, const std::vector<bool>& drafting) {
    std::vector<draft_result> results(static_cast<std::size_t>(size));
    on_every_model_rank(
        size,
        [&](std::size_t rank,
            const model_schedule& schedule,
            model_module_set& modules,
            std::span<const block_descriptor> descriptors,
            const ops::testing::block_lists& lists,
            const ops::testing::block_memory& memory,
            const communicator& comm,
            c10::cuda::CUDAStream stream) {
            const at::Tensor hidden = run_prefixes(schedule, modules, descriptors, lists, memory, stream);
            const auto requests = static_cast<std::int64_t>(first_positions.size());
            std::vector<request_chunk> step_chunks;
            std::vector<std::int64_t> next_tokens;
            std::vector<std::int64_t> drafts;
            std::vector<std::int64_t> drafting_requests;
            for (std::int64_t request = 0; request < requests; request++) {
                const auto index = static_cast<std::size_t>(request);
                const std::int64_t first = first_positions[index];
                step_chunks.emplace_back(first, first + 1 + (drafting[index] ? num_drafts : 0));
                next_tokens.push_back(schedule.tokens[index][static_cast<std::size_t>(first)]);
                drafts.push_back(drafting[index] ? 1 : 0);
                if (drafting[index]) {
                    drafting_requests.push_back(request);
                }
            }
            const model_batch step = make_model_batch(descriptors, memory, lists, schedule, step_chunks);
            const at::Tensor drafting_rows = ops::testing::int64_device(drafting_requests);
            const sampling_inputs sampling = greedy_inputs();

            const at::Tensor saved = memory.bytes().clone();
            recording_draft_model recorder(*modules.draft_model);
            draft_sampler drafter(recorder, *modules.lm_head, communicator(comm), page_size);
            const draft_output drafted = drafter.draft(
                step.b,
                ops::testing::int64_device(next_tokens),
                hidden,
                ops::testing::int64_device(drafts).to(at::kBool),
                sampling,
                num_drafts,
                stream
            );
            draft_result result{
                .draft_tokens = drafted.draft_tokens.index_select(0, drafting_rows).cpu(),
                .draft_logits = drafted.draft_logits.index_select(0, drafting_rows).cpu().to(at::kFloat),
                .expected_tokens = at::Tensor(),
                .expected_logits = at::Tensor(),
                .pass_token_counts = {},
            };
            for (const auto& [pass, pass_hidden] : recorder.passes) {
                result.pass_token_counts.push_back(token_counts(pass));
            }

            memory.bytes().copy_(saved);
            sampler greedy(communicator(comm), modules.lm_head->vocab_rows(), noise_stream::draft);
            model_schedule drafted_schedule = schedule;
            at::Tensor previous_hidden = hidden;
            std::vector<at::Tensor> expected_tokens;
            std::vector<at::Tensor> expected_logits;
            for (std::int64_t draft = 0; draft < num_drafts; draft++) {
                std::vector<request_chunk> chunks;
                for (std::int64_t request = 0; request < requests; request++) {
                    const auto index = static_cast<std::size_t>(request);
                    const std::int64_t first = first_positions[index] + (drafting[index] ? draft : 0);
                    chunks.emplace_back(first, drafting[index] ? first + 1 : first);
                }
                const model_batch pass = make_model_batch(descriptors, memory, lists, drafted_schedule, chunks);
                at::Tensor pass_hidden = at::zeros({pass.b.request_token_ids.size(0), hidden_dim}, hidden.options());
                std::vector<std::int64_t> rows(max_running_requests, 0);
                for (const std::int64_t request : drafting_requests) {
                    const std::int64_t row = pass.request_offsets[static_cast<std::size_t>(request)];
                    pass_hidden[row].copy_(previous_hidden[request]);
                    rows[static_cast<std::size_t>(request)] = row;
                }
                const model_output passed = (*modules.draft_model)(pass.b, pass_hidden, stream);
                const at::Tensor row_indices = ops::testing::int64_device(rows);
                const at::Tensor logits = (*modules.lm_head)(passed.hidden, row_indices, stream);
                sampling_inputs counted = sampling;
                counted.draws = sampling.draws.clone();
                counted.draws[1] += draft;
                const at::Tensor tokens = greedy(logits, counted, stream);
                expected_tokens.push_back(tokens.index_select(0, drafting_rows).cpu());
                expected_logits.push_back(logits.index_select(0, drafting_rows).cpu().to(at::kFloat));
                const std::vector<std::int64_t> host_tokens = host_vector<std::int64_t>(tokens);
                for (const std::int64_t request : drafting_requests) {
                    const auto index = static_cast<std::size_t>(request);
                    drafted_schedule
                        .tokens[index]
                               [static_cast<std::size_t>(first_positions[index] + draft + 1)] = host_tokens[index];
                }
                previous_hidden = passed.draft_hidden.index_select(0, row_indices);
            }
            result.expected_tokens = at::stack(expected_tokens, 1);
            result.expected_logits = at::stack(expected_logits, 1);
            results[rank] = result;
        }
    );
    return results;
}

key_pass_result run_key_pass(
    const model_schedule& schedule,
    model_module_set& modules,
    std::span<const block_descriptor> descriptors,
    const ops::testing::block_lists& lists,
    const ops::testing::block_memory& memory,
    const communicator& comm,
    c10::cuda::CUDAStream stream
) {
    const at::Tensor hidden = run_prefixes(schedule, modules, descriptors, lists, memory, stream);
    const std::vector<request_chunk> step_chunks{{21, 24}, {15, 16}, {24, 24}};
    const std::vector<std::int64_t> kept_counts{2, 1, 0};
    const model_batch step = make_model_batch(descriptors, memory, lists, schedule, step_chunks);
    const model_output output = (*modules.model)(step.b, stream);

    recording_draft_model recorder(*modules.draft_model);
    draft_sampler drafter(recorder, *modules.lm_head, communicator(comm), page_size);
    drafter.write_keys(step.b, output.draft_hidden, hidden, ops::testing::int32_device(kept_counts), stream);

    const std::int64_t step_row = step.request_offsets[0];
    const at::Tensor expected_hidden = at::stack({hidden[0], output.draft_hidden[step_row], hidden[1]});
    const std::vector<std::int64_t> expected_token_ids{
        schedule.tokens[0][21],
        schedule.tokens[0][22],
        schedule.tokens[1][15],
    };
    const auto kept_tokens = static_cast<std::int64_t>(expected_token_ids.size());
    const auto& [pass, pass_hidden] = recorder.passes.front();
    return key_pass_result{
        .passes = recorder.passes.size(),
        .request_offsets = host_vector<std::int32_t>(pass.request_offsets),
        .expected_request_offsets = {0, 2, 3, 3},
        .token_ids = host_vector<std::int64_t>(pass.request_token_ids.narrow(0, 0, kept_tokens)),
        .expected_token_ids = expected_token_ids,
        .hidden = pass_hidden.narrow(0, 0, kept_tokens).cpu(),
        .expected_hidden = expected_hidden.cpu(),
        .positions = at::stack({pass.request_history_positions, pass.request_rope_positions}).cpu(),
        .expected_positions = at::stack({step.b.request_history_positions, step.b.request_rope_positions}).cpu(),
        .request_block_offsets = pass.request_block_offsets.cpu(),
        .expected_request_block_offsets = step.b.request_block_offsets.cpu(),
    };
}

std::vector<key_pass_result> run_key_passes(std::int64_t size) {
    std::vector<key_pass_result> results(static_cast<std::size_t>(size));
    on_every_model_rank(
        size,
        [&](std::size_t rank,
            const model_schedule& schedule,
            model_module_set& modules,
            std::span<const block_descriptor> descriptors,
            const ops::testing::block_lists& lists,
            const ops::testing::block_memory& memory,
            const communicator& comm,
            c10::cuda::CUDAStream stream) {
            results[rank] = run_key_pass(schedule, modules, descriptors, lists, memory, comm, stream);
        }
    );
    return results;
}

}  // namespace

TEST_CASE(
    "draft_sampler drafts from the next token and the hidden state of each request as draft passes built on the host",
    "[core][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    const std::vector<std::vector<std::int64_t>> expected_pass_token_counts(num_drafts, {0, 1, 1});

    const std::vector<draft_result> results = run_drafts(size, {false, true, true});

    for (std::size_t rank = 0; rank < results.size(); rank++) {
        CAPTURE(rank);
        const draft_result& result = results[rank];
        CHECK(at::equal(result.draft_tokens, result.expected_tokens));
        const std::int64_t columns = result.expected_logits.size(2);
        CHECK(max_relative_error(result.draft_logits.narrow(2, 0, columns), result.expected_logits) < tolerance);
        CHECK((result.pass_token_counts == expected_pass_token_counts));
    }
}

TEST_CASE("draft_sampler writes the keys of the kept tokens from the hidden states of the model", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);

    const std::vector<key_pass_result> results = run_key_passes(size);

    for (std::size_t rank = 0; rank < results.size(); rank++) {
        CAPTURE(rank);
        const key_pass_result& result = results[rank];
        REQUIRE(result.passes == 1);
        CHECK((result.request_offsets == result.expected_request_offsets));
        CHECK((result.token_ids == result.expected_token_ids));
        CHECK(at::equal(result.hidden, result.expected_hidden));
        CHECK(at::equal(result.positions, result.expected_positions));
        CHECK(at::equal(result.request_block_offsets, result.expected_request_block_offsets));
    }
}

}  // namespace pulsarlm::core::testing
