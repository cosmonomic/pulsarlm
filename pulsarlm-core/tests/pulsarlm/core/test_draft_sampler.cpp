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
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

using namespace models::testing;
using namespace models::testing::qwen3_5_fixtures;

constexpr std::int64_t slots = 3;
constexpr std::int64_t num_drafts = slots - 1;
constexpr double tolerance = 1e-2;

/*!
 * @brief A step of every request: its prefill chunk, and whether its first input token has no draft key yet.
 */
struct draft_step {
    request_chunk chunk;
    bool reads_hidden_state_block;
};

/*!
 * @brief The draft tokens and draft logits of draft_sampler in one step, and those of draft passes that the test
 * builds on the host from the same blocks, on the host.
 */
struct step_drafts {
    at::Tensor draft_tokens;  // int64 [requests, num_drafts]
    at::Tensor draft_logits;  // [requests, num_drafts, vocabulary rows of this GPU]
    at::Tensor expected_tokens;
    at::Tensor expected_logits;
};

sampling_inputs greedy_inputs() {
    std::vector<float> temperatures(max_running_requests, 0.0f);
    std::vector<std::int64_t> top_k(max_running_requests, std::numeric_limits<std::int64_t>::max());
    std::vector<float> top_p(max_running_requests, 2.0f);
    return make_inputs(temperatures, top_k, top_p, 1, 0);
}

/*!
 * @brief Runs the steps on the model of each of size ranks and drafts after each step with draft_sampler. Each step
 * keeps every input token, and the token after the chunk is the next prompt token. The expected drafts come from draft
 * passes built on the host: the first over the kept tokens and the next token, each with the hidden state of the token
 * before it, and the second over the first draft token with the draft model's hidden state.
 */
std::vector<std::vector<step_drafts>> run(std::int64_t size, const std::vector<draft_step>& steps) {
    const any_model_config config = make_config(full_model, std::nullopt);
    const weight_map weights = model_weights(make_weights(full_model), at::kHalf, std::nullopt).first;
    model_schedule schedule = make_schedule();
    schedule.draft_slots = slots;
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, rank, size, std::nullopt, false));
    }
    std::vector<communicator> communicators = make_communicators(size);
    std::vector<std::vector<step_drafts>> results(static_cast<std::size_t>(size));
    c10::cuda::device_synchronize();
    on_every_rank(static_cast<std::size_t>(size), [&](std::size_t rank, c10::cuda::CUDAStream stream) {
        communicator draft_comm = communicators[rank];
        communicator reference_comm = communicators[rank];
        model_modules modules = make_model(
            config,
            sliced[rank],
            std::move(communicators[rank]),
            page_size,
            slots,
            max_running_requests,
            max_context_window
        );
        std::vector<block_descriptor> descriptors(
            modules.model->block_descriptors().begin(),
            modules.model->block_descriptors().end()
        );
        const auto draft_descriptors = modules.draft_model->block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
        std::size_t hidden_state_layout = 0;
        while (!std::holds_alternative<hidden_state_block_descriptor>(descriptors[hidden_state_layout])) {
            hidden_state_layout++;
        }
        const std::int64_t bytes = largest_block_bytes(descriptors);
        const ops::testing::block_lists
            lists = place_blocks(descriptors, schedule, bytes, static_cast<std::uint32_t>(rank) + 1);
        const ops::testing::block_memory memory(total_blocks(lists) * bytes);
        draft_sampler
            drafts(*modules.draft_model, *modules.lm_head, std::move(draft_comm), page_size, hidden_state_layout);
        sampler greedy(std::move(reference_comm), modules.lm_head->vocab_rows(), noise_stream::draft);
        const sampling_inputs sampling = greedy_inputs();
        std::vector<at::Tensor> previous_hidden(requests);

        for (const draft_step& step : steps) {
            const std::vector<request_chunk> chunks(requests, step.chunk);
            model_batch batch = make_model_batch(descriptors, memory, lists, schedule, chunks);
            const model_output output = (*modules.model)(batch.b, stream);
            const auto [first, last] = step.chunk;
            std::vector<std::int64_t> next_tokens(max_running_requests, 0);
            std::vector<std::int64_t> accepted(max_running_requests, 0);
            std::vector<std::int64_t> reads(max_running_requests, 0);
            for (std::int64_t request = 0; request < requests; request++) {
                next_tokens[static_cast<std::size_t>(request)] = schedule.tokens[static_cast<std::size_t>(request)]
                                                                                [static_cast<std::size_t>(last)];
                accepted[static_cast<std::size_t>(request)] = last - first - 1;
                reads[static_cast<std::size_t>(request)] = step.reads_hidden_state_block ? 1 : 0;
            }
            const at::Tensor saved = memory.bytes().clone();
            const draft_output drafted = drafts(
                batch.b,
                draft_inputs{
                    .draft_hidden = output.draft_hidden,
                    .next_tokens = ops::testing::int64_device(next_tokens),
                    .accepted_count = ops::testing::int32_device(accepted),
                    .reads_hidden_state_block = ops::testing::int64_device(reads).to(at::kBool),
                },
                sampling,
                num_drafts,
                stream
            );
            step_drafts result{
                .draft_tokens = drafted.draft_tokens.narrow(0, 0, requests).cpu(),
                .draft_logits = drafted.draft_logits.narrow(0, 0, requests).cpu().to(at::kFloat),
                .expected_tokens = at::Tensor(),
                .expected_logits = at::Tensor(),
            };

            memory.bytes().copy_(saved);
            const std::int64_t pass_first = step.reads_hidden_state_block ? first : first + 1;
            model_batch pass = make_model_batch(
                descriptors,
                memory,
                lists,
                schedule,
                std::vector<request_chunk>(requests, request_chunk{pass_first, last + 1})
            );
            at::Tensor hidden = at::zeros(
                {pass.b.request_token_ids.size(0), hidden_dim},
                output.draft_hidden.options()
            );
            for (std::int64_t request = 0; request < requests; request++) {
                const std::int64_t row = pass.request_offsets[static_cast<std::size_t>(request)];
                const std::int64_t step_row = batch.request_offsets[static_cast<std::size_t>(request)];
                if (step.reads_hidden_state_block) {
                    if (first > 0) {
                        hidden[row].copy_(previous_hidden[static_cast<std::size_t>(request)]);
                    }
                    hidden.narrow(0, row + 1, last - first)
                        .copy_(output.draft_hidden.narrow(0, step_row, last - first));
                } else {
                    hidden.narrow(0, row, last - first).copy_(output.draft_hidden.narrow(0, step_row, last - first));
                }
                previous_hidden[static_cast<std::size_t>(request)] = output.draft_hidden[step_row + last - first - 1]
                                                                         .clone();
            }
            model_schedule drafted_schedule = schedule;
            std::vector<at::Tensor> expected_tokens;
            std::vector<at::Tensor> expected_logits;
            at::Tensor pass_hidden = hidden;
            for (std::int64_t draft = 0; draft < num_drafts; draft++) {
                const model_output passed = (*modules.draft_model)(pass.b, pass_hidden, stream);
                std::vector<std::int64_t> last_rows(max_running_requests, 0);
                for (std::int64_t request = 0; request < requests; request++) {
                    last_rows[static_cast<std::size_t>(
                        request
                    )] = pass.request_offsets[static_cast<std::size_t>(request) + 1] - 1;
                }
                const at::Tensor rows = ops::testing::int64_device(last_rows);
                const at::Tensor logits = (*modules.lm_head)(passed.hidden, rows, stream);
                sampling_inputs counted = sampling;
                counted.draws = sampling.draws.clone();
                counted.draws[1] += last - first + draft;
                const at::Tensor tokens = greedy(logits, counted, stream);
                expected_tokens.push_back(tokens.narrow(0, 0, requests).cpu());
                expected_logits.push_back(logits.narrow(0, 0, requests).cpu().to(at::kFloat));
                const at::Tensor host_tokens = tokens.cpu();
                for (std::int64_t request = 0; request < requests; request++) {
                    drafted_schedule
                        .tokens[static_cast<std::size_t>(request)]
                               [static_cast<std::size_t>(last + 1 + draft)] = host_tokens[request].item<std::int64_t>();
                }
                pass = make_model_batch(
                    descriptors,
                    memory,
                    lists,
                    drafted_schedule,
                    std::vector<request_chunk>(requests, request_chunk{last + 1 + draft, last + 2 + draft})
                );
                pass_hidden = passed.draft_hidden.index_select(0, rows.narrow(0, 0, requests));
                pass_hidden = at::cat(
                    {pass_hidden,
                     at::zeros({pass.b.request_token_ids.size(0) - requests, hidden_dim}, pass_hidden.options())}
                );
            }
            result.expected_tokens = at::stack(expected_tokens, 1);
            result.expected_logits = at::stack(expected_logits, 1);
            results[rank].push_back(result);
        }
    });
    return results;
}

void check(const std::vector<std::vector<step_drafts>>& results) {
    for (std::size_t rank = 0; rank < results.size(); rank++) {
        CAPTURE(rank);
        for (std::size_t step = 0; step < results[rank].size(); step++) {
            CAPTURE(step);
            const step_drafts& drafts = results[rank][step];
            CHECK(at::equal(drafts.draft_tokens, drafts.expected_tokens));
            const std::int64_t columns = drafts.expected_logits.size(2);
            CHECK(max_relative_error(drafts.draft_logits.narrow(2, 0, columns), drafts.expected_logits) < tolerance);
        }
    }
}

}  // namespace

TEST_CASE("draft_sampler drafts after a prefill chunk as draft passes built on the host", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check(run(size, {draft_step{.chunk = {0, 21}, .reads_hidden_state_block = true}}));
}

TEST_CASE("draft_sampler drafts after a resume from the hidden state block of the page before", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check(
        run(size,
            {draft_step{.chunk = {0, 16}, .reads_hidden_state_block = true},
             draft_step{.chunk = {16, 21}, .reads_hidden_state_block = true}})
    );
}

}  // namespace pulsarlm::core::testing
