#include "pulsarlm/core/shard.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/shard_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"
#include "pulsarlm/core/threaded_block_store.hpp"
#include "pulsarlm/host_block_store.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

using pulsarlm::testing::forwarding_block_store;
using pulsarlm::testing::memory_block_store;
using pulsarlm::testing::release_recording_block_store;
using pulsarlm::testing::rethrow;

using io_error_type = block_store::block_store_io_error;
using page_counts_type = std::vector<std::uint32_t>;
using add_result_type = std::expected<page_counts_type, std::variant<block_manager::allocation_error, io_error_type>>;
/*!
 * @brief The request slots that shard::prepare returned for a step, and the output of shard::step for the other
 * requests of the step.
 */
using step_result_type = std::pair<std::vector<std::uint32_t>, step_output>;
using stored_state_type = std::expected<std::optional<state_record>, io_error_type>;
using token_lists_type = std::vector<std::vector<std::int64_t>>;

constexpr std::uint32_t kv_layout = 0;
constexpr std::uint32_t recurrent_layout = 1;
constexpr std::uint32_t draft_kv_layout = 10;
constexpr digest root_digest{.hi = 3, .lo = 5};

step_params plan(std::vector<std::uint32_t> request_slots, std::vector<std::uint32_t> input_token_counts) {
    return step_params{.request_slots = std::move(request_slots), .input_token_counts = std::move(input_token_counts)};
}

/*!
 * @return params without the requests in the request slots request_slots.
 */
step_params without_request_slots(const step_params& params, std::span<const std::uint32_t> request_slots) {
    step_params kept{.request_slots = {}, .input_token_counts = {}};
    for (std::size_t i = 0; i < params.request_slots.size(); i++) {
        if (!std::ranges::contains(request_slots, params.request_slots[i])) {
            kept.request_slots.push_back(params.request_slots[i]);
            kept.input_token_counts.push_back(params.input_token_counts[i]);
        }
    }
    return kept;
}

/*!
 * @brief Prepares the step of params on target, and runs it for the requests that received their blocks.
 */
task<step_result_type> prepare_and_step(shard& target, step_params params) {
    std::vector<std::uint32_t> unprepared = co_await target.prepare(params);
    step_output output = co_await target.step(without_request_slots(params, unprepared));
    co_return step_result_type{std::move(unprepared), std::move(output)};
}

/*!
 * @brief Prepares the step of prepared on target, and runs the step of run, whose requests are some of the requests of
 * prepared.
 */
task<step_result_type> prepare_and_run(shard& target, step_params prepared, step_params run) {
    std::vector<std::uint32_t> unprepared = co_await target.prepare(std::move(prepared));
    step_output output = co_await target.step(std::move(run));
    co_return step_result_type{std::move(unprepared), std::move(output)};
}

/*!
 * @brief Prepares each step of steps on the loop of target and starts it for the requests that received their blocks,
 * before any step completes, in the order of steps.
 * @return The result of each step, in the order of steps.
 */
task<std::vector<step_result_type>> queue_steps(shard& target, std::vector<step_params> steps) {
    std::vector<std::vector<std::uint32_t>> unprepared_lists;
    std::vector<shared_task<step_output>> started;
    for (const step_params& params : steps) {
        const shared_task<std::vector<std::uint32_t>> prepared = event_loop::current()->spawn(target.prepare(params));
        const std::vector<std::uint32_t>& unprepared = co_await prepared;
        unprepared_lists.push_back(unprepared);
        started.push_back(event_loop::current()->spawn(target.step(without_request_slots(params, unprepared))));
    }
    std::vector<step_result_type> results;
    for (std::size_t i = 0; i < started.size(); i++) {
        const step_output& output = co_await started[i];
        results.emplace_back(unprepared_lists[i], output);
    }
    co_return results;
}

/*!
 * @brief Prepares the step of first_prepared on target and passes the step of first_run, whose requests are some of
 * the requests of first_prepared, to the loop. Before that step completes, prepares the step of second and passes it
 * to the loop for the requests that received their blocks.
 * @return The result of the first step and of the second step.
 */
task<std::vector<step_result_type>> queue_step_after_left_out_request(
    shard& target,
    step_params first_prepared,
    step_params first_run,
    step_params second
) {
    const shared_task<std::vector<std::uint32_t>> first_prepare = event_loop::current()->spawn(
        target.prepare(std::move(first_prepared))
    );
    const std::vector<std::uint32_t>& first_unprepared = co_await first_prepare;
    const shared_task<step_output> first_step = event_loop::current()->spawn(target.step(std::move(first_run)));
    const shared_task<std::vector<std::uint32_t>> second_prepare = event_loop::current()->spawn(target.prepare(second));
    const std::vector<std::uint32_t>& second_unprepared = co_await second_prepare;
    const shared_task<step_output> second_step = event_loop::current()->spawn(
        target.step(without_request_slots(second, second_unprepared))
    );
    const step_output& first_output = co_await first_step;
    const step_output& second_output = co_await second_step;
    co_return std::vector<step_result_type>{
        step_result_type{first_unprepared, first_output},
        step_result_type{second_unprepared, second_output},
    };
}

template <typename value_type>
task<void> keep_result(external_task<value_type> awaited, std::optional<value_type>& result) {
    result.emplace(co_await std::move(awaited));
    event_loop::current()->stop();
}

task<void> complete(external_task<void> awaited) {
    co_await std::move(awaited);
    event_loop::current()->stop();
}

/*!
 * @brief Runs an event loop on the calling thread until awaited completes.
 */
template <typename value_type> value_type wait_for(external_task<value_type> awaited) {
    event_loop loop;
    std::optional<value_type> result;
    loop.spawn(keep_result(std::move(awaited), result));
    rethrow(loop.run());
    return std::move(*result);
}

void wait_for(external_task<void> awaited) {
    event_loop loop;
    loop.spawn(complete(std::move(awaited)));
    rethrow(loop.run());
}

task<block_cache::statistics_type> read_statistics(const shard& target) {
    co_return target.statistics();
}

/*!
 * @brief The engine store of a test: a threaded store over a host store over a store that records the released keys
 * over memory_block_store.
 */
class test_store {
  public:
    std::vector<block_key> released_keys;
    memory_block_store back;
    threaded_block_store store;

    explicit test_store(std::span<const block_descriptor> layouts)
    : released_keys(),
      back(),
      store(
          std::make_unique<host_block_store>(
              layouts,
              4 * host_slab_bytes(),
              std::make_unique<release_recording_block_store>(this->back, this->released_keys)
          )
      ) {}

    /*!
     * @return The keys of every call of release_blocks so far. The call of statistics runs after the releases on the
     * thread of the threaded store.
     */
    std::vector<block_key> released() {
        this->store.statistics();
        return this->released_keys;
    }
};

/*!
 * @brief A store whose every read fails with the cause store_error.
 */
class refusing_read_block_store final : public forwarding_block_store {
  public:
    using forwarding_block_store::forwarding_block_store;

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease&,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t>,
        std::optional<c10::cuda::CUDAStream>,
        std::stop_token
    ) override {
        co_return std::unexpected(
            block_store_io_error{
                .cause = block_store_io_error::cause_type::store_error,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
};

/*!
 * @brief A shard with the successor fixture modules, and the calls of the shard as blocking functions. Each function
 * runs an event loop on the calling thread until the task of the shard completes.
 */
class shard_setup {
  public:
    shard tested_shard;

    shard_setup(
        block_store& store,
        model_module_set&& modules,
        std::size_t capacity_bytes,
        std::span<const std::int64_t> stop_tokens
    )
    : tested_shard(
          device,
          std::move(modules),
          communicator(),
          shard_shape(),
          stop_tokens,
          capacity_bytes,
          store,
          single_attempt()
      ) {}

    shard_setup(block_store& store, model_module_set&& modules, std::size_t capacity_bytes)
    : shard_setup(store, std::move(modules), capacity_bytes, std::span<const std::int64_t>()) {}

    shard_setup(
        block_store& store,
        model_layouts layouts,
        std::optional<std::int64_t> draft_step,
        std::size_t block_bytes,
        std::size_t capacity_bytes
    )
    : shard_setup(store, successor_modules(layouts, draft_step, block_bytes), capacity_bytes) {}

    shard_setup(block_store& store, model_layouts layouts, std::optional<std::int64_t> draft_step)
    : shard_setup(store, layouts, draft_step, successor_block_bytes, slab_bytes()) {}

    shard_setup(
        block_store& store,
        model_layouts layouts,
        std::optional<std::int64_t> draft_step,
        std::span<const std::int64_t> stop_tokens
    )
    : shard_setup(store, successor_modules(layouts, draft_step, successor_block_bytes), slab_bytes(), stop_tokens) {}

    std::span<const block_descriptor> descriptors() const {
        return this->tested_shard.block_descriptors();
    }

    add_result_type add(std::uint32_t request_slot, add_request_params params, const block_store::lease& lease) {
        return wait_for(run_on(
            this->tested_shard.loop(),
            this->tested_shard.add_request(request_slot, std::move(params), lease, std::stop_token{})
        ));
    }

    void start(std::uint32_t request_slot, std::uint32_t hot_page_count) {
        wait_for(run_on(this->tested_shard.loop(), this->tested_shard.start_request(request_slot, hot_page_count)));
    }

    /*!
     * @brief Adds a request whose add_request succeeds and starts it at 0 pages after its stored state, on the main
     * thread only.
     */
    void add_and_start(std::uint32_t request_slot, add_request_params params, const block_store::lease& lease) {
        const add_result_type added = this->add(request_slot, std::move(params), lease);
        REQUIRE(added.has_value());
        REQUIRE(added->front() == 0);
        this->start(request_slot, 0);
    }

    step_result_type step(step_params params) {
        return wait_for(run_on(this->tested_shard.loop(), prepare_and_step(this->tested_shard, std::move(params))));
    }

    /*!
     * @brief Prepares the step of prepared and runs the step of run, whose requests are some of the requests of
     * prepared.
     */
    step_result_type prepare_and_run(step_params prepared, step_params run) {
        return wait_for(run_on(
            this->tested_shard.loop(),
            core::testing::prepare_and_run(this->tested_shard, std::move(prepared), std::move(run))
        ));
    }

    /*!
     * @brief Runs a step whose every request receives its blocks, on the main thread only.
     */
    token_lists_type generate(step_params params) {
        const step_result_type result = this->step(std::move(params));
        REQUIRE(result.first.empty());
        return result.second.generated_tokens;
    }

    /*!
     * @brief Starts the steps of steps, whose every request receives its blocks, before any of them completes, on the
     * main thread only.
     * @return The generated tokens of each step, in the order of steps.
     */
    std::vector<token_lists_type> generate_together(std::vector<step_params> steps) {
        const std::vector<step_result_type> results = wait_for(
            run_on(this->tested_shard.loop(), queue_steps(this->tested_shard, std::move(steps)))
        );
        std::vector<token_lists_type> generated;
        for (const step_result_type& result : results) {
            REQUIRE(result.first.empty());
            generated.push_back(result.second.generated_tokens);
        }
        return generated;
    }

    stored_state_type store_blocks(std::uint32_t request_slot) {
        return wait_for(run_on(this->tested_shard.loop(), this->tested_shard.store_blocks(request_slot)));
    }

    /*!
     * @return The state or nothing that store_blocks returns for the request without an error of the store.
     */
    std::optional<state_record> optional_state(std::uint32_t request_slot) {
        const stored_state_type stored = this->store_blocks(request_slot);
        REQUIRE(stored.has_value());
        return *stored;
    }

    /*!
     * @return The state that store_blocks returns for the request, which has one.
     */
    state_record stored_state(std::uint32_t request_slot) {
        const std::optional<state_record> stored = this->optional_state(request_slot);
        REQUIRE(stored.has_value());
        return *stored;
    }

    /*!
     * @return The tokens that a step of one decoding request with one input token generates.
     */
    std::vector<std::int64_t> decode(std::uint32_t request_slot) {
        return this->generate(plan({request_slot}, {1}))[0];
    }

    void remove(std::uint32_t request_slot) {
        wait_for(run_on(this->tested_shard.loop(), this->tested_shard.remove_request(request_slot)));
    }

    block_cache::statistics_type statistics() {
        return wait_for(run_on(this->tested_shard.loop(), read_statistics(this->tested_shard)));
    }
};

state_record empty_state(std::span<const block_descriptor> descriptors) {
    state_record state{.token_count = 0, .rope_position = 0, .tail_tokens = {}, .layout_states = {}};
    for (const block_descriptor& descriptor : descriptors) {
        state.layout_states.push_back(
            layout_state{
                .layout_id = std::visit([](const auto& kind) { return kind.layout_id; }, descriptor),
                .page_digests = {},
                .rope_positions = {},
                .eviction = std::nullopt,
            }
        );
    }
    return state;
}

add_request_params new_request(
    std::vector<std::int64_t> tokens,
    std::span<const block_descriptor> descriptors,
    eviction_policy eviction = policy_without_eviction()
) {
    return add_request_params{
        .tokens = std::move(tokens),
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = eviction,
        .last_page_digest = root_digest,
        .state = empty_state(descriptors),
    };
}

std::vector<std::int32_t> consecutive_rope_positions(std::size_t pages) {
    std::vector<std::int32_t> positions;
    for (std::size_t page = 0; page < pages; page++) {
        positions.push_back(static_cast<std::int32_t>(page * page_size));
    }
    return positions;
}

layout_state page_layout_state(std::uint32_t layout_id, std::span<const digest> page_digests) {
    return layout_state{
        .layout_id = layout_id,
        .page_digests = std::vector<digest>(page_digests.begin(), page_digests.end()),
        .rope_positions = consecutive_rope_positions(page_digests.size()),
        .eviction = std::nullopt,
    };
}

eviction_policy score_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 4,
        .cycle_tokens = 4,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 1e-12,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief A policy of cycles of 2 pages that evicts by score and by a capacity of 5 pages.
 */
eviction_policy score_and_capacity_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 8,
        .cycle_tokens = 8,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 20,
        .eviction_threshold = 0.25,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @return The page digests that a request with capacity_policy() has at a cycle end with the complete pages of
 * page_digests: the sink page and the 2 newest pages.
 */
std::vector<digest> capacity_kept_digests(std::span<const digest> page_digests) {
    if (page_digests.size() <= 3) {
        return std::vector<digest>(page_digests.begin(), page_digests.end());
    }
    return {page_digests[0], page_digests[page_digests.size() - 2], page_digests[page_digests.size() - 1]};
}

/*!
 * @brief Requires that state is the state of a request with capacity_policy() at a cycle end after the kept tokens
 * history.
 */
void require_capacity_state(const state_record& state, std::span<const std::int64_t> history) {
    const std::vector<digest> kept = capacity_kept_digests(make_page_digests(root_digest, history, page_size));
    REQUIRE(state.token_count == history.size());
    REQUIRE(state.rope_position == static_cast<std::int64_t>(kept.size() * page_size));
    REQUIRE(state.layout_states.size() == 1);
    REQUIRE((state.layout_states[0] == page_layout_state(kv_layout, kept)));
}

/*!
 * @return The history pages that the request of the score test keeps at the cycle end after cycle_end pages. The
 * request evicts by score from its cycle end 6 on. Cycle end 6 evicts the cold page 2. Cycle end 7 evicts the cold
 * page 5, which is the working page at cycle end 6.
 */
std::vector<std::size_t> score_kept_pages(std::size_t cycle_end) {
    std::vector<std::size_t> pages;
    for (std::size_t page = 0; page < cycle_end; page++) {
        if ((page == 2 && cycle_end >= 6) || (page == 5 && cycle_end >= 7)) {
            continue;
        }
        pages.push_back(page);
    }
    return pages;
}

std::uint64_t store_reads(const block_store& store) {
    const block_store::statistics_type statistics = store.statistics();
    return statistics.block_hits + statistics.block_misses;
}

/*!
 * @brief Runs the request that has the tokens 1 to 6 and the request slot 0 in source for one prefill step and three
 * decoding steps, stores its blocks, removes it, adds it again in request slot 0 to resumed from the returned keys,
 * and runs one prefill step and two decoding steps in resumed.
 * @return The tokens that the request generated in resumed.
 */
std::vector<std::int64_t>
generate_after_resume(shard_setup& source, shard_setup& resumed, const block_store::lease& lease, bool recurrent) {
    source.add_and_start(0, new_request(successors(1, 6), source.descriptors()), lease);
    REQUIRE((source.generate(plan({0}, {6})) == token_lists_type{{7}}));
    for (const std::int64_t token : successors(8, 3)) {
        REQUIRE((source.generate(plan({0}, {1})) == token_lists_type{{token}}));
    }

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 8), page_size);
    const state_record state = source.stored_state(0);
    state_record expected{
        .token_count = 8,
        .rope_position = 8,
        .tail_tokens = {},
        .layout_states = {page_layout_state(kv_layout, page_digests)},
    };
    if (recurrent) {
        expected.layout_states.push_back(
            layout_state{
                .layout_id = recurrent_layout,
                .page_digests = {page_digests.back()},
                .rope_positions = {},
                .eviction = std::nullopt,
            }
        );
    }
    REQUIRE((state == expected));
    source.remove(0);

    const add_request_params params{
        .tokens = {9, 10},
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = policy_without_eviction(),
        .last_page_digest = page_digests.back(),
        .state = state,
    };
    resumed.add_and_start(0, params, lease);
    std::vector<std::int64_t> generated = resumed.generate(plan({0}, {2}))[0];
    for (std::size_t step = 0; step < 2; step++) {
        const token_lists_type decoded = resumed.generate(plan({0}, {1}));
        generated.insert(generated.end(), decoded[0].begin(), decoded[0].end());
    }
    return generated;
}

/*!
 * @brief The tokens that the request of generate_after_resume generates in its last three steps when it runs in
 * request slot 1 in target without an interruption.
 */
std::vector<std::int64_t> generate_without_interruption(shard_setup& target, const block_store::lease& lease) {
    target.add_and_start(1, new_request(successors(1, 6), target.descriptors()), lease);
    REQUIRE((target.generate(plan({1}, {6})) == token_lists_type{{7}}));
    std::vector<std::int64_t> generated;
    for (std::size_t step = 0; step < 6; step++) {
        const token_lists_type decoded = target.generate(plan({1}, {1}));
        generated.insert(generated.end(), decoded[0].begin(), decoded[0].end());
    }
    target.remove(1);
    return std::vector<std::int64_t>(generated.end() - 3, generated.end());
}

void require_resume_from_hot_and_stored_blocks(model_layouts layouts) {
    const bool recurrent = layouts == model_layouts::kv_and_recurrent_state;
    const std::vector<block_descriptor> descriptors = successor_descriptors(layouts, false, successor_block_bytes);
    test_store store(descriptors);
    shard_setup first(store.store, layouts, std::nullopt);
    shard_setup second(store.store, layouts, std::nullopt);
    const block_store::lease hot_lease = store.store.open_lease();
    const block_store::lease stored_lease = store.store.open_lease();

    const std::vector<std::int64_t> uninterrupted = generate_without_interruption(first, hot_lease);
    REQUIRE((uninterrupted == successors(11, 3)));

    const std::uint64_t reads_before_hot = store_reads(store.store);
    const std::vector<std::int64_t> after_hot_resume = generate_after_resume(first, first, hot_lease, recurrent);
    REQUIRE(store_reads(store.store) == reads_before_hot);
    REQUIRE((after_hot_resume == uninterrupted));
    first.remove(0);

    const std::uint64_t hits_before_stored = store.store.statistics().block_hits;
    const std::vector<std::int64_t> after_stored_resume = generate_after_resume(first, second, stored_lease, recurrent);
    REQUIRE(store.store.statistics().block_hits == hits_before_stored + (recurrent ? 3 : 2));
    REQUIRE((after_stored_resume == uninterrupted));
    second.remove(0);
}

/*!
 * @brief The block lists of request 0 of the last step of a shard whose model is a list_recording_model of
 * model_layouts::kv_and_sliding_window, read through the tensors that the model writes.
 */
class window_recording {
  public:
    at::Tensor sequence_offsets;  // int32 [2, max_running_requests + 1]
    at::Tensor sequence_rope_positions;  // int32 [max_running_requests x request blocks]

    window_recording()
    : sequence_offsets(at::zeros({2, 4}, at::device(device).dtype(at::kInt))),
      sequence_rope_positions(at::zeros({3 * (8 + 5)}, at::device(device).dtype(at::kInt))) {}

    model_module_set modules() const {
        return model_module_set{
            .model = std::make_unique<list_recording_model>(
                model_layouts::kv_and_sliding_window,
                this->sequence_offsets,
                this->sequence_rope_positions
            ),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = nullptr,
        };
    }

    /*!
     * @return The RoPE positions of the blocks of request request of the last step in the layout at position layout.
     */
    std::vector<std::int32_t> rope_positions(std::int64_t layout, std::int64_t request = 0) const {
        const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(this->sequence_offsets);
        const std::vector<std::int32_t> positions = host_copy<std::int32_t>(this->sequence_rope_positions);
        return std::vector<std::int32_t>(
            positions.begin() + offsets[layout * 4 + request],
            positions.begin() + offsets[layout * 4 + request + 1]
        );
    }
};

/*!
 * @return The first page of the history whose end is after history_position minus successor_window, which is the
 * first page of the sliding window list of a step at history_position.
 */
std::uint64_t first_window_page(std::uint64_t history_position) {
    std::uint64_t page = 0;
    while ((page + 1) * page_size + successor_window <= history_position) {
        page++;
    }
    return page;
}

/*!
 * @brief Requires that the sliding window list of request 0 of the last step, which started at history_position with
 * input_token_count input tokens, contains the last kv blocks of the pages from first_window_page(history_position) to
 * the page of its last input token, and fits the capacity of the layout.
 */
void require_window_list(
    const window_recording& recording,
    std::uint64_t history_position,
    std::uint64_t input_token_count
) {
    const std::vector<std::int32_t> kv_positions = recording.rope_positions(0);
    const std::vector<std::int32_t> window_positions = recording.rope_positions(1);
    const std::uint64_t window_pages = (history_position + input_token_count - 1) / page_size -
        first_window_page(history_position) + 1;
    REQUIRE(window_positions.size() == window_pages);
    REQUIRE(
        window_positions.size() <=
        layout_block_capacity(
            successor_descriptors(model_layouts::kv_and_sliding_window, false, successor_block_bytes)[1],
            shard_shape()
        )
    );
    REQUIRE(kv_positions.size() >= window_positions.size());
    REQUIRE((
        std::vector<std::int32_t>(kv_positions.end() - static_cast<std::ptrdiff_t>(window_pages), kv_positions.end()) ==
        window_positions
    ));
}

/*!
 * @brief A policy of cycles of 2 pages with one sink page and a capacity of 5 pages, whose working window of 2 pages
 * covers successor_window. At the cycle end after 16 tokens, the age rule removes page 1 and keeps the sink page 0,
 * which the sliding window list of a request that reached 16 tokens with a prefill chunk from 8 still contains.
 */
eviction_policy sink_gap_policy() {
    return eviction_policy{
        .n_sink = 1,
        .n_working = 8,
        .cycle_tokens = 8,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 20,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief Adds a request in request slot 1 that starts from state with the input token next_token, runs it in the
 * same steps as the request in request slot 0, which has the same history and the same next token, and requires
 * that both generate the same tokens with equal block lists for decode_steps steps.
 */
void require_resumed_request_follows(
    shard_setup& setup,
    const window_recording& recording,
    const block_store::lease& lease,
    const state_record& state,
    const eviction_policy& policy,
    std::int64_t next_token,
    std::size_t decode_steps
) {
    const std::vector<digest> page_digests = make_page_digests(
        root_digest,
        successors(1, state.token_count),
        page_size
    );
    const add_request_params params{
        .tokens = {next_token},
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = policy,
        .last_page_digest = page_digests.back(),
        .state = state,
    };
    setup.add_and_start(1, params, lease);
    for (std::size_t step = 0; step < decode_steps; step++) {
        const token_lists_type generated = setup.generate(plan({0, 1}, {1, 1}));
        REQUIRE((generated == token_lists_type{{next_token + 1}, {next_token + 1}}));
        next_token++;
        for (const std::int64_t layout : {0, 1}) {
            REQUIRE((recording.rope_positions(layout, 0) == recording.rope_positions(layout, 1)));
        }
        require_window_list(recording, state.token_count + step, 1);
    }
}

/*!
 * @brief A capacity policy of 4 pages whose working window of 2 pages covers successor_window.
 */
eviction_policy window_capacity_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 8,
        .cycle_tokens = 4,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 16,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief Runs the request with the tokens 1 to 8 in one shard in pairs of steps that start before the first of the pair
 * completes, and in another shard one step at a time, and requires that both generate the same tokens and store the
 * same state. Each decoding step has 2 input tokens when the shards have a draft model, and 1 otherwise.
 */
void require_overlapping_steps_follow_single_steps(
    model_layouts layouts,
    std::optional<std::int64_t> draft_step,
    const eviction_policy& policy
) {
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        layouts,
        draft_step.has_value(),
        successor_block_bytes
    );
    test_store store(descriptors);
    shard_setup overlapped(store.store, layouts, draft_step);
    shard_setup stepped(store.store, layouts, draft_step);
    const block_store::lease lease = store.store.open_lease();
    const std::uint32_t input_token_count = draft_step.has_value() ? 2 : 1;
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->add_and_start(0, new_request(successors(1, 8), setup->descriptors(), policy), lease);
        REQUIRE((setup->generate(plan({0}, {8})) == token_lists_type{{9}}));
    }

    std::vector<token_lists_type> overlapped_tokens;
    std::vector<token_lists_type> stepped_tokens;
    for (std::size_t pair = 0; pair < 4; pair++) {
        const std::vector<token_lists_type> pair_tokens = overlapped.generate_together(
            {plan({0}, {input_token_count}), plan({0}, {input_token_count})}
        );
        overlapped_tokens.insert(overlapped_tokens.end(), pair_tokens.begin(), pair_tokens.end());
        for (std::size_t step = 0; step < 2; step++) {
            stepped_tokens.push_back(stepped.generate(plan({0}, {input_token_count})));
        }
    }

    REQUIRE((overlapped_tokens == stepped_tokens));
    REQUIRE(
        (overlapped_tokens.front() ==
         token_lists_type{draft_step == agreeing_draft_step ? successors(10, 2) : successors(10, 1)})
    );
    REQUIRE((overlapped.stored_state(0) == stepped.stored_state(0)));
    REQUIRE((overlapped.decode(0) == stepped.decode(0)));
    REQUIRE((overlapped.optional_state(0) == stepped.optional_state(0)));
    overlapped.remove(0);
    stepped.remove(0);
    REQUIRE(overlapped.statistics().referenced_blocks == 0);
}

/*!
 * @brief A policy that evicts no page, with cycles of 4 pages.
 */
eviction_policy long_cycle_policy_without_eviction() {
    eviction_policy policy = cycle_policy_without_eviction();
    policy.n_working = 16;
    policy.cycle_tokens = 16;
    return policy;
}

/*!
 * @brief A policy that evicts by score, with cycles of 4 pages whose mass window starts after 2 pages.
 */
eviction_policy mass_window_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 16,
        .cycle_tokens = 16,
        .mass_tokens = 8,
        .max_context_capacity = 0,
        .eviction_threshold = 0.25,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief A policy that evicts by a capacity of 8 pages, with cycles of 4 pages.
 */
eviction_policy long_cycle_capacity_policy() {
    return eviction_policy{
        .n_sink = 0,
        .n_working = 16,
        .cycle_tokens = 16,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 32,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

/*!
 * @brief Runs the request in the request slot request_slot, which has computed computed_tokens of its token_count
 * tokens, in prefill chunks of at most chunk_tokens tokens up to its last token, and then in decoding steps of 1 input
 * token until it has computed history_end tokens.
 * @return The tokens that the request generated.
 */
std::vector<std::int64_t> run_until(
    shard_setup& setup,
    std::uint32_t request_slot,
    std::size_t computed_tokens,
    std::size_t token_count,
    std::size_t history_end,
    std::size_t chunk_tokens = shard_shape().max_prefill_tokens
) {
    std::vector<std::int64_t> generated;
    while (computed_tokens < token_count) {
        const std::size_t chunk = std::min(chunk_tokens, token_count - computed_tokens);
        const token_lists_type chunk_tokens = setup.generate(plan({request_slot}, {static_cast<std::uint32_t>(chunk)}));
        generated.insert(generated.end(), chunk_tokens[0].begin(), chunk_tokens[0].end());
        computed_tokens += chunk;
    }
    while (computed_tokens < history_end) {
        const std::vector<std::int64_t> decoded = setup.decode(request_slot);
        generated.insert(generated.end(), decoded.begin(), decoded.end());
        computed_tokens++;
    }
    return generated;
}

/*!
 * @brief Computes the tokens 1 to 14 with a request of policy in request slot 0 of setup. Then adds a second request
 * of policy with the same tokens in request slot 1 once for each page count that add_request returns, starts the second
 * request at that page count, and runs it until it has computed 16 tokens. Requires that every start generates the
 * tokens and stores the state of the start at 0 pages.
 * @return The page counts that add_request returned.
 */
page_counts_type require_hot_starts_follow_start_at_zero(
    shard_setup& setup,
    const block_store::lease& lease,
    const eviction_policy& policy
) {
    const std::vector<std::int64_t> tokens = successors(1, 14);
    setup.add_and_start(0, new_request(tokens, setup.descriptors(), policy), lease);
    REQUIRE((run_until(setup, 0, 0, tokens.size(), tokens.size(), page_size) == successors(15, 1)));

    const add_result_type first_added = setup.add(1, new_request(tokens, setup.descriptors(), policy), lease);
    REQUIRE(first_added.has_value());
    const page_counts_type counts = *first_added;
    setup.remove(1);
    REQUIRE(counts.front() == 0);
    REQUIRE(std::ranges::is_sorted(counts));

    std::optional<state_record> state_at_zero;
    for (const std::uint32_t hot_page_count : counts) {
        INFO("hot_page_count " << hot_page_count);
        const add_result_type added = setup.add(1, new_request(tokens, setup.descriptors(), policy), lease);
        REQUIRE(added.has_value());
        REQUIRE((*added == counts));
        setup.start(1, hot_page_count);
        // page_mass_model gives a block the mass of every input token of a step that reaches the page of the block, so
        // every start computes the pages after its hot pages in the same chunks of one page.
        const std::vector<std::int64_t>
            generated = run_until(setup, 1, hot_page_count * page_size, tokens.size(), 16, page_size);
        REQUIRE((generated == successors(15, 3)));
        const state_record state = setup.stored_state(1);
        setup.remove(1);
        REQUIRE(state.token_count == 16);
        if (!state_at_zero.has_value()) {
            state_at_zero = state;
        }
        REQUIRE((state == *state_at_zero));
    }
    setup.remove(0);
    return counts;
}

/*!
 * @brief Runs a request of policy with the tokens 1 to interrupted_tokens in request slot 0 of setup until it has
 * computed 16 tokens. Runs the same request in request slot 1 until it has computed interrupted_tokens tokens, stores
 * its state and removes it. Then adds it again in request slot 1 from that state with the tokens after the state, and
 * runs it until it has computed 16 tokens. Requires that both requests generate the same tokens and store the same
 * state after 16 tokens.
 * @return The state that the request in request slot 1 stored after interrupted_tokens tokens.
 */
state_record require_resume_equals_continue(
    shard_setup& setup,
    const block_store::lease& lease,
    const eviction_policy& policy,
    std::size_t interrupted_tokens
) {
    const std::vector<std::int64_t> tokens = successors(1, interrupted_tokens);
    setup.add_and_start(0, new_request(tokens, setup.descriptors(), policy), lease);
    const std::vector<std::int64_t> continued = run_until(setup, 0, 0, tokens.size(), 16);
    const state_record continued_state = setup.stored_state(0);

    setup.add_and_start(1, new_request(tokens, setup.descriptors(), policy), lease);
    std::vector<std::int64_t> resumed = run_until(setup, 1, 0, tokens.size(), tokens.size());
    const state_record interrupted_state = setup.stored_state(1);
    setup.remove(1);
    const std::size_t state_tokens = interrupted_state.token_count;
    REQUIRE(state_tokens == interrupted_tokens / page_size * page_size);

    const add_request_params params{
        .tokens = successors(static_cast<std::int64_t>(state_tokens) + 1, interrupted_tokens - state_tokens + 1),
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = policy,
        .last_page_digest = make_page_digests(root_digest, successors(1, state_tokens), page_size).back(),
        .state = interrupted_state,
    };
    setup.add_and_start(1, params, lease);
    const std::vector<std::int64_t> after_resume = run_until(setup, 1, state_tokens, interrupted_tokens + 1, 16);
    resumed.insert(resumed.end(), after_resume.begin(), after_resume.end());

    REQUIRE((resumed == continued));
    REQUIRE((setup.stored_state(1) == continued_state));
    setup.remove(0);
    setup.remove(1);
    return interrupted_state;
}

/*!
 * @brief Runs the request in request slot 0 with the tokens 1 to 4 and the request in request slot 1 with the token 20
 * in two shards. In one shard, prepares a step with both requests, runs it with request 1 only, and prepares and passes
 * the step of second before that step completes. In the other shard, runs the step of request 1 and then the step of
 * second. Requires that both shards generate the same tokens in those steps and in 4 later steps of both requests, and
 * store the same states.
 */
void require_left_out_request_before_overlapping_step_follows_reference(const step_params& second) {
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup left_out(store.store, model_layouts::kv, std::nullopt);
    shard_setup reference(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&left_out, &reference}) {
        setup->add_and_start(0, new_request(successors(1, 4), setup->descriptors()), lease);
        setup->add_and_start(1, new_request({20}, setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({0, 1}, {4, 1})) == token_lists_type{{5}, {21}}));
    }

    const std::vector<step_result_type> results = wait_for(run_on(
        left_out.tested_shard.loop(),
        queue_step_after_left_out_request(left_out.tested_shard, plan({0, 1}, {1, 1}), plan({1}, {1}), second)
    ));
    const token_lists_type first_reference_tokens = reference.generate(plan({1}, {1}));
    const token_lists_type second_reference_tokens = reference.generate(second);

    REQUIRE(results.size() == 2);
    REQUIRE(results[0].first.empty());
    REQUIRE(results[1].first.empty());
    REQUIRE((results[0].second.generated_tokens == first_reference_tokens));
    REQUIRE((results[1].second.generated_tokens == second_reference_tokens));
    for (std::size_t step = 0; step < 4; step++) {
        REQUIRE((left_out.generate(plan({0, 1}, {1, 1})) == reference.generate(plan({0, 1}, {1, 1}))));
    }
    for (const std::uint32_t request_slot : {0U, 1U}) {
        REQUIRE((left_out.stored_state(request_slot) == reference.stored_state(request_slot)));
        left_out.remove(request_slot);
        reference.remove(request_slot);
    }
    REQUIRE(left_out.statistics().referenced_blocks == 0);
}

/*!
 * @brief Runs the request in request slot 0 with the tokens 1 to prefill_tokens and the request in request slot 1 with
 * the token 20 in two shards with the stop token stop_token, in steps in which each request has 2 input tokens when the
 * shards have a draft model and 1 otherwise. In one shard, queues two steps of both requests before either step
 * completes. In the other shard, runs the first of those steps and then a step of request 1 alone. Requires that the
 * first step generates first_tokens for request 0 in both shards, that the second step generates no token for request
 * 0, that request 1 generates the same tokens in both shards in those steps and in 2 later steps, and that both shards
 * store the same states for both requests.
 */
void require_stop_token_ends_request_before_queued_step(
    model_layouts layouts,
    std::optional<std::int64_t> draft_step,
    std::uint32_t prefill_tokens,
    std::int64_t stop_token,
    const std::vector<std::int64_t>& first_tokens
) {
    const std::vector<std::int64_t> stop_tokens{stop_token};
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        layouts,
        draft_step.has_value(),
        successor_block_bytes
    );
    test_store store(descriptors);
    shard_setup overlapped(store.store, layouts, draft_step, stop_tokens);
    shard_setup stepped(store.store, layouts, draft_step, stop_tokens);
    const block_store::lease lease = store.store.open_lease();
    const std::uint32_t input_token_count = draft_step.has_value() ? 2 : 1;
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->add_and_start(0, new_request(successors(1, prefill_tokens), setup->descriptors()), lease);
        setup->add_and_start(1, new_request({20}, setup->descriptors()), lease);
        REQUIRE(
            (setup->generate(plan({0, 1}, {prefill_tokens, 1})) ==
             token_lists_type{{static_cast<std::int64_t>(prefill_tokens) + 1}, {21}})
        );
    }

    const std::vector<token_lists_type> overlapped_tokens = overlapped.generate_together(
        {plan({0, 1}, {input_token_count, input_token_count}), plan({0, 1}, {input_token_count, input_token_count})}
    );
    const token_lists_type first_stepped_tokens = stepped.generate(
        plan({0, 1}, {input_token_count, input_token_count})
    );
    const token_lists_type second_stepped_tokens = stepped.generate(plan({1}, {input_token_count}));

    REQUIRE(overlapped_tokens.size() == 2);
    REQUIRE((overlapped_tokens[0] == first_stepped_tokens));
    REQUIRE((first_stepped_tokens[0] == first_tokens));
    REQUIRE((overlapped_tokens[1] == token_lists_type{std::vector<std::int64_t>{}, second_stepped_tokens[0]}));
    for (std::size_t step = 0; step < 2; step++) {
        REQUIRE(
            (overlapped.generate(plan({1}, {input_token_count})) == stepped.generate(plan({1}, {input_token_count})))
        );
    }
    const std::optional<state_record> overlapped_state = overlapped.optional_state(0);
    REQUIRE(overlapped_state.has_value());
    REQUIRE((overlapped_state == stepped.optional_state(0)));
    REQUIRE((overlapped.stored_state(1) == stepped.stored_state(1)));
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->remove(0);
        setup->remove(1);
        REQUIRE(setup->statistics().referenced_blocks == 0);
    }
}

}  // namespace

TEST_CASE(
    "a request added without a stored state prefills its tokens in one chunk and generates the successor of its "
    "last token"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();

    setup.add_and_start(0, new_request({3, 4, 5}, setup.descriptors()), lease);

    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{6}}));
    setup.remove(0);
}

TEST_CASE("a request that prefills in two chunks generates only in the step that completes its tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 6), setup.descriptors()), lease);

    REQUIRE((setup.generate(plan({0}, {4})) == token_lists_type{std::vector<std::int64_t>{}}));
    REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{{7}}));
    setup.remove(0);
}

TEST_CASE("a decoding request without drafts generates the successor of its previous token in every step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request({3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {1})) == token_lists_type{{4}}));

    for (const std::int64_t token : successors(5, 4)) {
        REQUIRE((setup.generate(plan({0}, {1})) == token_lists_type{{token}}));
    }
    setup.remove(0);
}

TEST_CASE(
    "a decoding request generates max_decode_tokens tokens per step with a correct draft model and one with a wrong "
    "one"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, true, successor_block_bytes));
    shard_setup agreeing(store.store, model_layouts::kv, agreeing_draft_step);
    shard_setup disagreeing(store.store, model_layouts::kv, disagreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&agreeing, &disagreeing}) {
        setup->add_and_start(0, new_request({3}, setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({0}, {1})) == token_lists_type{{4}}));
    }

    REQUIRE((agreeing.generate(plan({0}, {2})) == token_lists_type{{5, 6}}));
    REQUIRE((agreeing.generate(plan({0}, {2})) == token_lists_type{{7, 8}}));
    REQUIRE((disagreeing.generate(plan({0}, {2})) == token_lists_type{{5}}));
    REQUIRE((disagreeing.generate(plan({0}, {2})) == token_lists_type{{6}}));
    agreeing.remove(0);
    disagreeing.remove(0);
}

TEST_CASE("a prefill chunk and a decoding request that share a step generate the tokens of separate steps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup shared(store.store, model_layouts::kv, std::nullopt);
    shard_setup separate(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&shared, &separate}) {
        setup->add_and_start(0, new_request({10, 11, 12}, setup->descriptors()), lease);
        setup->add_and_start(1, new_request({3}, setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({1}, {1})) == token_lists_type{{4}}));
    }

    const token_lists_type shared_tokens = shared.generate(plan({0, 1}, {3, 1}));
    const token_lists_type prefill_tokens = separate.generate(plan({0}, {3}));
    const token_lists_type decoded_tokens = separate.generate(plan({1}, {1}));

    REQUIRE((shared_tokens == token_lists_type{prefill_tokens[0], decoded_tokens[0]}));
    REQUIRE((shared_tokens == token_lists_type{{13}, {5}}));
    for (shard_setup* setup : {&shared, &separate}) {
        setup->remove(0);
        setup->remove(1);
    }
}

TEST_CASE(
    "a request with the largest max_generated_tokens accepts its drafts like a request with a limit that it does not "
    "reach"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, true, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, agreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    add_request_params unlimited = new_request({3}, setup.descriptors());
    unlimited.max_generated_tokens = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    setup.add_and_start(0, unlimited, lease);
    setup.add_and_start(1, new_request({3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0, 1}, {1, 1})) == token_lists_type{{4}, {4}}));

    for (std::int64_t step = 0; step < 3; step++) {
        const std::vector<std::int64_t> expected = successors(5 + 2 * step, 2);
        REQUIRE((setup.generate(plan({0, 1}, {2, 2})) == token_lists_type{expected, expected}));
    }
    setup.remove(0);
    setup.remove(1);
}

TEST_CASE("two requests that decode in the same steps each generate their own sequence") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request({3}, setup.descriptors()), lease);
    setup.add_and_start(2, new_request({20}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0, 2}, {1, 1})) == token_lists_type{{4}, {21}}));

    for (std::int64_t step = 0; step < 3; step++) {
        REQUIRE((setup.generate(plan({0, 2}, {1, 1})) == token_lists_type{{5 + step}, {22 + step}}));
    }
    setup.remove(0);
    setup.remove(2);
}

TEST_CASE(
    "a request that runs past page ends keeps generating, and its stored keys follow the digest chain of its "
    "kept tokens"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, true, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, agreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request({1, 2, 3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));

    for (std::int64_t step = 0; step < 4; step++) {
        REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{successors(5 + 2 * step, 2)}));
    }
    const state_record state = setup.stored_state(0);

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 11), page_size);
    REQUIRE(page_digests.size() == 2);
    const state_record expected{
        .token_count = 8,
        .rope_position = 8,
        .tail_tokens = {},
        .layout_states = {page_layout_state(kv_layout, page_digests), page_layout_state(draft_kv_layout, page_digests)},
    };
    REQUIRE((state == expected));
    setup.remove(0);
}

TEST_CASE(
    "a request added again from its stored keys generates the tokens of a request that was never "
    "interrupted"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_resume_from_hot_and_stored_blocks(model_layouts::kv);
}

TEST_CASE(
    "a request with a recurrent state layout added again from its stored keys generates the tokens of a request "
    "that was never interrupted"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_resume_from_hot_and_stored_blocks(model_layouts::kv_and_recurrent_state);
}

TEST_CASE(
    "prepare returns the request of a step that does not fit, and the request completes in smaller steps and after "
    "another request ended"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t block_bytes = slab_bytes() / 4;
    test_store store(successor_descriptors(model_layouts::kv, false, block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt, block_bytes, slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request({1, 2, 3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));
    setup.add_and_start(1, new_request(successors(10, 16), setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({1}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));

    const step_result_type eight_tokens = setup.step(plan({1}, {8}));
    REQUIRE((eight_tokens.first == std::vector<std::uint32_t>{1}));
    REQUIRE(eight_tokens.second.generated_tokens.empty());
    REQUIRE((setup.generate(plan({1}, {4})) == token_lists_type{std::vector<std::int64_t>{}}));
    const step_result_type last_four_tokens = setup.step(plan({1}, {4}));
    REQUIRE((last_four_tokens.first == std::vector<std::uint32_t>{1}));
    REQUIRE(last_four_tokens.second.generated_tokens.empty());
    setup.remove(0);

    REQUIRE((setup.generate(plan({1}, {4})) == token_lists_type{{26}}));
    setup.remove(1);
}

TEST_CASE(
    "an add_request whose store read fails returns the error of the store, and no request has the request slot "
    "afterwards"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    memory_block_store back;
    threaded_block_store store(std::make_unique<refusing_read_block_store>(back));
    shard_setup setup(store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.open_lease();
    const add_request_params params{
        .tokens = {5},
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = policy_without_eviction(),
        .last_page_digest = pulsarlm::testing::page_digest(1),
        .state = state_record{
            .token_count = 4,
            .rope_position = 4,
            .tail_tokens = {},
            .layout_states = {layout_state{
                .layout_id = kv_layout,
                .page_digests = {pulsarlm::testing::page_digest(1)},
                .rope_positions = {0},
                .eviction = std::nullopt,
            }},
        },
    };

    const add_result_type failed = setup.add(0, params, lease);

    REQUIRE(!failed.has_value());
    REQUIRE(std::holds_alternative<io_error_type>(failed.error()));
    REQUIRE(std::get<io_error_type>(failed.error()).cause == io_error_type::cause_type::store_error);
    setup.add_and_start(0, new_request({1, 2, 3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));
    setup.remove(0);
}

TEST_CASE("after remove_request no block has a reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const model_layouts layouts = model_layouts::kv_and_recurrent_state;
    test_store store(successor_descriptors(layouts, true, successor_block_bytes));
    shard_setup setup(store.store, layouts, agreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 6), setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {6})) == token_lists_type{{7}}));
    REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{{8, 9}}));
    REQUIRE(setup.store_blocks(0).has_value());
    REQUIRE(setup.statistics().referenced_blocks > 0);

    setup.remove(0);

    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE("a request with a capacity keeps its sink page and its newest pages at each cycle end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 4), setup.descriptors(), capacity_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {4})) == token_lists_type{{5}}));

    for (std::size_t cycle_end = 1; cycle_end <= 6; cycle_end++) {
        const std::vector<std::int64_t> history = successors(1, 4 * cycle_end);
        const state_record state = setup.stored_state(0);
        require_capacity_state(state, history);
        REQUIRE(setup.statistics().referenced_blocks == state.layout_states[0].page_digests.size());
        for (std::size_t step = 0; step < 4; step++) {
            REQUIRE((setup.decode(0) == successors(static_cast<std::int64_t>(4 * cycle_end + 2 + step), 1)));
        }
    }
    const std::vector<std::int64_t> history = successors(1, 28);
    const std::vector<digest> page_digests = make_page_digests(root_digest, history, page_size);
    const std::vector<block_key> released = store.released();
    REQUIRE(released.size() == 4);
    for (std::size_t page = 1; page <= 4; page++) {
        REQUIRE(std::ranges::contains(released, block_key{.page_digest = page_digests[page], .layout_id = kv_layout}));
    }
    setup.remove(0);
}

TEST_CASE("three requests that end a cycle in the same step each end in the state of the request run alone") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store alone_store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup alone(alone_store.store, model_layouts::kv, std::nullopt);
    const block_store::lease alone_lease = alone_store.store.open_lease();
    test_store together_store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup together(together_store.store, model_layouts::kv, std::nullopt);
    const block_store::lease together_lease = together_store.store.open_lease();
    alone.add_and_start(0, new_request(successors(1, 4), alone.descriptors(), capacity_policy()), alone_lease);
    for (std::uint32_t request_slot = 0; request_slot < 3; request_slot++) {
        together.add_and_start(
            request_slot,
            new_request(successors(1, 4), together.descriptors(), capacity_policy()),
            together_lease
        );
    }
    REQUIRE((alone.generate(plan({0}, {4})) == token_lists_type{{5}}));
    REQUIRE((together.generate(plan({0, 1, 2}, {4, 4, 4})) == token_lists_type{{5}, {5}, {5}}));

    for (std::size_t cycle_end = 1; cycle_end <= 6; cycle_end++) {
        const state_record expected = alone.stored_state(0);
        require_capacity_state(expected, successors(1, 4 * cycle_end));
        for (std::uint32_t request_slot = 0; request_slot < 3; request_slot++) {
            REQUIRE((together.stored_state(request_slot) == expected));
        }
        for (std::size_t step = 0; step < 4; step++) {
            const std::vector<std::int64_t> expected_token = successors(
                static_cast<std::int64_t>(4 * cycle_end + 2 + step),
                1
            );
            REQUIRE((alone.decode(0) == expected_token));
            REQUIRE(
                (together.generate(plan({0, 1, 2}, {1, 1, 1})) ==
                 token_lists_type{expected_token, expected_token, expected_token})
            );
        }
    }
    alone.remove(0);
    for (std::uint32_t request_slot = 0; request_slot < 3; request_slot++) {
        together.remove(request_slot);
    }
}

TEST_CASE("store_blocks returns no state for an evicting request before its first cycle end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 3), setup.descriptors(), capacity_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));

    const stored_state_type before = setup.store_blocks(0);
    REQUIRE(before.has_value());
    REQUIRE(!before->has_value());

    REQUIRE((setup.decode(0) == std::vector<std::int64_t>{5}));
    const stored_state_type after = setup.store_blocks(0);
    REQUIRE(after.has_value());
    REQUIRE(after->has_value());
    require_capacity_state(**after, successors(1, 4));
    setup.remove(0);
}

TEST_CASE("a request with a score policy evicts its pages without mass after the warm-up and releases their blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor page_masses = make_page_table();
    const at::Tensor page_norms = make_page_table();
    const std::vector<std::size_t> cold_pages{2, 5};
    set_page_masses(page_masses, page_norms, {8, 20});
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, page_mass_modules(page_masses, page_norms), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 4), setup.descriptors(), score_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {4})) == token_lists_type{{5}}));
    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 32), page_size);

    state_record last_state;
    for (std::size_t cycle_end = 1; cycle_end <= 8; cycle_end++) {
        const state_record state = setup.stored_state(0);
        const std::vector<std::size_t> kept_pages = score_kept_pages(cycle_end);
        std::vector<digest> expected_digests;
        for (const std::size_t page : kept_pages) {
            expected_digests.push_back(page_digests[page]);
        }
        REQUIRE(state.token_count == cycle_end * page_size);
        REQUIRE(state.rope_position == static_cast<std::int64_t>(kept_pages.size() * page_size));
        REQUIRE(state.layout_states.size() == 1);
        const layout_state& layout = state.layout_states[0];
        REQUIRE((layout.page_digests == expected_digests));
        REQUIRE((layout.rope_positions == consecutive_rope_positions(kept_pages.size())));
        REQUIRE(layout.eviction.has_value());
        REQUIRE(layout.eviction->mass_norms.size() == kept_pages.size());
        REQUIRE(layout.eviction->mass_sums.size() == kept_pages.size());
        REQUIRE(layout.eviction->density_means.size() == 1);
        REQUIRE(layout.eviction->density_m2s.size() == 1);
        REQUIRE(setup.statistics().referenced_blocks == kept_pages.size());

        std::vector<std::int32_t> cold_positions;
        for (std::size_t j = 0; j < kept_pages.size(); j++) {
            if (std::ranges::contains(cold_pages, kept_pages[j])) {
                cold_positions.push_back(layout.rope_positions[j]);
            }
        }
        if (std::ranges::contains(cold_pages, cycle_end)) {
            cold_positions.push_back(static_cast<std::int32_t>(state.rope_position));
        }
        set_page_masses(page_masses, page_norms, cold_positions);
        last_state = state;
        if (cycle_end < 8) {
            for (std::size_t step = 0; step < 4; step++) {
                REQUIRE((setup.decode(0) == successors(static_cast<std::int64_t>(4 * cycle_end + 2 + step), 1)));
            }
        }
    }
    REQUIRE(last_state.layout_states[0].eviction->density_count == 4);
    REQUIRE(last_state.layout_states[0].eviction->score_count == 3);
    REQUIRE(std::ranges::all_of(last_state.layout_states[0].eviction->mass_norms, [](float norm) {
        return norm > 0.0F;
    }));

    REQUIRE((setup.decode(0) == std::vector<std::int64_t>{34 % vocabulary}));
    REQUIRE((setup.decode(0) == std::vector<std::int64_t>{35 % vocabulary}));
    REQUIRE(!setup.optional_state(0).has_value());
    REQUIRE(
        (store.released() ==
         std::vector<block_key>{
             block_key{.page_digest = page_digests[2], .layout_id = kv_layout},
             block_key{.page_digest = page_digests[5], .layout_id = kv_layout},
         })
    );
    setup.remove(0);
}

TEST_CASE(
    "a request started from the state of another request at a cycle end continues like the other request, up to its "
    "next cycle end"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor page_masses = make_page_table();
    const at::Tensor page_norms = make_page_table();
    set_page_masses(page_masses, page_norms, {});
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, page_mass_modules(page_masses, page_norms), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 8), setup.descriptors(), score_and_capacity_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{9}}));
    for (std::size_t step = 0; step < 8; step++) {
        REQUIRE((setup.decode(0) == successors(static_cast<std::int64_t>(10 + step), 1)));
    }
    const state_record second_cycle_end = setup.stored_state(0);
    REQUIRE(second_cycle_end.token_count == 16);
    REQUIRE(second_cycle_end.layout_states[0].page_digests.size() == 3);
    REQUIRE(second_cycle_end.layout_states[0].eviction.has_value());

    const std::uint64_t reads_before = store_reads(store.store);
    const add_request_params resumed{
        .tokens = {17},
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = score_and_capacity_policy(),
        .last_page_digest = make_page_digests(root_digest, successors(1, 16), page_size).back(),
        .state = second_cycle_end,
    };
    setup.add_and_start(1, resumed, lease);
    REQUIRE(store_reads(store.store) == reads_before);

    std::vector<std::int64_t> continued;
    std::vector<std::int64_t> restarted;
    for (std::size_t step = 0; step < 10; step++) {
        const std::vector<std::int64_t> continued_tokens = setup.decode(0);
        const std::vector<std::int64_t> restarted_tokens = setup.decode(1);
        continued.insert(continued.end(), continued_tokens.begin(), continued_tokens.end());
        restarted.insert(restarted.end(), restarted_tokens.begin(), restarted_tokens.end());
        if (step == 7) {
            const state_record continued_state = setup.stored_state(0);
            const state_record restarted_state = setup.stored_state(1);
            REQUIRE(continued_state.token_count == 24);
            REQUIRE(continued_state.layout_states[0].page_digests.size() == 3);
            const eviction_state& eviction = *continued_state.layout_states[0].eviction;
            REQUIRE(eviction.density_count > 0);
            REQUIRE(std::ranges::all_of(eviction.mass_norms, [](float norm) { return norm > 0.0F; }));
            REQUIRE((restarted_state == continued_state));
        }
    }
    REQUIRE((continued == successors(18, 10)));
    REQUIRE((restarted == continued));
    setup.remove(0);
    setup.remove(1);
}

TEST_CASE("two requests that end their cycles in one step evict together, and a third request of the step does not") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 3), setup.descriptors(), capacity_policy()), lease);
    setup.add_and_start(1, new_request(successors(11, 3), setup.descriptors(), capacity_policy()), lease);
    setup.add_and_start(2, new_request({20}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0, 1, 2}, {3, 3, 1})) == token_lists_type{{4}, {14}, {21}}));

    for (std::size_t step = 0; step < 17; step++) {
        const auto offset = static_cast<std::int64_t>(step);
        REQUIRE(
            (setup.generate(plan({0, 1, 2}, {1, 1, 1})) ==
             token_lists_type{successors(5 + offset, 1), successors(15 + offset, 1), successors(22 + offset, 1)})
        );
        if (step % 4 == 0) {
            const std::size_t tokens = 4 + step;
            require_capacity_state(setup.stored_state(0), successors(1, tokens));
            require_capacity_state(setup.stored_state(1), successors(11, tokens));
        }
    }
    const std::vector<digest> third_digests = make_page_digests(root_digest, successors(20, 16), page_size);
    const state_record third_expected{
        .token_count = 16,
        .rope_position = 16,
        .tail_tokens = {},
        .layout_states = {page_layout_state(kv_layout, third_digests)},
    };
    REQUIRE((setup.stored_state(2) == third_expected));
    REQUIRE(setup.statistics().referenced_blocks == 3 + 3 + 5);
    setup.remove(0);
    setup.remove(1);
    setup.remove(2);
}

TEST_CASE("two shards on one GPU with one store run requests at the same time from two threads") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constexpr std::size_t decoding_steps = 6;
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    std::array<std::optional<shard_setup>, 2> setups;
    setups[0].emplace(store.store, model_layouts::kv, std::nullopt);
    setups[1].emplace(store.store, model_layouts::kv, std::nullopt);
    const std::array<block_store::lease, 2> leases{store.store.open_lease(), store.store.open_lease()};
    std::array<std::vector<std::int64_t>, 2> generated;
    std::array<bool, 2> stored{false, false};
    std::array<std::exception_ptr, 2> failures;
    const auto run_requests = [&](std::size_t thread) {
        try {
            shard_setup& setup = *setups[thread];
            const std::int64_t first_token = 3 + 10 * static_cast<std::int64_t>(thread);
            if (!setup.add(0, new_request({first_token}, setup.descriptors()), leases[thread]).has_value()) {
                return;
            }
            setup.start(0, 0);
            for (std::size_t step = 0; step <= decoding_steps; step++) {
                const step_result_type result = setup.step(plan({0}, {1}));
                if (!result.first.empty()) {
                    return;
                }
                generated[thread].push_back(result.second.generated_tokens[0].at(0));
            }
            stored[thread] = setup.store_blocks(0).has_value();
            setup.remove(0);
        } catch (...) {
            failures[thread] = std::current_exception();
        }
    };

    std::thread first(run_requests, 0);
    std::thread second(run_requests, 1);
    first.join();
    second.join();

    for (std::size_t thread = 0; thread < 2; thread++) {
        rethrow(failures[thread]);
        REQUIRE((generated[thread] == successors(4 + 10 * static_cast<std::int64_t>(thread), decoding_steps + 1)));
        REQUIRE(stored[thread]);
    }
}

TEST_CASE("a request longer than its sliding window plus the old capacity keeps a bounded window list and generates") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        model_layouts::kv_and_sliding_window,
        false,
        successor_block_bytes
    );
    REQUIRE(layout_block_capacity(descriptors[1], shard_shape()) == 5);
    test_store store(descriptors);
    window_recording recording;
    shard_setup setup(store.store, recording.modules(), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 8), setup.descriptors(), policy_without_eviction()), lease);

    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{9}}));
    require_window_list(recording, 0, 8);
    for (std::uint64_t h = 8; h < 28; h++) {
        REQUIRE((setup.decode(0) == successors(static_cast<std::int64_t>(h) + 2, 1)));
        require_window_list(recording, h, 1);
        const std::vector<std::int32_t> window_positions = recording.rope_positions(1);
        REQUIRE(window_positions.front() == static_cast<std::int32_t>(first_window_page(h) * page_size));
    }
    REQUIRE(recording.rope_positions(0).size() == 7);
    setup.remove(0);
    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE("a sliding window list under a capacity policy loses only pages that the age rule or the window removes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        model_layouts::kv_and_sliding_window,
        false,
        successor_block_bytes
    );
    test_store store(descriptors);
    window_recording recording;
    shard_setup setup(store.store, recording.modules(), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 4), setup.descriptors(), window_capacity_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {4})) == token_lists_type{{5}}));
    require_window_list(recording, 0, 4);

    for (std::uint64_t cycle_end = 1; cycle_end <= 6; cycle_end++) {
        const std::uint64_t pages = cycle_end;
        const std::vector<std::int64_t> history = successors(1, 4 * cycle_end);
        const std::vector<digest> page_digests = make_page_digests(root_digest, history, page_size);
        std::vector<std::uint64_t> kept_pages;
        for (std::uint64_t page = 0; page < pages; page++) {
            if (pages <= 3 || page == 0 || page + 2 >= pages) {
                kept_pages.push_back(page);
            }
        }
        const std::uint64_t last_step_position = cycle_end == 1 ? 0 : 4 * cycle_end - 1;
        std::vector<digest> window_digests;
        std::vector<std::int32_t> window_positions;
        for (std::size_t rank = 0; rank < kept_pages.size(); rank++) {
            if (kept_pages[rank] >= first_window_page(last_step_position)) {
                window_digests.push_back(page_digests[kept_pages[rank]]);
                window_positions.push_back(static_cast<std::int32_t>(rank * page_size));
            }
        }
        const state_record state = setup.stored_state(0);
        REQUIRE(state.token_count == history.size());
        REQUIRE(state.layout_states.size() == 2);
        REQUIRE((state.layout_states[1].page_digests == window_digests));
        REQUIRE((state.layout_states[1].rope_positions == window_positions));
        REQUIRE(state.layout_states[0].page_digests.size() == kept_pages.size());

        for (std::uint64_t step = 0; step < 4; step++) {
            const std::uint64_t h = 4 * cycle_end + step;
            REQUIRE((setup.decode(0) == successors(static_cast<std::int64_t>(h) + 2, 1)));
            require_window_list(recording, h, 1);
        }
    }
    setup.remove(0);
}

TEST_CASE(
    "the page-end state of a request without eviction lists the sliding window pages that end inside the window"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        model_layouts::kv_and_sliding_window,
        false,
        successor_block_bytes
    );
    test_store store(descriptors);
    window_recording recording;
    shard_setup setup(store.store, recording.modules(), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    const block_store::lease resumed_lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 8), setup.descriptors(), policy_without_eviction()), lease);
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{9}}));
    for (std::int64_t token = 10; token <= 17; token++) {
        REQUIRE((setup.decode(0) == std::vector<std::int64_t>{token}));
    }

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 16), page_size);
    const state_record state = setup.stored_state(0);
    REQUIRE(state.token_count == 16);
    REQUIRE(state.rope_position == 16);
    REQUIRE((state.layout_states[0] == page_layout_state(kv_layout, page_digests)));
    REQUIRE(state.layout_states[1].layout_id == 2);
    REQUIRE((state.layout_states[1].page_digests == std::vector<digest>{page_digests[2], page_digests[3]}));
    REQUIRE((state.layout_states[1].rope_positions == std::vector<std::int32_t>{8, 12}));

    require_resumed_request_follows(setup, recording, resumed_lease, state, policy_without_eviction(), 17, 6);
    setup.remove(1);
    setup.remove(0);
    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE("the cycle-end state leaves out a sink page that the sliding window list still contains before a gap") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = successor_descriptors(
        model_layouts::kv_and_sliding_window,
        false,
        successor_block_bytes
    );
    test_store store(descriptors);
    window_recording recording;
    shard_setup setup(store.store, recording.modules(), slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    const block_store::lease resumed_lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 16), setup.descriptors(), sink_gap_policy()), lease);
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{}}));
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{17}}));
    REQUIRE((recording.rope_positions(1) == std::vector<std::int32_t>{0, 4, 8, 12}));

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 16), page_size);
    const state_record state = setup.stored_state(0);
    REQUIRE(state.token_count == 16);
    REQUIRE(state.rope_position == 12);
    REQUIRE(
        (state.layout_states[0].page_digests == std::vector<digest>{page_digests[0], page_digests[2], page_digests[3]})
    );
    REQUIRE((state.layout_states[0].rope_positions == std::vector<std::int32_t>{0, 4, 8}));
    REQUIRE((state.layout_states[1].page_digests == std::vector<digest>{page_digests[2], page_digests[3]}));
    REQUIRE((state.layout_states[1].rope_positions == std::vector<std::int32_t>{4, 8}));

    require_resumed_request_follows(setup, recording, resumed_lease, state, sink_gap_policy(), 17, 7);
    setup.remove(1);
    setup.remove(0);
    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE("a request in two steps that have not completed generates the tokens and the state of single steps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("without a draft model") {
        require_overlapping_steps_follow_single_steps(model_layouts::kv, std::nullopt, policy_without_eviction());
    }
    SECTION("with drafts that the request accepts") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv,
            agreeing_draft_step,
            policy_without_eviction()
        );
    }
    SECTION("with drafts that the request rejects") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv,
            disagreeing_draft_step,
            policy_without_eviction()
        );
    }
    SECTION("with a recurrent state layout and drafts that the request rejects") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv_and_recurrent_state,
            disagreeing_draft_step,
            policy_without_eviction()
        );
    }
}

TEST_CASE(
    "a request with a sliding window layout in two steps that have not completed generates the tokens and the state of "
    "single steps"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("without a draft model") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv_and_sliding_window,
            std::nullopt,
            policy_without_eviction()
        );
    }
    SECTION("with drafts that the request rejects") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv_and_sliding_window,
            disagreeing_draft_step,
            policy_without_eviction()
        );
    }
}

TEST_CASE("a prefill request and a decoding request in overlapping steps generate the tokens of single steps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup overlapped(store.store, model_layouts::kv, std::nullopt);
    shard_setup stepped(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->add_and_start(0, new_request(successors(10, 6), setup->descriptors()), lease);
        setup->add_and_start(1, new_request({3}, setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({1}, {1})) == token_lists_type{{4}}));
    }

    const std::vector<token_lists_type> overlapped_tokens = overlapped.generate_together(
        {plan({0, 1}, {4, 1}), plan({1, 0}, {1, 2})}
    );
    const token_lists_type first_stepped_tokens = stepped.generate(plan({0, 1}, {4, 1}));
    const token_lists_type second_stepped_tokens = stepped.generate(plan({1, 0}, {1, 2}));

    REQUIRE((overlapped_tokens[0] == first_stepped_tokens));
    REQUIRE((overlapped_tokens[1] == second_stepped_tokens));
    REQUIRE((overlapped_tokens[0] == token_lists_type{std::vector<std::int64_t>{}, {5}}));
    REQUIRE((overlapped_tokens[1] == token_lists_type{{6}, {16}}));
    for (const std::uint32_t request_slot : {0U, 1U}) {
        REQUIRE((overlapped.decode(request_slot) == stepped.decode(request_slot)));
        REQUIRE((overlapped.stored_state(request_slot) == stepped.stored_state(request_slot)));
    }
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->remove(0);
        setup->remove(1);
    }
}

TEST_CASE("prepare returns a request that does not fit, and the step runs the other request like a step without it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t block_bytes = slab_bytes() / 4;
    test_store store(successor_descriptors(model_layouts::kv, false, block_bytes));
    shard_setup together(store.store, model_layouts::kv, std::nullopt, block_bytes, slab_bytes());
    shard_setup alone(store.store, model_layouts::kv, std::nullopt, block_bytes, slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&together, &alone}) {
        setup->add_and_start(0, new_request(successors(1, 4), setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({0}, {4})) == token_lists_type{{5}}));
    }
    together.add_and_start(1, new_request(successors(10, 16), together.descriptors()), lease);
    REQUIRE((together.generate(plan({1}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));

    const step_result_type together_result = together.step(plan({1, 0}, {8, 1}));
    const token_lists_type alone_tokens = alone.generate(plan({0}, {1}));

    REQUIRE((together_result.first == std::vector<std::uint32_t>{1}));
    REQUIRE((together_result.second.generated_tokens == alone_tokens));
    REQUIRE((alone_tokens == token_lists_type{{6}}));
    REQUIRE((together.decode(0) == alone.decode(0)));
    REQUIRE((together.stored_state(0) == alone.stored_state(0)));
    together.remove(0);
    together.remove(1);
    alone.remove(0);
}

TEST_CASE(
    "a request that prepare gave its blocks and that the step leaves out continues like a request that was never in "
    "the step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("a step without requests runs no request and keeps the new block of the request") {
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup left_out(store.store, model_layouts::kv, std::nullopt);
        shard_setup reference(store.store, model_layouts::kv, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        for (shard_setup* setup : {&left_out, &reference}) {
            setup->add_and_start(0, new_request(successors(1, 4), setup->descriptors()), lease);
            REQUIRE((setup->generate(plan({0}, {4})) == token_lists_type{{5}}));
        }
        const std::size_t referenced_before = left_out.statistics().referenced_blocks;

        const step_result_type empty = left_out.prepare_and_run(plan({0}, {1}), plan({}, {}));

        REQUIRE(empty.first.empty());
        REQUIRE(empty.second.generated_tokens.empty());
        REQUIRE(left_out.statistics().referenced_blocks == referenced_before + 1);
        for (std::size_t step = 0; step < 5; step++) {
            REQUIRE((left_out.decode(0) == reference.decode(0)));
        }
        REQUIRE((left_out.stored_state(0) == reference.stored_state(0)));
        REQUIRE(left_out.statistics().referenced_blocks == reference.statistics().referenced_blocks);
        left_out.remove(0);
        reference.remove(0);
    }
    SECTION("a request with a recurrent state layout before a page end releases the block of the page end") {
        const model_layouts layouts = model_layouts::kv_and_recurrent_state;
        test_store store(successor_descriptors(layouts, false, successor_block_bytes));
        shard_setup left_out(store.store, layouts, std::nullopt);
        shard_setup reference(store.store, layouts, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        for (shard_setup* setup : {&left_out, &reference}) {
            setup->add_and_start(0, new_request(successors(1, 3), setup->descriptors()), lease);
            REQUIRE((setup->generate(plan({0}, {3})) == token_lists_type{{4}}));
        }
        const std::size_t referenced_before = left_out.statistics().referenced_blocks;

        const step_result_type empty = left_out.prepare_and_run(plan({0}, {1}), plan({}, {}));

        REQUIRE(empty.first.empty());
        REQUIRE(empty.second.generated_tokens.empty());
        REQUIRE(left_out.statistics().referenced_blocks == referenced_before);
        for (std::size_t step = 0; step < 6; step++) {
            REQUIRE((left_out.decode(0) == reference.decode(0)));
        }
        REQUIRE((left_out.stored_state(0) == reference.stored_state(0)));
        left_out.remove(0);
        reference.remove(0);
    }
    SECTION("another request of the step generates the tokens of a step without the left out request") {
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup left_out(store.store, model_layouts::kv, std::nullopt);
        shard_setup reference(store.store, model_layouts::kv, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        for (shard_setup* setup : {&left_out, &reference}) {
            setup->add_and_start(0, new_request(successors(1, 4), setup->descriptors()), lease);
            setup->add_and_start(1, new_request({20}, setup->descriptors()), lease);
            REQUIRE((setup->generate(plan({0, 1}, {4, 1})) == token_lists_type{{5}, {21}}));
        }

        const step_result_type partial = left_out.prepare_and_run(plan({0, 1}, {1, 1}), plan({1}, {1}));
        const token_lists_type reference_tokens = reference.generate(plan({1}, {1}));

        REQUIRE(partial.first.empty());
        REQUIRE((partial.second.generated_tokens == reference_tokens));
        REQUIRE((reference_tokens == token_lists_type{{22}}));
        for (std::size_t step = 0; step < 4; step++) {
            REQUIRE((left_out.generate(plan({0, 1}, {1, 1})) == reference.generate(plan({0, 1}, {1, 1}))));
        }
        for (const std::uint32_t request_slot : {0U, 1U}) {
            REQUIRE((left_out.stored_state(request_slot) == reference.stored_state(request_slot)));
            left_out.remove(request_slot);
            reference.remove(request_slot);
        }
    }
}

TEST_CASE(
    "a request that a step leaves out while the next step is prepared before that step completes continues like a "
    "request that was never in that step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("the next step has the other request only") {
        require_left_out_request_before_overlapping_step_follows_reference(plan({1}, {1}));
    }
    SECTION("the next step has both requests") {
        require_left_out_request_before_overlapping_step_follows_reference(plan({0, 1}, {1, 1}));
    }
    SECTION("the next step has the left out request only") {
        require_left_out_request_before_overlapping_step_follows_reference(plan({0}, {1}));
    }
}

TEST_CASE("a request that add_request added and that never started can be removed, and releases its hot blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 9), setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));
    const std::size_t referenced_before = setup.statistics().referenced_blocks;

    const add_result_type added = setup.add(1, new_request(successors(1, 9), setup.descriptors()), lease);
    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0, 1, 2}));
    setup.remove(1);

    REQUIRE(setup.statistics().referenced_blocks == referenced_before);
    setup.add_and_start(1, new_request({3}, setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0, 1}, {1, 1})) == token_lists_type{{10}, {4}}));
    setup.remove(0);
    setup.remove(1);
    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE(
    "a request started at each page count of add_request generates the tokens and stores the state of a request "
    "started "
    "at 0 pages"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("with a kv layout") {
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup setup(store.store, model_layouts::kv, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        const page_counts_type counts = require_hot_starts_follow_start_at_zero(
            setup,
            lease,
            policy_without_eviction()
        );
        REQUIRE((counts == page_counts_type{0, 1, 2, 3}));
    }
    SECTION("with a recurrent state layout, whose page-end block of the last complete page is hot") {
        const model_layouts layouts = model_layouts::kv_and_recurrent_state;
        test_store store(successor_descriptors(layouts, false, successor_block_bytes));
        shard_setup setup(store.store, layouts, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        const page_counts_type counts = require_hot_starts_follow_start_at_zero(
            setup,
            lease,
            policy_without_eviction()
        );
        REQUIRE(std::ranges::contains(counts, 3U));
    }
    SECTION("with a sliding window layout") {
        const model_layouts layouts = model_layouts::kv_and_sliding_window;
        test_store store(successor_descriptors(layouts, false, successor_block_bytes));
        shard_setup setup(store.store, layouts, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        const page_counts_type counts = require_hot_starts_follow_start_at_zero(
            setup,
            lease,
            policy_without_eviction()
        );
        REQUIRE((counts == page_counts_type{0, 1, 2, 3}));
    }
    SECTION("with a capacity policy, whose hot pages end before the first cycle end") {
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup setup(store.store, model_layouts::kv, std::nullopt);
        const block_store::lease lease = store.store.open_lease();
        const page_counts_type counts = require_hot_starts_follow_start_at_zero(
            setup,
            lease,
            long_cycle_capacity_policy()
        );
        REQUIRE((counts == page_counts_type{0, 1, 2, 3}));
    }
    SECTION("with a score policy, whose hot pages end at or before the start of the mass window") {
        const at::Tensor page_masses = make_page_table();
        const at::Tensor page_norms = make_page_table();
        set_page_masses(page_masses, page_norms, {});
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup setup(store.store, page_mass_modules(page_masses, page_norms), slab_bytes());
        const block_store::lease lease = store.store.open_lease();
        const page_counts_type counts = require_hot_starts_follow_start_at_zero(setup, lease, mass_window_policy());
        REQUIRE((counts == page_counts_type{0, 1, 2}));
    }
}

TEST_CASE("a request whose first cycle end is at its first page end can start at 0 pages only") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 9), setup.descriptors()), lease);
    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));

    const add_result_type added = setup.add(
        1,
        new_request(successors(1, 9), setup.descriptors(), capacity_policy()),
        lease
    );

    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0}));
    setup.remove(1);
    setup.remove(0);
}

TEST_CASE("a request whose policy does not evict stores the state of its pages at each cycle end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const model_layouts layouts = model_layouts::kv_and_recurrent_state;
    test_store store(successor_descriptors(layouts, false, successor_block_bytes));
    shard_setup setup(store.store, layouts, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    setup.add_and_start(0, new_request(successors(1, 8), setup.descriptors(), cycle_policy_without_eviction()), lease);
    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 16), page_size);
    const auto expected_state = [&page_digests](std::size_t pages) {
        const std::span<const digest> digests = std::span(page_digests).first(pages);
        return state_record{
            .token_count = pages * page_size,
            .rope_position = static_cast<std::int64_t>(pages * page_size),
            .tail_tokens = {},
            .layout_states = {
                page_layout_state(kv_layout, digests),
                layout_state{
                    .layout_id = recurrent_layout,
                    .page_digests = {digests.back()},
                    .rope_positions = {},
                    .eviction = std::nullopt,
                },
            },
        };
    };

    REQUIRE((setup.generate(plan({0}, {8})) == token_lists_type{{9}}));
    REQUIRE((setup.stored_state(0) == expected_state(2)));
    for (std::int64_t token = 10; token <= 12; token++) {
        REQUIRE((setup.decode(0) == std::vector<std::int64_t>{token}));
    }
    REQUIRE(!setup.optional_state(0).has_value());
    for (std::int64_t token = 13; token <= 17; token++) {
        REQUIRE((setup.decode(0) == std::vector<std::int64_t>{token}));
    }
    REQUIRE((setup.stored_state(0) == expected_state(4)));
    setup.remove(0);
}

TEST_CASE(
    "a request that ends inside a page and resumes from its stored state ends its cycle in the state of a request that "
    "computed every token"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("with a score policy, after the start of the mass window") {
        const at::Tensor page_masses = make_page_table();
        const at::Tensor page_norms = make_page_table();
        set_page_masses(page_masses, page_norms, {});
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup setup(store.store, page_mass_modules(page_masses, page_norms), slab_bytes());
        const block_store::lease lease = store.store.open_lease();

        const state_record interrupted = require_resume_equals_continue(setup, lease, mass_window_policy(), 10);

        REQUIRE((interrupted.tail_tokens == std::vector<std::int64_t>{9, 10}));
        REQUIRE(interrupted.layout_states.size() == 1);
        REQUIRE(interrupted.layout_states[0].page_digests.size() == 2);
        REQUIRE(interrupted.layout_states[0].eviction.has_value());
        REQUIRE(interrupted.layout_states[0].eviction->mass_norms.size() == 3);
        REQUIRE(interrupted.layout_states[0].eviction->mass_sums.size() == 3);
    }
    SECTION("with a score policy, before the start of the mass window") {
        const at::Tensor page_masses = make_page_table();
        const at::Tensor page_norms = make_page_table();
        set_page_masses(page_masses, page_norms, {});
        test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
        shard_setup setup(store.store, page_mass_modules(page_masses, page_norms), slab_bytes());
        const block_store::lease lease = store.store.open_lease();

        const state_record interrupted = require_resume_equals_continue(setup, lease, mass_window_policy(), 6);

        REQUIRE(interrupted.tail_tokens.empty());
        REQUIRE(interrupted.layout_states.size() == 1);
        REQUIRE(interrupted.layout_states[0].page_digests.size() == 1);
        REQUIRE(interrupted.layout_states[0].eviction.has_value());
        REQUIRE(interrupted.layout_states[0].eviction->mass_norms.size() == 1);
    }
    SECTION("with a policy that does not evict and a recurrent state layout") {
        const model_layouts layouts = model_layouts::kv_and_recurrent_state;
        test_store store(successor_descriptors(layouts, false, successor_block_bytes));
        shard_setup setup(store.store, layouts, std::nullopt);
        const block_store::lease lease = store.store.open_lease();

        const state_record
            interrupted = require_resume_equals_continue(setup, lease, long_cycle_policy_without_eviction(), 10);

        REQUIRE(interrupted.tail_tokens.empty());
        REQUIRE(interrupted.layout_states.size() == 2);
        REQUIRE(!interrupted.layout_states[0].eviction.has_value());
    }
}

TEST_CASE(
    "store_blocks returns nothing without a new complete page, and counts the hot pages of a request as complete pages"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    const std::vector<std::int64_t> tokens = successors(1, 10);
    setup.add_and_start(0, new_request(tokens, setup.descriptors()), lease);
    REQUIRE((run_until(setup, 0, 0, tokens.size(), tokens.size()) == successors(11, 1)));
    const state_record first_state = setup.stored_state(0);
    REQUIRE(first_state.token_count == 8);
    REQUIRE(!setup.optional_state(0).has_value());

    const add_result_type added = setup.add(1, new_request(tokens, setup.descriptors()), lease);
    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0, 1, 2}));
    setup.start(1, 2);
    REQUIRE((setup.generate(plan({1}, {2})) == token_lists_type{{11}}));
    REQUIRE((setup.stored_state(1) == first_state));
    REQUIRE(!setup.optional_state(1).has_value());
    setup.remove(1);

    const add_request_params resumed{
        .tokens = {9, 10, 11},
        .sampling = greedy_sampling(),
        .max_generated_tokens = 100,
        .eviction = policy_without_eviction(),
        .last_page_digest = make_page_digests(root_digest, successors(1, 8), page_size).back(),
        .state = first_state,
    };
    setup.add_and_start(1, resumed, lease);
    REQUIRE((setup.generate(plan({1}, {3})) == token_lists_type{{12}}));
    REQUIRE(!setup.optional_state(1).has_value());
    setup.remove(1);
    setup.remove(0);
}

TEST_CASE(
    "a request that generates a stop token in a step generates no token in the step after it that was queued before "
    "the stop token, and stores the state of the step with the stop token"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("without a draft model, with a stop token that the step draws and a queued step that ends a page") {
        require_stop_token_ends_request_before_queued_step(model_layouts::kv, std::nullopt, 6, 8, {8});
    }
    SECTION("with a stop token that the request accepts as a draft token and a queued step across a page end") {
        require_stop_token_ends_request_before_queued_step(model_layouts::kv, agreeing_draft_step, 5, 7, {7});
    }
    SECTION("with a stop token that the step draws after an accepted draft token") {
        require_stop_token_ends_request_before_queued_step(model_layouts::kv, agreeing_draft_step, 5, 8, {7, 8});
    }
    SECTION("with a recurrent state layout and a stop token that the step draws after a rejected draft token") {
        require_stop_token_ends_request_before_queued_step(
            model_layouts::kv_and_recurrent_state,
            disagreeing_draft_step,
            5,
            7,
            {7}
        );
    }
}

TEST_CASE(
    "a prefill chunk after a request that generated a stop token in the step before reads its own tokens in the queued "
    "step"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::int64_t> stop_tokens{8};
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup overlapped(store.store, model_layouts::kv, std::nullopt, stop_tokens);
    shard_setup stepped(store.store, model_layouts::kv, std::nullopt, stop_tokens);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->add_and_start(0, new_request(successors(1, 6), setup->descriptors()), lease);
        setup->add_and_start(1, new_request(successors(20, 8), setup->descriptors()), lease);
        REQUIRE((setup->generate(plan({0, 1}, {6, 4})) == token_lists_type{{7}, std::vector<std::int64_t>{}}));
    }

    const std::vector<token_lists_type> overlapped_tokens = overlapped.generate_together(
        {plan({0, 1}, {1, 2}), plan({0, 1}, {1, 2})}
    );
    const token_lists_type first_stepped_tokens = stepped.generate(plan({0, 1}, {1, 2}));
    const token_lists_type second_stepped_tokens = stepped.generate(plan({1}, {2}));

    REQUIRE((first_stepped_tokens == token_lists_type{{8}, std::vector<std::int64_t>{}}));
    REQUIRE((second_stepped_tokens == token_lists_type{{28}}));
    REQUIRE(overlapped_tokens.size() == 2);
    REQUIRE((overlapped_tokens[0] == first_stepped_tokens));
    REQUIRE(overlapped_tokens[1].size() == 2);
    REQUIRE(overlapped_tokens[1][0].empty());
    REQUIRE(overlapped_tokens[1][1].size() == 1);
    REQUIRE(overlapped_tokens[1][1][0] == 28);
    REQUIRE((overlapped.decode(1) == stepped.decode(1)));
    REQUIRE((overlapped.stored_state(1) == stepped.stored_state(1)));
    REQUIRE((overlapped.optional_state(0) == stepped.optional_state(0)));
    for (shard_setup* setup : {&overlapped, &stepped}) {
        setup->remove(0);
        setup->remove(1);
    }
}

std::vector<std::uint32_t> layout_ids(std::span<const block_descriptor> descriptors) {
    std::vector<std::uint32_t> ids;
    for (const block_descriptor& descriptor : descriptors) {
        ids.push_back(std::visit([](const auto& kind) { return kind.layout_id; }, descriptor));
    }
    return ids;
}

TEST_CASE("block_descriptors lists the descriptors of the model without a draft model") {
    const model_module_set modules = successor_modules(model_layouts::kv_and_sliding_window, std::nullopt, 64);

    const std::vector<block_descriptor> descriptors = block_descriptors(modules);

    REQUIRE((layout_ids(descriptors) == std::vector<std::uint32_t>{0, 2}));
    REQUIRE(check_block_descriptors(descriptors));
}

TEST_CASE("block_descriptors lists the descriptors of the model followed by those of the draft model") {
    const model_module_set modules = successor_modules(model_layouts::kv_and_recurrent_state, agreeing_draft_step, 64);

    const std::vector<block_descriptor> descriptors = block_descriptors(modules);

    REQUIRE((layout_ids(descriptors) == std::vector<std::uint32_t>{0, 1, 10}));
    REQUIRE(check_block_descriptors(descriptors));
}

TEST_CASE("check_block_descriptors is false for the descriptors of modules whose block bytes are no multiple of 16") {
    const model_module_set modules = successor_modules(model_layouts::kv, std::nullopt, 8);

    REQUIRE_FALSE(check_block_descriptors(block_descriptors(modules)));
}

}  // namespace pulsarlm::core::testing
