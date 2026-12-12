#include "pulsarlm/core/shard.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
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
using add_result_type = std::expected<void, std::variant<block_manager::allocation_error, io_error_type>>;
using step_result_type = std::expected<step_output, block_manager::allocation_error>;
using stored_state_type = std::expected<std::optional<state_record>, io_error_type>;
using token_lists_type = std::vector<std::vector<std::int64_t>>;

constexpr std::int64_t agreeing_draft_step = 1;
constexpr std::int64_t disagreeing_draft_step = 2;
constexpr std::uint32_t kv_layout = 0;
constexpr std::uint32_t recurrent_layout = 1;
constexpr std::uint32_t draft_kv_layout = 10;
constexpr std::size_t page_size = 4;
constexpr digest root_digest{.hi = 3, .lo = 5};

engine_shape shard_shape() {
    return engine_shape{
        .page_size = page_size,
        .max_decode_tokens = 2,
        .max_running_requests = 3,
        .max_context_window = 32,
        .max_prefill_tokens = 8,
    };
}

retry_policy single_attempt() {
    return retry_policy{
        .attempts = 1,
        .attempt_timeout = std::chrono::seconds(10),
        .first_delay = std::chrono::milliseconds(0),
        .max_delay = std::chrono::milliseconds(0),
    };
}

std::vector<block_descriptor>
successor_descriptors(model_layouts layouts, bool has_draft_model, std::size_t block_bytes) {
    std::vector<block_descriptor> descriptors = make_model_descriptors(layouts, block_bytes);
    if (has_draft_model) {
        const successor_draft_model draft_model(agreeing_draft_step);
        const std::span<const block_descriptor> draft_descriptors = draft_model.block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    return descriptors;
}

std::move_only_function<model_modules()>
successor_modules(model_layouts layouts, std::optional<std::int64_t> draft_step, std::size_t block_bytes) {
    return [layouts, draft_step, block_bytes]() {
        return model_modules{
            .model = std::make_unique<successor_model>(layouts, block_bytes),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = draft_step.has_value() ? std::make_unique<successor_draft_model>(*draft_step) : nullptr,
        };
    };
}

step_params plan(std::vector<std::uint32_t> request_slots, std::vector<std::uint32_t> input_token_counts) {
    return step_params{.request_slots = std::move(request_slots), .input_token_counts = std::move(input_token_counts)};
}

/*!
 * @brief Starts every step of steps on the loop of target before any of them completes, in the order of steps.
 * @return The result of each step, in the order of steps.
 */
task<std::vector<step_result_type>> queue_steps(shard& target, std::vector<step_params> steps) {
    std::vector<shared_task<step_result_type>> started;
    for (step_params& params : steps) {
        started.push_back(event_loop::current()->spawn(target.step(std::move(params))));
    }
    std::vector<step_result_type> results;
    for (const shared_task<step_result_type>& each : started) {
        const step_result_type& result = co_await each;
        results.push_back(result);
    }
    co_return results;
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

    shard_setup(block_store& store, std::move_only_function<model_modules()> make_modules, std::size_t capacity_bytes)
    : tested_shard(
          device,
          std::move(make_modules),
          communicator(),
          shard_shape(),
          std::span<const std::int64_t>(),
          capacity_bytes,
          store,
          single_attempt()
      ) {}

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

    std::span<const block_descriptor> descriptors() const {
        return this->tested_shard.block_descriptors();
    }

    add_result_type add(std::uint32_t request_slot, add_request_params params, const block_store::lease& lease) {
        return wait_for(run_on(
            this->tested_shard.loop(),
            this->tested_shard.add_request(request_slot, std::move(params), lease, std::stop_token{})
        ));
    }

    step_result_type step(step_params params) {
        return wait_for(run_on(this->tested_shard.loop(), this->tested_shard.step(std::move(params))));
    }

    /*!
     * @brief Runs a step that fits, on the main thread only.
     */
    token_lists_type generate(step_params params) {
        const step_result_type result = this->step(std::move(params));
        REQUIRE(result.has_value());
        return result->generated_tokens;
    }

    /*!
     * @brief Starts the steps of steps, each of which fits, before any of them completes, on the main thread only.
     * @return The generated tokens of each step, in the order of steps.
     */
    std::vector<token_lists_type> generate_together(std::vector<step_params> steps) {
        const std::vector<step_result_type> results = wait_for(
            run_on(this->tested_shard.loop(), queue_steps(this->tested_shard, std::move(steps)))
        );
        std::vector<token_lists_type> generated;
        for (const step_result_type& result : results) {
            REQUIRE(result.has_value());
            generated.push_back(result->generated_tokens);
        }
        return generated;
    }

    stored_state_type store_blocks(std::uint32_t request_slot) {
        return wait_for(run_on(this->tested_shard.loop(), this->tested_shard.store_blocks(request_slot)));
    }

    /*!
     * @return The state that store_blocks returns for the request, which has one.
     */
    state_record stored_state(std::uint32_t request_slot) {
        const stored_state_type stored = this->store_blocks(request_slot);
        REQUIRE(stored.has_value());
        REQUIRE(stored->has_value());
        return **stored;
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
    state_record state{.token_count = 0, .rope_position = 0, .layout_states = {}};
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

eviction_policy policy_without_eviction() {
    return eviction_policy{
        .n_sink = 0,
        .n_working = page_size,
        .cycle_tokens = page_size,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 1.0 / 256,
    };
}

add_request_params new_request(
    std::vector<std::int64_t> tokens,
    std::span<const block_descriptor> descriptors,
    eviction_policy eviction = policy_without_eviction()
) {
    return add_request_params{
        .tokens = std::move(tokens),
        .sampling = sampling_params{},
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

eviction_policy capacity_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 4,
        .cycle_tokens = 4,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 16,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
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

constexpr std::int64_t mass_table_pages = 16;

/*!
 * @brief Sets the mass of the page at each RoPE position to 1 + (page % 3) with the norm 1, and to 0 with the norm 0
 * for the pages that start at cold_positions.
 */
void set_page_masses(
    const at::Tensor& page_masses,
    const at::Tensor& page_norms,
    const std::vector<std::int32_t>& cold_positions
) {
    std::vector<float> masses;
    std::vector<float> norms;
    for (std::int64_t page = 0; page < mass_table_pages; page++) {
        const bool cold = std::ranges::contains(cold_positions, static_cast<std::int32_t>(page * page_size));
        masses.push_back(cold ? 0.0F : static_cast<float>(1 + page % 3));
        norms.push_back(cold ? 0.0F : 1.0F);
    }
    page_masses.copy_(at::tensor(masses, at::kFloat).to(device));
    page_norms.copy_(at::tensor(norms, at::kFloat).to(device));
    c10::cuda::device_synchronize();
}

at::Tensor make_page_table() {
    return at::zeros({mass_table_pages}, at::device(device).dtype(at::kFloat));
}

std::move_only_function<model_modules()>
page_mass_modules(const at::Tensor& page_masses, const at::Tensor& page_norms) {
    return [page_masses, page_norms]() {
        return model_modules{
            .model = std::make_unique<page_mass_model>(
                page_masses,
                page_norms,
                page_size,
                shard_shape().max_decode_tokens
            ),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = nullptr,
        };
    };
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

std::vector<std::int64_t> successors(std::int64_t first, std::size_t count) {
    std::vector<std::int64_t> tokens;
    for (std::size_t i = 0; i < count; i++) {
        tokens.push_back((first + static_cast<std::int64_t>(i)) % vocabulary);
    }
    return tokens;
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
    REQUIRE(source.add(0, new_request(successors(1, 6), source.descriptors()), lease).has_value());
    REQUIRE((source.generate(plan({0}, {6})) == token_lists_type{{7}}));
    for (const std::int64_t token : successors(8, 3)) {
        REQUIRE((source.generate(plan({0}, {1})) == token_lists_type{{token}}));
    }

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 8), page_size);
    const state_record state = source.stored_state(0);
    state_record expected{
        .token_count = 8,
        .rope_position = 8,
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
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .eviction = policy_without_eviction(),
        .last_page_digest = page_digests.back(),
        .state = state,
    };
    REQUIRE(resumed.add(0, params, lease).has_value());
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
    REQUIRE(target.add(1, new_request(successors(1, 6), target.descriptors()), lease).has_value());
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

    std::move_only_function<model_modules()> modules() const {
        return [sequence_offsets = this->sequence_offsets, sequence_rope_positions = this->sequence_rope_positions]() {
            return model_modules{
                .model = std::make_unique<list_recording_model>(
                    model_layouts::kv_and_sliding_window,
                    sequence_offsets,
                    sequence_rope_positions
                ),
                .lm_head = std::make_unique<successor_head>(),
                .draft_model = nullptr,
            };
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

eviction_policy window_policy_without_eviction() {
    eviction_policy policy = policy_without_eviction();
    policy.n_working = 2 * page_size;
    return policy;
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
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .eviction = policy,
        .last_page_digest = page_digests.back(),
        .state = state,
    };
    REQUIRE(setup.add(1, params, lease).has_value());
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
        REQUIRE(setup->add(0, new_request(successors(1, 8), setup->descriptors(), policy), lease).has_value());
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
    REQUIRE((overlapped.stored_state(0) == stepped.stored_state(0)));
    overlapped.remove(0);
    stepped.remove(0);
    REQUIRE(overlapped.statistics().referenced_blocks == 0);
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

    REQUIRE(setup.add(0, new_request({3, 4, 5}, setup.descriptors()), lease).has_value());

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
    REQUIRE(setup.add(0, new_request(successors(1, 6), setup.descriptors()), lease).has_value());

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
    REQUIRE(setup.add(0, new_request({3}, setup.descriptors()), lease).has_value());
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
        REQUIRE(setup->add(0, new_request({3}, setup->descriptors()), lease).has_value());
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
        REQUIRE(setup->add(0, new_request({10, 11, 12}, setup->descriptors()), lease).has_value());
        REQUIRE(setup->add(1, new_request({3}, setup->descriptors()), lease).has_value());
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

TEST_CASE("two requests that decode in the same steps each generate their own sequence") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({3}, setup.descriptors()), lease).has_value());
    REQUIRE(setup.add(2, new_request({20}, setup.descriptors()), lease).has_value());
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
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.descriptors()), lease).has_value());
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
    "a step that does not fit returns no_free_block, and the request completes in smaller steps and after "
    "another request ended"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t block_bytes = slab_bytes() / 4;
    test_store store(successor_descriptors(model_layouts::kv, false, block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt, block_bytes, slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.descriptors()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));
    REQUIRE(setup.add(1, new_request(successors(10, 16), setup.descriptors()), lease).has_value());
    REQUIRE((setup.generate(plan({1}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));

    const step_result_type eight_tokens = setup.step(plan({1}, {8}));
    REQUIRE(!eight_tokens.has_value());
    REQUIRE(eight_tokens.error().cause == block_manager::allocation_error::cause_type::no_free_block);
    REQUIRE((setup.generate(plan({1}, {4})) == token_lists_type{std::vector<std::int64_t>{}}));
    const step_result_type last_four_tokens = setup.step(plan({1}, {4}));
    REQUIRE(!last_four_tokens.has_value());
    REQUIRE(last_four_tokens.error().cause == block_manager::allocation_error::cause_type::no_free_block);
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
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .eviction = policy_without_eviction(),
        .last_page_digest = pulsarlm::testing::page_digest(1),
        .state = state_record{
            .token_count = 4,
            .rope_position = 4,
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
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.descriptors()), lease).has_value());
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
    REQUIRE(setup.add(0, new_request(successors(1, 6), setup.descriptors()), lease).has_value());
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
    REQUIRE(setup.add(0, new_request(successors(1, 4), setup.descriptors(), capacity_policy()), lease).has_value());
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
    REQUIRE(
        alone.add(0, new_request(successors(1, 4), alone.descriptors(), capacity_policy()), alone_lease).has_value()
    );
    for (std::uint32_t request_slot = 0; request_slot < 3; request_slot++) {
        REQUIRE(together
                    .add(
                        request_slot,
                        new_request(successors(1, 4), together.descriptors(), capacity_policy()),
                        together_lease
                    )
                    .has_value());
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
    REQUIRE(setup.add(0, new_request(successors(1, 3), setup.descriptors(), capacity_policy()), lease).has_value());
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
    REQUIRE(setup.add(0, new_request(successors(1, 4), setup.descriptors(), score_policy()), lease).has_value());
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
    REQUIRE((setup.stored_state(0) == last_state));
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
    REQUIRE(
        setup.add(0, new_request(successors(1, 8), setup.descriptors(), score_and_capacity_policy()), lease).has_value()
    );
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
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .eviction = score_and_capacity_policy(),
        .last_page_digest = make_page_digests(root_digest, successors(1, 16), page_size).back(),
        .state = second_cycle_end,
    };
    REQUIRE(setup.add(1, resumed, lease).has_value());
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
    REQUIRE(setup.add(0, new_request(successors(1, 3), setup.descriptors(), capacity_policy()), lease).has_value());
    REQUIRE(setup.add(1, new_request(successors(11, 3), setup.descriptors(), capacity_policy()), lease).has_value());
    REQUIRE(setup.add(2, new_request({20}, setup.descriptors()), lease).has_value());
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
            for (std::size_t step = 0; step <= decoding_steps; step++) {
                const step_result_type result = setup.step(plan({0}, {1}));
                if (!result.has_value()) {
                    return;
                }
                generated[thread].push_back(result->generated_tokens[0].at(0));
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
    REQUIRE(setup.add(0, new_request(successors(1, 8), setup.descriptors(), window_policy_without_eviction()), lease)
                .has_value());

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
    REQUIRE(
        setup.add(0, new_request(successors(1, 4), setup.descriptors(), window_capacity_policy()), lease).has_value()
    );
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
    REQUIRE(setup.add(0, new_request(successors(1, 8), setup.descriptors(), window_policy_without_eviction()), lease)
                .has_value());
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

    require_resumed_request_follows(setup, recording, resumed_lease, state, window_policy_without_eviction(), 17, 6);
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
    REQUIRE(setup.add(0, new_request(successors(1, 16), setup.descriptors(), sink_gap_policy()), lease).has_value());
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
            window_policy_without_eviction()
        );
    }
    SECTION("with drafts that the request rejects") {
        require_overlapping_steps_follow_single_steps(
            model_layouts::kv_and_sliding_window,
            disagreeing_draft_step,
            window_policy_without_eviction()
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
        REQUIRE(setup->add(0, new_request(successors(10, 6), setup->descriptors()), lease).has_value());
        REQUIRE(setup->add(1, new_request({3}, setup->descriptors()), lease).has_value());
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

}  // namespace pulsarlm::core::testing
