#include "pulsarlm/core/scheduler.hpp"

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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

using pulsarlm::testing::forwarding_block_store;
using pulsarlm::testing::memory_block_store;
using pulsarlm::testing::rethrow;

using request_result_type = std::expected<request_end, request_error>;
/*!
 * @brief The position of a call among the calls of every request of an engine, and the tokens and the statistics of
 * one call of on_step.
 */
using step_call_type = std::tuple<std::uint64_t, std::vector<std::int64_t>, step_statistics>;
/*!
 * @brief The position of a call among the calls of every request of an engine, and the result and the statistics of
 * one call of on_end.
 */
using end_call_type = std::tuple<std::uint64_t, request_result_type, request_statistics>;
using call_type = std::variant<step_call_type, end_call_type>;
/*!
 * @brief The computed_token_count, the drafted_token_count and the accepted_draft_count of one step_statistics.
 */
using step_counts_type = std::tuple<std::size_t, std::size_t, std::size_t>;

constexpr digest test_engine_digest{.hi = 3, .lo = 5};
constexpr std::chrono::seconds call_timeout(60);

/*!
 * @brief The calls of request_callbacks for one request, which the thread of the scheduler adds and the thread of the
 * test reads.
 */
class request_recording {
  public:
    request_recording()
    : mutex(),
      change(),
      calls() {}

    void add(call_type&& call) {
        {
            const std::lock_guard<std::mutex> lock(this->mutex);
            this->calls.push_back(std::move(call));
        }
        this->change.notify_all();
    }

    /*!
     * @brief Waits until done returns true for the calls so far, for at most call_timeout.
     * @return Whether done returned true.
     */
    template <typename predicate_type> bool wait_until(predicate_type done) {
        std::unique_lock<std::mutex> lock(this->mutex);
        return this->change.wait_for(lock, call_timeout, [this, &done] { return done(this->calls); });
    }

    std::vector<call_type> recorded_calls() {
        const std::lock_guard<std::mutex> lock(this->mutex);
        return this->calls;
    }

  private:
    std::mutex mutex;
    std::condition_variable change;
    std::vector<call_type> calls;
};

class recording_callbacks final : public request_callbacks {
  public:
    recording_callbacks(request_recording& recording, std::atomic<std::uint64_t>& call_sequence)
    : recording(recording),
      call_sequence(call_sequence) {}

    void on_step(std::span<const std::int64_t> tokens, const step_statistics& statistics) noexcept override {
        this->recording.add(
            step_call_type(this->call_sequence++, std::vector<std::int64_t>(tokens.begin(), tokens.end()), statistics)
        );
    }

    void on_end(request_result_type result, const request_statistics& statistics) noexcept override {
        this->recording.add(end_call_type(this->call_sequence++, std::move(result), statistics));
    }

  private:
    request_recording& recording;
    std::atomic<std::uint64_t>& call_sequence;
};

bool is_end_call(const call_type& call) {
    return std::holds_alternative<end_call_type>(call);
}

bool has_end_call(const std::vector<call_type>& calls) {
    return std::ranges::any_of(calls, is_end_call);
}

std::vector<step_call_type> step_calls(std::span<const call_type> calls) {
    std::vector<step_call_type> steps;
    for (const call_type& call : calls) {
        if (const step_call_type* step = std::get_if<step_call_type>(&call)) {
            steps.push_back(*step);
        }
    }
    return steps;
}

std::vector<std::vector<std::int64_t>> step_tokens(std::span<const call_type> calls) {
    std::vector<std::vector<std::int64_t>> tokens;
    for (const step_call_type& step : step_calls(calls)) {
        tokens.push_back(std::get<1>(step));
    }
    return tokens;
}

std::vector<std::int64_t> delivered_tokens(std::span<const call_type> calls) {
    std::vector<std::int64_t> tokens;
    for (const std::vector<std::int64_t>& step : step_tokens(calls)) {
        tokens.insert(tokens.end(), step.begin(), step.end());
    }
    return tokens;
}

std::vector<step_counts_type> step_counts(std::span<const call_type> calls) {
    std::vector<step_counts_type> counts;
    for (const step_call_type& step : step_calls(calls)) {
        const step_statistics& statistics = std::get<2>(step);
        counts.emplace_back(
            statistics.computed_token_count,
            statistics.drafted_token_count,
            statistics.accepted_draft_count
        );
    }
    return counts;
}

/*!
 * @pre The last call of calls is a call of on_end.
 */
request_result_type end_result(std::span<const call_type> calls) {
    return std::get<1>(std::get<end_call_type>(calls.back()));
}

/*!
 * @pre The last call of calls is a call of on_end.
 */
request_statistics end_statistics(std::span<const call_type> calls) {
    return std::get<2>(std::get<end_call_type>(calls.back()));
}

void require_single_end_last(std::span<const call_type> calls) {
    REQUIRE(!calls.empty());
    REQUIRE(is_end_call(calls.back()));
    REQUIRE(std::ranges::count_if(calls, is_end_call) == 1);
}

/*!
 * @return The tokens of each call of on_step in calls, as text.
 */
std::string formatted_step_tokens(std::span<const call_type> calls) {
    std::ostringstream steps;
    for (const std::vector<std::int64_t>& tokens : step_tokens(calls)) {
        steps << "[";
        for (const std::int64_t token : tokens) {
            steps << " " << token;
        }
        steps << " ]";
    }
    return steps.str();
}

/*!
 * @return The computed, drafted and accepted token counts of each call of on_step in calls, as text.
 */
std::string formatted_step_counts(std::span<const call_type> calls) {
    std::ostringstream counts;
    for (const auto& [computed, drafted, accepted] : step_counts(calls)) {
        counts << "{" << computed << " " << drafted << " " << accepted << "}";
    }
    return counts.str();
}

/*!
 * @return The calls of the request of recording after its call of on_end, which is the last call and the only call
 * of on_end.
 */
std::vector<call_type> finished(request_recording& recording) {
    const bool ended = recording.wait_until(has_end_call);
    const std::vector<call_type> calls = recording.recorded_calls();
    if (!ended) {
        FAIL("no call of on_end after the calls of on_step with the tokens " << formatted_step_tokens(calls));
    }
    require_single_end_last(calls);
    return calls;
}

void require_request_end(
    std::span<const call_type> calls,
    const digest& last_page_digest,
    std::size_t tail_token_count
) {
    const request_result_type result = end_result(calls);
    REQUIRE(result.has_value());
    REQUIRE((result->last_page_digest == last_page_digest));
    REQUIRE(result->tail_token_count == tail_token_count);
}

void require_request_error(std::span<const call_type> calls, request_error error) {
    const request_result_type result = end_result(calls);
    REQUIRE(!result.has_value());
    REQUIRE(result.error() == error);
}

/*!
 * @brief Requires that a request that never ran a step ended with error and with the statistics of a request that
 * computed nothing.
 */
void require_error_without_step(std::span<const call_type> calls, request_error error, std::size_t token_count) {
    REQUIRE(calls.size() == 1);
    require_request_error(calls, error);
    const request_statistics statistics = end_statistics(calls);
    REQUIRE(statistics.total_token_count == token_count);
    REQUIRE(statistics.cached_token_count == 0);
    REQUIRE(statistics.hot_token_count == 0);
    REQUIRE(statistics.drafted_token_count == 0);
    REQUIRE(statistics.accepted_draft_count == 0);
    REQUIRE(statistics.preemption_count == 0);
    REQUIRE(statistics.recomputed_token_count == 0);
}

/*!
 * @return The digest of page page_index of history, with the page chain from root_digest.
 */
digest history_page_digest(const digest& root_digest, std::span<const std::int64_t> history, std::size_t page_index) {
    const std::vector<digest> page_digests = make_page_digests(root_digest, history, page_size);
    REQUIRE(page_index < page_digests.size());
    return page_digests[page_index];
}

/*!
 * @brief Switches that the thread of the test sets and the thread of the store reads.
 */
class store_switches {
  public:
    std::atomic<bool> holds_find_state;
    std::atomic<bool> fails_find_state;
    std::atomic<bool> fails_write_state;

    store_switches()
    : holds_find_state(false),
      fails_find_state(false),
      fails_write_state(false) {}
};

/*!
 * @brief A forwarding store whose find_state waits while switches.holds_find_state is true, and whose find_state and
 * write_state complete with the cause store_error while switches.fails_find_state and switches.fails_write_state are
 * true. A find_state that fails completes with store_error also when its cancellation is requested.
 */
class switched_block_store final : public forwarding_block_store {
  public:
    switched_block_store(block_store& target, const store_switches& switches)
    : forwarding_block_store(target),
      switches(switches) {}

    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) override {
        while (this->switches.holds_find_state.load() && !cancellation.stop_requested()) {
            co_await yield();
        }
        if (this->switches.fails_find_state.load()) {
            co_return std::unexpected(
                block_store_io_error{.cause = block_store_io_error::cause_type::store_error, .keys = {}}
            );
        }
        if (cancellation.stop_requested()) {
            co_return std::unexpected(
                block_store_io_error{.cause = block_store_io_error::cause_type::cancelled, .keys = {}}
            );
        }
        co_return co_await forwarding_block_store::find_state(finder, page_digests, std::move(cancellation));
    }

    task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    ) override {
        if (this->switches.fails_write_state.load()) {
            co_return std::unexpected(
                block_store_io_error{.cause = block_store_io_error::cause_type::store_error, .keys = {}}
            );
        }
        co_return co_await forwarding_block_store::write_state(
            writer,
            last_page_digest,
            std::move(record),
            block_keys,
            std::move(cancellation)
        );
    }

  private:
    const store_switches& switches;
};

/*!
 * @brief The engine store of a test, which is a threaded store over a host store over a switched_block_store over
 * memory_block_store.
 */
class test_engine_store {
  public:
    store_switches switches;
    memory_block_store back;
    threaded_block_store store;

    explicit test_engine_store(std::span<const block_descriptor> descriptors)
    : switches(),
      back(),
      store(
          std::make_unique<host_block_store>(
              descriptors,
              4 * host_slab_bytes(),
              std::make_unique<switched_block_store>(this->back, this->switches)
          )
      ) {}
};

task<void> write_record(block_store& store, digest last_page_digest, std::vector<std::byte> record, bool& written) {
    const block_store::lease writer = store.open_lease();
    const std::expected<void, block_store::block_store_io_error> stored = co_await store.write_state(
        writer,
        last_page_digest,
        std::move(record),
        std::span<const block_key>(),
        std::stop_token{}
    );
    written = stored.has_value();
    event_loop::current()->stop();
}

/*!
 * @brief Stores record under last_page_digest in store as a state that names no block.
 */
void store_record(block_store& store, const digest& last_page_digest, std::vector<std::byte> record) {
    event_loop loop;
    bool written = false;
    loop.spawn(write_record(store, last_page_digest, std::move(record), written));
    rethrow(loop.run());
    REQUIRE(written);
}

struct test_engine_params {
    engine_shape shape;
    std::move_only_function<model_modules()> make_modules;
    std::size_t block_capacity_bytes;
    std::vector<std::int64_t> stop_tokens;
    std::size_t max_unfinished_steps;
};

engine_shape scheduler_shape(std::size_t max_decode_tokens, std::size_t max_running_requests) {
    engine_shape shape = shard_shape();
    shape.max_decode_tokens = max_decode_tokens;
    shape.max_running_requests = max_running_requests;
    return shape;
}

/*!
 * @brief An engine with the successor model and a successor draft model of draft_step, whose decoding requests take 2
 * input tokens.
 */
test_engine_params draft_engine_params(std::int64_t draft_step) {
    return test_engine_params{
        .shape = scheduler_shape(2, 3),
        .make_modules = successor_modules(model_layouts::kv, draft_step, successor_block_bytes),
        .block_capacity_bytes = slab_bytes(),
        .stop_tokens = {},
        .max_unfinished_steps = 2,
    };
}

std::vector<block_descriptor> draft_engine_descriptors() {
    return successor_descriptors(model_layouts::kv, true, successor_block_bytes);
}

/*!
 * @brief An engine with the successor model and without a draft model, whose decoding requests take 1 input token.
 */
test_engine_params plain_engine_params() {
    return test_engine_params{
        .shape = scheduler_shape(1, 3),
        .make_modules = successor_modules(model_layouts::kv, std::nullopt, successor_block_bytes),
        .block_capacity_bytes = slab_bytes(),
        .stop_tokens = {},
        .max_unfinished_steps = 2,
    };
}

std::vector<block_descriptor> plain_engine_descriptors() {
    return successor_descriptors(model_layouts::kv, false, successor_block_bytes);
}

std::size_t small_block_bytes() {
    return slab_bytes() / 4;
}

/*!
 * @brief An engine like plain_engine_params() whose GPU has room for the blocks of 4 pages, which contain 16 tokens.
 */
test_engine_params small_engine_params() {
    return test_engine_params{
        .shape = scheduler_shape(1, 3),
        .make_modules = successor_modules(model_layouts::kv, std::nullopt, small_block_bytes()),
        .block_capacity_bytes = slab_bytes(),
        .stop_tokens = {},
        .max_unfinished_steps = 2,
    };
}

std::vector<block_descriptor> small_engine_descriptors() {
    return successor_descriptors(model_layouts::kv, false, small_block_bytes());
}

/*!
 * @brief One shard on the GPU of the test and a scheduler over the shard, with a recording of every request that
 * submit accepted.
 */
class test_engine {
  public:
    test_engine(block_store& store, test_engine_params&& params)
    : store(store),
      call_sequence(0),
      recordings(),
      engine_shard(
          device,
          std::move(params.make_modules),
          communicator(),
          params.shape,
          params.stop_tokens,
          params.block_capacity_bytes,
          store,
          single_attempt()
      ),
      tested() {
        this->tested.emplace(
            std::span<shard>(&this->engine_shard, 1),
            store,
            params.shape,
            test_engine_digest,
            params.stop_tokens,
            static_cast<std::size_t>(vocabulary),
            params.max_unfinished_steps,
            single_attempt()
        );
    }

    /*!
     * @return The recording of the request. Nothing records a request that submit did not accept.
     */
    request_recording& submit(submit_params params, std::stop_token cancellation = {}) {
        request_recording& recording = this->recordings.emplace_back();
        try {
            this->tested->submit(
                std::move(params),
                std::make_unique<recording_callbacks>(recording, this->call_sequence),
                std::move(cancellation)
            );
        } catch (...) {
            this->recordings.pop_back();
            throw;
        }
        return recording;
    }

    /*!
     * @return The calls of the request once the request ended.
     */
    std::vector<call_type> run(submit_params params) {
        return finished(this->submit(std::move(params)));
    }

    /*!
     * @brief Waits until every request ended, stops the scheduler, and requires that every request received one call of
     * on_end as its last call and that the store has no open lease.
     */
    void stop() {
        for (request_recording& recording : this->recordings) {
            REQUIRE(recording.wait_until(has_end_call));
        }
        this->tested.reset();
        for (request_recording& recording : this->recordings) {
            require_single_end_last(recording.recorded_calls());
        }
        REQUIRE(this->store.statistics().open_leases == 0);
    }

  private:
    block_store& store;
    std::atomic<std::uint64_t> call_sequence;
    std::deque<request_recording> recordings;
    shard engine_shard;
    std::optional<scheduler> tested;
};

submit_params make_submit_params(
    std::vector<std::int64_t> tokens,
    std::optional<std::size_t> max_tokens,
    const eviction_policy& eviction = policy_without_eviction()
) {
    return submit_params{
        .initial_digest = std::nullopt,
        .tokens = std::move(tokens),
        .sampling = greedy_sampling(),
        .max_tokens = max_tokens,
        .eviction = eviction,
    };
}

submit_params make_follow_up_params(
    const digest& initial_digest,
    std::vector<std::int64_t> tokens,
    std::optional<std::size_t> max_tokens,
    const eviction_policy& eviction = policy_without_eviction()
) {
    submit_params params = make_submit_params(std::move(tokens), max_tokens, eviction);
    params.initial_digest = initial_digest;
    return params;
}

std::vector<std::int64_t> concatenated(std::vector<std::int64_t> first, std::span<const std::int64_t> second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

/*!
 * @brief A policy that evicts by score, with cycles of 2 pages whose mass window spans the whole cycle, so that no
 * page is hot for a later request.
 */
eviction_policy score_cycle_policy() {
    return eviction_policy{
        .n_sink = 4,
        .n_working = 8,
        .cycle_tokens = 8,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.25,
        .eviction_warmup = 1,
        .attention_mass_decay = 0.25,
    };
}

layout_state
page_layout_state(std::uint32_t layout_id, std::vector<digest> page_digests, std::vector<std::int32_t> rope_positions) {
    return layout_state{
        .layout_id = layout_id,
        .page_digests = std::move(page_digests),
        .rope_positions = std::move(rope_positions),
        .eviction = std::nullopt,
    };
}

/*!
 * @return An eviction state of one block and one query head.
 */
eviction_state one_block_eviction_state() {
    return eviction_state{
        .mass_sums = {1.0F},
        .mass_norms = {1.0F},
        .density_count = 1,
        .density_means = {0.5},
        .density_m2s = {0.0},
        .score_count = 0,
        .score_mean = 0.0,
        .score_m2 = 0.0,
    };
}

/*!
 * @brief The modules of an engine with page_mass_model, decoding requests of 2 input tokens, and the successor draft
 * model that drafts the successor of its input token.
 */
std::move_only_function<model_modules()>
page_mass_draft_modules(const at::Tensor& page_masses, const at::Tensor& page_norms) {
    return [page_masses, page_norms]() {
        return model_modules{
            .model = std::make_unique<page_mass_model>(page_masses, page_norms, page_size, 2),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = std::make_unique<successor_draft_model>(agreeing_draft_step),
        };
    };
}

/*!
 * @brief Runs the tokens 1 to 9 under policy with the stop token 12 in an engine of make_params(), whose decoding steps
 * have 2 input tokens, and requires the steps [], [10] and [11 12], which compute 8, 1 and 2 tokens. Without the stop
 * token, a further step of the request would compute the tokens 12 and 13 across the page end after 12 tokens. Then
 * requires that a follow-up from the request_end and a request with the whole history on a fresh engine deliver the
 * same tokens.
 */
template <typename make_params_type>
void require_stop_token_before_page_end(const eviction_policy& policy, const make_params_type& make_params) {
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, make_params());
    const digest root_digest = make_root_digest(test_engine_digest, policy);

    const std::vector<call_type> first = engine.run(make_submit_params(successors(1, 9), std::nullopt, policy));
    INFO("the calls of on_step have the tokens " << formatted_step_tokens(first));
    REQUIRE((step_tokens(first) == std::vector<std::vector<std::int64_t>>{{}, {10}, {11, 12}}));
    REQUIRE((step_counts(first) == std::vector<step_counts_type>{{8, 0, 0}, {1, 0, 0}, {2, 1, 1}}));
    const digest last_page_digest = history_page_digest(root_digest, successors(1, 11), 1);
    require_request_end(first, last_page_digest, 4);
    REQUIRE(end_statistics(first).total_token_count == 12);

    const std::vector<std::int64_t> new_tokens{20, 21};
    const std::vector<call_type> follow_up = engine.run(
        make_follow_up_params(last_page_digest, concatenated(successors(9, 4), new_tokens), 3, policy)
    );
    test_engine_store fresh_store(draft_engine_descriptors());
    test_engine fresh(fresh_store.store, make_params());
    const std::vector<call_type> whole = fresh.run(
        make_submit_params(concatenated(successors(1, 12), new_tokens), 3, policy)
    );

    REQUIRE(end_result(follow_up).has_value());
    REQUIRE(end_result(whole).has_value());
    REQUIRE((delivered_tokens(whole) == successors(22, 3)));
    REQUIRE((delivered_tokens(follow_up) == delivered_tokens(whole)));
    engine.stop();
    fresh.stop();
}

/*!
 * @brief The tokens, the end and the total token count of each request of a workload of three requests, in the order
 * of submission.
 */
using workload_result_type = std::vector<std::tuple<std::vector<std::int64_t>, request_result_type, std::size_t>>;

/*!
 * @brief Runs three requests with prefill chunks of several sizes at the same time in an engine with drafts that the
 * model rejects and with max_unfinished_steps steps whose output the scheduler has not applied.
 */
workload_result_type run_workload(std::size_t max_unfinished_steps) {
    test_engine_store store(draft_engine_descriptors());
    test_engine_params params = draft_engine_params(disagreeing_draft_step);
    params.max_unfinished_steps = max_unfinished_steps;
    test_engine engine(store.store, std::move(params));
    std::vector<request_recording*> recordings{
        &engine.submit(make_submit_params(successors(1, 3), 5)),
        &engine.submit(make_submit_params(successors(10, 10), 4)),
        &engine.submit(make_submit_params(successors(20, 9), 6)),
    };
    workload_result_type results;
    for (request_recording* recording : recordings) {
        const std::vector<call_type> calls = finished(*recording);
        results.emplace_back(delivered_tokens(calls), end_result(calls), end_statistics(calls).total_token_count);
    }
    engine.stop();
    return results;
}

}  // namespace

TEST_CASE(
    "a request delivers the successors of its tokens up to max_tokens, with the statistics of each step, and ends at "
    "its latest complete page"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 5));

    REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}, {8, 9}, {10, 11}}));
    REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}, {2, 1, 1}, {2, 1, 1}}));
    std::chrono::steady_clock::duration step_duration_sum(0);
    for (const step_call_type& step : step_calls(calls)) {
        REQUIRE(std::get<2>(step).step_duration > std::chrono::steady_clock::duration::zero());
        step_duration_sum += std::get<2>(step).step_duration;
    }
    require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 10), 1), 3);
    const request_statistics statistics = end_statistics(calls);
    REQUIRE(statistics.total_token_count == 11);
    REQUIRE(statistics.cached_token_count == 0);
    REQUIRE(statistics.hot_token_count == 0);
    REQUIRE(statistics.drafted_token_count == 2);
    REQUIRE(statistics.accepted_draft_count == 2);
    REQUIRE(statistics.step_duration == step_duration_sum);
    REQUIRE(statistics.preemption_count == 0);
    REQUIRE(statistics.recomputed_token_count == 0);
    engine.stop();
}

TEST_CASE("a request whose drafts the model rejects generates one token in each step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(disagreeing_draft_step));

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 3));

    REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}, {8}, {9}}));
    REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}, {1, 1, 0}, {1, 0, 0}}));
    require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 8), 1), 1);
    const request_statistics statistics = end_statistics(calls);
    REQUIRE(statistics.total_token_count == 9);
    REQUIRE(statistics.drafted_token_count == 1);
    REQUIRE(statistics.accepted_draft_count == 0);
    engine.stop();
}

TEST_CASE("a stop token ends the request, and the request delivers the stop token and no later token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine_params params = draft_engine_params(agreeing_draft_step);

    SECTION("a stop token that the prefill chunk generates") {
        params.stop_tokens = {7};
        test_engine engine(store.store, std::move(params));

        const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), std::nullopt));
        INFO("the calls of on_step have the tokens " << formatted_step_tokens(calls));
        INFO("the calls of on_step have the counts " << formatted_step_counts(calls));

        REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}}));
        require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 6), 0), 3);
        REQUIRE(end_statistics(calls).total_token_count == 7);
        engine.stop();
    }
    SECTION("a stop token that a decoding step generates as its last token") {
        params.stop_tokens = {11};
        test_engine engine(store.store, std::move(params));

        const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), std::nullopt));
        INFO("the calls of on_step have the tokens " << formatted_step_tokens(calls));
        INFO("the calls of on_step have the counts " << formatted_step_counts(calls));

        REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}, {8, 9}, {10, 11}}));
        REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}, {2, 1, 1}, {2, 1, 1}}));
        require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 10), 1), 3);
        REQUIRE(end_statistics(calls).total_token_count == 11);
        engine.stop();
    }
    SECTION("a max_tokens above the largest max_generated_tokens of a shard, which runs like no max_tokens") {
        params.stop_tokens = {11};
        test_engine engine(store.store, std::move(params));

        const std::vector<call_type> calls = engine.run(
            make_submit_params(successors(1, 6), std::numeric_limits<std::size_t>::max())
        );
        INFO("the calls of on_step have the tokens " << formatted_step_tokens(calls));
        INFO("the calls of on_step have the counts " << formatted_step_counts(calls));

        REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}, {8, 9}, {10, 11}}));
        REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}, {2, 1, 1}, {2, 1, 1}}));
        require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 10), 1), 3);
        REQUIRE(end_statistics(calls).total_token_count == 11);
        engine.stop();
    }
    SECTION("a stop token that a decoding step accepts as a draft token, which the step does not compute") {
        params.stop_tokens = {10};
        test_engine engine(store.store, std::move(params));

        const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), std::nullopt));
        INFO("the calls of on_step have the tokens " << formatted_step_tokens(calls));
        INFO("the calls of on_step have the counts " << formatted_step_counts(calls));

        REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{7}, {8, 9}, {10}}));
        REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}, {2, 1, 1}, {1, 1, 0}}));
        require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 9), 1), 2);
        const request_statistics statistics = end_statistics(calls);
        REQUIRE(statistics.drafted_token_count == 2);
        REQUIRE(statistics.accepted_draft_count == 1);
        REQUIRE(statistics.total_token_count == 10);
        engine.stop();
    }
}

TEST_CASE("a request with max_tokens 0 computes its tokens and delivers no token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 0));

    REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{}}));
    REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{6, 0, 0}}));
    require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 6), 0), 2);
    REQUIRE(end_statistics(calls).total_token_count == 6);
    engine.stop();
}

TEST_CASE("a request without max_tokens generates until its next input token would be at the context window") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), std::nullopt));

    REQUIRE((delivered_tokens(calls) == successors(7, 27)));
    require_request_end(calls, history_page_digest(test_engine_digest, successors(1, 32), 7), 1);
    REQUIRE(end_statistics(calls).total_token_count == 33);
    engine.stop();
}

TEST_CASE("with one request slot, the requests start in the order of their submission and each delivers its tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine_params params = plain_engine_params();
    params.shape.max_running_requests = 1;
    test_engine engine(store.store, std::move(params));

    request_recording& first = engine.submit(make_submit_params(successors(1, 3), 3));
    request_recording& second = engine.submit(make_submit_params(successors(10, 5), 2));
    request_recording& third = engine.submit(make_submit_params(successors(20, 2), 4));
    const std::vector<call_type> first_calls = finished(first);
    const std::vector<call_type> second_calls = finished(second);
    const std::vector<call_type> third_calls = finished(third);

    REQUIRE((delivered_tokens(first_calls) == successors(4, 3)));
    REQUIRE((delivered_tokens(second_calls) == successors(15, 2)));
    REQUIRE((delivered_tokens(third_calls) == successors(22, 4)));
    for (const std::vector<call_type>* calls : {&first_calls, &second_calls, &third_calls}) {
        REQUIRE(end_result(*calls).has_value());
        REQUIRE(step_calls(*calls).size() >= 2);
    }
    REQUIRE(std::get<0>(step_calls(first_calls).back()) < std::get<0>(step_calls(second_calls).front()));
    REQUIRE(std::get<0>(step_calls(second_calls).back()) < std::get<0>(step_calls(third_calls).front()));
    engine.stop();
}

TEST_CASE("more requests than request slots all deliver their tokens and end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));
    const std::vector<std::tuple<std::vector<std::int64_t>, std::size_t, std::vector<std::int64_t>>> requests{
        {successors(1, 3), 4, successors(4, 4)},
        {successors(10, 10), 3, successors(20, 3)},
        {successors(5, 13), 5, successors(18, 5)},
        {successors(30, 1), 2, successors(31, 2)},
        {successors(2, 7), 6, successors(9, 6)},
    };

    std::vector<request_recording*> recordings;
    for (const auto& request : requests) {
        recordings.push_back(&engine.submit(make_submit_params(std::get<0>(request), std::get<1>(request))));
    }

    for (std::size_t i = 0; i < requests.size(); i++) {
        INFO("request " << i);
        const std::vector<call_type> calls = finished(*recordings[i]);
        REQUIRE((delivered_tokens(calls) == std::get<2>(requests[i])));
        REQUIRE(end_result(calls).has_value());
        REQUIRE(end_statistics(calls).total_token_count == std::get<0>(requests[i]).size() + std::get<1>(requests[i]));
    }
    engine.stop();
}

TEST_CASE("a request whose cancellation is requested while it waits ends at once with cancelled") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine_params params = plain_engine_params();
    params.shape.max_running_requests = 1;
    test_engine engine(store.store, std::move(params));
    store.switches.holds_find_state = true;

    request_recording& running = engine.submit(make_submit_params(successors(1, 6), 2));
    std::stop_source cancellation;
    request_recording& waiting = engine.submit(make_submit_params(successors(10, 3), 2), cancellation.get_token());
    cancellation.request_stop();

    require_error_without_step(finished(waiting), request_error::cancelled, 3);
    REQUIRE(running.recorded_calls().empty());
    store.switches.holds_find_state = false;
    const std::vector<call_type> running_calls = finished(running);
    REQUIRE((delivered_tokens(running_calls) == successors(7, 2)));
    REQUIRE(end_result(running_calls).has_value());
    engine.stop();
}

TEST_CASE("a request whose cancellation was requested before submit ends with cancelled") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    std::stop_source cancellation;
    cancellation.request_stop();

    request_recording& cancelled = engine.submit(make_submit_params(successors(1, 6), 2), cancellation.get_token());

    require_error_without_step(finished(cancelled), request_error::cancelled, 6);
    const std::vector<call_type> later = engine.run(make_submit_params(successors(1, 6), 2));
    REQUIRE((delivered_tokens(later) == successors(7, 2)));
    engine.stop();
}

TEST_CASE("a request whose cancellation is requested while it starts ends with cancelled and frees its request slot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine_params params = plain_engine_params();
    params.shape.max_running_requests = 1;
    test_engine engine(store.store, std::move(params));
    store.switches.holds_find_state = true;
    std::stop_source cancellation;

    request_recording& starting = engine.submit(make_submit_params(successors(1, 6), 2), cancellation.get_token());
    cancellation.request_stop();

    require_error_without_step(finished(starting), request_error::cancelled, 6);
    store.switches.holds_find_state = false;
    const std::vector<call_type> later = engine.run(make_submit_params(successors(1, 6), 2));
    REQUIRE((delivered_tokens(later) == successors(7, 2)));
    REQUIRE(end_statistics(later).cached_token_count == 0);
    engine.stop();
}

TEST_CASE("a request whose cancellation is requested while it runs ends with cancelled after a prefix of its tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    std::stop_source cancellation;

    request_recording& running = engine.submit(
        make_submit_params(successors(1, 4), std::nullopt, capacity_policy()),
        cancellation.get_token()
    );
    const auto delivered_three_tokens = [](const std::vector<call_type>& calls) {
        return delivered_tokens(calls).size() >= 3;
    };
    REQUIRE(running.wait_until(delivered_three_tokens));
    cancellation.request_stop();

    const std::vector<call_type> calls = finished(running);
    require_request_error(calls, request_error::cancelled);
    const std::vector<std::int64_t> tokens = delivered_tokens(calls);
    REQUIRE((tokens == successors(5, tokens.size())));
    REQUIRE(end_statistics(calls).total_token_count == 4 + tokens.size());
    const std::vector<call_type> later = engine.run(make_submit_params(successors(1, 6), 2));
    REQUIRE((delivered_tokens(later) == successors(7, 2)));
    engine.stop();
}

TEST_CASE(
    "a request that continues the history of an earlier request from its request_end delivers the tokens of a "
    "request with the whole history"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));
    test_engine_store reference_store(draft_engine_descriptors());
    test_engine reference(reference_store.store, draft_engine_params(agreeing_draft_step));
    const std::vector<std::int64_t> first_history = successors(1, 11);
    const std::vector<std::int64_t> new_tokens{20, 21};
    const std::vector<std::int64_t> whole_history = concatenated(first_history, new_tokens);
    const std::vector<std::int64_t> expected_tokens = successors(22, 4);
    const digest expected_last_page_digest = history_page_digest(
        test_engine_digest,
        concatenated(whole_history, successors(22, 3)),
        3
    );

    const std::vector<call_type> first = engine.run(make_submit_params(successors(1, 6), 5));
    REQUIRE((delivered_tokens(first) == successors(7, 5)));
    const digest first_last_page_digest = history_page_digest(test_engine_digest, successors(1, 10), 1);
    require_request_end(first, first_last_page_digest, 3);

    const std::vector<call_type> follow_up = engine.run(
        make_follow_up_params(first_last_page_digest, concatenated(successors(9, 3), new_tokens), 4)
    );
    const std::vector<call_type> reference_calls = reference.run(make_submit_params(whole_history, 4));
    const std::vector<call_type> whole = engine.run(make_submit_params(whole_history, 4));

    REQUIRE((delivered_tokens(reference_calls) == expected_tokens));
    require_request_end(reference_calls, expected_last_page_digest, 1);
    REQUIRE(end_statistics(reference_calls).cached_token_count == 0);

    REQUIRE((delivered_tokens(follow_up) == expected_tokens));
    require_request_end(follow_up, expected_last_page_digest, 1);
    const request_statistics follow_up_statistics = end_statistics(follow_up);
    REQUIRE(follow_up_statistics.total_token_count == 9);
    REQUIRE(follow_up_statistics.cached_token_count == 0);
    REQUIRE(follow_up_statistics.hot_token_count == 0);

    REQUIRE((delivered_tokens(whole) == expected_tokens));
    require_request_end(whole, expected_last_page_digest, 1);
    const request_statistics whole_statistics = end_statistics(whole);
    REQUIRE(whole_statistics.total_token_count == 17);
    REQUIRE(whole_statistics.cached_token_count == 12);
    REQUIRE(whole_statistics.hot_token_count == 4);
    engine.stop();
    reference.stop();
}

TEST_CASE("a request with the whole history starts from the state at a cycle end and from the state at a request end") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine writer(store.store, plain_engine_params());

    const std::vector<call_type> first = writer.run(
        make_submit_params(successors(1, 6), 10, cycle_policy_without_eviction())
    );
    REQUIRE((delivered_tokens(first) == successors(7, 10)));
    require_request_end(first, history_page_digest(test_engine_digest, successors(1, 15), 2), 4);
    writer.stop();

    test_engine reader(store.store, plain_engine_params());
    const std::vector<call_type> at_cycle_end = reader.run(
        make_submit_params(successors(1, 10), 1, cycle_policy_without_eviction())
    );
    const std::vector<call_type> at_request_end = reader.run(
        make_submit_params(successors(1, 13), 1, cycle_policy_without_eviction())
    );

    REQUIRE((delivered_tokens(at_cycle_end) == successors(11, 1)));
    REQUIRE(end_statistics(at_cycle_end).cached_token_count == 8);
    REQUIRE(end_statistics(at_cycle_end).hot_token_count == 0);
    require_request_end(at_cycle_end, history_page_digest(test_engine_digest, successors(1, 10), 1), 3);
    REQUIRE((delivered_tokens(at_request_end) == successors(14, 1)));
    REQUIRE(end_statistics(at_request_end).cached_token_count == 12);
    REQUIRE(end_statistics(at_request_end).hot_token_count == 0);
    reader.stop();
}

TEST_CASE("a request whose initial_digest has no stored state ends with missing_state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());

    const std::vector<call_type> calls = engine.run(make_follow_up_params(digest{.hi = 77, .lo = 78}, {1, 2}, 2));

    require_error_without_step(calls, request_error::missing_state, 2);
    engine.stop();
}

TEST_CASE("under a score policy, a request uses a stored state only when its tokens continue the tail tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor page_masses = make_page_table();
    const at::Tensor page_norms = make_page_table();
    set_page_masses(page_masses, page_norms, {});
    test_engine_store store(plain_engine_descriptors());
    test_engine_params params = plain_engine_params();
    params.make_modules = page_mass_modules(page_masses, page_norms, 1);
    test_engine engine(store.store, std::move(params));
    const eviction_policy policy = score_cycle_policy();
    const digest state_digest = history_page_digest(make_root_digest(test_engine_digest, policy), successors(1, 4), 0);

    const std::vector<call_type> first = engine.run(make_submit_params(successors(1, 6), 1, policy));
    REQUIRE((delivered_tokens(first) == successors(7, 1)));
    require_request_end(first, state_digest, 3);

    SECTION("a follow-up whose tokens differ from the tail tokens ends with missing_state") {
        const std::vector<call_type> calls = engine.run(make_follow_up_params(state_digest, {9, 9, 9}, 1, policy));

        require_error_without_step(calls, request_error::missing_state, 3);
    }
    SECTION("a follow-up whose tokens start with the tail tokens continues the history") {
        const std::vector<call_type> calls = engine.run(
            make_follow_up_params(state_digest, successors(5, 4), 2, policy)
        );

        REQUIRE((delivered_tokens(calls) == successors(9, 2)));
        REQUIRE(end_result(calls).has_value());
        REQUIRE(end_statistics(calls).cached_token_count == 0);
    }
    SECTION("a request with the whole history whose tokens differ from the tail tokens starts without a state") {
        const std::vector<call_type> calls = engine.run(make_submit_params({1, 2, 3, 4, 9, 9, 9}, 1, policy));

        REQUIRE((delivered_tokens(calls) == std::vector<std::int64_t>{10}));
        REQUIRE(end_result(calls).has_value());
        REQUIRE(end_statistics(calls).cached_token_count == 0);
        REQUIRE(end_statistics(calls).hot_token_count == 0);
    }
    SECTION("a request with the whole history whose tokens continue the tail tokens starts from the state") {
        const std::vector<call_type> calls = engine.run(make_submit_params({1, 2, 3, 4, 5, 6, 8}, 1, policy));

        REQUIRE((delivered_tokens(calls) == std::vector<std::int64_t>{9}));
        REQUIRE(end_result(calls).has_value());
        REQUIRE(end_statistics(calls).cached_token_count == 4);
        REQUIRE(end_statistics(calls).hot_token_count == 0);
    }
    engine.stop();
}

TEST_CASE(
    "a follow-up whose stored state and tokens reach the context window ends with context_exceeded, and one token "
    "fewer fits"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    const std::vector<call_type> first = engine.run(make_submit_params(successors(1, 6), 3));
    const digest last_page_digest = history_page_digest(test_engine_digest, successors(1, 8), 1);
    require_request_end(first, last_page_digest, 1);

    const std::vector<call_type> at_window = engine.run(make_follow_up_params(last_page_digest, successors(9, 24), 1));
    const std::vector<call_type> below_window = engine.run(
        make_follow_up_params(last_page_digest, successors(9, 23), 1)
    );

    require_error_without_step(at_window, request_error::context_exceeded, 24);
    REQUIRE((delivered_tokens(below_window) == successors(32, 1)));
    REQUIRE(end_result(below_window).has_value());
    engine.stop();
}

TEST_CASE("a stored record that is not a valid state for the shards ends the request with invalid_state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    const digest first_page_digest = history_page_digest(test_engine_digest, successors(1, 4), 0);
    const digest other_page_digest{.hi = 55, .lo = 56};
    std::vector<std::byte> record;
    SECTION("bytes that are not a state record") {
        record = pulsarlm::testing::record(9);
    }
    SECTION("a token count that is no multiple of the page size") {
        record = encode_state_record(
            state_record{
                .token_count = 5,
                .rope_position = 5,
                .tail_tokens = {},
                .layout_states = {
                    layout_state{.layout_id = 0, .page_digests = {}, .rope_positions = {}, .eviction = {}}
                },
            }
        );
    }
    SECTION("tail tokens of a whole page") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 4,
                .tail_tokens = {5, 6, 7, 8},
                .layout_states = {layout_state{
                    .layout_id = 0,
                    .page_digests = {first_page_digest},
                    .rope_positions = {0},
                    .eviction = std::nullopt,
                }},
            }
        );
    }
    SECTION("a layout that the shards do not have") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 4,
                .tail_tokens = {},
                .layout_states = {layout_state{
                    .layout_id = 7,
                    .page_digests = {first_page_digest},
                    .rope_positions = {0},
                    .eviction = std::nullopt,
                }},
            }
        );
    }
    SECTION("a RoPE position at the context window") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 32,
                .tail_tokens = {},
                .layout_states = {page_layout_state(0, {first_page_digest}, {0})},
            }
        );
    }
    SECTION("a layout id twice") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 4,
                .tail_tokens = {},
                .layout_states = {
                    page_layout_state(0, {first_page_digest}, {0}),
                    page_layout_state(0, {first_page_digest}, {0}),
                },
            }
        );
    }
    SECTION("a page digest twice in a layout") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 8,
                .tail_tokens = {},
                .layout_states = {page_layout_state(0, {first_page_digest, first_page_digest}, {0, 4})},
            }
        );
    }
    SECTION("RoPE positions that do not ascend") {
        record = encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 8,
                .tail_tokens = {},
                .layout_states = {page_layout_state(0, {first_page_digest, other_page_digest}, {4, 0})},
            }
        );
    }
    SECTION("an eviction state under a policy without an eviction_threshold") {
        layout_state layout = page_layout_state(0, {first_page_digest}, {0});
        layout.eviction = one_block_eviction_state();
        record = encode_state_record(
            state_record{.token_count = 4, .rope_position = 4, .tail_tokens = {}, .layout_states = {layout}}
        );
    }
    SECTION("no layout") {
        record = encode_state_record(
            state_record{.token_count = 4, .rope_position = 4, .tail_tokens = {}, .layout_states = {}}
        );
    }
    store_record(store.store, first_page_digest, record);
    store_record(store.store, digest{.hi = 77, .lo = 78}, record);
    test_engine engine(store.store, plain_engine_params());

    const std::vector<call_type> whole = engine.run(make_submit_params(successors(1, 6), 2));
    const std::vector<call_type> follow_up = engine.run(make_follow_up_params(digest{.hi = 77, .lo = 78}, {1, 2}, 2));

    require_error_without_step(whole, request_error::invalid_state, 6);
    require_error_without_step(follow_up, request_error::invalid_state, 2);
    engine.stop();
}

TEST_CASE("a failing store ends the request with store_error") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());

    SECTION("a find_state that fails") {
        store.switches.fails_find_state = true;

        const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 2));

        require_error_without_step(calls, request_error::store_error, 6);
    }
    SECTION("a write_state at the end of the request that fails") {
        store.switches.fails_write_state = true;

        const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 2));

        REQUIRE((delivered_tokens(calls) == successors(7, 2)));
        require_request_error(calls, request_error::store_error);
        REQUIRE(end_statistics(calls).total_token_count == 8);
    }
    store.switches.fails_find_state = false;
    store.switches.fails_write_state = false;
    const std::vector<call_type> later = engine.run(make_submit_params(successors(20, 2), 2));
    REQUIRE((delivered_tokens(later) == successors(22, 2)));
    REQUIRE(end_result(later).has_value());
    engine.stop();
}

TEST_CASE("a request starts at the hot pages that an earlier request left without a stored state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    store.switches.fails_write_state = true;
    const std::vector<call_type> unstored = engine.run(make_submit_params(successors(1, 12), 1));
    REQUIRE((delivered_tokens(unstored) == successors(13, 1)));
    require_request_error(unstored, request_error::store_error);
    store.switches.fails_write_state = false;

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 13), 1));

    REQUIRE((delivered_tokens(calls) == successors(14, 1)));
    REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{1, 0, 0}}));
    REQUIRE(end_result(calls).has_value());
    const request_statistics statistics = end_statistics(calls);
    REQUIRE(statistics.cached_token_count == 12);
    REQUIRE(statistics.hot_token_count == 12);
    engine.stop();
}

TEST_CASE("a request whose blocks alone do not fit the blocks of the GPU ends with oom") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(small_engine_descriptors());
    test_engine engine(store.store, small_engine_params());

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 20), 1));

    REQUIRE((step_tokens(calls) == std::vector<std::vector<std::int64_t>>{{}, {}}));
    REQUIRE((step_counts(calls) == std::vector<step_counts_type>{{8, 0, 0}, {8, 0, 0}}));
    require_request_error(calls, request_error::oom);
    REQUIRE(end_statistics(calls).total_token_count == 20);
    engine.stop();
}

TEST_CASE(
    "requests that together need more blocks than the GPU has sit out or are preempted, and each delivers its tokens"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(small_engine_descriptors());
    test_engine engine(store.store, small_engine_params());

    request_recording& first = engine.submit(make_submit_params(successors(1, 4), 12));
    request_recording& second = engine.submit(make_submit_params(successors(17, 4), 12));
    const std::vector<call_type> first_calls = finished(first);
    const std::vector<call_type> second_calls = finished(second);

    REQUIRE((delivered_tokens(first_calls) == successors(5, 12)));
    REQUIRE((delivered_tokens(second_calls) == successors(21, 12)));
    std::size_t preemptions = 0;
    for (const std::vector<call_type>* calls : {&first_calls, &second_calls}) {
        REQUIRE(end_result(*calls).has_value());
        const request_statistics statistics = end_statistics(*calls);
        REQUIRE(statistics.total_token_count == 16);
        REQUIRE(statistics.cached_token_count == 0);
        REQUIRE(statistics.hot_token_count == 0);
        REQUIRE((statistics.preemption_count == 0) == (statistics.recomputed_token_count == 0));
        preemptions += statistics.preemption_count;
    }
    REQUIRE(preemptions > 0);
    engine.stop();
}

TEST_CASE("one and two unfinished steps give the same tokens and ends") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const workload_result_type single = run_workload(1);
    const workload_result_type overlapped = run_workload(2);

    const std::vector<std::vector<std::int64_t>> expected_tokens{
        successors(4, 5),
        successors(20, 4),
        successors(29, 6)
    };
    REQUIRE(single.size() == 3);
    REQUIRE(overlapped.size() == 3);
    for (std::size_t i = 0; i < 3; i++) {
        INFO("request " << i);
        const auto& [single_tokens, single_end, single_total] = single[i];
        const auto& [overlapped_tokens, overlapped_end, overlapped_total] = overlapped[i];
        REQUIRE((single_tokens == expected_tokens[i]));
        REQUIRE((overlapped_tokens == expected_tokens[i]));
        REQUIRE(single_end.has_value());
        REQUIRE(overlapped_end.has_value());
        REQUIRE((single_end->last_page_digest == overlapped_end->last_page_digest));
        REQUIRE(single_end->tail_token_count == overlapped_end->tail_token_count);
        REQUIRE(single_total == overlapped_total);
    }
}

TEST_CASE("two requests with the same seed deliver the same tokens at a temperature above 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    submit_params params = make_submit_params(successors(1, 4), 8);
    params.sampling = sampling_params{.temperature = 100.0, .top_p = 1.0, .top_k = 0, .seed = 42};
    std::vector<std::vector<std::int64_t>> runs;
    for (std::size_t run = 0; run < 2; run++) {
        test_engine_store store(plain_engine_descriptors());
        test_engine engine(store.store, plain_engine_params());
        const std::vector<call_type> calls = engine.run(params);
        REQUIRE(end_result(calls).has_value());
        runs.push_back(delivered_tokens(calls));
        engine.stop();
    }

    REQUIRE(runs[0].size() == 8);
    REQUIRE((runs[0] == runs[1]));
    REQUIRE((runs[0] != successors(5, 8)));
}

TEST_CASE("a negative max_context_capacity stands for the context window of the engine") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    eviction_policy submitted_policy = capacity_policy();
    submitted_policy.max_context_capacity = -1;
    eviction_policy window_policy = capacity_policy();
    window_policy.max_context_capacity = 32;

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 3, submitted_policy));

    REQUIRE((delivered_tokens(calls) == successors(7, 3)));
    require_request_end(
        calls,
        history_page_digest(make_root_digest(test_engine_digest, window_policy), successors(1, 8), 1),
        1
    );
    engine.stop();
}

TEST_CASE("submit throws std::invalid_argument for params that the engine does not accept") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    const auto with_policy = [](const std::function<void(eviction_policy&)>& change) {
        eviction_policy policy = policy_without_eviction();
        change(policy);
        return make_submit_params(successors(1, 4), 2, policy);
    };
    const auto with_capacity_policy = [](const std::function<void(eviction_policy&)>& change) {
        eviction_policy policy = capacity_policy();
        change(policy);
        return make_submit_params(successors(1, 4), 2, policy);
    };
    const std::vector<std::pair<std::string, submit_params>> rejected{
        {"no token", make_submit_params({}, 2)},
        {"a negative token", make_submit_params({1, -1}, 2)},
        {"a token at vocab_size", make_submit_params({1, 32}, 2)},
        {"cycle_tokens 0", with_policy([](eviction_policy& policy) { policy.cycle_tokens = 0; })},
        {"cycle_tokens that are no multiple of the page size",
         with_policy([](eviction_policy& policy) { policy.cycle_tokens = 6; })},
        {"mass_tokens 0", with_policy([](eviction_policy& policy) { policy.mass_tokens = 0; })},
        {"mass_tokens above cycle_tokens", with_policy([](eviction_policy& policy) { policy.mass_tokens = 36; })},
        {"n_working below cycle_tokens", with_policy([](eviction_policy& policy) { policy.n_working = 16; })},
        {"an eviction_threshold below 0",
         with_policy([](eviction_policy& policy) { policy.eviction_threshold = -0.25; })},
        {"an eviction_threshold above 1",
         with_policy([](eviction_policy& policy) { policy.eviction_threshold = 1.25; })},
        {"an attention_mass_decay of 0",
         with_policy([](eviction_policy& policy) { policy.attention_mass_decay = 0.0; })},
        {"an attention_mass_decay above 1",
         with_policy([](eviction_policy& policy) { policy.attention_mass_decay = 1.5; })},
        {"a max_context_capacity below n_sink plus n_working plus cycle_tokens",
         with_capacity_policy([](eviction_policy& policy) { policy.max_context_capacity = 8; })},
        {"a max_context_capacity above the context window",
         with_capacity_policy([](eviction_policy& policy) { policy.max_context_capacity = 36; })},
        {"a negative max_context_capacity with a context window below n_sink plus n_working plus cycle_tokens",
         with_capacity_policy([](eviction_policy& policy) {
             policy.n_working = 32;
             policy.cycle_tokens = 32;
             policy.max_context_capacity = -1;
         })},
        {"as many tokens as the context window without an initial_digest and without a max_context_capacity",
         make_submit_params(successors(1, 32), 2)},
    };

    for (const auto& [description, params] : rejected) {
        INFO(description);
        REQUIRE_THROWS_AS(engine.submit(params), std::invalid_argument);
    }

    const std::vector<call_type> below_window = engine.run(make_submit_params(successors(1, 31), std::nullopt));
    REQUIRE((delivered_tokens(below_window) == successors(32, 2)));
    REQUIRE(end_result(below_window).has_value());
    const std::vector<call_type> long_with_capacity = engine.run(
        make_submit_params(successors(1, 40), 1, capacity_policy())
    );
    REQUIRE((delivered_tokens(long_with_capacity) == successors(41, 1)));
    REQUIRE(end_result(long_with_capacity).has_value());
    const std::vector<call_type> long_follow_up = engine.run(
        make_follow_up_params(digest{.hi = 77, .lo = 78}, successors(1, 40), 1)
    );
    require_error_without_step(long_follow_up, request_error::missing_state, 40);
    engine.stop();
}

TEST_CASE("submit throws std::invalid_argument for a policy whose n_working is below a sliding window of the model") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(successor_descriptors(model_layouts::kv_and_sliding_window, false, successor_block_bytes));
    test_engine_params params = plain_engine_params();
    params.make_modules = successor_modules(model_layouts::kv_and_sliding_window, std::nullopt, successor_block_bytes);
    test_engine engine(store.store, std::move(params));

    REQUIRE_THROWS_AS(engine.submit(make_submit_params(successors(1, 4), 2, capacity_policy())), std::invalid_argument);
    engine.stop();
}

TEST_CASE("a recurrent state layout with two page digests in a stored record ends the request with invalid_state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(successor_descriptors(model_layouts::kv_and_recurrent_state, false, successor_block_bytes));
    const digest first_page_digest = history_page_digest(test_engine_digest, successors(1, 4), 0);
    store_record(
        store.store,
        first_page_digest,
        encode_state_record(
            state_record{
                .token_count = 4,
                .rope_position = 4,
                .tail_tokens = {},
                .layout_states = {
                    page_layout_state(0, {first_page_digest}, {0}),
                    page_layout_state(1, {digest{.hi = 55, .lo = 56}, first_page_digest}, {}),
                },
            }
        )
    );
    test_engine_params params = plain_engine_params();
    params.make_modules = successor_modules(model_layouts::kv_and_recurrent_state, std::nullopt, successor_block_bytes);
    test_engine engine(store.store, std::move(params));

    const std::vector<call_type> calls = engine.run(make_submit_params(successors(1, 6), 2));

    require_error_without_step(calls, request_error::invalid_state, 6);
    engine.stop();
}

TEST_CASE("a failing write_state at a cycle end ends the request with store_error after the tokens so far") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    store.switches.fails_write_state = true;

    const std::vector<call_type> calls = engine.run(
        make_submit_params(successors(1, 6), 10, cycle_policy_without_eviction())
    );
    INFO("the calls of on_step have the tokens " << formatted_step_tokens(calls));

    require_request_error(calls, request_error::store_error);
    const std::vector<std::int64_t> tokens = delivered_tokens(calls);
    REQUIRE(tokens.size() >= 3);
    REQUIRE(tokens.size() < 10);
    REQUIRE((tokens == successors(7, tokens.size())));
    REQUIRE(end_statistics(calls).total_token_count == 6 + tokens.size());
    store.switches.fails_write_state = false;
    const std::vector<call_type> later = engine.run(make_submit_params(successors(20, 2), 2));
    REQUIRE((delivered_tokens(later) == successors(22, 2)));
    REQUIRE(end_result(later).has_value());
    engine.stop();
}

TEST_CASE("a request whose cancellation coincides with a failing find_state ends with cancelled") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(plain_engine_descriptors());
    test_engine engine(store.store, plain_engine_params());
    store.switches.holds_find_state = true;
    std::stop_source cancellation;

    request_recording& starting = engine.submit(make_submit_params(successors(1, 6), 2), cancellation.get_token());
    store.switches.fails_find_state = true;
    cancellation.request_stop();

    require_error_without_step(finished(starting), request_error::cancelled, 6);
    store.switches.holds_find_state = false;
    store.switches.fails_find_state = false;
    const std::vector<call_type> later = engine.run(make_submit_params(successors(1, 6), 2));
    REQUIRE((delivered_tokens(later) == successors(7, 2)));
    engine.stop();
}

TEST_CASE("two requests that each fit the blocks of the GPU alone but not together both deliver their tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(small_engine_descriptors());
    test_engine engine(store.store, small_engine_params());

    request_recording& first = engine.submit(make_submit_params(successors(1, 8), 8));
    request_recording& second = engine.submit(make_submit_params(successors(20, 8), 8));
    const std::vector<call_type> first_calls = finished(first);
    const std::vector<call_type> second_calls = finished(second);

    REQUIRE(end_result(first_calls).has_value());
    REQUIRE(end_result(second_calls).has_value());
    REQUIRE((delivered_tokens(first_calls) == successors(9, 8)));
    REQUIRE((delivered_tokens(second_calls) == successors(28, 8)));
    engine.stop();
}

TEST_CASE("three requests that each need every block of the GPU all deliver their tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(small_engine_descriptors());
    test_engine engine(store.store, small_engine_params());
    const std::vector<std::int64_t> first_tokens{1, 9, 17};

    std::vector<request_recording*> recordings;
    for (const std::int64_t first_token : first_tokens) {
        recordings.push_back(&engine.submit(make_submit_params(successors(first_token, 4), 12)));
    }

    for (std::size_t i = 0; i < first_tokens.size(); i++) {
        INFO("request " << i);
        const std::vector<call_type> calls = finished(*recordings[i]);
        REQUIRE(end_result(calls).has_value());
        REQUIRE((delivered_tokens(calls) == successors(first_tokens[i] + 4, 12)));
        REQUIRE(end_statistics(calls).total_token_count == 16);
    }
    engine.stop();
}

TEST_CASE(
    "a stop token before a page end ends the request at the latest complete page of its delivered history, and a "
    "follow-up continues it"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    SECTION("under a policy that does not evict") {
        require_stop_token_before_page_end(policy_without_eviction(), [] {
            test_engine_params params = draft_engine_params(agreeing_draft_step);
            params.stop_tokens = {12};
            return params;
        });
    }
    SECTION("under a policy that evicts by score") {
        const at::Tensor page_masses = make_page_table();
        const at::Tensor page_norms = make_page_table();
        set_page_masses(page_masses, page_norms, {});
        require_stop_token_before_page_end(score_cycle_policy(), [&page_masses, &page_norms] {
            test_engine_params params = draft_engine_params(agreeing_draft_step);
            params.make_modules = page_mass_draft_modules(page_masses, page_norms);
            params.stop_tokens = {12};
            return params;
        });
    }
}

TEST_CASE(
    "a stop token ends one of two requests that decode at the same time with two unfinished steps, and the other "
    "request delivers its tokens"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine_params params = draft_engine_params(agreeing_draft_step);
    params.stop_tokens = {9};
    test_engine engine(store.store, std::move(params));

    request_recording& stopped = engine.submit(make_submit_params(successors(1, 3), 10));
    request_recording& continued = engine.submit(make_submit_params(successors(20, 3), 10));
    const std::vector<call_type> stopped_calls = finished(stopped);
    const std::vector<call_type> continued_calls = finished(continued);
    INFO("the calls of on_step of the stopped request have the tokens " << formatted_step_tokens(stopped_calls));
    INFO("the calls of on_step of the stopped request have the counts " << formatted_step_counts(stopped_calls));

    REQUIRE((step_tokens(stopped_calls) == std::vector<std::vector<std::int64_t>>{{4}, {5, 6}, {7, 8}, {9}}));
    REQUIRE((step_counts(stopped_calls) == std::vector<step_counts_type>{{3, 0, 0}, {2, 1, 1}, {2, 1, 1}, {1, 1, 0}}));
    require_request_end(stopped_calls, history_page_digest(test_engine_digest, successors(1, 8), 1), 1);
    REQUIRE(end_statistics(stopped_calls).total_token_count == 9);
    REQUIRE(end_statistics(stopped_calls).drafted_token_count == 3);
    REQUIRE(end_statistics(stopped_calls).accepted_draft_count == 2);
    REQUIRE((delivered_tokens(continued_calls) == successors(23, 10)));
    require_request_end(continued_calls, history_page_digest(test_engine_digest, successors(20, 12), 2), 1);
    REQUIRE(end_statistics(continued_calls).total_token_count == 13);
    engine.stop();
}

TEST_CASE("two requests that decode at the same time with two unfinished steps both deliver their tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_engine_store store(draft_engine_descriptors());
    test_engine engine(store.store, draft_engine_params(agreeing_draft_step));

    request_recording& first = engine.submit(make_submit_params(successors(1, 3), 10));
    request_recording& second = engine.submit(make_submit_params(successors(20, 3), 10));
    const std::vector<call_type> first_calls = finished(first);
    const std::vector<call_type> second_calls = finished(second);

    REQUIRE((delivered_tokens(first_calls) == successors(4, 10)));
    REQUIRE((delivered_tokens(second_calls) == successors(23, 10)));
    REQUIRE(end_result(first_calls).has_value());
    REQUIRE(end_result(second_calls).has_value());
    engine.stop();
}

}  // namespace pulsarlm::core::testing
