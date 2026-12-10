#include "pulsarlm/event_loop.hpp"

#include <cuda_runtime_api.h>

#undef CHECK
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstddef>
#include <exception>
#include <expected>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using pulsarlm::event;
using pulsarlm::event_loop;
using pulsarlm::external_task;
using pulsarlm::retry;
using pulsarlm::retry_error;
using pulsarlm::retry_policy;
using pulsarlm::semaphore;
using pulsarlm::semaphore_guard;
using pulsarlm::shared_task;
using pulsarlm::sleep_for;
using pulsarlm::task;
using pulsarlm::timeout;

constexpr std::size_t root_count = 1000;
constexpr std::size_t chain_depth = 1000;
constexpr std::size_t event_waiter_count = 4;
constexpr std::size_t shared_waiter_count = 4;
constexpr std::size_t semaphore_count = 2;
constexpr std::size_t semaphore_waiter_count = 5;
constexpr std::chrono::milliseconds other_thread_delay(50);

void stop_current() {
    event_loop::current()->stop();
}

task<std::size_t> doubled(std::size_t value) {
    co_return value * 2;
}

task<std::string> quadrupled_text(std::size_t value) {
    std::size_t once = co_await doubled(value);
    std::size_t twice = co_await doubled(once);
    co_return std::to_string(twice);
}

task<void> nothing() {
    co_return;
}

task<void> chain_root(std::size_t value, std::size_t* matched, std::size_t* finished) {
    co_await nothing();
    if (co_await quadrupled_text(value) == std::to_string(value * 4)) {
        ++*matched;
    }
    if (++*finished == root_count) {
        stop_current();
    }
}

task<std::size_t> count_down(std::size_t depth) {
    if (depth == 0) {
        co_return 0;
    }
    co_return 1 + co_await count_down(depth - 1);
}

task<void> count_down_root(std::size_t depth, std::size_t* total) {
    *total = co_await count_down(depth);
    stop_current();
}

task<void> wait_and_count(event* target, std::size_t* woken) {
    co_await *target;
    if (++*woken == event_waiter_count) {
        stop_current();
    }
}

task<void> set_then_wait(event* target, std::size_t* woken) {
    target->set();
    co_await wait_and_count(target, woken);
}

task<void> external_root(external_task<int> value, external_task<void> signal, int* received) {
    co_await std::move(signal);
    *received = co_await std::move(value);
    stop_current();
}

task<void> await_event(event* target, [[maybe_unused]] std::shared_ptr<int> frame_alive) {
    co_await *target;
}

task<void> await_external(external_task<int> value, [[maybe_unused]] std::shared_ptr<int> frame_alive) {
    co_await std::move(value);
}

task<void> resolve_from_thread(external_task<int>::resolver resolver, std::thread* resolving) {
    *resolving = std::thread([resolver] { resolver.resolve(7); });
    co_return;
}

task<void> own_event(event** published) {
    event owned;
    *published = &owned;
    auto [never, unused_resolver] = external_task<void>::make();
    co_await std::move(never);
}

task<void> await_published_event(event** published) {
    co_await **published;
}

task<void> stopper() {
    stop_current();
    co_return;
}

task<void> thrower() {
    co_await nothing();
    throw std::runtime_error("boom");
}

task<void> record_current(event_loop** seen) {
    *seen = event_loop::current();
    stop_current();
    co_return;
}

task<std::thread::id> worker_thread_id() {
    co_return std::this_thread::get_id();
}

task<void> record_worker_thread(std::thread::id* seen) {
    *seen = std::this_thread::get_id();
    co_return;
}

task<void> await_on_worker(event_loop* worker, std::thread::id* valued_on, std::thread::id* void_on) {
    *valued_on = co_await pulsarlm::run_on(*worker, worker_thread_id());
    co_await pulsarlm::run_on(*worker, record_worker_thread(void_on));
    worker->stop();
    stop_current();
}

task<void> synchronize_twice(cudaStream_t stream, bool* synchronized) {
    const std::expected<void, cudaError_t> first = co_await pulsarlm::synchronize(stream);
    const std::expected<void, cudaError_t> second = co_await pulsarlm::synchronize(stream);
    *synchronized = first.has_value() && second.has_value();
    stop_current();
}

shared_task<std::string> run_counted_after(event* gate, std::size_t* runs) {
    ++*runs;
    co_await *gate;
    co_return std::string("shared");
}

task<void> record_result(shared_task<std::string> shared, std::vector<const std::string*>* seen) {
    const std::string& result = co_await shared;
    seen->push_back(&result);
    if (seen->size() == shared_waiter_count) {
        stop_current();
    }
}

task<void> open_then_record_twice(event* gate, shared_task<std::string> shared, std::vector<const std::string*>* seen) {
    gate->set();
    co_await shared;
    co_await record_result(shared, seen);
}

task<int> forty_two() {
    co_return 42;
}

shared_task<int> counted_forty_two(std::size_t* runs) {
    ++*runs;
    co_return 42;
}

task<void> add_spawned(shared_task<int> from_task, shared_task<int> from_shared, int* sum) {
    int first = co_await from_task;
    int second = co_await from_shared;
    *sum = first + second;
    stop_current();
}

shared_task<void> hold_until(event* gate, [[maybe_unused]] std::shared_ptr<int> frame_alive) {
    co_await *gate;
}

shared_task<void> keep_frame_alive([[maybe_unused]] std::shared_ptr<int> frame_alive) {
    co_return;
}

task<void> observe_then_open(event* gate, std::weak_ptr<int> observed, bool* alive_before_open) {
    *alive_before_open = !observed.expired();
    gate->set();
    event_loop::current()->spawn(stopper());
    co_return;
}

task<void> await_then_stop(shared_task<void> awaited) {
    co_await awaited;
    stop_current();
}

task<void> count_and_stop_last(std::size_t* finished, std::thread::id* last_thread) {
    *last_thread = std::this_thread::get_id();
    if (++*finished == root_count) {
        stop_current();
    }
    co_return;
}

task<void> await_erased_then_typed(shared_task<void> erased, shared_task<int> typed, int* value) {
    co_await erased;
    *value = co_await typed;
    stop_current();
}

shared_task<void> shared_thrower() {
    co_await nothing();
    throw std::runtime_error("shared boom");
}

task<void> record_around_yield(std::vector<std::string>* order) {
    order->push_back("before yield");
    co_await pulsarlm::yield();
    order->push_back("after yield");
    stop_current();
}

task<void> record_once(std::vector<std::string>* order) {
    order->push_back("scheduled earlier");
    co_return;
}

task<void> await_ready_tasks(shared_task<void> made_outside, bool* resumed) {
    co_await made_outside;
    co_await pulsarlm::make_ready_task();
    *resumed = true;
    stop_current();
}

task<void> acquire_and_record(semaphore* target, std::size_t index, std::vector<std::size_t>* acquired) {
    co_await *target;
    acquired->push_back(index);
}

task<void> release_and_record(
    semaphore* target,
    const std::vector<std::size_t>* acquired,
    std::vector<std::vector<std::size_t>>* snapshots
) {
    snapshots->push_back(*acquired);
    for (std::size_t i = 0; i < semaphore_waiter_count - semaphore_count; i++) {
        target->release();
        co_await pulsarlm::yield();
        snapshots->push_back(*acquired);
    }
    stop_current();
}

task<void> acquire_and_flag(semaphore* target, bool* acquired) {
    co_await *target;
    *acquired = true;
}

task<void> release_through_guards(semaphore* target, const bool* waiter_acquired, std::vector<bool>* observed) {
    co_await *target;
    {
        semaphore_guard guard(*target);
    }
    co_await *target;
    co_await pulsarlm::yield();
    observed->push_back(*waiter_acquired);
    {
        semaphore_guard guard(*target);
    }
    co_await pulsarlm::yield();
    observed->push_back(*waiter_acquired);
    stop_current();
}

task<void> own_semaphore(semaphore** published) {
    semaphore owned(0);
    *published = &owned;
    auto [never, unused_resolver] = external_task<void>::make();
    co_await std::move(never);
}

task<void> await_published_semaphore(semaphore** published) {
    co_await **published;
}

shared_task<void> hold_guard(semaphore* target) {
    co_await *target;
    semaphore_guard guard(*target);
    auto [never, unused_resolver] = external_task<void>::make();
    co_await std::move(never);
}

task<void> release_then_acquire(semaphore* target, bool* acquired) {
    target->release();
    co_await *target;
    *acquired = true;
    stop_current();
}

task<void> wait_for_timeout(bool* requested_at_construction, std::chrono::steady_clock::duration* elapsed) {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    timeout limit(std::chrono::milliseconds(20), std::stop_token{});
    *requested_at_construction = limit.token().stop_requested();
    while (!limit.token().stop_requested()) {
        co_await pulsarlm::yield();
    }
    *elapsed = std::chrono::steady_clock::now() - start;
    stop_current();
}

task<void> wait_idle_for_timeout(bool* completed, std::chrono::steady_clock::duration* elapsed) {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    timeout limit(std::chrono::milliseconds(20), std::stop_token{});
    auto [done, resolver] = external_task<void>::make();
    std::stop_callback wake(limit.token(), [resolver] { resolver.resolve(); });
    co_await std::move(done);
    *completed = true;
    *elapsed = std::chrono::steady_clock::now() - start;
    stop_current();
}

task<void> request_other_cancellation(bool* requested_before, bool* requested_after) {
    std::stop_source other;
    timeout limit(std::chrono::hours(1), other.get_token());
    *requested_before = limit.token().stop_requested();
    other.request_stop();
    *requested_after = limit.token().stop_requested();
    stop_current();
    co_return;
}

task<void> keep_token_of_destroyed_timeout(bool* kept_requested) {
    std::stop_token kept;
    {
        timeout limit(std::chrono::milliseconds(10), std::stop_token{});
        kept = limit.token();
    }
    timeout later(std::chrono::milliseconds(40), std::stop_token{});
    while (!later.token().stop_requested()) {
        co_await pulsarlm::yield();
    }
    *kept_requested = kept.stop_requested();
    stop_current();
}

task<void> wait_for_two_timeouts(bool* late_requested_at_early, bool* completed) {
    timeout late(std::chrono::milliseconds(60), std::stop_token{});
    timeout early(std::chrono::milliseconds(20), std::stop_token{});
    while (!early.token().stop_requested()) {
        co_await pulsarlm::yield();
    }
    *late_requested_at_early = late.token().stop_requested();
    while (!late.token().stop_requested()) {
        co_await pulsarlm::yield();
    }
    *completed = true;
    stop_current();
}

task<void> sleep_for_duration(std::chrono::steady_clock::duration* elapsed) {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    co_await sleep_for(std::chrono::milliseconds(20), std::stop_token{});
    *elapsed = std::chrono::steady_clock::now() - start;
    stop_current();
}

task<void> sleep_until_cancellation(std::chrono::steady_clock::duration* elapsed) {
    std::stop_source source;
    timeout early(std::chrono::milliseconds(20), std::stop_token{});
    std::stop_callback request(early.token(), [&source] { source.request_stop(); });
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    co_await sleep_for(std::chrono::hours(1), source.get_token());
    *elapsed = std::chrono::steady_clock::now() - start;
    stop_current();
}

task<void> sleep_after_cancellation(std::chrono::steady_clock::duration* elapsed) {
    std::stop_source source;
    source.request_stop();
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    co_await sleep_for(std::chrono::hours(1), source.get_token());
    *elapsed = std::chrono::steady_clock::now() - start;
    stop_current();
}

struct numbered_error {
    int number;
    bool retryable;

    bool is_retryable() const noexcept {
        return this->retryable;
    }

    bool operator==(const numbered_error&) const = default;
};

retry_policy default_retry_policy() {
    return retry_policy{
        .attempts = 4,
        .attempt_timeout = std::chrono::milliseconds(50),
        .first_delay = std::chrono::milliseconds(10),
        .max_delay = std::chrono::milliseconds(20)
    };
}

task<void> retry_until_third_attempt(
    std::expected<int, retry_error<int>>* result,
    std::size_t* attempt_count,
    std::chrono::steady_clock::duration* elapsed
) {
    std::size_t count = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<int, int>> {
            count++;
            if (count < 3) {
                co_return std::unexpected(static_cast<int>(count));
            }
            co_return 7;
        }
    );
    *elapsed = std::chrono::steady_clock::now() - start;
    *attempt_count = count;
    stop_current();
}

task<void> retry_without_value(
    std::expected<int, retry_error<int>>* result,
    std::size_t* attempt_count,
    std::chrono::steady_clock::duration* elapsed
) {
    std::size_t count = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<int, int>> {
            count++;
            co_return std::unexpected(static_cast<int>(count));
        }
    );
    *elapsed = std::chrono::steady_clock::now() - start;
    *attempt_count = count;
    stop_current();
}

task<void> retry_until_attempt_timeouts(
    std::expected<int, retry_error<int>>* result,
    std::size_t* attempt_count,
    std::vector<bool>* requested_at_start,
    std::chrono::steady_clock::duration* elapsed
) {
    retry_policy policy{
        .attempts = 2,
        .attempt_timeout = std::chrono::milliseconds(20),
        .first_delay = std::chrono::milliseconds(1),
        .max_delay = std::chrono::milliseconds(1)
    };
    std::size_t count = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    *result = co_await retry(
        policy,
        std::stop_token{},
        [&count, requested_at_start](std::stop_token attempt_cancellation) -> task<std::expected<int, int>> {
            count++;
            requested_at_start->push_back(attempt_cancellation.stop_requested());
            co_await sleep_for(std::chrono::hours(1), attempt_cancellation);
            co_return std::unexpected(static_cast<int>(count));
        }
    );
    *elapsed = std::chrono::steady_clock::now() - start;
    *attempt_count = count;
    stop_current();
}

task<void> retry_cancelled_during_attempt(std::expected<int, retry_error<int>>* result, std::size_t* attempt_count) {
    std::stop_source source;
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        source.get_token(),
        [&count, &source](std::stop_token) -> task<std::expected<int, int>> {
            count++;
            source.request_stop();
            co_return std::unexpected(1);
        }
    );
    *attempt_count = count;
    stop_current();
}

task<void> retry_cancelled_during_wait(
    std::expected<int, retry_error<int>>* result,
    std::size_t* attempt_count,
    std::chrono::steady_clock::duration* elapsed
) {
    retry_policy policy{
        .attempts = 3,
        .attempt_timeout = std::chrono::milliseconds(50),
        .first_delay = std::chrono::hours(1),
        .max_delay = std::chrono::hours(1)
    };
    std::stop_source source;
    timeout early(std::chrono::milliseconds(20), std::stop_token{});
    std::stop_callback request(early.token(), [&source] { source.request_stop(); });
    std::size_t count = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    *result = co_await retry(policy, source.get_token(), [&count](std::stop_token) -> task<std::expected<int, int>> {
        count++;
        co_return std::unexpected(1);
    });
    *elapsed = std::chrono::steady_clock::now() - start;
    *attempt_count = count;
    stop_current();
}

task<void> retry_cancelled_before(std::expected<int, retry_error<int>>* result, std::size_t* attempt_count) {
    std::stop_source source;
    source.request_stop();
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        source.get_token(),
        [&count](std::stop_token) -> task<std::expected<int, int>> {
            count++;
            co_return std::unexpected(1);
        }
    );
    *attempt_count = count;
    stop_current();
}

task<void>
retry_error_value(std::expected<std::expected<int, int>, retry_error<int>>* result, std::size_t* attempt_count) {
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<std::expected<int, int>, int>> {
            count++;
            co_return std::expected<std::expected<int, int>, int>(std::in_place, std::unexpected(5));
        }
    );
    *attempt_count = count;
    stop_current();
}

task<void> retry_void_value(std::expected<void, retry_error<int>>* result, std::size_t* attempt_count) {
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<void, int>> {
            count++;
            if (count < 2) {
                co_return std::unexpected(1);
            }
            co_return {};
        }
    );
    *attempt_count = count;
    stop_current();
}

task<std::expected<int, int>> count_and_return(std::size_t* count) {
    (*count)++;
    co_return 3;
}

task<void> retry_plain_function(std::expected<int, retry_error<int>>* result, std::size_t* attempt_count) {
    std::size_t count = 0;
    *result = co_await retry(default_retry_policy(), std::stop_token{}, [&count](std::stop_token) {
        return count_and_return(&count);
    });
    *attempt_count = count;
    stop_current();
}

task<void> retry_until_not_retryable(
    std::expected<int, retry_error<numbered_error>>* result,
    std::size_t* attempt_count,
    std::chrono::steady_clock::duration* elapsed
) {
    std::size_t count = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<int, numbered_error>> {
            count++;
            if (count < 2) {
                co_return std::unexpected(numbered_error{1, true});
            }
            co_return std::unexpected(numbered_error{2, false});
        }
    );
    *elapsed = std::chrono::steady_clock::now() - start;
    *attempt_count = count;
    stop_current();
}

task<void> retry_not_retryable_after_cancellation(
    std::expected<int, retry_error<numbered_error>>* result,
    std::size_t* attempt_count
) {
    std::stop_source source;
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        source.get_token(),
        [&count, &source](std::stop_token) -> task<std::expected<int, numbered_error>> {
            count++;
            source.request_stop();
            co_return std::unexpected(numbered_error{1, false});
        }
    );
    *attempt_count = count;
    stop_current();
}

task<void> retry_with_temporary_policy(std::expected<int, retry_error<int>>* result, std::size_t* attempt_count) {
    std::size_t count = 0;
    auto attempt = [&count](std::stop_token) -> task<std::expected<int, int>> {
        count++;
        if (count < 2) {
            co_return std::unexpected(1);
        }
        co_return 7;
    };
    auto retrying = retry(
        retry_policy{
            .attempts = 2,
            .attempt_timeout = std::chrono::milliseconds(50),
            .first_delay = std::chrono::milliseconds(10),
            .max_delay = std::chrono::milliseconds(10)
        },
        std::stop_token{},
        attempt
    );
    *result = co_await std::move(retrying);
    *attempt_count = count;
    stop_current();
}

task<void>
retry_retryable_numbered_error(std::expected<int, retry_error<numbered_error>>* result, std::size_t* attempt_count) {
    std::size_t count = 0;
    *result = co_await retry(
        default_retry_policy(),
        std::stop_token{},
        [&count](std::stop_token) -> task<std::expected<int, numbered_error>> {
            count++;
            if (count < 2) {
                co_return std::unexpected(numbered_error{1, true});
            }
            co_return 7;
        }
    );
    *attempt_count = count;
    stop_current();
}

}  // namespace

TEST_CASE("values chain through task<int>, task<std::string> and task<void> across many roots") {
    event_loop loop;
    std::size_t matched = 0;
    std::size_t finished = 0;
    for (std::size_t i = 0; i < root_count; i++) {
        loop.spawn(chain_root(i, &matched, &finished));
    }
    CHECK(loop.run() == nullptr);
    CHECK(finished == root_count);
    CHECK(matched == root_count);
}

TEST_CASE("a synchronous await chain returns through every level") {
    event_loop loop;
    std::size_t total = 0;
    loop.spawn(count_down_root(chain_depth, &total));
    CHECK(loop.run() == nullptr);
    CHECK(total == chain_depth);
}

TEST_CASE("an event wakes awaiters from before the set and does not suspend awaiters after it") {
    event target;
    event_loop loop;
    std::size_t woken = 0;
    for (std::size_t i = 0; i + 1 < event_waiter_count; i++) {
        loop.spawn(wait_and_count(&target, &woken));
    }
    loop.spawn(set_then_wait(&target, &woken));
    CHECK(loop.run() == nullptr);
    CHECK(woken == event_waiter_count);
}

TEST_CASE("external tasks resolve from another thread after awaiting and before awaiting") {
    event_loop loop;
    int received = 0;
    auto [value, value_resolver] = external_task<int>::make();
    auto [signal, signal_resolver] = external_task<void>::make();
    signal_resolver.resolve();
    std::thread resolving;
    loop.spawn(external_root(std::move(value), std::move(signal), &received));
    loop.spawn(resolve_from_thread(value_resolver, &resolving));
    CHECK(loop.run() == nullptr);
    resolving.join();
    CHECK(received == 7);
}

TEST_CASE("an external task destroyed before resolve drops the value") {
    auto value = std::make_shared<int>(7);
    std::weak_ptr<int> observed = value;
    std::optional<external_task<std::shared_ptr<int>>::resolver> resolver;
    {
        auto [pending, made_resolver] = external_task<std::shared_ptr<int>>::make();
        resolver = made_resolver;
    }
    resolver->resolve(std::move(value));
    CHECK(observed.expired());
}

TEST_CASE("a panic ends run with the thrown exception") {
    event_loop loop;
    loop.spawn(thrower());
    std::exception_ptr thrown = loop.run();
    REQUIRE(thrown != nullptr);
    try {
        std::rethrow_exception(thrown);
    } catch (const std::runtime_error& error) {
        CHECK(std::string(error.what()) == "boom");
    }
}

TEST_CASE("destroying the loop destroys suspended frames and a late resolve does nothing") {
    event target;
    std::optional<external_task<int>::resolver> late;
    auto frame_alive = std::make_shared<int>(0);
    std::weak_ptr<int> observed = frame_alive;
    {
        event_loop loop;
        auto [value, value_resolver] = external_task<int>::make();
        late = value_resolver;
        loop.spawn(await_event(&target, frame_alive));
        loop.spawn(await_external(std::move(value), std::move(frame_alive)));
        loop.spawn(stopper());
        CHECK(loop.run() == nullptr);
        CHECK(!observed.expired());
    }
    CHECK(observed.expired());
    late->resolve(1);
}

TEST_CASE("destroying the loop destroys an event in a frame and its awaiter in either order") {
    event* published = nullptr;
    event_loop loop;
    loop.spawn(own_event(&published));
    loop.spawn(await_published_event(&published));
    loop.spawn(stopper());
    CHECK(loop.run() == nullptr);
}

TEST_CASE("stop from another thread ends an idle run") {
    event_loop loop;
    std::thread stopping([&loop] {
        std::this_thread::sleep_for(other_thread_delay);
        loop.stop();
    });
    CHECK(loop.run() == nullptr);
    stopping.join();
}

TEST_CASE("current is null outside run and the running loop inside a task") {
    CHECK(event_loop::current() == nullptr);
    event_loop loop;
    event_loop* seen = nullptr;
    loop.spawn(record_current(&seen));
    CHECK(loop.run() == nullptr);
    CHECK(seen == &loop);
    CHECK(event_loop::current() == nullptr);
}

TEST_CASE("synchronize completes after the work queued on a CUDA stream") {
    cudaStream_t stream = nullptr;
    REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
    bool synchronized = false;
    {
        event_loop loop;
        loop.spawn(synchronize_twice(stream, &synchronized));
        CHECK(loop.run() == nullptr);
    }
    CHECK(synchronized);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("run_on runs a task on another loop's thread and resumes the awaiter with its result") {
    event_loop worker;
    std::thread::id worker_id;
    std::thread worker_thread([&] {
        worker_id = std::this_thread::get_id();
        CHECK(worker.run() == nullptr);
    });
    event_loop loop;
    std::thread::id valued_on;
    std::thread::id void_on;
    loop.spawn(await_on_worker(&worker, &valued_on, &void_on));
    CHECK(loop.run() == nullptr);
    worker_thread.join();
    CHECK(valued_on == worker_id);
    CHECK(void_on == worker_id);
    CHECK(valued_on != std::this_thread::get_id());
}

TEST_CASE("a shared task runs once and gives every awaiter, before and after its end, a reference to one result") {
    event gate;
    event_loop loop;
    std::size_t runs = 0;
    std::vector<const std::string*> seen;
    shared_task<std::string> shared = run_counted_after(&gate, &runs);
    CHECK(runs == 0);
    for (std::size_t i = 0; i + 1 < shared_waiter_count; i++) {
        loop.spawn(record_result(shared, &seen));
    }
    loop.spawn(open_then_record_twice(&gate, shared, &seen));
    CHECK(loop.run() == nullptr);
    CHECK(runs == 1);
    REQUIRE(seen.size() == shared_waiter_count);
    for (const std::string* result : seen) {
        CHECK(result == seen.front());
        CHECK(*result == "shared");
    }
}

TEST_CASE("a coroutine awaiting yield continues after the coroutines scheduled before it") {
    event_loop loop;
    std::vector<std::string> order;
    loop.spawn(record_around_yield(&order));
    loop.spawn(record_once(&order));
    CHECK(loop.run() == nullptr);
    CHECK(order == std::vector<std::string>{"before yield", "scheduled earlier", "after yield"});
}

TEST_CASE("spawn runs a task or a shared task on the loop once and returns a shared task with its result") {
    event_loop loop;
    std::size_t runs = 0;
    int sum = 0;
    shared_task<int> from_task = loop.spawn(forty_two());
    shared_task<int> from_shared = loop.spawn(counted_forty_two(&runs));
    shared_task<int> spawned_again = loop.spawn(from_shared);
    loop.spawn(add_spawned(from_task, spawned_again, &sum));
    CHECK(loop.run() == nullptr);
    CHECK(sum == 84);
    CHECK(runs == 1);
}

TEST_CASE("a spawned shared task runs to its end after its handles are dropped, and then its frame is destroyed") {
    event gate;
    event_loop loop;
    auto frame_alive = std::make_shared<int>(0);
    std::weak_ptr<int> observed = frame_alive;
    bool alive_before_open = false;
    loop.spawn(hold_until(&gate, std::move(frame_alive)));
    loop.spawn(observe_then_open(&gate, observed, &alive_before_open));
    CHECK(loop.run() == nullptr);
    CHECK(alive_before_open);
    CHECK(observed.expired());
}

TEST_CASE("an ended shared task that was not spawned keeps its frame until the last copy is destroyed") {
    auto frame_alive = std::make_shared<int>(0);
    std::weak_ptr<int> observed = frame_alive;
    std::optional<shared_task<void>> last_copy;
    {
        event_loop loop;
        shared_task<void> held = keep_frame_alive(std::move(frame_alive));
        last_copy = held;
        loop.spawn(await_then_stop(held));
        CHECK(loop.run() == nullptr);
    }
    CHECK(!observed.expired());
    last_copy.reset();
    CHECK(observed.expired());
}

TEST_CASE("tasks spawned from another thread, which drops their handles, run on the loop's thread") {
    event_loop loop;
    std::size_t finished = 0;
    std::thread::id last_thread;
    std::thread spawning([&] {
        for (std::size_t i = 0; i < root_count; i++) {
            loop.spawn(count_and_stop_last(&finished, &last_thread));
        }
    });
    CHECK(loop.run() == nullptr);
    spawning.join();
    CHECK(finished == root_count);
    CHECK(last_thread == std::this_thread::get_id());
}

TEST_CASE("a shared_task<void> converted from a shared task of a value type awaits the same run") {
    event_loop loop;
    std::size_t runs = 0;
    int value = 0;
    shared_task<int> typed = counted_forty_two(&runs);
    shared_task<void> erased = typed;
    loop.spawn(await_erased_then_typed(erased, typed, &value));
    CHECK(loop.run() == nullptr);
    CHECK(runs == 1);
    CHECK(value == 42);
}

TEST_CASE("ready tasks made outside and inside the loop resume their awaiter") {
    shared_task<void> made_outside = pulsarlm::make_ready_task();
    event_loop loop;
    bool resumed = false;
    loop.spawn(await_ready_tasks(made_outside, &resumed));
    CHECK(loop.run() == nullptr);
    CHECK(resumed);
}

TEST_CASE("a panic in a shared task ends run with the thrown exception") {
    event_loop loop;
    loop.spawn(shared_thrower());
    std::exception_ptr thrown = loop.run();
    REQUIRE(thrown != nullptr);
    try {
        std::rethrow_exception(thrown);
    } catch (const std::runtime_error& error) {
        CHECK(std::string(error.what()) == "shared boom");
    }
}

TEST_CASE("a semaphore admits count awaiters at once and wakes one more per release, in the order they waited") {
    semaphore target(semaphore_count);
    event_loop loop;
    std::vector<std::size_t> acquired;
    std::vector<std::vector<std::size_t>> snapshots;
    for (std::size_t i = 0; i < semaphore_waiter_count; i++) {
        loop.spawn(acquire_and_record(&target, i, &acquired));
    }
    loop.spawn(release_and_record(&target, &acquired, &snapshots));
    CHECK(loop.run() == nullptr);
    std::vector<std::vector<std::size_t>> expected;
    for (std::size_t admitted = semaphore_count; admitted <= semaphore_waiter_count; admitted++) {
        std::vector<std::size_t> in_order;
        for (std::size_t i = 0; i < admitted; i++) {
            in_order.push_back(i);
        }
        expected.push_back(in_order);
    }
    CHECK(snapshots == expected);
}

TEST_CASE("a semaphore_guard releases one permit when destroyed") {
    semaphore target(1);
    event_loop loop;
    bool waiter_acquired = false;
    std::vector<bool> observed;
    loop.spawn(release_through_guards(&target, &waiter_acquired, &observed));
    loop.spawn(acquire_and_flag(&target, &waiter_acquired));
    CHECK(loop.run() == nullptr);
    CHECK(observed == std::vector<bool>{false, true});
}

TEST_CASE("destroying the loop unlinks the awaiters of a semaphore, which then admits a new awaiter at once") {
    semaphore target(0);
    {
        event_loop loop;
        for (std::size_t i = 0; i < semaphore_waiter_count; i++) {
            loop.spawn(acquire_and_flag(&target, nullptr));
        }
        loop.spawn(stopper());
        CHECK(loop.run() == nullptr);
    }
    event_loop loop;
    bool acquired = false;
    loop.spawn(release_then_acquire(&target, &acquired));
    CHECK(loop.run() == nullptr);
    CHECK(acquired);
}

TEST_CASE("destroying the loop destroys a semaphore in a frame and its awaiter in either order") {
    semaphore* published = nullptr;
    event_loop loop;
    loop.spawn(own_semaphore(&published));
    loop.spawn(await_published_semaphore(&published));
    loop.spawn(stopper());
    CHECK(loop.run() == nullptr);
}

TEST_CASE("a semaphore_guard destroyed after its loop, while an awaiter still waits, schedules nothing") {
    semaphore target(1);
    std::optional<shared_task<void>> holding;
    std::optional<shared_task<void>> waiting;
    {
        event_loop loop;
        holding = loop.spawn(hold_guard(&target));
        waiting = loop.spawn(acquire_and_flag(&target, nullptr));
        loop.spawn(stopper());
        CHECK(loop.run() == nullptr);
    }
    holding.reset();
    waiting.reset();
    event_loop loop;
    bool acquired = false;
    loop.spawn(release_then_acquire(&target, &acquired));
    CHECK(loop.run() == nullptr);
    CHECK(acquired);
}

TEST_CASE("a timeout requests its cancellation after its duration") {
    event_loop loop;
    bool requested_at_construction = true;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(wait_for_timeout(&requested_at_construction, &elapsed));
    CHECK(loop.run() == nullptr);
    CHECK(!requested_at_construction);
    CHECK(elapsed >= std::chrono::milliseconds(20));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("a timeout wakes a loop that has no ready coroutine") {
    event_loop loop;
    bool completed = false;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(wait_idle_for_timeout(&completed, &elapsed));
    CHECK(loop.run() == nullptr);
    CHECK(completed);
    CHECK(elapsed >= std::chrono::milliseconds(20));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("a timeout requests its cancellation when the other cancellation is requested") {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    event_loop loop;
    bool requested_before = true;
    bool requested_after = false;
    loop.spawn(request_other_cancellation(&requested_before, &requested_after));
    CHECK(loop.run() == nullptr);
    CHECK(!requested_before);
    CHECK(requested_after);
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
}

TEST_CASE("a destroyed timeout requests nothing") {
    event_loop loop;
    bool kept_requested = true;
    loop.spawn(keep_token_of_destroyed_timeout(&kept_requested));
    CHECK(loop.run() == nullptr);
    CHECK(!kept_requested);
}

TEST_CASE("timeouts request their cancellations in the order of their deadlines") {
    event_loop loop;
    bool late_requested_at_early = true;
    bool completed = false;
    loop.spawn(wait_for_two_timeouts(&late_requested_at_early, &completed));
    CHECK(loop.run() == nullptr);
    CHECK(!late_requested_at_early);
    CHECK(completed);
}

TEST_CASE("sleep_for completes after its duration") {
    event_loop loop;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(sleep_for_duration(&elapsed));
    CHECK(loop.run() == nullptr);
    CHECK(elapsed >= std::chrono::milliseconds(20));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("sleep_for completes when its cancellation is requested") {
    event_loop loop;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(sleep_until_cancellation(&elapsed));
    CHECK(loop.run() == nullptr);
    CHECK(elapsed >= std::chrono::milliseconds(20));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("sleep_for completes at once when its cancellation was requested before") {
    event_loop loop;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(sleep_after_cancellation(&elapsed));
    CHECK(loop.run() == nullptr);
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry returns the result of the first attempt that returns one") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(retry_until_third_attempt(&result, &attempt_count, &elapsed));
    CHECK(loop.run() == nullptr);
    REQUIRE(result.has_value());
    CHECK(*result == 7);
    CHECK(attempt_count == 3);
    CHECK(elapsed >= std::chrono::milliseconds(30));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry returns attempts_exhausted when every attempt asks for another attempt") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(retry_without_value(&result, &attempt_count, &elapsed));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<int>::cause_type::attempts_exhausted);
    CHECK((result.error().errors == std::vector<int>{1, 2, 3, 4}));
    CHECK(attempt_count == 4);
    CHECK(elapsed >= std::chrono::milliseconds(50));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry requests the cancellation of an attempt after the attempt timeout") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    std::vector<bool> requested_at_start;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(retry_until_attempt_timeouts(&result, &attempt_count, &requested_at_start, &elapsed));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<int>::cause_type::attempts_exhausted);
    CHECK((result.error().errors == std::vector<int>{1, 2}));
    CHECK(attempt_count == 2);
    CHECK((requested_at_start == std::vector<bool>{false, false}));
    CHECK(elapsed >= std::chrono::milliseconds(40));
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry returns cancelled when its cancellation is requested during an attempt") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_cancelled_during_attempt(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<int>::cause_type::cancelled);
    CHECK((result.error().errors == std::vector<int>{1}));
    CHECK(attempt_count == 1);
}

TEST_CASE("retry returns cancelled when its cancellation is requested during a wait") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(retry_cancelled_during_wait(&result, &attempt_count, &elapsed));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<int>::cause_type::cancelled);
    CHECK((result.error().errors == std::vector<int>{1}));
    CHECK(attempt_count == 1);
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry returns cancelled without an attempt when its cancellation was requested before") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_cancelled_before(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<int>::cause_type::cancelled);
    CHECK(result.error().errors.empty());
    CHECK(attempt_count == 0);
}

TEST_CASE("retry returns a value that is itself an error without another attempt") {
    event_loop loop;
    std::expected<std::expected<int, int>, retry_error<int>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_error_value(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(result.has_value());
    REQUIRE(!result->has_value());
    CHECK(result->error() == 5);
    CHECK(attempt_count == 1);
}

TEST_CASE("retry returns nothing for an attempt without a value type") {
    event_loop loop;
    std::expected<void, retry_error<int>> result = std::unexpected(
        retry_error<int>{
            .cause = retry_error<int>::cause_type::cancelled,
            .errors = {},
        }
    );
    std::size_t attempt_count = 0;
    loop.spawn(retry_void_value(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    CHECK(result.has_value());
    CHECK(attempt_count == 2);
}

TEST_CASE("retry takes a function that is no coroutine") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_plain_function(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(result.has_value());
    CHECK(*result == 3);
    CHECK(attempt_count == 1);
}

TEST_CASE("retry ends at once when an attempt returns an error that is not retryable") {
    event_loop loop;
    std::expected<int, retry_error<numbered_error>> result;
    std::size_t attempt_count = 0;
    std::chrono::steady_clock::duration elapsed{};
    loop.spawn(retry_until_not_retryable(&result, &attempt_count, &elapsed));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<numbered_error>::cause_type::not_retryable);
    CHECK((result.error().errors == std::vector<numbered_error>{numbered_error{1, true}, numbered_error{2, false}}));
    CHECK(attempt_count == 2);
    CHECK(elapsed < std::chrono::seconds(2));
}

TEST_CASE("retry returns not_retryable for an error that is not retryable also when its cancellation is requested") {
    event_loop loop;
    std::expected<int, retry_error<numbered_error>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_not_retryable_after_cancellation(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(!result.has_value());
    CHECK(result.error().cause == retry_error<numbered_error>::cause_type::not_retryable);
    CHECK((result.error().errors == std::vector<numbered_error>{numbered_error{1, false}}));
    CHECK(attempt_count == 1);
}

TEST_CASE("retry takes a policy that ends before the attempts") {
    event_loop loop;
    std::expected<int, retry_error<int>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_with_temporary_policy(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(result.has_value());
    CHECK(*result == 7);
    CHECK(attempt_count == 2);
}

TEST_CASE("retry repeats an error whose is_retryable returns true") {
    event_loop loop;
    std::expected<int, retry_error<numbered_error>> result;
    std::size_t attempt_count = 0;
    loop.spawn(retry_retryable_numbered_error(&result, &attempt_count));
    CHECK(loop.run() == nullptr);
    REQUIRE(result.has_value());
    CHECK(*result == 7);
    CHECK(attempt_count == 2);
}
