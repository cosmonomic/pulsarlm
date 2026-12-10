#pragma once

#ifdef __CUDACC__
#error "event_loop.hpp holds coroutine types; keep it out of .cu files"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <coroutine>
#include <cstddef>
#include <exception>
#include <expected>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm {

class event_loop;
class timeout;
class shared_task_state;
template <typename value_type> class shared_task;

shared_task<void> make_ready_task();

// Starts when awaited and resumes its awaiter when it completes. Awaiting consumes the task: await a prvalue or
// std::move(t). An exception escaping the coroutine panics event_loop::current().
template <typename t> class [[nodiscard]] task {
  public:
    class promise_type;

  private:
    class value_result;
    class void_result;
    class awaiter;

    std::coroutine_handle<promise_type> handle;

    explicit task(std::coroutine_handle<promise_type> handle) noexcept;

    friend class event_loop;

  public:
    task(const task&) = delete;
    task& operator=(const task&) = delete;
    task(task&& other) noexcept;
    task& operator=(task&& other) noexcept;
    ~task();

    awaiter operator co_await() && noexcept;
    awaiter operator co_await() & = delete;
};

// Starts when first awaited or spawned, and once it completes resumes each awaiter with a reference to its one result.
// Copies refer to one coroutine frame, which the last copy destroys; copies may be made and destroyed on any thread,
// but the task is awaited on the loop thread only. A shared_task<void> also refers to the frame of a shared_task of
// any value type. An exception escaping the coroutine panics event_loop::current().
template <typename value_type> class shared_task {
  public:
    class promise_type;

  private:
    class value_result;
    class void_result;
    class awaiter;

    shared_task_state* state;

    explicit shared_task(shared_task_state* state) noexcept;

    template <typename> friend class shared_task;
    friend class event_loop;
    friend shared_task<void> make_ready_task();

  public:
    shared_task(const shared_task& other) noexcept;
    template <typename other_value_type>
        requires std::is_void_v<value_type>
    shared_task(const shared_task<other_value_type>& other) noexcept;
    shared_task(shared_task&& other) noexcept;
    shared_task& operator=(shared_task other) noexcept;
    ~shared_task();

    awaiter operator co_await() const noexcept;
};

// Once set, schedules every coroutine awaiting it on event_loop::current(); awaiting it after does not suspend. Set and
// await it on the loop thread. Awaiters link into the event, so it does not move, and it must not be destroyed while
// awaited during run.
class event {
    class awaiter;

    awaiter* waiters = nullptr;
    bool is_set = false;

  public:
    event() noexcept = default;
    event(const event&) = delete;
    event& operator=(const event&) = delete;
    ~event();

    void set() noexcept;
    awaiter operator co_await() noexcept;
};

// Awaiting it takes one of its count permits, or waits until release hands one over; waiters take permits in the order
// they started waiting. Release and await it on the loop thread. Awaiters link into the semaphore, so it does not move,
// and it must not be destroyed while awaited during run.
class semaphore {
    class awaiter;

    awaiter* head = nullptr;
    awaiter* tail = nullptr;
    std::size_t count;

  public:
    explicit semaphore(std::size_t count) noexcept;
    semaphore(const semaphore&) = delete;
    semaphore& operator=(const semaphore&) = delete;
    ~semaphore();

    void release() noexcept;
    awaiter operator co_await() noexcept;
};

// Releases a permit of a semaphore when destroyed; the caller acquires the permit before constructing it.
class semaphore_guard {
    semaphore& target;

  public:
    explicit semaphore_guard(semaphore& target) noexcept;
    semaphore_guard(const semaphore_guard&) = delete;
    semaphore_guard& operator=(const semaphore_guard&) = delete;
    ~semaphore_guard();
};

// task with a resolve callback that can set the result outside the event loop.
template <typename value_type> class [[nodiscard]] external_task {
    using stored_type = std::conditional_t<std::is_void_v<value_type>, std::monostate, value_type>;
    struct state;
    using shared_state = std::shared_ptr<state>;
    class awaiter;

    shared_state task_state;

    explicit external_task(shared_state task_state) noexcept;

    void abandon() noexcept;

  public:
    class resolver;

    static std::pair<external_task, resolver> make();

    external_task(const external_task&) = delete;
    external_task& operator=(const external_task&) = delete;
    external_task(external_task&& other) noexcept;
    external_task& operator=(external_task&& other) noexcept;
    ~external_task();

    awaiter operator co_await() && noexcept;
};

// Safe to call from any thread, once. Does nothing once its external_task was destroyed, so the value is dropped.
template <typename value_type> class external_task<value_type>::resolver {
    shared_state task_state;

    explicit resolver(shared_state task_state) noexcept;

    friend class external_task;

  public:
    void resolve(stored_type&& value) const
        requires(!std::is_void_v<value_type>);
    void resolve() const
        requires std::is_void_v<value_type>;
};

class event_loop {
    // A coroutine linked into the ready queue, so scheduling it does not allocate.
    struct ready_node {
        std::coroutine_handle<> handle;
        ready_node* next = nullptr;
    };

    struct spawned_task {
        shared_task<void> root_task;
        ready_node queue_node;
    };

    std::mutex mutex;
    std::condition_variable wake_condition;
    ready_node* ready_front = nullptr;
    ready_node* ready_back = nullptr;
    bool stopping = false;
    std::unordered_map<std::coroutine_handle<>, spawned_task> root_tasks;
    // Written and read on the loop thread only.
    std::exception_ptr exception;
    // A root task's final suspend returns to run, so one resume completes at most one root task.
    std::coroutine_handle<> completed_root_task;
    using timeout_map = std::multimap<std::chrono::steady_clock::time_point, timeout*>;
    // Ordered by deadline. Written and read on the loop thread only.
    timeout_map timeouts;

    void panic(std::exception_ptr thrown) noexcept;
    void destroy_completed_root_task() noexcept;
    void push_ready(ready_node& node) noexcept;
    // Safe to call from any thread. node stays linked until its coroutine is resumed or the loop is destroyed.
    void schedule(ready_node& node) noexcept;
    // Safe to call from any thread.
    void schedule_root_task(shared_task<void> root_task);
    // Requests the cancellation of every timeout whose deadline has passed, without holding mutex.
    void request_expired_timeouts();

    template <typename> friend class task;
    template <typename> friend class shared_task;
    template <typename> friend class external_task;
    friend class event;
    friend class semaphore;
    friend class shared_task_state;
    friend class timeout;
    friend task<void> yield();

  public:
    // The loop running on the calling thread, null outside run.
    static event_loop* current() noexcept;

    // Drops the loop's copies of the remaining root tasks without resuming them.
    ~event_loop();

    // Schedules root_task on the loop unless it has started, and returns it. Safe to call from any thread.
    template <typename value_type> shared_task<value_type> spawn(shared_task<value_type> root_task);
    // Schedules a shared_task that awaits root_task on the loop, and returns it. Safe to call from any thread.
    template <typename value_type> shared_task<value_type> spawn(task<value_type> root_task);
    // Resumes scheduled coroutines on the calling thread until stop, or until a task panics. Returns the panic's
    // exception, or null after stop.
    std::exception_ptr run();
    // Safe to call from any thread.
    void stop() noexcept;
};

// Resumes the calling coroutine after the coroutines scheduled before the call. Await it on the loop thread.
task<void> yield();

/*!
 * @brief A cancellation that the event loop requests after a duration, or as soon as another cancellation is
 * requested.
 *
 * @pre The constructor and the destructor run on the thread of a running event loop.
 */
class timeout {
    class stop_requester {
        std::stop_source source;

      public:
        explicit stop_requester(std::stop_source source) noexcept
        : source(std::move(source)) {}

        void operator()() noexcept {
            this->source.request_stop();
        }
    };

    event_loop& loop;
    std::stop_source source;
    std::stop_callback<stop_requester> cancellation_callback;
    // Empty once the loop has removed the registration at the deadline.
    std::optional<event_loop::timeout_map::iterator> registration;

    friend class event_loop;

  public:
    /*!
     * @param duration The time from now after which the loop requests the cancellation.
     * @param cancellation A cancellation that also requests this cancellation.
     */
    timeout(std::chrono::steady_clock::duration duration, std::stop_token cancellation);
    timeout(const timeout&) = delete;
    timeout& operator=(const timeout&) = delete;
    ~timeout();

    std::stop_token token() const noexcept;
};

/*!
 * @brief Completes after duration, or as soon as cancellation is requested.
 *
 * @pre The task runs on the thread of a running event loop.
 */
task<void> sleep_for(std::chrono::steady_clock::duration duration, std::stop_token cancellation);

/*!
 * @brief The limits of retry.
 */
struct retry_policy {
    /*!
     * @brief The largest number of attempts, at least 1.
     */
    std::size_t attempts;
    /*!
     * @brief The time after which the loop requests the cancellation of one attempt.
     */
    std::chrono::steady_clock::duration attempt_timeout;
    /*!
     * @brief The wait after the first attempt that asked for another attempt. The wait doubles after every further
     * attempt.
     */
    std::chrono::steady_clock::duration first_delay;
    /*!
     * @brief The largest wait between two attempts.
     */
    std::chrono::steady_clock::duration max_delay;
};

/*!
 * @brief The failure of retry.
 */
template <typename error_type> struct retry_error {
    enum class cause_type {
        /*!
         * @brief Every attempt that the policy allows returned a retryable error.
         */
        attempts_exhausted,
        /*!
         * @brief An attempt returned an error that is not retryable.
         */
        not_retryable,
        /*!
         * @brief The cancellation of retry was requested.
         */
        cancelled,
    };

    cause_type cause;
    /*!
     * @brief The error of each attempt that returned one, in the order of the attempts.
     */
    std::vector<error_type> errors;
};

template <typename attempt_task_type> struct attempt_types;

template <typename value_type, typename error_type> struct attempt_types<task<std::expected<value_type, error_type>>> {
    using value = value_type;
    using error = error_type;
};

/*!
 * @brief The type of the value that an attempt function of retry returns in its std::expected.
 */
template <typename attempt_type>
using attempt_value_type = typename attempt_types<std::invoke_result_t<attempt_type&, std::stop_token>>::value;

/*!
 * @brief The type of the error that an attempt function of retry returns in its std::expected.
 */
template <typename attempt_type>
using attempt_error_type = typename attempt_types<std::invoke_result_t<attempt_type&, std::stop_token>>::error;

/*!
 * @brief Runs attempt until an attempt returns a value, until an attempt returns an error that is not retryable,
 * until policy.attempts attempts have completed, or until cancellation is requested.
 *
 * Each attempt receives a cancellation that the loop requests after policy.attempt_timeout, or as soon as
 * cancellation is requested. An attempt cannot tell the two apart, and it can return its cancellation as a retryable
 * error, because the function itself returns cancelled when cancellation is requested. Between two attempts the
 * function waits, first for policy.first_delay and then twice as long after every further attempt, up to
 * policy.max_delay. The wait ends at once when cancellation is requested.
 *
 * @param attempt A function that takes a std::stop_token and returns a task of a std::expected. An attempt that
 * returns a retryable error asks for another attempt. An error whose type has a const member function is_retryable()
 * with a result that converts to bool is retryable when that function returns true. An error of every other type is
 * always retryable.
 * @pre policy.attempts is at least 1.
 * @pre The task runs on the thread of a running event loop.
 * @pre Everything that attempt refers to stays valid until the task completes.
 * @return The value of the first attempt that returned one. Otherwise the reason why no attempt did, with the errors
 * of the attempts. An error that is not retryable is the reason also when cancellation is requested.
 */
template <typename attempt_type>
task<std::expected<attempt_value_type<attempt_type>, retry_error<attempt_error_type<attempt_type>>>>
retry(retry_policy policy, std::stop_token cancellation, attempt_type attempt);

template <typename error_type> bool is_retryable(const error_type& error) {
    if constexpr (requires {
                      { error.is_retryable() } -> std::convertible_to<bool>;
                  }) {
        return error.is_retryable();
    } else {
        return true;
    }
}

template <typename attempt_type>
task<std::expected<attempt_value_type<attempt_type>, retry_error<attempt_error_type<attempt_type>>>>
retry(retry_policy policy, std::stop_token cancellation, attempt_type attempt) {
    using value_type = attempt_value_type<attempt_type>;
    using error_type = attempt_error_type<attempt_type>;
    using failure_type = retry_error<error_type>;
    using cause_type = typename failure_type::cause_type;
    using result_type = std::expected<value_type, failure_type>;
    assert(policy.attempts >= 1);
    std::vector<error_type> errors;
    std::chrono::steady_clock::duration delay = std::min(policy.first_delay, policy.max_delay);
    for (std::size_t attempt_index = 0; attempt_index < policy.attempts; attempt_index++) {
        if (cancellation.stop_requested()) {
            co_return std::unexpected(failure_type{cause_type::cancelled, std::move(errors)});
        }
        std::optional<std::expected<value_type, error_type>> outcome;
        {
            timeout limit(policy.attempt_timeout, cancellation);
            outcome.emplace(co_await attempt(limit.token()));
        }
        if (outcome->has_value()) {
            if constexpr (std::is_void_v<value_type>) {
                co_return result_type();
            } else {
                co_return result_type(std::in_place, std::move(**outcome));
            }
        }
        const bool retryable = is_retryable(outcome->error());
        errors.push_back(std::move(outcome->error()));
        if (!retryable) {
            co_return std::unexpected(failure_type{cause_type::not_retryable, std::move(errors)});
        }
        if (cancellation.stop_requested()) {
            co_return std::unexpected(failure_type{cause_type::cancelled, std::move(errors)});
        }
        if (attempt_index + 1 == policy.attempts) {
            break;
        }
        co_await sleep_for(delay, cancellation);
        delay = std::min(delay * 2, policy.max_delay);
    }
    co_return std::unexpected(failure_type{cause_type::attempts_exhausted, std::move(errors)});
}

/*!
 * @brief Completes once the work that was queued on stream before the task started has finished, whatever work is
 * queued after it.
 *
 * The function waits with cudaStreamAddCallback, which unlike cudaLaunchHostFunc also runs after a CUDA error. The
 * function does not throw.
 *
 * @return Nothing when the work finished without an error. Otherwise the CUDA error of the stream, or the CUDA error
 * of the call that registers the wait.
 */
task<std::expected<void, cudaError_t>> synchronize(cudaStream_t stream);

// Runs root_task as a root task of target and completes with its result once it does. Safe to call from any thread. A
// panic in root_task panics target, and the returned task then never completes.
template <typename value_type> external_task<value_type> run_on(event_loop& target, task<value_type> root_task);

template <typename t> class task<t>::value_result {
    std::optional<t> value;

  public:
    void return_value(t&& returned) {
        value.emplace(std::move(returned));
    }

    t take() {
        return std::move(*value);
    }
};

template <typename t> class task<t>::void_result {
  public:
    void return_void() noexcept {}

    void take() noexcept {}
};

template <typename t>
class task<t>::promise_type : public std::conditional_t<std::is_void_v<t>, void_result, value_result> {
    struct final_awaiter;

    std::coroutine_handle<> continuation;
    bool panicked = false;

    friend class task::awaiter;

  public:
    task get_return_object() noexcept {
        return task(std::coroutine_handle<promise_type>::from_promise(*this));
    }

    std::suspend_always initial_suspend() noexcept {
        return {};
    }

    final_awaiter final_suspend() noexcept {
        return {};
    }

    void unhandled_exception() noexcept {
        panicked = true;
        event_loop::current()->panic(std::current_exception());
    }
};

// A panicked task resumes nothing.
template <typename t> struct task<t>::promise_type::final_awaiter {
    bool await_ready() const noexcept {
        return false;
    }

    std::coroutine_handle<> await_suspend(std::coroutine_handle<promise_type> handle) const noexcept {
        promise_type& promise = handle.promise();
        if (promise.panicked) {
            return std::noop_coroutine();
        }
        assert(promise.continuation);
        return promise.continuation;
    }

    void await_resume() const noexcept {}
};

// Owns the awaited frame, which it destroys when the co_await expression ends.
template <typename t> class task<t>::awaiter {
    std::coroutine_handle<promise_type> handle;

  public:
    explicit awaiter(std::coroutine_handle<promise_type> handle) noexcept
    : handle(handle) {}

    awaiter(const awaiter&) = delete;
    awaiter& operator=(const awaiter&) = delete;

    ~awaiter() {
        if (handle) {
            handle.destroy();
        }
    }

    bool await_ready() const noexcept {
        assert(handle);
        return false;
    }

    std::coroutine_handle<> await_suspend(std::coroutine_handle<> awaiting) noexcept {
        handle.promise().continuation = awaiting;
        return handle;
    }

    t await_resume() {
        return handle.promise().take();
    }
};

template <typename t>
task<t>::task(std::coroutine_handle<promise_type> handle) noexcept
: handle(handle) {}

template <typename t>
task<t>::task(task&& other) noexcept
: handle(std::exchange(other.handle, {})) {}

template <typename t> task<t>& task<t>::operator=(task&& other) noexcept {
    if (this != &other) {
        if (handle) {
            handle.destroy();
        }
        handle = std::exchange(other.handle, {});
    }
    return *this;
}

template <typename t> task<t>::~task() {
    if (handle) {
        handle.destroy();
    }
}

template <typename t> typename task<t>::awaiter task<t>::operator co_await() && noexcept {
    return awaiter(std::exchange(handle, {}));
}

// The part of a shared_task's promise that does not depend on its value type.
class shared_task_state {
    class waiter;

    std::coroutine_handle<> handle;
    std::atomic<std::size_t> reference_count = 1;
    std::atomic<bool> started = false;
    bool spawned = false;
    bool panicked = false;
    bool ended = false;
    waiter* waiters = nullptr;

    void add_reference() noexcept;
    void remove_reference() noexcept;
    // Schedules every awaiter on event_loop::current(), which may be null when nothing awaits.
    void end() noexcept;

    template <typename> friend class shared_task;
    friend class event_loop;
    friend shared_task<void> make_ready_task();
};

class shared_task_state::waiter {
    shared_task_state& target;
    event_loop::ready_node queue_node;
    waiter* next = nullptr;
    bool linked = false;

    friend class shared_task_state;

  public:
    explicit waiter(shared_task_state& target) noexcept
    : target(target) {}

    waiter(const waiter&) = delete;
    waiter& operator=(const waiter&) = delete;
    ~waiter();

    void link(std::coroutine_handle<> awaiting) noexcept;
};

inline void shared_task_state::add_reference() noexcept {
    reference_count.fetch_add(1, std::memory_order_relaxed);
}

template <typename value_type> class shared_task<value_type>::value_result {
    std::optional<value_type> value;

  public:
    void return_value(value_type&& returned) {
        value.emplace(std::move(returned));
    }

    value_type& get_value() noexcept {
        return *value;
    }
};

template <typename value_type> class shared_task<value_type>::void_result {
  public:
    void return_void() noexcept {}
};

template <typename value_type>
class shared_task<value_type>::promise_type
: public shared_task_state,
  public std::conditional_t<std::is_void_v<value_type>, void_result, value_result> {
    struct final_awaiter;

  public:
    shared_task get_return_object() noexcept {
        handle = std::coroutine_handle<promise_type>::from_promise(*this);
        return shared_task(this);
    }

    std::suspend_always initial_suspend() noexcept {
        return {};
    }

    final_awaiter final_suspend() noexcept {
        return {};
    }

    void unhandled_exception() noexcept {
        panicked = true;
        event_loop::current()->panic(std::current_exception());
    }
};

// A panicked task resumes nothing. The frame stays suspended at its end until the last copy destroys it.
template <typename value_type> struct shared_task<value_type>::promise_type::final_awaiter {
    bool await_ready() const noexcept {
        return false;
    }

    void await_suspend(std::coroutine_handle<promise_type> handle) const noexcept {
        promise_type& promise = handle.promise();
        if (promise.panicked) {
            return;
        }
        promise.end();
        if (promise.spawned) {
            event_loop::current()->completed_root_task = handle;
        }
    }

    void await_resume() const noexcept {}
};

// Holds a copy of the awaited task, so its frame outlives the await.
template <typename value_type> class shared_task<value_type>::awaiter {
    shared_task awaited;
    shared_task_state::waiter waiting;

  public:
    explicit awaiter(const shared_task& target) noexcept
    : awaited(target),
      waiting(*target.state) {}

    bool await_ready() const noexcept {
        return awaited.state->ended;
    }

    std::coroutine_handle<> await_suspend(std::coroutine_handle<> awaiting) noexcept {
        waiting.link(awaiting);
        if (awaited.state->started.exchange(true)) {
            return std::noop_coroutine();
        }
        return awaited.state->handle;
    }

    std::add_lvalue_reference_t<value_type> await_resume() const noexcept {
        if constexpr (!std::is_void_v<value_type>) {
            return static_cast<promise_type&>(*awaited.state).get_value();
        }
    }
};

template <typename value_type>
shared_task<value_type>::shared_task(shared_task_state* state) noexcept
: state(state) {}

template <typename value_type>
shared_task<value_type>::shared_task(const shared_task& other) noexcept
: state(other.state) {
    if (state != nullptr) {
        state->add_reference();
    }
}

template <typename value_type>
template <typename other_value_type>
    requires std::is_void_v<value_type>
shared_task<value_type>::shared_task(const shared_task<other_value_type>& other) noexcept
: state(other.state) {
    if (state != nullptr) {
        state->add_reference();
    }
}

template <typename value_type>
shared_task<value_type>::shared_task(shared_task&& other) noexcept
: state(std::exchange(other.state, nullptr)) {}

template <typename value_type> shared_task<value_type>& shared_task<value_type>::operator=(shared_task other) noexcept {
    std::swap(state, other.state);
    return *this;
}

template <typename value_type> shared_task<value_type>::~shared_task() {
    if (state != nullptr) {
        state->remove_reference();
    }
}

template <typename value_type>
typename shared_task<value_type>::awaiter shared_task<value_type>::operator co_await() const noexcept {
    assert(state != nullptr);
    return awaiter(*this);
}

template <typename value_type> shared_task<value_type> event_loop::spawn(shared_task<value_type> root_task) {
    assert(root_task.state != nullptr);
    if (!root_task.state->started.exchange(true)) {
        root_task.state->spawned = true;
        schedule_root_task(root_task);
    }
    return root_task;
}

template <typename value_type> shared_task<value_type> event_loop::spawn(task<value_type> root_task) {
    return spawn([](task<value_type> awaited) -> shared_task<value_type> {
        co_return co_await std::move(awaited);
    }(std::move(root_task)));
}

class event::awaiter {
    event& target;
    event_loop::ready_node queue_node;
    awaiter* next = nullptr;
    bool linked = false;

    friend class event;

  public:
    explicit awaiter(event& target) noexcept
    : target(target) {}

    awaiter(const awaiter&) = delete;
    awaiter& operator=(const awaiter&) = delete;
    ~awaiter();

    bool await_ready() const noexcept {
        return target.is_set;
    }

    void await_suspend(std::coroutine_handle<> awaiting) noexcept;

    void await_resume() const noexcept {}
};

inline event::awaiter event::operator co_await() noexcept {
    return awaiter(*this);
}

class semaphore::awaiter {
    semaphore& target;
    event_loop::ready_node queue_node;
    awaiter* next = nullptr;
    bool linked = false;

    friend class semaphore;

  public:
    explicit awaiter(semaphore& target) noexcept
    : target(target) {}

    awaiter(const awaiter&) = delete;
    awaiter& operator=(const awaiter&) = delete;
    ~awaiter();

    bool await_ready() const noexcept {
        return false;
    }

    // Returns false, resuming the caller at once, when it takes a permit from count.
    bool await_suspend(std::coroutine_handle<> awaiting) noexcept;

    void await_resume() const noexcept {}
};

inline semaphore::awaiter semaphore::operator co_await() noexcept {
    return awaiter(*this);
}

template <typename value_type> struct external_task<value_type>::state {
    std::mutex mutex;
    std::optional<stored_type> value;
    // Its handle is null until awaited.
    event_loop::ready_node waiter;
    event_loop* loop = nullptr;
    bool alive = true;

    // A dropped value is destroyed by the caller after the lock is released, so its destructor never runs under the
    // lock.
    void set_value(stored_type&& resolved) {
        std::lock_guard lock(mutex);
        if (!alive) {
            return;
        }
        assert(!value);
        value.emplace(std::move(resolved));
        if (waiter.handle) {
            loop->schedule(waiter);
        }
    }
};

template <typename value_type> class external_task<value_type>::awaiter {
    pulsarlm::external_task<value_type> external_task;

  public:
    explicit awaiter(pulsarlm::external_task<value_type>&& task) noexcept
    : external_task(std::move(task)) {}

    awaiter(const awaiter&) = delete;
    awaiter& operator=(const awaiter&) = delete;

    bool await_ready() const noexcept {
        assert(external_task.task_state);
        return false;
    }

    bool await_suspend(std::coroutine_handle<> awaiting) {
        state& awaited = *external_task.task_state;
        std::lock_guard lock(awaited.mutex);
        if (awaited.value) {
            return false;
        }
        awaited.waiter.handle = awaiting;
        awaited.loop = event_loop::current();
        return true;
    }

    // The value was written under the state's lock, then the handle scheduled under the loop's lock, so it is visible
    // here without locking.
    value_type await_resume() {
        if constexpr (!std::is_void_v<value_type>) {
            return std::move(*external_task.task_state->value);
        }
    }
};

template <typename value_type>
external_task<value_type>::external_task(shared_state task_state) noexcept
: task_state(std::move(task_state)) {}

template <typename value_type> void external_task<value_type>::abandon() noexcept {
    if (task_state) {
        std::lock_guard lock(task_state->mutex);
        task_state->alive = false;
    }
}

template <typename value_type>
std::pair<external_task<value_type>, typename external_task<value_type>::resolver> external_task<value_type>::make() {
    shared_state task_state = std::make_shared<state>();
    return {external_task(task_state), resolver(task_state)};
}

template <typename value_type>
external_task<value_type>::external_task(external_task&& other) noexcept
: task_state(std::move(other.task_state)) {}

template <typename value_type>
external_task<value_type>& external_task<value_type>::operator=(external_task&& other) noexcept {
    if (this != &other) {
        abandon();
        task_state = std::move(other.task_state);
    }
    return *this;
}

template <typename value_type> external_task<value_type>::~external_task() {
    abandon();
}

template <typename value_type>
typename external_task<value_type>::awaiter external_task<value_type>::operator co_await() && noexcept {
    return awaiter(std::move(*this));
}

template <typename value_type>
external_task<value_type>::resolver::resolver(shared_state task_state) noexcept
: task_state(std::move(task_state)) {}

template <typename value_type>
void external_task<value_type>::resolver::resolve(stored_type&& value) const
    requires(!std::is_void_v<value_type>)
{
    task_state->set_value(stored_type(std::move(value)));
}

template <typename value_type>
void external_task<value_type>::resolver::resolve() const
    requires std::is_void_v<value_type>
{
    task_state->set_value(std::monostate());
}

// The coroutine lambda captures nothing: its frame owns the task and the resolver as parameters.
template <typename value_type> external_task<value_type> run_on(event_loop& target, task<value_type> root_task) {
    auto [result, resolver] = external_task<value_type>::make();
    target.spawn([](task<value_type> awaited, typename external_task<value_type>::resolver resolving) -> task<void> {
        if constexpr (std::is_void_v<value_type>) {
            co_await std::move(awaited);
            resolving.resolve();
        } else {
            resolving.resolve(co_await std::move(awaited));
        }
    }(std::move(root_task), std::move(resolver)));
    return std::move(result);
}

}  // namespace pulsarlm
