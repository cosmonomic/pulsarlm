#include "pulsarlm/event_loop.hpp"

#include <cuda_runtime_api.h>

#include <cassert>
#include <chrono>
#include <coroutine>
#include <exception>
#include <expected>
#include <memory>
#include <mutex>
#include <stop_token>
#include <utility>

namespace pulsarlm {

namespace {

thread_local event_loop* running = nullptr;

using cuda_resolver = external_task<cudaError_t>::resolver;

event_loop& running_loop() noexcept {
    assert(running != nullptr);
    return *running;
}

void CUDART_CB resolve_synchronized(cudaStream_t, cudaError_t status, void* resolver) {
    std::unique_ptr<cuda_resolver> owned(static_cast<cuda_resolver*>(resolver));
    owned->resolve(std::move(status));
}

}  // namespace

// Outside run, the loop is being destroyed and frames are destroyed in any order, so an event can die before its
// awaiters; it detaches them.
event::~event() {
    assert(waiters == nullptr || event_loop::current() == nullptr);
    for (awaiter* waiter = waiters; waiter != nullptr; waiter = waiter->next) {
        waiter->linked = false;
    }
}

void event::set() noexcept {
    event_loop* loop = event_loop::current();
    assert(loop != nullptr);
    is_set = true;
    awaiter* waiter = std::exchange(waiters, nullptr);
    while (waiter != nullptr) {
        awaiter* following = waiter->next;
        waiter->linked = false;
        loop->schedule(waiter->queue_node);
        waiter = following;
    }
}

// A frame destroyed while awaiting, after a panic or with its loop, unlinks its awaiter.
event::awaiter::~awaiter() {
    if (!linked) {
        return;
    }
    awaiter** link = &target.waiters;
    while (*link != this) {
        link = &(*link)->next;
    }
    *link = next;
}

void event::awaiter::await_suspend(std::coroutine_handle<> awaiting) noexcept {
    queue_node.handle = awaiting;
    linked = true;
    next = std::exchange(target.waiters, this);
}

semaphore::semaphore(std::size_t count) noexcept
: count(count) {}

// Outside run, the loop is being destroyed and frames are destroyed in any order, so a semaphore can die before its
// awaiters; it detaches them.
semaphore::~semaphore() {
    assert(head == nullptr || event_loop::current() == nullptr);
    for (awaiter* waiter = head; waiter != nullptr; waiter = waiter->next) {
        waiter->linked = false;
    }
}

// The permit passes to the first waiter without going through count. Outside run, the loop is being destroyed and a
// semaphore_guard in one of its frames releases; the waiters' frames are destroyed too, so the permit goes to count.
void semaphore::release() noexcept {
    awaiter* waiter = head;
    event_loop* loop = event_loop::current();
    if (waiter == nullptr || loop == nullptr) {
        count++;
        return;
    }
    head = waiter->next;
    if (head == nullptr) {
        tail = nullptr;
    }
    waiter->linked = false;
    loop->schedule(waiter->queue_node);
}

bool semaphore::awaiter::await_suspend(std::coroutine_handle<> awaiting) noexcept {
    if (target.count > 0) {
        target.count--;
        return false;
    }
    queue_node.handle = awaiting;
    linked = true;
    if (target.tail == nullptr) {
        target.head = this;
    } else {
        target.tail->next = this;
    }
    target.tail = this;
    return true;
}

// A frame destroyed while awaiting, after a panic or with its loop, unlinks its awaiter.
semaphore::awaiter::~awaiter() {
    if (!linked) {
        return;
    }
    awaiter* previous = nullptr;
    awaiter** link = &target.head;
    while (*link != this) {
        previous = *link;
        link = &(*link)->next;
    }
    *link = next;
    if (target.tail == this) {
        target.tail = previous;
    }
}

semaphore_guard::semaphore_guard(semaphore& target) noexcept
: target(target) {}

semaphore_guard::~semaphore_guard() {
    target.release();
}

void shared_task_state::remove_reference() noexcept {
    if (reference_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::coroutine_handle<> frame = handle;
        frame.destroy();
    }
}

void shared_task_state::end() noexcept {
    ended = true;
    waiter* awaiting = std::exchange(waiters, nullptr);
    assert(awaiting == nullptr || event_loop::current() != nullptr);
    while (awaiting != nullptr) {
        waiter* following = awaiting->next;
        awaiting->linked = false;
        event_loop::current()->schedule(awaiting->queue_node);
        awaiting = following;
    }
}

// A frame destroyed while awaiting, after a panic or with its loop, unlinks its waiter.
shared_task_state::waiter::~waiter() {
    if (!linked) {
        return;
    }
    waiter** link = &target.waiters;
    while (*link != this) {
        link = &(*link)->next;
    }
    *link = next;
}

void shared_task_state::waiter::link(std::coroutine_handle<> awaiting) noexcept {
    queue_node.handle = awaiting;
    linked = true;
    next = std::exchange(target.waiters, this);
}

shared_task<void> make_ready_task() {
    shared_task<void> ready = []() -> shared_task<void> { co_return; }();
    ready.state->started = true;
    ready.state->handle.resume();
    return ready;
}

event_loop* event_loop::current() noexcept {
    return running;
}

// Root tasks are dropped after unlocking: destroying a frame can lock an external_task's shared state, and resolve
// locks the shared state before the loop.
event_loop::~event_loop() {
    decltype(root_tasks) remaining;
    {
        std::lock_guard lock(mutex);
        ready_front = nullptr;
        ready_back = nullptr;
        remaining.swap(root_tasks);
    }
}

void event_loop::panic(std::exception_ptr thrown) noexcept {
    if (exception == nullptr) {
        exception = std::move(thrown);
    }
}

// The root task is dropped after unlocking, as in ~event_loop.
void event_loop::destroy_completed_root_task() noexcept {
    decltype(root_tasks)::node_type completed;
    {
        std::lock_guard lock(mutex);
        completed = root_tasks.extract(std::exchange(completed_root_task, {}));
    }
}

void event_loop::push_ready(ready_node& node) noexcept {
    node.next = nullptr;
    if (ready_back == nullptr) {
        ready_front = &node;
    } else {
        ready_back->next = &node;
    }
    ready_back = &node;
}

void event_loop::schedule(ready_node& node) noexcept {
    std::lock_guard lock(mutex);
    push_ready(node);
    wake_condition.notify_one();
}

void event_loop::schedule_root_task(shared_task<void> root_task) {
    std::coroutine_handle<> handle = root_task.state->handle;
    std::lock_guard lock(mutex);
    auto [it, inserted] = root_tasks.try_emplace(handle, spawned_task{std::move(root_task), {.handle = handle}});
    assert(inserted);
    push_ready(it->second.queue_node);
    wake_condition.notify_one();
}

// The source is copied before the request, because a stop callback can destroy the timeout or register another one.
void event_loop::request_expired_timeouts() {
    if (this->timeouts.empty()) {
        return;
    }
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    while (!this->timeouts.empty() && this->timeouts.begin()->first <= now) {
        timeout& expired = *this->timeouts.begin()->second;
        std::stop_source source = expired.source;
        expired.registration.reset();
        this->timeouts.erase(this->timeouts.begin());
        source.request_stop();
    }
}

std::exception_ptr event_loop::run() {
    assert(running == nullptr);
    running = this;
    while (exception == nullptr) {
        this->request_expired_timeouts();
        ready_node* resuming;
        {
            std::unique_lock lock(mutex);
            auto ready = [this] { return stopping || ready_front != nullptr; };
            if (this->timeouts.empty()) {
                wake_condition.wait(lock, ready);
            } else {
                wake_condition.wait_until(lock, this->timeouts.begin()->first, ready);
            }
            if (stopping) {
                break;
            }
            resuming = std::exchange(ready_front, nullptr);
            ready_back = nullptr;
        }
        // A node lives in its coroutine's frame, which resuming can destroy, so next is read first.
        while (resuming != nullptr && exception == nullptr) {
            std::coroutine_handle<> handle = resuming->handle;
            resuming = resuming->next;
            handle.resume();
            if (completed_root_task) {
                destroy_completed_root_task();
            }
        }
    }
    running = nullptr;
    return exception;
}

void event_loop::stop() noexcept {
    std::lock_guard lock(mutex);
    stopping = true;
    wake_condition.notify_one();
}

task<void> yield() {
    struct awaiter {
        event_loop::ready_node queue_node;

        bool await_ready() const noexcept {
            return false;
        }

        void await_suspend(std::coroutine_handle<> awaiting) noexcept {
            queue_node.handle = awaiting;
            event_loop::current()->schedule(queue_node);
        }

        void await_resume() const noexcept {}
    };
    co_await awaiter{};
}

timeout::timeout(std::chrono::steady_clock::duration duration, std::stop_token cancellation)
: loop(running_loop()),
  source(),
  cancellation_callback(std::move(cancellation), stop_requester(this->source)),
  registration(this->loop.timeouts.emplace(std::chrono::steady_clock::now() + duration, this)) {}

timeout::~timeout() {
    if (this->registration) {
        this->loop.timeouts.erase(*this->registration);
    }
}

std::stop_token timeout::token() const noexcept {
    return this->source.get_token();
}

task<void> sleep_for(std::chrono::steady_clock::duration duration, std::stop_token cancellation) {
    timeout limit(duration, std::move(cancellation));
    auto [done, resolver] = external_task<void>::make();
    std::stop_callback wake(limit.token(), [resolver] { resolver.resolve(); });
    co_await std::move(done);
}

task<std::expected<void, cudaError_t>> synchronize(cudaStream_t stream) {
    auto [done, resolver] = external_task<cudaError_t>::make();
    auto owned = std::make_unique<cuda_resolver>(std::move(resolver));
    const cudaError_t registration_status = cudaStreamAddCallback(stream, resolve_synchronized, owned.get(), 0);
    if (registration_status != cudaSuccess) {
        co_return std::unexpected(registration_status);
    }
    owned.release();
    const cudaError_t status = co_await std::move(done);
    if (status != cudaSuccess) {
        co_return std::unexpected(status);
    }
    co_return {};
}

}  // namespace pulsarlm
