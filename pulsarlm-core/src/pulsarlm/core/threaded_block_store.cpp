#include "pulsarlm/core/threaded_block_store.hpp"

#include <atomic>
#include <cassert>
#include <exception>
#include <future>
#include <thread>
#include <unordered_map>
#include <utility>

#include "pulsarlm/event_loop.hpp"

namespace pulsarlm::core {

using io_result_type = std::expected<void, block_store::block_store_io_error>;
using found_state_type = std::
    expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store::block_store_io_error>;

/*!
 * @brief Only this->store_thread reads and writes this->wrapped and this->leases.
 */
struct threaded_block_store::implementation_type {
    std::unique_ptr<block_store> wrapped;
    std::unordered_map<lease::id_type, lease> leases;
    std::atomic<lease::id_type> next_lease_id;
    event_loop loop;
    std::thread store_thread;

    explicit implementation_type(std::unique_ptr<block_store>&& store)
    : wrapped(std::move(store)),
      leases(),
      next_lease_id(0),
      loop(),
      store_thread([this] { this->run(); }) {}

    /*!
     * @brief Runs this->loop until the loop stops, then destroys the wrapped leases and the wrapped store.
     */
    void run() {
        const std::exception_ptr panic = this->loop.run();
        this->leases.clear();
        this->wrapped.reset();
        if (panic != nullptr) {
            std::rethrow_exception(panic);
        }
    }

    const lease& wrapped_lease(lease::id_type lease_id) const {
        const auto found = this->leases.find(lease_id);
        assert(found != this->leases.end());
        return found->second;
    }

    task<void> open_wrapped_lease(lease::id_type lease_id) {
        [[maybe_unused]] const bool inserted = this->leases.try_emplace(lease_id, this->wrapped->open_lease()).second;
        assert(inserted);
        co_return;
    }

    task<void> close_wrapped_lease(lease::id_type lease_id) {
        [[maybe_unused]] const std::size_t erased = this->leases.erase(lease_id);
        assert(erased == 1);
        co_return;
    }

    task<found_state_type>
    find_wrapped_state(lease::id_type lease_id, std::vector<digest> page_digests, std::stop_token cancellation) {
        co_return co_await this->wrapped
            ->find_state(this->wrapped_lease(lease_id), page_digests, std::move(cancellation));
    }

    task<io_result_type> read_wrapped_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) {
        co_return co_await this->wrapped
            ->read_blocks(this->wrapped_lease(lease_id), keys, destinations, stream, std::move(cancellation));
    }

    task<io_result_type> write_wrapped_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::size_t> block_bytes,
        std::vector<std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) {
        co_return co_await this->wrapped
            ->write_blocks(this->wrapped_lease(lease_id), keys, block_bytes, sources, stream, std::move(cancellation));
    }

    task<io_result_type> write_wrapped_state(
        lease::id_type lease_id,
        digest last_page_digest,
        std::vector<std::byte> record,
        std::vector<block_key> block_keys,
        std::stop_token cancellation
    ) {
        co_return co_await this->wrapped->write_state(
            this->wrapped_lease(lease_id),
            last_page_digest,
            std::move(record),
            block_keys,
            std::move(cancellation)
        );
    }

    task<void> release_wrapped_blocks(lease::id_type lease_id, std::vector<block_key> keys) {
        this->wrapped->release_blocks(this->wrapped_lease(lease_id), keys);
        co_return;
    }

    task<void> read_wrapped_statistics(std::promise<statistics_type> answer) {
        answer.set_value(this->wrapped->statistics());
        co_return;
    }
};

threaded_block_store::threaded_block_store(std::unique_ptr<block_store>&& store)
: implementation(std::make_unique<implementation_type>(std::move(store))) {}

threaded_block_store::~threaded_block_store() {
    this->implementation->loop.stop();
    this->implementation->store_thread.join();
}

block_store::lease threaded_block_store::open_lease() {
    const lease::id_type lease_id = this->implementation->next_lease_id.fetch_add(1, std::memory_order_relaxed);
    this->implementation->loop.spawn(this->implementation->open_wrapped_lease(lease_id));
    return lease(*this, lease_id);
}

task<found_state_type> threaded_block_store::find_state(
    const lease& finder,
    std::span<const digest> page_digests,
    std::stop_token cancellation
) {
    assert(finder.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->find_wrapped_state(
            finder.id,
            std::vector<digest>(page_digests.begin(), page_digests.end()),
            std::move(cancellation)
        )
    );
}

task<io_result_type> threaded_block_store::read_blocks(
    const lease& reader,
    std::span<const block_key> keys,
    std::span<const std::uintptr_t> destinations,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(reader.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->read_wrapped_blocks(
            reader.id,
            std::vector<block_key>(keys.begin(), keys.end()),
            std::vector<std::uintptr_t>(destinations.begin(), destinations.end()),
            stream,
            std::move(cancellation)
        )
    );
}

task<io_result_type> threaded_block_store::write_blocks(
    const lease& writer,
    std::span<const block_key> keys,
    std::span<const std::size_t> block_bytes,
    std::span<const std::uintptr_t> sources,
    std::optional<c10::cuda::CUDAStream> stream,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->write_wrapped_blocks(
            writer.id,
            std::vector<block_key>(keys.begin(), keys.end()),
            std::vector<std::size_t>(block_bytes.begin(), block_bytes.end()),
            std::vector<std::uintptr_t>(sources.begin(), sources.end()),
            stream,
            std::move(cancellation)
        )
    );
}

task<io_result_type> threaded_block_store::write_state(
    const lease& writer,
    const digest& last_page_digest,
    std::vector<std::byte>&& record,
    std::span<const block_key> block_keys,
    std::stop_token cancellation
) {
    assert(writer.store == this);
    co_return co_await run_on(
        this->implementation->loop,
        this->implementation->write_wrapped_state(
            writer.id,
            last_page_digest,
            std::move(record),
            std::vector<block_key>(block_keys.begin(), block_keys.end()),
            std::move(cancellation)
        )
    );
}

void threaded_block_store::release_blocks(const lease& owner, std::span<const block_key> keys) noexcept {
    assert(owner.store == this);
    this->implementation->loop.spawn(
        this->implementation->release_wrapped_blocks(owner.id, std::vector<block_key>(keys.begin(), keys.end()))
    );
}

block_store::statistics_type threaded_block_store::statistics() const {
    assert(event_loop::current() != &this->implementation->loop);
    std::promise<statistics_type> answer;
    std::future<statistics_type> answered = answer.get_future();
    this->implementation->loop.spawn(this->implementation->read_wrapped_statistics(std::move(answer)));
    return answered.get();
}

void threaded_block_store::close_lease(lease::id_type lease_id) noexcept {
    this->implementation->loop.spawn(this->implementation->close_wrapped_lease(lease_id));
}

}  // namespace pulsarlm::core
