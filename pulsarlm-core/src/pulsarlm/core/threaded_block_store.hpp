#pragma once

#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm::core {

/*!
 * @brief A block_store that runs another store on its own thread, so that every thread can call it.
 *
 * Each function passes its work to the event loop of that thread. A task of this store completes on the event loop of
 * its caller. The thread calls the wrapped store, and no other thread does. The calls of one thread reach the wrapped
 * store in the order in which that thread made them.
 *
 * @pre A task of this store runs on the thread of a running event loop.
 */
class threaded_block_store final : public block_store {
  public:
    /*!
     * @brief Starts the thread.
     * @param store The store that the thread runs.
     */
    explicit threaded_block_store(std::unique_ptr<block_store>&& store);
    threaded_block_store(const threaded_block_store&) = delete;
    threaded_block_store& operator=(const threaded_block_store&) = delete;

    /*!
     * @brief Stops the thread.
     * @pre No task of this store is incomplete, and every lease of this store is destroyed.
     */
    ~threaded_block_store() override;

    lease open_lease() override;

    task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) override;

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override;

    task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) override;

    task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    ) override;

    /*!
     * @brief Returns before the wrapped store has released the blocks.
     */
    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override;

    /*!
     * @brief The statistics of the wrapped store. The call blocks the calling thread until the thread of this store
     * has answered.
     * @pre The calling thread is not the thread of this store.
     */
    statistics_type statistics() const override;

  protected:
    /*!
     * @brief Returns before the wrapped store has closed the lease.
     */
    void close_lease(lease::id_type lease_id) noexcept override;

  private:
    using io_result_type = std::expected<void, block_store_io_error>;
    using found_state_type = std::
        expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>;

    /*!
     * @brief Only this->store_thread reads and writes this->wrapped and this->leases.
     */
    std::unique_ptr<block_store> wrapped;
    std::unordered_map<lease::id_type, lease> leases;
    std::atomic<lease::id_type> next_lease_id;
    mutable event_loop loop;
    std::thread store_thread;

    /*!
     * @brief Runs this->loop until the loop stops, then destroys the wrapped leases and the wrapped store.
     */
    void run();
    const lease& wrapped_lease(lease::id_type lease_id) const;
    task<void> open_wrapped_lease(lease::id_type lease_id);
    task<void> close_wrapped_lease(lease::id_type lease_id);
    task<found_state_type>
    find_wrapped_state(lease::id_type lease_id, std::vector<digest> page_digests, std::stop_token cancellation);
    task<io_result_type> read_wrapped_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<io_result_type> write_wrapped_blocks(
        lease::id_type lease_id,
        std::vector<block_key> keys,
        std::vector<std::size_t> block_bytes,
        std::vector<std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    );
    task<io_result_type> write_wrapped_state(
        lease::id_type lease_id,
        digest last_page_digest,
        std::vector<std::byte> record,
        std::vector<block_key> block_keys,
        std::stop_token cancellation
    );
    task<void> release_wrapped_blocks(lease::id_type lease_id, std::vector<block_key> keys);
    task<void> read_wrapped_statistics(std::promise<statistics_type> answer) const;
};

}  // namespace pulsarlm::core
