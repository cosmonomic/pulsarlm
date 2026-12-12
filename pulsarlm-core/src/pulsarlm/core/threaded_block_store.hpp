#pragma once

#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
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
    struct implementation_type;
    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm::core
