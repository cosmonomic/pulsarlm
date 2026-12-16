#pragma once

#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

namespace core {
class host_cache;
}  // namespace core

/*!
 * @brief A block_store that contains the most recently used blocks in pinned host memory, between the engine and a
 * backing store. The store runs on its own thread, and every thread can call the store.
 *
 * The store is a cache that writes through. write_blocks copies each block into the host memory and then into the
 * backing store, and completes with the result of the backing store. find_state, write_state, release_blocks and the
 * close of a lease go to the backing store directly. Each lease has a lease of the backing store, and every call of the
 * backing store receives the cancellation of the call that caused it. A block that the host memory still contains
 * goes to the backing store again when another lease writes the block.
 *
 * The host memory reuses the memory of the least recently used blocks that no call uses, and read_blocks reads such
 * a block from the backing store again. The host memory contains no states.
 *
 * read_blocks and write_blocks accept addresses on a GPU and addresses of host memory. The store calls the backing
 * store with addresses of host memory only.
 *
 * Each function passes its work to the event loop of the thread of the store. The calls of one thread take effect in
 * the order in which that thread made them.
 */
class default_block_store final : public block_store {
  public:
    /*!
     * @brief Starts the thread of the store.
     * @param descriptors The descriptors of the block layouts of every GPU of the engine.
     * @param capacity_bytes The largest amount of pinned host memory that the blocks take.
     * @param backing_store The store behind the host memory, which accepts addresses of host memory.
     * @pre descriptors is not empty.
     * @pre Two descriptors with the same layout id have the same bytes.
     * @pre capacity_bytes is at least the size of one slab, the recommended VMM granularity of host memory.
     * @pre backing_store is not null.
     * @throws std::runtime_error When the driver cannot reserve the memory.
     */
    default_block_store(
        std::span<const block_descriptor> descriptors,
        std::size_t capacity_bytes,
        std::unique_ptr<block_store>&& backing_store
    );
    default_block_store(const default_block_store&) = delete;
    default_block_store& operator=(const default_block_store&) = delete;

    /*!
     * @brief Stops the thread of the store. The thread of the store destroys the backing store.
     * @pre No task of this store is incomplete, and every lease of this store is destroyed.
     */
    ~default_block_store() override;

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
     * @brief Returns before the thread of the store has released the blocks.
     */
    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override;

    /*!
     * @brief Waits until the thread of the store has answered.
     * @pre The calling thread is not the thread of the store.
     */
    statistics_type statistics() const override;

  protected:
    /*!
     * @brief Returns before the thread of the store has closed the lease.
     */
    void close_lease(lease::id_type lease_id) noexcept override;

  private:
    std::atomic<lease::id_type> next_lease_id;
    mutable event_loop loop;
    /*!
     * @brief Only this->store_thread constructs, calls and destroys the cache.
     */
    std::unique_ptr<core::host_cache> cache;
    std::thread store_thread;
};

}  // namespace pulsarlm
