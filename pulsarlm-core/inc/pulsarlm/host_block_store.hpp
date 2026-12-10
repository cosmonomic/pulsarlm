#pragma once

#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

/*!
 * @brief A block_store that contains the most recently used blocks in pinned host memory, between the engine and a
 * backing store.
 *
 * The store is a write-behind cache. Every block of write_blocks that the host memory contains when the call
 * completes, every state and every release goes to the backing store in the order of the calls, under a lease of the
 * backing store that belongs to the lease of the call. A block that the host memory still contains therefore goes to
 * the backing store again when another lease writes the block. find_state and write_state complete only after every
 * earlier call has reached the backing store.
 *
 * The host memory reuses the memory of the least recently used blocks that have reached the backing store, and
 * read_blocks reads such a block from the backing store again. The host memory contains no states.
 *
 * read_blocks and write_blocks accept addresses on a GPU and addresses of host memory. The store calls the backing
 * store with addresses of host memory only.
 *
 * @attention The engine destroys the store after its event loop has stopped, or while no call waits to reach the
 * backing store.
 */
class host_block_store final : public block_store {
  public:
    /*!
     * @brief Counters and sizes of the host memory, which statistics() does not contain.
     */
    struct host_statistics_type {
        std::size_t capacity_bytes;
        /*!
         * @brief The bytes of the blocks that the host memory contains now.
         */
        std::size_t host_block_bytes;
        /*!
         * @brief The blocks whose host memory the store reused for other blocks.
         */
        std::uint64_t dropped_blocks;
        /*!
         * @brief The blocks of read_blocks that the store read from the backing store.
         */
        std::uint64_t backing_store_block_reads;
        /*!
         * @brief The written blocks that have not gone to the backing store yet.
         */
        std::size_t pending_backing_store_writes;
    };

    /*!
     * @param descriptors The descriptors of the block layouts of every GPU of the engine.
     * @param capacity_bytes The largest amount of pinned host memory that the blocks take.
     * @param backing_store The store behind the host memory, which accepts addresses of host memory.
     * @pre descriptors is not empty.
     * @pre Two descriptors with the same layout id have the same bytes.
     * @pre capacity_bytes is at least the size of one slab, the recommended VMM granularity of host memory.
     * @pre backing_store is not null.
     * @throws std::runtime_error When the driver cannot reserve the memory.
     */
    host_block_store(
        std::span<const block_descriptor> descriptors,
        std::size_t capacity_bytes,
        std::unique_ptr<block_store>&& backing_store
    );
    host_block_store(const host_block_store&) = delete;
    host_block_store& operator=(const host_block_store&) = delete;
    ~host_block_store() override;

    lease open_lease() override;
    task<std::expected<std::optional<std::vector<std::byte>>, block_store_io_error>>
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
    void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept override;
    statistics_type statistics() const override;

    /*!
     * @return The current counters and sizes of the host memory.
     */
    host_statistics_type host_statistics() const;

  protected:
    void close_lease(lease::id_type lease_id) noexcept override;

  private:
    class implementation_type;

    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm
