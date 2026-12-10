#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

/*!
 * @brief A block_store that contains the most recently used blocks in pinned host memory, in front of a backing store.
 *
 * The store is a write-behind cache. Every block of write_blocks that the host memory contains after the call, every
 * state, every release and every close goes to the backing store in the order of the calls, under a lease of the
 * backing store that belongs to the lease of the call. A block that the host memory still contains therefore goes to
 * the backing store again when another lease writes the block. open_lease returns only after every earlier call has
 * reached the backing store.
 *
 * The host memory reuses the memory of the least recently used blocks that have reached the backing store, and
 * read_blocks reads such a block from the backing store again. The host memory contains no states.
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
         * @brief The finished blocks that have not gone to the backing store yet.
         */
        std::size_t pending_backing_store_writes;
    };

    /*!
     * @param descriptors The descriptors of the block layouts of every GPU of the engine.
     * @param capacity_bytes The largest amount of pinned host memory that the blocks take.
     * @param backing_store The store behind the host memory.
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

    task<lease> open_lease(std::span<const digest> page_digests) override;
    task<std::vector<std::span<const std::byte>>>
    read_blocks(lease_id_type lease_id, std::span<const block_key> keys) override;
    void finish_read(lease_id_type lease_id, std::span<const block_key> keys) noexcept override;
    std::vector<std::span<std::byte>> write_blocks(
        lease_id_type lease_id,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes
    ) override;
    void finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept override;
    bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    ) override;
    void release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept override;
    void close_lease(lease_id_type lease_id) noexcept override;
    statistics_type statistics() const override;

    /*!
     * @return The current counters and sizes of the host memory.
     */
    host_statistics_type host_statistics() const;

  private:
    class implementation_type;

    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm
