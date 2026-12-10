#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

/*!
 * @brief A block_store that contains blocks and states in pinned host memory, in front of an optional backing store.
 *
 * With a backing store, the host memory is a write-behind cache: every finished block and every state goes to the
 * backing store in the order of the calls, and the cache then drops blocks and states to stay within capacity_bytes
 * and reads them from the backing store again when asked. Without a backing store, a dropped block is deleted, and
 * so is every state that names the block.
 */
class host_block_store final : public block_store {
  public:
    /*!
     * @brief Counters and sizes of the host memory, which statistics() does not contain.
     */
    struct host_statistics_type {
        std::size_t capacity_bytes;
        /*!
         * @brief The bytes of pinned host memory that blocks take now.
         */
        std::size_t host_block_bytes;
        /*!
         * @brief The blocks that the store dropped from host memory to stay within capacity_bytes.
         */
        std::uint64_t dropped_blocks;
        /*!
         * @brief The states that the store deleted because the store dropped a block that they name. Always 0 with a
         * backing store.
         */
        std::uint64_t deleted_states;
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
     * @param capacity_bytes The largest amount of pinned host memory that the blocks take.
     * @param backing_store The store behind the host memory, or null.
     * @throws std::runtime_error When the driver cannot pin the host memory.
     */
    host_block_store(std::size_t capacity_bytes, std::unique_ptr<block_store>&& backing_store);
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
};

}  // namespace pulsarlm
