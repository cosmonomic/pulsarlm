#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

/*!
 * @brief A store of blocks and states in host memory or behind it.
 *
 * A block is the content of one block of a GPU under its block_key. A state is a record of bytes under the digest of
 * the last full page of a history, together with the keys of the blocks that the record names.
 *
 * A lease references blocks. The store does not delete a block that a lease or a stored state references.
 *
 * The engine calls every function from the thread of its event loop, and every returned task completes on that loop.
 * No function blocks.
 */
class block_store {
  public:
    using lease_id_type = std::uint64_t;

    struct lease {
        lease_id_type id;
        /*!
         * @brief The position in page_digests of the head of the found state, or nothing when no state was found.
         */
        std::optional<std::size_t> head_position;
        /*!
         * @brief The record of the found state. Empty when no state was found.
         */
        std::vector<std::byte> record;
        /*!
         * @brief The keys of the blocks that the found state names, as write_state received them.
         */
        std::vector<block_key> block_keys;
    };

    /*!
     * @brief Counters since the construction of the store, and the current sizes of the store.
     */
    struct statistics_type {
        /*!
         * @brief The calls of open_lease that found a state.
         */
        std::uint64_t state_hits;
        /*!
         * @brief The calls of open_lease that found no state.
         */
        std::uint64_t state_misses;
        /*!
         * @brief The blocks that read_blocks returned host memory for.
         */
        std::uint64_t block_hits;
        /*!
         * @brief The blocks that read_blocks returned an empty span for.
         */
        std::uint64_t block_misses;
        /*!
         * @brief The blocks that write_blocks returned host memory for.
         */
        std::uint64_t block_writes;
        /*!
         * @brief The blocks of write_blocks that the store already had.
         */
        std::uint64_t duplicate_block_writes;
        /*!
         * @brief The blocks of write_blocks that the store had no memory for.
         */
        std::uint64_t failed_block_writes;
        /*!
         * @brief The calls of write_state that returned true.
         */
        std::uint64_t state_writes;
        /*!
         * @brief The calls of write_state that returned false.
         */
        std::uint64_t failed_state_writes;
        /*!
         * @brief The number of blocks in the store now.
         */
        std::size_t stored_blocks;
        /*!
         * @brief The number of bytes of the blocks in the store now.
         */
        std::size_t stored_block_bytes;
        /*!
         * @brief The number of states in the store now.
         */
        std::size_t stored_states;
        /*!
         * @brief The number of open leases now.
         */
        std::size_t open_leases;
    };

    virtual ~block_store() = default;

    /*!
     * @brief Opens a lease on the stored state with the longest history.
     *
     * The found state is the state whose head is the last digest of page_digests that has a stored state. The new
     * lease references every block that the found state names. Without a found state the lease references nothing.
     *
     * @param page_digests The digests of the full pages of a history, in order.
     */
    virtual task<lease> open_lease(std::span<const digest> page_digests) = 0;

    /*!
     * @brief Reads blocks into host memory.
     *
     * @param keys The keys of the blocks.
     * @pre lease_id references the block of every key.
     * @return The host memory of each block, in the order of keys, or an empty span for a block that the store
     * cannot read. The memory stays valid and unchanged until finish_read for the same lease and keys.
     */
    virtual task<std::vector<std::span<const std::byte>>>
    read_blocks(lease_id_type lease_id, std::span<const block_key> keys) = 0;

    /*!
     * @brief Ends the use of the host memory that read_blocks returned for lease_id and keys. A key that read_blocks
     * returned an empty span for changes nothing.
     */
    virtual void finish_read(lease_id_type lease_id, std::span<const block_key> keys) noexcept = 0;

    /*!
     * @brief Starts the write of blocks. lease_id references every block of keys that the store has after the call.
     *
     * @param keys The keys of the blocks.
     * @param block_bytes The number of bytes of each block, in the order of keys.
     * @return The host memory that the caller fills for each block, in the order of keys. The span is empty for a
     * block that the store already has, and for a block that the store has no memory for.
     */
    virtual std::vector<std::span<std::byte>>
    write_blocks(lease_id_type lease_id, std::span<const block_key> keys, std::span<const std::size_t> block_bytes) = 0;

    /*!
     * @brief Ends the write of blocks. The content of the host memory that write_blocks returned for lease_id and
     * keys is complete, and read_blocks returns these blocks from now on. A key that write_blocks returned an empty
     * span for changes nothing.
     */
    virtual void finish_write(lease_id_type lease_id, std::span<const block_key> keys) noexcept = 0;

    /*!
     * @brief Stores a state, which replaces a stored state with the same head.
     *
     * After a successful call, open_lease finds the state. The call does not change the blocks that lease_id
     * references.
     *
     * @param head The digest of the last full page of the history of the state.
     * @param record The bytes of the state.
     * @param block_keys The keys of the blocks that record names.
     * @return false when lease_id does not reference the block of a key of block_keys, or when the write of such a
     * block is unfinished. The call then changes nothing. lease_id does not reference a block that write_blocks had no
     * memory for.
     */
    virtual bool write_state(
        lease_id_type lease_id,
        const digest& head,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys
    ) = 0;

    /*!
     * @brief Removes the reference of lease_id to each block of keys. A key whose block lease_id does not reference
     * changes nothing.
     *
     * @pre No read and no write of lease_id for a block of keys is unfinished.
     */
    virtual void release_blocks(lease_id_type lease_id, std::span<const block_key> keys) noexcept = 0;

    /*!
     * @brief Closes a lease. The lease references nothing afterwards, and lease_id is invalid.
     * @pre No read and no write of lease_id is unfinished.
     */
    virtual void close_lease(lease_id_type lease_id) noexcept = 0;

    /*!
     * @return The current counters and sizes.
     */
    virtual statistics_type statistics() const = 0;
};

}  // namespace pulsarlm
