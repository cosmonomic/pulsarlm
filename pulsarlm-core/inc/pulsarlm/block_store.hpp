#pragma once

#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <stop_token>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/digest.hpp"
#include "pulsarlm/task.hpp"

namespace pulsarlm {

/*!
 * @brief A store of blocks and states.
 *
 * A block is the content of one block of a GPU under its block_key. A state is a record of bytes under the digest of
 * the last full page of a history, together with the keys of the blocks that the record names.
 *
 * A lease references blocks. The store does not delete a block that a lease or a stored state references, so every
 * block that a stored state names stays readable for as long as the store contains the state.
 *
 * read_blocks and write_blocks copy between the store and memory of the caller, which is memory of a GPU or host
 * memory. Each implementation states which of the two it accepts.
 *
 * Each implementation states which threads can call it. An implementation that states nothing has one calling thread,
 * and every returned task completes on the event loop of that thread. No function blocks, and no function throws.
 * Every task takes a cancellation, and a task whose cancellation is requested stops waiting and completes with the
 * cause cancelled.
 */
class block_store {
  public:
    /*!
     * @brief The lease of one running request in a store. The request passes its lease to the functions of the store.
     * The destruction of the lease closes the lease, after which the lease references no block.
     *
     * @pre The store outlives the lease.
     * @pre No task of the store that received the lease is incomplete when the lease is destroyed.
     */
    struct lease {
        using id_type = std::uint64_t;

        /*!
         * @brief The store of the lease, or null after a move from this lease.
         */
        block_store* store;
        id_type id;

        lease(block_store& store, id_type id) noexcept;
        lease(const lease&) = delete;
        lease& operator=(const lease&) = delete;
        lease(lease&& other) noexcept;
        lease& operator=(lease&& other) noexcept;
        ~lease();
    };

    /*!
     * @brief The failure of a call of the store.
     */
    struct block_store_io_error {
        enum class cause_type {
            /*!
             * @brief The store has no memory for a block.
             */
            no_memory,
            /*!
             * @brief The cancellation of the call was requested before the call completed.
             */
            cancelled,
            /*!
             * @brief A CUDA call failed.
             */
            driver_error,
            /*!
             * @brief The store cannot read a block or a state that the store contained before.
             */
            store_error,
        };

        /*!
         * @brief The first failure of the call.
         */
        cause_type cause;
        /*!
         * @brief The keys of the blocks that the call did not copy, or of the blocks that the call found missing.
         * Empty when the failure concerns no block.
         */
        std::vector<block_key> keys;

        /*!
         * @return Whether another attempt of the call can succeed, which is the case for the causes no_memory and
         * cancelled.
         */
        bool is_retryable() const noexcept;
    };

    /*!
     * @brief Counters since the construction of the store, and the current sizes of the store.
     */
    struct statistics_type {
        /*!
         * @brief The calls of find_state that found a state.
         */
        std::uint64_t state_hits;
        /*!
         * @brief The calls of find_state that found no state.
         */
        std::uint64_t state_misses;
        /*!
         * @brief The blocks that read_blocks copied to the caller.
         */
        std::uint64_t block_hits;
        /*!
         * @brief The blocks of read_blocks that the store did not copy to the caller.
         */
        std::uint64_t block_misses;
        /*!
         * @brief The blocks that write_blocks copied into the store.
         */
        std::uint64_t block_writes;
        /*!
         * @brief The blocks of write_blocks that the store already contained.
         */
        std::uint64_t duplicate_block_writes;
        /*!
         * @brief The blocks of write_blocks that an error of the call names.
         */
        std::uint64_t failed_block_writes;
        /*!
         * @brief The calls of write_state that stored the state.
         */
        std::uint64_t state_writes;
        /*!
         * @brief The calls of write_state that completed with an error of another cause than cancelled.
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
     * @brief Opens a lease that references no block.
     */
    virtual lease open_lease() = 0;

    /*!
     * @brief Finds the stored state with the longest history, and makes finder reference every block that the state
     * names.
     *
     * The found state is the state under the last digest of page_digests that has a stored state. The store can read
     * every block that the found state names.
     *
     * @param page_digests The digests of the full pages of a history, in order.
     * @return The index in page_digests of the digest of the found state, and the record of that state. Nothing
     * when no digest of page_digests has a stored state, and finder then references the same blocks as before the
     * call. An error with the cause cancelled or store_error when the call did not complete the search.
     */
    virtual task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, block_store_io_error>>
    find_state(const lease& finder, std::span<const digest> page_digests, std::stop_token cancellation) = 0;

    /*!
     * @brief Copies blocks from the store to memory of the caller.
     *
     * @param keys The keys of the blocks.
     * @param destinations The address that receives each block, in the order of keys.
     * @param stream The stream that the copies run on when the addresses are addresses on a GPU, which is the GPU of
     * the stream. Nothing when the addresses are addresses of host memory.
     * @pre reader references the block of every key.
     * @pre The memory at every destination stays valid until the task completes.
     * @return Nothing when the content of every block is at its destination when the task completes. Otherwise an
     * error whose keys are the blocks that the call did not copy.
     */
    virtual task<std::expected<void, block_store_io_error>> read_blocks(
        const lease& reader,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t> destinations,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) = 0;

    /*!
     * @brief Copies blocks from memory of the caller into the store. writer references every block of keys that the
     * store contains when the task completes.
     *
     * The store copies nothing for a block that the store already contains.
     *
     * @param keys The keys of the blocks.
     * @param block_bytes The number of bytes of each block, in the order of keys.
     * @param sources The address of the content of each block, in the order of keys.
     * @param stream The stream that the copies run on when the addresses are addresses on a GPU, which is the GPU of
     * the stream. Nothing when the addresses are addresses of host memory.
     * @pre The memory at every source stays valid and unchanged until the task completes.
     * @return Nothing when the store contains every block when the task completes. Otherwise an error whose keys are
     * the blocks that the store does not contain.
     */
    virtual task<std::expected<void, block_store_io_error>> write_blocks(
        const lease& writer,
        std::span<const block_key> keys,
        std::span<const std::size_t> block_bytes,
        std::span<const std::uintptr_t> sources,
        std::optional<c10::cuda::CUDAStream> stream,
        std::stop_token cancellation
    ) = 0;

    /*!
     * @brief Stores a state, which replaces a stored state under the same page digest.
     *
     * After a call that completes without an error, find_state finds the state. The call does not change the blocks
     * that writer references.
     *
     * @param last_page_digest The digest of the last full page of the history of the state.
     * @param record The bytes of the state.
     * @param block_keys The keys of the blocks that record names.
     * @pre write_blocks or find_state made writer reference the block of every key of block_keys, and writer has not
     * released that block.
     * @return Nothing when the store contains the state. Otherwise an error. The keys of the error are the blocks of
     * block_keys that the store does not contain. An error with the cause cancelled has no keys, and after such an
     * error the store contains the state or does not contain the state.
     */
    virtual task<std::expected<void, block_store_io_error>> write_state(
        const lease& writer,
        const digest& last_page_digest,
        std::vector<std::byte>&& record,
        std::span<const block_key> block_keys,
        std::stop_token cancellation
    ) = 0;

    /*!
     * @brief Removes the reference of owner to each block of keys. A key whose block owner does not reference
     * changes nothing.
     */
    virtual void release_blocks(const lease& owner, std::span<const block_key> keys) noexcept = 0;

    /*!
     * @return The current counters and sizes.
     */
    virtual statistics_type statistics() const = 0;

  protected:
    /*!
     * @brief Closes the lease with the id lease_id, so that the lease references no block. Only the destructor and
     * the move assignment of lease call this function.
     */
    virtual void close_lease(lease::id_type lease_id) noexcept = 0;
};

inline bool block_store::block_store_io_error::is_retryable() const noexcept {
    return this->cause == cause_type::no_memory || this->cause == cause_type::cancelled;
}

inline block_store::lease::lease(block_store& store, id_type id) noexcept
: store(&store),
  id(id) {}

inline block_store::lease::lease(lease&& other) noexcept
: store(std::exchange(other.store, nullptr)),
  id(other.id) {}

inline block_store::lease& block_store::lease::operator=(lease&& other) noexcept {
    if (this != &other) {
        if (this->store != nullptr) {
            this->store->close_lease(this->id);
        }
        this->store = std::exchange(other.store, nullptr);
        this->id = other.id;
    }
    return *this;
}

inline block_store::lease::~lease() {
    if (this->store != nullptr) {
        this->store->close_lease(this->id);
    }
}

}  // namespace pulsarlm
