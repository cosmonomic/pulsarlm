#pragma once

#include <c10/core/Device.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pulsarlm/block_key.hpp"
#include "pulsarlm/core/block_layout.hpp"
#include "pulsarlm/core/slab_allocator.hpp"

namespace pulsarlm::core {

/*!
 * @brief The block cache of one GPU. The cache contains the blocks of the GPU, and the keys that identify the content
 * of those blocks.
 *
 * Each block has a reference count. A block that has references stays in place. When a block has no references, the
 * content of the block stays intact until a later allocation reuses the memory of the block, and until then find can
 * still return the block.
 *
 * A key can be associated with at most one block, and a block can be associated with at most one key.
 *
 * @attention Code that queues GPU work that reads or writes a block must have allocated the block and not yet
 * released it, or must acquire the block beforehand, and must release the block only after that work completes.
 */
class block_cache {
  public:
    using ptr_type = slab_allocator::ptr_type;

    /*!
     * @param device The GPU whose memory contains the blocks.
     * @param layout The block layout of this GPU, which gives the size of the blocks of each cache layer.
     * @param capacity_bytes The largest amount of device memory that all the blocks together can take.
     * @pre layout.size_class_bytes is not empty and contains no size twice.
     * @pre Every entry of layout.size_class_bytes is one of the size classes that slab_allocator accepts.
     * @pre Every entry of layout.size_class_bytes is at most capacity_bytes.
     * @pre capacity_bytes is at least the size of one slab, the recommended VMM granularity of device.
     * @throws std::runtime_error When the driver cannot reserve the memory.
     */
    block_cache(at::Device device, const block_layout& layout, std::size_t capacity_bytes);
    block_cache(const block_cache&) = delete;
    block_cache& operator=(const block_cache&) = delete;

    struct allocation_error {
        enum class cause_type {
            /*!
             * @brief There is no free memory for a block of the cache layer, because blocks that have references take
             * all of that memory.
             */
            no_free_block,
            /*!
             * @brief A CUDA driver call failed.
             */
            driver_error,
        };

        cause_type cause;
        /*!
         * @brief The failed driver call's result when cause is driver_error; CUDA_SUCCESS otherwise.
         */
        CUresult result;
    };

    using allocation_result = std::expected<ptr_type, allocation_error>;

    /*!
     * @brief Allocates a block for cache_layer. The new block has one reference and no associated key.
     *
     * The allocation can reuse the memory of blocks that have no references. After the allocation, find no longer
     * returns the blocks whose memory the allocation reused.
     *
     * @pre cache_layer is below the number of cache layers.
     */
    allocation_result allocate(std::uint16_t cache_layer);

    /*!
     * @brief Finds the block that is associated with key, and adds a reference to that block.
     * @return The block that is associated with key, or nothing when no block is associated with key.
     */
    std::optional<ptr_type> find(const block_key& key);

    /*!
     * @brief Associates key with block, so that find returns block for key.
     * @pre block has at least one reference.
     * @pre No key is associated with block yet.
     * @pre No queued GPU work still writes to block.
     * @return true when key is now associated with block. false when key was already associated with another block;
     * in that case insert changes nothing.
     */
    bool insert(const block_key& key, ptr_type block);

    /*!
     * @brief Adds a reference to block.
     * @pre block has at least one reference.
     */
    void acquire(ptr_type block);

    /*!
     * @brief Removes a reference from block.
     * @pre block has at least one reference.
     */
    void release(ptr_type block);

    /*!
     * @brief Counters since the construction of the cache, and the current sizes of the cache.
     *
     * Each counter vector has one entry for each cache layer, by cache layer.
     */
    struct statistics_type {
        /*!
         * @brief The calls of allocate that returned a block.
         */
        std::vector<std::uint64_t> allocations;  // [cache layers]
        /*!
         * @brief The calls of allocate that returned no_free_block.
         */
        std::vector<std::uint64_t> failed_allocations;  // [cache layers]
        /*!
         * @brief The calls of find that returned a block.
         */
        std::vector<std::uint64_t> cache_hits;  // [cache layers]
        /*!
         * @brief The calls of find that returned a block that had no references before the call.
         */
        std::vector<std::uint64_t> cache_reclaims;  // [cache layers]
        /*!
         * @brief The calls of find that returned nothing.
         */
        std::vector<std::uint64_t> cache_misses;  // [cache layers]
        /*!
         * @brief The calls of insert that returned false.
         */
        std::vector<std::uint64_t> insert_conflicts;  // [cache layers]
        /*!
         * @brief The keys that allocations removed because the allocations reused the memory of the associated blocks.
         */
        std::vector<std::uint64_t> evicted_keys;  // [cache layers]
        /*!
         * @brief The calls of allocate that returned driver_error.
         */
        std::uint64_t driver_errors;
        /*!
         * @brief The blocks that allocations evicted, with or without an associated key.
         */
        std::uint64_t evicted_blocks;
        /*!
         * @brief The number of blocks that have at least one reference now.
         */
        std::size_t referenced_blocks;
        /*!
         * @brief The number of blocks that have an associated key now, with or without references.
         */
        std::size_t keyed_blocks;
        slab_allocator::statistics_type allocator;
    };

    /*!
     * @return The current counters and sizes. The call takes time in proportion to the number of cache layers and
     * size classes.
     */
    statistics_type statistics() const;

  private:
    /*!
     * @brief The reference count of a block, and the key that is associated with the block, if there is one.
     */
    using block_state_type = std::pair<std::uint32_t, std::optional<block_key>>;

    slab_allocator allocator;
    std::vector<std::size_t> layer_block_bytes;
    /*!
     * @brief The state of every block that has a reference or an associated key.
     */
    std::unordered_map<ptr_type, block_state_type> blocks;
    std::unordered_map<block_key, ptr_type, block_key_hash> index;
    /*!
     * @brief The counters of statistics(), and the number of blocks with references. statistics() fills in the other
     * sizes when called.
     */
    statistics_type counters;

    /*!
     * @brief Removes the keys that are associated with the blocks in evicted_blocks.
     *
     * The constructor passes this function to this->allocator as the on_eviction callback, so this->allocator calls
     * this function whenever an allocation evicts blocks.
     */
    void erase_keys(slab_allocator::ptr_range_type evicted_blocks);
};

}  // namespace pulsarlm::core
