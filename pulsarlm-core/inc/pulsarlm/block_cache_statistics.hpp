#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm {

/*!
 * @brief The sizes of the pool of one size class of a slab allocator.
 */
struct slab_pool_statistics {
    std::size_t block_bytes;
    /*!
     * @brief The number of slabs that are mapped in the pool now.
     */
    std::size_t mapped_slabs;
    /*!
     * @brief The number of freed blocks on the free list of the pool now.
     */
    std::size_t free_blocks;
};

/*!
 * @brief The current sizes of a slab allocator.
 */
struct slab_allocator_statistics {
    /*!
     * @brief The number of slabs that exist in all pools together.
     */
    std::size_t slab_capacity;
    /*!
     * @brief The number of slabs that contain no allocated block now, in any pool, mapped or not.
     */
    std::size_t free_slabs;
    /*!
     * @brief One entry for each size class, by size class id.
     */
    std::vector<slab_pool_statistics> pools;
};

/*!
 * @brief Counters since the construction of the cache, and the current sizes of the cache.
 *
 * Each counter vector has one entry for each layout, in the order of the descriptors.
 */
struct block_cache_statistics {
    /*!
     * @brief The calls of allocate that returned a block.
     */
    std::vector<std::uint64_t> allocations;  // [layouts]
    /*!
     * @brief The calls of allocate that returned no_free_block.
     */
    std::vector<std::uint64_t> failed_allocations;  // [layouts]
    /*!
     * @brief The calls of find that returned a block.
     */
    std::vector<std::uint64_t> cache_hits;  // [layouts]
    /*!
     * @brief The calls of find that returned a block that had no references before the call.
     */
    std::vector<std::uint64_t> cache_reclaims;  // [layouts]
    /*!
     * @brief The calls of find that returned nothing.
     */
    std::vector<std::uint64_t> cache_misses;  // [layouts]
    /*!
     * @brief The calls of insert that returned false.
     */
    std::vector<std::uint64_t> insert_conflicts;  // [layouts]
    /*!
     * @brief The keys that allocations removed because the allocations reused the memory of the associated blocks.
     */
    std::vector<std::uint64_t> evicted_keys;  // [layouts]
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
    slab_allocator_statistics allocator;
};

}  // namespace pulsarlm
