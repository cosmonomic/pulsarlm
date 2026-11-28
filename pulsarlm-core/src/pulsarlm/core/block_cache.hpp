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

#include "pulsarlm/core/slab_allocator.hpp"
#include "pulsarlm/digest.hpp"

namespace pulsarlm::core {

/*!
 * @brief The key that identifies the content of a block.
 *
 * The key is made of the digest of the page that the block contains, the cache layer that the content belongs to,
 * and the KV head that the content belongs to.
 */
struct block_key {
    digest page_digest;
    std::uint16_t cache_layer;
    std::uint16_t kv_head;

    friend bool operator==(const block_key& a, const block_key& b) noexcept = default;
};

struct block_key_hash {
    std::size_t operator()(const block_key& key) const noexcept;
};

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
     * @param layer_block_bytes The bytes of one block of each cache layer.
     * @param pool_size_bytes The largest amount of device memory that all the blocks together can take.
     * @pre layer_block_bytes is not empty.
     * @pre Every entry of layer_block_bytes is one of the size classes that slab_allocator accepts.
     * @pre Every entry of layer_block_bytes is at most pool_size_bytes.
     * @throws std::runtime_error When the driver cannot reserve the memory.
     */
    block_cache(at::Device device, std::span<const std::size_t> layer_block_bytes, std::size_t pool_size_bytes);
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
     * @brief Removes the keys that are associated with the blocks in evicted_blocks.
     *
     * The constructor passes this function to this->allocator as the on_eviction callback, so this->allocator calls
     * this function whenever an allocation evicts blocks.
     */
    void erase_keys(slab_allocator::ptr_range_type evicted_blocks);
};

}  // namespace pulsarlm::core
