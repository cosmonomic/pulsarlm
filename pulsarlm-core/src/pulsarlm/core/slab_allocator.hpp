#pragma once

#include <c10/core/Device.h>
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <queue>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "pulsarlm/block_cache_statistics.hpp"
#include "pulsarlm/core/free_list.hpp"

namespace pulsarlm::core {

static constexpr auto ptr_range(std::uintptr_t base, std::size_t step, std::size_t count) {
    return std::views::iota(base, base + count * step) | std::views::stride(step);
}

/*!
 * @brief A slab allocator for blocks of a fixed set of sizes in the memory of one GPU or in pinned host memory.
 *
 * All blocks of one size class come from one pool. A pool is a range of virtual addresses. The size of every pool is
 * the same power of two, and every pool starts at a multiple of that size. Block i of a pool starts at the first
 * address of the pool plus i times the number of bytes in one block of the size class of the pool.
 *
 * After the caller frees a block, the content of the block stays intact until a later allocation reuses the memory of
 * the block. Until then, reclaim can take the block back. Allocations reuse freed memory in least recently freed
 * order.
 */
class slab_allocator {
  public:
    using ptr_type = std::uintptr_t;
    using ptr_range_type = decltype(ptr_range(0, 1, 0));

    /*!
     * The size of a slab is the recommended VMM granularity of device (`CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`).
     *
     * @param device The GPU whose memory contains the blocks, or the CPU device, in which case pinned host memory
     * contains the blocks.
     * @param size_classes The number of bytes in one block of each size class. The index of an entry in this span is
     * the size class id of that size class, and the size class id is also the id of the pool for that size class.
     * @param capacity_bytes The largest amount of physical memory that the slabs of all pools can take together.
     * The size of each pool's range of virtual addresses is capacity_bytes rounded up to a power of two, so that a
     * single pool can contain every slab.
     * @param on_eviction The function that allocate calls with the blocks that an allocation evicts.
     * @pre on_eviction does not call this slab_allocator.
     * @pre The recommended VMM granularity of device is a power of two.
     * @pre size_classes is not empty.
     * @pre size_classes contains no size twice.
     * @pre Every entry of size_classes is at least one byte.
     * @pre A pool contains at most 2^32 − 1 blocks of every size class, so the size of a pool divided by any entry of
     * size_classes is at most 2^32 − 1.
     * @pre capacity_bytes is at least the size of one slab.
     * @throws std::runtime_error When the driver cannot reserve the virtual addresses or cannot create a slab.
     */
    slab_allocator(
        at::Device device,
        std::span<const std::size_t> size_classes,
        std::size_t capacity_bytes,
        std::move_only_function<void(ptr_range_type)> on_eviction
    );
    slab_allocator(const slab_allocator&) = delete;
    slab_allocator& operator=(const slab_allocator&) = delete;
    ~slab_allocator();

    struct allocation_error {
        enum class cause_type {
            /*!
             * @brief The pool has no freed block, and the allocator cannot create a new block. Either there are fewer
             * free slabs than the new block needs, or the new block would end after the end of the pool.
             */
            no_free_slab,
            /*!
             * @brief A CUDA driver call failed while the allocation mapped or unmapped a slab.
             */
            driver_error,
        };

        cause_type cause;
        /*!
         * @brief The result of the failed driver call when cause is driver_error, and CUDA_SUCCESS otherwise.
         */
        CUresult result;
    };

    using allocation_result = std::expected<ptr_type, allocation_error>;

    /*!
     * @brief Allocates a block of the smallest size class whose blocks have at least size bytes.
     *
     * When the pool of that size class has freed blocks, the allocation returns the least recently freed block of the
     * pool. When the pool has no freed block, the allocation takes as many free slabs as the new block needs. The
     * allocation first takes slabs that no pool uses yet, and then the least recently freed slab of any pool.
     *
     * An allocation evicts some blocks, which means that reclaim can no longer take those blocks back after the
     * allocation. The evicted blocks are the allocated block itself, and every block that overlaps a mapped slab that
     * the allocation remapped to an empty slab position, including the blocks that only partly overlap that slab. An
     * unmapped slab contains no data, so remapping an unmapped slab evicts no block. Before allocate returns, allocate
     * calls this->on_eviction with the evicted blocks, also when the allocation fails. Each call receives one run of
     * consecutive blocks of one pool, and each evicted block is in exactly one call.
     *
     * @pre size is at most the largest size class.
     * @return The allocated block, or an allocation_error when the allocator cannot create a new block or when a driver
     * call fails.
     */
    allocation_result allocate(std::size_t size);

    /*!
     * Not implemented.
     *
     * TODO: Implement in the future when needed.
     */
    allocation_result allocate(std::size_t size, std::size_t count);

    /*!
     * @brief Takes back a freed block whose memory no allocation has reused yet, so that the content of the block
     * stays intact.
     *
     * @pre The caller freed block_ptr.
     * @pre No call of this->on_eviction has contained block_ptr since the caller freed block_ptr.
     * @return true when reclaim took the block back. false when an allocation has already reused the memory of the
     * block.
     */
    bool reclaim(ptr_type block_ptr);

    /*!
     * @brief Frees the block at block_ptr. The content of the block stays intact until a later allocation reuses the
     * memory of the block.
     * @pre block_ptr is allocated.
     * @pre No queued GPU work still reads or writes the block.
     */
    void free(ptr_type block_ptr);

    /*!
     * @return The first address of the pool of size class size_class_id.
     */
    ptr_type pool_ptr(std::size_t size_class_id) const;

    using pool_statistics_type = slab_pool_statistics;
    using statistics_type = slab_allocator_statistics;

    /*!
     * @return The current numbers of slabs and blocks. The call takes time in proportion to the number of size
     * classes.
     */
    statistics_type statistics() const;

  private:
    /*!
     * @brief The owner of the physical memory of one slab.
     */
    class slab_handle {
      public:
        /*!
         * @brief The number of allocated blocks that overlap this slab. A block that overlaps two slabs counts in
         * both slabs. An unmapped slab has a pin_count of 0, and every slab with a pin_count of 0 is in
         * slab_allocator::free_slabs.
         */
        std::size_t pin_count;

        /*!
         * @brief Creates a handle that owns no memory. Such a handle marks a slab position where no slab is.
         */
        slab_handle();

        /*!
         * @brief Creates a slab of bytes of physical memory on device. The new slab is not mapped anywhere.
         * @throws std::runtime_error When the driver cannot create the memory.
         */
        slab_handle(std::size_t bytes, at::Device device);

        slab_handle(const slab_handle&) = delete;
        slab_handle& operator=(const slab_handle&) = delete;

        slab_handle(slab_handle&& other) noexcept;
        slab_handle& operator=(slab_handle&& other) noexcept;

        /*!
         * @brief Releases the physical memory of the slab.
         * @pre The slab is not mapped.
         */
        ~slab_handle();

        CUmemGenericAllocationHandle handle() const;

        bool mapped() const;

      private:
        friend class slab_allocator;

        std::optional<CUmemGenericAllocationHandle> handle_opt;
        /*!
         * @brief Whether the slab is mapped at the position of this handle in slab_allocator::slab_handles. Only
         * slab_allocator maps and unmaps slabs.
         */
        bool is_mapped;
    };

    /*!
     * @brief The state of the pool of one size class.
     */
    class size_class {
      public:
        /*!
         * @brief The freed blocks of the pool, by block id within the pool, with the least recently freed block at
         * the front. The capacity of the list covers every block that starts before the end of the highest slab
         * position where the allocator has mapped a slab so far.
         */
        free_list free_blocks;
        /*!
         * @brief The slab positions in the pool where no slab is mapped, with the lowest position first.
         */
        std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> empty_slabs;
        /*!
         * @brief The number of slabs that are mapped in the pool.
         */
        std::size_t mapped_slabs;

        /*!
         * @brief Creates the state of a pool in which no slab is mapped at any of the positions.
         */
        size_class(std::size_t block_bytes, std::uint32_t positions);

        std::size_t block_bytes() const;

      private:
        std::size_t bytes_per_block;
    };

    const at::Device device;
    std::move_only_function<void(ptr_range_type)> on_eviction;

    /*!
     * @brief The first address of the reserved virtual addresses. The constructor reserves the addresses with an
     * alignment of 2^this->pool_shift. Because of that alignment, a block pointer masked with this->pool_mask gives
     * the first address of the block's pool, and a block pointer masked with this->slab_mask gives the first address
     * of the block's slab.
     */
    const ptr_type base_ptr;

    free_list free_slabs;
    std::vector<slab_handle> slab_handles;

    /*!
     * @brief The number of slabs that exist in all pools together. The number is capacity_bytes divided by the size
     * of a slab, rounded down.
     */
    const std::size_t slab_capacity;

    /*!
     * @brief The state of each pool, by size class id.
     */
    std::vector<size_class> size_classes;

    /*!
     * @brief The base 2 logarithm of the slab size.
     */
    const std::size_t slab_shift;
    /*!
     * @brief `~((ptr_type{1} << this->slab_shift) - 1)`.
     */
    const ptr_type slab_mask;

    /*!
     * @brief The base 2 logarithm of the size of each pool. That size is capacity_bytes rounded up to a power of
     * two.
     */
    const std::size_t pool_shift;
    /*!
     * @brief `~((ptr_type{1} << this->pool_shift) - 1)`.
     */
    const ptr_type pool_mask;

    /*!
     * @brief The first and the last slab id of a range of slab positions, both included.
     */
    using slab_id_range_type = std::pair<std::size_t, std::size_t>;
    /*!
     * @brief The slab id of an empty slab position, and the slab id of the free slab that the allocation remaps to
     * that position.
     */
    using slab_remap_type = std::pair<std::size_t, std::size_t>;

    /*!
     * @return The id of the pool of the smallest size class whose blocks have at least size bytes.
     */
    std::size_t find_pool(std::size_t size) const;
    /*!
     * @return The slab ids of the first and the last slab position that block block_id of pool pool_id overlaps.
     */
    slab_id_range_type block_slab_ids(std::size_t pool_id, std::uint32_t block_id) const;
    /*!
     * @return Whether block block_id of pool pool_id exists, which means that the block ends inside the pool and that
     * a slab is mapped at every slab position that the block overlaps.
     */
    bool block_exists(std::size_t pool_id, std::uint32_t block_id) const;
    /*!
     * @brief Adds block block_id of pool pool_id to the pin_count of every slab that the block overlaps. A slab
     * whose pin_count was 0 leaves this->free_slabs.
     */
    void pin_block(std::size_t pool_id, std::uint32_t block_id);
    /*!
     * @brief Removes block block_id of pool pool_id from the pin_count of every slab that the block overlaps. A slab
     * whose pin_count becomes 0 goes to the back of this->free_slabs, in address order.
     */
    void unpin_block(std::size_t pool_id, std::uint32_t block_id);
    /*!
     * @brief Finds the empty slab positions for a new block of pool pool_id, for a pool that has no freed blocks. The
     * new block is the block that overlaps the lowest empty slab position of the pool.
     * @return The slab ids of the first and the last slab position that the new block overlaps. Every empty slab
     * position that the new block overlaps lies in that range, and the other positions in the range have a mapped
     * slab. Empty when the pool has no empty slab position, or when the new block would end after the end of the
     * pool.
     */
    std::optional<slab_id_range_type> find_empty_slab_positions(std::size_t pool_id) const;
    /*!
     * @brief Plans the remaps that give a slab to every empty slab position in slab_ids, without changing any state.
     *
     * When an empty slab position already has an unmapped slab, that slab stays at the position. Every other empty
     * slab position receives the free slab that comes next in this->free_slabs, skipping the slabs in slab_ids.
     *
     * @return One remap for each empty slab position, in the order of the positions, or nothing when
     * this->free_slabs does not contain enough free slabs.
     */
    std::optional<std::vector<slab_remap_type>> plan_slab_remaps(const slab_id_range_type& slab_ids) const;
    /*!
     * @brief Carries out one remap of the plan. When the source slab is mapped, remap_slab unmaps the source
     * slab and evicts the blocks at the position of the source slab. Then remap_slab exchanges the source slab handle
     * with the empty handle at the empty slab position, by std::swap, and maps the slab there.
     *
     * When the driver cannot unmap the source slab, the source slab stays mapped at the position of the source slab,
     * remap_slab evicts no block, and the source slab goes to the back of this->free_slabs, so that the next
     * allocation tries another free slab first.
     *
     * When a later driver call fails, remap_slab undoes this remap only. The position becomes empty again, and the
     * slab goes back to the front of this->free_slabs when the slab is still usable.
     *
     * @return The result of the first driver call that failed, or CUDA_SUCCESS when no call failed.
     */
    CUresult remap_slab(const slab_remap_type& remap, std::vector<ptr_range_type>& evicted_blocks);
    /*!
     * @brief Adds to the free list of pool pool_id every block that overlaps a slab position in slab_ids and that
     * came into existence, with the lowest block at the front.
     */
    void add_new_blocks(std::size_t pool_id, const slab_id_range_type& slab_ids);
    /*!
     * @brief Removes from the free list of the pool every block that overlaps slab position slab_id. Then appends to
     * evicted_blocks the range of every block that overlaps that position and ends inside the pool.
     */
    void evict_blocks(std::size_t slab_id, std::vector<ptr_range_type>& evicted_blocks);
    /*!
     * @brief Merges evicted_blocks into runs of consecutive blocks of one pool, and calls this->on_eviction once for
     * each run. Each block is in exactly one run.
     */
    void report_evictions(std::vector<ptr_range_type>& evicted_blocks);
    /*!
     * @brief Unmaps the slab at slab position slab_id, and records that no slab is mapped at that position. When the
     * driver call fails, unmap_slab changes no state.
     * @return The result of the driver call.
     */
    CUresult unmap_slab(std::size_t slab_id);
    /*!
     * @brief Maps the unmapped slab at slab position slab_id, and makes the slab readable and writable from
     * this->device. When this->device is the CPU device, the slab is also readable and writable from every visible GPU.
     * @return The result of the first driver call that failed, or CUDA_SUCCESS when no call failed.
     */
    CUresult map_slab(std::size_t slab_id);

    constexpr std::size_t block_pool_id(ptr_type block) const {
        return (block - this->base_ptr) >> this->pool_shift;
    }

    constexpr ptr_type block_pool_ptr(ptr_type block) const {
        return block & this->pool_mask;
    }

    constexpr std::size_t block_slab_id(ptr_type block) const {
        return (block - this->base_ptr) >> this->slab_shift;
    }

    constexpr ptr_type block_slab_ptr(ptr_type block) const {
        return block & this->slab_mask;
    }
};

}  // namespace pulsarlm::core
