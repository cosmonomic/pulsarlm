#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ArrayRef.h>
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <vector>

#include "pulsarlm/core/free_list.hpp"

namespace pulsarlm::core {

static constexpr auto ptr_range(std::uintptr_t base, std::size_t step, std::size_t count) {
    return std::views::iota(base, base + count * step) | std::views::stride(step);
}

/*!
 * @brief LRU slab allocator.
 *
 * Blocks of the same sizes are guaranteed to be in the same lower 2^k address space, aligned to sizes,
 * where 2^k is the pool size rounded up to the nearest power of 2.
 *
 * Freed blocks can be reclaimed if they haven't been reallocted by others.
 */
class slab_allocator {
  public:
    using ptr_type = std::uintptr_t;
    using ptr_range_type = decltype(ptr_range(0, 1, 0));

    /*!
     * The slab size is the recommended VMM granularity of device (`CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`).
     *
     * @param device The GPU whose memory contains the blocks.
     * @param size_classes The bytes of one block of each pool, indexed by size class id, which is also the pool id.
     * @param pool_size_bytes The most physical memory that the slabs of all pools take together. Each pool's window
     * of virtual addresses is pool_size_bytes rounded up to a power of two, so that one pool can hold every slab.
     * @pre The recommended VMM granularity of device is a power of two.
     * @pre size_classes is not empty and has no duplicates.
     * @pre pool_size_bytes holds at least one slab.
     * @throws std::runtime_error When the driver cannot reserve a virtual range or create a slab.
     */
    slab_allocator(at::Device device, std::span<const std::size_t> size_classes, std::size_t pool_size_bytes);
    slab_allocator(const slab_allocator&) = delete;
    slab_allocator& operator=(const slab_allocator&) = delete;
    ~slab_allocator();

    struct allocation {
        ptr_type address;
        /*!
         * @brief The free blocks whose content the allocation destroyed: every block that overlaps the slab the
         * allocation took from another pool, including the blocks that straddle its edges. Empty when the block came
         * from its pool's free list or from a slab that was never mapped.
         */
        ptr_range_type evicted_blocks;
    };

    struct allocation_error {
        // TODO: figure out if there are useful info we can put there.
    };

    using allocation_result = std::expected<allocation, allocation_error>;

    /*!
     * @brief Allocates a block of the smallest size class that holds size bytes.
     *
     * @pre size is at most the largest size class.
     * @return The block and the blocks the allocation evicted; an allocation_error when the size class's pool has no
     * free block, no slab is free, and slab_capacity slabs exist.
     */
    allocation_result allocate(std::size_t size);

    /*!
     * Not implemented.
     *
     * TODO: Implement in the future when needed.
     */
    allocation_result allocate(std::size_t size, std::size_t count);

    /*!
     * Reclaim a freed address.
     *
     * @return true if successful, false otherwise.
     */
    bool reclaim(ptr_type block_address);

    /*!
     * Add block_address to the free list, free'd and reused when an allocation needs it.
     * @param block_address the address to free.
     */
    void free(ptr_type block_address);

    /*!
     * @return The start address of size_class_id's pool.
     */
    ptr_type pool_ptr(std::size_t size_class_id) const;

  private:
    /*!
     * @brief Handle to a slab, that owns the physical memory.
     */
    class slab_handle {
      public:
        /*!
         * @brief The number of the slab's blocks that are not in any free list, counting a block that straddles.
         * A mapped slab with a pin_count of 0 is in free_slabs; an unmapped slab has a pin_count of 0.
         */
        std::size_t pin_count;

        /*!
         * @brief Owns nothing; marks a virtual slab position with no slab mapped.
         */
        slab_handle();

        /*!
         * @brief Creates bytes of physical memory on device.
         * @throws std::runtime_error When the driver cannot create the memory.
         */
        slab_handle(std::size_t bytes, at::Device device, ptr_type address);

        slab_handle(const slab_handle&) = delete;
        slab_handle& operator=(const slab_handle&) = delete;

        slab_handle(slab_handle&& other) noexcept;
        slab_handle& operator=(slab_handle&& other) noexcept;

        /*!
         * @brief Releases the physical memory; the slab must not be mapped.
         */
        ~slab_handle();

        CUmemGenericAllocationHandle handle() const;

        bool mapped() const;

      private:
        std::optional<CUmemGenericAllocationHandle> handle_opt;
    };

    /*!
     * @brief The state of one pool, the slabs of one size class.
     */
    class size_class {
      public:
        /*!
         * @brief The pool's free blocks, least recently freed first, indexed by block id within the pool; its
         * capacity covers every block that starts below extent.
         */
        free_list free_blocks;
        /*!
         * @brief The slab positions below extent with no slab mapped.
         */
        free_list empty_slabs;
        /*!
         * @brief The number of slab positions from the start of the pool's window up to one past the highest
         * position mapped so far; it never shrinks.
         */
        std::size_t extent;

        explicit size_class(std::size_t block_bytes);

        std::size_t block_bytes() const;

      private:
        std::size_t bytes_per_block;
    };

    const at::Device device;

    /*!
     * @brief The start of the reserved range; the constructor passes 2^pool_shift as the alignment to
     * cuMemAddressReserve, so that masking a block address with pool_mask or slab_mask gives the start of its pool
     * or slab.
     */
    const ptr_type base_ptr;

    free_list free_slabs;
    std::vector<slab_handle> slab_handles;

    /*!
     * @brief The most slabs that exist at once across all pools, pool_size_bytes as passed in divided by the slab
     * size, rounded down.
     */
    const std::size_t slab_capacity;

    /*!
     * @brief Indexed by size class id, which is also the pool id.
     */
    std::vector<size_class> size_classes;

    /*!
     * @brief The base 2 logarithm of the slab size.
     */
    const std::size_t slab_shift;
    /*!
     * @brief `~((ptr_type{1} << slab_shift) - 1)`.
     */
    const ptr_type slab_mask;

    /*!
     * @brief The base 2 logarithm of each pool's window, pool_size_bytes rounded up to a power of two.
     */
    const std::size_t pool_shift;
    /*!
     * @brief `~((ptr_type{1} << pool_shift) - 1)`.
     */
    const ptr_type pool_mask;

    constexpr std::size_t block_pool_id(ptr_type block) const {
        return (block - base_ptr) >> pool_shift;
    }

    constexpr ptr_type block_pool_ptr(ptr_type block) const {
        return block & pool_mask;
    }

    constexpr std::size_t block_slab_id(ptr_type block) const {
        return (block - base_ptr) >> slab_shift;
    }

    constexpr ptr_type block_slab_ptr(ptr_type block) const {
        return block & slab_mask;
    }
};

}  // namespace pulsarlm::core
