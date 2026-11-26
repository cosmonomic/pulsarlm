#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ArrayRef.h>
#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

#include "pulsarlm/core/free_list.hpp"

namespace pulsarlm::core {

/*!
 * @brief LRU block allocator using slabs.
 *
 * Each size class has its own reserved virtual range, and block id `b` of size class `c` starts at the start address of
 * that range plus `b × size_class_bytes[c]`. Each range spans at most 2^32 blocks, so every block id fits in a
 * `std::uint32_t`. When `slab_bytes` is not a multiple of a size class, the ids whose bytes cross a slab boundary are
 * never in use.
 *
 * A block with a reference stays in place. The content of a block with no references survives until an allocate
 * reuses the block; allocate reuses the least recently released block first. There is no record of what a block
 * contains.
 *
 * @attention Code that queues GPU work that reads or writes a block must have allocated the block and not yet
 * released it, or must acquire the block beforehand, and must release the block only after that work completes.
 */
class block_allocator {
  public:
    /*!
     * @param device The GPU whose memory contains the blocks.
     * @param size_class_bytes The bytes of one block of each size class, each a multiple of 128.
     * @param bytes The memory for all blocks. There are `bytes / slab_bytes` slabs, where `slab_bytes` is the least
     * common multiple of the VMM granularity and every size class, or `bytes / 256` rounded down to the VMM
     * granularity when that is smaller; in that case there is a `TORCH_WARN` with `slab_bytes` and the bytes each
     * slab wastes.
     * @throws std::invalid_argument When a size class is not a multiple of 128 bytes, or bytes holds no slab.
     * @throws std::runtime_error When the driver cannot reserve a virtual range or create a slab.
     */
    block_allocator(at::Device device, std::span<const std::size_t> size_class_bytes, std::size_t bytes);
    block_allocator(const block_allocator&) = delete;
    block_allocator& operator=(const block_allocator&) = delete;
    ~block_allocator();

    /*!
     * @brief The result of an allocate.
     */
    struct allocation {
        /*!
         * @brief A block with one reference; its previous content is discarded.
         */
        std::uint32_t block_id;
        /*!
         * @brief The blocks of another size class whose content the allocate discarded when it took their slab; an
         * empty range otherwise.
         */
        std::uint32_t discarded_size_class_id;
        std::ranges::iota_view<std::uint32_t, std::uint32_t> discarded_block_ids;
    };

    /*!
     * @return A block of size_class_id; empty when every slab contains a referenced block.
     */
    std::optional<allocation> allocate(std::uint32_t size_class_id);
    /*!
     * @brief Adds one reference to the block.
     */
    void acquire(std::uint32_t size_class_id, std::uint32_t block_id);
    /*!
     * @brief Removes one reference from the block.
     */
    void release(std::uint32_t size_class_id, std::uint32_t block_id);
    /*!
     * @param block_counts One entry per size class, in size class order.
     * @return Whether block_counts[c] allocations of every size class c would all succeed, counting each class's
     * blocks with no references and the slabs with no referenced block; a block with a reference does not count, even
     * when its holder is about to release it.
     */
    bool can_allocate(std::span<const std::uint32_t> block_counts) const;

    /*!
     * @brief A view of every block of size_class_id at one byte offset within each block.
     *
     * Entry `b` along the first dimension is block id `b`. The tensor's address stays fixed for the allocator's
     * lifetime, and only blocks of mapped slabs are accessible.
     * @param offset The byte offset within each block.
     * @param sizes The sizes of the per-block tensor.
     * @param dtype The dtype of the per-block tensor.
     * @return A tensor of shape `[range bytes / size_class_bytes, sizes...]` with a stride of `size_class_bytes`
     * bytes on its first dimension.
     */
    at::Tensor blocks(
        std::uint32_t size_class_id,
        std::size_t offset,
        at::IntArrayRef sizes,
        at::ScalarType dtype
    ) const;

    /*!
     * @brief Queues on stream a copy of block `block_ids[i]` of size_class_id into `host_blocks[i]`, each copy one
     * block of `size_class_bytes`.
     * @param host_blocks Pointers into pinned memory that must stay valid until the copies finish.
     */
    void read(
        std::uint32_t size_class_id,
        std::span<const std::uint32_t> block_ids,
        std::span<std::byte* const> host_blocks,
        c10::cuda::CUDAStream stream
    );
    /*!
     * @brief Queues on stream a copy of `host_blocks[i]` into block `block_ids[i]` of size_class_id, each copy one
     * block of `size_class_bytes`.
     * @param host_blocks Pointers into pinned memory that must stay valid until the copies finish.
     */
    void write(
        std::uint32_t size_class_id,
        std::span<const std::uint32_t> block_ids,
        std::span<const std::byte* const> host_blocks,
        c10::cuda::CUDAStream stream
    );
    /*!
     * @brief Queues on stream a copy of block `from[i]` of size_class_id into block `to[i]`.
     */
    void copy(
        std::uint32_t size_class_id,
        std::span<const std::uint32_t> from,
        std::span<const std::uint32_t> to,
        c10::cuda::CUDAStream stream
    );

  private:
    class size_class {
      public:
        std::vector<std::uint32_t> position_slab_ids;
        std::vector<std::uint32_t> reference_counts;
        free_list free_blocks;

        /*!
         * @brief Reserves the class's virtual range of range_bytes, aligned to slab_bytes.
         */
        size_class(std::size_t block_bytes, std::size_t range_bytes, std::size_t slab_bytes);
        size_class(const size_class&) = delete;
        size_class& operator=(const size_class&) = delete;
        size_class(size_class&& other) noexcept;
        size_class& operator=(size_class&& other) noexcept;
        /*!
         * @brief Frees the virtual range; no slab may be mapped into it.
         */
        ~size_class();

        std::size_t block_bytes() const;
        CUdeviceptr start_address() const;

      private:
        std::size_t bytes_per_block;
        CUdeviceptr range_start;
        std::size_t range_bytes;
    };

    class slab_handle {
      public:
        std::uint32_t referenced_block_count;

        slab_handle(std::size_t bytes, at::Device device);
        slab_handle(const slab_handle&) = delete;
        slab_handle& operator=(const slab_handle&) = delete;
        slab_handle(slab_handle&& other) noexcept;
        slab_handle& operator=(slab_handle&& other) noexcept;
        ~slab_handle();

        /*!
         * @return The virtual address of the slab's mapping; 0 when the slab is unmapped.
         */
        CUdeviceptr address() const;
        std::uint32_t size_class_id() const;
        std::uint32_t position() const;

        /*!
         * @brief Unmaps the slab when it is mapped, then maps it at address, readable and writable from its device,
         * as slab position position of size_class_id.
         */
        void remap(CUdeviceptr address, std::uint32_t size_class_id, std::uint32_t position);

      private:
        CUmemGenericAllocationHandle handle;
        CUdeviceptr mapped_address;
        std::uint32_t mapped_size_class_id;
        std::uint32_t mapped_position;
        std::size_t bytes;
        at::Device device;
    };

    at::Device device;
    std::size_t slab_bytes;
    /*!
     * @brief Declared before slabs, so that every slab unmaps before any virtual range is freed.
     */
    std::vector<size_class> size_classes;
    std::vector<slab_handle> slabs;
    free_list free_slabs;

    /*!
     * @return The id of the physical slab that contains block block_id of size_class_id.
     */
    std::uint32_t find_slab_id(std::uint32_t size_class_id, std::uint32_t block_id) const;
};

}  // namespace pulsarlm::core
