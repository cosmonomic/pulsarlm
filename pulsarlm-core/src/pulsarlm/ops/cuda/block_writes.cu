#include "pulsarlm/ops/cuda/block_writes.hpp"

#include "pulsarlm/ops/cuda/dependent_launch.cuh"
#include "pulsarlm/ops/cuda/device.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace kernel {

constexpr int block_write_threads = 128;

/*!
 * @return The block among positions[0 .. blocks) that contains position, whose positions ascend.
 */
__device__ __forceinline__ int find_block(const std::int32_t* positions, int blocks, std::int64_t position) {
    int low = 0;
    int high = blocks;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (positions[middle] <= position) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

/*!
 * @brief One CTA per (input token, row) copies the entry of the input token into its block, 16 bytes per thread.
 */
__global__ void __launch_bounds__(block_write_threads) write_blocks(
    const std::uint8_t* __restrict__ source,
    std::int64_t token_stride_bytes,
    std::int64_t row_stride_bytes,
    std::int64_t entry_bytes,
    const std::int32_t* __restrict__ request_offsets,
    const std::int64_t* __restrict__ request_rope_positions,
    const std::int64_t* __restrict__ block_ptrs,
    const std::int32_t* __restrict__ block_rope_positions,
    const std::int32_t* __restrict__ sequence_offsets,
    int requests,
    int rows,
    std::int64_t offset
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x / rows;
    const int row = blockIdx.x % rows;
    if (token >= request_offsets[requests]) {
        return;
    }
    int low = 0;
    int high = requests;
    while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (request_offsets[middle] <= token) {
            low = middle;
        } else {
            high = middle;
        }
    }
    const int r = low;
    const std::int32_t* offsets = sequence_offsets + static_cast<std::int64_t>(row) * (requests + 1);
    const std::int64_t position = request_rope_positions[static_cast<std::int64_t>(row) * requests + r] +
        (token - request_offsets[r]);
    const std::int32_t* positions = block_rope_positions + offsets[r];
    const int block = find_block(positions, offsets[r + 1] - offsets[r], position);
    auto* destination = reinterpret_cast<std::uint8_t*>(block_ptrs[offsets[r] + block] + offset) +
        (position - positions[block]) * entry_bytes;
    const std::uint8_t* entry = source + token * token_stride_bytes + row * row_stride_bytes;
    for (std::int64_t byte = threadIdx.x * 16; byte < entry_bytes; byte += block_write_threads * 16) {
        *reinterpret_cast<uint4*>(destination + byte) = *reinterpret_cast<const uint4*>(entry + byte);
    }
}

}  // namespace kernel

void write_blocks(
    const at::Tensor& source,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_rope_positions,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t offset
) {
    const char* op = "write_blocks";
    TORCH_CHECK(
        source.is_cuda() && request_offsets.is_cuda() && request_rope_positions.is_cuda() &&
            sequence_block_ptrs.is_cuda() && sequence_rope_positions.is_cuda() && sequence_offsets.is_cuda(),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {source,
         request_offsets,
         request_rope_positions,
         sequence_block_ptrs,
         sequence_rope_positions,
         sequence_offsets}
    );
    TORCH_CHECK(source.dim() >= 2, op, ": source must be [input tokens, rows, ...]");
    if (source.size(0) == 0 || source.size(1) == 0) {
        return;
    }
    const at::Tensor first_entry = source.select(0, 0).select(0, 0);
    TORCH_CHECK(
        first_entry.is_contiguous() && source.stride(1) * source.element_size() % 16 == 0 &&
            source.stride(0) * source.element_size() % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(source.data_ptr()) % 16 == 0,
        op,
        ": each entry of source must be contiguous, and the entries must start at multiples of 16 bytes"
    );
    const std::int64_t entry_bytes = first_entry.numel() * source.element_size();
    TORCH_CHECK(entry_bytes % 16 == 0, op, ": an entry must be a multiple of 16 bytes");
    TORCH_CHECK(
        request_offsets.scalar_type() == at::kInt && request_offsets.dim() == 1 && request_offsets.is_contiguous() &&
            request_offsets.size(0) >= 1,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    const std::int64_t rows = source.size(1);
    TORCH_CHECK(
        sequence_offsets.scalar_type() == at::kInt && sequence_offsets.dim() == 2 && sequence_offsets.is_contiguous() &&
            sequence_offsets.size(0) == rows && sequence_offsets.size(1) == requests + 1,
        op,
        ": sequence_offsets must be contiguous int32 [rows, max_running_requests + 1]"
    );
    TORCH_CHECK(
        request_rope_positions.scalar_type() == at::kLong && request_rope_positions.dim() == 2 &&
            request_rope_positions.is_contiguous() && request_rope_positions.size(0) == rows &&
            request_rope_positions.size(1) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [rows, max_running_requests]"
    );
    TORCH_CHECK(
        sequence_block_ptrs.scalar_type() == at::kLong && sequence_block_ptrs.dim() == 1 &&
            sequence_block_ptrs.is_contiguous() && sequence_rope_positions.scalar_type() == at::kInt &&
            sequence_rope_positions.dim() == 1 && sequence_rope_positions.is_contiguous() &&
            sequence_rope_positions.size(0) == sequence_block_ptrs.size(0),
        op,
        ": sequence_block_ptrs and sequence_rope_positions must be contiguous int64 and int32 [sequence blocks]"
    );
    TORCH_CHECK(page_size >= 1 && offset >= 0, op, ": page_size must be positive and offset not negative");
    const std::int64_t ctas = source.size(0) * rows;
    TORCH_CHECK(ctas <= int32_max, op, ": the input tokens times the rows must fit a 32-bit index");
    if (ctas == 0 || requests == 0) {
        return;
    }
    launch_dependent(
        kernel::write_blocks,
        static_cast<int>(ctas),
        kernel::block_write_threads,
        0,
        at::cuda::getCurrentCUDAStream(),
        static_cast<const std::uint8_t*>(source.data_ptr()),
        source.stride(0) * source.element_size(),
        source.stride(1) * source.element_size(),
        entry_bytes,
        request_offsets.data_ptr<std::int32_t>(),
        request_rope_positions.data_ptr<std::int64_t>(),
        sequence_block_ptrs.data_ptr<std::int64_t>(),
        sequence_rope_positions.data_ptr<std::int32_t>(),
        sequence_offsets.data_ptr<std::int32_t>(),
        static_cast<int>(requests),
        static_cast<int>(rows),
        offset
    );
}

}  // namespace pulsarlm::ops::cuda
