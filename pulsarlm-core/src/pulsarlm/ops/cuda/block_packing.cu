#include "pulsarlm/ops/block_packing.hpp"
#include "pulsarlm/ops/cuda/dependent_launch.cuh"
#include "pulsarlm/ops/cuda/device.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <limits>

namespace pulsarlm::ops::cuda {
namespace {

constexpr int copy_threads = 256;

}  // namespace

namespace kernel {

__device__ __forceinline__ void copy_vectors(const uint4* __restrict__ from, uint4* __restrict__ to, int64_t vectors) {
    for (int64_t i = threadIdx.x; i < vectors; i += copy_threads) {
        to[i] = from[i];
    }
}

// One CTA per block.
__global__ void pack_blocks(
    const int64_t* __restrict__ block_ptrs,
    const int64_t* __restrict__ data_offsets,
    unsigned char* __restrict__ data
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t begin = data_offsets[blockIdx.x];
    const int64_t end = data_offsets[blockIdx.x + 1];
    const auto* block = reinterpret_cast<const uint4*>(block_ptrs[blockIdx.x]);
    copy_vectors(block, reinterpret_cast<uint4*>(data + begin), (end - begin) / 16);
}

// One CTA per block.
__global__ void unpack_blocks(
    const unsigned char* __restrict__ data,
    const int64_t* __restrict__ block_ptrs,
    const int64_t* __restrict__ data_offsets
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t begin = data_offsets[blockIdx.x];
    const int64_t end = data_offsets[blockIdx.x + 1];
    auto* block = reinterpret_cast<uint4*>(block_ptrs[blockIdx.x]);
    copy_vectors(reinterpret_cast<const uint4*>(data + begin), block, (end - begin) / 16);
}

}  // namespace kernel

namespace {

void check_blocks(const char* op, const at::Tensor& block_ptrs, const at::Tensor& data_offsets) {
    TORCH_CHECK(
        block_ptrs.is_cuda() && block_ptrs.scalar_type() == at::kLong && block_ptrs.dim() == 1 &&
            block_ptrs.is_contiguous(),
        op,
        ": block_ptrs must be a contiguous CUDA int64 [blocks] tensor"
    );
    TORCH_CHECK(
        data_offsets.is_cuda() && data_offsets.scalar_type() == at::kLong && data_offsets.dim() == 1 &&
            data_offsets.is_contiguous() && data_offsets.size(0) == block_ptrs.size(0) + 1,
        op,
        ": data_offsets must be a contiguous CUDA int64 [blocks + 1] tensor"
    );
    TORCH_CHECK(
        block_ptrs.size(0) <= std::numeric_limits<int>::max(),
        op,
        ": the number of blocks must fit a 32-bit grid"
    );
    check_on_current_device(op, {block_ptrs, data_offsets});
}

}  // namespace

at::Tensor pack_blocks(const at::Tensor& block_ptrs, const at::Tensor& data_offsets, std::int64_t total_bytes) {
    check_blocks("pack_blocks", block_ptrs, data_offsets);
    TORCH_CHECK(total_bytes >= 0, "pack_blocks: total_bytes must not be negative");
    at::Tensor data = at::empty({total_bytes}, block_ptrs.options().dtype(at::kByte));
    if (block_ptrs.size(0) == 0) {
        return data;
    }
    launch_dependent(
        kernel::pack_blocks,
        static_cast<int>(block_ptrs.size(0)),
        copy_threads,
        0,
        at::cuda::getCurrentCUDAStream(),
        block_ptrs.data_ptr<int64_t>(),
        data_offsets.data_ptr<int64_t>(),
        data.data_ptr<unsigned char>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return data;
}

void unpack_blocks(const at::Tensor& data, const at::Tensor& block_ptrs, const at::Tensor& data_offsets) {
    check_blocks("unpack_blocks", block_ptrs, data_offsets);
    TORCH_CHECK(
        data.is_cuda() && data.scalar_type() == at::kByte && data.dim() == 1 && data.is_contiguous(),
        "unpack_blocks: data must be a contiguous CUDA uint8 [bytes] tensor"
    );
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(data.data_ptr()) % 16 == 0,
        "unpack_blocks: data must start at a multiple of 16 bytes"
    );
    check_on_current_device("unpack_blocks", {data});
    if (block_ptrs.size(0) == 0) {
        return;
    }
    launch_dependent(
        kernel::unpack_blocks,
        static_cast<int>(block_ptrs.size(0)),
        copy_threads,
        0,
        at::cuda::getCurrentCUDAStream(),
        data.data_ptr<unsigned char>(),
        block_ptrs.data_ptr<int64_t>(),
        data_offsets.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace pulsarlm::ops::cuda
