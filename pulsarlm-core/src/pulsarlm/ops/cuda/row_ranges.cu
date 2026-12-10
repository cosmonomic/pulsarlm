#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/row_ranges.hpp"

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

// One CTA per range.
template <typename element_type>
__global__ void gather_row_ranges(
    const element_type* __restrict__ table,
    int64_t table_columns,
    const int32_t* __restrict__ rows,
    const int32_t* __restrict__ columns,
    const int32_t* __restrict__ offsets,
    element_type* __restrict__ data
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t begin = offsets[blockIdx.x];
    const int64_t count = offsets[blockIdx.x + 1] - begin;
    const element_type* range = table + rows[blockIdx.x] * table_columns + columns[blockIdx.x];
    for (int64_t j = threadIdx.x; j < count; j += copy_threads) {
        data[begin + j] = range[j];
    }
}

}  // namespace kernel

namespace {

template <typename element_type>
void launch_gather_row_ranges(
    const at::Tensor& table,
    const at::Tensor& rows,
    const at::Tensor& columns,
    const at::Tensor& offsets,
    at::Tensor& data
) {
    launch<&kernel::gather_row_ranges<element_type>>(
        dependent,
        rows.size(0),
        copy_threads,
        table.data_ptr<element_type>(),
        table.size(1),
        rows.data_ptr<int32_t>(),
        columns.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        data.data_ptr<element_type>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

at::Tensor gather_row_ranges(
    const at::Tensor& table,
    const at::Tensor& rows,
    const at::Tensor& columns,
    const at::Tensor& offsets,
    std::int64_t capacity
) {
    TORCH_CHECK(
        table.is_cuda() && (table.scalar_type() == at::kLong || table.scalar_type() == at::kInt) && table.dim() == 2 &&
            table.is_contiguous(),
        "gather_row_ranges: table must be a contiguous CUDA int64 or int32 [table rows, table columns] tensor"
    );
    TORCH_CHECK(
        rows.is_cuda() && rows.scalar_type() == at::kInt && rows.dim() == 1 && rows.is_contiguous(),
        "gather_row_ranges: rows must be a contiguous CUDA int32 [ranges] tensor"
    );
    TORCH_CHECK(
        columns.is_cuda() && columns.scalar_type() == at::kInt && columns.dim() == 1 && columns.is_contiguous() &&
            columns.size(0) == rows.size(0),
        "gather_row_ranges: columns must be a contiguous CUDA int32 [ranges] tensor"
    );
    TORCH_CHECK(
        offsets.is_cuda() && offsets.scalar_type() == at::kInt && offsets.dim() == 1 && offsets.is_contiguous() &&
            offsets.size(0) == rows.size(0) + 1,
        "gather_row_ranges: offsets must be a contiguous CUDA int32 [ranges + 1] tensor"
    );
    TORCH_CHECK(
        rows.size(0) <= std::numeric_limits<int>::max(),
        "gather_row_ranges: the number of ranges must fit a 32-bit grid"
    );
    TORCH_CHECK(capacity >= 0, "gather_row_ranges: capacity must not be negative");
    check_on_current_device("gather_row_ranges", {table, rows, columns, offsets});
    at::Tensor data = at::empty({capacity}, table.options());
    if (rows.size(0) == 0 || capacity == 0) {
        return data;
    }
    if (table.scalar_type() == at::kLong) {
        launch_gather_row_ranges<std::int64_t>(table, rows, columns, offsets, data);
    } else {
        launch_gather_row_ranges<std::int32_t>(table, rows, columns, offsets, data);
    }
    return data;
}

}  // namespace pulsarlm::ops::cuda
