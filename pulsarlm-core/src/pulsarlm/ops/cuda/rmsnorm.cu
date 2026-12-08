#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/rmsnorm.hpp"
#include "pulsarlm/ops/cuda/rmsnorm.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <climits>

// RMSNorm over the last dimension:
//   y = x / sqrt(mean(x^2) + eps) * weight
//
// One block per row, block-stride reduction.

namespace pulsarlm::ops::cuda {
namespace kernel {

template <typename scalar_type, typename weight_type>
__global__ void rmsnorm(
    const scalar_type* __restrict__ x,
    const weight_type* __restrict__ weight,
    scalar_type* __restrict__ y,
    int64_t dim,
    double eps
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float sums[];
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * dim;
    normalize_row(x + offset, weight, y + offset, dim, static_cast<float>(eps), sums);
}

}  // namespace kernel

at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "rmsnorm: inputs must be CUDA tensors");
    check_on_current_device("rmsnorm", {x, weight});
    TORCH_CHECK(
        weight.scalar_type() == x.scalar_type() || weight.scalar_type() == at::kFloat,
        "rmsnorm: the weight's dtype must be x's or float32"
    );
    TORCH_CHECK(
        weight.dim() == 1 && weight.size(0) == x.size(-1),
        "rmsnorm: weight must be [dim] matching the last axis of x"
    );
    TORCH_CHECK(x.size(-1) <= INT_MAX, "rmsnorm: the last axis of x must have at most INT_MAX elements");
    if (x.numel() == 0) {
        return at::empty_like(x);
    }

    auto xc = x.contiguous();
    auto wc = weight.contiguous();
    auto y = at::empty_like(xc);

    const int64_t dim = xc.size(-1);
    const int64_t rows = xc.numel() / dim;
    // The kernel's tree reduction requires a power-of-two thread count.
    const int64_t max_threads = std::min<int64_t>(1024, dim);
    int threads = 1;
    while (threads < max_threads) {
        threads <<= 1;
    }
    const size_t smem = static_cast<size_t>(threads) * sizeof(float);

    dispatch<floating_dtypes>("rmsnorm", {xc.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        if (wc.scalar_type() == xc.scalar_type()) {
            launch<&kernel::rmsnorm<scalar_type, scalar_type>>(
                dependent,
                rows,
                cta_shape{.threads = static_cast<unsigned>(threads), .smem = smem},
                xc.data_ptr<scalar_type>(),
                wc.data_ptr<scalar_type>(),
                y.data_ptr<scalar_type>(),
                dim,
                eps
            );
        } else {
            launch<&kernel::rmsnorm<scalar_type, float>>(
                dependent,
                rows,
                cta_shape{.threads = static_cast<unsigned>(threads), .smem = smem},
                xc.data_ptr<scalar_type>(),
                wc.data_ptr<float>(),
                y.data_ptr<scalar_type>(),
                dim,
                eps
            );
        }
    });
    return y;
}

}  // namespace pulsarlm::ops::cuda
