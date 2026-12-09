#include "pulsarlm/ops/cuda/uniform_draws.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/philox_draws.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace {

constexpr int draw_threads = 128;

}  // namespace

namespace kernel {

// The uniform of a row is the uniform that ops::cuda::gumbel_race draws for token id 0 of the same noise stream.
__global__ void draw_uniforms(
    const std::int64_t* __restrict__ draws,
    std::int64_t rows,
    std::uint32_t noise_stream,
    float* __restrict__ uniforms
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * draw_threads + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const auto seed = static_cast<std::uint64_t>(draws[row]);
    const auto count = static_cast<std::uint64_t>(draws[rows + row]);
    uniforms[row] = open_uniform(philox_draw(seed, count, 0, noise_stream).x);
}

}  // namespace kernel

at::Tensor draw_uniforms(const at::Tensor& draws, std::int64_t noise_stream) {
    check_on_current_device("draw_uniforms", {draws});
    TORCH_CHECK(
        draws.is_cuda() && draws.scalar_type() == at::kLong && draws.dim() == 2 && draws.size(0) == 2 &&
            draws.is_contiguous(),
        "draw_uniforms: draws must be contiguous CUDA int64 [2, rows]"
    );
    TORCH_CHECK(
        noise_stream >= 0 && noise_stream < (1ll << 32),
        "draw_uniforms: noise_stream must be non-negative and fit 32 bits"
    );
    const std::int64_t rows = draws.size(1);
    at::Tensor uniforms = at::empty({rows}, draws.options().dtype(at::kFloat));
    if (rows == 0) {
        return uniforms;
    }
    launch<&kernel::draw_uniforms>(
        dependent,
        cta_count(rows, draw_threads),
        draw_threads,
        draws.data_ptr<std::int64_t>(),
        rows,
        static_cast<std::uint32_t>(noise_stream),
        uniforms.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return uniforms;
}

}  // namespace pulsarlm::ops::cuda
