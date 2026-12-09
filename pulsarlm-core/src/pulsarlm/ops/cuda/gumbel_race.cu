#include "pulsarlm/ops/cuda/gumbel_race.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/philox_draws.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <limits>

namespace pulsarlm::ops::cuda {
namespace {

constexpr int race_threads = 256;
constexpr int64_t race_elements_per_cta = 16 * 4 * race_threads;

}  // namespace

namespace kernel {

// A larger key is a larger score, then a smaller token id. The high 32 bits order as signed integers in the same way
// as the scores order as floats, so that the keys order as signed 64-bit integers, which is how at::max compares them.
__device__ __forceinline__ long long race_key(float score, int64_t token) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ordered = bits & 0x80000000u ? bits ^ 0x7fffffffu : bits;
    return static_cast<long long>((static_cast<unsigned long long>(ordered) << 32) | (0xffffffffull - token));
}

// CTA (row, chunk) races the race_elements_per_cta scores of the chunk and merges the largest key into best[row] by
// atomicMax. The noise of token id first_column + column comes from the Philox draw of quad (first_column + column) / 4,
// so a token id draws the same noise in every split of the vocabulary.
template <typename scalar_type>
__global__ void gumbel_race(
    const scalar_type* __restrict__ scores,
    const float* __restrict__ temperatures,
    const int64_t* __restrict__ draws,
    int64_t rows,
    int64_t columns,
    int64_t first_column,
    uint32_t noise_stream,
    long long* __restrict__ best
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t row = blockIdx.y;
    const scalar_type* row_scores = scores + row * columns;
    const float temperature = temperatures[row];
    const auto seed = static_cast<uint64_t>(draws[row]);
    const auto count = static_cast<uint64_t>(draws[rows + row]);
    const int64_t first_quad = blockIdx.x * (race_elements_per_cta / 4);
    const int64_t end_quad = min(first_quad + race_elements_per_cta / 4, (columns + 3) / 4);

    long long local = std::numeric_limits<long long>::min();
    for (int64_t quad = first_quad + threadIdx.x; quad < end_quad; quad += race_threads) {
        uint32_t bits[4] = {};
        if (temperature > 0.0f) {
            const uint4 random = philox_draw(seed, count, static_cast<uint32_t>(first_column / 4 + quad), noise_stream);
            bits[0] = random.x;
            bits[1] = random.y;
            bits[2] = random.z;
            bits[3] = random.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t column = quad * 4 + j;
            if (column < columns) {
                float score = static_cast<float>(row_scores[column]);
                if (temperature > 0.0f) {
                    score = score / temperature - logf(-logf(open_uniform(bits[j])));
                }
                local = max(local, race_key(score, first_column + column));
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local = max(local, __shfl_down_sync(0xffffffff, local, offset));
    }
    if (threadIdx.x % 32 == 0) {
        atomicMax(best + row, local);
    }
}

}  // namespace kernel

at::Tensor gumbel_race(
    const at::Tensor& scores,
    const at::Tensor& temperatures,
    const at::Tensor& draws,
    std::int64_t first_column,
    std::int64_t noise_stream
) {
    check_on_current_device("gumbel_race", {scores, temperatures, draws});
    TORCH_CHECK(
        scores.is_cuda() && scores.dim() == 2 && scores.is_contiguous(),
        "gumbel_race: scores must be contiguous CUDA [rows, columns]"
    );
    const int64_t rows = scores.size(0);
    const int64_t columns = scores.size(1);
    TORCH_CHECK(
        first_column >= 0 && first_column % 4 == 0 && first_column + columns < (1ll << 32),
        "gumbel_race: first_column must be a non-negative multiple of 4, and every token id must fit 32 bits"
    );
    TORCH_CHECK(
        noise_stream >= 0 && noise_stream < (1ll << 32),
        "gumbel_race: noise_stream must be non-negative and fit 32 bits"
    );
    TORCH_CHECK(
        temperatures.device() == scores.device() && temperatures.scalar_type() == at::kFloat &&
            temperatures.dim() == 1 && temperatures.size(0) == rows && temperatures.is_contiguous(),
        "gumbel_race: temperatures must be fp32 [rows]"
    );
    TORCH_CHECK(
        draws.device() == scores.device() && draws.scalar_type() == at::kLong && draws.dim() == 2 &&
            draws.size(0) == 2 && draws.size(1) == rows && draws.is_contiguous(),
        "gumbel_race: draws must be int64 [2, rows]"
    );
    at::Tensor best = at::full({rows}, std::numeric_limits<std::int64_t>::min(), draws.options());
    if (rows == 0 || columns == 0) {
        return best;
    }
    const dim3 grid(
        static_cast<unsigned>((columns + race_elements_per_cta - 1) / race_elements_per_cta),
        static_cast<unsigned>(rows)
    );
    dispatch<floating_dtypes>("gumbel_race", {scores.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::gumbel_race<scalar_type>>(
            dependent,
            grid,
            race_threads,
            scores.data_ptr<scalar_type>(),
            temperatures.data_ptr<float>(),
            draws.data_ptr<int64_t>(),
            rows,
            columns,
            first_column,
            static_cast<uint32_t>(noise_stream),
            reinterpret_cast<long long*>(best.data_ptr<int64_t>())
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return best;
}

}  // namespace pulsarlm::ops::cuda
