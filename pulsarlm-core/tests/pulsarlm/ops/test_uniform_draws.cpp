#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"
#include "pulsarlm/ops/philox_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

constexpr std::int64_t rows = 8192;

/*!
 * @return The seeds then the draw counts of rows rows, where rows 2k and 2k + 1 have equal seeds and draw counts.
 */
std::vector<std::int64_t> seeds_then_counts() {
    std::vector<std::int64_t> values(2 * rows);
    for (std::int64_t row = 0; row < rows; row++) {
        values[row] = static_cast<std::int64_t>(0x9e3779b97f4a7c15ull * static_cast<std::uint64_t>(row / 2 + 1));
        values[rows + row] = (row / 2) % 13 + ((row / 2) % 2 == 0 ? 0x100000000ll : 0);
    }
    return values;
}

at::Tensor make_draws() {
    return int64_device(seeds_then_counts()).view({2, rows});
}

}  // namespace

TEST_CASE("draw_uniforms draws the uniform of Philox counter (0, noise stream, draw count) under the seed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::int64_t> values = seeds_then_counts();
    for (std::int64_t noise_stream : {0ll, 3ll, 0xffffffffll}) {
        const at::Tensor uniforms = cuda::draw_uniforms(make_draws(), noise_stream).cpu();
        std::vector<float> expected;
        for (std::int64_t row = 0; row < rows; row++) {
            const auto words = philox_draw(
                static_cast<std::uint64_t>(values[row]),
                static_cast<std::uint64_t>(values[rows + row]),
                0,
                static_cast<std::uint32_t>(noise_stream)
            );
            expected.push_back(open_uniform(words[0]));
        }
        REQUIRE(at::equal(uniforms, at::tensor(expected)));
    }
}

TEST_CASE("draw_uniforms draws in (0, 1), equally for equal draws, and differently across noise streams") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor draws = make_draws();
    const at::Tensor stream_0 = cuda::draw_uniforms(draws, 0);
    const at::Tensor stream_1 = cuda::draw_uniforms(draws, 1);
    REQUIRE(stream_0.gt(0.0f).all().item<bool>());
    REQUIRE(stream_0.lt(1.0f).all().item<bool>());
    REQUIRE(at::equal(cuda::draw_uniforms(draws, 0), stream_0));
    const at::Tensor pairs = stream_0.view({rows / 2, 2});
    REQUIRE(at::equal(pairs.select(1, 0), pairs.select(1, 1)));
    REQUIRE(stream_0.ne(stream_1).sum().item<std::int64_t>() > rows * 99 / 100);
}

TEST_CASE("draw_uniforms draws with the mean and the variance of a uniform distribution") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor draws = make_draws();
    const at::Tensor uniforms = cuda::draw_uniforms(draws, 2).view({rows / 2, 2}).select(1, 0).to(at::kDouble);
    REQUIRE(std::abs(uniforms.mean().item<double>() - 0.5) < 0.02);
    REQUIRE(std::abs(uniforms.var().item<double>() - 1.0 / 12.0) < 0.01);
}

}  // namespace pulsarlm::ops::testing
