#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/dense_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>

namespace pulsarlm::ops::testing {

TEST_CASE("small_batch_linear and small_batch_gated_linear match at::linear", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    // Up to 4 tokens run as one kernel, 5 through cuBLAS.
    const int64_t tokens = GENERATE(1, 3, 4, 5);
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor x = at::randn({tokens, 2 * stream_count * hidden_size}, opts);
    // 70 columns leave a CTA's last rows past the weight.
    at::Tensor weight = at::randn({70, 2 * stream_count * hidden_size}, opts) / 20.0;
    at::Tensor gate_up = at::randn({2 * 70, 2 * stream_count * hidden_size}, opts) / 20.0;

    at::Tensor expected = at::linear(x.to(at::kFloat), weight.to(at::kFloat));
    CHECK(
        at::allclose(
            pulsarlm::ops::cuda::small_batch_linear(x, weight).to(at::kFloat),
            expected,
            tolerance(dtype),
            tolerance(dtype)
        )
    );
    at::Tensor projected = at::linear(x.to(at::kFloat), gate_up.to(at::kFloat)).to(dtype);
    CHECK(
        at::allclose(
            pulsarlm::ops::cuda::small_batch_gated_linear<pulsarlm::ops::activation::silu>(x, gate_up).to(at::kFloat),
            pulsarlm::ops::cuda::gated_mul<pulsarlm::ops::activation::silu>(projected).to(at::kFloat),
            tolerance(dtype),
            tolerance(dtype)
        )
    );
}

}  // namespace pulsarlm::ops::testing
