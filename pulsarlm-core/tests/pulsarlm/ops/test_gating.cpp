#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/dense_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

namespace pulsarlm::ops::testing {

TEST_CASE("sigmoid_gated_add and sigmoid_gated round as the ATen ops do", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor x = at::randn({token_count, hidden_size}, opts);
    at::Tensor y = at::randn({token_count, hidden_size}, opts);
    at::Tensor logits = at::randn({token_count, 3}, opts);
    CHECK(
        at::equal(
            pulsarlm::ops::cuda::sigmoid_gated_add(x, logits.narrow(1, 2, 1), y),
            x + at::sigmoid(logits.narrow(1, 2, 1)) * y
        )
    );

    at::Tensor heads = at::randn({token_count, 3, 2 * hidden_size}, opts);
    at::Tensor o = at::randn({token_count, 3, hidden_size}, opts);
    at::Tensor gate = heads.narrow(-1, hidden_size, hidden_size);
    CHECK(at::equal(pulsarlm::ops::cuda::sigmoid_gated(o, gate), o * at::sigmoid(gate)));
    CHECK(
        at::equal(
            pulsarlm::ops::cuda::sigmoid_gated(o.view({token_count, -1}), gate.reshape({token_count, -1})),
            o.view({token_count, -1}) * at::sigmoid(gate.reshape({token_count, -1}))
        )
    );
}

TEST_CASE("gated_mul with silu multiplies silu of the gate half by the up half", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    at::Tensor x = at::randn({token_count, 2 * hidden_size}, at::device(at::kCUDA).dtype(dtype));

    at::Tensor got = pulsarlm::ops::cuda::gated_mul<pulsarlm::ops::activation::silu>(x);

    at::Tensor expected = at::silu(x.narrow(1, 0, hidden_size)) * x.narrow(1, hidden_size, hidden_size);
    CHECK(at::allclose(got.to(at::kFloat), expected.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
}

TEST_CASE("gated_mul with gelu_tanh multiplies gelu_tanh of the gate half by the up half", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    at::Tensor x = at::randn({token_count, 2 * hidden_size}, at::device(at::kCUDA).dtype(dtype));

    at::Tensor got = pulsarlm::ops::cuda::gated_mul<pulsarlm::ops::activation::gelu_tanh>(x);

    at::Tensor expected = at::gelu(x.narrow(1, 0, hidden_size), "tanh") * x.narrow(1, hidden_size, hidden_size);
    CHECK(at::allclose(got.to(at::kFloat), expected.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
}

}  // namespace pulsarlm::ops::testing
