#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/dense_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <tuple>

// The fused hyper-connection and MoE routing ops against the ATen ops they replace.

namespace pulsarlm::ops::testing {

TEST_CASE("stream_rmsnorm normalizes each stream over its hidden entries", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    const double eps = 1e-6;
    at::Tensor x = at::randn({token_count, stream_count * hidden_size}, at::device(at::kCUDA).dtype(dtype));
    at::Tensor weight = (1.0 + 0.1 * at::randn({stream_count * hidden_size})).to(at::kCUDA);

    at::Tensor got = pulsarlm::ops::cuda::stream_rmsnorm(x, weight, stream_count, eps);

    at::Tensor streams = x.to(at::kFloat).view({token_count, stream_count, hidden_size});
    at::Tensor normed = streams * at::rsqrt(streams.pow(2).mean(-1, true) + eps);
    at::Tensor expected = (normed.flatten(1) * weight).to(dtype);
    CHECK(at::allclose(got.to(at::kFloat), expected.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
}

TEST_CASE("stream_rmsnorm_linear normalizes the streams and projects them", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    // Up to 4 tokens run as one kernel, 5 through stream_rmsnorm and cuBLAS.
    const int64_t tokens = GENERATE(1, 4, 5);
    const double eps = 1e-6;
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor x = at::randn({tokens, stream_count * hidden_size}, opts);
    at::Tensor norm_weight = (1.0 + 0.1 * at::randn({stream_count * hidden_size})).to(at::kCUDA);
    at::Tensor weight = at::randn({68, stream_count * hidden_size}, opts) / 20.0;

    auto [normed, projected] = pulsarlm::ops::cuda::stream_rmsnorm_linear(x, norm_weight, stream_count, eps, weight);

    at::Tensor expected_normed = pulsarlm::ops::cuda::stream_rmsnorm(x, norm_weight, stream_count, eps);
    CHECK(at::allclose(normed.to(at::kFloat), expected_normed.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
    at::Tensor expected = at::linear(expected_normed.to(at::kFloat), weight.to(at::kFloat));
    CHECK(at::allclose(projected.to(at::kFloat), expected, tolerance(dtype), tolerance(dtype)));
}

TEST_CASE("hyper_connection_mix gates and averages the streams and weighs the injection", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    // Up to 4 tokens run as one kernel, 5 through cuBLAS and the mix kernel.
    const int64_t tokens = GENERATE(1, 4, 5);
    constexpr int64_t rank = 40;
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor normed = at::randn({tokens, stream_count * hidden_size}, opts);
    at::Tensor projected = at::randn({tokens, rank + stream_count}, opts);
    at::Tensor up_weight = at::randn({stream_count * hidden_size, rank}, opts) / 4.0;

    auto [input, injection_weights] = pulsarlm::ops::cuda::hyper_connection_mix(
        normed,
        projected.narrow(1, 0, rank),
        up_weight,
        projected.narrow(1, rank, stream_count)
    );

    at::Tensor mix_weights = at::silu(projected.narrow(1, 0, rank) / static_cast<double>(stream_count));
    at::Tensor gates = at::sigmoid(at::linear(mix_weights, up_weight)).view({tokens, stream_count, hidden_size});
    at::Tensor expected_input = (gates * normed.view({tokens, stream_count, hidden_size})).mean(-2);
    at::Tensor expected_injection = 2 *
        at::sigmoid(projected.narrow(1, rank, stream_count) / static_cast<double>(stream_count));
    CHECK(at::allclose(input.to(at::kFloat), expected_input.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
    CHECK(at::equal(injection_weights, expected_injection));
}

TEST_CASE("hyper_connection_inject adds the block output to each stream by its weight", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor x = at::randn({token_count, stream_count * hidden_size}, opts);
    at::Tensor out = at::randn({token_count, hidden_size}, opts);
    at::Tensor injection_weights = at::randn({token_count, stream_count}, opts);

    at::Tensor got = pulsarlm::ops::cuda::hyper_connection_inject(x, out, injection_weights);

    at::Tensor expected = x + (out.unsqueeze(1) * injection_weights.unsqueeze(-1)).flatten(1);
    CHECK(at::equal(got, expected));
}

TEST_CASE("injected_stream_rmsnorm_linear injects, normalizes and projects the streams", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    // Up to 4 tokens run as one kernel, 5 through the separate ops.
    const int64_t tokens = GENERATE(1, 4, 5);
    const double eps = 1e-6;
    auto opts = at::device(at::kCUDA).dtype(dtype);
    at::Tensor x = at::randn({tokens, stream_count * hidden_size}, opts);
    at::Tensor out = at::randn({tokens, hidden_size}, opts);
    at::Tensor injection_weights = at::randn({tokens, stream_count}, opts);
    at::Tensor norm_weight = (1.0 + 0.1 * at::randn({stream_count * hidden_size})).to(at::kCUDA);
    at::Tensor weight = at::randn({68, stream_count * hidden_size}, opts) / 20.0;

    auto [summed, normed, projected] = pulsarlm::ops::cuda::injected_stream_rmsnorm_linear(
        x,
        out,
        injection_weights,
        norm_weight,
        stream_count,
        eps,
        weight
    );

    at::Tensor expected_summed = pulsarlm::ops::cuda::hyper_connection_inject(x, out, injection_weights);
    CHECK(at::equal(summed, expected_summed));
    at::Tensor expected_normed = pulsarlm::ops::cuda::stream_rmsnorm(expected_summed, norm_weight, stream_count, eps);
    CHECK(at::allclose(normed.to(at::kFloat), expected_normed.to(at::kFloat), tolerance(dtype), tolerance(dtype)));
    at::Tensor expected = at::linear(expected_normed.to(at::kFloat), weight.to(at::kFloat));
    CHECK(at::allclose(projected.to(at::kFloat), expected, tolerance(dtype), tolerance(dtype)));
}

}  // namespace pulsarlm::ops::testing
