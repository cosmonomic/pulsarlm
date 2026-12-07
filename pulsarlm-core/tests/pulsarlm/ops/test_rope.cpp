#include "pulsarlm/ops.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <optional>
#include <vector>

// Kernel correctness against an ATen reference. Also checks that the op is
// reachable through the dispatcher, i.e. registration took effect.

namespace pulsarlm::ops::testing {

// The attention tests rotate their reference keys with rope_rotate, so it must agree with the rope kernel at every
// position a view reaches. An angle whose rounding scales with the position (an fp32 frequency table) drifts here,
// worst at the longest contexts.
TEST_CASE("ATen ops::rope_rotate matches the rope kernel", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const double theta = 1e6;
    const int64_t n_heads = 3, head_dim = 128;
    // Past the trained context as well as inside it: the drift is proportional to the
    // position, so a bound that holds at 131072 holds everywhere below.
    const std::vector<int64_t> positions{0, 1, 1024, 32768, 131072};
    const int64_t seq = static_cast<int64_t>(positions.size());
    auto pos = at::tensor(positions, at::device(at::kCUDA).dtype(at::kLong));
    auto x = at::randn({n_heads, seq, head_dim}, at::device(at::kCUDA).dtype(at::kFloat));

    // Both round cos/sin to fp32 and rotate in fp32, so they agree to a few fp32 ulps
    // of a unit-scale input, not to the bit: the measured worst gap is 2.4e-7 for the
    // single rotation and 4.8e-7 for the delta, at every position alike. 1e-5 leaves
    // 20x headroom over that and still sits 130x under the 1.3e-3 an fp32 frequency
    // table put on the 32768 row.
    const double tol = 1e-5;
    auto worst = [](const at::Tensor& a, const at::Tensor& b) { return (a - b).abs().max().item<double>(); };

    CHECK(
        worst(
            pulsarlm::ops::rope_rotate(x, pos.view({1, -1}), theta, 1.0, std::nullopt),
            pulsarlm::ops::cuda::rope(x, pos, theta, 1.0, std::nullopt)
        ) < tol
    );

    // The scorer's second rotation is a DELTA over already-roped keys, one scalar angle
    // for the whole tensor. Rotations compose, so stored + delta must land on scored.
    const int64_t stored = 128, scored = 131072;
    auto stored_pos = at::full({seq}, stored, at::device(at::kCUDA).dtype(at::kLong));
    auto delta = at::scalar_tensor(static_cast<double>(scored - stored), at::device(at::kCUDA).dtype(at::kDouble));
    CHECK(
        worst(
            pulsarlm::ops::rope_rotate(
                pulsarlm::ops::cuda::rope(x, stored_pos, theta, 1.0, std::nullopt),
                delta,
                theta,
                1.0,
                std::nullopt
            ),
            pulsarlm::ops::cuda::rope(x, at::full_like(stored_pos, scored), theta, 1.0, std::nullopt)
        ) < tol
    );
}

TEST_CASE("partial RoPE passes the unrotated pairs through", "[ops][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const int64_t head_dim = 512, half = head_dim / 2, rotated = 64;
    const pulsarlm::ops::rope_parameters rope{.theta = 1e6, .partial_rotary_factor = 0.25};
    auto x = at::randn({2, 5, head_dim}, at::device(at::kCUDA).dtype(at::kBFloat16));
    auto pos = at::tensor(std::vector<int64_t>{0, 1, 7, 4096, 100000}, at::device(at::kCUDA).dtype(at::kLong));
    auto rotated_x = pulsarlm::ops::cuda::rope(x, pos, rope.theta, rope.partial_rotary_factor, rope.llama3_scaling);
    for (int64_t start : {rotated, half + rotated}) {
        CHECK(
            at::equal(rotated_x.slice(-1, start, start + half - rotated), x.slice(-1, start, start + half - rotated))
        );
    }
    CHECK(!at::equal(rotated_x.slice(-1, 0, rotated), x.slice(-1, 0, rotated)));
}

}  // namespace pulsarlm::ops::testing
