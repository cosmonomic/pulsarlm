#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

constexpr long double two_to_64 = 18446744073709551616.0L;

double llama3_scaled(double frequency, const llama3_rope_scaling& scaling) {
    const double wavelength = 2 * std::numbers::pi / frequency;
    if (wavelength < scaling.original_max_position_embeddings / scaling.high_freq_factor) {
        return frequency;
    }
    if (wavelength > scaling.original_max_position_embeddings / scaling.low_freq_factor) {
        return frequency / scaling.factor;
    }
    const double s = (scaling.original_max_position_embeddings / wavelength - scaling.low_freq_factor) /
        (scaling.high_freq_factor - scaling.low_freq_factor);
    return (1 - s) * frequency / scaling.factor + s * frequency;
}

std::vector<double> expected_frequencies(const rope_parameters& rope, std::int64_t head_dim) {
    const auto rotated_pairs = static_cast<std::int64_t>(std::floor(rope.partial_rotary_factor * head_dim / 2));
    std::vector<double> frequencies(static_cast<std::size_t>(head_dim / 2), 0.0);
    for (std::int64_t j = 0; j < rotated_pairs; j++) {
        const double frequency = std::pow(rope.theta, -2.0 * static_cast<double>(j) / static_cast<double>(head_dim));
        frequencies[static_cast<std::size_t>(j)] = rope.llama3_scaling ? llama3_scaled(frequency, *rope.llama3_scaling)
                                                                       : frequency;
    }
    return frequencies;
}

void check_rope_turns(const rope_parameters& rope, std::int64_t head_dim) {
    const at::Device device(at::kCUDA, 0);
    const at::Tensor turns = make_rope_turns(rope, head_dim, device);
    REQUIRE(turns.scalar_type() == at::kLong);
    REQUIRE(turns.device() == device);
    REQUIRE(turns.sizes() == at::IntArrayRef{head_dim / 2});

    const at::Tensor host = turns.cpu();
    const std::vector<double> frequencies = expected_frequencies(rope, head_dim);
    for (std::size_t j = 0; j < frequencies.size(); j++) {
        CAPTURE(j);
        const auto entry = std::bit_cast<std::uint64_t>(host[static_cast<std::int64_t>(j)].item<std::int64_t>());
        if (frequencies[j] == 0.0) {
            REQUIRE(entry == 0);
            continue;
        }
        const long double frequency = static_cast<long double>(entry) / two_to_64 * 2 * std::numbers::pi_v<long double>;
        REQUIRE(std::abs(static_cast<double>(frequency) / frequencies[j] - 1.0) < 1e-12);
    }
}

}  // namespace

TEST_CASE("make_rope_turns gives the inverse frequency of each pair in turns per position") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    check_rope_turns(rope_parameters{10000.0, 1.0, std::nullopt}, 128);
}

TEST_CASE("make_rope_turns gives 0 to the pairs past the partial rotary factor") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const rope_parameters rope{10000.0, 0.25, std::nullopt};
    check_rope_turns(rope, 64);
    const at::Tensor host = make_rope_turns(rope, 64, at::Device(at::kCUDA, 0)).cpu();
    REQUIRE(host.slice(0, 0, 8).ne(0).all().item<bool>());
    REQUIRE(host.slice(0, 8).eq(0).all().item<bool>());
}

TEST_CASE("make_rope_turns rescales the frequencies with llama3_scaling") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const llama3_rope_scaling scaling{8.0, 1.0, 4.0, 64.0};
    const rope_parameters rope{500000.0, 1.0, scaling};
    check_rope_turns(rope, 64);

    const std::vector<double> frequencies = expected_frequencies(rope, 64);
    const std::vector<double> unscaled = expected_frequencies(rope_parameters{500000.0, 1.0, std::nullopt}, 64);
    bool kept = false, divided = false, smoothed = false;
    for (std::size_t j = 0; j < frequencies.size(); j++) {
        kept = kept || frequencies[j] == unscaled[j];
        divided = divided || frequencies[j] == unscaled[j] / scaling.factor;
        smoothed = smoothed || (frequencies[j] != unscaled[j] && frequencies[j] != unscaled[j] / scaling.factor);
    }
    REQUIRE(kept);
    REQUIRE(divided);
    REQUIRE(smoothed);
}

}  // namespace pulsarlm::ops::testing
