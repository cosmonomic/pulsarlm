#pragma once

#include <ATen/ATen.h>

#include <cstdint>

namespace pulsarlm::ops::testing {

constexpr int64_t token_count = 5;

constexpr int64_t stream_count = 4;

constexpr int64_t hidden_size = 96;

inline double tolerance(at::ScalarType dtype) {
    return dtype == at::kFloat ? 1e-5 : 1e-2;
}

}  // namespace pulsarlm::ops::testing
