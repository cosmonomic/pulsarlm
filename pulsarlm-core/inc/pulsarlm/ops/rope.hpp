#pragma once

#include <ATen/core/Tensor.h>

#include <compare>
#include <cstdint>
#include <optional>

#include "pulsarlm/ops/rope_parameters.hpp"

namespace pulsarlm::ops {

// x with its trailing head_dim axis rotated to position in the rotate_half convention. The angle is in fp64, and only
// cos and sin round to fp32. position broadcasts against x's leading axes once given a trailing frequency axis, so a
// 0-dim tensor turns every row by one angle and a [rows, 1] tensor turns each row by its own. Rotations compose:
// rotating a key stored at p by delta lands it at p + delta.
at::Tensor rope_rotate(
    const at::Tensor& x,
    const at::Tensor& position,
    double theta,
    double partial_rotary_factor,
    const std::optional<llama3_rope_scaling>& llama3_scaling
);

}  // namespace pulsarlm::ops
