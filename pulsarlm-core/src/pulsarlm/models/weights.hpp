#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace pulsarlm::models {

// The weight named name. Throws std::invalid_argument naming model_name when the weight is missing.
at::Tensor required_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name
);

/*!
 * @brief The weight named name.
 *
 * @throws std::invalid_argument naming model_name when the weight is missing or has other sizes than sizes.
 */
at::Tensor shaped_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name,
    at::IntArrayRef sizes
);

/*!
 * @brief The weight named name, and for an fp8 weight its scales, named name + "_scale_inv".
 *
 * @throws std::invalid_argument When the weight is missing or has other sizes than sizes.
 */
std::pair<at::Tensor, std::optional<at::Tensor>> linear_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name,
    at::IntArrayRef sizes
);

}  // namespace pulsarlm::models
