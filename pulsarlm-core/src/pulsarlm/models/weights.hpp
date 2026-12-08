#pragma once

#include <ATen/core/Tensor.h>

#include <string>
#include <string_view>
#include <unordered_map>

namespace pulsarlm::models {

// The weight named name. Throws std::invalid_argument naming model_name when the weight is missing.
at::Tensor required_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name
);

}  // namespace pulsarlm::models
