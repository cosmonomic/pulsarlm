#include "pulsarlm/models/weights.hpp"

#include <c10/util/StringUtil.h>

#include <format>
#include <stdexcept>

namespace pulsarlm::models {

at::Tensor required_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name
) {
    const auto weight = weights.find(name);
    if (weight == weights.end()) {
        throw std::invalid_argument(std::format("{}: missing weight {:?}", model_name, name));
    }
    return weight->second;
}

at::Tensor shaped_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name,
    at::IntArrayRef sizes
) {
    at::Tensor weight = required_weight(weights, model_name, name);
    if (weight.sizes() != sizes) {
        throw std::invalid_argument(
            std::format(
                "{}: weight {:?} has the sizes {}, not {}",
                model_name,
                name,
                c10::str(weight.sizes()),
                c10::str(sizes)
            )
        );
    }
    return weight;
}

std::pair<at::Tensor, std::optional<at::Tensor>> linear_weight(
    const std::unordered_map<std::string, at::Tensor>& weights,
    std::string_view model_name,
    const std::string& name,
    at::IntArrayRef sizes
) {
    at::Tensor weight = shaped_weight(weights, model_name, name, sizes);
    const auto scale = weights.find(name + "_scale_inv");
    if (scale == weights.end()) {
        return {weight, std::nullopt};
    }
    return {weight, scale->second};
}

}  // namespace pulsarlm::models
