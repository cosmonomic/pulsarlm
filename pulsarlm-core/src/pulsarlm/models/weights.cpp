#include "pulsarlm/models/weights.hpp"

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

}  // namespace pulsarlm::models
