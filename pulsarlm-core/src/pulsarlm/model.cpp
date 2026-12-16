#include "pulsarlm/model.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <variant>
#include <vector>

namespace pulsarlm {

namespace {

using layout_positions = std::unordered_map<std::uint32_t, std::size_t>;

std::size_t bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& alternative) { return alternative.bytes; }, descriptor);
}

std::uint32_t layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& alternative) { return alternative.layout_id; }, descriptor);
}

std::span<const std::uint32_t> followed_layout_ids(const block_descriptor& descriptor) {
    return std::visit(
        [](const auto& alternative) -> std::span<const std::uint32_t> {
            if constexpr (requires { alternative.followed_layout_ids; }) {
                return alternative.followed_layout_ids;
            } else {
                return {};
            }
        },
        descriptor
    );
}

bool starts_chain_longer_than(
    std::span<const block_descriptor> descriptors,
    const layout_positions& positions,
    const block_descriptor& start,
    std::size_t max_links
) {
    for (std::uint32_t followed_layout_id : followed_layout_ids(start)) {
        if (max_links == 0) {
            return true;
        }
        const block_descriptor& followed = descriptors[positions.find(followed_layout_id)->second];
        if (starts_chain_longer_than(descriptors, positions, followed, max_links - 1)) {
            return true;
        }
    }
    return false;
}

}  // namespace

bool check_block_descriptors(std::span<const block_descriptor> descriptors) {
    constexpr std::size_t alignment = 16;
    constexpr std::size_t max_links = 2;

    layout_positions positions;
    for (std::size_t position = 0; position < descriptors.size(); position++) {
        const block_descriptor& descriptor = descriptors[position];
        if (bytes(descriptor) == 0 || bytes(descriptor) % alignment != 0) {
            return false;
        }
        if (!positions.try_emplace(layout_id(descriptor), position).second) {
            return false;
        }
    }
    for (const block_descriptor& descriptor : descriptors) {
        for (std::uint32_t followed_layout_id : followed_layout_ids(descriptor)) {
            if (!positions.contains(followed_layout_id)) {
                return false;
            }
        }
    }
    for (const block_descriptor& descriptor : descriptors) {
        if (starts_chain_longer_than(descriptors, positions, descriptor, max_links)) {
            return false;
        }
    }
    return true;
}

std::vector<block_descriptor> block_descriptors(const model_module_set& modules) {
    const std::span<const block_descriptor> model_descriptors = modules.model->block_descriptors();
    std::vector<block_descriptor> descriptors(model_descriptors.begin(), model_descriptors.end());
    if (modules.draft_model != nullptr) {
        const std::span<const block_descriptor> draft_descriptors = modules.draft_model->block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    return descriptors;
}

}  // namespace pulsarlm
