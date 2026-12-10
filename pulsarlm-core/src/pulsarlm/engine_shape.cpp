#include "pulsarlm/engine_shape.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace pulsarlm {

std::vector<std::size_t> make_input_size_buckets(const engine_shape& shape) {
    assert(shape.draft_slots >= 1);
    assert(shape.max_running_requests >= 1);
    assert(shape.max_prefill_tokens >= 1);

    const std::size_t largest = (shape.max_running_requests - 1) * shape.draft_slots +
        std::max(shape.draft_slots, shape.max_prefill_tokens);

    std::vector<std::size_t> buckets;
    for (std::size_t count = 1; count <= 3; count++) {
        if (count < largest) {
            buckets.push_back(count);
        }
    }
    for (std::size_t power = 1; 4 * power < largest; power *= 2) {
        buckets.push_back(4 * power);
        if (6 * power < largest) {
            buckets.push_back(6 * power);
        }
    }
    buckets.push_back(largest);
    return buckets;
}

}  // namespace pulsarlm
