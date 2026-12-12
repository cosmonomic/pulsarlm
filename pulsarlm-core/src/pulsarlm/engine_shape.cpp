#include "pulsarlm/engine_shape.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace pulsarlm {

std::vector<std::size_t> make_input_size_buckets(const engine_shape& shape) {
    assert(shape.max_decode_tokens >= 1);
    assert(shape.max_running_requests >= 1);
    assert(shape.max_prefill_tokens >= 1);

    const std::size_t largest = (shape.max_running_requests - 1) * shape.max_decode_tokens +
        std::max(shape.max_decode_tokens, shape.max_prefill_tokens);

    std::vector<std::size_t> buckets;
    for (std::size_t power = 1; power < largest; power *= 2) {
        buckets.push_back(power);
        const std::size_t middle = power + power / 2;
        if (power >= 2 && middle < largest) {
            buckets.push_back(middle);
        }
    }
    buckets.push_back(largest);
    return buckets;
}

}  // namespace pulsarlm
