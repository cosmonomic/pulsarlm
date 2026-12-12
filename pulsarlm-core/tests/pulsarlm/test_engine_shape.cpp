#include "pulsarlm/engine_shape.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

namespace pulsarlm::testing {

TEST_CASE("the largest bucket is the input tokens of every request but one decoding and one request prefilling") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 2,
        .max_running_requests = 64,
        .max_context_window = 4096,
        .max_prefill_tokens = 512,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    REQUIRE(buckets.back() == 638);
    REQUIRE((
        buckets == std::vector<std::size_t>{1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 638}
    ));
}

TEST_CASE("a single request without drafts and with one prefill token has the one bucket 1") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 1,
        .max_running_requests = 1,
        .max_context_window = 4096,
        .max_prefill_tokens = 1,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    REQUIRE((buckets == std::vector<std::size_t>{1}));
}

TEST_CASE("max_decode_tokens gives the largest bucket when it exceeds the prefill tokens") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 5,
        .max_running_requests = 1,
        .max_context_window = 4096,
        .max_prefill_tokens = 2,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    REQUIRE((buckets == std::vector<std::size_t>{1, 2, 3, 4, 5}));
}

TEST_CASE("a largest bucket of 4 follows 1, 2 and 3 directly") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 1,
        .max_running_requests = 1,
        .max_context_window = 4096,
        .max_prefill_tokens = 4,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    REQUIRE((buckets == std::vector<std::size_t>{1, 2, 3, 4}));
}

TEST_CASE("a largest bucket between 6 and 8 follows 6") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 1,
        .max_running_requests = 4,
        .max_context_window = 4096,
        .max_prefill_tokens = 4,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    REQUIRE((buckets == std::vector<std::size_t>{1, 2, 3, 4, 6, 7}));
}

TEST_CASE("the buckets do not depend on the page size or the context window") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 2,
        .max_running_requests = 64,
        .max_context_window = 4096,
        .max_prefill_tokens = 512,
        .max_evicting_requests = 2,
    };
    const engine_shape other_shape{
        .page_size = 64,
        .max_decode_tokens = 2,
        .max_running_requests = 64,
        .max_context_window = 131072,
        .max_prefill_tokens = 512,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    const std::vector<std::size_t> other_buckets = make_input_size_buckets(other_shape);
    REQUIRE((other_buckets == buckets));
}

TEST_CASE("the buckets ascend strictly") {
    const engine_shape shape{
        .page_size = 16,
        .max_decode_tokens = 2,
        .max_running_requests = 64,
        .max_context_window = 4096,
        .max_prefill_tokens = 512,
        .max_evicting_requests = 2,
    };
    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    for (std::size_t i = 1; i < buckets.size(); i++) {
        REQUIRE(buckets[i] > buckets[i - 1]);
    }
}

}  // namespace pulsarlm::testing
