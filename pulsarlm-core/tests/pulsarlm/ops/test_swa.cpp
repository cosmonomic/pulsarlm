#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/attention_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <optional>
#include <utility>

namespace pulsarlm::ops::testing {

namespace {

/*!
 * @brief A sliding window batch: one row whose blocks contain two KV heads, with requests whose windows start inside a
 * block, at a block start, and before the first block.
 */
attention_case window_case(at::ScalarType dtype, std::int64_t window) {
    return attention_case{
        dtype,
        16,
        64,
        2,
        2,
        4,
        4,
        {1, 4, 20},
        2,
        {50, 31, 5, 0},
        {{{16, 32, 48, 64}, {0, 16, 32, 48}, {0, 16, 32}}},
        {},
        false,
        false,
        rope_parameters{10000.0, 1.0, std::nullopt},
        0,
        2,
        window,
        std::nullopt,
    };
}

at::Tensor run_swa(const attention_batch& b) {
    const attention_case& c = b.c;
    return cuda::attention::swa(
        b.q,
        b.tokens(),
        cuda::block_list{
            .sequence_block_ptrs = b.sequence.block_ptrs,
            .sequence_rope_positions = b.sequence.rope_positions,
            .sequence_offsets = b.offset_rows().narrow(0, 0, 1),
            .page_size = c.page_size,
        },
        c.kv_heads,
        b.key_offset(),
        b.value_offset(),
        context_window_of(b),
        b.rope_turns(),
        scale_of(c),
        c.window
    );
}

void check_swa(const attention_case& c) {
    const attention_batch b(c);
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), causal_masks(c));
    require_real_rows_close(b, run_swa(b), expected_output);
}

}  // namespace

TEST_CASE("swa attends the keys in the window of each input token, with every KV head in one block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(9);
    for (std::int64_t window : {1, 5, 16, 17, 40}) {
        for (at::ScalarType dtype : {at::kBFloat16, at::kHalf, at::kFloat}) {
            CAPTURE(window, dtype);
            check_swa(window_case(dtype, window));
        }
    }
}

TEST_CASE("swa with a page size of 32 and head dims of 256 and 512 matches the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(22);
    for (std::int64_t head_dim : {256, 512}) {
        for (std::int64_t window : {7, 40}) {
            for (at::ScalarType dtype : {at::kBFloat16, at::kHalf}) {
                CAPTURE(head_dim, window, dtype);
                check_swa(generated_case(dtype, 32, head_dim, 2, 2, 1, 4, 5, mixed_requests(), 2, window));
            }
        }
    }
    for (std::int64_t window : {7, 40}) {
        CAPTURE(window);
        check_swa(generated_case(at::kFloat, 32, 256, 2, 2, 1, 4, 5, mixed_requests(), 2, window));
    }
}

}  // namespace pulsarlm::ops::testing
