#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/attention_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

measured_attention run_gqa(const attention_batch& b, const expected_mass& layout) {
    const attention_case& c = b.c;
    measured_attention measured = make_measured(layout, cuda::attention::gqa_counters(b.row_blocks()));
    measured.output = cuda::attention::gqa(
        b.q,
        b.request_offsets,
        b.rope_positions(),
        b.weights,
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        layout.offsets().narrow(0, 1, c.rows()),
        c.page_size,
        b.key_offset(),
        b.value_offset(),
        context_window_of(b),
        c.rope.theta,
        c.rope.partial_rotary_factor,
        c.rope.llama3_scaling,
        scale_of(c),
        b.k_norm_weight,
        c.draft_slots,
        c.mass_head_offset,
        c.mass_column_stride,
        measured.counters,
        measured.mass,
        measured.norm
    );
    return measured;
}

void check_gqa(const attention_case& c) {
    const attention_batch b(c);
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), causal_masks(c));
    const measured_attention measured = run_gqa(b, expected);
    require_real_rows_close(b, measured.output, expected_output);
    require_mass(b, expected, measured.mass, measured.norm);
    REQUIRE(measured.counters.eq(0).all().item<bool>());
}

/*!
 * @brief A decode request over thousands of keys, a prefill chunk of 700 input tokens after 2000 keys, and a verify
 * request after 1500 keys.
 */
attention_case long_case(at::ScalarType dtype, std::int64_t page_size, std::int64_t head_dim) {
    return generated_case(dtype, page_size, head_dim, 2, 2, 2, 4, 3, {{3500, 1}, {2000, 700}, {1500, 3}}, 1, 0);
}

}  // namespace

TEST_CASE(
    "gqa matches a dense reference for decode, verify, prefill and empty requests, in bfloat16, float16 and float32"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(1);
    check_gqa(mixed_case(at::kBFloat16));
    check_gqa(mixed_case(at::kHalf));
    check_gqa(mixed_case(at::kFloat));
}

TEST_CASE("gqa leaves the mass and the norm of a request whose mass weights are all 0 untouched") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(2);
    attention_case c = mixed_case(at::kBFloat16);
    c.weightless_requests = {1, 2};
    check_gqa(c);
}

TEST_CASE("gqa writes the mass of its query heads at mass_head_offset in columns wider than its group") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(3);
    attention_case c = mixed_case(at::kBFloat16);
    c.mass_head_offset = 3;
    c.mass_column_stride = 8;
    check_gqa(c);
}

TEST_CASE("gqa multiplies the keys by k_norm_weight and reads the keys as values when value_offset equals key_offset") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(4);
    for (at::ScalarType dtype : {at::kBFloat16, at::kFloat}) {
        CAPTURE(dtype);
        attention_case c = mixed_case(dtype);
        c.k_norm = true;
        c.shared_values = true;
        check_gqa(c);
    }
}

TEST_CASE("gqa rotates a part of each head with llama3 scaling of the frequencies") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(5);
    for (at::ScalarType dtype : {at::kHalf, at::kFloat}) {
        CAPTURE(dtype);
        attention_case c = mixed_case(dtype);
        c.rope = rope_parameters{500000.0, 0.5, llama3_rope_scaling{8.0, 1.0, 4.0, 64.0}};
        check_gqa(c);
    }
}

TEST_CASE("gqa with eight query heads per KV head and a head dim of 128 matches the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(6);
    for (at::ScalarType dtype : {at::kBFloat16, at::kFloat}) {
        CAPTURE(dtype);
        attention_case c = mixed_case(dtype);
        c.head_dim = 128;
        c.group = 8;
        c.mass_column_stride = 8;
        check_gqa(c);
    }
}

TEST_CASE("gqa with a page size of 32 and head dims of 256 and 512 matches the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(17);
    for (std::int64_t head_dim : {256, 512}) {
        for (at::ScalarType dtype : {at::kBFloat16, at::kHalf}) {
            CAPTURE(head_dim, dtype);
            check_gqa(generated_case(dtype, 32, head_dim, 2, 2, 2, 4, 5, mixed_requests(), 2, 0));
        }
    }
    check_gqa(generated_case(at::kFloat, 32, 256, 2, 2, 2, 4, 5, mixed_requests(), 2, 0));
}

TEST_CASE("gqa with sixteen query heads per KV head matches the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(18);
    for (std::int64_t page_size : {16, 32}) {
        CAPTURE(page_size);
        check_gqa(generated_case(at::kBFloat16, page_size, 128, 2, 16, 2, 4, 5, mixed_requests(), 2, 0));
    }
}

TEST_CASE("gqa skips the pages that the row of a KV head lacks and reads the RoPE positions of the kept pages") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(27);
    for (std::int64_t page_size : {16, 32}) {
        CAPTURE(page_size);
        const attention_case c = generated_case(
            at::kBFloat16,
            page_size,
            128,
            3,
            2,
            3,
            4,
            4,
            {{10 * page_size + 3, 1}, {7 * page_size + 5, 3}, {5 * page_size, 40}},
            1,
            0
        );
        REQUIRE(c.block_starts[0][0] != c.block_starts[1][0]);
        check_gqa(c);
    }
}

TEST_CASE("gqa decodes on the kernel without splits when the requests times the KV heads fill the device") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(19);
    std::vector<request_spec> requests;
    for (std::int64_t r = 0; r < 1024; r++) {
        requests.push_back(request_spec{(r * 7) % 61, 1});
    }
    check_gqa(generated_case(at::kBFloat16, 16, 128, 2, 2, 2, 4, 1024, requests, 0, 0));
}

TEST_CASE("gqa matches the reference over thousands of keys, with key tiles smaller and larger than a page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(20);
    check_gqa(long_case(at::kBFloat16, 16, 128));
    check_gqa(long_case(at::kBFloat16, 32, 512));
    check_gqa(long_case(at::kFloat, 16, 128));
    check_gqa(long_case(at::kFloat, 32, 256));
}

TEST_CASE("gqa returns bitwise equal outputs, mass and norms in two runs on the same batch") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(7);
    const attention_case c = mixed_case(at::kBFloat16);
    const attention_batch b(c);
    const expected_mass layout = make_expected_mass(b);
    require_bitwise_equal(b, run_gqa(b, layout), run_gqa(b, layout));
}

TEST_CASE("gqa returns bitwise equal outputs, mass and norms in two runs over thousands of keys") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(21);
    const attention_case c = long_case(at::kBFloat16, 32, 512);
    const attention_batch b(c);
    const expected_mass layout = make_expected_mass(b);
    require_bitwise_equal(b, run_gqa(b, layout), run_gqa(b, layout));
}

TEST_CASE("draft_gqa returns the output of gqa") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(8);
    for (at::ScalarType dtype : {at::kBFloat16, at::kFloat}) {
        CAPTURE(dtype);
        const attention_case c = mixed_case(dtype);
        const attention_batch b(c);
        const auto [expected_output, expected] = reference_attention(b, scale_of(c), causal_masks(c));
        const measured_attention measured = run_gqa(b, expected);
        const at::Tensor output = cuda::attention::draft_gqa(
            b.q,
            b.request_offsets,
            b.rope_positions(),
            b.sequence.block_ptrs,
            b.sequence.rope_positions,
            b.offset_rows(),
            c.page_size,
            b.key_offset(),
            b.value_offset(),
            context_window_of(b),
            c.rope.theta,
            c.rope.partial_rotary_factor,
            c.rope.llama3_scaling,
            scale_of(c)
        );
        require_real_rows_close(b, output, expected_output);
        const std::int64_t real_tokens = b.host_request_offsets.back();
        REQUIRE(at::equal(output.slice(0, 0, real_tokens), measured.output.slice(0, 0, real_tokens)));
    }
}

}  // namespace pulsarlm::ops::testing
