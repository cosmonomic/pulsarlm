#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/attention_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

namespace pulsarlm::ops::testing {

TEST_CASE("qsa returns bitwise equal outputs, mass and norms in two runs over several score chunks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(26);
    const attention_case c = chunked_qsa_case();
    const attention_batch b(c);
    const expected_mass layout = make_expected_mass(b);
    require_bitwise_equal(b, run_qsa(b, layout), run_qsa(b, layout));
}

TEST_CASE("qsa returns bitwise equal outputs, mass and norms in two runs, and draft_qsa returns the output of qsa") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(14);
    for (at::ScalarType dtype : {at::kBFloat16, at::kFloat}) {
        CAPTURE(dtype);
        const attention_case c = qsa_case(dtype, index_fill_type::integer_scores, 3);
        const attention_batch b(c);
        const expected_mass layout = make_expected_mass(b);
        const measured_attention first = run_qsa(b, layout);
        require_bitwise_equal(b, first, run_qsa(b, layout));
        const index_case& index = *c.index;
        const at::Tensor draft = cuda::attention::draft_qsa(
            b.q,
            b.index_queries,
            b.request_offsets,
            b.rope_positions(),
            b.sequence.block_ptrs,
            b.sequence.rope_positions,
            b.offset_rows(),
            b.index_offset_row(),
            c.page_size,
            b.key_offset(),
            b.value_offset(),
            b.key_group_offset(),
            index.ratio,
            index.top_key_groups,
            index.max_context_window,
            c.rope.theta,
            c.rope.partial_rotary_factor,
            c.rope.llama3_scaling,
            scale_of(c),
            index.index_theta,
            index.index_partial_rotary_factor,
            index.index_scale
        );
        const std::int64_t real_tokens = b.host_request_offsets.back();
        REQUIRE(at::equal(draft.slice(0, 0, real_tokens), first.output.slice(0, 0, real_tokens)));
    }
}

}  // namespace pulsarlm::ops::testing
