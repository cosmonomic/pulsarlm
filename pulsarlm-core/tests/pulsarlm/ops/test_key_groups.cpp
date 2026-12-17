#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/attention_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

/*!
 * @brief x [rows, ..., dim] with row i rotated to positions[i] in the rotate_half convention with the frequencies of
 * rope_parameters, with cos and sin rounded to dtype, as qsa rotates the index queries and the key groups.
 */
at::Tensor index_rotate(
    const at::Tensor& x,
    const at::Tensor& positions,
    double theta,
    double partial_rotary_factor,
    at::ScalarType dtype
) {
    const std::int64_t dim = x.size(-1);
    const std::int64_t half = dim / 2;
    const auto rotated_pairs = static_cast<std::int64_t>(
        std::floor(partial_rotary_factor * static_cast<double>(dim) / 2.0)
    );
    if (rotated_pairs == 0) {
        return x;
    }
    const at::Tensor frequencies = at::pow(
        theta,
        at::arange(rotated_pairs, at::dtype(at::kDouble)) * (-2.0 / static_cast<double>(dim))
    );
    const at::Tensor angles = positions.to(at::kDouble).unsqueeze(1) * frequencies.unsqueeze(0);
    std::vector<std::int64_t> shape(static_cast<std::size_t>(x.dim()), 1);
    shape.front() = x.size(0);
    shape.back() = rotated_pairs;
    const at::Tensor cos_angles = at::cos(angles).to(dtype).to(at::kFloat).view(shape);
    const at::Tensor sin_angles = at::sin(angles).to(dtype).to(at::kFloat).view(shape);
    const at::Tensor lo = x.narrow(-1, 0, rotated_pairs);
    const at::Tensor hi = x.narrow(-1, half, rotated_pairs);
    at::Tensor rotated = x.clone();
    rotated.narrow(-1, 0, rotated_pairs).copy_(lo * cos_angles - hi * sin_angles);
    rotated.narrow(-1, half, rotated_pairs).copy_(hi * cos_angles + lo * sin_angles);
    return rotated;
}

/*!
 * @brief The selection mask of qsa: the keys that each input token of request attends, for kv_head.
 *
 * The reference scores every complete key group of the blocks of the index key row whose pages the kv row of kv_head
 * also lists, sorts the key groups by score with the lower position first among equal scores, takes the first
 * min(top_key_groups, scored key groups), adds the key group that contains the position of the input token, and keeps
 * the keys of the selected key groups at most at that position.
 */
at::Tensor selection_mask(
    const attention_batch& b,
    const request_keys& keys,
    std::int64_t kv_head,
    std::size_t request,
    const at::Tensor& tokens,
    const at::Tensor& positions
) {
    const attention_case& c = b.c;
    const index_case& index = *c.index;
    const std::vector<std::int64_t>& kept_starts = c.block_starts[static_cast<std::size_t>(c.row_of(kv_head))][request];
    std::vector<at::Tensor> groups;
    std::vector<at::Tensor> firsts;
    for (const auto& [offset, start] : b.lists[static_cast<std::size_t>(c.rows())][request]) {
        if (std::find(kept_starts.begin(), kept_starts.end(), start) == kept_starts.end()) {
            continue;
        }
        groups.push_back(b.host_key_groups(offset));
        firsts.push_back(at::arange(start, start + c.page_size, index.ratio, at::dtype(at::kLong)));
    }
    const at::Tensor group_firsts = at::cat(firsts);  // [key groups]
    const at::Tensor rotated_groups = index_rotate(
        at::cat(groups),
        group_firsts,
        index.index_theta,
        index.index_partial_rotary_factor,
        c.dtype
    );
    const at::Tensor queries = index_rotate(
        b.index_queries.cpu().to(at::kFloat).index_select(0, tokens),
        positions,
        index.index_theta,
        index.index_partial_rotary_factor,
        c.dtype
    );  // [tokens, index heads, dim]
    const at::Tensor scores = at::relu(at::matmul(queries, rotated_groups.t())).sum(1).to(at::kDouble) *
        index.index_scale;  // [tokens, groups]
    const at::Tensor complete = (group_firsts + index.ratio - 1).unsqueeze(0) <= positions.unsqueeze(1);
    const at::Tensor ranked = scores.masked_fill(complete.logical_not(), -std::numeric_limits<double>::infinity());
    const auto [sorted, order] = at::sort(ranked, true, 1, true);
    const at::Tensor taken = at::minimum(
        complete.sum(1),
        at::full({tokens.size(0)}, index.top_key_groups, at::dtype(at::kLong))
    );
    const at::Tensor in_rank = at::arange(group_firsts.size(0), at::dtype(at::kLong)).unsqueeze(0) < taken.unsqueeze(1);
    at::Tensor selected = at::zeros_like(in_rank).scatter(1, order, in_rank);
    const at::Tensor containing = (group_firsts.unsqueeze(0) <= positions.unsqueeze(1)) &
        (positions.unsqueeze(1) < (group_firsts + index.ratio).unsqueeze(0));
    selected = selected | containing;
    const at::Tensor key_group_firsts = keys.block_starts +
        at::div(keys.positions - keys.block_starts, index.ratio, "floor") * index.ratio;
    const at::Tensor key_groups = at::searchsorted(group_firsts, key_group_firsts);
    return selected.index_select(1, key_groups) & (keys.positions.unsqueeze(0) <= positions.unsqueeze(1));
}

mask_function selection_masks(const attention_batch& b) {
    return [&b](
               const request_keys& keys,
               std::int64_t kv_head,
               std::size_t request,
               const at::Tensor& tokens,
               const at::Tensor& positions
           ) { return selection_mask(b, keys, kv_head, request, tokens, positions); };
}

/*!
 * @brief One KV head with decode and verify requests, whose index queries and key groups have aligned phases in the
 * first frequency pair.
 */
attention_case aligned_qsa_case(at::ScalarType dtype) {
    return attention_case{
        dtype,
        16,
        64,
        1,
        2,
        3,
        4,
        {1, 2, 1},
        1,
        {45, 33, 60},
        {{{0, 16, 32}, {0, 16, 32}, {0, 16, 32, 48}}},
        {},
        false,
        false,
        rope_parameters{10000.0, 1.0, std::nullopt},
        0,
        2,
        0,
        index_case{4, 2, 64, 2, 10000.0, 1.0, 1.0, index_fill_type::aligned_phases, 256},
    };
}

void check_qsa(const attention_case& c) {
    const attention_batch b(c);
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), selection_masks(b));
    const measured_attention measured = run_qsa(b, expected);
    require_real_rows_close(b, measured.output, expected_output);
    require_mass(b, expected, measured.mass, measured.norm);
    REQUIRE(measured.counters.eq(0).all().item<bool>());
}

}  // namespace

TEST_CASE("qsa attends the key groups with the highest scores, the lower position first among equal scores") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(10);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 3));
    check_qsa(qsa_case(at::kHalf, index_fill_type::integer_scores, 3));
    check_qsa(qsa_case(at::kFloat, index_fill_type::integer_scores, 3));
}

TEST_CASE("qsa selects the complete key groups with the lowest positions when every score is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(11);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::zero_queries, 2));
    check_qsa(qsa_case(at::kFloat, index_fill_type::zero_queries, 2));
}

TEST_CASE("qsa attends every earlier key when top_key_groups exceeds the number of complete key groups") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(12);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 100));
    check_qsa(qsa_case(at::kFloat, index_fill_type::integer_scores, 100));
}

TEST_CASE("qsa attends only the key group that contains the position of an input token when top_key_groups is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(23);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 0));
    check_qsa(qsa_case(at::kFloat, index_fill_type::integer_scores, 0));
}

TEST_CASE("qsa rotates the index queries to their positions and the key groups to their first positions") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(13);
    check_qsa(aligned_qsa_case(at::kBFloat16));
    check_qsa(aligned_qsa_case(at::kHalf));
    check_qsa(aligned_qsa_case(at::kFloat));
}

TEST_CASE("qsa scores for each KV head only the pages that its row keeps, and fills top_key_groups from them") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(28);
    attention_case c = generated_qsa_case({{150, 1}, {120, 3}, {100, 9}, {0, 0}}, 4, 6, 256);
    c.index->fill = index_fill_type::missing_page_peaks;
    REQUIRE(c.block_starts[0][0] != c.block_starts[1][0]);
    check_qsa(c);
    const attention_batch b(c);
    const index_case& index = *c.index;
    const at::Tensor draft = cuda::attention::draft_qsa(
        b.q,
        b.index_queries,
        b.tokens(),
        b.blocks(),
        b.index_offset_row(),
        b.key_offset(),
        b.value_offset(),
        b.key_group_offset(),
        index.ratio,
        index.top_key_groups,
        index.max_context_window,
        b.rope_turns(),
        scale_of(c),
        b.index_rope_turns(),
        index.index_scale
    );
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), selection_masks(b));
    require_real_rows_close(b, draft, expected_output);
}

TEST_CASE("qsa scores the key groups of rows longer than 512 bytes in key tiles of 16 key groups") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(30);
    for (const auto [dtype, index_head_dim] :
         {std::pair{at::kBFloat16, std::int64_t{512}}, std::pair{at::kFloat, std::int64_t{256}}}) {
        CAPTURE(dtype, index_head_dim);
        attention_case c = generated_qsa_case({{150, 1}, {120, 3}, {100, 9}, {0, 0}}, 4, 6, 256);
        c.dtype = dtype;
        c.index->index_head_dim = index_head_dim;
        check_qsa(c);
    }
}

TEST_CASE("qsa selects among more than 1024 complete key groups of one input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(24);
    check_qsa(generated_qsa_case({{2100, 1}, {1500, 3}, {1300, 9}}, 1, 64, 4096));
}

TEST_CASE("qsa scores the input tokens in several chunks, with prefill and verify requests") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(25);
    const attention_case c = chunked_qsa_case();
    const std::int64_t max_groups = c.index->max_context_window / c.index->ratio + 1;
    const std::int64_t chunk_tokens = (std::int64_t{1} << 26) / max_groups;
    CAPTURE(chunk_tokens);
    REQUIRE(chunk_tokens < c.total_tokens());
    check_qsa(c);
}

}  // namespace pulsarlm::ops::testing
