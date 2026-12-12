#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_params_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_table_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::uint8_t recurrent_state_kind = 2;

static_assert(
    std::is_same_v<std::variant_alternative_t<recurrent_state_kind, block_descriptor>, recurrent_state_block_descriptor>
);

/*!
 * @return The batch that make_batch describes for table and queue_params. The entries of request_block_offsets that
 * make_batch leaves undefined, which are those of a recurrent state layout and those of a request without input
 * tokens, are -1.
 */
batch make_reference_batch(const request_table& table, const queue_step_params& queue_params) {
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t tokens = queue_params.prefill_tokens.size(0);
    const auto page_size = static_cast<std::int64_t>(table.page_size);

    const std::vector<std::int64_t> block_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> block_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> block_counts = host_copy<std::int32_t>(table.block_counts);
    const std::vector<std::int64_t> table_tokens = host_copy<std::int64_t>(table.tokens);
    const std::vector<std::int64_t> history_positions = host_copy<std::int64_t>(table.history_positions);
    const std::vector<std::int64_t> rope_positions = host_copy<std::int64_t>(table.rope_positions);
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);
    const std::vector<std::int64_t> mass_widths = host_copy<std::int64_t>(table.layout_mass_widths);
    const std::vector<std::uint8_t> layout_kinds = host_copy<std::uint8_t>(table.layout_kinds);
    const std::vector<request_params> params = download_request_params(table);

    const std::vector<std::int32_t> request_slots = host_copy<std::int32_t>(queue_params.request_slots);
    const std::vector<std::int32_t> input_token_counts = host_copy<std::int32_t>(queue_params.input_token_counts);
    const std::vector<std::int64_t> prefill_tokens = host_copy<std::int64_t>(queue_params.prefill_tokens);

    std::vector<std::int32_t> request_offsets{0};
    for (std::int64_t r = 0; r < requests; r++) {
        request_offsets.push_back(request_offsets.back() + input_token_counts[r]);
    }

    std::vector<std::int64_t> request_history_positions;
    std::vector<std::int64_t> request_rope_positions;
    std::vector<bool> reads_table_tokens;
    for (std::int64_t r = 0; r < requests; r++) {
        const std::int64_t history_position = history_positions[request_slots[r]];
        request_history_positions.push_back(history_position);
        request_rope_positions.push_back(rope_positions[request_slots[r]]);
        reads_table_tokens.push_back(
            history_position >= static_cast<std::int64_t>(params[request_slots[r]].prefill_end_position)
        );
    }

    std::vector<std::int64_t> request_token_ids;
    std::vector<float> request_mass_weights;
    for (std::int64_t p = 0; p < tokens; p++) {
        std::int64_t r = 0;
        for (std::int64_t k = 1; k <= requests; k++) {
            if (request_offsets[k] <= p) {
                r++;
            }
        }
        r = std::min(r, requests - 1);
        const std::int64_t i = p - request_offsets[r];
        if (reads_table_tokens[r]) {
            request_token_ids.push_back(i == 0 ? table_tokens[request_slots[r]] : 0);
        } else {
            request_token_ids.push_back(prefill_tokens[p]);
        }

        const std::int64_t request_slot = request_slots[r];
        const std::int64_t n = input_token_counts[r];
        const std::int64_t h = history_positions[request_slot];
        const auto c = static_cast<std::int64_t>(params[request_slot].cycle_tokens);
        const std::int64_t window_start = (h / c + 1) * c - static_cast<std::int64_t>(params[request_slot].mass_tokens);
        const auto mass_start_position = static_cast<std::int64_t>(params[request_slot].mass_start_position);
        const double a = params[request_slot].attention_mass_decay;
        if (p >= request_offsets[requests] ||
            params[request_slot].threshold_quantile == -std::numeric_limits<double>::infinity() ||
            h + i < std::max(window_start, mass_start_position)) {
            request_mass_weights.push_back(0.0F);
        } else if (reads_table_tokens[r]) {
            request_mass_weights.push_back(1.0F);
        } else {
            request_mass_weights.push_back(static_cast<float>(a * std::pow(1.0 - a, static_cast<double>(n - 1 - i))));
        }
    }

    std::vector<std::int32_t> flat{0};
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            flat.push_back(flat.back() + block_counts[request_slots[r] * layouts + d]);
        }
    }
    std::vector<std::int32_t> sequence_offsets;
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r <= requests; r++) {
            sequence_offsets.push_back(flat[d * requests + r]);
        }
    }

    std::vector<std::int64_t> sequence_block_ptrs(requests * request_blocks, 0);
    std::vector<std::int32_t> sequence_rope_positions(requests * request_blocks, 0);
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            const std::int64_t k = d * requests + r;
            for (std::int64_t j = 0; j < flat[k + 1] - flat[k]; j++) {
                const std::int64_t cell = request_slots[r] * request_blocks + offsets[d] + j;
                sequence_block_ptrs[flat[k] + j] = block_ptrs[cell];
                sequence_rope_positions[flat[k] + j] = block_rope_positions[cell];
            }
        }
    }

    std::vector<std::int32_t> request_block_offsets;
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            const std::int64_t k = d * requests + r;
            if (layout_kinds[d] == recurrent_state_kind || input_token_counts[r] == 0) {
                request_block_offsets.push_back(-1);
                continue;
            }
            const std::int64_t first_page_position = request_rope_positions[r] / page_size * page_size;
            const auto first_block = std::find(
                sequence_rope_positions.begin() + flat[k],
                sequence_rope_positions.begin() + flat[k + 1],
                static_cast<std::int32_t>(first_page_position)
            );
            REQUIRE(first_block != sequence_rope_positions.begin() + flat[k + 1]);
            request_block_offsets.push_back(static_cast<std::int32_t>(first_block - sequence_rope_positions.begin()));
        }
    }

    std::vector<std::int64_t> sequence_mass_offsets{0, 0};
    for (std::int64_t d = 0; d < layouts; d++) {
        const std::int64_t blocks = sequence_offsets[d * (requests + 1) + requests] -
            sequence_offsets[d * (requests + 1)];
        sequence_mass_offsets.push_back(sequence_mass_offsets[2 * d] + blocks * mass_widths[2 * d]);
        sequence_mass_offsets.push_back(sequence_mass_offsets[2 * d + 1] + blocks * mass_widths[2 * d + 1]);
    }

    return batch{
        .request_token_ids = at::tensor(request_token_ids),
        .request_mass_weights = at::tensor(request_mass_weights),
        .request_offsets = at::tensor(request_offsets),
        .request_history_positions = at::tensor(request_history_positions),
        .request_rope_positions = at::tensor(request_rope_positions),
        .request_block_offsets = at::tensor(request_block_offsets).view({layouts, requests}),
        .sequence_block_ptrs = at::tensor(sequence_block_ptrs),
        .sequence_rope_positions = at::tensor(sequence_rope_positions),
        .sequence_offsets = at::tensor(sequence_offsets).view({layouts, requests + 1}),
        .sequence_mass_offsets = at::tensor(sequence_mass_offsets).view({layouts + 1, 2}),
    };
}

/*!
 * @brief Whether actual equals expected up to a relative difference of 1e-6, which makes an expected weight 0 exact.
 */
bool close_weight(float actual, float expected) {
    return std::abs(actual - expected) <= 1e-6F * std::abs(expected);
}

void require_close_weights(const std::vector<float>& actual, const std::vector<float>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t t = 0; t < expected.size(); t++) {
        REQUIRE(close_weight(actual[t], expected[t]));
    }
}

/*!
 * @brief Requires that each entry of actual equals the entry of expected, except where expected is -1.
 */
void require_equal_defined_offsets(const std::vector<std::int32_t>& actual, const std::vector<std::int32_t>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); i++) {
        if (expected[i] != -1) {
            REQUIRE(actual[i] == expected[i]);
        }
    }
}

void require_equal_batches(const batch& actual, const batch& expected) {
    const std::vector<std::int32_t> request_offsets = host_copy<std::int32_t>(expected.request_offsets);
    const std::int64_t input_tokens = request_offsets.back();
    const std::vector<std::int32_t> sequence_offsets = host_copy<std::int32_t>(expected.sequence_offsets);
    const std::int64_t sequence_blocks = sequence_offsets.back();

    REQUIRE((host_copy<std::int32_t>(actual.request_offsets) == request_offsets));
    REQUIRE(
        (host_copy<std::int64_t>(actual.request_history_positions) ==
         host_copy<std::int64_t>(expected.request_history_positions))
    );
    REQUIRE(
        (host_copy<std::int64_t>(actual.request_rope_positions) ==
         host_copy<std::int64_t>(expected.request_rope_positions))
    );
    REQUIRE(
        (first_entries<std::int64_t>(actual.request_token_ids, input_tokens) ==
         first_entries<std::int64_t>(expected.request_token_ids, input_tokens))
    );
    REQUIRE((actual.request_token_ids.sizes() == expected.request_token_ids.sizes()));
    require_close_weights(
        host_copy<float>(actual.request_mass_weights),
        host_copy<float>(expected.request_mass_weights)
    );
    REQUIRE((actual.sequence_offsets.sizes() == expected.sequence_offsets.sizes()));
    REQUIRE((host_copy<std::int32_t>(actual.sequence_offsets) == sequence_offsets));
    REQUIRE(
        (first_entries<std::int64_t>(actual.sequence_block_ptrs, sequence_blocks) ==
         first_entries<std::int64_t>(expected.sequence_block_ptrs, sequence_blocks))
    );
    REQUIRE(
        (first_entries<std::int32_t>(actual.sequence_rope_positions, sequence_blocks) ==
         first_entries<std::int32_t>(expected.sequence_rope_positions, sequence_blocks))
    );
    REQUIRE((actual.request_block_offsets.sizes() == expected.request_block_offsets.sizes()));
    require_equal_defined_offsets(
        host_copy<std::int32_t>(actual.request_block_offsets),
        host_copy<std::int32_t>(expected.request_block_offsets)
    );
    REQUIRE((actual.sequence_mass_offsets.sizes() == expected.sequence_mass_offsets.sizes()));
    REQUIRE((
        host_copy<std::int64_t>(actual.sequence_mass_offsets) == host_copy<std::int64_t>(expected.sequence_mass_offsets)
    ));
}

queue_step_params make_three_request_params() {
    const queue_step_params params = make_table_padding_params();
    write_requests(params, {2, 0, 1}, {5, 1, 2});
    assign(params.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 0, 0, 0});
    return params;
}

/*!
 * @brief Sets the eviction policy of the request in the request slot request_slot to a policy that evicts by its score,
 * with cycles of cycle_tokens tokens, a mass window of mass_tokens tokens and the decay a.
 */
void set_mass_policy(
    request_table& table,
    std::uint32_t request_slot,
    std::uint64_t cycle_tokens,
    std::uint64_t mass_tokens,
    double a
) {
    request_params params = download_request_params(table)[request_slot];
    params.cycle_tokens = cycle_tokens;
    params.mass_tokens = mass_tokens;
    params.threshold_quantile = 0.0;
    params.attention_mass_decay = a;
    upload_request_params(table, request_slot, params);
}

void set_mass_start_position(request_table& table, std::uint32_t request_slot, std::uint64_t mass_start_position) {
    request_params params = download_request_params(table)[request_slot];
    params.mass_start_position = mass_start_position;
    upload_request_params(table, request_slot, params);
}

/*!
 * @brief A step whose only request is a prefill chunk of 5 input tokens of the request in request slot 2, at the
 * history position 30.
 */
queue_step_params make_prefill_chunk_of_request_2() {
    const queue_step_params params = make_table_padding_params();
    write_requests(params, {2, scratch_request_slot, scratch_request_slot}, {5, 0, 0});
    assign(params.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 0, 0, 0});
    return params;
}

/*!
 * @brief A step whose only request is in request slot 1 and reads its token of the table, at the history position 20,
 * with input_tokens input tokens.
 */
queue_step_params make_table_token_request_1(std::int32_t input_tokens) {
    const queue_step_params params = make_table_padding_params();
    write_requests(params, {1, scratch_request_slot, scratch_request_slot}, {input_tokens, 0, 0});
    return params;
}

std::vector<float> mass_weights(const request_table& table, const queue_step_params& params) {
    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());
    require_equal_batches(step_batch, make_reference_batch(table, params));
    return host_copy<float>(step_batch.request_mass_weights);
}

float prefill_weight(double a, std::int64_t n, std::int64_t i) {
    return static_cast<float>(a * std::pow(1.0 - a, static_cast<double>(n - 1 - i)));
}

std::vector<std::int32_t> sequence_offsets_row(const batch& step_batch, std::int64_t layout) {
    return host_copy<std::int32_t>(step_batch.sequence_offsets[layout]);
}

/*!
 * @brief Makes the request in the request slot request_slot a request at the history position history_position and the
 * RoPE position rope_position that reads its token of the table, with one block at each RoPE position of
 * block_rope_positions in the layouts 0 and 2. The block at index j of layout d is 100 x (request_slot + 1) + 10 x d +
 * j.
 */
void set_decoding_request(
    request_table& table,
    std::int64_t request_slot,
    std::int64_t history_position,
    std::int64_t rope_position,
    const std::vector<std::int32_t>& block_rope_positions
) {
    for (const std::int64_t layout : {0, 2}) {
        std::vector<std::int64_t> ptrs;
        for (std::size_t j = 0; j < block_rope_positions.size(); j++) {
            ptrs.push_back(100 * (request_slot + 1) + 10 * layout + static_cast<std::int64_t>(j));
        }
        write_blocks(table, request_slot, layout, ptrs, block_rope_positions);
    }
    table.history_positions[request_slot].fill_(history_position);
    table.rope_positions[request_slot].fill_(rope_position);
    table.tokens[request_slot].fill_(7);
    upload_request_params(
        table,
        static_cast<std::uint32_t>(request_slot),
        make_greedy_params(static_cast<std::uint64_t>(history_position), 100)
    );
}

/*!
 * @return The batch of a step in which the requests in the request slots request_slots read their tokens of the
 * table with input_token_counts input tokens. The call requires that the batch equals the reference.
 */
batch make_decoding_batch(
    const request_table& table,
    const std::vector<std::int32_t>& request_slots,
    const std::vector<std::int32_t>& input_token_counts
) {
    const queue_step_params params = make_table_padding_params();
    std::vector<std::int32_t> padded_request_slots(3, scratch_request_slot);
    std::vector<std::int32_t> padded_counts(3, 0);
    std::ranges::copy(request_slots, padded_request_slots.begin());
    std::ranges::copy(input_token_counts, padded_counts.begin());
    write_requests(params, padded_request_slots, padded_counts);
    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());
    require_equal_batches(step_batch, make_reference_batch(table, params));
    return step_batch;
}

std::vector<std::int32_t> request_block_offsets_row(const batch& step_batch, std::int64_t layout) {
    return host_copy<std::int32_t>(step_batch.request_block_offsets[layout]);
}

/*!
 * @return The blocks of request request of step_batch in layout layout.
 */
std::vector<std::int64_t> sequence_blocks(const batch& step_batch, std::int64_t layout, std::int64_t request) {
    const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, layout);
    return host_copy<std::int64_t>(
        step_batch.sequence_block_ptrs.narrow(0, row[request], row[request + 1] - row[request])
    );
}

}  // namespace

TEST_CASE("the first input token of a request whose list ends with the block of its incomplete page is in that block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    set_decoding_request(table, 1, 6, 6, {0, 4});

    const batch step_batch = make_decoding_batch(table, {1}, {1});

    REQUIRE(request_block_offsets_row(step_batch, 0)[0] == 1);
    REQUIRE(request_block_offsets_row(step_batch, 2)[0] == sequence_offsets_row(step_batch, 2)[0] + 1);
    REQUIRE((sequence_blocks(step_batch, 0, 0) == std::vector<std::int64_t>{200, 201}));
}

TEST_CASE("a request with one block after the page of its last input token finds the block of its first input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    set_decoding_request(table, 1, 6, 6, {0, 4, 8});

    const batch step_batch = make_decoding_batch(table, {1}, {1});

    REQUIRE(request_block_offsets_row(step_batch, 0)[0] == 1);
    REQUIRE(request_block_offsets_row(step_batch, 2)[0] == sequence_offsets_row(step_batch, 2)[0] + 1);
    REQUIRE((sequence_blocks(step_batch, 0, 0) == std::vector<std::int64_t>{200, 201, 202}));
    REQUIRE((sequence_blocks(step_batch, 2, 0) == std::vector<std::int64_t>{220, 221, 222}));
}

TEST_CASE("a request with two blocks after the page of its last input token finds the block of its first input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    set_decoding_request(table, 1, 6, 6, {0, 4, 8, 12});

    const batch step_batch = make_decoding_batch(table, {1}, {2});

    REQUIRE(request_block_offsets_row(step_batch, 0)[0] == 1);
    REQUIRE(request_block_offsets_row(step_batch, 2)[0] == sequence_offsets_row(step_batch, 2)[0] + 1);
    REQUIRE((sequence_blocks(step_batch, 0, 0) == std::vector<std::int64_t>{200, 201, 202, 203}));
}

TEST_CASE("a request at a page boundary has its first input token in the block that the host appended for the page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    set_decoding_request(table, 1, 8, 8, {0, 4});
    const queue_step_params params = make_table_padding_params();
    write_requests(params, {1, scratch_request_slot, scratch_request_slot}, {1, 0, 0});
    write_appended_blocks(params, {1, 1}, {0, 2}, {0, 0}, {202, 222});

    add_blocks(table, params, c10::cuda::getCurrentCUDAStream());
    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    require_equal_batches(step_batch, make_reference_batch(table, params));
    REQUIRE(request_block_offsets_row(step_batch, 0)[0] == 2);
    REQUIRE(request_block_offsets_row(step_batch, 2)[0] == sequence_offsets_row(step_batch, 2)[0] + 2);
    REQUIRE((sequence_blocks(step_batch, 0, 0) == std::vector<std::int64_t>{200, 201, 202}));
    REQUIRE((sequence_blocks(step_batch, 2, 0) == std::vector<std::int64_t>{220, 221, 222}));
}

TEST_CASE("the first input token of a request lies in the block of its page in a sliding window list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    table.history_positions[0].fill_(25);
    table.rope_positions[0].fill_(25);
    table.tokens[0].fill_(7);
    upload_request_params(table, 0, make_greedy_params(25, 100));
    const queue_step_params params = make_window_params({0});
    assign(params.input_token_counts, std::vector<std::int32_t>{2, 0, 0});

    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    require_equal_batches(step_batch, make_reference_batch(table, params));
    for (const std::int64_t layout : {0, 1, 3}) {
        REQUIRE(request_block_offsets_row(step_batch, layout)[0] == sequence_offsets_row(step_batch, layout)[0] + 1);
        REQUIRE(sequence_blocks(step_batch, layout, 0).size() == 3);
    }
    REQUIRE((sequence_blocks(step_batch, 1, 0) == std::vector<std::int64_t>{110, 111, 112}));
}

TEST_CASE("a request after an eviction finds its first input token from the compacted RoPE positions of its pages") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    set_decoding_request(table, 2, 30, 9, {0, 4, 8, 12});
    set_decoding_request(table, 1, 6, 6, {0, 4, 8});

    const batch step_batch = make_decoding_batch(table, {2, 1}, {1, 2});

    REQUIRE(request_block_offsets_row(step_batch, 0)[0] == 2);
    REQUIRE(request_block_offsets_row(step_batch, 0)[1] == 4 + 1);
    REQUIRE(request_block_offsets_row(step_batch, 2)[0] == sequence_offsets_row(step_batch, 2)[0] + 2);
    REQUIRE(request_block_offsets_row(step_batch, 2)[1] == sequence_offsets_row(step_batch, 2)[1] + 1);
    REQUIRE((sequence_blocks(step_batch, 0, 0) == std::vector<std::int64_t>{300, 301, 302, 303}));
    REQUIRE((sequence_blocks(step_batch, 0, 1) == std::vector<std::int64_t>{200, 201, 202}));
}

TEST_CASE("the batch of a step with a prefill chunk, a decode and a verify equals the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const queue_step_params params = make_three_request_params();

    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    require_equal_batches(step_batch, make_reference_batch(table, params));
    REQUIRE((host_copy<std::int32_t>(step_batch.request_offsets) == std::vector<std::int32_t>{0, 5, 6, 8}));
    REQUIRE(
        (first_entries<std::int64_t>(step_batch.request_token_ids, 8) ==
         std::vector<std::int64_t>{1, 2, 3, 4, 5, 100, 101, 0})
    );
    REQUIRE((host_copy<std::int64_t>(step_batch.request_history_positions) == std::vector<std::int64_t>{30, 10, 20}));
    REQUIRE((sequence_offsets_row(step_batch, 0) == std::vector<std::int32_t>{0, 3, 4, 6}));
    REQUIRE((sequence_offsets_row(step_batch, 1) == std::vector<std::int32_t>{6, 10, 14, 18}));
    REQUIRE((sequence_offsets_row(step_batch, 2) == std::vector<std::int32_t>{18, 20, 21, 23}));
    REQUIRE((host_copy<std::int32_t>(step_batch.request_block_offsets[0]) == std::vector<std::int32_t>{1, 3, 5}));
    REQUIRE(
        (host_copy<std::int64_t>(step_batch.sequence_mass_offsets) ==
         std::vector<std::int64_t>{0, 0, 24, 12, 24, 12, 34, 22})
    );
    REQUIRE((host_copy<float>(step_batch.request_mass_weights) == std::vector<float>(8, 0.0F)));
}

TEST_CASE("the batch lists the blocks of each layout and request in step order") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const queue_step_params params = make_three_request_params();

    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    std::vector<std::int64_t> expected_ptrs;
    std::vector<std::int32_t> expected_rope_positions;
    for (std::int64_t layout = 0; layout < 3; layout++) {
        for (const std::int64_t request_slot : {2, 0, 1}) {
            for (std::int64_t j = 0; j < decode_block_counts[request_slot][layout]; j++) {
                expected_ptrs.push_back(decode_block_ptr(request_slot, layout, j));
                expected_rope_positions.push_back(decode_block_rope_position(request_slot, layout, j));
            }
        }
    }
    REQUIRE(expected_ptrs.size() == 23);
    REQUIRE((first_entries<std::int64_t>(step_batch.sequence_block_ptrs, 23) == expected_ptrs));
    REQUIRE((first_entries<std::int32_t>(step_batch.sequence_rope_positions, 23) == expected_rope_positions));
}

TEST_CASE("a step with fewer requests than max_running_requests gives the missing requests no tokens and no blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const queue_step_params params = make_table_padding_params();
    write_requests(params, {1, scratch_request_slot, scratch_request_slot}, {1, 0, 0});

    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(step_batch.request_offsets) == std::vector<std::int32_t>{0, 1, 1, 1}));
    for (std::int64_t layout = 0; layout < 3; layout++) {
        const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, layout);
        REQUIRE(row[1] == row[2]);
        REQUIRE(row[2] == row[3]);
    }
    require_equal_batches(step_batch, make_reference_batch(table, params));
}

TEST_CASE("the batch after add_blocks contains the appended blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const queue_step_params params = make_table_padding_params();
    write_appended_blocks(params, {1}, {0}, {0}, {7777});
    write_requests(params, {1, scratch_request_slot, scratch_request_slot}, {1, 0, 0});

    add_blocks(table, params, c10::cuda::getCurrentCUDAStream());
    const batch step_batch = make_batch(table, params, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, 0);
    REQUIRE(row[0] == 0);
    REQUIRE(row[1] == 3);
    REQUIRE(
        (first_entries<std::int64_t>(step_batch.sequence_block_ptrs, 3) ==
         std::vector<std::int64_t>{decode_block_ptr(1, 0, 0), decode_block_ptr(1, 0, 1), 7777})
    );
    require_equal_batches(step_batch, make_reference_batch(table, params));
}

TEST_CASE("every input token of a prefill chunk inside the mass window has its decayed weight") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 16, 0.25);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    for (std::int64_t i = 0; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.25, 5, i)));
    }
    REQUIRE((std::vector<float>(weights.begin() + 5, weights.end()) == std::vector<float>(3, 0.0F)));
}

TEST_CASE("a prefill chunk that contains the window start has weight 0 before it and decays from its last token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 35, 3, 0.25);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    REQUIRE(weights[0] == 0.0F);
    REQUIRE(weights[1] == 0.0F);
    for (std::int64_t i = 2; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.25, 5, i)));
    }
}

TEST_CASE("a prefill chunk before the window start has weight 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 5, 0.25);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    REQUIRE((weights == std::vector<float>(8, 0.0F)));
}

TEST_CASE("a request that reads its token of the table has weight 1 inside the mass window and 0 before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();

    SECTION("without drafts, inside the mass window") {
        set_mass_policy(table, 1, 24, 8, 0.25);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(1));
        REQUIRE(weights[0] == 1.0F);
        REQUIRE(weights[1] == 0.0F);
    }
    SECTION("without drafts, before the mass window") {
        set_mass_policy(table, 1, 24, 3, 0.25);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(1));
        REQUIRE((weights == std::vector<float>(8, 0.0F)));
    }
    SECTION("with drafts, inside the mass window") {
        set_mass_policy(table, 1, 24, 8, 0.25);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE(weights[0] == 1.0F);
        REQUIRE(weights[1] == 1.0F);
        REQUIRE(weights[2] == 0.0F);
    }
    SECTION("with drafts, across the window start") {
        set_mass_policy(table, 1, 24, 3, 0.25);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE(weights[0] == 0.0F);
        REQUIRE(weights[1] == 1.0F);
    }
    SECTION("with drafts, before the mass window") {
        set_mass_policy(table, 1, 24, 2, 0.25);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE((weights == std::vector<float>(8, 0.0F)));
    }
}

TEST_CASE("a mass window of a whole cycle gives every input token of the cycle its weight") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    table.history_positions[2].fill_(32);
    set_mass_policy(table, 2, 8, 8, 0.5);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    for (std::int64_t i = 0; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.5, 5, i)));
    }
}

TEST_CASE("the input tokens of a prefill chunk before the mass_start_position have weight 0 inside the mass window") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 16, 0.25);
    set_mass_start_position(table, 2, 32);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    REQUIRE(weights[0] == 0.0F);
    REQUIRE(weights[1] == 0.0F);
    for (std::int64_t i = 2; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.25, 5, i)));
    }
}

TEST_CASE("a mass_start_position before the window start leaves the weights of a prefill chunk unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 35, 3, 0.25);
    set_mass_start_position(table, 2, 31);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    REQUIRE(weights[0] == 0.0F);
    REQUIRE(weights[1] == 0.0F);
    for (std::int64_t i = 2; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.25, 5, i)));
    }
}

TEST_CASE("a request that reads its token of the table has weight 0 before its mass_start_position") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 1, 24, 8, 0.25);

    SECTION("at the mass_start_position") {
        set_mass_start_position(table, 1, 20);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE(weights[0] == 1.0F);
        REQUIRE(weights[1] == 1.0F);
    }
    SECTION("one token before the mass_start_position") {
        set_mass_start_position(table, 1, 21);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE(weights[0] == 0.0F);
        REQUIRE(weights[1] == 1.0F);
    }
    SECTION("with every input token before the mass_start_position") {
        set_mass_start_position(table, 1, 22);
        const std::vector<float> weights = mass_weights(table, make_table_token_request_1(2));
        REQUIRE((weights == std::vector<float>(8, 0.0F)));
    }
}

TEST_CASE("the requests of one step have the weights of their own policies") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 16, 0.25);
    set_mass_policy(table, 1, 24, 3, 0.125);
    set_mass_policy(table, 0, 16, 8, 0.5);
    const queue_step_params params = make_three_request_params();

    const std::vector<float> weights = mass_weights(table, params);

    REQUIRE(close_weight(weights[0], prefill_weight(0.25, 5, 0)));
    REQUIRE(close_weight(weights[4], prefill_weight(0.25, 5, 4)));
    REQUIRE(weights[5] == 1.0F);
    REQUIRE(weights[6] == 0.0F);
    REQUIRE(weights[7] == 1.0F);
}

}  // namespace pulsarlm::core::testing
