#include "pulsarlm/core/step.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

engine_shape make_shape() {
    return engine_shape{
        .page_size = 4,
        .max_decode_tokens = 2,
        .max_running_requests = 3,
        .max_context_window = 16,
        .max_prefill_tokens = 8,
        .max_evicting_requests = 2,
    };
}

std::vector<block_descriptor> make_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 1},
        kv_block_descriptor{.bytes = 64, .layout_id = 2, .query_heads = 1},
    };
}

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_request_id = 3;
const std::vector<std::int64_t> layout_offsets{0, 4, 8, 12};

template <typename element_type> std::vector<element_type> host_copy(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

std::vector<bool> host_flags(const at::Tensor& tensor) {
    const std::vector<std::uint8_t> bytes = host_copy<std::uint8_t>(tensor.to(at::kByte));
    return std::vector<bool>(bytes.begin(), bytes.end());
}

template <typename element_type> std::vector<element_type> first_entries(const at::Tensor& tensor, std::int64_t count) {
    return host_copy<element_type>(tensor.reshape({-1}).narrow(0, 0, count));
}

template <typename element_type> void assign(const at::Tensor& part, const std::vector<element_type>& values) {
    part.copy_(at::tensor(values).view(part.sizes()).to(part.device()));
}

request_table make_table() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    return make_request_table(make_shape(), descriptors, 5, at::kFloat, communicator(), device);
}

void write_blocks(
    const request_table& table,
    std::int64_t request_id,
    std::int64_t layout,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(ptrs.size());
    assign(table.block_ptrs[request_id].narrow(0, layout_offsets[layout], blocks), ptrs);
    assign(table.block_rope_positions[request_id].narrow(0, layout_offsets[layout], blocks), rope_positions);
    table.block_counts[request_id][layout].fill_(blocks);
}

step_change make_padding_change() {
    const std::vector<block_descriptor> descriptors = make_descriptors();
    step_change change = make_step_change(make_shape(), descriptors, size_bucket, device);
    change.request_ids.fill_(scratch_request_id);
    change.appended_block_request_ids.fill_(scratch_request_id);
    change.replaced_block_request_ids.fill_(scratch_request_id);
    return change;
}

void write_appended_blocks(
    const step_change& change,
    const std::vector<std::int32_t>& request_ids,
    const std::vector<std::int32_t>& layouts,
    const std::vector<std::int32_t>& offsets,
    const std::vector<std::int64_t>& ptrs
) {
    const std::int64_t blocks = static_cast<std::int64_t>(request_ids.size());
    assign(change.appended_block_request_ids.narrow(0, 0, blocks), request_ids);
    assign(change.appended_block_layouts.narrow(0, 0, blocks), layouts);
    assign(change.appended_block_offsets.narrow(0, 0, blocks), offsets);
    assign(change.appended_block_ptrs.narrow(0, 0, blocks), ptrs);
}

void write_replaced_blocks(
    const step_change& change,
    const std::vector<std::int32_t>& request_ids,
    const std::vector<std::int32_t>& indices,
    const std::vector<std::int64_t>& ptrs
) {
    const std::int64_t blocks = static_cast<std::int64_t>(request_ids.size());
    assign(change.replaced_block_request_ids.narrow(0, 0, blocks), request_ids);
    assign(change.replaced_block_indices.narrow(0, 0, blocks), indices);
    assign(change.replaced_block_ptrs.narrow(0, 0, blocks), ptrs);
}

void write_requests(
    const step_change& change,
    const std::vector<std::int32_t>& request_ids,
    const std::vector<std::int32_t>& input_token_counts,
    const std::vector<std::uint8_t>& reads_table_tokens,
    const std::vector<std::uint8_t>& drafts,
    const std::vector<std::int32_t>& written_block_counts
) {
    assign(change.request_ids, request_ids);
    assign(change.input_token_counts, input_token_counts);
    assign(change.reads_table_tokens, reads_table_tokens);
    assign(change.drafts, drafts);
    change.generates.fill_(true);
    assign(change.written_block_counts, written_block_counts);
}

void apply_reference(
    std::vector<std::int64_t>& block_ptrs,
    std::vector<std::int32_t>& block_rope_positions,
    std::vector<std::int32_t>& block_counts,
    const request_table& table,
    const step_change& change
) {
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t scratch_row = table.block_counts.size(0) - 1;
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);
    const auto page_size = static_cast<std::int32_t>(table.page_size);

    const std::vector<std::int32_t> request_ids = host_copy<std::int32_t>(change.request_ids);
    const std::vector<std::int64_t> window_layouts = host_copy<std::int64_t>(table.sliding_window_layouts);
    const std::vector<std::int32_t> dropped_counts = host_copy<std::int32_t>(change.dropped_block_counts);
    const auto windows = static_cast<std::int64_t>(window_layouts.size());
    std::map<std::int64_t, std::int32_t> emptied_list_positions;
    for (std::size_t r = 0; r < request_ids.size(); r++) {
        for (std::int64_t w = 0; w < windows; w++) {
            const std::int64_t request_id = request_ids[r];
            const std::int64_t layout = window_layouts[w];
            const std::int32_t dropped = dropped_counts[r * windows + w];
            if (dropped == 0) {
                continue;
            }
            const std::int64_t list_start = request_id * request_blocks + offsets[layout];
            const std::int32_t n = block_counts[request_id * layouts + layout];
            if (dropped == n) {
                emptied_list_positions[request_id * layouts + layout] = block_rope_positions[list_start + n - 1];
            }
            for (std::int32_t j = 0; j + dropped < n; j++) {
                block_ptrs[list_start + j] = block_ptrs[list_start + j + dropped];
                block_rope_positions[list_start + j] = block_rope_positions[list_start + j + dropped];
            }
            block_counts[request_id * layouts + layout] -= dropped;
        }
    }

    const std::vector<std::int32_t> appended_request_ids = host_copy<std::int32_t>(change.appended_block_request_ids);
    const std::vector<std::int32_t> appended_layouts = host_copy<std::int32_t>(change.appended_block_layouts);
    const std::vector<std::int32_t> appended_offsets = host_copy<std::int32_t>(change.appended_block_offsets);
    const std::vector<std::int64_t> appended_ptrs = host_copy<std::int64_t>(change.appended_block_ptrs);
    const std::vector<std::int32_t> counts_before = block_counts;
    const std::vector<std::int32_t> rope_positions_before = block_rope_positions;
    for (std::size_t i = 0; i < appended_request_ids.size(); i++) {
        const std::int64_t request_id = appended_request_ids[i];
        const std::int64_t layout = appended_layouts[i];
        const std::int64_t list_start = request_id * request_blocks + offsets[layout];
        const std::int32_t n = counts_before[request_id * layouts + layout];
        const std::int32_t o = appended_offsets[i];
        const auto emptied = emptied_list_positions.find(request_id * layouts + layout);
        block_ptrs[list_start + n + o] = appended_ptrs[i];
        if (n > 0) {
            block_rope_positions[list_start + n + o] = rope_positions_before[list_start + n - 1] + (o + 1) * page_size;
        } else if (emptied != emptied_list_positions.end()) {
            block_rope_positions[list_start + n + o] = emptied->second + (o + 1) * page_size;
        } else {
            block_rope_positions[list_start + n + o] = o * page_size;
        }
    }
    for (std::size_t i = 0; i < appended_request_ids.size(); i++) {
        block_counts[appended_request_ids[i] * layouts + appended_layouts[i]] += 1;
    }

    const std::vector<std::int32_t> replaced_request_ids = host_copy<std::int32_t>(change.replaced_block_request_ids);
    const std::vector<std::int32_t> replaced_indices = host_copy<std::int32_t>(change.replaced_block_indices);
    const std::vector<std::int64_t> replaced_ptrs = host_copy<std::int64_t>(change.replaced_block_ptrs);
    for (std::size_t i = 0; i < replaced_request_ids.size(); i++) {
        block_ptrs[replaced_request_ids[i] * request_blocks + replaced_indices[i]] = replaced_ptrs[i];
    }

    for (std::int64_t layout = 0; layout < layouts; layout++) {
        block_counts[scratch_row * layouts + layout] = 0;
    }
}

batch make_reference_batch(const request_table& table, const step_change& change) {
    const std::int64_t requests = table.block_counts.size(0) - 1;
    const std::int64_t layouts = table.block_counts.size(1);
    const std::int64_t request_blocks = table.block_ptrs.size(1);
    const std::int64_t tokens = change.prefill_tokens.size(0);

    const std::vector<std::int64_t> block_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> block_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> block_counts = host_copy<std::int32_t>(table.block_counts);
    const std::vector<std::int64_t> table_tokens = host_copy<std::int64_t>(table.tokens);
    const std::vector<std::int64_t> history_positions = host_copy<std::int64_t>(table.history_positions);
    const std::vector<std::int64_t> rope_positions = host_copy<std::int64_t>(table.rope_positions);
    const std::vector<std::int32_t> offsets = host_copy<std::int32_t>(table.layout_offsets);
    const std::vector<std::int64_t> mass_widths = host_copy<std::int64_t>(table.layout_mass_widths);
    const std::vector<std::int64_t> cycle_tokens = host_copy<std::int64_t>(table.cycle_tokens);
    const std::vector<std::int64_t> mass_tokens = host_copy<std::int64_t>(table.mass_tokens);
    const std::vector<double> threshold_quantiles = host_copy<double>(table.threshold_quantiles);
    const std::vector<double> attention_mass_decays = host_copy<double>(table.attention_mass_decays);

    const std::vector<std::int32_t> request_ids = host_copy<std::int32_t>(change.request_ids);
    const std::vector<std::int32_t> input_token_counts = host_copy<std::int32_t>(change.input_token_counts);
    const std::vector<bool> reads_table_tokens = host_flags(change.reads_table_tokens);
    const std::vector<std::int64_t> prefill_tokens = host_copy<std::int64_t>(change.prefill_tokens);
    const std::vector<std::int32_t> written_block_counts = host_copy<std::int32_t>(change.written_block_counts);

    std::vector<std::int32_t> request_offsets{0};
    for (std::int64_t r = 0; r < requests; r++) {
        request_offsets.push_back(request_offsets.back() + input_token_counts[r]);
    }

    std::vector<std::int64_t> request_history_positions;
    std::vector<std::int64_t> request_rope_positions;
    for (std::int64_t r = 0; r < requests; r++) {
        request_history_positions.push_back(history_positions[request_ids[r]]);
        request_rope_positions.push_back(rope_positions[request_ids[r]]);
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
            request_token_ids.push_back(i == 0 ? table_tokens[request_ids[r]] : 0);
        } else {
            request_token_ids.push_back(prefill_tokens[p]);
        }

        const std::int64_t request_id = request_ids[r];
        const std::int64_t n = input_token_counts[r];
        const std::int64_t h = history_positions[request_id];
        const std::int64_t c = cycle_tokens[request_id];
        const std::int64_t window_start = (h / c + 1) * c - mass_tokens[request_id];
        const double a = attention_mass_decays[request_id];
        if (p >= request_offsets[requests] ||
            threshold_quantiles[request_id] == -std::numeric_limits<double>::infinity() || h + i < window_start) {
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
            flat.push_back(flat.back() + block_counts[request_ids[r] * layouts + d]);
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
                const std::int64_t cell = request_ids[r] * request_blocks + offsets[d] + j;
                sequence_block_ptrs[flat[k] + j] = block_ptrs[cell];
                sequence_rope_positions[flat[k] + j] = block_rope_positions[cell];
            }
        }
    }

    std::vector<std::int32_t> request_block_offsets;
    for (std::int64_t d = 0; d < layouts; d++) {
        for (std::int64_t r = 0; r < requests; r++) {
            request_block_offsets.push_back(sequence_offsets[d * (requests + 1) + r + 1] - written_block_counts[r]);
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
    REQUIRE((
        host_copy<std::int32_t>(actual.request_block_offsets) == host_copy<std::int32_t>(expected.request_block_offsets)
    ));
    REQUIRE((actual.sequence_mass_offsets.sizes() == expected.sequence_mass_offsets.sizes()));
    REQUIRE((
        host_copy<std::int64_t>(actual.sequence_mass_offsets) == host_copy<std::int64_t>(expected.sequence_mass_offsets)
    ));
}

request_table make_table_with_request_1_blocks() {
    request_table table = make_table();
    write_blocks(table, 1, 0, {100, 101}, {0, 4});
    return table;
}

const std::vector<std::vector<std::int64_t>> step_block_counts{{1, 4, 1}, {2, 4, 2}, {3, 4, 2}};

std::int64_t step_block_ptr(std::int64_t request_id, std::int64_t layout, std::int64_t j) {
    return 1000 + 100 * request_id + 10 * layout + j;
}

std::int32_t step_block_rope_position(std::int64_t request_id, std::int64_t layout, std::int64_t j) {
    return static_cast<std::int32_t>(500 + 100 * request_id + 10 * layout + j);
}

request_table make_step_table() {
    request_table table = make_table();
    for (std::int64_t request_id = 0; request_id < 3; request_id++) {
        for (std::int64_t layout = 0; layout < 3; layout++) {
            std::vector<std::int64_t> ptrs;
            std::vector<std::int32_t> rope_positions;
            for (std::int64_t j = 0; j < step_block_counts[request_id][layout]; j++) {
                ptrs.push_back(step_block_ptr(request_id, layout, j));
                rope_positions.push_back(step_block_rope_position(request_id, layout, j));
            }
            write_blocks(table, request_id, layout, ptrs, rope_positions);
        }
    }
    assign(table.history_positions, std::vector<std::int64_t>{10, 20, 30, 0});
    assign(table.rope_positions, std::vector<std::int64_t>{11, 21, 31, 0});
    assign(table.tokens, std::vector<std::int64_t>{100, 101, 102, 0});
    return table;
}

step_change make_step_change_of_three_requests() {
    step_change change = make_padding_change();
    write_requests(change, {2, 0, 1}, {5, 1, 2}, {0, 1, 1}, {0, 0, 1}, {2, 1, 1});
    assign(change.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 0, 0, 0});
    return change;
}

/*!
 * @brief Sets the eviction policy of the request request_id to a policy that evicts by its score, with cycles of
 * cycle_tokens tokens, a mass window of mass_tokens tokens and the decay a.
 */
void set_mass_policy(
    const request_table& table,
    std::int64_t request_id,
    std::int64_t cycle_tokens,
    std::int64_t mass_tokens,
    double a
) {
    table.cycle_tokens[request_id].fill_(cycle_tokens);
    table.mass_tokens[request_id].fill_(mass_tokens);
    table.threshold_quantiles[request_id].fill_(0.0);
    table.attention_mass_decays[request_id].fill_(a);
}

/*!
 * @brief A step whose only request is a prefill chunk of 5 input tokens of the request with the request id 2, at the
 * history position 30.
 */
step_change make_prefill_chunk_of_request_2() {
    step_change change = make_padding_change();
    write_requests(change, {2, scratch_request_id, scratch_request_id}, {5, 0, 0}, {0, 0, 0}, {0, 0, 0}, {2, 0, 0});
    assign(change.prefill_tokens, std::vector<std::int64_t>{1, 2, 3, 4, 5, 0, 0, 0});
    return change;
}

/*!
 * @brief A step whose only request has the request id 1 and reads its token of the table, at the history position 20,
 * with input_tokens input tokens.
 */
step_change make_table_token_request_1(std::int32_t input_tokens) {
    step_change change = make_padding_change();
    write_requests(
        change,
        {1, scratch_request_id, scratch_request_id},
        {input_tokens, 0, 0},
        {1, 0, 0},
        {input_tokens > 1 ? std::uint8_t{1} : std::uint8_t{0}, 0, 0},
        {1, 0, 0}
    );
    return change;
}

std::vector<float> mass_weights(const request_table& table, const step_change& change) {
    const batch step_batch = make_batch(table, change, c10::cuda::getCurrentCUDAStream());
    require_equal_batches(step_batch, make_reference_batch(table, change));
    return host_copy<float>(step_batch.request_mass_weights);
}

float prefill_weight(double a, std::int64_t n, std::int64_t i) {
    return static_cast<float>(a * std::pow(1.0 - a, static_cast<double>(n - 1 - i)));
}

std::vector<std::int32_t> sequence_offsets_row(const batch& step_batch, std::int64_t layout) {
    return host_copy<std::int32_t>(step_batch.sequence_offsets[layout]);
}

/*!
 * @brief A kv layout, a sliding window layout with a window of 4 tokens, a recurrent state layout and a sliding window
 * layout with a window of 10 tokens, each with a capacity of 4 blocks.
 */
std::vector<block_descriptor> make_window_descriptors() {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window = 4},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 3, .window = 10},
    };
}

constexpr std::int64_t window_request_blocks = 16;

request_table make_window_table() {
    const std::vector<block_descriptor> descriptors = make_window_descriptors();
    return make_request_table(make_shape(), descriptors, 5, at::kFloat, communicator(), device);
}

void write_window_blocks(
    const request_table& table,
    std::int64_t request_id,
    std::int64_t layout,
    const std::vector<std::int64_t>& ptrs,
    const std::vector<std::int32_t>& rope_positions
) {
    const std::int64_t blocks = static_cast<std::int64_t>(ptrs.size());
    assign(table.block_ptrs[request_id].narrow(0, 4 * layout, blocks), ptrs);
    assign(table.block_rope_positions[request_id].narrow(0, 4 * layout, blocks), rope_positions);
    table.block_counts[request_id][layout].fill_(blocks);
}

/*!
 * @brief A table of the window descriptors in which the requests with the request ids 0 and 1 have three blocks in each
 * layout, at the RoPE positions 20, 24 and 28.
 */
request_table make_filled_window_table() {
    request_table table = make_window_table();
    for (std::int64_t request_id = 0; request_id < 2; request_id++) {
        for (std::int64_t layout = 0; layout < 4; layout++) {
            const std::int64_t first = 100 * (request_id + 1) + 10 * layout;
            write_window_blocks(table, request_id, layout, {first, first + 1, first + 2}, {20, 24, 28});
        }
    }
    return table;
}

/*!
 * @brief A change of the window descriptors whose requests have the request ids request_ids, followed by padding
 * requests, with the dropped block counts dropped_counts of the two sliding window layouts of each request.
 */
step_change
make_window_change(const std::vector<std::int32_t>& request_ids, const std::vector<std::int32_t>& dropped_counts) {
    const std::vector<block_descriptor> descriptors = make_window_descriptors();
    step_change change = make_step_change(make_shape(), descriptors, size_bucket, device);
    std::vector<std::int32_t> padded_request_ids(3, scratch_request_id);
    std::ranges::copy(request_ids, padded_request_ids.begin());
    std::vector<std::int32_t> counts(6, 0);
    std::ranges::copy(dropped_counts, counts.begin());
    assign(change.request_ids, padded_request_ids);
    assign(change.dropped_block_counts, counts);
    change.appended_block_request_ids.fill_(scratch_request_id);
    change.replaced_block_request_ids.fill_(scratch_request_id);
    return change;
}

/*!
 * @brief Applies change to table and requires that the rows of the requests equal the rows that apply_reference makes.
 */
void require_reference_application(request_table& table, const step_change& change) {
    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    apply_reference(expected_ptrs, expected_rope_positions, expected_counts, table, change);

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(table.block_counts);
    REQUIRE((counts == expected_counts));
    for (std::int64_t request_id = 0; request_id < 3; request_id++) {
        for (std::int64_t layout = 0; layout < 4; layout++) {
            const std::int64_t start = request_id * window_request_blocks + 4 * layout;
            const std::int64_t end = start + counts[request_id * 4 + layout];
            REQUIRE(
                (std::vector<std::int64_t>(ptrs.begin() + start, ptrs.begin() + end) ==
                 std::vector<std::int64_t>(expected_ptrs.begin() + start, expected_ptrs.begin() + end))
            );
            REQUIRE(
                (std::vector<std::int32_t>(rope_positions.begin() + start, rope_positions.begin() + end) ==
                 std::vector<std::int32_t>(
                     expected_rope_positions.begin() + start,
                     expected_rope_positions.begin() + end
                 ))
            );
        }
    }
}

std::vector<std::int64_t> window_list(const request_table& table, std::int64_t request_id, std::int64_t layout) {
    const std::int64_t count = host_copy<std::int32_t>(table.block_counts[request_id])[layout];
    return host_copy<std::int64_t>(table.block_ptrs[request_id].narrow(0, 4 * layout, count));
}

std::vector<std::int32_t>
window_rope_positions(const request_table& table, std::int64_t request_id, std::int64_t layout) {
    const std::int64_t count = host_copy<std::int32_t>(table.block_counts[request_id])[layout];
    return host_copy<std::int32_t>(table.block_rope_positions[request_id].narrow(0, 4 * layout, count));
}

}  // namespace

TEST_CASE("dropped blocks leave the front of a sliding window list and the remaining blocks move to its front") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({1}, {2, 0});

    require_reference_application(table, change);

    REQUIRE((window_list(table, 1, 1) == std::vector<std::int64_t>{212}));
    REQUIRE((window_rope_positions(table, 1, 1) == std::vector<std::int32_t>{28}));
    REQUIRE((window_list(table, 1, 0) == std::vector<std::int64_t>{200, 201, 202}));
    REQUIRE((window_list(table, 1, 3) == std::vector<std::int64_t>{230, 231, 232}));
    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{110, 111, 112}));
}

TEST_CASE("a step that drops and appends blocks of one sliding window list puts the appended blocks after the rest") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({0}, {1, 0});
    write_appended_blocks(change, {0, 0, 0, 0}, {0, 1, 1, 3}, {0, 0, 1, 0}, {103, 113, 114, 133});

    require_reference_application(table, change);

    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{111, 112, 113, 114}));
    REQUIRE((window_rope_positions(table, 0, 1) == std::vector<std::int32_t>{24, 28, 32, 36}));
    REQUIRE((window_list(table, 0, 0) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((window_rope_positions(table, 0, 0) == std::vector<std::int32_t>{20, 24, 28, 32}));
    REQUIRE((window_list(table, 0, 3) == std::vector<std::int64_t>{130, 131, 132, 133}));
}

TEST_CASE("a drop count of 0 leaves a sliding window list as the appended blocks make it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({1, 0}, {0, 0, 0, 0});
    write_appended_blocks(change, {1}, {1}, {0}, {213});

    require_reference_application(table, change);

    REQUIRE((window_list(table, 1, 1) == std::vector<std::int64_t>{210, 211, 212, 213}));
    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{110, 111, 112}));
}

TEST_CASE("two sliding window layouts of two requests drop their own numbers of blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({1, 0}, {1, 2, 2, 1});
    write_appended_blocks(change, {0, 1, 1}, {3, 1, 3}, {0, 0, 0}, {133, 213, 233});

    require_reference_application(table, change);

    REQUIRE((window_list(table, 1, 1) == std::vector<std::int64_t>{211, 212, 213}));
    REQUIRE((window_list(table, 1, 3) == std::vector<std::int64_t>{232, 233}));
    REQUIRE((window_rope_positions(table, 1, 3) == std::vector<std::int32_t>{28, 32}));
    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{112}));
    REQUIRE((window_list(table, 0, 3) == std::vector<std::int64_t>{131, 132, 133}));
    REQUIRE((window_list(table, 0, 0) == std::vector<std::int64_t>{100, 101, 102}));
    REQUIRE((window_list(table, 1, 0) == std::vector<std::int64_t>{200, 201, 202}));
}

TEST_CASE(
    "a block appended to a list that the drops empty continues from the RoPE position of the last dropped block"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({0}, {3, 0});
    write_appended_blocks(change, {0, 0}, {1, 1}, {0, 1}, {113, 114});

    require_reference_application(table, change);

    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{113, 114}));
    REQUIRE((window_rope_positions(table, 0, 1) == std::vector<std::int32_t>{32, 36}));
}

TEST_CASE("the drops of padding requests leave the scratch row without blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_filled_window_table();
    const step_change change = make_window_change({}, {});

    require_reference_application(table, change);

    REQUIRE((host_copy<std::int32_t>(table.block_counts[scratch_request_id]) == std::vector<std::int32_t>(4, 0)));
    REQUIRE((window_list(table, 0, 1) == std::vector<std::int64_t>{110, 111, 112}));
}

TEST_CASE("an appended block goes to the end of its block list and the count grows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table_with_request_1_blocks();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {1}, {0}, {0}, {102});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[1], 3) == std::vector<std::int64_t>{100, 101, 102}));
    REQUIRE(host_copy<std::int32_t>(table.block_rope_positions[1])[2] == 8);
    std::vector<std::int32_t> expected_counts(12, 0);
    expected_counts[1 * 3 + 0] = 3;
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("two blocks appended to one list go to consecutive entries") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table_with_request_1_blocks();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {1, 1}, {0, 0}, {0, 1}, {102, 103});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[1], 4) == std::vector<std::int64_t>{100, 101, 102, 103}));
    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[1], 4) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(host_copy<std::int32_t>(table.block_counts[1])[0] == 4);
}

TEST_CASE("an appended block of another layout starts at the offset of that layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {0}, {2}, {0}, {500});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE(host_copy<std::int64_t>(table.block_ptrs[0])[8] == 500);
    REQUIRE(host_copy<std::int32_t>(table.block_rope_positions[0])[8] == 0);
    REQUIRE(host_copy<std::int32_t>(table.block_counts[0])[2] == 1);
}

TEST_CASE("blocks appended to an empty list start at RoPE position 0 and are one page apart") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {2, 2, 2}, {0, 0, 0}, {0, 1, 2}, {300, 301, 302});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int64_t>(table.block_ptrs[2], 3) == std::vector<std::int64_t>{300, 301, 302}));
    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[2], 3) == std::vector<std::int32_t>{0, 4, 8}));
}

TEST_CASE("blocks appended after an eviction continue from the RoPE position of the last block of the list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 1, 0, {100, 101, 102}, {0, 4, 8});
    write_blocks(table, 1, 2, {110, 111}, {4, 8});
    const step_change change = make_padding_change();
    write_appended_blocks(change, {1, 1, 1}, {0, 2, 2}, {0, 0, 1}, {103, 112, 113});

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    apply_reference(expected_ptrs, expected_rope_positions, expected_counts, table, change);

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((first_entries<std::int32_t>(table.block_rope_positions[1], 4) == std::vector<std::int32_t>{0, 4, 8, 12}));
    REQUIRE(
        (host_copy<std::int32_t>(table.block_rope_positions[1].narrow(0, 8, 4)) ==
         std::vector<std::int32_t>{4, 8, 12, 16})
    );
    REQUIRE((host_copy<std::int32_t>(table.block_rope_positions) == expected_rope_positions));
    REQUIRE((host_copy<std::int64_t>(table.block_ptrs) == expected_ptrs));
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("blocks appended to a list whose RoPE positions do not start at 0 continue from its last block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 0, 0, {100, 101}, {20, 24});
    const step_change change = make_padding_change();
    write_appended_blocks(change, {0, 0}, {0, 0}, {0, 1}, {102, 103});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE(
        (first_entries<std::int32_t>(table.block_rope_positions[0], 4) == std::vector<std::int32_t>{20, 24, 28, 32})
    );
}

TEST_CASE("padding entries on the scratch row leave the rows of the requests as the reference has them") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    table.block_rope_positions[scratch_request_id].fill_(77);
    table.block_ptrs[scratch_request_id].fill_(88);
    const step_change change = make_padding_change();
    write_appended_blocks(
        change,
        {0, scratch_request_id, scratch_request_id, 1},
        {0, 2, 0, 2},
        {0, 0, 1, 0},
        {900, 0, 0, 903}
    );

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    apply_reference(expected_ptrs, expected_rope_positions, expected_counts, table, change);

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    REQUIRE(
        (std::vector<std::int64_t>(ptrs.begin(), ptrs.begin() + 3 * 12) ==
         std::vector<std::int64_t>(expected_ptrs.begin(), expected_ptrs.begin() + 3 * 12))
    );
    REQUIRE(
        (std::vector<std::int32_t>(rope_positions.begin(), rope_positions.begin() + 3 * 12) ==
         std::vector<std::int32_t>(expected_rope_positions.begin(), expected_rope_positions.begin() + 3 * 12))
    );
    REQUIRE(rope_positions[0 * 12 + 1] == step_block_rope_position(0, 0, 0) + 4);
    REQUIRE(rope_positions[1 * 12 + 8 + 2] == step_block_rope_position(1, 2, 1) + 4);
    REQUIRE((host_copy<std::int32_t>(table.block_counts) == expected_counts));
}

TEST_CASE("a replaced block goes to its index in the row") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    write_blocks(table, 2, 1, {10, 11, 12, 13}, {0, 0, 0, 0});
    const step_change change = make_padding_change();
    write_replaced_blocks(change, {2}, {6}, {99});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE(
        (host_copy<std::int64_t>(table.block_ptrs[2].narrow(0, 4, 4)) == std::vector<std::int64_t>{10, 11, 99, 13})
    );
    REQUIRE(host_copy<std::int32_t>(table.block_counts[2])[1] == 4);
}

TEST_CASE("the padding of the change of a step leaves the scratch row without blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_table();
    const step_change change = make_padding_change();

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(table.block_counts) == std::vector<std::int32_t>(12, 0)));
}

TEST_CASE("the applied table equals the reference for a mixed change of a step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {0, 2, 0, 1}, {0, 2, 0, 2}, {0, 0, 1, 0}, {900, 901, 902, 903});
    write_replaced_blocks(change, {1, 2}, {5, 7}, {950, 951});

    std::vector<std::int64_t> expected_ptrs = host_copy<std::int64_t>(table.block_ptrs);
    std::vector<std::int32_t> expected_rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    std::vector<std::int32_t> expected_counts = host_copy<std::int32_t>(table.block_counts);
    apply_reference(expected_ptrs, expected_rope_positions, expected_counts, table, change);

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int64_t> ptrs = host_copy<std::int64_t>(table.block_ptrs);
    const std::vector<std::int32_t> rope_positions = host_copy<std::int32_t>(table.block_rope_positions);
    const std::vector<std::int32_t> counts = host_copy<std::int32_t>(table.block_counts);
    REQUIRE(
        (std::vector<std::int64_t>(ptrs.begin(), ptrs.begin() + 3 * 12) ==
         std::vector<std::int64_t>(expected_ptrs.begin(), expected_ptrs.begin() + 3 * 12))
    );
    REQUIRE(
        (std::vector<std::int32_t>(rope_positions.begin(), rope_positions.begin() + 3 * 12) ==
         std::vector<std::int32_t>(expected_rope_positions.begin(), expected_rope_positions.begin() + 3 * 12))
    );
    REQUIRE((counts == expected_counts));
    REQUIRE((std::vector<std::int32_t>(counts.begin() + 3 * 3, counts.end()) == std::vector<std::int32_t>(3, 0)));
}

TEST_CASE("the batch of a step with a prefill chunk, a decode and a verify equals the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
    const step_change change = make_step_change_of_three_requests();

    const batch step_batch = make_batch(table, change, c10::cuda::getCurrentCUDAStream());

    require_equal_batches(step_batch, make_reference_batch(table, change));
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
    const request_table table = make_step_table();
    const step_change change = make_step_change_of_three_requests();

    const batch step_batch = make_batch(table, change, c10::cuda::getCurrentCUDAStream());

    std::vector<std::int64_t> expected_ptrs;
    std::vector<std::int32_t> expected_rope_positions;
    for (std::int64_t layout = 0; layout < 3; layout++) {
        for (const std::int64_t request_id : {2, 0, 1}) {
            for (std::int64_t j = 0; j < step_block_counts[request_id][layout]; j++) {
                expected_ptrs.push_back(step_block_ptr(request_id, layout, j));
                expected_rope_positions.push_back(step_block_rope_position(request_id, layout, j));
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
    const request_table table = make_step_table();
    const step_change change = make_padding_change();
    write_requests(change, {1, scratch_request_id, scratch_request_id}, {1, 0, 0}, {1, 0, 0}, {0, 0, 0}, {1, 0, 0});

    const batch step_batch = make_batch(table, change, c10::cuda::getCurrentCUDAStream());

    REQUIRE((host_copy<std::int32_t>(step_batch.request_offsets) == std::vector<std::int32_t>{0, 1, 1, 1}));
    for (std::int64_t layout = 0; layout < 3; layout++) {
        const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, layout);
        REQUIRE(row[1] == row[2]);
        REQUIRE(row[2] == row[3]);
    }
    require_equal_batches(step_batch, make_reference_batch(table, change));
}

TEST_CASE("the batch after an applied change of a step contains the appended blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    request_table table = make_step_table();
    const step_change change = make_padding_change();
    write_appended_blocks(change, {1}, {0}, {0}, {7777});
    write_requests(change, {1, scratch_request_id, scratch_request_id}, {1, 0, 0}, {1, 0, 0}, {0, 0, 0}, {1, 0, 0});

    apply_step_change(table, change, c10::cuda::getCurrentCUDAStream());
    const batch step_batch = make_batch(table, change, c10::cuda::getCurrentCUDAStream());

    const std::vector<std::int32_t> row = sequence_offsets_row(step_batch, 0);
    REQUIRE(row[0] == 0);
    REQUIRE(row[1] == 3);
    REQUIRE(
        (first_entries<std::int64_t>(step_batch.sequence_block_ptrs, 3) ==
         std::vector<std::int64_t>{step_block_ptr(1, 0, 0), step_block_ptr(1, 0, 1), 7777})
    );
    require_equal_batches(step_batch, make_reference_batch(table, change));
}

TEST_CASE("every input token of a prefill chunk inside the mass window has its decayed weight") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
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
    const request_table table = make_step_table();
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
    const request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 5, 0.25);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    REQUIRE((weights == std::vector<float>(8, 0.0F)));
}

TEST_CASE("a request that reads its token of the table has weight 1 inside the mass window and 0 before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();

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
    const request_table table = make_step_table();
    table.history_positions[2].fill_(32);
    set_mass_policy(table, 2, 8, 8, 0.5);

    const std::vector<float> weights = mass_weights(table, make_prefill_chunk_of_request_2());

    for (std::int64_t i = 0; i < 5; i++) {
        REQUIRE(close_weight(weights[i], prefill_weight(0.5, 5, i)));
    }
}

TEST_CASE("the requests of one step have the weights of their own policies") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const request_table table = make_step_table();
    set_mass_policy(table, 2, 40, 16, 0.25);
    set_mass_policy(table, 1, 24, 3, 0.125);
    set_mass_policy(table, 0, 16, 8, 0.5);
    const step_change change = make_step_change_of_three_requests();

    const std::vector<float> weights = mass_weights(table, change);

    REQUIRE(close_weight(weights[0], prefill_weight(0.25, 5, 0)));
    REQUIRE(close_weight(weights[4], prefill_weight(0.25, 5, 4)));
    REQUIRE(weights[5] == 1.0F);
    REQUIRE(weights[6] == 0.0F);
    REQUIRE(weights[7] == 1.0F);
}

}  // namespace pulsarlm::core::testing
