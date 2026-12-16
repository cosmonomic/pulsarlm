#include "pulsarlm/model.hpp"
#include "pulsarlm/models/model_fixtures.hpp"
#include "pulsarlm/models/qwen4_exp_config.hpp"
#include "pulsarlm/models/qwen4_exp_fixtures.hpp"
#include "pulsarlm/ops/activation.hpp"
#include "pulsarlm/ops/cuda/causal_conv.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::models::testing {

namespace {

using namespace qwen4_exp_fixtures;

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

enum class layout_kind { kv, index_keys, delta_net, per_layer_embedding, hidden_state, draft_kv, draft_index_keys };

/*!
 * @brief What a layout of a rank holds: its kind, the layer that writes it, and its first head and number of heads.
 */
struct expected_layout {
    layout_kind kind;
    std::size_t layer;
    std::int64_t first_head;
    std::int64_t heads;
};

std::size_t element_bytes(at::ScalarType dtype) {
    return c10::elementSize(dtype);
}

std::size_t kv_bytes(at::ScalarType dtype) {
    return static_cast<std::size_t>(page_size * head_dim) * element_bytes(dtype);
}

std::array<std::size_t, 3> index_key_offsets(at::ScalarType dtype) {
    return block_offsets(
        {static_cast<std::size_t>(page_size * index_head_dim) * element_bytes(dtype),
         static_cast<std::size_t>(page_size / ratio * index_head_dim) * element_bytes(dtype)}
    );
}

std::array<std::size_t, 3> delta_net_offsets(std::int64_t size, at::ScalarType dtype) {
    return block_offsets(
        {static_cast<std::size_t>(value_heads / size * key_head_dim * value_head_dim) * sizeof(float),
         static_cast<std::size_t>(channels / size * (conv_kernel - 1)) * element_bytes(dtype)}
    );
}

std::array<std::size_t, 3> per_layer_embedding_offsets(const test_model& model, at::ScalarType dtype) {
    return block_offsets(
        {static_cast<std::size_t>(model.ngram_size - 1) * sizeof(std::int64_t),
         static_cast<std::size_t>(streams_dim * ple_window(model)) * element_bytes(dtype)}
    );
}

/*!
 * @brief Checks the descriptors of the model and of the draft model of rank: per layer in layer order, the kv layouts
 * of the local KV heads and the index key layout of an indexed attention layer, or the recurrent state layout and, in
 * ple_layer, the per-layer embedding layout of a Gated DeltaNet layer, then the hidden state layout, then the draft kv
 * layouts and the draft index key layout. The layout over the heads [first, first + count) of layer l has the id
 * base(l) + (count - 1) × n(l) + first and the index key or per-layer embedding layout of layer l the id
 * base(l) + n(l)², where base(l) sums n(l')² over the earlier layers plus 1 for each earlier layer with such a layout.
 */
std::vector<expected_layout> check_descriptors(
    const test_model& model,
    const rank_result& result,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype
) {
    std::vector<expected_layout> layouts;
    std::vector<std::uint32_t> kv_ids;
    std::uint32_t base = 0;
    std::size_t index = 0;
    const auto [first_kv_head, last_kv_head] = local_kv_heads(n_kv_heads, rank, size);
    const std::size_t kv_block_bytes = block_offsets({kv_bytes(dtype), kv_bytes(dtype)})[2];
    auto next = [&]() -> const block_descriptor& {
        REQUIRE(index < result.descriptors.size());
        return result.descriptors[index++];
    };
    auto check_index_keys = [&](std::uint32_t layout_id, const std::vector<std::uint32_t>& followed) {
        const auto* index_keys = std::get_if<index_key_block_descriptor>(&next());
        REQUIRE(index_keys != nullptr);
        CHECK(index_keys->bytes == index_key_offsets(dtype)[2]);
        CHECK(index_keys->layout_id == layout_id);
        CHECK(index_keys->followed_layout_ids == followed);
    };
    for (std::size_t layer = 0; layer < layer_types.size(); layer++) {
        CAPTURE(layer);
        if (is_indexed(layer)) {
            std::vector<std::uint32_t> layer_ids;
            for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
                const auto* kv = std::get_if<kv_block_descriptor>(&next());
                REQUIRE(kv != nullptr);
                CHECK(kv->bytes == kv_block_bytes);
                CHECK(kv->layout_id == base + static_cast<std::uint32_t>(head));
                const auto [first_column, last_column] = mass_columns(n_heads, n_kv_heads, rank, size, head);
                CHECK(kv->query_heads == static_cast<std::size_t>(last_column - first_column));
                layer_ids.push_back(kv->layout_id);
                layouts.push_back({layout_kind::kv, layer, head, 1});
            }
            check_index_keys(base + static_cast<std::uint32_t>(n_kv_heads * n_kv_heads), layer_ids);
            layouts.push_back({layout_kind::index_keys, layer, 0, 0});
            kv_ids.insert(kv_ids.end(), layer_ids.begin(), layer_ids.end());
            base += static_cast<std::uint32_t>(n_kv_heads * n_kv_heads + 1);
            continue;
        }
        const std::int64_t local_value_heads = value_heads / size;
        const auto* recurrent = std::get_if<recurrent_state_block_descriptor>(&next());
        REQUIRE(recurrent != nullptr);
        CHECK(recurrent->bytes == delta_net_offsets(size, dtype)[2]);
        CHECK(
            recurrent->layout_id ==
            base + static_cast<std::uint32_t>((local_value_heads - 1) * value_heads + rank * local_value_heads)
        );
        layouts.push_back({layout_kind::delta_net, layer, rank * local_value_heads, local_value_heads});
        if (layer == ple_layer) {
            const auto* embedding = std::get_if<recurrent_state_block_descriptor>(&next());
            REQUIRE(embedding != nullptr);
            CHECK(embedding->bytes == per_layer_embedding_offsets(model, dtype)[2]);
            CHECK(embedding->layout_id == base + static_cast<std::uint32_t>(value_heads * value_heads));
            layouts.push_back({layout_kind::per_layer_embedding, layer, 0, 0});
            base += 1;
        }
        base += static_cast<std::uint32_t>(value_heads * value_heads);
    }
    const auto* hidden_state = std::get_if<hidden_state_block_descriptor>(&next());
    REQUIRE(hidden_state != nullptr);
    CHECK(hidden_state->bytes == static_cast<std::size_t>(streams_dim) * element_bytes(dtype));
    CHECK(hidden_state->layout_id == base);
    CHECK(hidden_state->followed_layout_ids == kv_ids);
    layouts.push_back({layout_kind::hidden_state, 0, 0, 0});
    const std::uint32_t draft_base = base + 1;
    std::vector<std::uint32_t> draft_ids;
    for (std::int64_t head = first_kv_head; head < last_kv_head; head++) {
        const auto* draft = std::get_if<draft_kv_block_descriptor>(&next());
        REQUIRE(draft != nullptr);
        CHECK(draft->bytes == kv_block_bytes);
        CHECK(draft->layout_id == draft_base + static_cast<std::uint32_t>(head));
        CHECK(draft->followed_layout_ids == kv_ids);
        draft_ids.push_back(draft->layout_id);
        layouts.push_back({layout_kind::draft_kv, 0, head, 1});
    }
    check_index_keys(draft_base + static_cast<std::uint32_t>(n_kv_heads * n_kv_heads), draft_ids);
    layouts.push_back({layout_kind::draft_index_keys, 0, 0, 0});
    CHECK(index == result.descriptors.size());
    return layouts;
}

/*!
 * @brief The rows of the input tokens of each request of a step, from per-token tensors of the reference.
 */
at::Tensor step_rows(const std::vector<request_chunk>& chunks, const std::vector<at::Tensor>& per_request) {
    std::vector<at::Tensor> rows;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        rows.push_back(per_request[request].slice(0, chunks[request].first, chunks[request].second).cpu());
    }
    return at::cat(rows);
}

at::Tensor actual_rows(const step_result& step, const at::Tensor& per_token, std::size_t requests_count) {
    return per_token.slice(0, 0, step.batch.request_offsets[requests_count]);
}

/*!
 * @brief The logit rows of the reference: the last min(n_r, max_decode_tokens) input tokens of each request.
 */
at::Tensor logit_reference(
    const std::vector<request_chunk>& chunks,
    const std::vector<at::Tensor>& logits,
    const std::pair<std::int64_t, std::int64_t>& vocab_rows
) {
    std::vector<at::Tensor> rows;
    for (std::size_t request = 0; request < chunks.size(); request++) {
        const auto [first, last] = chunks[request];
        const std::int64_t count = std::min(last - first, max_decode_tokens);
        rows.push_back(
            logits[request].slice(0, last - count, last).slice(1, vocab_rows.first, vocab_rows.second).cpu()
        );
    }
    return at::cat(rows);
}

void check_logits(const at::Tensor& actual, const at::Tensor& expected, double tolerance) {
    REQUIRE(actual.size(0) == expected.size(0));
    CHECK(max_relative_error(actual.slice(1, 0, expected.size(1)), expected) < tolerance);
}

void check_mass(
    const step_result& step,
    const std::vector<request_chunk>& chunks,
    const std::vector<qwen4_exp_output>& reference,
    const std::vector<expected_layout>& layouts,
    std::int64_t rank,
    std::int64_t size,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        if (expected.kind != layout_kind::kv) {
            continue;
        }
        CAPTURE(expected.layer, expected.first_head);
        const auto [first_column, last_column] = mass_columns(n_heads, n_kv_heads, rank, size, expected.first_head);
        std::vector<at::Tensor> actual_mass;
        std::vector<at::Tensor> expected_mass;
        std::vector<at::Tensor> actual_norm;
        std::vector<at::Tensor> expected_norm;
        for (std::size_t request = 0; request < chunks.size(); request++) {
            const std::int64_t columns = defined_mass_columns(chunks[request], max_decode_tokens);
            const std::int64_t first_head = expected.first_head * group;
            const indexed_attention_output& attention = reference[request].attention.at(expected.layer);
            const auto [mass, norm] = indexed_block_mass(
                attention.scores.slice(0, first_head + first_column, first_head + last_column),
                attention.attends,
                chunks[request],
                step.batch.blocks(layout, request)
            );
            actual_mass.push_back(
                step.batch
                    .request_mass(step.sequence_mass, layout, request, max_decode_tokens, last_column - first_column)
                    .slice(1, 0, columns)
                    .flatten()
            );
            expected_mass.push_back(mass.slice(1, 0, columns).flatten());
            actual_norm.push_back(step.batch
                                      .request_mass_norm(step.sequence_mass_norm, layout, request, max_decode_tokens)
                                      .slice(1, 0, columns)
                                      .flatten());
            expected_norm.push_back(norm.slice(1, 0, columns).flatten());
        }
        CHECK(max_relative_error(at::cat(actual_mass), at::cat(expected_mass)) < tolerance);
        CHECK(max_relative_error(at::cat(actual_norm), at::cat(expected_norm)) < norm_tolerance);
    }
}

at::Tensor stored(
    const rank_result& result,
    std::int64_t block_offset,
    std::size_t offset,
    at::ScalarType dtype,
    at::IntArrayRef sizes
) {
    return ops::testing::view_bytes(result.memory, block_offset + static_cast<std::int64_t>(offset), dtype, sizes)
        .to(at::kFloat);
}

/*!
 * @brief The keys and the values of the pages of blocks, against the unrotated keys and the values of the reference
 * at kv_head, with the stored head dims permuted.
 */
void add_kv_pages(
    const rank_result& result,
    const std::vector<ops::testing::block_place>& blocks,
    const indexed_attention_output& attention,
    std::int64_t kv_head,
    at::ScalarType dtype,
    std::vector<at::Tensor>& actual,
    std::vector<at::Tensor>& wanted
) {
    const at::Tensor permutation = rope_permutation(head_dim);
    const std::array<std::size_t, 3> offsets = block_offsets({kv_bytes(dtype), kv_bytes(dtype)});
    for (const auto& [block_offset, start] : blocks) {
        const std::int64_t positions = std::min(page_size, history - start);
        if (positions <= 0) {
            continue;
        }
        actual.push_back(stored(result, block_offset, offsets[0], dtype, {page_size, head_dim}).slice(0, 0, positions));
        wanted.push_back(
            attention.keys.slice(0, start, start + positions).select(1, kv_head).index_select(-1, permutation).cpu()
        );
        actual.push_back(stored(result, block_offset, offsets[1], dtype, {page_size, head_dim}).slice(0, 0, positions));
        wanted.push_back(attention.values.slice(0, start, start + positions).select(1, kv_head).cpu());
    }
}

/*!
 * @brief The index keys and the key groups of the pages of blocks, against the reference, with the stored head dims
 * permuted.
 */
void add_index_key_pages(
    const rank_result& result,
    const std::vector<ops::testing::block_place>& blocks,
    const indexed_attention_output& attention,
    at::ScalarType dtype,
    std::vector<at::Tensor>& actual,
    std::vector<at::Tensor>& wanted
) {
    const at::Tensor permutation = rope_permutation(index_head_dim);
    const std::array<std::size_t, 3> offsets = index_key_offsets(dtype);
    for (const auto& [block_offset, start] : blocks) {
        const std::int64_t positions = std::min(page_size, history - start);
        if (positions <= 0) {
            continue;
        }
        actual.push_back(
            stored(result, block_offset, offsets[0], dtype, {page_size, index_head_dim}).slice(0, 0, positions)
        );
        wanted.push_back(attention.index_keys.slice(0, start, start + positions).index_select(-1, permutation).cpu());
        const std::int64_t groups = positions / ratio;
        actual.push_back(
            stored(result, block_offset, offsets[1], dtype, {page_size / ratio, index_head_dim}).slice(0, 0, groups)
        );
        wanted.push_back(
            attention.key_groups.slice(0, start / ratio, start / ratio + groups).index_select(-1, permutation).cpu()
        );
    }
}

/*!
 * @brief Decode block max_decode_tokens - 1 contains the state after the last token, and the block after the head page
 * end block the state after token 31, the last that ends a page.
 */
const std::array<std::pair<std::size_t, std::int64_t>, 2> state_blocks{
    std::pair<std::size_t, std::int64_t>{max_decode_tokens - 1, history - 1},
    {max_decode_tokens + 1, 31},
};

/*!
 * @brief Checks the blocks of the rank after the last step: the keys, values, index keys and key groups of the indexed
 * attention layer and of the MTP layer, the hidden states at the page ends, the state and conv window of each Gated
 * DeltaNet layer, and the token window and conv window of the per-layer embedding, after the last token and after the
 * last page end.
 */
void check_blocks(
    const test_model& model,
    const rank_result& result,
    const std::vector<qwen4_exp_output>& reference,
    const std::vector<expected_layout>& layouts,
    const model_schedule& schedule,
    std::int64_t rank,
    std::int64_t size,
    at::ScalarType dtype,
    double tolerance
) {
    for (std::size_t layout = 0; layout < layouts.size(); layout++) {
        const expected_layout& expected = layouts[layout];
        CAPTURE(static_cast<int>(expected.kind), expected.layer, expected.first_head);
        std::vector<at::Tensor> actual;
        std::vector<at::Tensor> wanted;
        std::vector<at::Tensor> actual_tokens;
        std::vector<at::Tensor> wanted_tokens;
        for (std::size_t request = 0; request < static_cast<std::size_t>(requests); request++) {
            const auto& blocks = result.lists[layout][request];
            const qwen4_exp_output& ref = reference[request];
            switch (expected.kind) {
            case layout_kind::kv:
                add_kv_pages(
                    result,
                    blocks,
                    ref.attention.at(expected.layer),
                    expected.first_head,
                    dtype,
                    actual,
                    wanted
                );
                break;
            case layout_kind::draft_kv:
                add_kv_pages(result, blocks, ref.mtp_attention, expected.first_head, dtype, actual, wanted);
                break;
            case layout_kind::index_keys:
                add_index_key_pages(result, blocks, ref.attention.at(expected.layer), dtype, actual, wanted);
                break;
            case layout_kind::draft_index_keys:
                add_index_key_pages(result, blocks, ref.mtp_attention, dtype, actual, wanted);
                break;
            case layout_kind::hidden_state:
                for (std::int64_t page = 0; (page + 1) * page_size <= history; page++) {
                    actual.push_back(
                        stored(result, blocks[static_cast<std::size_t>(page)].first, 0, dtype, {streams_dim})
                    );
                    wanted.push_back(ref.draft_hidden[(page + 1) * page_size - 1].cpu());
                }
                break;
            case layout_kind::delta_net: {
                const std::int64_t local_value_heads = expected.heads;
                const std::int64_t local_channels = channels / size;
                const std::array<std::size_t, 3> offsets = delta_net_offsets(size, dtype);
                const at::Tensor local_inputs = cut(
                    ref.conv_inputs.at(expected.layer),
                    1,
                    ranges{
                        {rank * key_dim / size, (rank + 1) * key_dim / size},
                        {key_dim + rank * key_dim / size, key_dim + (rank + 1) * key_dim / size},
                        {2 * key_dim + rank * value_dim / size, 2 * key_dim + (rank + 1) * value_dim / size},
                    }
                );
                for (const auto& [decode_block, token] : state_blocks) {
                    const std::int64_t block_offset = blocks[decode_block].first;
                    actual.push_back(stored(
                                         result,
                                         block_offset,
                                         offsets[0],
                                         at::kFloat,
                                         {local_value_heads, key_head_dim, value_head_dim}
                    )
                                         .flatten());
                    wanted.push_back(ref.states.at(expected.layer)[token]
                                         .narrow(0, expected.first_head, local_value_heads)
                                         .cpu()
                                         .flatten());
                    actual.push_back(
                        stored(result, block_offset, offsets[1], dtype, {local_channels, conv_kernel - 1}).flatten()
                    );
                    wanted.push_back(
                        local_inputs.narrow(0, token - (conv_kernel - 2), conv_kernel - 1).t().cpu().flatten()
                    );
                }
                break;
            }
            case layout_kind::per_layer_embedding: {
                const std::array<std::size_t, 3> offsets = per_layer_embedding_offsets(model, dtype);
                const std::int64_t window = ple_window(model);
                const std::vector<std::int64_t>& tokens = schedule.tokens[request];
                for (const auto& [decode_block, token] : state_blocks) {
                    const std::int64_t block_offset = blocks[decode_block].first;
                    std::vector<std::int64_t> token_window;
                    for (std::int64_t position = token - (model.ngram_size - 2); position <= token; position++) {
                        token_window.push_back(
                            position < 0 ? eos_token_id : tokens[static_cast<std::size_t>(position)]
                        );
                    }
                    actual_tokens.push_back(
                        ops::testing::view_bytes(
                            result.memory,
                            block_offset + static_cast<std::int64_t>(offsets[0]),
                            at::kLong,
                            {model.ngram_size - 1}
                        )
                            .clone()
                    );
                    wanted_tokens.push_back(at::tensor(token_window, at::dtype(at::kLong)));
                    actual.push_back(stored(result, block_offset, offsets[1], dtype, {streams_dim, window}).flatten());
                    wanted.push_back(ref.ple_conv_inputs.narrow(0, token - (window - 1), window).t().cpu().flatten());
                }
                break;
            }
            }
        }
        CHECK(max_relative_error(at::cat(actual), at::cat(wanted)) < tolerance);
        if (!actual_tokens.empty()) {
            CHECK(at::equal(at::cat(actual_tokens), at::cat(wanted_tokens)));
        }
    }
}

void check_against_reference(
    const test_model& model,
    at::ScalarType dtype,
    double tolerance,
    std::int64_t size,
    bool expert_parallel
) {
    const any_model_config config = make_config(model);
    const auto [weights, reference_weights] = model_weights(make_weights(model), dtype);
    const model_schedule schedule = make_schedule();
    std::vector<qwen4_exp_output> reference;
    for (const std::vector<std::int64_t>& tokens : schedule.tokens) {
        reference.push_back(reference_qwen4_exp(model, reference_weights, tokens, dtype));
    }
    std::vector<weight_map> sliced;
    for (std::int64_t rank = 0; rank < size; rank++) {
        sliced.push_back(rank_weights(weights, rank, size, expert_parallel));
    }
    c10::cuda::device_synchronize();
    const std::vector<rank_result> results = run_schedule(config, sliced, schedule);

    std::vector<at::Tensor> hidden;
    std::vector<at::Tensor> draft_hidden;
    std::vector<at::Tensor> logits;
    std::vector<at::Tensor> mtp_hidden;
    std::vector<at::Tensor> mtp_draft_hidden;
    std::vector<at::Tensor> mtp_logits;
    for (const qwen4_exp_output& output : reference) {
        hidden.push_back(output.hidden);
        draft_hidden.push_back(output.draft_hidden);
        logits.push_back(output.logits);
        mtp_hidden.push_back(output.mtp_hidden);
        mtp_draft_hidden.push_back(output.mtp_draft_hidden);
        mtp_logits.push_back(output.mtp_logits);
    }
    for (std::int64_t rank = 0; rank < size; rank++) {
        CAPTURE(rank);
        const rank_result& result = results[static_cast<std::size_t>(rank)];
        REQUIRE(result.has_draft_model);
        const std::int64_t rows = local_vocab_rows(vocab_size, size);
        const std::pair<std::int64_t, std::int64_t> vocab_rows{rank * rows, std::min((rank + 1) * rows, vocab_size)};
        REQUIRE(result.vocab_rows == vocab_rows);
        const std::vector<expected_layout> layouts = check_descriptors(model, result, rank, size, dtype);
        for (std::size_t step = 0; step < schedule.steps.size(); step++) {
            const std::vector<request_chunk>& chunks = schedule.steps[step];
            const step_result& actual = result.steps[step];
            CAPTURE(chunks[0].first, chunks[0].second);
            auto check_rows = [&](const at::Tensor& per_token, const std::vector<at::Tensor>& expected) {
                CHECK(
                    max_relative_error(actual_rows(actual, per_token, chunks.size()), step_rows(chunks, expected)) <
                    tolerance
                );
            };
            check_rows(actual.hidden, hidden);
            check_rows(actual.model_draft_hidden, draft_hidden);
            check_logits(actual.logits, logit_reference(chunks, logits, vocab_rows), tolerance);
            check_rows(actual.draft_hidden, mtp_hidden);
            check_rows(actual.draft_model_draft_hidden, mtp_draft_hidden);
            check_logits(actual.draft_logits, logit_reference(chunks, mtp_logits, vocab_rows), tolerance);
            check_mass(actual, chunks, reference, layouts, rank, size, tolerance);
        }
        check_blocks(model, result, reference, layouts, schedule, rank, size, dtype, tolerance);
    }
}

/*!
 * @brief Builds model on one GPU in fp32.
 */
model_module_set make_one_gpu_model(const test_model& model) {
    return make_model(
        make_config(model),
        rank_weights(make_weights(model), 0, 1, false),
        communicator(),
        static_cast<std::size_t>(page_size),
        static_cast<std::size_t>(max_decode_tokens),
        static_cast<std::size_t>(max_running_requests),
        static_cast<std::size_t>(max_context_window)
    );
}

}  // namespace

TEST_CASE("qwen4_exp with its MTP layer on 1, 2 and 4 ranks matches a reference in fp32", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    const ops::activation gate = GENERATE(ops::activation::sigmoid, ops::activation::silu);
    CAPTURE(size, static_cast<int>(gate));
    test_model model = full_model;
    model.gate = gate;
    check_against_reference(model, at::kFloat, 1e-4, size, false);
}

TEST_CASE(
    "qwen4_exp with experts held whole by expert on 2 and 4 ranks matches a reference in fp32",
    "[models][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(2, 4);
    CAPTURE(size);
    check_against_reference(full_model, at::kFloat, 1e-4, size, true);
}

// The rounding to fp16 changes the top experts and the selected key groups of some tokens, so in fp16 every token takes
// every expert and every key group.
TEST_CASE("qwen4_exp with its MTP layer on 1, 2 and 4 ranks matches a reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    test_model model = full_model;
    model.top_k = experts;
    model.indexer_budget = max_context_window;
    check_against_reference(model, at::kHalf, 1e-2, size, false);
}

TEST_CASE(
    "qwen4_exp throws when the convolution window of its per-layer embedding exceeds the largest causal_conv window",
    "[models][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_model model = full_model;
    model.ngram_size = 2;
    model.ple_conv_kernel = ops::cuda::max_causal_conv_window / model.ngram_size + 1;
    REQUIRE(ple_window(model) == ops::cuda::max_causal_conv_window);
    REQUIRE_NOTHROW(make_one_gpu_model(model));
    model.ple_conv_kernel += 1;
    REQUIRE_THROWS_WITH(make_one_gpu_model(model), Catch::Matchers::ContainsSubstring("convolution window"));
}

}  // namespace pulsarlm::models::testing
