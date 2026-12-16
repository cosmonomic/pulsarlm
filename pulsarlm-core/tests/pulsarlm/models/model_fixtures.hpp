#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/dense_config.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::models::testing {

using ops::testing::device;

using weight_map = std::unordered_map<std::string, at::Tensor>;

/*!
 * @brief The input tokens [first, last) of one request in one step. A request without input tokens in the step has
 * first equal to last.
 */
using request_chunk = std::pair<std::int64_t, std::int64_t>;

/*!
 * @brief The vocabulary rows of the embedding and of the head matrix are padded to a multiple of this number.
 */
constexpr std::int64_t vocab_row_multiple = 64;

/*!
 * @brief The number of input tokens of a batch is padded to a multiple of this number.
 */
constexpr std::int64_t size_bucket_multiple = 8;

/*!
 * @brief The number of entries past the real blocks at the end of batch::sequence_block_ptrs.
 */
constexpr std::int64_t sequence_padding = 2;

inline std::int64_t round_up(std::int64_t value, std::int64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

/*!
 * @brief The number of vocabulary rows of each of size ranks: the vocabulary padded to a multiple of
 * vocab_row_multiple, split evenly.
 *
 * @throws std::logic_error When the padded vocabulary does not split evenly across size ranks.
 */
inline std::int64_t local_vocab_rows(std::int64_t vocab_size, std::int64_t size) {
    const std::int64_t padded = round_up(vocab_size, vocab_row_multiple);
    if (padded % size != 0) {
        throw std::logic_error("the padded vocabulary does not split evenly across the ranks");
    }
    return padded / size;
}

/*!
 * @brief The query heads [first, last) of rank among size ranks.
 *
 * @pre n_heads is a multiple of size.
 */
inline std::pair<std::int64_t, std::int64_t>
local_query_heads(std::int64_t n_heads, std::int64_t rank, std::int64_t size) {
    const std::int64_t share = n_heads / size;
    return {rank * share, (rank + 1) * share};
}

/*!
 * @brief The KV heads [first, last) of rank among size ranks. When size exceeds n_kv_heads, each KV head repeats over
 * size / n_kv_heads consecutive ranks.
 *
 * @pre size divides n_kv_heads, or n_kv_heads divides size.
 */
inline std::pair<std::int64_t, std::int64_t>
local_kv_heads(std::int64_t n_kv_heads, std::int64_t rank, std::int64_t size) {
    if (size <= n_kv_heads) {
        const std::int64_t share = n_kv_heads / size;
        return {rank * share, (rank + 1) * share};
    }
    const std::int64_t head = rank / (size / n_kv_heads);
    return {head, head + 1};
}

/*!
 * @brief The query heads [first, last) of rank among the group of query heads that read kv_head, as indices within
 * that group. Mass entry c of one reader in a block of kv_head on rank belongs to query head first + c of the group.
 */
inline std::pair<std::int64_t, std::int64_t> mass_columns(
    std::int64_t n_heads,
    std::int64_t n_kv_heads,
    std::int64_t rank,
    std::int64_t size,
    std::int64_t kv_head
) {
    const std::int64_t group = n_heads / n_kv_heads;
    const auto [first_query_head, last_query_head] = local_query_heads(n_heads, rank, size);
    const std::int64_t first = std::max(first_query_head, kv_head * group);
    const std::int64_t last = std::min(last_query_head, (kv_head + 1) * group);
    return {first - kv_head * group, last - kv_head * group};
}

inline bool ends_with(const std::string& name, const std::string& suffix) {
    return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline at::Tensor split_evenly(const at::Tensor& weight, std::int64_t dim, std::int64_t rank, std::int64_t size) {
    if (weight.size(dim) % size != 0) {
        throw std::logic_error("a weight does not split evenly across the ranks");
    }
    const std::int64_t share = weight.size(dim) / size;
    return weight.narrow(dim, rank * share, share);
}

/*!
 * @brief The slice of rank among size ranks of a weight with a Hugging Face name of a dense model.
 *
 * q_proj splits its rows by query heads, k_proj and v_proj split their rows by KV heads as local_kv_heads gives, and
 * o_proj splits its columns by query heads. gate_proj and up_proj split their rows evenly, and down_proj splits its
 * columns evenly. embed_tokens and lm_head take local_vocab_rows rows each, and the rows past the vocabulary are
 * zero. Every other weight is replicated.
 */
inline at::Tensor slice_weight(
    const std::string& name,
    const at::Tensor& weight,
    const dense_config& config,
    std::int64_t rank,
    std::int64_t size
) {
    const auto [first_query_head, last_query_head] = local_query_heads(config.n_heads, rank, size);
    const auto [first_kv_head, last_kv_head] = local_kv_heads(config.n_kv_heads, rank, size);
    const std::int64_t query_rows = (last_query_head - first_query_head) * config.head_dim;
    const std::int64_t kv_rows = (last_kv_head - first_kv_head) * config.head_dim;
    at::Tensor slice = weight;
    if (ends_with(name, "self_attn.q_proj.weight") || ends_with(name, "self_attn.q_proj.bias")) {
        slice = weight.narrow(0, first_query_head * config.head_dim, query_rows);
    } else if (
        ends_with(name, "self_attn.k_proj.weight") || ends_with(name, "self_attn.k_proj.bias") ||
        ends_with(name, "self_attn.v_proj.weight") || ends_with(name, "self_attn.v_proj.bias")
    ) {
        slice = weight.narrow(0, first_kv_head * config.head_dim, kv_rows);
    } else if (ends_with(name, "self_attn.o_proj.weight")) {
        slice = weight.narrow(1, first_query_head * config.head_dim, query_rows);
    } else if (ends_with(name, "mlp.gate_proj.weight") || ends_with(name, "mlp.up_proj.weight")) {
        slice = split_evenly(weight, 0, rank, size);
    } else if (ends_with(name, "mlp.down_proj.weight")) {
        slice = split_evenly(weight, 1, rank, size);
    } else if (name == "model.embed_tokens.weight" || name == "lm_head.weight") {
        const std::int64_t rows = local_vocab_rows(weight.size(0), size);
        const at::Tensor padded = at::cat(
            {weight, at::zeros({rows * size - weight.size(0), weight.size(1)}, weight.options())}
        );
        slice = padded.narrow(0, rank * rows, rows);
    }
    return slice.clone(at::MemoryFormat::Contiguous);
}

/*!
 * @brief The weights of rank among size ranks, each sliced as slice_weight gives.
 */
inline weight_map
rank_weights(const weight_map& weights, const dense_config& config, std::int64_t rank, std::int64_t size) {
    weight_map sliced;
    for (const auto& [name, weight] : weights) {
        sliced.emplace(name, slice_weight(name, weight, config, rank, size));
    }
    return sliced;
}

/*!
 * @brief The weight of the input token at position in the attention mass of a step whose input tokens of the request
 * end at last.
 */
inline double chunk_mass_weight(std::int64_t position, std::int64_t last) {
    return 0.25 * std::pow(0.75, static_cast<double>(last - 1 - position));
}

/*!
 * @brief The tokens, the steps and the sizes of a model under test.
 */
struct model_schedule {
    std::vector<std::vector<std::int64_t>> tokens;  // [requests][history positions]
    std::vector<std::vector<request_chunk>> steps;  // [steps][requests]
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
    std::int64_t max_running_requests;
    std::int64_t max_context_window;

    std::int64_t pages() const {
        return round_up(this->max_context_window, this->page_size) / this->page_size;
    }
};

/*!
 * @brief The number of blocks that a request holds in a recurrent state layout: its max_decode_tokens decode blocks,
 * the block of the head page end and the block of a page end that a step crosses.
 */
inline std::int64_t recurrent_blocks(const model_schedule& schedule) {
    return schedule.max_decode_tokens + 2;
}

/*!
 * @brief The place of every block of every layout and request: one block per page of max_context_window for a page
 * layout, and recurrent_blocks for a recurrent state layout, whose blocks have the RoPE position 0. The blocks have
 * block_bytes each and lie in a shuffled order in memory.
 */
inline ops::testing::block_lists place_blocks(
    std::span<const block_descriptor> descriptors,
    const model_schedule& schedule,
    std::int64_t block_bytes,
    std::uint32_t seed
) {
    const std::size_t requests = schedule.tokens.size();
    auto layout_blocks = [&](const block_descriptor& descriptor) {
        return std::holds_alternative<recurrent_state_block_descriptor>(descriptor) ? recurrent_blocks(schedule)
                                                                                    : schedule.pages();
    };
    std::int64_t total = 0;
    for (const block_descriptor& descriptor : descriptors) {
        total += layout_blocks(descriptor) * static_cast<std::int64_t>(requests);
    }
    std::vector<std::int64_t> slots(static_cast<std::size_t>(total));
    std::iota(slots.begin(), slots.end(), std::int64_t{0});
    std::shuffle(slots.begin(), slots.end(), std::mt19937(seed));
    ops::testing::block_lists lists(descriptors.size(), std::vector<std::vector<ops::testing::block_place>>(requests));
    std::size_t next_slot = 0;
    for (std::size_t layout = 0; layout < descriptors.size(); layout++) {
        const bool recurrent = std::holds_alternative<recurrent_state_block_descriptor>(descriptors[layout]);
        for (std::size_t request = 0; request < requests; request++) {
            for (std::int64_t block = 0; block < layout_blocks(descriptors[layout]); block++) {
                lists[layout][request].emplace_back(
                    slots[next_slot] * block_bytes,
                    recurrent ? 0 : block * schedule.page_size
                );
                next_slot++;
            }
        }
    }
    return lists;
}

/*!
 * @brief The number of blocks of every layout in lists.
 */
inline std::int64_t total_blocks(const ops::testing::block_lists& lists) {
    std::int64_t total = 0;
    for (const auto& layout : lists) {
        for (const auto& request : layout) {
            total += static_cast<std::int64_t>(request.size());
        }
    }
    return total;
}

inline std::int64_t block_bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return static_cast<std::int64_t>(kind.bytes); }, descriptor);
}

inline std::int64_t largest_block_bytes(std::span<const block_descriptor> descriptors) {
    std::int64_t largest = 0;
    for (const block_descriptor& descriptor : descriptors) {
        largest = std::max(largest, block_bytes(descriptor));
    }
    return largest;
}

/*!
 * @brief A batch with the host copies of the offsets that the reference reads.
 */
struct model_batch {
    pulsarlm::batch b;
    std::vector<std::int64_t> request_offsets;  // [max_running_requests + 1]
    ops::testing::block_lists lists;  // [layouts][requests][blocks]
    ops::testing::sequence_tensors sequence;  // with a lead row of no blocks before the layouts
    std::vector<std::int64_t> mass_starts;  // [layouts + 1]
    std::vector<std::int64_t> norm_starts;  // [layouts + 1]

    std::int64_t first_block(std::size_t layout, std::size_t request) const {
        const std::vector<std::int64_t>& offsets = this->sequence.host_offsets[1 + layout];
        return offsets[request] - offsets.front();
    }

    std::int64_t blocks(std::size_t layout, std::size_t request) const {
        const std::vector<std::int64_t>& offsets = this->sequence.host_offsets[1 + layout];
        return offsets[request + 1] - offsets[request];
    }

    /*!
     * @brief The mass of the blocks of request in kv layout, a view [blocks, max_decode_tokens, query_heads] of mass.
     */
    at::Tensor request_mass(
        const at::Tensor& mass,
        std::size_t layout,
        std::size_t request,
        std::int64_t max_decode_tokens,
        std::int64_t query_heads
    ) const {
        const std::int64_t start = this->mass_starts[layout] +
            this->first_block(layout, request) * max_decode_tokens * query_heads;
        const std::int64_t blocks = this->blocks(layout, request);
        return mass.narrow(0, start, blocks * max_decode_tokens * query_heads)
            .view({blocks, max_decode_tokens, query_heads});
    }

    /*!
     * @brief The norm of the blocks of request in kv layout, a view [blocks, max_decode_tokens] of norm.
     */
    at::Tensor request_mass_norm(
        const at::Tensor& norm,
        std::size_t layout,
        std::size_t request,
        std::int64_t max_decode_tokens
    ) const {
        const std::int64_t start = this->norm_starts[layout] + this->first_block(layout, request) * max_decode_tokens;
        const std::int64_t blocks = this->blocks(layout, request);
        return norm.narrow(0, start, blocks * max_decode_tokens).view({blocks, max_decode_tokens});
    }
};

/*!
 * @brief batch::request_block_offsets of a step: for each page layout the block of the first input token of each
 * request, and 0 for a recurrent state layout, whose blocks the step finds by the decode blocks.
 */
inline at::Tensor make_request_block_offsets(
    std::span<const block_descriptor> descriptors,
    const ops::testing::sequence_tensors& sequence,
    const ops::testing::block_lists& step_lists,
    const std::vector<std::int64_t>& token_counts,
    const std::vector<std::int64_t>& first_positions,
    const model_schedule& schedule
) {
    std::vector<at::Tensor> rows;
    for (std::size_t layout = 0; layout < descriptors.size(); layout++) {
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptors[layout])) {
            rows.push_back(at::zeros({1, schedule.max_running_requests}, at::device(device).dtype(at::kInt)));
            continue;
        }
        rows.push_back(
            ops::testing::make_request_block_offsets(
                sequence,
                step_lists,
                layout,
                1,
                token_counts,
                first_positions,
                schedule.page_size
            )
        );
    }
    return at::cat(rows).contiguous();
}

/*!
 * @brief The batch of one step of schedule over the blocks that lists places in memory.
 *
 * A request with input tokens in the step lists all its blocks of every layout, the last ones past the end of the
 * request. A request without input tokens lists no block. The mass weight of an input token is chunk_mass_weight, and
 * the padding tokens have the token id 0 and the mass weight 0.
 */
inline model_batch make_model_batch(
    std::span<const block_descriptor> descriptors,
    const ops::testing::block_memory& memory,
    const ops::testing::block_lists& lists,
    const model_schedule& schedule,
    const std::vector<request_chunk>& step
) {
    const auto max_running_requests = static_cast<std::size_t>(schedule.max_running_requests);
    const std::size_t layouts = descriptors.size();
    std::vector<std::int64_t> token_counts;
    std::vector<std::int64_t> first_positions;
    std::vector<std::int64_t> token_ids;
    std::vector<float> mass_weights;
    for (std::size_t request = 0; request < step.size(); request++) {
        const auto [first, last] = step[request];
        token_counts.push_back(last - first);
        first_positions.push_back(first);
        for (std::int64_t position = first; position < last; position++) {
            token_ids.push_back(schedule.tokens[request][static_cast<std::size_t>(position)]);
            mass_weights.push_back(static_cast<float>(chunk_mass_weight(position, last)));
        }
    }
    const auto real_tokens = static_cast<std::int64_t>(token_ids.size());
    const std::int64_t padded_tokens = std::max(round_up(real_tokens, size_bucket_multiple), size_bucket_multiple);
    token_ids.resize(static_cast<std::size_t>(padded_tokens), 0);
    mass_weights.resize(static_cast<std::size_t>(padded_tokens), 0.0f);

    std::vector<std::int64_t> history_positions(max_running_requests, 0);
    std::copy(first_positions.begin(), first_positions.end(), history_positions.begin());

    ops::testing::block_lists step_lists(layouts, std::vector<std::vector<ops::testing::block_place>>(step.size()));
    for (std::size_t layout = 0; layout < layouts; layout++) {
        const bool recurrent = std::holds_alternative<recurrent_state_block_descriptor>(descriptors[layout]);
        for (std::size_t request = 0; request < step.size(); request++) {
            if (token_counts[request] == 0) {
                continue;
            }
            if (!recurrent) {
                step_lists[layout][request] = lists[layout][request];
                continue;
            }
            const auto [first, last] = step[request];
            // An input token at position p ends a page when p + 1 is a multiple of page_size.
            const bool crosses_page_end = last / schedule.page_size > first / schedule.page_size;
            const auto listed = static_cast<std::size_t>(schedule.max_decode_tokens + (crosses_page_end ? 2 : 1));
            step_lists[layout][request].assign(
                lists[layout][request].begin(),
                lists[layout][request].begin() + static_cast<std::ptrdiff_t>(listed)
            );
        }
    }
    ops::testing::sequence_tensors
        sequence = ops::testing::make_sequence_tensors(memory, step_lists, max_running_requests, 0);

    std::vector<std::int64_t> mass_starts{0};
    std::vector<std::int64_t> norm_starts{0};
    std::vector<std::int64_t> mass_offsets{0, 0};
    for (std::size_t layout = 0; layout < layouts; layout++) {
        const std::vector<std::int64_t>& offsets = sequence.host_offsets[1 + layout];
        const std::int64_t blocks = offsets.back() - offsets.front();
        std::int64_t mass_elements = 0;
        std::int64_t norm_elements = 0;
        if (const auto* kv = std::get_if<kv_block_descriptor>(&descriptors[layout])) {
            mass_elements = blocks * schedule.max_decode_tokens * static_cast<std::int64_t>(kv->query_heads);
            norm_elements = blocks * schedule.max_decode_tokens;
        }
        mass_starts.push_back(mass_starts.back() + mass_elements);
        norm_starts.push_back(norm_starts.back() + norm_elements);
        mass_offsets.push_back(mass_starts.back());
        mass_offsets.push_back(norm_starts.back());
    }

    const auto padding_ptrs = at::full({sequence_padding}, memory.ptr(0), at::device(device).dtype(at::kLong));
    const auto padding_positions = at::zeros({sequence_padding}, at::device(device).dtype(at::kInt));
    model_batch result{
        .b =
            pulsarlm::batch{
                .request_token_ids = ops::testing::int64_device(token_ids),
                .request_mass_weights = at::tensor(mass_weights, at::dtype(at::kFloat)).to(device),
                .request_offsets = ops::testing::int32_device(
                    ops::testing::make_request_offsets(token_counts, max_running_requests)
                ),
                .request_history_positions = ops::testing::int64_device(history_positions),
                .request_rope_positions = ops::testing::int64_device(history_positions),
                .request_block_offsets = make_request_block_offsets(
                    descriptors,
                    sequence,
                    step_lists,
                    token_counts,
                    first_positions,
                    schedule
                ),
                .sequence_block_ptrs = at::cat({sequence.block_ptrs, padding_ptrs}),
                .sequence_rope_positions = at::cat({sequence.rope_positions, padding_positions}),
                .sequence_offsets = sequence.rows(static_cast<std::int64_t>(layouts)).contiguous(),
                .sequence_mass_offsets = ops::testing::int64_device(mass_offsets)
                                             .view({static_cast<std::int64_t>(layouts) + 1, 2}),
            },
        .request_offsets = ops::testing::make_request_offsets(token_counts, max_running_requests),
        .lists = step_lists,
        .sequence = sequence,
        .mass_starts = mass_starts,
        .norm_starts = norm_starts,
    };
    return result;
}

/*!
 * @brief The indices in model_output::hidden of the logit rows of a batch: the last min(n_r, max_decode_tokens) input
 * tokens of each request r, in request order.
 */
inline std::vector<std::int64_t>
logit_rows(const std::vector<std::int64_t>& request_offsets, std::int64_t max_decode_tokens) {
    std::vector<std::int64_t> rows;
    for (std::size_t request = 0; request + 1 < request_offsets.size(); request++) {
        const std::int64_t count = request_offsets[request + 1] - request_offsets[request];
        for (std::int64_t row = request_offsets[request + 1] - std::min(count, max_decode_tokens);
             row < request_offsets[request + 1];
             row++) {
            rows.push_back(row);
        }
    }
    return rows;
}

/*!
 * @brief The outputs of one step of one rank on the host, in fp32.
 */
struct step_result {
    model_batch batch;
    at::Tensor hidden;  // [input tokens, hidden dim]
    /*!
     * @brief The model_output::draft_hidden of the model.
     */
    at::Tensor model_draft_hidden;  // [input tokens, draft hidden dim]
    at::Tensor sequence_mass;  // [mass elements]
    at::Tensor sequence_mass_norm;  // [mass norm elements]
    at::Tensor logits;  // [logit rows, vocabulary rows of this GPU]
    /*!
     * @brief The draft model's hidden state of each input token of the step, paired with the model's hidden state of
     * the token before it, or zeros at position 0. Undefined without a draft model.
     */
    at::Tensor draft_hidden;  // [input tokens, hidden dim]
    /*!
     * @brief The model_output::draft_hidden of the draft model in the pass of draft_hidden. Undefined without a draft
     * model.
     */
    at::Tensor draft_model_draft_hidden;  // [input tokens, draft hidden dim]
    /*!
     * @brief The logits of draft_hidden at the logit rows. Undefined without a draft model.
     */
    at::Tensor draft_logits;  // [logit rows, vocabulary rows of this GPU]
};

/*!
 * @brief What one rank reports and computes over a schedule.
 */
struct rank_result {
    std::vector<block_descriptor> descriptors;  // of the model, then of the draft model
    bool has_draft_model;
    std::pair<std::int64_t, std::int64_t> vocab_rows;
    ops::testing::block_lists lists;  // [layouts][requests][pages]
    std::vector<step_result> steps;
    at::Tensor memory;  // uint8 on the host, the blocks after the last step
};

/*!
 * @brief Runs body(rank) for every rank at once, each on its own thread and stream, and rethrows the exception of
 * the first rank that throws once every thread has ended. Catch2 assertions are not safe on these threads.
 */
template <typename body_type> void on_every_rank(std::size_t ranks, body_type body) {
    std::vector<std::exception_ptr> exceptions(ranks);
    std::vector<std::thread> threads;
    for (std::size_t rank = 0; rank < ranks; rank++) {
        threads.emplace_back([&body, &exceptions, rank] {
            try {
                c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
                c10::cuda::CUDAStreamGuard guard(stream);
                body(rank, stream);
                stream.synchronize();
            } catch (...) {
                exceptions[rank] = std::current_exception();
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (const std::exception_ptr& exception : exceptions) {
        if (exception) {
            std::rethrow_exception(exception);
        }
    }
}

/*!
 * @brief Builds the model of every rank with make_model from weights[rank] and runs every step of schedule on it,
 * with the ranks on threads of one GPU. One set of weights runs on one GPU without a communicator group. With a draft
 * model, each step also runs one draft pass over the input tokens of the step, each with the model's hidden state of
 * the token before it, and the batch lists the draft layouts after those of the model.
 */
inline std::vector<rank_result>
run_schedule(const any_model_config& config, const std::vector<weight_map>& weights, const model_schedule& schedule) {
    std::vector<communicator> communicators = weights.size() == 1
        ? std::vector<communicator>(1)
        : communicator::make_on_one_device(device, weights.size());
    std::vector<rank_result> results(weights.size());
    on_every_rank(weights.size(), [&](std::size_t rank, c10::cuda::CUDAStream stream) {
        model_module_set modules = make_model(
            config,
            weights[rank],
            std::move(communicators[rank]),
            static_cast<std::size_t>(schedule.page_size),
            static_cast<std::size_t>(schedule.max_decode_tokens),
            static_cast<std::size_t>(schedule.max_running_requests),
            static_cast<std::size_t>(schedule.max_context_window)
        );
        rank_result& result = results[rank];
        const std::span<const block_descriptor> model_descriptors = modules.model->block_descriptors();
        result.descriptors.assign(model_descriptors.begin(), model_descriptors.end());
        if (modules.draft_model) {
            const std::span<const block_descriptor> draft_descriptors = modules.draft_model->block_descriptors();
            result.descriptors.insert(result.descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
        }
        const std::span<const block_descriptor> descriptors = result.descriptors;
        result.has_draft_model = modules.draft_model != nullptr;
        result.vocab_rows = modules.lm_head->vocab_rows();
        const std::int64_t bytes = largest_block_bytes(descriptors);
        result.lists = place_blocks(descriptors, schedule, bytes, static_cast<std::uint32_t>(rank) + 1);
        const ops::testing::block_memory memory(total_blocks(result.lists) * bytes);
        // The model's hidden state of the last input token of each request so far.
        std::vector<at::Tensor> previous_hidden(schedule.tokens.size());
        for (const std::vector<request_chunk>& step : schedule.steps) {
            model_batch batch = make_model_batch(descriptors, memory, result.lists, schedule, step);
            const model_output output = (*modules.model)(batch.b, stream);
            const at::Tensor rows = ops::testing::int64_device(
                logit_rows(batch.request_offsets, schedule.max_decode_tokens)
            );
            const at::Tensor logits = (*modules.lm_head)(output.hidden, rows, stream);
            at::Tensor draft_hidden;
            at::Tensor draft_model_draft_hidden;
            at::Tensor draft_logits;
            if (modules.draft_model) {
                at::Tensor before = at::zeros_like(output.draft_hidden);
                for (std::size_t request = 0; request < step.size(); request++) {
                    const std::int64_t first_row = batch.request_offsets[request];
                    const std::int64_t count = batch.request_offsets[request + 1] - first_row;
                    if (count == 0) {
                        continue;
                    }
                    if (previous_hidden[request].defined()) {
                        before[first_row].copy_(previous_hidden[request]);
                    }
                    before.narrow(0, first_row + 1, count - 1)
                        .copy_(output.draft_hidden.narrow(0, first_row, count - 1));
                    previous_hidden[request] = output.draft_hidden[first_row + count - 1].clone();
                }
                const model_output drafted = (*modules.draft_model)(batch.b, before, stream);
                draft_hidden = drafted.hidden.cpu().to(at::kFloat);
                draft_model_draft_hidden = drafted.draft_hidden.cpu().to(at::kFloat);
                draft_logits = (*modules.lm_head)(drafted.hidden, rows, stream).cpu().to(at::kFloat);
            }
            result.steps.push_back(
                step_result{
                    .batch = std::move(batch),
                    .hidden = output.hidden.cpu().to(at::kFloat),
                    .model_draft_hidden = output.draft_hidden.cpu().to(at::kFloat),
                    .sequence_mass = output.sequence_mass.cpu(),
                    .sequence_mass_norm = output.sequence_mass_norm.cpu(),
                    .logits = logits.cpu().to(at::kFloat),
                    .draft_hidden = draft_hidden,
                    .draft_model_draft_hidden = draft_model_draft_hidden,
                    .draft_logits = draft_logits,
                }
            );
        }
        result.memory = memory.bytes().cpu();
    });
    return results;
}

inline at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    return x * at::rsqrt(x.pow(2).mean(-1, true) + eps) * weight;
}

/*!
 * @brief x [tokens, heads, head_dim] with token i rotated to RoPE position i.
 */
inline at::Tensor rotate(const at::Tensor& x, const ops::rope_parameters& rope) {
    const at::Tensor positions = at::arange(x.size(0), x.options().dtype(at::kLong)).unsqueeze(1);
    return ops::rope_rotate(x, positions, rope.theta, rope.partial_rotary_factor, rope.llama3_scaling);
}

/*!
 * @brief Causal attention of one sequence, with the queries and the keys rotated to the positions of their tokens.
 *
 * @param q fp32 [tokens, query heads, head_dim], unrotated.
 * @param k fp32 [tokens, KV heads, head_dim], unrotated.
 * @param v fp32 [tokens, KV heads, head_dim].
 * @return The output fp32 [tokens, query heads × head_dim], and the scores fp32 [query heads, tokens, tokens] scaled by
 * 1 / sqrt(head_dim), with -inf for the keys after the query.
 */
inline std::pair<at::Tensor, at::Tensor>
causal_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const ops::rope_parameters& rope) {
    const std::int64_t tokens = q.size(0);
    const std::int64_t group = q.size(1) / k.size(1);
    const at::Tensor q_heads = rotate(q, rope).transpose(0, 1);
    const at::Tensor k_heads = rotate(k, rope).repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor v_heads = v.repeat_interleave(group, 1).transpose(0, 1);
    const at::Tensor causal = at::ones({tokens, tokens}, q.options().dtype(at::kBool)).tril();
    const at::Tensor scores = (at::matmul(q_heads, k_heads.transpose(1, 2)) / std::sqrt(static_cast<double>(q.size(2))))
                                  .masked_fill(causal.logical_not(), -INFINITY);
    const at::Tensor output = at::matmul(at::softmax(scores, -1), v_heads).transpose(0, 1).reshape({tokens, -1});
    return {output, scores};
}

inline at::Tensor
swiglu_mlp(const at::Tensor& x, const at::Tensor& gate_proj, const at::Tensor& up_proj, const at::Tensor& down_proj) {
    return at::linear(at::silu(at::linear(x, gate_proj)) * at::linear(x, up_proj), down_proj);
}

/*!
 * @brief The dense reference of one sequence, in fp32.
 */
struct dense_output {
    at::Tensor hidden;  // [tokens, hidden dim], after the final norm
    at::Tensor logits;  // [tokens, vocabulary]
    std::vector<at::Tensor> keys;  // [layers] of [tokens, KV heads, head_dim], unrotated, as stored in the blocks
    std::vector<at::Tensor> values;  // [layers] of [tokens, KV heads, head_dim]
    std::vector<at::Tensor> scores;  // [layers] of [query heads, tokens, tokens], as causal_attention gives
};

/*!
 * @brief The expected mass fp64 [blocks, max_decode_tokens, query heads] and norm fp64 [blocks, max_decode_tokens] of
 * the blocks of one request in one kv layout, where block b starts at position b × page_size.
 *
 * The mass of a block and a column sums, over the input tokens of the column that attend the block, the
 * chunk_mass_weight of the input token times the largest score of the input token over the keys of the block that it
 * attends. The norm sums those weights. Only the columns [0, defined_mass_columns) have defined values.
 *
 * @param scores fp32 [query heads, history, history], the scores of the query heads that read the layout, as
 * causal_attention gives.
 */
inline std::pair<at::Tensor, at::Tensor> reference_block_mass(
    const at::Tensor& scores,
    const request_chunk& chunk,
    std::int64_t blocks,
    std::int64_t page_size,
    std::int64_t max_decode_tokens
) {
    const at::Tensor host_scores = scores.cpu().to(at::kDouble);
    const auto [first, last] = chunk;
    at::Tensor mass = at::zeros({blocks, max_decode_tokens, host_scores.size(0)}, at::dtype(at::kDouble));
    at::Tensor norm = at::zeros({blocks, max_decode_tokens}, at::dtype(at::kDouble));
    const bool per_token = last - first <= max_decode_tokens;
    for (std::int64_t position = first; position < last; position++) {
        const std::int64_t column = per_token ? position - first : 0;
        const double weight = chunk_mass_weight(position, last);
        for (std::int64_t block = 0; block < blocks && block * page_size <= position; block++) {
            const std::int64_t start = block * page_size;
            const std::int64_t end = std::min(start + page_size, position + 1);
            const at::Tensor block_max = host_scores.select(1, position).slice(1, start, end).amax(1);
            mass.select(0, block).select(0, column).add_(block_max * weight);
            norm.select(0, block).select(0, column).add_(weight);
        }
    }
    return {mass, norm};
}

/*!
 * @brief The number of columns of the mass of a request with defined values.
 */
inline std::int64_t defined_mass_columns(const request_chunk& chunk, std::int64_t max_decode_tokens) {
    const std::int64_t count = chunk.second - chunk.first;
    return count <= max_decode_tokens ? count : 1;
}

/*!
 * @brief The largest absolute difference over the largest absolute value of expected.
 */
inline double max_relative_error(const at::Tensor& actual, const at::Tensor& expected) {
    const at::Tensor expected_values = expected.to(at::kDouble);
    return ((actual.to(at::kDouble) - expected_values).abs().max() / expected_values.abs().max()).item<double>();
}

}  // namespace pulsarlm::models::testing
