#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"

#include <ATen/ATen.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace pulsarlm::ops::testing {

constexpr float sentinel = 12345.0f;

constexpr float unread_value = 50.0f;

/*!
 * @brief How a qsa test fills the index queries and the key groups.
 *
 * integer_scores gives each key group a small integer score with ties, without rotation. missing_page_peaks gives the
 * same scores plus 40 to the key groups of the pages that a kv row lacks, so that those key groups would take the top
 * places of a KV head that scored them. zero_queries gives every key group the score 0. aligned_phases rotates the
 * first frequency pair so that the score of a key group is its amplitude only when the op rotates the index query to P
 * and the key group to its first position.
 */
enum class index_fill_type { integer_scores, missing_page_peaks, zero_queries, aligned_phases };

struct index_case {
    std::int64_t ratio;
    std::int64_t index_heads;
    std::int64_t index_head_dim;
    std::int64_t top_key_groups;
    double index_theta;
    double index_partial_rotary_factor;
    double index_scale;
    index_fill_type fill;
    std::int64_t max_context_window;

    rope_parameters index_rope() const {
        return rope_parameters{
            .theta = this->index_theta,
            .partial_rotary_factor = this->index_partial_rotary_factor,
            .llama3_scaling = std::nullopt,
        };
    }
};

/*!
 * @brief The inputs of one attention batch on blocks, for gqa, draft_gqa and qsa (one row per KV head and one KV head
 * per block), and for swa (one row and every KV head in each block). Every block starts at a multiple of page_size, and
 * a row lacks the pages that it does not list.
 */
struct attention_case {
    at::ScalarType dtype;
    std::int64_t page_size;
    std::int64_t head_dim;
    std::int64_t kv_heads;
    std::int64_t group;
    std::size_t max_running_requests;
    std::int64_t max_decode_tokens;
    std::vector<std::int64_t> token_counts;
    std::int64_t padding_tokens;
    std::vector<std::int64_t> rope_positions;  // [max_running_requests]
    std::vector<std::vector<std::vector<std::int64_t>>> block_starts;  // [rows][requests][blocks]
    std::vector<std::size_t> weightless_requests;
    bool k_norm;
    bool shared_values;
    rope_parameters rope;
    std::int64_t mass_head_offset;
    std::int64_t mass_column_stride;
    std::int64_t window;
    std::optional<index_case> index;

    std::int64_t rows() const {
        return static_cast<std::int64_t>(this->block_starts.size());
    }

    std::int64_t heads_per_block() const {
        return this->rows() == this->kv_heads ? 1 : this->kv_heads;
    }

    std::int64_t total_tokens() const {
        std::int64_t tokens = this->padding_tokens;
        for (std::int64_t count : this->token_counts) {
            tokens += count;
        }
        return tokens;
    }

    std::int64_t token_count(std::size_t request) const {
        return request < this->token_counts.size() ? this->token_counts[request] : 0;
    }

    std::int64_t row_of(std::int64_t kv_head) const {
        return this->rows() == this->kv_heads ? kv_head : 0;
    }

    std::int64_t head_in_block(std::int64_t kv_head) const {
        return this->rows() == this->kv_heads ? 0 : kv_head;
    }

    bool weightless(std::size_t request) const {
        return std::find(this->weightless_requests.begin(), this->weightless_requests.end(), request) !=
            this->weightless_requests.end();
    }
};

/*!
 * @brief One request of a generated case: the number of positions before its first input token and its input tokens.
 */
struct request_spec {
    std::int64_t history;
    std::int64_t tokens;
};

/*!
 * @brief A case with rows block lists of page_size blocks per request. Row k lacks each page p before the page of the
 * first input token of a request with (p + k) % 3 == 1, so the rows lack different pages. Each list ends with one block
 * past the end of its request.
 */
inline attention_case generated_case(
    at::ScalarType dtype,
    std::int64_t page_size,
    std::int64_t head_dim,
    std::int64_t kv_heads,
    std::int64_t group,
    std::int64_t rows,
    std::int64_t max_decode_tokens,
    std::size_t max_running_requests,
    const std::vector<request_spec>& requests,
    std::int64_t padding_tokens,
    std::int64_t window
) {
    attention_case c{
        dtype,
        page_size,
        head_dim,
        kv_heads,
        group,
        max_running_requests,
        max_decode_tokens,
        {},
        padding_tokens,
        std::vector<std::int64_t>(max_running_requests, 0),
        std::vector<std::vector<std::vector<std::int64_t>>>(static_cast<std::size_t>(rows)),
        {},
        false,
        false,
        rope_parameters{10000.0, 1.0, std::nullopt},
        0,
        group,
        window,
        std::nullopt,
    };
    for (std::size_t r = 0; r < requests.size(); r++) {
        c.token_counts.push_back(requests[r].tokens);
        c.rope_positions[r] = requests[r].tokens > 0 ? requests[r].history : 0;
    }
    for (std::int64_t row = 0; row < rows; row++) {
        for (std::size_t r = 0; r < requests.size(); r++) {
            std::vector<std::int64_t> starts{0};
            if (requests[r].tokens > 0) {
                const std::int64_t first_page = requests[r].history / page_size;
                const std::int64_t last_page = (requests[r].history + requests[r].tokens - 1) / page_size;
                starts.clear();
                for (std::int64_t page = 0; page <= last_page + 1; page++) {
                    if (page >= first_page || (page + row) % 3 != 1) {
                        starts.push_back(page * page_size);
                    }
                }
            }
            c.block_starts[row].push_back(starts);
        }
    }
    return c;
}

/*!
 * @brief The tolerance of outputs and scores. The op may round the rotated queries and keys to the dtype, which moves a
 * score of magnitude about 1 by about 2^-8 in bfloat16, 2^-11 in float16 and 2^-24 in float32, and rounds the output to
 * the dtype.
 */
inline double tolerance(at::ScalarType dtype) {
    return dtype == at::kBFloat16 ? 3e-2 : dtype == at::kHalf ? 4e-3 : 1e-4;
}

inline std::int64_t block_count(const std::vector<std::vector<std::vector<std::int64_t>>>& block_starts) {
    std::int64_t blocks = 0;
    for (const auto& row : block_starts) {
        for (const auto& starts : row) {
            blocks += static_cast<std::int64_t>(starts.size());
        }
    }
    return blocks;
}

/*!
 * @brief The slots [first, end) of a block at start that hold keys an input token of a request may read.
 */
inline std::pair<std::int64_t, std::int64_t>
readable_slots(const attention_case& c, std::int64_t start, std::int64_t count, std::int64_t first_position) {
    if (count == 0) {
        return {0, 0};
    }
    const std::int64_t last = first_position + count - 1;
    const std::int64_t earliest = c.window > 0 ? first_position - c.window + 1 : 0;
    const std::int64_t first = std::clamp<std::int64_t>(earliest - start, 0, c.page_size);
    const std::int64_t end = std::clamp<std::int64_t>(last - start + 1, 0, c.page_size);
    return {first, std::max(first, end)};
}

/*!
 * @brief The block starts of the index key row of c, [1][requests][blocks]: for each request, the pages that some kv
 * row lists, in ascending order.
 */
inline std::vector<std::vector<std::vector<std::int64_t>>> index_block_starts(const attention_case& c) {
    std::vector<std::vector<std::int64_t>> requests;
    for (const auto& row : c.block_starts) {
        requests.resize(std::max(requests.size(), row.size()));
        for (std::size_t request = 0; request < row.size(); request++) {
            requests[request].insert(requests[request].end(), row[request].begin(), row[request].end());
        }
    }
    for (std::vector<std::int64_t>& starts : requests) {
        std::sort(starts.begin(), starts.end());
        starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
    }
    return {requests};
}

/*!
 * @return Whether some kv row of c lacks the page at start of request.
 */
inline bool lacking_row(const attention_case& c, std::size_t request, std::int64_t start) {
    for (const auto& row : c.block_starts) {
        const std::vector<std::int64_t> empty;
        const std::vector<std::int64_t>& starts = request < row.size() ? row[request] : empty;
        if (std::find(starts.begin(), starts.end(), start) == starts.end()) {
            return true;
        }
    }
    return false;
}

/*!
 * @brief Block memory, sequence tensors, queries and mass weights of an attention_case, filled with random keys and
 * values. Every key and value that no input token reads has the value unread_value. With an index_case, the row after
 * the kv rows is the index key row, which lists a block for every page that a kv row lists.
 */
class attention_batch {
  public:
    explicit attention_batch(const attention_case& c)
    : c(c),
      kv_layout(make_kv_layout(c)),
      index_layout(make_index_layout(c)),
      memory(
          static_cast<std::int64_t>(this->kv_layout[3]) * (block_count(c.block_starts) + 1) +
          static_cast<std::int64_t>(this->index_layout[2]) *
              (c.index.has_value() ? block_count(index_block_starts(c)) : 0)
      ),
      lists(this->make_lists()),
      sequence(make_sequence_tensors(this->memory, this->lists, c.max_running_requests, lead_blocks)),
      host_request_offsets(make_request_offsets(c.token_counts, c.max_running_requests)),
      request_offsets(int32_device(this->host_request_offsets)),
      q(at::randn({c.total_tokens(), c.kv_heads * c.group, c.head_dim}, at::device(device).dtype(c.dtype))),
      weights(this->make_weights()),
      k_norm_weight(
          c.k_norm ? std::optional<at::Tensor>(at::rand({c.head_dim}, at::device(device).dtype(at::kFloat)) + 0.5)
                   : std::nullopt
      ),
      index_queries(this->make_index_queries()) {
        this->fill_blocks();
        this->fill_key_groups();
        this->host_memory = this->memory.bytes().cpu();
    }

    std::int64_t key_offset() const {
        return static_cast<std::int64_t>(this->kv_layout[1]);
    }

    std::int64_t value_offset() const {
        return static_cast<std::int64_t>(this->kv_layout[2]);
    }

    std::int64_t key_group_offset() const {
        return static_cast<std::int64_t>(this->index_layout[1]);
    }

    at::Tensor rope_positions() const {
        return int64_device(this->c.rope_positions);
    }

    at::Tensor rope_turns() const {
        return make_rope_turns(this->c.rope, this->c.head_dim, this->q.device());
    }

    at::Tensor index_rope_turns() const {
        return make_rope_turns(this->c.index->index_rope(), this->c.index->index_head_dim, this->q.device());
    }

    at::Tensor offset_rows() const {
        return this->sequence.offsets.narrow(0, 1, this->c.rows());
    }

    cuda::token_list tokens() const {
        return cuda::token_list{
            .request_offsets = this->request_offsets,
            .request_rope_positions = this->rope_positions(),
        };
    }

    /*!
     * @brief The blocks of the kv rows.
     */
    cuda::block_list blocks() const {
        return cuda::block_list{
            .sequence_block_ptrs = this->sequence.block_ptrs,
            .sequence_rope_positions = this->sequence.rope_positions,
            .sequence_offsets = this->offset_rows(),
            .page_size = this->c.page_size,
        };
    }

    at::Tensor index_offset_row() const {
        return this->sequence.offsets.narrow(0, 1 + this->c.rows(), 1);
    }

    /*!
     * @brief The number of blocks that the kv rows list together.
     */
    std::int64_t row_blocks() const {
        const auto& offsets = this->sequence.host_offsets;
        return offsets[static_cast<std::size_t>(this->c.rows())].back() - offsets[1].front();
    }

    /*!
     * @brief The keys of the block as [page_size, heads per block, head_dim], on the device.
     */
    at::Tensor keys(std::int64_t block_offset) const {
        return this->memory.view(block_offset + this->key_offset(), this->c.dtype, this->kv_sizes());
    }

    at::Tensor values(std::int64_t block_offset) const {
        return this->memory.view(block_offset + this->value_offset(), this->c.dtype, this->kv_sizes());
    }

    /*!
     * @brief The keys and the values of the block as fp32 [page_size, heads per block, head_dim], on the host.
     */
    at::Tensor host_keys(std::int64_t block_offset) const {
        return view_bytes(this->host_memory, block_offset + this->key_offset(), this->c.dtype, this->kv_sizes())
            .to(at::kFloat);
    }

    at::Tensor host_values(std::int64_t block_offset) const {
        return view_bytes(this->host_memory, block_offset + this->value_offset(), this->c.dtype, this->kv_sizes())
            .to(at::kFloat);
    }

    /*!
     * @brief The key groups of an index key block as fp32 [page_size / ratio, index_head_dim], on the host.
     */
    at::Tensor host_key_groups(std::int64_t block_offset) const {
        return view_bytes(
                   this->host_memory,
                   block_offset + this->key_group_offset(),
                   this->c.dtype,
                   {this->c.page_size / this->c.index->ratio, this->c.index->index_head_dim}
        )
            .to(at::kFloat);
    }

    const attention_case& c;
    std::array<std::size_t, 4> kv_layout;
    std::array<std::size_t, 3> index_layout;
    block_memory memory;
    block_lists lists;
    sequence_tensors sequence;
    std::vector<std::int64_t> host_request_offsets;
    at::Tensor request_offsets;
    at::Tensor q;
    at::Tensor weights;
    std::optional<at::Tensor> k_norm_weight;
    at::Tensor index_queries;
    at::Tensor host_memory;

  private:
    std::vector<std::int64_t> kv_sizes() const {
        return {this->c.page_size, this->c.heads_per_block(), this->c.head_dim};
    }

    static std::array<std::size_t, 4> make_kv_layout(const attention_case& c) {
        const auto bytes = static_cast<std::size_t>(c.page_size * c.heads_per_block() * c.head_dim) *
            c10::elementSize(c.dtype);
        if (c.shared_values) {
            const auto offsets = block_offsets({32, bytes});
            return {offsets[0], offsets[1], offsets[1], offsets[2]};
        }
        return block_offsets({32, bytes, bytes});
    }

    static std::array<std::size_t, 3> make_index_layout(const attention_case& c) {
        if (!c.index.has_value()) {
            return {0, 0, 0};
        }
        const std::size_t element_bytes = c10::elementSize(c.dtype);
        const auto dim = static_cast<std::size_t>(c.index->index_head_dim);
        const auto page_size = static_cast<std::size_t>(c.page_size);
        return block_offsets({page_size * dim * element_bytes, page_size / c.index->ratio * dim * element_bytes});
    }

    block_lists make_lists() const {
        block_lists made;
        auto next_offset = static_cast<std::int64_t>(this->kv_layout[3]);
        auto add_rows = [&](const std::vector<std::vector<std::vector<std::int64_t>>>& block_starts,
                            std::int64_t block_bytes) {
            for (const auto& row : block_starts) {
                std::vector<std::vector<block_place>> row_lists;
                for (const auto& starts : row) {
                    std::vector<block_place> blocks;
                    for (std::int64_t start : starts) {
                        blocks.emplace_back(next_offset, start);
                        next_offset += block_bytes;
                    }
                    row_lists.push_back(blocks);
                }
                made.push_back(row_lists);
            }
        };
        add_rows(this->c.block_starts, static_cast<std::int64_t>(this->kv_layout[3]));
        if (this->c.index.has_value()) {
            add_rows(index_block_starts(this->c), static_cast<std::int64_t>(this->index_layout[2]));
        }
        return made;
    }

    at::Tensor make_weights() const {
        at::Tensor made = at::rand({this->c.total_tokens()}, at::dtype(at::kFloat)) * 0.75 + 0.25;
        for (std::size_t request = 0; request < this->c.max_running_requests; request++) {
            if (this->c.weightless(request)) {
                made.slice(0, this->host_request_offsets[request], this->host_request_offsets[request + 1]).zero_();
            }
        }
        return made.to(device);
    }

    at::Tensor make_index_queries() const {
        if (!this->c.index.has_value()) {
            return at::Tensor();
        }
        const index_case& index = *this->c.index;
        at::Tensor made = at::zeros({this->c.total_tokens(), index.index_heads, index.index_head_dim});
        if (index.fill == index_fill_type::integer_scores || index.fill == index_fill_type::missing_page_peaks) {
            made.select(2, 0).select(1, 0).fill_(1.0);
        } else if (index.fill == index_fill_type::aligned_phases) {
            for (std::size_t request = 0; request < this->c.max_running_requests; request++) {
                for (std::int64_t i = 0; i < this->c.token_count(request); i++) {
                    const std::int64_t token = this->host_request_offsets[request] + i;
                    const auto position = static_cast<double>(this->c.rope_positions[request] + i);
                    made[token][0][0] = std::cos(-position);
                    made[token][0][index.index_head_dim / 2] = std::sin(-position);
                }
            }
        }
        return made.to(this->c.dtype).to(device);
    }

    void fill_blocks() {
        const std::int64_t element_bytes = static_cast<std::int64_t>(c10::elementSize(this->c.dtype));
        this->memory.view(0, this->c.dtype, {this->memory.bytes().size(0) / element_bytes}).normal_();
        for (std::int64_t row = 0; row < this->c.rows(); row++) {
            for (std::size_t request = 0; request < this->lists[row].size(); request++) {
                const std::int64_t count = this->c.token_count(request);
                const std::int64_t first_position = this->c.rope_positions[request];
                for (const auto& [offset, start] : this->lists[row][request]) {
                    const auto [first, end] = readable_slots(this->c, start, count, first_position);
                    for (const at::Tensor& tensor : {this->keys(offset), this->values(offset)}) {
                        tensor.slice(0, 0, first).fill_(unread_value);
                        tensor.slice(0, end, this->c.page_size).fill_(unread_value);
                    }
                }
            }
        }
    }

    void fill_key_groups() {
        if (!this->c.index.has_value()) {
            return;
        }
        const index_case& index = *this->c.index;
        double next_amplitude = 1.0;
        const auto& index_row = this->lists[static_cast<std::size_t>(this->c.rows())];
        for (std::size_t request = 0; request < index_row.size(); request++) {
            for (const auto& [offset, start] : index_row[request]) {
                const std::int64_t group_count = this->c.page_size / index.ratio;
                at::Tensor groups = at::zeros({group_count, index.index_head_dim});
                if (index.fill == index_fill_type::integer_scores) {
                    groups.select(1, 0).copy_(at::randint(1, 7, {group_count}).to(at::kFloat));
                } else if (index.fill == index_fill_type::missing_page_peaks) {
                    const double peak = lacking_row(this->c, request, start) ? 40.0 : 0.0;
                    groups.select(1, 0).copy_(at::randint(1, 7, {group_count}).to(at::kFloat) + peak);
                } else if (index.fill == index_fill_type::aligned_phases) {
                    for (std::int64_t g = 0; g < group_count; g++) {
                        const auto first = static_cast<double>(start + g * index.ratio);
                        groups[g][0] = next_amplitude * std::cos(-first);
                        groups[g][index.index_head_dim / 2] = next_amplitude * std::sin(-first);
                        next_amplitude += 3.0;
                    }
                } else {
                    groups.normal_();
                }
                this->memory.view(offset + this->key_group_offset(), this->c.dtype, {group_count, index.index_head_dim})
                    .copy_(groups.to(this->c.dtype));
            }
        }
    }
};

/*!
 * @brief The keys of one KV head and one request that some input token can read, rotated to their RoPE positions and
 * rounded to the dtype, with their values, RoPE positions, the start of their block and the index of their block among
 * the blocks of the request.
 */
struct request_keys {
    at::Tensor rotated_keys;  // fp32 [keys, head_dim]
    at::Tensor values;  // fp32 [keys, head_dim]
    at::Tensor positions;  // int64 [keys]
    at::Tensor block_starts;  // int64 [keys]
    at::Tensor request_blocks;  // int64 [keys]
};

inline request_keys gather_keys(const attention_batch& b, std::int64_t kv_head, std::size_t request) {
    const attention_case& c = b.c;
    const std::int64_t row = c.row_of(kv_head);
    const std::int64_t count = c.token_count(request);
    const std::int64_t first_position = c.rope_positions[request];
    std::vector<at::Tensor> keys;
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> positions;
    std::vector<at::Tensor> starts;
    std::vector<at::Tensor> blocks;
    for (std::size_t block = 0; block < b.lists[row][request].size(); block++) {
        const auto& [offset, start] = b.lists[row][request][block];
        const auto [first, end] = readable_slots(c, start, count, first_position);
        if (first == end) {
            continue;
        }
        keys.push_back(b.host_keys(offset).select(1, c.head_in_block(kv_head)).slice(0, first, end));
        values.push_back(b.host_values(offset).select(1, c.head_in_block(kv_head)).slice(0, first, end));
        positions.push_back(at::arange(start + first, start + end, at::dtype(at::kLong)));
        starts.push_back(at::full({end - first}, start, at::dtype(at::kLong)));
        blocks.push_back(at::full({end - first}, static_cast<std::int64_t>(block), at::dtype(at::kLong)));
    }
    request_keys gathered;
    if (keys.empty()) {
        gathered.rotated_keys = at::zeros({0, c.head_dim});
        gathered.values = at::zeros({0, c.head_dim});
        gathered.positions = at::zeros({0}, at::dtype(at::kLong));
        gathered.block_starts = at::zeros({0}, at::dtype(at::kLong));
        gathered.request_blocks = at::zeros({0}, at::dtype(at::kLong));
        return gathered;
    }
    at::Tensor stacked = at::cat(keys);
    if (b.k_norm_weight.has_value()) {
        stacked = stacked * b.k_norm_weight->cpu();
    }
    gathered.positions = at::cat(positions);
    gathered.block_starts = at::cat(starts);
    gathered.request_blocks = at::cat(blocks);
    gathered.rotated_keys = rope_rotate(
                                stacked,
                                gathered.positions,
                                c.rope.theta,
                                c.rope.partial_rotary_factor,
                                c.rope.llama3_scaling
    )
                                .to(c.dtype)
                                .to(at::kFloat);
    gathered.values = at::cat(values);
    return gathered;
}

/*!
 * @brief The keys that the input tokens of a request attend, bool [input tokens of the request, keys], for kv_head.
 * tokens holds the batch index of each input token, and positions its RoPE position.
 */
using mask_function = std::function<at::Tensor(
    const request_keys& keys,
    std::int64_t kv_head,
    std::size_t request,
    const at::Tensor& tokens,
    const at::Tensor& positions
)>;

inline at::Tensor causal_mask(const attention_case& c, const request_keys& keys, const at::Tensor& positions) {
    at::Tensor mask = keys.positions.unsqueeze(0) <= positions.unsqueeze(1);
    if (c.window > 0) {
        mask = mask & (keys.positions.unsqueeze(0) >= positions.unsqueeze(1) - c.window + 1);
    }
    return mask;
}

inline mask_function causal_masks(const attention_case& c) {
    return [&c](const request_keys& keys, std::int64_t, std::size_t, const at::Tensor&, const at::Tensor& positions) {
        return causal_mask(c, keys, positions);
    };
}

/*!
 * @brief The expected mass and norm of every element of the mass tensors, with a kind that says whether the element
 * has a defined value, has to keep the sentinel, or is not checked.
 */
struct expected_mass {
    enum class kind_type { unchecked, value, untouched };

    std::vector<double> mass;
    std::vector<kind_type> mass_kinds;
    std::vector<double> norm;
    std::vector<kind_type> norm_kinds;
    std::vector<std::int64_t> mass_starts;  // [1 + rows + 1]
    std::vector<std::int64_t> norm_starts;  // [1 + rows + 1]

    /*!
     * @brief The sequence_mass_offsets of the lead row, the kv rows and the end, int64 [1 + rows + 1, 2].
     */
    at::Tensor offsets() const {
        std::vector<at::Tensor> rows;
        for (std::size_t row = 0; row < this->mass_starts.size(); row++) {
            rows.push_back(at::tensor(std::vector<std::int64_t>{this->mass_starts[row], this->norm_starts[row]}));
        }
        return at::stack(rows).to(device);
    }
};

inline expected_mass make_expected_mass(const attention_batch& b) {
    const attention_case& c = b.c;
    expected_mass expected;
    expected.mass_starts.push_back(0);
    expected.norm_starts.push_back(0);
    expected.mass_starts.push_back(lead_blocks * c.max_decode_tokens * c.mass_column_stride);
    expected.norm_starts.push_back(lead_blocks * c.max_decode_tokens);
    for (std::int64_t row = 0; row < c.rows(); row++) {
        const auto& offsets = b.sequence.host_offsets[static_cast<std::size_t>(1 + row)];
        const std::int64_t blocks = offsets.back() - offsets.front();
        expected.mass_starts.push_back(
            expected.mass_starts.back() + blocks * c.max_decode_tokens * c.mass_column_stride
        );
        expected.norm_starts.push_back(expected.norm_starts.back() + blocks * c.max_decode_tokens);
    }
    const std::int64_t padding = 5;
    expected.mass.assign(static_cast<std::size_t>(expected.mass_starts.back() + padding), 0.0);
    expected.mass_kinds.assign(expected.mass.size(), expected_mass::kind_type::untouched);
    expected.norm.assign(static_cast<std::size_t>(expected.norm_starts.back() + padding), 0.0);
    expected.norm_kinds.assign(expected.norm.size(), expected_mass::kind_type::untouched);
    return expected;
}

/*!
 * @brief The reference output of the attention ops over the keys that mask selects, and the expected mass of gqa and
 * qsa.
 *
 * For each KV head and request, the reference rotates the queries in fp32, computes the scaled scores of every key the
 * request can read, the softmax over the keys of the mask, and the output. The mass of a block and a column sums, over
 * the input tokens of the column that attend the block, the weight times the largest score over the keys of the block
 * that the input token attends.
 */
inline std::pair<at::Tensor, expected_mass>
reference_attention(const attention_batch& b, double scale, const mask_function& mask) {
    const attention_case& c = b.c;
    at::Tensor output = at::zeros({c.total_tokens(), c.kv_heads * c.group, c.head_dim});
    expected_mass expected = make_expected_mass(b);
    const at::Tensor weights = b.weights.cpu().to(at::kDouble);
    const at::Tensor host_q = b.q.cpu().to(at::kFloat);
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    for (std::int64_t kv_head = 0; kv_head < c.kv_heads; kv_head++) {
        const std::int64_t row = c.row_of(kv_head);
        const auto& row_offsets = b.sequence.host_offsets[static_cast<std::size_t>(1 + row)];
        for (std::size_t request = 0; request < c.max_running_requests; request++) {
            const std::int64_t count = c.token_count(request);
            if (count == 0) {
                continue;
            }
            const request_keys keys = gather_keys(b, kv_head, request);
            const std::int64_t first_token = b.host_request_offsets[request];
            const at::Tensor tokens = at::arange(first_token, first_token + count, at::dtype(at::kLong));
            const at::Tensor positions = c.rope_positions[request] + at::arange(count, at::dtype(at::kLong));
            const at::Tensor token_mask = mask(keys, kv_head, request, tokens, positions);
            const at::Tensor queries = host_q.slice(0, first_token, first_token + count)
                                           .slice(1, kv_head * c.group, (kv_head + 1) * c.group);
            const at::Tensor rotated = rope_rotate(
                queries,
                positions.unsqueeze(1),
                c.rope.theta,
                c.rope.partial_rotary_factor,
                c.rope.llama3_scaling
            );
            const at::Tensor scores = at::matmul(rotated, keys.rotated_keys.t()) * scale;  // [tokens, group, keys]
            const at::Tensor masked = scores.masked_fill(token_mask.logical_not().unsqueeze(1), negative_infinity);
            output.slice(0, first_token, first_token + count)
                .slice(1, kv_head * c.group, (kv_head + 1) * c.group)
                .copy_(at::matmul(at::softmax(masked, 2), keys.values));
            if (c.weightless(request)) {
                continue;
            }
            const std::int64_t request_blocks = row_offsets[request + 1] - row_offsets[request];
            const std::int64_t first_block = row_offsets[request] - row_offsets.front();
            const bool per_token = count <= c.max_decode_tokens;
            const std::int64_t columns = per_token ? count : 1;
            const at::Tensor block_index = keys.request_blocks.view({1, 1, -1}).expand_as(masked);
            const at::Tensor block_max = at::full(
                                             {count, c.group, request_blocks},
                                             negative_infinity,
                                             at::dtype(at::kDouble)
            )
                                             .scatter_reduce(2, block_index, masked.to(at::kDouble), "amax", true);
            const at::Tensor attended = at::zeros({count, request_blocks}, at::dtype(at::kLong))
                                            .scatter_reduce(
                                                1,
                                                keys.request_blocks.unsqueeze(0).expand_as(token_mask),
                                                token_mask.to(at::kLong),
                                                "amax",
                                                true
                                            )
                                            .to(at::kBool);
            const at::Tensor token_weights = weights.slice(0, first_token, first_token + count);
            const at::Tensor weighted = at::where(
                attended.unsqueeze(1),
                token_weights.view({count, 1, 1}) * block_max,
                at::zeros({}, at::dtype(at::kDouble))
            );
            const at::Tensor column_index = per_token ? at::arange(count, at::dtype(at::kLong))
                                                      : at::zeros({count}, at::dtype(at::kLong));
            const at::Tensor column_mass = at::zeros({columns, c.group, request_blocks}, at::dtype(at::kDouble))
                                               .index_add(0, column_index, weighted);
            const at::Tensor column_norm = at::zeros({columns, request_blocks}, at::dtype(at::kDouble))
                                               .index_add(
                                                   0,
                                                   column_index,
                                                   at::where(attended, token_weights.unsqueeze(1), 0.0)
                                               );
            const auto mass_values = column_mass.accessor<double, 3>();
            const auto norm_values = column_norm.accessor<double, 2>();
            for (std::int64_t block = 0; block < request_blocks; block++) {
                for (std::int64_t column = 0; column < columns; column++) {
                    const auto norm_index = static_cast<std::size_t>(
                        expected.norm_starts[1 + row] + (first_block + block) * c.max_decode_tokens + column
                    );
                    expected.norm[norm_index] = norm_values[column][block];
                    expected.norm_kinds[norm_index] = expected_mass::kind_type::value;
                    for (std::int64_t g = 0; g < c.group; g++) {
                        const auto mass_index = static_cast<std::size_t>(
                            expected.mass_starts[1 + row] +
                            ((first_block + block) * c.max_decode_tokens + column) * c.mass_column_stride +
                            c.mass_head_offset + g
                        );
                        expected.mass[mass_index] = mass_values[column][g][block];
                        expected.mass_kinds[mass_index] = expected_mass::kind_type::value;
                    }
                }
            }
        }
    }
    return {output, expected};
}

inline void require_real_rows_close(const attention_batch& b, const at::Tensor& actual, const at::Tensor& expected) {
    const std::int64_t real_tokens = b.host_request_offsets.back();
    const double tol = tolerance(b.c.dtype);
    REQUIRE(actual.scalar_type() == b.c.dtype);
    REQUIRE((actual.sizes() == b.q.sizes()));
    const at::Tensor real_actual = actual.slice(0, 0, real_tokens).cpu().to(at::kFloat);
    const at::Tensor real_expected = expected.slice(0, 0, real_tokens);
    const double max_difference = real_tokens == 0 ? 0.0 : (real_actual - real_expected).abs().max().item<double>();
    CAPTURE(max_difference);
    REQUIRE(at::allclose(real_actual, real_expected, tol, tol));
}

/*!
 * @brief Checks the mass and the norm against expected. The mass of a column sums at most max_column_tokens weights of
 * at most 1, each times a score whose error is about the score tolerance.
 */
inline void
require_mass(const attention_batch& b, const expected_mass& expected, const at::Tensor& mass, const at::Tensor& norm) {
    std::int64_t max_column_tokens = 1;
    for (std::int64_t count : b.c.token_counts) {
        max_column_tokens = std::max(max_column_tokens, count);
    }
    const at::Tensor host_mass = mass.cpu();
    const at::Tensor host_norm = norm.cpu();
    const auto mass_values = host_mass.accessor<float, 1>();
    const auto norm_values = host_norm.accessor<float, 1>();
    const double tol = tolerance(b.c.dtype);
    REQUIRE(host_mass.size(0) == static_cast<std::int64_t>(expected.mass.size()));
    std::int64_t mass_mismatches = 0;
    std::int64_t first_mass_mismatch = -1;
    for (std::size_t i = 0; i < expected.mass.size(); i++) {
        const double actual = mass_values[static_cast<std::int64_t>(i)];
        const bool matches = expected.mass_kinds[i] == expected_mass::kind_type::untouched
            ? actual == sentinel
            : expected.mass_kinds[i] == expected_mass::kind_type::unchecked ||
                std::abs(actual - expected.mass[i]) <=
                    tol * static_cast<double>(max_column_tokens) + tol * std::abs(expected.mass[i]);
        if (!matches) {
            mass_mismatches++;
            if (first_mass_mismatch < 0) {
                first_mass_mismatch = static_cast<std::int64_t>(i);
            }
        }
    }
    const double first_mass_actual = first_mass_mismatch < 0 ? 0.0 : mass_values[first_mass_mismatch];
    const double first_mass_expected = first_mass_mismatch < 0
        ? 0.0
        : expected.mass[static_cast<std::size_t>(first_mass_mismatch)];
    CAPTURE(first_mass_mismatch, first_mass_actual, first_mass_expected);
    REQUIRE(mass_mismatches == 0);
    std::int64_t norm_mismatches = 0;
    std::int64_t first_norm_mismatch = -1;
    for (std::size_t i = 0; i < expected.norm.size(); i++) {
        const double actual = norm_values[static_cast<std::int64_t>(i)];
        const bool matches = expected.norm_kinds[i] == expected_mass::kind_type::untouched
            ? actual == sentinel
            : expected.norm_kinds[i] == expected_mass::kind_type::unchecked ||
                std::abs(actual - expected.norm[i]) <= 1e-5 * (1.0 + expected.norm[i]);
        if (!matches) {
            norm_mismatches++;
            if (first_norm_mismatch < 0) {
                first_norm_mismatch = static_cast<std::int64_t>(i);
            }
        }
    }
    const double first_norm_actual = first_norm_mismatch < 0 ? 0.0 : norm_values[first_norm_mismatch];
    const double first_norm_expected = first_norm_mismatch < 0
        ? 0.0
        : expected.norm[static_cast<std::size_t>(first_norm_mismatch)];
    CAPTURE(first_norm_mismatch, first_norm_actual, first_norm_expected);
    REQUIRE(norm_mismatches == 0);
}

inline double scale_of(const attention_case& c) {
    return 1.0 / std::sqrt(static_cast<double>(c.head_dim));
}

/*!
 * @brief The outputs of one gqa or qsa call: the attention output, the mass, the norm and the counters after the call.
 */
struct measured_attention {
    at::Tensor output;
    at::Tensor mass;
    at::Tensor norm;
    at::Tensor counters;
};

inline measured_attention make_measured(const expected_mass& layout, std::int64_t counters) {
    measured_attention made;
    made.mass = at::full(
        {static_cast<std::int64_t>(layout.mass.size())},
        sentinel,
        at::device(device).dtype(at::kFloat)
    );
    made.norm = at::full(
        {static_cast<std::int64_t>(layout.norm.size())},
        sentinel,
        at::device(device).dtype(at::kFloat)
    );
    made.counters = at::zeros({counters}, at::device(device).dtype(at::kInt));
    return made;
}

/*!
 * @brief The mass output of the kv rows of b into the mass and the norm of measured, at the offsets of layout.
 */
inline cuda::mass_output
make_mass_output(const attention_batch& b, const expected_mass& layout, const measured_attention& measured) {
    return cuda::mass_output{
        .request_mass_weights = b.weights,
        .sequence_mass_offsets = layout.offsets().narrow(0, 1, b.c.rows()),
        .max_decode_tokens = b.c.max_decode_tokens,
        .mass_head_offset = b.c.mass_head_offset,
        .mass_column_stride = b.c.mass_column_stride,
        .sequence_mass = measured.mass,
        .sequence_mass_norm = measured.norm,
    };
}

/*!
 * @brief A max_context_window above every position of the blocks of b.
 */
inline std::int64_t context_window_of(const attention_batch& b) {
    return b.sequence.rope_positions.max().item<std::int64_t>() + b.c.page_size;
}

inline void
require_bitwise_equal(const attention_batch& b, const measured_attention& first, const measured_attention& second) {
    const std::int64_t real_tokens = b.host_request_offsets.back();
    REQUIRE(at::equal(first.output.slice(0, 0, real_tokens), second.output.slice(0, 0, real_tokens)));
    REQUIRE(at::equal(first.mass, second.mass));
    REQUIRE(at::equal(first.norm, second.norm));
}

/*!
 * @brief Two KV heads over two query heads each, with a decode request, a request verifying drafts, a prefill chunk, a
 * request without input tokens and an entry past the real requests. The RoPE positions are shared, and the block lists
 * of the decode request lack a page that the other KV head keeps, in each KV head. The lists run past the end of their
 * requests.
 */
inline attention_case mixed_case(at::ScalarType dtype) {
    return attention_case{
        dtype,
        16,
        64,
        2,
        2,
        5,
        4,
        {1, 3, 21, 0},
        3,
        {40, 7, 3, 0, 0},
        {
            {{16, 32, 48}, {0, 16}, {0, 16, 32}, {0}},
            {{0, 32, 48}, {0, 16}, {0, 16, 32}, {}},
        },
        {},
        false,
        false,
        rope_parameters{10000.0, 1.0, std::nullopt},
        0,
        2,
        0,
        std::nullopt,
    };
}

/*!
 * @brief A decode, a verify and a prefill request and a request without input tokens, for the shape tests.
 */
inline std::vector<request_spec> mixed_requests() {
    return {{40, 1}, {7, 3}, {3, 21}, {0, 0}};
}

/*!
 * @brief The mixed batch of gqa with an index key row and a ratio of 4.
 */
inline attention_case qsa_case(at::ScalarType dtype, index_fill_type fill, std::int64_t top_key_groups) {
    attention_case c = mixed_case(dtype);
    c.index = index_case{4, 2, 64, top_key_groups, 10000.0, 0.0, 1.0, fill, 256};
    return c;
}

inline measured_attention run_qsa(const attention_batch& b, const expected_mass& layout) {
    const attention_case& c = b.c;
    const index_case& index = *c.index;
    measured_attention measured = make_measured(layout, cuda::attention::qsa_counters(b.row_blocks()));
    cuda::mass_output mass = make_mass_output(b, layout, measured);
    measured.output = cuda::attention::qsa(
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
        index.index_scale,
        mass,
        measured.counters
    );
    return measured;
}

/*!
 * @brief A generated case of two KV heads with an index key row, integer scores and ratio, top_key_groups and
 * max_context_window as given.
 */
inline attention_case generated_qsa_case(
    const std::vector<request_spec>& requests,
    std::int64_t ratio,
    std::int64_t top_key_groups,
    std::int64_t max_context_window
) {
    attention_case c = generated_case(at::kBFloat16, 16, 64, 2, 2, 2, 4, requests.size() + 1, requests, 2, 0);
    c.index = index_case{
        ratio,
        2,
        64,
        top_key_groups,
        10000.0,
        0.0,
        1.0,
        index_fill_type::integer_scores,
        max_context_window,
    };
    return c;
}

/*!
 * @brief A prefill chunk of 300 input tokens, a verify request and a decode request, with ratio 1 and a
 * max_context_window of 2^18, so that the scores of all input tokens do not fit one chunk of 2^26 scores.
 */
inline attention_case chunked_qsa_case() {
    return generated_qsa_case({{100, 300}, {50, 3}, {80, 1}}, 1, 16, std::int64_t{1} << 18);
}

}  // namespace pulsarlm::ops::testing
