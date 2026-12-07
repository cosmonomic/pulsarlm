#include "pulsarlm/ops/cuda/attention.hpp"

#include "pulsarlm/model.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"
#include "pulsarlm/ops/rope.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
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

namespace {

constexpr float sentinel = 12345.0f;
constexpr float unread_value = 50.0f;
constexpr std::int64_t lead_blocks = 3;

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
    std::int64_t draft_slots;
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
attention_case generated_case(
    at::ScalarType dtype,
    std::int64_t page_size,
    std::int64_t head_dim,
    std::int64_t kv_heads,
    std::int64_t group,
    std::int64_t rows,
    std::int64_t draft_slots,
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
        draft_slots,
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
 * score of magnitude about 1 by about 2^-8 in bfloat16 and 2^-11 in float16, and rounds the output to the dtype.
 */
double tolerance(at::ScalarType dtype) {
    return dtype == at::kBFloat16 ? 3e-2 : 4e-3;
}

std::int64_t block_count(const std::vector<std::vector<std::vector<std::int64_t>>>& block_starts) {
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
std::pair<std::int64_t, std::int64_t>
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
std::vector<std::vector<std::vector<std::int64_t>>> index_block_starts(const attention_case& c) {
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
bool lacking_row(const attention_case& c, std::size_t request, std::int64_t start) {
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

    at::Tensor offset_rows() const {
        return this->sequence.offsets.narrow(0, 1, this->c.rows());
    }

    at::Tensor index_offset_row() const {
        return this->sequence.offsets.select(0, 1 + this->c.rows());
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

request_keys gather_keys(const attention_batch& b, std::int64_t kv_head, std::size_t request) {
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

at::Tensor causal_mask(const attention_case& c, const request_keys& keys, const at::Tensor& positions) {
    at::Tensor mask = keys.positions.unsqueeze(0) <= positions.unsqueeze(1);
    if (c.window > 0) {
        mask = mask & (keys.positions.unsqueeze(0) >= positions.unsqueeze(1) - c.window + 1);
    }
    return mask;
}

mask_function causal_masks(const attention_case& c) {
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

expected_mass make_expected_mass(const attention_batch& b) {
    const attention_case& c = b.c;
    expected_mass expected;
    expected.mass_starts.push_back(0);
    expected.norm_starts.push_back(0);
    expected.mass_starts.push_back(lead_blocks * c.draft_slots * c.mass_column_stride);
    expected.norm_starts.push_back(lead_blocks * c.draft_slots);
    for (std::int64_t row = 0; row < c.rows(); row++) {
        const auto& offsets = b.sequence.host_offsets[static_cast<std::size_t>(1 + row)];
        const std::int64_t blocks = offsets.back() - offsets.front();
        expected.mass_starts.push_back(expected.mass_starts.back() + blocks * c.draft_slots * c.mass_column_stride);
        expected.norm_starts.push_back(expected.norm_starts.back() + blocks * c.draft_slots);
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
std::pair<at::Tensor, expected_mass>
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
            const bool per_token = count <= c.draft_slots;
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
                        expected.norm_starts[1 + row] + (first_block + block) * c.draft_slots + column
                    );
                    expected.norm[norm_index] = norm_values[column][block];
                    expected.norm_kinds[norm_index] = expected_mass::kind_type::value;
                    for (std::int64_t g = 0; g < c.group; g++) {
                        const auto mass_index = static_cast<std::size_t>(
                            expected.mass_starts[1 + row] +
                            ((first_block + block) * c.draft_slots + column) * c.mass_column_stride +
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

void require_real_rows_close(const attention_batch& b, const at::Tensor& actual, const at::Tensor& expected) {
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
void require_mass(
    const attention_batch& b,
    const expected_mass& expected,
    const at::Tensor& mass,
    const at::Tensor& norm
) {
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

double scale_of(const attention_case& c) {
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

measured_attention make_measured(const expected_mass& layout, std::int64_t counters) {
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
 * @brief A max_context_window above every position of the blocks of b.
 */
std::int64_t context_window_of(const attention_batch& b) {
    return b.sequence.rope_positions.max().item<std::int64_t>() + b.c.page_size;
}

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

void require_bitwise_equal(
    const attention_batch& b,
    const measured_attention& first,
    const measured_attention& second
) {
    const std::int64_t real_tokens = b.host_request_offsets.back();
    REQUIRE(at::equal(first.output.slice(0, 0, real_tokens), second.output.slice(0, 0, real_tokens)));
    REQUIRE(at::equal(first.mass, second.mass));
    REQUIRE(at::equal(first.norm, second.norm));
}

/*!
 * @brief Two KV heads over two query heads each, with a decode request, a request verifying drafts, a prefill chunk, a
 * request without input tokens and a slot past the real requests. The RoPE positions are shared, and the block lists of
 * the decode request lack a page that the other KV head keeps, in each KV head. The lists run past the end of their
 * requests.
 */
attention_case mixed_case(at::ScalarType dtype) {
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
std::vector<request_spec> mixed_requests() {
    return {{40, 1}, {7, 3}, {3, 21}, {0, 0}};
}

}  // namespace

TEST_CASE("gqa matches a dense reference for decode, verify, prefill and empty requests, in bfloat16 and float16") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(1);
    check_gqa(mixed_case(at::kBFloat16));
    check_gqa(mixed_case(at::kHalf));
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
    attention_case c = mixed_case(at::kBFloat16);
    c.k_norm = true;
    c.shared_values = true;
    check_gqa(c);
}

TEST_CASE("gqa rotates a part of each head with llama3 scaling of the frequencies") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(5);
    attention_case c = mixed_case(at::kHalf);
    c.rope = rope_parameters{500000.0, 0.5, llama3_rope_scaling{8.0, 1.0, 4.0, 64.0}};
    check_gqa(c);
}

TEST_CASE("gqa with eight query heads per KV head and a head dim of 128 matches the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(6);
    attention_case c = mixed_case(at::kBFloat16);
    c.head_dim = 128;
    c.group = 8;
    c.mass_column_stride = 8;
    check_gqa(c);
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

namespace {

/*!
 * @brief A decode request over thousands of keys, a prefill chunk of 700 input tokens after 2000 keys, and a verify
 * request after 1500 keys.
 */
attention_case long_case(at::ScalarType dtype, std::int64_t page_size, std::int64_t head_dim) {
    return generated_case(dtype, page_size, head_dim, 2, 2, 2, 4, 3, {{3500, 1}, {2000, 700}, {1500, 3}}, 1, 0);
}

}  // namespace

TEST_CASE("gqa matches the reference over thousands of keys, with key tiles smaller and larger than a page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(20);
    check_gqa(long_case(at::kBFloat16, 16, 128));
    check_gqa(long_case(at::kBFloat16, 32, 512));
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
    const attention_case c = mixed_case(at::kBFloat16);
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
        b.request_offsets,
        b.rope_positions(),
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows().select(0, 0),
        c.page_size,
        c.kv_heads,
        b.key_offset(),
        b.value_offset(),
        context_window_of(b),
        c.rope.theta,
        c.rope.partial_rotary_factor,
        c.rope.llama3_scaling,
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
        for (at::ScalarType dtype : {at::kBFloat16, at::kHalf}) {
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
}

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
 * @brief The mixed batch of gqa with an index key row and a ratio of 4.
 */
attention_case qsa_case(at::ScalarType dtype, index_fill_type fill, std::int64_t top_key_groups) {
    attention_case c = mixed_case(dtype);
    c.index = index_case{4, 2, 64, top_key_groups, 10000.0, 0.0, 1.0, fill, 256};
    return c;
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

measured_attention run_qsa(const attention_batch& b, const expected_mass& layout) {
    const attention_case& c = b.c;
    const index_case& index = *c.index;
    measured_attention measured = make_measured(layout, cuda::attention::qsa_counters(b.row_blocks()));
    measured.output = cuda::attention::qsa(
        b.q,
        b.index_queries,
        b.request_offsets,
        b.rope_positions(),
        b.weights,
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        b.index_offset_row(),
        layout.offsets().narrow(0, 1, c.rows()),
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
        index.index_scale,
        c.draft_slots,
        c.mass_head_offset,
        c.mass_column_stride,
        measured.counters,
        measured.mass,
        measured.norm
    );
    return measured;
}

void check_qsa(const attention_case& c) {
    const attention_batch b(c);
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), selection_masks(b));
    const measured_attention measured = run_qsa(b, expected);
    require_real_rows_close(b, measured.output, expected_output);
    require_mass(b, expected, measured.mass, measured.norm);
    REQUIRE(measured.counters.eq(0).all().item<bool>());
}

/*!
 * @brief A generated case of two KV heads with an index key row, integer scores and ratio, top_key_groups and
 * max_context_window as given.
 */
attention_case generated_qsa_case(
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

}  // namespace

TEST_CASE("qsa attends the key groups with the highest scores, the lower position first among equal scores") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(10);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 3));
    check_qsa(qsa_case(at::kHalf, index_fill_type::integer_scores, 3));
}

TEST_CASE("qsa selects the complete key groups with the lowest positions when every score is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(11);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::zero_queries, 2));
}

TEST_CASE("qsa attends every earlier key when top_key_groups exceeds the number of complete key groups") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(12);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 100));
}

TEST_CASE("qsa attends only the key group that contains the position of an input token when top_key_groups is 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(23);
    check_qsa(qsa_case(at::kBFloat16, index_fill_type::integer_scores, 0));
}

TEST_CASE("qsa rotates the index queries to their positions and the key groups to their first positions") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(13);
    check_qsa(aligned_qsa_case(at::kBFloat16));
    check_qsa(aligned_qsa_case(at::kHalf));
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
    const auto [expected_output, expected] = reference_attention(b, scale_of(c), selection_masks(b));
    require_real_rows_close(b, draft, expected_output);
}

TEST_CASE("qsa selects among more than 1024 complete key groups of one input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(24);
    check_qsa(generated_qsa_case({{2100, 1}, {1500, 3}, {1300, 9}}, 1, 64, 4096));
}

namespace {

/*!
 * @brief A prefill chunk of 300 input tokens, a verify request and a decode request, with ratio 1 and a
 * max_context_window of 2^18, so that the scores of all input tokens do not fit one chunk of 2^26 scores.
 */
attention_case chunked_qsa_case() {
    return generated_qsa_case({{100, 300}, {50, 3}, {80, 1}}, 1, 16, std::int64_t{1} << 18);
}

}  // namespace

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
    const attention_case c = qsa_case(at::kBFloat16, index_fill_type::integer_scores, 3);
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

namespace {

/*!
 * @brief Index key blocks of one row for write_key_groups, each with index keys [page_size, index_head_dim] and key
 * groups [page_size / ratio, index_head_dim]. Request 1 lacks the page at 0, and every list has a block after the
 * blocks that the tests write.
 */
struct key_group_batch {
    static constexpr std::int64_t page_size = 16;
    static constexpr std::int64_t ratio = 4;
    static constexpr std::int64_t index_head_dim = 32;
    static constexpr std::size_t max_running_requests = 3;
    static constexpr double eps = 1e-6;

    explicit key_group_batch(at::ScalarType dtype)
    : dtype(dtype),
      layout(block_offsets(
          {static_cast<std::size_t>(page_size * index_head_dim) * c10::elementSize(dtype),
           static_cast<std::size_t>(page_size / ratio * index_head_dim) * c10::elementSize(dtype)}
      )),
      block_starts{{{0, 16, 32}, {16, 32}, {0}}},
      memory(static_cast<std::int64_t>(this->layout[2]) * 8),
      lists(this->make_lists()),
      sequence(make_sequence_tensors(this->memory, this->lists, max_running_requests, lead_blocks)),
      norm_weight(at::randn({index_head_dim}, at::device(device).dtype(at::kFloat)) * 0.1 + 1.0) {
        for (const auto& row : this->lists) {
            for (const auto& blocks : row) {
                for (const auto& [offset, start] : blocks) {
                    this->index_keys(offset).copy_(
                        at::randn({page_size, index_head_dim}, at::device(device).dtype(dtype))
                    );
                    this->key_groups(offset).fill_(9.0);
                }
            }
        }
    }

    at::Tensor index_keys(std::int64_t block_offset) const {
        return this->memory.view(block_offset, this->dtype, {page_size, index_head_dim});
    }

    at::Tensor key_groups(std::int64_t block_offset) const {
        return this->memory.view(
            block_offset + static_cast<std::int64_t>(this->layout[1]),
            this->dtype,
            {page_size / ratio, index_head_dim}
        );
    }

    /*!
     * @brief Runs write_key_groups for requests with token_counts input tokens from rope_positions [requests] on.
     */
    void write(const std::vector<std::int64_t>& token_counts, const std::vector<std::int64_t>& rope_positions) const {
        cuda::attention::write_key_groups(
            int32_device(make_request_offsets(token_counts, max_running_requests)),
            int64_device(rope_positions),
            make_request_block_offsets(this->sequence, this->lists, 0, 1, token_counts, rope_positions, page_size)
                .select(0, 0),
            this->sequence.block_ptrs,
            page_size,
            ratio,
            0,
            static_cast<std::int64_t>(this->layout[1]),
            this->norm_weight,
            eps,
            this->dtype
        );
    }

    /*!
     * @brief The key group of the block at block_offset that write_key_groups computes from the index keys in the
     * block: the mean in fp32 rounded to the dtype, then RMSNorm with norm_weight.
     */
    at::Tensor expected_key_group(std::int64_t block_offset, std::int64_t key_group) const {
        const at::Tensor keys = this->index_keys(block_offset)
                                    .slice(0, key_group * ratio, (key_group + 1) * ratio)
                                    .cpu()
                                    .to(at::kFloat);
        const at::Tensor mean = keys.mean(0).to(this->dtype).to(at::kFloat);
        const at::Tensor inverse_rms = at::rsqrt(mean.pow(2).mean() + eps);
        return (mean * inverse_rms * this->norm_weight.cpu()).to(this->dtype).to(at::kFloat);
    }

    at::ScalarType dtype;
    std::array<std::size_t, 3> layout;
    std::vector<std::vector<std::vector<std::int64_t>>> block_starts;  // [1][requests][blocks]
    block_memory memory;
    block_lists lists;
    sequence_tensors sequence;
    at::Tensor norm_weight;

  private:
    block_lists make_lists() const {
        block_lists made;
        auto next_offset = static_cast<std::int64_t>(this->layout[2]);
        for (const auto& row : this->block_starts) {
            std::vector<std::vector<block_place>> row_lists;
            for (const auto& starts : row) {
                std::vector<block_place> blocks;
                for (std::int64_t start : starts) {
                    blocks.emplace_back(next_offset, start);
                    next_offset += static_cast<std::int64_t>(this->layout[2]);
                }
                row_lists.push_back(blocks);
            }
            made.push_back(row_lists);
        }
        return made;
    }
};

/*!
 * @brief Requires that the key groups that the input tokens complete equal their expected values, and that every other
 * key group still has the value it had in before.
 */
void require_key_groups(
    const key_group_batch& b,
    const std::vector<std::int64_t>& token_counts,
    const std::vector<std::int64_t>& rope_positions,
    const std::vector<at::Tensor>& before
) {
    const double tol = b.dtype == at::kBFloat16 ? 1e-2 : 2e-3;
    std::size_t block_index = 0;
    for (const auto& row : b.lists) {
        for (std::size_t request = 0; request < row.size(); request++) {
            const std::int64_t count = request < token_counts.size() ? token_counts[request] : 0;
            const std::int64_t first = rope_positions[request];
            for (const auto& [offset, start] : row[request]) {
                const at::Tensor actual = b.key_groups(offset).cpu().to(at::kFloat);
                for (std::int64_t g = 0; g < key_group_batch::page_size / key_group_batch::ratio; g++) {
                    const std::int64_t last = start + (g + 1) * key_group_batch::ratio - 1;
                    if (count > 0 && first <= last && last <= first + count - 1) {
                        REQUIRE(at::allclose(actual[g], b.expected_key_group(offset, g), tol, tol));
                    } else {
                        REQUIRE(at::equal(actual[g], before[block_index][g]));
                    }
                }
                block_index++;
            }
        }
    }
}

std::vector<at::Tensor> snapshot_key_groups(const key_group_batch& b) {
    std::vector<at::Tensor> groups;
    for (const auto& row : b.lists) {
        for (const auto& blocks : row) {
            for (const auto& [offset, start] : blocks) {
                groups.push_back(b.key_groups(offset).cpu().to(at::kFloat));
            }
        }
    }
    return groups;
}

}  // namespace

TEST_CASE("write_key_groups writes the key groups whose last position an input token has, and no other key group") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(15);
    for (at::ScalarType dtype : {at::kBFloat16, at::kHalf}) {
        const key_group_batch b(dtype);
        const std::vector<std::int64_t> token_counts{9, 1};
        const std::vector<std::int64_t> rope_positions{21, 19, 0};
        const std::vector<at::Tensor> before = snapshot_key_groups(b);
        b.write(token_counts, rope_positions);
        require_key_groups(b, token_counts, rope_positions, before);
    }
}

TEST_CASE("write_key_groups writes the key groups of input tokens that span two pages from the middle of a page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(29);
    const key_group_batch b(at::kBFloat16);
    const std::vector<std::int64_t> token_counts{20, 0, 3};
    const std::vector<std::int64_t> rope_positions{6, 0, 1};
    const std::vector<at::Tensor> before = snapshot_key_groups(b);
    b.write(token_counts, rope_positions);
    require_key_groups(b, token_counts, rope_positions, before);
}

TEST_CASE("write_key_groups computes a key group again when an input token writes its last position again") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(16);
    const key_group_batch b(at::kBFloat16);
    const std::vector<std::int64_t> first_counts{9, 1};
    const std::vector<std::int64_t> first_positions{21, 19, 0};
    b.write(first_counts, first_positions);
    const std::int64_t corrected_block = b.lists[0][0][1].first;
    b.index_keys(corrected_block)
        .slice(0, 8, 12)
        .copy_(at::randn({4, key_group_batch::index_head_dim}, at::device(device).dtype(at::kBFloat16)));
    const std::vector<std::int64_t> second_counts{3, 0};
    const std::vector<std::int64_t> second_positions{25, 0, 0};
    const std::vector<at::Tensor> before = snapshot_key_groups(b);
    b.write(second_counts, second_positions);
    require_key_groups(b, second_counts, second_positions, before);
}

}  // namespace pulsarlm::ops::testing
