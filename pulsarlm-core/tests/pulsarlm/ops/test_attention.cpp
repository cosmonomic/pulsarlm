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
 * integer_scores gives each key group a small integer score with ties, without rotation. zero_queries gives every key
 * group the score 0. aligned_phases rotates the first frequency pair so that the score of a key group is its amplitude
 * only when the op rotates the index query to P and the key group to its first position, for one KV head.
 */
enum class index_fill_type { integer_scores, zero_queries, aligned_phases };

struct index_case {
    std::int64_t ratio;
    std::int64_t index_heads;
    std::int64_t index_head_dim;
    std::int64_t top_key_groups;
    double index_theta;
    double index_partial_rotary_factor;
    double index_scale;
    index_fill_type fill;
};

/*!
 * @brief The inputs of one attention batch on blocks, for gqa, draft_gqa and qsa (one row per KV head and one KV head
 * per block), and for swa (one row and every KV head in each block).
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
    std::vector<std::vector<std::int64_t>> rope_positions;  // [rows][max_running_requests]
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
 * @brief Block memory, sequence tensors, queries and mass weights of an attention_case, filled with random keys and
 * values. Every key and value that no input token attends has the value unread_value. With an index_case, the rows
 * after the kv rows are the index key rows, one per KV head, with the block starts of the kv row of that KV head.
 */
class attention_batch {
  public:
    explicit attention_batch(const attention_case& c)
    : c(c),
      kv_layout(make_kv_layout(c)),
      index_layout(make_index_layout(c)),
      memory(
          static_cast<std::int64_t>(this->kv_layout[3]) * (block_count(c.block_starts) + 1) +
          static_cast<std::int64_t>(this->index_layout[2]) * (c.index.has_value() ? block_count(c.block_starts) : 0)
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

    at::Tensor rope_rows() const {
        return int64_device_rows(this->c.rope_positions);
    }

    at::Tensor offset_rows() const {
        return this->sequence.offsets.narrow(0, 1, this->c.rows());
    }

    at::Tensor index_offset_rows() const {
        return this->sequence.offsets.narrow(0, 1 + this->c.rows(), this->c.rows());
    }

    /*!
     * @brief The number of blocks that the kv rows list together.
     */
    std::int64_t row_blocks() const {
        const auto& offsets = this->sequence.host_offsets;
        return offsets[static_cast<std::size_t>(this->c.rows())].back() - offsets[1].front();
    }

    /*!
     * @brief The keys of the block as [page_size, heads per block, head_dim].
     */
    at::Tensor keys(std::int64_t block_offset) const {
        return this->memory.view(
            block_offset + this->key_offset(),
            this->c.dtype,
            {this->c.page_size, this->c.heads_per_block(), this->c.head_dim}
        );
    }

    at::Tensor values(std::int64_t block_offset) const {
        return this->memory.view(
            block_offset + this->value_offset(),
            this->c.dtype,
            {this->c.page_size, this->c.heads_per_block(), this->c.head_dim}
        );
    }

    /*!
     * @brief The key groups of an index key block as [page_size / ratio, index_head_dim].
     */
    at::Tensor key_groups(std::int64_t block_offset) const {
        return this->memory.view(
            block_offset + this->key_group_offset(),
            this->c.dtype,
            {this->c.page_size / this->c.index->ratio, this->c.index->index_head_dim}
        );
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

  private:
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
        auto add_rows = [&](std::int64_t block_bytes) {
            for (const auto& row : this->c.block_starts) {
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
        add_rows(static_cast<std::int64_t>(this->kv_layout[3]));
        if (this->c.index.has_value()) {
            add_rows(static_cast<std::int64_t>(this->index_layout[2]));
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
        if (index.fill == index_fill_type::integer_scores) {
            made.select(2, 0).select(1, 0).fill_(1.0);
        } else if (index.fill == index_fill_type::aligned_phases) {
            for (std::size_t request = 0; request < this->c.max_running_requests; request++) {
                for (std::int64_t i = 0; i < this->c.token_count(request); i++) {
                    const std::int64_t token = this->host_request_offsets[request] + i;
                    const auto position = static_cast<double>(this->c.rope_positions[0][request] + i);
                    made[token][0][0] = std::cos(-position);
                    made[token][0][index.index_head_dim / 2] = std::sin(-position);
                }
            }
        }
        return made.to(this->c.dtype).to(device);
    }

    void fill_blocks() {
        for (std::int64_t row = 0; row < this->c.rows(); row++) {
            for (std::size_t request = 0; request < this->lists[row].size(); request++) {
                const std::int64_t count = this->c.token_count(request);
                const std::int64_t first = this->c.rope_positions[row][request];
                const std::int64_t last = first + count - 1;
                const std::int64_t earliest = this->c.window > 0 ? first - this->c.window + 1 : 0;
                for (const auto& [offset, start] : this->lists[row][request]) {
                    at::Tensor block_keys = this->keys(offset);
                    at::Tensor block_values = this->values(offset);
                    block_keys.copy_(at::randn(block_keys.sizes(), at::device(device).dtype(this->c.dtype)));
                    if (!this->c.shared_values) {
                        block_values.copy_(at::randn(block_values.sizes(), at::device(device).dtype(this->c.dtype)));
                    }
                    for (std::int64_t index = 0; index < this->c.page_size; index++) {
                        const std::int64_t position = start + index;
                        if (count == 0 || position > last || position < earliest) {
                            block_keys[index].fill_(unread_value);
                            block_values[index].fill_(unread_value);
                        }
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
        for (std::int64_t row = this->c.rows(); row < 2 * this->c.rows(); row++) {
            for (const auto& blocks : this->lists[row]) {
                for (const auto& [offset, start] : blocks) {
                    at::Tensor groups = at::zeros({this->c.page_size / index.ratio, index.index_head_dim});
                    for (std::int64_t g = 0; g < groups.size(0); g++) {
                        if (index.fill == index_fill_type::integer_scores) {
                            groups[g][0] = static_cast<double>(at::randint(1, 7, {1}).item<std::int64_t>());
                        } else if (index.fill == index_fill_type::aligned_phases) {
                            const auto first = static_cast<double>(start + g * index.ratio);
                            const double amplitude = next_amplitude;
                            next_amplitude += 3.0;
                            groups[g][0] = amplitude * std::cos(-first);
                            groups[g][index.index_head_dim / 2] = amplitude * std::sin(-first);
                        } else {
                            groups[g].copy_(at::randn({index.index_head_dim}));
                        }
                    }
                    this->key_groups(offset).copy_(groups.to(this->c.dtype));
                }
            }
        }
    }
};

/*!
 * @brief The keys of one KV head and one request that some input token can attend, rotated to their RoPE positions and
 * rounded to the dtype, with their values, RoPE positions, the start of their block and the index of their block in
 * the segment of the row.
 */
struct request_keys {
    at::Tensor rotated_keys;  // fp32 [keys, head_dim]
    at::Tensor values;  // fp32 [keys, head_dim]
    std::vector<std::int64_t> positions;
    std::vector<std::int64_t> block_starts;
    std::vector<std::int64_t> segment_blocks;
};

request_keys gather_keys(const attention_batch& b, std::int64_t kv_head, std::size_t request) {
    const attention_case& c = b.c;
    const std::int64_t row = c.row_of(kv_head);
    const std::int64_t count = c.token_count(request);
    const std::int64_t first = c.rope_positions[row][request];
    const std::int64_t last = first + count - 1;
    const std::int64_t earliest = c.window > 0 ? first - c.window + 1 : 0;
    const std::int64_t first_block = b.sequence.host_offsets[1 + row][request] -
        b.sequence.host_offsets[1 + row].front();
    std::vector<at::Tensor> keys;
    std::vector<at::Tensor> values;
    request_keys gathered;
    for (std::size_t block = 0; block < b.lists[row][request].size(); block++) {
        const auto& [offset, start] = b.lists[row][request][block];
        const at::Tensor block_keys = b.keys(offset).select(1, c.head_in_block(kv_head)).cpu().to(at::kFloat);
        const at::Tensor block_values = b.values(offset).select(1, c.head_in_block(kv_head)).cpu().to(at::kFloat);
        for (std::int64_t index = 0; index < c.page_size; index++) {
            const std::int64_t position = start + index;
            if (count > 0 && position <= last && position >= earliest) {
                keys.push_back(block_keys[index]);
                values.push_back(block_values[index]);
                gathered.positions.push_back(position);
                gathered.block_starts.push_back(start);
                gathered.segment_blocks.push_back(first_block + static_cast<std::int64_t>(block));
            }
        }
    }
    if (keys.empty()) {
        gathered.rotated_keys = at::zeros({0, c.head_dim});
        gathered.values = at::zeros({0, c.head_dim});
        return gathered;
    }
    at::Tensor stacked = at::stack(keys);
    if (b.k_norm_weight.has_value()) {
        stacked = stacked * b.k_norm_weight->cpu();
    }
    const at::Tensor positions = at::tensor(gathered.positions, at::dtype(at::kLong));
    gathered.rotated_keys = rope_rotate(
                                stacked,
                                positions,
                                c.rope.theta,
                                c.rope.partial_rotary_factor,
                                c.rope.llama3_scaling
    )
                                .to(c.dtype)
                                .to(at::kFloat);
    gathered.values = at::stack(values);
    return gathered;
}

/*!
 * @brief The keys that one input token attends, as a mask over the keys of request_keys.
 */
using key_mask = std::vector<bool>;

/*!
 * @brief The mask of the keys that the input token at position of request attends, for kv_head.
 */
using mask_function = std::function<key_mask(
    const request_keys& keys,
    std::int64_t kv_head,
    std::size_t request,
    std::int64_t token,
    std::int64_t position
)>;

key_mask causal_mask(const attention_case& c, const request_keys& keys, std::int64_t position) {
    key_mask mask;
    for (std::int64_t key_position : keys.positions) {
        mask.push_back(key_position <= position && (c.window == 0 || key_position >= position - c.window + 1));
    }
    return mask;
}

/*!
 * @brief The scaled scores [group, keys] of the query heads of kv_head for one input token, and the attention output
 * [group, head_dim] over the keys that mask selects.
 */
std::pair<at::Tensor, at::Tensor> attend(
    const attention_batch& b,
    const request_keys& keys,
    const key_mask& mask,
    std::int64_t token,
    std::int64_t kv_head,
    std::int64_t position,
    double scale
) {
    const attention_case& c = b.c;
    const at::Tensor queries = b.q[token].slice(0, kv_head * c.group, (kv_head + 1) * c.group).cpu().to(at::kFloat);
    const at::Tensor rotated = rope_rotate(
        queries,
        at::scalar_tensor(position, at::dtype(at::kLong)),
        c.rope.theta,
        c.rope.partial_rotary_factor,
        c.rope.llama3_scaling
    );
    const at::Tensor scores = at::matmul(rotated, keys.rotated_keys.t()) * scale;
    std::vector<std::int64_t> attended;
    for (std::size_t key = 0; key < mask.size(); key++) {
        if (mask[key]) {
            attended.push_back(static_cast<std::int64_t>(key));
        }
    }
    const at::Tensor index = at::tensor(attended, at::dtype(at::kLong));
    const at::Tensor probabilities = at::softmax(scores.index_select(1, index), 1);
    return {scores, at::matmul(probabilities, keys.values.index_select(0, index))};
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
 * @brief The reference output of the attention ops over the keys that mask selects and the expected mass of gqa and
 * qsa.
 */
std::pair<at::Tensor, expected_mass>
reference_attention(const attention_batch& b, double scale, const mask_function& mask) {
    const attention_case& c = b.c;
    at::Tensor output = at::zeros({c.total_tokens(), c.kv_heads * c.group, c.head_dim});
    expected_mass expected = make_expected_mass(b);
    const at::Tensor weights = b.weights.cpu();
    for (std::int64_t kv_head = 0; kv_head < c.kv_heads; kv_head++) {
        const std::int64_t row = c.row_of(kv_head);
        const auto& row_offsets = b.sequence.host_offsets[static_cast<std::size_t>(1 + row)];
        for (std::size_t request = 0; request < c.max_running_requests; request++) {
            const std::int64_t count = c.token_count(request);
            if (count == 0) {
                continue;
            }
            const request_keys keys = gather_keys(b, kv_head, request);
            const bool per_token = count <= c.draft_slots;
            const std::int64_t first_block = row_offsets[request] - row_offsets.front();
            const std::int64_t last_block = row_offsets[request + 1] - row_offsets.front();
            auto mass_index = [&](std::int64_t block, std::int64_t column, std::int64_t g) {
                return static_cast<std::size_t>(
                    expected.mass_starts[1 + row] + (block * c.draft_slots + column) * c.mass_column_stride +
                    c.mass_head_offset + g
                );
            };
            auto norm_index = [&](std::int64_t block, std::int64_t column) {
                return static_cast<std::size_t>(expected.norm_starts[1 + row] + block * c.draft_slots + column);
            };
            if (!c.weightless(request)) {
                for (std::int64_t block = first_block; block < last_block; block++) {
                    for (std::int64_t column = 0; column < (per_token ? count : 1); column++) {
                        expected.norm_kinds[norm_index(block, column)] = expected_mass::kind_type::value;
                        for (std::int64_t g = 0; g < c.group; g++) {
                            expected.mass_kinds[mass_index(block, column, g)] = expected_mass::kind_type::value;
                        }
                    }
                }
            }
            for (std::int64_t i = 0; i < count; i++) {
                const std::int64_t token = b.host_request_offsets[request] + i;
                const std::int64_t position = c.rope_positions[row][request] + i;
                const key_mask token_mask = mask(keys, kv_head, request, token, position);
                const auto [scores, attended] = attend(b, keys, token_mask, token, kv_head, position, scale);
                output[token].slice(0, kv_head * c.group, (kv_head + 1) * c.group).copy_(attended);
                if (c.weightless(request)) {
                    continue;
                }
                const double weight = weights[token].item<double>();
                const std::int64_t column = per_token ? i : 0;
                for (std::int64_t block = first_block; block < last_block; block++) {
                    std::vector<double> block_max(
                        static_cast<std::size_t>(c.group),
                        -std::numeric_limits<double>::infinity()
                    );
                    bool block_attended = false;
                    for (std::size_t key = 0; key < token_mask.size(); key++) {
                        if (token_mask[key] && keys.segment_blocks[key] == block) {
                            block_attended = true;
                            for (std::int64_t g = 0; g < c.group; g++) {
                                block_max[g] = std::max(block_max[g], scores[g][key].item<double>());
                            }
                        }
                    }
                    if (!block_attended) {
                        continue;
                    }
                    expected.norm[norm_index(block, column)] += weight;
                    for (std::int64_t g = 0; g < c.group; g++) {
                        expected.mass[mass_index(block, column, g)] += weight * block_max[g];
                    }
                }
            }
        }
    }
    return {output, expected};
}

mask_function causal_masks(const attention_case& c) {
    return [&c](const request_keys& keys, std::int64_t, std::size_t, std::int64_t, std::int64_t position) {
        return causal_mask(c, keys, position);
    };
}

void require_real_rows_close(const attention_batch& b, const at::Tensor& actual, const at::Tensor& expected) {
    const std::int64_t real_tokens = b.host_request_offsets.back();
    const double tol = tolerance(b.c.dtype);
    REQUIRE(actual.scalar_type() == b.c.dtype);
    REQUIRE((actual.sizes() == b.q.sizes()));
    REQUIRE(
        at::allclose(actual.slice(0, 0, real_tokens).cpu().to(at::kFloat), expected.slice(0, 0, real_tokens), tol, tol)
    );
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
    for (std::size_t i = 0; i < expected.mass.size(); i++) {
        const float actual = mass_values[static_cast<std::int64_t>(i)];
        if (expected.mass_kinds[i] == expected_mass::kind_type::untouched) {
            REQUIRE(actual == sentinel);
        } else if (expected.mass_kinds[i] == expected_mass::kind_type::value) {
            REQUIRE(
                std::abs(actual - expected.mass[i]) <=
                tol * static_cast<double>(max_column_tokens) + tol * std::abs(expected.mass[i])
            );
        }
    }
    for (std::size_t i = 0; i < expected.norm.size(); i++) {
        const float actual = norm_values[static_cast<std::int64_t>(i)];
        if (expected.norm_kinds[i] == expected_mass::kind_type::untouched) {
            REQUIRE(actual == sentinel);
        } else if (expected.norm_kinds[i] == expected_mass::kind_type::value) {
            REQUIRE(std::abs(actual - expected.norm[i]) <= 1e-5 * (1.0 + expected.norm[i]));
        }
    }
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

measured_attention run_gqa(const attention_batch& b, const expected_mass& layout) {
    const attention_case& c = b.c;
    measured_attention measured = make_measured(layout, cuda::attention::gqa_counters(b.row_blocks()));
    measured.output = cuda::attention::gqa(
        b.q,
        b.request_offsets,
        b.rope_rows(),
        b.weights,
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        layout.offsets().narrow(0, 1, c.rows()),
        c.page_size,
        b.key_offset(),
        b.value_offset(),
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
 * @brief Two KV heads over two query heads each, with a decode request, a request verifying drafts, a prefill chunk, a
 * request without input tokens and a slot past the real requests. The block lists differ per KV head, have gaps
 * between the RoPE positions of their blocks, and run past the end of their requests.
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
        {{40, 7, 3, 0, 0}, {24, 9, 3, 0, 0}},
        {
            {{0, 16, 32, 48}, {0, 16}, {0, 16, 40}, {0}},
            {{0, 20, 64}, {0, 30}, {0, 16, 36}, {}},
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

TEST_CASE("gqa returns bitwise equal outputs, mass and norms in two runs on the same batch") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(7);
    const attention_case c = mixed_case(at::kBFloat16);
    const attention_batch b(c);
    const expected_mass layout = make_expected_mass(b);
    const measured_attention first = run_gqa(b, layout);
    const measured_attention second = run_gqa(b, layout);
    const std::int64_t real_tokens = b.host_request_offsets.back();
    REQUIRE(at::equal(first.output.slice(0, 0, real_tokens), second.output.slice(0, 0, real_tokens)));
    REQUIRE(at::equal(first.mass, second.mass));
    REQUIRE(at::equal(first.norm, second.norm));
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
        b.rope_rows(),
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        c.page_size,
        b.key_offset(),
        b.value_offset(),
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
        {{50, 31, 5, 0}},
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
        b.rope_rows().select(0, 0),
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows().select(0, 0),
        c.page_size,
        c.kv_heads,
        b.key_offset(),
        b.value_offset(),
        c.rope.theta,
        c.rope.partial_rotary_factor,
        c.rope.llama3_scaling,
        scale_of(c),
        c.window
    );
}

}  // namespace

TEST_CASE("swa attends the keys in the window of each input token, with every KV head in one block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(9);
    for (std::int64_t window : {1, 5, 16, 17, 40}) {
        for (at::ScalarType dtype : {at::kBFloat16, at::kHalf}) {
            const attention_case c = window_case(dtype, window);
            const attention_batch b(c);
            const auto [expected_output, expected] = reference_attention(b, scale_of(c), causal_masks(c));
            require_real_rows_close(b, run_swa(b), expected_output);
        }
    }
}

namespace {

/*!
 * @brief x [rows, dim] rotated to position in the rotate_half convention with the frequencies of rope_parameters, with
 * cos and sin rounded to dtype, as qsa rotates the index queries and the key groups.
 */
at::Tensor index_rotate(
    const at::Tensor& x,
    std::int64_t position,
    double theta,
    double partial_rotary_factor,
    at::ScalarType dtype
) {
    const std::int64_t dim = x.size(1);
    const std::int64_t half = dim / 2;
    const auto rotated_pairs = static_cast<std::int64_t>(
        std::floor(partial_rotary_factor * static_cast<double>(dim) / 2.0)
    );
    at::Tensor rotated = x.clone();
    for (std::int64_t pair = 0; pair < rotated_pairs; pair++) {
        const double angle = static_cast<double>(position) *
            std::pow(theta, -2.0 * static_cast<double>(pair) / static_cast<double>(dim));
        const float cos_angle = at::scalar_tensor(std::cos(angle)).to(dtype).item<float>();
        const float sin_angle = at::scalar_tensor(std::sin(angle)).to(dtype).item<float>();
        const at::Tensor lo = x.select(1, pair);
        const at::Tensor hi = x.select(1, pair + half);
        rotated.select(1, pair).copy_(lo * cos_angle - hi * sin_angle);
        rotated.select(1, pair + half).copy_(hi * cos_angle + lo * sin_angle);
    }
    return rotated;
}

/*!
 * @brief The key group of index key block position in a request, with its score for one input token.
 */
struct scored_key_group {
    double score;
    std::int64_t first_position;
};

/*!
 * @brief The selection of qsa: the first positions of the key groups that the input token at position selects, for
 * kv_head and request.
 */
std::vector<std::int64_t> select_key_groups(
    const attention_batch& b,
    std::int64_t kv_head,
    std::size_t request,
    std::int64_t token,
    std::int64_t position
) {
    const attention_case& c = b.c;
    const index_case& index = *c.index;
    const at::Tensor queries = index_rotate(
        b.index_queries[token].cpu().to(at::kFloat),
        position,
        index.index_theta,
        index.index_partial_rotary_factor,
        c.dtype
    );
    std::vector<scored_key_group> complete;
    std::vector<std::int64_t> selected;
    for (const auto& [offset, start] : b.lists[static_cast<std::size_t>(c.rows() + kv_head)][request]) {
        const at::Tensor groups = b.key_groups(offset).cpu().to(at::kFloat);
        for (std::int64_t g = 0; g < groups.size(0); g++) {
            const std::int64_t first = start + g * index.ratio;
            if (first <= position && position < first + index.ratio) {
                selected.push_back(first);
            }
            if (first + index.ratio - 1 > position) {
                continue;
            }
            const at::Tensor key_group = index_rotate(
                groups[g].unsqueeze(0),
                first,
                index.index_theta,
                index.index_partial_rotary_factor,
                c.dtype
            );
            const double score = index.index_scale * at::relu(at::matmul(queries, key_group[0])).sum().item<double>();
            complete.push_back(scored_key_group{score, first});
        }
    }
    std::stable_sort(complete.begin(), complete.end(), [](const scored_key_group& a, const scored_key_group& z) {
        return a.score > z.score || (a.score == z.score && a.first_position < z.first_position);
    });
    const std::size_t taken = std::min(complete.size(), static_cast<std::size_t>(index.top_key_groups));
    for (std::size_t i = 0; i < taken; i++) {
        selected.push_back(complete[i].first_position);
    }
    return selected;
}

mask_function selection_masks(const attention_batch& b) {
    return [&b](
               const request_keys& keys,
               std::int64_t kv_head,
               std::size_t request,
               std::int64_t token,
               std::int64_t position
           ) {
        const std::vector<std::int64_t> selected = select_key_groups(b, kv_head, request, token, position);
        const std::int64_t ratio = b.c.index->ratio;
        key_mask mask;
        for (std::size_t key = 0; key < keys.positions.size(); key++) {
            const std::int64_t start = keys.block_starts[key];
            const std::int64_t first = start + (keys.positions[key] - start) / ratio * ratio;
            mask.push_back(
                keys.positions[key] <= position && std::find(selected.begin(), selected.end(), first) != selected.end()
            );
        }
        return mask;
    };
}

/*!
 * @brief The mixed batch of gqa with one index key row per KV head, a ratio of 4 and up to 3 complete key groups per
 * input token.
 */
attention_case qsa_case(at::ScalarType dtype, index_fill_type fill, std::int64_t top_key_groups) {
    attention_case c = mixed_case(dtype);
    c.index = index_case{4, 2, 32, top_key_groups, 10000.0, 0.0, 1.0, fill};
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
        {{45, 33, 60}},
        {{{0, 16, 32}, {0, 16, 32}, {0, 16, 32, 48}}},
        {},
        false,
        false,
        rope_parameters{10000.0, 1.0, std::nullopt},
        0,
        2,
        0,
        index_case{4, 2, 32, 2, 10000.0, 1.0, 1.0, index_fill_type::aligned_phases},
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
        b.rope_rows(),
        b.weights,
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        b.index_offset_rows(),
        layout.offsets().narrow(0, 1, c.rows()),
        c.page_size,
        b.key_offset(),
        b.value_offset(),
        b.key_group_offset(),
        index.ratio,
        index.top_key_groups,
        256,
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

TEST_CASE("qsa rotates the index queries to their positions and the key groups to their first positions") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(13);
    check_qsa(aligned_qsa_case(at::kBFloat16));
    check_qsa(aligned_qsa_case(at::kHalf));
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
    const measured_attention second = run_qsa(b, layout);
    const std::int64_t real_tokens = b.host_request_offsets.back();
    REQUIRE(at::equal(first.output.slice(0, 0, real_tokens), second.output.slice(0, 0, real_tokens)));
    REQUIRE(at::equal(first.mass, second.mass));
    REQUIRE(at::equal(first.norm, second.norm));
    const index_case& index = *c.index;
    const at::Tensor draft = cuda::attention::draft_qsa(
        b.q,
        b.index_queries,
        b.request_offsets,
        b.rope_rows(),
        b.sequence.block_ptrs,
        b.sequence.rope_positions,
        b.offset_rows(),
        b.index_offset_rows(),
        c.page_size,
        b.key_offset(),
        b.value_offset(),
        b.key_group_offset(),
        index.ratio,
        index.top_key_groups,
        256,
        c.rope.theta,
        c.rope.partial_rotary_factor,
        c.rope.llama3_scaling,
        scale_of(c),
        index.index_theta,
        index.index_partial_rotary_factor,
        index.index_scale
    );
    REQUIRE(at::equal(draft.slice(0, 0, real_tokens), first.output.slice(0, 0, real_tokens)));
}

namespace {

/*!
 * @brief Index key blocks of two rows for write_key_groups, each with index keys [page_size, index_head_dim] and key
 * groups [page_size / ratio, index_head_dim].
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
      block_starts{{{0, 16}, {8, 24}}, {{3, 19}, {0}}},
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
     * @brief Runs write_key_groups for requests with token_counts input tokens at rope_positions [rows][requests].
     */
    void write(
        const std::vector<std::int64_t>& token_counts,
        const std::vector<std::vector<std::int64_t>>& rope_positions
    ) const {
        cuda::attention::write_key_groups(
            int32_device(make_request_offsets(token_counts, max_running_requests)),
            int64_device_rows(rope_positions),
            this->sequence.block_ptrs,
            this->sequence.rope_positions,
            this->sequence.offsets.narrow(0, 1, 2),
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
    std::vector<std::vector<std::vector<std::int64_t>>> block_starts;  // [rows][requests][blocks]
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
 * key group of the rows still has the value it had in before.
 */
void require_key_groups(
    const key_group_batch& b,
    const std::vector<std::int64_t>& token_counts,
    const std::vector<std::vector<std::int64_t>>& rope_positions,
    const std::vector<at::Tensor>& before
) {
    const double tol = b.dtype == at::kBFloat16 ? 1e-2 : 2e-3;
    std::size_t block_index = 0;
    for (std::size_t row = 0; row < b.lists.size(); row++) {
        for (std::size_t request = 0; request < b.lists[row].size(); request++) {
            const std::int64_t count = request < token_counts.size() ? token_counts[request] : 0;
            const std::int64_t first = rope_positions[row][request];
            for (const auto& [offset, start] : b.lists[row][request]) {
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
        const std::vector<std::vector<std::int64_t>> rope_positions{{5, 23, 0}, {10, 3, 0}};
        const std::vector<at::Tensor> before = snapshot_key_groups(b);
        b.write(token_counts, rope_positions);
        require_key_groups(b, token_counts, rope_positions, before);
    }
}

TEST_CASE("write_key_groups computes a key group again when an input token writes its last position again") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(16);
    const key_group_batch b(at::kBFloat16);
    const std::vector<std::int64_t> first_counts{9, 1};
    const std::vector<std::vector<std::int64_t>> first_positions{{5, 23, 0}, {10, 3, 0}};
    b.write(first_counts, first_positions);
    const std::int64_t corrected_block = b.lists[0][0][0].first;
    b.index_keys(corrected_block)
        .slice(0, 8, 12)
        .copy_(at::randn({4, key_group_batch::index_head_dim}, at::device(device).dtype(at::kBFloat16)));
    const std::vector<std::int64_t> second_counts{3, 0};
    const std::vector<std::vector<std::int64_t>> second_positions{{9, 0, 0}, {14, 0, 0}};
    const std::vector<at::Tensor> before = snapshot_key_groups(b);
    b.write(second_counts, second_positions);
    require_key_groups(b, second_counts, second_positions, before);
}

}  // namespace pulsarlm::ops::testing
