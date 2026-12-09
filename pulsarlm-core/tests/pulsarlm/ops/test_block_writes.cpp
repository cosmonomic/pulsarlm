#include "pulsarlm/model.hpp"
#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

/*!
 * @brief A batch of block writes with block lists per row and request, and one RoPE position per request.
 */
struct write_case {
    std::int64_t page_size;
    std::int64_t block_bytes;
    std::vector<std::int64_t> token_counts;
    std::size_t max_running_requests;
    std::int64_t padding_tokens;
    std::vector<std::int64_t> rope_positions;  // [max_running_requests]
    std::vector<std::vector<std::vector<std::int64_t>>> block_starts;  // [rows][requests][blocks]

    std::int64_t rows() const {
        return static_cast<std::int64_t>(this->block_starts.size());
    }

    std::int64_t total_tokens() const {
        std::int64_t tokens = this->padding_tokens;
        for (std::int64_t count : this->token_counts) {
            tokens += count;
        }
        return tokens;
    }
};

/*!
 * @brief The block memory, the sequence tensors and the request tensors of a write_case, where every byte of the
 * memory starts at 7.
 */
struct write_batch {
    explicit write_batch(const write_case& c)
    : c(c),
      memory(memory_bytes(c)),
      expected(memory_bytes(c)),
      lists(make_lists(c)),
      sequence(make_sequence_tensors(this->memory, this->lists, c.max_running_requests, 2)),
      host_request_offsets(make_request_offsets(c.token_counts, c.max_running_requests)),
      request_offsets(int32_device(this->host_request_offsets)),
      rope_positions(int64_device(c.rope_positions)),
      block_offsets(make_request_block_offsets(
          this->sequence,
          this->lists,
          0,
          this->lists.size(),
          c.token_counts,
          c.rope_positions,
          c.page_size
      )) {
        this->memory.bytes().fill_(7);
        this->expected.bytes().fill_(7);
    }

    cuda::token_list tokens() const {
        return cuda::token_list{
            .request_offsets = this->request_offsets,
            .request_rope_positions = this->rope_positions,
        };
    }

    /*!
     * @brief The blocks of every row.
     */
    cuda::written_block_list blocks() const {
        return cuda::written_block_list{
            .request_block_offsets = this->block_offsets,
            .sequence_block_ptrs = this->sequence.block_ptrs,
            .page_size = this->c.page_size,
        };
    }

    /*!
     * @brief The blocks of row 0, for the ops that write a single row.
     */
    cuda::written_block_list first_row_blocks() const {
        return cuda::written_block_list{
            .request_block_offsets = this->block_offsets.narrow(0, 0, 1),
            .sequence_block_ptrs = this->sequence.block_ptrs,
            .page_size = this->c.page_size,
        };
    }

    /*!
     * @brief Copies the entry of each input token of each row in source into expected at the block of the row that
     * contains the RoPE position of the input token, at offset bytes plus the index of the position in the block times
     * the bytes of an entry. Only the input tokens at the last position of a page write when page_ends is true, and
     * they write at offset bytes without the index.
     */
    void write_expected(const at::Tensor& source, std::int64_t offset, bool page_ends) {
        const at::Tensor host_source = source.cpu();
        const std::int64_t entry_bytes = host_source[0][0].numel() * host_source.element_size();
        for (std::size_t row = 0; row < this->lists.size(); row++) {
            for (std::size_t request = 0; request < this->c.token_counts.size(); request++) {
                for (std::int64_t token = 0; token < this->c.token_counts[request]; token++) {
                    const std::int64_t position = this->c.rope_positions[request] + token;
                    const std::int64_t index = position % this->c.page_size;
                    if (page_ends && index != this->c.page_size - 1) {
                        continue;
                    }
                    for (const auto& [block_offset, start] : this->lists[row][request]) {
                        if (start == position - index) {
                            const std::int64_t address = block_offset + offset + (page_ends ? 0 : index * entry_bytes);
                            const at::Tensor entry = host_source[this->host_request_offsets[request] + token][row]
                                                         .contiguous();
                            this->expected.view(address, at::kByte, {entry_bytes})
                                .copy_(entry.view({-1}).view(at::kByte).to(device));
                        }
                    }
                }
            }
        }
    }

    void require_expected() const {
        REQUIRE(at::equal(this->memory.bytes().cpu(), this->expected.bytes().cpu()));
    }

    const write_case& c;
    block_memory memory;
    block_memory expected;
    block_lists lists;
    sequence_tensors sequence;
    std::vector<std::int64_t> host_request_offsets;
    at::Tensor request_offsets;
    at::Tensor rope_positions;
    at::Tensor block_offsets;

  private:
    static std::int64_t memory_bytes(const write_case& c) {
        std::int64_t blocks = 1;
        for (const auto& row : c.block_starts) {
            for (const auto& starts : row) {
                blocks += static_cast<std::int64_t>(starts.size());
            }
        }
        return blocks * c.block_bytes;
    }

    static block_lists make_lists(const write_case& c) {
        block_lists made;
        std::int64_t next_offset = c.block_bytes;
        for (const auto& row : c.block_starts) {
            std::vector<std::vector<block_place>> row_lists;
            for (const auto& starts : row) {
                std::vector<block_place> blocks;
                for (std::int64_t start : starts) {
                    blocks.emplace_back(next_offset, start);
                    next_offset += c.block_bytes;
                }
                row_lists.push_back(blocks);
            }
            made.push_back(row_lists);
        }
        return made;
    }
};

/*!
 * @brief Two rows of four requests with a page size of 4. Request 0 starts in the middle of a page and spans three
 * pages, request 1 has no input tokens, request 2 starts at a page start and ends at a page end, and request 3 is past
 * the real requests. Row 1 lacks pages before the first input token that row 0 keeps, so the rows have different
 * request_block_offsets, and every list ends with a block after the last input token.
 */
write_case two_row_case(std::int64_t block_bytes) {
    return write_case{
        4,
        block_bytes,
        {7, 0, 8},
        4,
        2,
        {6, 0, 8, 0},
        {
            {{0, 4, 8, 12, 16}, {0}, {0, 4, 8, 12, 16}},
            {{4, 8, 12, 16}, {}, {8, 12, 16}},
        },
    };
}

/*!
 * @brief One row of three requests with a page size of 4: request 0 crosses two page ends from the middle of a page,
 * request 1 is a decode token at a page end, and request 2 has no input tokens. Holes and trailing blocks surround the
 * blocks of the input tokens.
 */
write_case one_row_case(std::int64_t block_bytes) {
    return write_case{
        4,
        block_bytes,
        {9, 1, 0},
        3,
        3,
        {2, 11, 0},
        {{{0, 4, 8, 12, 16}, {0, 8, 12}, {0}}},
    };
}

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
        const at::Tensor request_block_offsets = make_request_block_offsets(
            this->sequence,
            this->lists,
            0,
            1,
            token_counts,
            rope_positions,
            page_size
        );
        cuda::write_key_groups(
            cuda::token_list{
                .request_offsets = int32_device(make_request_offsets(token_counts, max_running_requests)),
                .request_rope_positions = int64_device(rope_positions),
            },
            cuda::written_block_list{
                .request_block_offsets = request_block_offsets.narrow(0, 0, 1),
                .sequence_block_ptrs = this->sequence.block_ptrs,
                .page_size = page_size,
            },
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
    // In fp32, the kernel and the reference add the keys and the squares in different orders and compute the rsqrt
    // differently. The difference of an element stays below 2e-6 of the element plus 1e-6, a fifth of the tolerance.
    const double tol = b.dtype == at::kBFloat16 ? 1e-2 : b.dtype == at::kHalf ? 2e-3 : 1e-5;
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

TEST_CASE("write_kvs writes the keys and the values at their offsets into the block of each row of each input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t entry_bytes = 2 * 8 * 2;
    const std::int64_t key_offset = 16;
    const std::int64_t value_offset = key_offset + 4 * entry_bytes + 32;
    const write_case c = two_row_case(value_offset + 4 * entry_bytes + 16);
    write_batch b(c);
    const at::Tensor keys = at::randn({c.total_tokens(), c.rows(), 2, 8}, at::device(device).dtype(at::kBFloat16));
    const at::Tensor values = at::randn({c.total_tokens(), c.rows(), 2, 8}, at::device(device).dtype(at::kBFloat16));
    cuda::write_kvs(keys, values, b.tokens(), b.blocks(), key_offset, value_offset);
    b.write_expected(keys, key_offset, false);
    b.write_expected(values, value_offset, false);
    b.require_expected();
}

TEST_CASE("write_keys writes only the keys into the block of each row of each input token") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t entry_bytes = 16 * 4;
    const std::int64_t key_offset = 48;
    const write_case c = two_row_case(key_offset + 4 * entry_bytes + 32);
    write_batch b(c);
    const at::Tensor keys = at::randn({c.total_tokens(), c.rows(), 16}, at::device(device).dtype(at::kFloat));
    cuda::write_keys(keys, b.tokens(), b.blocks(), key_offset);
    b.write_expected(keys, key_offset, false);
    b.require_expected();
}

TEST_CASE("write_index_keys writes the index key of each input token into its block of the index key layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    for (at::ScalarType dtype : {at::kHalf, at::kFloat}) {
        CAPTURE(dtype);
        const auto entry_bytes = static_cast<std::int64_t>(32 * c10::elementSize(dtype));
        const std::int64_t index_key_offset = 32;
        const write_case c = one_row_case(index_key_offset + 4 * entry_bytes + 16);
        write_batch b(c);
        const at::Tensor index_keys = at::randn({c.total_tokens(), 32}, at::device(device).dtype(dtype));
        cuda::write_index_keys(index_keys, b.tokens(), b.first_row_blocks(), index_key_offset);
        b.write_expected(index_keys.unsqueeze(1), index_key_offset, false);
        b.require_expected();
    }
}

TEST_CASE("write_hidden_states writes only the hidden states of the input tokens at the last position of a page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t entry_bytes = 64 * 2;
    const std::int64_t offset = 16;
    const write_case c = one_row_case(offset + entry_bytes + 16);
    write_batch b(c);
    const at::Tensor hidden_states = at::randn({c.total_tokens(), 64}, at::device(device).dtype(at::kBFloat16));
    cuda::write_hidden_states(hidden_states, b.tokens(), b.first_row_blocks(), offset);
    b.write_expected(hidden_states.unsqueeze(1), offset, true);
    b.require_expected();
}

TEST_CASE("read_hidden_states reads the hidden states that write_hidden_states wrote at the ends of pages") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t hidden_dim = 64;
    const std::int64_t offset = 16;
    const write_case c = one_row_case(offset + hidden_dim * 2 + 16);
    write_batch b(c);
    const at::Tensor hidden_states = at::randn({c.total_tokens(), hidden_dim}, at::device(device).dtype(at::kBFloat16));
    cuda::write_hidden_states(hidden_states, b.tokens(), b.first_row_blocks(), offset);
    const std::vector<std::int64_t> next_rope_positions{8, 12, 0};
    const at::Tensor next_block_offsets = make_request_block_offsets(
                                              b.sequence,
                                              b.lists,
                                              0,
                                              1,
                                              {1, 1, 1},
                                              next_rope_positions,
                                              c.page_size
    )
                                              .narrow(0, 0, 1);
    const at::Tensor read = cuda::read_hidden_states(
        at::ones({3}, at::device(device).dtype(at::kBool)),
        int64_device(next_rope_positions),
        next_block_offsets,
        b.sequence.block_ptrs,
        offset,
        hidden_dim,
        at::kBFloat16
    );
    const at::Tensor expected = at::stack({
        hidden_states[b.host_request_offsets[0] + 5],
        hidden_states[b.host_request_offsets[1]],
        at::zeros({hidden_dim}, hidden_states.options()),
    });
    REQUIRE(at::equal(read.cpu(), expected.cpu()));
}

TEST_CASE("the block writes write nothing for padding tokens and for requests without input tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c{
        4,
        128,
        {0, 0},
        3,
        5,
        {0, 0, 0},
        {{{0}, {4}}, {{0}, {}}},
    };
    write_batch b(c);
    const at::Tensor keys = at::randn({c.total_tokens(), c.rows(), 4}, at::device(device).dtype(at::kFloat));
    cuda::write_kvs(keys, keys, b.tokens(), b.blocks(), 0, 64);
    cuda::write_keys(keys, b.tokens(), b.blocks(), 0);
    const at::Tensor rows = keys.select(1, 0).contiguous();
    cuda::write_index_keys(rows, b.tokens(), b.first_row_blocks(), 0);
    cuda::write_hidden_states(rows, b.tokens(), b.first_row_blocks(), 0);
    b.require_expected();
}

TEST_CASE("write_key_groups writes the key groups whose last position an input token has, and no other key group") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(15);
    for (at::ScalarType dtype : {at::kBFloat16, at::kHalf, at::kFloat}) {
        CAPTURE(dtype);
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
