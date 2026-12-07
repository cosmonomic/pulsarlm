#include "pulsarlm/ops/cuda/block_writes.hpp"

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
    cuda::write_kvs(
        keys,
        values,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets,
        b.sequence.block_ptrs,
        c.page_size,
        key_offset,
        value_offset
    );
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
    cuda::write_keys(
        keys,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets,
        b.sequence.block_ptrs,
        c.page_size,
        key_offset
    );
    b.write_expected(keys, key_offset, false);
    b.require_expected();
}

TEST_CASE("write_index_keys writes the index key of each input token into its block of the index key layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t entry_bytes = 32 * 2;
    const std::int64_t index_key_offset = 32;
    const write_case c = one_row_case(index_key_offset + 4 * entry_bytes + 16);
    write_batch b(c);
    const at::Tensor index_keys = at::randn({c.total_tokens(), 32}, at::device(device).dtype(at::kHalf));
    cuda::write_index_keys(
        index_keys,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets.select(0, 0),
        b.sequence.block_ptrs,
        c.page_size,
        index_key_offset
    );
    b.write_expected(index_keys.unsqueeze(1), index_key_offset, false);
    b.require_expected();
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
    cuda::write_hidden_states(
        hidden_states,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets.select(0, 0),
        b.sequence.block_ptrs,
        c.page_size,
        offset
    );
    b.write_expected(hidden_states.unsqueeze(1), offset, true);
    b.require_expected();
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
    cuda::write_kvs(
        keys,
        keys,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets,
        b.sequence.block_ptrs,
        c.page_size,
        0,
        64
    );
    cuda::write_keys(keys, b.request_offsets, b.rope_positions, b.block_offsets, b.sequence.block_ptrs, c.page_size, 0);
    const at::Tensor rows = keys.select(1, 0).contiguous();
    cuda::write_index_keys(
        rows,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets.select(0, 0),
        b.sequence.block_ptrs,
        c.page_size,
        0
    );
    cuda::write_hidden_states(
        rows,
        b.request_offsets,
        b.rope_positions,
        b.block_offsets.select(0, 0),
        b.sequence.block_ptrs,
        c.page_size,
        0
    );
    b.require_expected();
}

}  // namespace pulsarlm::ops::testing
