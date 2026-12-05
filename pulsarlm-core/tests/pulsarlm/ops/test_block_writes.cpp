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
 * @brief A batch of write_blocks with block lists per row and request, and a RoPE position per row and request.
 */
struct write_case {
    std::int64_t page_size;
    std::int64_t offset;
    std::int64_t block_bytes;
    std::vector<std::int64_t> token_counts;
    std::size_t max_running_requests;
    std::int64_t padding_tokens;
    std::vector<std::vector<std::int64_t>> rope_positions;  // [rows][max_running_requests]
    std::vector<std::vector<std::vector<std::int64_t>>> block_starts;  // [rows][requests][blocks]
};

block_lists make_block_lists(const write_case& c) {
    block_lists lists;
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
        lists.push_back(row_lists);
    }
    return lists;
}

std::int64_t memory_bytes(const write_case& c) {
    std::int64_t blocks = 1;
    for (const auto& row : c.block_starts) {
        for (const auto& starts : row) {
            blocks += static_cast<std::int64_t>(starts.size());
        }
    }
    return blocks * c.block_bytes;
}

/*!
 * @brief Writes source into memory as write_blocks defines it, with ATen copies of one entry each.
 */
void write_reference(
    const write_case& c,
    const block_lists& lists,
    const at::Tensor& source,
    const std::vector<std::int64_t>& request_offsets,
    block_memory& memory
) {
    const at::Tensor host_source = source.cpu();
    const std::int64_t entry_bytes = host_source[0][0].numel() * host_source.element_size();
    for (std::size_t row = 0; row < lists.size(); row++) {
        for (std::size_t request = 0; request < c.token_counts.size(); request++) {
            for (std::int64_t token = 0; token < c.token_counts[request]; token++) {
                const std::int64_t position = c.rope_positions[row][request] + token;
                for (const auto& [block_offset, start] : lists[row][request]) {
                    if (start <= position && position < start + c.page_size) {
                        const std::int64_t address = block_offset + c.offset + (position - start) * entry_bytes;
                        const at::Tensor entry = host_source[request_offsets[request] + token][row].contiguous();
                        memory.view(address, at::kByte, {entry_bytes})
                            .copy_(entry.view({-1}).view(at::kByte).to(device));
                    }
                }
            }
        }
    }
}

void check_write(const write_case& c, const at::Tensor& source) {
    const block_lists lists = make_block_lists(c);
    block_memory memory(memory_bytes(c));
    block_memory expected(memory_bytes(c));
    memory.bytes().fill_(7);
    expected.bytes().fill_(7);
    const sequence_tensors sequence = make_sequence_tensors(memory, lists, c.max_running_requests, 2);
    const std::vector<std::int64_t> request_offsets = make_request_offsets(c.token_counts, c.max_running_requests);
    const auto rows = static_cast<std::int64_t>(lists.size());
    cuda::write_blocks(
        source,
        int32_device(request_offsets),
        int64_device_rows(c.rope_positions),
        sequence.block_ptrs,
        sequence.rope_positions,
        sequence.rows(rows),
        c.page_size,
        c.offset
    );
    write_reference(c, lists, source, request_offsets, expected);
    REQUIRE(at::equal(memory.bytes().cpu(), expected.bytes().cpu()));
}

std::int64_t total_tokens(const write_case& c) {
    std::int64_t tokens = c.padding_tokens;
    for (std::int64_t count : c.token_counts) {
        tokens += count;
    }
    return tokens;
}

write_case two_row_case(std::int64_t offset, std::int64_t block_bytes) {
    return write_case{
        4,
        offset,
        block_bytes,
        {3, 0, 5},
        4,
        2,
        {{2, 0, 7, 0}, {11, 0, 0, 0}},
        {{{0, 4}, {}, {4, 8, 12}}, {{10, 20}, {}, {0, 4}}},
    };
}

}  // namespace

TEST_CASE("write_blocks writes each input token's entry into the block of each row that contains its RoPE position") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c = two_row_case(0, 64);
    const at::Tensor source = at::randn({total_tokens(c), 2, 4}, at::device(device).dtype(at::kFloat));
    check_write(c, source);
}

TEST_CASE("write_blocks writes at the byte offset of the tensor in the block, for entries of several dimensions") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c = two_row_case(48, 48 + 4 * 2 * 8 * 2);
    const at::Tensor source = at::randn({total_tokens(c), 2, 2, 8}, at::device(device).dtype(at::kBFloat16));
    check_write(c, source);
}

TEST_CASE("write_blocks writes one entry per input token into every row when the row dimension has the stride 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c = two_row_case(16, 16 + 4 * 16 * 2);
    const at::Tensor entries = at::randn({total_tokens(c), 16}, at::device(device).dtype(at::kHalf));
    const at::Tensor source = entries.unsqueeze(1).expand({total_tokens(c), 2, 16});
    REQUIRE(source.stride(1) == 0);
    check_write(c, source);
}

TEST_CASE("write_blocks writes nothing for padding tokens and for requests without input tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c{
        4,
        0,
        64,
        {0, 0},
        3,
        5,
        {{0, 0, 0}},
        {{{0}, {4}}},
    };
    const at::Tensor source = at::randn({total_tokens(c), 1, 4}, at::device(device).dtype(at::kFloat));
    check_write(c, source);
}

TEST_CASE("write_blocks finds the block by RoPE position across gaps between the blocks of a request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const write_case c{
        8,
        0,
        8 * 32,
        {12, 1},
        2,
        0,
        {{30, 3}, {5, 70}, {0, 9}},
        {{{0, 20, 28, 36, 44}, {0}}, {{0, 8, 16, 50}, {64, 72}}, {{0, 8, 16}, {8}}},
    };
    const at::Tensor source = at::randn({total_tokens(c), 3, 16}, at::device(device).dtype(at::kHalf));
    check_write(c, source);
}

}  // namespace pulsarlm::ops::testing
