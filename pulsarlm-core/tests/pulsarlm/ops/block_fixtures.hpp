#pragma once

#include <ATen/ATen.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pulsarlm::ops::testing {

inline const at::Device device(at::kCUDA, 0);

/*!
 * @brief The bytes of a uint8 tensor at offset as a contiguous tensor of dtype and sizes, which shares the bytes.
 */
inline at::Tensor
view_bytes(const at::Tensor& bytes, std::int64_t offset, at::ScalarType dtype, at::IntArrayRef sizes) {
    std::int64_t numel = 1;
    for (std::int64_t size : sizes) {
        numel *= size;
    }
    const auto element_bytes = static_cast<std::int64_t>(c10::elementSize(dtype));
    return bytes.narrow(0, offset, numel * element_bytes).view(dtype).view(sizes);
}

/*!
 * @brief Device memory that a test splits into blocks at byte offsets that the test chooses.
 */
class block_memory {
  public:
    explicit block_memory(std::int64_t bytes)
    : storage(at::zeros({bytes}, at::device(device).dtype(at::kByte))) {}

    std::int64_t ptr(std::int64_t offset) const {
        return reinterpret_cast<std::int64_t>(this->storage.data_ptr<std::uint8_t>()) + offset;
    }

    at::Tensor bytes() const {
        return this->storage;
    }

    /*!
     * @brief The memory at offset as a contiguous tensor of dtype and sizes, which shares the memory.
     */
    at::Tensor view(std::int64_t offset, at::ScalarType dtype, at::IntArrayRef sizes) const {
        return view_bytes(this->storage, offset, dtype, sizes);
    }

  private:
    at::Tensor storage;
};

/*!
 * @brief One block of a request in a row: its byte offset in block_memory and the RoPE position of its first token.
 */
using block_place = std::pair<std::int64_t, std::int64_t>;

/*!
 * @brief The blocks of every row and request. A row can list fewer requests than max_running_requests, and the
 * requests past its list have no blocks.
 */
using block_lists = std::vector<std::vector<std::vector<block_place>>>;  // [rows][requests][blocks]

constexpr std::int64_t lead_blocks = 3;

/*!
 * @brief The sequence tensors of a batch whose first layout row belongs to another layer and contains lead_blocks
 * blocks of request 0, so that the rows under test start past position 0 of the flat tensors.
 */
struct sequence_tensors {
    at::Tensor block_ptrs;  // int64 [sequence blocks]
    at::Tensor rope_positions;  // int32 [sequence blocks]
    at::Tensor offsets;  // int32 [1 + rows, requests + 1]
    std::vector<std::vector<std::int64_t>> host_offsets;  // [1 + rows][requests + 1]

    at::Tensor rows(std::int64_t count) const {
        return this->offsets.narrow(0, 1, count);
    }
};

inline at::Tensor int64_device(const std::vector<std::int64_t>& values) {
    return at::tensor(values, at::dtype(at::kLong)).to(device);
}

inline at::Tensor int32_device(const std::vector<std::int64_t>& values) {
    return at::tensor(values, at::dtype(at::kLong)).to(at::kInt).to(device);
}

inline sequence_tensors make_sequence_tensors(
    const block_memory& memory,
    const block_lists& lists,
    std::size_t max_running_requests,
    std::int64_t lead_blocks
) {
    std::vector<std::int64_t> ptrs;
    std::vector<std::int64_t> positions;
    std::vector<std::vector<std::int64_t>> offsets;
    std::vector<std::int64_t> lead_row{0};
    for (std::int64_t block = 0; block < lead_blocks; block++) {
        ptrs.push_back(memory.ptr(0));
        positions.push_back(0);
    }
    for (std::size_t request = 0; request < max_running_requests; request++) {
        lead_row.push_back(lead_blocks);
    }
    offsets.push_back(lead_row);
    for (const auto& row : lists) {
        std::vector<std::int64_t> row_offsets{static_cast<std::int64_t>(ptrs.size())};
        for (std::size_t request = 0; request < max_running_requests; request++) {
            if (request < row.size()) {
                for (const auto& [offset, position] : row[request]) {
                    ptrs.push_back(memory.ptr(offset));
                    positions.push_back(position);
                }
            }
            row_offsets.push_back(static_cast<std::int64_t>(ptrs.size()));
        }
        offsets.push_back(row_offsets);
    }
    std::vector<at::Tensor> offset_rows;
    for (const auto& row : offsets) {
        offset_rows.push_back(at::tensor(row, at::dtype(at::kLong)));
    }
    return sequence_tensors{
        int64_device(ptrs),
        int32_device(positions),
        at::stack(offset_rows).to(at::kInt).to(device),
        offsets,
    };
}

/*!
 * @brief The request_block_offsets of count rows of lists from first_row on, int32 [count, max_running_requests].
 *
 * The entry of a row and a request with input tokens is the index in the sequence blocks of the block of the row that
 * starts at the page of the first RoPE position of the request. The entry of a request without input tokens is 0.
 * @throws std::logic_error When a request with input tokens has no block at that page in a row.
 */
inline at::Tensor make_request_block_offsets(
    const sequence_tensors& sequence,
    const block_lists& lists,
    std::size_t first_row,
    std::size_t count,
    const std::vector<std::int64_t>& token_counts,
    const std::vector<std::int64_t>& rope_positions,
    std::int64_t page_size
) {
    const std::size_t max_running_requests = sequence.host_offsets.front().size() - 1;
    std::vector<std::int64_t> offsets;
    for (std::size_t row = first_row; row < first_row + count; row++) {
        for (std::size_t request = 0; request < max_running_requests; request++) {
            const bool has_tokens = request < token_counts.size() && token_counts[request] > 0;
            if (!has_tokens) {
                offsets.push_back(0);
                continue;
            }
            const std::int64_t page_start = rope_positions[request] - rope_positions[request] % page_size;
            const std::vector<block_place>& blocks = lists[row][request];
            const auto found = std::find_if(blocks.begin(), blocks.end(), [&](const block_place& place) {
                return place.second == page_start;
            });
            if (found == blocks.end()) {
                throw std::logic_error("a request with input tokens has no block at the page of its first token");
            }
            offsets.push_back(sequence.host_offsets[1 + row][request] + (found - blocks.begin()));
        }
    }
    return at::tensor(offsets, at::dtype(at::kLong))
        .to(at::kInt)
        .view({static_cast<std::int64_t>(count), static_cast<std::int64_t>(max_running_requests)})
        .to(device);
}

/*!
 * @brief request_offsets for the given input token counts, padded with requests of 0 input tokens up to
 * max_running_requests.
 */
inline std::vector<std::int64_t>
make_request_offsets(const std::vector<std::int64_t>& token_counts, std::size_t max_running_requests) {
    std::vector<std::int64_t> offsets{0};
    for (std::size_t request = 0; request < max_running_requests; request++) {
        offsets.push_back(offsets.back() + (request < token_counts.size() ? token_counts[request] : 0));
    }
    return offsets;
}

}  // namespace pulsarlm::ops::testing
