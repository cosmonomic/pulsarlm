#pragma once

#include "pulsarlm/ops/block_fixtures.hpp"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace pulsarlm::ops::testing {

/*!
 * @brief A batch of a recurrent op: the input tokens and the history position of each request, the decode blocks of a
 * request and the page size.
 */
struct recurrent_case {
    std::vector<std::int64_t> token_counts;
    std::vector<std::int64_t> history_positions;  // [max_running_requests]
    std::int64_t padding_tokens;
    std::int64_t max_decode_tokens;
    std::int64_t page_size;

    std::size_t max_running_requests() const {
        return this->history_positions.size();
    }

    std::int64_t token_count(std::size_t request) const {
        return request < this->token_counts.size() ? this->token_counts[request] : 0;
    }

    std::int64_t total_tokens() const {
        std::int64_t tokens = this->padding_tokens;
        for (std::int64_t count : this->token_counts) {
            tokens += count;
        }
        return tokens;
    }

    /*!
     * @return The input tokens of request up to and including the last input token that ends a page, or 0 when no
     * input token of the request ends a page.
     */
    std::int64_t page_end_tokens(std::size_t request) const {
        const std::int64_t first = this->history_positions[request];
        const std::int64_t end = (first + this->token_count(request)) / this->page_size * this->page_size;
        return end > first ? end - first : 0;
    }

    /*!
     * @return The blocks of request in the row: the decode blocks, the head page end, and the page end that the input
     * tokens cross when they cross one.
     */
    std::int64_t block_count(std::size_t request) const {
        return this->max_decode_tokens + 1 + (this->page_end_tokens(request) > 0 ? 1 : 0);
    }
};

/*!
 * @brief A decode token in each request, two of them at the last position of a page, and one at history position 0.
 */
inline recurrent_case decode_case(std::int64_t max_decode_tokens) {
    return recurrent_case{{1, 1, 1, 1, 1}, {3, 15, 0, 31, 46}, 0, max_decode_tokens, 16};
}

/*!
 * @brief Requests of the step kernel and of the chunked kernel for 3 decode blocks in one batch, with requests at
 * history position 0, requests that cross one or two page ends, requests without input tokens and padding tokens.
 */
inline recurrent_case mixed_case() {
    return recurrent_case{{1, 3, 2, 0, 7, 40, 1, 4}, {15, 30, 0, 5, 13, 0, 47, 60, 9, 0}, 3, 3, 16};
}

/*!
 * @brief Prefill chunks only, one of them longer than a chunk of the chunked kernel and crossing several page ends.
 */
inline recurrent_case prefill_case() {
    return recurrent_case{{140, 5, 33}, {0, 13, 30}, 2, 1, 16};
}

/*!
 * @brief The blocks of a recurrent_case at scattered places of block memory, block_bytes each, with the content at
 * content_offset bytes in each block, and a row of sequence offsets that starts past the blocks of another layer.
 */
class recurrent_blocks {
  public:
    recurrent_blocks(const recurrent_case& c, std::int64_t block_bytes, std::int64_t content_offset)
    : c(c),
      block_bytes(block_bytes),
      content_offset(content_offset),
      places(make_places(c, block_bytes)),
      memory(static_cast<std::int64_t>(this->places.size() + 1) * block_bytes),
      lists(make_lists(c, this->places)),
      sequence(make_sequence_tensors(this->memory, this->lists, c.max_running_requests(), 3)),
      history_positions(int64_device(c.history_positions)),
      request_offsets(int32_device(make_request_offsets(c.token_counts, c.max_running_requests()))) {}

    /*!
     * @return The byte offset in memory of the content of block of request, counted from the first decode block.
     */
    std::int64_t content(std::size_t request, std::int64_t block) const {
        return this->lists[0][request][static_cast<std::size_t>(block)].first + this->content_offset;
    }

    at::Tensor sequence_offsets() const {
        return this->sequence.offsets.narrow(0, 1, 1);
    }

    const recurrent_case& c;
    std::int64_t block_bytes;
    std::int64_t content_offset;
    std::vector<std::int64_t> places;
    block_memory memory;
    block_lists lists;
    sequence_tensors sequence;
    at::Tensor history_positions;
    at::Tensor request_offsets;

  private:
    /*!
     * @return The byte offset of each block in the order of the requests, each a different block of memory in a
     * shuffled order and shifted by 16 bytes for an odd block.
     */
    static std::vector<std::int64_t> make_places(const recurrent_case& c, std::int64_t block_bytes) {
        std::int64_t blocks = 0;
        for (std::size_t request = 0; request < c.max_running_requests(); request++) {
            blocks += c.block_count(request);
        }
        std::int64_t stride = 7;
        while (std::gcd(stride, blocks) != 1) {
            stride += 2;
        }
        std::vector<std::int64_t> made;
        for (std::int64_t block = 0; block < blocks; block++) {
            const std::int64_t place = (block * stride + 3) % blocks;
            made.push_back(place * block_bytes + (block % 2) * 16);
        }
        return made;
    }

    static block_lists make_lists(const recurrent_case& c, const std::vector<std::int64_t>& places) {
        std::vector<std::vector<block_place>> requests;
        std::size_t next = 0;
        for (std::size_t request = 0; request < c.max_running_requests(); request++) {
            std::vector<block_place> blocks;
            for (std::int64_t block = 0; block < c.block_count(request); block++) {
                blocks.emplace_back(places[next++], 0);
            }
            requests.push_back(blocks);
        }
        return {requests};
    }
};

}  // namespace pulsarlm::ops::testing
