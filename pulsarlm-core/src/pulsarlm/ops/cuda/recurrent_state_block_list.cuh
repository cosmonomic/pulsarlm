#pragma once

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/search.cuh"

#include <ATen/core/Tensor.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

using recurrent_dtypes = dtype_list<"dtype", float, at::Half, at::BFloat16>;

}  // namespace pulsarlm::ops::cuda

namespace pulsarlm::ops::cuda::kernel {

/*!
 * @brief The input tokens and the blocks of the requests of a recurrent op.
 *
 * The input tokens of request r are [request_offsets[r], request_offsets[r + 1]), and the first of them has the history
 * position history_positions[r]. The blocks of request r start at block_ptrs[sequence_offsets[r]]: the
 * max_decode_tokens decode blocks, then the block of the head page end, and then the block of the page end that the
 * input tokens cross.
 */
struct recurrent_state_block_list {
    const std::int32_t* request_offsets;  // [requests + 1]
    const std::int64_t* history_positions;  // [requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    const std::int32_t* sequence_offsets;  // [requests + 1]
    int requests;
    int page_size;
    int max_decode_tokens;

    __device__ int first_token(int r) const {
        return this->request_offsets[r];
    }

    __device__ int token_count(int r) const {
        return this->request_offsets[r + 1] - this->request_offsets[r];
    }

    /*!
     * @return Whether the step kernel of the op runs request r, which has between 1 and max_decode_tokens input tokens.
     */
    __device__ bool stepped(int r) const {
        const int n = this->token_count(r);
        return n >= 1 && n <= this->max_decode_tokens;
    }

    /*!
     * @return Whether the chunked kernel of the op runs request r, which has more than max_decode_tokens input tokens.
     */
    __device__ bool chunked(int r) const {
        return this->token_count(r) > this->max_decode_tokens;
    }

    /*!
     * @return Whether request r starts from the zero state instead of the state in its last decode block.
     */
    __device__ bool starts_from_zero(int r) const {
        return this->history_positions[r] == 0;
    }

    /*!
     * @return The block at index among the blocks of request r, counted from the first decode block.
     */
    __device__ std::int64_t block(int r, int index) const {
        return this->block_ptrs[this->sequence_offsets[r] + index];
    }

    /*!
     * @return The last decode block of request r, which contains the state before the input tokens and receives the
     * state after the last input token.
     */
    __device__ std::int64_t last_decode_block(int r) const {
        return this->block(r, this->max_decode_tokens - 1);
    }

    /*!
     * @return The decode block that receives the state after input token t of request r with at most max_decode_tokens
     * input tokens.
     */
    __device__ std::int64_t token_decode_block(int r, int t) const {
        return this->block(r, this->max_decode_tokens - this->token_count(r) + t);
    }

    /*!
     * @return The block of the page end that the input tokens of request r cross.
     */
    __device__ std::int64_t page_end_block(int r) const {
        return this->block(r, this->max_decode_tokens + 1);
    }

    /*!
     * @return The input tokens of request r up to and including the last input token that ends a page, or 0 when no
     * input token of request r ends a page.
     */
    __device__ int page_end_tokens(int r) const {
        const std::int64_t first = this->history_positions[r];
        const std::int64_t end = (first + this->token_count(r)) / this->page_size * this->page_size;
        return end > first ? static_cast<int>(end - first) : 0;
    }

    /*!
     * @return The request of token, the largest r with request_offsets[r] at most token.
     * @pre requests is at least 1, and token is below request_offsets[requests].
     */
    __device__ int find_request(int token) const {
        return find_last_at_most(this->request_offsets, this->requests, token);
    }

    /*!
     * @return Whether token is an input token of a request, not a padding token.
     */
    __device__ bool real_token(int token) const {
        return token < this->request_offsets[this->requests];
    }
};

}  // namespace pulsarlm::ops::cuda::kernel

namespace pulsarlm::ops::cuda {

/*!
 * @brief Checks the tensors and the parameters of blocks for the recurrent op op, whose content lies at content_offset
 * bytes in a block.
 * @return The device form of blocks.
 */
inline kernel::recurrent_state_block_list check_recurrent_state_block_list(
    const char* op,
    const recurrent_state_block_list& blocks,
    std::int64_t content_offset
) {
    const at::Tensor& request_offsets = blocks.request_offsets;
    const at::Tensor& request_history_positions = blocks.request_history_positions;
    const at::Tensor& sequence_block_ptrs = blocks.sequence_block_ptrs;
    const at::Tensor& sequence_offsets = blocks.sequence_offsets;
    TORCH_CHECK(
        request_offsets.is_cuda() && request_history_positions.is_cuda() && sequence_block_ptrs.is_cuda() &&
            sequence_offsets.is_cuda(),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(op, {request_offsets, request_history_positions, sequence_block_ptrs, sequence_offsets});
    TORCH_CHECK(
        request_offsets.scalar_type() == at::kInt && request_offsets.dim() == 1 && request_offsets.is_contiguous() &&
            request_offsets.size(0) >= 1 && request_offsets.size(0) - 1 <= int32_max,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    TORCH_CHECK(
        request_history_positions.scalar_type() == at::kLong && request_history_positions.dim() == 1 &&
            request_history_positions.is_contiguous() && request_history_positions.size(0) == requests,
        op,
        ": request_history_positions must be contiguous int64 [max_running_requests]"
    );
    TORCH_CHECK(
        sequence_block_ptrs.scalar_type() == at::kLong && sequence_block_ptrs.dim() == 1 &&
            sequence_block_ptrs.is_contiguous(),
        op,
        ": sequence_block_ptrs must be contiguous int64 [sequence blocks]"
    );
    TORCH_CHECK(
        sequence_offsets.scalar_type() == at::kInt && sequence_offsets.dim() == 2 && sequence_offsets.is_contiguous() &&
            sequence_offsets.size(0) == 1 && sequence_offsets.size(1) == requests + 1,
        op,
        ": sequence_offsets must be contiguous int32 [1, max_running_requests + 1]"
    );
    TORCH_CHECK(
        blocks.page_size >= 1 && blocks.page_size <= int32_max && blocks.max_decode_tokens >= 1 &&
            blocks.max_decode_tokens <= int32_max && content_offset >= 0,
        op,
        ": page_size and max_decode_tokens must be positive and fit 32 bits, and the offset in a block must not be "
        "negative"
    );
    return kernel::recurrent_state_block_list{
        .request_offsets = request_offsets.data_ptr<std::int32_t>(),
        .history_positions = request_history_positions.data_ptr<std::int64_t>(),
        .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
        .sequence_offsets = sequence_offsets.data_ptr<std::int32_t>(),
        .requests = static_cast<int>(requests),
        .page_size = static_cast<int>(blocks.page_size),
        .max_decode_tokens = static_cast<int>(blocks.max_decode_tokens),
    };
}

}  // namespace pulsarlm::ops::cuda
