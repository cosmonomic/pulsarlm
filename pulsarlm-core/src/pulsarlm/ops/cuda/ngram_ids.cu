#include "pulsarlm/ops/cuda/ngram_ids.hpp"

#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/recurrent_state_block_list.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <cassert>
#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace kernel {

constexpr int ngram_threads = 256;

/*!
 * @brief The inputs of one launch of an n-gram id kernel. The token window of a request at window_offset in a block is
 * [ngram_size - 1].
 */
struct ngram_params {
    const std::int64_t* tokens;  // [input tokens]
    const std::int64_t* multipliers;  // [ngram_size]
    const std::int64_t* head_vocab_sizes;  // [ids]
    const std::int64_t* head_offsets;  // [ids]
    std::int64_t eos_token_id;
    recurrent_state_block_list blocks;
    std::int64_t window_offset;
    int ngram_size;
    int ids;
    std::int64_t* out;  // [input tokens, ids]
};

/*!
 * @return The entries of the token window at window_offset in block.
 */
__device__ __forceinline__ std::int64_t* window_entries(const ngram_params& p, std::int64_t block) {
    return reinterpret_cast<std::int64_t*>(block + p.window_offset);
}

/*!
 * @brief The token window of a request, followed by the input tokens of the request. The entries of the token window
 * are eos when eos_window holds, and old[j] otherwise.
 */
struct token_history {
    const std::int64_t* old;
    bool eos_window;
    std::int64_t eos;
    const std::int64_t* tokens;
    int first_token;
    int window;

    /*!
     * @return Entry index of the token window followed by the input tokens.
     */
    __device__ std::int64_t entry(int index) const {
        return index < this->window ? (this->eos_window ? this->eos : this->old[index])
                                    : this->tokens[this->first_token + index - this->window];
    }

    /*!
     * @return Context token k of input token t, which is eos when one of the k tokens before input token t is eos.
     */
    __device__ std::int64_t context_token(int t, int k) const {
        const int position = this->window + t;
        for (int j = 1; j <= k; ++j) {
            if (this->entry(position - j) == this->eos) {
                return this->eos;
            }
        }
        return this->entry(position - k);
    }
};

/*!
 * @return The token history of request r, which starts with the token window in the last decode block of the request.
 */
__device__ __forceinline__ token_history request_history(const ngram_params& p, int r) {
    return token_history{
        .old = window_entries(p, p.blocks.last_decode_block(r)),
        .eos_window = p.blocks.starts_from_zero(r),
        .eos = p.eos_token_id,
        .tokens = p.tokens,
        .first_token = p.blocks.first_token(r),
        .window = p.ngram_size - 1,
    };
}

/*!
 * @return The mix of order n of input token t of history, the XOR over k below n of context token k times multiplier
 * k, with the products wrapping modulo 2^64.
 */
__device__ __forceinline__ std::int64_t mix(const ngram_params& p, const token_history& history, int t, int n) {
    std::uint64_t mixed = 0;
    for (int k = 0; k < n; ++k) {
        mixed ^= static_cast<std::uint64_t>(history.context_token(t, k)) * static_cast<std::uint64_t>(p.multipliers[k]);
    }
    return static_cast<std::int64_t>(mixed);
}

/*!
 * @return The remainder of dividend divided by divisor, rounded towards negative infinity.
 * @pre divisor is positive.
 */
__device__ __forceinline__ std::int64_t floor_remainder(std::int64_t dividend, std::int64_t divisor) {
    const std::int64_t remainder = dividend % divisor;
    return remainder < 0 ? remainder + divisor : remainder;
}

/*!
 * @brief Writes the token window after count input tokens of history into the tensor at window_offset in block.
 */
__device__ __forceinline__ void
store_window(const ngram_params& p, const token_history& history, int count, std::int64_t block) {
    std::int64_t* destination = window_entries(p, block);
    for (int j = 0; j < history.window; ++j) {
        destination[j] = history.entry(count + j);
    }
}

/*!
 * @brief One thread per (input token, id): the id of the input token. The kernel reads the token windows in the blocks
 * and writes none.
 */
__global__ void __launch_bounds__(ngram_threads) ngram_token_ids(const ngram_params p, std::int64_t tokens) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= tokens * p.ids) {
        return;
    }
    const int token = static_cast<int>(thread / p.ids);
    const int id = static_cast<int>(thread % p.ids);
    if (!p.blocks.real_token(token)) {
        return;
    }
    const token_history history = request_history(p, p.blocks.find_request(token));
    const int order = id / (p.ids / (p.ngram_size - 1)) + 2;
    const std::int64_t mixed = mix(p, history, token - history.first_token, order);
    p.out[thread] = floor_remainder(mixed, p.head_vocab_sizes[id]) + p.head_offsets[id];
}

/*!
 * @brief One thread per request: the token windows of the request in its decode blocks and at the page end that the
 * input tokens cross.
 *
 * The last decode block contains the token window before the input tokens and receives the last token window of the
 * thread. Entry j of a token window after count input tokens reads entry count + j of the token window before the input
 * tokens, with count at least 1, and store_window writes the entries in increasing order. So the thread reads every
 * entry of the last decode block before the thread overwrites the entry.
 */
__global__ void __launch_bounds__(ngram_threads) ngram_windows(const ngram_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= p.blocks.requests) {
        return;
    }
    const int r = static_cast<int>(thread);
    const int n = p.blocks.token_count(r);
    if (n == 0) {
        return;
    }
    const token_history history = request_history(p, r);
    const int page_end = p.blocks.page_end_tokens(r);
    if (page_end > 0) {
        store_window(p, history, page_end, p.blocks.page_end_block(r));
    }
    if (p.blocks.stepped(r)) {
        for (int t = 0; t < n; ++t) {
            store_window(p, history, t + 1, p.blocks.token_decode_block(r, t));
        }
    } else {
        store_window(p, history, n, p.blocks.last_decode_block(r));
    }
}

}  // namespace kernel

namespace {

void check_int64_vector(const char* op, const at::Tensor& tensor, const char* message) {
    TORCH_CHECK(
        tensor.is_cuda() && tensor.scalar_type() == at::kLong && tensor.dim() == 1 && tensor.is_contiguous() &&
            tensor.size(0) <= int32_max,
        op,
        message
    );
}

}  // namespace

at::Tensor ngram_ids(
    const at::Tensor& tokens,
    const ngram_hash& hash,
    const recurrent_state_block_list& blocks,
    std::int64_t window_offset
) {
    const char* op = "ngram_ids";
    check_int64_vector(op, tokens, ": tokens must be contiguous int64 [input tokens] on CUDA");
    check_int64_vector(op, hash.multipliers, ": multipliers must be contiguous int64 [ngram_size] on CUDA");
    check_int64_vector(op, hash.head_vocab_sizes, ": head_vocab_sizes must be contiguous int64 [ids] on CUDA");
    check_int64_vector(op, hash.head_offsets, ": head_offsets must be contiguous int64 [ids] on CUDA");
    check_on_current_device(op, {tokens, hash.multipliers, hash.head_vocab_sizes, hash.head_offsets});
    TORCH_CHECK(hash.multipliers.size(0) >= 2, op, ": ngram_size must be at least 2");
    TORCH_CHECK(
        hash.head_offsets.size(0) == hash.head_vocab_sizes.size(0),
        op,
        ": head_offsets and head_vocab_sizes must have the same size"
    );
    const kernel::recurrent_state_block_list device_blocks = check_recurrent_state_block_list(
        op,
        blocks,
        window_offset
    );
    const std::int64_t token_count = tokens.size(0);
    const std::int64_t ngram_size = hash.multipliers.size(0);
    const std::int64_t ids = hash.head_vocab_sizes.size(0);
    assert(ids % (ngram_size - 1) == 0);
    at::Tensor out = at::empty({token_count, ids}, tokens.options());
    if (device_blocks.requests == 0) {
        return out;
    }
    const kernel::ngram_params p{
        .tokens = tokens.const_data_ptr<std::int64_t>(),
        .multipliers = hash.multipliers.const_data_ptr<std::int64_t>(),
        .head_vocab_sizes = hash.head_vocab_sizes.const_data_ptr<std::int64_t>(),
        .head_offsets = hash.head_offsets.const_data_ptr<std::int64_t>(),
        .eos_token_id = hash.eos_token_id,
        .blocks = device_blocks,
        .window_offset = window_offset,
        .ngram_size = static_cast<int>(ngram_size),
        .ids = static_cast<int>(ids),
        .out = out.mutable_data_ptr<std::int64_t>(),
    };
    if (token_count > 0 && ids > 0) {
        launch<&kernel::ngram_token_ids>(
            dependent,
            cta_count(token_count * ids, kernel::ngram_threads),
            kernel::ngram_threads,
            p,
            token_count
        );
    }
    launch<&kernel::ngram_windows>(
        dependent,
        cta_count(device_blocks.requests, kernel::ngram_threads),
        kernel::ngram_threads,
        p
    );
    return out;
}

}  // namespace pulsarlm::ops::cuda
