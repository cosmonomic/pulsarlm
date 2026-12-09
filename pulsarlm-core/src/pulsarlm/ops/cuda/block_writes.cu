#include "pulsarlm/ops/cuda/block_writes.hpp"

#include "pulsarlm/ops/cuda/request_blocks.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/launch.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace kernel {

constexpr int block_write_threads = 128;

/*!
 * @brief The entries of the input tokens in each row of a source tensor: the entry of input token t in row d starts at
 * data + t × token_stride + d × row_stride and spans bytes bytes, all counted in bytes.
 */
struct entry_list {
    const std::uint8_t* data;
    std::int64_t token_stride;
    std::int64_t row_stride;
    std::int64_t bytes;
};

/*!
 * @brief The blocks that the input tokens go into: block_offsets[d × requests + r] is the index in block_ptrs of the
 * block of row d that contains the first input token of request r, and a block contains page_size positions.
 */
struct token_blocks {
    token_list tokens;
    const std::int32_t* block_offsets;  // [rows, requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    int rows;
    int page_size;
};

/*!
 * @brief The CTA copies the entry of token in row of entries to destination, 16 bytes per thread.
 */
__device__ __forceinline__ void copy_entry(std::uint8_t* destination, const entry_list& entries, int token, int row) {
    const std::uint8_t* entry = entries.data + token * entries.token_stride + row * entries.row_stride;
    for (std::int64_t byte = threadIdx.x * 16; byte < entries.bytes; byte += block_write_threads * 16) {
        *reinterpret_cast<uint4*>(destination + byte) = *reinterpret_cast<const uint4*>(entry + byte);
    }
}

/*!
 * @return The address of the entry at index in the tensor at offset bytes in block, for entries of entry_bytes bytes.
 */
__device__ __forceinline__ std::uint8_t*
entry_address(std::int64_t block, std::int64_t offset, int index, std::int64_t entry_bytes) {
    return reinterpret_cast<std::uint8_t*>(block + offset) + index * entry_bytes;
}

/*!
 * @return Whether token is an input token of a request, not a padding token.
 */
__device__ __forceinline__ bool real_token(const token_list& tokens, int token) {
    return token < tokens.offsets[tokens.requests];
}

struct write_kvs_params {
    entry_list keys;
    entry_list values;
    token_blocks blocks;
    std::int64_t key_offset;
    std::int64_t value_offset;
};

/*!
 * @brief One CTA per (input token, row) copies the key and the value of the input token into its block of the row.
 */
__global__ void __launch_bounds__(block_write_threads) write_kvs(const write_kvs_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x / p.blocks.rows;
    const int row = blockIdx.x % p.blocks.rows;
    if (!real_token(p.blocks.tokens, token)) {
        return;
    }
    std::int64_t block;
    int index;
    find_token_block(
        p.blocks.tokens,
        p.blocks.block_offsets + static_cast<std::int64_t>(row) * p.blocks.tokens.requests,
        p.blocks.block_ptrs,
        p.blocks.page_size,
        token,
        block,
        index
    );
    copy_entry(entry_address(block, p.key_offset, index, p.keys.bytes), p.keys, token, row);
    copy_entry(entry_address(block, p.value_offset, index, p.values.bytes), p.values, token, row);
}

struct write_keys_params {
    entry_list keys;
    token_blocks blocks;
    std::int64_t key_offset;
};

/*!
 * @brief One CTA per (input token, row) copies the key of the input token into its block of the row.
 */
__global__ void __launch_bounds__(block_write_threads) write_keys(const write_keys_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x / p.blocks.rows;
    const int row = blockIdx.x % p.blocks.rows;
    if (!real_token(p.blocks.tokens, token)) {
        return;
    }
    std::int64_t block;
    int index;
    find_token_block(
        p.blocks.tokens,
        p.blocks.block_offsets + static_cast<std::int64_t>(row) * p.blocks.tokens.requests,
        p.blocks.block_ptrs,
        p.blocks.page_size,
        token,
        block,
        index
    );
    copy_entry(entry_address(block, p.key_offset, index, p.keys.bytes), p.keys, token, row);
}

/*!
 * @brief The inputs of write_index_keys and write_hidden_states, which write one row.
 */
struct write_row_params {
    entry_list entries;
    token_blocks blocks;
    std::int64_t offset;
};

/*!
 * @brief One CTA per input token copies the index key of the input token into its block.
 */
__global__ void __launch_bounds__(block_write_threads) write_index_keys(const write_row_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x;
    if (!real_token(p.blocks.tokens, token)) {
        return;
    }
    std::int64_t block;
    int index;
    find_token_block(
        p.blocks.tokens,
        p.blocks.block_offsets,
        p.blocks.block_ptrs,
        p.blocks.page_size,
        token,
        block,
        index
    );
    copy_entry(entry_address(block, p.offset, index, p.entries.bytes), p.entries, token, 0);
}

/*!
 * @brief One CTA per input token copies the hidden state of an input token at the last position of a page into the
 * block of that page.
 */
__global__ void __launch_bounds__(block_write_threads) write_hidden_states(const write_row_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int token = blockIdx.x;
    if (!real_token(p.blocks.tokens, token)) {
        return;
    }
    std::int64_t block;
    int index;
    find_token_block(
        p.blocks.tokens,
        p.blocks.block_offsets,
        p.blocks.block_ptrs,
        p.blocks.page_size,
        token,
        block,
        index
    );
    if (index == p.blocks.page_size - 1) {
        copy_entry(reinterpret_cast<std::uint8_t*>(block + p.offset), p.entries, token, 0);
    }
}

struct read_hidden_states_params {
    const bool* reads;  // [requests]
    const std::int64_t* rope_positions;  // [requests]
    const std::int32_t* block_offsets;  // [requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    std::int64_t offset;
    std::int64_t bytes;
    std::uint8_t* hidden_states;  // [requests, bytes]
};

/*!
 * @brief CTA r copies the hidden state at offset bytes in the block before request_block_offsets[r] into row r of
 * hidden_states, 16 bytes per thread, and writes zeros for a request that does not read or that starts at position 0.
 */
__global__ void __launch_bounds__(block_write_threads) read_hidden_states(const read_hidden_states_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int request = blockIdx.x;
    std::uint8_t* destination = p.hidden_states + request * p.bytes;
    const bool copies = p.reads[request] && p.rope_positions[request] > 0;
    const std::uint8_t* source = copies
        ? reinterpret_cast<const std::uint8_t*>(p.block_ptrs[p.block_offsets[request] - 1] + p.offset)
        : nullptr;
    for (std::int64_t byte = threadIdx.x * 16; byte < p.bytes; byte += block_write_threads * 16) {
        *reinterpret_cast<uint4*>(destination + byte) = copies ? *reinterpret_cast<const uint4*>(source + byte)
                                                               : make_uint4(0, 0, 0, 0);
    }
}

/*!
 * @brief The inputs of one launch of write_key_groups, where block_offsets are the request_block_offsets of the index
 * key layout.
 */
struct write_key_groups_params {
    token_list tokens;
    const std::int32_t* block_offsets;  // [requests]
    const std::int64_t* block_ptrs;  // [sequence blocks]
    int page_size;
    int ratio;
    std::int64_t index_key_offset;
    std::int64_t key_group_offset;
    const float* norm_weight;  // [index_head_dim]
    float eps;
};

/*!
 * @brief Each CTA takes the input tokens blockIdx.x, blockIdx.x + gridDim.x, and so on, with one thread per index dim,
 * and writes the key group that the input token completes, when the input token is at the last position of a key
 * group.
 */
template <typename scalar_type> __global__ void write_key_groups(const write_key_groups_params p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float squares[];
    __shared__ float total;
    const int dim = blockDim.x;
    const int d = threadIdx.x;
    const int tokens = p.tokens.offsets[p.tokens.requests];
    for (int token = blockIdx.x; token < tokens; token += gridDim.x) {
        std::int64_t block;
        int index;
        find_token_block(p.tokens, p.block_offsets, p.block_ptrs, p.page_size, token, block, index);
        if ((index + 1) % p.ratio != 0) {
            continue;
        }
        const int group = index / p.ratio;
        const auto keys = reinterpret_cast<const scalar_type*>(block + p.index_key_offset) +
            static_cast<std::int64_t>(group) * p.ratio * dim;
        float sum = 0.0f;
        for (int k = 0; k < p.ratio; ++k) {
            sum += static_cast<float>(keys[static_cast<std::int64_t>(k) * dim + d]);
        }
        const float mean = static_cast<float>(static_cast<scalar_type>(sum / static_cast<float>(p.ratio)));
        squares[d] = mean * mean;
        __syncthreads();
        if (d == 0) {
            float accumulated = 0.0f;
            for (int i = 0; i < dim; ++i) {
                accumulated += squares[i];
            }
            total = accumulated;
        }
        __syncthreads();
        const float inv_rms = rsqrtf(total / static_cast<float>(dim) + p.eps);
        reinterpret_cast<scalar_type*>(
            block + p.key_group_offset
        )[static_cast<std::int64_t>(group) * dim + d] = static_cast<scalar_type>(mean * inv_rms * p.norm_weight[d]);
        __syncthreads();
    }
}

}  // namespace kernel

namespace {

/*!
 * @brief Checks that the entries source[t, d] of op over rows rows are contiguous and start at multiples of 16 bytes,
 * where source has a row dimension when rows is above 0.
 * @return The entries of source.
 */
kernel::entry_list check_entries(const char* op, const char* name, const at::Tensor& source, std::int64_t rows) {
    const std::int64_t entry_dim = rows > 0 ? 2 : 1;
    TORCH_CHECK(source.is_cuda(), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {source});
    TORCH_CHECK(
        source.dim() > entry_dim && (rows == 0 || source.size(1) == rows),
        op,
        ": ",
        name,
        rows > 0 ? " must be [input tokens, rows, ...]" : " must be [input tokens, dim]"
    );
    if (source.size(0) == 0) {
        return {};
    }
    const at::Tensor first_entry = rows > 0 ? source.select(0, 0).select(0, 0) : source.select(0, 0);
    const std::int64_t element_bytes = source.element_size();
    const std::int64_t row_stride = rows > 0 ? source.stride(1) * element_bytes : 0;
    TORCH_CHECK(
        first_entry.is_contiguous() && source.stride(0) * element_bytes % 16 == 0 && row_stride % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(source.data_ptr()) % 16 == 0,
        op,
        ": each entry of ",
        name,
        " must be contiguous and start at a multiple of 16 bytes"
    );
    const std::int64_t entry_bytes = first_entry.numel() * element_bytes;
    TORCH_CHECK(entry_bytes % 16 == 0, op, ": an entry of ", name, " must be a multiple of 16 bytes");
    return kernel::entry_list{
        .data = static_cast<const std::uint8_t*>(source.data_ptr()),
        .token_stride = source.stride(0) * element_bytes,
        .row_stride = row_stride,
        .bytes = entry_bytes,
    };
}

/*!
 * @brief Checks the request tensors of op and request_block_offsets, which is int32 [rows, max_running_requests] when
 * rows is above 0 and int32 [max_running_requests] when rows is 0.
 * @return The blocks of the input tokens.
 */
kernel::token_blocks check_token_blocks(
    const char* op,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t rows
) {
    TORCH_CHECK(
        request_offsets.is_cuda() && request_rope_positions.is_cuda() && request_block_offsets.is_cuda() &&
            sequence_block_ptrs.is_cuda(),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(op, {request_offsets, request_rope_positions, request_block_offsets, sequence_block_ptrs});
    TORCH_CHECK(
        request_offsets.scalar_type() == at::kInt && request_offsets.dim() == 1 && request_offsets.is_contiguous() &&
            request_offsets.size(0) >= 1 && request_offsets.size(0) - 1 <= int32_max,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    TORCH_CHECK(
        request_rope_positions.scalar_type() == at::kLong && request_rope_positions.dim() == 1 &&
            request_rope_positions.is_contiguous() && request_rope_positions.size(0) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [max_running_requests]"
    );
    const bool shaped = rows > 0 ? request_block_offsets.dim() == 2 && request_block_offsets.size(0) == rows &&
            request_block_offsets.size(1) == requests
                                 : request_block_offsets.dim() == 1 && request_block_offsets.size(0) == requests;
    TORCH_CHECK(
        request_block_offsets.scalar_type() == at::kInt && request_block_offsets.is_contiguous() && shaped,
        op,
        rows > 0 ? ": request_block_offsets must be contiguous int32 [rows, max_running_requests]"
                 : ": request_block_offsets must be contiguous int32 [max_running_requests]"
    );
    TORCH_CHECK(
        sequence_block_ptrs.scalar_type() == at::kLong && sequence_block_ptrs.dim() == 1 &&
            sequence_block_ptrs.is_contiguous(),
        op,
        ": sequence_block_ptrs must be contiguous int64 [sequence blocks]"
    );
    TORCH_CHECK(page_size >= 1 && page_size <= int32_max, op, ": page_size must be positive and fit 32 bits");
    return kernel::token_blocks{
        .tokens =
            {
                .offsets = request_offsets.data_ptr<std::int32_t>(),
                .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                .requests = static_cast<int>(requests),
            },
        .block_offsets = request_block_offsets.data_ptr<std::int32_t>(),
        .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
        .rows = static_cast<int>(rows > 0 ? rows : 1),
        .page_size = static_cast<int>(page_size),
    };
}

void check_offset(const char* op, std::int64_t offset) {
    TORCH_CHECK(offset >= 0, op, ": the offsets in a block must not be negative");
}

/*!
 * @return The CTAs of a launch with one CTA per input token and row, or 0 when the launch has nothing to write.
 */
int write_ctas(const char* op, std::int64_t tokens, std::int64_t rows, const kernel::token_blocks& blocks) {
    const std::int64_t ctas = tokens * rows;
    TORCH_CHECK(ctas <= int32_max, op, ": the input tokens times the rows must fit a 32-bit index");
    return blocks.tokens.requests == 0 ? 0 : static_cast<int>(ctas);
}

}  // namespace

void write_kvs(
    const at::Tensor& keys,
    const at::Tensor& values,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t key_offset,
    std::int64_t value_offset
) {
    const char* op = "write_kvs";
    const std::int64_t rows = keys.dim() >= 2 ? keys.size(1) : 0;
    TORCH_CHECK(rows >= 1, op, ": keys must be [input tokens, rows, ...] with at least one row");
    const kernel::entry_list key_entries = check_entries(op, "keys", keys, rows);
    const kernel::entry_list value_entries = check_entries(op, "values", values, rows);
    TORCH_CHECK(values.size(0) == keys.size(0), op, ": keys and values must have the same input tokens");
    const kernel::token_blocks blocks = check_token_blocks(
        op,
        request_offsets,
        request_rope_positions,
        request_block_offsets,
        sequence_block_ptrs,
        page_size,
        rows
    );
    check_offset(op, key_offset);
    check_offset(op, value_offset);
    const int ctas = write_ctas(op, keys.size(0), rows, blocks);
    if (ctas == 0) {
        return;
    }
    launch<&kernel::write_kvs>(
        dependent,
        ctas,
        kernel::block_write_threads,
        kernel::write_kvs_params{
            .keys = key_entries,
            .values = value_entries,
            .blocks = blocks,
            .key_offset = key_offset,
            .value_offset = value_offset,
        }
    );
}

void write_keys(
    const at::Tensor& keys,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t key_offset
) {
    const char* op = "write_keys";
    const std::int64_t rows = keys.dim() >= 2 ? keys.size(1) : 0;
    TORCH_CHECK(rows >= 1, op, ": keys must be [input tokens, rows, ...] with at least one row");
    const kernel::entry_list key_entries = check_entries(op, "keys", keys, rows);
    const kernel::token_blocks blocks = check_token_blocks(
        op,
        request_offsets,
        request_rope_positions,
        request_block_offsets,
        sequence_block_ptrs,
        page_size,
        rows
    );
    check_offset(op, key_offset);
    const int ctas = write_ctas(op, keys.size(0), rows, blocks);
    if (ctas == 0) {
        return;
    }
    launch<&kernel::write_keys>(
        dependent,
        ctas,
        kernel::block_write_threads,
        kernel::write_keys_params{
            .keys = key_entries,
            .blocks = blocks,
            .key_offset = key_offset,
        }
    );
}

void write_index_keys(
    const at::Tensor& index_keys,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t index_key_offset
) {
    const char* op = "write_index_keys";
    const kernel::entry_list entries = check_entries(op, "index_keys", index_keys, 0);
    const kernel::token_blocks blocks = check_token_blocks(
        op,
        request_offsets,
        request_rope_positions,
        request_block_offsets,
        sequence_block_ptrs,
        page_size,
        0
    );
    check_offset(op, index_key_offset);
    const int ctas = write_ctas(op, index_keys.size(0), 1, blocks);
    if (ctas == 0) {
        return;
    }
    launch<&kernel::write_index_keys>(
        dependent,
        ctas,
        kernel::block_write_threads,
        kernel::write_row_params{
            .entries = entries,
            .blocks = blocks,
            .offset = index_key_offset,
        }
    );
}

void write_hidden_states(
    const at::Tensor& hidden_states,
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t offset
) {
    const char* op = "write_hidden_states";
    const kernel::entry_list entries = check_entries(op, "hidden_states", hidden_states, 0);
    const kernel::token_blocks blocks = check_token_blocks(
        op,
        request_offsets,
        request_rope_positions,
        request_block_offsets,
        sequence_block_ptrs,
        page_size,
        0
    );
    check_offset(op, offset);
    const int ctas = write_ctas(op, hidden_states.size(0), 1, blocks);
    if (ctas == 0) {
        return;
    }
    launch<&kernel::write_hidden_states>(
        dependent,
        ctas,
        kernel::block_write_threads,
        kernel::write_row_params{
            .entries = entries,
            .blocks = blocks,
            .offset = offset,
        }
    );
}

at::Tensor read_hidden_states(
    const at::Tensor& reads,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t offset,
    std::int64_t hidden_dim,
    at::ScalarType dtype
) {
    const char* op = "read_hidden_states";
    TORCH_CHECK(
        on_cuda(reads) && on_cuda(request_rope_positions) && on_cuda(request_block_offsets) &&
            on_cuda(sequence_block_ptrs),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(op, {reads, request_rope_positions, request_block_offsets, sequence_block_ptrs});
    TORCH_CHECK(
        contiguous_of(reads, at::kBool, 1) && reads.size(0) <= int32_max,
        op,
        ": reads must be contiguous bool [max_running_requests]"
    );
    const std::int64_t requests = reads.size(0);
    TORCH_CHECK(
        contiguous_of(request_rope_positions, at::kLong, 1) && request_rope_positions.size(0) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(request_block_offsets, at::kInt, 1) && request_block_offsets.size(0) == requests,
        op,
        ": request_block_offsets must be contiguous int32 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1),
        op,
        ": sequence_block_ptrs must be contiguous int64 [sequence blocks]"
    );
    check_offset(op, offset);
    const std::int64_t bytes = hidden_dim * static_cast<std::int64_t>(c10::elementSize(dtype));
    TORCH_CHECK(hidden_dim >= 1 && bytes % 16 == 0, op, ": a hidden state must span a positive multiple of 16 bytes");
    at::Tensor hidden_states = at::empty({requests, hidden_dim}, reads.options().dtype(dtype));
    if (requests == 0) {
        return hidden_states;
    }
    launch<&kernel::read_hidden_states>(
        dependent,
        requests,
        kernel::block_write_threads,
        kernel::read_hidden_states_params{
            .reads = reads.data_ptr<bool>(),
            .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
            .block_offsets = request_block_offsets.data_ptr<std::int32_t>(),
            .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
            .offset = offset,
            .bytes = bytes,
            .hidden_states = static_cast<std::uint8_t*>(hidden_states.data_ptr()),
        }
    );
    return hidden_states;
}

void write_key_groups(
    const at::Tensor& request_offsets,
    const at::Tensor& request_rope_positions,
    const at::Tensor& request_block_offsets,
    const at::Tensor& sequence_block_ptrs,
    std::int64_t page_size,
    std::int64_t ratio,
    std::int64_t index_key_offset,
    std::int64_t key_group_offset,
    const at::Tensor& norm_weight,
    double eps,
    at::ScalarType dtype
) {
    const char* op = "write_key_groups";
    TORCH_CHECK(
        on_cuda(request_offsets) && on_cuda(request_rope_positions) && on_cuda(request_block_offsets) &&
            on_cuda(sequence_block_ptrs) && on_cuda(norm_weight),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(
        op,
        {request_offsets, request_rope_positions, request_block_offsets, sequence_block_ptrs, norm_weight}
    );
    TORCH_CHECK(
        contiguous_of(request_offsets, at::kInt, 1) && request_offsets.size(0) >= 1 &&
            request_offsets.size(0) - 1 <= int32_max,
        op,
        ": request_offsets must be contiguous int32 [max_running_requests + 1]"
    );
    const std::int64_t requests = request_offsets.size(0) - 1;
    TORCH_CHECK(
        contiguous_of(request_rope_positions, at::kLong, 1) && request_rope_positions.size(0) == requests,
        op,
        ": request_rope_positions must be contiguous int64 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(request_block_offsets, at::kInt, 1) && request_block_offsets.size(0) == requests,
        op,
        ": request_block_offsets must be contiguous int32 [max_running_requests]"
    );
    TORCH_CHECK(
        contiguous_of(sequence_block_ptrs, at::kLong, 1),
        op,
        ": sequence_block_ptrs must be contiguous int64 [sequence blocks]"
    );
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, op, ": dtype must be float16 or bfloat16");
    const std::int64_t dim = norm_weight.dim() == 1 ? norm_weight.size(0) : 0;
    TORCH_CHECK(
        contiguous_of(norm_weight, at::kFloat, 1) && dim >= 1 && dim <= 1024 && (dim & (dim - 1)) == 0,
        op,
        ": norm_weight must be contiguous fp32 [index_head_dim], a power of two up to 1024"
    );
    TORCH_CHECK(
        ratio >= 1 && page_size % ratio == 0 && page_size <= int32_max,
        op,
        ": ratio must divide page_size, and page_size must fit 32 bits"
    );
    TORCH_CHECK(index_key_offset >= 0 && key_group_offset >= 0, op, ": the offsets must not be negative");
    if (requests == 0) {
        return;
    }
    dispatch<reduced_floating_dtypes>(op, {dtype}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::write_key_groups<scalar_type>>(
            dependent,
            sm_count() * 8,
            cta_shape{.threads = static_cast<unsigned>(dim), .smem = static_cast<std::size_t>(dim) * sizeof(float)},
            kernel::write_key_groups_params{
                .tokens =
                    {
                        .offsets = request_offsets.data_ptr<std::int32_t>(),
                        .rope_positions = request_rope_positions.data_ptr<std::int64_t>(),
                        .requests = static_cast<int>(requests),
                    },
                .block_offsets = request_block_offsets.data_ptr<std::int32_t>(),
                .block_ptrs = sequence_block_ptrs.data_ptr<std::int64_t>(),
                .page_size = static_cast<int>(page_size),
                .ratio = static_cast<int>(ratio),
                .index_key_offset = index_key_offset,
                .key_group_offset = key_group_offset,
                .norm_weight = norm_weight.data_ptr<float>(),
                .eps = static_cast<float>(eps),
            }
        );
    });
}

}  // namespace pulsarlm::ops::cuda
