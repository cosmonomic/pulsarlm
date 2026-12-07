#include "pulsarlm/ops/cuda/causal_conv.hpp"

#include "pulsarlm/ops/cuda/dependent_launch.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/device_math.cuh"
#include "pulsarlm/ops/cuda/dispatch.cuh"
#include "pulsarlm/ops/cuda/recurrent_requests.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <cassert>
#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace kernel {

constexpr int conv_threads = 256;
constexpr int max_conv_window = 16;

/*!
 * @brief The inputs of one launch of a convolution kernel. The input window of a request at window_offset in a block is
 * [channels, window], and the taps of the convolution lie dilation tokens apart.
 */
template <typename scalar_type> struct conv_params {
    const scalar_type* x;
    std::int64_t x_row_stride;
    const scalar_type* weight;  // [channels, kernel_size]
    recurrent_requests requests;
    std::int64_t window_offset;
    int channels;
    int kernel_size;
    int dilation;
    int window;
    scalar_type* out;  // [input tokens, channels]
};

/*!
 * @return The thread of a kernel with one thread per (item, channel), or -1 past the last item.
 */
__device__ __forceinline__ std::int64_t channel_thread(std::int64_t items, int channels) {
    const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    return thread < items * channels ? thread : -1;
}

/*!
 * @return The entries of channel of the input window in the tensor at window_offset in block.
 */
template <typename scalar_type>
__device__ __forceinline__ scalar_type*
window_entries(const conv_params<scalar_type>& p, std::int64_t block, int channel) {
    return reinterpret_cast<scalar_type*>(block + p.window_offset) + static_cast<std::int64_t>(channel) * p.window;
}

/*!
 * @brief Sets old to the entries of channel of the input window before the input tokens of request r, which are 0 when
 * the request starts from zero.
 */
template <typename scalar_type>
__device__ __forceinline__ void
load_window(const conv_params<scalar_type>& p, int r, int channel, scalar_type (&old)[max_conv_window]) {
    const bool zero = p.requests.starts_from_zero(r);
    const scalar_type* start = window_entries(p, p.requests.last_slot(r), channel);
    for (int j = 0; j < p.window; ++j) {
        old[j] = zero ? scalar_type(0) : start[j];
    }
}

/*!
 * @brief The input window of one channel of a request, followed by the inputs of the input tokens of the request. The
 * entries of the input window are 0 when zero_window holds, and old[j] otherwise.
 */
template <typename scalar_type> struct conv_inputs {
    const scalar_type* old;
    bool zero_window;
    const scalar_type* x;
    std::int64_t x_row_stride;
    int first_token;
    int channel;
    int window;

    /*!
     * @return Entry j of the input window after count input tokens.
     */
    __device__ scalar_type entry(int count, int j) const {
        const int index = count + j;
        return index < this->window
            ? (this->zero_window ? scalar_type(0) : this->old[index])
            : this
                  ->x[static_cast<std::int64_t>(this->first_token + index - this->window) * this->x_row_stride +
                      this->channel];
    }
};

/*!
 * @brief Writes the input window of one channel after count input tokens into the tensor at window_offset in block.
 */
template <typename scalar_type>
__device__ __forceinline__ void
store_window(const conv_params<scalar_type>& p, const conv_inputs<scalar_type>& inputs, int count, std::int64_t block) {
    scalar_type* destination = window_entries(p, block, inputs.channel);
    for (int j = 0; j < p.window; ++j) {
        destination[j] = inputs.entry(count, j);
    }
}

/*!
 * @return The output of channel for input token t of the request of inputs: the silu of the convolution, rounded to
 * scalar_type before the silu.
 */
template <typename scalar_type>
__device__ __forceinline__ scalar_type
convolve(const conv_params<scalar_type>& p, const conv_inputs<scalar_type>& inputs, int t) {
    const int history = (p.kernel_size - 1) * p.dilation;
    float sum = 0.0f;
    for (int j = 0; j < p.kernel_size; ++j) {
        sum += static_cast<float>(p.weight[inputs.channel * p.kernel_size + j]) *
            static_cast<float>(inputs.entry(t + 1, p.window - 1 - history + j * p.dilation));
    }
    return static_cast<scalar_type>(silu(rounded<scalar_type>(sum)));
}

/*!
 * @brief One thread per (request, channel) of the requests with between 1 and draft_slots input tokens: the outputs of
 * the input tokens one after another, the input window after each input token in its slot, and the input window at the
 * page end that the input tokens cross.
 */
template <typename scalar_type>
__global__ void __launch_bounds__(conv_threads) conv_step(const conv_params<scalar_type> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t thread = channel_thread(p.requests.requests, p.channels);
    if (thread < 0) {
        return;
    }
    const int r = static_cast<int>(thread / p.channels);
    const int channel = static_cast<int>(thread % p.channels);
    if (!p.requests.stepped(r)) {
        return;
    }
    scalar_type old[max_conv_window];
    load_window(p, r, channel, old);
    const conv_inputs<scalar_type> inputs{
        .old = old,
        .zero_window = false,
        .x = p.x,
        .x_row_stride = p.x_row_stride,
        .first_token = p.requests.first_token(r),
        .channel = channel,
        .window = p.window,
    };
    const int n = p.requests.token_count(r);
    for (int t = 0; t < n; ++t) {
        p.out[static_cast<std::int64_t>(inputs.first_token + t) * p.channels + channel] = convolve(p, inputs, t);
        store_window(p, inputs, t + 1, p.requests.token_slot(r, t));
    }
    const int page_end = p.requests.page_end_tokens(r);
    if (page_end > 0) {
        store_window(p, inputs, page_end, p.requests.page_end_block(r));
    }
}

/*!
 * @brief One thread per (input token, channel) of the requests with more than draft_slots input tokens: the output of
 * the input token. The kernel reads the input windows in the blocks and writes none.
 */
template <typename scalar_type>
__global__ void __launch_bounds__(conv_threads) conv_chunk(const conv_params<scalar_type> p, std::int64_t tokens) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t thread = channel_thread(tokens, p.channels);
    if (thread < 0) {
        return;
    }
    const int token = static_cast<int>(thread / p.channels);
    const int channel = static_cast<int>(thread % p.channels);
    if (!p.requests.real_token(token)) {
        return;
    }
    const int r = p.requests.find_request(token);
    if (!p.requests.chunked(r)) {
        return;
    }
    const conv_inputs<scalar_type> inputs{
        .old = window_entries(p, p.requests.last_slot(r), channel),
        .zero_window = p.requests.starts_from_zero(r),
        .x = p.x,
        .x_row_stride = p.x_row_stride,
        .first_token = p.requests.first_token(r),
        .channel = channel,
        .window = p.window,
    };
    p.out[static_cast<std::int64_t>(token) * p.channels + channel] = convolve(p, inputs, token - inputs.first_token);
}

/*!
 * @brief One thread per (request, channel) of the requests with more than draft_slots input tokens: the input window
 * after the last input token in the last slot, and the input window at the page end that the input tokens cross.
 */
template <typename scalar_type>
__global__ void __launch_bounds__(conv_threads) conv_chunk_windows(const conv_params<scalar_type> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const std::int64_t thread = channel_thread(p.requests.requests, p.channels);
    if (thread < 0) {
        return;
    }
    const int r = static_cast<int>(thread / p.channels);
    const int channel = static_cast<int>(thread % p.channels);
    if (!p.requests.chunked(r)) {
        return;
    }
    scalar_type old[max_conv_window];
    load_window(p, r, channel, old);
    const conv_inputs<scalar_type> inputs{
        .old = old,
        .zero_window = false,
        .x = p.x,
        .x_row_stride = p.x_row_stride,
        .first_token = p.requests.first_token(r),
        .channel = channel,
        .window = p.window,
    };
    const int page_end = p.requests.page_end_tokens(r);
    if (page_end > 0) {
        store_window(p, inputs, page_end, p.requests.page_end_block(r));
    }
    store_window(p, inputs, p.requests.token_count(r), p.requests.last_slot(r));
}

}  // namespace kernel

namespace {

void check_conv_inputs(const char* op, const at::Tensor& x, const at::Tensor& weight) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), op, ": all tensors must be CUDA tensors");
    check_on_current_device(op, {x, weight});
    TORCH_CHECK(
        x.dim() == 2 && x.stride(1) == 1 && x.size(0) <= int32_max && x.size(1) <= int32_max,
        op,
        ": x must be [input tokens, channels] with contiguous rows"
    );
    TORCH_CHECK(
        weight.scalar_type() == x.scalar_type() && weight.dim() == 3 && weight.size(0) == x.size(1) &&
            weight.size(1) == 1 && weight.size(2) >= 1 && weight.is_contiguous(),
        op,
        ": weight must be contiguous [channels, 1, kernel] in the dtype of x"
    );
}

}  // namespace

at::Tensor causal_conv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& request_offsets,
    const at::Tensor& request_history_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t window_offset,
    std::int64_t dilation
) {
    const char* op = "causal_conv";
    check_conv_inputs(op, x, weight);
    const kernel::recurrent_requests requests = check_recurrent_requests(
        op,
        request_offsets,
        request_history_positions,
        sequence_block_ptrs,
        sequence_offsets,
        page_size,
        draft_slots,
        window_offset
    );
    TORCH_CHECK(dilation >= 1 && dilation <= int32_max, op, ": dilation must be positive and fit 32 bits");
    const std::int64_t tokens = x.size(0);
    const std::int64_t channels = x.size(1);
    const std::int64_t kernel_size = weight.size(2);
    const std::int64_t window = (kernel_size - 1) * dilation;
    assert(window <= kernel::max_conv_window);
    at::Tensor out = at::empty({tokens, channels}, x.options());
    if (requests.requests == 0 || channels == 0) {
        return out;
    }
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dispatch<recurrent_dtypes>(op, {x.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        const kernel::conv_params<scalar_type> p{
            .x = x.const_data_ptr<scalar_type>(),
            .x_row_stride = x.stride(0),
            .weight = weight.const_data_ptr<scalar_type>(),
            .requests = requests,
            .window_offset = window_offset,
            .channels = static_cast<int>(channels),
            .kernel_size = static_cast<int>(kernel_size),
            .dilation = static_cast<int>(dilation),
            .window = static_cast<int>(window),
            .out = out.mutable_data_ptr<scalar_type>(),
        };
        const unsigned request_ctas = cta_count(requests.requests * channels, kernel::conv_threads);
        launch_dependent(kernel::conv_step<scalar_type>, request_ctas, kernel::conv_threads, 0, stream, p);
        if (tokens > 0) {
            launch_dependent(
                kernel::conv_chunk<scalar_type>,
                cta_count(tokens * channels, kernel::conv_threads),
                kernel::conv_threads,
                0,
                stream,
                p,
                tokens
            );
        }
        launch_dependent(kernel::conv_chunk_windows<scalar_type>, request_ctas, kernel::conv_threads, 0, stream, p);
    });
    return out;
}

}  // namespace pulsarlm::ops::cuda
