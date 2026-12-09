#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/device_math.cuh"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/gating.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace pulsarlm::ops::cuda {
namespace {

constexpr int cta_threads = 256;

}  // namespace

namespace kernel {

// One thread per element of x: x plus sigmoid(the row's gate logit) times y, each operation rounded as ATen rounds it.
template <typename scalar_type>
__global__ void sigmoid_gated_add(
    const scalar_type* __restrict__ x,
    const scalar_type* __restrict__ gate_logits,
    int64_t gate_row_stride,
    const scalar_type* __restrict__ y,
    scalar_type* __restrict__ out,
    int64_t elements,
    int64_t columns
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const float gate = rounded_sigmoid<scalar_type>(static_cast<float>(gate_logits[index / columns * gate_row_stride]));
    const float gated = rounded<scalar_type>(__fmul_rn(gate, static_cast<float>(y[index])));
    out[index] = static_cast<scalar_type>(static_cast<float>(x[index]) + gated);
}

// One thread per element of y [rows, middle, columns]: y times sigmoid(the gate logit at its position), rounded as ATen
// rounds them.
template <typename scalar_type>
__global__ void sigmoid_gated(
    const scalar_type* __restrict__ y,
    const scalar_type* __restrict__ gate_logits,
    int64_t gate_row_stride,
    int64_t gate_middle_stride,
    scalar_type* __restrict__ out,
    int64_t elements,
    int64_t middle,
    int64_t columns
) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const int64_t column = index % columns;
    const int64_t position = index / columns;
    const int64_t gate_index = position / middle * gate_row_stride + position % middle * gate_middle_stride + column;
    out[index] = static_cast<scalar_type>(__fmul_rn(
        static_cast<float>(y[index]),
        rounded_sigmoid<scalar_type>(static_cast<float>(gate_logits[gate_index]))
    ));
}

// One thread per output element: the activation of the gate half, rounded, times the up half, rounded.
template <typename scalar_type, float (*activation_function)(float)>
__global__ void gated_mul(const scalar_type* __restrict__ x, scalar_type* __restrict__ y, int64_t tokens, int64_t n) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= tokens * n) {
        return;
    }
    const int64_t token = index / n;
    const int64_t i = index % n;
    const float gate = static_cast<float>(x[token * 2 * n + i]);
    const float activated = rounded<scalar_type>(activation_function(gate));
    y[index] = static_cast<scalar_type>(__fmul_rn(activated, static_cast<float>(x[token * 2 * n + n + i])));
}

}  // namespace kernel

at::Tensor sigmoid_gated_add(const at::Tensor& x, const at::Tensor& gate_logits, const at::Tensor& y) {
    check_on_current_device("sigmoid_gated_add", {x, gate_logits, y});
    TORCH_CHECK(
        x.is_cuda() && x.dim() == 2 && x.is_contiguous() && y.sizes() == x.sizes() && y.is_contiguous() &&
            y.scalar_type() == x.scalar_type(),
        "sigmoid_gated_add: x and y must be contiguous CUDA [rows, columns] of one dtype"
    );
    TORCH_CHECK(
        gate_logits.dim() == 2 && gate_logits.size(0) == x.size(0) && gate_logits.size(1) == 1 &&
            gate_logits.scalar_type() == x.scalar_type() && gate_logits.device() == x.device(),
        "sigmoid_gated_add: gate_logits must be [rows, 1] in x's dtype on x's device"
    );
    at::Tensor out = at::empty_like(x);
    if (x.numel() == 0) {
        return out;
    }
    dispatch<floating_dtypes>("sigmoid_gated_add", {x.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::sigmoid_gated_add<scalar_type>>(
            dependent,
            cta_count(x.numel(), cta_threads),
            cta_threads,
            x.const_data_ptr<scalar_type>(),
            gate_logits.const_data_ptr<scalar_type>(),
            gate_logits.stride(0),
            y.const_data_ptr<scalar_type>(),
            out.mutable_data_ptr<scalar_type>(),
            x.numel(),
            x.size(1)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return out;
}

at::Tensor sigmoid_gated(const at::Tensor& y, const at::Tensor& gate_logits) {
    check_on_current_device("sigmoid_gated", {y, gate_logits});
    TORCH_CHECK(
        y.is_cuda() && (y.dim() == 2 || y.dim() == 3) && y.is_contiguous(),
        "sigmoid_gated: y must be contiguous CUDA [rows, columns] or [rows, middle, columns]"
    );
    TORCH_CHECK(
        gate_logits.sizes() == y.sizes() && gate_logits.stride(-1) == 1 &&
            gate_logits.scalar_type() == y.scalar_type() && gate_logits.device() == y.device(),
        "sigmoid_gated: gate_logits must be shaped as y in its dtype, its last axis contiguous"
    );
    at::Tensor out = at::empty_like(y);
    if (y.numel() == 0) {
        return out;
    }
    const int64_t middle = y.dim() == 3 ? y.size(1) : 1;
    const int64_t middle_stride = y.dim() == 3 ? gate_logits.stride(1) : 0;
    dispatch<floating_dtypes>("sigmoid_gated", {y.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::sigmoid_gated<scalar_type>>(
            dependent,
            cta_count(y.numel(), cta_threads),
            cta_threads,
            y.const_data_ptr<scalar_type>(),
            gate_logits.const_data_ptr<scalar_type>(),
            gate_logits.stride(0),
            middle_stride,
            out.mutable_data_ptr<scalar_type>(),
            y.numel(),
            middle,
            y.size(-1)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return out;
}

namespace {

template <float (*activation_function)(float)> at::Tensor launch_gated_mul(const at::Tensor& x) {
    const char* name = "gated_mul";
    check_on_current_device(name, {x});
    TORCH_CHECK(
        x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.size(1) % 2 == 0,
        name,
        ": x must be contiguous CUDA [tokens, 2 * n]"
    );
    const int64_t tokens = x.size(0);
    const int64_t n = x.size(1) / 2;
    at::Tensor y = at::empty({tokens, n}, x.options());
    if (y.numel() == 0) {
        return y;
    }
    dispatch<floating_dtypes>(name, {x.scalar_type()}, [&](auto dtype) {
        using scalar_type = typename decltype(dtype)::type;
        launch<&kernel::gated_mul<scalar_type, activation_function>>(
            dependent,
            cta_count(y.numel(), cta_threads),
            cta_threads,
            x.const_data_ptr<scalar_type>(),
            y.mutable_data_ptr<scalar_type>(),
            tokens,
            n
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return y;
}

}  // namespace

template <> at::Tensor gated_mul<activation::silu>(const at::Tensor& x) {
    return launch_gated_mul<kernel::silu>(x);
}

template <> at::Tensor gated_mul<activation::gelu_tanh>(const at::Tensor& x) {
    return launch_gated_mul<kernel::gelu_tanh>(x);
}

}  // namespace pulsarlm::ops::cuda
