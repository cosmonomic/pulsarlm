#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <tuple>

namespace pulsarlm::ops::cuda {

// Marlin dequant-GEMMs: y [M, N] = x [M, K] @ dequant(W)^T in x's dtype (fp16 or bf16), over weights repacked once
// into an opaque layout. w_deq[n, k] = w[n, k] * weight_scale[n / block_n, k / group_size]; group_size is a multiple
// of 16 dividing K. The repacks return (weight_marlin, scale_marlin), which the GEMM takes with the same N, block_n
// and group_size.
//   repack_int4_marlin: weight_packed int32 [N, K/8], 8 signed int4 per int32 along K, least significant first.
//   repack_fp8_marlin:  weight float8_e4m3fn [N, K]; the NaN codes are not supported.
//   weight_scale [ceil(N / block_n), K / group_size], upcast to fp32.
std::tuple<at::Tensor, at::Tensor> repack_int4_marlin(
    const at::Tensor& weight_packed,
    const at::Tensor& weight_scale,
    int64_t block_n,
    int64_t group_size
);

std::tuple<at::Tensor, at::Tensor>
repack_fp8_marlin(const at::Tensor& weight, const at::Tensor& weight_scale, int64_t block_n, int64_t group_size);

at::Tensor gemm_int4_marlin(
    const at::Tensor& x,
    const at::Tensor& weight_marlin,
    const at::Tensor& scale_marlin,
    int64_t n,
    int64_t block_n,
    int64_t group_size
);

at::Tensor gemm_fp8_marlin(
    const at::Tensor& x,
    const at::Tensor& weight_marlin,
    const at::Tensor& scale_marlin,
    int64_t n,
    int64_t block_n,
    int64_t group_size
);

}  // namespace pulsarlm::ops::cuda
