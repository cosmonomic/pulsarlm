#pragma once

#include "pulsarlm/ops/cuda/dispatch.cuh"

#include <c10/core/ScalarType.h>

#include <type_traits>

namespace pulsarlm::ops::cuda::attn {

// CTA width of the combine kernel.
constexpr int cta_threads = 128;

// Call fn with the tensor-core kernels' (scalar_t, bf16) for a fp16 or bf16 dtype.
template <typename Fn> void dispatch_tensor_core_dtype(at::ScalarType dtype, Fn&& fn) {
    if (dtype == at::kBFloat16) {
        fn(std::type_identity<at::BFloat16>{}, std::true_type{});
    } else {
        fn(std::type_identity<at::Half>{}, std::false_type{});
    }
}

using supported_page_dims = cuda::dim_list<"page size", 16, 32>;
using supported_head_dims = cuda::dim_list<"head dim", 64, 128, 256, 512>;
using supported_index_head_dims = cuda::dim_list<"index head dim", 64, 128, 256, 512>;

}  // namespace pulsarlm::ops::cuda::attn
