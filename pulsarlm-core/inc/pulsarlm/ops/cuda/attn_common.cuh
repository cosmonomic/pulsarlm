#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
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

// Call fn with the compile-time page_size tag matching the runtime page_size.
template <typename Fn> void dispatch_page_size(const char* op, int64_t page_size, Fn&& fn) {
    if (page_size == 16) {
        fn(std::integral_constant<int, 16>{});
    } else if (page_size == 32) {
        fn(std::integral_constant<int, 32>{});
    } else {
        TORCH_CHECK(false, op, ": unsupported page_size ", page_size, " (compiled for 16 and 32)");
    }
}

// Call fn with the compile-time (page_size, head_dim) tags matching the runtime
// values. The tensor-core kernels exist only for these pairs, so an unsupported
// one is rejected rather than silently computed under the wrong geometry.
template <typename Fn> void dispatch_page_head(const char* op, int64_t page_size, int64_t head_dim, Fn&& fn) {
    dispatch_page_size(op, page_size, [&](auto page_tag) {
        if (head_dim == 64) {
            fn(page_tag, std::integral_constant<int, 64>{});
        } else if (head_dim == 128) {
            fn(page_tag, std::integral_constant<int, 128>{});
        } else if (head_dim == 256) {
            fn(page_tag, std::integral_constant<int, 256>{});
        } else if (head_dim == 512) {
            fn(page_tag, std::integral_constant<int, 512>{});
        } else {
            TORCH_CHECK(
                false,
                op,
                ": unsupported head_dim ",
                head_dim,
                " (tensor-core path compiled for 64, 128, 256 and 512)"
            );
        }
    });
}

}  // namespace pulsarlm::ops::cuda::attn
