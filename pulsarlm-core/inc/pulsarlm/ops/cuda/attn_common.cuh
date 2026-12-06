#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <string>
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

/*!
 * @brief Calls fn with std::integral_constant<int, size> for the size of sizes that equals value, where sizes are the
 * sizes that the kernels of the caller are compiled for.
 *
 * @param op The name of the op in the error message.
 * @param name The name of the size in the error message.
 * @throws c10::Error When no size of sizes equals value, with a message that lists the sizes.
 */
template <int... sizes, typename fn_type>
void dispatch_size(const char* op, const char* name, std::int64_t value, fn_type&& fn) {
    const bool dispatched = ((value == sizes ? (fn(std::integral_constant<int, sizes>{}), true) : false) || ...);
    if (!dispatched) {
        std::string list;
        ((list += (list.empty() ? "" : ", ") + std::to_string(sizes)), ...);
        TORCH_CHECK(false, op, ": unsupported ", name, " ", value, " (supported: ", list, ")");
    }
}

}  // namespace pulsarlm::ops::cuda::attn
