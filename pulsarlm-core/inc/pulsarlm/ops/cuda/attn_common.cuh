#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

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
 * @brief The sizes that kernels are compiled for.
 */
template <int... values> struct size_list {
    template <typename fn_type>
    static void dispatch(const char* op, const char* name, std::int64_t value, fn_type&& fn) {
        const bool dispatched = ((value == values ? (fn(std::integral_constant<int, values>{}), true) : false) || ...);
        if (!dispatched) {
            std::string list;
            ((list += (list.empty() ? "" : ", ") + std::to_string(values)), ...);
            TORCH_CHECK(false, op, ": unsupported ", name, " ", value, " (supported: ", list, ")");
        }
    }
};

using supported_page_sizes = size_list<16, 32>;
using supported_head_dim_sizes = size_list<64, 128, 256, 512>;
using supported_index_head_dim_sizes = size_list<64, 128, 256, 512>;

/*!
 * @brief Calls fn with std::integral_constant<int, size> for the size of sizes_type that equals value.
 *
 * @param op The name of the op in the error message.
 * @param name The name of the size in the error message.
 * @throws c10::Error When no size of sizes_type equals value, with a message that lists the sizes.
 */
template <typename sizes_type, typename fn_type>
void dispatch(const char* op, const char* name, std::int64_t value, fn_type&& fn) {
    sizes_type::dispatch(op, name, value, std::forward<fn_type>(fn));
}

}  // namespace pulsarlm::ops::cuda::attn
