#pragma once

#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <cstddef>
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
 * @brief The name of a dim, as a string literal that a template argument can carry.
 */
template <std::size_t size> struct dim_name {
    char text[size];

    constexpr dim_name(const char (&literal)[size]) {
        for (std::size_t i = 0; i < size; ++i) {
            this->text[i] = literal[i];
        }
    }
};

/*!
 * @brief The sizes of the dim name that kernels are compiled for.
 */
template <dim_name name_value, int... values> struct dim_list {
    static constexpr const char* name = name_value.text;

    /*!
     * @return Whether value is one of values. When it is, calls fn with std::integral_constant<int, value>.
     */
    template <typename fn_type> static bool select(std::int64_t value, fn_type&& fn) {
        return ((value == values ? (fn(std::integral_constant<int, values>{}), true) : false) || ...);
    }

    static std::string sizes() {
        std::string text;
        ((text += (text.empty() ? "" : ", ") + std::to_string(values)), ...);
        return text;
    }
};

using supported_page_sizes = dim_list<"page size", 16, 32>;
using supported_head_dims = dim_list<"head dim", 64, 128, 256, 512>;
using supported_index_head_dims = dim_list<"index head dim", 64, 128, 256, 512>;

/*!
 * @brief Calls fn with one std::integral_constant<int, size> per dim_type, in order, where the size of each dim_type
 * equals the value of that dim in values.
 *
 * @param op The name of the op in the error message.
 * @throws c10::Error When a value is not a size of its dim_type, with a message that names the dim and lists its sizes.
 */
template <typename first_dim_type, typename... dim_types, typename fn_type>
void dispatch(const char* op, const std::array<std::int64_t, 1 + sizeof...(dim_types)>& values, fn_type&& fn) {
    const bool dispatched = first_dim_type::select(values[0], [&](auto first) {
        if constexpr (sizeof...(dim_types) == 0) {
            fn(first);
        } else {
            std::array<std::int64_t, sizeof...(dim_types)> rest;
            std::copy(values.begin() + 1, values.end(), rest.begin());
            dispatch<dim_types...>(op, rest, [&](auto... others) { fn(first, others...); });
        }
    });
    TORCH_CHECK(
        dispatched,
        op,
        ": unsupported ",
        first_dim_type::name,
        " ",
        values[0],
        " (supported: ",
        first_dim_type::sizes(),
        ")"
    );
}

}  // namespace pulsarlm::ops::cuda::attn
