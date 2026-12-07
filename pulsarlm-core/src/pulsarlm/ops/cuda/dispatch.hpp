#pragma once

#include <c10/core/ScalarType.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace pulsarlm::ops::cuda {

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
    using value_type = std::int64_t;

    static constexpr const char* name = name_value.text;

    /*!
     * @return Whether value is one of values. When it is, calls fn with std::integral_constant<int, value>.
     */
    template <typename fn_type> static bool select(std::int64_t value, fn_type&& fn) {
        return ((value == values ? (fn(std::integral_constant<int, values>{}), true) : false) || ...);
    }

    static std::string choices() {
        std::string text;
        ((text += (text.empty() ? "" : ", ") + std::to_string(values)), ...);
        return text;
    }
};

/*!
 * @brief The element types of the dim name that kernels are compiled for.
 */
template <dim_name name_value, typename... types> struct dtype_list {
    using value_type = at::ScalarType;

    static constexpr const char* name = name_value.text;

    /*!
     * @return Whether value is the scalar type of one of types. When it is, calls fn with std::type_identity of that
     * type.
     */
    template <typename fn_type> static bool select(at::ScalarType value, fn_type&& fn) {
        return (
            (value == c10::CppTypeToScalarType<types>::value ? (fn(std::type_identity<types>{}), true) : false) || ...
        );
    }

    static std::string choices() {
        std::string text;
        ((text += std::string(text.empty() ? "" : ", ") + c10::toString(c10::CppTypeToScalarType<types>::value)), ...);
        return text;
    }
};

using floating_dtypes = dtype_list<"dtype", float, double, at::Half, at::BFloat16>;
using reduced_floating_dtypes = dtype_list<"dtype", at::Half, at::BFloat16>;

/*!
 * @brief Calls fn with one tag per dim type, in order: std::integral_constant<int, size> for a dim_list and
 * std::type_identity<type> for a dtype_list, where the size or type of each dim type matches its value in values.
 *
 * @param op The name of the op in the error message.
 * @throws c10::Error When a value matches nothing of its dim type, with a message that names the dim and lists its
 * choices.
 */
template <typename first_dim_type, typename... dim_types, typename fn_type>
void dispatch(
    const char* op,
    const std::tuple<typename first_dim_type::value_type, typename dim_types::value_type...>& values,
    fn_type&& fn
) {
    const auto& value = std::get<0>(values);
    const bool dispatched = first_dim_type::select(value, [&](auto first) {
        if constexpr (sizeof...(dim_types) == 0) {
            fn(first);
        } else {
            const std::tuple<typename dim_types::value_type...> rest = std::apply(
                [](const auto&, const auto&... others) {
                    return std::tuple<typename dim_types::value_type...>(others...);
                },
                values
            );
            dispatch<dim_types...>(op, rest, [&](auto... others) { fn(first, others...); });
        }
    });
    TORCH_CHECK(
        dispatched,
        op,
        ": unsupported ",
        first_dim_type::name,
        " ",
        value,
        " (supported: ",
        first_dim_type::choices(),
        ")"
    );
}

}  // namespace pulsarlm::ops::cuda
