#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <optional>
#include <variant>

#include "pulsarlm/models/fp8_block.hpp"

namespace pulsarlm::models {

// y = x @ W^T over x's last dim, for a weight stored dense or quantized.
class linear {
    struct fp8_weight {
        at::Tensor weight_marlin;
        at::Tensor scale_marlin;
        std::int64_t n;
        std::int64_t block_n;
        std::int64_t group_size;
    };

    std::variant<at::Tensor, fp8_weight> weight;

    explicit linear(std::variant<at::Tensor, fp8_weight> weight);

  public:
    // weight [N, K] in x's dtype.
    static linear dense(at::Tensor weight);

    // weight float8_e4m3fn [N, K]; W[n, k] = weight[n, k] * scale[n / block_n, k / group_size], scale
    // [ceil(N / block_n), K / group_size]. x is bf16 or fp16.
    static linear fp8(const at::Tensor& weight, const at::Tensor& scale, std::int64_t block_n, std::int64_t group_size);

    /*!
     * @brief A dense linear of weight without scale, or an fp8 linear of weight and scale in blocks of block.
     *
     * @throws std::invalid_argument When scale is given without block.
     */
    static linear
    make(const at::Tensor& weight, const std::optional<at::Tensor>& scale, const std::optional<fp8_block>& block);

    at::Tensor apply(const at::Tensor& x) const;
};

}  // namespace pulsarlm::models
