#include "pulsarlm/models/dense_model_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstdlib>
#include <string>

namespace pulsarlm::models::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

const dense_config config = make_dense_config({.theta = 1e6}, true);

/*!
 * @brief Random weights of a Qwen2 model with tied embeddings, with the names of Hugging Face, in dtype on the GPU.
 */
weight_map make_weights(at::ScalarType dtype) {
    using namespace dense_sizes;
    at::manual_seed(11);
    weight_map weights = make_dense_weights(config, dtype);
    for (std::int64_t layer = 0; layer < n_layers; layer++) {
        const std::string prefix = layer_prefix(layer);
        add_weight(weights, prefix + "self_attn.q_proj.bias", 0.5 * at::randn({n_heads * head_dim}), dtype);
        add_weight(weights, prefix + "self_attn.k_proj.bias", 0.5 * at::randn({n_kv_heads * head_dim}), dtype);
        add_weight(weights, prefix + "self_attn.v_proj.bias", 0.5 * at::randn({n_kv_heads * head_dim}), dtype);
    }
    return weights;
}

}  // namespace

TEST_CASE("qwen2 on 1, 2 and 4 ranks matches a dense reference in fp32", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_dense_reference("qwen2", config, make_weights(at::kFloat), at::kFloat, 1e-4, size);
}

TEST_CASE("qwen2 on 1, 2 and 4 ranks matches a dense reference in fp16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_dense_reference("qwen2", config, make_weights(at::kHalf), at::kHalf, 4e-3, size);
}

TEST_CASE("qwen2 on 1, 2 and 4 ranks matches a dense reference in bf16", "[models][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    CAPTURE(size);
    check_against_dense_reference("qwen2", config, make_weights(at::kBFloat16), at::kBFloat16, 3e-2, size);
}

}  // namespace pulsarlm::models::testing
