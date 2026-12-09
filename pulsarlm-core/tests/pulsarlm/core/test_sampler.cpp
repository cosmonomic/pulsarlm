#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/split_vocabulary_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr std::int64_t vocab = 300;
constexpr std::int64_t rows = 64;
constexpr std::int64_t keep_all = std::numeric_limits<std::int64_t>::max();

/*!
 * @brief The tokens that a sampler on each of size ranks draws from its part of logits.
 */
std::vector<at::Tensor>
split_draws(const at::Tensor& logits, const sampling_inputs& inputs, std::int64_t size, noise_stream stream) {
    std::vector<at::Tensor> parts;
    for (std::int64_t rank = 0; rank < size; rank++) {
        parts.push_back(local_logits(logits, rank, size));
    }
    std::vector<communicator> communicators = make_communicators(size);
    std::vector<at::Tensor> tokens(static_cast<std::size_t>(size));
    c10::cuda::device_synchronize();
    on_every_rank(static_cast<std::size_t>(size), [&](std::size_t rank, c10::cuda::CUDAStream cuda_stream) {
        sampler draw(
            std::move(communicators[rank]),
            local_token_ids(vocab, static_cast<std::int64_t>(rank), size),
            stream
        );
        tokens[rank] = draw(parts[rank], inputs, cuda_stream).cpu();
    });
    return tokens;
}

/*!
 * @brief Rows that draw at temperature 1 and 0.5, rows that take the argmax, and with filters, rows with top_k 5 and
 * top_p 0.8.
 */
sampling_inputs mixed_inputs(bool filters) {
    std::vector<float> temperatures;
    std::vector<std::int64_t> top_k;
    std::vector<float> top_p;
    for (std::int64_t row = 0; row < rows; row++) {
        temperatures.push_back(row % 3 == 0 ? 0.0f : (row % 3 == 1 ? 1.0f : 0.5f));
        top_k.push_back(filters && row % 4 == 1 ? 5 : keep_all);
        top_p.push_back(filters && row % 4 == 2 ? 0.8f : 2.0f);
    }
    return make_inputs(temperatures, top_k, top_p, 1234, 7);
}

}  // namespace

TEST_CASE("sampler draws over a vocabulary split across 1, 2 and 4 ranks what one GPU draws", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2, 4);
    const bool filters = GENERATE(false, true);
    const auto dtype = GENERATE(at::kFloat, at::kBFloat16);
    CAPTURE(size, filters, dtype);
    at::manual_seed(5);
    const at::Tensor logits = (3.0 * at::randn({rows, vocab}, at::device(device).dtype(at::kFloat))).to(dtype);
    const sampling_inputs inputs = mixed_inputs(filters);
    const at::Tensor expected = sample(logits, inputs, noise_stream::draft).cpu();
    for (const at::Tensor& tokens : split_draws(logits, inputs, size, noise_stream::draft)) {
        CHECK(at::equal(tokens, expected));
    }
}

TEST_CASE("sampler draws other tokens on another noise stream", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(6);
    const at::Tensor logits = at::zeros({rows, vocab}, at::device(device).dtype(at::kFloat));
    const sampling_inputs inputs = mixed_inputs(false);
    const at::Tensor target = split_draws(logits, inputs, 2, noise_stream::target).front();
    const at::Tensor draft = split_draws(logits, inputs, 2, noise_stream::draft).front();
    const at::Tensor drawing = (inputs.temperatures > 0.0f).cpu();
    const auto differing = (target.ne(draft) & drawing).sum().item<std::int64_t>();
    CHECK(differing > drawing.sum().item<std::int64_t>() * 9 / 10);
}

}  // namespace pulsarlm::core::testing
