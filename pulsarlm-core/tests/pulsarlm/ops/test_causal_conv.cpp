#include "pulsarlm/ops.hpp"

#include "pulsarlm/ops/recurrent_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

constexpr std::int64_t channels = 24;
constexpr std::int64_t kernel_size = 4;
constexpr std::int64_t window_offset = 32;

/*!
 * @brief The outputs of the input tokens of one request and the input window after each of them.
 */
struct conv_reference {
    at::Tensor out;  // [input tokens, channels]
    std::vector<at::Tensor> windows;  // [input tokens][channels, window]
};

/*!
 * @brief The causal convolution of x_seq [input tokens, channels] that continues the input window old [channels,
 * window], computed in fp32 with ATen and rounded to the dtype of x_seq before the silu.
 */
conv_reference
reference_conv(const at::Tensor& x_seq, const at::Tensor& weight, const at::Tensor& old, std::int64_t dilation) {
    const std::int64_t window = old.size(-1);
    const std::int64_t n = x_seq.size(0);
    const at::Tensor inputs = at::cat({old.to(at::kFloat), x_seq.to(at::kFloat).t()}, -1);
    const at::Tensor convolved = at::conv1d(
        inputs.unsqueeze(0),
        weight.to(at::kFloat),
        std::nullopt,
        at::IntArrayRef{1},
        at::IntArrayRef{0},
        at::IntArrayRef{dilation},
        weight.size(0)
    );
    conv_reference reference;
    reference.out = at::silu(convolved.squeeze(0).t().to(x_seq.scalar_type()).to(at::kFloat)).to(x_seq.scalar_type());
    for (std::int64_t t = 0; t < n; t++) {
        reference.windows.push_back(inputs.narrow(-1, t + 1, window).to(x_seq.scalar_type()));
    }
    return reference;
}

double output_tolerance(at::ScalarType dtype) {
    return dtype == at::kFloat ? 1e-4 : 2e-2;
}

std::int64_t window_of(std::int64_t dilation) {
    return (kernel_size - 1) * dilation;
}

std::int64_t block_bytes_of(at::ScalarType dtype, std::int64_t dilation) {
    const auto window_bytes = channels * window_of(dilation) * static_cast<std::int64_t>(c10::elementSize(dtype));
    return (window_offset + window_bytes + 16 + 15) / 16 * 16;
}

/*!
 * @brief The block memory of a convolution batch, filled with random inputs, and the bytes that it starts with.
 */
struct conv_batch {
    conv_batch(const recurrent_case& c, at::ScalarType dtype, std::int64_t dilation)
    : c(c),
      dtype(dtype),
      dilation(dilation),
      blocks(c, block_bytes_of(dtype, dilation), window_offset) {
        const std::int64_t elements = this->blocks.memory.bytes().size(0) /
            static_cast<std::int64_t>(c10::elementSize(dtype));
        this->blocks.memory.view(0, dtype, {elements}).normal_();
        this->before = this->blocks.memory.bytes().clone();
    }

    at::Tensor run(const at::Tensor& x, const at::Tensor& weight) const {
        return cuda::causal_conv(
            x,
            weight,
            cuda::recurrent_state_block_list{
                .request_offsets = this->blocks.request_offsets,
                .request_history_positions = this->blocks.history_positions,
                .sequence_block_ptrs = this->blocks.sequence.block_ptrs,
                .sequence_offsets = this->blocks.sequence_offsets(),
                .page_size = this->c.page_size,
                .max_decode_tokens = this->c.max_decode_tokens,
            },
            window_offset,
            this->dilation
        );
    }

    at::Tensor window_in(const at::Tensor& bytes, std::size_t request, std::int64_t block) const {
        return view_bytes(
            bytes,
            this->blocks.content(request, block),
            this->dtype,
            {channels, window_of(this->dilation)}
        );
    }

    const recurrent_case& c;
    at::ScalarType dtype;
    std::int64_t dilation;
    recurrent_blocks blocks;
    at::Tensor before;
};

/*!
 * @brief Runs causal_conv on a random batch and requires the outputs of the input tokens and the memory of the blocks
 * that the op defines, with every other byte of the memory unchanged.
 */
void check_conv(const recurrent_case& c, at::ScalarType dtype, std::int64_t dilation) {
    const conv_batch b(c, dtype, dilation);
    const auto options = at::device(device).dtype(dtype);
    const at::Tensor x = at::randn({c.total_tokens(), channels}, options);
    const at::Tensor weight = at::randn({channels, 1, kernel_size}, options);
    const at::Tensor out = b.run(x, weight);
    REQUIRE(out.scalar_type() == dtype);
    REQUIRE((out.sizes() == x.sizes()));

    const at::Tensor expected = b.before.clone();
    const double tolerance = output_tolerance(dtype);
    std::int64_t first = 0;
    for (std::size_t request = 0; request < c.max_running_requests(); request++) {
        const std::int64_t n = c.token_count(request);
        if (n == 0) {
            continue;
        }
        const at::Tensor old = c.history_positions[request] == 0
            ? at::zeros({channels, window_of(dilation)}, options)
            : b.window_in(b.before, request, c.max_decode_tokens - 1);
        const conv_reference reference = reference_conv(x.narrow(0, first, n), weight, old, dilation);
        CAPTURE(request);
        REQUIRE(at::allclose(out.narrow(0, first, n), reference.out, tolerance, tolerance));
        if (n <= c.max_decode_tokens) {
            for (std::int64_t t = 0; t < n; t++) {
                b.window_in(expected, request, c.max_decode_tokens - n + t).copy_(reference.windows[t]);
            }
        } else {
            b.window_in(expected, request, c.max_decode_tokens - 1).copy_(reference.windows[n - 1]);
        }
        const std::int64_t page_end = c.page_end_tokens(request);
        if (page_end > 0) {
            b.window_in(expected, request, c.max_decode_tokens + 1).copy_(reference.windows[page_end - 1]);
        }
        first += n;
    }
    REQUIRE(at::equal(b.blocks.memory.bytes(), expected));
}

}  // namespace

TEST_CASE(
    "causal_conv continues each request from its last decode block and writes the windows of its decode blocks and "
    "page end"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::ScalarType dtype = GENERATE(at::kFloat, at::kBFloat16, at::kHalf);
    const std::int64_t dilation = GENERATE(1, 3);
    const recurrent_case c = GENERATE(decode_case(1), decode_case(3), mixed_case(), prefill_case());
    CAPTURE(dtype, dilation, c.max_decode_tokens, c.token_counts);
    at::manual_seed(1);
    check_conv(c, dtype, dilation);
}

TEST_CASE("causal_conv reads the rows of x wherever they lie") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(2);
    const recurrent_case c = mixed_case();
    const auto options = at::device(device).dtype(at::kBFloat16);
    const at::Tensor x = at::randn({c.total_tokens(), channels + 13}, options).narrow(1, 5, channels);
    const at::Tensor weight = at::randn({channels, 1, kernel_size}, options);
    const conv_batch strided(c, at::kBFloat16, 1);
    const conv_batch packed(c, at::kBFloat16, 1);
    packed.blocks.memory.bytes().copy_(strided.before);
    const std::int64_t real_tokens = c.total_tokens() - c.padding_tokens;
    const at::Tensor strided_out = strided.run(x, weight);
    const at::Tensor packed_out = packed.run(x.contiguous(), weight);
    REQUIRE(at::equal(strided_out.narrow(0, 0, real_tokens), packed_out.narrow(0, 0, real_tokens)));
    REQUIRE(at::equal(strided.blocks.memory.bytes(), packed.blocks.memory.bytes()));
}

}  // namespace pulsarlm::ops::testing
