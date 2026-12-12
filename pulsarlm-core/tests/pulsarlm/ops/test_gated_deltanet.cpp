#include "pulsarlm/ops.hpp"

#include "pulsarlm/ops/recurrent_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

constexpr std::int64_t key_heads = 2;
constexpr std::int64_t value_heads = 4;
constexpr std::int64_t value_dim = 64;
constexpr std::int64_t state_offset = 16;
constexpr double eps = 1e-6;

/*!
 * @brief The ungated outputs of the input tokens of one request and the state after each of them.
 */
struct delta_reference {
    at::Tensor out;  // [input tokens, value heads, value dim]
    std::vector<at::Tensor> states;  // [input tokens][value heads, key dim, value dim]
};

/*!
 * @brief The recurrent gated delta rule of Hugging Face over x_seq, one input token at a time, from state.
 */
delta_reference reference_delta_rule(
    const at::Tensor& x_seq,
    const at::Tensor& a_seq,
    const at::Tensor& b_seq,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    at::Tensor state
) {
    const std::int64_t n = x_seq.size(0);
    const std::int64_t key_dim = state.size(1);
    const std::int64_t repeats = value_heads / key_heads;
    auto l2_normalized = [](const at::Tensor& t) { return t * at::rsqrt(t.pow(2).sum(-1, true) + 1e-6); };
    const at::Tensor x = x_seq.to(at::kFloat);
    at::Tensor q = x.narrow(1, 0, key_heads * key_dim).view({n, key_heads, key_dim}).repeat_interleave(repeats, 1);
    at::Tensor k = x.narrow(1, key_heads * key_dim, key_heads * key_dim)
                       .view({n, key_heads, key_dim})
                       .repeat_interleave(repeats, 1);
    const at::Tensor v = x.narrow(1, 2 * key_heads * key_dim, value_heads * value_dim)
                             .view({n, value_heads, value_dim});
    q = l2_normalized(q) / std::sqrt(static_cast<double>(key_dim));
    k = l2_normalized(k);
    const at::Tensor beta = at::sigmoid(b_seq).to(at::kFloat);
    const at::Tensor decay = at::softplus(a_seq.to(at::kFloat) + dt_bias) * neg_a;
    delta_reference reference;
    std::vector<at::Tensor> outputs;
    for (std::int64_t t = 0; t < n; t++) {
        state = state * decay[t].exp().view({-1, 1, 1});
        const at::Tensor remembered = (state * k[t].unsqueeze(-1)).sum(-2);
        const at::Tensor delta = (v[t] - remembered) * beta[t].unsqueeze(-1);
        state = state + k[t].unsqueeze(-1) * delta.unsqueeze(-2);
        outputs.push_back((state * q[t].unsqueeze(-1)).sum(-2));
        reference.states.push_back(state.clone());
    }
    reference.out = at::stack(outputs).to(x_seq.scalar_type());
    return reference;
}

/*!
 * @brief norm_weight × RMSNorm(o) × gate_activation(z) of each value head output o [input tokens, value heads,
 * value dim], as [input tokens, value heads × value dim].
 */
at::Tensor reference_output_gate(
    const at::Tensor& o,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    activation gate_activation
) {
    at::Tensor normed = o.to(at::kFloat);
    normed = normed * at::rsqrt(normed.pow(2).mean(-1, true) + eps);
    const at::Tensor gate_input = z.to(at::kFloat).view(o.sizes());
    const at::Tensor gate = gate_activation == activation::silu ? at::silu(gate_input) : at::sigmoid(gate_input);
    return ((norm_weight * normed.to(o.scalar_type())).to(at::kFloat) * gate).to(o.scalar_type()).flatten(1);
}

double output_tolerance(at::ScalarType dtype) {
    return dtype == at::kFloat ? 1e-4 : 2e-2;
}

/*!
 * @brief The inputs of gated_delta_rule other than the blocks.
 */
struct delta_inputs {
    at::Tensor x;
    at::Tensor a;
    at::Tensor b;
    at::Tensor dt_bias;
    at::Tensor neg_a;
    at::Tensor z;
    at::Tensor norm_weight;
    activation gate_activation;
};

delta_inputs
random_inputs(const recurrent_case& c, at::ScalarType dtype, std::int64_t key_dim, activation gate_activation) {
    const auto options = at::device(device).dtype(dtype);
    const auto fp32 = at::device(device).dtype(at::kFloat);
    const std::int64_t tokens = c.total_tokens();
    return delta_inputs{
        at::randn({tokens, 2 * key_heads * key_dim + value_heads * value_dim}, options),
        at::randn({tokens, value_heads}, options),
        at::randn({tokens, value_heads}, options),
        at::randn({value_heads}, fp32),
        -(at::randn({value_heads}, fp32) * 0.5).exp(),
        at::randn({tokens, value_heads * value_dim}, options),
        at::randn({value_dim}, options),
        gate_activation,
    };
}

/*!
 * @brief The block memory of a gated delta rule batch, filled with random states, and the bytes that it starts with.
 */
struct delta_batch {
    delta_batch(const recurrent_case& c, std::int64_t key_dim)
    : c(c),
      key_dim(key_dim),
      blocks(c, state_offset + value_heads * key_dim * value_dim * 4 + 32, state_offset),
      counters(
          at::zeros(
              {cuda::gated_delta_rule_counters(static_cast<std::int64_t>(c.max_running_requests()), value_heads)},
              at::device(device).dtype(at::kInt)
          )
      ) {
        this->blocks.memory.view(0, at::kFloat, {this->blocks.memory.bytes().size(0) / 4}).normal_();
        this->before = this->blocks.memory.bytes().clone();
    }

    at::Tensor run(const delta_inputs& in) {
        if (in.gate_activation == activation::silu) {
            return this->run_with_activation<activation::silu>(in);
        }
        return this->run_with_activation<activation::sigmoid>(in);
    }

    template <activation gate_activation> at::Tensor run_with_activation(const delta_inputs& in) {
        return cuda::gated_delta_rule<gate_activation>(
            in.x,
            in.a,
            in.b,
            in.dt_bias,
            in.neg_a,
            cuda::recurrent_state_block_list{
                .request_offsets = this->blocks.request_offsets,
                .request_history_positions = this->blocks.history_positions,
                .sequence_block_ptrs = this->blocks.sequence.block_ptrs,
                .sequence_offsets = this->blocks.sequence_offsets(),
                .page_size = this->c.page_size,
                .max_decode_tokens = this->c.max_decode_tokens,
            },
            state_offset,
            key_heads,
            in.z,
            in.norm_weight,
            eps,
            this->counters
        );
    }

    at::Tensor state_in(const at::Tensor& bytes, std::size_t request, std::int64_t block) const {
        return view_bytes(
            bytes,
            this->blocks.content(request, block),
            at::kFloat,
            {value_heads, this->key_dim, value_dim}
        );
    }

    const recurrent_case& c;
    std::int64_t key_dim;
    recurrent_blocks blocks;
    at::Tensor counters;
    at::Tensor before;
};

/*!
 * @brief Runs gated_delta_rule on a random batch and requires the gated outputs of the input tokens, the states of the
 * blocks that the op defines, every other byte of the memory unchanged, and the counters zero.
 */
void check_delta_rule(const recurrent_case& c, at::ScalarType dtype, std::int64_t key_dim, activation gate_activation) {
    delta_batch b(c, key_dim);
    const delta_inputs in = random_inputs(c, dtype, key_dim, gate_activation);
    const at::Tensor out = b.run(in);
    REQUIRE(out.scalar_type() == dtype);
    REQUIRE((out.sizes() == at::IntArrayRef{c.total_tokens(), value_heads * value_dim}));

    const at::Tensor expected = b.before.clone();
    const double tolerance = output_tolerance(dtype);
    std::int64_t first = 0;
    for (std::size_t request = 0; request < c.max_running_requests(); request++) {
        const std::int64_t n = c.token_count(request);
        if (n == 0) {
            continue;
        }
        const at::Tensor start = c.history_positions[request] == 0
            ? at::zeros({value_heads, key_dim, value_dim}, at::device(device).dtype(at::kFloat))
            : b.state_in(b.before, request, c.max_decode_tokens - 1).clone();
        const delta_reference reference = reference_delta_rule(
            in.x.narrow(0, first, n),
            in.a.narrow(0, first, n),
            in.b.narrow(0, first, n),
            in.dt_bias,
            in.neg_a,
            start
        );
        const at::Tensor
            gated = reference_output_gate(reference.out, in.z.narrow(0, first, n), in.norm_weight, gate_activation);
        CAPTURE(request);
        REQUIRE(at::allclose(out.narrow(0, first, n), gated, tolerance, tolerance));
        if (n <= c.max_decode_tokens) {
            for (std::int64_t t = 0; t < n; t++) {
                b.state_in(expected, request, c.max_decode_tokens - n + t).copy_(reference.states[t]);
            }
        } else {
            b.state_in(expected, request, c.max_decode_tokens - 1).copy_(reference.states[n - 1]);
        }
        const std::int64_t page_end = c.page_end_tokens(request);
        if (page_end > 0) {
            b.state_in(expected, request, c.max_decode_tokens + 1).copy_(reference.states[page_end - 1]);
        }
        first += n;
    }
    const std::int64_t floats = expected.size(0) / 4;
    REQUIRE(
        at::allclose(
            b.blocks.memory.view(0, at::kFloat, {floats}),
            view_bytes(expected, 0, at::kFloat, {floats}),
            1e-4,
            1e-4
        )
    );
    REQUIRE(b.counters.eq(0).all().item<bool>());
}

}  // namespace

TEST_CASE(
    "gated_delta_rule continues each request from its last decode block, writes the states of its decode blocks and "
    "page "
    "end, "
    "and gates the outputs"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::ScalarType dtype = GENERATE(at::kFloat, at::kBFloat16);
    const std::int64_t key_dim = GENERATE(32, 128, 256);
    const recurrent_case c = GENERATE(decode_case(1), decode_case(3), mixed_case(), prefill_case());
    const activation gate_activation = GENERATE(activation::silu, activation::sigmoid);
    CAPTURE(dtype, key_dim, c.max_decode_tokens, c.token_counts);
    at::manual_seed(3);
    check_delta_rule(c, dtype, key_dim, gate_activation);
}

TEST_CASE("gated_delta_rule reads the rows of a, b and z wherever they lie") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(4);
    const recurrent_case c = mixed_case();
    const std::int64_t key_dim = 64;
    const auto options = at::device(device).dtype(at::kBFloat16);
    const delta_inputs packed_inputs = random_inputs(c, at::kBFloat16, key_dim, activation::sigmoid);
    const at::Tensor gates = at::randn({c.total_tokens(), 2 * value_heads + value_heads * value_dim + 3}, options);
    gates.narrow(1, 0, value_heads).copy_(packed_inputs.a);
    gates.narrow(1, value_heads, value_heads).copy_(packed_inputs.b);
    gates.narrow(1, 2 * value_heads, value_heads * value_dim).copy_(packed_inputs.z);
    delta_inputs strided_inputs = packed_inputs;
    strided_inputs.a = gates.narrow(1, 0, value_heads);
    strided_inputs.b = gates.narrow(1, value_heads, value_heads);
    strided_inputs.z = gates.narrow(1, 2 * value_heads, value_heads * value_dim);
    delta_batch strided(c, key_dim);
    delta_batch packed(c, key_dim);
    packed.blocks.memory.bytes().copy_(strided.before);
    const std::int64_t real_tokens = c.total_tokens() - c.padding_tokens;
    const at::Tensor strided_out = strided.run(strided_inputs);
    const at::Tensor packed_out = packed.run(packed_inputs);
    REQUIRE(at::equal(strided_out.narrow(0, 0, real_tokens), packed_out.narrow(0, 0, real_tokens)));
    REQUIRE(at::equal(strided.blocks.memory.bytes(), packed.blocks.memory.bytes()));
}

}  // namespace pulsarlm::ops::testing
