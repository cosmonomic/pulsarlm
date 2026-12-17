#include "pulsarlm/ops.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace cuda_ops = pulsarlm::ops::cuda;

constexpr std::int64_t hidden = 4096;
constexpr std::int64_t intermediate = 12288;
constexpr std::int64_t query_heads = 16;
constexpr std::int64_t kv_heads = 4;
constexpr std::int64_t head_dim = 256;
constexpr double rope_theta = 1e7;
constexpr double partial_rotary_factor = 0.25;
constexpr std::int64_t vocab = 248320;
constexpr std::int64_t linear_key_heads = 16;
constexpr std::int64_t linear_value_heads = 32;
constexpr std::int64_t linear_key_dim = 128;
constexpr std::int64_t linear_value_dim = 128;
constexpr std::int64_t conv_kernel = 4;
constexpr double rms_norm_eps = 1e-6;

// One of the two page sizes that the attention kernels support.
constexpr std::int64_t page_size = 32;
// A single decode block, as without speculative decoding.
constexpr std::int64_t max_decode_tokens = 1;
// The positions before each decode token.
constexpr std::int64_t decode_history = 4095;
// A bound above every position of the batches.
constexpr std::int64_t max_context_window = 8192;
// The window of swa, which the Qwen3.5 (9B) layers do not use.
constexpr std::int64_t swa_window = 1024;
// The indexer of the qwen4_exp configuration in pulsarlm/tests/test_engine_model.py, because the Qwen3.5 (9B) layers do
// not use qsa.
constexpr std::int64_t index_heads = 4;
constexpr std::int64_t index_head_dim = 128;
constexpr std::int64_t key_group_ratio = 4;
// The indexer budget of 2048 positions of the same configuration, in key groups.
constexpr std::int64_t top_key_groups = 2048 / key_group_ratio;
// The RoPE parameters of the attention layers, also for the index queries and the key groups.
constexpr double index_theta = rope_theta;
constexpr double index_partial_rotary_factor = partial_rotary_factor;
// The stream count that the fused hyper-connection kernels support, and the rank of the hyper-connection tests.
constexpr std::int64_t streams = 4;
constexpr std::int64_t hyper_connection_rank = 40;
// An fp8 gate_up projection of the model, with 128 × 128 scale blocks.
constexpr std::int64_t fp8_n = 2 * intermediate;
constexpr std::int64_t fp8_k = hidden;
constexpr std::int64_t fp8_block = 128;
// The routed experts of Qwen3.5-35B-A3B.
constexpr std::int64_t experts = 256;
constexpr std::int64_t top_k = 8;
constexpr std::int64_t expert_hidden = 2048;
constexpr std::int64_t expert_intermediate = 512;

constexpr int warmup_iterations = 20;
constexpr int timed_iterations = 200;
// The spin before each timed launch outlasts the host work of queueing the op, so the events time only the GPU.
constexpr long long spin_nanoseconds = 500000;

__global__ void spin(long long nanoseconds) {
    long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    long long now = start;
    while (now - start < nanoseconds) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
}

at::TensorOptions on_gpu(at::ScalarType dtype) {
    return at::device(at::kCUDA).dtype(dtype);
}

at::Tensor int32_tensor(const std::vector<std::int64_t>& values) {
    return at::tensor(values, at::dtype(at::kLong)).to(at::kInt).to(at::kCUDA);
}

at::Tensor int64_tensor(const std::vector<std::int64_t>& values) {
    return at::tensor(values, at::dtype(at::kLong)).to(at::kCUDA);
}

void fail_on_cuda_error(const std::string& op, const std::string& shape) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s %s failed with %s\n", op.c_str(), shape.c_str(), cudaGetErrorString(error));
        std::exit(1);
    }
}

void time_op(
    const std::string& op,
    const std::string& phase,
    const std::string& shape,
    const std::function<void()>& call
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    for (int i = 0; i < warmup_iterations; i++) {
        call();
    }
    cudaDeviceSynchronize();
    std::vector<cudaEvent_t> starts(timed_iterations);
    std::vector<cudaEvent_t> stops(timed_iterations);
    for (int i = 0; i < timed_iterations; i++) {
        cudaEventCreate(&starts[i]);
        cudaEventCreate(&stops[i]);
    }
    for (int i = 0; i < timed_iterations; i++) {
        spin<<<1, 1, 0, stream>>>(spin_nanoseconds);
        cudaEventRecord(starts[i], stream);
        call();
        cudaEventRecord(stops[i], stream);
    }
    cudaDeviceSynchronize();
    std::vector<float> times(timed_iterations);
    for (int i = 0; i < timed_iterations; i++) {
        cudaEventElapsedTime(&times[i], starts[i], stops[i]);
        cudaEventDestroy(starts[i]);
        cudaEventDestroy(stops[i]);
    }
    fail_on_cuda_error(op, shape);
    std::sort(times.begin(), times.end());
    auto microseconds_at = [&](double fraction) {
        return 1000.0 * times[static_cast<std::size_t>(fraction * (timed_iterations - 1))];
    };
    std::printf(
        "%s,%s,%s,%.2f,%.2f,%.2f\n",
        op.c_str(),
        phase.c_str(),
        shape.c_str(),
        microseconds_at(0.5),
        microseconds_at(0.1),
        microseconds_at(0.9)
    );
    std::fflush(stdout);
}

struct token_shape {
    std::string phase;
    std::string name;
    std::int64_t tokens;
};

const std::vector<token_shape> token_shapes = {
    {"decode", "T=1", 1},
    {"decode", "T=4", 4},
    {"decode", "T=32", 32},
    {"prefill", "T=2048", 2048},
};

struct request_shape {
    std::string phase;
    std::string name;
    std::int64_t requests;
    std::int64_t tokens_per_request;
    std::int64_t history;
};

const std::vector<request_shape> request_shapes = {
    {"decode", "R=1", 1, 1, decode_history},
    {"decode", "R=4", 4, 1, decode_history},
    {"decode", "R=32", 32, 1, decode_history},
    {"prefill", "T=2048", 1, 2048, 0},
};

void bench_rmsnorm() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, hidden}, on_gpu(at::kBFloat16));
        const at::Tensor weight = at::randn({hidden}, on_gpu(at::kBFloat16));
        time_op("rmsnorm", s.phase, s.name, [&] { cuda_ops::rmsnorm(x, weight, rms_norm_eps); });
    }
}

void bench_stream_rmsnorm() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, streams * hidden}, on_gpu(at::kBFloat16));
        const at::Tensor weight = at::randn({streams * hidden}, on_gpu(at::kFloat));
        time_op("stream_rmsnorm", s.phase, s.name, [&] { cuda_ops::stream_rmsnorm(x, weight, streams, rms_norm_eps); });
    }
}

void bench_stream_rmsnorm_linear() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, streams * hidden}, on_gpu(at::kBFloat16));
        const at::Tensor norm_weight = at::randn({streams * hidden}, on_gpu(at::kFloat));
        const at::Tensor weight = at::randn({hyper_connection_rank, streams * hidden}, on_gpu(at::kBFloat16));
        time_op("stream_rmsnorm_linear", s.phase, s.name, [&] {
            cuda_ops::stream_rmsnorm_linear(x, norm_weight, streams, rms_norm_eps, weight);
        });
    }
}

void bench_hyper_connection_mix() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor normed = at::randn({s.tokens, streams * hidden}, on_gpu(at::kBFloat16));
        const at::Tensor mix_logits = at::randn({s.tokens, hyper_connection_rank}, on_gpu(at::kBFloat16));
        const at::Tensor up_weight = at::randn({streams * hidden, hyper_connection_rank}, on_gpu(at::kBFloat16));
        const at::Tensor inject_logits = at::randn({s.tokens, streams}, on_gpu(at::kBFloat16));
        time_op("hyper_connection_mix", s.phase, s.name, [&] {
            cuda_ops::hyper_connection_mix(normed, mix_logits, up_weight, inject_logits);
        });
    }
}

void bench_gated_mul() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, 2 * intermediate}, on_gpu(at::kBFloat16));
        time_op("gated_mul", s.phase, s.name, [&] { cuda_ops::gated_mul<pulsarlm::ops::activation::silu>(x); });
    }
}

void bench_sigmoid_gated_add() {
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, hidden}, on_gpu(at::kBFloat16));
        const at::Tensor gate_logits = at::randn({s.tokens, 1}, on_gpu(at::kBFloat16));
        const at::Tensor y = at::randn({s.tokens, hidden}, on_gpu(at::kBFloat16));
        time_op("sigmoid_gated_add", s.phase, s.name, [&] { cuda_ops::sigmoid_gated_add(x, gate_logits, y); });
    }
}

void bench_gumbel_race() {
    for (const token_shape& s : token_shapes) {
        if (s.phase != "decode") {
            continue;
        }
        const at::Tensor scores = at::randn({s.tokens, vocab}, on_gpu(at::kFloat));
        const at::Tensor temperatures = at::ones({s.tokens}, on_gpu(at::kFloat));
        const at::Tensor draws = at::randint(1 << 30, {2, s.tokens}, on_gpu(at::kLong));
        time_op("gumbel_race", s.phase, "R=" + std::to_string(s.tokens), [&] {
            cuda_ops::gumbel_race(scores, temperatures, draws, 0, 0);
        });
    }
}

void bench_small_batch_linear() {
    for (const token_shape& s : token_shapes) {
        if (s.tokens > 4) {
            continue;
        }
        const at::Tensor x = at::randn({s.tokens, intermediate}, on_gpu(at::kBFloat16));
        const at::Tensor weight = at::randn({hidden, intermediate}, on_gpu(at::kBFloat16));
        time_op("small_batch_linear", s.phase, s.name, [&] { cuda_ops::small_batch_linear(x, weight); });
    }
}

void bench_gemm_fp8_marlin() {
    const at::Tensor weight = (at::randn({fp8_n, fp8_k}, on_gpu(at::kFloat)) * 0.1).to(at::kFloat8_e4m3fn);
    const at::Tensor scale = at::rand({fp8_n / fp8_block, fp8_k / fp8_block}, on_gpu(at::kFloat)) * 0.1 + 0.01;
    const auto [weight_marlin, scale_marlin] = cuda_ops::repack_fp8_marlin(weight, scale, fp8_block, fp8_block);
    for (const token_shape& s : token_shapes) {
        const at::Tensor x = at::randn({s.tokens, fp8_k}, on_gpu(at::kBFloat16));
        time_op("gemm_fp8_marlin", s.phase, s.name, [&] {
            cuda_ops::gemm_fp8_marlin(x, weight_marlin, scale_marlin, fp8_n, fp8_block, fp8_block);
        });
    }
}

void bench_routed_experts() {
    const at::Tensor gate_up = at::randn({experts, 2 * expert_intermediate, expert_hidden}, on_gpu(at::kBFloat16)) *
        0.02;
    const at::Tensor down = at::randn({experts, expert_hidden, expert_intermediate}, on_gpu(at::kBFloat16)) * 0.02;
    for (const token_shape& s : token_shapes) {
        const at::Tensor h = at::randn({s.tokens, expert_hidden}, on_gpu(at::kBFloat16));
        const at::Tensor top_experts = std::get<1>(
                                           at::topk(at::rand({s.tokens, experts}, on_gpu(at::kFloat)), top_k, -1)
        )
                                           .contiguous();
        const at::Tensor top_weights = at::rand({s.tokens, top_k}, on_gpu(at::kFloat));
        const at::Tensor counters = at::zeros(
            {cuda_ops::routed_experts_counters(s.tokens, top_k, experts, expert_intermediate, expert_hidden)},
            on_gpu(at::kInt)
        );
        time_op("routed_experts", s.phase, s.name, [&] {
            cuda_ops::routed_experts<pulsarlm::ops::activation::silu>(
                h,
                top_experts,
                top_weights,
                gate_up,
                down,
                counters
            );
        });
    }
}

// The blocks of a recurrent layer. Each request has its decode blocks and the block of its head page end, and one more
// block when its input tokens cross a page end.
struct recurrent_batch {
    at::Tensor memory;
    at::Tensor request_offsets;
    at::Tensor history_positions;
    at::Tensor block_ptrs;
    at::Tensor sequence_offsets;
    std::int64_t tokens;
};

recurrent_batch
make_recurrent_batch(std::span<const std::int64_t> token_counts, std::int64_t history, std::int64_t block_bytes) {
    std::vector<std::int64_t> request_offsets{0};
    std::vector<std::int64_t> sequence_offsets{0};
    std::vector<std::int64_t> history_positions;
    std::int64_t blocks = 0;
    for (const std::int64_t token_count : token_counts) {
        bool crosses = false;
        for (std::int64_t position = history; position < history + token_count; position++) {
            crosses = crosses || (position + 1) % page_size == 0;
        }
        blocks += max_decode_tokens + 1 + (crosses ? 1 : 0);
        sequence_offsets.push_back(blocks);
        request_offsets.push_back(request_offsets.back() + token_count);
        history_positions.push_back(history);
    }
    recurrent_batch batch;
    batch.memory = at::zeros({blocks * block_bytes}, on_gpu(at::kByte));
    std::vector<std::int64_t> ptrs;
    for (std::int64_t i = 0; i < blocks; i++) {
        ptrs.push_back(reinterpret_cast<std::int64_t>(batch.memory.data_ptr<std::uint8_t>()) + i * block_bytes);
    }
    batch.request_offsets = int32_tensor(request_offsets);
    batch.history_positions = int64_tensor(history_positions);
    batch.block_ptrs = int64_tensor(ptrs);
    batch.sequence_offsets = int32_tensor(sequence_offsets).view({1, -1});
    batch.tokens = request_offsets.back();
    return batch;
}

cuda_ops::recurrent_state_block_list recurrent_blocks(const recurrent_batch& batch) {
    return cuda_ops::recurrent_state_block_list{
        .request_offsets = batch.request_offsets,
        .request_history_positions = batch.history_positions,
        .sequence_block_ptrs = batch.block_ptrs,
        .sequence_offsets = batch.sequence_offsets,
        .page_size = page_size,
        .max_decode_tokens = max_decode_tokens,
    };
}

constexpr std::int64_t linear_channels = 2 * linear_key_heads * linear_key_dim + linear_value_heads * linear_value_dim;

void time_gated_delta_rule(
    const std::string& phase,
    const std::string& name,
    std::span<const std::int64_t> token_counts,
    std::int64_t history
) {
    const std::int64_t state_bytes = linear_value_heads * linear_key_dim * linear_value_dim * 4;
    recurrent_batch batch = make_recurrent_batch(token_counts, history, state_bytes);
    const at::Tensor x = at::randn({batch.tokens, linear_channels}, on_gpu(at::kBFloat16));
    const at::Tensor ab = at::randn({batch.tokens, 2 * linear_value_heads}, on_gpu(at::kBFloat16));
    const at::Tensor a = ab.narrow(1, 0, linear_value_heads);
    const at::Tensor b = ab.narrow(1, linear_value_heads, linear_value_heads);
    const at::Tensor dt_bias = at::randn({linear_value_heads}, on_gpu(at::kFloat));
    const at::Tensor neg_a = -at::rand({linear_value_heads}, on_gpu(at::kFloat));
    const at::Tensor z = at::randn({batch.tokens, linear_value_heads * linear_value_dim}, on_gpu(at::kBFloat16));
    const at::Tensor norm_weight = at::ones({linear_value_dim}, on_gpu(at::kBFloat16));
    at::Tensor counters = at::zeros(
        {cuda_ops::gated_delta_rule_counters(static_cast<std::int64_t>(token_counts.size()), linear_value_heads)},
        on_gpu(at::kInt)
    );
    const cuda_ops::recurrent_state_block_list blocks = recurrent_blocks(batch);
    time_op("gated_delta_rule", phase, name, [&] {
        cuda_ops::gated_delta_rule<pulsarlm::ops::activation::silu>(
            x,
            a,
            b,
            dt_bias,
            neg_a,
            blocks,
            0,
            linear_key_heads,
            z,
            norm_weight,
            rms_norm_eps,
            counters
        );
    });
}

void bench_gated_delta_rule() {
    for (const request_shape& s : request_shapes) {
        time_gated_delta_rule(s.phase, s.name, std::vector<std::int64_t>(s.requests, s.tokens_per_request), s.history);
    }
    // Requests of very different lengths, so that an unbalanced assignment of requests to CTAs shows.
    time_gated_delta_rule("prefill", "R=4 uneven", std::vector<std::int64_t>{1792, 128, 96, 32}, 0);
    // 32 one-token requests in a batch that the engine pads with empty requests to its default max_running_requests.
    std::vector<std::int64_t> padded_token_counts(64, 0);
    std::fill_n(padded_token_counts.begin(), 32, 1);
    time_gated_delta_rule("decode", "R=32 padded", padded_token_counts, decode_history);
}

void bench_causal_conv() {
    const std::int64_t window_bytes = (linear_channels * (conv_kernel - 1) * 2 + 255) / 256 * 256;
    for (const request_shape& s : request_shapes) {
        recurrent_batch batch = make_recurrent_batch(
            std::vector<std::int64_t>(s.requests, s.tokens_per_request),
            s.history,
            window_bytes
        );
        const at::Tensor x = at::randn({batch.tokens, linear_channels}, on_gpu(at::kBFloat16));
        const at::Tensor weight = at::randn({linear_channels, 1, conv_kernel}, on_gpu(at::kBFloat16));
        const cuda_ops::recurrent_state_block_list blocks = recurrent_blocks(batch);
        time_op("causal_conv", s.phase, s.name, [&] { cuda_ops::causal_conv(x, weight, blocks, 0, 1); });
    }
}

// The blocks of an attention layer, split into the given number of rows. Each block contains the keys and the values of
// heads_per_block KV heads at every position of the page of the block.
struct attention_batch {
    at::Tensor memory;
    at::Tensor request_offsets;
    at::Tensor request_positions;
    at::Tensor block_ptrs;
    at::Tensor block_positions;
    at::Tensor sequence_offsets;  // int32 [rows, requests + 1]
    at::Tensor mass_offsets;  // int64 [rows, 2]
    at::Tensor first_token_blocks;  // int32 [rows, requests], the block of the first input token of each request
    std::int64_t tokens;
    std::int64_t blocks;
    std::int64_t key_offset;
    std::int64_t value_offset;
};

attention_batch make_attention_batch(const request_shape& s, std::int64_t rows, std::int64_t heads_per_block) {
    constexpr std::int64_t group = query_heads / kv_heads;
    const std::int64_t key_bytes = page_size * heads_per_block * head_dim * 2;
    attention_batch batch;
    batch.key_offset = 256;
    batch.value_offset = batch.key_offset + key_bytes;
    const std::int64_t block_bytes = batch.value_offset + key_bytes;
    const std::int64_t positions = s.history + s.tokens_per_request;
    const std::int64_t request_blocks = (positions + page_size - 1) / page_size;
    const std::int64_t row_blocks = request_blocks * s.requests;
    batch.blocks = row_blocks * rows;
    batch.memory = at::zeros({batch.blocks * block_bytes}, on_gpu(at::kByte));
    const auto base = reinterpret_cast<std::int64_t>(batch.memory.data_ptr<std::uint8_t>());
    std::vector<std::int64_t> ptrs;
    std::vector<std::int64_t> block_positions;
    std::vector<std::int64_t> sequence_offsets;
    std::vector<std::int64_t> mass_offsets;
    std::vector<std::int64_t> first_token_blocks;
    std::vector<std::int64_t> request_offsets{0};
    std::vector<std::int64_t> request_positions;
    for (std::int64_t row = 0; row < rows; row++) {
        sequence_offsets.push_back(row * row_blocks);
        for (std::int64_t r = 0; r < s.requests; r++) {
            first_token_blocks.push_back(row * row_blocks + r * request_blocks + s.history / page_size);
            for (std::int64_t page = 0; page < request_blocks; page++) {
                ptrs.push_back(base + static_cast<std::int64_t>(ptrs.size()) * block_bytes);
                block_positions.push_back(page * page_size);
            }
            sequence_offsets.push_back(row * row_blocks + (r + 1) * request_blocks);
        }
        mass_offsets.push_back(row * row_blocks * max_decode_tokens * group);
        mass_offsets.push_back(row * row_blocks * max_decode_tokens);
    }
    for (std::int64_t r = 0; r < s.requests; r++) {
        request_offsets.push_back(request_offsets.back() + s.tokens_per_request);
        request_positions.push_back(s.history);
    }
    batch.tokens = request_offsets.back();
    batch.request_offsets = int32_tensor(request_offsets);
    batch.request_positions = int64_tensor(request_positions);
    batch.block_ptrs = int64_tensor(ptrs);
    batch.block_positions = int32_tensor(block_positions);
    batch.sequence_offsets = int32_tensor(sequence_offsets).view({rows, s.requests + 1});
    batch.mass_offsets = int64_tensor(mass_offsets).view({rows, 2});
    batch.first_token_blocks = int32_tensor(first_token_blocks).view({rows, s.requests});
    return batch;
}

const double attention_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

const pulsarlm::ops::rope_parameters attention_rope{
    .theta = rope_theta,
    .partial_rotary_factor = partial_rotary_factor,
    .llama3_scaling = std::nullopt,
};

const pulsarlm::ops::rope_parameters index_rope{
    .theta = index_theta,
    .partial_rotary_factor = index_partial_rotary_factor,
    .llama3_scaling = std::nullopt,
};

cuda_ops::token_list attention_tokens(const attention_batch& batch) {
    return cuda_ops::token_list{
        .request_offsets = batch.request_offsets,
        .request_rope_positions = batch.request_positions,
    };
}

cuda_ops::block_list attention_blocks(const attention_batch& batch, const at::Tensor& sequence_offsets) {
    return cuda_ops::block_list{
        .sequence_block_ptrs = batch.block_ptrs,
        .sequence_rope_positions = batch.block_positions,
        .sequence_offsets = sequence_offsets,
        .page_size = page_size,
    };
}

cuda_ops::written_block_list written_blocks(const attention_batch& batch, const at::Tensor& first_token_blocks) {
    return cuda_ops::written_block_list{
        .request_block_offsets = first_token_blocks,
        .sequence_block_ptrs = batch.block_ptrs,
        .page_size = page_size,
    };
}

void bench_gqa() {
    constexpr std::int64_t group = query_heads / kv_heads;
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, kv_heads, 1);
        const at::Tensor q = at::randn({batch.tokens, query_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor rope_turns = pulsarlm::ops::make_rope_turns(attention_rope, head_dim, q.device());
        const at::Tensor mass_weights = at::ones({batch.tokens}, on_gpu(at::kFloat));
        const std::optional<at::Tensor> k_norm_weight = at::ones({head_dim}, on_gpu(at::kFloat));
        at::Tensor counters = at::zeros({cuda_ops::attention::gqa_counters(batch.blocks)}, on_gpu(at::kInt));
        cuda_ops::mass_output mass{
            .request_mass_weights = mass_weights,
            .sequence_mass_offsets = batch.mass_offsets,
            .max_decode_tokens = max_decode_tokens,
            .mass_head_offset = 0,
            .mass_column_stride = group,
            .sequence_mass = at::zeros({batch.blocks * max_decode_tokens * group + 5}, on_gpu(at::kFloat)),
            .sequence_mass_norm = at::zeros({batch.blocks * max_decode_tokens + 5}, on_gpu(at::kFloat)),
        };
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::block_list blocks = attention_blocks(batch, batch.sequence_offsets);
        time_op("gqa", s.phase, s.name, [&] {
            cuda_ops::attention::gqa(
                q,
                tokens,
                blocks,
                batch.key_offset,
                batch.value_offset,
                max_context_window,
                rope_turns,
                attention_scale,
                k_norm_weight,
                mass,
                counters
            );
        });
    }
}

void bench_draft_gqa() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, kv_heads, 1);
        const at::Tensor q = at::randn({batch.tokens, query_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor rope_turns = pulsarlm::ops::make_rope_turns(attention_rope, head_dim, q.device());
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::block_list blocks = attention_blocks(batch, batch.sequence_offsets);
        time_op("draft_gqa", s.phase, s.name, [&] {
            cuda_ops::attention::draft_gqa(
                q,
                tokens,
                blocks,
                batch.key_offset,
                batch.value_offset,
                max_context_window,
                rope_turns,
                attention_scale
            );
        });
    }
}

void bench_swa() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, 1, kv_heads);
        const at::Tensor q = at::randn({batch.tokens, query_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor rope_turns = pulsarlm::ops::make_rope_turns(attention_rope, head_dim, q.device());
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::block_list blocks = attention_blocks(batch, batch.sequence_offsets.narrow(0, 0, 1));
        time_op("swa", s.phase, s.name, [&] {
            cuda_ops::attention::swa(
                q,
                tokens,
                blocks,
                kv_heads,
                batch.key_offset,
                batch.value_offset,
                max_context_window,
                rope_turns,
                attention_scale,
                swa_window
            );
        });
    }
}

void bench_write_kvs() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, kv_heads, 1);
        const at::Tensor keys = at::randn({batch.tokens, kv_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor values = at::randn({batch.tokens, kv_heads, head_dim}, on_gpu(at::kBFloat16));
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::written_block_list blocks = written_blocks(batch, batch.first_token_blocks);
        time_op("write_kvs", s.phase, s.name, [&] {
            cuda_ops::write_kvs(keys, values, tokens, blocks, batch.key_offset, batch.value_offset);
        });
    }
}

// The scale of the scores of the index queries, by the convention of the attention scale.
const double index_scale = 1.0 / std::sqrt(static_cast<double>(index_head_dim));

// The index keys start at the key offset of a block of an attention batch, and the key groups follow the index keys.
std::int64_t key_group_offset(const attention_batch& batch) {
    return batch.key_offset + page_size * index_head_dim * 2;
}

void bench_qsa() {
    constexpr std::int64_t group = query_heads / kv_heads;
    for (const request_shape& s : request_shapes) {
        // The rows of the KV heads, followed by the row of the index key layout.
        const attention_batch batch = make_attention_batch(s, kv_heads + 1, 1);
        const at::Tensor q = at::randn({batch.tokens, query_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor index_queries = at::randn({batch.tokens, index_heads, index_head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor rope_turns = pulsarlm::ops::make_rope_turns(attention_rope, head_dim, q.device());
        const at::Tensor index_rope_turns = pulsarlm::ops::make_rope_turns(index_rope, index_head_dim, q.device());
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::block_list blocks = attention_blocks(batch, batch.sequence_offsets.narrow(0, 0, kv_heads));
        const at::Tensor index_sequence_offsets = batch.sequence_offsets.narrow(0, kv_heads, 1);
        at::Tensor counters = at::zeros({cuda_ops::attention::qsa_counters(batch.blocks)}, on_gpu(at::kInt));
        cuda_ops::mass_output mass{
            .request_mass_weights = at::ones({batch.tokens}, on_gpu(at::kFloat)),
            .sequence_mass_offsets = batch.mass_offsets.narrow(0, 0, kv_heads),
            .max_decode_tokens = max_decode_tokens,
            .mass_head_offset = 0,
            .mass_column_stride = group,
            .sequence_mass = at::zeros({batch.blocks * max_decode_tokens * group + 5}, on_gpu(at::kFloat)),
            .sequence_mass_norm = at::zeros({batch.blocks * max_decode_tokens + 5}, on_gpu(at::kFloat)),
        };
        time_op("qsa", s.phase, s.name, [&] {
            cuda_ops::attention::qsa(
                q,
                index_queries,
                tokens,
                blocks,
                index_sequence_offsets,
                batch.key_offset,
                batch.value_offset,
                key_group_offset(batch),
                key_group_ratio,
                top_key_groups,
                max_context_window,
                rope_turns,
                attention_scale,
                index_rope_turns,
                index_scale,
                mass,
                counters
            );
        });
    }
}

void bench_draft_qsa() {
    for (const request_shape& s : request_shapes) {
        // The rows of the KV heads, followed by the row of the index key layout.
        const attention_batch batch = make_attention_batch(s, kv_heads + 1, 1);
        const at::Tensor q = at::randn({batch.tokens, query_heads, head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor index_queries = at::randn({batch.tokens, index_heads, index_head_dim}, on_gpu(at::kBFloat16));
        const at::Tensor rope_turns = pulsarlm::ops::make_rope_turns(attention_rope, head_dim, q.device());
        const at::Tensor index_rope_turns = pulsarlm::ops::make_rope_turns(index_rope, index_head_dim, q.device());
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::block_list blocks = attention_blocks(batch, batch.sequence_offsets.narrow(0, 0, kv_heads));
        const at::Tensor index_sequence_offsets = batch.sequence_offsets.narrow(0, kv_heads, 1);
        time_op("draft_qsa", s.phase, s.name, [&] {
            cuda_ops::attention::draft_qsa(
                q,
                index_queries,
                tokens,
                blocks,
                index_sequence_offsets,
                batch.key_offset,
                batch.value_offset,
                key_group_offset(batch),
                key_group_ratio,
                top_key_groups,
                max_context_window,
                rope_turns,
                attention_scale,
                index_rope_turns,
                index_scale
            );
        });
    }
}

void bench_write_keys() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, kv_heads, 1);
        const at::Tensor keys = at::randn({batch.tokens, kv_heads, head_dim}, on_gpu(at::kBFloat16));
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::written_block_list blocks = written_blocks(batch, batch.first_token_blocks);
        time_op("write_keys", s.phase, s.name, [&] { cuda_ops::write_keys(keys, tokens, blocks, batch.key_offset); });
    }
}

void bench_write_index_keys() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, 1, 1);
        const at::Tensor index_keys = at::randn({batch.tokens, index_head_dim}, on_gpu(at::kBFloat16));
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::written_block_list blocks = written_blocks(batch, batch.first_token_blocks.narrow(0, 0, 1));
        time_op("write_index_keys", s.phase, s.name, [&] {
            cuda_ops::write_index_keys(index_keys, tokens, blocks, batch.key_offset);
        });
    }
}

void bench_write_hidden_states() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, 1, 1);
        const at::Tensor hidden_states = at::randn({batch.tokens, hidden}, on_gpu(at::kBFloat16));
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::written_block_list blocks = written_blocks(batch, batch.first_token_blocks.narrow(0, 0, 1));
        time_op("write_hidden_states", s.phase, s.name, [&] {
            cuda_ops::write_hidden_states(hidden_states, tokens, blocks, batch.key_offset);
        });
    }
}

void bench_write_key_groups() {
    for (const request_shape& s : request_shapes) {
        const attention_batch batch = make_attention_batch(s, 1, 1);
        const at::Tensor norm_weight = at::ones({index_head_dim}, on_gpu(at::kFloat));
        const cuda_ops::token_list tokens = attention_tokens(batch);
        const cuda_ops::written_block_list blocks = written_blocks(batch, batch.first_token_blocks.narrow(0, 0, 1));
        time_op("write_key_groups", s.phase, s.name, [&] {
            cuda_ops::write_key_groups(
                tokens,
                blocks,
                key_group_ratio,
                batch.key_offset,
                key_group_offset(batch),
                norm_weight,
                rms_norm_eps,
                at::kBFloat16
            );
        });
    }
}

const std::vector<std::pair<std::string_view, void (*)()>> benchmarks = {
    {"rmsnorm", bench_rmsnorm},
    {"stream_rmsnorm", bench_stream_rmsnorm},
    {"stream_rmsnorm_linear", bench_stream_rmsnorm_linear},
    {"hyper_connection_mix", bench_hyper_connection_mix},
    {"gated_mul", bench_gated_mul},
    {"sigmoid_gated_add", bench_sigmoid_gated_add},
    {"gumbel_race", bench_gumbel_race},
    {"small_batch_linear", bench_small_batch_linear},
    {"gemm_fp8_marlin", bench_gemm_fp8_marlin},
    {"routed_experts", bench_routed_experts},
    {"gated_delta_rule", bench_gated_delta_rule},
    {"causal_conv", bench_causal_conv},
    {"gqa", bench_gqa},
    {"draft_gqa", bench_draft_gqa},
    {"qsa", bench_qsa},
    {"draft_qsa", bench_draft_qsa},
    {"swa", bench_swa},
    {"write_kvs", bench_write_kvs},
    {"write_keys", bench_write_keys},
    {"write_index_keys", bench_write_index_keys},
    {"write_hidden_states", bench_write_hidden_states},
    {"write_key_groups", bench_write_key_groups},
};

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string_view> selected(argv + 1, argv + argc);
    for (const std::string_view name : selected) {
        const bool known = std::any_of(benchmarks.begin(), benchmarks.end(), [&](const auto& benchmark) {
            return benchmark.first == name;
        });
        if (!known) {
            std::fprintf(stderr, "unknown op %.*s, the ops are", static_cast<int>(name.size()), name.data());
            for (const auto& [op, run] : benchmarks) {
                std::fprintf(stderr, " %.*s", static_cast<int>(op.size()), op.data());
            }
            std::fprintf(stderr, "\n");
            return 2;
        }
    }
    c10::cuda::CUDAGuard guard(0);
    at::manual_seed(0);
    std::printf("op,phase,shape,median_us,p10_us,p90_us\n");
    for (const auto& [op, run] : benchmarks) {
        if (selected.empty() || std::find(selected.begin(), selected.end(), op) != selected.end()) {
            run();
        }
    }
    return 0;
}
