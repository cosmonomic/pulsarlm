#include "pulsarlm/ops/cuda/gated_deltanet.hpp"

#include "pulsarlm/ops/cuda/synchronization.cuh"
#include "pulsarlm/ops/cuda/device.hpp"
#include "pulsarlm/ops/cuda/device_math.cuh"
#include "pulsarlm/ops/cuda/dispatch.hpp"
#include "pulsarlm/ops/cuda/global_loads.cuh"
#include "pulsarlm/ops/cuda/launch.cuh"
#include "pulsarlm/ops/cuda/recurrent_requests.cuh"
#include "pulsarlm/ops/cuda/reductions.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>

namespace pulsarlm::ops::cuda {
namespace {

// Value columns per delta rule CTA.
constexpr int columns = 16;

}  // namespace

namespace kernel {

// weight * RMSNorm(o) * activation(z) of each value head's output o.
template <typename scalar_type> struct output_gate {
    const scalar_type* z;
    int64_t z_row_stride;
    const scalar_type* weight;
    float eps;
};

// y = weight * RMSNorm(x) * activation_function(z) over dim elements, the normalized x and its product with weight
// each rounded to scalar_type, the CTA's threads striding them. blockDim.x is a power of two and sums holds blockDim.x
// floats. y may be x.
template <typename scalar_type, float (*activation_function)(float)>
__device__ void gate_row(
    const scalar_type* x,
    const scalar_type* __restrict__ z,
    const output_gate<scalar_type>& gate,
    scalar_type* y,
    int dim,
    float* sums
) {
    float local = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = static_cast<float>(x[i]);
        local += v * v;
    }
    const float inv_rms = rsqrtf(cta_sum(local, sums) / static_cast<float>(dim) + gate.eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float normed = rounded<scalar_type>(static_cast<float>(x[i]) * inv_rms);
        const float scaled = rounded<scalar_type>(static_cast<float>(ldg(gate.weight + i)) * normed);
        const float g = static_cast<float>(ldg(z + i));
        y[i] = static_cast<scalar_type>(scaled * activation_function(g));
    }
}

// The inputs that every delta rule kernel shares. The state of a request is fp32 [value_heads, key dim, value_dim] at
// state_offset bytes in a block.
struct delta_rule_inputs {
    const float* dt_bias;
    const float* neg_a;
    recurrent_requests requests;
    int64_t state_offset;
    int key_heads;
    int value_heads;
    int value_dim;
    float key_dim_sqrt;
    int64_t gate_row_stride;
};

// The place of work item item in the batch: request r, value head head, value columns [first_column, first_column +
// columns).
struct delta_rule_block {
    int r;
    int head;
    int first_column;
    int key_head;
    int key_dim;
    int channels;
    int64_t state_offset;

    __device__ delta_rule_block(const delta_rule_inputs& p, int key_head_dim, int item) {
        const int column_tiles = p.value_dim / columns;
        r = item / (p.value_heads * column_tiles);
        head = item / column_tiles % p.value_heads;
        first_column = item % column_tiles * columns;
        key_head = head / (p.value_heads / p.key_heads);
        key_dim = p.key_heads * key_head_dim;
        channels = 2 * key_dim + p.value_heads * p.value_dim;
        state_offset = static_cast<int64_t>(head) * key_head_dim * p.value_dim + first_column;
    }

    // The block's part of the state in the block at block_ptr.
    __device__ float* state(const delta_rule_inputs& p, int64_t block_ptr) const {
        return reinterpret_cast<float*>(block_ptr + p.state_offset) + state_offset;
    }
};

// log(gain) = neg_a * softplus(a + dt_bias), Hugging Face's softplus threshold 20 included.
__device__ __forceinline__ float compute_log_decay(float a, const delta_rule_inputs& p, int head) {
    const float shifted = a + ldg(p.dt_bias + head);
    return (shifted > 20.0f ? shifted : log1pf(expf(shifted))) * ldg(p.neg_a + head);
}

// fn(i) for each i < COUNT, spread over the CTA's THREADS threads, its loop unrolled so that loads issue together.
template <int count, int threads, typename Fn> __device__ __forceinline__ void for_each_index(Fn&& fn) {
#pragma unroll
    for (int r = 0; r < (count + threads - 1) / threads; r++) {
        const int i = r * threads + static_cast<int>(threadIdx.x);
        if (count % threads == 0 || i < count) {
            fn(i);
        }
    }
}

}  // namespace kernel

namespace {

constexpr int step_lanes = 8;
constexpr int step_threads = columns * step_lanes;

}  // namespace

namespace kernel {

template <typename scalar_type> struct delta_rule_step_params {
    const scalar_type* x;
    const scalar_type* a;
    const scalar_type* b;
    delta_rule_inputs rule;
    output_gate<scalar_type> gate;
    int32_t* head_counters;
    scalar_type* out;
};

// The input tokens of each request with between 1 and draft_slots input tokens, one after another, the state after
// each input token t written into slot draft_slots - n + t. One CTA per (request, value head, run of value columns);
// step_lanes lanes keep a column, lane l of them its rows 32 i + 4 l + e, e < 4. The last CTA of a (request, value
// head) to finish gates the head's outputs.
template <typename scalar_type, int key_dim, float (*activation_function)(float)>
__global__ void __launch_bounds__(step_threads) delta_rule_step(const delta_rule_step_params<scalar_type> step) {
    wait_for_prior_kernels();
    allow_next_kernel();
    constexpr int quads = key_dim / 32;
    const delta_rule_inputs& p = step.rule;
    const scalar_type* __restrict__ x = step.x;
    const scalar_type* __restrict__ a = step.a;
    const scalar_type* __restrict__ b = step.b;
    scalar_type* out = step.out;
    const delta_rule_block block(p, key_dim, static_cast<int>(blockIdx.x));
    if (!p.requests.stepped(block.r)) {
        return;
    }
    const int block_column = threadIdx.x / step_lanes;
    const int row_lane = threadIdx.x % step_lanes;
    const int column = block.first_column + block_column;
    const int first = p.requests.first_token(block.r);
    const int count = p.requests.token_count(block.r);
    const int page_end = p.requests.page_end_tokens(block.r);
    auto compute_row = [&](int quad, int e) { return 32 * quad + 4 * row_lane + e; };
    auto head_out = [&](int t) {
        return out + (static_cast<int64_t>(first + t) * p.value_heads + block.head) * p.value_dim;
    };
    auto store = [&](float* line, const float (&values)[quads][4]) {
#pragma unroll
        for (int quad = 0; quad < quads; quad++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                line[static_cast<int64_t>(compute_row(quad, e)) * p.value_dim] = values[quad][e];
            }
        }
    };

    float state[quads][4];
    const bool zero = p.requests.starts_from_zero(block.r);
    const float* start = block.state(p, p.requests.last_slot(block.r)) + block_column;
#pragma unroll
    for (int quad = 0; quad < quads; quad++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            state[quad][e] = zero ? 0.0f : start[static_cast<int64_t>(compute_row(quad, e)) * p.value_dim];
        }
    }
    for (int t = 0; t < count; t++) {
        const int64_t token = first + t;
        const scalar_type* row = x + token * block.channels;
        float q[quads][4];
        float k[quads][4];
        float qq = 0.0f;
        float kk = 0.0f;
        float qk = 0.0f;
#pragma unroll
        for (int quad = 0; quad < quads; quad++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int dim = block.key_head * key_dim + compute_row(quad, e);
                q[quad][e] = static_cast<float>(ldg(row + dim));
                k[quad][e] = static_cast<float>(ldg(row + block.key_dim + dim));
                qq += q[quad][e] * q[quad][e];
                kk += k[quad][e] * k[quad][e];
                qk += q[quad][e] * k[quad][e];
            }
        }
        const float v = static_cast<float>(ldg(row + 2 * block.key_dim + block.head * p.value_dim + column));
        const int64_t gate = token * p.gate_row_stride + block.head;
        const float gain = expf(compute_log_decay(static_cast<float>(ldg(a + gate)), p, block.head));
        const float beta = rounded_sigmoid<scalar_type>(static_cast<float>(ldg(b + gate)));
        const float q_scale = rsqrtf(lane_sum<step_lanes>(qq) + 1e-6f) / p.key_dim_sqrt;
        const float k_scale = rsqrtf(lane_sum<step_lanes>(kk) + 1e-6f);
        qk = lane_sum<step_lanes>(qk) * q_scale * k_scale;

        float k_state = 0.0f;
        float q_state = 0.0f;
#pragma unroll
        for (int quad = 0; quad < quads; quad++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                k[quad][e] *= k_scale;
                k_state += k[quad][e] * state[quad][e];
                q_state += q[quad][e] * q_scale * state[quad][e];
            }
        }
        k_state = lane_sum<step_lanes>(k_state);
        q_state = lane_sum<step_lanes>(q_state);
        const float delta = (v - gain * k_state) * beta;
#pragma unroll
        for (int quad = 0; quad < quads; quad++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                state[quad][e] = state[quad][e] * gain + k[quad][e] * delta;
            }
        }
        store(block.state(p, p.requests.token_slot(block.r, t)) + block_column, state);
        if (t + 1 == page_end) {
            store(block.state(p, p.requests.page_end_block(block.r)) + block_column, state);
        }
        if (row_lane == 0) {
            head_out(t)[column] = static_cast<scalar_type>(gain * q_state + qk * delta);
        }
    }
    const int64_t head_row = static_cast<int64_t>(block.r) * p.value_heads + block.head;
    if (last_to_arrive(step.head_counters + head_row, p.value_dim / columns)) {
        __shared__ float sums[step_threads];
        for (int t = 0; t < count; t++) {
            const scalar_type* z = step.gate.z + (first + t) * step.gate.z_row_stride + block.head * p.value_dim;
            gate_row<scalar_type, activation_function>(head_out(t), z, step.gate, head_out(t), p.value_dim, sums);
            __syncthreads();
        }
    }
}

}  // namespace kernel

namespace {

constexpr int chunk_threads = 256;
constexpr int solve_lanes = 8;

}  // namespace

namespace kernel {

template <typename scalar_type> struct delta_rule_chunk_params {
    const scalar_type* x;
    const scalar_type* a;
    const scalar_type* b;
    delta_rule_inputs rule;
    scalar_type* out;
};

// The chunked CTA's shared memory, in floats. Query and key rows lie row_stride apart.
template <int key_dim> struct delta_rule_chunk_tile {
    static constexpr int chunk = key_dim > 128 ? 16 : 32;
    static constexpr int row_stride = key_dim + 4;
    static constexpr int queries = 0;
    static constexpr int keys = queries + chunk * row_stride;
    static constexpr int state = keys + chunk * row_stride;
    static constexpr int deltas = state + key_dim * columns;
    static constexpr int remembered = deltas + chunk * columns;
    static constexpr int outputs = remembered + chunk * columns;
    static constexpr int key_key = outputs + chunk * columns;
    static constexpr int query_key = key_key + chunk * chunk;
    static constexpr int decay = query_key + chunk * chunk;
    static constexpr int beta = decay + chunk;
    static constexpr int tail_decay = beta + chunk;
    static constexpr size_t bytes = (tail_decay + chunk) * sizeof(float);
};

__device__ __forceinline__ float component(const float4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__device__ __forceinline__ float4& vector_at(float* data, int index) {
    return *reinterpret_cast<float4*>(data + index);
}

__device__ __forceinline__ float dot(const float4& l, const float4& r) {
    return l.x * r.x + l.y * r.y + l.z * r.z + l.w * r.w;
}

// The work item (request, value head, run of value columns) of a request with more than draft_slots input tokens, over
// the input tokens of the request in chunks that end at its page end. With cum_i the summed log decay of the chunk's tokens up to i and S the state before the chunk, its deltas
// are u_i = beta_i (v_i - e^cum_i k_i.S - sum_{j < i} e^(cum_i - cum_j) (k_i.k_j) u_j), its outputs
// o_i = e^cum_i q_i.S + sum_{j <= i} e^(cum_i - cum_j) (q_i.k_j) u_j and the state after it
// e^cum_last S + sum_j e^(cum_last - cum_j) k_j u_j.
template <typename scalar_type, int key_dim>
__device__ void run_chunked_item(const delta_rule_chunk_params<scalar_type>& chunked, const delta_rule_block& block) {
    const delta_rule_inputs& p = chunked.rule;
    const scalar_type* __restrict__ x = chunked.x;
    const scalar_type* __restrict__ a = chunked.a;
    const scalar_type* __restrict__ b = chunked.b;
    scalar_type* __restrict__ out = chunked.out;
    using tile = delta_rule_chunk_tile<key_dim>;
    constexpr int chunk = tile::chunk;
    constexpr int row_stride = tile::row_stride;
    extern __shared__ float4 shared_vectors[];
    float* shared = reinterpret_cast<float*>(shared_vectors);
    float* queries = shared + tile::queries;
    float* keys = shared + tile::keys;
    float* state = shared + tile::state;
    float* deltas = shared + tile::deltas;
    float* remembered = shared + tile::remembered;
    float* outputs = shared + tile::outputs;
    float* key_key = shared + tile::key_key;
    float* query_key = shared + tile::query_key;
    float* decay = shared + tile::decay;
    float* beta = shared + tile::beta;
    float* tail_decay = shared + tile::tail_decay;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int first = p.requests.first_token(block.r);
    const int n = p.requests.token_count(block.r);
    const int page_end = p.requests.page_end_tokens(block.r);
    auto line_index = [&](int i) {
        return static_cast<int64_t>(i / (columns / 4)) * p.value_dim + i % (columns / 4) * 4;
    };
    auto store_state = [&](float* line) {
        for_each_index<key_dim * columns / 4, chunk_threads>([&](int i) {
            *reinterpret_cast<float4*>(line + line_index(i)) = vector_at(state, 4 * i);
        });
    };

    constexpr int state_items = chunk / 4 * (columns / 2);
    constexpr int pair_items = chunk / 4 * (chunk / 4 + 1);
    int tokens = 0;
    // 2 tokens x 4 keys of the decayed k_i.k_j (j < i), stored at [j][i], or q_i.k_j (j <= i), stored at [i][j].
    // Row pair r covers tokens 2r and 2r + 1, which reach key quads 0 to (2r + 1) / 4.
    auto decayed_pairs = [&](bool key_rows, int pair) {
        int r = 0;
        while (pair >= (2 * r + 1) / 4 + 1) {
            pair -= (2 * r + 1) / 4 + 1;
            r++;
        }
        const int i0 = 2 * r;
        const int j0 = 4 * pair;
        if (i0 >= tokens) {
            return;
        }
        const float* rows = key_rows ? keys : queries;
        float sum[2][4] = {};
#pragma unroll 4
        for (int d = 0; d < key_dim; d += 4) {
            const float4 row[2] = {
                *reinterpret_cast<const float4*>(rows + i0 * row_stride + d),
                *reinterpret_cast<const float4*>(rows + (i0 + 1) * row_stride + d),
            };
            for (int j = 0; j < 4; j++) {
                const float4 key = *reinterpret_cast<const float4*>(keys + (j0 + j) * row_stride + d);
                sum[0][j] += dot(row[0], key);
                sum[1][j] += dot(row[1], key);
            }
        }
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 4; j++) {
                const int row_token = i0 + i;
                const int key_token = j0 + j;
                const bool kept = key_rows ? key_token < row_token : key_token <= row_token;
                const float value = kept ? expf(decay[row_token] - decay[key_token]) * sum[i][j] : 0.0f;
                if (key_rows) {
                    key_key[key_token * chunk + row_token] = value;
                } else {
                    query_key[row_token * chunk + key_token] = value;
                }
            }
        }
    };

    const bool zero = p.requests.starts_from_zero(block.r);
    const float* start = block.state(p, p.requests.last_slot(block.r));
    for_each_index<key_dim * columns / 4, chunk_threads>([&](int i) {
        vector_at(state, 4 * i) = zero ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                       : *reinterpret_cast<const float4*>(start + line_index(i));
    });
    for (int chunk_first = 0; chunk_first < n;) {
        const int chunk_end = min(min(chunk_first + chunk, n), chunk_first < page_end ? page_end : n);
        tokens = chunk_end - chunk_first;
        const scalar_type* chunk_x = x + static_cast<int64_t>(first + chunk_first) * block.channels;
        for_each_index<chunk * key_dim, chunk_threads>([&](int i) {
            const int t = i / key_dim;
            const int d = i % key_dim;
            const scalar_type* query = chunk_x + static_cast<int64_t>(t) * block.channels + block.key_head * key_dim +
                d;
            queries[t * row_stride + d] = t < tokens ? static_cast<float>(ldg(query)) : 0.0f;
            keys[t * row_stride + d] = t < tokens ? static_cast<float>(ldg(query + block.key_dim)) : 0.0f;
        });
        for_each_index<chunk * columns, chunk_threads>([&](int i) {
            const int t = i / columns;
            const int64_t value = static_cast<int64_t>(t) * block.channels + 2 * block.key_dim +
                block.head * p.value_dim + block.first_column + i % columns;
            deltas[i] = t < tokens ? static_cast<float>(ldg(chunk_x + value)) : 0.0f;
        });
        if (threadIdx.x < chunk) {
            const int t = threadIdx.x;
            const int64_t gate = static_cast<int64_t>(first + chunk_first + t) * p.gate_row_stride + block.head;
            decay[t] = t < tokens ? compute_log_decay(static_cast<float>(ldg(a + gate)), p, block.head) : 0.0f;
            beta[t] = t < tokens ? rounded_sigmoid<scalar_type>(static_cast<float>(ldg(b + gate))) : 0.0f;
        }
        __syncthreads();

        if (warp == 0) {
            float cum = lane < chunk ? decay[lane] : 0.0f;
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float before = __shfl_up_sync(0xffffffffu, cum, offset);
                if (lane >= offset) {
                    cum += before;
                }
            }
            if (lane < chunk) {
                decay[lane] = cum;
            }
        }
#pragma unroll
        for (int u = 0; u < chunk / (chunk_threads / 32); u++) {
            const int t = u * (chunk_threads / 32) + warp;
            if (t >= tokens) {
                break;
            }
            float qq = 0.0f;
            float kk = 0.0f;
            for (int d = lane; d < key_dim; d += 32) {
                qq += queries[t * row_stride + d] * queries[t * row_stride + d];
                kk += keys[t * row_stride + d] * keys[t * row_stride + d];
            }
            const float q_scale = rsqrtf(lane_sum<32>(qq) + 1e-6f) / p.key_dim_sqrt;
            const float k_scale = rsqrtf(lane_sum<32>(kk) + 1e-6f);
            for (int d = lane; d < key_dim; d += 32) {
                queries[t * row_stride + d] = queries[t * row_stride + d] * q_scale;
                keys[t * row_stride + d] = keys[t * row_stride + d] * k_scale;
            }
        }
        __syncthreads();

        if (threadIdx.x < chunk) {
            const int t = threadIdx.x;
            tail_decay[t] = t < tokens ? expf(decay[tokens - 1] - decay[t]) : 0.0f;
        }
        // Items: 4 tokens x 2 columns of e^cum_i k_i.S or e^cum_i q_i.S, then the decayed k_i.k_j with j < i.
        for (int item = threadIdx.x; item < 2 * state_items + pair_items; item += blockDim.x) {
            if (item >= 2 * state_items) {
                decayed_pairs(true, item - 2 * state_items);
                continue;
            }
            const int t0 = item % state_items / (columns / 2) * 4;
            const int c0 = item % (columns / 2) * 2;
            if (t0 >= tokens) {
                continue;
            }
            const float* rows = item < state_items ? keys : queries;
            float sum[4][2] = {};
#pragma unroll 4
            for (int d = 0; d < key_dim; d += 4) {
                float4 row[4];
                for (int i = 0; i < 4; i++) {
                    row[i] = *reinterpret_cast<const float4*>(rows + (t0 + i) * row_stride + d);
                }
                for (int e = 0; e < 4; e++) {
                    const float2 column = *reinterpret_cast<const float2*>(state + (d + e) * columns + c0);
                    for (int i = 0; i < 4; i++) {
                        sum[i][0] += component(row[i], e) * column.x;
                        sum[i][1] += component(row[i], e) * column.y;
                    }
                }
            }
            float* target = item < state_items ? remembered : outputs;
            for (int i = 0; i < 4; i++) {
                const float gain = expf(decay[t0 + i]);
                target[(t0 + i) * columns + c0] = gain * sum[i][0];
                target[(t0 + i) * columns + c0 + 1] = gain * sum[i][1];
            }
        }
        __syncthreads();

        // solve_lanes lanes per column solve its deltas, lane g of them keeping rows g + solve_lanes m, while the other
        // warps compute the decayed q_i.k_j with j <= i.
        if (threadIdx.x < columns * solve_lanes) {
            const int c = threadIdx.x / solve_lanes;
            const int g = threadIdx.x % solve_lanes;
            constexpr int owned = chunk / solve_lanes;
            float residual[owned];
#pragma unroll
            for (int m = 0; m < owned; m++) {
                const int i = g + solve_lanes * m;
                residual[m] = deltas[i * columns + c] - remembered[i * columns + c];
            }
#pragma unroll
            for (int j = 0; j < chunk; j++) {
                if (j >= tokens) {
                    break;
                }
                const float
                    delta = __shfl_sync(0xffffffffu, beta[j] * residual[j / solve_lanes], j % solve_lanes, solve_lanes);
                if (g == j % solve_lanes) {
                    deltas[j * columns + c] = delta;
                }
#pragma unroll
                for (int m = 0; m < owned; m++) {
                    const int i = g + solve_lanes * m;
                    if (i > j) {
                        residual[m] -= key_key[j * chunk + i] * delta;
                    }
                }
            }
        } else {
            for (int item = threadIdx.x - columns * solve_lanes; item < pair_items;
                 item += chunk_threads - columns * solve_lanes) {
                decayed_pairs(false, item);
            }
        }
        __syncthreads();

        // Items: 4 rows x 4 columns of the state, then 1 token x 4 columns of the outputs.
        constexpr int update_items = key_dim / 4 * (columns / 4);
        const float chunk_decay = expf(decay[tokens - 1]);
        for (int item = threadIdx.x; item < update_items + chunk * (columns / 4); item += blockDim.x) {
            if (item < update_items) {
                const int r0 = item / (columns / 4) * 4;
                const int c0 = item % (columns / 4) * 4;
                float4 sum[4];
                for (int i = 0; i < 4; i++) {
                    const float4 old = vector_at(state, (r0 + i) * columns + c0);
                    sum[i] = make_float4(
                        old.x * chunk_decay,
                        old.y * chunk_decay,
                        old.z * chunk_decay,
                        old.w * chunk_decay
                    );
                }
#pragma unroll 4
                for (int j = 0; j < tokens; j++) {
                    const float4 key = *reinterpret_cast<const float4*>(keys + j * row_stride + r0);
                    const float4 delta = vector_at(deltas, j * columns + c0);
                    for (int i = 0; i < 4; i++) {
                        const float weight = tail_decay[j] * component(key, i);
                        sum[i].x += weight * delta.x;
                        sum[i].y += weight * delta.y;
                        sum[i].z += weight * delta.z;
                        sum[i].w += weight * delta.w;
                    }
                }
                for (int i = 0; i < 4; i++) {
                    vector_at(state, (r0 + i) * columns + c0) = sum[i];
                }
            } else {
                const int i = (item - update_items) / (columns / 4);
                const int c0 = (item - update_items) % (columns / 4) * 4;
                if (i >= tokens) {
                    continue;
                }
                float4 sum = vector_at(outputs, i * columns + c0);
                for (int j = 0; j <= i; j++) {
                    const float weight = query_key[i * chunk + j];
                    const float4 delta = vector_at(deltas, j * columns + c0);
                    sum.x += weight * delta.x;
                    sum.y += weight * delta.y;
                    sum.z += weight * delta.z;
                    sum.w += weight * delta.w;
                }
                vector_at(outputs, i * columns + c0) = sum;
            }
        }
        __syncthreads();

        for (int i = threadIdx.x; i < tokens * columns; i += blockDim.x) {
            const int64_t token = first + chunk_first + i / columns;
            out[(token * p.value_heads + block.head) * p.value_dim + block.first_column +
                i % columns] = static_cast<scalar_type>(outputs[i]);
        }
        if (chunk_end == page_end) {
            store_state(block.state(p, p.requests.page_end_block(block.r)));
        }
        chunk_first = chunk_end;
    }
    store_state(block.state(p, p.requests.last_slot(block.r)));
}

// The CTAs claim the work items (request, value head, run of value columns) of the requests with more than draft_slots
// input tokens from counters[0] in turn. The list of those requests follows the tile in dynamic shared memory.
template <typename scalar_type, int key_dim>
__global__ void __launch_bounds__(
    chunk_threads
) delta_rule_chunk(const delta_rule_chunk_params<scalar_type> chunked, int32_t* counters) {
    wait_for_prior_kernels();
    allow_next_kernel();
    const delta_rule_inputs& p = chunked.rule;
    extern __shared__ float4 shared_vectors[];
    int* chunked_requests = reinterpret_cast<int*>(shared_vectors) +
        delta_rule_chunk_tile<key_dim>::bytes / sizeof(int);
    __shared__ int warp_sums[chunk_threads / 32];
    int chunked_count = 0;
    for (int first = 0; first < p.requests.requests; first += chunk_threads) {
        const int r = first + static_cast<int>(threadIdx.x);
        const int listed = r < p.requests.requests && p.requests.chunked(r) ? 1 : 0;
        const int before = cta_exclusive_sum<chunk_threads>(listed, warp_sums);
        if (listed == 1) {
            chunked_requests[chunked_count + before] = r;
        }
        chunked_count += __syncthreads_count(listed);
    }
    const int request_items = p.value_heads * (p.value_dim / columns);
    const int items = chunked_count * request_items;
    for (int k = claim_cta(counters); k < items; k = claim_cta(counters)) {
        const delta_rule_block block(
            p,
            key_dim,
            chunked_requests[k / request_items] * request_items + k % request_items
        );
        run_chunked_item<scalar_type, key_dim>(chunked, block);
        // The next item writes the shared state tile, which the last stores of this item read.
        __syncthreads();
    }
    release_cta(counters);
}

template <typename scalar_type> struct gate_outputs_params {
    scalar_type* out;  // [input tokens, value_heads, value_dim]
    output_gate<scalar_type> gate;
    recurrent_requests requests;
    int value_heads;
    int value_dim;
};

// One CTA per (input token, value head) of out, gated in place for the input tokens of the requests with more than
// draft_slots input tokens. blockDim.x is a power of two.
template <typename scalar_type, float (*activation_function)(float)>
__global__ void gate_outputs(const gate_outputs_params<scalar_type> p) {
    wait_for_prior_kernels();
    allow_next_kernel();
    extern __shared__ float sums[];
    const int token = static_cast<int>(blockIdx.x / p.value_heads);
    const int head = static_cast<int>(blockIdx.x % p.value_heads);
    if (!p.requests.real_token(token) || !p.requests.chunked(p.requests.find_request(token))) {
        return;
    }
    scalar_type* row = p.out + static_cast<int64_t>(blockIdx.x) * p.value_dim;
    gate_row<scalar_type, activation_function>(
        row,
        p.gate.z + token * p.gate.z_row_stride + head * p.value_dim,
        p.gate,
        row,
        p.value_dim,
        sums
    );
}

}  // namespace kernel

namespace {

using supported_key_dims = dim_list<"key head dim", 32, 64, 128, 256>;

/*!
 * @brief Checks the token inputs of gated_delta_rule: x, a and b, dt_bias and neg_a, z and norm_weight.
 */
void check_delta_rule_inputs(
    const char* op,
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const at::Tensor& z,
    const at::Tensor& norm_weight
) {
    TORCH_CHECK(
        x.is_cuda() && a.is_cuda() && b.is_cuda() && dt_bias.is_cuda() && neg_a.is_cuda() && z.is_cuda() &&
            norm_weight.is_cuda(),
        op,
        ": all tensors must be CUDA tensors"
    );
    check_on_current_device(op, {x, a, b, dt_bias, neg_a, z, norm_weight});
    TORCH_CHECK(
        x.dim() == 2 && x.is_contiguous() && x.size(0) <= int32_max && x.size(1) <= int32_max,
        op,
        ": x must be contiguous [input tokens, channels]"
    );
    const int64_t tokens = x.size(0);
    const int64_t value_heads = a.dim() == 2 ? a.size(1) : 0;
    for (const at::Tensor* gate : {&a, &b}) {
        TORCH_CHECK(
            gate->scalar_type() == x.scalar_type() && gate->dim() == 2 && gate->size(0) == tokens &&
                gate->size(1) == value_heads && gate->stride(1) == 1 && gate->stride(0) == a.stride(0),
            op,
            ": a and b must be [input tokens, value heads] in the dtype of x, each row contiguous, their rows equally "
            "far apart"
        );
    }
    for (const at::Tensor* head_values : {&dt_bias, &neg_a}) {
        TORCH_CHECK(
            head_values->scalar_type() == at::kFloat && head_values->dim() == 1 &&
                head_values->size(0) == value_heads && head_values->is_contiguous(),
            op,
            ": dt_bias and neg_a must be contiguous fp32 [value heads]"
        );
    }
    TORCH_CHECK(
        norm_weight.scalar_type() == x.scalar_type() && norm_weight.dim() == 1 && norm_weight.is_contiguous(),
        op,
        ": norm_weight must be contiguous [value dim] in the dtype of x"
    );
    TORCH_CHECK(
        z.scalar_type() == x.scalar_type() && z.dim() == 2 && z.size(0) == tokens &&
            z.size(1) == value_heads * norm_weight.size(0) && z.stride(1) == 1,
        op,
        ": z must be [input tokens, value heads × value dim] in the dtype of x, each row contiguous"
    );
}

template <float (*activation_function)(float)>
at::Tensor launch_gated_delta_rule(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const at::Tensor& request_offsets,
    const at::Tensor& request_history_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
) {
    const char* op = "gated_delta_rule";
    check_delta_rule_inputs(op, x, a, b, dt_bias, neg_a, z, norm_weight);
    const kernel::recurrent_requests requests = check_recurrent_requests(
        op,
        request_offsets,
        request_history_positions,
        sequence_block_ptrs,
        sequence_offsets,
        page_size,
        draft_slots,
        state_offset
    );
    const int64_t tokens = x.size(0);
    const int64_t value_heads = a.size(1);
    const int64_t value_dim = norm_weight.size(0);
    TORCH_CHECK(key_heads >= 1, op, ": key_heads must be positive");
    assert(value_heads % key_heads == 0);
    const int64_t key_channels = x.size(1) - value_heads * value_dim;
    TORCH_CHECK(
        key_channels > 0 && key_channels % (2 * key_heads) == 0,
        op,
        ": x must be [input tokens, 2 × key_heads × key dim + value heads × value dim]"
    );
    const int64_t key_dim = key_channels / (2 * key_heads);
    TORCH_CHECK(
        value_dim >= columns && value_dim % columns == 0,
        op,
        ": unsupported value dim ",
        value_dim,
        " (supported: multiples of ",
        columns,
        ")"
    );
    const int64_t requests_count = requests.requests;
    TORCH_CHECK(
        tokens * value_heads <= int32_max && requests_count * value_heads * (value_dim / columns) <= int32_max,
        op,
        ": too many input tokens, requests or heads"
    );
    TORCH_CHECK(
        counters.is_cuda() && counters.device() == x.device() && counters.scalar_type() == at::kInt &&
            counters.is_contiguous() && counters.numel() >= gated_delta_rule_counters(requests_count, value_heads),
        op,
        ": counters must be contiguous int32 on the device of x, at least gated_delta_rule_counters of them"
    );
    at::Tensor gated = at::empty({tokens, value_heads * value_dim}, x.options());
    if (requests_count == 0) {
        return gated;
    }
    const kernel::delta_rule_inputs rule{
        .dt_bias = dt_bias.const_data_ptr<float>(),
        .neg_a = neg_a.const_data_ptr<float>(),
        .requests = requests,
        .state_offset = state_offset,
        .key_heads = static_cast<int>(key_heads),
        .value_heads = static_cast<int>(value_heads),
        .value_dim = static_cast<int>(value_dim),
        .key_dim_sqrt = static_cast<float>(std::sqrt(static_cast<double>(key_dim))),
        .gate_row_stride = a.stride(0),
    };
    const auto ctas = static_cast<int>(requests_count * value_heads * (value_dim / columns));
    int gate_threads = 1;
    while (gate_threads < std::min<int64_t>(1024, value_dim)) {
        gate_threads <<= 1;
    }
    dispatch<recurrent_dtypes, supported_key_dims>(op, {x.scalar_type(), key_dim}, [&](auto dtype, auto key_dim) {
        using scalar_type = typename decltype(dtype)::type;
        const scalar_type* x_data = x.const_data_ptr<scalar_type>();
        const scalar_type* a_data = a.const_data_ptr<scalar_type>();
        const scalar_type* b_data = b.const_data_ptr<scalar_type>();
        scalar_type* out_data = gated.mutable_data_ptr<scalar_type>();
        const kernel::output_gate<scalar_type> gate{
            .z = z.const_data_ptr<scalar_type>(),
            .z_row_stride = z.stride(0),
            .weight = norm_weight.const_data_ptr<scalar_type>(),
            .eps = static_cast<float>(eps),
        };
        constexpr auto chunk_kernel = &kernel::delta_rule_chunk<scalar_type, key_dim>;
        const cta_shape chunk_shape{
            .threads = chunk_threads,
            .smem = kernel::delta_rule_chunk_tile<key_dim>::bytes + requests_count * sizeof(int),
        };
        TORCH_CHECK(
            fits_shared_memory(chunk_shape.smem),
            op,
            ": too many requests for the shared memory of the device"
        );
        launch<&kernel::delta_rule_step<scalar_type, key_dim, activation_function>>(
            dependent,
            ctas,
            step_threads,
            kernel::delta_rule_step_params<scalar_type>{
                .x = x_data,
                .a = a_data,
                .b = b_data,
                .rule = rule,
                .gate = gate,
                .head_counters = counters.mutable_data_ptr<int32_t>(),
                .out = out_data,
            }
        );
        // At most tokens / (draft_slots + 1) requests have more than draft_slots input tokens.
        const int64_t max_chunked_items = std::min(requests_count, tokens / (draft_slots + 1)) * value_heads *
            (value_dim / columns);
        launch<chunk_kernel>(
            dependent,
            std::max<int64_t>(1, std::min(max_chunked_items, resident_ctas<chunk_kernel>(chunk_shape))),
            chunk_shape,
            kernel::delta_rule_chunk_params<scalar_type>{
                .x = x_data,
                .a = a_data,
                .b = b_data,
                .rule = rule,
                .out = out_data,
            },
            counters.mutable_data_ptr<int32_t>() + requests_count * value_heads
        );
        if (tokens > 0) {
            launch<&kernel::gate_outputs<scalar_type, activation_function>>(
                dependent,
                tokens * value_heads,
                cta_shape{.threads = static_cast<unsigned>(gate_threads), .smem = gate_threads * sizeof(float)},
                kernel::gate_outputs_params<scalar_type>{
                    .out = out_data,
                    .gate = gate,
                    .requests = requests,
                    .value_heads = static_cast<int>(value_heads),
                    .value_dim = static_cast<int>(value_dim),
                }
            );
        }
    });
    return gated;
}

}  // namespace

template <>
at::Tensor gated_delta_rule<activation::silu>(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const at::Tensor& request_offsets,
    const at::Tensor& request_history_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
) {
    return launch_gated_delta_rule<kernel::silu>(
        x,
        a,
        b,
        dt_bias,
        neg_a,
        request_offsets,
        request_history_positions,
        sequence_block_ptrs,
        sequence_offsets,
        page_size,
        draft_slots,
        state_offset,
        key_heads,
        z,
        norm_weight,
        eps,
        counters
    );
}

template <>
at::Tensor gated_delta_rule<activation::sigmoid>(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& dt_bias,
    const at::Tensor& neg_a,
    const at::Tensor& request_offsets,
    const at::Tensor& request_history_positions,
    const at::Tensor& sequence_block_ptrs,
    const at::Tensor& sequence_offsets,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t state_offset,
    std::int64_t key_heads,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    double eps,
    at::Tensor& counters
) {
    return launch_gated_delta_rule<kernel::sigmoid>(
        x,
        a,
        b,
        dt_bias,
        neg_a,
        request_offsets,
        request_history_positions,
        sequence_block_ptrs,
        sequence_offsets,
        page_size,
        draft_slots,
        state_offset,
        key_heads,
        z,
        norm_weight,
        eps,
        counters
    );
}

std::int64_t gated_delta_rule_counters(std::int64_t max_running_requests, std::int64_t value_heads) {
    return max_running_requests * value_heads + 2;
}

}  // namespace pulsarlm::ops::cuda
