#include "pulsarlm/core/step_graph_set.hpp"

#include "pulsarlm/core/eviction.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core {

struct step_graph_set::implementation_type {
    using graph_key = std::tuple<std::size_t, bool, bool>;  // size bucket, drafts, filters
    using captured_step = std::pair<at::cuda::CUDAGraph, queue_step_output>;
    /*!
     * @brief A uint8 buffer and the queue_step_params whose tensors are parts of the buffer.
     */
    using params_buffer = std::pair<at::Tensor, queue_step_params>;

    c10::cuda::CUDAStream stream;
    at::Tensor stop_tokens;
    std::size_t page_size;
    std::size_t max_running_requests;
    /*!
     * @brief The number of layouts that are no recurrent state layout.
     */
    std::size_t page_layouts;
    std::size_t recurrent_state_layouts;
    /*!
     * @brief The params of the graphs of each size bucket, on the GPU.
     */
    std::map<std::size_t, params_buffer> device_params;
    std::map<graph_key, captured_step> graphs;
    at::Tensor eviction_request_slot;
    at::cuda::CUDAGraph eviction_graph;

    params_buffer make_params_buffer(std::size_t size_bucket, at::TensorOptions options) const;
};

namespace {

/*!
 * @brief The numbers of requests, input tokens, appended blocks and replaced blocks of the queue_step_params of one
 * size bucket.
 */
using params_part_sizes = std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t>;

std::int64_t params_buffer_bytes(const params_part_sizes& sizes) {
    const auto [requests, tokens, appended_blocks, replaced_blocks] = sizes;
    const std::int64_t used_bytes = 8 * (tokens + appended_blocks + replaced_blocks) +
        4 * (2 * requests + 3 * appended_blocks + 2 * replaced_blocks);
    return (used_bytes + 15) / 16 * 16;
}

/*!
 * @return The queue_step_params whose tensors are consecutive parts of buffer, the 8-byte parts first.
 * @pre buffer is a uint8 tensor of params_buffer_bytes(sizes) bytes.
 */
queue_step_params slice_params_buffer(const at::Tensor& buffer, const params_part_sizes& sizes) {
    const auto [requests, tokens, appended_blocks, replaced_blocks] = sizes;
    std::int64_t end = 0;
    const auto take_part = [&buffer, &end](std::int64_t elements, at::ScalarType dtype) {
        const std::int64_t bytes = elements * static_cast<std::int64_t>(at::elementSize(dtype));
        at::Tensor part = buffer.narrow(0, end, bytes).view(dtype);
        end += bytes;
        return part;
    };
    at::Tensor prefill_tokens = take_part(tokens, at::kLong);
    at::Tensor appended_block_ptrs = take_part(appended_blocks, at::kLong);
    at::Tensor replaced_block_ptrs = take_part(replaced_blocks, at::kLong);
    at::Tensor request_slots = take_part(requests, at::kInt);
    at::Tensor input_token_counts = take_part(requests, at::kInt);
    at::Tensor appended_block_request_slots = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_layouts = take_part(appended_blocks, at::kInt);
    at::Tensor appended_block_offsets = take_part(appended_blocks, at::kInt);
    at::Tensor replaced_block_request_slots = take_part(replaced_blocks, at::kInt);
    at::Tensor replaced_block_indices = take_part(replaced_blocks, at::kInt);
    assert(end <= buffer.size(0));
    return queue_step_params{
        .request_slots = std::move(request_slots),
        .input_token_counts = std::move(input_token_counts),
        .prefill_tokens = std::move(prefill_tokens),
        .appended_block_request_slots = std::move(appended_block_request_slots),
        .appended_block_layouts = std::move(appended_block_layouts),
        .appended_block_offsets = std::move(appended_block_offsets),
        .appended_block_ptrs = std::move(appended_block_ptrs),
        .replaced_block_request_slots = std::move(replaced_block_request_slots),
        .replaced_block_indices = std::move(replaced_block_indices),
        .replaced_block_ptrs = std::move(replaced_block_ptrs),
    };
}

std::size_t count_recurrent_state_layouts(std::span<const block_descriptor> descriptors) {
    return static_cast<std::size_t>(std::ranges::count_if(descriptors, [](const block_descriptor& descriptor) {
        return std::holds_alternative<recurrent_state_block_descriptor>(descriptor);
    }));
}

/*!
 * @brief Copies values to the front of part and fill to the entries of part after them.
 * @pre part is a contiguous CPU tensor of element_type with at least values.size() entries.
 */
template <typename element_type>
void fill_part(const at::Tensor& part, std::span<const element_type> values, element_type fill) {
    assert(static_cast<std::size_t>(part.numel()) >= values.size());
    element_type* entries = part.data_ptr<element_type>();
    std::ranges::copy(values, entries);
    std::fill(entries + values.size(), entries + part.numel(), fill);
}

void end_abandoned_capture(c10::cuda::CUDAStream stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream.stream(), &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream.stream(), &graph) == cudaSuccess) {
            cudaGraphDestroy(graph);
        }
    }
    cudaGetLastError();
}

}  // namespace

step_graph_set::step_graph_set(
    request_table& table,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const communicator& comm,
    const at::Tensor& stop_tokens,
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    c10::cuda::CUDAStream stream
)
: implementation(
      std::make_unique<implementation_type>(
          stream,
          stop_tokens,
          shape.page_size,
          shape.max_running_requests,
          descriptors.size() - count_recurrent_state_layouts(descriptors),
          count_recurrent_state_layouts(descriptors),
          std::map<std::size_t, implementation_type::params_buffer>(),
          std::map<implementation_type::graph_key, implementation_type::captured_step>(),
          at::empty({1}, at::device(table.tokens.device()).dtype(at::kInt))
      )
  ) {
    assert(shape.page_size >= 1);
    assert(shape.max_running_requests >= 1);
    if (comm.size() > 1) {
        const std::size_t padded_context_pages = (table.context_pages + 3) / 4 * 4;
        if (!comm.captures_all_reduce(padded_context_pages * sizeof(float))) {
            throw std::runtime_error(
                std::format(
                    "a CUDA graph cannot capture the all-reduce of the pages of one evicting request and {} pages",
                    table.context_pages
                )
            );
        }
        if (table.has_replica_layouts && !comm.captures_all_gather(2 * table.context_pages * sizeof(double))) {
            throw std::runtime_error(
                std::format(
                    "a CUDA graph cannot capture the all-gather of the scores of one kv layout of one evicting "
                    "request and {} pages",
                    table.context_pages
                )
            );
        }
    }
    c10::cuda::CUDAStreamGuard guard(stream);
    const at::cuda::MempoolId_t pool = at::cuda::graph_pool_handle();

    std::vector<std::int64_t> draft_counts{0};
    const auto most_drafts = static_cast<std::int64_t>(shape.max_decode_tokens) - 1;
    if (drafter != nullptr && most_drafts > 0) {
        draft_counts.push_back(most_drafts);
    }

    const std::vector<std::size_t> buckets = make_input_size_buckets(shape);
    for (auto bucket = buckets.rbegin(); bucket != buckets.rend(); bucket++) {
        const queue_step_params& params = this->implementation->device_params
                                              .emplace(
                                                  *bucket,
                                                  this->implementation
                                                      ->make_params_buffer(*bucket, at::device(table.tokens.device()))
                                              )
                                              .first->second.second;
        for (const std::int64_t num_drafts : draft_counts) {
            for (const bool filters : {false, true}) {
                implementation_type::captured_step& captured = this->implementation->graphs
                                                                   .try_emplace({*bucket, num_drafts > 0, filters})
                                                                   .first->second;
                try {
                    captured.first.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
                    captured.second = queue_step(
                        table,
                        params,
                        model,
                        head,
                        verifier,
                        drafter,
                        this->implementation->stop_tokens,
                        num_drafts,
                        filters,
                        stream
                    );
                    captured.first.capture_end();
                } catch (const std::exception& error) {
                    end_abandoned_capture(stream);
                    throw std::runtime_error(
                        std::format(
                            "the capture of the step graph of size bucket {} with {} drafts and filters {} failed: {}",
                            *bucket,
                            num_drafts,
                            filters,
                            error.what()
                        )
                    );
                }
            }
        }
    }
    try {
        this->implementation->eviction_graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
        queue_eviction(table, this->implementation->eviction_request_slot, comm, stream);
        this->implementation->eviction_graph.capture_end();
    } catch (const std::exception& error) {
        end_abandoned_capture(stream);
        throw std::runtime_error(std::format("the capture of the eviction graph failed: {}", error.what()));
    }
}

step_graph_set::~step_graph_set() = default;

step_graph_set::implementation_type::params_buffer
step_graph_set::implementation_type::make_params_buffer(std::size_t size_bucket, at::TensorOptions options) const {
    const std::size_t bucket_pages = (size_bucket + this->page_size - 1) / this->page_size;
    const params_part_sizes sizes{
        static_cast<std::int64_t>(this->max_running_requests),
        static_cast<std::int64_t>(size_bucket),
        static_cast<std::int64_t>(this->page_layouts * (bucket_pages + this->max_running_requests)),
        static_cast<std::int64_t>(2 * this->recurrent_state_layouts * this->max_running_requests),
    };
    at::Tensor buffer = at::empty({params_buffer_bytes(sizes)}, options.dtype(at::kByte));
    queue_step_params params = slice_params_buffer(buffer, sizes);
    return params_buffer(std::move(buffer), std::move(params));
}

void step_graph_set::queue_eviction_graph(std::uint32_t request_slot) {
    implementation_type& implementation = *this->implementation;
    c10::cuda::CUDAStreamGuard guard(implementation.stream);
    at::Tensor host_request_slot = at::empty({1}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
    host_request_slot.data_ptr<std::int32_t>()[0] = static_cast<std::int32_t>(request_slot);
    implementation.eviction_request_slot.copy_(host_request_slot, /*non_blocking=*/true);
    implementation.eviction_graph.replay();
}

queue_step_output step_graph_set::queue_step_graph(const queue_step_graph_params& params) {
    implementation_type& implementation = *this->implementation;
    c10::cuda::CUDAStreamGuard guard(implementation.stream);
    std::size_t input_tokens = 0;
    for (const std::int32_t count : params.input_token_counts) {
        input_tokens += static_cast<std::size_t>(count);
    }
    const auto bucket = implementation.device_params.lower_bound(input_tokens);
    assert(bucket != implementation.device_params.end());
    const auto graph = implementation.graphs.find({bucket->first, params.drafts, params.filters});
    assert(graph != implementation.graphs.end());
    assert(params.request_slots.size() == params.input_token_counts.size());
    assert(params.prefill_tokens.size() == input_tokens);

    const auto scratch_request_slot = static_cast<std::int32_t>(implementation.max_running_requests);
    const auto& [host_buffer, host_params] = implementation.make_params_buffer(
        bucket->first,
        at::TensorOptions().pinned_memory(true)
    );
    fill_part(host_params.request_slots, params.request_slots, scratch_request_slot);
    fill_part(host_params.input_token_counts, params.input_token_counts, std::int32_t{0});
    fill_part(host_params.prefill_tokens, params.prefill_tokens, std::int64_t{0});
    fill_part(host_params.appended_block_request_slots, params.appended_block_request_slots, scratch_request_slot);
    fill_part(host_params.appended_block_layouts, params.appended_block_layouts, std::int32_t{0});
    fill_part(host_params.appended_block_offsets, params.appended_block_offsets, std::int32_t{0});
    fill_part(host_params.appended_block_ptrs, params.appended_block_ptrs, std::int64_t{0});
    fill_part(host_params.replaced_block_request_slots, params.replaced_block_request_slots, scratch_request_slot);
    fill_part(host_params.replaced_block_indices, params.replaced_block_indices, std::int32_t{0});
    fill_part(host_params.replaced_block_ptrs, params.replaced_block_ptrs, std::int64_t{0});

    bucket->second.first.copy_(host_buffer, /*non_blocking=*/true);
    auto& [captured_graph, captured_output] = graph->second;
    captured_graph.replay();
    const at::TensorOptions pinned = at::TensorOptions().pinned_memory(true);
    queue_step_output output{
        .generated_tokens = at::empty(captured_output.generated_tokens.sizes(), pinned.dtype(at::kLong)),
        .generated_counts = at::empty(captured_output.generated_counts.sizes(), pinned.dtype(at::kInt)),
        .dropped_block_counts = at::empty(captured_output.dropped_block_counts.sizes(), pinned.dtype(at::kInt)),
    };
    output.generated_tokens.copy_(captured_output.generated_tokens, /*non_blocking=*/true);
    output.generated_counts.copy_(captured_output.generated_counts, /*non_blocking=*/true);
    output.dropped_block_counts.copy_(captured_output.dropped_block_counts, /*non_blocking=*/true);
    return output;
}

}  // namespace pulsarlm::core
