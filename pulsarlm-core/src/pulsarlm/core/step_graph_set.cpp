#include "pulsarlm/core/step_graph_set.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace pulsarlm::core {

struct step_graph_set::implementation_type {
    using graph_key = std::tuple<std::size_t, bool, bool>;  // size bucket, drafts, filters
    using captured_step = std::pair<at::cuda::CUDAGraph, step_output>;

    c10::cuda::CUDAStream stream;
    at::Tensor stop_tokens;
    std::map<std::size_t, step_change> device_changes;
    std::map<graph_key, captured_step> graphs;
};

namespace {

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
: implementation(std::make_unique<implementation_type>(stream, stop_tokens)) {
    if (shape.max_evicting_requests > 0 && comm.size() > 1) {
        const std::size_t page_entries = shape.max_evicting_requests * table.context_pages;
        const std::size_t padded_page_entries = shape.max_evicting_requests * ((table.context_pages + 3) / 4 * 4);
        if (!comm.captures_all_reduce(padded_page_entries * sizeof(float))) {
            throw std::runtime_error(
                std::format(
                    "a CUDA graph cannot capture the all-reduce of the pages of {} evicting requests and {} pages",
                    shape.max_evicting_requests,
                    table.context_pages
                )
            );
        }
        if (table.has_replica_layouts && !comm.captures_all_gather(2 * page_entries * sizeof(double))) {
            throw std::runtime_error(
                std::format(
                    "a CUDA graph cannot capture the all-gather of the scores of one kv layout of {} evicting "
                    "requests and {} pages",
                    shape.max_evicting_requests,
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
        const step_change& change = this->implementation->device_changes
                                        .emplace(
                                            *bucket,
                                            make_step_change(shape, descriptors, *bucket, table.tokens.device())
                                        )
                                        .first->second;
        for (const std::int64_t num_drafts : draft_counts) {
            for (const bool filters : {false, true}) {
                implementation_type::captured_step& captured = this->implementation->graphs
                                                                   .try_emplace({*bucket, num_drafts > 0, filters})
                                                                   .first->second;
                try {
                    captured.first.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
                    captured.second = queue_step(
                        table,
                        change,
                        model,
                        head,
                        verifier,
                        drafter,
                        comm,
                        this->implementation->stop_tokens,
                        num_drafts,
                        shape.max_evicting_requests,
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
}

step_graph_set::~step_graph_set() = default;

void step_graph_set::queue(const step_change& change, bool drafts, bool filters, step_output& output) {
    c10::cuda::CUDAStreamGuard guard(this->implementation->stream);
    const auto bucket = static_cast<std::size_t>(change.prefill_tokens.size(0));
    const auto device_change = this->implementation->device_changes.find(bucket);
    const auto graph = this->implementation->graphs.find({bucket, drafts, filters});
    assert(device_change != this->implementation->device_changes.end());
    assert(graph != this->implementation->graphs.end());

    device_change->second.buffer.copy_(change.buffer, /*non_blocking=*/true);
    auto& [captured_graph, captured_output] = graph->second;
    captured_graph.replay();
    output.generated_tokens.copy_(captured_output.generated_tokens, /*non_blocking=*/true);
    output.generated_counts.copy_(captured_output.generated_counts, /*non_blocking=*/true);
}

}  // namespace pulsarlm::core
