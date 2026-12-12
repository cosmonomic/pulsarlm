#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <memory>
#include <span>

#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief The CUDA graphs of queue_step for one GPU: one graph for every size bucket of a shape, for a step with
 * shape.max_decode_tokens - 1 drafts and for a step without drafts, and for both values of the filter flag.
 *
 * The set has no lock and crosses no thread boundary. The order of the calls of queue is the order of the steps on
 * the stream of the set.
 *
 * @pre The constructor and every call of queue run on one thread, which is the thread of the shard that owns the set.
 */
class step_graph_set {
  public:
    /*!
     * @brief Captures every graph on stream, the graph of the largest size bucket first.
     *
     * @param table The table of this GPU. Every graph reads and writes the tensors of table.
     * @param drafter The draft sampler, or null when the engine has no draft model. Without a draft sampler the set
     * contains no graph of a step with drafts.
     * @param comm The communicator of this GPU.
     * @param stop_tokens int64 [stop tokens] on the GPU of table.
     * @param descriptors The descriptors of the block layouts of this GPU.
     * @param stream The compute stream of the shard.
     * @pre table, model, head, verifier, drafter and comm outlive the set, and no tensor of table is replaced.
     * @pre Every GPU of comm constructs its set at the same time, and no GPU queues another collective of comm
     * meanwhile.
     * @pre shape and descriptors are those that made table.
     * @pre stream is not the default stream of the GPU.
     * @throws std::runtime_error When the capture of a graph fails, or when a CUDA graph cannot capture the
     * collectives of evict_pages on comm for shape.
     */
    step_graph_set(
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
    );
    step_graph_set(const step_graph_set&) = delete;
    step_graph_set& operator=(const step_graph_set&) = delete;
    ~step_graph_set();

    /*!
     * @brief Queues one step on the stream of the set: the copy of change to the GPU, the graph of the size bucket
     * of change, and the copy of the output of the step to output. The call returns before the work runs.
     *
     * @param change The change of the step in pinned host memory, of one of the size buckets of the shape.
     * @param drafts Whether the step samples shape.max_decode_tokens - 1 drafts for each request that drafts.
     * @param filters Whether a request of the step samples from fewer tokens than the vocabulary.
     * @param output Tensors of make_host_step_output, which contain the output of the step once the queued work
     * completes.
     * @pre The preconditions of queue_step.
     * @pre drafts is false when the set has no draft sampler.
     * @pre change and output stay unchanged until the queued work completes.
     */
    void queue(const step_change& change, bool drafts, bool filters, step_output& output);

  private:
    struct implementation_type;
    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm::core
