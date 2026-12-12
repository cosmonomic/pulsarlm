#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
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
     * @brief The host data of one step. The set copies the data before queue returns.
     */
    struct queue_params {
        /*!
         * @brief The request slot of each request of the step, in the order of the requests.
         */
        std::span<const std::int32_t> request_slots;
        std::span<const std::int32_t> input_token_counts;
        /*!
         * @brief One token for each input token of the step, in the order of the requests. The token of an input
         * token of a prefill chunk is that input token, and the other tokens have no meaning.
         */
        std::span<const std::int64_t> prefill_tokens;
        /*!
         * @brief The blocks of queue_step_params with the same names.
         */
        std::span<const std::int32_t> appended_block_request_slots;
        std::span<const std::int32_t> appended_block_layouts;
        std::span<const std::int32_t> appended_block_offsets;
        std::span<const std::int64_t> appended_block_ptrs;
        std::span<const std::int32_t> replaced_block_request_slots;
        std::span<const std::int32_t> replaced_block_indices;
        std::span<const std::int64_t> replaced_block_ptrs;
        /*!
         * @brief Whether the step samples shape.max_decode_tokens - 1 drafts for each request that drafts.
         */
        bool drafts;
        /*!
         * @brief Whether a request of the step samples from fewer tokens than the vocabulary.
         */
        bool filters;
    };

    /*!
     * @brief Queues one step on the stream of the set: the copy of params to the GPU, the graph of the smallest size
     * bucket that has room for the input tokens of the step, and the copy of the output of the step to pinned host
     * memory. The call returns before the work runs.
     *
     * @pre The preconditions of queue_step.
     * @pre params.drafts is false when the set has no draft sampler.
     * @pre The input tokens of the step fit the largest size bucket of the shape. The step has at most
     * ceil(input tokens / shape.page_size) + shape.max_running_requests appended blocks for each layout that is no
     * recurrent state layout, and at most 2 x shape.max_running_requests replaced blocks for each recurrent state
     * layout.
     * @return The output of the step in pinned host memory. The tensors have their contents once the stream has run
     * the work that the call queued.
     */
    queue_step_output queue(const queue_params& params);

  private:
    struct implementation_type;
    std::unique_ptr<implementation_type> implementation;
};

}  // namespace pulsarlm::core
