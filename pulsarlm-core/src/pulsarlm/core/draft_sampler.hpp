#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/sampling.hpp"
#include "pulsarlm/model.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>

namespace pulsarlm::core {

/*!
 * @brief The tensors of one step that the draft passes start from.
 */
struct draft_inputs {
    /*!
     * @brief The model_output::hidden of the step.
     */
    at::Tensor hidden;  // [input tokens, hidden dim]
    /*!
     * @brief The token after the kept tokens of each request: the sampled token, or for a prefill chunk that is not the
     * last of its prompt, the next prompt token.
     */
    at::Tensor next_tokens;  // int64 [max_running_requests]
    /*!
     * @brief The number of kept input tokens after the first: the accepted draft tokens of a decode request, and the
     * number of input tokens minus 1 of a prefill chunk.
     */
    at::Tensor accepted_count;  // int32 [max_running_requests]
    /*!
     * @brief Whether the first input token of the request has no draft key yet, which is true at the start of a prompt
     * and for the first step after a resume. Such a first input token takes the hidden state from the hidden state
     * block of the page before it, or zeros at position 0.
     */
    at::Tensor reads_hidden_state_block;  // bool [max_running_requests]
};

struct draft_output {
    at::Tensor draft_tokens;  // int64 [max_running_requests, num_drafts]
    at::Tensor draft_logits;  // [max_running_requests, num_drafts, vocabulary rows of this GPU]
};

/*!
 * @brief Drafts the tokens after the kept tokens of each request with a draft model, one draft pass per draft token.
 */
class draft_sampler {
  public:
    /*!
     * @param page_size The number of positions in one page.
     * @param hidden_state_layout The position of the hidden_state_block_descriptor among the block descriptors of the
     * model.
     * @param hidden_state_bytes The number of bytes of the hidden state of one token.
     */
    draft_sampler(
        pulsarlm::draft_model& model,
        pulsarlm::lm_head& head,
        communicator&& comm,
        std::size_t page_size,
        std::size_t hidden_state_layout,
        std::size_t hidden_state_bytes
    );

    /*!
     * @brief Queues num_drafts draft passes on stream, and reads nothing on the host.
     *
     * The first pass writes the draft keys and values of every token that the step keeps, and drafts from the last of
     * them. Request r keeps its first accepted_count[r] + 1 input tokens, and then next_tokens[r]. The first pass runs
     * the draft model on each kept input token after the first and on next_tokens[r], each with the hidden state of the
     * token before it in hidden. When reads_hidden_state_block[r] is set, the first pass also runs on the first input
     * token. Each later pass runs on the draft token of the pass before it, with the hidden state of that pass. Each
     * pass draws its draft token from the distribution that sampling gives for the draft logits.
     *
     * Draft token j of request r uses the draw count c + accepted_count[r] + 1 + j on noise_stream::draft, where c is
     * the draw count of the request in sampling.
     *
     * @param b The batch of the step, for the blocks of the draft layouts and of the hidden state layout.
     * @param num_drafts At most draft_slots - 1.
     */
    draft_output operator()(
        const batch& b,
        const draft_inputs& inputs,
        const sampling_inputs& sampling,
        std::int64_t num_drafts,
        c10::cuda::CUDAStream stream
    );

  private:
    pulsarlm::draft_model& model;
    pulsarlm::lm_head& head;
    core::sampler sampler;
    std::size_t page_size;
    std::size_t hidden_state_layout;
    std::size_t hidden_state_bytes;
};

}  // namespace pulsarlm::core
