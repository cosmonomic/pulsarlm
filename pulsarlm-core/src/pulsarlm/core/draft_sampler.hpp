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

struct draft_output {
    at::Tensor draft_tokens;  // int64 [max_running_requests, num_drafts]
    at::Tensor draft_logits;  // [max_running_requests, num_drafts, vocabulary rows of this GPU]
};

/*!
 * @brief Drafts tokens with a draft model, and writes the keys and values of the draft model for the tokens that a
 * step keeps.
 *
 * The draft model computes input token i of a request from the token and from the draft hidden state of the model
 * for the token before it. The blocks of the draft layouts are cached and shared by their page, so their final
 * content comes from write_keys, which uses the hidden states of the model only.
 */
class draft_sampler {
  public:
    /*!
     * @param page_size The number of positions in one page.
     */
    draft_sampler(pulsarlm::draft_model& model, pulsarlm::lm_head& head, communicator&& comm, std::size_t page_size);

    /*!
     * @brief Queues num_drafts draft passes on stream, and reads nothing on the host.
     *
     * The first pass runs the draft model on next_tokens[r] at the position of the first input token of request r,
     * with hidden[r], and draws draft token 0. Each later pass runs on the draft token of the pass before it, at the
     * next position, with the hidden state of that pass. Each pass draws its draft token from the distribution that
     * sampling gives for the draft logits, and writes the keys and values of the draft model at its position.
     *
     * Draft token j of request r uses the draw count c + j on noise_stream::draft, where c is the draw count of the
     * request in sampling.
     *
     * @param b The batch of the step, for the positions of the requests and the blocks of the draft layouts.
     * @param next_tokens int64 [max_running_requests], the first input token of each request.
     * @param hidden [max_running_requests, draft hidden dim], the draft hidden state of the model for the token
     * before the first input token of each request.
     * @param drafts bool [max_running_requests], whether the call drafts for the request. The draft tokens and the
     * draft logits of the other requests have undefined contents, and the call writes nothing for them.
     * @param num_drafts At least 1 and at most draft_slots - 1.
     */
    draft_output draft(
        const batch& b,
        const at::Tensor& next_tokens,
        const at::Tensor& hidden,
        const at::Tensor& drafts,
        const sampling_inputs& sampling,
        std::int64_t num_drafts,
        c10::cuda::CUDAStream stream
    );

    /*!
     * @brief Queues one pass of the draft model on stream that writes its keys and values for the input tokens that
     * each request keeps, and reads nothing on the host.
     *
     * The pass runs on input token i of request r for i below kept_counts[r], with the hidden state of input token
     * i - 1 in draft_hidden, and for input token 0 with hidden[r].
     *
     * @param b The batch of the step, with the input tokens of every request.
     * @param draft_hidden The model_output::draft_hidden of the step, [input tokens, draft hidden dim].
     * @param hidden [max_running_requests, draft hidden dim], the draft hidden state of the model for the token
     * before the first input token of each request.
     * @param kept_counts int32 [max_running_requests], the number of input tokens that each request keeps.
     */
    void write_keys(
        const batch& b,
        const at::Tensor& draft_hidden,
        const at::Tensor& hidden,
        const at::Tensor& kept_counts,
        c10::cuda::CUDAStream stream
    );

  private:
    pulsarlm::draft_model& model;
    pulsarlm::lm_head& head;
    core::sampler sampler;
    std::size_t page_size;
};

}  // namespace pulsarlm::core
