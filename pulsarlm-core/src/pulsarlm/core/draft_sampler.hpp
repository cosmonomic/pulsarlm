#pragma once

#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/sampling.hpp"
#include "pulsarlm/model.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::core {

/*!
 * @brief Drafts the tokens after the accepted tokens of each request with a draft model, one draft pass per draft.
 */
class draft_sampler {
  public:
    draft_sampler(pulsarlm::draft_model& model, pulsarlm::lm_head& head, core::sampler& sampler);

    /*!
     * @brief Queues num_drafts draft passes on stream, and reads nothing on the host.
     *
     * The first pass starts from next_tokens after the accepted tokens of each request, and each later pass starts
     * from the draft of the pass before it. Each pass draws its draft from the distribution that inputs gives for the
     * draft logits.
     *
     * @param b The batch of the step, for the blocks of the draft layouts and the RoPE positions.
     * @param next_tokens int64 [max_running_requests], the token after the last accepted token of each request.
     * @param accepted int32 [max_running_requests], the number of accepted drafts of each request, which places
     * next_tokens and the hidden state before it.
     * @param hidden [input tokens, hidden dim], the model_output::hidden of the step.
     * @param num_drafts At most draft_slots - 1.
     * @return int64 [max_running_requests, num_drafts], the drafts of each request, and [max_running_requests,
     * num_drafts, vocabulary rows of this GPU], their draft logits.
     */
    std::pair<at::Tensor, at::Tensor> operator()(
        const batch& b,
        const at::Tensor& next_tokens,
        const at::Tensor& accepted,
        const at::Tensor& hidden,
        std::int64_t num_drafts,
        const sampling_inputs& inputs,
        c10::cuda::CUDAStream stream
    );

  private:
    pulsarlm::draft_model& model;
    pulsarlm::lm_head& head;
    core::sampler& sampler;
};

}  // namespace pulsarlm::core
