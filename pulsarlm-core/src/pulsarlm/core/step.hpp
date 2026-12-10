#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_changes.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief What the graph of a step reports to the host, in the order of the requests of the step.
 */
struct step_output {
    /*!
     * @brief The tokens that each request generated in the step: its accepted draft tokens, then its next token. The
     * entries after generated_counts tokens have undefined contents.
     */
    at::Tensor generated_tokens;  // int64 [max_running_requests, draft_slots]
    /*!
     * @brief The number of tokens of generated_tokens that are valid. 0 for a request that does not generate.
     */
    at::Tensor generated_counts;  // int32 [max_running_requests]
};

/*!
 * @brief Queues one step on stream: the changes of the step on the table, the draft passes, the batch, the model,
 * the head, the verification of the draft tokens, the keys and values of the draft model for the kept tokens, and
 * the new state of the requests of the step in the table.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * A request that drafts has its token of the table as its first input token and the draft tokens of the step after
 * it. The step keeps the first input token and the accepted draft tokens of such a request, and its next token is
 * the token that the verification draws. A request whose input token is its token of the table without drafts keeps
 * that token. A prefill chunk keeps all of its input tokens. The verification draws the next token of every request
 * that generates. The call writes the next token of each request that generates, and for every request of the step
 * its positions, its draw count, its remaining tokens and the draft hidden state of its last kept token, to the row
 * of the request in table.
 *
 * For every recurrent state layout, the call also turns the draft slots of each request of the step, so that the
 * block of the state after the last kept input token is the block of the last draft slot. The call changes no other
 * block of a recurrent state layout.
 *
 * @param changes The changes of the step on the GPU of table.
 * @param drafter The draft sampler, or null when the engine has no draft model.
 * @param stop_tokens int64 [stop tokens] on the GPU of table, the tokens after which a request accepts no more
 * tokens.
 * @param num_drafts The number of draft tokens that the step samples for each request that drafts.
 * @param filters Whether a request of the step samples from fewer tokens than the vocabulary.
 * @pre The step has at least one request, and every request of the step has at least one input token and at least
 * one remaining token.
 * @pre num_drafts is at most the draft slots of table minus 1, and 0 when drafter is null.
 */
step_output queue_step(
    request_table& table,
    const step_changes& changes,
    pulsarlm::model& model,
    pulsarlm::lm_head& head,
    rejection_sampler& verifier,
    draft_sampler* drafter,
    const at::Tensor& stop_tokens,
    std::int64_t num_drafts,
    bool filters,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
