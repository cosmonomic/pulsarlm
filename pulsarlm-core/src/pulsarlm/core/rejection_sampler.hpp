#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/sampling.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::core {

/*!
 * @brief Verifies the drafts of each request against the logits of the model by rejection sampling, and draws the
 * token after the accepted drafts. The logits and the draft logits are split by vocabulary rows over the GPUs of a
 * communicator.
 */
class rejection_sampler {
  public:
    /*!
     * @param vocab_rows [first, last), the token ids of the columns of the logits on this GPU, as lm_head::vocab_rows()
     * returns them.
     */
    rejection_sampler(communicator&& comm, std::pair<std::int64_t, std::int64_t> vocab_rows);

    /*!
     * @brief Queues the verification on stream, and reads nothing on the host.
     *
     * A draft d is accepted with the probability min(1, p(d) / q(d)), where p and q are the distributions that inputs
     * gives for the logits and for the draft logits. After the first rejected draft, the next token is drawn from
     * max(0, p - q), normalized. After the last accepted draft, the next token is drawn from p of the row after it.
     * Accepting stops after the first stop token and at max_accepted tokens.
     *
     * @param logits [rows, vocabulary rows of this GPU], the logits of the last min(n_r, draft_slots) input tokens of
     * each request in request order, where n_r is the number of input tokens of request r.
     * @param drafts int64 [max_running_requests, drafts], the drafts that draft_sampler returned in the previous step.
     * @param draft_logits [max_running_requests, drafts, vocabulary rows of this GPU], their draft logits.
     * @param draft_counts int32 [max_running_requests], the number of drafts of each request in this step, which is 0
     * for a request without drafts.
     * @param stop_tokens int64 [stop tokens], possibly empty.
     * @param max_accepted int32 [max_running_requests], the largest number of tokens that each request accepts.
     * @return int32 [max_running_requests], the number of accepted drafts of each request, and int64
     * [max_running_requests], the next token of each request.
     */
    std::pair<at::Tensor, at::Tensor> operator()(
        const at::Tensor& logits,
        const at::Tensor& drafts,
        const at::Tensor& draft_logits,
        const at::Tensor& draft_counts,
        const at::Tensor& stop_tokens,
        const at::Tensor& max_accepted,
        const sampling_inputs& inputs,
        c10::cuda::CUDAStream stream
    );

  private:
    communicator comm;
    std::pair<std::int64_t, std::int64_t> vocab_rows;
};

}  // namespace pulsarlm::core
