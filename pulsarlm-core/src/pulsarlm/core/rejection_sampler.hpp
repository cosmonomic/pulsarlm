#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/sampler.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::core {

/*!
 * @brief The tensors of one step that the verification reads.
 */
struct verification_inputs {
    /*!
     * @brief The logits of the last min(n_r, max_decode_tokens) input tokens of each request in request order, where
     * n_r is the number of input tokens of request r.
     */
    at::Tensor logits;  // [rows, vocabulary rows of this GPU]
    /*!
     * @brief The logit rows of request r are [logit_offsets[r], logit_offsets[r + 1]), the last of them for the token
     * after the last input token of the request.
     */
    at::Tensor logit_offsets;  // int32 [max_running_requests + 1]
    /*!
     * @brief The draft tokens that draft_sampler returned in the previous step.
     */
    at::Tensor draft_tokens;  // int64 [max_running_requests, drafts]
    /*!
     * @brief The draft logits of those draft tokens.
     */
    at::Tensor draft_logits;  // [max_running_requests, drafts, vocabulary rows of this GPU]
    /*!
     * @brief The number of draft tokens of each request in this step, which is 0 for a request without draft tokens.
     */
    at::Tensor draft_counts;  // int32 [max_running_requests]
    /*!
     * @brief The tokens that end a request, possibly none.
     */
    at::Tensor stop_tokens;  // int64 [stop tokens]
    /*!
     * @brief The largest number of tokens that each request accepts.
     */
    at::Tensor max_accepted;  // int32 [max_running_requests]
};

struct verification_output {
    /*!
     * @brief The number of accepted draft tokens that each request keeps as input tokens. The count leaves out an
     * accepted draft token that is the next token of its request.
     */
    at::Tensor accepted_count;  // int32 [max_running_requests]
    /*!
     * @brief The token after the accepted draft tokens of each request.
     */
    at::Tensor next_tokens;  // int64 [max_running_requests]
};

/*!
 * @brief Verifies the draft tokens of each request against the logits of the model by rejection sampling, and draws
 * the token after the accepted draft tokens. The logits and the draft logits are split by vocabulary rows over the GPUs
 * of a communicator.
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
     * A draft token d is accepted with the probability min(1, p(d) / q(d)), where p and q are the distributions that
     * sampling gives for the logits and for the draft logits. After the first rejected draft token, the next token is
     * drawn from max(0, p - q), normalized. After the last accepted draft token, the next token is drawn from p of the
     * input token after it. Accepting stops at max_accepted tokens. An accepted draft token that is a stop token is
     * the next token of its request: the request does not keep that token as an input token, and the verification
     * accepts no draft token and draws no token after it.
     *
     * With the draw count c of a request in sampling, draft token j and its acceptance test use the draw count c + j,
     * a draw from max(0, p - q) at draft token j uses c + j, and the draw after all draft tokens uses c + the number of
     * draft tokens. The acceptance tests use noise_stream::acceptance, and the draws noise_stream::target.
     */
    verification_output
    operator()(const verification_inputs& inputs, const sampling_inputs& sampling, c10::cuda::CUDAStream stream);

  private:
    communicator comm;
    std::pair<std::int64_t, std::int64_t> vocab_rows;
};

}  // namespace pulsarlm::core
