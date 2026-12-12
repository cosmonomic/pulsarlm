#pragma once

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief Queues the addition of the mass of a step to the accumulated mass of the requests of the step, for the
 * blocks of every kv layout.
 *
 * A request takes part when at least one of its kept input tokens has a mass weight above 0 in b. For such a request
 * with k kept input tokens, the call first multiplies table.mass_sums and table.mass_norms of the request by (1 -
 * a)^t, with a the attention_mass_decay of the request. t is the number of tokens from the last
 * token whose mass the request has accumulated to its last kept input token. The request has accumulated the mass of
 * every token of its mass window before the step, and of no token of its cycle before the mass window. A request
 * that starts from a stored state has accumulated the mass of every token before its mass_start_position.
 *
 * The call then adds the mass and the norm of the step. A prefill chunk adds the sum of its columns of
 * output.sequence_mass and of output.sequence_mass_norm. A prefill chunk with more input tokens than
 * table.max_decode_tokens has its mass and its norm in column 0 only, and adds that column. A request that reads its
 * token of the table adds column j times a x (1 - a)^(k - 1 - j), for each kept input token j.
 *
 * The call changes nothing for the other requests and for the layouts of another kind than kv. The call reads
 * nothing on the host, so a CUDA graph can capture it.
 *
 * @param params The params of the step on the GPU of table.
 * @param b The batch that make_batch returned for the step.
 * @param output What the model returned for b.
 * @param kept_counts int32 [max_running_requests] on the GPU of table, the number of input tokens of each request
 * that the step keeps, in the order of the requests of the step. 0 after the last request.
 * @pre table.history_positions contains the history position of the first input token of each request of the step.
 * @pre No request of the step has an input token after its next cycle end.
 */
void accumulate_mass(
    request_table& table,
    const queue_step_params& params,
    const batch& b,
    const model_output& output,
    const at::Tensor& kept_counts,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
