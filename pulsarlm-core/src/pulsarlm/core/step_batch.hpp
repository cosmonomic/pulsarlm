#pragma once

#include <c10/cuda/CUDAStream.h>

#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_changes.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief Queues the batch of a step from the request table and the changes of the step.
 *
 * The tensors of the batch are in the order of the requests of the step. request_token_ids has the size of the size
 * bucket of changes. sequence_block_ptrs and sequence_rope_positions have as many entries as the rows of the slots
 * of table have blocks together. The mass weights are 0.
 *
 * The call reads nothing on the host, so a CUDA graph can capture it.
 *
 * @param changes The changes on the GPU of table.
 * @pre apply_step_changes has queued changes on stream.
 */
batch make_batch(const request_table& table, const step_changes& changes, c10::cuda::CUDAStream stream);

}  // namespace pulsarlm::core
