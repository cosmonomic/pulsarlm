#pragma once

#include <c10/cuda/CUDAStream.h>

#include <span>

#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step_changes.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief Queues the batch of a step from the request table and the changes of the step.
 *
 * The tensors of the batch are in the order of the requests of the step. request_token_ids has the size of the size
 * bucket of changes. sequence_block_ptrs and sequence_rope_positions have shape.max_running_requests times the
 * blocks of one row of table entries. The mass weights are 0.
 *
 * @param changes The changes on the GPU of table.
 * @param descriptors The descriptors that made table.
 * @pre apply_step_changes has queued changes on stream.
 */
batch make_batch(
    const request_table& table,
    const step_changes& changes,
    std::span<const block_descriptor> descriptors,
    const engine_shape& shape,
    c10::cuda::CUDAStream stream
);

}  // namespace pulsarlm::core
