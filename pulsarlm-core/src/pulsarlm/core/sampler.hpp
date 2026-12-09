#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/sampling.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::core {

/*!
 * @brief Draws one token per row of logits that the GPUs of a communicator split by vocabulary rows, with the same
 * result as one GPU with the whole vocabulary.
 */
class sampler {
  public:
    /*!
     * @param vocab_rows [first, last), the token ids of the columns of the logits on this GPU, as lm_head::vocab_rows()
     * returns them.
     * @param stream The random stream of the draws.
     */
    sampler(communicator&& comm, std::pair<std::int64_t, std::int64_t> vocab_rows, noise_stream stream);

    /*!
     * @brief Queues the draws on stream, and reads nothing on the host.
     *
     * @param logits [rows, vocabulary rows of this GPU].
     * @return int64 [rows], the token id of each row, drawn by the temperature, the filters and the draws of inputs.
     */
    at::Tensor operator()(const at::Tensor& logits, const sampling_inputs& inputs, c10::cuda::CUDAStream stream);

  private:
    communicator comm;
    std::pair<std::int64_t, std::int64_t> vocab_rows;
    noise_stream stream;
};

}  // namespace pulsarlm::core
