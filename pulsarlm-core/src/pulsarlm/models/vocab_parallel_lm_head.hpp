#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <optional>
#include <utility>

namespace pulsarlm::models {

/*!
 * @brief A head matrix whose vocabulary rows the GPUs of a communicator split in rank order, with an optional softcap
 * of the logits.
 */
class vocab_parallel_lm_head final : public lm_head {
  public:
    /*!
     * @param head [local vocabulary rows, hidden dim], the rows of the head matrix of this GPU, which can share its
     * storage with the embedding.
     * @param softcap With a value c, the head returns tanh(logits / c) × c.
     * @param vocab_size The number of token ids of the model, below which the rows of every GPU together lie.
     */
    vocab_parallel_lm_head(
        const at::Tensor& head,
        const std::optional<double>& softcap,
        std::int64_t vocab_size,
        const communicator& comm
    );

    at::Tensor operator()(const at::Tensor& hidden, const at::Tensor& rows, c10::cuda::CUDAStream stream) override;
    std::pair<std::int64_t, std::int64_t> vocab_rows() const override;

  private:
    at::Tensor head;  // [local vocabulary rows, hidden dim]
    std::optional<double> softcap;
    std::pair<std::int64_t, std::int64_t> token_ids;
};

}  // namespace pulsarlm::models
