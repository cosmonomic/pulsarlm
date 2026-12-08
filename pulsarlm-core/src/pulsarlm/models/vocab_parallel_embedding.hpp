#pragma once

#include "pulsarlm/communicator.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief An embedding whose vocabulary rows the GPUs of a communicator split in rank order.
 */
class vocab_parallel_embedding {
  public:
    /*!
     * @param weight [local vocabulary rows, hidden dim], the rows of the rank of comm, which start at the token id
     * rank × local vocabulary rows.
     */
    vocab_parallel_embedding(const at::Tensor& weight, const communicator& comm);

    /*!
     * @param token_ids int64 [tokens].
     * @param comm The communicator of the constructor.
     * @pre Every token id lies in the rows of some GPU.
     * @return [tokens, hidden dim], the embedding row of each token id on every GPU.
     */
    at::Tensor operator()(const at::Tensor& token_ids, const communicator& comm) const;

  private:
    at::Tensor weight;  // [local vocabulary rows, hidden dim]
    std::int64_t first_token_id;
};

}  // namespace pulsarlm::models
