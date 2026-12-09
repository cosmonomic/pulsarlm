#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/models/linear.hpp"

#include <ATen/core/Tensor.h>

namespace pulsarlm::models {

/*!
 * @brief A linear whose input columns the GPUs of a communicator split, whose partial outputs an all-reduce sums.
 */
class row_parallel_linear {
  public:
    /*!
     * @param weight [output columns, local input columns], dense or fp8.
     */
    explicit row_parallel_linear(linear&& weight);

    /*!
     * @param x [tokens, local input columns].
     * @return [tokens, output columns], the output summed over the GPUs of comm.
     */
    at::Tensor operator()(const at::Tensor& x, const communicator& comm) const;

  private:
    linear weight;
};

}  // namespace pulsarlm::models
