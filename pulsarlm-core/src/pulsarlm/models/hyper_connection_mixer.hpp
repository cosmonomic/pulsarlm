#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The mixer after the last block, which reduces the hc_count streams of the residual to one hidden state.
 */
class hyper_connection_mixer {
  public:
    struct weights {
        at::Tensor hc_norm;  // fp32 [hc_count × hidden], 1 + weight, one RMSNorm per stream
        at::Tensor input_mix_weight_down;  // [rank, hc_count × hidden]
        at::Tensor input_mix_weight_up;  // [hc_count × hidden, rank]
    };

    hyper_connection_mixer(weights&& mixer_weights, std::int64_t hc_count, double eps);

    /*!
     * @param streams [input tokens, hc_count × hidden].
     * @return [input tokens, hidden], the mean over the streams of each normalized stream times its mix weight.
     */
    at::Tensor operator()(const at::Tensor& streams) const;

  private:
    weights mixer_weights;
    std::int64_t hc_count;
    double eps;
};

}  // namespace pulsarlm::models
