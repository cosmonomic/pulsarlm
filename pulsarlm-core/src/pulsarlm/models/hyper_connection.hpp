#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <utility>

namespace pulsarlm::models {

/*!
 * @brief The hyper-connection in front of one block, which mixes the hc_count streams of the residual into the input of
 * the block and weighs the output of the block into each stream.
 */
class hyper_connection {
  public:
    struct weights {
        at::Tensor hc_norm;  // fp32 [hc_count × hidden], 1 + weight, one RMSNorm per stream
        at::Tensor input_mix_weight_down;  // [rank, hc_count × hidden]
        at::Tensor block_inject_weight;  // [hc_count, hc_count × hidden]
        at::Tensor input_mix_weight_up;  // [hc_count × hidden, rank]
    };
    using block_input = at::Tensor;  // [input tokens, hidden]
    using injection_weight = at::Tensor;  // [input tokens, hc_count]

    hyper_connection(weights&& connection_weights, std::int64_t hc_count, double eps);

    /*!
     * @param streams [input tokens, hc_count × hidden].
     * @return The input of the block and the injection weight of each stream for the output of the block.
     */
    std::pair<block_input, injection_weight> mix(const at::Tensor& streams) const;

    /*!
     * @brief Adds block_output, times the injection weight of each stream, into each stream of streams, and then mixes
     * the sum as mix(streams) does.
     *
     * @param streams [input tokens, hc_count × hidden], which the call replaces with the sum.
     * @param block_output [input tokens, hidden], the output of the block before this hyper-connection.
     * @param injection_weights [input tokens, hc_count], the injection weights that the hyper-connection of that block
     * returned.
     */
    std::pair<block_input, injection_weight>
    mix(at::Tensor& streams, const at::Tensor& block_output, const at::Tensor& injection_weights) const;

  private:
    at::Tensor hc_norm;  // fp32 [hc_count × hidden]
    at::Tensor
        down_and_inject;  // [rank + hc_count, hc_count × hidden], input_mix_weight_down, then block_inject_weight
    at::Tensor input_mix_weight_up;  // [hc_count × hidden, rank]
    std::int64_t hc_count;
    double eps;
};

}  // namespace pulsarlm::models
