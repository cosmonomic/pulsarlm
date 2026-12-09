#include "pulsarlm/models/hyper_connection.hpp"

#include "pulsarlm/ops/cuda/hyper_connection.hpp"

#include <ATen/ATen.h>

#include <utility>

namespace pulsarlm::models {

namespace {

std::pair<hyper_connection::block_input, hyper_connection::injection_weight>
mix_normed(const at::Tensor& normed, const at::Tensor& projected, const at::Tensor& up, std::int64_t hc_count) {
    const std::int64_t rank = up.size(1);
    auto [input, injection_weights] = ops::cuda::hyper_connection_mix(
        normed,
        projected.narrow(1, 0, rank),
        up,
        projected.narrow(1, rank, hc_count)
    );
    return {std::move(input), std::move(injection_weights)};
}

}  // namespace

hyper_connection::hyper_connection(weights&& connection_weights, std::int64_t hc_count, double eps)
: hc_norm(std::move(connection_weights.hc_norm)),
  down_and_inject(at::cat({connection_weights.input_mix_weight_down, connection_weights.block_inject_weight})),
  input_mix_weight_up(std::move(connection_weights.input_mix_weight_up)),
  hc_count(hc_count),
  eps(eps) {}

std::pair<hyper_connection::block_input, hyper_connection::injection_weight>
hyper_connection::mix(const at::Tensor& streams) const {
    const auto [normed, projected] = ops::cuda::stream_rmsnorm_linear(
        streams.contiguous(),
        this->hc_norm,
        this->hc_count,
        this->eps,
        this->down_and_inject
    );
    return mix_normed(normed, projected, this->input_mix_weight_up, this->hc_count);
}

std::pair<hyper_connection::block_input, hyper_connection::injection_weight>
hyper_connection::mix(at::Tensor& streams, const at::Tensor& block_output, const at::Tensor& injection_weights) const {
    auto [summed, normed, projected] = ops::cuda::injected_stream_rmsnorm_linear(
        streams.contiguous(),
        block_output.contiguous(),
        injection_weights,
        this->hc_norm,
        this->hc_count,
        this->eps,
        this->down_and_inject
    );
    streams = std::move(summed);
    return mix_normed(normed, projected, this->input_mix_weight_up, this->hc_count);
}

}  // namespace pulsarlm::models
