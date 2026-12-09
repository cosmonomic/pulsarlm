#include "pulsarlm/models/hyper_connection_mixer.hpp"

#include "pulsarlm/ops/cuda/hyper_connection.hpp"

#include <ATen/ATen.h>

#include <utility>

namespace pulsarlm::models {

hyper_connection_mixer::hyper_connection_mixer(weights&& mixer_weights, std::int64_t hc_count, double eps)
: mixer_weights(std::move(mixer_weights)),
  hc_count(hc_count),
  eps(eps) {}

at::Tensor hyper_connection_mixer::operator()(const at::Tensor& streams) const {
    const weights& w = this->mixer_weights;
    const at::Tensor normed = ops::cuda::stream_rmsnorm(streams.contiguous(), w.hc_norm, this->hc_count, this->eps);
    const at::Tensor logits = at::silu(
        at::linear(normed, w.input_mix_weight_down) / static_cast<double>(this->hc_count)
    );
    const std::int64_t tokens = streams.size(0);
    const at::Tensor mix_weights = at::sigmoid(at::linear(logits, w.input_mix_weight_up))
                                       .view({tokens, this->hc_count, -1});
    return (mix_weights * normed.view({tokens, this->hc_count, -1})).mean(1);
}

}  // namespace pulsarlm::models
