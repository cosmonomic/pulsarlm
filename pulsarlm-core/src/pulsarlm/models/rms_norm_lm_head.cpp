#include "pulsarlm/models/rms_norm_lm_head.hpp"

#include "pulsarlm/ops/cuda/rmsnorm.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

namespace pulsarlm::models {

rms_norm_lm_head::rms_norm_lm_head(
    const at::Tensor& norm,
    const at::Tensor& head,
    double eps,
    const std::optional<double>& softcap,
    std::int64_t vocab_size,
    const communicator& comm
)
: norm(norm),
  head(head),
  eps(eps),
  softcap(softcap),
  token_ids(
      static_cast<std::int64_t>(comm.rank()) * head.size(0),
      std::min((static_cast<std::int64_t>(comm.rank()) + 1) * head.size(0), vocab_size)
  ) {}

at::Tensor
rms_norm_lm_head::operator()(const at::Tensor& hidden, const at::Tensor& rows, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const at::Tensor normed = ops::cuda::rmsnorm(hidden.index_select(0, rows), this->norm, this->eps);
    at::Tensor logits = at::linear(normed, this->head);
    if (this->softcap) {
        logits = at::tanh(logits / *this->softcap) * *this->softcap;
    }
    return logits;
}

std::pair<std::int64_t, std::int64_t> rms_norm_lm_head::vocab_rows() const {
    return this->token_ids;
}

}  // namespace pulsarlm::models
