#include "pulsarlm/core/sampler.hpp"

#include "pulsarlm/ops/cuda/gumbel_race.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <limits>
#include <utility>

namespace pulsarlm::core {

namespace {

/*!
 * @brief The logits of every GPU side by side, [rows, size × columns], where the columns of a GPU past its vocabulary
 * rows hold -inf, so that they never win and have the probability 0.
 */
at::Tensor whole_vocabulary(const at::Tensor& logits, std::int64_t columns, const communicator& comm) {
    at::Tensor local = logits.contiguous().clone();
    local.narrow(1, columns, local.size(1) - columns).fill_(-std::numeric_limits<float>::infinity());
    if (comm.size() == 1) {
        return local;
    }
    const auto size = static_cast<std::int64_t>(comm.size());
    const std::int64_t rows = local.size(0);
    return comm.all_gather(local).view({size, rows, local.size(1)}).permute({1, 0, 2}).reshape({rows, -1});
}

}  // namespace

sampler::sampler(communicator&& comm, std::pair<std::int64_t, std::int64_t> vocab_rows, noise_stream stream)
: comm(std::move(comm)),
  vocab_rows(vocab_rows),
  stream(stream) {}

at::Tensor sampler::operator()(const at::Tensor& logits, const sampling_inputs& inputs, c10::cuda::CUDAStream stream) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto [first_token_id, last_token_id] = this->vocab_rows;
    const std::int64_t columns = last_token_id - first_token_id;
    if (inputs.filters) {
        return sample(whole_vocabulary(logits, columns, this->comm), inputs, this->stream);
    }
    at::Tensor keys = ops::cuda::gumbel_race(
        logits.narrow(1, 0, columns).contiguous(),
        inputs.temperatures,
        inputs.draws,
        first_token_id,
        static_cast<std::int64_t>(this->stream)
    );
    if (this->comm.size() > 1) {
        keys = std::get<0>(this->comm.all_gather(keys).view({static_cast<std::int64_t>(this->comm.size()), -1}).max(0));
    }
    return 0xffffffffll - keys.bitwise_and(0xffffffffll);
}

}  // namespace pulsarlm::core
