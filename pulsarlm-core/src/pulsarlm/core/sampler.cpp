#include "pulsarlm/core/sampler.hpp"

#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/cuda/gumbel_race.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace pulsarlm::core {

namespace {

template <typename value_type>
at::Tensor rows_on_device(const std::vector<value_type>& values, at::ScalarType dtype, at::Device device) {
    at::Tensor pinned = at::empty(
        {static_cast<std::int64_t>(values.size())},
        at::TensorOptions().dtype(dtype).pinned_memory(true)
    );
    std::ranges::copy(values, static_cast<value_type*>(pinned.data_ptr()));
    return pinned.to(device, /*non_blocking=*/true);
}

at::Tensor
race_winners(const at::Tensor& scores, const at::Tensor& temperatures, const at::Tensor& draws, noise_stream stream) {
    const at::Tensor keys = ops::cuda::gumbel_race(scores, temperatures, draws, 0, static_cast<std::int64_t>(stream));
    return 0xffffffffll - keys.bitwise_and(0xffffffffll);
}

}  // namespace

std::uint64_t sampling_seed(std::optional<std::uint64_t> seed) {
    if (seed) {
        return *seed;
    }
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32) | device();
}

float input_temperature(const sampling_params& params) noexcept {
    return params.temperature > 0.0 ? static_cast<float>(params.temperature) : 0.0f;
}

std::int64_t input_top_k(const sampling_params& params) noexcept {
    return params.top_k > 0 ? static_cast<std::int64_t>(params.top_k) : std::numeric_limits<std::int64_t>::max();
}

float input_top_p(const sampling_params& params) noexcept {
    return params.top_p > 0.0 && params.top_p < 1.0 ? static_cast<float>(params.top_p) : 2.0f;
}

bool filters(const sampling_params& params) noexcept {
    return params.temperature > 0.0 && (params.top_k > 0 || (params.top_p > 0.0 && params.top_p < 1.0));
}

sampling_inputs
make_sampling_inputs(std::span<const sampling_params> params, std::span<const sampling_draw> draws, at::Device device) {
    assert(draws.size() == params.size());
    std::vector<float> temperature;
    std::vector<std::int64_t> top_k;
    std::vector<float> top_p;
    std::vector<std::int64_t> seeds_then_counts(2 * params.size());
    bool any_filters = false;
    for (std::size_t row = 0; row < params.size(); row++) {
        any_filters |= filters(params[row]);
        temperature.push_back(input_temperature(params[row]));
        top_k.push_back(input_top_k(params[row]));
        top_p.push_back(input_top_p(params[row]));
        seeds_then_counts[row] = static_cast<std::int64_t>(draws[row].seed);
        seeds_then_counts[params.size() + row] = static_cast<std::int64_t>(draws[row].count);
    }
    const auto rows = static_cast<std::int64_t>(params.size());
    return sampling_inputs{
        .temperatures = rows_on_device(temperature, at::kFloat, device),
        .top_k = rows_on_device(top_k, at::kLong, device),
        .top_p = rows_on_device(top_p, at::kFloat, device),
        .draws = rows_on_device(seeds_then_counts, at::kLong, device).view({2, rows}),
        .filters = any_filters,
    };
}

// With top_k or top_p the race runs over the log of the kept probabilities in rank order, at temperature 1 for a
// drawing row and 0 for an argmax row.
at::Tensor sample(const at::Tensor& logits, const sampling_inputs& inputs) {
    return sample(logits, inputs, noise_stream::target);
}

at::Tensor sample(const at::Tensor& logits, const sampling_inputs& inputs, noise_stream stream) {
    if (!inputs.filters) {
        return race_winners(logits.contiguous(), inputs.temperatures, inputs.draws, stream);
    }
    const std::int64_t vocab = logits.size(1);
    at::Tensor drawing = inputs.temperatures > 0.0f;
    at::Tensor divisor = at::where(drawing, inputs.temperatures, at::ones_like(inputs.temperatures)).unsqueeze(1);
    auto [sorted, order] = at::sort(at::softmax(logits.to(at::kFloat) / divisor, -1), -1, /*descending=*/true);
    at::Tensor ranks = at::arange(vocab, sorted.options().dtype(at::kLong)).unsqueeze(0);
    at::Tensor kept = ranks < inputs.top_k.unsqueeze(1);
    kept &= at::cumsum(sorted, -1) - sorted <= inputs.top_p.unsqueeze(1);
    at::Tensor rank = race_winners(at::log(sorted * kept).contiguous(), drawing.to(at::kFloat), inputs.draws, stream);
    return order.gather(1, rank.unsqueeze(1)).squeeze(1);
}

at::Tensor
sample(const at::Tensor& logits, std::span<const sampling_params> params, std::span<const sampling_draw> draws) {
    assert(params.size() == static_cast<std::size_t>(logits.size(0)));
    return sample(logits, make_sampling_inputs(params, draws, logits.device()));
}

// A sequence accepts while sample t equals draft t + 1, then the sample after them.
at::Tensor count_accepted_tokens(
    const at::Tensor& verified,
    const at::Tensor& drafted,
    const at::Tensor& stop_tokens,
    const at::Tensor& max_accepted_token_counts
) {
    const std::int64_t rows = verified.size(1);
    at::Tensor accepted_counts = verified.narrow(1, 0, rows - 1).eq(drafted).to(at::kLong).cumprod(1).sum(1) + 1;
    if (stop_tokens.numel() > 0) {
        at::Tensor stops = at::isin(verified, stop_tokens);
        at::Tensor first_stop = at::where(stops.any(1), stops.to(at::kLong).argmax(1), rows);
        accepted_counts = at::minimum(accepted_counts, first_stop + 1);
    }
    return at::minimum(accepted_counts, max_accepted_token_counts);
}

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
