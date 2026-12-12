#include "pulsarlm/core/rejection_sampler.hpp"

#include "pulsarlm/ops/cuda/gumbel_race.hpp"
#include "pulsarlm/ops/cuda/uniform_draws.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <limits>
#include <utility>

namespace pulsarlm::core {

namespace {

constexpr float negative_infinity = -std::numeric_limits<float>::infinity();

/*!
 * @brief The logits of every GPU side by side, [..., size × columns], where the columns of a GPU past its vocabulary
 * rows hold -inf.
 */
at::Tensor whole_vocabulary(const at::Tensor& logits, std::int64_t columns, const communicator& comm) {
    at::Tensor local = logits.to(at::kFloat).contiguous().clone();
    local.narrow(-1, columns, local.size(-1) - columns).fill_(negative_infinity);
    if (comm.size() == 1) {
        return local;
    }
    const auto size = static_cast<std::int64_t>(comm.size());
    std::vector<std::int64_t> sizes = local.sizes().vec();
    const std::int64_t width = sizes.back();
    const std::int64_t rows = local.numel() / width;
    at::Tensor gathered = comm.all_gather(local.view({rows, width})).view({size, rows, width});
    sizes.back() = size * width;
    return gathered.permute({1, 0, 2}).reshape(sizes);
}

/*!
 * @brief The largest value of each row over the GPUs of comm.
 */
at::Tensor maximum_over(const at::Tensor& values, const communicator& comm) {
    if (comm.size() == 1) {
        return values;
    }
    const auto size = static_cast<std::int64_t>(comm.size());
    return std::get<0>(comm.all_gather(values.contiguous()).view({size, -1}).max(0)).view(values.sizes());
}

/*!
 * @brief The log probabilities of the token ids that the columns of logits hold, [rows, columns]: softmax(logits /
 * temperature) over the whole vocabulary, kept to top_k and top_p and normalized again when the row filters, and 0 at
 * the argmax and -inf elsewhere for a temperature of 0.
 *
 * Without whole, the columns are one part of a vocabulary split over the GPUs of comm, and no row filters. With whole,
 * the columns are the whole vocabulary on every GPU.
 */
at::Tensor log_probabilities(
    const at::Tensor& logits,
    const at::Tensor& temperatures,
    const at::Tensor& top_k,
    const at::Tensor& top_p,
    bool whole,
    const communicator& comm
) {
    const at::Tensor drawing = (temperatures > 0.0f).unsqueeze(1);
    const at::Tensor divisor = at::where(drawing, temperatures.unsqueeze(1), at::ones_like(temperatures.unsqueeze(1)));
    const at::Tensor scaled = logits.to(at::kFloat) / divisor;
    const at::Tensor maximum = maximum_over(std::get<0>(scaled.max(1)), whole ? communicator() : comm);
    const at::Tensor argmax = scaled.eq(maximum.unsqueeze(1));
    at::Tensor log_p;
    if (whole) {
        log_p = at::log_softmax(scaled, 1);
        auto [sorted, order] = at::sort(log_p.exp(), 1, /*descending=*/true);
        const at::Tensor ranks = at::arange(sorted.size(1), sorted.options().dtype(at::kLong)).unsqueeze(0);
        at::Tensor kept = ranks < top_k.unsqueeze(1);
        kept &= at::cumsum(sorted, 1) - sorted <= top_p.unsqueeze(1);
        const at::Tensor kept_columns = at::zeros_like(kept).scatter(1, order, kept);
        log_p = at::log_softmax(scaled.masked_fill(kept_columns.logical_not(), negative_infinity), 1);
    } else {
        const at::Tensor local_normalizer = at::logsumexp(scaled, {1});
        at::Tensor normalizer = local_normalizer;
        if (comm.size() > 1) {
            const auto size = static_cast<std::int64_t>(comm.size());
            normalizer = at::logsumexp(comm.all_gather(local_normalizer.contiguous()).view({size, -1}), {0});
        }
        log_p = scaled - normalizer.unsqueeze(1);
    }
    const at::Tensor one_hot = at::where(argmax, at::zeros_like(log_p), at::full_like(log_p, negative_infinity));
    return at::where(drawing, log_p, one_hot);
}

/*!
 * @brief The draws [2, rows] whose seeds are those of the requests of rows and whose counts are their counts plus
 * offsets.
 */
at::Tensor offset_draws(const at::Tensor& draws, const at::Tensor& requests, const at::Tensor& offsets) {
    return at::stack({draws[0].index_select(0, requests), draws[1].index_select(0, requests) + offsets});
}

}  // namespace

rejection_sampler::rejection_sampler(communicator&& comm, std::pair<std::int64_t, std::int64_t> vocab_rows)
: comm(std::move(comm)),
  vocab_rows(vocab_rows) {}

verification_output rejection_sampler::operator()(
    const verification_inputs& inputs,
    const sampling_inputs& sampling,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto [first_token_id, last_token_id] = this->vocab_rows;
    const std::int64_t requests = inputs.draft_counts.size(0);
    const std::int64_t drafts = inputs.draft_tokens.size(1);
    const bool whole = sampling.filters;
    const std::int64_t first_column = whole ? 0 : first_token_id;
    const at::Tensor logits = whole ? whole_vocabulary(inputs.logits, last_token_id - first_token_id, this->comm)
                                    : inputs.logits.narrow(1, 0, last_token_id - first_token_id).to(at::kFloat);
    const at::Tensor draft_logits = whole
        ? whole_vocabulary(inputs.draft_logits, last_token_id - first_token_id, this->comm)
        : inputs.draft_logits.narrow(2, 0, last_token_id - first_token_id).to(at::kFloat);
    const std::int64_t columns = logits.size(1);
    const auto options = inputs.draft_tokens.options();

    // Pair (r, j) is draft token j of request r, verified by logit row logit_offsets[r] + j.
    const at::Tensor pair_requests = at::arange(requests, options).repeat_interleave(drafts);
    const at::Tensor pair_drafts = at::arange(drafts, options).repeat({requests});
    const at::Tensor offsets = inputs.logit_offsets.to(at::kLong);
    const at::Tensor last_rows = (offsets.narrow(0, 1, requests) - 1).clamp_min(0);
    const at::Tensor pair_rows = at::minimum(
        offsets.narrow(0, 0, requests).index_select(0, pair_requests) + pair_drafts,
        last_rows.index_select(0, pair_requests)
    );
    auto pair_values = [&](const at::Tensor& values) { return values.index_select(0, pair_requests); };

    const at::Tensor log_p = log_probabilities(
        at::cat({logits.index_select(0, pair_rows), logits.index_select(0, last_rows)}),
        at::cat({pair_values(sampling.temperatures), sampling.temperatures}),
        at::cat({pair_values(sampling.top_k), sampling.top_k}),
        at::cat({pair_values(sampling.top_p), sampling.top_p}),
        whole,
        this->comm
    );
    const at::Tensor pair_log_p = log_p.narrow(0, 0, requests * drafts);
    const at::Tensor bonus_log_p = log_p.narrow(0, requests * drafts, requests);
    const at::Tensor pair_log_q = log_probabilities(
        draft_logits.reshape({requests * drafts, columns}),
        pair_values(sampling.temperatures),
        pair_values(sampling.top_k),
        pair_values(sampling.top_p),
        whole,
        this->comm
    );

    // The log probabilities of each draft token under p and q, from the GPU whose columns hold it.
    const at::Tensor draft_tokens = inputs.draft_tokens.reshape({requests * drafts});
    const at::Tensor local_columns = draft_tokens - first_column;
    const at::Tensor held = (local_columns >= 0) & (local_columns < columns);
    const at::Tensor gather_columns = local_columns.clamp(0, columns - 1).unsqueeze(1);
    auto draft_value = [&](const at::Tensor& values) {
        const at::Tensor local = at::where(held, values.gather(1, gather_columns).squeeze(1), negative_infinity);
        return maximum_over(local, whole ? communicator() : this->comm);
    };
    const at::Tensor log_p_draft = draft_value(pair_log_p);
    const at::Tensor log_q_draft = draft_value(pair_log_q);
    const at::Tensor uniforms = ops::cuda::draw_uniforms(
        offset_draws(sampling.draws, pair_requests, pair_drafts),
        static_cast<std::int64_t>(noise_stream::acceptance)
    );
    const at::Tensor counted = pair_drafts < pair_values(inputs.draft_counts.to(at::kLong));
    const at::Tensor accepts = counted & (log_p_draft > negative_infinity) &
        (at::log(uniforms) + log_q_draft <= log_p_draft);

    // The kept draft tokens lead the drafts of a request, end before the first accepted stop token, and leave room for
    // the next token under max_accepted.
    const at::Tensor accepted = accepts.view({requests, drafts}).to(at::kLong).cumprod(1).sum(1);
    at::Tensor limit = inputs.max_accepted.to(at::kLong) - 1;
    if (inputs.stop_tokens.numel() > 0 && drafts > 0) {
        const at::Tensor stops = at::isin(inputs.draft_tokens, inputs.stop_tokens) &
            (pair_drafts.view({requests, drafts}) < accepted.unsqueeze(1));
        const at::Tensor first_stop = at::where(
            stops.any(1),
            stops.to(at::kLong).argmax(1),
            at::full_like(accepted, drafts + 1)
        );
        limit = at::minimum(limit, first_stop);
    }
    const at::Tensor kept = at::minimum(accepted, limit).clamp_min(0);

    // A kept draft token cut by a limit is the next token. Otherwise the next token is drawn from max(0, p - q) at the
    // first rejected draft token, or from p after the last draft token.
    const at::Tensor draft_counts = inputs.draft_counts.to(at::kLong);
    const at::Tensor rejected = kept.lt(draft_counts) & kept.eq(accepted);
    const at::Tensor rejected_pairs = at::arange(requests, options) * drafts +
        kept.clamp_max(std::max<std::int64_t>(drafts - 1, 0));
    at::Tensor scores = bonus_log_p;
    if (drafts > 0) {
        const at::Tensor residual = at::log((pair_log_p.index_select(0, rejected_pairs).exp() -
                                             pair_log_q.index_select(0, rejected_pairs).exp())
                                                .clamp_min(0.0f));
        scores = at::where(rejected.unsqueeze(1), residual, bonus_log_p);
    }
    const at::Tensor drawing = (sampling.temperatures > 0.0f).to(at::kFloat);
    const at::Tensor race_counts = at::where(rejected, kept, draft_counts);
    at::Tensor keys = ops::cuda::gumbel_race(
        scores.contiguous(),
        drawing,
        offset_draws(sampling.draws, at::arange(requests, options), race_counts),
        first_column,
        static_cast<std::int64_t>(noise_stream::target)
    );
    if (!whole) {
        keys = maximum_over(keys, this->comm);
    }
    const at::Tensor drawn = 0xffffffffll - keys.bitwise_and(0xffffffffll);
    at::Tensor next_tokens = drawn;
    if (drafts > 0) {
        const at::Tensor cut_token = inputs.draft_tokens.gather(1, kept.clamp_max(drafts - 1).unsqueeze(1)).squeeze(1);
        next_tokens = at::where(kept.lt(accepted), cut_token, drawn);
    }
    return verification_output{
        .accepted_count = kept.to(at::kInt),
        .next_tokens = next_tokens,
    };
}

}  // namespace pulsarlm::core
