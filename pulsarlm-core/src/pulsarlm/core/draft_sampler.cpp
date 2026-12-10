#include "pulsarlm/core/draft_sampler.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <utility>
#include <vector>

namespace pulsarlm::core {

namespace {

/*!
 * @brief The request of each of tokens token indices, by the token offsets of the requests, and whether the index lies
 * before the end of the last request.
 */
std::pair<at::Tensor, at::Tensor> token_requests(const at::Tensor& offsets, std::int64_t tokens) {
    const std::int64_t requests = offsets.size(0) - 1;
    const at::Tensor indices = at::arange(tokens, offsets.options());
    const at::Tensor
        owners = at::searchsorted(offsets.narrow(0, 1, requests), indices, /*out_int32=*/false, /*right=*/true)
                     .clamp_max(requests - 1);
    return {owners, indices < offsets[requests]};
}

at::Tensor running_offsets(const at::Tensor& counts) {
    const at::Tensor long_counts = counts.to(at::kLong);
    return at::cat({at::zeros({1}, long_counts.options()), long_counts.cumsum(0)});
}

/*!
 * @brief A batch of the draft model that shares the blocks of the step and starts each request shift positions after
 * the first input token of the request in the step.
 */
batch pass_batch(
    const batch& step,
    const at::Tensor& token_ids,
    const at::Tensor& offsets,
    std::int64_t shift,
    std::int64_t page_size
) {
    const at::Tensor page_shift = (step.request_rope_positions % page_size + shift).div(page_size, "floor");
    return batch{
        .request_token_ids = token_ids,
        .request_mass_weights = at::zeros({token_ids.size(0)}, step.request_mass_weights.options()),
        .request_offsets = offsets.to(at::kInt),
        .request_history_positions = step.request_history_positions + shift,
        .request_rope_positions = step.request_rope_positions + shift,
        .request_block_offsets = (step.request_block_offsets + page_shift.to(at::kInt).unsqueeze(0)).contiguous(),
        .sequence_block_ptrs = step.sequence_block_ptrs,
        .sequence_rope_positions = step.sequence_rope_positions,
        .sequence_offsets = step.sequence_offsets,
        .sequence_mass_offsets = step.sequence_mass_offsets,
    };
}

/*!
 * @brief The sampling inputs whose draw counts are those of sampling plus offset.
 */
sampling_inputs counted(const sampling_inputs& sampling, std::int64_t offset) {
    return sampling_inputs{
        .temperatures = sampling.temperatures,
        .top_k = sampling.top_k,
        .top_p = sampling.top_p,
        .draws = at::stack({sampling.draws[0], sampling.draws[1] + offset}),
        .filters = sampling.filters,
    };
}

}  // namespace

draft_sampler::draft_sampler(
    pulsarlm::draft_model& model,
    pulsarlm::lm_head& head,
    communicator&& comm,
    std::size_t page_size
)
: model(model),
  head(head),
  sampler(std::move(comm), head.vocab_rows(), noise_stream::draft),
  page_size(page_size) {}

draft_output draft_sampler::draft(
    const batch& b,
    const at::Tensor& next_tokens,
    const at::Tensor& hidden,
    const at::Tensor& drafts,
    const sampling_inputs& sampling,
    std::int64_t num_drafts,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto page = static_cast<std::int64_t>(this->page_size);
    const std::int64_t requests = b.request_offsets.size(0) - 1;
    const at::Tensor offsets = running_offsets(drafts);
    const auto [owners, valid] = token_requests(offsets, requests);
    const at::Tensor last_rows = (offsets.narrow(0, 1, requests) - 1).clamp_min(0);

    at::Tensor pass_tokens = at::where(valid, next_tokens.index_select(0, owners), at::zeros_like(owners));
    at::Tensor pass_hidden = at::where(
        valid.unsqueeze(1),
        hidden.index_select(0, owners),
        at::zeros({1}, hidden.options())
    );
    std::vector<at::Tensor> draft_tokens;
    std::vector<at::Tensor> draft_logits;
    for (std::int64_t draft = 0; draft < num_drafts; draft++) {
        const model_output passed = this->model(pass_batch(b, pass_tokens, offsets, draft, page), pass_hidden, stream);
        const at::Tensor logits = this->head(passed.hidden, last_rows, stream);
        const at::Tensor drawn = this->sampler(logits, counted(sampling, draft), stream);
        draft_tokens.push_back(drawn);
        draft_logits.push_back(logits);
        pass_tokens = at::where(valid, drawn.index_select(0, owners), at::zeros_like(owners));
        pass_hidden = at::where(valid.unsqueeze(1), passed.draft_hidden, at::zeros({1}, passed.draft_hidden.options()));
    }
    return draft_output{
        .draft_tokens = at::stack(draft_tokens, 1),
        .draft_logits = at::stack(draft_logits, 1),
    };
}

void draft_sampler::write_keys(
    const batch& b,
    const at::Tensor& draft_hidden,
    const at::Tensor& hidden,
    const at::Tensor& kept_counts,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const std::int64_t tokens = b.request_token_ids.size(0);
    const at::Tensor offsets = running_offsets(kept_counts);
    const auto [owners, valid] = token_requests(offsets, tokens);
    const at::Tensor input_index = at::arange(tokens, owners.options()) - offsets.index_select(0, owners);
    const at::Tensor step_rows = b.request_offsets.to(at::kLong).index_select(0, owners) + input_index;
    const at::Tensor token_ids = at::where(
        valid,
        b.request_token_ids.index_select(0, step_rows.clamp(0, tokens - 1)),
        at::zeros_like(owners)
    );
    const at::Tensor pass_hidden = at::where(
        (valid & input_index.gt(0)).unsqueeze(1),
        draft_hidden.index_select(0, (step_rows - 1).clamp(0, tokens - 1)),
        at::where(valid.unsqueeze(1), hidden.index_select(0, owners), at::zeros({1}, hidden.options()))
    );
    this->model(pass_batch(b, token_ids, offsets, 0, static_cast<std::int64_t>(this->page_size)), pass_hidden, stream);
}

}  // namespace pulsarlm::core
