#include "pulsarlm/core/draft_sampler.hpp"

#include "pulsarlm/ops/cuda/block_writes.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cassert>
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

/*!
 * @brief A batch of the draft model that shares the blocks of the step and starts each request shift positions after
 * the first input token of the request in the step.
 */
batch pass_batch(
    const batch& step,
    const at::Tensor& token_ids,
    const at::Tensor& offsets,
    const at::Tensor& shift,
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
 * @brief The sampling inputs whose draw counts are those of sampling plus offsets.
 */
sampling_inputs counted(const sampling_inputs& sampling, const at::Tensor& offsets) {
    return sampling_inputs{
        .temperatures = sampling.temperatures,
        .top_k = sampling.top_k,
        .top_p = sampling.top_p,
        .draws = at::stack({sampling.draws[0], sampling.draws[1] + offsets}),
        .filters = sampling.filters,
    };
}

}  // namespace

draft_sampler::draft_sampler(
    pulsarlm::draft_model& model,
    pulsarlm::lm_head& head,
    communicator&& comm,
    std::size_t page_size,
    std::size_t hidden_state_layout,
    std::size_t hidden_state_bytes
)
: model(model),
  head(head),
  sampler(std::move(comm), head.vocab_rows(), noise_stream::draft),
  page_size(page_size),
  hidden_state_layout(hidden_state_layout),
  hidden_state_bytes(hidden_state_bytes) {}

draft_output draft_sampler::operator()(
    const batch& b,
    const draft_inputs& inputs,
    const sampling_inputs& sampling,
    std::int64_t num_drafts,
    c10::cuda::CUDAStream stream
) {
    c10::cuda::CUDAStreamGuard guard(stream);
    const auto page = static_cast<std::int64_t>(this->page_size);
    const std::int64_t requests = b.request_offsets.size(0) - 1;
    const std::int64_t tokens = b.request_token_ids.size(0);
    const std::int64_t hidden_dim = inputs.hidden.size(1);
    assert(static_cast<std::size_t>(hidden_dim) * inputs.hidden.element_size() == this->hidden_state_bytes);
    const at::Tensor step_offsets = b.request_offsets.to(at::kLong);
    const at::Tensor active = (step_offsets.narrow(0, 1, requests) - step_offsets.narrow(0, 0, requests)) > 0;
    const at::Tensor kept = inputs.accepted_count.to(at::kLong);
    const at::Tensor reads = inputs.reads_hidden_state_block & active;
    const at::Tensor skipped = 1 - reads.to(at::kLong);

    // The first pass runs on input tokens skipped .. kept of each request, then on its next token, each with the hidden
    // state of the token before it: from the step, or for input token 0 from the hidden state block.
    const at::Tensor first_counts = at::where(active, kept + 2 - skipped, at::zeros_like(kept));
    const at::Tensor first_offsets = at::cat({at::zeros({1}, kept.options()), first_counts.cumsum(0)});
    const std::int64_t first_tokens = tokens + requests;
    const auto [owners, valid] = token_requests(first_offsets, first_tokens);
    const at::Tensor input_index = at::arange(first_tokens, owners.options()) - first_offsets.index_select(0, owners) +
        skipped.index_select(0, owners);
    const at::Tensor is_next = input_index.eq(kept.index_select(0, owners) + 1);
    const at::Tensor step_rows = (step_offsets.index_select(0, owners) + input_index).clamp(0, tokens - 1);
    const at::Tensor token_ids = at::where(
        valid,
        at::where(is_next, inputs.next_tokens.index_select(0, owners), b.request_token_ids.index_select(0, step_rows)),
        at::zeros_like(owners)
    );
    const at::Tensor block_hidden = ops::cuda::read_hidden_states(
        reads,
        b.request_rope_positions,
        b.request_block_offsets.select(0, static_cast<std::int64_t>(this->hidden_state_layout)),
        b.sequence_block_ptrs,
        0,
        hidden_dim,
        inputs.hidden.scalar_type()
    );
    const at::Tensor before_rows = (step_offsets.index_select(0, owners) + input_index - 1).clamp(0, tokens - 1);
    const at::Tensor hidden = at::where(
        (valid & input_index.gt(0)).unsqueeze(1),
        inputs.hidden.index_select(0, before_rows),
        at::where(valid.unsqueeze(1), block_hidden.index_select(0, owners), at::zeros({1}, inputs.hidden.options()))
    );

    std::vector<at::Tensor> draft_tokens;
    std::vector<at::Tensor> draft_logits;
    batch pass = pass_batch(b, token_ids, first_offsets, skipped, page);
    at::Tensor pass_hidden = hidden;
    at::Tensor pass_offsets = first_offsets;
    const at::Tensor single_offsets = at::cat({at::zeros({1}, kept.options()), active.to(at::kLong).cumsum(0)});
    const auto [single_owners, single_valid] = token_requests(single_offsets, requests);
    for (std::int64_t draft = 0; draft < num_drafts; draft++) {
        const model_output passed = this->model(pass, pass_hidden, stream);
        const at::Tensor last_rows = (pass_offsets.narrow(0, 1, requests) - 1).clamp_min(0);
        const at::Tensor logits = this->head(passed.hidden, last_rows, stream);
        const at::Tensor drawn = this->sampler(logits, counted(sampling, kept + 1 + draft), stream);
        draft_tokens.push_back(drawn);
        draft_logits.push_back(logits);
        if (draft + 1 == num_drafts) {
            break;
        }
        // The next pass runs on the draft token of each request, with the hidden state of the draft model before it.
        const at::Tensor last_hidden = passed.hidden.index_select(0, last_rows);
        pass_hidden = at::where(
            single_valid.unsqueeze(1),
            last_hidden.index_select(0, single_owners),
            at::zeros({1}, last_hidden.options())
        );
        pass = pass_batch(
            b,
            at::where(single_valid, drawn.index_select(0, single_owners), at::zeros_like(single_owners)),
            single_offsets,
            kept + 2 + draft,
            page
        );
        pass_offsets = single_offsets;
    }
    return draft_output{
        .draft_tokens = at::stack(draft_tokens, 1),
        .draft_logits = at::stack(draft_logits, 1),
    };
}

}  // namespace pulsarlm::core
