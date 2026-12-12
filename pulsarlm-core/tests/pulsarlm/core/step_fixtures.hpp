#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/request_params_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

inline constexpr std::int64_t vocabulary = 32;

enum class model_layouts { kv, kv_and_recurrent_state, kv_and_sliding_window };

inline constexpr std::size_t successor_block_bytes = 64;

/*!
 * @brief The window of the sliding window layout of model_layouts::kv_and_sliding_window, which is no multiple of the
 * page size of step_shape().
 */
inline constexpr std::size_t successor_window = 6;

inline std::vector<block_descriptor> make_model_descriptors(model_layouts layouts, std::size_t block_bytes) {
    std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = block_bytes, .layout_id = 0, .query_heads = 1}
    };
    if (layouts == model_layouts::kv_and_recurrent_state) {
        descriptors.push_back(recurrent_state_block_descriptor{.bytes = block_bytes, .layout_id = 1});
    }
    if (layouts == model_layouts::kv_and_sliding_window) {
        descriptors.push_back(
            sliding_window_block_descriptor{.bytes = block_bytes, .layout_id = 2, .window_size = successor_window}
        );
    }
    return descriptors;
}

inline at::Tensor one_hot_tokens(const at::Tensor& token_ids) {
    return at::zeros({token_ids.size(0), vocabulary}, token_ids.options().dtype(at::kFloat))
        .scatter_(1, token_ids.remainder(vocabulary).unsqueeze(1), 1.0);
}

/*!
 * @brief A model whose hidden state of an input token is the one-hot encoding of the token modulo vocabulary.
 */
class successor_model final : public pulsarlm::model {
  public:
    batch last_batch;

    explicit successor_model(model_layouts layouts)
    : successor_model(layouts, successor_block_bytes) {}

    /*!
     * @param block_bytes The bytes of a block of every layout of the model.
     */
    successor_model(model_layouts layouts, std::size_t block_bytes)
    : descriptors(make_model_descriptors(layouts, block_bytes)) {}

    explicit successor_model(std::vector<block_descriptor> descriptors)
    : descriptors(std::move(descriptors)) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->descriptors;
    }

    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        this->last_batch = b;
        const at::Tensor hidden = one_hot_tokens(b.request_token_ids);
        const at::Tensor no_mass = at::empty({0}, hidden.options());
        return model_output{
            .hidden = hidden,
            .draft_hidden = hidden,
            .sequence_mass = no_mass,
            .sequence_mass_norm = no_mass,
        };
    }

  private:
    std::vector<block_descriptor> descriptors;
};

/*!
 * @brief A successor_model that copies the sequence offsets and the RoPE positions of the sequence blocks of every
 * batch to tensors of the test, so that the test can read the block lists that the last step used.
 */
class list_recording_model final : public pulsarlm::model {
  public:
    /*!
     * @param sequence_offsets int32 [layouts, max_running_requests + 1] on the GPU of the step.
     * @param sequence_rope_positions int32 [max_running_requests x request blocks] on the GPU of the step.
     */
    list_recording_model(
        model_layouts layouts,
        const at::Tensor& sequence_offsets,
        const at::Tensor& sequence_rope_positions
    )
    : successor(layouts),
      sequence_offsets(sequence_offsets),
      sequence_rope_positions(sequence_rope_positions) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->successor.block_descriptors();
    }

    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        model_output output = this->successor(b, stream);
        this->sequence_offsets.copy_(b.sequence_offsets);
        this->sequence_rope_positions.copy_(b.sequence_rope_positions);
        return output;
    }

  private:
    successor_model successor;
    at::Tensor sequence_offsets;  // int32 [layouts, max_running_requests + 1]
    at::Tensor sequence_rope_positions;  // int32 [max_running_requests x request blocks]
};

/*!
 * @return bool [sequence blocks], whether each block of b is a block of a request and starts at or before the RoPE
 * position of the last input token of that request. The other blocks are after the page of the last input token of
 * their request, or are padding.
 */
inline at::Tensor blocks_up_to_last_page(const batch& b) {
    const std::int64_t requests = b.request_offsets.size(0) - 1;
    const std::int64_t blocks = b.sequence_block_ptrs.size(0);
    const at::Tensor list_ends = b.sequence_offsets.to(at::kLong).narrow(1, 1, requests).reshape({-1});
    const at::Tensor block_ids = at::arange(blocks, list_ends.options());
    const at::Tensor block_lists = at::searchsorted(list_ends, block_ids, false, true);
    const at::Tensor inside_lists = block_lists.lt(list_ends.size(0));
    const at::Tensor block_requests = at::remainder(block_lists.clamp_max(list_ends.size(0) - 1), requests);
    const at::Tensor request_offsets = b.request_offsets.to(at::kLong);
    const at::Tensor input_counts = request_offsets.narrow(0, 1, requests) - request_offsets.narrow(0, 0, requests);
    const at::Tensor last_rope_positions = b.request_rope_positions + (input_counts - 1).clamp_min(0);
    return inside_lists &
        b.sequence_rope_positions.to(at::kLong).le(last_rope_positions.index_select(0, block_requests));
}

/*!
 * @brief A successor_model of one kv layout whose mass in column j of every block up to the page of the last input
 * token of its request is mass_columns[j] and whose norm in column j of such a block is norm_columns[j]. A block after
 * that page has the mass 0 and the norm 0.
 *
 * The kv layout has one query head and is the first layout, so that column j of the block at index i of its segment
 * is entry i x max_decode_tokens + j of both sequence_mass and sequence_mass_norm.
 */
class constant_mass_model final : public pulsarlm::model {
  public:
    /*!
     * @param mass_columns float32 [max_decode_tokens] on the GPU of the step.
     * @param norm_columns float32 [max_decode_tokens] on the GPU of the step.
     */
    constant_mass_model(const at::Tensor& mass_columns, const at::Tensor& norm_columns)
    : successor(model_layouts::kv),
      mass_columns(mass_columns),
      norm_columns(norm_columns) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->successor.block_descriptors();
    }

    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        model_output output = this->successor(b, stream);
        const at::Tensor kept_blocks = blocks_up_to_last_page(b).unsqueeze(1);
        output.sequence_mass = at::where(kept_blocks, this->mass_columns.unsqueeze(0), 0.0).reshape({-1});
        output.sequence_mass_norm = at::where(kept_blocks, this->norm_columns.unsqueeze(0), 0.0).reshape({-1});
        return output;
    }

  private:
    successor_model successor;
    at::Tensor mass_columns;  // fp32 [max_decode_tokens]
    at::Tensor norm_columns;  // fp32 [max_decode_tokens]
};

/*!
 * @brief A successor_model of one kv layout with one query head whose mass of a block for one input token is the
 * mass weight of the token times the entry of page_masses at the page of the RoPE position of the block, and whose norm
 * is the weight times the entry of page_norms at that page.
 * A block after the page of the last input token of its request has the mass 0 and the norm 0.
 *
 * Column j of a block of a request with at most max_decode_tokens input tokens contains the mass of input token j, and
 * column 0 of a block of a request with more input tokens contains the sum of the masses of all its input tokens, as
 * accumulate_mass reads them. The test can change page_masses and page_norms between steps, also after the capture of
 * the step graphs.
 */
class page_mass_model final : public pulsarlm::model {
  public:
    /*!
     * @param page_masses float32 [pages] on the GPU of the step.
     * @param page_norms float32 [pages] on the GPU of the step.
     */
    page_mass_model(
        const at::Tensor& page_masses,
        const at::Tensor& page_norms,
        std::size_t page_size,
        std::size_t max_decode_tokens
    )
    : successor(model_layouts::kv),
      page_masses(page_masses),
      page_norms(page_norms),
      page_size(static_cast<std::int64_t>(page_size)),
      max_decode_tokens(static_cast<std::int64_t>(max_decode_tokens)) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->successor.block_descriptors();
    }

    model_output operator()(const batch& b, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        model_output output = this->successor(b, stream);
        const std::int64_t requests = b.request_offsets.size(0) - 1;
        const std::int64_t tokens = b.request_token_ids.size(0);
        const at::Tensor request_offsets = b.request_offsets.to(at::kLong);
        const at::Tensor request_ends = request_offsets.narrow(0, 1, requests);
        const at::Tensor token_ids = at::arange(tokens, request_offsets.options());
        const at::Tensor token_requests = at::searchsorted(request_ends, token_ids, false, true)
                                              .clamp_max(requests - 1);
        const at::Tensor token_indices = token_ids - request_offsets.index_select(0, token_requests);
        const at::Tensor input_counts = (request_ends - request_offsets.narrow(0, 0, requests))
                                            .index_select(0, token_requests);
        const at::Tensor columns = at::where(
                                       input_counts.gt(this->max_decode_tokens),
                                       at::zeros_like(token_indices),
                                       token_indices
        )
                                       .clamp_max(this->max_decode_tokens - 1);
        const at::Tensor request_weights = at::zeros(
                                               {requests * this->max_decode_tokens},
                                               b.request_mass_weights.options()
        )
                                               .index_add_(
                                                   0,
                                                   token_requests * this->max_decode_tokens + columns,
                                                   b.request_mass_weights
                                               )
                                               .view({requests, this->max_decode_tokens});

        const std::int64_t blocks = b.sequence_block_ptrs.size(0);
        const at::Tensor sequence_offsets = b.sequence_offsets[0].to(at::kLong);
        const at::Tensor block_ids = at::arange(blocks, sequence_offsets.options());
        const at::Tensor
            block_requests = at::searchsorted(sequence_offsets.narrow(0, 1, requests), block_ids, false, true)
                                 .clamp_max(requests - 1);
        const at::Tensor block_weights = request_weights.index_select(0, block_requests) *
            (block_ids.lt(sequence_offsets.select(0, requests)) & blocks_up_to_last_page(b))
                .unsqueeze(1)
                .to(at::kFloat);
        const at::Tensor block_pages = at::div(b.sequence_rope_positions.to(at::kLong), this->page_size, "floor")
                                           .clamp(0, this->page_masses.size(0) - 1);
        output.sequence_mass = (this->page_masses.index_select(0, block_pages).unsqueeze(1) * block_weights)
                                   .reshape({-1});
        output.sequence_mass_norm = (this->page_norms.index_select(0, block_pages).unsqueeze(1) * block_weights)
                                        .reshape({-1});
        return output;
    }

  private:
    successor_model successor;
    at::Tensor page_masses;  // fp32 [pages]
    at::Tensor page_norms;  // fp32 [pages]
    std::int64_t page_size;
    std::int64_t max_decode_tokens;
};

/*!
 * @brief A head whose largest logit of a row of successor_model is at the token after the input token, modulo
 * vocabulary.
 */
class successor_head final : public pulsarlm::lm_head {
  public:
    at::Tensor operator()(const at::Tensor& hidden, const at::Tensor& rows, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        return hidden.index_select(0, rows).roll(1, 1) * 100.0;
    }

    std::pair<std::int64_t, std::int64_t> vocab_rows() const override {
        return {0, vocabulary};
    }
};

/*!
 * @brief A draft model whose hidden state of an input token is the one-hot encoding of the token plus step minus 1,
 * modulo vocabulary. With successor_head, a draft pass on a token drafts the token plus step.
 */
class successor_draft_model final : public pulsarlm::draft_model {
  public:
    /*!
     * @brief The batch of every pass that the draft model received, in the order of the passes.
     */
    std::vector<batch> passes;

    explicit successor_draft_model(std::int64_t step)
    : step(step) {}

    std::span<const block_descriptor> block_descriptors() const override {
        return this->descriptors;
    }

    std::size_t draft_hidden_dim() const override {
        return static_cast<std::size_t>(vocabulary);
    }

    at::ScalarType draft_hidden_dtype() const override {
        return at::kFloat;
    }

    model_output operator()(const batch& pass, const at::Tensor&, c10::cuda::CUDAStream stream) override {
        c10::cuda::CUDAStreamGuard guard(stream);
        this->passes.push_back(pass);
        const at::Tensor drafted_hidden = one_hot_tokens(pass.request_token_ids + (this->step - 1));
        const at::Tensor no_mass = at::empty({0}, drafted_hidden.options());
        return model_output{
            .hidden = drafted_hidden,
            .draft_hidden = drafted_hidden,
            .sequence_mass = no_mass,
            .sequence_mass_norm = no_mass,
        };
    }

  private:
    std::int64_t step;
    std::vector<block_descriptor> descriptors{
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 10, .followed_layout_ids = {0}}
    };
};

inline rejection_sampler make_single_gpu_verifier() {
    return rejection_sampler(communicator(), {0, vocabulary});
}

inline engine_shape step_shape() {
    return engine_shape{
        .page_size = 4,
        .max_decode_tokens = 2,
        .max_running_requests = 3,
        .max_context_window = 16,
        .max_prefill_tokens = 8,
        .max_evicting_requests = 2,
    };
}

/*!
 * @brief A draft sampler on one GPU with the page size of step_shape().
 */
inline draft_sampler make_single_gpu_drafter(successor_draft_model& model, successor_head& head) {
    return draft_sampler(model, head, communicator(), step_shape().page_size);
}

template <typename element_type> void assign(const at::Tensor& part, const std::vector<element_type>& values) {
    part.copy_(at::tensor(values).view(part.sizes()).to(part.device()));
}

template <typename element_type> std::vector<element_type> host_copy(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

/*!
 * @return The params of a step without requests and without new blocks on target. The tensors have the sizes that
 * step_graph_set gives the size bucket size_bucket: ceil(size_bucket / shape.page_size) +
 * shape.max_running_requests appended blocks for each layout that is no recurrent state layout, and 2 x
 * shape.max_running_requests replaced blocks for each recurrent state layout. Every request slot names the scratch
 * request slot, and every other entry is 0.
 */
inline queue_step_params make_padding_params(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t size_bucket,
    at::Device target
) {
    std::int64_t recurrent_state_layouts = 0;
    for (const block_descriptor& descriptor : descriptors) {
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            recurrent_state_layouts++;
        }
    }
    const std::int64_t page_layouts = static_cast<std::int64_t>(descriptors.size()) - recurrent_state_layouts;
    const auto requests = static_cast<std::int64_t>(shape.max_running_requests);
    const auto bucket_pages = static_cast<std::int64_t>((size_bucket + shape.page_size - 1) / shape.page_size);
    const std::int64_t appended_blocks = page_layouts * (bucket_pages + requests);
    const std::int64_t replaced_blocks = 2 * recurrent_state_layouts * requests;
    const std::int64_t scratch_request_slot = requests;
    const at::TensorOptions int32_options = at::device(target).dtype(at::kInt);
    const at::TensorOptions int64_options = at::device(target).dtype(at::kLong);
    return queue_step_params{
        .request_slots = at::full({requests}, scratch_request_slot, int32_options),
        .input_token_counts = at::zeros({requests}, int32_options),
        .prefill_tokens = at::zeros({static_cast<std::int64_t>(size_bucket)}, int64_options),
        .appended_block_request_slots = at::full({appended_blocks}, scratch_request_slot, int32_options),
        .appended_block_layouts = at::zeros({appended_blocks}, int32_options),
        .appended_block_offsets = at::zeros({appended_blocks}, int32_options),
        .appended_block_ptrs = at::zeros({appended_blocks}, int64_options),
        .replaced_block_request_slots = at::full({replaced_blocks}, scratch_request_slot, int32_options),
        .replaced_block_indices = at::zeros({replaced_blocks}, int32_options),
        .replaced_block_ptrs = at::zeros({replaced_blocks}, int64_options),
    };
}

/*!
 * @return A table on target whose tensors contain the values of the tensors of table. When target is a GPU, the params
 * of the table on target contain the values of table.params. Otherwise the table on target has no params.
 */
inline request_table copy_table(const request_table& table, at::Device target) {
    const auto copy = [target](const at::Tensor& field) { return field.to(target, false, true); };
    device_array<request_params> params;
    if (target.is_cuda()) {
        params = device_array<request_params>(target, table.params.size());
        C10_CUDA_CHECK(cudaMemcpyAsync(
            params.data(),
            table.params.data(),
            table.params.size() * sizeof(request_params),
            cudaMemcpyDeviceToDevice,
            c10::cuda::getCurrentCUDAStream().stream()
        ));
    }
    return request_table{
        .params = std::move(params),
        .block_ptrs = copy(table.block_ptrs),
        .block_rope_positions = copy(table.block_rope_positions),
        .block_counts = copy(table.block_counts),
        .tokens = copy(table.tokens),
        .draft_hidden = copy(table.draft_hidden),
        .history_positions = copy(table.history_positions),
        .rope_positions = copy(table.rope_positions),
        .mass_sums = copy(table.mass_sums),
        .mass_norms = copy(table.mass_norms),
        .density_counts = copy(table.density_counts),
        .density_means = copy(table.density_means),
        .density_m2s = copy(table.density_m2s),
        .score_counts = copy(table.score_counts),
        .score_means = copy(table.score_means),
        .score_m2s = copy(table.score_m2s),
        .layout_offsets = copy(table.layout_offsets),
        .layout_mass_widths = copy(table.layout_mass_widths),
        .layout_mass_offsets = copy(table.layout_mass_offsets),
        .layout_head_offsets = copy(table.layout_head_offsets),
        .recurrent_layout_offsets = copy(table.recurrent_layout_offsets),
        .sliding_window_layouts = copy(table.sliding_window_layouts),
        .sliding_window_sizes = copy(table.sliding_window_sizes),
        .layout_kinds = copy(table.layout_kinds),
        .followed_layouts = copy(table.followed_layouts),
        .replica_layout_indices = copy(table.replica_layout_indices),
        .max_decode_tokens = table.max_decode_tokens,
        .page_size = table.page_size,
        .context_pages = table.context_pages,
        .has_replica_layouts = table.has_replica_layouts,
    };
}

/*!
 * @return Every tensor of table, in the order of the fields.
 */
inline std::vector<at::Tensor> table_fields(const request_table& table) {
    return std::vector<at::Tensor>{
        table.block_ptrs,
        table.block_rope_positions,
        table.block_counts,
        table.tokens,
        table.draft_hidden,
        table.history_positions,
        table.rope_positions,
        table.mass_sums,
        table.mass_norms,
        table.density_counts,
        table.density_means,
        table.density_m2s,
        table.score_counts,
        table.score_means,
        table.score_m2s,
        table.layout_offsets,
        table.layout_mass_widths,
        table.layout_mass_offsets,
        table.layout_head_offsets,
        table.recurrent_layout_offsets,
        table.sliding_window_layouts,
        table.sliding_window_sizes,
        table.layout_kinds,
        table.followed_layouts,
        table.replica_layout_indices,
    };
}

/*!
 * @return Whether every value of first that is no tensor equals the same value of second, every tensor of first has the
 * bytes of the same tensor of second, and the params of first equal the params of second.
 */
inline bool bitwise_equal_tables(const request_table& first, const request_table& second) {
    if (first.max_decode_tokens != second.max_decode_tokens || first.page_size != second.page_size ||
        first.context_pages != second.context_pages || first.has_replica_layouts != second.has_replica_layouts) {
        return false;
    }
    const std::vector<at::Tensor> first_fields = table_fields(first);
    const std::vector<at::Tensor> second_fields = table_fields(second);
    for (std::size_t field = 0; field < first_fields.size(); field++) {
        const at::Tensor first_bytes = first_fields[field].cpu().contiguous().flatten().view(at::kByte);
        const at::Tensor second_bytes = second_fields[field].cpu().contiguous().flatten().view(at::kByte);
        if (!at::equal(first_bytes, second_bytes)) {
            return false;
        }
    }
    return equal_request_params(download_request_params(first), download_request_params(second));
}

/*!
 * @brief Runs body(rank) for every rank on a thread of its own, with a stream of its own as the current stream of the
 * thread, and rethrows the exception of the first rank that threw once every thread has completed. body runs no
 * REQUIRE, because REQUIRE is unsafe outside the thread of the test.
 */
template <typename body_type> void run_on_ranks(std::size_t ranks, body_type body) {
    std::vector<std::exception_ptr> exceptions(ranks);
    std::vector<std::thread> threads;
    for (std::size_t rank = 0; rank < ranks; rank++) {
        threads.emplace_back([&body, &exceptions, rank] {
            try {
                c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
                c10::cuda::CUDAStreamGuard guard(stream);
                body(rank);
                stream.synchronize();
            } catch (...) {
                exceptions[rank] = std::current_exception();
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (const std::exception_ptr& exception : exceptions) {
        if (exception) {
            std::rethrow_exception(exception);
        }
    }
}

}  // namespace pulsarlm::core::testing
