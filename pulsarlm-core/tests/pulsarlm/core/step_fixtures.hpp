#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/model.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace pulsarlm::core::testing {

inline constexpr std::int64_t vocabulary = 32;

enum class model_layouts { kv, kv_and_recurrent_state };

inline constexpr std::size_t successor_block_bytes = 64;

inline std::vector<block_descriptor> make_model_descriptors(model_layouts layouts, std::size_t block_bytes) {
    std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = block_bytes, .layout_id = 0, .query_heads = 1}
    };
    if (layouts == model_layouts::kv_and_recurrent_state) {
        descriptors.push_back(recurrent_state_block_descriptor{.bytes = block_bytes, .layout_id = 1});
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
 * @brief A successor_model of one kv layout whose mass in column j of every block is mass_columns[j] and whose norm
 * in column j of every block is norm_columns[j].
 *
 * The kv layout has one query head and is the first layout, so that column j of the block at index i of its segment
 * is entry i x draft_slots + j of both sequence_mass and sequence_mass_norm.
 */
class constant_mass_model final : public pulsarlm::model {
  public:
    /*!
     * @param mass_columns float32 [draft_slots] on the GPU of the step.
     * @param norm_columns float32 [draft_slots] on the GPU of the step.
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
        const std::int64_t blocks = b.sequence_block_ptrs.size(0);
        output.sequence_mass = this->mass_columns.repeat({blocks});
        output.sequence_mass_norm = this->norm_columns.repeat({blocks});
        return output;
    }

  private:
    successor_model successor;
    at::Tensor mass_columns;  // fp32 [draft_slots]
    at::Tensor norm_columns;  // fp32 [draft_slots]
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
        .draft_slots = 2,
        .max_running_requests = 3,
        .max_context_window = 16,
        .max_prefill_tokens = 8,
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

}  // namespace pulsarlm::core::testing
