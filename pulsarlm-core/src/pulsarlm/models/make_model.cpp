#include "pulsarlm/model.hpp"

#include "pulsarlm/models/gemma4.hpp"
#include "pulsarlm/models/llama.hpp"
#include "pulsarlm/models/qwen2.hpp"
#include "pulsarlm/models/qwen3_5.hpp"
#include "pulsarlm/models/qwen3_5_mtp.hpp"
#include "pulsarlm/models/qwen4_exp.hpp"
#include "pulsarlm/models/qwen4_exp_mtp.hpp"
#include "pulsarlm/models/qwen3.hpp"
#include "pulsarlm/models/vocab_parallel_lm_head.hpp"
#include "pulsarlm/models/weights.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>

namespace pulsarlm {

namespace {

template <typename model_type>
std::unique_ptr<model> make_dense(
    const models::dense_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    return std::make_unique<model_type>(
        config,
        weights,
        std::move(comm),
        static_cast<std::int64_t>(page_size),
        static_cast<std::int64_t>(max_decode_tokens),
        static_cast<std::int64_t>(max_running_requests),
        static_cast<std::int64_t>(max_context_window)
    );
}

template <typename config_type>
model_module_set make_qwen3_5(
    const config_type& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    const bool drafts = weights.contains("mtp.fc.weight");
    const at::Tensor head = weights.contains("lm_head.weight")
        ? weights.at("lm_head.weight")
        : models::required_weight(weights, "qwen3_5", "model.language_model.embed_tokens.weight");
    auto lm_head = std::make_unique<models::vocab_parallel_lm_head>(head, std::nullopt, config.vocab_size, comm);
    communicator draft_comm = comm;
    auto model = std::make_unique<models::qwen3_5_model<config_type>>(
        config,
        weights,
        std::move(comm),
        static_cast<std::int64_t>(page_size),
        static_cast<std::int64_t>(max_decode_tokens),
        static_cast<std::int64_t>(max_running_requests),
        static_cast<std::int64_t>(max_context_window),
        drafts && max_decode_tokens > 1
    );
    std::unique_ptr<pulsarlm::draft_model> draft = drafts ? std::make_unique<models::qwen3_5_mtp_model<config_type>>(
                                                                config,
                                                                weights,
                                                                model->block_descriptors(),
                                                                std::move(draft_comm),
                                                                static_cast<std::int64_t>(page_size),
                                                                static_cast<std::int64_t>(max_context_window)
                                                            )
                                                          : nullptr;
    return model_module_set{
        .model = std::move(model),
        .lm_head = std::move(lm_head),
        .draft_model = std::move(draft),
    };
}

model_module_set make_qwen4_exp(
    const models::qwen4_exp_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    const bool drafts = weights.contains("mtp.fc_embedding.weight");
    const at::Tensor head = weights.contains("lm_head.weight")
        ? weights.at("lm_head.weight")
        : models::required_weight(weights, "qwen4_exp", "model.language_model.embed_tokens.weight");
    auto lm_head = std::make_unique<models::vocab_parallel_lm_head>(head, std::nullopt, config.vocab_size, comm);
    communicator draft_comm = comm;
    auto model = std::make_unique<models::qwen4_exp>(
        config,
        weights,
        std::move(comm),
        static_cast<std::int64_t>(page_size),
        static_cast<std::int64_t>(max_decode_tokens),
        static_cast<std::int64_t>(max_running_requests),
        static_cast<std::int64_t>(max_context_window),
        drafts && max_decode_tokens > 1
    );
    std::unique_ptr<pulsarlm::draft_model> draft = drafts ? std::make_unique<models::qwen4_exp_mtp>(
                                                                config,
                                                                weights,
                                                                model->block_descriptors(),
                                                                std::move(draft_comm),
                                                                static_cast<std::int64_t>(page_size),
                                                                static_cast<std::int64_t>(max_context_window)
                                                            )
                                                          : nullptr;
    return model_module_set{
        .model = std::move(model),
        .lm_head = std::move(lm_head),
        .draft_model = std::move(draft),
    };
}

model_module_set make_dense_model(
    const model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    const models::dense_config& dense = config.dense_model;
    const at::Tensor head = dense.tie_word_embeddings
        ? models::required_weight(weights, config.architecture, "model.embed_tokens.weight")
        : models::required_weight(weights, config.architecture, "lm_head.weight");
    auto lm_head = std::make_unique<models::vocab_parallel_lm_head>(head, std::nullopt, dense.vocab_size, comm);
    std::unique_ptr<model> model;
    if (config.architecture == "qwen2") {
        model = make_dense<models::qwen2>(
            dense,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    } else if (config.architecture == "qwen3") {
        model = make_dense<models::qwen3>(
            dense,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    } else if (config.architecture == "llama") {
        model = make_dense<models::llama>(
            dense,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    } else {
        throw std::invalid_argument("unknown architecture " + config.architecture);
    }
    return model_module_set{
        .model = std::move(model),
        .lm_head = std::move(lm_head),
        .draft_model = nullptr,
    };
}

}  // namespace

std::size_t vocab_size(const any_model_config& config) {
    return std::visit(
        [](const auto& kind) -> std::size_t {
            if constexpr (std::is_same_v<std::decay_t<decltype(kind)>, model_config>) {
                return static_cast<std::size_t>(kind.dense_model.vocab_size);
            } else {
                return static_cast<std::size_t>(kind.vocab_size);
            }
        },
        config
    );
}

model_module_set make_model(
    const any_model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t max_decode_tokens,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    if (const auto* dense = std::get_if<model_config>(&config)) {
        return make_dense_model(
            *dense,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    }
    if (const auto* gemma = std::get_if<models::gemma4_config>(&config)) {
        auto lm_head = std::make_unique<models::vocab_parallel_lm_head>(
            models::required_weight(weights, "gemma4", "model.language_model.embed_tokens.weight"),
            gemma->final_logit_softcapping,
            gemma->vocab_size,
            comm
        );
        return model_module_set{
            .model = std::make_unique<models::gemma4>(
                *gemma,
                weights,
                std::move(comm),
                static_cast<std::int64_t>(page_size),
                static_cast<std::int64_t>(max_decode_tokens),
                static_cast<std::int64_t>(max_running_requests),
                static_cast<std::int64_t>(max_context_window)
            ),
            .lm_head = std::move(lm_head),
            .draft_model = nullptr,
        };
    }
    if (const auto* qwen = std::get_if<models::qwen3_5_config>(&config)) {
        return make_qwen3_5(
            *qwen,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    }
    if (const auto* qwen = std::get_if<models::qwen3_5_moe_config>(&config)) {
        return make_qwen3_5(
            *qwen,
            weights,
            std::move(comm),
            page_size,
            max_decode_tokens,
            max_running_requests,
            max_context_window
        );
    }
    return make_qwen4_exp(
        std::get<models::qwen4_exp_config>(config),
        weights,
        std::move(comm),
        page_size,
        max_decode_tokens,
        max_running_requests,
        max_context_window
    );
}

}  // namespace pulsarlm
