#include "pulsarlm/model.hpp"

#include "pulsarlm/models/gemma4.hpp"
#include "pulsarlm/models/llama.hpp"
#include "pulsarlm/models/qwen2.hpp"
#include "pulsarlm/models/qwen3.hpp"
#include "pulsarlm/models/rms_norm_lm_head.hpp"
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

std::invalid_argument not_ported(const std::string& architecture) {
    return std::invalid_argument(architecture + " is not ported yet");
}

template <typename model_type>
std::unique_ptr<model> make_dense(
    const models::dense_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t draft_slots,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    return std::make_unique<model_type>(
        config,
        weights,
        std::move(comm),
        static_cast<std::int64_t>(page_size),
        static_cast<std::int64_t>(draft_slots),
        static_cast<std::int64_t>(max_running_requests),
        static_cast<std::int64_t>(max_context_window)
    );
}

model_modules make_dense_model(
    const model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t draft_slots,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    const models::dense_config& dense = config.dense_model;
    const at::Tensor head = dense.tie_word_embeddings
        ? models::required_weight(weights, config.architecture, "model.embed_tokens.weight")
        : models::required_weight(weights, config.architecture, "lm_head.weight");
    auto lm_head = std::make_unique<models::rms_norm_lm_head>(
        models::required_weight(weights, config.architecture, "model.norm.weight"),
        head,
        dense.rms_norm_eps,
        std::nullopt,
        dense.vocab_size,
        comm
    );
    std::unique_ptr<model> model;
    if (config.architecture == "qwen2") {
        model = make_dense<models::qwen2>(
            dense,
            weights,
            std::move(comm),
            page_size,
            draft_slots,
            max_running_requests,
            max_context_window
        );
    } else if (config.architecture == "qwen3") {
        model = make_dense<models::qwen3>(
            dense,
            weights,
            std::move(comm),
            page_size,
            draft_slots,
            max_running_requests,
            max_context_window
        );
    } else if (config.architecture == "llama") {
        model = make_dense<models::llama>(
            dense,
            weights,
            std::move(comm),
            page_size,
            draft_slots,
            max_running_requests,
            max_context_window
        );
    } else {
        throw std::invalid_argument("unknown architecture " + config.architecture);
    }
    return model_modules{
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

model_modules make_model(
    const any_model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t draft_slots,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    if (const auto* dense = std::get_if<model_config>(&config)) {
        return make_dense_model(
            *dense,
            weights,
            std::move(comm),
            page_size,
            draft_slots,
            max_running_requests,
            max_context_window
        );
    }
    if (const auto* gemma = std::get_if<models::gemma4_config>(&config)) {
        auto lm_head = std::make_unique<models::rms_norm_lm_head>(
            models::required_weight(weights, "gemma4", "model.language_model.norm.weight"),
            models::required_weight(weights, "gemma4", "model.language_model.embed_tokens.weight"),
            gemma->rms_norm_eps,
            gemma->final_logit_softcapping,
            gemma->vocab_size,
            comm
        );
        return model_modules{
            .model = std::make_unique<models::gemma4>(
                *gemma,
                weights,
                std::move(comm),
                static_cast<std::int64_t>(page_size),
                static_cast<std::int64_t>(draft_slots),
                static_cast<std::int64_t>(max_running_requests),
                static_cast<std::int64_t>(max_context_window)
            ),
            .lm_head = std::move(lm_head),
            .draft_model = nullptr,
        };
    }
    if (std::holds_alternative<models::qwen3_5_config>(config)) {
        throw not_ported("qwen3_5");
    }
    if (std::holds_alternative<models::qwen3_5_moe_config>(config)) {
        throw not_ported("qwen3_5_moe");
    }
    throw not_ported("qwen4_exp");
}

}  // namespace pulsarlm
