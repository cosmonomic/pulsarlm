#include "pulsarlm/model.hpp"

#include "pulsarlm/models/qwen3.hpp"
#include "pulsarlm/models/rms_norm_lm_head.hpp"
#include "pulsarlm/models/weights.hpp"

#include <memory>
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

model_modules make_dense_model(
    const model_config& config,
    const std::unordered_map<std::string, at::Tensor>& weights,
    communicator&& comm,
    std::size_t page_size,
    std::size_t draft_slots,
    std::size_t max_running_requests,
    std::size_t max_context_window
) {
    if (config.architecture != "qwen3") {
        throw not_ported(config.architecture);
    }
    const models::dense_config& dense = config.dense_model;
    const at::Tensor head = dense.tie_word_embeddings
        ? models::required_weight(weights, config.architecture, "model.embed_tokens.weight")
        : models::required_weight(weights, config.architecture, "lm_head.weight");
    auto lm_head = std::make_unique<models::rms_norm_lm_head>(
        models::required_weight(weights, config.architecture, "model.norm.weight"),
        head,
        dense.rms_norm_eps,
        dense.vocab_size,
        comm
    );
    auto model = std::make_unique<models::qwen3>(
        dense,
        weights,
        std::move(comm),
        static_cast<std::int64_t>(page_size),
        static_cast<std::int64_t>(draft_slots),
        static_cast<std::int64_t>(max_running_requests),
        static_cast<std::int64_t>(max_context_window)
    );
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
    if (std::holds_alternative<models::gemma4_config>(config)) {
        throw not_ported("gemma4");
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
