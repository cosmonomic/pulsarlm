#include "pulsarlm/engine.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/default_block_store.hpp"
#include "pulsarlm/models/dense_model_fixtures.hpp"
#include "pulsarlm/models/gemma4_fixtures.hpp"
#include "pulsarlm/models/qwen3_5_fixtures.hpp"
#include "pulsarlm/models/qwen4_exp_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::testing {

namespace {

using models::testing::weight_map;

using request_result_type = std::expected<request_end, request_error>;
using loader_call_type = std::pair<std::size_t, std::size_t>;
using weight_loader_type = std::move_only_function<weight_map(std::size_t rank, std::size_t size)>;

constexpr std::chrono::seconds call_timeout(120);

const models::dense_config config = models::testing::make_dense_config({.theta = 1e6}, true);

/*!
 * @brief Random weights of a Qwen3 model with tied embeddings, with the names of Hugging Face, in dtype on the first
 * GPU.
 */
weight_map make_weights(at::ScalarType dtype) {
    at::manual_seed(11);
    weight_map weights = models::testing::make_dense_weights(config, dtype);
    for (std::int64_t layer = 0; layer < models::testing::dense_sizes::n_layers; layer++) {
        const std::string prefix = models::testing::layer_prefix(layer);
        models::testing::add_weight(
            weights,
            prefix + "self_attn.q_norm.weight",
            models::testing::random_norm(models::testing::dense_sizes::head_dim),
            dtype
        );
        models::testing::add_weight(
            weights,
            prefix + "self_attn.k_norm.weight",
            models::testing::random_norm(models::testing::dense_sizes::head_dim),
            dtype
        );
    }
    return weights;
}

engine_shape test_shape() {
    return engine_shape{
        .page_size = static_cast<std::size_t>(models::testing::dense_sizes::page_size),
        .max_decode_tokens = 1,
        .max_running_requests = 3,
        .max_context_window = 256,
        .max_prefill_tokens = 32,
    };
}

/*!
 * @return The slices of weights of rank among size ranks, on device.
 */
weight_map device_rank_weights(const weight_map& weights, std::size_t rank, std::size_t size, at::Device device) {
    weight_map sliced = models::testing::rank_weights(
        weights,
        config,
        static_cast<std::int64_t>(rank),
        static_cast<std::int64_t>(size)
    );
    for (auto& [name, weight] : sliced) {
        weight = weight.to(device);
    }
    return sliced;
}

std::unique_ptr<block_store> make_test_store(std::span<const block_descriptor> descriptors) {
    return std::make_unique<default_block_store>(
        descriptors,
        8 * core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );
}

/*!
 * @brief The params of an engine of model_config on devices, with the weights of weight_loader.
 */
engine_params make_model_params(
    any_model_config&& model_config,
    weight_loader_type&& weight_loader,
    std::vector<at::Device> devices
) {
    return engine_params{
        .model_config = std::move(model_config),
        .weight_loader = std::move(weight_loader),
        .devices = std::move(devices),
        .block_store_factory = make_test_store,
        .model_hash = "test model",
        .kv_dtype = at::kFloat,
        .shape = test_shape(),
        .stop_tokens = {},
        .block_capacity_bytes = 8 * core::testing::slab_bytes(),
        .max_unfinished_steps = 2,
        .store_retry_policy = retry_policy{
            .attempts = 1,
            .attempt_timeout = std::chrono::seconds(10),
            .first_delay = std::chrono::milliseconds(0),
            .max_delay = std::chrono::milliseconds(0),
        },
    };
}

/*!
 * @brief The params of an engine of the Qwen3 model with weights on devices, whose loader slices weights for each
 * rank.
 * @pre weights outlives the constructor of the engine.
 */
engine_params make_engine_params(const weight_map& weights, std::vector<at::Device> devices) {
    std::vector<at::Device> loader_devices = devices;
    return make_model_params(
        model_config{"qwen3", config},
        [&weights, loader_devices](std::size_t rank, std::size_t size) {
            return device_rank_weights(weights, rank, size, loader_devices[rank]);
        },
        std::move(devices)
    );
}

engine_params make_one_gpu_params(const weight_map& weights) {
    return make_engine_params(weights, {core::testing::device});
}

/*!
 * @brief A policy that evicts no page, whose first cycle end is at the context window of test_shape().
 */
eviction_policy policy_without_eviction() {
    const std::size_t context_window = test_shape().max_context_window;
    return eviction_policy{
        .n_sink = 0,
        .n_working = context_window,
        .cycle_tokens = context_window,
        .mass_tokens = std::nullopt,
        .max_context_capacity = 0,
        .eviction_threshold = 0.0,
        .eviction_warmup = 1,
        .attention_mass_decay = 1.0 / 256,
    };
}

submit_params make_submit_params(std::vector<std::int64_t> tokens, std::optional<std::size_t> max_tokens) {
    return submit_params{
        .initial_digest = std::nullopt,
        .tokens = std::move(tokens),
        .sampling = sampling_params{.temperature = 0.0, .top_p = 1.0, .top_k = 0, .seed = 0},
        .max_tokens = max_tokens,
        .eviction = policy_without_eviction(),
    };
}

/*!
 * @return count tokens that start at first and grow by 7, modulo the vocabulary of the model.
 */
std::vector<std::int64_t> prompt_tokens(std::int64_t first, std::size_t count) {
    std::vector<std::int64_t> tokens;
    for (std::size_t i = 0; i < count; i++) {
        tokens.push_back((first + 7 * static_cast<std::int64_t>(i)) % models::testing::dense_sizes::vocab_size);
    }
    return tokens;
}

std::vector<std::int64_t> concatenated(std::vector<std::int64_t> first, std::span<const std::int64_t> second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

/*!
 * @brief The calls of request_callbacks for one request, which the thread of the scheduler adds and the thread of the
 * test reads.
 */
class request_recording {
  public:
    request_recording()
    : mutex(),
      change(),
      tokens(),
      step_count(0),
      results() {}

    void add_step(std::span<const std::int64_t> step_tokens) {
        {
            const std::lock_guard<std::mutex> lock(this->mutex);
            this->tokens.insert(this->tokens.end(), step_tokens.begin(), step_tokens.end());
            this->step_count++;
        }
        this->change.notify_all();
    }

    void add_end(request_result_type&& result) {
        {
            const std::lock_guard<std::mutex> lock(this->mutex);
            this->results.push_back(std::move(result));
        }
        this->change.notify_all();
    }

    /*!
     * @brief Waits for at most call_timeout until on_step was called at least once.
     * @return Whether on_step was called.
     */
    bool wait_for_step() {
        std::unique_lock<std::mutex> lock(this->mutex);
        return this->change.wait_for(lock, call_timeout, [this] { return this->step_count > 0; });
    }

    /*!
     * @brief Waits for at most call_timeout until on_end was called.
     * @return Whether on_end was called.
     */
    bool wait_for_end() {
        std::unique_lock<std::mutex> lock(this->mutex);
        return this->change.wait_for(lock, call_timeout, [this] { return !this->results.empty(); });
    }

    std::vector<std::int64_t> delivered_tokens() {
        const std::lock_guard<std::mutex> lock(this->mutex);
        return this->tokens;
    }

    std::vector<request_result_type> end_results() {
        const std::lock_guard<std::mutex> lock(this->mutex);
        return this->results;
    }

  private:
    std::mutex mutex;
    std::condition_variable change;
    std::vector<std::int64_t> tokens;
    std::size_t step_count;
    std::vector<request_result_type> results;
};

class recording_callbacks final : public request_callbacks {
  public:
    explicit recording_callbacks(request_recording& recording)
    : recording(recording) {}

    void on_step(std::span<const std::int64_t> tokens, const step_statistics&) noexcept override {
        this->recording.add_step(tokens);
    }

    void on_end(request_result_type result, const request_statistics&) noexcept override {
        this->recording.add_end(std::move(result));
    }

  private:
    request_recording& recording;
};

void submit_recorded(
    engine& tested,
    submit_params&& params,
    request_recording& recording,
    std::stop_token cancellation = {}
) {
    tested.submit(std::move(params), std::make_unique<recording_callbacks>(recording), std::move(cancellation));
}

/*!
 * @brief Runs one request on a new engine of params with the callbacks of recording, and destroys the engine once
 * the request ended.
 */
void run_request(engine_params&& params, submit_params&& request, request_recording& recording) {
    engine tested(std::move(params));
    submit_recorded(tested, std::move(request), recording);
    REQUIRE(recording.wait_for_end());
}

/*!
 * @brief Requires that the request of recording delivered max_tokens tokens and that on_end was called once, without
 * an error.
 * @return The request_end of the request.
 */
request_end require_successful_end(request_recording& recording, std::size_t max_tokens) {
    const std::vector<request_result_type> results = recording.end_results();
    REQUIRE(results.size() == 1);
    REQUIRE(results.front().has_value());
    REQUIRE(recording.delivered_tokens().size() == max_tokens);
    return *results.front();
}

/*!
 * @brief Generates 9 tokens with temperature 0 on an engine of model_config on the first GPU, whose loader returns
 * weights, and requires that on_end was called once with a request_end after the 9 tokens.
 * @pre weights contains the weights of rank 0 of 1 on the first GPU, in kv_dtype.
 */
void require_generation(
    any_model_config&& model_config,
    const weight_map& weights,
    std::size_t max_decode_tokens,
    at::ScalarType kv_dtype
) {
    engine_params params = make_model_params(
        std::move(model_config),
        [&weights](std::size_t, std::size_t) { return weights; },
        {core::testing::device}
    );
    params.shape.max_decode_tokens = max_decode_tokens;
    params.kv_dtype = kv_dtype;
    request_recording recording;

    run_request(std::move(params), make_submit_params(prompt_tokens(3, 21), 9), recording);

    require_successful_end(recording, 9);
}

std::vector<std::uint32_t> layout_ids(std::span<const block_descriptor> descriptors) {
    std::vector<std::uint32_t> ids;
    for (const block_descriptor& descriptor : descriptors) {
        ids.push_back(std::visit([](const auto& kind) { return kind.layout_id; }, descriptor));
    }
    return ids;
}

/*!
 * @brief The calls of a weight loader, which the threads of the engine add and the thread of the test reads.
 */
class loader_recording {
  public:
    loader_recording()
    : mutex(),
      calls() {}

    void add(std::size_t rank, std::size_t size) {
        const std::lock_guard<std::mutex> lock(this->mutex);
        this->calls.emplace_back(rank, size);
    }

    std::vector<loader_call_type> sorted_calls() {
        const std::lock_guard<std::mutex> lock(this->mutex);
        std::vector<loader_call_type> sorted = this->calls;
        std::ranges::sort(sorted);
        return sorted;
    }

  private:
    std::mutex mutex;
    std::vector<loader_call_type> calls;
};

/*!
 * @brief Records every call of the weight loader of params in recording before the call.
 */
void record_loader_calls(engine_params& params, loader_recording& recording) {
    params.weight_loader = [&recording,
                            loader = std::move(params.weight_loader)](std::size_t rank, std::size_t size) mutable {
        recording.add(rank, size);
        return loader(rank, size);
    };
}

class loader_failure : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class store_factory_failure : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

}  // namespace

TEST_CASE("a request generates max_tokens tokens, ends once, and generates the tokens of a second engine") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    const std::vector<std::int64_t> tokens = prompt_tokens(3, 21);
    request_recording first;
    request_recording second;

    run_request(make_one_gpu_params(weights), make_submit_params(tokens, 9), first);
    run_request(make_one_gpu_params(weights), make_submit_params(tokens, 9), second);

    require_successful_end(first, 9);
    require_successful_end(second, 9);
    REQUIRE((first.delivered_tokens() == second.delivered_tokens()));
}

TEST_CASE(
    "a request that continues from the request_end of an earlier request generates the tokens of one request "
    "with the whole history"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    const std::vector<std::int64_t> first_tokens = prompt_tokens(5, 20);
    const std::vector<std::int64_t> new_tokens = prompt_tokens(100, 3);
    request_recording first;
    request_recording follow_up;
    std::vector<std::int64_t> first_history;
    {
        engine tested(make_one_gpu_params(weights));
        submit_recorded(tested, make_submit_params(first_tokens, 7), first);
        REQUIRE(first.wait_for_end());
        const request_end first_end = require_successful_end(first, 7);
        first_history = concatenated(first_tokens, first.delivered_tokens());
        REQUIRE(first_end.tail_token_count <= first_history.size());
        const std::span<const std::int64_t> tail_tokens = std::span<const std::int64_t>(first_history)
                                                              .last(first_end.tail_token_count);
        submit_params follow_up_params = make_submit_params(
            concatenated(std::vector<std::int64_t>(tail_tokens.begin(), tail_tokens.end()), new_tokens),
            6
        );
        follow_up_params.initial_digest = first_end.last_page_digest;
        submit_recorded(tested, std::move(follow_up_params), follow_up);
        REQUIRE(follow_up.wait_for_end());
    }
    request_recording whole;

    run_request(make_one_gpu_params(weights), make_submit_params(concatenated(first_history, new_tokens), 6), whole);

    require_successful_end(follow_up, 6);
    require_successful_end(whole, 6);
    REQUIRE((follow_up.delivered_tokens() == whole.delivered_tokens()));
}

TEST_CASE("a stop requested on the cancellation of a running request ends the request with cancelled") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    request_recording cancelled;
    {
        engine tested(make_one_gpu_params(weights));
        std::stop_source cancellation;
        submit_recorded(
            tested,
            make_submit_params(prompt_tokens(1, 8), std::nullopt),
            cancelled,
            cancellation.get_token()
        );
        REQUIRE(cancelled.wait_for_step());
        cancellation.request_stop();
        REQUIRE(cancelled.wait_for_end());
    }

    const std::vector<request_result_type> results = cancelled.end_results();
    REQUIRE(results.size() == 1);
    REQUIRE(!results.front().has_value());
    REQUIRE(results.front().error() == request_error::cancelled);
}

TEST_CASE("submit throws invalid_argument for a request without tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    engine tested(make_one_gpu_params(weights));
    request_recording recording;

    REQUIRE_THROWS_AS(submit_recorded(tested, make_submit_params({}, 1), recording), std::invalid_argument);
}

TEST_CASE("the constructor throws invalid_argument for params that the engine does not accept") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);

    SECTION("no device") {
        REQUIRE_THROWS_AS(engine(make_engine_params(weights, {})), std::invalid_argument);
    }

    SECTION("one GPU named twice") {
        REQUIRE_THROWS_AS(
            engine(make_engine_params(weights, {core::testing::device, core::testing::device})),
            std::invalid_argument
        );
    }

    SECTION("max_decode_tokens above page_size") {
        engine_params params = make_one_gpu_params(weights);
        params.shape.max_decode_tokens = params.shape.page_size + 1;
        REQUIRE_THROWS_AS(engine(std::move(params)), std::invalid_argument);
    }
}

TEST_CASE("an exception of the weight loader or of the block store factory leaves the constructor unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    engine_params params = make_one_gpu_params(weights);

    SECTION("the weight loader") {
        params.weight_loader = [](std::size_t, std::size_t) -> weight_map {
            throw loader_failure("the loader failed");
        };
        REQUIRE_THROWS_MATCHES(
            engine(std::move(params)),
            loader_failure,
            Catch::Matchers::Message("the loader failed")
        );
    }

    SECTION("the block store factory") {
        params.block_store_factory = [](std::span<const block_descriptor>) -> std::unique_ptr<block_store> {
            throw store_factory_failure("the factory failed");
        };
        REQUIRE_THROWS_MATCHES(
            engine(std::move(params)),
            store_factory_failure,
            Catch::Matchers::Message("the factory failed")
        );
    }
}

TEST_CASE(
    "on one GPU, the engine loads the weights of rank 0 of 1 once and makes the store once with the block "
    "descriptors of the model"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    const engine_shape shape = test_shape();
    const std::vector<block_descriptor> expected = block_descriptors(make_model(
        model_config{"qwen3", config},
        device_rank_weights(weights, 0, 1, core::testing::device),
        communicator(),
        shape.page_size,
        shape.max_decode_tokens,
        shape.max_running_requests,
        shape.max_context_window
    ));
    loader_recording loader_calls;
    std::vector<std::vector<block_descriptor>> factory_calls;
    engine_params params = make_one_gpu_params(weights);
    record_loader_calls(params, loader_calls);
    params.block_store_factory = [&factory_calls](std::span<const block_descriptor> descriptors) {
        factory_calls.emplace_back(descriptors.begin(), descriptors.end());
        return make_test_store(descriptors);
    };

    {
        const engine tested(std::move(params));
    }

    REQUIRE((loader_calls.sorted_calls() == std::vector<loader_call_type>{{0, 1}}));
    REQUIRE(factory_calls.size() == 1);
    REQUIRE(factory_calls.front().size() == expected.size());
    REQUIRE((layout_ids(factory_calls.front()) == layout_ids(expected)));
}

TEST_CASE("an engine of each architecture with test fixtures generates max_tokens tokens in fp32 and in bf16") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::ScalarType dtype = GENERATE(at::kFloat, at::kBFloat16);
    CAPTURE(dtype);

    SECTION("qwen3") {
        require_generation(model_config{"qwen3", config}, make_weights(dtype), 1, dtype);
    }

    SECTION("llama") {
        const models::dense_config llama_config = models::testing::make_dense_config(
            {.theta = 5e5,
             .partial_rotary_factor = 1.0,
             .llama3_scaling =
                 ops::llama3_rope_scaling{
                     .factor = 8.0,
                     .low_freq_factor = 1.0,
                     .high_freq_factor = 4.0,
                     .original_max_position_embeddings = 16.0,
                 }},
            false
        );
        at::manual_seed(11);
        const weight_map weights = models::testing::make_dense_weights(llama_config, dtype);
        require_generation(model_config{"llama", llama_config}, weights, 1, dtype);
    }

    SECTION("qwen2") {
        using namespace models::testing::dense_sizes;
        const models::dense_config qwen2_config = models::testing::make_dense_config({.theta = 1e6}, true);
        at::manual_seed(11);
        weight_map weights = models::testing::make_dense_weights(qwen2_config, dtype);
        for (std::int64_t layer = 0; layer < n_layers; layer++) {
            const std::string prefix = models::testing::layer_prefix(layer);
            models::testing::add_weight(
                weights,
                prefix + "self_attn.q_proj.bias",
                0.5 * at::randn({n_heads * head_dim}),
                dtype
            );
            models::testing::add_weight(
                weights,
                prefix + "self_attn.k_proj.bias",
                0.5 * at::randn({n_kv_heads * head_dim}),
                dtype
            );
            models::testing::add_weight(
                weights,
                prefix + "self_attn.v_proj.bias",
                0.5 * at::randn({n_kv_heads * head_dim}),
                dtype
            );
        }
        require_generation(model_config{"qwen2", qwen2_config}, weights, 1, dtype);
    }

    SECTION("qwen3_5") {
        namespace fixtures = models::testing::qwen3_5_fixtures;
        const std::size_t max_decode_tokens = GENERATE(1, 2);
        CAPTURE(max_decode_tokens);
        const fixtures::test_model& model = GENERATE(
            std::cref(fixtures::full_model),
            std::cref(fixtures::full_moe_model)
        );
        CAPTURE(model.experts);
        const weight_map weights = fixtures::rank_weights(
            fixtures::model_weights(fixtures::make_weights(model), dtype, std::nullopt).first,
            0,
            1,
            std::nullopt,
            false
        );
        require_generation(fixtures::make_config(model, std::nullopt), weights, max_decode_tokens, dtype);
    }

    SECTION("qwen4_exp") {
        namespace fixtures = models::testing::qwen4_exp_fixtures;
        const std::size_t max_decode_tokens = GENERATE(1, 2);
        CAPTURE(max_decode_tokens);
        const weight_map weights = fixtures::rank_weights(
            fixtures::model_weights(fixtures::make_weights(fixtures::full_model), dtype).first,
            0,
            1,
            false
        );
        require_generation(fixtures::make_config(fixtures::full_model), weights, max_decode_tokens, dtype);
    }

    SECTION("gemma4") {
        namespace fixtures = models::testing::gemma4_fixtures;
        const models::gemma4_config gemma4_config = GENERATE(
            fixtures::shared_kv_config(),
            fixtures::values_only_config(),
            fixtures::moe_config(fixtures::n_experts)
        );
        CAPTURE(gemma4_config.attention_k_eq_v, gemma4_config.enable_moe_block);
        weight_map weights;
        for (const auto& [name, weight] : fixtures::make_weights(gemma4_config, dtype)) {
            weights.emplace(name, fixtures::slice_weight(name, weight, gemma4_config, 0, 1, false));
        }
        require_generation(models::gemma4_config(gemma4_config), weights, 1, dtype);
    }
}

TEST_CASE("the statistics after a completed request show the block caches, the allocations and the stored state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const weight_map weights = make_weights(at::kFloat);
    request_recording recording;
    engine tested(make_one_gpu_params(weights));
    submit_recorded(tested, make_submit_params(prompt_tokens(3, 21), 9), recording);
    REQUIRE(recording.wait_for_end());
    require_successful_end(recording, 9);

    // The scheduler closes the lease of a request before the call of on_end, and the loop of the store runs its tasks
    // in the order of their spawns, so the statistics task runs after the close.
    const engine_statistics statistics = tested.statistics();

    REQUIRE(statistics.block_caches.size() == 1);
    std::uint64_t allocations = 0;
    for (const std::uint64_t layout_allocations : statistics.block_caches.front().allocations) {
        allocations += layout_allocations;
    }
    REQUIRE(allocations > 0);
    REQUIRE(statistics.block_store.open_leases == 0);
    REQUIRE(statistics.block_store.state_writes >= 1);
}

TEST_CASE("on two GPUs, the engine loads the weights of each rank once and completes a request") {
    if (c10::cuda::device_count() < 2) {
        SKIP("fewer than two CUDA devices");
    }
    const weight_map weights = make_weights(at::kFloat);
    loader_recording loader_calls;
    engine_params params = make_engine_params(weights, {at::Device(at::kCUDA, 0), at::Device(at::kCUDA, 1)});
    record_loader_calls(params, loader_calls);
    request_recording recording;

    run_request(std::move(params), make_submit_params(prompt_tokens(3, 21), 9), recording);

    REQUIRE((loader_calls.sorted_calls() == std::vector<loader_call_type>{{0, 2}, {1, 2}}));
    require_successful_end(recording, 9);
}

}  // namespace pulsarlm::testing
