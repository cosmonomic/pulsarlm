#include "pulsarlm/core/shard.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"
#include "pulsarlm/core/threaded_block_store.hpp"
#include "pulsarlm/host_block_store.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

using pulsarlm::testing::forwarding_block_store;
using pulsarlm::testing::memory_block_store;
using pulsarlm::testing::rethrow;

using io_error_type = block_store::block_store_io_error;
using add_result_type = std::expected<void, std::variant<block_manager::allocation_error, io_error_type>>;
using step_result_type = std::expected<step_result, block_manager::allocation_error>;
using stored_keys_type = std::expected<std::vector<std::vector<block_key>>, io_error_type>;
using token_lists_type = std::vector<std::vector<std::int64_t>>;
using key_lists_type = std::vector<std::vector<block_key>>;

constexpr std::int64_t agreeing_draft_step = 1;
constexpr std::int64_t disagreeing_draft_step = 2;
constexpr std::uint32_t kv_layout = 0;
constexpr std::uint32_t recurrent_layout = 1;
constexpr std::uint32_t draft_kv_layout = 10;
constexpr std::size_t page_size = 4;
constexpr digest root_digest{.hi = 3, .lo = 5};

engine_shape shard_shape() {
    return engine_shape{
        .page_size = page_size,
        .draft_slots = 2,
        .max_running_requests = 3,
        .max_context_window = 32,
        .max_prefill_tokens = 8,
        .max_evicting_requests = 2,
    };
}

retry_policy single_attempt() {
    return retry_policy{
        .attempts = 1,
        .attempt_timeout = std::chrono::seconds(10),
        .first_delay = std::chrono::milliseconds(0),
        .max_delay = std::chrono::milliseconds(0),
    };
}

std::vector<block_descriptor>
successor_descriptors(model_layouts layouts, bool has_draft_model, std::size_t block_bytes) {
    std::vector<block_descriptor> descriptors = make_model_descriptors(layouts, block_bytes);
    if (has_draft_model) {
        const successor_draft_model draft_model(agreeing_draft_step);
        const std::span<const block_descriptor> draft_descriptors = draft_model.block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    return descriptors;
}

std::move_only_function<model_modules()>
successor_modules(model_layouts layouts, std::optional<std::int64_t> draft_step, std::size_t block_bytes) {
    return [layouts, draft_step, block_bytes]() {
        return model_modules{
            .model = std::make_unique<successor_model>(layouts, block_bytes),
            .lm_head = std::make_unique<successor_head>(),
            .draft_model = draft_step.has_value() ? std::make_unique<successor_draft_model>(*draft_step) : nullptr,
        };
    };
}

template <typename value_type>
task<void> keep_result(external_task<value_type> awaited, std::optional<value_type>& result) {
    result.emplace(co_await std::move(awaited));
    event_loop::current()->stop();
}

task<void> complete(external_task<void> awaited) {
    co_await std::move(awaited);
    event_loop::current()->stop();
}

/*!
 * @brief Runs an event loop on the calling thread until awaited completes.
 */
template <typename value_type> value_type wait_for(external_task<value_type> awaited) {
    event_loop loop;
    std::optional<value_type> result;
    loop.spawn(keep_result(std::move(awaited), result));
    rethrow(loop.run());
    return std::move(*result);
}

void wait_for(external_task<void> awaited) {
    event_loop loop;
    loop.spawn(complete(std::move(awaited)));
    rethrow(loop.run());
}

task<block_cache::statistics_type> read_statistics(const shard& target) {
    co_return target.statistics();
}

/*!
 * @brief The engine store of a test: a threaded store over a host store over memory_block_store.
 */
class test_store {
  public:
    memory_block_store back;
    threaded_block_store store;

    explicit test_store(std::span<const block_descriptor> layouts)
    : back(),
      store(
          std::make_unique<host_block_store>(
              layouts,
              4 * host_slab_bytes(),
              std::make_unique<forwarding_block_store>(this->back)
          )
      ) {}
};

/*!
 * @brief A store whose every read fails with the cause store_error.
 */
class refusing_read_block_store final : public forwarding_block_store {
  public:
    using forwarding_block_store::forwarding_block_store;

    task<std::expected<void, block_store_io_error>> read_blocks(
        const lease&,
        std::span<const block_key> keys,
        std::span<const std::uintptr_t>,
        std::optional<c10::cuda::CUDAStream>,
        std::stop_token
    ) override {
        co_return std::unexpected(
            block_store_io_error{
                .cause = block_store_io_error::cause_type::store_error,
                .keys = std::vector<block_key>(keys.begin(), keys.end()),
            }
        );
    }
};

/*!
 * @brief A shard with the successor fixture modules, and the calls of the shard as blocking functions. Each function
 * runs an event loop on the calling thread until the task of the shard completes.
 */
class shard_setup {
  public:
    shard tested_shard;

    shard_setup(
        block_store& store,
        model_layouts layouts,
        std::optional<std::int64_t> draft_step,
        std::size_t block_bytes,
        std::size_t capacity_bytes
    )
    : tested_shard(
          device,
          successor_modules(layouts, draft_step, block_bytes),
          communicator(),
          shard_shape(),
          std::span<const std::int64_t>(),
          capacity_bytes,
          store,
          single_attempt()
      ) {}

    shard_setup(block_store& store, model_layouts layouts, std::optional<std::int64_t> draft_step)
    : shard_setup(store, layouts, draft_step, successor_block_bytes, slab_bytes()) {}

    std::size_t layout_count() const {
        return this->tested_shard.block_descriptors().size();
    }

    add_result_type add(std::uint32_t slot, add_request_params start, const block_store::lease& lease) {
        return wait_for(run_on(
            this->tested_shard.loop(),
            this->tested_shard.add_request(slot, std::move(start), lease, std::stop_token{})
        ));
    }

    step_result_type step(step_plan plan) {
        return wait_for(run_on(this->tested_shard.loop(), this->tested_shard.step(std::move(plan))));
    }

    /*!
     * @brief Runs a step that fits, on the main thread only.
     */
    token_lists_type generate(step_plan plan) {
        const step_result_type result = this->step(std::move(plan));
        REQUIRE(result.has_value());
        return result->generated_tokens;
    }

    stored_keys_type store_blocks(std::uint32_t slot) {
        return wait_for(run_on(this->tested_shard.loop(), this->tested_shard.store_blocks(slot)));
    }

    void remove(std::uint32_t slot) {
        wait_for(run_on(this->tested_shard.loop(), this->tested_shard.remove_request(slot)));
    }

    block_cache::statistics_type statistics() {
        return wait_for(run_on(this->tested_shard.loop(), read_statistics(this->tested_shard)));
    }
};

add_request_params new_request(std::vector<std::int64_t> tokens, std::size_t layout_count) {
    return add_request_params{
        .tokens = std::move(tokens),
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .token_count = 0,
        .rope_position = 0,
        .last_page_digest = root_digest,
        .block_keys = key_lists_type(layout_count),
        .block_rope_positions = std::vector<std::vector<std::int32_t>>(layout_count),
    };
}

step_plan plan(std::vector<std::uint32_t> slots, std::vector<std::uint32_t> input_token_counts) {
    return step_plan{.request_slot_ids = std::move(slots), .input_token_counts = std::move(input_token_counts)};
}

std::vector<std::int64_t> successors(std::int64_t first, std::size_t count) {
    std::vector<std::int64_t> tokens;
    for (std::size_t i = 0; i < count; i++) {
        tokens.push_back((first + static_cast<std::int64_t>(i)) % vocabulary);
    }
    return tokens;
}

std::vector<block_key> layout_keys(std::span<const digest> page_digests, std::uint32_t layout_id) {
    std::vector<block_key> keys;
    for (const digest& page : page_digests) {
        keys.push_back(block_key{.page_digest = page, .layout_id = layout_id});
    }
    return keys;
}

std::uint64_t store_reads(const block_store& store) {
    const block_store::statistics_type statistics = store.statistics();
    return statistics.block_hits + statistics.block_misses;
}

/*!
 * @brief Runs the request with the tokens 1 to 6 in slot 0 of source for one prefill step and three decoding steps,
 * stores its blocks, removes it, adds it again to slot 0 of resumed from the returned keys, and runs one prefill step
 * and two decoding steps in resumed.
 * @return The tokens that the request generated in resumed.
 */
std::vector<std::int64_t>
generate_after_resume(shard_setup& source, shard_setup& resumed, const block_store::lease& lease, bool recurrent) {
    REQUIRE(source.add(0, new_request(successors(1, 6), source.layout_count()), lease).has_value());
    REQUIRE((source.generate(plan({0}, {6})) == token_lists_type{{7}}));
    for (const std::int64_t token : successors(8, 3)) {
        REQUIRE((source.generate(plan({0}, {1})) == token_lists_type{{token}}));
    }

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 8), page_size);
    const stored_keys_type keys = source.store_blocks(0);
    REQUIRE(keys.has_value());
    key_lists_type expected_keys{layout_keys(page_digests, kv_layout)};
    if (recurrent) {
        expected_keys.push_back(layout_keys(std::span<const digest>(page_digests).last(1), recurrent_layout));
    }
    REQUIRE((*keys == expected_keys));
    source.remove(0);

    std::vector<std::vector<std::int32_t>> block_rope_positions{{0, 4}};
    if (recurrent) {
        block_rope_positions.emplace_back();
    }
    const add_request_params start{
        .tokens = {9, 10},
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .token_count = 8,
        .rope_position = 8,
        .last_page_digest = page_digests.back(),
        .block_keys = *keys,
        .block_rope_positions = std::move(block_rope_positions),
    };
    REQUIRE(resumed.add(0, start, lease).has_value());
    std::vector<std::int64_t> generated = resumed.generate(plan({0}, {2}))[0];
    for (std::size_t step = 0; step < 2; step++) {
        const token_lists_type decoded = resumed.generate(plan({0}, {1}));
        generated.insert(generated.end(), decoded[0].begin(), decoded[0].end());
    }
    return generated;
}

/*!
 * @brief The tokens that the request of generate_after_resume generates in its last three steps when it runs without
 * an interruption in slot 1 of target.
 */
std::vector<std::int64_t> generate_without_interruption(shard_setup& target, const block_store::lease& lease) {
    REQUIRE(target.add(1, new_request(successors(1, 6), target.layout_count()), lease).has_value());
    REQUIRE((target.generate(plan({1}, {6})) == token_lists_type{{7}}));
    std::vector<std::int64_t> generated;
    for (std::size_t step = 0; step < 6; step++) {
        const token_lists_type decoded = target.generate(plan({1}, {1}));
        generated.insert(generated.end(), decoded[0].begin(), decoded[0].end());
    }
    target.remove(1);
    return std::vector<std::int64_t>(generated.end() - 3, generated.end());
}

void require_resume_from_hot_and_stored_blocks(model_layouts layouts) {
    const bool recurrent = layouts == model_layouts::kv_and_recurrent_state;
    const std::vector<block_descriptor> descriptors = successor_descriptors(layouts, false, successor_block_bytes);
    test_store store(descriptors);
    shard_setup first(store.store, layouts, std::nullopt);
    shard_setup second(store.store, layouts, std::nullopt);
    const block_store::lease hot_lease = store.store.open_lease();
    const block_store::lease stored_lease = store.store.open_lease();

    const std::vector<std::int64_t> uninterrupted = generate_without_interruption(first, hot_lease);
    REQUIRE((uninterrupted == successors(11, 3)));

    const std::uint64_t reads_before_hot = store_reads(store.store);
    const std::vector<std::int64_t> after_hot_resume = generate_after_resume(first, first, hot_lease, recurrent);
    REQUIRE(store_reads(store.store) == reads_before_hot);
    REQUIRE((after_hot_resume == uninterrupted));
    first.remove(0);

    const std::uint64_t hits_before_stored = store.store.statistics().block_hits;
    const std::vector<std::int64_t> after_stored_resume = generate_after_resume(first, second, stored_lease, recurrent);
    REQUIRE(store.store.statistics().block_hits == hits_before_stored + (recurrent ? 3 : 2));
    REQUIRE((after_stored_resume == uninterrupted));
    second.remove(0);
}

}  // namespace

TEST_CASE(
    "a request added without a stored state prefills its tokens in one chunk and generates the successor of its "
    "last token"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();

    REQUIRE(setup.add(0, new_request({3, 4, 5}, setup.layout_count()), lease).has_value());

    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{6}}));
    setup.remove(0);
}

TEST_CASE("a request that prefills in two chunks generates only in the step that completes its tokens") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request(successors(1, 6), setup.layout_count()), lease).has_value());

    REQUIRE((setup.generate(plan({0}, {4})) == token_lists_type{std::vector<std::int64_t>{}}));
    REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{{7}}));
    setup.remove(0);
}

TEST_CASE("a decoding request without drafts generates the successor of its previous token in every step") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({3}, setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {1})) == token_lists_type{{4}}));

    for (const std::int64_t token : successors(5, 4)) {
        REQUIRE((setup.generate(plan({0}, {1})) == token_lists_type{{token}}));
    }
    setup.remove(0);
}

TEST_CASE(
    "a decoding request generates draft_slots tokens per step with a correct draft model and one with a wrong "
    "one"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, true, successor_block_bytes));
    shard_setup agreeing(store.store, model_layouts::kv, agreeing_draft_step);
    shard_setup disagreeing(store.store, model_layouts::kv, disagreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&agreeing, &disagreeing}) {
        REQUIRE(setup->add(0, new_request({3}, setup->layout_count()), lease).has_value());
        REQUIRE((setup->generate(plan({0}, {1})) == token_lists_type{{4}}));
    }

    REQUIRE((agreeing.generate(plan({0}, {2})) == token_lists_type{{5, 6}}));
    REQUIRE((agreeing.generate(plan({0}, {2})) == token_lists_type{{7, 8}}));
    REQUIRE((disagreeing.generate(plan({0}, {2})) == token_lists_type{{5}}));
    REQUIRE((disagreeing.generate(plan({0}, {2})) == token_lists_type{{6}}));
    agreeing.remove(0);
    disagreeing.remove(0);
}

TEST_CASE("a prefill chunk and a decoding request that share a step generate the tokens of separate steps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup shared(store.store, model_layouts::kv, std::nullopt);
    shard_setup separate(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    for (shard_setup* setup : {&shared, &separate}) {
        REQUIRE(setup->add(0, new_request({10, 11, 12}, setup->layout_count()), lease).has_value());
        REQUIRE(setup->add(1, new_request({3}, setup->layout_count()), lease).has_value());
        REQUIRE((setup->generate(plan({1}, {1})) == token_lists_type{{4}}));
    }

    const token_lists_type shared_tokens = shared.generate(plan({0, 1}, {3, 1}));
    const token_lists_type prefill_tokens = separate.generate(plan({0}, {3}));
    const token_lists_type decoded_tokens = separate.generate(plan({1}, {1}));

    REQUIRE((shared_tokens == token_lists_type{prefill_tokens[0], decoded_tokens[0]}));
    REQUIRE((shared_tokens == token_lists_type{{13}, {5}}));
    for (shard_setup* setup : {&shared, &separate}) {
        setup->remove(0);
        setup->remove(1);
    }
}

TEST_CASE("two requests that decode in the same steps each generate their own sequence") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({3}, setup.layout_count()), lease).has_value());
    REQUIRE(setup.add(2, new_request({20}, setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0, 2}, {1, 1})) == token_lists_type{{4}, {21}}));

    for (std::int64_t step = 0; step < 3; step++) {
        REQUIRE((setup.generate(plan({0, 2}, {1, 1})) == token_lists_type{{5 + step}, {22 + step}}));
    }
    setup.remove(0);
    setup.remove(2);
}

TEST_CASE(
    "a request that runs past page ends keeps generating, and its stored keys follow the digest chain of its "
    "kept tokens"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    test_store store(successor_descriptors(model_layouts::kv, true, successor_block_bytes));
    shard_setup setup(store.store, model_layouts::kv, agreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));

    for (std::int64_t step = 0; step < 4; step++) {
        REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{successors(5 + 2 * step, 2)}));
    }
    const stored_keys_type keys = setup.store_blocks(0);

    const std::vector<digest> page_digests = make_page_digests(root_digest, successors(1, 11), page_size);
    REQUIRE(page_digests.size() == 2);
    REQUIRE(keys.has_value());
    REQUIRE(
        (*keys == key_lists_type{layout_keys(page_digests, kv_layout), layout_keys(page_digests, draft_kv_layout)})
    );
    setup.remove(0);
}

TEST_CASE(
    "a request added again from its stored keys generates the tokens of a request that was never "
    "interrupted"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_resume_from_hot_and_stored_blocks(model_layouts::kv);
}

TEST_CASE(
    "a request with a recurrent state layout added again from its stored keys generates the tokens of a request "
    "that was never interrupted"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    require_resume_from_hot_and_stored_blocks(model_layouts::kv_and_recurrent_state);
}

TEST_CASE(
    "a step that does not fit returns no_free_block, and the request completes in smaller steps and after "
    "another request ended"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t block_bytes = slab_bytes() / 4;
    test_store store(successor_descriptors(model_layouts::kv, false, block_bytes));
    shard_setup setup(store.store, model_layouts::kv, std::nullopt, block_bytes, slab_bytes());
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));
    REQUIRE(setup.add(1, new_request(successors(10, 16), setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({1}, {8})) == token_lists_type{std::vector<std::int64_t>{}}));

    const step_result_type eight_tokens = setup.step(plan({1}, {8}));
    REQUIRE(!eight_tokens.has_value());
    REQUIRE(eight_tokens.error().cause == block_manager::allocation_error::cause_type::no_free_block);
    REQUIRE((setup.generate(plan({1}, {4})) == token_lists_type{std::vector<std::int64_t>{}}));
    const step_result_type last_four_tokens = setup.step(plan({1}, {4}));
    REQUIRE(!last_four_tokens.has_value());
    REQUIRE(last_four_tokens.error().cause == block_manager::allocation_error::cause_type::no_free_block);
    setup.remove(0);

    REQUIRE((setup.generate(plan({1}, {4})) == token_lists_type{{26}}));
    setup.remove(1);
}

TEST_CASE("an add_request whose store read fails returns the error of the store and leaves the request slot free") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    memory_block_store back;
    threaded_block_store store(std::make_unique<refusing_read_block_store>(back));
    shard_setup setup(store, model_layouts::kv, std::nullopt);
    const block_store::lease lease = store.open_lease();
    const block_key stored_key{.page_digest = pulsarlm::testing::page_digest(1), .layout_id = kv_layout};
    const add_request_params start{
        .tokens = {5},
        .sampling = sampling_params{},
        .max_generated_tokens = 100,
        .token_count = 4,
        .rope_position = 4,
        .last_page_digest = pulsarlm::testing::page_digest(1),
        .block_keys = {{stored_key}},
        .block_rope_positions = {{0}},
    };

    const add_result_type failed = setup.add(0, start, lease);

    REQUIRE(!failed.has_value());
    REQUIRE(std::holds_alternative<io_error_type>(failed.error()));
    REQUIRE(std::get<io_error_type>(failed.error()).cause == io_error_type::cause_type::store_error);
    REQUIRE(setup.add(0, new_request({1, 2, 3}, setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {3})) == token_lists_type{{4}}));
    setup.remove(0);
}

TEST_CASE("after remove_request no block has a reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const model_layouts layouts = model_layouts::kv_and_recurrent_state;
    test_store store(successor_descriptors(layouts, true, successor_block_bytes));
    shard_setup setup(store.store, layouts, agreeing_draft_step);
    const block_store::lease lease = store.store.open_lease();
    REQUIRE(setup.add(0, new_request(successors(1, 6), setup.layout_count()), lease).has_value());
    REQUIRE((setup.generate(plan({0}, {6})) == token_lists_type{{7}}));
    REQUIRE((setup.generate(plan({0}, {2})) == token_lists_type{{8, 9}}));
    REQUIRE(setup.store_blocks(0).has_value());
    REQUIRE(setup.statistics().referenced_blocks > 0);

    setup.remove(0);

    REQUIRE(setup.statistics().referenced_blocks == 0);
}

TEST_CASE("two shards on one GPU with one store run requests at the same time from two threads") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constexpr std::size_t decoding_steps = 6;
    test_store store(successor_descriptors(model_layouts::kv, false, successor_block_bytes));
    std::array<std::optional<shard_setup>, 2> setups;
    setups[0].emplace(store.store, model_layouts::kv, std::nullopt);
    setups[1].emplace(store.store, model_layouts::kv, std::nullopt);
    const std::array<block_store::lease, 2> leases{store.store.open_lease(), store.store.open_lease()};
    std::array<std::vector<std::int64_t>, 2> generated;
    std::array<bool, 2> stored{false, false};
    std::array<std::exception_ptr, 2> failures;
    const auto run_requests = [&](std::size_t thread) {
        try {
            shard_setup& setup = *setups[thread];
            const std::int64_t first_token = 3 + 10 * static_cast<std::int64_t>(thread);
            if (!setup.add(0, new_request({first_token}, setup.layout_count()), leases[thread]).has_value()) {
                return;
            }
            for (std::size_t step = 0; step <= decoding_steps; step++) {
                const step_result_type result = setup.step(plan({0}, {1}));
                if (!result.has_value()) {
                    return;
                }
                generated[thread].push_back(result->generated_tokens[0].at(0));
            }
            stored[thread] = setup.store_blocks(0).has_value();
            setup.remove(0);
        } catch (...) {
            failures[thread] = std::current_exception();
        }
    };

    std::thread first(run_requests, 0);
    std::thread second(run_requests, 1);
    first.join();
    second.join();

    for (std::size_t thread = 0; thread < 2; thread++) {
        rethrow(failures[thread]);
        REQUIRE((generated[thread] == successors(4 + 10 * static_cast<std::int64_t>(thread), decoding_steps + 1)));
        REQUIRE(stored[thread]);
    }
}

}  // namespace pulsarlm::core::testing
