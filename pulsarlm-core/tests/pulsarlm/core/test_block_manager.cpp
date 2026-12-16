#include "pulsarlm/core/block_manager.hpp"

#include "pulsarlm/core/request_table.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/default_block_store.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <variant>
#include <vector>

namespace pulsarlm::testing {

namespace {

using core::block_manager;
using io_error_type = block_store::block_store_io_error;
using page_counts_type = std::vector<std::uint32_t>;
using add_result_type = std::expected<page_counts_type, std::variant<block_manager::allocation_error, io_error_type>>;
using allocation_result_type = std::expected<block_manager::new_block_list, block_manager::allocation_error>;
using store_result_type = std::expected<void, io_error_type>;

constexpr std::size_t page_size = 4;
constexpr std::size_t max_decode_tokens = 2;
constexpr std::uint32_t kv_layout = 10;
constexpr std::uint32_t wide_kv_layout = 11;
constexpr std::uint32_t recurrent_layout = 12;
constexpr std::uint32_t hidden_layout = 13;
const std::vector<std::uint32_t> page_layouts{kv_layout, wide_kv_layout, hidden_layout};
const std::vector<std::uint32_t> all_layouts{kv_layout, wide_kv_layout, recurrent_layout, hidden_layout};

std::size_t layout_bytes(std::uint32_t layout_id) {
    if (layout_id == wide_kv_layout) {
        return core::testing::slab_bytes() / 2;
    }
    return core::testing::slab_bytes() / 4;
}

std::vector<block_descriptor> manager_descriptors() {
    return {
        kv_block_descriptor{.bytes = layout_bytes(kv_layout), .layout_id = kv_layout, .query_heads = 1},
        kv_block_descriptor{.bytes = layout_bytes(wide_kv_layout), .layout_id = wide_kv_layout, .query_heads = 1},
        recurrent_state_block_descriptor{.bytes = layout_bytes(recurrent_layout), .layout_id = recurrent_layout},
        hidden_state_block_descriptor{
            .bytes = layout_bytes(hidden_layout),
            .layout_id = hidden_layout,
            .followed_layout_ids = {kv_layout},
        },
    };
}

engine_shape manager_shape() {
    return engine_shape{
        .page_size = page_size,
        .max_decode_tokens = max_decode_tokens,
        .max_running_requests = 4,
        .max_context_window = 1024,
        .max_prefill_tokens = 64,
    };
}

/*!
 * @brief 8 slabs contain every block of the tests, but not the 25 pages of wide kv blocks that the tests use to
 * exhaust the cache.
 */
std::size_t capacity_bytes() {
    return 8 * core::testing::slab_bytes();
}

retry_policy single_attempt() {
    return retry_policy{
        .attempts = 1,
        .attempt_timeout = std::chrono::seconds(10),
        .first_delay = std::chrono::milliseconds(0),
        .max_delay = std::chrono::milliseconds(0),
    };
}

std::vector<std::vector<block_key>> no_keys() {
    return std::vector<std::vector<block_key>>(4);
}

std::vector<std::vector<block_key>> page_keys(std::uint64_t page) {
    return {
        {key(page, kv_layout)},
        {key(page, wide_kv_layout)},
        {key(page, recurrent_layout)},
        {key(page, hidden_layout)}
    };
}

std::vector<std::int64_t> ptrs(const block_manager& manager, block_manager::request_id_type id, std::uint32_t layout) {
    const std::span<const std::int64_t> list = manager.block_ptrs(id, layout);
    return std::vector<std::int64_t>(list.begin(), list.end());
}

std::vector<std::optional<block_key>>
keys(const block_manager& manager, block_manager::request_id_type id, std::uint32_t layout) {
    const std::span<const std::optional<block_key>> list = manager.block_keys(id, layout);
    return std::vector<std::optional<block_key>>(list.begin(), list.end());
}

std::uint64_t store_reads(const block_store& store) {
    const block_store::statistics_type statistics = store.statistics();
    return statistics.block_hits + statistics.block_misses;
}

at::Tensor device_bytes(std::int64_t ptr, std::size_t bytes) {
    return at::from_blob(
        reinterpret_cast<void*>(ptr),
        {static_cast<std::int64_t>(bytes)},
        at::device(core::testing::device).dtype(at::kByte)
    );
}

bool block_contains_only(std::int64_t ptr, std::uint32_t layout_id, std::uint8_t value) {
    return at::all(device_bytes(ptr, layout_bytes(layout_id)) == value).item<bool>();
}

task<bool>
write_stored_block(block_store& store, const block_store::lease& writer, const block_key& k, std::uint8_t value) {
    const at::Tensor source = at::full(
        {static_cast<std::int64_t>(layout_bytes(k.layout_id))},
        value,
        at::device(core::testing::device).dtype(at::kByte)
    );
    const std::vector<std::size_t> sizes{layout_bytes(k.layout_id)};
    const std::vector<std::uintptr_t> sources{address(source)};
    const store_result_type written = co_await store.write_blocks(
        writer,
        std::span<const block_key>(&k, 1),
        sizes,
        sources,
        gpu_stream(),
        std::stop_token{}
    );
    co_return written.has_value();
}

task<bool> stored_block_contains_only(
    block_store& store,
    const block_store::lease& reader,
    const block_key& k,
    std::uint8_t value
) {
    const at::Tensor destination = at::zeros(
        {static_cast<std::int64_t>(layout_bytes(k.layout_id))},
        at::device(core::testing::device).dtype(at::kByte)
    );
    const std::vector<std::uintptr_t> destinations{address(destination)};
    const store_result_type read = co_await store.read_blocks(
        reader,
        std::span<const block_key>(&k, 1),
        destinations,
        gpu_stream(),
        std::stop_token{}
    );
    co_return read.has_value() && at::all(destination == value).item<bool>();
}

/*!
 * @return The blocks of one call of allocate_blocks for the request id with the bound bound and input_token_count
 * input tokens, which fits.
 */
block_manager::new_block_list allocate_one(
    block_manager& manager,
    block_manager::request_id_type id,
    std::uint64_t bound,
    std::uint64_t input_token_count
) {
    const std::vector<block_manager::request_id_type> ids{id};
    const std::vector<std::uint64_t> bounds{bound};
    const std::vector<std::uint64_t> input_token_counts{input_token_count};
    allocation_result_type allocated = manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(allocated.has_value());
    return std::move(*allocated);
}

/*!
 * @brief Calls complete_step for a step of the request id that completed the pages of digests, removed no sliding
 * window block and evicted nothing.
 */
void complete_one(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::span<const digest> digests
) {
    manager.complete_step({
        .request_id = id,
        .lease = lease,
        .completed_page_digests = digests,
        .dropped_block_counts = {},
        .kept_block_ptrs = {},
    });
}

/*!
 * @brief Runs allocate_blocks and complete_step for one step of the request id at the history position
 * history_position with input_token_count input tokens that completes the pages of digests.
 * @return The blocks of the call of allocate_blocks.
 */
block_manager::new_block_list step_one(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    const std::vector<digest>& digests
) {
    block_manager::new_block_list blocks = allocate_one(manager, id, history_position, input_token_count);
    complete_one(manager, id, lease, digests);
    return blocks;
}

void run(task<void> body) {
    event_loop loop;
    loop.spawn([](task<void> awaited) -> task<void> {
        co_await std::move(awaited);
        event_loop::current()->stop();
    }(std::move(body)));
    rethrow(loop.run());
}

class manager_fixture {
  public:
    std::vector<block_descriptor> layouts;
    std::vector<block_key> released_keys;
    memory_block_store back;
    default_block_store front;
    block_manager manager;

    manager_fixture()
    : manager_fixture(capacity_bytes()) {}

    explicit manager_fixture(std::size_t manager_capacity_bytes)
    : layouts(manager_descriptors()),
      released_keys(),
      back(),
      front(
          layouts,
          8 * core::testing::host_slab_bytes(),
          std::make_unique<release_recording_block_store>(back, this->released_keys)
      ),
      manager(
          core::testing::device,
          layouts,
          manager_shape(),
          manager_capacity_bytes,
          front,
          gpu_stream(),
          single_attempt()
      ) {
        REQUIRE(check_block_descriptors(this->layouts));
        REQUIRE(core::testing::host_slab_bytes() >= core::testing::slab_bytes() / 2);
    }

    /*!
     * @return The keys of every call of release_blocks so far. The call of statistics runs after the releases on the
     * thread of the store.
     */
    std::vector<block_key> released() {
        this->front.statistics();
        return this->released_keys;
    }
};

task<void> add_empty(block_manager& manager, block_manager::request_id_type id, const block_store::lease& lease) {
    const std::vector<std::vector<block_key>> lists = no_keys();
    const add_result_type added = co_await manager.add_request(id, lease, lists, 0, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0}));
}

task<void> request_without_state(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).empty());
        REQUIRE(f.manager.block_keys(1, layout).empty());
    }
    const std::vector<std::int64_t> decode_blocks = ptrs(f.manager, 1, recurrent_layout);
    REQUIRE(decode_blocks.size() == max_decode_tokens);
    REQUIRE(decode_blocks[0] != 0);
    REQUIRE(decode_blocks[1] != 0);
    REQUIRE(decode_blocks[0] != decode_blocks[1]);
    REQUIRE((keys(f.manager, 1, recurrent_layout) == std::vector<std::optional<block_key>>(max_decode_tokens)));
    REQUIRE(store_reads(f.front) == 0);
}

task<void> hot_keys_read_nothing(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const core::block_cache::statistics_type before = f.manager.statistics();

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());

    REQUIRE(store_reads(f.front) == 0);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((ptrs(f.manager, 2, layout) == ptrs(f.manager, 1, layout)));
    }
    REQUIRE(ptrs(f.manager, 2, recurrent_layout).size() == max_decode_tokens + 1);
    REQUIRE(
        ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] ==
        ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens]
    );
    const core::block_cache::statistics_type after = f.manager.statistics();
    for (std::size_t position = 0; position < 4; position++) {
        REQUIRE(after.cache_hits[position] == before.cache_hits[position] + 1);
    }
}

task<void> cold_keys_read_from_store(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const bool kv_written = co_await write_stored_block(f.front, a, key(5, kv_layout), 0x51);
    REQUIRE(kv_written);
    const bool wide_written = co_await write_stored_block(f.front, a, key(5, wide_kv_layout), 0x52);
    REQUIRE(wide_written);
    const bool recurrent_written = co_await write_stored_block(f.front, a, key(5, recurrent_layout), 0x53);
    REQUIRE(recurrent_written);
    const bool hidden_written = co_await write_stored_block(f.front, a, key(5, hidden_layout), 0x54);
    REQUIRE(hidden_written);
    const std::uint64_t hits_before = f.front.statistics().block_hits;

    const std::vector<std::vector<block_key>> lists = page_keys(5);
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE(f.front.statistics().block_hits == hits_before + 4);

    REQUIRE(block_contains_only(ptrs(f.manager, 1, kv_layout)[0], kv_layout, 0x51));
    REQUIRE(block_contains_only(ptrs(f.manager, 1, wide_kv_layout)[0], wide_kv_layout, 0x52));
    REQUIRE(block_contains_only(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens], recurrent_layout, 0x53));
    REQUIRE(block_contains_only(ptrs(f.manager, 1, hidden_layout)[0], hidden_layout, 0x54));
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>{key(5, layout)}));
    }
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(5, recurrent_layout));

    const std::uint64_t reads_before = store_reads(f.front);
    const add_result_type second = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(second.has_value());
    REQUIRE(store_reads(f.front) == reads_before);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((ptrs(f.manager, 2, layout) == ptrs(f.manager, 1, layout)));
    }
    REQUIRE(
        ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] ==
        ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens]
    );
}

task<void> recurrent_key_follows_decode_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const bool written = co_await write_stored_block(f.front, a, key(7, recurrent_layout), 0x71);
    REQUIRE(written);

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[2].push_back(key(7, recurrent_layout));
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());

    const std::vector<std::int64_t> list = ptrs(f.manager, 1, recurrent_layout);
    REQUIRE(list.size() == max_decode_tokens + 1);
    REQUIRE(block_contains_only(list[max_decode_tokens], recurrent_layout, 0x71));
    const std::vector<std::optional<block_key>> expected{std::nullopt, std::nullopt, key(7, recurrent_layout)};
    REQUIRE((keys(f.manager, 1, recurrent_layout) == expected));
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).empty());
    }
}

task<void> failing_read_leaves_no_request(manager_fixture& f) {
    const block_key lost = key(9, kv_layout);
    {
        const block_store::lease writer = f.back.open_lease();
        const std::vector<std::byte> content(layout_bytes(kv_layout), std::byte{0x19});
        const std::vector<std::size_t> sizes{content.size()};
        const std::vector<std::uintptr_t> sources{reinterpret_cast<std::uintptr_t>(content.data())};
        const store_result_type written = co_await f.back.write_blocks(
            writer,
            std::span<const block_key>(&lost, 1),
            sizes,
            sources,
            std::nullopt,
            std::stop_token{}
        );
        REQUIRE(written.has_value());
        const store_result_type stored = co_await f.back.write_state(
            writer,
            page_digest(9),
            record(1),
            std::span<const block_key>(&lost, 1),
            std::stop_token{}
        );
        REQUIRE(stored.has_value());
    }
    const block_store::lease a = f.front.open_lease();
    const std::vector<digest> digests{page_digest(9)};
    const auto found = co_await f.front.find_state(a, digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    f.back.lose_block(lost);

    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    std::vector<std::vector<block_key>> lists = no_keys();
    lists[0].push_back(lost);
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, {}, std::stop_token{});
    REQUIRE(!added.has_value());
    REQUIRE(std::holds_alternative<io_error_type>(added.error()));
    const io_error_type& error = std::get<io_error_type>(added.error());
    REQUIRE(error.cause == io_error_type::cause_type::store_error);
    REQUIRE((error.keys == std::vector<block_key>{lost}));
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);

    co_await add_empty(f.manager, 1, a);
    REQUIRE(f.manager.block_ptrs(1, kv_layout).empty());
    REQUIRE(f.manager.block_ptrs(1, recurrent_layout).size() == max_decode_tokens);
}

task<void> add_that_does_not_fit(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    std::vector<std::vector<block_key>> lists = no_keys();
    for (std::uint64_t page = 0; page < 25; page++) {
        lists[1].push_back(key(page, wide_kv_layout));
    }
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 25 * page_size, {}, std::stop_token{});
    REQUIRE(!added.has_value());
    REQUIRE(std::holds_alternative<block_manager::allocation_error>(added.error()));
    REQUIRE(
        std::get<block_manager::allocation_error>(added.error()).cause ==
        block_manager::allocation_error::cause_type::no_free_block
    );
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    REQUIRE(store_reads(f.front) == 0);
}

task<void> decode_blocks_append_page_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);

    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> bounds{0, 0};
    const std::vector<std::uint64_t> input_token_counts{6, 3};
    const allocation_result_type allocated = f.manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(allocated.has_value());
    REQUIRE((allocated->appended_request_indices == std::vector<std::uint32_t>{0, 0, 0, 0, 0, 0, 1, 1, 1}));
    REQUIRE((allocated->appended_layout_indices == std::vector<std::uint32_t>{0, 1, 3, 0, 1, 3, 0, 1, 3}));
    REQUIRE((allocated->appended_pages == std::vector<std::uint64_t>{0, 0, 0, 1, 1, 1, 0, 0, 0}));
    const std::vector<std::int64_t>& appended = allocated->appended_block_ptrs;
    REQUIRE((ptrs(f.manager, 1, kv_layout) == std::vector<std::int64_t>{appended[0], appended[3]}));
    REQUIRE((ptrs(f.manager, 1, wide_kv_layout) == std::vector<std::int64_t>{appended[1], appended[4]}));
    REQUIRE((ptrs(f.manager, 1, hidden_layout) == std::vector<std::int64_t>{appended[2], appended[5]}));
    REQUIRE((ptrs(f.manager, 2, kv_layout) == std::vector<std::int64_t>{appended[6]}));
    REQUIRE((ptrs(f.manager, 2, wide_kv_layout) == std::vector<std::int64_t>{appended[7]}));
    REQUIRE((ptrs(f.manager, 2, hidden_layout) == std::vector<std::int64_t>{appended[8]}));
    complete_one(f.manager, 1, a, {});
    complete_one(f.manager, 2, a, {});
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>(2)));
    }

    const block_manager::new_block_list second = step_one(f.manager, 2, a, 3, 1, {});
    REQUIRE(second.appended_block_ptrs.empty());
    REQUIRE(second.appended_request_indices.empty());
    REQUIRE((ptrs(f.manager, 2, kv_layout) == std::vector<std::int64_t>{appended[6]}));
}

task<void> bound_allocates_up_to_its_last_page(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);

    const block_manager::new_block_list first = allocate_one(f.manager, 1, 3, 2);
    const block_manager::new_block_list second = allocate_one(f.manager, 1, 9, 2);
    const block_manager::new_block_list third = allocate_one(f.manager, 1, 5, 2);

    REQUIRE((first.appended_pages == std::vector<std::uint64_t>{0, 0, 0, 1, 1, 1}));
    REQUIRE((second.appended_pages == std::vector<std::uint64_t>{2, 2, 2}));
    REQUIRE(third.appended_block_ptrs.empty());
    REQUIRE(
        (ptrs(f.manager, 1, kv_layout) ==
         std::vector<std::int64_t>{
             first.appended_block_ptrs[0],
             first.appended_block_ptrs[3],
             second.appended_block_ptrs[0]
         })
    );
    for (std::size_t step = 0; step < 3; step++) {
        complete_one(f.manager, 1, a, {});
    }
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).size() == 3);
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>(3)));
    }
}

task<void> call_with_allocated_pages_allocates_no_page_block(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 6, {page_digest(1)});
    const std::vector<std::vector<std::int64_t>> lists_before{
        ptrs(f.manager, 1, kv_layout),
        ptrs(f.manager, 1, wide_kv_layout),
        ptrs(f.manager, 1, hidden_layout),
    };
    const core::block_cache::statistics_type before = f.manager.statistics();

    const block_manager::new_block_list blocks = allocate_one(f.manager, 1, 6, 1);

    REQUIRE(blocks.appended_block_ptrs.empty());
    REQUIRE(blocks.appended_pages.empty());
    REQUIRE(f.manager.statistics().allocations[0] == before.allocations[0]);
    REQUIRE(f.manager.statistics().allocations[1] == before.allocations[1]);
    REQUIRE(f.manager.statistics().allocations[3] == before.allocations[3]);
    complete_one(f.manager, 1, a, {});
    REQUIRE((ptrs(f.manager, 1, kv_layout) == lists_before[0]));
    REQUIRE((ptrs(f.manager, 1, wide_kv_layout) == lists_before[1]));
    REQUIRE((ptrs(f.manager, 1, hidden_layout) == lists_before[2]));
}

task<void> page_end_gets_pending_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);

    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> bounds{0, 0};
    const std::vector<std::uint64_t> input_token_counts{3, 4};
    const allocation_result_type allocated = f.manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(allocated.has_value());
    const std::vector<std::int64_t> recurrent_list_before_completion = ptrs(f.manager, 2, recurrent_layout);
    complete_one(f.manager, 1, a, {});
    complete_one(f.manager, 2, a, {});

    REQUIRE((allocated->pending_request_indices == std::vector<std::uint32_t>{1}));
    REQUIRE((allocated->pending_layout_indices == std::vector<std::uint32_t>{2}));
    REQUIRE(allocated->pending_block_ptrs.size() == 1);
    REQUIRE(allocated->pending_block_ptrs[0] != 0);
    REQUIRE(recurrent_list_before_completion.size() == max_decode_tokens);
    REQUIRE(recurrent_list_before_completion[0] != allocated->pending_block_ptrs[0]);
    REQUIRE(recurrent_list_before_completion[1] != allocated->pending_block_ptrs[0]);
}

task<void> bound_decides_pending_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const core::block_cache::statistics_type before = f.manager.statistics();

    const block_manager::new_block_list middle = allocate_one(f.manager, 1, 5, 2);
    const core::block_cache::statistics_type after_middle = f.manager.statistics();
    complete_one(f.manager, 1, a, {});
    const block_manager::new_block_list reaching_end = allocate_one(f.manager, 1, 6, 2);
    complete_one(f.manager, 1, a, {});
    const block_manager::new_block_list bound_reaching_end = allocate_one(f.manager, 1, 7, 1);
    complete_one(f.manager, 1, a, {});

    REQUIRE(middle.pending_block_ptrs.empty());
    REQUIRE(after_middle.allocations[2] == before.allocations[2]);
    REQUIRE(after_middle.failed_allocations[2] == before.failed_allocations[2]);
    REQUIRE(after_middle.cache_hits[2] == before.cache_hits[2]);
    REQUIRE(after_middle.referenced_blocks == before.referenced_blocks + 3);
    REQUIRE((reaching_end.pending_layout_indices == std::vector<std::uint32_t>{2}));
    REQUIRE((bound_reaching_end.pending_layout_indices == std::vector<std::uint32_t>{2}));
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(1, recurrent_layout));
}

task<void> completed_page_gets_keys(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>{key(1, layout)}));
    }

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE(store_reads(f.front) == 0);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((ptrs(f.manager, 2, layout) == ptrs(f.manager, 1, layout)));
    }
}

task<void> pending_block_becomes_state_block(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::vector<std::int64_t> decode_blocks = ptrs(f.manager, 1, recurrent_layout);

    const block_manager::new_block_list first = step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const std::int64_t first_pending = first.pending_block_ptrs.at(0);
    REQUIRE(
        (ptrs(f.manager, 1, recurrent_layout) ==
         std::vector<std::int64_t>{decode_blocks[0], decode_blocks[1], first_pending})
    );
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(1, recurrent_layout));

    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    const block_manager::new_block_list second = step_one(f.manager, 1, a, 4, 4, {page_digest(2)});
    const std::int64_t second_pending = second.pending_block_ptrs.at(0);
    REQUIRE(second_pending != first_pending);
    REQUIRE(
        (ptrs(f.manager, 1, recurrent_layout) ==
         std::vector<std::int64_t>{decode_blocks[0], decode_blocks[1], second_pending})
    );
    const std::vector<std::optional<block_key>> expected{std::nullopt, std::nullopt, key(2, recurrent_layout)};
    REQUIRE((keys(f.manager, 1, recurrent_layout) == expected));
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size());
}

task<void> no_digest_releases_pending_block(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    allocate_one(f.manager, 1, 0, 4);
    const std::size_t referenced_before_completion = f.manager.statistics().referenced_blocks;
    complete_one(f.manager, 1, a, {});

    REQUIRE(referenced_before_completion == referenced_before + page_layouts.size() + 1);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size());
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).size() == 1);
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>(1)));
    }
    REQUIRE(f.manager.block_ptrs(1, recurrent_layout).size() == max_decode_tokens);
}

task<void> allocation_that_does_not_fit(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);
    const std::vector<std::int64_t> first_decode_blocks = ptrs(f.manager, 1, recurrent_layout);
    const std::vector<std::int64_t> second_decode_blocks = ptrs(f.manager, 2, recurrent_layout);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> bounds{0, 0};
    const std::vector<std::uint64_t> input_token_counts{4, 25 * page_size};
    const allocation_result_type failed = f.manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(!failed.has_value());
    REQUIRE(failed.error().cause == block_manager::allocation_error::cause_type::no_free_block);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).empty());
        REQUIRE(f.manager.block_ptrs(2, layout).empty());
    }
    REQUIRE((ptrs(f.manager, 1, recurrent_layout) == first_decode_blocks));
    REQUIRE((ptrs(f.manager, 2, recurrent_layout) == second_decode_blocks));

    const block_manager::new_block_list later = step_one(f.manager, 1, a, 0, 4, {});
    REQUIRE((later.appended_pages == std::vector<std::uint64_t>{0, 0, 0}));
}

task<void> overlapping_steps_complete_in_order(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);

    const block_manager::new_block_list first = allocate_one(f.manager, 1, 0, 4);
    const block_manager::new_block_list second = allocate_one(f.manager, 1, 4, 4);
    REQUIRE((first.appended_pages == std::vector<std::uint64_t>{0, 0, 0}));
    REQUIRE((second.appended_pages == std::vector<std::uint64_t>{1, 1, 1}));
    REQUIRE(first.pending_block_ptrs.size() == 1);
    REQUIRE(second.pending_block_ptrs.size() == 1);

    complete_one(f.manager, 1, a, std::vector<digest>{page_digest(1)});
    complete_one(f.manager, 1, a, std::vector<digest>{page_digest(2)});

    for (const std::uint32_t layout : page_layouts) {
        const std::vector<std::optional<block_key>> expected{key(1, layout), key(2, layout)};
        REQUIRE((keys(f.manager, 1, layout) == expected));
    }
    REQUIRE(ptrs(f.manager, 1, recurrent_layout).size() == max_decode_tokens + 1);
    REQUIRE(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens] == second.pending_block_ptrs[0]);
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(2, recurrent_layout));
}

task<void> overlapping_steps_key_or_release_their_own_pending_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 2, {});
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    const block_manager::new_block_list first = allocate_one(f.manager, 1, 2, 2);
    const block_manager::new_block_list second = allocate_one(f.manager, 1, 4, 2);
    REQUIRE(first.pending_block_ptrs.size() == 1);
    REQUIRE(second.pending_block_ptrs.size() == 1);
    REQUIRE(first.pending_block_ptrs[0] != second.pending_block_ptrs[0]);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size() + 2);

    complete_one(f.manager, 1, a, {});
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size() + 1);
    REQUIRE(ptrs(f.manager, 1, recurrent_layout).size() == max_decode_tokens);
    complete_one(f.manager, 1, a, std::vector<digest>{page_digest(1)});

    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size() + 1);
    REQUIRE(ptrs(f.manager, 1, recurrent_layout).size() == max_decode_tokens + 1);
    REQUIRE(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens] == second.pending_block_ptrs[0]);
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(1, recurrent_layout));
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>{key(1, layout), std::nullopt}));
    }
}

void fill_new_blocks(const block_manager::new_block_list& blocks, const std::vector<block_descriptor>& layouts) {
    for (std::size_t i = 0; i < blocks.appended_block_ptrs.size(); i++) {
        const std::uint32_t layout_index = blocks.appended_layout_indices[i];
        const std::uint32_t layout_id = std::visit(
            [](const auto& kind) { return kind.layout_id; },
            layouts[layout_index]
        );
        core::testing::fill(
            static_cast<std::uintptr_t>(blocks.appended_block_ptrs[i]),
            layout_bytes(layout_id),
            0x20 + layout_id
        );
    }
    for (const std::int64_t ptr : blocks.pending_block_ptrs) {
        core::testing::fill(static_cast<std::uintptr_t>(ptr), layout_bytes(recurrent_layout), 0x20 + recurrent_layout);
    }
}

/*!
 * @brief Runs one step of request 1 at the history position 0 with input_token_count input tokens that fills every new
 * block with 0x20 plus its layout id and completes the pages of digests.
 */
void fill_and_complete(
    manager_fixture& f,
    const block_store::lease& lease,
    std::uint64_t input_token_count,
    const std::vector<digest>& digests
) {
    const block_manager::new_block_list blocks = allocate_one(f.manager, 1, 0, input_token_count);
    fill_new_blocks(blocks, f.layouts);
    complete_one(f.manager, 1, lease, digests);
}

task<void> store_blocks_writes_each_block_once(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    fill_and_complete(f, a, 6, {page_digest(1)});

    const block_store::statistics_type before = f.front.statistics();
    const store_result_type stored = co_await f.manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(stored.has_value());
    const block_store::statistics_type after = f.front.statistics();
    REQUIRE(after.block_writes == before.block_writes + 4);
    REQUIRE(after.duplicate_block_writes == before.duplicate_block_writes);

    const store_result_type again = co_await f.manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(again.has_value());
    const block_store::statistics_type last = f.front.statistics();
    REQUIRE(last.block_writes == after.block_writes);
    REQUIRE(last.duplicate_block_writes == after.duplicate_block_writes);

    for (const std::uint32_t layout : {kv_layout, wide_kv_layout, recurrent_layout, hidden_layout}) {
        const bool equal = co_await stored_block_contains_only(f.front, a, key(1, layout), 0x20 + layout);
        REQUIRE(equal);
    }
}

task<void> store_and_remove_after_blocks_ahead(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    co_await add_empty(f.manager, 1, a);
    fill_and_complete(f, a, 4, {page_digest(1)});
    const block_manager::new_block_list ahead = allocate_one(f.manager, 1, 4, 6);
    fill_new_blocks(ahead, f.layouts);
    complete_one(f.manager, 1, a, {});
    REQUIRE((ahead.appended_pages == std::vector<std::uint64_t>{1, 1, 1, 2, 2, 2}));

    const block_store::statistics_type before = f.front.statistics();
    const store_result_type stored = co_await f.manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(stored.has_value());
    REQUIRE(f.front.statistics().block_writes == before.block_writes + 4);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(
            (keys(f.manager, 1, layout) ==
             std::vector<std::optional<block_key>>{key(1, layout), std::nullopt, std::nullopt})
        );
    }

    f.manager.remove_request(1);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
}

task<void> failed_store_is_written_later(block_manager& manager, block_store& store, const block_store& front) {
    const block_store::lease a = store.open_lease();
    co_await add_empty(manager, 1, a);
    step_one(manager, 1, a, 0, 4, {page_digest(1)});

    const std::uint64_t writes_before = front.statistics().block_writes;
    const store_result_type refused = co_await manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(!refused.has_value());
    REQUIRE(refused.error().cause == io_error_type::cause_type::no_memory);
    REQUIRE(refused.error().keys.size() == 4);
    REQUIRE(front.statistics().block_writes == writes_before);

    const store_result_type stored = co_await manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(stored.has_value());
    REQUIRE(front.statistics().block_writes == writes_before + 4);
}

task<void> removed_request_releases_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    std::vector<std::vector<std::int64_t>> page_ptrs;
    for (const std::uint32_t layout : page_layouts) {
        page_ptrs.push_back(ptrs(f.manager, 1, layout));
    }
    const std::int64_t state_ptr = ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens];

    f.manager.remove_request(1);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE(store_reads(f.front) == 0);
    for (std::size_t i = 0; i < page_layouts.size(); i++) {
        REQUIRE((ptrs(f.manager, 2, page_layouts[i]) == page_ptrs[i]));
    }
    REQUIRE(ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] == state_ptr);
}

task<void> same_page_in_two_requests(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);
    const core::block_cache::statistics_type before = f.manager.statistics();

    const block_manager::new_block_list first = step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const block_manager::new_block_list second = step_one(f.manager, 2, a, 0, 4, {page_digest(1)});

    for (std::size_t i = 0; i < page_layouts.size(); i++) {
        REQUIRE((ptrs(f.manager, 1, page_layouts[i]) == std::vector<std::int64_t>{first.appended_block_ptrs[i]}));
        REQUIRE((ptrs(f.manager, 2, page_layouts[i]) == std::vector<std::int64_t>{second.appended_block_ptrs[i]}));
        const std::vector<std::optional<block_key>> expected{key(1, page_layouts[i])};
        REQUIRE((keys(f.manager, 1, page_layouts[i]) == expected));
        REQUIRE((keys(f.manager, 2, page_layouts[i]) == expected));
    }
    REQUIRE(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens] == first.pending_block_ptrs[0]);
    REQUIRE(ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] == second.pending_block_ptrs[0]);
    REQUIRE(keys(f.manager, 2, recurrent_layout)[max_decode_tokens] == key(1, recurrent_layout));

    const core::block_cache::statistics_type after = f.manager.statistics();
    for (std::size_t position = 0; position < 4; position++) {
        REQUIRE(after.insert_conflicts[position] == before.insert_conflicts[position] + 1);
    }
}

/*!
 * @brief The indices of the entries that a request removes from each list, one list of indices for each layout in
 * the order of the descriptors.
 */
using removed_indices_type = std::vector<std::vector<std::size_t>>;

std::vector<std::vector<std::int64_t>> list_ptrs(const block_manager& manager, block_manager::request_id_type id) {
    std::vector<std::vector<std::int64_t>> lists;
    for (const std::uint32_t layout : all_layouts) {
        lists.push_back(ptrs(manager, id, layout));
    }
    return lists;
}

/*!
 * @return The blocks of the request without the entries of removed_indices. The list of the recurrent state layout is
 * empty.
 */
std::vector<std::vector<std::int64_t>> kept_blocks(
    const block_manager& manager,
    block_manager::request_id_type id,
    const removed_indices_type& removed_indices
) {
    std::vector<std::vector<std::int64_t>> kept(all_layouts.size());
    for (std::size_t position = 0; position < all_layouts.size(); position++) {
        if (all_layouts[position] == recurrent_layout) {
            continue;
        }
        const std::vector<std::int64_t> list = ptrs(manager, id, all_layouts[position]);
        for (std::size_t index = 0; index < list.size(); index++) {
            if (!std::ranges::contains(removed_indices[position], index)) {
                kept[position].push_back(list[index]);
            }
        }
    }
    return kept;
}

/*!
 * @brief Runs one step of request 1 that completes the pages of digests and, after allocate_blocks, removes the
 * entries of removed_indices from the lists of the request.
 * @return The blocks of the call of allocate_blocks.
 */
block_manager::new_block_list step_and_remove(
    block_manager& manager,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    const std::vector<digest>& digests,
    const removed_indices_type& removed_indices
) {
    block_manager::new_block_list blocks = allocate_one(manager, 1, history_position, input_token_count);
    const std::vector<std::vector<std::int64_t>> kept = kept_blocks(manager, 1, removed_indices);
    manager.complete_step({
        .request_id = 1,
        .lease = lease,
        .completed_page_digests = digests,
        .dropped_block_counts = {},
        .kept_block_ptrs = kept,
    });
    return blocks;
}

const std::vector<digest> four_pages{page_digest(1), page_digest(2), page_digest(3), page_digest(4)};

task<void> removal_from_front_and_middle(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 16, four_pages);
    const std::vector<std::vector<std::int64_t>> before = list_ptrs(f.manager, 1);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    const block_manager::new_block_list blocks = step_and_remove(f.manager, a, 16, 1, {}, {{0, 2}, {1}, {}, {0, 2}});

    const std::vector<std::int64_t>& appended = blocks.appended_block_ptrs;
    REQUIRE(appended.size() == 3);
    REQUIRE((ptrs(f.manager, 1, kv_layout) == std::vector<std::int64_t>{before[0][1], before[0][3], appended[0]}));
    REQUIRE(
        (ptrs(f.manager, 1, wide_kv_layout) ==
         std::vector<std::int64_t>{before[1][0], before[1][2], before[1][3], appended[1]})
    );
    REQUIRE((ptrs(f.manager, 1, recurrent_layout) == before[2]));
    REQUIRE((ptrs(f.manager, 1, hidden_layout) == std::vector<std::int64_t>{before[3][1], before[3][3], appended[2]}));
    REQUIRE(
        (keys(f.manager, 1, kv_layout) ==
         std::vector<std::optional<block_key>>{key(2, kv_layout), key(4, kv_layout), std::nullopt})
    );
    REQUIRE(
        (keys(f.manager, 1, wide_kv_layout) ==
         std::vector<std::optional<block_key>>{
             key(1, wide_kv_layout),
             key(3, wide_kv_layout),
             key(4, wide_kv_layout),
             std::nullopt
         })
    );
    REQUIRE(
        (keys(f.manager, 1, recurrent_layout) ==
         std::vector<std::optional<block_key>>{std::nullopt, std::nullopt, key(4, recurrent_layout)})
    );
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + 3 - 5);
    REQUIRE(
        (f.released() ==
         std::vector<block_key>{
             key(1, kv_layout),
             key(3, kv_layout),
             key(2, wide_kv_layout),
             key(1, hidden_layout),
             key(3, hidden_layout)
         })
    );
}

task<void> removed_block_stays_hot(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 16, four_pages);
    const std::int64_t removed = ptrs(f.manager, 1, kv_layout)[0];

    step_and_remove(f.manager, a, 16, 0, {}, {{0}, {}, {}, {}});
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, kv_layout), removed));
    const core::block_cache::statistics_type before = f.manager.statistics();

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[0].push_back(key(1, kv_layout));
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());

    REQUIRE(store_reads(f.front) == 0);
    REQUIRE((ptrs(f.manager, 2, kv_layout) == std::vector<std::int64_t>{removed}));
    const core::block_cache::statistics_type after = f.manager.statistics();
    REQUIRE(after.cache_hits[0] == before.cache_hits[0] + 1);
    REQUIRE(after.cache_reclaims[0] == before.cache_reclaims[0] + 1);
}

task<void> request_without_kept_blocks_is_unchanged(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const block_store::lease b = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, b);
    step_one(f.manager, 1, a, 0, 8, {page_digest(1), page_digest(2)});
    step_one(f.manager, 2, b, 0, 8, {page_digest(11), page_digest(12)});
    const std::vector<std::vector<std::int64_t>> second_before = list_ptrs(f.manager, 2);

    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> bounds{8, 8};
    const std::vector<std::uint64_t> input_token_counts{1, 1};
    const allocation_result_type allocated = f.manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(allocated.has_value());
    const std::vector<std::vector<std::int64_t>> kept = kept_blocks(f.manager, 1, {{0}, {0}, {}, {0}});
    f.manager.complete_step({
        .request_id = 1,
        .lease = a,
        .completed_page_digests = {},
        .dropped_block_counts = {},
        .kept_block_ptrs = kept,
    });
    complete_one(f.manager, 2, b, {});

    REQUIRE((allocated->appended_request_indices == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1}));
    const std::vector<std::int64_t>& appended = allocated->appended_block_ptrs;
    REQUIRE(
        (ptrs(f.manager, 2, kv_layout) ==
         std::vector<std::int64_t>{second_before[0][0], second_before[0][1], appended[3]})
    );
    REQUIRE(
        (ptrs(f.manager, 2, wide_kv_layout) ==
         std::vector<std::int64_t>{second_before[1][0], second_before[1][1], appended[4]})
    );
    REQUIRE((ptrs(f.manager, 2, recurrent_layout) == second_before[2]));
    REQUIRE(
        (ptrs(f.manager, 2, hidden_layout) ==
         std::vector<std::int64_t>{second_before[3][0], second_before[3][1], appended[5]})
    );
    REQUIRE(ptrs(f.manager, 1, kv_layout).size() == 2);
    REQUIRE((f.released() == std::vector<block_key>{key(1, kv_layout), key(1, wide_kv_layout), key(1, hidden_layout)}));
}

task<void> store_blocks_after_removal(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    fill_and_complete(f, a, 16, four_pages);

    step_and_remove(f.manager, a, 16, 0, {}, {{0, 1}, {}, {}, {3}});

    const block_store::statistics_type before = f.front.statistics();
    const store_result_type stored = co_await f.manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(stored.has_value());
    const block_store::statistics_type after = f.front.statistics();
    REQUIRE(after.block_writes == before.block_writes + 2 + 4 + 1 + 3);
    REQUIRE(after.duplicate_block_writes == before.duplicate_block_writes);
    for (const block_key& k : {key(3, kv_layout), key(4, kv_layout), key(1, wide_kv_layout), key(1, hidden_layout)}) {
        const bool equal = co_await stored_block_contains_only(f.front, a, k, 0x20 + k.layout_id);
        REQUIRE(equal);
    }
}

task<void>
removal_during_store_blocks(block_manager& manager, block_store& store, const block_store& front, event& gate) {
    const block_store::lease a = store.open_lease();
    co_await add_empty(manager, 1, a);
    step_one(manager, 1, a, 0, 16, four_pages);

    const std::uint64_t writes_before = front.statistics().block_writes;
    shared_task<store_result_type> storing = event_loop::current()->spawn(
        manager.store_blocks(1, a, std::stop_token{})
    );
    co_await yield();
    step_and_remove(manager, a, 16, 0, {}, {{0, 1}, {0}, {}, {}});
    gate.set();
    const store_result_type stored = co_await storing;
    REQUIRE(stored.has_value());
    REQUIRE(front.statistics().block_writes == writes_before + 4 * 3 + 1);

    const store_result_type again = co_await manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(again.has_value());
    REQUIRE(front.statistics().block_writes == writes_before + 4 * 3 + 1);
    REQUIRE(ptrs(manager, 1, kv_layout).size() == 2);
    REQUIRE(ptrs(manager, 1, wide_kv_layout).size() == 3);
}

task<void> step_after_removal(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 16, four_pages);
    const std::vector<std::vector<std::int64_t>> before = list_ptrs(f.manager, 1);

    const block_manager::new_block_list first = step_and_remove(f.manager, a, 16, 1, {}, {{0, 2}, {}, {}, {0, 2}});
    const block_manager::new_block_list second = step_one(f.manager, 1, a, 17, 7, {page_digest(5), page_digest(6)});

    REQUIRE((second.appended_pages == std::vector<std::uint64_t>{5, 5, 5}));
    REQUIRE(
        (ptrs(f.manager, 1, kv_layout) ==
         std::vector<
             std::int64_t>{before[0][1], before[0][3], first.appended_block_ptrs[0], second.appended_block_ptrs[0]})
    );
    for (const std::uint32_t layout : {kv_layout, hidden_layout}) {
        REQUIRE(
            (keys(f.manager, 1, layout) ==
             std::vector<std::optional<block_key>>{key(2, layout), key(4, layout), key(5, layout), key(6, layout)})
        );
    }
    REQUIRE(
        (keys(f.manager, 1, wide_kv_layout) ==
         std::vector<std::optional<block_key>>{
             key(1, wide_kv_layout),
             key(2, wide_kv_layout),
             key(3, wide_kv_layout),
             key(4, wide_kv_layout),
             key(5, wide_kv_layout),
             key(6, wide_kv_layout)
         })
    );
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(6, recurrent_layout));
}

/*!
 * @brief Adds the request id without a stored state to manager, which has layout_count layouts, with the hot pages of
 * hot_page_digests.
 * @return The page counts of add_request.
 */
task<page_counts_type> add_with_hot_pages(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::size_t layout_count,
    std::span<const digest> hot_page_digests
) {
    const std::vector<std::vector<block_key>> lists(layout_count);
    add_result_type added = co_await manager.add_request(id, lease, lists, 0, hot_page_digests, std::stop_token{});
    REQUIRE(added.has_value());
    co_return std::move(*added);
}

/*!
 * @return The first count entries of list.
 */
std::vector<std::int64_t> first_ptrs(const std::vector<std::int64_t>& list, std::size_t count) {
    return std::vector<std::int64_t>(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(count));
}

class kv_fixture {
  public:
    std::vector<block_descriptor> layouts;
    std::vector<block_key> released_keys;
    memory_block_store back;
    default_block_store front;
    block_manager manager;

    kv_fixture()
    : layouts({kv_block_descriptor{.bytes = layout_bytes(kv_layout), .layout_id = kv_layout, .query_heads = 1}}),
      released_keys(),
      back(),
      front(
          layouts,
          8 * core::testing::host_slab_bytes(),
          std::make_unique<release_recording_block_store>(back, this->released_keys)
      ),
      manager(
          core::testing::device,
          layouts,
          manager_shape(),
          capacity_bytes(),
          front,
          gpu_stream(),
          single_attempt()
      ) {
        REQUIRE(check_block_descriptors(this->layouts));
    }
};

task<void> kv_hot_pages_end_at_first_page_without_hot_block(kv_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const std::vector<digest> computed{page_digest(1), page_digest(2), page_digest(3)};
    const page_counts_type first_counts = co_await add_with_hot_pages(f.manager, 1, a, 1, {});
    REQUIRE((first_counts == page_counts_type{0}));
    step_one(f.manager, 1, a, 0, 12, computed);
    const std::vector<std::int64_t> first_list = ptrs(f.manager, 1, kv_layout);

    const std::vector<digest> hot{page_digest(1), page_digest(2), page_digest(9), page_digest(3)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, 1, hot);

    REQUIRE((counts == page_counts_type{0, 1, 2}));
    REQUIRE(store_reads(f.front) == 0);
    f.manager.release_hot_pages(2, 2);
    REQUIRE((ptrs(f.manager, 2, kv_layout) == first_ptrs(first_list, 2)));
    REQUIRE(
        (keys(f.manager, 2, kv_layout) == std::vector<std::optional<block_key>>{key(1, kv_layout), key(2, kv_layout)})
    );

    const block_manager::new_block_list next = step_one(f.manager, 2, a, 8, 4, {page_digest(13)});
    REQUIRE((next.appended_pages == std::vector<std::uint64_t>{2}));
    REQUIRE(
        (keys(f.manager, 2, kv_layout) ==
         std::vector<std::optional<block_key>>{key(1, kv_layout), key(2, kv_layout), key(13, kv_layout)})
    );
    REQUIRE(store_reads(f.front) == 0);
}

/*!
 * @brief Request 3 computes the pages of page_digest(1) and page_digest(2) in one step and keeps the page-end block of
 * page_digest(2). Request 1 then computes the same pages in one step and the page of page_digest(3) in another step,
 * and keeps the page-end block of page_digest(3). No request computes a page-end block of page_digest(1).
 */
task<void> recurrent_page_end_blocks_decide_page_counts(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 3, a);
    step_one(f.manager, 3, a, 0, 8, {page_digest(1), page_digest(2)});
    REQUIRE(keys(f.manager, 3, recurrent_layout)[max_decode_tokens] == key(2, recurrent_layout));
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 8, {page_digest(1), page_digest(2)});
    step_one(f.manager, 1, a, 8, 4, {page_digest(3)});
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(3, recurrent_layout));
    const std::vector<std::vector<std::int64_t>> first_lists = list_ptrs(f.manager, 3);

    const std::vector<digest> hot{page_digest(1), page_digest(2), page_digest(3)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, all_layouts.size(), hot);

    REQUIRE((counts == page_counts_type{0, 2, 3}));
    REQUIRE(store_reads(f.front) == 0);
    f.manager.release_hot_pages(2, 2);
    for (std::size_t position = 0; position < all_layouts.size(); position++) {
        if (all_layouts[position] == recurrent_layout) {
            continue;
        }
        REQUIRE((ptrs(f.manager, 2, all_layouts[position]) == first_ptrs(first_lists[position], 2)));
    }
    REQUIRE(ptrs(f.manager, 2, recurrent_layout).size() == max_decode_tokens + 1);
    const std::vector<std::optional<block_key>> expected_recurrent_keys{
        std::nullopt,
        std::nullopt,
        key(2, recurrent_layout)
    };
    REQUIRE((keys(f.manager, 2, recurrent_layout) == expected_recurrent_keys));
    REQUIRE(
        ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] ==
        ptrs(f.manager, 3, recurrent_layout)[max_decode_tokens]
    );

    const block_manager::new_block_list next = step_one(f.manager, 2, a, 8, 4, {page_digest(3)});
    REQUIRE((next.appended_pages == std::vector<std::uint64_t>{2, 2, 2}));
    REQUIRE(keys(f.manager, 2, recurrent_layout)[max_decode_tokens] == key(3, recurrent_layout));
    REQUIRE(store_reads(f.front) == 0);
}

/*!
 * @brief 16 slabs contain the blocks of the requests of a test in which several requests keep page-end blocks.
 */
std::size_t three_request_capacity_bytes() {
    return 16 * core::testing::slab_bytes();
}

/*!
 * @brief Runs the requests 4, 3 and 1, in that order, which compute the pages of page_digest(1) to page_digest(1),
 * page_digest(2) and page_digest(3), one page per step. Afterwards the page-end block of the recurrent layout of each
 * of the three pages is the state block of one of the requests and has the key of its page.
 */
task<void> compute_pages_in_three_requests(manager_fixture& f, const block_store::lease& lease) {
    const std::vector<block_manager::request_id_type> ids{4, 3, 1};
    for (std::uint64_t pages = 1; pages <= 3; pages++) {
        const block_manager::request_id_type id = ids[pages - 1];
        co_await add_empty(f.manager, id, lease);
        for (std::uint64_t page = 0; page < pages; page++) {
            step_one(f.manager, id, lease, page * page_size, page_size, {page_digest(page + 1)});
        }
        REQUIRE(keys(f.manager, id, recurrent_layout)[max_decode_tokens] == key(pages, recurrent_layout));
    }
}

task<void> hot_pages_follow_stored_state(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await compute_pages_in_three_requests(f, a);

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const std::vector<digest> hot{page_digest(2), page_digest(3)};
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, hot, std::stop_token{});

    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0, 1, 2}));
    REQUIRE(store_reads(f.front) == 0);
    f.manager.release_hot_pages(2, 1);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 2, layout) == std::vector<std::optional<block_key>>{key(1, layout), key(2, layout)}));
    }
    REQUIRE(keys(f.manager, 2, recurrent_layout)[max_decode_tokens] == key(2, recurrent_layout));
    REQUIRE(
        ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] ==
        ptrs(f.manager, 3, recurrent_layout)[max_decode_tokens]
    );
}

task<void> release_of_every_hot_page(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await compute_pages_in_three_requests(f, a);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    const std::vector<digest> hot{page_digest(1), page_digest(2), page_digest(3)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1, 2, 3}));
    f.manager.release_hot_pages(2, 0);

    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + max_decode_tokens);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(2, layout).empty());
    }
    REQUIRE((keys(f.manager, 2, recurrent_layout) == std::vector<std::optional<block_key>>(max_decode_tokens)));
    const block_manager::new_block_list next = step_one(f.manager, 2, a, 0, 4, {page_digest(11)});
    REQUIRE((next.appended_pages == std::vector<std::uint64_t>{0, 0, 0}));
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 2, layout) == std::vector<std::optional<block_key>>{key(11, layout)}));
    }
}

task<void> hot_block_is_written_by_store_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const block_store::lease b = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    fill_and_complete(f, a, 4, {page_digest(1)});

    const std::vector<digest> hot{page_digest(1)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, b, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1}));
    f.manager.release_hot_pages(2, 1);
    const block_store::statistics_type before = f.front.statistics();

    const store_result_type stored = co_await f.manager.store_blocks(2, b, std::stop_token{});

    REQUIRE(stored.has_value());
    REQUIRE(f.front.statistics().block_writes == before.block_writes + 4);
    for (const std::uint32_t layout : all_layouts) {
        const bool equal = co_await stored_block_contains_only(f.front, b, key(1, layout), 0x20 + layout);
        REQUIRE(equal);
    }
}

task<void> hot_block_written_for_another_lease_is_written_again(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const block_store::lease b = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    fill_and_complete(f, a, 4, {page_digest(1)});
    const store_result_type first_stored = co_await f.manager.store_blocks(1, a, std::stop_token{});
    REQUIRE(first_stored.has_value());

    const std::vector<digest> hot{page_digest(1)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, b, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1}));
    f.manager.release_hot_pages(2, 1);
    const block_store::statistics_type before = f.front.statistics();

    const store_result_type stored = co_await f.manager.store_blocks(2, b, std::stop_token{});

    REQUIRE(stored.has_value());
    const block_store::statistics_type after = f.front.statistics();
    REQUIRE(after.block_writes == before.block_writes);
    REQUIRE(after.duplicate_block_writes == before.duplicate_block_writes + 4);
    for (const std::uint32_t layout : all_layouts) {
        const bool equal = co_await stored_block_contains_only(f.front, b, key(1, layout), 0x20 + layout);
        REQUIRE(equal);
    }
}

task<void> failed_read_with_hot_pages_leaves_no_request(manager_fixture& f) {
    const block_key lost = key(9, kv_layout);
    {
        const block_store::lease writer = f.back.open_lease();
        const std::vector<std::byte> content(layout_bytes(kv_layout), std::byte{0x19});
        const std::vector<std::size_t> sizes{content.size()};
        const std::vector<std::uintptr_t> sources{reinterpret_cast<std::uintptr_t>(content.data())};
        const store_result_type written = co_await f.back.write_blocks(
            writer,
            std::span<const block_key>(&lost, 1),
            sizes,
            sources,
            std::nullopt,
            std::stop_token{}
        );
        REQUIRE(written.has_value());
        const store_result_type stored = co_await f.back.write_state(
            writer,
            page_digest(9),
            record(1),
            std::span<const block_key>(&lost, 1),
            std::stop_token{}
        );
        REQUIRE(stored.has_value());
    }
    const block_store::lease a = f.front.open_lease();
    const std::vector<digest> state_digests{page_digest(9)};
    const auto found = co_await f.front.find_state(a, state_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    f.back.lose_block(lost);
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[0].push_back(lost);
    const std::vector<digest> hot{page_digest(1)};
    const add_result_type failed = co_await f.manager.add_request(2, a, lists, 4, hot, std::stop_token{});

    REQUIRE(!failed.has_value());
    REQUIRE(std::holds_alternative<io_error_type>(failed.error()));
    REQUIRE(std::get<io_error_type>(failed.error()).cause == io_error_type::cause_type::store_error);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1}));
}

task<void> cancelled_read_with_hot_pages_leaves_no_request(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const bool written = co_await write_stored_block(f.front, a, key(5, kv_layout), 0x51);
    REQUIRE(written);
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[0].push_back(key(5, kv_layout));
    const std::vector<digest> hot{page_digest(1)};
    std::stop_source cancellation;
    cancellation.request_stop();
    const add_result_type cancelled = co_await f.manager.add_request(2, a, lists, 4, hot, cancellation.get_token());

    REQUIRE(!cancelled.has_value());
    REQUIRE(std::holds_alternative<io_error_type>(cancelled.error()));
    REQUIRE(std::get<io_error_type>(cancelled.error()).cause == io_error_type::cause_type::cancelled);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1}));
}

task<void> failed_add_with_hot_pages_leaves_no_request(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    step_one(f.manager, 1, a, 0, 4, {page_digest(1)});
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::vector<std::vector<block_key>> lists = no_keys();
    for (std::uint64_t page = 0; page < 25; page++) {
        lists[1].push_back(key(page + 100, wide_kv_layout));
    }
    const std::vector<digest> hot{page_digest(1)};
    const add_result_type failed = co_await f.manager.add_request(2, a, lists, 25 * page_size, hot, std::stop_token{});

    REQUIRE(!failed.has_value());
    REQUIRE(std::holds_alternative<block_manager::allocation_error>(failed.error()));
    REQUIRE(
        std::get<block_manager::allocation_error>(failed.error()).cause ==
        block_manager::allocation_error::cause_type::no_free_block
    );
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    REQUIRE(store_reads(f.front) == 0);
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, all_layouts.size(), hot);
    REQUIRE((counts == page_counts_type{0, 1}));
}

constexpr std::uint32_t short_window_layout = 20;
constexpr std::uint32_t page_window_layout = 21;
constexpr std::size_t short_window = 6;
constexpr std::size_t page_window = 8;
const std::vector<std::uint32_t> window_fixture_layouts{kv_layout, short_window_layout, page_window_layout};

/*!
 * @brief A kv layout, a sliding window layout whose window of 6 tokens is no multiple of the page size, and a sliding
 * window layout whose window of 8 tokens is two pages.
 */
std::vector<block_descriptor> window_descriptors() {
    const std::size_t bytes = core::testing::slab_bytes() / 4;
    return {
        kv_block_descriptor{.bytes = bytes, .layout_id = kv_layout, .query_heads = 1},
        sliding_window_block_descriptor{.bytes = bytes, .layout_id = short_window_layout, .window_size = short_window},
        sliding_window_block_descriptor{.bytes = bytes, .layout_id = page_window_layout, .window_size = page_window},
    };
}

/*!
 * @brief The first page of a sliding window list after a step at history_position, which is the first page that ends
 * after history_position minus window.
 */
std::uint64_t first_window_page(std::uint64_t history_position, std::size_t window) {
    std::uint64_t page = 0;
    while ((page + 1) * page_size + window <= history_position) {
        page++;
    }
    return page;
}

/*!
 * @return The number of blocks that the step at history_position removes from a sliding window list of window that
 * starts at the page first_page, as queue_step describes it.
 */
std::uint32_t passed_blocks(std::uint64_t history_position, std::size_t window, std::uint64_t first_page) {
    return static_cast<std::uint32_t>(first_window_page(history_position, window) - first_page);
}

class window_fixture {
  public:
    std::vector<block_descriptor> layouts;
    std::vector<block_key> released_keys;
    memory_block_store back;
    default_block_store front;
    block_manager manager;

    window_fixture()
    : layouts(window_descriptors()),
      released_keys(),
      back(),
      front(
          layouts,
          8 * core::testing::host_slab_bytes(),
          std::make_unique<release_recording_block_store>(back, this->released_keys)
      ),
      manager(
          core::testing::device,
          layouts,
          manager_shape(),
          64 * core::testing::slab_bytes(),
          front,
          gpu_stream(),
          single_attempt()
      ) {
        REQUIRE(check_block_descriptors(this->layouts));
    }

    /*!
     * @return The keys of every call of release_blocks so far. The call of statistics runs after the releases on the
     * thread of the store.
     */
    std::vector<block_key> released() {
        this->front.statistics();
        return this->released_keys;
    }
};

task<void>
add_empty_window_request(block_manager& manager, block_manager::request_id_type id, const block_store::lease& lease) {
    const std::vector<std::vector<block_key>> lists(3);
    const add_result_type added = co_await manager.add_request(id, lease, lists, 0, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE((*added == page_counts_type{0}));
}

/*!
 * @brief The digests of the pages that a step at history_position completes when the request keeps kept_tokens
 * tokens. The digest of page P is page_digest(P).
 */
std::vector<digest> completed_digests(std::uint64_t history_position, std::uint64_t kept_tokens) {
    std::vector<digest> digests;
    for (std::uint64_t page = history_position / page_size; (page + 1) * page_size <= history_position + kept_tokens;
         page++) {
        digests.push_back(page_digest(page));
    }
    return digests;
}

/*!
 * @brief Runs one step of the request id at history_position with input_token_count input tokens, of which the request
 * keeps kept_tokens, and which removed dropped_block_counts blocks from the front of the two sliding window lists.
 * @return The blocks of the call of allocate_blocks.
 */
block_manager::new_block_list step_window_request(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    std::uint64_t kept_tokens,
    const std::vector<std::uint32_t>& dropped_block_counts
) {
    block_manager::new_block_list blocks = allocate_one(manager, id, history_position, input_token_count);
    const std::vector<digest> digests = completed_digests(history_position, kept_tokens);
    manager.complete_step({
        .request_id = id,
        .lease = lease,
        .completed_page_digests = digests,
        .dropped_block_counts = dropped_block_counts,
        .kept_block_ptrs = {},
    });
    return blocks;
}

/*!
 * @brief The blocks of a request in the lists of the request table, which change only by the appended blocks and the
 * blocks that a step removes from the front of the sliding window lists.
 */
using table_lists_type = std::vector<std::vector<std::int64_t>>;

void apply_step(
    table_lists_type& table_lists,
    const block_manager::new_block_list& blocks,
    const std::vector<std::uint32_t>& dropped_block_counts
) {
    for (std::size_t i = 0; i < blocks.appended_block_ptrs.size(); i++) {
        table_lists[blocks.appended_layout_indices[i]].push_back(blocks.appended_block_ptrs[i]);
    }
    std::size_t window = 0;
    for (std::size_t position = 0; position < table_lists.size(); position++) {
        if (!std::holds_alternative<sliding_window_block_descriptor>(window_descriptors()[position])) {
            continue;
        }
        const auto dropped = static_cast<std::ptrdiff_t>(dropped_block_counts[window]);
        table_lists[position].erase(table_lists[position].begin(), table_lists[position].begin() + dropped);
        window++;
    }
}

task<void> window_lists_follow_history(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    const engine_shape shape = manager_shape();
    const std::size_t short_capacity = core::layout_block_capacity(f.layouts[1], shape);
    const std::size_t page_capacity = core::layout_block_capacity(f.layouts[2], shape);
    std::vector<std::map<std::uint64_t, std::int64_t>> page_blocks(3);
    std::vector<std::uint64_t> short_drop_positions;
    std::vector<std::uint64_t> page_drop_positions;
    std::uint64_t allocated_pages = 0;

    for (std::uint64_t h = 0; h < 40; h++) {
        const std::uint64_t short_dropped = h == 0
            ? 0
            : passed_blocks(h, short_window, first_window_page(h - 1, short_window));
        const std::uint64_t page_dropped = h == 0
            ? 0
            : passed_blocks(h, page_window, first_window_page(h - 1, page_window));
        const block_manager::new_block_list blocks = step_window_request(
            f.manager,
            1,
            a,
            h,
            max_decode_tokens,
            1,
            {static_cast<std::uint32_t>(short_dropped), static_cast<std::uint32_t>(page_dropped)}
        );
        for (std::size_t i = 0; i < blocks.appended_block_ptrs.size(); i++) {
            page_blocks[blocks.appended_layout_indices[i]][blocks.appended_pages[i]] = blocks.appended_block_ptrs[i];
        }
        allocated_pages = (h + max_decode_tokens + page_size - 1) / page_size;
        if (short_dropped > 0) {
            short_drop_positions.push_back(h);
        }
        if (page_dropped > 0) {
            page_drop_positions.push_back(h);
        }

        for (std::size_t position = 0; position < 3; position++) {
            const std::uint64_t first_page = position == 0
                ? 0
                : first_window_page(h, position == 1 ? short_window : page_window);
            std::vector<std::int64_t> expected;
            for (std::uint64_t page = first_page; page < allocated_pages; page++) {
                expected.push_back(page_blocks[position].at(page));
            }
            REQUIRE((ptrs(f.manager, 1, window_fixture_layouts[position]) == expected));
        }
        REQUIRE(ptrs(f.manager, 1, short_window_layout).size() <= short_capacity);
        REQUIRE(ptrs(f.manager, 1, page_window_layout).size() <= page_capacity);
    }

    REQUIRE((short_drop_positions == std::vector<std::uint64_t>{10, 14, 18, 22, 26, 30, 34, 38}));
    REQUIRE((page_drop_positions == std::vector<std::uint64_t>{12, 16, 20, 24, 28, 32, 36}));
    REQUIRE(ptrs(f.manager, 1, kv_layout).size() == allocated_pages);
}

task<void> window_lists_keep_blocks_before_window(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    REQUIRE(passed_blocks(0, short_window, 0) == 0);
    REQUIRE(passed_blocks(5, short_window, 0) == 0);
    REQUIRE(passed_blocks(5, page_window, 0) == 0);
    step_window_request(f.manager, 1, a, 0, 5, 5, {0, 0});

    step_window_request(f.manager, 1, a, 5, 1, 1, {0, 0});
    REQUIRE(ptrs(f.manager, 1, short_window_layout).size() == 2);
    REQUIRE(ptrs(f.manager, 1, page_window_layout).size() == 2);
    REQUIRE(f.released().empty());
}

task<void> prefill_chunk_fits_window_capacity(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    const engine_shape shape = manager_shape();
    step_window_request(f.manager, 1, a, 0, 9, 9, {0, 0});

    REQUIRE(passed_blocks(9, short_window, 0) == 0);
    REQUIRE(passed_blocks(9, page_window, 0) == 0);
    step_window_request(f.manager, 1, a, 9, shape.max_prefill_tokens, shape.max_prefill_tokens, {0, 0});
    REQUIRE(ptrs(f.manager, 1, short_window_layout).size() == core::layout_block_capacity(f.layouts[1], shape));
    REQUIRE(ptrs(f.manager, 1, page_window_layout).size() <= core::layout_block_capacity(f.layouts[2], shape));
    REQUIRE(core::layout_block_capacity(f.layouts[1], shape) == 19);
}

task<void> dropped_block_is_released_and_stays_hot(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    step_window_request(f.manager, 1, a, 0, 12, 12, {0, 0});
    const std::int64_t short_page_0 = ptrs(f.manager, 1, short_window_layout)[0];
    const std::int64_t page_window_page_0 = ptrs(f.manager, 1, page_window_layout)[0];
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    REQUIRE(passed_blocks(12, short_window, 0) == 1);
    REQUIRE(passed_blocks(12, page_window, 0) == 1);
    step_window_request(f.manager, 1, a, 12, 1, 1, {1, 1});
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, short_window_layout), short_page_0));
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, page_window_layout), page_window_page_0));
    REQUIRE((f.released() == std::vector<block_key>{key(0, short_window_layout), key(0, page_window_layout)}));
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + 3 - 2);

    std::vector<std::vector<block_key>> lists(3);
    lists[1].push_back(key(0, short_window_layout));
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, {}, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE(store_reads(f.front) == 0);
    REQUIRE((ptrs(f.manager, 2, short_window_layout) == std::vector<std::int64_t>{short_page_0}));
}

task<void> stored_window_list_drops_its_first_pages(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    std::vector<std::vector<block_key>> lists(3);
    for (std::uint64_t page = 0; page < 5; page++) {
        lists[0].push_back(key(page, kv_layout));
    }
    for (std::uint64_t page = 2; page < 5; page++) {
        lists[1].push_back(key(page, short_window_layout));
    }
    for (std::uint64_t page = 3; page < 5; page++) {
        lists[2].push_back(key(page, page_window_layout));
    }
    for (const std::vector<block_key>& list : lists) {
        for (const block_key& k : list) {
            const bool written = co_await write_stored_block(f.front, a, k, 0x30);
            REQUIRE(written);
        }
    }
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 5 * page_size, {}, std::stop_token{});
    REQUIRE(added.has_value());
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    REQUIRE(passed_blocks(5 * page_size, short_window, 2) == 1);
    REQUIRE(passed_blocks(5 * page_size, page_window, 3) == 0);
    const block_manager::new_block_list blocks = step_window_request(f.manager, 1, a, 5 * page_size, 1, 1, {1, 0});
    REQUIRE((blocks.appended_pages == std::vector<std::uint64_t>{5, 5, 5}));
    REQUIRE((f.released() == std::vector<block_key>{key(2, short_window_layout)}));
    REQUIRE(
        (ptrs(f.manager, 1, short_window_layout) ==
         std::vector<std::int64_t>{short_before[1], short_before[2], blocks.appended_block_ptrs[1]})
    );
    REQUIRE(
        (ptrs(f.manager, 1, page_window_layout) ==
         std::vector<std::int64_t>{page_before[0], page_before[1], blocks.appended_block_ptrs[2]})
    );
}

task<void> failed_allocation_leaves_window_lists(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    co_await add_empty_window_request(f.manager, 2, a);
    const block_manager::new_block_list first = step_window_request(f.manager, 1, a, 0, 12, 12, {0, 0});
    table_lists_type table_lists(3);
    apply_step(table_lists, first, {0, 0});
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> bounds{12, 0};
    const std::vector<std::uint64_t> input_token_counts{1, 300 * page_size};
    const allocation_result_type failed = f.manager.allocate_blocks(ids, bounds, input_token_counts);
    REQUIRE(!failed.has_value());
    REQUIRE((ptrs(f.manager, 1, short_window_layout) == short_before));
    REQUIRE((ptrs(f.manager, 1, page_window_layout) == page_before));
    REQUIRE(f.released().empty());

    const block_manager::new_block_list second = step_window_request(f.manager, 1, a, 12, 1, 1, {1, 1});
    apply_step(table_lists, second, {1, 1});
    for (std::size_t position = 0; position < 3; position++) {
        REQUIRE((ptrs(f.manager, 1, window_fixture_layouts[position]) == table_lists[position]));
    }
    REQUIRE((f.released() == std::vector<block_key>{key(0, short_window_layout), key(0, page_window_layout)}));

    REQUIRE(passed_blocks(13, short_window, 1) == 0);
    REQUIRE(passed_blocks(13, page_window, 1) == 0);
    step_window_request(f.manager, 1, a, 13, 1, 1, {0, 0});
    REQUIRE(f.released().size() == 2);
}

task<void> drop_and_eviction_in_one_step(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    step_window_request(f.manager, 1, a, 0, 16, 16, {0, 0});
    const std::vector<std::int64_t> kv_before = ptrs(f.manager, 1, kv_layout);
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    REQUIRE(passed_blocks(16, short_window, 0) == 2);
    REQUIRE(passed_blocks(16, page_window, 0) == 2);
    const block_manager::new_block_list blocks = allocate_one(f.manager, 1, 16, 1);
    std::vector<std::int64_t> kept_kv = ptrs(f.manager, 1, kv_layout);
    kept_kv.erase(kept_kv.begin() + 1);
    std::vector<std::int64_t> kept_short = ptrs(f.manager, 1, short_window_layout);
    kept_short.erase(kept_short.begin(), kept_short.begin() + 3);
    std::vector<std::int64_t> kept_page = ptrs(f.manager, 1, page_window_layout);
    kept_page.erase(kept_page.begin(), kept_page.begin() + 2);
    const std::vector<std::vector<std::int64_t>> kept{kept_kv, kept_short, kept_page};
    const std::vector<std::uint32_t> dropped{2, 2};
    f.manager.complete_step({
        .request_id = 1,
        .lease = a,
        .completed_page_digests = {},
        .dropped_block_counts = dropped,
        .kept_block_ptrs = kept,
    });

    const std::vector<std::int64_t>& appended = blocks.appended_block_ptrs;
    REQUIRE(
        (ptrs(f.manager, 1, kv_layout) ==
         std::vector<std::int64_t>{kv_before[0], kv_before[2], kv_before[3], appended[0]})
    );
    REQUIRE((ptrs(f.manager, 1, short_window_layout) == std::vector<std::int64_t>{short_before[3], appended[1]}));
    REQUIRE((
        ptrs(f.manager, 1, page_window_layout) == std::vector<std::int64_t>{page_before[2], page_before[3], appended[2]}
    ));
    REQUIRE(
        (f.released() ==
         std::vector<block_key>{
             key(0, short_window_layout),
             key(1, short_window_layout),
             key(0, page_window_layout),
             key(1, page_window_layout),
             key(1, kv_layout),
             key(2, short_window_layout)
         })
    );
}

task<void> window_hot_pages_need_the_blocks_inside_the_window(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    std::vector<std::vector<block_key>> lists(3);
    for (std::uint64_t page = 0; page < 5; page++) {
        lists[0].push_back(key(page, kv_layout));
    }
    for (std::uint64_t page = 2; page < 5; page++) {
        lists[1].push_back(key(page, short_window_layout));
    }
    for (std::uint64_t page = 3; page < 5; page++) {
        lists[2].push_back(key(page, page_window_layout));
    }
    for (const std::vector<block_key>& list : lists) {
        for (const block_key& k : list) {
            const bool written = co_await write_stored_block(f.front, a, k, 0x30);
            REQUIRE(written);
        }
    }
    const add_result_type first = co_await f.manager.add_request(1, a, lists, 5 * page_size, {}, std::stop_token{});
    REQUIRE(first.has_value());
    const std::uint64_t reads_before = store_reads(f.front);
    const std::vector<std::int64_t> kv_list = ptrs(f.manager, 1, kv_layout);
    const std::vector<std::int64_t> short_list = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_list = ptrs(f.manager, 1, page_window_layout);

    const std::vector<digest> hot{page_digest(0), page_digest(1), page_digest(2), page_digest(3), page_digest(4)};
    const page_counts_type counts = co_await add_with_hot_pages(f.manager, 2, a, 3, hot);

    REQUIRE((counts == page_counts_type{0, 5}));
    REQUIRE(store_reads(f.front) == reads_before);
    f.manager.release_hot_pages(2, 5);
    REQUIRE((ptrs(f.manager, 2, kv_layout) == kv_list));
    REQUIRE((ptrs(f.manager, 2, short_window_layout) == std::vector<std::int64_t>{short_list[1], short_list[2]}));
    REQUIRE((ptrs(f.manager, 2, page_window_layout) == page_list));

    REQUIRE(passed_blocks(5 * page_size, short_window, 3) == 0);
    REQUIRE(passed_blocks(5 * page_size, page_window, 3) == 0);
    const block_manager::new_block_list next = step_window_request(f.manager, 2, a, 5 * page_size, 1, 1, {0, 0});
    REQUIRE((next.appended_pages == std::vector<std::uint64_t>{5, 5, 5}));
    REQUIRE(
        (ptrs(f.manager, 2, short_window_layout) ==
         std::vector<std::int64_t>{short_list[1], short_list[2], next.appended_block_ptrs[1]})
    );
}

}  // namespace

TEST_CASE("a request without a stored state has only its decode blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(request_without_state(f));
}

TEST_CASE("a request added with hot keys reads nothing from the store and shares the blocks of those keys") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(hot_keys_read_nothing(f));
}

TEST_CASE("a request added with keys that are not hot reads their blocks from the store, after which they are hot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(cold_keys_read_from_store(f));
}

TEST_CASE("a request added with a recurrent key gets the state block after its decode blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(recurrent_key_follows_decode_blocks(f));
}

TEST_CASE("add_request with a failing store returns the store error and leaves no request and no referenced block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(failing_read_leaves_no_request(f));
}

TEST_CASE("add_request that does not fit returns no_free_block and leaves no referenced block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(add_that_does_not_fit(f));
}

TEST_CASE("allocate_blocks appends one block per page layout for each new page and returns the blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(decode_blocks_append_page_blocks(f));
}

TEST_CASE(
    "the bound allocates the pages up to the page of its last input token, and a later call allocates only the "
    "missing pages"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(bound_allocates_up_to_its_last_page(f));
}

TEST_CASE("a call whose pages the request already has allocates no page block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(call_with_allocated_pages_allocates_no_page_block(f));
}

TEST_CASE("a step that can reach a page end gets one pending block per recurrent layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(page_end_gets_pending_blocks(f));
}

TEST_CASE(
    "a step in the middle of a page gets no pending block and leaves the recurrent size class unchanged, and the bound "
    "decides whether a step can reach a page end"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(bound_decides_pending_blocks(f));
}

TEST_CASE("the blocks of a page that a step completes get the keys of the page and are hot for another request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(completed_page_gets_keys(f));
}

TEST_CASE("the pending block of a completed page replaces the state block after the decode blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(pending_block_becomes_state_block(f));
}

TEST_CASE("a step without a completed page releases its pending block and keeps its appended blocks without keys") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(no_digest_releases_pending_block(f));
}

TEST_CASE("an allocation that does not fit returns no_free_block and gives no request a new block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(allocation_that_does_not_fit(f));
}

TEST_CASE(
    "two steps of one request allocated before the first completes complete in order and both pages get their keys"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(overlapping_steps_complete_in_order(f));
}

TEST_CASE("each of two overlapping steps keys or releases its own pending block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(overlapping_steps_key_or_release_their_own_pending_blocks(f));
}

TEST_CASE("store_blocks writes each keyed block once with its content") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(store_blocks_writes_each_block_once(f));
}

TEST_CASE("store_blocks writes only the keyed blocks after blocks given ahead, and remove_request releases them all") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(store_and_remove_after_blocks_ahead(f));
}

TEST_CASE("store_blocks with a failing store returns the store error and a later store_blocks writes the blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> layouts = manager_descriptors();
    memory_block_store back;
    default_block_store front(
        layouts,
        8 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    refusing_once_block_store refusing(front);
    block_manager manager(
        core::testing::device,
        layouts,
        manager_shape(),
        capacity_bytes(),
        refusing,
        gpu_stream(),
        single_attempt()
    );
    run(failed_store_is_written_later(manager, refusing, front));
}

TEST_CASE("remove_request releases every block, and the keyed blocks stay hot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(removed_request_releases_blocks(f));
}

TEST_CASE("two requests that complete the same page keep their own blocks with the key of the page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(same_page_in_two_requests(f));
}

TEST_CASE("kept blocks remove the other blocks from the front and the middle of each page list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(removal_from_front_and_middle(f));
}

TEST_CASE("a removed block keeps its key in the block cache and another request finds it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(removed_block_stays_hot(f));
}

TEST_CASE("a request without kept blocks keeps every block while another request of the step removes blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(request_without_kept_blocks_is_unchanged(f));
}

TEST_CASE("store_blocks after a removal writes only the remaining blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(store_blocks_after_removal(f));
}

TEST_CASE("a removal during store_blocks leaves every written remaining block stored") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> layouts = manager_descriptors();
    memory_block_store back;
    default_block_store front(
        layouts,
        8 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event gate;
    gated_block_store gated(front, gate);
    block_manager manager(
        core::testing::device,
        layouts,
        manager_shape(),
        capacity_bytes(),
        gated,
        gpu_stream(),
        single_attempt()
    );
    run(removal_during_store_blocks(manager, gated, front, gate));
}

TEST_CASE("a step after a removal appends after the shortened lists and completes the right entries") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(step_after_removal(f));
}

TEST_CASE("a sliding window list loses each block at the history position where the window passes its page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(window_lists_follow_history(f));
}

TEST_CASE("a sliding window list loses no block before the history passes the window") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(window_lists_keep_blocks_before_window(f));
}

TEST_CASE("a prefill chunk of the largest size fits the capacity of a sliding window list") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(prefill_chunk_fits_window_capacity(f));
}

TEST_CASE("a dropped block loses the reference of the request and its key in the lease, and another request finds it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(dropped_block_is_released_and_stays_hot(f));
}

TEST_CASE("the sliding window list of a stored state ends at its token count and drops its passed pages") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(stored_window_list_drops_its_first_pages(f));
}

TEST_CASE("a failed allocation leaves the sliding window lists, and the next step removes the passed blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(failed_allocation_leaves_window_lists(f));
}

TEST_CASE("complete_step removes the dropped sliding window blocks and the blocks that kept_block_ptrs leaves out") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(drop_and_eviction_in_one_step(f));
}

TEST_CASE("a request takes the hot pages up to the first page without a hot block, and reads none from the store") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    kv_fixture f;
    run(kv_hot_pages_end_at_first_page_without_hot_block(f));
}

TEST_CASE("a request with a recurrent layout can start only at the hot pages whose page-end block is hot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f(three_request_capacity_bytes());
    run(recurrent_page_end_blocks_decide_page_counts(f));
}

TEST_CASE("a request with a stored state takes the hot pages after the blocks of its stored state") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f(three_request_capacity_bytes());
    run(hot_pages_follow_stored_state(f));
}

TEST_CASE("release_hot_pages with 0 kept pages leaves the request with its decode blocks only") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f(three_request_capacity_bytes());
    run(release_of_every_hot_page(f));
}

TEST_CASE("store_blocks writes the blocks that a request took hot and that the manager has not written") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(hot_block_is_written_by_store_blocks(f));
}

TEST_CASE("store_blocks writes a block that a request took hot again when another lease wrote it before") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(hot_block_written_for_another_lease_is_written_again(f));
}

TEST_CASE("add_request with hot pages whose store read fails leaves no request and no referenced block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(failed_read_with_hot_pages_leaves_no_request(f));
}

TEST_CASE("add_request with hot pages whose cancellation is requested leaves no request and no referenced block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(cancelled_read_with_hot_pages_leaves_no_request(f));
}

TEST_CASE("add_request with hot pages that does not fit leaves no request and no referenced block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(failed_add_with_hot_pages_leaves_no_request(f));
}

TEST_CASE(
    "a request with sliding window layouts can start only where the cache has every window block that the next input "
    "token can attend"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(window_hot_pages_need_the_blocks_inside_the_window(f));
}

}  // namespace pulsarlm::testing
