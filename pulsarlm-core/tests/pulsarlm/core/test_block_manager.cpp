#include "pulsarlm/core/block_manager.hpp"

#include "pulsarlm/core/request_table.hpp"

#include "pulsarlm/block_store_fixtures.hpp"
#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/host_block_store.hpp"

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
using add_result_type = std::expected<void, std::variant<block_manager::allocation_error, io_error_type>>;
using grow_result_type = std::expected<void, block_manager::allocation_error>;
using store_result_type = std::expected<void, io_error_type>;
using digest_lists_type = std::vector<std::vector<digest>>;
using change_list_type = std::vector<block_manager::request_change>;
using lease_list_type = std::vector<std::reference_wrapper<const block_store::lease>>;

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
        .max_evicting_requests = 2,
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

change_list_type changes(const digest_lists_type& digests) {
    change_list_type result;
    for (const std::vector<digest>& page_digests : digests) {
        result.push_back(block_manager::request_change{.completed_page_digests = page_digests, .kept_block_ptrs = {}});
    }
    return result;
}

lease_list_type same_lease(const block_store::lease& lease, std::size_t requests) {
    return lease_list_type(requests, std::cref(lease));
}

block_manager::work_type completing(digest_lists_type digests) {
    return [digests = std::move(digests)](const block_manager::new_block_list&) -> task<change_list_type> {
        co_return changes(digests);
    };
}

block_manager::work_type
completing_and_recording(digest_lists_type digests, std::optional<block_manager::new_block_list>& seen) {
    return
        [digests = std::move(digests), &seen](const block_manager::new_block_list& blocks) -> task<change_list_type> {
            seen = blocks;
            co_return changes(digests);
        };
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
    host_block_store front;
    block_manager manager;

    manager_fixture()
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
          capacity_bytes(),
          front,
          gpu_stream(),
          single_attempt()
      ) {
        REQUIRE(check_block_descriptors(this->layouts));
        REQUIRE(core::testing::host_slab_bytes() >= core::testing::slab_bytes() / 2);
    }
};

task<void> add_empty(block_manager& manager, block_manager::request_id_type id, const block_store::lease& lease) {
    const std::vector<std::vector<block_key>> lists = no_keys();
    const add_result_type added = co_await manager.add_request(id, lease, lists, 0, std::stop_token{});
    REQUIRE(added.has_value());
}

task<void> grow_one(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    digest_lists_type digests
) {
    const std::vector<block_manager::request_id_type> ids{id};
    const lease_list_type leases = same_lease(lease, 1);
    const std::vector<std::uint64_t> history_positions{history_position};
    const std::vector<std::uint64_t> input_token_counts{input_token_count};
    const grow_result_type grown = co_await manager.grow_requests(
        ids,
        leases,
        history_positions,
        input_token_counts,
        completing(std::move(digests))
    );
    REQUIRE(grown.has_value());
}

task<void> request_without_state(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).empty());
        REQUIRE(f.manager.block_keys(1, layout).empty());
    }
    const std::vector<std::int64_t> step_blocks = ptrs(f.manager, 1, recurrent_layout);
    REQUIRE(step_blocks.size() == max_decode_tokens);
    REQUIRE(step_blocks[0] != 0);
    REQUIRE(step_blocks[1] != 0);
    REQUIRE(step_blocks[0] != step_blocks[1]);
    REQUIRE((keys(f.manager, 1, recurrent_layout) == std::vector<std::optional<block_key>>(max_decode_tokens)));
    REQUIRE(store_reads(f.front) == 0);
}

task<void> hot_keys_read_nothing(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await grow_one(f.manager, 1, a, 0, 4, {{page_digest(1)}});
    const core::block_cache::statistics_type before = f.manager.statistics();

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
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
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, std::stop_token{});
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
    const add_result_type second = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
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

task<void> recurrent_key_follows_step_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    const bool written = co_await write_stored_block(f.front, a, key(7, recurrent_layout), 0x71);
    REQUIRE(written);

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[2].push_back(key(7, recurrent_layout));
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, std::stop_token{});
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
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 4, std::stop_token{});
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
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 25 * page_size, std::stop_token{});
    REQUIRE(!added.has_value());
    REQUIRE(std::holds_alternative<block_manager::allocation_error>(added.error()));
    REQUIRE(
        std::get<block_manager::allocation_error>(added.error()).cause ==
        block_manager::allocation_error::cause_type::no_free_block
    );
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    REQUIRE(store_reads(f.front) == 0);
}

task<void> growth_appends_page_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);

    std::optional<block_manager::new_block_list> seen;
    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> history_positions{0, 0};
    const std::vector<std::uint64_t> input_token_counts{6, 3};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        completing_and_recording({{}, {}}, seen)
    );
    REQUIRE(grown.has_value());
    REQUIRE(seen.has_value());
    REQUIRE((seen->appended_request_indices == std::vector<std::uint32_t>{0, 0, 0, 0, 0, 0, 1, 1, 1}));
    REQUIRE((seen->appended_layout_indices == std::vector<std::uint32_t>{0, 1, 3, 0, 1, 3, 0, 1, 3}));
    REQUIRE((seen->appended_pages == std::vector<std::uint64_t>{0, 0, 0, 1, 1, 1, 0, 0, 0}));
    const std::vector<std::int64_t>& appended = seen->appended_block_ptrs;
    REQUIRE((ptrs(f.manager, 1, kv_layout) == std::vector<std::int64_t>{appended[0], appended[3]}));
    REQUIRE((ptrs(f.manager, 1, wide_kv_layout) == std::vector<std::int64_t>{appended[1], appended[4]}));
    REQUIRE((ptrs(f.manager, 1, hidden_layout) == std::vector<std::int64_t>{appended[2], appended[5]}));
    REQUIRE((ptrs(f.manager, 2, kv_layout) == std::vector<std::int64_t>{appended[6]}));
    REQUIRE((ptrs(f.manager, 2, wide_kv_layout) == std::vector<std::int64_t>{appended[7]}));
    REQUIRE((ptrs(f.manager, 2, hidden_layout) == std::vector<std::int64_t>{appended[8]}));
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>(2)));
    }

    std::optional<block_manager::new_block_list> second_seen;
    const std::vector<block_manager::request_id_type> second_ids{2};
    const std::vector<std::uint64_t> second_history_positions{3};
    const std::vector<std::uint64_t> second_input_token_counts{1};
    const grow_result_type second = co_await f.manager.grow_requests(
        second_ids,
        same_lease(a, second_ids.size()),
        second_history_positions,
        second_input_token_counts,
        completing_and_recording({{}}, second_seen)
    );
    REQUIRE(second.has_value());
    REQUIRE(second_seen.has_value());
    REQUIRE(second_seen->appended_block_ptrs.empty());
    REQUIRE(second_seen->appended_request_indices.empty());
    REQUIRE((ptrs(f.manager, 2, kv_layout) == std::vector<std::int64_t>{appended[6]}));
}

task<void> page_end_gets_pending_blocks(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);

    std::optional<block_manager::new_block_list> seen;
    std::vector<std::int64_t> recurrent_list_during_work;
    block_manager& manager = f.manager;
    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> history_positions{0, 0};
    const std::vector<std::uint64_t> input_token_counts{3, 4};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        [&seen,
         &recurrent_list_during_work,
         &manager](const block_manager::new_block_list& blocks) -> task<change_list_type> {
            seen = blocks;
            recurrent_list_during_work = ptrs(manager, 2, recurrent_layout);
            co_return changes({{}, {}});
        }
    );
    REQUIRE(grown.has_value());
    REQUIRE(seen.has_value());
    REQUIRE((seen->pending_request_indices == std::vector<std::uint32_t>{1}));
    REQUIRE((seen->pending_layout_indices == std::vector<std::uint32_t>{2}));
    REQUIRE(seen->pending_block_ptrs.size() == 1);
    REQUIRE(seen->pending_block_ptrs[0] != 0);
    REQUIRE(recurrent_list_during_work.size() == max_decode_tokens);
    REQUIRE(recurrent_list_during_work[0] != seen->pending_block_ptrs[0]);
    REQUIRE(recurrent_list_during_work[1] != seen->pending_block_ptrs[0]);
}

task<void> completed_page_gets_keys(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await grow_one(f.manager, 1, a, 0, 4, {{page_digest(1)}});
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>{key(1, layout)}));
    }

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
    REQUIRE(added.has_value());
    REQUIRE(store_reads(f.front) == 0);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE((ptrs(f.manager, 2, layout) == ptrs(f.manager, 1, layout)));
    }
}

task<void> pending_block_becomes_state_block(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::vector<std::int64_t> step_blocks = ptrs(f.manager, 1, recurrent_layout);

    std::optional<block_manager::new_block_list> first_seen;
    const std::vector<block_manager::request_id_type> ids{1};
    const std::vector<std::uint64_t> first_history_positions{0};
    const std::vector<std::uint64_t> first_input_token_counts{4};
    const grow_result_type first = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        first_history_positions,
        first_input_token_counts,
        completing_and_recording({{page_digest(1)}}, first_seen)
    );
    REQUIRE(first.has_value());
    const std::int64_t first_pending = first_seen->pending_block_ptrs.at(0);
    REQUIRE((
        ptrs(f.manager, 1, recurrent_layout) == std::vector<std::int64_t>{step_blocks[0], step_blocks[1], first_pending}
    ));
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(1, recurrent_layout));

    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;
    std::optional<block_manager::new_block_list> second_seen;
    const std::vector<std::uint64_t> second_history_positions{4};
    const std::vector<std::uint64_t> second_input_token_counts{4};
    const grow_result_type second = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        second_history_positions,
        second_input_token_counts,
        completing_and_recording({{page_digest(2)}}, second_seen)
    );
    REQUIRE(second.has_value());
    const std::int64_t second_pending = second_seen->pending_block_ptrs.at(0);
    REQUIRE(second_pending != first_pending);
    REQUIRE(
        (ptrs(f.manager, 1, recurrent_layout) ==
         std::vector<std::int64_t>{step_blocks[0], step_blocks[1], second_pending})
    );
    const std::vector<std::optional<block_key>> expected{std::nullopt, std::nullopt, key(2, recurrent_layout)};
    REQUIRE((keys(f.manager, 1, recurrent_layout) == expected));
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size());
}

task<void> no_digest_releases_pending_block(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::size_t referenced_during_work = 0;
    block_manager& manager = f.manager;
    const std::vector<block_manager::request_id_type> ids{1};
    const std::vector<std::uint64_t> history_positions{0};
    const std::vector<std::uint64_t> input_token_counts{4};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        [&referenced_during_work, &manager](const block_manager::new_block_list&) -> task<change_list_type> {
            referenced_during_work = manager.statistics().referenced_blocks;
            co_return changes({{}});
        }
    );
    REQUIRE(grown.has_value());
    REQUIRE(referenced_during_work == referenced_before + page_layouts.size() + 1);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + page_layouts.size());
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).size() == 1);
        REQUIRE((keys(f.manager, 1, layout) == std::vector<std::optional<block_key>>(1)));
    }
    REQUIRE(f.manager.block_ptrs(1, recurrent_layout).size() == max_decode_tokens);
}

task<void> growth_that_does_not_fit(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await add_empty(f.manager, 2, a);
    const std::vector<std::int64_t> first_step_blocks = ptrs(f.manager, 1, recurrent_layout);
    const std::vector<std::int64_t> second_step_blocks = ptrs(f.manager, 2, recurrent_layout);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    bool work_ran = false;
    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> history_positions{0, 0};
    const std::vector<std::uint64_t> input_token_counts{4, 25 * page_size};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        [&work_ran](const block_manager::new_block_list&) -> task<change_list_type> {
            work_ran = true;
            co_return changes({{}, {}});
        }
    );
    REQUIRE(!grown.has_value());
    REQUIRE(grown.error().cause == block_manager::allocation_error::cause_type::no_free_block);
    REQUIRE(!work_ran);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);
    for (const std::uint32_t layout : page_layouts) {
        REQUIRE(f.manager.block_ptrs(1, layout).empty());
        REQUIRE(f.manager.block_ptrs(2, layout).empty());
    }
    REQUIRE((ptrs(f.manager, 1, recurrent_layout) == first_step_blocks));
    REQUIRE((ptrs(f.manager, 2, recurrent_layout) == second_step_blocks));

    std::optional<block_manager::new_block_list> seen;
    const std::vector<block_manager::request_id_type> later_ids{1};
    const std::vector<std::uint64_t> later_history_positions{0};
    const std::vector<std::uint64_t> later_input_token_counts{4};
    const grow_result_type later = co_await f.manager.grow_requests(
        later_ids,
        same_lease(a, later_ids.size()),
        later_history_positions,
        later_input_token_counts,
        completing_and_recording({{}}, seen)
    );
    REQUIRE(later.has_value());
    REQUIRE((seen->appended_pages == std::vector<std::uint64_t>{0, 0, 0}));
}

task<void> overlapping_growths_settle_in_order(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);

    event first_release;
    event second_release;
    std::optional<block_manager::new_block_list> first_seen;
    std::optional<block_manager::new_block_list> second_seen;
    const std::vector<block_manager::request_id_type> ids{1};
    const std::vector<std::uint64_t> first_history_positions{0};
    const std::vector<std::uint64_t> second_history_positions{4};
    const std::vector<std::uint64_t> input_token_counts{4};
    const lease_list_type leases = same_lease(a, 1);

    shared_task<grow_result_type> first = event_loop::current()->spawn(f.manager.grow_requests(
        ids,
        leases,
        first_history_positions,
        input_token_counts,
        [&first_release, &first_seen](const block_manager::new_block_list& blocks) -> task<change_list_type> {
            first_seen = blocks;
            co_await first_release;
            co_return changes({{page_digest(1)}});
        }
    ));
    co_await yield();
    shared_task<grow_result_type> second = event_loop::current()->spawn(f.manager.grow_requests(
        ids,
        leases,
        second_history_positions,
        input_token_counts,
        [&second_release, &second_seen](const block_manager::new_block_list& blocks) -> task<change_list_type> {
            second_seen = blocks;
            co_await second_release;
            co_return changes({{page_digest(2)}});
        }
    ));
    co_await yield();

    REQUIRE(first_seen.has_value());
    REQUIRE(second_seen.has_value());
    REQUIRE((first_seen->appended_pages == std::vector<std::uint64_t>{0, 0, 0}));
    REQUIRE((second_seen->appended_pages == std::vector<std::uint64_t>{1, 1, 1}));
    REQUIRE(first_seen->pending_block_ptrs.size() == 1);
    REQUIRE(second_seen->pending_block_ptrs.size() == 1);

    first_release.set();
    const grow_result_type first_result = co_await first;
    REQUIRE(first_result.has_value());
    second_release.set();
    const grow_result_type second_result = co_await second;
    REQUIRE(second_result.has_value());

    for (const std::uint32_t layout : page_layouts) {
        const std::vector<std::optional<block_key>> expected{key(1, layout), key(2, layout)};
        REQUIRE((keys(f.manager, 1, layout) == expected));
    }
    REQUIRE(ptrs(f.manager, 1, recurrent_layout).size() == max_decode_tokens + 1);
    REQUIRE(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens] == second_seen->pending_block_ptrs[0]);
    REQUIRE(keys(f.manager, 1, recurrent_layout)[max_decode_tokens] == key(2, recurrent_layout));
}

task<void> fill_new_blocks(const block_manager::new_block_list& blocks, const std::vector<block_descriptor>& layouts) {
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
    co_return;
}

block_manager::work_type
filling_and_completing(const std::vector<block_descriptor>& layouts, digest_lists_type digests) {
    return [&layouts,
            digests = std::move(digests)](const block_manager::new_block_list& blocks) -> task<change_list_type> {
        co_await fill_new_blocks(blocks, layouts);
        co_return changes(digests);
    };
}

task<void> store_blocks_writes_each_block_once(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::vector<block_manager::request_id_type> ids{1};
    const std::vector<std::uint64_t> history_positions{0};
    const std::vector<std::uint64_t> input_token_counts{6};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        filling_and_completing(f.layouts, {{page_digest(1)}})
    );
    REQUIRE(grown.has_value());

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

task<void> failed_store_is_written_later(block_manager& manager, block_store& store, const block_store& front) {
    const block_store::lease a = store.open_lease();
    co_await add_empty(manager, 1, a);
    co_await grow_one(manager, 1, a, 0, 4, {{page_digest(1)}});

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
    co_await grow_one(f.manager, 1, a, 0, 4, {{page_digest(1)}});
    std::vector<std::vector<std::int64_t>> page_ptrs;
    for (const std::uint32_t layout : page_layouts) {
        page_ptrs.push_back(ptrs(f.manager, 1, layout));
    }
    const std::int64_t state_ptr = ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens];

    f.manager.remove_request(1);
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before);

    const std::vector<std::vector<block_key>> lists = page_keys(1);
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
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

    std::optional<block_manager::new_block_list> first_seen;
    std::optional<block_manager::new_block_list> second_seen;
    const std::vector<block_manager::request_id_type> first_ids{1};
    const std::vector<block_manager::request_id_type> second_ids{2};
    const std::vector<std::uint64_t> history_positions{0};
    const std::vector<std::uint64_t> input_token_counts{4};
    const grow_result_type first = co_await f.manager.grow_requests(
        first_ids,
        same_lease(a, first_ids.size()),
        history_positions,
        input_token_counts,
        completing_and_recording({{page_digest(1)}}, first_seen)
    );
    REQUIRE(first.has_value());
    const grow_result_type second = co_await f.manager.grow_requests(
        second_ids,
        same_lease(a, second_ids.size()),
        history_positions,
        input_token_counts,
        completing_and_recording({{page_digest(1)}}, second_seen)
    );
    REQUIRE(second.has_value());

    for (std::size_t i = 0; i < page_layouts.size(); i++) {
        REQUIRE((ptrs(f.manager, 1, page_layouts[i]) == std::vector<std::int64_t>{first_seen->appended_block_ptrs[i]}));
        REQUIRE(
            (ptrs(f.manager, 2, page_layouts[i]) == std::vector<std::int64_t>{second_seen->appended_block_ptrs[i]})
        );
        const std::vector<std::optional<block_key>> expected{key(1, page_layouts[i])};
        REQUIRE((keys(f.manager, 1, page_layouts[i]) == expected));
        REQUIRE((keys(f.manager, 2, page_layouts[i]) == expected));
    }
    REQUIRE(ptrs(f.manager, 1, recurrent_layout)[max_decode_tokens] == first_seen->pending_block_ptrs[0]);
    REQUIRE(ptrs(f.manager, 2, recurrent_layout)[max_decode_tokens] == second_seen->pending_block_ptrs[0]);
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

const removed_indices_type no_removal{};

std::vector<std::vector<std::int64_t>> list_ptrs(const block_manager& manager, block_manager::request_id_type id) {
    std::vector<std::vector<std::int64_t>> lists;
    for (const std::uint32_t layout : all_layouts) {
        lists.push_back(ptrs(manager, id, layout));
    }
    return lists;
}

/*!
 * @return The kept blocks of the request without the entries of removed_indices. The list of the recurrent state
 * layout is empty.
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
 * @brief A work that completes the pages of digests and removes the entries of removed_indices from the lists of
 * each request, at the time when work runs. A request with no_removal has no kept blocks.
 */
block_manager::work_type removing(
    const block_manager& manager,
    std::vector<block_manager::request_id_type> ids,
    digest_lists_type digests,
    std::vector<removed_indices_type> removed_indices,
    std::optional<block_manager::new_block_list>& seen
) {
    return [&manager,
            ids = std::move(ids),
            digests = std::move(digests),
            removed_indices = std::move(removed_indices),
            &seen](const block_manager::new_block_list& blocks) -> task<change_list_type> {
        seen = blocks;
        change_list_type result = changes(digests);
        for (std::size_t i = 0; i < ids.size(); i++) {
            if (!removed_indices[i].empty()) {
                result[i].kept_block_ptrs = kept_blocks(manager, ids[i], removed_indices[i]);
            }
        }
        co_return result;
    };
}

task<void> grow_and_remove(
    block_manager& manager,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    digest_lists_type digests,
    removed_indices_type removed_indices,
    std::optional<block_manager::new_block_list>& seen
) {
    const std::vector<block_manager::request_id_type> ids{1};
    const lease_list_type leases = same_lease(lease, 1);
    const std::vector<std::uint64_t> history_positions{history_position};
    const std::vector<std::uint64_t> input_token_counts{input_token_count};
    const grow_result_type grown = co_await manager.grow_requests(
        ids,
        leases,
        history_positions,
        input_token_counts,
        removing(manager, ids, std::move(digests), {std::move(removed_indices)}, seen)
    );
    REQUIRE(grown.has_value());
}

const digest_lists_type four_pages{{page_digest(1), page_digest(2), page_digest(3), page_digest(4)}};

task<void> removal_from_front_and_middle(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await grow_one(f.manager, 1, a, 0, 16, four_pages);
    const std::vector<std::vector<std::int64_t>> before = list_ptrs(f.manager, 1);
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::optional<block_manager::new_block_list> seen;
    co_await grow_and_remove(f.manager, a, 16, 1, {{}}, {{0, 2}, {1}, {}, {0, 2}}, seen);

    const std::vector<std::int64_t>& appended = seen->appended_block_ptrs;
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
        (f.released_keys ==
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
    co_await grow_one(f.manager, 1, a, 0, 16, four_pages);
    const std::int64_t removed = ptrs(f.manager, 1, kv_layout)[0];

    std::optional<block_manager::new_block_list> seen;
    co_await grow_and_remove(f.manager, a, 16, 0, {{}}, {{0}, {}, {}, {}}, seen);
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, kv_layout), removed));
    const core::block_cache::statistics_type before = f.manager.statistics();

    std::vector<std::vector<block_key>> lists = no_keys();
    lists[0].push_back(key(1, kv_layout));
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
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
    co_await grow_one(f.manager, 1, a, 0, 8, {{page_digest(1), page_digest(2)}});
    const std::vector<block_manager::request_id_type> second_ids{2};
    const lease_list_type second_leases = same_lease(b, 1);
    const std::vector<std::uint64_t> second_history_positions{0};
    const std::vector<std::uint64_t> second_input_token_counts{8};
    const grow_result_type second_grown = co_await f.manager.grow_requests(
        second_ids,
        second_leases,
        second_history_positions,
        second_input_token_counts,
        completing({{page_digest(11), page_digest(12)}})
    );
    REQUIRE(second_grown.has_value());
    const std::vector<std::vector<std::int64_t>> second_before = list_ptrs(f.manager, 2);

    std::optional<block_manager::new_block_list> seen;
    const std::vector<block_manager::request_id_type> ids{1, 2};
    const lease_list_type leases{std::cref(a), std::cref(b)};
    const std::vector<std::uint64_t> history_positions{8, 8};
    const std::vector<std::uint64_t> input_token_counts{1, 1};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        leases,
        history_positions,
        input_token_counts,
        removing(f.manager, ids, {{}, {}}, {{{0}, {0}, {}, {0}}, no_removal}, seen)
    );
    REQUIRE(grown.has_value());

    REQUIRE((seen->appended_request_indices == std::vector<std::uint32_t>{0, 0, 0, 1, 1, 1}));
    const std::vector<std::int64_t>& appended = seen->appended_block_ptrs;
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
    REQUIRE(
        (f.released_keys == std::vector<block_key>{key(1, kv_layout), key(1, wide_kv_layout), key(1, hidden_layout)})
    );
}

task<void> store_blocks_after_removal(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    const std::vector<block_manager::request_id_type> ids{1};
    const lease_list_type leases = same_lease(a, 1);
    const std::vector<std::uint64_t> history_positions{0};
    const std::vector<std::uint64_t> input_token_counts{16};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        leases,
        history_positions,
        input_token_counts,
        filling_and_completing(f.layouts, four_pages)
    );
    REQUIRE(grown.has_value());

    std::optional<block_manager::new_block_list> seen;
    co_await grow_and_remove(f.manager, a, 16, 0, {{}}, {{0, 1}, {}, {}, {3}}, seen);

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
    co_await grow_one(manager, 1, a, 0, 16, four_pages);

    const std::uint64_t writes_before = front.statistics().block_writes;
    shared_task<store_result_type> storing = event_loop::current()->spawn(
        manager.store_blocks(1, a, std::stop_token{})
    );
    co_await yield();
    std::optional<block_manager::new_block_list> seen;
    co_await grow_and_remove(manager, a, 16, 0, {{}}, {{0, 1}, {0}, {}, {}}, seen);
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

task<void> growth_after_removal(manager_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty(f.manager, 1, a);
    co_await grow_one(f.manager, 1, a, 0, 16, four_pages);
    const std::vector<std::vector<std::int64_t>> before = list_ptrs(f.manager, 1);

    std::optional<block_manager::new_block_list> first_seen;
    co_await grow_and_remove(f.manager, a, 16, 1, {{}}, {{0, 2}, {}, {}, {0, 2}}, first_seen);
    std::optional<block_manager::new_block_list> second_seen;
    co_await grow_and_remove(f.manager, a, 17, 7, {{page_digest(5), page_digest(6)}}, no_removal, second_seen);

    REQUIRE((second_seen->appended_pages == std::vector<std::uint64_t>{5, 5, 5}));
    REQUIRE(
        (ptrs(f.manager, 1, kv_layout) ==
         std::vector<std::int64_t>{
             before[0][1],
             before[0][3],
             first_seen->appended_block_ptrs[0],
             second_seen->appended_block_ptrs[0]
         })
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
        sliding_window_block_descriptor{.bytes = bytes, .layout_id = short_window_layout, .window = short_window},
        sliding_window_block_descriptor{.bytes = bytes, .layout_id = page_window_layout, .window = page_window},
    };
}

/*!
 * @brief The first page of a sliding window list after a growth at history_position, which is the first page that
 * ends after history_position minus window.
 */
std::uint64_t first_window_page(std::uint64_t history_position, std::size_t window) {
    std::uint64_t page = 0;
    while ((page + 1) * page_size + window <= history_position) {
        page++;
    }
    return page;
}

class window_fixture {
  public:
    std::vector<block_descriptor> layouts;
    std::vector<block_key> released_keys;
    memory_block_store back;
    host_block_store front;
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
};

task<void>
add_empty_window_request(block_manager& manager, block_manager::request_id_type id, const block_store::lease& lease) {
    const std::vector<std::vector<block_key>> lists(3);
    const add_result_type added = co_await manager.add_request(id, lease, lists, 0, std::stop_token{});
    REQUIRE(added.has_value());
}

/*!
 * @brief The digests of the pages that a growth at history_position completes when the request keeps kept_tokens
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

task<grow_result_type> grow_window_request(
    block_manager& manager,
    block_manager::request_id_type id,
    const block_store::lease& lease,
    std::uint64_t history_position,
    std::uint64_t input_token_count,
    std::uint64_t kept_tokens,
    std::optional<block_manager::new_block_list>& seen
) {
    const std::vector<block_manager::request_id_type> ids{id};
    const lease_list_type leases = same_lease(lease, 1);
    const std::vector<std::uint64_t> history_positions{history_position};
    const std::vector<std::uint64_t> input_token_counts{input_token_count};
    co_return co_await manager.grow_requests(
        ids,
        leases,
        history_positions,
        input_token_counts,
        completing_and_recording({completed_digests(history_position, kept_tokens)}, seen)
    );
}

/*!
 * @brief The blocks of a request in the lists of the request table, which change only by the dropped block counts and
 * the appended blocks that work receives.
 */
using table_lists_type = std::vector<std::vector<std::int64_t>>;

void apply_new_blocks(table_lists_type& table_lists, const block_manager::new_block_list& blocks) {
    std::size_t window = 0;
    for (std::size_t position = 0; position < table_lists.size(); position++) {
        if (!std::holds_alternative<sliding_window_block_descriptor>(window_descriptors()[position])) {
            continue;
        }
        const auto dropped = static_cast<std::ptrdiff_t>(blocks.dropped_block_counts[window]);
        table_lists[position].erase(table_lists[position].begin(), table_lists[position].begin() + dropped);
        window++;
    }
    for (std::size_t i = 0; i < blocks.appended_block_ptrs.size(); i++) {
        table_lists[blocks.appended_layout_indices[i]].push_back(blocks.appended_block_ptrs[i]);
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
        std::optional<block_manager::new_block_list> seen;
        const grow_result_type grown = co_await grow_window_request(f.manager, 1, a, h, max_decode_tokens, 1, seen);
        REQUIRE(grown.has_value());
        for (std::size_t i = 0; i < seen->appended_block_ptrs.size(); i++) {
            page_blocks[seen->appended_layout_indices[i]][seen->appended_pages[i]] = seen->appended_block_ptrs[i];
        }
        allocated_pages = (h + max_decode_tokens + page_size - 1) / page_size;

        const std::uint64_t short_dropped = first_window_page(h, short_window) -
            (h == 0 ? 0 : first_window_page(h - 1, short_window));
        const std::uint64_t page_dropped = first_window_page(h, page_window) -
            (h == 0 ? 0 : first_window_page(h - 1, page_window));
        REQUIRE(
            (seen->dropped_block_counts ==
             std::vector<std::uint32_t>{
                 static_cast<std::uint32_t>(short_dropped),
                 static_cast<std::uint32_t>(page_dropped)
             })
        );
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
    std::optional<block_manager::new_block_list> first_seen;
    const grow_result_type first = co_await grow_window_request(f.manager, 1, a, 0, 5, 5, first_seen);
    REQUIRE(first.has_value());
    REQUIRE((first_seen->dropped_block_counts == std::vector<std::uint32_t>{0, 0}));

    std::optional<block_manager::new_block_list> second_seen;
    const grow_result_type second = co_await grow_window_request(f.manager, 1, a, 5, 1, 1, second_seen);
    REQUIRE(second.has_value());
    REQUIRE((second_seen->dropped_block_counts == std::vector<std::uint32_t>{0, 0}));
    REQUIRE(ptrs(f.manager, 1, short_window_layout).size() == 2);
    REQUIRE(ptrs(f.manager, 1, page_window_layout).size() == 2);
    REQUIRE(f.released_keys.empty());
}

task<void> prefill_chunk_fits_window_capacity(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    const engine_shape shape = manager_shape();
    std::optional<block_manager::new_block_list> first_seen;
    const grow_result_type first = co_await grow_window_request(f.manager, 1, a, 0, 9, 9, first_seen);
    REQUIRE(first.has_value());

    std::optional<block_manager::new_block_list> second_seen;
    const grow_result_type second = co_await grow_window_request(
        f.manager,
        1,
        a,
        9,
        shape.max_prefill_tokens,
        shape.max_prefill_tokens,
        second_seen
    );
    REQUIRE(second.has_value());
    REQUIRE((second_seen->dropped_block_counts == std::vector<std::uint32_t>{0, 0}));
    REQUIRE(ptrs(f.manager, 1, short_window_layout).size() == core::layout_block_capacity(f.layouts[1], shape));
    REQUIRE(ptrs(f.manager, 1, page_window_layout).size() <= core::layout_block_capacity(f.layouts[2], shape));
    REQUIRE(core::layout_block_capacity(f.layouts[1], shape) == 19);
}

task<void> dropped_block_is_released_and_stays_hot(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    std::optional<block_manager::new_block_list> first_seen;
    const grow_result_type first = co_await grow_window_request(f.manager, 1, a, 0, 12, 12, first_seen);
    REQUIRE(first.has_value());
    const std::int64_t short_page_0 = ptrs(f.manager, 1, short_window_layout)[0];
    const std::int64_t page_window_page_0 = ptrs(f.manager, 1, page_window_layout)[0];
    const std::size_t referenced_before = f.manager.statistics().referenced_blocks;

    std::optional<block_manager::new_block_list> second_seen;
    const grow_result_type second = co_await grow_window_request(f.manager, 1, a, 12, 1, 1, second_seen);
    REQUIRE(second.has_value());
    REQUIRE((second_seen->dropped_block_counts == std::vector<std::uint32_t>{1, 1}));
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, short_window_layout), short_page_0));
    REQUIRE(!std::ranges::contains(ptrs(f.manager, 1, page_window_layout), page_window_page_0));
    REQUIRE((f.released_keys == std::vector<block_key>{key(0, short_window_layout), key(0, page_window_layout)}));
    REQUIRE(f.manager.statistics().referenced_blocks == referenced_before + 3 - 2);

    std::vector<std::vector<block_key>> lists(3);
    lists[1].push_back(key(0, short_window_layout));
    const add_result_type added = co_await f.manager.add_request(2, a, lists, 4, std::stop_token{});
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
    const add_result_type added = co_await f.manager.add_request(1, a, lists, 5 * page_size, std::stop_token{});
    REQUIRE(added.has_value());
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    std::optional<block_manager::new_block_list> seen;
    const grow_result_type grown = co_await grow_window_request(f.manager, 1, a, 5 * page_size, 1, 1, seen);
    REQUIRE(grown.has_value());
    REQUIRE((seen->dropped_block_counts == std::vector<std::uint32_t>{1, 0}));
    REQUIRE((seen->appended_pages == std::vector<std::uint64_t>{5, 5, 5}));
    REQUIRE((f.released_keys == std::vector<block_key>{key(2, short_window_layout)}));
    REQUIRE(
        (ptrs(f.manager, 1, short_window_layout) ==
         std::vector<std::int64_t>{short_before[1], short_before[2], seen->appended_block_ptrs[1]})
    );
    REQUIRE(
        (ptrs(f.manager, 1, page_window_layout) ==
         std::vector<std::int64_t>{page_before[0], page_before[1], seen->appended_block_ptrs[2]})
    );
}

task<void> drops_of_failed_growth_reach_next_growth(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    co_await add_empty_window_request(f.manager, 2, a);
    std::optional<block_manager::new_block_list> first_seen;
    const grow_result_type first = co_await grow_window_request(f.manager, 1, a, 0, 12, 12, first_seen);
    REQUIRE(first.has_value());
    table_lists_type table_lists(3);
    apply_new_blocks(table_lists, *first_seen);
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    bool work_ran = false;
    const std::vector<block_manager::request_id_type> ids{1, 2};
    const std::vector<std::uint64_t> history_positions{12, 0};
    const std::vector<std::uint64_t> input_token_counts{1, 300 * page_size};
    const grow_result_type failed = co_await f.manager.grow_requests(
        ids,
        same_lease(a, ids.size()),
        history_positions,
        input_token_counts,
        [&work_ran](const block_manager::new_block_list&) -> task<change_list_type> {
            work_ran = true;
            co_return changes({{}, {}});
        }
    );
    REQUIRE(!failed.has_value());
    REQUIRE(!work_ran);
    REQUIRE((ptrs(f.manager, 1, short_window_layout) == std::vector<std::int64_t>{short_before[1], short_before[2]}));
    REQUIRE((ptrs(f.manager, 1, page_window_layout) == std::vector<std::int64_t>{page_before[1], page_before[2]}));
    REQUIRE((f.released_keys == std::vector<block_key>{key(0, short_window_layout), key(0, page_window_layout)}));

    std::optional<block_manager::new_block_list> seen;
    const grow_result_type grown = co_await grow_window_request(f.manager, 1, a, 12, 1, 1, seen);
    REQUIRE(grown.has_value());
    REQUIRE((seen->dropped_block_counts == std::vector<std::uint32_t>{1, 1}));
    apply_new_blocks(table_lists, *seen);
    for (std::size_t position = 0; position < 3; position++) {
        REQUIRE((ptrs(f.manager, 1, window_fixture_layouts[position]) == table_lists[position]));
    }

    std::optional<block_manager::new_block_list> later_seen;
    const grow_result_type later = co_await grow_window_request(f.manager, 1, a, 13, 1, 1, later_seen);
    REQUIRE(later.has_value());
    REQUIRE((later_seen->dropped_block_counts == std::vector<std::uint32_t>{0, 0}));
    REQUIRE(f.released_keys.size() == 2);
}

task<void> drop_and_eviction_in_one_growth(window_fixture& f) {
    const block_store::lease a = f.front.open_lease();
    co_await add_empty_window_request(f.manager, 1, a);
    std::optional<block_manager::new_block_list> first_seen;
    const grow_result_type first = co_await grow_window_request(f.manager, 1, a, 0, 16, 16, first_seen);
    REQUIRE(first.has_value());
    const std::vector<std::int64_t> kv_before = ptrs(f.manager, 1, kv_layout);
    const std::vector<std::int64_t> short_before = ptrs(f.manager, 1, short_window_layout);
    const std::vector<std::int64_t> page_before = ptrs(f.manager, 1, page_window_layout);

    std::optional<block_manager::new_block_list> seen;
    block_manager& manager = f.manager;
    const std::vector<block_manager::request_id_type> ids{1};
    const std::vector<std::uint64_t> history_positions{16};
    const std::vector<std::uint64_t> input_token_counts{1};
    const grow_result_type grown = co_await f.manager.grow_requests(
        ids,
        same_lease(a, 1),
        history_positions,
        input_token_counts,
        [&seen, &manager](const block_manager::new_block_list& blocks) -> task<change_list_type> {
            seen = blocks;
            std::vector<std::int64_t> kept_kv = ptrs(manager, 1, kv_layout);
            kept_kv.erase(kept_kv.begin() + 1);
            std::vector<std::int64_t> kept_short = ptrs(manager, 1, short_window_layout);
            kept_short.erase(kept_short.begin());
            change_list_type result = changes({{}});
            result[0].kept_block_ptrs = {kept_kv, kept_short, ptrs(manager, 1, page_window_layout)};
            co_return result;
        }
    );
    REQUIRE(grown.has_value());
    REQUIRE((seen->dropped_block_counts == std::vector<std::uint32_t>{2, 2}));
    const std::vector<std::int64_t>& appended = seen->appended_block_ptrs;
    REQUIRE(
        (ptrs(f.manager, 1, kv_layout) ==
         std::vector<std::int64_t>{kv_before[0], kv_before[2], kv_before[3], appended[0]})
    );
    REQUIRE((ptrs(f.manager, 1, short_window_layout) == std::vector<std::int64_t>{short_before[3], appended[1]}));
    REQUIRE((
        ptrs(f.manager, 1, page_window_layout) == std::vector<std::int64_t>{page_before[2], page_before[3], appended[2]}
    ));
    REQUIRE(
        (f.released_keys ==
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

}  // namespace

TEST_CASE("a request without a stored state has only its step blocks") {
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

TEST_CASE("a request added with a recurrent key gets the state block after its step blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(recurrent_key_follows_step_blocks(f));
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

TEST_CASE("grow_requests appends one block per page layout for each new page and gives the blocks to work") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(growth_appends_page_blocks(f));
}

TEST_CASE("a growth that can reach a page end gives work one pending block per recurrent layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(page_end_gets_pending_blocks(f));
}

TEST_CASE("the blocks of a page that work completes get the keys of the page and are hot for another request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(completed_page_gets_keys(f));
}

TEST_CASE("the pending block of a completed page replaces the state block after the step blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(pending_block_becomes_state_block(f));
}

TEST_CASE("a growth without a completed page releases its pending block and keeps its appended blocks without keys") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(no_digest_releases_pending_block(f));
}

TEST_CASE("a growth that does not fit returns no_free_block, does not run work and changes no request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(growth_that_does_not_fit(f));
}

TEST_CASE("two open growths of one request settle in order and both pages get their keys") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(overlapping_growths_settle_in_order(f));
}

TEST_CASE("store_blocks writes each keyed block once with its content") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(store_blocks_writes_each_block_once(f));
}

TEST_CASE("store_blocks with a failing store returns the store error and a later store_blocks writes the blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> layouts = manager_descriptors();
    memory_block_store back;
    host_block_store front(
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

TEST_CASE("a request without kept blocks keeps every block while another request of the growth removes blocks") {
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
    host_block_store front(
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

TEST_CASE("a growth after a removal appends after the shortened lists and completes the right entries") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    manager_fixture f;
    run(growth_after_removal(f));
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

TEST_CASE("the drops of a failed growth reach the next growth of the request") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(drops_of_failed_growth_reach_next_growth(f));
}

TEST_CASE("a growth drops sliding window blocks before work and removes the blocks that kept_block_ptrs leaves out") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    window_fixture f;
    run(drop_and_eviction_in_one_growth(f));
}

}  // namespace pulsarlm::testing
