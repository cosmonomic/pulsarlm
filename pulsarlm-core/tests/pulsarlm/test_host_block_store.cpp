#include "pulsarlm/host_block_store.hpp"

#include "pulsarlm/block_store_fixtures.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::testing {

task<void> lease_on_empty_store(host_block_store& front, memory_block_store&) {
    const std::vector<digest> a_digests{page_digest(1), page_digest(2)};
    block_store::lease a = co_await front.open_lease(a_digests);
    REQUIRE(!a.head_position.has_value());
    REQUIRE(a.record.empty());
    REQUIRE(a.block_keys.empty());

    block_store::lease b = co_await front.open_lease({});
    REQUIRE(b.id != a.id);

    REQUIRE(front.statistics().state_misses == 2);
    REQUIRE(front.statistics().state_hits == 0);
    REQUIRE(front.statistics().open_leases == 2);

    front.close_lease(a.id);
    front.close_lease(b.id);
    REQUIRE(front.statistics().open_leases == 0);

    event_loop::current()->stop();
}

TEST_CASE("a lease on an empty store finds no state") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(lease_on_empty_store(front, back));
    rethrow(loop.run());
}

task<void> finished_block_reads_back(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0), key(1, 1)};
    std::vector<std::span<std::byte>> spans = write(front, a.id, keys);
    REQUIRE(spans[0].size() == block_bytes());
    REQUIRE(spans[1].size() == block_bytes());
    fill(spans[0], 0x11);
    fill(spans[1], 0x22);

    std::vector<std::span<const std::byte>> unfinished = co_await front.read_blocks(a.id, keys);
    REQUIRE(unfinished[0].empty());
    REQUIRE(unfinished[1].empty());

    front.finish_write(a.id, keys);

    std::vector<std::span<const std::byte>> finished = co_await front.read_blocks(a.id, keys);
    REQUIRE(contains_only(finished[0], 0x11));
    REQUIRE(contains_only(finished[1], 0x22));
    front.finish_read(a.id, keys);

    co_await flush(front);
    REQUIRE(front.statistics().block_writes == 2);
    REQUIRE(front.statistics().block_misses == 2);
    REQUIRE(front.statistics().block_hits == 2);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_block_bytes == 2 * block_bytes());
    REQUIRE(front.host_statistics().capacity_bytes == 2 * core::testing::host_slab_bytes());
    REQUIRE(front.host_statistics().host_block_bytes == 2 * block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("a finished block reads back its content") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(finished_block_reads_back(front, back));
    rethrow(loop.run());
}

task<void> second_lease_references_present_block(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    block_store::lease b = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0)};

    std::vector<std::span<std::byte>> a_spans = write(front, a.id, keys);
    REQUIRE(a_spans[0].size() == block_bytes());
    fill(a_spans[0], 0x11);

    std::vector<std::span<std::byte>> b_spans = write(front, b.id, keys);
    REQUIRE(b_spans[0].empty());
    REQUIRE(front.statistics().duplicate_block_writes == 1);
    REQUIRE(front.statistics().block_writes == 1);

    front.finish_write(b.id, keys);
    std::vector<std::span<const std::byte>> unfinished = co_await front.read_blocks(b.id, keys);
    REQUIRE(unfinished[0].empty());

    front.finish_write(a.id, keys);
    std::vector<std::span<const std::byte>> finished = co_await front.read_blocks(b.id, keys);
    REQUIRE(contains_only(finished[0], 0x11));
    front.finish_read(b.id, keys);

    front.close_lease(a.id);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);
    front.close_lease(b.id);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("a second lease that writes a present block copies nothing and references the block") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(second_lease_references_present_block(front, back));
    rethrow(loop.run());
}

task<void> longest_history_found(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));

    const std::vector<block_key> first_keys{key(1, 0)};
    const std::vector<block_key> both_keys{key(1, 0), key(2, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), first_keys));
    REQUIRE(front.write_state(a.id, page_digest(3), record(3), both_keys));

    const std::vector<digest> b_digests{page_digest(1), page_digest(2), page_digest(3)};
    block_store::lease b = co_await front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(2)));
    REQUIRE((b.record == record(3)));
    REQUIRE((b.block_keys == both_keys));

    const std::vector<digest> c_digests{page_digest(1), page_digest(2)};
    block_store::lease c = co_await front.open_lease(c_digests);
    REQUIRE((c.head_position == std::optional<std::size_t>(0)));
    REQUIRE((c.record == record(1)));
    REQUIRE((c.block_keys == first_keys));

    const std::vector<digest> e_digests{page_digest(2)};
    block_store::lease e = co_await front.open_lease(e_digests);
    REQUIRE(!e.head_position.has_value());
    REQUIRE(e.record.empty());
    REQUIRE(e.block_keys.empty());

    REQUIRE(front.statistics().state_writes == 2);
    REQUIRE(front.statistics().state_hits == 2);
    REQUIRE(front.statistics().state_misses == 2);

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 2);

    event_loop::current()->stop();
}

TEST_CASE("open_lease finds the state with the longest history") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(longest_history_found(front, back));
    rethrow(loop.run());
}

task<void> same_head_replaces_state(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));

    const std::vector<block_key> first_keys{key(1, 0)};
    const std::vector<block_key> second_keys{key(2, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), first_keys));
    REQUIRE(front.write_state(a.id, page_digest(1), record(2), second_keys));

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 1);

    const std::vector<digest> b_digests{page_digest(1)};
    block_store::lease b = co_await front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(0)));
    REQUIRE((b.record == record(2)));
    REQUIRE((b.block_keys == second_keys));

    event_loop::current()->stop();
}

TEST_CASE("a state with the same head replaces the stored state") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(same_head_replaces_state(front, back));
    rethrow(loop.run());
}

task<void> failed_state_writes(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    block_store::lease b = co_await front.open_lease({});
    const std::vector<block_key> written_keys{key(1, 0)};
    std::vector<std::span<std::byte>> spans = write(front, a.id, written_keys);
    fill(spans[0], 0x11);

    REQUIRE(!front.write_state(a.id, page_digest(1), record(1), written_keys));

    front.finish_write(a.id, written_keys);

    const std::vector<block_key> keys_with_unwritten{key(1, 0), key(9, 0)};
    REQUIRE(!front.write_state(a.id, page_digest(1), record(1), keys_with_unwritten));
    REQUIRE(!front.write_state(b.id, page_digest(1), record(1), written_keys));

    REQUIRE(front.statistics().failed_state_writes == 3);
    REQUIRE(front.statistics().state_writes == 0);

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 0);

    const std::vector<digest> c_digests{page_digest(1)};
    block_store::lease c = co_await front.open_lease(c_digests);
    REQUIRE(!c.head_position.has_value());

    event_loop::current()->stop();
}

TEST_CASE("write_state fails for an unfinished block and for a block that the lease does not reference") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(failed_state_writes(front, back));
    rethrow(loop.run());
}

task<void> state_references_blocks(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));

    const std::vector<block_key> first_keys{key(1, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), first_keys));
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 2);

    front.close_lease(a.id);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    const std::vector<digest> b_digests{page_digest(1)};
    block_store::lease b = co_await front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(0)));
    std::vector<std::span<const std::byte>> read = co_await front.read_blocks(b.id, first_keys);
    REQUIRE(contains_only(read[0], 0x11));
    front.finish_read(b.id, first_keys);

    event_loop::current()->stop();
}

TEST_CASE("a stored state references its blocks, and write_state leaves the references of the lease unchanged") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(state_references_blocks(front, back));
    rethrow(loop.run());
}

task<void> release_removes_reference(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));

    const std::vector<block_key> first_keys{key(1, 0)};
    front.release_blocks(a.id, first_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    REQUIRE(!front.write_state(a.id, page_digest(1), record(1), first_keys));

    const std::vector<block_key> unreferenced_keys{key(1, 0), key(9, 0)};
    front.release_blocks(a.id, unreferenced_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    front.close_lease(a.id);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("release_blocks removes the reference of the lease to a block") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(release_removes_reference(front, back));
    rethrow(loop.run());
}

task<void> write_two_blocks_and_state(host_block_store& front) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));
    const std::vector<block_key> keys{key(1, 0), key(2, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), keys));
    co_await flush(front);
}

task<void> writes_reach_backing_store(host_block_store& front, memory_block_store& back) {
    co_await write_two_blocks_and_state(front);

    REQUIRE(back.statistics().stored_blocks == 2);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(front.host_statistics().pending_backing_store_writes == 0);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_states == 1);

    event_loop::current()->stop();
}

TEST_CASE("blocks and states written to the front store reach the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(writes_reach_backing_store(front, back));
    rethrow(loop.run());
}

task<void>
second_front_reads_from_backing_store(host_block_store& front, memory_block_store&, host_block_store& second_front) {
    co_await write_two_blocks_and_state(front);

    const std::vector<digest> b_digests{page_digest(1)};
    const std::vector<block_key> keys{key(1, 0), key(2, 0)};
    block_store::lease b = co_await second_front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(0)));
    REQUIRE((b.record == record(1)));
    REQUIRE((b.block_keys == keys));

    std::vector<std::span<const std::byte>> first_read = co_await second_front.read_blocks(b.id, keys);
    REQUIRE(contains_only(first_read[0], 0x11));
    REQUIRE(contains_only(first_read[1], 0x22));
    second_front.finish_read(b.id, keys);
    REQUIRE(second_front.host_statistics().backing_store_block_reads == 2);

    std::vector<std::span<const std::byte>> second_read = co_await second_front.read_blocks(b.id, keys);
    REQUIRE(contains_only(second_read[0], 0x11));
    REQUIRE(contains_only(second_read[1], 0x22));
    second_front.finish_read(b.id, keys);
    REQUIRE(second_front.host_statistics().backing_store_block_reads == 2);

    REQUIRE(second_front.statistics().state_hits == 1);
    REQUIRE(second_front.statistics().block_hits == 4);

    event_loop::current()->stop();
}

TEST_CASE("a second front store finds the state and reads the blocks from the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    host_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(second_front_reads_from_backing_store(front, back, second_front));
    rethrow(loop.run());
}

task<void> front_reuses_memory_of_blocks_in_backing_store(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    for (std::uint8_t i = 1; i <= 4; i++) {
        REQUIRE(write_finished_block(front, a.id, key(i, 0), i));
        co_await flush(front);
    }

    REQUIRE(front.host_statistics().dropped_blocks == 2);
    REQUIRE(front.host_statistics().host_block_bytes == 2 * block_bytes());
    REQUIRE(back.statistics().stored_blocks == 4);

    for (std::uint8_t i = 1; i <= 4; i++) {
        const std::vector<block_key> keys{key(i, 0)};
        std::vector<std::span<const std::byte>> read = co_await front.read_blocks(a.id, keys);
        REQUIRE(contains_only(read[0], i));
        front.finish_read(a.id, keys);
    }

    const std::vector<block_key> all_keys{key(1, 0), key(2, 0), key(3, 0), key(4, 0)};
    std::vector<std::span<const std::byte>> all_read = co_await front.read_blocks(a.id, all_keys);
    for (std::uint8_t i = 1; i <= 4; i++) {
        REQUIRE(contains_only(all_read[i - 1], i));
    }
    front.finish_read(a.id, all_keys);

    REQUIRE(front.host_statistics().host_block_bytes <= 2 * block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("the front store reuses the memory of blocks that reached the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, core::testing::host_slab_bytes(), std::make_unique<forwarding_block_store>(back));
    event_loop loop;
    loop.spawn(front_reuses_memory_of_blocks_in_backing_store(front, back));
    rethrow(loop.run());
}

task<void> unfinished_blocks_take_all_memory(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0), key(2, 0), key(3, 0)};
    std::vector<std::span<std::byte>> spans = write(front, a.id, keys);
    REQUIRE(spans[0].size() == block_bytes());
    REQUIRE(spans[1].size() == block_bytes());
    REQUIRE(spans[2].empty());

    REQUIRE(front.statistics().failed_block_writes == 1);

    fill(spans[0], 0x11);
    fill(spans[1], 0x22);
    front.finish_write(a.id, keys);

    event_loop::current()->stop();
}

TEST_CASE("the front store has no memory for a block while unfinished blocks take all of its memory") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, core::testing::host_slab_bytes(), std::make_unique<forwarding_block_store>(back));
    event_loop loop;
    loop.spawn(unfinished_blocks_take_all_memory(front, back));
    rethrow(loop.run());
}

task<void> state_found_before_flush(host_block_store& front, memory_block_store&) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    const std::vector<block_key> keys{key(1, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), keys));

    const std::vector<digest> b_digests{page_digest(1)};
    block_store::lease b = co_await front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(0)));
    REQUIRE((b.record == record(1)));

    event_loop::current()->stop();
}

TEST_CASE("open_lease finds a state that write_state stored just before") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(state_found_before_flush(front, back));
    rethrow(loop.run());
}

task<void> releases_and_closes_reach_backing_store(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    REQUIRE(write_finished_block(front, a.id, key(2, 0), 0x22));

    const std::vector<block_key> first_keys{key(1, 0)};
    front.release_blocks(a.id, first_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    front.close_lease(a.id);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("released blocks and closed leases reach the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(releases_and_closes_reach_backing_store(front, back));
    rethrow(loop.run());
}

task<void>
present_block_written_again(host_block_store& front, memory_block_store& back, host_block_store& second_front) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x33));
    front.close_lease(a.id);
    co_await flush(front);

    REQUIRE(back.statistics().stored_blocks == 0);
    REQUIRE(front.host_statistics().host_block_bytes == block_bytes());

    block_store::lease b = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0)};
    std::vector<std::span<std::byte>> spans = write(front, b.id, keys);
    REQUIRE(spans[0].empty());
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    front.finish_write(b.id, keys);
    REQUIRE(front.write_state(b.id, page_digest(1), record(1), keys));
    co_await flush(front);

    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().stored_states == 1);

    const std::vector<digest> c_digests{page_digest(1)};
    block_store::lease c = co_await second_front.open_lease(c_digests);
    REQUIRE((c.head_position == std::optional<std::size_t>(0)));
    std::vector<std::span<const std::byte>> read = co_await second_front.read_blocks(c.id, keys);
    REQUIRE(contains_only(read[0], 0x33));
    second_front.finish_read(c.id, keys);

    event_loop::current()->stop();
}

TEST_CASE("a block that the front store still contains goes to the backing store again for another lease") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    host_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(present_block_written_again(front, back, second_front));
    rethrow(loop.run());
}

task<void> reader(host_block_store& store, block_store::lease_id_type lease_id, const std::vector<block_key>& keys) {
    std::vector<std::span<const std::byte>> result = co_await store.read_blocks(lease_id, keys);
    REQUIRE(contains_only(result[0], 0x11));
    store.finish_read(lease_id, keys);
}

task<void>
read_during_write_of_another_lease(host_block_store& front, memory_block_store& back, host_block_store& waiting_front) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));
    const std::vector<block_key> a_keys{key(1, 0)};
    REQUIRE(front.write_state(a.id, page_digest(1), record(1), a_keys));
    co_await flush(front);

    const std::vector<digest> b_digests{page_digest(1)};
    block_store::lease b = co_await waiting_front.open_lease(b_digests);
    REQUIRE((b.head_position == std::optional<std::size_t>(0)));
    block_store::lease c = co_await waiting_front.open_lease({});

    const std::vector<block_key> keys{key(1, 0)};
    auto reading = event_loop::current()->spawn(reader(waiting_front, b.id, keys));
    co_await yield();

    std::vector<std::span<std::byte>> spans = write(waiting_front, c.id, keys);
    REQUIRE(spans[0].size() == block_bytes());

    co_await reading;

    REQUIRE(waiting_front.host_statistics().backing_store_block_reads == 1);
    REQUIRE(waiting_front.host_statistics().host_block_bytes == block_bytes());
    REQUIRE(back.unfinished_reads() == 0);

    fill(spans[0], 0x11);
    waiting_front.finish_write(c.id, keys);

    event_loop::current()->stop();
}

TEST_CASE(
    "a read that waits for the backing store returns the block when another lease starts a write of the block "
    "meanwhile"
) {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    host_block_store waiting_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<suspending_block_store>(back)
    );
    event_loop loop;
    loop.spawn(read_during_write_of_another_lease(front, back, waiting_front));
    rethrow(loop.run());
}

task<void> lease_closed_before_write_finishes(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    block_store::lease b = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0)};

    std::vector<std::span<std::byte>> a_spans = write(front, a.id, keys);
    REQUIRE(a_spans[0].size() == block_bytes());
    fill(a_spans[0], 0x11);

    std::vector<std::span<std::byte>> b_spans = write(front, b.id, keys);
    REQUIRE(b_spans[0].empty());

    front.close_lease(b.id);
    front.finish_write(a.id, keys);
    front.close_lease(a.id);
    co_await flush(front);

    REQUIRE(back.statistics().block_writes == 1);
    REQUIRE(back.statistics().duplicate_block_writes == 0);
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("a lease that closes before the write of a block finishes writes nothing to the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(lease_closed_before_write_finishes(front, back));
    rethrow(loop.run());
}

task<void> released_block_written_again(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    REQUIRE(write_finished_block(front, a.id, key(1, 0), 0x11));

    const std::vector<block_key> keys{key(1, 0)};
    front.release_blocks(a.id, keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 0);

    std::vector<std::span<std::byte>> spans = write(front, a.id, keys);
    REQUIRE(spans[0].empty());
    front.finish_write(a.id, keys);

    REQUIRE(front.write_state(a.id, page_digest(1), record(1), keys));
    co_await flush(front);

    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(back.statistics().block_writes == 2);

    event_loop::current()->stop();
}

TEST_CASE("a block that a lease released and wrote again reaches the backing store again") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(released_block_written_again(front, back));
    rethrow(loop.run());
}

task<void> finish_read_ends_backing_store_reads(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    for (std::uint8_t i = 1; i <= 4; i++) {
        REQUIRE(write_finished_block(front, a.id, key(i, 0), i));
        co_await flush(front);
    }

    const std::vector<block_key> keys{key(1, 0), key(2, 0), key(3, 0), key(4, 0)};
    std::vector<std::span<const std::byte>> result = co_await front.read_blocks(a.id, keys);
    for (std::uint8_t i = 1; i <= 4; i++) {
        REQUIRE(contains_only(result[i - 1], i));
    }
    REQUIRE(back.unfinished_reads() == 2);

    front.finish_read(a.id, keys);
    REQUIRE(back.unfinished_reads() == 0);

    event_loop::current()->stop();
}

TEST_CASE("finish_read ends the reads of memory of the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, core::testing::host_slab_bytes(), std::make_unique<forwarding_block_store>(back));
    event_loop loop;
    loop.spawn(finish_read_ends_backing_store_reads(front, back));
    rethrow(loop.run());
}

task<void> repeated_key_written_once(host_block_store& front, memory_block_store& back) {
    block_store::lease a = co_await front.open_lease({});
    const std::vector<block_key> keys{key(1, 0), key(1, 0)};
    std::vector<std::span<std::byte>> spans = write(front, a.id, keys);
    REQUIRE(spans[0].size() == block_bytes());
    REQUIRE(spans[1].empty());

    REQUIRE(front.statistics().block_writes == 1);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    fill(spans[0], 0x11);
    front.finish_write(a.id, keys);
    co_await flush(front);

    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().block_writes == 1);
    REQUIRE(back.statistics().duplicate_block_writes == 0);

    const std::vector<block_key> read_keys{key(1, 0)};
    std::vector<std::span<const std::byte>> read = co_await front.read_blocks(a.id, read_keys);
    REQUIRE(contains_only(read[0], 0x11));
    front.finish_read(a.id, read_keys);

    event_loop::current()->stop();
}

TEST_CASE("a key that appears twice in one write_blocks call is written once") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(repeated_key_written_once(front, back));
    rethrow(loop.run());
}

}  // namespace pulsarlm::testing
