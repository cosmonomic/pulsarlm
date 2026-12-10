#include "pulsarlm/host_block_store.hpp"

#include "pulsarlm/block_store_fixtures.hpp"

#include <ATen/ATen.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace pulsarlm::testing {

task<void> empty_store_finds_no_state(host_block_store& front, memory_block_store&) {
    std::optional<block_store::lease> a = front.open_lease();
    const std::vector<digest> a_digests{page_digest(1), page_digest(2)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(*a, a_digests);
    REQUIRE(!found.has_value());

    std::optional<block_store::lease> b = front.open_lease();
    REQUIRE(b->id != a->id);

    REQUIRE(front.statistics().state_misses == 1);
    REQUIRE(front.statistics().state_hits == 0);
    REQUIRE(front.statistics().open_leases == 2);

    a.reset();
    b.reset();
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
    loop.spawn(empty_store_finds_no_state(front, back));
    rethrow(loop.run());
}

task<void> written_blocks_read_back(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(1, 1)};
    const std::vector<std::size_t> sizes(2, block_bytes());

    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x22);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source)};
    const std::expected<void, std::vector<block_key>>
        written = co_await front.write_blocks(a, keys, sizes, sources, gpu_stream());
    REQUIRE(written.has_value());

    const at::Tensor first_destination = gpu_block(0);
    const at::Tensor second_destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(first_destination), address(second_destination)};
    const std::expected<void, std::vector<block_key>> read = co_await front
                                                                 .read_blocks(a, keys, destinations, gpu_stream());
    REQUIRE(read.has_value());
    REQUIRE(gpu_contains_only(first_destination, 0x11));
    REQUIRE(gpu_contains_only(second_destination, 0x22));

    co_await flush(front);
    REQUIRE(front.statistics().block_writes == 2);
    REQUIRE(front.statistics().block_hits == 2);
    REQUIRE(front.statistics().block_misses == 0);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_block_bytes == 2 * block_bytes());
    REQUIRE(front.host_statistics().capacity_bytes == 2 * core::testing::host_slab_bytes());
    REQUIRE(front.host_statistics().host_block_bytes == 2 * block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("written blocks read back their content") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(written_blocks_read_back(front, back));
    rethrow(loop.run());
}

task<void> blocks_copy_with_host_addresses(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0)};
    const std::vector<std::size_t> sizes{block_bytes()};

    const std::vector<std::byte> source(block_bytes(), std::byte{0x66});
    const std::vector<std::uintptr_t> sources{reinterpret_cast<std::uintptr_t>(source.data())};
    const std::expected<void, std::vector<block_key>>
        written = co_await front.write_blocks(a, keys, sizes, sources, std::nullopt);
    REQUIRE(written.has_value());

    std::vector<std::byte> destination(block_bytes(), std::byte{0});
    const std::vector<std::uintptr_t> destinations{reinterpret_cast<std::uintptr_t>(destination.data())};
    const std::expected<void, std::vector<block_key>> read = co_await front
                                                                 .read_blocks(a, keys, destinations, std::nullopt);
    REQUIRE(read.has_value());
    REQUIRE((destination == source));

    const bool read_on_gpu = co_await block_reads_as(front, a, key(1, 0), 0x66);
    REQUIRE(read_on_gpu);

    event_loop::current()->stop();
}

TEST_CASE("blocks copy from host memory and to host memory when the caller passes no stream") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(blocks_copy_with_host_addresses(front, back));
    rethrow(loop.run());
}

task<void>
read_reports_missing_blocks(host_block_store& front, memory_block_store& back, host_block_store& second_front) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);

    back.lose_block(key(2, 0));

    const block_store::lease b = second_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await second_front.find_state(b, b_digests);
    REQUIRE((found == record(1)));

    const at::Tensor first_destination = gpu_block(0);
    const at::Tensor second_destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(first_destination), address(second_destination)};
    const std::expected<void, std::vector<block_key>>
        read = co_await second_front.read_blocks(b, state_keys, destinations, gpu_stream());
    REQUIRE(!read.has_value());
    REQUIRE((read.error() == std::vector<block_key>{key(2, 0)}));
    REQUIRE(gpu_contains_only(first_destination, 0x11));

    REQUIRE(second_front.statistics().block_hits == 1);
    REQUIRE(second_front.statistics().block_misses == 1);

    event_loop::current()->stop();
}

TEST_CASE("a read reports the keys of the blocks that the store does not contain") {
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
    loop.spawn(read_reports_missing_blocks(front, back, second_front));
    rethrow(loop.run());
}

task<void> second_lease_references_present_block(host_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    std::optional<block_store::lease> b = front.open_lease();
    const bool a_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(a_written);
    const bool b_written = co_await write_block(front, *b, key(1, 0), 0x99);
    REQUIRE(b_written);

    REQUIRE(front.statistics().block_writes == 1);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    const bool read = co_await block_reads_as(front, *b, key(1, 0), 0x11);
    REQUIRE(read);

    a.reset();
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);
    b.reset();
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

task<void> find_state_finds_longest_history(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> short_keys{key(1, 0)};
    const bool short_stored = co_await front.write_state(a, page_digest(1), record(1), short_keys);
    REQUIRE(short_stored);
    const std::vector<block_key> long_keys{key(1, 0), key(2, 0)};
    const bool long_stored = co_await front.write_state(a, page_digest(3), record(3), long_keys);
    REQUIRE(long_stored);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1), page_digest(2), page_digest(3)};
    const std::optional<std::vector<std::byte>> b_found = co_await front.find_state(b, b_digests);
    REQUIRE((b_found == record(3)));

    const block_store::lease c = front.open_lease();
    const std::vector<digest> c_digests{page_digest(1), page_digest(2)};
    const std::optional<std::vector<std::byte>> c_found = co_await front.find_state(c, c_digests);
    REQUIRE((c_found == record(1)));

    const block_store::lease e = front.open_lease();
    const std::vector<digest> e_digests{page_digest(2)};
    const std::optional<std::vector<std::byte>> e_found = co_await front.find_state(e, e_digests);
    REQUIRE(!e_found.has_value());

    REQUIRE(front.statistics().state_writes == 2);
    REQUIRE(front.statistics().state_hits == 2);
    REQUIRE(front.statistics().state_misses == 1);

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 2);

    event_loop::current()->stop();
}

TEST_CASE("find_state finds the state with the longest history") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(find_state_finds_longest_history(front, back));
    rethrow(loop.run());
}

task<void> state_with_same_head_replaces_state(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> first_keys{key(1, 0)};
    const bool first_stored = co_await front.write_state(a, page_digest(1), record(1), first_keys);
    REQUIRE(first_stored);
    const std::vector<block_key> second_keys{key(2, 0)};
    const bool second_stored = co_await front.write_state(a, page_digest(1), record(2), second_keys);
    REQUIRE(second_stored);

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 1);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(b, b_digests);
    REQUIRE((found == record(2)));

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
    loop.spawn(state_with_same_head_replaces_state(front, back));
    rethrow(loop.run());
}

task<void> write_state_fails_for_unreferenced_block(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const block_store::lease b = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);

    const std::vector<block_key> a_keys{key(1, 0), key(9, 0)};
    const bool a_stored = co_await front.write_state(a, page_digest(1), record(1), a_keys);
    REQUIRE(!a_stored);
    const std::vector<block_key> b_keys{key(1, 0)};
    const bool b_stored = co_await front.write_state(b, page_digest(1), record(1), b_keys);
    REQUIRE(!b_stored);

    REQUIRE(front.statistics().failed_state_writes == 2);
    REQUIRE(front.statistics().state_writes == 0);

    co_await flush(front);
    REQUIRE(front.statistics().stored_states == 0);

    const block_store::lease c = front.open_lease();
    const std::vector<digest> c_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(c, c_digests);
    REQUIRE(!found.has_value());

    event_loop::current()->stop();
}

TEST_CASE("write_state completes with false for a block that the lease does not reference") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(write_state_fails_for_unreferenced_block(front, back));
    rethrow(loop.run());
}

task<void> stored_state_references_blocks(host_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const bool stored = co_await front.write_state(*a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 2);

    a.reset();
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(b, b_digests);
    REQUIRE((found == record(1)));
    const bool read = co_await block_reads_as(front, b, key(1, 0), 0x11);
    REQUIRE(read);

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
    loop.spawn(stored_state_references_blocks(front, back));
    rethrow(loop.run());
}

task<void> release_removes_reference(host_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(*a, released_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    const bool stored = co_await front.write_state(*a, page_digest(1), record(1), released_keys);
    REQUIRE(!stored);

    const std::vector<block_key> unreferenced_keys{key(1, 0), key(9, 0)};
    front.release_blocks(*a, unreferenced_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    a.reset();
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

task<void> written_blocks_and_states_reach_backing_store(host_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);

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
    loop.spawn(written_blocks_and_states_reach_backing_store(front, back));
    rethrow(loop.run());
}

task<void> second_front_reads_from_backing_store(
    host_block_store& front,
    memory_block_store& back,
    host_block_store& second_front
) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 2);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(front.host_statistics().pending_backing_store_writes == 0);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_states == 1);
    co_await flush(front);

    const block_store::lease b = second_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await second_front.find_state(b, b_digests);
    REQUIRE((found == record(1)));

    const bool first_read = co_await block_reads_as(second_front, b, key(1, 0), 0x11);
    REQUIRE(first_read);
    const bool second_read = co_await block_reads_as(second_front, b, key(2, 0), 0x22);
    REQUIRE(second_read);
    REQUIRE(second_front.host_statistics().backing_store_block_reads == 2);

    const bool first_read_again = co_await block_reads_as(second_front, b, key(1, 0), 0x11);
    REQUIRE(first_read_again);
    const bool second_read_again = co_await block_reads_as(second_front, b, key(2, 0), 0x22);
    REQUIRE(second_read_again);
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

task<void> front_reuses_memory_of_written_blocks(host_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    for (std::uint64_t i = 1; i <= 4; i++) {
        const bool written = co_await write_block(front, a, key(i, 0), static_cast<std::uint8_t>(i));
        REQUIRE(written);
        co_await flush(front);
    }

    REQUIRE(front.host_statistics().dropped_blocks == 2);
    REQUIRE(front.host_statistics().host_block_bytes == 2 * block_bytes());
    REQUIRE(back.statistics().stored_blocks == 4);

    for (std::uint64_t i = 1; i <= 4; i++) {
        const bool read = co_await block_reads_as(front, a, key(i, 0), static_cast<std::uint8_t>(i));
        REQUIRE(read);
    }

    const std::vector<block_key> keys{key(1, 0), key(2, 0), key(3, 0), key(4, 0)};
    std::vector<at::Tensor> destination_blocks;
    std::vector<std::uintptr_t> destinations;
    for (std::size_t i = 0; i < keys.size(); i++) {
        destination_blocks.push_back(gpu_block(0));
        destinations.push_back(address(destination_blocks.back()));
    }
    const std::expected<void, std::vector<block_key>> read = co_await front
                                                                 .read_blocks(a, keys, destinations, gpu_stream());
    REQUIRE(read.has_value());
    for (std::size_t i = 0; i < keys.size(); i++) {
        REQUIRE(gpu_contains_only(destination_blocks[i], static_cast<std::uint8_t>(i + 1)));
    }

    REQUIRE(front.host_statistics().host_block_bytes <= 2 * block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("the front store reuses the memory of blocks that reached the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, core::testing::host_slab_bytes(), std::make_unique<forwarding_block_store>(back));
    event_loop loop;
    loop.spawn(front_reuses_memory_of_written_blocks(front, back));
    rethrow(loop.run());
}

task<void> write_reports_blocks_without_memory(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(2, 0), key(3, 0)};
    const std::vector<std::size_t> sizes(3, block_bytes());
    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x22);
    const at::Tensor third_source = gpu_block(0x33);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source), address(third_source)};
    const std::expected<void, std::vector<block_key>>
        written = co_await front.write_blocks(a, keys, sizes, sources, gpu_stream());
    REQUIRE(!written.has_value());
    REQUIRE((written.error() == std::vector<block_key>{key(3, 0)}));

    REQUIRE(front.statistics().failed_block_writes == 1);
    REQUIRE(front.statistics().block_writes == 2);

    const bool first_read = co_await block_reads_as(front, a, key(1, 0), 0x11);
    REQUIRE(first_read);
    const bool second_read = co_await block_reads_as(front, a, key(2, 0), 0x22);
    REQUIRE(second_read);

    event_loop::current()->stop();
}

TEST_CASE("a write reports the keys of the blocks that the store has no memory for") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, core::testing::host_slab_bytes(), std::make_unique<forwarding_block_store>(back));
    event_loop loop;
    loop.spawn(write_reports_blocks_without_memory(front, back));
    rethrow(loop.run());
}

task<void> find_state_after_write_state(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(b, b_digests);
    REQUIRE((found == record(1)));

    event_loop::current()->stop();
}

TEST_CASE("find_state finds a state right after write_state completed") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(find_state_after_write_state(front, back));
    rethrow(loop.run());
}

task<void> releases_and_closes_reach_backing_store(host_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(*a, released_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);

    a.reset();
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

task<void> contained_block_reaches_backing_store_again(
    host_block_store& front,
    memory_block_store& back,
    host_block_store& second_front
) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool a_written = co_await write_block(front, *a, key(1, 0), 0x33);
    REQUIRE(a_written);
    a.reset();
    co_await flush(front);

    REQUIRE(back.statistics().stored_blocks == 0);
    REQUIRE(front.host_statistics().host_block_bytes == block_bytes());

    const block_store::lease b = front.open_lease();
    const bool b_written = co_await write_block(front, b, key(1, 0), 0x99);
    REQUIRE(b_written);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    const std::vector<block_key> state_keys{key(1, 0)};
    const bool stored = co_await front.write_state(b, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().stored_states == 1);

    const block_store::lease c = second_front.open_lease();
    const std::vector<digest> c_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await second_front.find_state(c, c_digests);
    REQUIRE((found == record(1)));
    const bool read = co_await block_reads_as(second_front, c, key(1, 0), 0x33);
    REQUIRE(read);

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
    loop.spawn(contained_block_reaches_backing_store_again(front, back, second_front));
    rethrow(loop.run());
}

task<void> released_and_rewritten_block_reaches_backing_store(host_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(a, released_keys);
    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 0);

    const bool written_again = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written_again);
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), released_keys);
    REQUIRE(stored);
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
    loop.spawn(released_and_rewritten_block_reaches_backing_store(front, back));
    rethrow(loop.run());
}

task<void> repeated_key_is_written_once(host_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(1, 0)};
    const std::vector<std::size_t> sizes(2, block_bytes());
    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x11);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source)};
    const std::expected<void, std::vector<block_key>>
        written = co_await front.write_blocks(a, keys, sizes, sources, gpu_stream());
    REQUIRE(written.has_value());

    REQUIRE(front.statistics().block_writes == 1);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    co_await flush(front);
    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().block_writes == 1);
    REQUIRE(back.statistics().duplicate_block_writes == 0);

    const bool read = co_await block_reads_as(front, a, key(1, 0), 0x11);
    REQUIRE(read);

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
    loop.spawn(repeated_key_is_written_once(front, back));
    rethrow(loop.run());
}

task<void> write_state_fails_when_backing_store_refuses_block(host_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);

    const std::vector<block_key> state_keys{key(1, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(!stored);
    REQUIRE(front.statistics().failed_state_writes == 1);
    REQUIRE(front.statistics().state_writes == 0);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await front.find_state(b, b_digests);
    REQUIRE(!found.has_value());

    event_loop::current()->stop();
}

TEST_CASE("write_state completes with false when the backing store has no memory for a block of the state") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    host_block_store front(layouts, 2 * core::testing::host_slab_bytes(), std::make_unique<refusing_block_store>(back));
    event_loop loop;
    loop.spawn(write_state_fails_when_backing_store_refuses_block(front, back));
    rethrow(loop.run());
}

task<void> reader(host_block_store& store, const block_store::lease& reader_lease, block_key k) {
    const bool read = co_await block_reads_as(store, reader_lease, k, 0x11);
    REQUIRE(read);
}

task<void> read_waiting_for_backing_store_returns_block(
    host_block_store& front,
    memory_block_store&,
    host_block_store& waiting_front
) {
    const block_store::lease a = front.open_lease();
    const bool a_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(a_written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const bool stored = co_await front.write_state(a, page_digest(1), record(1), state_keys);
    REQUIRE(stored);
    co_await flush(front);

    const block_store::lease b = waiting_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const std::optional<std::vector<std::byte>> found = co_await waiting_front.find_state(b, b_digests);
    REQUIRE((found == record(1)));
    const block_store::lease c = waiting_front.open_lease();

    auto reading = event_loop::current()->spawn(reader(waiting_front, b, key(1, 0)));
    co_await yield();

    const bool c_written = co_await write_block(waiting_front, c, key(1, 0), 0x11);
    REQUIRE(c_written);

    co_await reading;

    REQUIRE(waiting_front.host_statistics().backing_store_block_reads == 1);
    REQUIRE(waiting_front.host_statistics().host_block_bytes == block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("a read that waits for the backing store returns the block when another lease writes the block meanwhile") {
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
    loop.spawn(read_waiting_for_backing_store_returns_block(front, back, waiting_front));
    rethrow(loop.run());
}

}  // namespace pulsarlm::testing
