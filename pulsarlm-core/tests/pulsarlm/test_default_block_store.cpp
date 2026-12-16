#include "pulsarlm/default_block_store.hpp"

#include "pulsarlm/block_store_fixtures.hpp"

#include <ATen/ATen.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <thread>
#include <vector>

namespace pulsarlm::testing {

using io_result_type = std::expected<void, block_store::block_store_io_error>;
/*!
 * @brief The index of the digest of a found state in the page digests of find_state, and the record of the state.
 */
using found_record_type = std::pair<std::size_t, std::vector<std::byte>>;
using found_state_type = std::expected<std::optional<found_record_type>, block_store::block_store_io_error>;
using cause_type = block_store::block_store_io_error::cause_type;
using statistics_type = block_store::statistics_type;

task<void> empty_store_finds_no_state(default_block_store& front, memory_block_store&) {
    std::optional<block_store::lease> a = front.open_lease();
    const std::vector<digest> a_digests{page_digest(1), page_digest(2)};
    const found_state_type found = co_await front.find_state(*a, a_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(!found->has_value());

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
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(empty_store_finds_no_state(front, back));
    rethrow(loop.run());
}

task<void> written_blocks_read_back(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(1, 1)};
    const std::vector<std::size_t> sizes(2, block_bytes());

    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x22);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source)};
    const io_result_type written = co_await front
                                       .write_blocks(a, keys, sizes, sources, gpu_stream(), std::stop_token{});
    REQUIRE(written.has_value());

    const at::Tensor first_destination = gpu_block(0);
    const at::Tensor second_destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(first_destination), address(second_destination)};
    const io_result_type read = co_await front.read_blocks(a, keys, destinations, gpu_stream(), std::stop_token{});
    REQUIRE(read.has_value());
    REQUIRE(gpu_contains_only(first_destination, 0x11));
    REQUIRE(gpu_contains_only(second_destination, 0x22));

    REQUIRE(front.statistics().block_writes == 2);
    REQUIRE(front.statistics().block_hits == 2);
    REQUIRE(front.statistics().block_misses == 0);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_block_bytes == 2 * block_bytes());

    event_loop::current()->stop();
}

TEST_CASE("written blocks read back their content") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(written_blocks_read_back(front, back));
    rethrow(loop.run());
}

task<void> blocks_copy_with_host_addresses(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0)};
    const std::vector<std::size_t> sizes{block_bytes()};

    const std::vector<std::byte> source(block_bytes(), std::byte{0x66});
    const std::vector<std::uintptr_t> sources{reinterpret_cast<std::uintptr_t>(source.data())};
    const io_result_type written = co_await front
                                       .write_blocks(a, keys, sizes, sources, std::nullopt, std::stop_token{});
    REQUIRE(written.has_value());

    std::vector<std::byte> destination(block_bytes(), std::byte{0});
    const std::vector<std::uintptr_t> destinations{reinterpret_cast<std::uintptr_t>(destination.data())};
    const io_result_type read = co_await front.read_blocks(a, keys, destinations, std::nullopt, std::stop_token{});
    REQUIRE(read.has_value());
    REQUIRE((destination == source));

    const bool read_on_gpu = co_await block_reads_as(front, a, key(1, 0), 0x66);
    REQUIRE(read_on_gpu);

    event_loop::current()->stop();
}

TEST_CASE("blocks copy from host memory and to host memory when the caller passes no stream") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(blocks_copy_with_host_addresses(front, back));
    rethrow(loop.run());
}

task<void> find_state_skips_state_with_unreadable_block(
    default_block_store& front,
    memory_block_store& back,
    default_block_store& second_front
) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    back.lose_block(key(2, 0));

    const block_store::lease b = second_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await second_front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(!found->has_value());

    REQUIRE(second_front.statistics().state_misses == 1);
    REQUIRE(second_front.statistics().state_hits == 0);

    event_loop::current()->stop();
}

TEST_CASE("find_state does not find a state that names a block that the store cannot read") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(find_state_skips_state_with_unreadable_block(front, back, second_front));
    rethrow(loop.run());
}

task<void> read_fails_for_block_lost_after_find_state(
    default_block_store& front,
    memory_block_store& back,
    default_block_store& second_front
) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    const block_store::lease b = second_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await second_front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);

    back.lose_block(key(2, 0));

    const at::Tensor first_destination = gpu_block(0);
    const at::Tensor second_destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(first_destination), address(second_destination)};
    const io_result_type read = co_await second_front
                                    .read_blocks(b, state_keys, destinations, gpu_stream(), std::stop_token{});
    REQUIRE(!read.has_value());
    REQUIRE(read.error().cause == cause_type::store_error);
    REQUIRE((read.error().keys == std::vector<block_key>{key(2, 0)}));
    REQUIRE(gpu_contains_only(first_destination, 0x11));

    REQUIRE(second_front.statistics().block_hits == 1);
    REQUIRE(second_front.statistics().block_misses == 1);

    event_loop::current()->stop();
}

TEST_CASE("a read completes with store_error for a block that the store lost after find_state") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(read_fails_for_block_lost_after_find_state(front, back, second_front));
    rethrow(loop.run());
}

task<void> second_lease_references_present_block(default_block_store& front, memory_block_store& back) {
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
    REQUIRE(front.statistics().stored_blocks == 1);
    b.reset();
    REQUIRE(front.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("a second lease that writes a present block copies nothing and references the block") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(second_lease_references_present_block(front, back));
    rethrow(loop.run());
}

task<void> find_state_finds_longest_history(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> short_keys{key(1, 0)};
    const io_result_type short_stored = co_await front
                                            .write_state(a, page_digest(1), record(1), short_keys, std::stop_token{});
    REQUIRE(short_stored.has_value());
    const std::vector<block_key> long_keys{key(1, 0), key(2, 0)};
    const io_result_type long_stored = co_await front
                                           .write_state(a, page_digest(3), record(3), long_keys, std::stop_token{});
    REQUIRE(long_stored.has_value());

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1), page_digest(2), page_digest(3)};
    const found_state_type b_found = co_await front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(b_found.has_value());
    REQUIRE(b_found->has_value());
    REQUIRE((b_found->value().second == record(3)));
    REQUIRE(b_found->value().first == 2);

    const block_store::lease c = front.open_lease();
    const std::vector<digest> c_digests{page_digest(1), page_digest(2)};
    const found_state_type c_found = co_await front.find_state(c, c_digests, std::stop_token{});
    REQUIRE(c_found.has_value());
    REQUIRE(c_found->has_value());
    REQUIRE((c_found->value().second == record(1)));
    REQUIRE(c_found->value().first == 0);

    const block_store::lease e = front.open_lease();
    const std::vector<digest> e_digests{page_digest(2)};
    const found_state_type e_found = co_await front.find_state(e, e_digests, std::stop_token{});
    REQUIRE(e_found.has_value());
    REQUIRE(!e_found->has_value());

    REQUIRE(front.statistics().state_writes == 2);
    REQUIRE(front.statistics().state_hits == 2);
    REQUIRE(front.statistics().state_misses == 1);

    REQUIRE(front.statistics().stored_states == 2);

    event_loop::current()->stop();
}

TEST_CASE("find_state finds the state with the longest history") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(find_state_finds_longest_history(front, back));
    rethrow(loop.run());
}

task<void> state_with_same_head_replaces_state(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> first_keys{key(1, 0)};
    const io_result_type first_stored = co_await front
                                            .write_state(a, page_digest(1), record(1), first_keys, std::stop_token{});
    REQUIRE(first_stored.has_value());
    const std::vector<block_key> second_keys{key(2, 0)};
    const io_result_type second_stored = co_await front
                                             .write_state(a, page_digest(1), record(2), second_keys, std::stop_token{});
    REQUIRE(second_stored.has_value());

    REQUIRE(front.statistics().stored_states == 1);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(2)));
    REQUIRE(found->value().first == 0);

    event_loop::current()->stop();
}

TEST_CASE("a state under the same page digest replaces the stored state") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(state_with_same_head_replaces_state(front, back));
    rethrow(loop.run());
}

task<void> stored_state_references_blocks(default_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const io_result_type stored = co_await front
                                      .write_state(*a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());
    REQUIRE(back.statistics().stored_blocks == 2);

    a.reset();
    REQUIRE(front.statistics().stored_blocks == 1);

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);
    const bool read = co_await block_reads_as(front, b, key(1, 0), 0x11);
    REQUIRE(read);

    event_loop::current()->stop();
}

TEST_CASE("a stored state references its blocks, and write_state leaves the references of the lease unchanged") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(stored_state_references_blocks(front, back));
    rethrow(loop.run());
}

task<void> release_removes_reference(default_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(*a, released_keys);
    REQUIRE(front.statistics().stored_blocks == 1);

    const std::vector<block_key> unreferenced_keys{key(1, 0), key(9, 0)};
    front.release_blocks(*a, unreferenced_keys);
    REQUIRE(front.statistics().stored_blocks == 1);

    a.reset();
    REQUIRE(front.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("release_blocks removes the reference of the lease to a block") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(release_removes_reference(front, back));
    rethrow(loop.run());
}

task<void> written_blocks_and_states_reach_backing_store(default_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    REQUIRE(back.statistics().stored_blocks == 2);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_states == 1);

    event_loop::current()->stop();
}

TEST_CASE("blocks and states written to the front store reach the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(written_blocks_and_states_reach_backing_store(front, back));
    rethrow(loop.run());
}

task<void> second_front_reads_from_backing_store(
    default_block_store& front,
    memory_block_store& back,
    default_block_store& second_front
) {
    const block_store::lease a = front.open_lease();
    const bool first_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> state_keys{key(1, 0), key(2, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());
    REQUIRE(back.statistics().stored_blocks == 2);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(front.statistics().stored_blocks == 2);
    REQUIRE(front.statistics().stored_states == 1);

    const block_store::lease b = second_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await second_front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);

    const bool first_read = co_await block_reads_as(second_front, b, key(1, 0), 0x11);
    REQUIRE(first_read);
    const bool second_read = co_await block_reads_as(second_front, b, key(2, 0), 0x22);
    REQUIRE(second_read);
    REQUIRE(back.statistics().block_hits == 2);

    const bool first_read_again = co_await block_reads_as(second_front, b, key(1, 0), 0x11);
    REQUIRE(first_read_again);
    const bool second_read_again = co_await block_reads_as(second_front, b, key(2, 0), 0x22);
    REQUIRE(second_read_again);
    REQUIRE(back.statistics().block_hits == 2);

    REQUIRE(second_front.statistics().state_hits == 1);
    REQUIRE(second_front.statistics().block_hits == 4);

    event_loop::current()->stop();
}

TEST_CASE("a second front store finds the state and reads the blocks from the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(second_front_reads_from_backing_store(front, back, second_front));
    rethrow(loop.run());
}

task<void> front_reuses_memory_of_written_blocks(default_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    for (std::uint64_t i = 1; i <= 4; i++) {
        const bool written = co_await write_block(front, a, key(i, 0), static_cast<std::uint8_t>(i));
        REQUIRE(written);
    }

    REQUIRE(back.statistics().stored_blocks == 4);
    REQUIRE(back.statistics().block_hits == 0);

    for (std::uint64_t i = 1; i <= 2; i++) {
        const bool read = co_await block_reads_as(front, a, key(i, 0), static_cast<std::uint8_t>(i));
        REQUIRE(read);
    }
    REQUIRE(back.statistics().block_hits == 2);
    for (std::uint64_t i = 3; i <= 4; i++) {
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
    const io_result_type read = co_await front.read_blocks(a, keys, destinations, gpu_stream(), std::stop_token{});
    REQUIRE(read.has_value());
    for (std::size_t i = 0; i < keys.size(); i++) {
        REQUIRE(gpu_contains_only(destination_blocks[i], static_cast<std::uint8_t>(i + 1)));
    }

    event_loop::current()->stop();
}

TEST_CASE("the front store reuses the memory of blocks that reached the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(front_reuses_memory_of_written_blocks(front, back));
    rethrow(loop.run());
}

task<void> write_reports_blocks_without_memory(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(2, 0), key(3, 0)};
    const std::vector<std::size_t> sizes(3, block_bytes());
    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x22);
    const at::Tensor third_source = gpu_block(0x33);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source), address(third_source)};
    const io_result_type written = co_await front
                                       .write_blocks(a, keys, sizes, sources, gpu_stream(), std::stop_token{});
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::no_memory);
    REQUIRE((written.error().keys == std::vector<block_key>{key(3, 0)}));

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
    default_block_store front(
        layouts,
        core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(write_reports_blocks_without_memory(front, back));
    rethrow(loop.run());
}

task<void> find_state_after_write_state(default_block_store& front, memory_block_store&) {
    const block_store::lease a = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    const block_store::lease b = front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);

    event_loop::current()->stop();
}

TEST_CASE("find_state finds a state right after write_state completed") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(find_state_after_write_state(front, back));
    rethrow(loop.run());
}

task<void> releases_and_closes_reach_backing_store(default_block_store& front, memory_block_store& back) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool first_written = co_await write_block(front, *a, key(1, 0), 0x11);
    REQUIRE(first_written);
    const bool second_written = co_await write_block(front, *a, key(2, 0), 0x22);
    REQUIRE(second_written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(*a, released_keys);
    REQUIRE(front.statistics().stored_blocks == 1);

    a.reset();
    REQUIRE(front.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("released blocks and closed leases reach the backing store") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(releases_and_closes_reach_backing_store(front, back));
    rethrow(loop.run());
}

task<void> contained_block_reaches_backing_store_again(
    default_block_store& front,
    memory_block_store& back,
    default_block_store& second_front
) {
    std::optional<block_store::lease> a = front.open_lease();
    const bool a_written = co_await write_block(front, *a, key(1, 0), 0x33);
    REQUIRE(a_written);
    a.reset();

    REQUIRE(front.statistics().stored_blocks == 0);

    const block_store::lease b = front.open_lease();
    const bool b_written = co_await write_block(front, b, key(1, 0), 0x99);
    REQUIRE(b_written);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

    const std::vector<block_key> state_keys{key(1, 0)};
    const io_result_type stored = co_await front
                                      .write_state(b, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());
    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().stored_states == 1);

    const block_store::lease c = second_front.open_lease();
    const std::vector<digest> c_digests{page_digest(1)};
    const found_state_type found = co_await second_front.find_state(c, c_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);
    const bool read = co_await block_reads_as(second_front, c, key(1, 0), 0x33);
    REQUIRE(read);

    event_loop::current()->stop();
}

TEST_CASE("a block that the front store still contains goes to the backing store again for another lease") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store second_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(contained_block_reaches_backing_store_again(front, back, second_front));
    rethrow(loop.run());
}

task<void> released_and_rewritten_block_reaches_backing_store(default_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const bool written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written);
    const std::vector<block_key> released_keys{key(1, 0)};
    front.release_blocks(a, released_keys);
    REQUIRE(front.statistics().stored_blocks == 0);

    const bool written_again = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written_again);
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), released_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    REQUIRE(back.statistics().stored_blocks == 1);
    REQUIRE(back.statistics().stored_states == 1);
    REQUIRE(back.statistics().block_writes == 2);

    event_loop::current()->stop();
}

TEST_CASE("a block that a lease released and wrote again reaches the backing store again") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(released_and_rewritten_block_reaches_backing_store(front, back));
    rethrow(loop.run());
}

task<void> repeated_key_is_written_once(default_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const std::vector<block_key> keys{key(1, 0), key(1, 0)};
    const std::vector<std::size_t> sizes(2, block_bytes());
    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x11);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source)};
    const io_result_type written = co_await front
                                       .write_blocks(a, keys, sizes, sources, gpu_stream(), std::stop_token{});
    REQUIRE(written.has_value());

    REQUIRE(front.statistics().block_writes == 1);
    REQUIRE(front.statistics().duplicate_block_writes == 1);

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
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(repeated_key_is_written_once(front, back));
    rethrow(loop.run());
}

task<void> write_fails_when_backing_store_refuses_block(default_block_store& front, memory_block_store& back) {
    const block_store::lease a = front.open_lease();
    const block_key written_key = key(1, 0);
    const std::vector<std::size_t> sizes{block_bytes()};
    const at::Tensor source = gpu_block(0x11);
    const std::vector<std::uintptr_t> sources{address(source)};
    const io_result_type written = co_await front.write_blocks(
        a,
        std::span<const block_key>(&written_key, 1),
        sizes,
        sources,
        gpu_stream(),
        std::stop_token{}
    );
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::no_memory);
    REQUIRE((written.error().keys == std::vector<block_key>{key(1, 0)}));
    REQUIRE(front.statistics().failed_block_writes == 1);
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("a write completes with no_memory when the backing store has no memory for the block") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<refusing_block_store>(back)
    );
    event_loop loop;
    loop.spawn(write_fails_when_backing_store_refuses_block(front, back));
    rethrow(loop.run());
}

task<void> reader(default_block_store& store, const block_store::lease& reader_lease, block_key k) {
    const bool read = co_await block_reads_as(store, reader_lease, k, 0x11);
    REQUIRE(read);
}

task<void> read_waiting_for_backing_store_returns_block(
    default_block_store& front,
    memory_block_store& back,
    default_block_store& waiting_front
) {
    const block_store::lease a = front.open_lease();
    const bool a_written = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(a_written);
    const std::vector<block_key> state_keys{key(1, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    const block_store::lease b = waiting_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await waiting_front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);
    const block_store::lease c = waiting_front.open_lease();

    auto reading = event_loop::current()->spawn(reader(waiting_front, b, key(1, 0)));
    co_await yield();

    const bool c_written = co_await write_block(waiting_front, c, key(1, 0), 0x11);
    REQUIRE(c_written);

    co_await reading;

    REQUIRE(back.statistics().block_hits == 1);

    event_loop::current()->stop();
}

TEST_CASE("a read that waits for the backing store returns the block when another lease writes the block meanwhile") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store waiting_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<suspending_block_store>(back)
    );
    event_loop loop;
    loop.spawn(read_waiting_for_backing_store_returns_block(front, back, waiting_front));
    rethrow(loop.run());
}

task<void>
write_without_end(default_block_store& store, const block_store::lease& writer, block_key k, std::uint8_t value) {
    co_await write_block(store, writer, k, value);
}

task<void> read_cancelled_while_waiting_for_host_memory(
    default_block_store& front,
    memory_block_store&,
    default_block_store& stalled_front
) {
    const block_store::lease a = front.open_lease();
    const bool a_written = co_await write_block(front, a, key(3, 0), 0x33);
    REQUIRE(a_written);
    const std::vector<block_key> state_keys{key(3, 0)};
    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), state_keys, std::stop_token{});
    REQUIRE(stored.has_value());

    const block_store::lease b = stalled_front.open_lease();
    const std::vector<digest> b_digests{page_digest(1)};
    const found_state_type found = co_await stalled_front.find_state(b, b_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(1)));
    REQUIRE(found->value().first == 0);

    const block_store::lease c = stalled_front.open_lease();
    event_loop::current()->spawn(write_without_end(stalled_front, c, key(1, 0), 0x11));
    event_loop::current()->spawn(write_without_end(stalled_front, c, key(2, 0), 0x22));
    co_await yield();
    co_await yield();
    co_await yield();

    const at::Tensor destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(destination)};
    const timeout limit(std::chrono::milliseconds(20), std::stop_token{});
    const io_result_type read = co_await stalled_front
                                    .read_blocks(b, state_keys, destinations, gpu_stream(), limit.token());
    REQUIRE(!read.has_value());
    REQUIRE(read.error().cause == cause_type::cancelled);
    REQUIRE((read.error().keys == std::vector<block_key>{key(3, 0)}));

    event_loop::current()->stop();
}

TEST_CASE("a read whose cancellation is requested while it waits for host memory completes with cancelled") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    default_block_store stalled_front(
        layouts,
        core::testing::host_slab_bytes(),
        std::make_unique<stalling_block_store>(back)
    );
    event_loop loop;
    loop.spawn(read_cancelled_while_waiting_for_host_memory(front, back, stalled_front));
    rethrow(loop.run());
}

task<void>
write_cancelled_while_backing_store_does_not_answer(default_block_store& stalled_front, memory_block_store& back) {
    const block_store::lease a = stalled_front.open_lease();
    const block_key written_key = key(1, 0);
    const std::vector<std::size_t> sizes{block_bytes()};
    const at::Tensor source = gpu_block(0x11);
    const std::vector<std::uintptr_t> sources{address(source)};
    const timeout limit(std::chrono::milliseconds(20), std::stop_token{});
    const io_result_type written = co_await stalled_front.write_blocks(
        a,
        std::span<const block_key>(&written_key, 1),
        sizes,
        sources,
        gpu_stream(),
        limit.token()
    );
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::cancelled);
    REQUIRE((written.error().keys == std::vector<block_key>{key(1, 0)}));
    REQUIRE(back.statistics().stored_blocks == 0);

    event_loop::current()->stop();
}

TEST_CASE("a write whose cancellation is requested while the backing store does not answer completes with cancelled") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store stalled_front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<stalling_block_store>(back)
    );
    event_loop loop;
    loop.spawn(write_cancelled_while_backing_store_does_not_answer(stalled_front, back));
    rethrow(loop.run());
}

task<void> call_with_requested_cancellation_copies_nothing(default_block_store& front, memory_block_store& back) {
    std::stop_source requested;
    requested.request_stop();
    const block_store::lease a = front.open_lease();

    const std::vector<block_key> keys{key(1, 0), key(2, 0)};
    const std::vector<std::size_t> sizes(2, block_bytes());
    const at::Tensor first_source = gpu_block(0x11);
    const at::Tensor second_source = gpu_block(0x22);
    const std::vector<std::uintptr_t> sources{address(first_source), address(second_source)};
    const io_result_type written = co_await front
                                       .write_blocks(a, keys, sizes, sources, gpu_stream(), requested.get_token());
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::cancelled);
    REQUIRE((written.error().keys == std::vector<block_key>{key(1, 0), key(2, 0)}));
    REQUIRE(front.statistics().block_writes == 0);

    const bool written_normally = co_await write_block(front, a, key(1, 0), 0x11);
    REQUIRE(written_normally);

    const std::vector<block_key> read_keys{key(1, 0)};
    const at::Tensor destination = gpu_block(0);
    const std::vector<std::uintptr_t> destinations{address(destination)};
    const io_result_type read = co_await front
                                    .read_blocks(a, read_keys, destinations, gpu_stream(), requested.get_token());
    REQUIRE(!read.has_value());
    REQUIRE(read.error().cause == cause_type::cancelled);
    REQUIRE((read.error().keys == std::vector<block_key>{key(1, 0)}));
    REQUIRE(gpu_contains_only(destination, 0));

    const std::vector<digest> a_digests{page_digest(1)};
    const found_state_type found = co_await front.find_state(a, a_digests, requested.get_token());
    REQUIRE(!found.has_value());
    REQUIRE(found.error().cause == cause_type::cancelled);

    const io_result_type stored = co_await front
                                      .write_state(a, page_digest(1), record(1), read_keys, requested.get_token());
    REQUIRE(!stored.has_value());
    REQUIRE(stored.error().cause == cause_type::cancelled);
    REQUIRE(back.statistics().stored_states == 0);

    event_loop::current()->stop();
}

TEST_CASE("a call whose cancellation was requested before the call copies nothing") {
    memory_block_store back;
    const std::vector<block_descriptor> layouts = descriptors();
    default_block_store front(
        layouts,
        2 * core::testing::host_slab_bytes(),
        std::make_unique<forwarding_block_store>(back)
    );
    event_loop loop;
    loop.spawn(call_with_requested_cancellation_copies_nothing(front, back));
    rethrow(loop.run());
}

TEST_CASE("a block_store_io_error is retryable for the causes no_memory and cancelled") {
    const block_store::block_store_io_error no_memory{.cause = cause_type::no_memory, .keys = {}};
    const block_store::block_store_io_error cancelled{.cause = cause_type::cancelled, .keys = {}};
    const block_store::block_store_io_error driver_error{.cause = cause_type::driver_error, .keys = {}};
    const block_store::block_store_io_error store_error{.cause = cause_type::store_error, .keys = {}};
    REQUIRE(no_memory.is_retryable());
    REQUIRE(cancelled.is_retryable());
    REQUIRE(!driver_error.is_retryable());
    REQUIRE(!store_error.is_retryable());
}

constexpr std::size_t small_block_bytes = 64;

std::vector<block_descriptor> small_descriptors() {
    return {kv_block_descriptor{.bytes = small_block_bytes, .layout_id = 0, .query_heads = 1}};
}

std::vector<std::byte> block_content(std::uint64_t page) {
    return std::vector<std::byte>(small_block_bytes, std::byte{static_cast<std::uint8_t>(page % 251)});
}

std::uintptr_t host_address(const std::vector<std::byte>& memory) {
    return reinterpret_cast<std::uintptr_t>(memory.data());
}

task<io_result_type> write_host_block(block_store& store, const block_store::lease& writer, std::uint64_t page) {
    const block_key written_key = key(page, 0);
    const std::vector<std::byte> content = block_content(page);
    const std::vector<std::size_t> sizes{content.size()};
    const std::vector<std::uintptr_t> sources{host_address(content)};
    co_return co_await store.write_blocks(
        writer,
        std::span<const block_key>(&written_key, 1),
        sizes,
        sources,
        std::nullopt,
        std::stop_token{}
    );
}

task<std::optional<std::vector<std::byte>>>
read_host_block(block_store& store, const block_store::lease& reader, std::uint64_t page) {
    const block_key read_key = key(page, 0);
    std::vector<std::byte> destination(small_block_bytes);
    const std::vector<std::uintptr_t> destinations{host_address(destination)};
    const io_result_type read = co_await store.read_blocks(
        reader,
        std::span<const block_key>(&read_key, 1),
        destinations,
        std::nullopt,
        std::stop_token{}
    );
    if (!read.has_value()) {
        co_return std::nullopt;
    }
    co_return destination;
}

/*!
 * @brief Writes the blocks of count pages from first_page on, one call per block, and then reads every block back.
 * Appends the id of the thread on which each call of the store completes to resumed_on.
 * @return Whether every call succeeded and every block read back with the written bytes.
 */
task<bool> write_and_read_blocks(
    block_store& store,
    std::uint64_t first_page,
    std::size_t count,
    std::vector<std::thread::id>& resumed_on
) {
    const block_store::lease writer = store.open_lease();
    bool correct = true;
    for (std::uint64_t page = first_page; page < first_page + count; page++) {
        const io_result_type written = co_await write_host_block(store, writer, page);
        resumed_on.push_back(std::this_thread::get_id());
        correct = correct && written.has_value();
    }
    for (std::uint64_t page = first_page; page < first_page + count; page++) {
        const std::optional<std::vector<std::byte>> content = co_await read_host_block(store, writer, page);
        resumed_on.push_back(std::this_thread::get_id());
        correct = correct && content == block_content(page);
    }
    co_return correct;
}

task<void> write_and_read_blocks_then_stop(
    block_store& store,
    std::uint64_t first_page,
    std::size_t count,
    std::vector<std::thread::id>& resumed_on,
    bool& correct
) {
    correct = co_await write_and_read_blocks(store, first_page, count, resumed_on);
    event_loop::current()->stop();
}

/*!
 * @brief Runs body on a new event loop on the calling thread until body stops the loop.
 * @return The panic of the loop, or null.
 */
std::exception_ptr run_until_stopped(task<void>&& body) {
    event_loop loop;
    loop.spawn(std::move(body));
    return loop.run();
}

task<void> block_reads_back_with_written_bytes(default_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const io_result_type written = co_await write_host_block(store, writer, 1);
    REQUIRE(written.has_value());

    const std::optional<std::vector<std::byte>> content = co_await read_host_block(store, writer, 1);
    REQUIRE(content.has_value());
    REQUIRE((*content == block_content(1)));

    event_loop::current()->stop();
}

TEST_CASE("a block written through the store is read back with the same bytes") {
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );
    rethrow(run_until_stopped(block_reads_back_with_written_bytes(store)));
}

task<void> state_is_found_with_written_record(default_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const io_result_type first_written = co_await write_host_block(store, writer, 1);
    REQUIRE(first_written.has_value());
    const io_result_type second_written = co_await write_host_block(store, writer, 2);
    REQUIRE(second_written.has_value());

    const std::vector<block_key> named_keys{key(1, 0), key(2, 0)};
    const io_result_type
        state_written = co_await store.write_state(writer, page_digest(2), record(7), named_keys, std::stop_token{});
    REQUIRE(state_written.has_value());

    const block_store::lease finder = store.open_lease();
    const std::vector<digest> page_digests{page_digest(1), page_digest(2)};
    const found_state_type found = co_await store.find_state(finder, page_digests, std::stop_token{});
    REQUIRE(found.has_value());
    REQUIRE(found->has_value());
    REQUIRE((found->value().second == record(7)));
    REQUIRE(found->value().first == 1);

    event_loop::current()->stop();
}

TEST_CASE("a state written through the store is found through the store with the same record") {
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );
    rethrow(run_until_stopped(state_is_found_with_written_record(store)));
}

task<void> call_every_function_then_stop(default_block_store& store, bool& correct) {
    std::vector<std::thread::id> resumed_on;
    correct = co_await write_and_read_blocks(store, 1, 3, resumed_on);

    const block_store::lease writer = store.open_lease();
    const io_result_type written = co_await write_host_block(store, writer, 10);
    correct = correct && written.has_value();
    const std::vector<block_key> named_keys{key(10, 0)};
    const io_result_type
        state_written = co_await store.write_state(writer, page_digest(10), record(3), named_keys, std::stop_token{});
    correct = correct && state_written.has_value();
    const std::vector<digest> page_digests{page_digest(10)};
    const found_state_type found = co_await store.find_state(writer, page_digests, std::stop_token{});
    correct = correct && found.has_value() && found->has_value();
    store.release_blocks(writer, named_keys);
    correct = correct && store.statistics().state_hits == 1;

    event_loop::current()->stop();
}

TEST_CASE("the backing store is called from one thread only, which is not a calling thread") {
    memory_block_store memory;
    std::vector<std::thread::id> calling_threads;
    std::thread::id second_thread_id;
    bool second_thread_correct = false;
    bool main_thread_correct = false;
    {
        default_block_store store(
            small_descriptors(),
            core::testing::host_slab_bytes(),
            std::make_unique<thread_recording_block_store>(memory, calling_threads)
        );

        std::exception_ptr second_thread_panic;
        std::thread second_thread([&] {
            second_thread_id = std::this_thread::get_id();
            std::vector<std::thread::id> resumed_on;
            second_thread_panic = run_until_stopped(
                write_and_read_blocks_then_stop(store, 100, 3, resumed_on, second_thread_correct)
            );
        });
        second_thread.join();
        rethrow(second_thread_panic);

        rethrow(run_until_stopped(call_every_function_then_stop(store, main_thread_correct)));
    }

    REQUIRE(second_thread_correct);
    REQUIRE(main_thread_correct);
    REQUIRE(!calling_threads.empty());
    const std::thread::id store_thread_id = calling_threads.front();
    REQUIRE(std::ranges::all_of(calling_threads, [&](const std::thread::id& t) { return t == store_thread_id; }));
    REQUIRE(store_thread_id != std::this_thread::get_id());
    REQUIRE(store_thread_id != second_thread_id);
}

TEST_CASE("a task of the store completes on the event loop of its caller") {
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );

    std::vector<std::thread::id> main_resumed_on;
    bool main_correct = false;
    rethrow(run_until_stopped(write_and_read_blocks_then_stop(store, 1, 3, main_resumed_on, main_correct)));

    std::thread::id second_thread_id;
    std::vector<std::thread::id> second_resumed_on;
    bool second_correct = false;
    std::exception_ptr second_thread_panic;
    std::thread second_thread([&] {
        second_thread_id = std::this_thread::get_id();
        second_thread_panic = run_until_stopped(
            write_and_read_blocks_then_stop(store, 100, 3, second_resumed_on, second_correct)
        );
    });
    second_thread.join();
    rethrow(second_thread_panic);

    REQUIRE(main_correct);
    REQUIRE(second_correct);
    REQUIRE(main_resumed_on.size() == 6);
    REQUIRE(second_resumed_on.size() == 6);
    const std::thread::id main_thread_id = std::this_thread::get_id();
    REQUIRE(std::ranges::all_of(main_resumed_on, [&](const std::thread::id& t) { return t == main_thread_id; }));
    REQUIRE(std::ranges::all_of(second_resumed_on, [&](const std::thread::id& t) { return t == second_thread_id; }));
}

task<void> opened_lease_is_used_at_once(default_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const block_key written_key = key(1, 0);
    const std::vector<std::byte> content = block_content(1);
    const std::vector<std::size_t> sizes{content.size()};
    const std::vector<std::uintptr_t> sources{host_address(content)};
    const io_result_type written = co_await store.write_blocks(
        writer,
        std::span<const block_key>(&written_key, 1),
        sizes,
        sources,
        std::nullopt,
        std::stop_token{}
    );
    REQUIRE(written.has_value());

    const std::optional<std::vector<std::byte>> read = co_await read_host_block(store, writer, 1);
    REQUIRE((read == content));

    event_loop::current()->stop();
}

TEST_CASE("a lease that is opened and used at once works") {
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );
    rethrow(run_until_stopped(opened_lease_is_used_at_once(store)));
}

TEST_CASE("calls from two threads at the same time all complete with correct results") {
    constexpr std::size_t block_count = 50;
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );

    std::vector<std::thread::id> first_resumed_on;
    std::vector<std::thread::id> second_resumed_on;
    bool first_correct = false;
    bool second_correct = false;
    std::exception_ptr first_panic;
    std::exception_ptr second_panic;
    std::thread first_thread([&] {
        first_panic = run_until_stopped(
            write_and_read_blocks_then_stop(store, 1, block_count, first_resumed_on, first_correct)
        );
    });
    std::thread second_thread([&] {
        second_panic = run_until_stopped(
            write_and_read_blocks_then_stop(store, 1001, block_count, second_resumed_on, second_correct)
        );
    });
    first_thread.join();
    second_thread.join();
    rethrow(first_panic);
    rethrow(second_panic);

    REQUIRE(first_correct);
    REQUIRE(second_correct);
    REQUIRE(first_resumed_on.size() == 2 * block_count);
    REQUIRE(second_resumed_on.size() == 2 * block_count);
    const statistics_type counted = store.statistics();
    REQUIRE(counted.block_writes == 2 * block_count);
    REQUIRE(counted.block_hits == 2 * block_count);
    REQUIRE(counted.open_leases == 0);
}

task<void> released_blocks_and_closed_lease_reach_backing_store(default_block_store& store) {
    std::optional<block_store::lease> writer = store.open_lease();
    const io_result_type first_written = co_await write_host_block(store, *writer, 1);
    REQUIRE(first_written.has_value());
    const io_result_type second_written = co_await write_host_block(store, *writer, 2);
    REQUIRE(second_written.has_value());
    REQUIRE(store.statistics().stored_blocks == 2);

    const std::vector<block_key> released_keys{key(1, 0)};
    store.release_blocks(*writer, released_keys);
    const std::optional<std::vector<std::byte>> remaining = co_await read_host_block(store, *writer, 2);
    REQUIRE((remaining == block_content(2)));
    const statistics_type after_release = store.statistics();
    REQUIRE(after_release.stored_blocks == 1);
    REQUIRE(after_release.open_leases == 1);

    writer.reset();
    const block_store::lease finder = store.open_lease();
    const std::vector<digest> page_digests{page_digest(1)};
    const found_state_type found = co_await store.find_state(finder, page_digests, std::stop_token{});
    REQUIRE(found.has_value());
    const statistics_type after_close = store.statistics();
    REQUIRE(after_close.stored_blocks == 0);
    REQUIRE(after_close.open_leases == 1);

    event_loop::current()->stop();
}

TEST_CASE("release_blocks and the destruction of a lease reach the backing store") {
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<memory_block_store>()
    );
    rethrow(run_until_stopped(released_blocks_and_closed_lease_reach_backing_store(store)));
}

task<void> exercise_counters_then_stop(default_block_store& store, statistics_type& counted) {
    std::optional<block_store::lease> writer = store.open_lease();
    std::optional<block_store::lease> duplicate_writer = store.open_lease();
    const io_result_type first_written = co_await write_host_block(store, *writer, 1);
    REQUIRE(first_written.has_value());
    const io_result_type second_written = co_await write_host_block(store, *writer, 2);
    REQUIRE(second_written.has_value());
    const io_result_type duplicate_written = co_await write_host_block(store, *duplicate_writer, 2);
    REQUIRE(duplicate_written.has_value());

    const std::optional<std::vector<std::byte>> hit = co_await read_host_block(store, *writer, 1);
    REQUIRE(hit.has_value());
    const std::optional<std::vector<std::byte>> miss = co_await read_host_block(store, *writer, 3);
    REQUIRE(!miss.has_value());

    const std::vector<block_key> named_keys{key(1, 0)};
    const io_result_type
        state_written = co_await store.write_state(*writer, page_digest(1), record(5), named_keys, std::stop_token{});
    REQUIRE(state_written.has_value());
    const std::vector<digest> found_digests{page_digest(1)};
    const found_state_type found = co_await store.find_state(*writer, found_digests, std::stop_token{});
    REQUIRE(found.has_value());
    const std::vector<digest> missed_digests{page_digest(9)};
    const found_state_type missed = co_await store.find_state(*writer, missed_digests, std::stop_token{});
    REQUIRE(missed.has_value());

    duplicate_writer.reset();
    writer.reset();
    counted = store.statistics();

    event_loop::current()->stop();
}

TEST_CASE("statistics counts the calls of the store, and the stored blocks are the blocks of the backing store") {
    memory_block_store memory;
    statistics_type counted{};
    {
        default_block_store store(
            small_descriptors(),
            core::testing::host_slab_bytes(),
            std::make_unique<forwarding_block_store>(memory)
        );
        rethrow(run_until_stopped(exercise_counters_then_stop(store, counted)));
    }

    REQUIRE(counted.block_writes == 2);
    REQUIRE(counted.duplicate_block_writes == 1);
    REQUIRE(counted.block_hits == 1);
    REQUIRE(counted.block_misses == 1);
    REQUIRE(counted.state_writes == 1);
    REQUIRE(counted.state_hits == 1);
    REQUIRE(counted.state_misses == 1);
    REQUIRE(counted.stored_blocks == 1);
    REQUIRE(counted.open_leases == 0);
    REQUIRE(counted.stored_blocks == memory.statistics().stored_blocks);
}

task<void> backing_error_is_returned_unchanged(default_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const std::vector<block_key> written_keys{key(1, 0), key(2, 0)};
    const std::vector<std::byte> content = block_content(1);
    const std::vector<std::size_t> sizes{content.size(), content.size()};
    const std::vector<std::uintptr_t> sources{host_address(content), host_address(content)};
    const io_result_type
        written = co_await store.write_blocks(writer, written_keys, sizes, sources, std::nullopt, std::stop_token{});
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::no_memory);
    REQUIRE((written.error().keys == written_keys));

    event_loop::current()->stop();
}

TEST_CASE("an error of the backing store is returned unchanged") {
    memory_block_store memory;
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<refusing_block_store>(memory)
    );
    rethrow(run_until_stopped(backing_error_is_returned_unchanged(store)));
}

task<io_result_type> write_blocks_from(
    block_store& store,
    const block_store::lease& writer,
    std::span<const block_key> keys,
    std::span<const std::size_t> sizes,
    std::span<const std::uintptr_t> sources,
    std::stop_token cancellation
) {
    co_return co_await store.write_blocks(writer, keys, sizes, sources, std::nullopt, std::move(cancellation));
}

task<void> arguments_outlive_caller_vectors(default_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const std::vector<block_key> original_keys{key(1, 0), key(2, 0)};
    const std::vector<std::byte> content = block_content(1);
    std::optional<std::vector<block_key>> keys = original_keys;
    std::optional<std::vector<std::size_t>> sizes = std::vector<std::size_t>{content.size(), content.size()};
    std::optional<std::vector<std::uintptr_t>> sources = std::vector<std::uintptr_t>{
        host_address(content),
        host_address(content)
    };
    std::stop_source cancellation;

    const shared_task<io_result_type> started = event_loop::current()->spawn(
        write_blocks_from(store, writer, *keys, *sizes, *sources, cancellation.get_token())
    );
    co_await yield();
    *keys = std::vector<block_key>{key(7, 0), key(8, 0)};
    keys.reset();
    sizes.reset();
    sources.reset();
    cancellation.request_stop();

    const io_result_type written = co_await started;
    REQUIRE(!written.has_value());
    REQUIRE(written.error().cause == cause_type::cancelled);
    REQUIRE((written.error().keys == original_keys));

    event_loop::current()->stop();
}

TEST_CASE("the arguments of a call stay valid after the caller destroys its vectors") {
    memory_block_store memory;
    default_block_store store(
        small_descriptors(),
        core::testing::host_slab_bytes(),
        std::make_unique<stalling_block_store>(memory)
    );
    rethrow(run_until_stopped(arguments_outlive_caller_vectors(store)));
}

}  // namespace pulsarlm::testing
