#include "pulsarlm/core/threaded_block_store.hpp"

#include "pulsarlm/block_store_fixtures.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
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

namespace pulsarlm::core::testing {

using pulsarlm::testing::forwarding_block_store;
using pulsarlm::testing::key;
using pulsarlm::testing::memory_block_store;
using pulsarlm::testing::page_digest;
using pulsarlm::testing::record;
using pulsarlm::testing::refusing_block_store;
using pulsarlm::testing::rethrow;
using pulsarlm::testing::stalling_block_store;
using pulsarlm::testing::thread_recording_block_store;

using io_result_type = std::expected<void, block_store::block_store_io_error>;
/*!
 * @brief The index of the digest of a found state in the page digests of find_state, and the record of the state.
 */
using found_record_type = std::pair<std::size_t, std::vector<std::byte>>;
using found_state_type = std::expected<std::optional<found_record_type>, block_store::block_store_io_error>;
using cause_type = block_store::block_store_io_error::cause_type;
using statistics_type = block_store::statistics_type;

constexpr std::size_t host_block_bytes = 64;

std::vector<std::byte> block_content(std::uint64_t page) {
    return std::vector<std::byte>(host_block_bytes, std::byte{static_cast<std::uint8_t>(page % 251)});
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
    std::vector<std::byte> destination(host_block_bytes);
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

bool same_statistics(const statistics_type& a, const statistics_type& b) {
    return a.state_hits == b.state_hits && a.state_misses == b.state_misses && a.block_hits == b.block_hits &&
        a.block_misses == b.block_misses && a.block_writes == b.block_writes &&
        a.duplicate_block_writes == b.duplicate_block_writes && a.failed_block_writes == b.failed_block_writes &&
        a.state_writes == b.state_writes && a.failed_state_writes == b.failed_state_writes &&
        a.stored_blocks == b.stored_blocks && a.stored_block_bytes == b.stored_block_bytes &&
        a.stored_states == b.stored_states && a.open_leases == b.open_leases;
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

task<void> block_reads_back_with_written_bytes(threaded_block_store& store) {
    const block_store::lease writer = store.open_lease();
    const io_result_type written = co_await write_host_block(store, writer, 1);
    REQUIRE(written.has_value());

    const std::optional<std::vector<std::byte>> content = co_await read_host_block(store, writer, 1);
    REQUIRE(content.has_value());
    REQUIRE((*content == block_content(1)));

    event_loop::current()->stop();
}

TEST_CASE("a block written through the store is read back with the same bytes") {
    threaded_block_store store(std::make_unique<memory_block_store>());
    rethrow(run_until_stopped(block_reads_back_with_written_bytes(store)));
}

task<void> state_is_found_with_written_record(threaded_block_store& store) {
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
    threaded_block_store store(std::make_unique<memory_block_store>());
    rethrow(run_until_stopped(state_is_found_with_written_record(store)));
}

task<void> call_every_function_then_stop(threaded_block_store& store, bool& correct) {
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

TEST_CASE("the wrapped store is called from one thread only, which is not a calling thread") {
    memory_block_store memory;
    std::vector<std::thread::id> calling_threads;
    std::thread::id second_thread_id;
    bool second_thread_correct = false;
    bool main_thread_correct = false;
    {
        threaded_block_store store(std::make_unique<thread_recording_block_store>(memory, calling_threads));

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
    threaded_block_store store(std::make_unique<memory_block_store>());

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

task<void> opened_lease_is_used_at_once(threaded_block_store& store) {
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
    threaded_block_store store(std::make_unique<memory_block_store>());
    rethrow(run_until_stopped(opened_lease_is_used_at_once(store)));
}

TEST_CASE("calls from two threads at the same time all complete with correct results") {
    constexpr std::size_t block_count = 50;
    threaded_block_store store(std::make_unique<memory_block_store>());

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

task<void> released_blocks_and_closed_lease_reach_wrapped_store(threaded_block_store& store) {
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

TEST_CASE("release_blocks and the destruction of a lease reach the wrapped store") {
    threaded_block_store store(std::make_unique<memory_block_store>());
    rethrow(run_until_stopped(released_blocks_and_closed_lease_reach_wrapped_store(store)));
}

task<void> exercise_counters_then_stop(threaded_block_store& store, statistics_type& counted) {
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

TEST_CASE("statistics equals the statistics of the wrapped store") {
    memory_block_store memory;
    statistics_type counted{};
    {
        threaded_block_store store(std::make_unique<forwarding_block_store>(memory));
        rethrow(run_until_stopped(exercise_counters_then_stop(store, counted)));
    }

    const statistics_type wrapped_counted = memory.statistics();
    REQUIRE(counted.block_writes == 2);
    REQUIRE(counted.duplicate_block_writes == 1);
    REQUIRE(counted.block_misses == 1);
    REQUIRE(counted.state_hits == 1);
    REQUIRE(counted.state_misses == 1);
    REQUIRE(counted.stored_blocks == 1);
    REQUIRE(counted.open_leases == 0);
    REQUIRE(same_statistics(counted, wrapped_counted));
}

task<void> wrapped_error_is_returned_unchanged(threaded_block_store& store) {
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

TEST_CASE("an error of the wrapped store is returned unchanged") {
    memory_block_store memory;
    threaded_block_store store(std::make_unique<refusing_block_store>(memory));
    rethrow(run_until_stopped(wrapped_error_is_returned_unchanged(store)));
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

task<void> arguments_outlive_caller_vectors(threaded_block_store& store) {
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
    threaded_block_store store(std::make_unique<stalling_block_store>(memory));
    rethrow(run_until_stopped(arguments_outlive_caller_vectors(store)));
}

}  // namespace pulsarlm::core::testing
