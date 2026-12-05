#include "pulsarlm/core/block_cache.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

using ptr_type = block_cache::ptr_type;

/*!
 * @brief The layout id of the descriptor at position i. The ids are not the positions, so that the tests tell the two
 * apart.
 */
std::uint32_t layout_id(std::size_t position) {
    return static_cast<std::uint32_t>(7 + 10 * position);
}

std::vector<block_descriptor> descriptors_of(const std::vector<std::size_t>& layout_block_bytes) {
    std::vector<block_descriptor> descriptors;
    for (std::size_t position = 0; position < layout_block_bytes.size(); position++) {
        descriptors.push_back(kv_block_descriptor{layout_block_bytes[position], layout_id(position), 1});
    }
    return descriptors;
}

block_key key(std::uint64_t page, std::size_t position = 0) {
    return block_key{digest{0, page}, layout_id(position)};
}

ptr_type allocate(block_cache& cache, std::size_t position) {
    block_cache::allocation_result block = cache.allocate(layout_id(position));
    REQUIRE(block.has_value());
    return *block;
}

void require_no_free_slab(block_cache& cache, std::size_t position) {
    block_cache::allocation_result block = cache.allocate(layout_id(position));
    REQUIRE_FALSE(block.has_value());
    REQUIRE(block.error().cause == block_cache::allocation_error::cause_type::no_free_block);
}

at::Tensor block_bytes(ptr_type block, std::size_t bytes) {
    return at::from_blob(
        reinterpret_cast<void*>(block),
        {static_cast<std::int64_t>(bytes)},
        at::device(device).dtype(at::kByte)
    );
}

at::Tensor constant_bytes(std::size_t bytes, std::int64_t value) {
    return at::full({static_cast<std::int64_t>(bytes)}, value, at::dtype(at::kByte));
}

}  // namespace

TEST_CASE("a layout's consecutive blocks lie that layout's block bytes apart, whatever the order of the layouts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 2, slab / 4};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);
    const ptr_type half = allocate(cache, 0);
    REQUIRE(allocate(cache, 0) == half + slab / 2);
    const ptr_type quarter = allocate(cache, 1);
    for (std::size_t i = 1; i < 4; i++) {
        REQUIRE(allocate(cache, 1) == quarter + i * slab / 4);
    }
}

TEST_CASE("a block released by one layout is the next block of another layout with the same block bytes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 4, slab / 4};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 4; i++) {
        quarters.push_back(allocate(cache, 0));
    }
    cache.release(quarters[2]);
    REQUIRE(allocate(cache, 1) == quarters[2]);
}

TEST_CASE("allocate returns no_free_block when every slab contains a block with a reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    allocate(cache, 0);
    require_no_free_slab(cache, 0);
}

TEST_CASE("find returns nothing for a key that was never inserted") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
    allocate(cache, 0);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
}

TEST_CASE("find returns the inserted block, and nothing for a key that differs in digest or layout id") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 4, slab / 4};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 1);
    cache.insert(key(1, 1), block);
    REQUIRE(cache.find(key(1, 1)) == block);
    REQUIRE_FALSE(cache.find(block_key{digest{1, 1}, layout_id(1)}).has_value());
    REQUIRE_FALSE(cache.find(key(2, 1)).has_value());
    REQUIRE_FALSE(cache.find(key(1, 0)).has_value());
}

TEST_CASE(
    "insert of a key already associated with another block leaves the first association, and the second block "
    "is freed like a block with no key"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 2};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type first = allocate(cache, 0);
    const ptr_type second = allocate(cache, 0);
    REQUIRE(cache.insert(key(1), first));
    REQUIRE_FALSE(cache.insert(key(1), second));
    REQUIRE(cache.find(key(1)) == first);
    cache.release(second);
    REQUIRE(allocate(cache, 0) == second);
    REQUIRE(cache.find(key(1)) == first);
}

TEST_CASE("find adds a reference to the block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    cache.insert(key(1), block);
    REQUIRE(cache.find(key(1)) == block);
    cache.release(block);
    require_no_free_slab(cache, 0);
    cache.release(block);
    REQUIRE(allocate(cache, 0) == block);
}

TEST_CASE("a block released with no key is the next block its layout allocates") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    cache.release(block);
    REQUIRE(allocate(cache, 0) == block);
}

TEST_CASE("a block released with a key keeps its content, and find takes it back") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block_size = slab / 4;
    const std::vector<std::size_t> layout_block_bytes{block_size};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    fill(block, block_size, 7);
    cache.insert(key(1), block);
    cache.release(block);
    allocate(cache, 0);
    REQUIRE(cache.find(key(1)) == block);
    REQUIRE(at::equal(block_bytes(block, block_size).cpu(), constant_bytes(block_size, 7)));
}

TEST_CASE("find returns nothing once its pool hands out the released block again") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    cache.insert(key(1), block);
    cache.release(block);
    REQUIRE(allocate(cache, 0) == block);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
}

TEST_CASE(
    "find returns nothing for the released blocks of a slab that another layout's pool takes, and keeps the "
    "blocks of other slabs"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 2, slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);
    const ptr_type first = allocate(cache, 0);
    const ptr_type second = allocate(cache, 0);
    const ptr_type third = allocate(cache, 0);
    REQUIRE(third == first + slab);
    cache.insert(key(1), first);
    cache.insert(key(2), second);
    cache.insert(key(3), third);
    cache.release(first);
    cache.release(second);
    cache.release(third);
    allocate(cache, 1);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
    REQUIRE_FALSE(cache.find(key(2)).has_value());
    REQUIRE(cache.find(key(3)) == third);
}

TEST_CASE(
    "a slab leaving its pool removes the association of the block that straddles into it, and keeps the block "
    "before it"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block_size = 3 * slab / 4;
    const std::vector<std::size_t> layout_block_bytes{block_size, slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);
    const ptr_type inside = allocate(cache, 0);
    const ptr_type straddling = allocate(cache, 0);
    REQUIRE(straddling == inside + block_size);
    cache.insert(key(1), inside);
    cache.insert(key(2), straddling);
    cache.release(straddling);
    allocate(cache, 1);
    REQUIRE_FALSE(cache.find(key(2)).has_value());
    REQUIRE(cache.find(key(1)) == inside);
}

TEST_CASE("find takes a released block with a key back from its pool, so no allocation hands it out") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block_size = slab / 4;
    const std::vector<std::size_t> layout_block_bytes{block_size};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    fill(block, block_size, 5);
    cache.insert(key(1), block);
    cache.release(block);
    std::vector<ptr_type> others{allocate(cache, 0), allocate(cache, 0), allocate(cache, 0)};
    REQUIRE(std::ranges::find(others, block) == others.end());
    REQUIRE(cache.find(key(1)) == block);
    require_no_free_slab(cache, 0);
    REQUIRE(at::equal(block_bytes(block, block_size).cpu(), constant_bytes(block_size, 5)));
    cache.release(block);
    REQUIRE(allocate(cache, 0) == block);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
}

TEST_CASE("an evicted block allocated again removes no association made after its eviction") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 2, slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);
    const ptr_type first = allocate(cache, 0);
    const ptr_type second = allocate(cache, 0);
    cache.insert(key(1), first);
    cache.insert(key(2), second);
    cache.release(first);
    cache.release(second);
    const ptr_type unmapped = allocate(cache, 1);
    const ptr_type taken = allocate(cache, 1);
    REQUIRE_FALSE(cache.find(key(1)).has_value());
    REQUIRE(cache.insert(key(1), taken));
    cache.release(unmapped);
    REQUIRE(allocate(cache, 0) == first);
    REQUIRE(cache.find(key(1)) == taken);
}

TEST_CASE("a failed allocation erases the keys of the blocks it evicted before it failed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 4, 2 * slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);
    std::vector<ptr_type> quarters;
    for (std::uint64_t page = 0; page < 5; page++) {
        quarters.push_back(allocate(cache, 0));
        cache.insert(key(page), quarters.back());
    }
    for (ptr_type quarter : quarters) {
        cache.release(quarter);
    }
    {
        auto failing = fail_map_after(0);
        block_cache::allocation_result block = cache.allocate(layout_id(1));
        REQUIRE_FALSE(block.has_value());
        REQUIRE(block.error().cause == block_cache::allocation_error::cause_type::driver_error);
        REQUIRE(block.error().result == CUDA_ERROR_OUT_OF_MEMORY);
    }
    for (std::uint64_t page = 0; page < 4; page++) {
        REQUIRE_FALSE(cache.find(key(page)).has_value());
    }
    REQUIRE(cache.find(key(4)) == quarters[4]);
}

TEST_CASE("no allocation reuses a block with a reference, with or without a key") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block_size = slab / 2;
    const std::vector<std::size_t> layout_block_bytes{block_size, slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type keyed = allocate(cache, 0);
    const ptr_type unkeyed = allocate(cache, 0);
    fill(keyed, block_size, 1);
    fill(unkeyed, block_size, 2);
    cache.insert(key(1), keyed);
    require_no_free_slab(cache, 0);
    require_no_free_slab(cache, 1);
    REQUIRE(cache.find(key(1)) == keyed);
    REQUIRE(at::equal(block_bytes(keyed, block_size).cpu(), constant_bytes(block_size, 1)));
    REQUIRE(at::equal(block_bytes(unkeyed, block_size).cpu(), constant_bytes(block_size, 2)));
}

TEST_CASE("acquire adds a reference that a second release removes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type block = allocate(cache, 0);
    cache.acquire(block);
    cache.release(block);
    require_no_free_slab(cache, 0);
    cache.release(block);
    REQUIRE(allocate(cache, 0) == block);
}

TEST_CASE("statistics count allocations, hits, reclaims, misses and insert conflicts by layout") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 4, slab / 2};
    block_cache cache(device, descriptors_of(layout_block_bytes), 2 * slab);

    const block_cache::statistics_type initial = cache.statistics();
    REQUIRE((initial.allocations == std::vector<std::uint64_t>{0, 0}));
    REQUIRE(initial.referenced_blocks == 0);
    REQUIRE(initial.keyed_blocks == 0);
    REQUIRE(initial.allocator.pools.size() == 2);

    const ptr_type quarter = allocate(cache, 0);
    REQUIRE(cache.insert(key(1, 0), quarter));
    REQUIRE(cache.find(key(1, 0)) == quarter);
    REQUIRE_FALSE(cache.find(key(9, 1)).has_value());
    cache.release(quarter);
    cache.release(quarter);
    const block_cache::statistics_type released = cache.statistics();
    REQUIRE(released.referenced_blocks == 0);
    REQUIRE(released.keyed_blocks == 1);

    REQUIRE(cache.find(key(1, 0)) == quarter);
    const ptr_type first_half = allocate(cache, 1);
    const ptr_type second_half = allocate(cache, 1);
    REQUIRE(cache.insert(key(2, 1), first_half));
    REQUIRE_FALSE(cache.insert(key(2, 1), second_half));

    const block_cache::statistics_type statistics = cache.statistics();
    REQUIRE((statistics.allocations == std::vector<std::uint64_t>{1, 2}));
    REQUIRE((statistics.failed_allocations == std::vector<std::uint64_t>{0, 0}));
    REQUIRE((statistics.cache_hits == std::vector<std::uint64_t>{2, 0}));
    REQUIRE((statistics.cache_reclaims == std::vector<std::uint64_t>{1, 0}));
    REQUIRE((statistics.cache_misses == std::vector<std::uint64_t>{0, 1}));
    REQUIRE((statistics.insert_conflicts == std::vector<std::uint64_t>{0, 1}));
    REQUIRE(statistics.referenced_blocks == 3);
    REQUIRE(statistics.keyed_blocks == 2);
}

TEST_CASE("statistics count evicted keys by layout, evicted blocks, failed allocations and driver errors") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 2, slab};
    block_cache cache(device, descriptors_of(layout_block_bytes), slab);
    const ptr_type first = allocate(cache, 0);
    const ptr_type second = allocate(cache, 0);
    cache.insert(key(1, 0), first);
    cache.insert(key(2, 0), second);
    cache.release(first);
    cache.release(second);
    const ptr_type whole = allocate(cache, 1);
    require_no_free_slab(cache, 1);
    cache.release(whole);
    {
        auto failing = fail_map_after(0);
        block_cache::allocation_result block = cache.allocate(layout_id(0));
        REQUIRE_FALSE(block.has_value());
        REQUIRE(block.error().cause == block_cache::allocation_error::cause_type::driver_error);
    }

    const block_cache::statistics_type statistics = cache.statistics();
    REQUIRE((statistics.allocations == std::vector<std::uint64_t>{2, 1}));
    REQUIRE((statistics.failed_allocations == std::vector<std::uint64_t>{0, 1}));
    REQUIRE((statistics.evicted_keys == std::vector<std::uint64_t>{2, 0}));
    REQUIRE(statistics.driver_errors == 1);
    REQUIRE(statistics.evicted_blocks == 6);
    REQUIRE(statistics.referenced_blocks == 0);
    REQUIRE(statistics.keyed_blocks == 0);
}

TEST_CASE("a layout's block takes the smallest size class that holds its bytes, and layouts of one size share a pool") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> layout_block_bytes{slab / 4 - 100, slab / 4, 129, 1};
    block_cache cache(device, descriptors_of(layout_block_bytes), 4 * slab);
    const ptr_type first = allocate(cache, 0);
    REQUIRE(allocate(cache, 1) == first + slab / 4);
    const ptr_type small = allocate(cache, 2);
    REQUIRE(allocate(cache, 2) == small + 160);
    const ptr_type smallest = allocate(cache, 3);
    REQUIRE(allocate(cache, 3) == smallest + 128);

    const block_cache::statistics_type statistics = cache.statistics();
    std::vector<std::size_t> pool_block_bytes;
    for (const auto& pool : statistics.allocator.pools) {
        pool_block_bytes.push_back(pool.block_bytes);
    }
    std::ranges::sort(pool_block_bytes);
    REQUIRE((pool_block_bytes == std::vector<std::size_t>{128, 160, slab / 4}));
}

}  // namespace pulsarlm::core::testing
