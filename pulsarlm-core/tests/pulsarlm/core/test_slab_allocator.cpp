#include "pulsarlm/core/slab_allocator.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

using ptr_type = slab_allocator::ptr_type;
using ptr_range_type = slab_allocator::ptr_range_type;

std::vector<ptr_range_type> evictions;

void record_eviction(ptr_range_type range) {
    evictions.push_back(range);
}

struct recorded_allocation {
    slab_allocator::allocation_result block;
    std::vector<ptr_range_type> evicted_blocks;
};

recorded_allocation allocate_recorded(slab_allocator& slabs, std::size_t size) {
    evictions.clear();
    slab_allocator::allocation_result block = slabs.allocate(size);
    return {block, evictions};
}

std::vector<ptr_type> sorted(const std::vector<ptr_range_type>& ranges) {
    std::vector<ptr_type> blocks;
    for (const ptr_range_type& range : ranges) {
        blocks.insert(blocks.end(), range.begin(), range.end());
    }
    std::ranges::sort(blocks);
    return blocks;
}

using block_runs = std::vector<std::vector<ptr_type>>;

block_runs runs(const std::vector<ptr_range_type>& ranges) {
    block_runs blocks;
    for (const ptr_range_type& range : ranges) {
        blocks.emplace_back(range.begin(), range.end());
    }
    std::ranges::sort(blocks);
    return blocks;
}

ptr_type allocate(slab_allocator& slabs, std::size_t size) {
    recorded_allocation result = allocate_recorded(slabs, size);
    REQUIRE(result.block.has_value());
    REQUIRE(std::ranges::contains(sorted(result.evicted_blocks), *result.block));
    return *result.block;
}

void require_no_free_slab(slab_allocator& slabs, std::size_t size) {
    recorded_allocation result = allocate_recorded(slabs, size);
    REQUIRE_FALSE(result.block.has_value());
    REQUIRE(result.block.error().cause == slab_allocator::allocation_error::cause_type::no_free_slab);
    REQUIRE(result.block.error().result == CUDA_SUCCESS);
    REQUIRE(result.evicted_blocks.empty());
}

std::vector<ptr_type> quarters_of(ptr_type slab_start, std::size_t slab) {
    return {slab_start, slab_start + slab / 4, slab_start + slab / 2, slab_start + 3 * slab / 4};
}

bool in_pool(const slab_allocator& slabs, std::size_t size_class_id, std::size_t pool_bytes, ptr_type ptr) {
    ptr_type start = slabs.pool_ptr(size_class_id);
    return ptr >= start && ptr < start + std::bit_ceil(pool_bytes);
}

std::vector<ptr_range_type> require_driver_error(slab_allocator& slabs, std::size_t size, CUresult expected) {
    recorded_allocation result = allocate_recorded(slabs, size);
    REQUIRE_FALSE(result.block.has_value());
    REQUIRE(result.block.error().cause == slab_allocator::allocation_error::cause_type::driver_error);
    REQUIRE(result.block.error().result == expected);
    return result.evicted_blocks;
}

void fill_host(ptr_type ptr, std::size_t bytes, unsigned char value) {
    std::memset(reinterpret_cast<void*>(ptr), value, bytes);
}

bool host_contains_only(ptr_type ptr, std::size_t bytes, unsigned char value) {
    const unsigned char* data = reinterpret_cast<const unsigned char*>(ptr);
    for (std::size_t i = 0; i < bytes; i++) {
        if (data[i] != value) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("each pool's window is the pool size rounded up to a power of two, aligned to that size") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab / 2, slab};
    slab_allocator slabs(device, size_classes, 3 * slab, record_eviction);
    const std::size_t window = 4 * slab;
    REQUIRE(slabs.pool_ptr(0) % window == 0);
    REQUIRE(slabs.pool_ptr(1) - slabs.pool_ptr(0) == window);
    REQUIRE(slabs.pool_ptr(2) - slabs.pool_ptr(1) == window);
}

TEST_CASE("construction creates the slabs, and destruction gives their memory back") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t slab_count = 16;
    const std::vector<std::size_t> size_classes{slab};
    const std::size_t before = free_device_bytes();
    {
        slab_allocator slabs(device, size_classes, slab_count * slab, record_eviction);
        REQUIRE(before - free_device_bytes() >= slab_count * slab);
    }
    REQUIRE(free_device_bytes() + slab >= before);
}

TEST_CASE("allocate takes the smallest size class that holds the size, whatever the order of the classes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 2 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab / 4};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    REQUIRE(in_pool(slabs, 1, pool_bytes, allocate(slabs, slab / 4)));
    REQUIRE(in_pool(slabs, 0, pool_bytes, allocate(slabs, slab / 4 + 1)));
    REQUIRE(in_pool(slabs, 1, pool_bytes, allocate(slabs, 1)));
    REQUIRE(in_pool(slabs, 0, pool_bytes, allocate(slabs, slab / 2)));
}

TEST_CASE("blocks start at multiples of their size class, including one that becomes whole with the next slab") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 8;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    std::set<ptr_type> ptrs;
    for (std::size_t i = 0; i < 5; i++) {
        ptrs.insert(allocate(slabs, block));
    }
    std::set<ptr_type> expected;
    for (std::size_t i = 0; i < 5; i++) {
        expected.insert(slabs.pool_ptr(0) + i * block);
    }
    REQUIRE(ptrs == expected);
    require_no_free_slab(slabs, block);
}

TEST_CASE("one slab of quarter-slab blocks hands out its four blocks lowest first, and a fifth allocation fails") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    std::vector<ptr_type> ptrs;
    for (std::size_t i = 0; i < 4; i++) {
        ptrs.push_back(allocate(slabs, slab / 4));
    }
    REQUIRE(ptrs == quarters_of(slabs.pool_ptr(0), slab));
    require_no_free_slab(slabs, slab / 4);
}

TEST_CASE("a pool hands out its least recently freed block first") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    std::vector<ptr_type> blocks;
    for (std::size_t i = 0; i < 4; i++) {
        blocks.push_back(allocate(slabs, slab / 4));
    }
    slabs.free(blocks[2]);
    slabs.free(blocks[0]);
    REQUIRE(allocate(slabs, slab / 4) == blocks[2]);
    REQUIRE(allocate(slabs, slab / 4) == blocks[0]);
    require_no_free_slab(slabs, slab / 4);
}

TEST_CASE("a freed block that its pool hands out again is the allocation's only evicted block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    const ptr_type block = allocate(slabs, slab);
    slabs.free(block);
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    REQUIRE(*result.block == block);
    REQUIRE((runs(result.evicted_blocks) == block_runs{{block}}));
}

TEST_CASE("an allocation from a newly mapped slab or from the free list evicts only the allocated block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 2};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    recorded_allocation first = allocate_recorded(slabs, slab / 2);
    REQUIRE(first.block.has_value());
    REQUIRE((runs(first.evicted_blocks) == block_runs{{*first.block}}));
    recorded_allocation second = allocate_recorded(slabs, slab / 2);
    REQUIRE(second.block.has_value());
    REQUIRE(*second.block == *first.block + slab / 2);
    REQUIRE((runs(second.evicted_blocks) == block_runs{{*second.block}}));
}

TEST_CASE("a pool reuses its free block before it maps another slab") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    ptr_type block = allocate(slabs, slab);
    slabs.free(block);
    REQUIRE(allocate(slabs, slab) == block);
}

TEST_CASE("an allocated block is readable and writable from the device, including one that straddles two slabs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    fill(allocate(slabs, block), block, 1);
    fill(allocate(slabs, block), block, 2);
}

TEST_CASE("two slabs of three-quarter-slab blocks hold two blocks, one of them across the slab boundary") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    std::set<ptr_type> ptrs{allocate(slabs, block), allocate(slabs, block)};
    REQUIRE((ptrs == std::set<ptr_type>{slabs.pool_ptr(0), slabs.pool_ptr(0) + block}));
    require_no_free_slab(slabs, block);
}

TEST_CASE("a block larger than a slab maps as many slabs as it covers") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 3 * slab, record_eviction);
    ptr_type first = allocate(slabs, block);
    ptr_type second = allocate(slabs, block);
    REQUIRE(first == slabs.pool_ptr(0));
    REQUIRE(second == slabs.pool_ptr(0) + block);
    fill(first, block, 3);
    fill(second, block, 4);
    require_no_free_slab(slabs, block);
}

TEST_CASE("allocate maps an unmapped slab before it takes a mapped free slab from another pool") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 2 * slab;
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    slabs.free(allocate(slabs, slab / 4));
    REQUIRE(in_pool(slabs, 1, pool_bytes, allocate(slabs, slab)));
}

TEST_CASE("a slab taken from another pool evicts every block of that slab, and the allocated block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = slab;
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    slabs.free(allocate(slabs, slab / 4));
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    REQUIRE(in_pool(slabs, 1, pool_bytes, *result.block));
    REQUIRE((runs(result.evicted_blocks) == block_runs{quarters_of(slabs.pool_ptr(0), slab), {*result.block}}));
}

TEST_CASE("taking a slab that was never mapped evicts no block of the position the slab leaves") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    REQUIRE(*result.block == slabs.pool_ptr(1));
    REQUIRE((runs(result.evicted_blocks) == block_runs{{*result.block}}));
}

TEST_CASE("eviction removes the blocks from their old pool") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    slabs.free(allocate(slabs, slab / 4));
    REQUIRE(slabs.allocate(slab).has_value());
    require_no_free_slab(slabs, slab / 4);
}

TEST_CASE("a block larger than a slab can take several slabs, and every one of them reports its evictions") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 2 * slab;
    const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 5; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    for (ptr_type quarter : quarters) {
        slabs.free(quarter);
    }
    recorded_allocation result = allocate_recorded(slabs, 2 * slab);
    REQUIRE(result.block.has_value());
    REQUIRE(*result.block == slabs.pool_ptr(1));
    std::vector<ptr_type> expected = quarters_of(slabs.pool_ptr(0), slab);
    std::vector<ptr_type> second_slab = quarters_of(slabs.pool_ptr(0) + slab, slab);
    expected.insert(expected.end(), second_slab.begin(), second_slab.end());
    REQUIRE((runs(result.evicted_blocks) == block_runs{expected, {*result.block}}));
}

TEST_CASE("an allocation that needs more free slabs than exist fails without evicting anything") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    const ptr_type second_slab = slabs.pool_ptr(0) + slab;
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 5; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    REQUIRE(quarters[4] >= second_slab);
    slabs.free(quarters[4]);
    require_no_free_slab(slabs, 2 * slab);
    ptr_type next = allocate(slabs, slab / 4);
    REQUIRE(next >= second_slab);
    REQUIRE(next < second_slab + slab);
    REQUIRE(slabs.reclaim(quarters[4]));
}

TEST_CASE("the slab capacity rounds the pool size down to whole slabs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 5 * slab / 2;
    const std::vector<std::size_t> size_classes{slab, slab / 2};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    REQUIRE(slabs.pool_ptr(1) - slabs.pool_ptr(0) == 4 * slab);
    allocate(slabs, slab);
    allocate(slabs, slab);
    require_no_free_slab(slabs, slab);
}

TEST_CASE("a slab with an allocated block stays in its pool until the block is freed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    ptr_type kept = allocate(slabs, slab / 4);
    slabs.free(allocate(slabs, slab / 4));
    require_no_free_slab(slabs, slab);
    slabs.free(kept);
    REQUIRE(slabs.allocate(slab).has_value());
}

TEST_CASE("handing out a free block from the pool's free list pins its slab again") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    slabs.free(allocate(slabs, slab / 4));
    ptr_type block = allocate(slabs, slab / 4);
    REQUIRE(block >= slabs.pool_ptr(0));
    REQUIRE(block < slabs.pool_ptr(0) + slab);
    require_no_free_slab(slabs, slab);
}

TEST_CASE("reclaim pins the block's slab again") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    ptr_type block = allocate(slabs, slab / 4);
    slabs.free(block);
    REQUIRE(slabs.reclaim(block));
    require_no_free_slab(slabs, slab);
}

TEST_CASE("an allocated straddling block pins both slabs it covers") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    REQUIRE(straddling == slabs.pool_ptr(0) + block);
    slabs.free(inside);
    require_no_free_slab(slabs, slab);
}

TEST_CASE("reclaiming a free straddling block pins both slabs it covers") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(inside);
    slabs.free(straddling);
    REQUIRE(slabs.reclaim(straddling));
    require_no_free_slab(slabs, slab);
}

TEST_CASE(
    "a slab taken from another pool evicts every block that overlaps it, including the block that straddles into it"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 2 * slab;
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    REQUIRE(inside == start);
    REQUIRE(straddling == start + block);
    slabs.free(straddling);

    recorded_allocation second = allocate_recorded(slabs, slab);
    REQUIRE(second.block.has_value());
    REQUIRE(in_pool(slabs, 1, pool_bytes, *second.block));
    REQUIRE((runs(second.evicted_blocks) == block_runs{{straddling}, {*second.block}}));

    slabs.free(inside);
    recorded_allocation first = allocate_recorded(slabs, slab);
    REQUIRE(first.block.has_value());
    REQUIRE((runs(first.evicted_blocks) == block_runs{{inside, straddling}, {*first.block}}));
}

TEST_CASE("allocate takes the least recently freed slab when every slab is mapped") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    std::vector<ptr_type> halves{allocate(slabs, slab / 2), allocate(slabs, slab / 2)};
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 4; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    allocate(slabs, slab);
    for (ptr_type quarter : quarters) {
        slabs.free(quarter);
    }
    for (ptr_type half : halves) {
        slabs.free(half);
    }
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    REQUIRE(in_pool(slabs, 2, pool_bytes, *result.block));
    std::ranges::sort(quarters);
    REQUIRE((runs(result.evicted_blocks) == block_runs{quarters, {*result.block}}));
}

TEST_CASE("a slab freed again after a reclaim counts as the most recently freed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    std::vector<ptr_type> halves{allocate(slabs, slab / 2), allocate(slabs, slab / 2)};
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 4; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    allocate(slabs, slab);
    for (ptr_type quarter : quarters) {
        slabs.free(quarter);
    }
    for (ptr_type half : halves) {
        slabs.free(half);
    }
    REQUIRE(slabs.reclaim(quarters[0]));
    slabs.free(quarters[0]);
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    std::ranges::sort(halves);
    REQUIRE((runs(result.evicted_blocks) == block_runs{halves, {*result.block}}));
}

TEST_CASE("a pool maps a returning slab at the position another pool emptied, before any position it never used") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type first = allocate(slabs, slab / 2);
    ptr_type second = allocate(slabs, slab / 2);
    ptr_type third = allocate(slabs, slab / 2);
    REQUIRE(std::max(first, second) < start + slab);
    REQUIRE(third >= start + slab);
    REQUIRE(third < start + 2 * slab);
    allocate(slabs, slab);
    slabs.free(first);
    slabs.free(second);

    recorded_allocation whole = allocate_recorded(slabs, slab);
    REQUIRE(whole.block.has_value());
    REQUIRE((runs(whole.evicted_blocks) == block_runs{{start, start + slab / 2}, {*whole.block}}));
    slabs.free(*whole.block);

    ptr_type fourth = allocate(slabs, slab / 2);
    REQUIRE(fourth >= start + slab);
    REQUIRE(fourth < start + 2 * slab);
    recorded_allocation returning = allocate_recorded(slabs, slab / 2);
    REQUIRE(returning.block.has_value());
    REQUIRE(*returning.block >= start);
    REQUIRE(*returning.block < start + slab);
    REQUIRE((runs(returning.evicted_blocks) == block_runs{{*returning.block}, {*whole.block}}));
}

TEST_CASE("reclaim takes back a freed block that no allocation reused") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    std::vector<ptr_type> blocks;
    for (std::size_t i = 0; i < 4; i++) {
        blocks.push_back(allocate(slabs, slab / 4));
    }
    slabs.free(blocks[0]);
    slabs.free(blocks[3]);
    REQUIRE(slabs.reclaim(blocks[0]));
    REQUIRE(allocate(slabs, slab / 4) == blocks[3]);
    require_no_free_slab(slabs, slab / 4);
}

TEST_CASE("reclaim fails for a freed block that another allocation took") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    std::vector<ptr_type> blocks;
    for (std::size_t i = 0; i < 4; i++) {
        blocks.push_back(allocate(slabs, slab / 4));
    }
    slabs.free(blocks[2]);
    REQUIRE(allocate(slabs, slab / 4) == blocks[2]);
    REQUIRE_FALSE(slabs.reclaim(blocks[2]));
}

TEST_CASE("a straddling block takes one free slab for the position it lacks, next to a slab with an allocated block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    REQUIRE(allocate(slabs, block) == start);
    ptr_type whole = allocate(slabs, slab);
    slabs.free(whole);

    recorded_allocation straddling = allocate_recorded(slabs, block);
    REQUIRE(straddling.block.has_value());
    REQUIRE(*straddling.block == start + block);
    REQUIRE((runs(straddling.evicted_blocks) == block_runs{{*straddling.block}, {whole}}));
    require_no_free_slab(slabs, block);
}

TEST_CASE("a block larger than a slab fills the position another pool emptied and keeps the slab it shares") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 4 * slab;
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type first = allocate(slabs, block);
    ptr_type second = allocate(slabs, block);
    REQUIRE(first == start);
    REQUIRE(second == start + block);
    slabs.free(first);

    ptr_type unmapped = allocate(slabs, slab);
    REQUIRE(in_pool(slabs, 1, pool_bytes, unmapped));
    recorded_allocation taken = allocate_recorded(slabs, slab);
    REQUIRE(taken.block.has_value());
    REQUIRE((runs(taken.evicted_blocks) == block_runs{{first}, {*taken.block}}));

    require_no_free_slab(slabs, block);
    slabs.free(unmapped);
    recorded_allocation returning = allocate_recorded(slabs, block);
    REQUIRE(returning.block.has_value());
    REQUIRE(*returning.block == first);
    REQUIRE((runs(returning.evicted_blocks) == block_runs{{first}, {unmapped}}));
    fill(*returning.block, block, 5);
}

TEST_CASE("a pool takes its own free slab that holds no whole block, remapping it to the lowest empty slab position") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(inside);
    slabs.free(straddling);

    recorded_allocation whole = allocate_recorded(slabs, slab);
    REQUIRE(whole.block.has_value());
    REQUIRE((runs(whole.evicted_blocks) == block_runs{{inside, straddling}, {*whole.block}}));

    REQUIRE(allocate(slabs, block) == start);
    fill(start, block, 6);
    require_no_free_slab(slabs, block);
}

TEST_CASE("a slab entering a pool takes the lowest empty position, not the most recently emptied one") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab, slab / 2};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    std::vector<ptr_type> wholes{allocate(slabs, slab), allocate(slabs, slab), allocate(slabs, slab)};
    REQUIRE((wholes == std::vector<ptr_type>{start, start + slab, start + 2 * slab}));
    slabs.free(wholes[0]);
    slabs.free(wholes[2]);

    recorded_allocation first_half = allocate_recorded(slabs, slab / 2);
    REQUIRE(first_half.block.has_value());
    REQUIRE((runs(first_half.evicted_blocks) == block_runs{{wholes[0]}, {*first_half.block}}));
    ptr_type second_half = allocate(slabs, slab / 2);
    recorded_allocation third_half = allocate_recorded(slabs, slab / 2);
    REQUIRE(third_half.block.has_value());
    REQUIRE((runs(third_half.evicted_blocks) == block_runs{{wholes[2]}, {*third_half.block}}));
    slabs.free(*first_half.block);
    slabs.free(second_half);

    recorded_allocation returning = allocate_recorded(slabs, slab);
    REQUIRE(returning.block.has_value());
    REQUIRE(*returning.block == start);
    REQUIRE((runs(returning.evicted_blocks) == block_runs{{start}, {*first_half.block, second_half}}));
}

TEST_CASE("a pool hands out every block once while it maps slabs that share a block with their neighbours") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 8;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 8 * slab, record_eviction);
    std::set<ptr_type> ptrs;
    const std::size_t block_count = 8 * slab / block;
    for (std::size_t i = 0; i < block_count; i++) {
        ptrs.insert(allocate(slabs, block));
    }
    REQUIRE(ptrs.size() == block_count);
    REQUIRE(*ptrs.rbegin() + block <= slabs.pool_ptr(0) + 8 * slab);
    require_no_free_slab(slabs, block);
}

TEST_CASE("a free slab that the new block overlaps stays in place and is never remapped") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 4 * slab;
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, pool_bytes, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type first = allocate(slabs, block);
    ptr_type second = allocate(slabs, block);
    slabs.free(second);
    ptr_type unmapped = allocate(slabs, slab);
    recorded_allocation takes_third = allocate_recorded(slabs, slab);
    REQUIRE(takes_third.block.has_value());
    REQUIRE((runs(takes_third.evicted_blocks) == block_runs{{second}, {*takes_third.block}}));
    slabs.free(first);
    recorded_allocation takes_first = allocate_recorded(slabs, slab);
    REQUIRE(takes_first.block.has_value());
    REQUIRE((runs(takes_first.evicted_blocks) == block_runs{{first}, {*takes_first.block}}));

    require_no_free_slab(slabs, block);
    slabs.free(unmapped);
    recorded_allocation returning = allocate_recorded(slabs, block);
    REQUIRE(returning.block.has_value());
    REQUIRE(*returning.block == start);
    REQUIRE((runs(returning.evicted_blocks) == block_runs{{start}, {unmapped}}));
    fill(start, block, 7);
}

TEST_CASE("an unmapped slab already at an empty slab position of the new block maps in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    ptr_type whole = allocate(slabs, slab);
    require_no_free_slab(slabs, block);
    slabs.free(whole);
    recorded_allocation spanning = allocate_recorded(slabs, block);
    REQUIRE(spanning.block.has_value());
    REQUIRE(*spanning.block == slabs.pool_ptr(0));
    REQUIRE((runs(spanning.evicted_blocks) == block_runs{{*spanning.block}, {whole}}));
    fill(*spanning.block, block, 8);
}

TEST_CASE("mapping a position again next to a mapped neighbour hands out each block that becomes whole once") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 3 * slab, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    std::vector<ptr_type> blocks;
    for (std::size_t i = 0; i < 4; i++) {
        blocks.push_back(allocate(slabs, block));
    }
    REQUIRE((blocks == std::vector<ptr_type>{start, start + block, start + 2 * block, start + 3 * block}));
    slabs.free(blocks[1]);
    slabs.free(blocks[2]);
    recorded_allocation whole = allocate_recorded(slabs, slab);
    REQUIRE(whole.block.has_value());
    REQUIRE((runs(whole.evicted_blocks) == block_runs{{blocks[1], blocks[2]}, {*whole.block}}));
    slabs.free(*whole.block);

    recorded_allocation returning = allocate_recorded(slabs, block);
    REQUIRE(returning.block.has_value());
    REQUIRE(*returning.block == blocks[1]);
    REQUIRE((runs(returning.evicted_blocks) == block_runs{{blocks[1]}, {*whole.block}}));
    REQUIRE(allocate(slabs, block) == blocks[2]);
    require_no_free_slab(slabs, block);
}

TEST_CASE("a block that would end past the window fails even while a slab is free, and leaves the slab free") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 4 * slab, record_eviction);
    allocate(slabs, block);
    allocate(slabs, block);
    require_no_free_slab(slabs, block);
    allocate(slabs, slab);
}

TEST_CASE("a straddling block evicted through both of its slabs in one allocation appears once, in one run") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, 2 * slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(straddling);
    slabs.free(inside);
    recorded_allocation result = allocate_recorded(slabs, 2 * slab);
    REQUIRE(result.block.has_value());
    REQUIRE((runs(result.evicted_blocks) == block_runs{{inside, straddling}, {*result.block}}));
}

TEST_CASE("blocks evicted from separate slabs of one pool, or from separate pools, stay separate runs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    SECTION("two slabs of one pool with a pinned slab between them") {
        const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
        slab_allocator slabs(device, size_classes, 3 * slab, record_eviction);
        std::vector<ptr_type> quarters;
        for (std::size_t i = 0; i < 12; i++) {
            quarters.push_back(allocate(slabs, slab / 4));
        }
        for (std::size_t i : {0, 1, 2, 3, 8, 9, 10, 11}) {
            slabs.free(quarters[i]);
        }
        recorded_allocation result = allocate_recorded(slabs, 2 * slab);
        REQUIRE(result.block.has_value());
        const ptr_type start = slabs.pool_ptr(0);
        REQUIRE(
            (runs(result.evicted_blocks) ==
             block_runs{quarters_of(start, slab), quarters_of(start + 2 * slab, slab), {*result.block}})
        );
    }
    SECTION("one slab from each of two pools") {
        const std::vector<std::size_t> size_classes{slab / 4, slab / 2, 2 * slab};
        slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
        slabs.free(allocate(slabs, slab / 4));
        slabs.free(allocate(slabs, slab / 2));
        recorded_allocation result = allocate_recorded(slabs, 2 * slab);
        REQUIRE(result.block.has_value());
        const ptr_type halves = slabs.pool_ptr(1);
        REQUIRE(
            (runs(result.evicted_blocks) ==
             block_runs{quarters_of(slabs.pool_ptr(0), slab), {halves, halves + slab / 2}, {*result.block}})
        );
    }
}

TEST_CASE("a failed allocation keeps the least recently freed order of the free slabs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab / 2, slab, 3 * slab};
    slab_allocator slabs(device, size_classes, 3 * slab, record_eviction);
    ptr_type quarter = allocate(slabs, slab / 4);
    ptr_type half = allocate(slabs, slab / 2);
    allocate(slabs, slab);
    slabs.free(half);
    slabs.free(quarter);
    require_no_free_slab(slabs, 3 * slab);
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    const ptr_type halves = slabs.pool_ptr(1);
    REQUIRE((runs(result.evicted_blocks) == block_runs{{halves, halves + slab / 2}, {*result.block}}));
}

TEST_CASE("destruction gives back the memory of slabs mapped in several pools") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t slab_count = 16;
    const std::vector<std::size_t> size_classes{slab / 4, slab, 3 * slab / 4};
    const std::size_t before = free_device_bytes();
    {
        slab_allocator slabs(device, size_classes, slab_count * slab, record_eviction);
        slabs.free(allocate(slabs, slab / 4));
        allocate(slabs, 3 * slab / 4);
        for (std::size_t i = 0; i < slab_count - 2; i++) {
            allocate(slabs, slab);
        }
        recorded_allocation moved = allocate_recorded(slabs, slab);
        REQUIRE(moved.block.has_value());
        REQUIRE_FALSE(moved.evicted_blocks.empty());
    }
    REQUIRE(free_device_bytes() + slab >= before);
}

TEST_CASE("a failed map returns the driver error and leaves the slab for the next allocation") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    {
        auto failing = fail_map_after(0);
        REQUIRE(sorted(require_driver_error(slabs, slab, CUDA_ERROR_OUT_OF_MEMORY)).empty());
    }
    REQUIRE(allocate(slabs, slab) == slabs.pool_ptr(0));
    fill(slabs.pool_ptr(0), slab, 9);
}

TEST_CASE("a failed access grant unmaps the slab and leaves it for the next allocation") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    {
        auto failing = fail_set_access();
        REQUIRE(sorted(require_driver_error(slabs, slab, CUDA_ERROR_INVALID_VALUE)).empty());
    }
    REQUIRE(allocate(slabs, slab) == slabs.pool_ptr(0));
    fill(slabs.pool_ptr(0), slab, 10);
}

TEST_CASE("a map that fails partway through a block larger than a slab keeps the slab mapped before it") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab / 2};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    {
        auto failing = fail_map_after(1);
        require_driver_error(slabs, block, CUDA_ERROR_OUT_OF_MEMORY);
    }
    REQUIRE(allocate(slabs, block) == slabs.pool_ptr(0));
    fill(slabs.pool_ptr(0), block, 11);
}

TEST_CASE("a failed map reports the blocks evicted before it, and puts back the free slabs it did not use") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    const ptr_type start = slabs.pool_ptr(0);
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 5; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    for (ptr_type quarter : quarters) {
        slabs.free(quarter);
    }
    {
        auto failing = fail_map_after(0);
        std::vector<ptr_range_type> evicted = require_driver_error(slabs, 2 * slab, CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE((runs(evicted) == block_runs{quarters_of(start, slab)}));
    }
    recorded_allocation result = allocate_recorded(slabs, 2 * slab);
    REQUIRE(result.block.has_value());
    REQUIRE(*result.block == slabs.pool_ptr(1));
    REQUIRE((runs(result.evicted_blocks) == block_runs{quarters_of(start + slab, slab), {*result.block}}));
    fill(*result.block, 2 * slab, 12);
}

TEST_CASE("a failed unmap evicts no block and leaves the slab for a later allocation") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    const ptr_type quarter = allocate(slabs, slab / 4);
    slabs.free(quarter);
    {
        auto failing = fail_unmap();
        REQUIRE(require_driver_error(slabs, slab, CUDA_ERROR_INVALID_VALUE).empty());
    }
    slab_allocator::statistics_type statistics = slabs.statistics();
    REQUIRE(statistics.free_slabs == 1);
    REQUIRE(statistics.pools[0].mapped_slabs == 1);
    REQUIRE(statistics.pools[0].free_blocks == 4);
    REQUIRE(slabs.reclaim(quarter));
    fill(quarter, slab / 4, 13);
    slabs.free(quarter);
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    REQUIRE((runs(result.evicted_blocks) == block_runs{quarters_of(slabs.pool_ptr(0), slab), {*result.block}}));
    fill(*result.block, slab, 14);
}

TEST_CASE("an allocation after a failed unmap takes another free slab first") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab / 2, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);
    const ptr_type quarter = allocate(slabs, slab / 4);
    const ptr_type half = allocate(slabs, slab / 2);
    slabs.free(quarter);
    slabs.free(half);
    {
        auto failing = fail_unmap();
        require_driver_error(slabs, slab, CUDA_ERROR_INVALID_VALUE);
    }
    recorded_allocation result = allocate_recorded(slabs, slab);
    REQUIRE(result.block.has_value());
    const ptr_type halves = slabs.pool_ptr(1);
    REQUIRE((runs(result.evicted_blocks) == block_runs{{halves, halves + slab / 2}, {*result.block}}));
}

TEST_CASE("statistics count the slabs and blocks of each pool as allocations take and free them") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, 2 * slab, record_eviction);

    slab_allocator::statistics_type initial = slabs.statistics();
    REQUIRE(initial.slab_capacity == 2);
    REQUIRE(initial.free_slabs == 2);
    REQUIRE(initial.pools.size() == 2);
    REQUIRE(initial.pools[0].block_bytes == slab / 4);
    REQUIRE(initial.pools[0].mapped_slabs == 0);
    REQUIRE(initial.pools[0].free_blocks == 0);
    REQUIRE(initial.pools[1].block_bytes == slab);

    const ptr_type quarter = allocate(slabs, slab / 4);
    slab_allocator::statistics_type after_quarter = slabs.statistics();
    REQUIRE(after_quarter.free_slabs == 1);
    REQUIRE(after_quarter.pools[0].mapped_slabs == 1);
    REQUIRE(after_quarter.pools[0].free_blocks == 3);

    slabs.free(quarter);
    slab_allocator::statistics_type after_free = slabs.statistics();
    REQUIRE(after_free.free_slabs == 2);
    REQUIRE(after_free.pools[0].free_blocks == 4);

    allocate(slabs, slab);
    allocate(slabs, slab);
    slab_allocator::statistics_type after_wholes = slabs.statistics();
    REQUIRE(after_wholes.free_slabs == 0);
    REQUIRE(after_wholes.pools[0].mapped_slabs == 0);
    REQUIRE(after_wholes.pools[0].free_blocks == 0);
    REQUIRE(after_wholes.pools[1].mapped_slabs == 2);
    REQUIRE(after_wholes.pools[1].free_blocks == 0);
}

TEST_CASE("statistics count no mapped slab after a map that fails at the access grant") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, slab, record_eviction);
    {
        auto failing = fail_set_access();
        require_driver_error(slabs, slab, CUDA_ERROR_INVALID_VALUE);
    }
    slab_allocator::statistics_type statistics = slabs.statistics();
    REQUIRE(statistics.pools[0].mapped_slabs == 0);
    REQUIRE(statistics.free_slabs == 1);
}

TEST_CASE("a host allocator allocates blocks that the host writes and reads") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{4096};
    slab_allocator slabs(host_device, size_classes, 2 * slab, record_eviction);
    const ptr_type first = allocate(slabs, 4096);
    const ptr_type second = allocate(slabs, 4096);
    REQUIRE(first != second);
    fill_host(first, 4096, 0x11);
    fill_host(second, 4096, 0x22);
    REQUIRE(host_contains_only(first, 4096, 0x11));
    REQUIRE(host_contains_only(second, 4096, 0x22));
}

TEST_CASE("a freed host block keeps its content until an allocation reuses its memory") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{4096};
    slab_allocator slabs(host_device, size_classes, 2 * slab, record_eviction);
    const ptr_type block = allocate(slabs, 4096);
    fill_host(block, 4096, 0x33);
    slabs.free(block);
    REQUIRE(slabs.reclaim(block));
    REQUIRE(host_contains_only(block, 4096, 0x33));
}

TEST_CASE("a host allocation that reuses the memory of a freed block evicts that block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 2};
    slab_allocator slabs(host_device, size_classes, slab, record_eviction);
    const ptr_type a = allocate(slabs, slab / 2);
    allocate(slabs, slab / 2);
    slabs.free(a);
    recorded_allocation c = allocate_recorded(slabs, slab / 2);
    REQUIRE(c.block.has_value());
    REQUIRE(*c.block == a);
    REQUIRE(std::ranges::contains(sorted(c.evicted_blocks), a));
}

TEST_CASE("a host allocator without a free slab returns no_free_slab") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 2};
    slab_allocator slabs(host_device, size_classes, slab, record_eviction);
    allocate(slabs, slab / 2);
    allocate(slabs, slab / 2);
    require_no_free_slab(slabs, slab / 2);
}

TEST_CASE("a GPU reads a host block and writes a host block") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{4096};
    slab_allocator slabs(host_device, size_classes, 2 * slab, record_eviction);
    const ptr_type block = allocate(slabs, 4096);
    fill_host(block, 4096, 0x44);
    at::Tensor gpu = at::empty({4096}, at::device(device).dtype(at::kByte));
    REQUIRE(
        cudaMemcpy(gpu.data_ptr(), reinterpret_cast<const void*>(block), 4096, cudaMemcpyHostToDevice) == cudaSuccess
    );
    REQUIRE(at::all(gpu.cpu() == 0x44).item<bool>());
    gpu.fill_(0x55);
    REQUIRE(cudaMemcpy(reinterpret_cast<void*>(block), gpu.data_ptr(), 4096, cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(host_contains_only(block, 4096, 0x55));
}

TEST_CASE("a host block has an address on the GPU") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{4096};
    slab_allocator slabs(host_device, size_classes, 2 * slab, record_eviction);
    const ptr_type block = allocate(slabs, 4096);
    cudaPointerAttributes attributes{};
    REQUIRE(cudaPointerGetAttributes(&attributes, reinterpret_cast<const void*>(block)) == cudaSuccess);
    REQUIRE(attributes.devicePointer != nullptr);
}

TEST_CASE("the statistics of a host allocator count its slabs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = host_slab_bytes();
    const std::vector<std::size_t> size_classes{4096};
    slab_allocator slabs(host_device, size_classes, 2 * slab, record_eviction);
    REQUIRE(slabs.statistics().slab_capacity == 2);
}

}  // namespace pulsarlm::core::testing
