#include "pulsarlm/core/slab_allocator.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/driver_api.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

namespace {

using pulsarlm::core::slab_allocator;
using ptr_type = slab_allocator::ptr_type;

const at::Device device(at::kCUDA, 0);

std::size_t slab_bytes() {
    at::empty({1}, at::device(device));
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = device.index();
    std::size_t granularity = 0;
    REQUIRE(
        c10::cuda::DriverAPI::get()->cuMemGetAllocationGranularity_(
            &granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        ) == CUDA_SUCCESS
    );
    return granularity;
}

std::size_t free_device_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    REQUIRE(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    return free_bytes;
}

std::vector<ptr_type> sorted(const std::vector<slab_allocator::ptr_range_type>& ranges) {
    std::vector<ptr_type> blocks;
    for (const slab_allocator::ptr_range_type& range : ranges) {
        blocks.insert(blocks.end(), range.begin(), range.end());
    }
    std::ranges::sort(blocks);
    return blocks;
}

using block_runs = std::vector<std::vector<ptr_type>>;

block_runs runs(const std::vector<slab_allocator::ptr_range_type>& ranges) {
    block_runs blocks;
    for (const slab_allocator::ptr_range_type& range : ranges) {
        blocks.emplace_back(range.begin(), range.end());
    }
    std::ranges::sort(blocks);
    return blocks;
}

ptr_type allocate(slab_allocator& slabs, std::size_t size) {
    slab_allocator::allocation_result result = slabs.allocate(size);
    REQUIRE(result.has_value());
    REQUIRE(sorted(result->evicted_blocks).empty());
    return result->address;
}

void require_no_free_slab(slab_allocator& slabs, std::size_t size) {
    slab_allocator::allocation_result result = slabs.allocate(size);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().cause == slab_allocator::allocation_error::cause_type::no_free_slab);
    REQUIRE(result.error().result == CUDA_SUCCESS);
    REQUIRE(sorted(result.error().evicted_blocks).empty());
}

std::vector<ptr_type> quarters_of(ptr_type slab_start, std::size_t slab) {
    return {slab_start, slab_start + slab / 4, slab_start + slab / 2, slab_start + 3 * slab / 4};
}

bool in_pool(const slab_allocator& slabs, std::size_t size_class_id, std::size_t pool_bytes, ptr_type address) {
    ptr_type start = slabs.pool_ptr(size_class_id);
    return address >= start && address < start + std::bit_ceil(pool_bytes);
}

void fill(ptr_type address, std::size_t bytes, std::int64_t value) {
    at::Tensor tensor = at::from_blob(
        reinterpret_cast<void*>(address), {static_cast<std::int64_t>(bytes)}, at::device(device).dtype(at::kByte)
    );
    tensor.fill_(value);
    REQUIRE(at::all(tensor.cpu() == value).item<bool>());
}

template <typename function_type>
class replaced_driver_function {
  public:
    replaced_driver_function(function_type& slot, function_type replacement) : slot(slot), original(slot) {
        slot = replacement;
    }
    replaced_driver_function(const replaced_driver_function&) = delete;
    replaced_driver_function& operator=(const replaced_driver_function&) = delete;
    ~replaced_driver_function() {
        slot = original;
    }

  private:
    function_type& slot;
    function_type original;
};

using map_function = decltype(&cuMemMap);
using set_access_function = decltype(&cuMemSetAccess);

map_function original_map = nullptr;
std::size_t maps_before_failure = 0;

CUresult map_failing_after_count(
    CUdeviceptr address,
    std::size_t bytes,
    std::size_t offset,
    CUmemGenericAllocationHandle handle,
    unsigned long long flags
) {
    if (maps_before_failure == 0) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    maps_before_failure--;
    return original_map(address, bytes, offset, handle, flags);
}

CUresult failing_set_access(CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) {
    return CUDA_ERROR_INVALID_VALUE;
}

replaced_driver_function<map_function> fail_map_after(std::size_t successful_maps) {
    original_map = c10::cuda::DriverAPI::get()->cuMemMap_;
    maps_before_failure = successful_maps;
    return replaced_driver_function<map_function>(c10::cuda::DriverAPI::get()->cuMemMap_, map_failing_after_count);
}

slab_allocator::allocation_error require_driver_error(slab_allocator& slabs, std::size_t size, CUresult expected) {
    slab_allocator::allocation_result result = slabs.allocate(size);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().cause == slab_allocator::allocation_error::cause_type::driver_error);
    REQUIRE(result.error().result == expected);
    return result.error();
}

}  // namespace

TEST_CASE("each pool's window is the pool size rounded up to a power of two, aligned to that size") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab / 2, slab};
    slab_allocator slabs(device, size_classes, 3 * slab);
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
        slab_allocator slabs(device, size_classes, slab_count * slab);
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
    slab_allocator slabs(device, size_classes, pool_bytes);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
    std::set<ptr_type> addresses;
    for (std::size_t i = 0; i < 5; i++) {
        addresses.insert(allocate(slabs, block));
    }
    std::set<ptr_type> expected;
    for (std::size_t i = 0; i < 5; i++) {
        expected.insert(slabs.pool_ptr(0) + i * block);
    }
    REQUIRE(addresses == expected);
    require_no_free_slab(slabs, block);
}

TEST_CASE("one slab of quarter-slab blocks hands out its four blocks lowest first, and a fifth allocation fails") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab);
    std::vector<ptr_type> addresses;
    for (std::size_t i = 0; i < 4; i++) {
        addresses.push_back(allocate(slabs, slab / 4));
    }
    REQUIRE(addresses == quarters_of(slabs.pool_ptr(0), slab));
    require_no_free_slab(slabs, slab / 4);
}

TEST_CASE("a pool hands out its least recently freed block first") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab);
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

TEST_CASE("a pool reuses its free block before it maps another slab") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, 2 * slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
    std::set<ptr_type> addresses{allocate(slabs, block), allocate(slabs, block)};
    REQUIRE((addresses == std::set<ptr_type>{slabs.pool_ptr(0), slabs.pool_ptr(0) + block}));
    require_no_free_slab(slabs, block);
}

TEST_CASE("a block larger than a slab maps as many slabs as it covers") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 3 * slab);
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
    slab_allocator slabs(device, size_classes, pool_bytes);
    slabs.free(allocate(slabs, slab / 4));
    REQUIRE(in_pool(slabs, 1, pool_bytes, allocate(slabs, slab)));
}

TEST_CASE("a slab taken from another pool reports every free block of that slab as evicted") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = slab;
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
    slabs.free(allocate(slabs, slab / 4));
    slab_allocator::allocation_result result = slabs.allocate(slab);
    REQUIRE(result.has_value());
    REQUIRE(in_pool(slabs, 1, pool_bytes, result->address));
    REQUIRE((runs(result->evicted_blocks) == block_runs{quarters_of(slabs.pool_ptr(0), slab)}));
}

TEST_CASE("eviction removes the blocks from their old pool") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab};
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, pool_bytes);
    std::vector<ptr_type> quarters;
    for (std::size_t i = 0; i < 5; i++) {
        quarters.push_back(allocate(slabs, slab / 4));
    }
    for (ptr_type quarter : quarters) {
        slabs.free(quarter);
    }
    slab_allocator::allocation_result result = slabs.allocate(2 * slab);
    REQUIRE(result.has_value());
    REQUIRE(result->address == slabs.pool_ptr(1));
    std::vector<ptr_type> expected = quarters_of(slabs.pool_ptr(0), slab);
    std::vector<ptr_type> second_slab = quarters_of(slabs.pool_ptr(0) + slab, slab);
    expected.insert(expected.end(), second_slab.begin(), second_slab.end());
    REQUIRE((runs(result->evicted_blocks) == block_runs{expected}));
}

TEST_CASE("an allocation that needs more free slabs than exist fails without evicting anything") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
    slab_allocator slabs(device, size_classes, 2 * slab);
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
    slab_allocator slabs(device, size_classes, pool_bytes);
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
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(inside);
    slabs.free(straddling);
    REQUIRE(slabs.reclaim(straddling));
    require_no_free_slab(slabs, slab);
}

TEST_CASE("a slab taken from another pool reports the block that straddles into it, and only the free blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 2 * slab;
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    REQUIRE(inside == start);
    REQUIRE(straddling == start + block);
    slabs.free(straddling);

    slab_allocator::allocation_result second = slabs.allocate(slab);
    REQUIRE(second.has_value());
    REQUIRE(in_pool(slabs, 1, pool_bytes, second->address));
    REQUIRE((runs(second->evicted_blocks) == block_runs{{straddling}}));

    slabs.free(inside);
    slab_allocator::allocation_result first = slabs.allocate(slab);
    REQUIRE(first.has_value());
    REQUIRE((runs(first->evicted_blocks) == block_runs{{inside}}));
}

TEST_CASE("allocate takes the least recently freed slab when every slab is mapped") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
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
    slab_allocator::allocation_result result = slabs.allocate(slab);
    REQUIRE(result.has_value());
    REQUIRE(in_pool(slabs, 2, pool_bytes, result->address));
    std::ranges::sort(quarters);
    REQUIRE((runs(result->evicted_blocks) == block_runs{quarters}));
}

TEST_CASE("a slab freed again after a reclaim counts as the most recently freed") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab / 4, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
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
    slab_allocator::allocation_result result = slabs.allocate(slab);
    REQUIRE(result.has_value());
    std::ranges::sort(halves);
    REQUIRE((runs(result->evicted_blocks) == block_runs{halves}));
}

TEST_CASE("a pool maps a returning slab at the position another pool emptied, before any position it never used") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 3 * slab;
    const std::vector<std::size_t> size_classes{slab / 2, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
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

    slab_allocator::allocation_result whole = slabs.allocate(slab);
    REQUIRE(whole.has_value());
    REQUIRE((runs(whole->evicted_blocks) == block_runs{{start, start + slab / 2}}));
    slabs.free(whole->address);

    ptr_type fourth = allocate(slabs, slab / 2);
    REQUIRE(fourth >= start + slab);
    REQUIRE(fourth < start + 2 * slab);
    slab_allocator::allocation_result returning = slabs.allocate(slab / 2);
    REQUIRE(returning.has_value());
    REQUIRE(returning->address >= start);
    REQUIRE(returning->address < start + slab);
    REQUIRE((runs(returning->evicted_blocks) == block_runs{{whole->address}}));
}

TEST_CASE("reclaim takes back a freed block that no allocation reused") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4};
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
    const ptr_type start = slabs.pool_ptr(0);
    REQUIRE(allocate(slabs, block) == start);
    ptr_type whole = allocate(slabs, slab);
    slabs.free(whole);

    slab_allocator::allocation_result straddling = slabs.allocate(block);
    REQUIRE(straddling.has_value());
    REQUIRE(straddling->address == start + block);
    REQUIRE((runs(straddling->evicted_blocks) == block_runs{{whole}}));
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
    slab_allocator slabs(device, size_classes, pool_bytes);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type first = allocate(slabs, block);
    ptr_type second = allocate(slabs, block);
    REQUIRE(first == start);
    REQUIRE(second == start + block);
    slabs.free(first);

    ptr_type unmapped = allocate(slabs, slab);
    REQUIRE(in_pool(slabs, 1, pool_bytes, unmapped));
    slab_allocator::allocation_result taken = slabs.allocate(slab);
    REQUIRE(taken.has_value());
    REQUIRE((runs(taken->evicted_blocks) == block_runs{{first}}));

    require_no_free_slab(slabs, block);
    slabs.free(unmapped);
    slab_allocator::allocation_result returning = slabs.allocate(block);
    REQUIRE(returning.has_value());
    REQUIRE(returning->address == first);
    REQUIRE((runs(returning->evicted_blocks) == block_runs{{unmapped}}));
    fill(returning->address, block, 5);
}

TEST_CASE("a pool takes its own free slab that holds no whole block, moving it to the lowest empty position") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(inside);
    slabs.free(straddling);

    slab_allocator::allocation_result whole = slabs.allocate(slab);
    REQUIRE(whole.has_value());
    REQUIRE((runs(whole->evicted_blocks) == block_runs{{inside, straddling}}));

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
    slab_allocator slabs(device, size_classes, pool_bytes);
    const ptr_type start = slabs.pool_ptr(0);
    std::vector<ptr_type> wholes{allocate(slabs, slab), allocate(slabs, slab), allocate(slabs, slab)};
    REQUIRE((wholes == std::vector<ptr_type>{start, start + slab, start + 2 * slab}));
    slabs.free(wholes[0]);
    slabs.free(wholes[2]);

    slab_allocator::allocation_result first_half = slabs.allocate(slab / 2);
    REQUIRE(first_half.has_value());
    REQUIRE((runs(first_half->evicted_blocks) == block_runs{{wholes[0]}}));
    ptr_type second_half = allocate(slabs, slab / 2);
    slab_allocator::allocation_result third_half = slabs.allocate(slab / 2);
    REQUIRE(third_half.has_value());
    REQUIRE((runs(third_half->evicted_blocks) == block_runs{{wholes[2]}}));
    slabs.free(first_half->address);
    slabs.free(second_half);

    slab_allocator::allocation_result returning = slabs.allocate(slab);
    REQUIRE(returning.has_value());
    REQUIRE(returning->address == start);
    REQUIRE((runs(returning->evicted_blocks) == block_runs{{first_half->address, second_half}}));
}

TEST_CASE("a pool hands out every block once while it maps slabs that share a block with their neighbours") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 8;
    const std::vector<std::size_t> size_classes{block};
    slab_allocator slabs(device, size_classes, 8 * slab);
    std::set<ptr_type> addresses;
    const std::size_t block_count = 8 * slab / block;
    for (std::size_t i = 0; i < block_count; i++) {
        addresses.insert(allocate(slabs, block));
    }
    REQUIRE(addresses.size() == block_count);
    REQUIRE(*addresses.rbegin() + block <= slabs.pool_ptr(0) + 8 * slab);
    require_no_free_slab(slabs, block);
}

TEST_CASE("a free slab inside the target block is kept in place, never used as a source") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t pool_bytes = 4 * slab;
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, pool_bytes);
    const ptr_type start = slabs.pool_ptr(0);
    ptr_type first = allocate(slabs, block);
    ptr_type second = allocate(slabs, block);
    slabs.free(second);
    ptr_type unmapped = allocate(slabs, slab);
    slab_allocator::allocation_result takes_third = slabs.allocate(slab);
    REQUIRE(takes_third.has_value());
    REQUIRE((runs(takes_third->evicted_blocks) == block_runs{{second}}));
    slabs.free(first);
    slab_allocator::allocation_result takes_first = slabs.allocate(slab);
    REQUIRE(takes_first.has_value());
    REQUIRE((runs(takes_first->evicted_blocks) == block_runs{{first}}));

    require_no_free_slab(slabs, block);
    slabs.free(unmapped);
    slab_allocator::allocation_result returning = slabs.allocate(block);
    REQUIRE(returning.has_value());
    REQUIRE(returning->address == start);
    REQUIRE((runs(returning->evicted_blocks) == block_runs{{unmapped}}));
    fill(start, block, 7);
}

TEST_CASE("an unmapped slab already at a position the target block lacks maps in place") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 2;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 2 * slab);
    ptr_type whole = allocate(slabs, slab);
    require_no_free_slab(slabs, block);
    slabs.free(whole);
    slab_allocator::allocation_result spanning = slabs.allocate(block);
    REQUIRE(spanning.has_value());
    REQUIRE(spanning->address == slabs.pool_ptr(0));
    REQUIRE((runs(spanning->evicted_blocks) == block_runs{{whole}}));
    fill(spanning->address, block, 8);
}

TEST_CASE("mapping a position again next to a mapped neighbour hands out each block that becomes whole once") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::size_t block = 3 * slab / 4;
    const std::vector<std::size_t> size_classes{block, slab};
    slab_allocator slabs(device, size_classes, 3 * slab);
    const ptr_type start = slabs.pool_ptr(0);
    std::vector<ptr_type> blocks;
    for (std::size_t i = 0; i < 4; i++) {
        blocks.push_back(allocate(slabs, block));
    }
    REQUIRE((blocks == std::vector<ptr_type>{start, start + block, start + 2 * block, start + 3 * block}));
    slabs.free(blocks[1]);
    slabs.free(blocks[2]);
    slab_allocator::allocation_result whole = slabs.allocate(slab);
    REQUIRE(whole.has_value());
    REQUIRE((runs(whole->evicted_blocks) == block_runs{{blocks[1], blocks[2]}}));
    slabs.free(whole->address);

    slab_allocator::allocation_result returning = slabs.allocate(block);
    REQUIRE(returning.has_value());
    REQUIRE(returning->address == blocks[1]);
    REQUIRE((runs(returning->evicted_blocks) == block_runs{{whole->address}}));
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
    slab_allocator slabs(device, size_classes, 4 * slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
    ptr_type inside = allocate(slabs, block);
    ptr_type straddling = allocate(slabs, block);
    slabs.free(straddling);
    slabs.free(inside);
    slab_allocator::allocation_result result = slabs.allocate(2 * slab);
    REQUIRE(result.has_value());
    REQUIRE((runs(result->evicted_blocks) == block_runs{{inside, straddling}}));
}

TEST_CASE("blocks evicted from separate slabs of one pool, or from separate pools, stay separate runs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    SECTION("two slabs of one pool with a pinned slab between them") {
        const std::vector<std::size_t> size_classes{slab / 4, 2 * slab};
        slab_allocator slabs(device, size_classes, 3 * slab);
        std::vector<ptr_type> quarters;
        for (std::size_t i = 0; i < 12; i++) {
            quarters.push_back(allocate(slabs, slab / 4));
        }
        for (std::size_t i : {0, 1, 2, 3, 8, 9, 10, 11}) {
            slabs.free(quarters[i]);
        }
        slab_allocator::allocation_result result = slabs.allocate(2 * slab);
        REQUIRE(result.has_value());
        const ptr_type start = slabs.pool_ptr(0);
        REQUIRE(
            (runs(result->evicted_blocks) ==
             block_runs{quarters_of(start, slab), quarters_of(start + 2 * slab, slab)})
        );
    }
    SECTION("one slab from each of two pools") {
        const std::vector<std::size_t> size_classes{slab / 4, slab / 2, 2 * slab};
        slab_allocator slabs(device, size_classes, 2 * slab);
        slabs.free(allocate(slabs, slab / 4));
        slabs.free(allocate(slabs, slab / 2));
        slab_allocator::allocation_result result = slabs.allocate(2 * slab);
        REQUIRE(result.has_value());
        const ptr_type halves = slabs.pool_ptr(1);
        REQUIRE(
            (runs(result->evicted_blocks) ==
             block_runs{quarters_of(slabs.pool_ptr(0), slab), {halves, halves + slab / 2}})
        );
    }
}

TEST_CASE("a failed allocation keeps the least recently freed order of the free slabs") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab / 4, slab / 2, slab, 3 * slab};
    slab_allocator slabs(device, size_classes, 3 * slab);
    ptr_type quarter = allocate(slabs, slab / 4);
    ptr_type half = allocate(slabs, slab / 2);
    allocate(slabs, slab);
    slabs.free(half);
    slabs.free(quarter);
    require_no_free_slab(slabs, 3 * slab);
    slab_allocator::allocation_result result = slabs.allocate(slab);
    REQUIRE(result.has_value());
    const ptr_type halves = slabs.pool_ptr(1);
    REQUIRE((runs(result->evicted_blocks) == block_runs{{halves, halves + slab / 2}}));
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
        slab_allocator slabs(device, size_classes, slab_count * slab);
        slabs.free(allocate(slabs, slab / 4));
        allocate(slabs, 3 * slab / 4);
        for (std::size_t i = 0; i < slab_count - 2; i++) {
            allocate(slabs, slab);
        }
        slab_allocator::allocation_result moved = slabs.allocate(slab);
        REQUIRE(moved.has_value());
        REQUIRE_FALSE(moved->evicted_blocks.empty());
    }
    REQUIRE(free_device_bytes() + slab >= before);
}

TEST_CASE("a failed map returns the driver error and leaves the slab for the next allocation") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::size_t slab = slab_bytes();
    const std::vector<std::size_t> size_classes{slab};
    slab_allocator slabs(device, size_classes, slab);
    {
        auto failing = fail_map_after(0);
        REQUIRE(sorted(require_driver_error(slabs, slab, CUDA_ERROR_OUT_OF_MEMORY).evicted_blocks).empty());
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
    slab_allocator slabs(device, size_classes, slab);
    {
        replaced_driver_function<set_access_function> failing(
            c10::cuda::DriverAPI::get()->cuMemSetAccess_, failing_set_access
        );
        REQUIRE(sorted(require_driver_error(slabs, slab, CUDA_ERROR_INVALID_VALUE).evicted_blocks).empty());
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
    slab_allocator slabs(device, size_classes, 2 * slab);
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
    slab_allocator slabs(device, size_classes, 2 * slab);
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
        slab_allocator::allocation_error error = require_driver_error(slabs, 2 * slab, CUDA_ERROR_OUT_OF_MEMORY);
        REQUIRE((runs(error.evicted_blocks) == block_runs{quarters_of(start, slab)}));
    }
    slab_allocator::allocation_result result = slabs.allocate(2 * slab);
    REQUIRE(result.has_value());
    REQUIRE(result->address == slabs.pool_ptr(1));
    REQUIRE((runs(result->evicted_blocks) == block_runs{quarters_of(start + slab, slab)}));
    fill(result->address, 2 * slab, 12);
}
