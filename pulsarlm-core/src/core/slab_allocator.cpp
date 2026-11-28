#include "pulsarlm/core/slab_allocator.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/driver_api.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace pulsarlm::core {

namespace {

c10::cuda::DriverAPI& driver() {
    return *c10::cuda::DriverAPI::get();
}

void check(CUresult result, const char* call) {
    if (result != CUDA_SUCCESS) {
        const char* message = nullptr;
        driver().cuGetErrorString_(result, &message);
        throw std::runtime_error(std::string(call) + " failed: " + (message == nullptr ? "unknown error" : message));
    }
}

CUmemAllocationProp allocation_properties(at::Device device) {
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = device.index();
    return properties;
}

std::size_t find_slab_shift(at::Device device) {
    c10::cuda::CUDAGuard guard(device.index());
    CUmemAllocationProp properties = allocation_properties(device);
    std::size_t granularity = 0;
    check(
        driver().cuMemGetAllocationGranularity_(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
        "cuMemGetAllocationGranularity"
    );
    assert(std::has_single_bit(granularity));
    return static_cast<std::size_t>(std::countr_zero(granularity));
}

std::size_t find_pool_shift(std::size_t pool_size_bytes) {
    return static_cast<std::size_t>(std::bit_width(pool_size_bytes - 1));
}

slab_allocator::ptr_type reserve(at::Device device, std::size_t pool_count, std::size_t pool_shift) {
    c10::cuda::CUDAGuard guard(device.index());
    CUdeviceptr address = 0;
    std::size_t window = std::size_t{1} << pool_shift;
    check(driver().cuMemAddressReserve_(&address, pool_count * window, window, 0, 0), "cuMemAddressReserve");
    return static_cast<slab_allocator::ptr_type>(address);
}

std::size_t slab_id_count(std::size_t pool_count, std::size_t slab_shift, std::size_t pool_shift) {
    std::size_t count = pool_count << (pool_shift - slab_shift);
    assert(count <= std::numeric_limits<std::uint32_t>::max());
    return count;
}

}  // namespace

slab_allocator::slab_handle::slab_handle() : pin_count(0), handle_opt(), is_mapped(false) {}

slab_allocator::slab_handle::slab_handle(std::size_t bytes, at::Device device) :
    pin_count(0),
    handle_opt(),
    is_mapped(false) {
    CUmemAllocationProp properties = allocation_properties(device);
    CUmemGenericAllocationHandle handle = 0;
    check(driver().cuMemCreate_(&handle, bytes, &properties, 0), "cuMemCreate");
    handle_opt = handle;
}

slab_allocator::slab_handle::slab_handle(slab_handle&& other) noexcept :
    pin_count(std::exchange(other.pin_count, 0)),
    handle_opt(std::exchange(other.handle_opt, std::nullopt)),
    is_mapped(std::exchange(other.is_mapped, false)) {}

slab_allocator::slab_handle& slab_allocator::slab_handle::operator=(slab_handle&& other) noexcept {
    if (this != &other) {
        assert(!is_mapped);
        if (handle_opt.has_value()) {
            driver().cuMemRelease_(*handle_opt);
        }
        pin_count = std::exchange(other.pin_count, 0);
        handle_opt = std::exchange(other.handle_opt, std::nullopt);
        is_mapped = std::exchange(other.is_mapped, false);
    }
    return *this;
}

slab_allocator::slab_handle::~slab_handle() {
    assert(!is_mapped);
    if (handle_opt.has_value()) {
        driver().cuMemRelease_(*handle_opt);
    }
}

CUmemGenericAllocationHandle slab_allocator::slab_handle::handle() const {
    assert(handle_opt.has_value());
    return *handle_opt;
}

bool slab_allocator::slab_handle::mapped() const {
    return is_mapped;
}

slab_allocator::size_class::size_class(std::size_t block_bytes) :
    free_blocks(0),
    empty_slabs(),
    extent(0),
    bytes_per_block(block_bytes) {}

std::size_t slab_allocator::size_class::block_bytes() const {
    return bytes_per_block;
}

slab_allocator::slab_allocator(
    at::Device device,
    std::span<const std::size_t> size_classes,
    std::size_t pool_size_bytes
) :
    device(device),
    base_ptr(reserve(device, size_classes.size(), find_pool_shift(pool_size_bytes))),
    free_slabs(static_cast<std::uint32_t>(
        slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(pool_size_bytes))
    )),
    slab_handles(slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(pool_size_bytes))),
    slab_capacity(pool_size_bytes >> find_slab_shift(device)),
    size_classes(),
    slab_shift(find_slab_shift(device)),
    slab_mask(~((ptr_type{1} << slab_shift) - 1)),
    pool_shift(find_pool_shift(pool_size_bytes)),
    pool_mask(~((ptr_type{1} << pool_shift) - 1)) {
    assert(!size_classes.empty());
    assert(slab_capacity >= 1);
    for (std::size_t block_bytes : size_classes) {
        assert(block_bytes > 0);
        assert(std::ranges::count(size_classes, block_bytes) == 1);
        assert(((ptr_type{1} << pool_shift) / block_bytes) <= std::numeric_limits<std::uint32_t>::max());
        this->size_classes.emplace_back(block_bytes);
    }
    c10::cuda::CUDAGuard guard(device.index());
    try {
        for (std::size_t slab_id = 0; slab_id < slab_capacity; slab_id++) {
            slab_handles[slab_id] = slab_handle(std::size_t{1} << slab_shift, device);
            free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    } catch (...) {
        driver().cuMemAddressFree_(
            static_cast<CUdeviceptr>(base_ptr), this->size_classes.size() << pool_shift
        );
        throw;
    }
}

slab_allocator::~slab_allocator() {
    c10::cuda::CUDAGuard guard(device.index());
    for (std::size_t slab_id = 0; slab_id < slab_handles.size(); slab_id++) {
        if (slab_handles[slab_id].mapped()) {
            driver().cuMemUnmap_(
                static_cast<CUdeviceptr>(base_ptr + (slab_id << slab_shift)), std::size_t{1} << slab_shift
            );
            slab_handles[slab_id].is_mapped = false;
        }
    }
    driver().cuMemAddressFree_(static_cast<CUdeviceptr>(base_ptr), size_classes.size() << pool_shift);
}

slab_allocator::ptr_type slab_allocator::pool_ptr(std::size_t size_class_id) const {
    return base_ptr + (static_cast<ptr_type>(size_class_id) << pool_shift);
}

bool slab_allocator::block_usable(std::size_t pool_id, std::uint32_t block_id) const {
    const std::size_t block_bytes = size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t end = start + block_bytes;
    if (end > (std::size_t{1} << pool_shift)) {
        return false;
    }
    const std::size_t first_slab_id = (pool_id << (pool_shift - slab_shift)) + (start >> slab_shift);
    const std::size_t last_slab_id = (pool_id << (pool_shift - slab_shift)) + ((end - 1) >> slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!slab_handles[slab_id].mapped()) {
            return false;
        }
    }
    return true;
}

void slab_allocator::pin_block(std::size_t pool_id, std::uint32_t block_id) {
    const std::size_t block_bytes = size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t first_slab_id = (pool_id << (pool_shift - slab_shift)) + (start >> slab_shift);
    const std::size_t last_slab_id =
        (pool_id << (pool_shift - slab_shift)) + ((start + block_bytes - 1) >> slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (slab_handles[slab_id].pin_count++ == 0) {
            free_slabs.erase(static_cast<std::uint32_t>(slab_id));
        }
    }
}

void slab_allocator::unpin_block(std::size_t pool_id, std::uint32_t block_id) {
    const std::size_t block_bytes = size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t first_slab_id = (pool_id << (pool_shift - slab_shift)) + (start >> slab_shift);
    const std::size_t last_slab_id =
        (pool_id << (pool_shift - slab_shift)) + ((start + block_bytes - 1) >> slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        assert(slab_handles[slab_id].pin_count > 0);
        if (--slab_handles[slab_id].pin_count == 0) {
            free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    }
}

std::optional<std::uint32_t> slab_allocator::find_target_block(std::size_t pool_id) const {
    const size_class& pool = size_classes[pool_id];
    const std::size_t position = pool.empty_slabs.empty() ? pool.extent : pool.empty_slabs.top();
    const std::size_t block_id = (position << slab_shift) / pool.block_bytes();
    if ((block_id + 1) * pool.block_bytes() > (std::size_t{1} << pool_shift)) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(block_id);
}

CUresult slab_allocator::evict_slab(std::size_t slab_id, std::vector<ptr_range_type>& evicted_blocks) {
    const std::size_t positions = std::size_t{1} << (pool_shift - slab_shift);
    const std::size_t pool_id = slab_id / positions;
    const std::size_t position = slab_id % positions;
    size_class& pool = size_classes[pool_id];
    const std::size_t block_bytes = pool.block_bytes();
    const std::size_t capacity = ((pool.extent << slab_shift) + block_bytes - 1) / block_bytes;
    const std::size_t first_block_id = (position << slab_shift) / block_bytes;
    const std::size_t last_block_id = std::min(capacity, (((position + 1) << slab_shift) - 1) / block_bytes + 1);
    std::size_t run_start = 0;
    std::size_t run_count = 0;
    for (std::size_t block_id = first_block_id; block_id < last_block_id; block_id++) {
        if (pool.free_blocks.contains(static_cast<std::uint32_t>(block_id))) {
            pool.free_blocks.erase(static_cast<std::uint32_t>(block_id));
            if (run_count == 0) {
                run_start = block_id;
            }
            run_count++;
        }
    }
    if (run_count > 0) {
        evicted_blocks.push_back(ptr_range(pool_ptr(pool_id) + run_start * block_bytes, block_bytes, run_count));
    }
    CUresult result = driver().cuMemUnmap_(
        static_cast<CUdeviceptr>(base_ptr + (slab_id << slab_shift)), std::size_t{1} << slab_shift
    );
    slab_handles[slab_id].is_mapped = false;
    pool.empty_slabs.push(static_cast<std::uint32_t>(position));
    return result;
}

CUresult slab_allocator::move_slab(std::size_t from_slab_id, std::size_t to_slab_id) {
    assert(!slab_handles[from_slab_id].mapped());
    if (from_slab_id != to_slab_id) {
        assert(slab_handles[to_slab_id].handle_opt == std::nullopt);
        slab_handles[to_slab_id] = std::move(slab_handles[from_slab_id]);
    }
    slab_handle& slab = slab_handles[to_slab_id];
    const CUdeviceptr address = static_cast<CUdeviceptr>(base_ptr + (to_slab_id << slab_shift));
    const std::size_t bytes = std::size_t{1} << slab_shift;
    CUresult result = driver().cuMemMap_(address, bytes, 0, slab.handle(), 0);
    if (result != CUDA_SUCCESS) {
        return result;
    }
    slab.is_mapped = true;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device.index();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return driver().cuMemSetAccess_(address, bytes, &access, 1);
}

slab_allocator::allocation_result slab_allocator::allocate(std::size_t size) {
    std::optional<std::size_t> pool_id;
    for (std::size_t candidate = 0; candidate < size_classes.size(); candidate++) {
        const std::size_t block_bytes = size_classes[candidate].block_bytes();
        if (block_bytes >= size && (!pool_id.has_value() || block_bytes < size_classes[*pool_id].block_bytes())) {
            pool_id = candidate;
        }
    }
    assert(pool_id.has_value());
    size_class& pool = size_classes[*pool_id];
    const std::size_t block_bytes = pool.block_bytes();

    if (!pool.free_blocks.empty()) {
        const std::uint32_t block_id = pool.free_blocks.front();
        pool.free_blocks.erase(block_id);
        pin_block(*pool_id, block_id);
        return allocation{pool_ptr(*pool_id) + static_cast<ptr_type>(block_id) * block_bytes, {}};
    }

    const allocation_error no_free_slab{allocation_error::cause_type::no_free_slab, CUDA_SUCCESS, {}};
    const std::optional<std::uint32_t> target = find_target_block(*pool_id);
    if (!target.has_value()) {
        return std::unexpected(no_free_slab);
    }
    const std::size_t pool_first_slab_id = *pool_id << (pool_shift - slab_shift);
    const std::size_t start = static_cast<std::size_t>(*target) * block_bytes;
    const std::size_t first_slab_id = pool_first_slab_id + (start >> slab_shift);
    const std::size_t last_slab_id = pool_first_slab_id + ((start + block_bytes - 1) >> slab_shift);

    std::vector<std::size_t> missing_slab_ids;
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!slab_handles[slab_id].mapped()) {
            missing_slab_ids.push_back(slab_id);
        }
    }

    std::vector<std::size_t> source_slab_ids(missing_slab_ids.size());
    std::size_t sources_needed = 0;
    for (std::size_t i = 0; i < missing_slab_ids.size(); i++) {
        if (slab_handles[missing_slab_ids[i]].handle_opt.has_value()) {
            source_slab_ids[i] = missing_slab_ids[i];
        } else {
            sources_needed++;
        }
    }
    std::vector<std::uint32_t> taken;
    std::vector<std::uint32_t> skipped;
    auto in_target = [&](std::size_t slab_id) { return slab_id >= first_slab_id && slab_id <= last_slab_id; };
    while (taken.size() < sources_needed && !free_slabs.empty()) {
        const std::uint32_t slab_id = free_slabs.front();
        free_slabs.erase(slab_id);
        if (in_target(slab_id)) {
            skipped.push_back(slab_id);
        } else {
            taken.push_back(slab_id);
        }
    }
    if (taken.size() < sources_needed) {
        for (std::size_t i = taken.size(); i > 0; i--) {
            skipped.push_back(taken[i - 1]);
        }
        for (std::size_t i = skipped.size(); i > 0; i--) {
            free_slabs.push_front(skipped[i - 1]);
        }
        return std::unexpected(no_free_slab);
    }
    for (std::size_t i = skipped.size(); i > 0; i--) {
        free_slabs.push_front(skipped[i - 1]);
    }
    for (std::size_t i = 0, next = 0; i < missing_slab_ids.size(); i++) {
        if (!slab_handles[missing_slab_ids[i]].handle_opt.has_value()) {
            source_slab_ids[i] = taken[next++];
        }
    }

    std::vector<ptr_range_type> evicted_blocks;
    auto fail = [&](CUresult result) {
        return std::unexpected(
            allocation_error{allocation_error::cause_type::driver_error, result, std::move(evicted_blocks)}
        );
    };
    for (std::size_t missing_slab_id : missing_slab_ids) {
        const std::uint32_t position = static_cast<std::uint32_t>(missing_slab_id - pool_first_slab_id);
        if (position < pool.extent) {
            assert(!pool.empty_slabs.empty() && pool.empty_slabs.top() == position);
            pool.empty_slabs.pop();
        } else {
            assert(position == pool.extent);
            pool.extent = position + 1;
            pool.free_blocks.grow(
                static_cast<std::uint32_t>(((pool.extent << slab_shift) + block_bytes - 1) / block_bytes)
            );
        }
    }
    for (std::size_t i = 0; i < missing_slab_ids.size(); i++) {
        const std::size_t source = source_slab_ids[i];
        if (slab_handles[source].mapped()) {
            CUresult result = evict_slab(source, evicted_blocks);
            if (result != CUDA_SUCCESS) {
                return fail(result);
            }
        }
        CUresult result = move_slab(source, missing_slab_ids[i]);
        if (result != CUDA_SUCCESS) {
            return fail(result);
        }
        if (source != missing_slab_ids[i]) {
            free_slabs.push_back(static_cast<std::uint32_t>(missing_slab_ids[i]));
        }
    }

    const std::size_t first_new_block_id = ((missing_slab_ids.front() - pool_first_slab_id) << slab_shift) / block_bytes;
    const std::size_t last_new_block_id =
        (((missing_slab_ids.back() - pool_first_slab_id + 1) << slab_shift) - 1) / block_bytes;
    for (std::size_t block_id = last_new_block_id + 1; block_id > first_new_block_id; block_id--) {
        const std::uint32_t candidate = static_cast<std::uint32_t>(block_id - 1);
        if (block_usable(*pool_id, candidate) && !pool.free_blocks.contains(candidate)) {
            pool.free_blocks.push_front(candidate);
        }
    }
    assert(pool.free_blocks.front() == *target);
    pool.free_blocks.erase(*target);
    pin_block(*pool_id, *target);

    std::ranges::sort(evicted_blocks, {}, [](const ptr_range_type& range) { return range.front(); });
    std::vector<ptr_range_type> runs;
    for (const ptr_range_type& range : evicted_blocks) {
        const std::size_t step = size_classes[block_pool_id(range.front())].block_bytes();
        if (!runs.empty()) {
            const ptr_range_type& last = runs.back();
            if (block_pool_id(last.front()) == block_pool_id(range.front()) &&
                last.front() + last.size() * step == range.front()) {
                runs.back() = ptr_range(last.front(), step, last.size() + range.size());
                continue;
            }
        }
        runs.push_back(range);
    }
    return allocation{pool_ptr(*pool_id) + static_cast<ptr_type>(*target) * block_bytes, std::move(runs)};
}

bool slab_allocator::reclaim(ptr_type block_address) {
    const std::size_t pool_id = block_pool_id(block_address);
    size_class& pool = size_classes[pool_id];
    const std::size_t block_id = (block_address - pool_ptr(pool_id)) / pool.block_bytes();
    const std::size_t capacity = ((pool.extent << slab_shift) + pool.block_bytes() - 1) / pool.block_bytes();
    if (block_id >= capacity || !pool.free_blocks.contains(static_cast<std::uint32_t>(block_id))) {
        return false;
    }
    pool.free_blocks.erase(static_cast<std::uint32_t>(block_id));
    pin_block(pool_id, static_cast<std::uint32_t>(block_id));
    return true;
}

void slab_allocator::free(ptr_type block_address) {
    const std::size_t pool_id = block_pool_id(block_address);
    size_class& pool = size_classes[pool_id];
    const std::uint32_t block_id =
        static_cast<std::uint32_t>((block_address - pool_ptr(pool_id)) / pool.block_bytes());
    assert(!pool.free_blocks.contains(block_id));
    pool.free_blocks.push_back(block_id);
    unpin_block(pool_id, block_id);
}

}  // namespace pulsarlm::core
