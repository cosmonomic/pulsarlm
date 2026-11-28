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
    CUdeviceptr ptr = 0;
    std::size_t window = std::size_t{1} << pool_shift;
    check(driver().cuMemAddressReserve_(&ptr, pool_count * window, window, 0, 0), "cuMemAddressReserve");
    return static_cast<slab_allocator::ptr_type>(ptr);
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
    this->handle_opt = handle;
}

slab_allocator::slab_handle::slab_handle(slab_handle&& other) noexcept :
    pin_count(std::exchange(other.pin_count, 0)),
    handle_opt(std::exchange(other.handle_opt, std::nullopt)),
    is_mapped(std::exchange(other.is_mapped, false)) {}

slab_allocator::slab_handle& slab_allocator::slab_handle::operator=(slab_handle&& other) noexcept {
    if (this != &other) {
        assert(!this->is_mapped);
        if (this->handle_opt.has_value()) {
            driver().cuMemRelease_(*this->handle_opt);
        }
        this->pin_count = std::exchange(other.pin_count, 0);
        this->handle_opt = std::exchange(other.handle_opt, std::nullopt);
        this->is_mapped = std::exchange(other.is_mapped, false);
    }
    return *this;
}

slab_allocator::slab_handle::~slab_handle() {
    assert(!this->is_mapped);
    if (this->handle_opt.has_value()) {
        driver().cuMemRelease_(*this->handle_opt);
    }
}

CUmemGenericAllocationHandle slab_allocator::slab_handle::handle() const {
    assert(this->handle_opt.has_value());
    return *this->handle_opt;
}

bool slab_allocator::slab_handle::mapped() const {
    return this->is_mapped;
}

namespace {

std::vector<std::uint32_t> every_position(std::uint32_t positions) {
    std::vector<std::uint32_t> all(positions);
    for (std::uint32_t position = 0; position < positions; position++) {
        all[position] = position;
    }
    return all;
}

}  // namespace

slab_allocator::size_class::size_class(std::size_t block_bytes, std::uint32_t positions) :
    free_blocks(0),
    empty_slabs(std::greater<>(), every_position(positions)),
    bytes_per_block(block_bytes) {}

std::size_t slab_allocator::size_class::block_bytes() const {
    return this->bytes_per_block;
}

slab_allocator::slab_allocator(
    at::Device device,
    std::span<const std::size_t> size_classes,
    std::size_t pool_size_bytes,
    std::move_only_function<void(ptr_range_type)> on_eviction
) :
    device(device),
    on_eviction(std::move(on_eviction)),
    base_ptr(reserve(device, size_classes.size(), find_pool_shift(pool_size_bytes))),
    free_slabs(static_cast<std::uint32_t>(
        slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(pool_size_bytes))
    )),
    slab_handles(slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(pool_size_bytes))),
    slab_capacity(pool_size_bytes >> find_slab_shift(device)),
    size_classes(),
    slab_shift(find_slab_shift(device)),
    slab_mask(~((ptr_type{1} << this->slab_shift) - 1)),
    pool_shift(find_pool_shift(pool_size_bytes)),
    pool_mask(~((ptr_type{1} << this->pool_shift) - 1)) {
    assert(!size_classes.empty());
    assert(this->slab_capacity >= 1);
    for (std::size_t block_bytes : size_classes) {
        assert(block_bytes >= 128 && block_bytes % (std::bit_floor(block_bytes) / 4) == 0);
        assert(std::ranges::count(size_classes, block_bytes) == 1);
        assert(((ptr_type{1} << this->pool_shift) / block_bytes) <= std::numeric_limits<std::uint32_t>::max());
        this->size_classes.emplace_back(
            block_bytes, static_cast<std::uint32_t>(std::size_t{1} << (this->pool_shift - this->slab_shift))
        );
    }
    c10::cuda::CUDAGuard guard(device.index());
    try {
        for (std::size_t slab_id = 0; slab_id < this->slab_capacity; slab_id++) {
            this->slab_handles[slab_id] = slab_handle(std::size_t{1} << this->slab_shift, device);
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    } catch (...) {
        driver().cuMemAddressFree_(
            static_cast<CUdeviceptr>(this->base_ptr), this->size_classes.size() << this->pool_shift
        );
        throw;
    }
}

slab_allocator::~slab_allocator() {
    c10::cuda::CUDAGuard guard(this->device.index());
    for (std::size_t slab_id = 0; slab_id < this->slab_handles.size(); slab_id++) {
        if (this->slab_handles[slab_id].mapped()) {
            driver().cuMemUnmap_(
                static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)),
                std::size_t{1} << this->slab_shift
            );
            this->slab_handles[slab_id].is_mapped = false;
        }
    }
    driver().cuMemAddressFree_(
        static_cast<CUdeviceptr>(this->base_ptr), this->size_classes.size() << this->pool_shift
    );
}

slab_allocator::ptr_type slab_allocator::pool_ptr(std::size_t size_class_id) const {
    return this->base_ptr + (static_cast<ptr_type>(size_class_id) << this->pool_shift);
}

bool slab_allocator::block_usable(std::size_t pool_id, std::uint32_t block_id) const {
    const std::size_t block_bytes = this->size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t end = start + block_bytes;
    if (end > (std::size_t{1} << this->pool_shift)) {
        return false;
    }
    const std::size_t first_slab_id = (pool_id << (this->pool_shift - this->slab_shift)) + (start >> this->slab_shift);
    const std::size_t last_slab_id =
        (pool_id << (this->pool_shift - this->slab_shift)) + ((end - 1) >> this->slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!this->slab_handles[slab_id].mapped()) {
            return false;
        }
    }
    return true;
}

void slab_allocator::pin_block(std::size_t pool_id, std::uint32_t block_id) {
    const std::size_t block_bytes = this->size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t first_slab_id = (pool_id << (this->pool_shift - this->slab_shift)) + (start >> this->slab_shift);
    const std::size_t last_slab_id =
        (pool_id << (this->pool_shift - this->slab_shift)) + ((start + block_bytes - 1) >> this->slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (this->slab_handles[slab_id].pin_count++ == 0) {
            this->free_slabs.erase(static_cast<std::uint32_t>(slab_id));
        }
    }
}

void slab_allocator::unpin_block(std::size_t pool_id, std::uint32_t block_id) {
    const std::size_t block_bytes = this->size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t first_slab_id = (pool_id << (this->pool_shift - this->slab_shift)) + (start >> this->slab_shift);
    const std::size_t last_slab_id =
        (pool_id << (this->pool_shift - this->slab_shift)) + ((start + block_bytes - 1) >> this->slab_shift);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        assert(this->slab_handles[slab_id].pin_count > 0);
        if (--this->slab_handles[slab_id].pin_count == 0) {
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    }
}

std::optional<std::uint32_t> slab_allocator::find_target_block(std::size_t pool_id) const {
    const size_class& pool = this->size_classes[pool_id];
    if (pool.empty_slabs.empty()) {
        return std::nullopt;
    }
    const std::size_t position = pool.empty_slabs.top();
    const std::size_t block_id = (position << this->slab_shift) / pool.block_bytes();
    if ((block_id + 1) * pool.block_bytes() > (std::size_t{1} << this->pool_shift)) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(block_id);
}

void slab_allocator::evict_blocks(std::size_t slab_id, std::vector<ptr_range_type>& evicted_blocks) {
    const std::size_t positions = std::size_t{1} << (this->pool_shift - this->slab_shift);
    const std::size_t pool_id = slab_id / positions;
    const std::size_t position = slab_id % positions;
    size_class& pool = this->size_classes[pool_id];
    const std::size_t block_bytes = pool.block_bytes();
    const std::size_t window_blocks = (std::size_t{1} << this->pool_shift) / block_bytes;
    const std::size_t first_block_id = (position << this->slab_shift) / block_bytes;
    const std::size_t end_block_id =
        std::min(window_blocks, (((position + 1) << this->slab_shift) - 1) / block_bytes + 1);
    if (first_block_id >= end_block_id) {
        return;
    }
    for (std::size_t block_id = first_block_id; block_id < end_block_id; block_id++) {
        const std::uint32_t candidate = static_cast<std::uint32_t>(block_id);
        if (candidate < pool.free_blocks.capacity() && pool.free_blocks.contains(candidate)) {
            pool.free_blocks.erase(candidate);
        }
    }
    evicted_blocks.push_back(
        ptr_range(this->pool_ptr(pool_id) + first_block_id * block_bytes, block_bytes, end_block_id - first_block_id)
    );
}

void slab_allocator::report_evictions(std::vector<ptr_range_type>& runs) {
    std::ranges::sort(runs, {}, [](const ptr_range_type& range) { return range.front(); });
    std::size_t merged = 0;
    for (std::size_t i = 0; i < runs.size(); i++) {
        const std::size_t step = this->size_classes[this->block_pool_id(runs[i].front())].block_bytes();
        if (merged > 0) {
            const ptr_range_type& last = runs[merged - 1];
            const ptr_type last_end = last.front() + last.size() * step;
            if (this->block_pool_id(last.front()) == this->block_pool_id(runs[i].front()) &&
                runs[i].front() <= last_end) {
                const ptr_type end = std::max<ptr_type>(last_end, runs[i].front() + runs[i].size() * step);
                runs[merged - 1] = ptr_range(last.front(), step, (end - last.front()) / step);
                continue;
            }
        }
        runs[merged++] = runs[i];
    }
    runs.resize(merged, ptr_range(0, 1, 0));
    for (const ptr_range_type& run : runs) {
        this->on_eviction(run);
    }
}

CUresult slab_allocator::unmap_slab(std::size_t slab_id) {
    const std::size_t positions = std::size_t{1} << (this->pool_shift - this->slab_shift);
    CUresult result = driver().cuMemUnmap_(
        static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)), std::size_t{1} << this->slab_shift
    );
    this->slab_handles[slab_id].is_mapped = false;
    this->size_classes[slab_id / positions].empty_slabs.push(static_cast<std::uint32_t>(slab_id % positions));
    return result;
}

CUresult slab_allocator::move_slab(std::size_t from_slab_id, std::size_t to_slab_id) {
    assert(!this->slab_handles[from_slab_id].mapped());
    if (from_slab_id != to_slab_id) {
        assert(this->slab_handles[to_slab_id].handle_opt == std::nullopt);
        this->slab_handles[to_slab_id] = std::move(this->slab_handles[from_slab_id]);
    }
    slab_handle& slab = this->slab_handles[to_slab_id];
    const CUdeviceptr ptr = static_cast<CUdeviceptr>(this->base_ptr + (to_slab_id << this->slab_shift));
    const std::size_t bytes = std::size_t{1} << this->slab_shift;
    CUresult result = driver().cuMemMap_(ptr, bytes, 0, slab.handle(), 0);
    if (result != CUDA_SUCCESS) {
        return result;
    }
    slab.is_mapped = true;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = this->device.index();
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return driver().cuMemSetAccess_(ptr, bytes, &access, 1);
}

slab_allocator::allocation_result slab_allocator::allocate(std::size_t size) {
    std::optional<std::size_t> pool_id;
    for (std::size_t candidate = 0; candidate < this->size_classes.size(); candidate++) {
        const std::size_t block_bytes = this->size_classes[candidate].block_bytes();
        if (block_bytes >= size && (!pool_id.has_value() || block_bytes < this->size_classes[*pool_id].block_bytes())) {
            pool_id = candidate;
        }
    }
    assert(pool_id.has_value());
    size_class& pool = this->size_classes[*pool_id];
    const std::size_t block_bytes = pool.block_bytes();
    const ptr_type pool_start = this->pool_ptr(*pool_id);

    if (!pool.free_blocks.empty()) {
        const std::uint32_t block_id = pool.free_blocks.front();
        pool.free_blocks.erase(block_id);
        this->pin_block(*pool_id, block_id);
        const ptr_type block_ptr = pool_start + static_cast<ptr_type>(block_id) * block_bytes;
        this->on_eviction(ptr_range(block_ptr, block_bytes, 1));
        return block_ptr;
    }

    const std::optional<std::uint32_t> target = this->find_target_block(*pool_id);
    if (!target.has_value()) {
        return std::unexpected(allocation_error{allocation_error::cause_type::no_free_slab, CUDA_SUCCESS});
    }
    const std::size_t pool_first_slab_id = *pool_id << (this->pool_shift - this->slab_shift);
    const std::size_t start = static_cast<std::size_t>(*target) * block_bytes;
    const std::size_t first_slab_id = pool_first_slab_id + (start >> this->slab_shift);
    const std::size_t last_slab_id = pool_first_slab_id + ((start + block_bytes - 1) >> this->slab_shift);

    std::size_t sources_needed = 0;
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!this->slab_handles[slab_id].handle_opt.has_value()) {
            sources_needed++;
        }
    }
    // Slabs taken off this->free_slabs in order; those inside the target go back at the front afterwards.
    std::vector<std::uint32_t> popped;
    std::size_t sources_found = 0;
    while (sources_found < sources_needed && !this->free_slabs.empty()) {
        const std::uint32_t slab_id = this->free_slabs.front();
        this->free_slabs.erase(slab_id);
        popped.push_back(slab_id);
        if (slab_id < first_slab_id || slab_id > last_slab_id) {
            sources_found++;
        }
    }
    auto restore = [&](bool sources_too) {
        for (std::size_t i = popped.size(); i > 0; i--) {
            const std::uint32_t slab_id = popped[i - 1];
            if (sources_too || (slab_id >= first_slab_id && slab_id <= last_slab_id)) {
                this->free_slabs.push_front(slab_id);
            }
        }
    };
    if (sources_found < sources_needed) {
        restore(true);
        return std::unexpected(allocation_error{allocation_error::cause_type::no_free_slab, CUDA_SUCCESS});
    }
    restore(false);

    c10::cuda::CUDAGuard guard(this->device.index());
    const ptr_type block_ptr = pool_start + static_cast<ptr_type>(*target) * block_bytes;
    std::vector<ptr_range_type> evicted_blocks;
    auto add_usable_blocks = [&](std::size_t first_mapped_slab_id, std::size_t last_mapped_slab_id) {
        // Only blocks that overlap a slab mapped by this allocation can have become usable.
        const std::size_t first_block_id =
            ((first_mapped_slab_id - pool_first_slab_id) << this->slab_shift) / block_bytes;
        const std::size_t last_block_id =
            (((last_mapped_slab_id - pool_first_slab_id + 1) << this->slab_shift) - 1) / block_bytes;
        for (std::size_t block_id = last_block_id + 1; block_id > first_block_id; block_id--) {
            const std::uint32_t candidate = static_cast<std::uint32_t>(block_id - 1);
            if (candidate < pool.free_blocks.capacity() && this->block_usable(*pool_id, candidate) &&
                !pool.free_blocks.contains(candidate)) {
                pool.free_blocks.push_front(candidate);
            }
        }
    };
    std::size_t next_source = 0;
    std::optional<std::size_t> first_mapped_slab_id;
    std::size_t last_mapped_slab_id = first_slab_id;
    // Leaves every slab that the failed allocation did not map where an allocation can take it again.
    auto fail = [&](CUresult failure, std::size_t failed_slab_id, bool failed_slab_reusable) {
        if (!this->slab_handles[failed_slab_id].mapped()) {
            pool.empty_slabs.push(static_cast<std::uint32_t>(failed_slab_id - pool_first_slab_id));
        }
        if (failed_slab_reusable && !this->free_slabs.contains(static_cast<std::uint32_t>(failed_slab_id))) {
            this->free_slabs.push_front(static_cast<std::uint32_t>(failed_slab_id));
        }
        for (std::size_t i = popped.size(); i > next_source; i--) {
            const std::uint32_t slab_id = popped[i - 1];
            if (slab_id < first_slab_id || slab_id > last_slab_id) {
                this->free_slabs.push_front(slab_id);
            }
        }
        if (first_mapped_slab_id.has_value()) {
            add_usable_blocks(*first_mapped_slab_id, last_mapped_slab_id);
        }
        this->report_evictions(evicted_blocks);
        return std::unexpected(allocation_error{allocation_error::cause_type::driver_error, failure});
    };
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (this->slab_handles[slab_id].mapped()) {
            continue;
        }
        assert(!pool.empty_slabs.empty() && pool.empty_slabs.top() == slab_id - pool_first_slab_id);
        pool.empty_slabs.pop();
        const std::size_t blocks_below_end =
            (((slab_id - pool_first_slab_id + 1) << this->slab_shift) + block_bytes - 1) / block_bytes;
        if (blocks_below_end > pool.free_blocks.capacity()) {
            pool.free_blocks.grow(static_cast<std::uint32_t>(blocks_below_end));
        }
        std::size_t source = slab_id;
        if (!this->slab_handles[slab_id].handle_opt.has_value()) {
            while (popped[next_source] >= first_slab_id && popped[next_source] <= last_slab_id) {
                next_source++;
            }
            source = popped[next_source++];
        }
        if (source != slab_id) {
            this->evict_blocks(source, evicted_blocks);
        }
        if (this->slab_handles[source].mapped()) {
            CUresult unmapped = this->unmap_slab(source);
            if (unmapped != CUDA_SUCCESS) {
                return fail(unmapped, slab_id, false);
            }
        }
        CUresult mapped = this->move_slab(source, slab_id);
        if (mapped != CUDA_SUCCESS) {
            if (this->slab_handles[slab_id].mapped()) {
                CUresult unmapped = driver().cuMemUnmap_(
                    static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)),
                    std::size_t{1} << this->slab_shift
                );
                if (unmapped != CUDA_SUCCESS) {
                    return fail(mapped, slab_id, false);
                }
                this->slab_handles[slab_id].is_mapped = false;
            }
            return fail(mapped, slab_id, true);
        }
        if (source != slab_id) {
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
        if (!first_mapped_slab_id.has_value()) {
            first_mapped_slab_id = slab_id;
        }
        last_mapped_slab_id = slab_id;
    }

    add_usable_blocks(*first_mapped_slab_id, last_mapped_slab_id);
    assert(pool.free_blocks.front() == *target);
    pool.free_blocks.erase(*target);
    this->pin_block(*pool_id, *target);
    evicted_blocks.push_back(ptr_range(block_ptr, block_bytes, 1));
    this->report_evictions(evicted_blocks);
    return block_ptr;
}

bool slab_allocator::reclaim(ptr_type block_ptr) {
    const std::size_t pool_id = this->block_pool_id(block_ptr);
    size_class& pool = this->size_classes[pool_id];
    const std::size_t block_id = (block_ptr - this->pool_ptr(pool_id)) / pool.block_bytes();
    if (block_id >= pool.free_blocks.capacity() || !pool.free_blocks.contains(static_cast<std::uint32_t>(block_id))) {
        return false;
    }
    pool.free_blocks.erase(static_cast<std::uint32_t>(block_id));
    this->pin_block(pool_id, static_cast<std::uint32_t>(block_id));
    return true;
}

void slab_allocator::free(ptr_type block_ptr) {
    const std::size_t pool_id = this->block_pool_id(block_ptr);
    size_class& pool = this->size_classes[pool_id];
    const std::uint32_t block_id =
        static_cast<std::uint32_t>((block_ptr - this->pool_ptr(pool_id)) / pool.block_bytes());
    assert(!pool.free_blocks.contains(block_id));
    pool.free_blocks.push_back(block_id);
    this->unpin_block(pool_id, block_id);
}

}  // namespace pulsarlm::core
