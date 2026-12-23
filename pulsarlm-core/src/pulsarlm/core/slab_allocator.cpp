#include "pulsarlm/core/slab_allocator.hpp"

#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/driver_api.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

CUmemLocation memory_location(at::Device device) {
    CUmemLocation location{};
    if (device.is_cpu()) {
        location.type = CU_MEM_LOCATION_TYPE_HOST;
        location.id = 0;
    } else {
        location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        location.id = device.index();
    }
    return location;
}

c10::DeviceIndex guard_device_index(at::Device device) {
    return device.is_cpu() ? c10::cuda::current_device() : device.index();
}

CUmemAllocationProp allocation_properties(at::Device device) {
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = memory_location(device);
    return properties;
}

std::size_t find_slab_shift(at::Device device) {
    c10::cuda::CUDAGuard guard(guard_device_index(device));
    CUmemAllocationProp properties = allocation_properties(device);
    std::size_t granularity = 0;
    check(
        driver().cuMemGetAllocationGranularity_(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
        "cuMemGetAllocationGranularity"
    );
    assert(std::has_single_bit(granularity));
    return static_cast<std::size_t>(std::countr_zero(granularity));
}

std::size_t find_pool_shift(std::size_t capacity_bytes) {
    return static_cast<std::size_t>(std::bit_width(capacity_bytes - 1));
}

slab_allocator::ptr_type reserve(at::Device device, std::size_t pool_count, std::size_t pool_shift) {
    c10::cuda::CUDAGuard guard(guard_device_index(device));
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

slab_allocator::slab_handle::slab_handle()
: pin_count(0),
  handle_opt(),
  is_mapped(false) {}

slab_allocator::slab_handle::slab_handle(std::size_t bytes, at::Device device)
: pin_count(0),
  handle_opt(),
  is_mapped(false) {
    CUmemAllocationProp properties = allocation_properties(device);
    CUmemGenericAllocationHandle handle = 0;
    check(driver().cuMemCreate_(&handle, bytes, &properties, 0), "cuMemCreate");
    this->handle_opt = handle;
}

slab_allocator::slab_handle::slab_handle(slab_handle&& other) noexcept
: pin_count(std::exchange(other.pin_count, 0)),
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

slab_allocator::size_class::size_class(std::size_t block_bytes, std::uint32_t positions)
: free_blocks(0),
  empty_slabs(std::greater<>(), every_position(positions)),
  mapped_slabs(0),
  bytes_per_block(block_bytes) {}

std::size_t slab_allocator::size_class::block_bytes() const {
    return this->bytes_per_block;
}

slab_allocator::slab_allocator(
    at::Device device,
    std::span<const std::size_t> size_classes,
    std::size_t capacity_bytes,
    std::move_only_function<void(ptr_range_type)> on_eviction
)
: device(device),
  on_eviction(std::move(on_eviction)),
  base_ptr(reserve(device, size_classes.size(), find_pool_shift(capacity_bytes))),
  free_slabs(
      static_cast<std::uint32_t>(
          slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(capacity_bytes))
      )
  ),
  slab_handles(slab_id_count(size_classes.size(), find_slab_shift(device), find_pool_shift(capacity_bytes))),
  slab_capacity(capacity_bytes >> find_slab_shift(device)),
  size_classes(),
  slab_shift(find_slab_shift(device)),
  slab_mask(~((ptr_type{1} << this->slab_shift) - 1)),
  pool_shift(find_pool_shift(capacity_bytes)),
  pool_mask(~((ptr_type{1} << this->pool_shift) - 1)) {
    assert(!size_classes.empty());
    assert(this->slab_capacity >= 1);
    for (std::size_t block_bytes : size_classes) {
        assert(block_bytes >= 1);
        assert(std::ranges::count(size_classes, block_bytes) == 1);
        assert(((ptr_type{1} << this->pool_shift) / block_bytes) <= std::numeric_limits<std::uint32_t>::max());
        this->size_classes.emplace_back(
            block_bytes,
            static_cast<std::uint32_t>(std::size_t{1} << (this->pool_shift - this->slab_shift))
        );
    }
    c10::cuda::CUDAGuard guard(guard_device_index(device));
    try {
        for (std::size_t slab_id = 0; slab_id < this->slab_capacity; slab_id++) {
            this->slab_handles[slab_id] = slab_handle(std::size_t{1} << this->slab_shift, device);
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    } catch (...) {
        driver().cuMemAddressFree_(
            static_cast<CUdeviceptr>(this->base_ptr),
            this->size_classes.size() << this->pool_shift
        );
        throw;
    }
}

slab_allocator::~slab_allocator() {
    c10::cuda::CUDAGuard guard(guard_device_index(this->device));
    for (std::size_t slab_id = 0; slab_id < this->slab_handles.size(); slab_id++) {
        if (this->slab_handles[slab_id].mapped()) {
            driver().cuMemUnmap_(
                static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)),
                std::size_t{1} << this->slab_shift
            );
            this->slab_handles[slab_id].is_mapped = false;
        }
    }
    driver().cuMemAddressFree_(static_cast<CUdeviceptr>(this->base_ptr), this->size_classes.size() << this->pool_shift);
}

slab_allocator::statistics_type slab_allocator::statistics() const {
    statistics_type statistics{this->slab_capacity, this->free_slabs.size(), {}};
    for (const size_class& pool : this->size_classes) {
        statistics.pools.push_back(
            pool_statistics_type{pool.block_bytes(), pool.mapped_slabs, pool.free_blocks.size()}
        );
    }
    return statistics;
}

slab_allocator::ptr_type slab_allocator::pool_ptr(std::size_t size_class_id) const {
    return this->base_ptr + (static_cast<ptr_type>(size_class_id) << this->pool_shift);
}

std::size_t slab_allocator::find_pool(std::size_t size) const {
    std::optional<std::size_t> pool_id;
    for (std::size_t candidate = 0; candidate < this->size_classes.size(); candidate++) {
        const std::size_t block_bytes = this->size_classes[candidate].block_bytes();
        if (block_bytes >= size && (!pool_id.has_value() || block_bytes < this->size_classes[*pool_id].block_bytes())) {
            pool_id = candidate;
        }
    }
    assert(pool_id.has_value());
    return *pool_id;
}

slab_allocator::slab_id_range_type slab_allocator::block_slab_ids(std::size_t pool_id, std::uint32_t block_id) const {
    const std::size_t block_bytes = this->size_classes[pool_id].block_bytes();
    const std::size_t start = static_cast<std::size_t>(block_id) * block_bytes;
    const std::size_t pool_first_slab_id = pool_id << (this->pool_shift - this->slab_shift);
    return {
        pool_first_slab_id + (start >> this->slab_shift),
        pool_first_slab_id + ((start + block_bytes - 1) >> this->slab_shift),
    };
}

bool slab_allocator::block_exists(std::size_t pool_id, std::uint32_t block_id) const {
    const std::size_t block_bytes = this->size_classes[pool_id].block_bytes();
    if ((static_cast<std::size_t>(block_id) + 1) * block_bytes > (std::size_t{1} << this->pool_shift)) {
        return false;
    }
    const auto [first_slab_id, last_slab_id] = this->block_slab_ids(pool_id, block_id);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!this->slab_handles[slab_id].mapped()) {
            return false;
        }
    }
    return true;
}

void slab_allocator::pin_block(std::size_t pool_id, std::uint32_t block_id) {
    const auto [first_slab_id, last_slab_id] = this->block_slab_ids(pool_id, block_id);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (this->slab_handles[slab_id].pin_count++ == 0) {
            this->free_slabs.erase(static_cast<std::uint32_t>(slab_id));
        }
    }
}

void slab_allocator::unpin_block(std::size_t pool_id, std::uint32_t block_id) {
    const auto [first_slab_id, last_slab_id] = this->block_slab_ids(pool_id, block_id);
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        assert(this->slab_handles[slab_id].pin_count > 0);
        if (--this->slab_handles[slab_id].pin_count == 0) {
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
    }
}

std::optional<slab_allocator::slab_id_range_type> slab_allocator::find_empty_slab_positions(std::size_t pool_id) const {
    const size_class& pool = this->size_classes[pool_id];
    if (pool.empty_slabs.empty()) {
        return std::nullopt;
    }
    const std::size_t position = pool.empty_slabs.top();
    const std::size_t block_id = (position << this->slab_shift) / pool.block_bytes();
    if ((block_id + 1) * pool.block_bytes() > (std::size_t{1} << this->pool_shift)) {
        return std::nullopt;
    }
    return this->block_slab_ids(pool_id, static_cast<std::uint32_t>(block_id));
}

void slab_allocator::evict_blocks(std::size_t slab_id, std::vector<ptr_range_type>& evicted_blocks) {
    const std::size_t positions = std::size_t{1} << (this->pool_shift - this->slab_shift);
    const std::size_t pool_id = slab_id / positions;
    const std::size_t position = slab_id % positions;
    size_class& pool = this->size_classes[pool_id];
    const std::size_t block_bytes = pool.block_bytes();
    const std::size_t window_blocks = (std::size_t{1} << this->pool_shift) / block_bytes;
    const std::size_t first_block_id = (position << this->slab_shift) / block_bytes;
    const std::size_t end_block_id = std::min(
        window_blocks,
        (((position + 1) << this->slab_shift) - 1) / block_bytes + 1
    );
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
        static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)),
        std::size_t{1} << this->slab_shift
    );
    if (result != CUDA_SUCCESS) {
        return result;
    }
    this->slab_handles[slab_id].is_mapped = false;
    size_class& pool = this->size_classes[slab_id / positions];
    pool.mapped_slabs--;
    pool.empty_slabs.push(static_cast<std::uint32_t>(slab_id % positions));
    return CUDA_SUCCESS;
}

CUresult slab_allocator::map_slab(std::size_t slab_id) {
    slab_handle& slab = this->slab_handles[slab_id];
    assert(!slab.mapped());
    const CUdeviceptr ptr = static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift));
    const std::size_t bytes = std::size_t{1} << this->slab_shift;
    CUresult result = driver().cuMemMap_(ptr, bytes, 0, slab.handle(), 0);
    if (result != CUDA_SUCCESS) {
        return result;
    }
    slab.is_mapped = true;
    this->size_classes[slab_id >> (this->pool_shift - this->slab_shift)].mapped_slabs++;
    std::vector<CUmemAccessDesc> access{{memory_location(this->device), CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
    if (this->device.is_cpu()) {
        for (c10::DeviceIndex gpu = 0; gpu < c10::cuda::device_count(); gpu++) {
            access.push_back({memory_location(at::Device(at::kCUDA, gpu)), CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
        }
    }
    return driver().cuMemSetAccess_(ptr, bytes, access.data(), access.size());
}

std::optional<std::vector<slab_allocator::slab_remap_type>>
slab_allocator::plan_slab_remaps(const slab_id_range_type& slab_ids) const {
    const auto [first_slab_id, last_slab_id] = slab_ids;
    std::size_t sources_needed = 0;
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (!this->slab_handles[slab_id].handle_opt.has_value()) {
            sources_needed++;
        }
    }
    std::vector<std::size_t> sources;
    for (std::uint32_t slab_id : this->free_slabs) {
        if (sources.size() == sources_needed) {
            break;
        }
        if (slab_id < first_slab_id || slab_id > last_slab_id) {
            sources.push_back(slab_id);
        }
    }
    if (sources.size() < sources_needed) {
        return std::nullopt;
    }
    std::vector<slab_remap_type> remaps;
    std::size_t next_source = 0;
    for (std::size_t slab_id = first_slab_id; slab_id <= last_slab_id; slab_id++) {
        if (this->slab_handles[slab_id].mapped()) {
            continue;
        }
        if (this->slab_handles[slab_id].handle_opt.has_value()) {
            remaps.emplace_back(slab_id, slab_id);
        } else {
            remaps.emplace_back(slab_id, sources[next_source++]);
        }
    }
    return remaps;
}

CUresult slab_allocator::remap_slab(const slab_remap_type& remap, std::vector<ptr_range_type>& evicted_blocks) {
    const auto [slab_id, source_slab_id] = remap;
    const std::size_t positions = std::size_t{1} << (this->pool_shift - this->slab_shift);
    size_class& pool = this->size_classes[slab_id / positions];
    const std::size_t position = slab_id % positions;
    assert(!pool.empty_slabs.empty() && pool.empty_slabs.top() == position);
    pool.empty_slabs.pop();
    const std::size_t blocks_below_end = (((position + 1) << this->slab_shift) + pool.block_bytes() - 1) /
        pool.block_bytes();
    if (blocks_below_end > pool.free_blocks.capacity()) {
        pool.free_blocks.grow(static_cast<std::uint32_t>(blocks_below_end));
    }

    if (source_slab_id != slab_id) {
        this->free_slabs.erase(static_cast<std::uint32_t>(source_slab_id));
        if (this->slab_handles[source_slab_id].mapped()) {
            const CUresult unmapped = this->unmap_slab(source_slab_id);
            if (unmapped != CUDA_SUCCESS) {
                this->free_slabs.push_back(static_cast<std::uint32_t>(source_slab_id));
                pool.empty_slabs.push(static_cast<std::uint32_t>(position));
                return unmapped;
            }
            this->evict_blocks(source_slab_id, evicted_blocks);
        }
        assert(!this->slab_handles[slab_id].handle_opt.has_value());
        std::swap(this->slab_handles[source_slab_id], this->slab_handles[slab_id]);
    }

    const CUresult mapped = this->map_slab(slab_id);
    if (mapped == CUDA_SUCCESS) {
        if (source_slab_id != slab_id) {
            this->free_slabs.push_back(static_cast<std::uint32_t>(slab_id));
        }
        return CUDA_SUCCESS;
    }
    bool slab_usable = true;
    if (this->slab_handles[slab_id].mapped()) {
        const CUresult unmapped = driver().cuMemUnmap_(
            static_cast<CUdeviceptr>(this->base_ptr + (slab_id << this->slab_shift)),
            std::size_t{1} << this->slab_shift
        );
        if (unmapped == CUDA_SUCCESS) {
            this->slab_handles[slab_id].is_mapped = false;
            pool.mapped_slabs--;
        } else {
            slab_usable = false;
        }
    }
    if (!this->slab_handles[slab_id].mapped()) {
        pool.empty_slabs.push(static_cast<std::uint32_t>(position));
    }
    if (slab_usable && !this->free_slabs.contains(static_cast<std::uint32_t>(slab_id))) {
        this->free_slabs.push_front(static_cast<std::uint32_t>(slab_id));
    }
    return mapped;
}

void slab_allocator::add_new_blocks(std::size_t pool_id, const slab_id_range_type& slab_ids) {
    size_class& pool = this->size_classes[pool_id];
    const std::size_t block_bytes = pool.block_bytes();
    const std::size_t pool_first_slab_id = pool_id << (this->pool_shift - this->slab_shift);
    const std::size_t first_block_id = ((slab_ids.first - pool_first_slab_id) << this->slab_shift) / block_bytes;
    const std::size_t last_block_id = (((slab_ids.second - pool_first_slab_id + 1) << this->slab_shift) - 1) /
        block_bytes;
    for (std::size_t block_id = last_block_id + 1; block_id > first_block_id; block_id--) {
        const std::uint32_t candidate = static_cast<std::uint32_t>(block_id - 1);
        if (candidate < pool.free_blocks.capacity() && this->block_exists(pool_id, candidate) &&
            !pool.free_blocks.contains(candidate)) {
            pool.free_blocks.push_front(candidate);
        }
    }
}

slab_allocator::allocation_result slab_allocator::allocate(std::size_t size) {
    const std::size_t pool_id = this->find_pool(size);
    size_class& pool = this->size_classes[pool_id];
    const std::size_t block_bytes = pool.block_bytes();

    if (!pool.free_blocks.empty()) {
        const std::uint32_t block_id = pool.free_blocks.front();
        pool.free_blocks.erase(block_id);
        this->pin_block(pool_id, block_id);
        const ptr_type block_ptr = this->pool_ptr(pool_id) + static_cast<ptr_type>(block_id) * block_bytes;
        this->on_eviction(ptr_range(block_ptr, block_bytes, 1));
        return block_ptr;
    }

    const std::optional<slab_id_range_type> slab_ids = this->find_empty_slab_positions(pool_id);
    if (!slab_ids.has_value()) {
        return std::unexpected(allocation_error{allocation_error::cause_type::no_free_slab, CUDA_SUCCESS});
    }
    const std::optional<std::vector<slab_remap_type>> remaps = this->plan_slab_remaps(*slab_ids);
    if (!remaps.has_value()) {
        return std::unexpected(allocation_error{allocation_error::cause_type::no_free_slab, CUDA_SUCCESS});
    }

    c10::cuda::CUDAGuard guard(guard_device_index(this->device));
    std::vector<ptr_range_type> evicted_blocks;
    std::optional<slab_id_range_type> remapped_slab_ids;
    CUresult failure = CUDA_SUCCESS;
    for (const slab_remap_type& remap : *remaps) {
        failure = this->remap_slab(remap, evicted_blocks);
        if (failure != CUDA_SUCCESS) {
            break;
        }
        if (remapped_slab_ids.has_value()) {
            remapped_slab_ids->second = remap.first;
        } else {
            remapped_slab_ids = slab_id_range_type{remap.first, remap.first};
        }
    }
    if (remapped_slab_ids.has_value()) {
        this->add_new_blocks(pool_id, *remapped_slab_ids);
    }
    if (failure != CUDA_SUCCESS) {
        this->report_evictions(evicted_blocks);
        return std::unexpected(allocation_error{allocation_error::cause_type::driver_error, failure});
    }

    const std::uint32_t block_id = pool.free_blocks.front();
    pool.free_blocks.erase(block_id);
    this->pin_block(pool_id, block_id);
    const ptr_type block_ptr = this->pool_ptr(pool_id) + static_cast<ptr_type>(block_id) * block_bytes;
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
    const std::uint32_t block_id = static_cast<std::uint32_t>(
        (block_ptr - this->pool_ptr(pool_id)) / pool.block_bytes()
    );
    assert(!pool.free_blocks.contains(block_id));
    pool.free_blocks.push_back(block_id);
    this->unpin_block(pool_id, block_id);
}

}  // namespace pulsarlm::core
