#include "pulsarlm/ops/block_packing.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/Sleep.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

const at::Device device(at::kCUDA, 0);

/*!
 * @brief Device memory that a test splits into blocks at byte offsets that the test chooses.
 */
class block_memory {
  public:
    explicit block_memory(std::int64_t bytes, std::int64_t value)
    : storage(at::full({bytes}, value, at::device(device).dtype(at::kByte))) {}

    std::int64_t ptr(std::int64_t offset) const {
        return reinterpret_cast<std::int64_t>(this->storage.data_ptr<std::uint8_t>()) + offset;
    }

    at::Tensor bytes(std::int64_t offset, std::int64_t size) const {
        return this->storage.slice(0, offset, offset + size).cpu();
    }

    void fill(std::int64_t offset, std::int64_t size, std::int64_t value) {
        this->storage.slice(0, offset, offset + size).fill_(value);
    }

    void fill_from(const at::Tensor& bytes) {
        this->storage.slice(0, 0, bytes.numel()).copy_(bytes);
    }

  private:
    at::Tensor storage;
};

using block_type = std::pair<std::int64_t, std::int64_t>;  // (offset in block_memory, bytes)

std::pair<at::Tensor, at::Tensor> device_tensors(const block_memory& memory, const std::vector<block_type>& blocks) {
    std::vector<std::int64_t> ptrs;
    std::vector<std::int64_t> offsets{0};
    for (const auto& [offset, bytes] : blocks) {
        ptrs.push_back(memory.ptr(offset));
        offsets.push_back(offsets.back() + bytes);
    }
    return {
        at::tensor(ptrs, at::dtype(at::kLong)).to(device),
        at::tensor(offsets, at::dtype(at::kLong)).to(device),
    };
}

std::int64_t total_bytes(const std::vector<block_type>& blocks) {
    std::int64_t total = 0;
    for (const auto& [offset, bytes] : blocks) {
        total += bytes;
    }
    return total;
}

at::Tensor constant_bytes(std::int64_t bytes, std::int64_t value) {
    return at::full({bytes}, value, at::dtype(at::kByte));
}

}  // namespace

TEST_CASE("pack_blocks copies the blocks one after another in block_ptrs order, each taking its own bytes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(1 << 20, 0);
    const std::vector<block_type> blocks{{4096, 48}, {0, 1024}, {65536, 16}, {8192, 4096 + 16}};
    for (std::size_t i = 0; i < blocks.size(); i++) {
        memory.fill(blocks[i].first, blocks[i].second, static_cast<std::int64_t>(i) + 1);
    }
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor data = cuda::pack_blocks(ptrs, offsets, total_bytes(blocks));
    REQUIRE(data.device() == device);
    REQUIRE(data.scalar_type() == at::kByte);
    REQUIRE(
        at::equal(
            data.cpu(),
            at::cat(
                {constant_bytes(48, 1), constant_bytes(1024, 2), constant_bytes(16, 3), constant_bytes(4096 + 16, 4)}
            )
        )
    );
}

TEST_CASE("unpack_blocks then pack_blocks returns the data, for blocks from 16 bytes to more than a megabyte") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(4 << 20, 0);
    const std::vector<block_type>
        blocks{{0, 16}, {1024, 160}, {2048, 224}, {1 << 20, (1 << 20) + 256}, {512, 32}, {16, 48}, {3008, 16}};
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor data = at::randint(256, {total_bytes(blocks)}, at::device(device).dtype(at::kByte));
    cuda::unpack_blocks(data, ptrs, offsets);
    REQUIRE(at::equal(cuda::pack_blocks(ptrs, offsets, total_bytes(blocks)).cpu(), data.cpu()));
    std::int64_t start = 0;
    for (const auto& [offset, bytes] : blocks) {
        REQUIRE(at::equal(memory.bytes(offset, bytes), data.slice(0, start, start + bytes).cpu()));
        start += bytes;
    }
}

TEST_CASE("unpack_blocks writes only the bytes of the blocks it names") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(8192, 1);
    const std::vector<block_type> blocks{{1024, 512}, {4096, 32}};
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor data = at::full({total_bytes(blocks)}, 9, at::device(device).dtype(at::kByte));
    cuda::unpack_blocks(data, ptrs, offsets);
    REQUIRE(at::equal(memory.bytes(0, 1024), constant_bytes(1024, 1)));
    REQUIRE(at::equal(memory.bytes(1024, 512), constant_bytes(512, 9)));
    REQUIRE(at::equal(memory.bytes(1536, 4096 - 1536), constant_bytes(4096 - 1536, 1)));
    REQUIRE(at::equal(memory.bytes(4096, 32), constant_bytes(32, 9)));
    REQUIRE(at::equal(memory.bytes(4128, 8192 - 4128), constant_bytes(8192 - 4128, 1)));
}

TEST_CASE("blocks of zero bytes take no bytes in data, between blocks and on their own") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(4096, 0);
    SECTION("between blocks") {
        const std::vector<block_type> blocks{{0, 32}, {1024, 0}, {2048, 48}};
        memory.fill(0, 32, 1);
        memory.fill(1024, 16, 7);
        memory.fill(2048, 48, 2);
        const auto [ptrs, offsets] = device_tensors(memory, blocks);
        const at::Tensor data = cuda::pack_blocks(ptrs, offsets, total_bytes(blocks));
        REQUIRE(at::equal(data.cpu(), at::cat({constant_bytes(32, 1), constant_bytes(48, 2)})));
        cuda::unpack_blocks(at::full({total_bytes(blocks)}, 9, at::device(device).dtype(at::kByte)), ptrs, offsets);
        REQUIRE(at::equal(memory.bytes(1024, 16), constant_bytes(16, 7)));
        REQUIRE(at::equal(memory.bytes(2048, 48), constant_bytes(48, 9)));
    }
    SECTION("only blocks of zero bytes") {
        const std::vector<block_type> blocks{{0, 0}, {512, 0}, {1024, 0}};
        memory.fill(0, 4096, 3);
        const auto [ptrs, offsets] = device_tensors(memory, blocks);
        REQUIRE(cuda::pack_blocks(ptrs, offsets, 0).numel() == 0);
        cuda::unpack_blocks(at::empty({0}, at::device(device).dtype(at::kByte)), ptrs, offsets);
        REQUIRE(at::equal(memory.bytes(0, 4096), constant_bytes(4096, 3)));
    }
}

TEST_CASE("unpack_blocks then pack_blocks returns the data for more blocks than a grid dimension other than x holds") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t block_count = 70000;
    block_memory memory(block_count * 32, 0);
    std::vector<block_type> blocks;
    for (std::int64_t i = 0; i < block_count; i++) {
        blocks.emplace_back(32 * (block_count - 1 - i), 16);
    }
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor data = at::randint(256, {total_bytes(blocks)}, at::device(device).dtype(at::kByte));
    cuda::unpack_blocks(data, ptrs, offsets);
    REQUIRE(at::equal(cuda::pack_blocks(ptrs, offsets, total_bytes(blocks)), data));
}

TEST_CASE("pack_blocks addresses data past 2^31 bytes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t region = std::int64_t{1} << 20;
    const std::int64_t copies = 2049;
    block_memory memory(region, 0);
    const at::Tensor pattern = at::randint(256, {region}, at::device(device).dtype(at::kByte));
    memory.fill_from(pattern);
    const std::vector<block_type> blocks(copies, block_type{0, region});
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor data = cuda::pack_blocks(ptrs, offsets, total_bytes(blocks));
    REQUIRE(total_bytes(blocks) > (std::int64_t{1} << 31));
    REQUIRE(at::equal(data.view({copies, region}), pattern.unsqueeze(0).expand({copies, region})));
}

TEST_CASE("pack_blocks and unpack_blocks queue their kernels on the current stream") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(8192, 0);
    const std::vector<block_type> blocks{{0, 4096}, {4096, 4096}};
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor filled = at::full({total_bytes(blocks)}, 4, at::device(device).dtype(at::kByte));
    c10::cuda::getCurrentCUDAStream().synchronize();
    c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
    at::Tensor data;
    {
        c10::cuda::CUDAStreamGuard guard(stream);
        at::cuda::sleep(1 << 28);
        memory.fill(0, 8192, 4);
        data = cuda::pack_blocks(ptrs, offsets, total_bytes(blocks));
        at::cuda::sleep(1 << 28);
        cuda::unpack_blocks(at::full({total_bytes(blocks)}, 6, at::device(device).dtype(at::kByte)), ptrs, offsets);
    }
    stream.synchronize();
    REQUIRE(at::equal(data.cpu(), filled.cpu()));
    REQUIRE(at::equal(memory.bytes(0, 8192), constant_bytes(8192, 6)));
}

TEST_CASE("pack_blocks and unpack_blocks with no blocks copy nothing") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(1024, 3);
    const auto [ptrs, offsets] = device_tensors(memory, {});
    REQUIRE(cuda::pack_blocks(ptrs, offsets, 0).numel() == 0);
    cuda::unpack_blocks(at::empty({0}, at::device(device).dtype(at::kByte)), ptrs, offsets);
    REQUIRE(at::equal(memory.bytes(0, 1024), constant_bytes(1024, 3)));
}

TEST_CASE("unpack_blocks rejects data that does not start at a multiple of 16 bytes") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    block_memory memory(1024, 0);
    const std::vector<block_type> blocks{{0, 16}};
    const auto [ptrs, offsets] = device_tensors(memory, blocks);
    const at::Tensor buffer = at::zeros({64}, at::device(device).dtype(at::kByte));
    REQUIRE_THROWS(cuda::unpack_blocks(buffer.narrow(0, 8, 16), ptrs, offsets));
}

}  // namespace pulsarlm::ops::testing
