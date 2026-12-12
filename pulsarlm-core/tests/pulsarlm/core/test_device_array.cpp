#include "pulsarlm/core/device_array.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"

#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

struct pair_value {
    std::int64_t first;
    double second;
};

bool on_device(const void* pointer) {
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess && attributes.type == cudaMemoryTypeDevice &&
        attributes.device == device.index();
}

}  // namespace

TEST_CASE("a default array has size 0 and no memory") {
    const device_array<std::int32_t> array;

    REQUIRE(array.size() == 0);
    REQUIRE(array.data() == nullptr);
}

TEST_CASE("an array of a size has that size and memory on the device") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const device_array<pair_value> array(device, 5);

    REQUIRE(array.size() == 5);
    REQUIRE(array.data() != nullptr);
    REQUIRE(on_device(array.data()));
}

TEST_CASE("the value at an index is the value at the address of the first value plus the index") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const device_array<pair_value> array(device, 4);

    for (std::size_t index = 0; index < 4; index++) {
        REQUIRE(&array[index] == array.data() + index);
    }
}

TEST_CASE("the values that a copy writes to an array read back equal") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const device_array<std::int64_t> array(device, 3);
    const std::vector<std::int64_t> written{7, -3, 1'000'000'000'000};

    REQUIRE(cudaMemcpy(array.data(), written.data(), 3 * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    std::vector<std::int64_t> read(3, 0);
    REQUIRE(cudaMemcpy(read.data(), &array[0], 3 * sizeof(std::int64_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    REQUIRE((read == written));
}

TEST_CASE("an array that moves leaves its source empty and keeps its memory and values") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    device_array<std::int64_t> source(device, 2);
    const std::vector<std::int64_t> written{11, 12};
    REQUIRE(cudaMemcpy(source.data(), written.data(), 2 * sizeof(std::int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
    const std::int64_t* memory = source.data();

    const device_array<std::int64_t> target(std::move(source));

    REQUIRE(source.size() == 0);
    REQUIRE(source.data() == nullptr);
    REQUIRE(target.size() == 2);
    REQUIRE(target.data() == memory);
    std::vector<std::int64_t> read(2, 0);
    REQUIRE(cudaMemcpy(read.data(), target.data(), 2 * sizeof(std::int64_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE((read == written));
}

TEST_CASE("an array that a move assignment receives has the memory of the source, and the source is empty") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    device_array<std::int64_t> source(device, 2);
    const std::int64_t* memory = source.data();
    device_array<std::int64_t> target(device, 1);

    target = std::move(source);

    REQUIRE(source.size() == 0);
    REQUIRE(source.data() == nullptr);
    REQUIRE(target.size() == 2);
    REQUIRE(target.data() == memory);
}

}  // namespace pulsarlm::core::testing
