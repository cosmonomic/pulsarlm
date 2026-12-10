#include "pulsarlm/ops/cuda/row_ranges.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

const at::Device device(at::kCUDA, 0);

at::Tensor make_table(std::int64_t rows, std::int64_t columns, at::ScalarType dtype) {
    return at::arange(rows * columns, at::device(device).dtype(dtype)).reshape({rows, columns});
}

at::Tensor device_ints(const std::vector<std::int32_t>& values) {
    return at::tensor(values, at::dtype(at::kInt)).to(device);
}

std::vector<std::int64_t> host_longs(const at::Tensor& data) {
    const at::Tensor host = data.cpu();
    return std::vector<std::int64_t>(host.data_ptr<std::int64_t>(), host.data_ptr<std::int64_t>() + host.numel());
}

std::vector<std::int32_t> host_ints(const at::Tensor& data) {
    const at::Tensor host = data.cpu();
    return std::vector<std::int32_t>(host.data_ptr<std::int32_t>(), host.data_ptr<std::int32_t>() + host.numel());
}

}  // namespace

TEST_CASE("ranges of rows copy into the data one after another") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(3, 8, at::kLong),
        device_ints({2, 0, 1}),
        device_ints({1, 5, 0}),
        device_ints({0, 3, 5, 9}),
        9
    );
    REQUIRE(data.device() == device);
    REQUIRE(data.scalar_type() == at::kLong);
    REQUIRE((host_longs(data) == std::vector<std::int64_t>{17, 18, 19, 5, 6, 8, 9, 10, 11}));
}

TEST_CASE("a range without entries copies nothing") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(3, 8, at::kLong),
        device_ints({0, 1, 2}),
        device_ints({0, 0, 0}),
        device_ints({0, 2, 2, 4}),
        4
    );
    REQUIRE((host_longs(data) == std::vector<std::int64_t>{0, 1, 16, 17}));
}

TEST_CASE("the entries after the last range keep what they contained") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(3, 8, at::kLong),
        device_ints({2, 0, 1}),
        device_ints({1, 5, 0}),
        device_ints({0, 3, 5, 9}),
        12
    );
    REQUIRE(data.size(0) == 12);
    REQUIRE((host_longs(data.narrow(0, 0, 9)) == std::vector<std::int64_t>{17, 18, 19, 5, 6, 8, 9, 10, 11}));
}

TEST_CASE("an int32 table gives int32 data") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(2, 4, at::kInt),
        device_ints({1}),
        device_ints({1}),
        device_ints({0, 3}),
        3
    );
    REQUIRE(data.scalar_type() == at::kInt);
    REQUIRE((host_ints(data) == std::vector<std::int32_t>{5, 6, 7}));
}

TEST_CASE("a range can take a whole row") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor table = make_table(2, 1024, at::kLong);
    const at::Tensor
        data = cuda::gather_row_ranges(table, device_ints({1}), device_ints({0}), device_ints({0, 1024}), 1024);
    REQUIRE(at::equal(data.cpu(), table[1].cpu()));
}

TEST_CASE("many ranges copy from many rows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t table_columns = 100;
    std::vector<std::int32_t> rows;
    std::vector<std::int32_t> columns;
    std::vector<std::int32_t> offsets{0};
    std::vector<std::int64_t> expected;
    for (std::int32_t k = 0; k < 640; k++) {
        const std::int32_t row = k % 64;
        const std::int32_t column = k % 7;
        const std::int32_t count = (k * 13) % 50;
        rows.push_back(row);
        columns.push_back(column);
        offsets.push_back(offsets.back() + count);
        for (std::int32_t j = 0; j < count; j++) {
            expected.push_back(row * table_columns + column + j);
        }
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(64, table_columns, at::kLong),
        device_ints(rows),
        device_ints(columns),
        device_ints(offsets),
        offsets.back()
    );
    REQUIRE((host_longs(data) == expected));
}

TEST_CASE("no ranges give data without entries written") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor data = cuda::gather_row_ranges(
        make_table(2, 4, at::kLong),
        device_ints({}),
        device_ints({}),
        device_ints({0}),
        5
    );
    REQUIRE(data.size(0) == 5);
    REQUIRE(data.scalar_type() == at::kLong);
}

TEST_CASE("a tensor with another dtype throws") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const at::Tensor rows = at::tensor(std::vector<std::int64_t>{1}, at::dtype(at::kLong)).to(device);
    REQUIRE_THROWS_AS(
        cuda::gather_row_ranges(make_table(2, 4, at::kLong), rows, device_ints({1}), device_ints({0, 3}), 3),
        c10::Error
    );
}

}  // namespace pulsarlm::ops::testing
