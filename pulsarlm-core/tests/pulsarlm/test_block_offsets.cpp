#include "pulsarlm/model.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>

namespace pulsarlm::testing {

TEST_CASE("tensors of unaligned sizes start at the next multiple of 16, and the block bytes round up to 16") {
    const std::array<std::size_t, 4> offsets = block_offsets({100, 30, 1});
    REQUIRE((offsets == std::array<std::size_t, 4>{0, 112, 144, 160}));
}

TEST_CASE("tensors of sizes that are multiples of 16 follow each other without gaps") {
    const std::array<std::size_t, 3> offsets = block_offsets({32, 64});
    REQUIRE((offsets == std::array<std::size_t, 3>{0, 32, 96}));
}

TEST_CASE("a single tensor starts at 0, and the block bytes are its bytes rounded up to 16") {
    const std::array<std::size_t, 2> offsets = block_offsets({5});
    REQUIRE((offsets == std::array<std::size_t, 2>{0, 16}));
}

TEST_CASE("a tensor of 0 bytes takes no space") {
    const std::array<std::size_t, 4> offsets = block_offsets({0, 20, 0});
    REQUIRE((offsets == std::array<std::size_t, 4>{0, 0, 32, 32}));
}

TEST_CASE("structured bindings name the offsets and the block bytes") {
    const auto [keys, values, bytes] = block_offsets({48, 40});
    REQUIRE(keys == 0);
    REQUIRE(values == 48);
    REQUIRE(bytes == 96);
}

}  // namespace pulsarlm::testing
