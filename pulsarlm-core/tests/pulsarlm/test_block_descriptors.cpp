#include "pulsarlm/model.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vector>

namespace pulsarlm::testing {

TEST_CASE("an empty list of block descriptors is valid") {
    const std::vector<block_descriptor> descriptors;
    REQUIRE(check_block_descriptors(descriptors));
}

TEST_CASE("block descriptors of every kind with a chain of 2 followed layouts are valid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 128},
        recurrent_state_block_descriptor{.bytes = 256, .layout_id = 2},
        hidden_state_block_descriptor{.bytes = 32, .layout_id = 3, .followed_layout_ids = {0}},
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 4, .followed_layout_ids = {0}},
        index_key_block_descriptor{.bytes = 16, .layout_id = 5, .followed_layout_ids = {4}},
    };
    REQUIRE(check_block_descriptors(descriptors));
}

TEST_CASE("a block descriptor of 0 bytes is invalid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 0, .layout_id = 0, .query_heads = 2},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("a block descriptor whose bytes are not a multiple of 16 is invalid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 24, .layout_id = 0, .query_heads = 2},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("two block descriptors with the same layout id are invalid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        recurrent_state_block_descriptor{.bytes = 256, .layout_id = 0},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("a followed layout id that names no block descriptor is invalid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 1, .followed_layout_ids = {7}},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("a chain of 3 followed layouts is invalid") {
    const std::vector<block_descriptor> descriptors{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = 2},
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 1, .followed_layout_ids = {0}},
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 2, .followed_layout_ids = {1}},
        index_key_block_descriptor{.bytes = 16, .layout_id = 3, .followed_layout_ids = {2}},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("a block descriptor that follows its own layout is invalid") {
    const std::vector<block_descriptor> descriptors{
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 0, .followed_layout_ids = {0}},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

TEST_CASE("two block descriptors that follow each other are invalid") {
    const std::vector<block_descriptor> descriptors{
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 0, .followed_layout_ids = {1}},
        index_key_block_descriptor{.bytes = 16, .layout_id = 1, .followed_layout_ids = {0}},
    };
    REQUIRE_FALSE(check_block_descriptors(descriptors));
}

}  // namespace pulsarlm::testing
