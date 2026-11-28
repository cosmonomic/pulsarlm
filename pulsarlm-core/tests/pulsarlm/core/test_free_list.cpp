#include "pulsarlm/core/free_list.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

std::vector<std::uint32_t> drain(free_list& list) {
    std::vector<std::uint32_t> indices;
    while (!list.empty()) {
        indices.push_back(list.front());
        list.erase(list.front());
    }
    return indices;
}

}  // namespace

TEST_CASE("a new free list contains no index") {
    free_list list(4);
    REQUIRE(list.empty());
    REQUIRE(list.size() == 0);
}

TEST_CASE("the front is the index pushed back first") {
    free_list list(4);
    list.push_back(2);
    list.push_back(0);
    list.push_back(3);
    REQUIRE(list.size() == 3);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{2, 0, 3}));
}

TEST_CASE("an index pushed to the front comes before every other index") {
    free_list list(4);
    list.push_back(1);
    list.push_back(2);
    list.push_front(3);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{3, 1, 2}));
}

TEST_CASE("an index leaves from the middle and the rest keep their order") {
    free_list list(4);
    list.push_back(0);
    list.push_back(1);
    list.push_back(2);
    list.push_back(3);
    list.erase(2);
    list.erase(0);
    REQUIRE(list.size() == 2);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{1, 3}));
}

TEST_CASE("an erased index goes back at the end when pushed back again") {
    free_list list(3);
    list.push_back(0);
    list.push_back(1);
    list.push_back(2);
    list.erase(0);
    list.push_back(0);
    list.erase(2);
    list.push_back(2);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{1, 0, 2}));
}

TEST_CASE("a list emptied through erase accepts indices again") {
    free_list list(2);
    list.push_back(0);
    list.erase(0);
    REQUIRE(list.empty());
    list.push_front(1);
    list.push_back(0);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{1, 0}));
}

TEST_CASE("grow keeps the order of the listed indices and adds none") {
    free_list list(2);
    list.push_back(1);
    list.push_back(0);
    list.grow(5);
    REQUIRE(list.size() == 2);
    list.push_back(4);
    list.push_front(3);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{3, 1, 0, 4}));
}

TEST_CASE("an index pushed back after the last index left comes last") {
    free_list list(4);
    list.push_back(0);
    list.push_back(1);
    list.push_back(2);
    list.erase(2);
    list.push_back(3);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{0, 1, 3}));
}

TEST_CASE("an index pushed to the front after the last index left comes first") {
    free_list list(3);
    list.push_back(0);
    list.push_back(1);
    list.erase(1);
    list.push_front(2);
    list.push_back(1);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{2, 0, 1}));
}

TEST_CASE("an empty list grows and accepts the new indices") {
    free_list list(1);
    list.grow(3);
    REQUIRE(list.empty());
    list.push_back(2);
    list.push_back(0);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{2, 0}));
}

TEST_CASE("contains reports the indices in the list, through pushes, erases and growth") {
    free_list list(3);
    REQUIRE_FALSE(list.contains(0));
    list.push_back(1);
    list.push_front(2);
    REQUIRE(list.contains(1));
    REQUIRE(list.contains(2));
    REQUIRE_FALSE(list.contains(0));
    list.erase(2);
    REQUIRE_FALSE(list.contains(2));
    REQUIRE(list.contains(1));
    list.erase(1);
    REQUIRE_FALSE(list.contains(1));
    list.grow(4);
    REQUIRE_FALSE(list.contains(3));
    list.push_back(3);
    REQUIRE(list.contains(3));
}

TEST_CASE("capacity is the bound given at construction and by grow") {
    free_list list(3);
    REQUIRE(list.capacity() == 3);
    list.push_back(2);
    REQUIRE(list.capacity() == 3);
    list.grow(7);
    REQUIRE(list.capacity() == 7);
    REQUIRE(list.size() == 1);
}

TEST_CASE("iteration visits the indices from the front of the list to the back, without changing the list") {
    free_list list(6);
    list.push_back(4);
    list.push_back(1);
    list.push_front(5);
    list.push_back(0);
    list.erase(1);
    std::vector<std::uint32_t> visited;
    for (std::uint32_t index : list) {
        visited.push_back(index);
    }
    REQUIRE((visited == std::vector<std::uint32_t>{5, 4, 0}));
    REQUIRE(list.size() == 3);
    REQUIRE((drain(list) == std::vector<std::uint32_t>{5, 4, 0}));
}

TEST_CASE("an empty list has no index to iterate") {
    free_list list(3);
    REQUIRE(list.begin() == list.end());
    list.push_back(2);
    list.erase(2);
    REQUIRE(list.begin() == list.end());
}

}  // namespace pulsarlm::core::testing
