#pragma once

#include <cstddef>
#include <cstdint>

#include "pulsarlm/digest.hpp"

namespace pulsarlm {

/*!
 * @brief The key that identifies the content of a block.
 *
 * The key is made of the digest of the page that the block contains and the global id of the layout of the block. A
 * page digest and a layout id identify the same content on every GPU and in the block store.
 */
struct block_key {
    digest page_digest;
    std::uint32_t layout_id;

    friend bool operator==(const block_key& a, const block_key& b) noexcept = default;
};

struct block_key_hash {
    /*!
     * @brief The low half of the digest is already uniformly distributed, so the hash only mixes the layout id into
     * it.
     */
    std::size_t operator()(const block_key& key) const noexcept {
        return static_cast<std::size_t>(key.page_digest.lo ^ (std::uint64_t{key.layout_id} * 0x9e3779b97f4a7c15));
    }
};

}  // namespace pulsarlm
