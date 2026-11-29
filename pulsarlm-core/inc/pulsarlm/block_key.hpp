#pragma once

#include <cstddef>
#include <cstdint>

#include "pulsarlm/digest.hpp"

namespace pulsarlm {

/*!
 * @brief The key that identifies the content of a block.
 *
 * The key is made of the digest of the page that the block contains, the cache layer that the content belongs to,
 * and the KV head that the content belongs to. kv_head is the index of the KV head among all KV heads of the cache
 * layer, not among the KV heads of one shard, so that a key identifies the same content on every GPU and in the
 * block store.
 */
struct block_key {
    digest page_digest;
    std::uint16_t cache_layer;
    std::uint16_t kv_head;

    friend bool operator==(const block_key& a, const block_key& b) noexcept = default;
};

struct block_key_hash {
    /*!
     * @brief The low half of the digest is already uniformly distributed, so the hash only mixes the cache layer and
     * the KV head into it.
     */
    std::size_t operator()(const block_key& key) const noexcept {
        const std::uint64_t layer_and_head = (std::uint64_t{key.cache_layer} << 16) | key.kv_head;
        return static_cast<std::size_t>(key.page_digest.lo ^ (layer_and_head * 0x9e3779b97f4a7c15));
    }
};

}  // namespace pulsarlm
