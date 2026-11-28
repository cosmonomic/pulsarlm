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
    std::size_t operator()(const block_key& key) const noexcept;
};

}  // namespace pulsarlm
