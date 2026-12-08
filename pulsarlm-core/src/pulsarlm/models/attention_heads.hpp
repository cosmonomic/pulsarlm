#pragma once

#include "pulsarlm/communicator.hpp"

#include <cstdint>

namespace pulsarlm::models {

/*!
 * @brief The query heads and the KV heads of one GPU when the GPUs of a communicator split the attention heads in rank
 * order.
 *
 * Each GPU holds n_heads / size query heads. When size is at most n_kv_heads, each GPU holds n_kv_heads / size KV
 * heads. Otherwise each GPU holds one KV head, which size / n_kv_heads consecutive ranks share.
 */
struct attention_heads {
    /*!
     * @throws std::invalid_argument When the size of comm does not divide n_heads, or when the size of comm neither
     * divides n_kv_heads nor is a multiple of n_kv_heads.
     */
    attention_heads(std::int64_t n_heads, std::int64_t n_kv_heads, const communicator& comm);

    std::int64_t n_heads;
    std::int64_t n_kv_heads;
    std::int64_t local_query_heads;
    std::int64_t local_kv_heads;
    /*!
     * @brief The index of the first local KV head among all KV heads.
     */
    std::int64_t first_kv_head;
    /*!
     * @brief The position of the first local query head within the group of query heads of its KV head.
     */
    std::int64_t mass_head_offset;
};

}  // namespace pulsarlm::models
