#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "pulsarlm/model.hpp"

namespace pulsarlm::core {

/*!
 * @brief The size class of one cache layer's blocks, and the byte offset of each of the layer's tensors inside a block
 * of that layer on this GPU.
 *
 * The offset of a tensor that the layer does not store has no meaning.
 */
struct block_offsets {
    std::size_t size_class;
    std::size_t keys;
    std::size_t values;
    std::size_t index_keys;
    std::size_t last_hidden;
    std::size_t states;
};

/*!
 * @brief The size classes of the blocks on this GPU, and the place of each cache layer's tensors inside the blocks
 * of that layer.
 *
 * Each shard computes one block_layout from the layer_cache_descriptors() of the model and from the
 * layer_cache_descriptor() of the draft head. The shard creates the shard's block_cache from the layout, and the ops
 * read the tensors of each layer at the offsets that the layout gives for that layer.
 */
struct block_layout {
    /*!
     * @brief The number of bytes in one block of each size class, for the part of the block that is on this GPU.
     */
    std::vector<std::size_t> size_class_bytes;  // [size classes]
    /*!
     * @brief The draft layer is the last entry when there is a draft layer.
     */
    std::vector<block_offsets> layers;  // [cache layers]
};

/*!
 * @brief Computes the block layout of this GPU.
 *
 * make_block_layout rounds the size of each layer's block up to the next size class. A size class is 2^n, 1.25 × 2^n,
 * 1.5 × 2^n or 1.75 × 2^n bytes for some n ≥ 7.
 *
 * @param descriptors The descriptors of the model's cache layers, followed by the descriptor of the draft layer when
 * there is a draft layer.
 */
block_layout make_block_layout(std::span<const layer_cache_descriptor> descriptors);

}  // namespace pulsarlm::core
