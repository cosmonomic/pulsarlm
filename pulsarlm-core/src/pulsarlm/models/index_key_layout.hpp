#pragma once

#include "pulsarlm/model.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>
#include <span>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The index key layout of one indexed attention layer, whose blocks contain the index keys of one page and the
 * key groups of those index keys.
 */
class index_key_layout {
  public:
    /*!
     * @brief Appends one index_key_block_descriptor with layout_id and followed_layout_ids to descriptors. The row of
     * the layout in the batch tensors that have one row per layout is its position in descriptors.
     *
     * @param ratio The number of index keys in one key group, which divides page_size.
     * @param norm_weight fp32 [index_head_dim], the weight of the RMSNorm of a key group.
     */
    index_key_layout(
        std::int64_t index_head_dim,
        std::int64_t ratio,
        const at::Tensor& norm_weight,
        double eps,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::uint32_t layout_id,
        std::span<const std::uint32_t> followed_layout_ids,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @brief Writes the index keys of the input tokens of the batch, and then the key groups that those index keys
     * complete.
     *
     * @param index_keys [input tokens, index_head_dim], unnormalized and unrotated, in the dtype of the constructor.
     */
    void write(const at::Tensor& index_keys, const batch& b) const;

    std::int64_t row() const;
    std::int64_t ratio() const;
    std::int64_t index_key_offset() const;
    std::int64_t key_group_offset() const;

  private:
    at::Tensor norm_weight;  // fp32 [index_head_dim]
    double eps;
    at::ScalarType dtype;
    std::int64_t page_size;
    std::int64_t layout_row;
    std::int64_t layout_ratio;
    std::int64_t layout_index_key_offset;
    std::int64_t layout_key_group_offset;
};

}  // namespace pulsarlm::models
