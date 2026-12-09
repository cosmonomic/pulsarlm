#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The sliding window layout of one attention layer, whose block holds the keys and the values of every local
 * KV head.
 */
class sliding_window_layout {
  public:
    /*!
     * @brief Appends one sliding window layout with layout_id to descriptors. The row of the layout in the batch
     * tensors that have one row per layout is its position in descriptors.
     *
     * @param window The number of positions that an input token attends, the position of the input token included.
     */
    sliding_window_layout(
        const attention_heads& heads,
        std::int64_t head_dim,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::int64_t window,
        std::uint32_t layout_id,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @param k [input tokens, local KV heads, head_dim], unrotated.
     * @param v [input tokens, local KV heads, head_dim].
     */
    void write(const at::Tensor& k, const at::Tensor& v, const batch& b) const;

    const attention_heads& heads() const;
    std::int64_t head_dim() const;
    std::int64_t page_size() const;
    std::int64_t window() const;
    std::int64_t row() const;
    std::int64_t key_offset() const;
    std::int64_t value_offset() const;

  private:
    attention_heads layout_heads;
    std::int64_t layout_head_dim;
    std::int64_t layout_page_size;
    std::int64_t layout_window;
    std::int64_t layout_row;
    std::int64_t layout_key_offset;
    std::int64_t layout_value_offset;
};

}  // namespace pulsarlm::models
