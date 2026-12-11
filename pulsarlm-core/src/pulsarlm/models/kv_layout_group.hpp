#pragma once

#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"

#include <ATen/core/Tensor.h>
#include <c10/core/ScalarType.h>

#include <cstdint>
#include <span>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The kv layouts of one attention layer, one per local KV head, which that layer and later layers read.
 */
class kv_layout_group {
  public:
    /*!
     * @brief Appends one kv layout per local KV head to descriptors, whose blocks hold the keys and the values. The
     * layout of KV head k has the layout id first_layout_id + k, where k counts all KV heads.
     *
     * The rows of these layouts in the batch tensors that have one row per layout are their positions in
     * descriptors. The layouts have no reader until add_reader.
     */
    static kv_layout_group keys_and_values(
        const attention_heads& heads,
        std::int64_t head_dim,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::uint32_t first_layout_id,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @brief As keys_and_values, but the blocks hold only the values, which are also the keys.
     */
    static kv_layout_group values_only(
        const attention_heads& heads,
        std::int64_t head_dim,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::uint32_t first_layout_id,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @brief Appends one draft kv layout per local KV head to descriptors, whose blocks hold the keys and the values and
     * stay as long as a block of one of followed_layout_ids for the same page stays. The layout of KV head k has the
     * layout id first_layout_id + k, where k counts all KV heads. Draft layouts have no readers that measure mass.
     */
    static kv_layout_group draft(
        const attention_heads& heads,
        std::int64_t head_dim,
        at::ScalarType dtype,
        std::int64_t page_size,
        std::uint32_t first_layout_id,
        std::span<const std::uint32_t> followed_layout_ids,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @brief Adds attention_heads::local_query_heads_per_kv_head for one more reader to kv_block_descriptor::query_heads
     * of every layout.
     *
     * @param descriptors The descriptors of the constructor.
     * @pre The layouts are not draft layouts.
     * @return The index of the reader among the readers of the layouts, from 0.
     */
    std::int64_t add_reader(std::vector<block_descriptor>& descriptors);

    /*!
     * @param k [input tokens, local KV heads, head_dim], unrotated.
     * @param v [input tokens, local KV heads, head_dim].
     * @pre The layouts hold keys and values.
     */
    void write(const at::Tensor& k, const at::Tensor& v, const batch& b) const;

    /*!
     * @param values [input tokens, local KV heads, head_dim], unrotated.
     * @pre The layouts hold only values.
     */
    void write(const at::Tensor& values, const batch& b) const;

    const attention_heads& heads() const;
    std::int64_t head_dim() const;
    std::int64_t page_size() const;
    std::int64_t first_row() const;
    std::int64_t key_offset() const;
    std::int64_t value_offset() const;
    std::int64_t readers() const;

  private:
    kv_layout_group(
        const attention_heads& heads,
        std::int64_t head_dim,
        std::int64_t page_size,
        std::int64_t first_row,
        std::int64_t key_offset,
        std::int64_t value_offset,
        bool draft_layouts
    );

    attention_heads group_heads;
    std::int64_t group_head_dim;
    std::int64_t group_page_size;
    std::int64_t group_first_row;
    std::int64_t group_key_offset;
    std::int64_t group_value_offset;
    std::int64_t group_readers;
    bool draft_layouts;
};

}  // namespace pulsarlm::models
