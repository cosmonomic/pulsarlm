#include "pulsarlm/models/index_key_layout.hpp"

#include "pulsarlm/ops/cuda/block_list.hpp"
#include "pulsarlm/ops/cuda/block_writes.hpp"

#include <array>
#include <cassert>
#include <cstddef>

namespace pulsarlm::models {

index_key_layout::index_key_layout(
    std::int64_t index_head_dim,
    std::int64_t ratio,
    const at::Tensor& norm_weight,
    double eps,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::uint32_t layout_id,
    std::span<const std::uint32_t> followed_layout_ids,
    std::vector<block_descriptor>& descriptors
)
: norm_weight(norm_weight),
  eps(eps),
  dtype(dtype),
  page_size(page_size),
  layout_row(static_cast<std::int64_t>(descriptors.size())),
  layout_ratio(ratio) {
    assert(page_size % ratio == 0);
    const std::size_t element_bytes = c10::elementSize(dtype);
    const std::array<std::size_t, 3> offsets = block_offsets(
        {static_cast<std::size_t>(page_size * index_head_dim) * element_bytes,
         static_cast<std::size_t>(page_size / ratio * index_head_dim) * element_bytes}
    );
    this->layout_index_key_offset = static_cast<std::int64_t>(offsets[0]);
    this->layout_key_group_offset = static_cast<std::int64_t>(offsets[1]);
    descriptors.emplace_back(
        index_key_block_descriptor{
            .bytes = offsets[2],
            .layout_id = layout_id,
            .followed_layout_ids = std::vector<std::uint32_t>(followed_layout_ids.begin(), followed_layout_ids.end()),
        }
    );
}

void index_key_layout::write(const at::Tensor& index_keys, const batch& b) const {
    const ops::cuda::token_list tokens{
        .request_offsets = b.request_offsets,
        .request_rope_positions = b.request_rope_positions,
    };
    const ops::cuda::written_block_list blocks{
        .request_block_offsets = b.request_block_offsets.narrow(0, this->layout_row, 1),
        .sequence_block_ptrs = b.sequence_block_ptrs,
        .page_size = this->page_size,
    };
    ops::cuda::write_index_keys(index_keys, tokens, blocks, this->layout_index_key_offset);
    ops::cuda::write_key_groups(
        tokens,
        blocks,
        this->layout_ratio,
        this->layout_index_key_offset,
        this->layout_key_group_offset,
        this->norm_weight,
        this->eps,
        this->dtype
    );
}

std::int64_t index_key_layout::row() const {
    return this->layout_row;
}

std::int64_t index_key_layout::ratio() const {
    return this->layout_ratio;
}

std::int64_t index_key_layout::index_key_offset() const {
    return this->layout_index_key_offset;
}

std::int64_t index_key_layout::key_group_offset() const {
    return this->layout_key_group_offset;
}

}  // namespace pulsarlm::models
