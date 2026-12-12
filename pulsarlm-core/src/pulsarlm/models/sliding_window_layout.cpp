#include "pulsarlm/models/sliding_window_layout.hpp"

#include "pulsarlm/ops/cuda/block_writes.hpp"

#include <array>
#include <cstddef>

namespace pulsarlm::models {

sliding_window_layout::sliding_window_layout(
    const attention_heads& heads,
    std::int64_t head_dim,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::int64_t window,
    std::uint32_t layout_id,
    std::vector<block_descriptor>& descriptors
)
: layout_heads(heads),
  layout_head_dim(head_dim),
  layout_page_size(page_size),
  layout_window(window),
  layout_row(static_cast<std::int64_t>(descriptors.size())) {
    const std::size_t tensor_bytes = static_cast<std::size_t>(page_size * heads.local_kv_heads * head_dim) *
        c10::elementSize(dtype);
    const std::array<std::size_t, 3> offsets = block_offsets({tensor_bytes, tensor_bytes});
    this->layout_key_offset = static_cast<std::int64_t>(offsets[0]);
    this->layout_value_offset = static_cast<std::int64_t>(offsets[1]);
    descriptors.emplace_back(
        sliding_window_block_descriptor{
            .bytes = offsets[2],
            .layout_id = layout_id,
            .window_size = static_cast<std::size_t>(window),
        }
    );
}

void sliding_window_layout::write(const at::Tensor& k, const at::Tensor& v, const batch& b) const {
    ops::cuda::write_kvs(
        k.unsqueeze(1),
        v.unsqueeze(1),
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::written_block_list{
            .request_block_offsets = b.request_block_offsets.narrow(0, this->layout_row, 1),
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .page_size = this->layout_page_size,
        },
        this->layout_key_offset,
        this->layout_value_offset
    );
}

const attention_heads& sliding_window_layout::heads() const {
    return this->layout_heads;
}

std::int64_t sliding_window_layout::head_dim() const {
    return this->layout_head_dim;
}

std::int64_t sliding_window_layout::page_size() const {
    return this->layout_page_size;
}

std::int64_t sliding_window_layout::window() const {
    return this->layout_window;
}

std::int64_t sliding_window_layout::row() const {
    return this->layout_row;
}

std::int64_t sliding_window_layout::key_offset() const {
    return this->layout_key_offset;
}

std::int64_t sliding_window_layout::value_offset() const {
    return this->layout_value_offset;
}

}  // namespace pulsarlm::models
