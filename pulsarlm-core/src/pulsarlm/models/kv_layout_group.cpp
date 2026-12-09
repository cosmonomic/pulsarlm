#include "pulsarlm/models/kv_layout_group.hpp"

#include "pulsarlm/ops/cuda/block_writes.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <variant>

namespace pulsarlm::models {

namespace {

std::size_t tensor_bytes(std::int64_t page_size, std::int64_t head_dim, at::ScalarType dtype) {
    return static_cast<std::size_t>(page_size * head_dim) * c10::elementSize(dtype);
}

void append_descriptors(
    const attention_heads& heads,
    std::size_t bytes,
    std::uint32_t first_layout_id,
    std::vector<block_descriptor>& descriptors
) {
    for (std::int64_t head = heads.first_kv_head; head < heads.first_kv_head + heads.local_kv_heads; head++) {
        descriptors.emplace_back(
            kv_block_descriptor{
                .bytes = bytes,
                .layout_id = first_layout_id + static_cast<std::uint32_t>(head),
                .query_heads = 0,
            }
        );
    }
}

}  // namespace

kv_layout_group::kv_layout_group(
    const attention_heads& heads,
    std::int64_t head_dim,
    std::int64_t page_size,
    std::int64_t first_row,
    std::int64_t key_offset,
    std::int64_t value_offset,
    bool draft_layouts
)
: group_heads(heads),
  group_head_dim(head_dim),
  group_page_size(page_size),
  group_first_row(first_row),
  group_key_offset(key_offset),
  group_value_offset(value_offset),
  group_readers(0),
  draft_layouts(draft_layouts) {}

kv_layout_group kv_layout_group::keys_and_values(
    const attention_heads& heads,
    std::int64_t head_dim,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::uint32_t first_layout_id,
    std::vector<block_descriptor>& descriptors
) {
    const std::size_t bytes = tensor_bytes(page_size, head_dim, dtype);
    const std::array<std::size_t, 3> offsets = block_offsets({bytes, bytes});
    const auto first_row = static_cast<std::int64_t>(descriptors.size());
    append_descriptors(heads, offsets[2], first_layout_id, descriptors);
    return kv_layout_group(
        heads,
        head_dim,
        page_size,
        first_row,
        static_cast<std::int64_t>(offsets[0]),
        static_cast<std::int64_t>(offsets[1]),
        false
    );
}

kv_layout_group kv_layout_group::values_only(
    const attention_heads& heads,
    std::int64_t head_dim,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::uint32_t first_layout_id,
    std::vector<block_descriptor>& descriptors
) {
    const std::array<std::size_t, 2> offsets = block_offsets({tensor_bytes(page_size, head_dim, dtype)});
    const auto first_row = static_cast<std::int64_t>(descriptors.size());
    append_descriptors(heads, offsets[1], first_layout_id, descriptors);
    const auto offset = static_cast<std::int64_t>(offsets[0]);
    return kv_layout_group(heads, head_dim, page_size, first_row, offset, offset, false);
}

kv_layout_group kv_layout_group::draft(
    const attention_heads& heads,
    std::int64_t head_dim,
    at::ScalarType dtype,
    std::int64_t page_size,
    std::uint32_t first_layout_id,
    std::span<const std::uint32_t> followed_layout_ids,
    std::vector<block_descriptor>& descriptors
) {
    const std::size_t bytes = tensor_bytes(page_size, head_dim, dtype);
    const std::array<std::size_t, 3> offsets = block_offsets({bytes, bytes});
    const auto first_row = static_cast<std::int64_t>(descriptors.size());
    for (std::int64_t head = heads.first_kv_head; head < heads.first_kv_head + heads.local_kv_heads; head++) {
        descriptors.emplace_back(
            draft_kv_block_descriptor{
                .bytes = offsets[2],
                .layout_id = first_layout_id + static_cast<std::uint32_t>(head),
                .followed_layout_ids = std::vector<std::uint32_t>(
                    followed_layout_ids.begin(),
                    followed_layout_ids.end()
                ),
            }
        );
    }
    return kv_layout_group(
        heads,
        head_dim,
        page_size,
        first_row,
        static_cast<std::int64_t>(offsets[0]),
        static_cast<std::int64_t>(offsets[1]),
        true
    );
}

std::int64_t kv_layout_group::add_reader(std::vector<block_descriptor>& descriptors) {
    assert(!this->draft_layouts);
    const auto group = static_cast<std::size_t>(this->group_heads.n_heads / this->group_heads.n_kv_heads);
    for (std::int64_t row = this->group_first_row; row < this->group_first_row + this->group_heads.local_kv_heads;
         row++) {
        std::get<kv_block_descriptor>(descriptors[static_cast<std::size_t>(row)]).query_heads += group;
    }
    return this->group_readers++;
}

void kv_layout_group::write(const at::Tensor& k, const at::Tensor& v, const batch& b) const {
    assert(this->group_key_offset != this->group_value_offset);
    ops::cuda::write_kvs(
        k,
        v,
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::written_block_list{
            .request_block_offsets = b.request_block_offsets
                                         .narrow(0, this->group_first_row, this->group_heads.local_kv_heads),
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .page_size = this->group_page_size,
        },
        this->group_key_offset,
        this->group_value_offset
    );
}

void kv_layout_group::write(const at::Tensor& values, const batch& b) const {
    assert(this->group_key_offset == this->group_value_offset);
    ops::cuda::write_keys(
        values,
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::written_block_list{
            .request_block_offsets = b.request_block_offsets
                                         .narrow(0, this->group_first_row, this->group_heads.local_kv_heads),
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .page_size = this->group_page_size,
        },
        this->group_key_offset
    );
}

const attention_heads& kv_layout_group::heads() const {
    return this->group_heads;
}

std::int64_t kv_layout_group::head_dim() const {
    return this->group_head_dim;
}

std::int64_t kv_layout_group::page_size() const {
    return this->group_page_size;
}

std::int64_t kv_layout_group::first_row() const {
    return this->group_first_row;
}

std::int64_t kv_layout_group::key_offset() const {
    return this->group_key_offset;
}

std::int64_t kv_layout_group::value_offset() const {
    return this->group_value_offset;
}

std::int64_t kv_layout_group::readers() const {
    return this->group_readers;
}

}  // namespace pulsarlm::models
