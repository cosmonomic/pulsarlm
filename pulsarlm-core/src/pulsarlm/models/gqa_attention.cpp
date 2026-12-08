#include "pulsarlm/models/gqa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/gqa.hpp"
#include "pulsarlm/ops/cuda/block_writes.hpp"

#include <ATen/ATen.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <optional>

namespace pulsarlm::models {

gqa_attention::gqa_attention(
    const at::Tensor& o_proj,
    const attention_heads& heads,
    std::int64_t head_dim,
    const ops::rope_parameters& rope,
    std::int64_t page_size,
    std::int64_t draft_slots,
    std::int64_t max_context_window,
    std::uint32_t first_layout_id,
    std::vector<block_descriptor>& descriptors
)
: o_proj(o_proj),
  heads(heads),
  head_dim(head_dim),
  rope(rope),
  page_size(page_size),
  draft_slots(draft_slots),
  max_context_window(max_context_window),
  first_row(static_cast<std::int64_t>(descriptors.size())) {
    assert(o_proj.dim() == 2 && o_proj.size(1) == heads.local_query_heads * head_dim);
    const std::size_t tensor_bytes = static_cast<std::size_t>(page_size * head_dim) *
        c10::elementSize(o_proj.scalar_type());
    const std::array<std::size_t, 3> offsets = block_offsets({tensor_bytes, tensor_bytes});
    this->key_offset = static_cast<std::int64_t>(offsets[0]);
    this->value_offset = static_cast<std::int64_t>(offsets[1]);
    for (std::int64_t head = heads.first_kv_head; head < heads.first_kv_head + heads.local_kv_heads; head++) {
        descriptors.emplace_back(
            kv_block_descriptor{
                .bytes = offsets[2],
                .layout_id = first_layout_id + static_cast<std::uint32_t>(head),
                .query_heads = static_cast<std::size_t>(heads.n_heads / heads.n_kv_heads),
            }
        );
    }
}

at::Tensor gqa_attention::operator()(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const batch& b,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm,
    const communicator& comm
) const {
    const std::int64_t tokens = q.size(0);
    const std::int64_t local_kv_heads = this->heads.local_kv_heads;
    ops::cuda::write_kvs(
        k,
        v,
        b.request_offsets,
        b.request_rope_positions,
        b.request_block_offsets.narrow(0, this->first_row, local_kv_heads),
        b.sequence_block_ptrs,
        this->page_size,
        this->key_offset,
        this->value_offset
    );
    const at::Tensor o = ops::cuda::attention::gqa(
        q,
        b.request_offsets,
        b.request_rope_positions,
        b.request_mass_weights,
        b.sequence_block_ptrs,
        b.sequence_rope_positions,
        b.sequence_offsets.narrow(0, this->first_row, local_kv_heads),
        b.sequence_mass_offsets.narrow(0, this->first_row, local_kv_heads),
        this->page_size,
        this->key_offset,
        this->value_offset,
        this->max_context_window,
        this->rope.theta,
        this->rope.partial_rotary_factor,
        this->rope.llama3_scaling,
        1.0 / std::sqrt(static_cast<double>(this->head_dim)),
        std::nullopt,
        this->draft_slots,
        this->heads.mass_head_offset,
        this->heads.n_heads / this->heads.n_kv_heads,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    at::Tensor output = at::linear(o.view({tokens, this->heads.local_query_heads * this->head_dim}), this->o_proj);
    comm.all_reduce(output);
    return output;
}

}  // namespace pulsarlm::models
