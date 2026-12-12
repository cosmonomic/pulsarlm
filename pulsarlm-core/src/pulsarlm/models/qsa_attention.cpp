#include "pulsarlm/models/qsa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/qsa.hpp"
#include "pulsarlm/ops/cuda/block_list.hpp"

namespace pulsarlm::models {

qsa_attention::qsa_attention(
    kv_layout_group& layouts,
    std::vector<block_descriptor>& descriptors,
    const ops::rope_parameters& rope,
    double scale,
    const ops::rope_parameters& index_rope,
    double index_scale,
    std::int64_t top_key_groups,
    std::int64_t max_decode_tokens,
    std::int64_t max_context_window
)
: rope(rope),
  scale(scale),
  index_rope(index_rope),
  index_scale(index_scale),
  top_key_groups(top_key_groups),
  max_decode_tokens(max_decode_tokens),
  max_context_window(max_context_window),
  reader(layouts.add_reader(descriptors)) {}

at::Tensor qsa_attention::operator()(
    const at::Tensor& q,
    const at::Tensor& index_queries,
    const kv_layout_group& layouts,
    const index_key_layout& index_layout,
    const batch& b,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm
) const {
    const attention_heads& heads = layouts.heads();
    ops::cuda::mass_output mass{
        .request_mass_weights = b.request_mass_weights,
        .sequence_mass_offsets = b.sequence_mass_offsets.narrow(0, layouts.first_row(), heads.local_kv_heads),
        .max_decode_tokens = this->max_decode_tokens,
        .mass_head_offset = this->reader * heads.local_query_heads_per_kv_head,
        .mass_column_stride = layouts.readers() * heads.local_query_heads_per_kv_head,
        .sequence_mass = sequence_mass,
        .sequence_mass_norm = sequence_mass_norm,
    };
    return ops::cuda::attention::qsa(
        q,
        index_queries,
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::block_list{
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .sequence_rope_positions = b.sequence_rope_positions,
            .sequence_offsets = b.sequence_offsets.narrow(0, layouts.first_row(), heads.local_kv_heads),
            .page_size = layouts.page_size(),
        },
        b.sequence_offsets.narrow(0, index_layout.row(), 1),
        layouts.key_offset(),
        layouts.value_offset(),
        index_layout.key_group_offset(),
        index_layout.ratio(),
        this->top_key_groups,
        this->max_context_window,
        this->rope,
        this->scale,
        this->index_rope,
        this->index_scale,
        mass,
        counters
    );
}

}  // namespace pulsarlm::models
