#include "pulsarlm/models/gqa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/gqa.hpp"

#include <ATen/ATen.h>

namespace pulsarlm::models {

gqa_attention::gqa_attention(
    kv_layout_group& layouts,
    std::vector<block_descriptor>& descriptors,
    const at::Tensor& rope_turns,
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    std::int64_t max_decode_tokens,
    std::int64_t max_context_window
)
: rope_turns(rope_turns),
  scale(scale),
  k_norm_weight(k_norm_weight),
  max_decode_tokens(max_decode_tokens),
  max_context_window(max_context_window),
  reader(layouts.add_reader(descriptors)) {}

at::Tensor gqa_attention::operator()(
    const at::Tensor& q,
    const kv_layout_group& layouts,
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
    return ops::cuda::attention::gqa(
        q,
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
        layouts.key_offset(),
        layouts.value_offset(),
        this->max_context_window,
        this->rope_turns,
        this->scale,
        this->k_norm_weight,
        mass,
        counters
    );
}

}  // namespace pulsarlm::models
