#include "pulsarlm/models/gqa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/gqa.hpp"

#include <ATen/ATen.h>

#include <cassert>

namespace pulsarlm::models {

gqa_attention::gqa_attention(
    const at::Tensor& o_proj,
    kv_layout_group& layouts,
    std::vector<block_descriptor>& descriptors,
    const ops::rope_parameters& rope,
    double scale,
    const std::optional<at::Tensor>& k_norm_weight,
    std::int64_t draft_slots,
    std::int64_t max_context_window
)
: o_proj(o_proj),
  rope(rope),
  scale(scale),
  k_norm_weight(k_norm_weight),
  draft_slots(draft_slots),
  max_context_window(max_context_window),
  reader(layouts.add_reader(descriptors)) {
    assert(o_proj.dim() == 2 && o_proj.size(1) == layouts.heads().local_query_heads * layouts.head_dim());
}

at::Tensor gqa_attention::operator()(
    const at::Tensor& q,
    const kv_layout_group& layouts,
    const batch& b,
    at::Tensor& counters,
    at::Tensor& sequence_mass,
    at::Tensor& sequence_mass_norm,
    const communicator& comm
) const {
    const attention_heads& heads = layouts.heads();
    const std::int64_t group = heads.n_heads / heads.n_kv_heads;
    const at::Tensor o = ops::cuda::attention::gqa(
        q,
        b.request_offsets,
        b.request_rope_positions,
        b.request_mass_weights,
        b.sequence_block_ptrs,
        b.sequence_rope_positions,
        b.sequence_offsets.narrow(0, layouts.first_row(), heads.local_kv_heads),
        b.sequence_mass_offsets.narrow(0, layouts.first_row(), heads.local_kv_heads),
        layouts.page_size(),
        layouts.key_offset(),
        layouts.value_offset(),
        this->max_context_window,
        this->rope.theta,
        this->rope.partial_rotary_factor,
        this->rope.llama3_scaling,
        this->scale,
        this->k_norm_weight,
        this->draft_slots,
        this->reader * group + heads.mass_head_offset,
        layouts.readers() * group,
        counters,
        sequence_mass,
        sequence_mass_norm
    );
    at::Tensor output = at::linear(o.view({q.size(0), heads.local_query_heads * layouts.head_dim()}), this->o_proj);
    comm.all_reduce(output);
    return output;
}

}  // namespace pulsarlm::models
