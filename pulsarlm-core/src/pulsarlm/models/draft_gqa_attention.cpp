#include "pulsarlm/models/draft_gqa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/gqa.hpp"

namespace pulsarlm::models {

draft_gqa_attention::draft_gqa_attention(
    const ops::rope_parameters& rope,
    double scale,
    std::int64_t max_context_window
)
: rope(rope),
  scale(scale),
  max_context_window(max_context_window) {}

at::Tensor draft_gqa_attention::operator()(const at::Tensor& q, const kv_layout_group& layouts, const batch& b) const {
    return ops::cuda::attention::draft_gqa(
        q,
        b.request_offsets,
        b.request_rope_positions,
        b.sequence_block_ptrs,
        b.sequence_rope_positions,
        b.sequence_offsets.narrow(0, layouts.first_row(), layouts.heads().local_kv_heads),
        layouts.page_size(),
        layouts.key_offset(),
        layouts.value_offset(),
        this->max_context_window,
        this->rope.theta,
        this->rope.partial_rotary_factor,
        this->rope.llama3_scaling,
        this->scale
    );
}

}  // namespace pulsarlm::models
