#include "pulsarlm/models/swa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/swa.hpp"

#include <ATen/ATen.h>

namespace pulsarlm::models {

swa_attention::swa_attention(const ops::rope_parameters& rope, double scale, std::int64_t max_context_window)
: rope(rope),
  scale(scale),
  max_context_window(max_context_window) {}

at::Tensor swa_attention::operator()(const at::Tensor& q, const sliding_window_layout& layout, const batch& b) const {
    const attention_heads& heads = layout.heads();
    return ops::cuda::attention::swa(
        q,
        b.request_offsets,
        b.request_rope_positions,
        b.sequence_block_ptrs,
        b.sequence_rope_positions,
        b.sequence_offsets.select(0, layout.row()),
        layout.page_size(),
        heads.local_kv_heads,
        layout.key_offset(),
        layout.value_offset(),
        this->max_context_window,
        this->rope.theta,
        this->rope.partial_rotary_factor,
        this->rope.llama3_scaling,
        this->scale,
        layout.window()
    );
}

}  // namespace pulsarlm::models
