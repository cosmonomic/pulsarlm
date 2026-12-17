#include "pulsarlm/models/swa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/swa.hpp"

#include <ATen/ATen.h>

namespace pulsarlm::models {

swa_attention::swa_attention(const at::Tensor& rope_turns, double scale, std::int64_t max_context_window)
: rope_turns(rope_turns),
  scale(scale),
  max_context_window(max_context_window) {}

at::Tensor swa_attention::operator()(const at::Tensor& q, const sliding_window_layout& layout, const batch& b) const {
    const attention_heads& heads = layout.heads();
    return ops::cuda::attention::swa(
        q,
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::block_list{
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .sequence_rope_positions = b.sequence_rope_positions,
            .sequence_offsets = b.sequence_offsets.narrow(0, layout.row(), 1),
            .page_size = layout.page_size(),
        },
        heads.local_kv_heads,
        layout.key_offset(),
        layout.value_offset(),
        this->max_context_window,
        this->rope_turns,
        this->scale,
        layout.window()
    );
}

}  // namespace pulsarlm::models
