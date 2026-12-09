#include "pulsarlm/models/swa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/swa.hpp"

#include <ATen/ATen.h>

namespace pulsarlm::models {

swa_attention::swa_attention(
    const at::Tensor& o_proj,
    const ops::rope_parameters& rope,
    double scale,
    std::int64_t max_context_window
)
: o_proj(o_proj),
  rope(rope),
  scale(scale),
  max_context_window(max_context_window) {}

at::Tensor swa_attention::operator()(
    const at::Tensor& q,
    const sliding_window_layout& layout,
    const batch& b,
    const communicator& comm
) const {
    const attention_heads& heads = layout.heads();
    const at::Tensor o = ops::cuda::attention::swa(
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
    at::Tensor output = at::linear(o.view({q.size(0), heads.local_query_heads * layout.head_dim()}), this->o_proj);
    comm.all_reduce(output);
    return output;
}

}  // namespace pulsarlm::models
