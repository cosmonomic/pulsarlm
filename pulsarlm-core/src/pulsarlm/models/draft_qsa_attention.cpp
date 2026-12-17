#include "pulsarlm/models/draft_qsa_attention.hpp"

#include "pulsarlm/ops/cuda/attention/qsa.hpp"
#include "pulsarlm/ops/cuda/block_list.hpp"

namespace pulsarlm::models {

draft_qsa_attention::draft_qsa_attention(
    const at::Tensor& rope_turns,
    double scale,
    const at::Tensor& index_rope_turns,
    double index_scale,
    std::int64_t top_key_groups,
    std::int64_t max_context_window
)
: rope_turns(rope_turns),
  scale(scale),
  index_rope_turns(index_rope_turns),
  index_scale(index_scale),
  top_key_groups(top_key_groups),
  max_context_window(max_context_window) {}

at::Tensor draft_qsa_attention::operator()(
    const at::Tensor& q,
    const at::Tensor& index_queries,
    const kv_layout_group& layouts,
    const index_key_layout& index_layout,
    const batch& b
) const {
    return ops::cuda::attention::draft_qsa(
        q,
        index_queries,
        ops::cuda::token_list{
            .request_offsets = b.request_offsets,
            .request_rope_positions = b.request_rope_positions,
        },
        ops::cuda::block_list{
            .sequence_block_ptrs = b.sequence_block_ptrs,
            .sequence_rope_positions = b.sequence_rope_positions,
            .sequence_offsets = b.sequence_offsets.narrow(0, layouts.first_row(), layouts.heads().local_kv_heads),
            .page_size = layouts.page_size(),
        },
        b.sequence_offsets.narrow(0, index_layout.row(), 1),
        layouts.key_offset(),
        layouts.value_offset(),
        index_layout.key_group_offset(),
        index_layout.ratio(),
        this->top_key_groups,
        this->max_context_window,
        this->rope_turns,
        this->scale,
        this->index_rope_turns,
        this->index_scale
    );
}

}  // namespace pulsarlm::models
