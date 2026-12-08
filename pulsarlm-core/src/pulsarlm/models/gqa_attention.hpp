#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/models/attention_heads.hpp"
#include "pulsarlm/ops/rope_parameters.hpp"

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <vector>

namespace pulsarlm::models {

/*!
 * @brief The grouped-query attention of one layer over a kv layout per local KV head, followed by the output
 * projection.
 */
class gqa_attention {
  public:
    /*!
     * @brief Appends one kv layout per local KV head to descriptors. The layout of KV head k has the layout id
     * first_layout_id + k, where k counts all KV heads.
     *
     * The rows of this layer in the batch tensors that have one row per layout are the positions of these
     * descriptors in descriptors.
     *
     * @param o_proj [hidden dim, local query heads × head_dim].
     * @param descriptors The block descriptors of the model, in the order of model::block_descriptors().
     */
    gqa_attention(
        const at::Tensor& o_proj,
        const attention_heads& heads,
        std::int64_t head_dim,
        const ops::rope_parameters& rope,
        std::int64_t page_size,
        std::int64_t draft_slots,
        std::int64_t max_context_window,
        std::uint32_t first_layout_id,
        std::vector<block_descriptor>& descriptors
    );

    /*!
     * @brief Writes k and v into the blocks of the input tokens, and returns the output projection of the attention
     * of q over the keys of each request.
     *
     * @param q [input tokens, local query heads, head_dim], unrotated.
     * @param k [input tokens, local KV heads, head_dim], unrotated.
     * @param v [input tokens, local KV heads, head_dim].
     * @param counters int32 [at least ops::cuda::attention::gqa_counters(blocks)] zeros, where blocks is the largest
     * number of blocks that the local KV heads of one layer list together in a batch. The call leaves the counters
     * zero.
     * @param sequence_mass model_output::sequence_mass, whose segments of this layer the call fills.
     * @param sequence_mass_norm model_output::sequence_mass_norm, whose segments of this layer the call fills.
     * @param comm The communicator of the heads.
     * @return [input tokens, hidden dim], the output of the layer summed over the GPUs of comm.
     */
    at::Tensor operator()(
        const at::Tensor& q,
        const at::Tensor& k,
        const at::Tensor& v,
        const batch& b,
        at::Tensor& counters,
        at::Tensor& sequence_mass,
        at::Tensor& sequence_mass_norm,
        const communicator& comm
    ) const;

  private:
    at::Tensor o_proj;  // [hidden dim, local query heads × head_dim]
    attention_heads heads;
    std::int64_t head_dim;
    ops::rope_parameters rope;
    std::int64_t page_size;
    std::int64_t draft_slots;
    std::int64_t max_context_window;
    std::int64_t first_row;
    std::int64_t key_offset;
    std::int64_t value_offset;
};

}  // namespace pulsarlm::models
