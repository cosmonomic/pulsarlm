#pragma once

#include "pulsarlm/ops/cuda/dispatch.cuh"

namespace pulsarlm::ops::cuda::attn {

// CTA width of the combine kernel.
constexpr int cta_threads = 128;

using supported_page_dims = cuda::dim_list<"page size", 16, 32>;
using supported_head_dims = cuda::dim_list<"head dim", 64, 128, 256, 512>;
using supported_index_head_dims = cuda::dim_list<"index head dim", 64, 128, 256, 512>;

}  // namespace pulsarlm::ops::cuda::attn
