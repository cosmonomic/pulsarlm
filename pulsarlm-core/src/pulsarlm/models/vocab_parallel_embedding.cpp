#include "pulsarlm/models/vocab_parallel_embedding.hpp"

#include <ATen/ATen.h>

#include <cassert>

namespace pulsarlm::models {

vocab_parallel_embedding::vocab_parallel_embedding(const at::Tensor& weight, const communicator& comm)
: weight(weight),
  first_token_id(static_cast<std::int64_t>(comm.rank()) * weight.size(0)) {
    assert(weight.dim() == 2);
}

at::Tensor vocab_parallel_embedding::operator()(const at::Tensor& token_ids, const communicator& comm) const {
    const std::int64_t rows = this->weight.size(0);
    const at::Tensor local_token_ids = token_ids - this->first_token_id;
    const at::Tensor local_tokens = (local_token_ids >= 0) & (local_token_ids < rows);
    at::Tensor x = at::where(
        local_tokens.unsqueeze(1),
        this->weight.index_select(0, local_token_ids.clamp(0, rows - 1)),
        0
    );
    comm.all_reduce(x);
    return x;
}

}  // namespace pulsarlm::models
