#include "pulsarlm/models/attention_heads.hpp"

#include <format>
#include <stdexcept>

namespace pulsarlm::models {

attention_heads::attention_heads(std::int64_t n_heads, std::int64_t n_kv_heads, const communicator& comm)
: n_heads(n_heads),
  n_kv_heads(n_kv_heads) {
    const auto size = static_cast<std::int64_t>(comm.size());
    const auto rank = static_cast<std::int64_t>(comm.rank());
    if (n_heads % size != 0) {
        throw std::invalid_argument(std::format("{} query heads do not split across {} GPUs", n_heads, size));
    }
    this->local_query_heads = n_heads / size;
    if (size <= n_kv_heads) {
        if (n_kv_heads % size != 0) {
            throw std::invalid_argument(std::format("{} KV heads do not split across {} GPUs", n_kv_heads, size));
        }
        this->local_kv_heads = n_kv_heads / size;
        this->first_kv_head = rank * this->local_kv_heads;
    } else {
        if (size % n_kv_heads != 0) {
            throw std::invalid_argument(std::format("{} KV heads do not repeat over {} GPUs", n_kv_heads, size));
        }
        this->local_kv_heads = 1;
        this->first_kv_head = rank / (size / n_kv_heads);
    }
    this->mass_head_offset = rank * this->local_query_heads - this->first_kv_head * (n_heads / n_kv_heads);
}

}  // namespace pulsarlm::models
