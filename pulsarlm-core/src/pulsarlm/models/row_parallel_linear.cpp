#include "pulsarlm/models/row_parallel_linear.hpp"

#include <utility>

namespace pulsarlm::models {

row_parallel_linear::row_parallel_linear(linear&& weight)
: weight(std::move(weight)) {}

at::Tensor row_parallel_linear::operator()(const at::Tensor& x, const communicator& comm) const {
    at::Tensor output = this->weight.apply(x);
    comm.all_reduce(output);
    return output;
}

}  // namespace pulsarlm::models
