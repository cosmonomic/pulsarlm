#pragma once

namespace pulsarlm::ops {

/*!
 * @brief The activation of the gate of a gated product: at::silu, at::gelu with the approximation "tanh", or at::sigmoid.
 */
enum class activation { silu, gelu_tanh, sigmoid };

}  // namespace pulsarlm::ops
