#pragma once

namespace pulsarlm::ops {

/*!
 * @brief The activation of the gate of a gated product: at::silu, or at::gelu with the approximation "tanh".
 */
enum class activation { silu, gelu_tanh };

}  // namespace pulsarlm::ops
