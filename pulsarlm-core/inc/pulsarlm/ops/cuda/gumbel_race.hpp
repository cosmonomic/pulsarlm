#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>

namespace pulsarlm::ops::cuda {

/*!
 * @brief Queues on the current stream a Gumbel race per row of scores, whose noise depends on the token id
 * first_column + column, so that the races over the parts of a vocabulary split by columns combine into the race over
 * the whole vocabulary.
 *
 * Row r wins at the column with the largest score / temperatures[r] + g, where g is Gumbel noise of the row's seed and
 * draw count, of noise_stream and of the token id. A row with a temperature of at most 0 wins at the largest score.
 * The race key of a winner is the order-preserving bits of its noisy score in the high 32 bits and 0xffffffff minus
 * its token id in the low 32 bits, so the largest key over the parts is the winner over the whole vocabulary, and a
 * tie goes to the lower token id.
 *
 * @param scores [rows, columns], contiguous.
 * @param temperatures fp32 [rows].
 * @param draws int64 [2, rows], the seed of each row, then its draw count.
 * @param first_column A multiple of 4.
 * @return int64 [rows], the race key of the winner of each row.
 */
at::Tensor gumbel_race(
    const at::Tensor& scores,
    const at::Tensor& temperatures,
    const at::Tensor& draws,
    std::int64_t first_column,
    std::int64_t noise_stream
);

}  // namespace pulsarlm::ops::cuda
