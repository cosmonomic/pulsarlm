#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/sampling.hpp"
#include "pulsarlm/models/model_fixtures.hpp"

#include <ATen/ATen.h>

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace pulsarlm::core::testing {

using models::testing::device;
using models::testing::local_vocab_rows;
using models::testing::on_every_rank;

/*!
 * @brief The columns of the last dimension of logits that rank among size ranks holds, padded with random values past
 * the vocabulary, as lm_head returns them: [..., local vocabulary rows].
 */
inline at::Tensor local_logits(const at::Tensor& logits, std::int64_t rank, std::int64_t size) {
    const std::int64_t vocab = logits.size(-1);
    const std::int64_t rows = local_vocab_rows(vocab, size);
    std::vector<std::int64_t> padded_sizes = logits.sizes().vec();
    padded_sizes.back() = rows * size;
    at::Tensor padded = 50.0 * at::randn(padded_sizes, logits.options());
    padded.narrow(-1, 0, vocab).copy_(logits);
    return padded.narrow(-1, rank * rows, rows).contiguous();
}

/*!
 * @brief The token ids [first, last) whose logits rank among size ranks holds, for a vocabulary of vocab token ids.
 */
inline std::pair<std::int64_t, std::int64_t> local_token_ids(std::int64_t vocab, std::int64_t rank, std::int64_t size) {
    const std::int64_t rows = local_vocab_rows(vocab, size);
    return {rank * rows, std::min((rank + 1) * rows, vocab)};
}

/*!
 * @brief The communicators of size ranks on one GPU, or a group of one GPU.
 */
inline std::vector<communicator> make_communicators(std::int64_t size) {
    return size == 1 ? std::vector<communicator>(1)
                     : communicator::make_on_one_device(device, static_cast<std::size_t>(size));
}

/*!
 * @brief Sampling inputs of rows rows with the temperature, top_k and top_p of each row, row r drawing with seed and
 * the draw count first_count + r.
 */
inline sampling_inputs make_inputs(
    const std::vector<float>& temperatures,
    const std::vector<std::int64_t>& top_k,
    const std::vector<float>& top_p,
    std::int64_t seed,
    std::int64_t first_count
) {
    const auto rows = static_cast<std::int64_t>(temperatures.size());
    std::vector<std::int64_t> draws(2 * static_cast<std::size_t>(rows));
    bool filters = false;
    for (std::int64_t row = 0; row < rows; row++) {
        draws[static_cast<std::size_t>(row)] = seed;
        draws[static_cast<std::size_t>(rows + row)] = first_count + row;
        const auto index = static_cast<std::size_t>(row);
        filters |= temperatures[index] > 0.0f &&
            (top_k[index] < std::numeric_limits<std::int64_t>::max() || top_p[index] < 1.0f);
    }
    return sampling_inputs{
        .temperatures = at::tensor(temperatures, at::dtype(at::kFloat)).to(device),
        .top_k = at::tensor(top_k, at::dtype(at::kLong)).to(device),
        .top_p = at::tensor(top_p, at::dtype(at::kFloat)).to(device),
        .draws = at::tensor(draws, at::dtype(at::kLong)).view({2, rows}).to(device),
        .filters = filters,
    };
}

}  // namespace pulsarlm::core::testing
