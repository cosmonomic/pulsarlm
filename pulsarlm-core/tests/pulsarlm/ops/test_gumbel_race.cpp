#include "pulsarlm/ops.hpp"
#include "pulsarlm/ops/block_fixtures.hpp"
#include "pulsarlm/ops/philox_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

at::Tensor make_draws(const std::vector<std::int64_t>& seeds, const std::vector<std::int64_t>& counts) {
    std::vector<std::int64_t> seeds_then_counts(seeds);
    seeds_then_counts.insert(seeds_then_counts.end(), counts.begin(), counts.end());
    return int64_device(seeds_then_counts).view({2, static_cast<std::int64_t>(seeds.size())});
}

at::Tensor winning_tokens(const at::Tensor& keys) {
    return 0xffffffffll - keys.bitwise_and(0xffffffffll);
}

/*!
 * @return The largest race key of each row over the races of the parts of scores that start at the columns in
 * first_columns, each part ending where the next part starts and the last part at the end of scores.
 */
at::Tensor race_parts(
    const at::Tensor& scores,
    const at::Tensor& temperatures,
    const at::Tensor& draws,
    const std::vector<std::int64_t>& first_columns,
    std::int64_t noise_stream
) {
    std::vector<at::Tensor> part_keys;
    for (std::size_t part = 0; part < first_columns.size(); part++) {
        const std::int64_t end = part + 1 < first_columns.size() ? first_columns[part + 1] : scores.size(1);
        const at::Tensor part_scores = scores.narrow(1, first_columns[part], end - first_columns[part]).contiguous();
        part_keys.push_back(cuda::gumbel_race(part_scores, temperatures, draws, first_columns[part], noise_stream));
    }
    return std::get<0>(at::stack(part_keys).max(0));
}

/*!
 * @return The first columns of parts parts of columns columns, each a multiple of 4.
 */
std::vector<std::int64_t> split_columns(std::int64_t columns, std::int64_t parts) {
    std::vector<std::int64_t> first_columns;
    for (std::int64_t part = 0; part < parts; part++) {
        first_columns.push_back(columns * part / parts / 4 * 4);
    }
    return first_columns;
}

/*!
 * @return The winning token of each row of the race over scores, computed on the host from the Philox draws of
 * noise_stream for the token ids first_column + column.
 */
std::vector<std::int64_t> reference_winners(
    const at::Tensor& scores,
    const std::vector<float>& temperatures,
    const std::vector<std::int64_t>& seeds,
    const std::vector<std::int64_t>& counts,
    std::int64_t first_column,
    std::uint32_t noise_stream
) {
    const at::Tensor host_scores = scores.to(at::kFloat).cpu().contiguous();
    const std::int64_t columns = host_scores.size(1);
    std::vector<std::int64_t> winners;
    for (std::size_t row = 0; row < temperatures.size(); row++) {
        const float* row_scores = host_scores.data_ptr<float>() + static_cast<std::int64_t>(row) * columns;
        std::int64_t winner = 0;
        float best = -INFINITY;
        for (std::int64_t column = 0; column < columns; column++) {
            const std::int64_t token = first_column + column;
            float score = row_scores[column];
            if (temperatures[row] > 0.0f) {
                const auto words = philox_draw(
                    static_cast<std::uint64_t>(seeds[row]),
                    static_cast<std::uint64_t>(counts[row]),
                    static_cast<std::uint32_t>(token / 4),
                    noise_stream
                );
                const float uniform = open_uniform(words[static_cast<std::size_t>(token % 4)]);
                score = score / temperatures[row] - std::log(-std::log(uniform));
            }
            if (score > best) {
                best = score;
                winner = token;
            }
        }
        winners.push_back(winner);
    }
    return winners;
}

}  // namespace

TEST_CASE("the races over the parts of a split vocabulary combine into the race over the whole vocabulary") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(41);
    constexpr std::int64_t vocab = 40001;
    const std::vector<float> temperatures{1.0f, 0.5f, 0.0f, 2.0f, 0.0f, 1.0f, 1.0f, 0.7f};
    const at::Tensor temperature_tensor = at::tensor(temperatures).to(device);
    const at::Tensor draws = make_draws({11, 12, 13, 14, 15, 16, 17, 11}, {0, 5, 2, 9, 1, 0, 3, 4});
    for (at::ScalarType dtype : {at::kFloat, at::kBFloat16}) {
        at::Tensor scores = at::randn({8, vocab}, at::device(device).dtype(at::kFloat));
        scores.select(0, 2).abs_().neg_();
        scores.select(0, 2).narrow(0, vocab - 3, 1).fill_(5.0f);
        scores.select(0, 3).fill_(-200.0f);
        scores.select(0, 3).narrow(0, vocab - 100, 100).fill_(0.0f);
        scores = scores.to(dtype);
        for (std::int64_t noise_stream : {0, 5}) {
            const at::Tensor whole = cuda::gumbel_race(scores, temperature_tensor, draws, 0, noise_stream);
            for (std::int64_t parts : {2, 4}) {
                const std::vector<std::int64_t> first_columns = split_columns(vocab, parts);
                REQUIRE(at::equal(race_parts(scores, temperature_tensor, draws, first_columns, noise_stream), whole));
            }
        }
    }
}

TEST_CASE("noise stream 0 from first column 0 draws the noise of the Philox counter (token id / 4, 0, draw count)") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(42);
    const std::vector<float> temperatures{1.0f, 0.5f, 0.0f, 2.0f, 1.0f, 1.0f};
    const std::vector<std::int64_t> seeds{1, 2, 3, 0x123456789abcll, -7, 99};
    const std::vector<std::int64_t> counts{0, 1, 2, 3, 0x500000003ll, 1000};
    const at::Tensor temperature_tensor = at::tensor(temperatures).to(device);
    const at::Tensor draws = make_draws(seeds, counts);
    const at::Tensor scores = at::randn({6, 1003}, at::device(device).dtype(at::kFloat));
    const at::Tensor keys = cuda::gumbel_race(scores, temperature_tensor, draws, 0, 0);
    const std::vector<std::int64_t> expected = reference_winners(scores, temperatures, seeds, counts, 0, 0);
    REQUIRE(at::equal(winning_tokens(keys).cpu(), at::tensor(expected, at::dtype(at::kLong))));
}

TEST_CASE("a race from a later first column and another noise stream draws the noise of the token ids and the stream") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    at::manual_seed(43);
    const std::vector<float> temperatures{1.0f, 0.5f, 0.0f, 2.0f};
    const std::vector<std::int64_t> seeds{5, 6, 7, 8};
    const std::vector<std::int64_t> counts{4, 3, 2, 1};
    const at::Tensor temperature_tensor = at::tensor(temperatures).to(device);
    const at::Tensor draws = make_draws(seeds, counts);
    const at::Tensor scores = at::randn({4, 503}, at::device(device).dtype(at::kFloat));
    const at::Tensor keys = cuda::gumbel_race(scores, temperature_tensor, draws, 500, 7);
    const std::vector<std::int64_t> expected = reference_winners(scores, temperatures, seeds, counts, 500, 7);
    REQUIRE(at::equal(winning_tokens(keys).cpu(), at::tensor(expected, at::dtype(at::kLong))));
}

TEST_CASE("different noise streams draw different winners for the same seeds and draw counts") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    constexpr std::int64_t rows = 2048;
    constexpr std::int64_t vocab = 1024;
    std::vector<std::int64_t> seeds;
    for (std::int64_t row = 0; row < rows; row++) {
        seeds.push_back(1000 + row);
    }
    const at::Tensor draws = make_draws(seeds, std::vector<std::int64_t>(rows, 3));
    const at::Tensor temperatures = at::ones({rows}, at::device(device).dtype(at::kFloat));
    const at::Tensor scores = at::zeros({rows, vocab}, at::device(device).dtype(at::kFloat));
    const at::Tensor stream_0 = winning_tokens(cuda::gumbel_race(scores, temperatures, draws, 0, 0));
    const at::Tensor stream_1 = winning_tokens(cuda::gumbel_race(scores, temperatures, draws, 0, 1));
    const at::Tensor stream_last = winning_tokens(cuda::gumbel_race(scores, temperatures, draws, 0, 0xffffffffll));
    REQUIRE(stream_0.eq(stream_1).sum().item<std::int64_t>() < rows / 100);
    REQUIRE(stream_1.eq(stream_last).sum().item<std::int64_t>() < rows / 100);
    REQUIRE(std::get<0>(at::_unique(stream_1)).numel() > vocab / 2);
}

}  // namespace pulsarlm::ops::testing
