#include "pulsarlm/core/mass.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <variant>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

constexpr std::size_t size_bucket = 8;
constexpr std::int32_t scratch_request_slot = 3;
constexpr std::int64_t used_request_slots = 3;
constexpr std::int64_t max_decode_tokens = 3;
constexpr std::int64_t layouts = 3;
constexpr double no_threshold = -std::numeric_limits<double>::infinity();
const std::vector<std::int32_t> idle_block_counts{2, 1, 2};
/*!
 * @brief The distance from the history position of a prefill chunk to its prefill end position, which no chunk of the
 * tests reaches.
 */
constexpr std::uint64_t prefill_end_distance = 1000;

engine_shape make_shape(std::size_t max_context_window) {
    return engine_shape{
        .page_size = 4,
        .max_decode_tokens = static_cast<std::size_t>(max_decode_tokens),
        .max_running_requests = static_cast<std::size_t>(used_request_slots),
        .max_context_window = max_context_window,
        .max_prefill_tokens = 8,
    };
}

std::vector<block_descriptor> make_descriptors(std::size_t first_layout_query_heads) {
    return std::vector<block_descriptor>{
        kv_block_descriptor{.bytes = 64, .layout_id = 0, .query_heads = first_layout_query_heads},
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 8},
        kv_block_descriptor{.bytes = 64, .layout_id = 2, .query_heads = 3},
    };
}

/*!
 * @return The query heads of each layout of descriptors, 0 for a layout of another kind than kv.
 */
std::vector<std::int64_t> make_layout_query_heads(const std::vector<block_descriptor>& descriptors) {
    std::vector<std::int64_t> query_heads;
    for (const block_descriptor& descriptor : descriptors) {
        const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
        query_heads.push_back(kv != nullptr ? static_cast<std::int64_t>(kv->query_heads) : 0);
    }
    return query_heads;
}

/*!
 * @brief One request of a step and the eviction policy of the request.
 */
struct mass_request {
    std::int32_t request_slot;
    std::int32_t input_tokens;
    std::int32_t kept_tokens;
    bool reads_table_token;
    std::int64_t history_position;
    std::int64_t cycle_tokens;
    std::int64_t mass_tokens;
    std::int64_t mass_start_position;
    double threshold_quantile;
    double decay;
    std::vector<std::int32_t> block_counts;  // [layouts]
};

std::int64_t window_start(const mass_request& request) {
    const std::int64_t cycle_end = (request.history_position / request.cycle_tokens + 1) * request.cycle_tokens;
    return cycle_end - request.mass_tokens;
}

/*!
 * @return The history position of the first token whose mass the request accumulates in its cycle.
 */
std::int64_t mass_start(const mass_request& request) {
    return std::max(window_start(request), request.mass_start_position);
}

bool takes_part(const mass_request& request) {
    return request.threshold_quantile > no_threshold &&
        request.history_position + request.kept_tokens > mass_start(request);
}

/*!
 * @return The number of tokens over which the accumulated mass of request decays before the mass of the step adds.
 */
std::int64_t decay_tokens(const mass_request& request) {
    const std::int64_t h = request.history_position;
    const std::int64_t w = window_start(request);
    const std::int64_t cycle_start = w + request.mass_tokens - request.cycle_tokens;
    const std::int64_t first_position = std::max(h, request.mass_start_position);
    return h + request.kept_tokens - (first_position > w ? first_position : cycle_start);
}

/*!
 * @return The coefficient of each column of the output of the step for request, 0 for a column that the call must not
 * read.
 */
std::vector<double> column_coefficients(const mass_request& request) {
    std::vector<double> coefficients(max_decode_tokens, 0.0);
    if (!takes_part(request)) {
        return coefficients;
    }
    const double a = request.decay;
    for (std::int64_t j = 0; j < max_decode_tokens; j++) {
        if (request.reads_table_token) {
            if (j < request.kept_tokens) {
                coefficients[j] = a * std::pow(1.0 - a, static_cast<double>(request.kept_tokens - 1 - j));
            }
        } else if (request.input_tokens <= max_decode_tokens ? j < request.input_tokens : j == 0) {
            coefficients[j] = 1.0;
        }
    }
    return coefficients;
}

bool is_column_read(const mass_request& request, std::int64_t j) {
    return column_coefficients(request)[j] != 0.0;
}

/*!
 * @brief A table with the requests of one step, the batch of the step, and an output of the model whose entries that
 * the call must not read are NaN.
 */
class mass_setup {
  public:
    std::vector<mass_request> requests;
    std::vector<std::int64_t> layout_query_heads;
    request_table table;
    queue_step_params queue_params;
    batch b;
    model_output output;
    at::Tensor kept_counts;

    mass_setup(const std::vector<mass_request>& step_requests, std::uint32_t seed)
    : mass_setup(make_shape(16), make_descriptors(2), step_requests, seed) {}

    mass_setup(
        const engine_shape& shape,
        const std::vector<block_descriptor>& descriptors,
        const std::vector<mass_request>& step_requests,
        std::uint32_t seed
    )
    : requests(step_requests),
      layout_query_heads(make_layout_query_heads(descriptors)),
      table(make_request_table(shape, descriptors, 0, at::kFloat, communicator(), device)),
      queue_params(make_padding_params(shape, descriptors, size_bucket, device)) {
        std::mt19937 generator(seed);
        for (std::int32_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
            this->write_block_counts(request_slot, idle_block_counts);
        }
        for (const mass_request& request : this->requests) {
            this->write_policy(request);
            this->write_block_counts(request.request_slot, request.block_counts);
        }
        this->fill_accumulated_mass(generator);
        this->write_step_requests();
        add_blocks(this->table, this->queue_params, c10::cuda::getCurrentCUDAStream());
        this->b = make_batch(this->table, this->queue_params, c10::cuda::getCurrentCUDAStream());
        this->output = this->make_output(generator);
    }

    void run() {
        accumulate_mass(
            this->table,
            this->queue_params,
            this->b,
            this->output,
            this->kept_counts,
            c10::cuda::getCurrentCUDAStream()
        );
    }

    /*!
     * @brief Replaces the output of the step with new random values, and moves the history position of each request
     * past its kept tokens, as the step does after the call.
     */
    void next_output(std::uint32_t seed) {
        std::mt19937 generator(seed);
        this->output = this->make_output(generator);
        for (mass_request& request : this->requests) {
            request.history_position += request.kept_tokens;
            this->table.history_positions[request.request_slot].fill_(request.history_position);
        }
    }

    std::vector<float> mass_sums() const {
        return host_copy<float>(this->table.mass_sums.narrow(0, 0, used_request_slots));
    }

    std::vector<float> mass_norms() const {
        return host_copy<float>(this->table.mass_norms.narrow(0, 0, used_request_slots));
    }

    std::int64_t mass_columns() const {
        return this->table.mass_sums.size(1);
    }

    std::int64_t kv_blocks() const {
        return this->table.mass_norms.size(1);
    }

    /*!
     * @brief The accumulated mass and norm in the request slots of the requests, in double, which the call computes
     * from the current table and output.
     */
    std::pair<std::vector<double>, std::vector<double>> reference() const {
        const std::vector<float> sums = this->mass_sums();
        const std::vector<float> norms = this->mass_norms();
        std::vector<double> expected_sums(sums.begin(), sums.end());
        std::vector<double> expected_norms(norms.begin(), norms.end());
        const std::vector<std::int64_t> mass_offsets = host_copy<std::int64_t>(this->table.layout_mass_offsets);
        const std::vector<std::int32_t> sequence_offsets = host_copy<std::int32_t>(this->b.sequence_offsets);
        const std::vector<std::int64_t> sequence_mass_offsets = host_copy<std::int64_t>(this->b.sequence_mass_offsets);
        const std::vector<float> step_mass = host_copy<float>(this->output.sequence_mass);
        const std::vector<float> step_norm = host_copy<float>(this->output.sequence_mass_norm);
        const std::int64_t offset_columns = used_request_slots + 1;

        for (std::size_t r = 0; r < this->requests.size(); r++) {
            const mass_request& request = this->requests[r];
            if (!takes_part(request)) {
                continue;
            }
            const double factor = std::pow(1.0 - request.decay, static_cast<double>(decay_tokens(request)));
            const std::vector<double> coefficients = column_coefficients(request);
            for (std::int64_t d = 0; d < layouts; d++) {
                const std::int64_t q_count = this->layout_query_heads[d];
                if (q_count == 0) {
                    continue;
                }
                const std::int64_t first_entry = sequence_offsets[d * offset_columns + static_cast<std::int64_t>(r)];
                const std::int64_t segment_start = sequence_offsets[d * offset_columns];
                for (std::int64_t i = 0; i < request.block_counts[d]; i++) {
                    const std::int64_t segment_block = first_entry - segment_start + i;
                    const std::int64_t norm_cell = request.request_slot * this->kv_blocks() + mass_offsets[2 * d + 1] +
                        i;
                    double norm = expected_norms[norm_cell] * factor;
                    for (std::int64_t j = 0; j < max_decode_tokens; j++) {
                        if (coefficients[j] != 0.0) {
                            norm += coefficients[j] *
                                step_norm[sequence_mass_offsets[2 * d + 1] + segment_block * max_decode_tokens + j];
                        }
                    }
                    expected_norms[norm_cell] = norm;
                    for (std::int64_t q = 0; q < q_count; q++) {
                        const std::int64_t sum_cell = request.request_slot * this->mass_columns() +
                            mass_offsets[2 * d] + i * q_count + q;
                        double sum = expected_sums[sum_cell] * factor;
                        for (std::int64_t j = 0; j < max_decode_tokens; j++) {
                            if (coefficients[j] != 0.0) {
                                sum += coefficients[j] *
                                    step_mass
                                        [sequence_mass_offsets[2 * d] +
                                         (segment_block * max_decode_tokens + j) * q_count + q];
                            }
                        }
                        expected_sums[sum_cell] = sum;
                    }
                }
            }
        }
        return {expected_sums, expected_norms};
    }

  private:
    /*!
     * @brief Writes the history position and the params of request. A request that reads its token of the table has
     * the prefill end position at its history position, and a prefill chunk has it after every token of its steps.
     */
    void write_policy(const mass_request& request) {
        const std::int32_t request_slot = request.request_slot;
        this->table.history_positions[request_slot].fill_(request.history_position);
        const auto history_position = static_cast<std::uint64_t>(request.history_position);
        request_params params = make_greedy_params(
            request.reads_table_token ? history_position : history_position + prefill_end_distance,
            100
        );
        params.cycle_tokens = static_cast<std::uint64_t>(request.cycle_tokens);
        params.mass_tokens = static_cast<std::uint64_t>(request.mass_tokens);
        params.mass_start_position = static_cast<std::uint64_t>(request.mass_start_position);
        params.threshold_quantile = request.threshold_quantile;
        params.attention_mass_decay = request.decay;
        upload_request_params(this->table, static_cast<std::uint32_t>(request_slot), params);
    }

    void write_block_counts(std::int32_t request_slot, const std::vector<std::int32_t>& block_counts) {
        assign(this->table.block_counts[request_slot], block_counts);
    }

    /*!
     * @brief Fills the accumulated mass and norm of the blocks that each request has with random values, and leaves the
     * entries of the other blocks 0.
     */
    void fill_accumulated_mass(std::mt19937& generator) {
        std::uniform_real_distribution<float> values(0.5F, 1.5F);
        std::vector<float> sums(used_request_slots * this->mass_columns(), 0.0F);
        std::vector<float> norms(used_request_slots * this->kv_blocks(), 0.0F);
        const std::vector<std::int64_t> mass_offsets = host_copy<std::int64_t>(this->table.layout_mass_offsets);
        const std::vector<std::int32_t> block_counts = host_copy<std::int32_t>(this->table.block_counts);
        for (std::int64_t request_slot = 0; request_slot < used_request_slots; request_slot++) {
            for (std::int64_t d = 0; d < layouts; d++) {
                for (std::int64_t i = 0; i < block_counts[request_slot * layouts + d]; i++) {
                    if (this->layout_query_heads[d] == 0) {
                        continue;
                    }
                    norms[request_slot * this->kv_blocks() + mass_offsets[2 * d + 1] + i] = values(generator);
                    for (std::int64_t q = 0; q < this->layout_query_heads[d]; q++) {
                        sums
                            [request_slot * this->mass_columns() + mass_offsets[2 * d] +
                             i * this->layout_query_heads[d] + q] = values(generator);
                    }
                }
            }
        }
        assign(this->table.mass_sums.narrow(0, 0, used_request_slots), sums);
        assign(this->table.mass_norms.narrow(0, 0, used_request_slots), norms);
    }

    void write_step_requests() {
        std::vector<std::int32_t> kept(used_request_slots, 0);
        for (std::size_t r = 0; r < this->requests.size(); r++) {
            const mass_request& request = this->requests[r];
            const auto row = static_cast<std::int64_t>(r);
            this->queue_params.request_slots[row].fill_(request.request_slot);
            this->queue_params.input_token_counts[row].fill_(request.input_tokens);
            kept[r] = request.kept_tokens;
        }
        this->kept_counts = at::tensor(kept).to(device);
    }

    /*!
     * @brief An output with random values in the columns that the call reads for each request, and NaN in every
     * other entry.
     */
    model_output make_output(std::mt19937& generator) const {
        std::uniform_real_distribution<float> values(0.1F, 1.0F);
        const std::vector<std::int32_t> sequence_offsets = host_copy<std::int32_t>(this->b.sequence_offsets);
        const std::vector<std::int64_t> sequence_mass_offsets = host_copy<std::int64_t>(this->b.sequence_mass_offsets);
        const std::int64_t padding = 5;
        std::vector<float> step_mass(sequence_mass_offsets[2 * layouts] + padding, std::nanf(""));
        std::vector<float> step_norm(sequence_mass_offsets[2 * layouts + 1] + padding, std::nanf(""));
        const std::int64_t offset_columns = used_request_slots + 1;
        for (std::size_t r = 0; r < this->requests.size(); r++) {
            const mass_request& request = this->requests[r];
            for (std::int64_t d = 0; d < layouts; d++) {
                const std::int64_t q_count = this->layout_query_heads[d];
                const std::int64_t segment_start = sequence_offsets[d * offset_columns];
                const std::int64_t first_entry = sequence_offsets[d * offset_columns + static_cast<std::int64_t>(r)];
                const std::int64_t end_entry = sequence_offsets[d * offset_columns + static_cast<std::int64_t>(r) + 1];
                for (std::int64_t e = first_entry; e < end_entry && q_count > 0; e++) {
                    const std::int64_t segment_block = e - segment_start;
                    for (std::int64_t j = 0; j < max_decode_tokens; j++) {
                        if (!is_column_read(request, j)) {
                            continue;
                        }
                        step_norm[sequence_mass_offsets[2 * d + 1] + segment_block * max_decode_tokens + j] = values(
                            generator
                        );
                        for (std::int64_t q = 0; q < q_count; q++) {
                            step_mass
                                [sequence_mass_offsets[2 * d] + (segment_block * max_decode_tokens + j) * q_count +
                                 q] = values(generator);
                        }
                    }
                }
            }
        }
        return model_output{
            .hidden = at::Tensor(),
            .draft_hidden = at::Tensor(),
            .sequence_mass = at::tensor(step_mass).to(device),
            .sequence_mass_norm = at::tensor(step_norm).to(device),
        };
    }
};

std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

std::vector<std::uint32_t> bit_patterns(const std::vector<float>& values) {
    std::vector<std::uint32_t> patterns;
    for (const float value : values) {
        patterns.push_back(bits(value));
    }
    return patterns;
}

/*!
 * @brief Requires that every entry of actual is within a relative difference of 1e-5 of expected, and that an entry
 * whose expected value is a value of before is bitwise equal to it.
 */
void require_close(
    const std::vector<float>& actual,
    const std::vector<double>& expected,
    const std::vector<float>& before
) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t e = 0; e < expected.size(); e++) {
        if (expected[e] == static_cast<double>(before[e])) {
            REQUIRE(bits(actual[e]) == bits(before[e]));
        } else {
            REQUIRE(std::abs(static_cast<double>(actual[e]) - expected[e]) <= 1e-5 * std::abs(expected[e]));
        }
    }
}

/*!
 * @brief Runs the call once on setup and requires that the table equals the reference.
 */
void require_reference(mass_setup& setup) {
    const std::vector<float> sums_before = setup.mass_sums();
    const std::vector<float> norms_before = setup.mass_norms();
    const auto [expected_sums, expected_norms] = setup.reference();

    setup.run();

    require_close(setup.mass_sums(), expected_sums, sums_before);
    require_close(setup.mass_norms(), expected_norms, norms_before);
}

mass_request prefill_chunk(std::int32_t input_tokens, std::int64_t history_position) {
    return mass_request{
        .request_slot = 0,
        .input_tokens = input_tokens,
        .kept_tokens = input_tokens,
        .reads_table_token = false,
        .history_position = history_position,
        .cycle_tokens = 16,
        .mass_tokens = 8,
        .mass_start_position = 0,
        .threshold_quantile = 0.0,
        .decay = 0.25,
        .block_counts = {3, 2, 3},
    };
}

mass_request table_token_request(std::int32_t input_tokens, std::int32_t kept_tokens, std::int64_t history_position) {
    return mass_request{
        .request_slot = 1,
        .input_tokens = input_tokens,
        .kept_tokens = kept_tokens,
        .reads_table_token = true,
        .history_position = history_position,
        .cycle_tokens = 16,
        .mass_tokens = 8,
        .mass_start_position = 0,
        .threshold_quantile = 0.5,
        .decay = 0.125,
        .block_counts = {2, 1, 4},
    };
}

}  // namespace

TEST_CASE("a prefill chunk with more input tokens than max_decode_tokens adds column 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_setup setup({prefill_chunk(5, 10)}, 1);

    require_reference(setup);
}

TEST_CASE("a prefill chunk with at most max_decode_tokens input tokens adds the sum of its columns") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_setup setup({prefill_chunk(2, 10)}, 2);

    require_reference(setup);
}

TEST_CASE("a request that reads its token of the table adds each kept column with its decayed weight") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_setup setup({table_token_request(3, 2, 10)}, 3);

    require_reference(setup);
}

TEST_CASE("the accumulated mass decays from the last token whose mass it contains") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("a step that starts before the window start decays from the start of the cycle") {
        const mass_request request = prefill_chunk(5, 22);
        REQUIRE(decay_tokens(request) == 11);
        mass_setup setup({request}, 4);
        require_reference(setup);
    }
    SECTION("a step that starts at the window start decays from the start of the cycle") {
        const mass_request request = prefill_chunk(5, 24);
        REQUIRE(decay_tokens(request) == 13);
        mass_setup setup({request}, 5);
        require_reference(setup);
    }
    SECTION("a step that starts inside the mass window decays over its kept tokens") {
        const mass_request request = table_token_request(3, 2, 26);
        REQUIRE(decay_tokens(request) == 2);
        mass_setup setup({request}, 6);
        require_reference(setup);
    }
}

TEST_CASE("a second call adds to the mass of the first call") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_setup setup({prefill_chunk(2, 9), table_token_request(3, 3, 10)}, 7);

    require_reference(setup);
    setup.next_output(8);
    require_reference(setup);
}

TEST_CASE("a request that does not take part keeps its accumulated mass bitwise") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("a request without a threshold") {
        mass_request request = prefill_chunk(5, 10);
        request.threshold_quantile = no_threshold;
        mass_setup setup({request}, 9);
        const std::vector<std::uint32_t> sums_before = bit_patterns(setup.mass_sums());
        const std::vector<std::uint32_t> norms_before = bit_patterns(setup.mass_norms());
        setup.run();
        REQUIRE((bit_patterns(setup.mass_sums()) == sums_before));
        REQUIRE((bit_patterns(setup.mass_norms()) == norms_before));
    }
    SECTION("a request whose kept tokens end at the window start while its input tokens cross it") {
        const mass_request request = table_token_request(3, 1, 7);
        REQUIRE_FALSE(takes_part(request));
        mass_setup setup({request}, 10);
        const std::vector<std::uint32_t> sums_before = bit_patterns(setup.mass_sums());
        const std::vector<std::uint32_t> norms_before = bit_patterns(setup.mass_norms());
        setup.run();
        REQUIRE((bit_patterns(setup.mass_sums()) == sums_before));
        REQUIRE((bit_patterns(setup.mass_norms()) == norms_before));
    }
}

TEST_CASE("the blocks of both kv layouts accumulate their query heads, and the layout between them has no entries") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_request request = prefill_chunk(3, 10);
    request.block_counts = {1, 3, 4};
    mass_setup setup({request}, 11);
    const std::vector<float> sums_before = setup.mass_sums();

    require_reference(setup);

    const std::vector<float> sums = setup.mass_sums();
    for (std::int64_t column = 8; column < 8 + 4 * 3; column++) {
        REQUIRE(sums[column] != sums_before[column]);
    }
}

TEST_CASE("a request with more entries in a kv layout than the kernel has threads accumulates every entry") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_request request = prefill_chunk(5, 10);
    request.block_counts = {100, 1, 2};
    mass_setup setup(make_shape(400), make_descriptors(4), {request}, 15);
    REQUIRE(setup.mass_columns() == 100 * 4 + 100 * 3);

    require_reference(setup);
}

TEST_CASE("two requests with different block counts in one step accumulate their own blocks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_request prefill = prefill_chunk(2, 10);
    prefill.request_slot = 2;
    prefill.block_counts = {4, 1, 2};
    mass_request reader = table_token_request(3, 3, 12);
    reader.request_slot = 0;
    reader.block_counts = {1, 3, 3};
    mass_setup setup({prefill, reader}, 12);

    require_reference(setup);
}

TEST_CASE("the entries of the blocks at and after the block counts stay 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_request request = prefill_chunk(3, 10);
    request.block_counts = {2, 1, 1};
    mass_setup setup({request}, 13);

    setup.run();

    const std::vector<float> sums = setup.mass_sums();
    const std::vector<float> norms = setup.mass_norms();
    for (std::int64_t column = 2 * 2; column < 4 * 2; column++) {
        REQUIRE(bits(sums[column]) == 0);
    }
    for (std::int64_t column = 8 + 1 * 3; column < 8 + 4 * 3; column++) {
        REQUIRE(bits(sums[column]) == 0);
    }
    REQUIRE(bits(norms[2]) == 0);
    REQUIRE(bits(norms[3]) == 0);
    for (std::int64_t column = 4 + 1; column < 8; column++) {
        REQUIRE(bits(norms[column]) == 0);
    }
}

TEST_CASE("a request whose kept tokens end at its mass_start_position keeps its accumulated mass bitwise") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    mass_request request = prefill_chunk(5, 8);
    request.mass_start_position = 13;
    REQUIRE_FALSE(takes_part(request));
    mass_setup setup({request}, 16);
    const std::vector<std::uint32_t> sums_before = bit_patterns(setup.mass_sums());
    const std::vector<std::uint32_t> norms_before = bit_patterns(setup.mass_norms());

    setup.run();

    REQUIRE((bit_patterns(setup.mass_sums()) == sums_before));
    REQUIRE((bit_patterns(setup.mass_norms()) == norms_before));
}

TEST_CASE("the accumulated mass decays from the mass_start_position when it is inside the mass window") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }

    SECTION("a prefill chunk that starts before the mass_start_position") {
        mass_request request = prefill_chunk(5, 8);
        request.mass_start_position = 10;
        REQUIRE(decay_tokens(request) == 3);
        mass_setup setup({request}, 17);
        require_reference(setup);
    }
    SECTION("a request that reads its token of the table after the mass_start_position decays over its kept tokens") {
        mass_request request = table_token_request(3, 2, 12);
        request.mass_start_position = 10;
        REQUIRE(decay_tokens(request) == 2);
        mass_setup setup({request}, 18);
        require_reference(setup);
    }
}

TEST_CASE("a mass_start_position before the window start gives the table of a request without one") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const mass_request without_start = prefill_chunk(5, 6);
    mass_request with_start = without_start;
    with_start.mass_start_position = 4;
    REQUIRE(decay_tokens(with_start) == 11);
    mass_setup first({without_start}, 19);
    mass_setup second({with_start}, 19);

    first.run();
    second.run();

    REQUIRE((bit_patterns(first.mass_sums()) == bit_patterns(second.mass_sums())));
    REQUIRE((bit_patterns(first.mass_norms()) == bit_patterns(second.mass_norms())));
}

TEST_CASE(
    "a request that resumes before its mass_start_position inside the mass window accumulates the mass of a request "
    "that computed every token"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const mass_request continued = prefill_chunk(4, 10);
    mass_request resumed = prefill_chunk(6, 8);
    resumed.mass_start_position = 10;
    REQUIRE(decay_tokens(resumed) == decay_tokens(continued));
    mass_setup continued_setup({continued}, 20);
    mass_setup resumed_setup({resumed}, 20);

    continued_setup.run();
    resumed_setup.run();

    REQUIRE((bit_patterns(resumed_setup.mass_sums()) == bit_patterns(continued_setup.mass_sums())));
    REQUIRE((bit_patterns(resumed_setup.mass_norms()) == bit_patterns(continued_setup.mass_norms())));
}

TEST_CASE("two runs of the same step give bitwise equal tables") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<mass_request> requests{prefill_chunk(5, 22), table_token_request(3, 2, 10)};
    mass_setup first(requests, 14);
    mass_setup second(requests, 14);

    first.run();
    second.run();

    REQUIRE((bit_patterns(first.mass_sums()) == bit_patterns(second.mass_sums())));
    REQUIRE((bit_patterns(first.mass_norms()) == bit_patterns(second.mass_norms())));
}

}  // namespace pulsarlm::core::testing
