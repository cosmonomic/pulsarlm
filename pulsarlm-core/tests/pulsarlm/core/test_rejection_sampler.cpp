#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/split_vocabulary_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr std::int64_t vocab = 100;
constexpr std::int64_t keep_all = std::numeric_limits<std::int64_t>::max();

/*!
 * @brief A verification over the whole vocabulary: logits [rows, vocab] and draft logits [requests, drafts, vocab].
 */
struct verification_case {
    at::Tensor logits;
    at::Tensor logit_offsets;
    at::Tensor draft_tokens;
    at::Tensor draft_logits;
    at::Tensor draft_counts;
    at::Tensor stop_tokens;
    at::Tensor max_accepted;
    sampling_inputs sampling;
};

/*!
 * @brief The verification of a case by a rejection sampler on each of size ranks, each with its part of the logits.
 */
std::vector<verification_output> split_verify(const verification_case& c, std::int64_t size) {
    std::vector<at::Tensor> logits;
    std::vector<at::Tensor> draft_logits;
    for (std::int64_t rank = 0; rank < size; rank++) {
        logits.push_back(local_logits(c.logits, rank, size));
        draft_logits.push_back(local_logits(c.draft_logits, rank, size));
    }
    std::vector<communicator> communicators = make_communicators(size);
    std::vector<verification_output> outputs(static_cast<std::size_t>(size));
    c10::cuda::device_synchronize();
    on_every_rank(static_cast<std::size_t>(size), [&](std::size_t rank, c10::cuda::CUDAStream stream) {
        rejection_sampler verify(
            std::move(communicators[rank]),
            local_token_ids(vocab, static_cast<std::int64_t>(rank), size)
        );
        const verification_output output = verify(
            verification_inputs{
                .logits = logits[rank],
                .logit_offsets = c.logit_offsets,
                .draft_tokens = c.draft_tokens,
                .draft_logits = draft_logits[rank],
                .draft_counts = c.draft_counts,
                .stop_tokens = c.stop_tokens,
                .max_accepted = c.max_accepted,
            },
            c.sampling,
            stream
        );
        outputs[rank] = verification_output{
            .accepted_count = output.accepted_count.cpu(),
            .next_tokens = output.next_tokens.cpu(),
        };
    });
    return outputs;
}

at::Tensor int32_device(const std::vector<std::int64_t>& values) {
    return at::tensor(values, at::dtype(at::kLong)).to(at::kInt).to(device);
}

/*!
 * @brief requests requests with the same logits p and draft logits q at temperature 1, each with one draft token drawn
 * from q, and its own seed.
 */
verification_case
one_draft_case(std::int64_t requests, std::int64_t first_seed, const at::Tensor& p_logits, const at::Tensor& q_logits) {
    const at::Tensor q = at::softmax(q_logits, -1);
    std::vector<std::int64_t> offsets;
    for (std::int64_t request = 0; request <= requests; request++) {
        offsets.push_back(2 * request);
    }
    std::vector<std::int64_t> draws(2 * static_cast<std::size_t>(requests), 0);
    for (std::int64_t request = 0; request < requests; request++) {
        draws[static_cast<std::size_t>(request)] = first_seed + request;
    }
    return verification_case{
        .logits = p_logits.unsqueeze(0).expand({2 * requests, vocab}).contiguous(),
        .logit_offsets = int32_device(offsets),
        .draft_tokens = at::multinomial(q, requests, true).view({requests, 1}),
        .draft_logits = q_logits.view({1, 1, vocab}).expand({requests, 1, vocab}).contiguous(),
        .draft_counts = at::ones({requests}, at::device(device).dtype(at::kInt)),
        .stop_tokens = at::empty({0}, at::device(device).dtype(at::kLong)),
        .max_accepted = at::full({requests}, 8, at::device(device).dtype(at::kInt)),
        .sampling = sampling_inputs{
            .temperatures = at::ones({requests}, at::device(device).dtype(at::kFloat)),
            .top_k = at::full({requests}, keep_all, at::device(device).dtype(at::kLong)),
            .top_p = at::full({requests}, 2.0f, at::device(device).dtype(at::kFloat)),
            .draws = at::tensor(draws, at::dtype(at::kLong)).view({2, requests}).to(device),
            .filters = false,
        },
    };
}

/*!
 * @brief Requests with 0 to 3 draft tokens, rows at temperature 0, 1 and 0.7, a stop token, caps of the accepted
 * tokens, and, with filters, rows with top_k and top_p. The draft tokens of every second request copy the argmax of the
 * logits, so that some of them are accepted.
 */
verification_case mixed_case(bool filters) {
    at::manual_seed(21);
    constexpr std::int64_t requests = 24;
    std::vector<std::int64_t> counts;
    std::vector<std::int64_t> offsets{0};
    for (std::int64_t request = 0; request < requests; request++) {
        counts.push_back(request % 4);
        offsets.push_back(offsets.back() + request % 4 + 1);
    }
    const at::Tensor logits = 2.0 * at::randn({offsets.back(), vocab}, at::device(device).dtype(at::kFloat));
    const at::Tensor draft_logits = 2.0 * at::randn({requests, 3, vocab}, at::device(device).dtype(at::kFloat));
    at::Tensor draft_tokens = at::randint(vocab, {requests, 3}, at::device(device).dtype(at::kLong));
    for (std::int64_t request = 0; request < requests; request += 2) {
        for (std::int64_t draft = 0; draft < counts[static_cast<std::size_t>(request)]; draft++) {
            draft_tokens[request][draft] = logits[offsets[static_cast<std::size_t>(request)] + draft].argmax();
        }
    }
    std::vector<float> temperatures;
    std::vector<std::int64_t> top_k;
    std::vector<float> top_p;
    std::vector<std::int64_t> max_accepted;
    for (std::int64_t request = 0; request < requests; request++) {
        temperatures.push_back(request % 3 == 0 ? 0.0f : (request % 3 == 1 ? 1.0f : 0.7f));
        top_k.push_back(filters && request % 5 == 1 ? 7 : keep_all);
        top_p.push_back(filters && request % 5 == 2 ? 0.8f : 2.0f);
        max_accepted.push_back(request % 7 == 3 ? 2 : 8);
    }
    return verification_case{
        .logits = logits,
        .logit_offsets = int32_device(offsets),
        .draft_tokens = draft_tokens,
        .draft_logits = draft_logits,
        .draft_counts = int32_device(counts),
        .stop_tokens = at::tensor(
                           std::vector<std::int64_t>{draft_tokens[4][1].item<std::int64_t>()},
                           at::dtype(at::kLong)
        )
                           .to(device),
        .max_accepted = int32_device(max_accepted),
        .sampling = make_inputs(temperatures, top_k, top_p, 99, 3),
    };
}

constexpr std::int64_t stop_token = 20;
constexpr std::int64_t stop_case_drafts = 3;

/*!
 * @brief Requests with 3 draft tokens each at temperature 0, with the stop tokens stop_token and 90. Request r has
 * draft_counts[r] + 1 logit rows. The logits of row j of request r are 10 at argmax_tokens[r][j] and 0 elsewhere, and
 * the draft logits of draft token j are 10 at that draft token and 0 elsewhere.
 */
verification_case greedy_stop_case(
    const std::vector<std::vector<std::int64_t>>& argmax_tokens,
    const std::vector<std::vector<std::int64_t>>& draft_tokens,
    const std::vector<std::int64_t>& draft_counts,
    const std::vector<std::int64_t>& max_accepted
) {
    const auto requests = static_cast<std::int64_t>(argmax_tokens.size());
    std::vector<std::int64_t> offsets{0};
    for (const std::int64_t count : draft_counts) {
        offsets.push_back(offsets.back() + count + 1);
    }
    at::Tensor logits = at::zeros({offsets.back(), vocab}, at::dtype(at::kFloat));
    at::Tensor draft_logits = at::zeros({requests, stop_case_drafts, vocab}, at::dtype(at::kFloat));
    std::vector<std::int64_t> flat_drafts;
    for (std::int64_t request = 0; request < requests; request++) {
        const auto index = static_cast<std::size_t>(request);
        for (std::int64_t row = 0; row <= draft_counts[index]; row++) {
            logits[offsets[index] + row][argmax_tokens[index][static_cast<std::size_t>(row)]] = 10.0;
        }
        for (std::int64_t draft = 0; draft < stop_case_drafts; draft++) {
            const std::int64_t token = draft_tokens[index][static_cast<std::size_t>(draft)];
            draft_logits[request][draft][token] = 10.0;
            flat_drafts.push_back(token);
        }
    }
    return verification_case{
        .logits = logits.to(device),
        .logit_offsets = int32_device(offsets),
        .draft_tokens = at::tensor(flat_drafts, at::dtype(at::kLong)).view({requests, stop_case_drafts}).to(device),
        .draft_logits = draft_logits.to(device),
        .draft_counts = int32_device(draft_counts),
        .stop_tokens = at::tensor(std::vector<std::int64_t>{stop_token, 90}, at::dtype(at::kLong)).to(device),
        .max_accepted = int32_device(max_accepted),
        .sampling = make_inputs(
            std::vector<float>(argmax_tokens.size(), 0.0f),
            std::vector<std::int64_t>(argmax_tokens.size(), keep_all),
            std::vector<float>(argmax_tokens.size(), 2.0f),
            5,
            0
        ),
    };
}

/*!
 * @brief 64 requests at temperature 1 with 3 draft tokens each, whose logits and draft logits favor stop_token. Draft
 * token r % 4 of request r is stop_token when r % 4 is below 3, and the other draft tokens are no stop token.
 */
verification_case sampled_stop_case() {
    at::manual_seed(17);
    constexpr std::int64_t requests = 64;
    constexpr std::int64_t rows = requests * (stop_case_drafts + 1);
    at::Tensor logits = at::randn({rows, vocab}, at::dtype(at::kFloat));
    logits.select(1, stop_token).add_(3.0);
    at::Tensor draft_logits = at::randn({requests, stop_case_drafts, vocab}, at::dtype(at::kFloat));
    draft_logits.select(2, stop_token).add_(3.0);
    at::Tensor draft_tokens = at::randint(vocab - 1, {requests, stop_case_drafts}, at::dtype(at::kLong));
    draft_tokens += draft_tokens.ge(stop_token).to(at::kLong);
    std::vector<std::int64_t> offsets;
    for (std::int64_t request = 0; request < requests; request++) {
        offsets.push_back(request * (stop_case_drafts + 1));
        if (request % 4 < stop_case_drafts) {
            draft_tokens[request][request % 4] = stop_token;
        }
    }
    offsets.push_back(rows);
    return verification_case{
        .logits = logits.to(device),
        .logit_offsets = int32_device(offsets),
        .draft_tokens = draft_tokens.to(device),
        .draft_logits = draft_logits.to(device),
        .draft_counts = at::full({requests}, stop_case_drafts, at::device(device).dtype(at::kInt)),
        .stop_tokens = at::tensor(std::vector<std::int64_t>{stop_token}, at::dtype(at::kLong)).to(device),
        .max_accepted = at::full({requests}, 8, at::device(device).dtype(at::kInt)),
        .sampling = make_inputs(
            std::vector<float>(requests, 1.0f),
            std::vector<std::int64_t>(requests, keep_all),
            std::vector<float>(requests, 2.0f),
            11,
            0
        ),
    };
}

/*!
 * @return The values of tensor as text.
 */
std::string formatted(const at::Tensor& tensor) {
    std::ostringstream text;
    text << tensor.cpu().view({-1});
    return text.str();
}

template <typename element_type> std::vector<element_type> values(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

/*!
 * @return c without stop tokens.
 */
verification_case without_stop_tokens(verification_case c) {
    c.stop_tokens = at::empty({0}, at::device(device).dtype(at::kLong));
    return c;
}

}  // namespace

TEST_CASE("rejection_sampler gives the first token the distribution of the logits", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2);
    CAPTURE(size);
    at::manual_seed(8);
    // gumbel_race takes at most 65535 rows, so the requests verify in rounds.
    constexpr std::int64_t requests = 40000;
    constexpr std::int64_t rounds = 4;
    const at::Tensor p_logits = 1.5 * at::randn({vocab}, at::device(device).dtype(at::kFloat));
    const at::Tensor q_logits = p_logits + at::randn({vocab}, at::device(device).dtype(at::kFloat));
    at::Tensor counts = at::zeros({vocab}, at::dtype(at::kDouble));
    double accepted_total = 0.0;
    for (std::int64_t round = 0; round < rounds; round++) {
        const verification_case c = one_draft_case(requests, round * requests, p_logits, q_logits);
        const verification_output output = split_verify(c, size).front();
        const at::Tensor accepted = output.accepted_count.gt(0);
        const at::Tensor first = at::where(accepted, c.draft_tokens.cpu().select(1, 0), output.next_tokens);
        counts += at::bincount(first, {}, vocab).to(at::kDouble);
        accepted_total += accepted.to(at::kDouble).sum().item<double>();
    }
    const at::Tensor frequencies = counts / static_cast<double>(rounds * requests);
    const at::Tensor p = at::softmax(p_logits, -1).cpu().to(at::kDouble);
    const at::Tensor q = at::softmax(q_logits, -1).cpu().to(at::kDouble);
    const double total_variation = 0.5 * (frequencies - p).abs().sum().item<double>();
    CHECK(total_variation < 0.02);
    const double acceptance = accepted_total / static_cast<double>(rounds * requests);
    CHECK(std::abs(acceptance - at::minimum(p, q).sum().item<double>()) < 0.01);
}

TEST_CASE(
    "rejection_sampler verifies over a vocabulary split across 2 and 4 ranks what one GPU verifies",
    "[core][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(2, 4);
    const bool filters = GENERATE(false, true);
    CAPTURE(size, filters);
    const verification_case c = mixed_case(filters);
    const verification_output expected = split_verify(c, 1).front();
    for (const verification_output& output : split_verify(c, size)) {
        CHECK(at::equal(output.accepted_count, expected.accepted_count));
        CHECK(at::equal(output.next_tokens, expected.next_tokens));
    }
}

TEST_CASE("rejection_sampler accepts the argmax at temperature 0 and stops at stop tokens and caps", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const verification_case c = mixed_case(false);
    const verification_output output = split_verify(c, 1).front();
    const at::Tensor logits = c.logits.cpu();
    const at::Tensor offsets = c.logit_offsets.cpu();
    const at::Tensor counts = c.draft_counts.cpu();
    const at::Tensor drafts = c.draft_tokens.cpu();
    const at::Tensor stops = c.stop_tokens.cpu();
    const at::Tensor caps = c.max_accepted.cpu();
    for (std::int64_t request = 0; request < counts.size(0); request += 3) {
        CAPTURE(request);
        const std::int64_t first = offsets[request].item<std::int64_t>();
        const std::int64_t count = counts[request].item<std::int64_t>();
        std::int64_t accepted = 0;
        while (accepted < count &&
               drafts[request][accepted].item<std::int64_t>() ==
                   logits[first + accepted].argmax().item<std::int64_t>()) {
            accepted++;
        }
        std::int64_t limit = caps[request].item<std::int64_t>() - 1;
        for (std::int64_t draft = 0; draft < accepted; draft++) {
            if (drafts[request][draft].item<std::int64_t>() == stops[0].item<std::int64_t>()) {
                limit = std::min(limit, draft);
                break;
            }
        }
        const std::int64_t kept = std::min(accepted, limit);
        CHECK(output.accepted_count[request].item<std::int64_t>() == kept);
        const std::int64_t next = kept < accepted ? drafts[request][kept].item<std::int64_t>()
                                                  : logits[first + kept].argmax().item<std::int64_t>();
        CHECK(output.next_tokens[request].item<std::int64_t>() == next);
    }
}

TEST_CASE("rejection_sampler draws the token of a request without draft tokens as the sampler does", "[core][cuda]") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    verification_case c = mixed_case(false);
    c.draft_counts = at::zeros_like(c.draft_counts);
    const verification_output output = split_verify(c, 1).front();
    const at::Tensor last_rows = c.logit_offsets.narrow(0, 1, c.draft_counts.size(0)).to(at::kLong) - 1;
    sampler draw(communicator(), {0, vocab}, noise_stream::target);
    const at::Tensor expected = draw(
        c.logits.index_select(0, last_rows),
        c.sampling,
        c10::cuda::getCurrentCUDAStream()
    );
    CHECK(at::equal(output.accepted_count, at::zeros_like(output.accepted_count)));
    CHECK(at::equal(output.next_tokens, expected.cpu()));
}

TEST_CASE(
    "an accepted draft token that is a stop token is the next token, and the request keeps no draft token from it on",
    "[core][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2);
    CAPTURE(size);
    const verification_case c = greedy_stop_case(
        {
            {10, 20, 30, 40},
            {20, 11, 12, 13},
            {14, 15, 16, 17},
            {21, 22, 23, 24},
            {25, 26, 27, 28},
            {31, 32, 33, 34},
            {35, 36, 37, 38},
            {39, 41, 42, 20},
        },
        {
            {10, 20, 30},
            {20, 11, 12},
            {14, 20, 16},
            {21, 22, 23},
            {29, 20, 27},
            {31, 20, 0},
            {35, 36, 20},
            {39, 41, 42},
        },
        {3, 3, 3, 3, 3, 1, 3, 3},
        {8, 8, 8, 8, 8, 8, 2, 8}
    );

    for (const verification_output& output : split_verify(c, size)) {
        INFO("accepted_count " << formatted(output.accepted_count) << " next_tokens " << formatted(output.next_tokens));
        CHECK((values<std::int32_t>(output.accepted_count) == std::vector<std::int32_t>{1, 0, 1, 3, 0, 1, 1, 3}));
        CHECK((values<std::int64_t>(output.next_tokens) == std::vector<std::int64_t>{20, 20, 15, 24, 25, 32, 36, 20}));
    }
}

TEST_CASE(
    "a rejected draft token that is a stop token leaves the verification as it is without stop tokens",
    "[core][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const verification_case c = greedy_stop_case(
        {{14, 15, 16, 17}, {25, 26, 27, 28}, {31, 32, 33, 34}},
        {{14, 20, 16}, {29, 20, 27}, {31, 20, 0}},
        {3, 3, 1},
        {8, 8, 8}
    );

    const verification_output output = split_verify(c, 1).front();
    const verification_output expected = split_verify(without_stop_tokens(c), 1).front();

    INFO("accepted_count " << formatted(output.accepted_count) << " next_tokens " << formatted(output.next_tokens));
    INFO(
        "without stop tokens, accepted_count " << formatted(expected.accepted_count) << " next_tokens "
                                               << formatted(expected.next_tokens)
    );
    CHECK(at::equal(output.accepted_count, expected.accepted_count));
    CHECK(at::equal(output.next_tokens, expected.next_tokens));
    CHECK((values<std::int32_t>(output.accepted_count) == std::vector<std::int32_t>{1, 0, 1}));
    CHECK((values<std::int64_t>(output.next_tokens) == std::vector<std::int64_t>{15, 25, 32}));
}

TEST_CASE(
    "at temperature 1 a stop draft token cuts the drafts that the verification without stop tokens accepts, and a "
    "rejected stop draft token changes nothing",
    "[core][cuda]"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t size = GENERATE(1, 2);
    CAPTURE(size);
    const verification_case c = sampled_stop_case();
    const verification_output reference = split_verify(without_stop_tokens(c), 1).front();
    const at::Tensor reference_accepted = reference.accepted_count.cpu();
    const at::Tensor reference_next = reference.next_tokens.cpu();

    for (const verification_output& output : split_verify(c, size)) {
        std::int64_t accepted_stop_drafts = 0;
        std::int64_t rejected_stop_drafts = 0;
        for (std::int64_t request = 0; request < reference_accepted.size(0); request++) {
            CAPTURE(request);
            const std::int64_t stop_position = request % 4;
            const std::int64_t accepted = reference_accepted[request].item<std::int64_t>();
            if (stop_position < stop_case_drafts && stop_position < accepted) {
                accepted_stop_drafts++;
                CHECK(output.accepted_count[request].item<std::int64_t>() == stop_position);
                CHECK(output.next_tokens[request].item<std::int64_t>() == stop_token);
            } else {
                rejected_stop_drafts += stop_position < stop_case_drafts && stop_position == accepted ? 1 : 0;
                CHECK(output.accepted_count[request].item<std::int64_t>() == accepted);
                CHECK(output.next_tokens[request].item<std::int64_t>() == reference_next[request].item<std::int64_t>());
            }
        }
        CHECK(accepted_stop_drafts > 0);
        CHECK(rejected_stop_drafts > 0);
    }
}

}  // namespace pulsarlm::core::testing
