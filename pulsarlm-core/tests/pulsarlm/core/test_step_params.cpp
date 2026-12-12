#include "pulsarlm/core/scheduler.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

/*!
 * @brief The first cycle end of a request with these cycle tokens is at the end of the context window of
 * params_shape().
 */
constexpr std::uint64_t window_cycle_tokens = 64;

engine_shape params_shape() {
    return engine_shape{
        .page_size = 4,
        .max_decode_tokens = 2,
        .max_running_requests = 4,
        .max_context_window = 64,
        .max_prefill_tokens = 8,
    };
}

/*!
 * @return A request without unfinished steps whose RoPE position bound is its history position bound, which generates
 * at most 100 tokens and whose first cycle end is at the end of the context window.
 */
request_progress
prefilling(std::uint32_t request_slot, std::uint64_t history_position_bound, std::uint64_t prefill_end_position) {
    return request_progress{
        .request_slot = request_slot,
        .history_position_bound = history_position_bound,
        .rope_position_bound = history_position_bound,
        .prefill_end_position = prefill_end_position,
        .max_generated_tokens = 100,
        .cycle_tokens = window_cycle_tokens,
        .unfinished_step_count = 0,
        .unfinished_input_token_count = 0,
    };
}

/*!
 * @return A request like prefilling() that has computed its prefill tokens at history_position_bound and has generated
 * 1 token.
 */
request_progress decoding(std::uint32_t request_slot, std::uint64_t history_position_bound) {
    return prefilling(request_slot, history_position_bound, history_position_bound);
}

void require_params(
    const step_params& params,
    const std::vector<std::uint32_t>& request_slots,
    const std::vector<std::uint32_t>& input_token_counts
) {
    REQUIRE((params.request_slots == request_slots));
    REQUIRE((params.input_token_counts == input_token_counts));
}

}  // namespace

TEST_CASE("a request before its prefill end takes the tokens from its history position bound to its prefill end") {
    const std::vector<request_progress> requests{prefilling(0, 0, 5), prefilling(1, 3, 6)};

    require_params(make_step_params(requests, params_shape()), {0, 1}, {5, 3});
}

TEST_CASE("a prefill chunk has at most max_prefill_tokens input tokens") {
    const std::vector<request_progress> requests{prefilling(0, 4, 20)};

    require_params(make_step_params(requests, params_shape()), {0}, {8});
}

TEST_CASE("the prefill chunks share max_prefill_tokens in the order of the requests, not of the request slots") {
    const std::vector<request_progress> requests{prefilling(2, 0, 5), prefilling(0, 0, 6), prefilling(1, 0, 3)};

    require_params(make_step_params(requests, params_shape()), {2, 0}, {5, 3});
}

TEST_CASE("a decoding request takes no prefill tokens and decodes after the prefill chunks used every prefill token") {
    const std::vector<request_progress> requests{prefilling(1, 0, 8), prefilling(0, 0, 4), decoding(2, 10)};

    require_params(make_step_params(requests, params_shape()), {2, 1}, {2, 8});
}

TEST_CASE("the decoding requests come before the prefill chunks, and each group keeps the order of the requests") {
    const std::vector<request_progress> requests{
        prefilling(0, 0, 3),
        decoding(2, 10),
        prefilling(1, 0, 2),
        decoding(3, 7),
    };

    require_params(make_step_params(requests, params_shape()), {2, 3, 0, 1}, {2, 2, 3, 2});
}

TEST_CASE("a request decodes from its prefill end on, and takes a prefill chunk of 1 token one token before it") {
    const std::vector<request_progress> requests{prefilling(0, 9, 10), decoding(1, 10)};

    require_params(make_step_params(requests, params_shape()), {1, 0}, {2, 1});
}

TEST_CASE(
    "a decoding request takes 1 input token when it can generate fewer than max_decode_tokens more tokens, and no "
    "part after it generated max_generated_tokens tokens"
) {
    request_progress one_more = decoding(0, 10);
    one_more.max_generated_tokens = 2;
    request_progress two_more = decoding(1, 10);
    two_more.max_generated_tokens = 3;
    request_progress generated_all = prefilling(2, 11, 10);
    generated_all.max_generated_tokens = 2;
    const std::vector<request_progress> requests{one_more, two_more, generated_all};

    require_params(make_step_params(requests, params_shape()), {0, 1}, {1, 2});
}

TEST_CASE(
    "a decoding request takes max_decode_tokens input tokens only below the context window, and no part at the "
    "context window"
) {
    std::vector<request_progress> requests;
    for (const std::uint64_t rope_position_bound : {62, 63, 64}) {
        request_progress request = prefilling(static_cast<std::uint32_t>(requests.size()), 100, 10);
        request.rope_position_bound = rope_position_bound;
        request.cycle_tokens = 32;
        requests.push_back(request);
    }

    require_params(make_step_params(requests, params_shape()), {0, 1}, {2, 1});
}

TEST_CASE("a prefill chunk ends at the context window, and a request at the context window takes no prefill chunk") {
    request_progress near_window = prefilling(0, 100, 110);
    near_window.rope_position_bound = 60;
    near_window.cycle_tokens = 32;
    request_progress at_window = prefilling(1, 100, 110);
    at_window.rope_position_bound = 64;
    at_window.cycle_tokens = 32;
    const std::vector<request_progress> requests{at_window, near_window};

    require_params(make_step_params(requests, params_shape()), {0}, {4});
}

TEST_CASE("a decoding request within max_decode_tokens of its next cycle end takes 1 input token") {
    std::vector<request_progress> requests;
    for (const std::uint64_t history_position_bound : {13, 14, 15}) {
        request_progress request = decoding(static_cast<std::uint32_t>(requests.size()), history_position_bound);
        request.cycle_tokens = 16;
        requests.push_back(request);
    }

    require_params(make_step_params(requests, params_shape()), {0, 1, 2}, {2, 1, 1});
}

TEST_CASE("a prefill chunk within max_decode_tokens of its next cycle end takes part only without unfinished steps") {
    request_progress near_end_with_step = prefilling(0, 6, 20);
    near_end_with_step.cycle_tokens = 8;
    near_end_with_step.unfinished_step_count = 1;
    near_end_with_step.unfinished_input_token_count = 6;
    request_progress near_end_without_step = prefilling(1, 6, 20);
    near_end_without_step.cycle_tokens = 8;
    request_progress far_from_end_with_step = prefilling(2, 4, 20);
    far_from_end_with_step.cycle_tokens = 16;
    far_from_end_with_step.unfinished_step_count = 1;
    far_from_end_with_step.unfinished_input_token_count = 4;
    const std::vector<request_progress> requests{near_end_with_step, near_end_without_step, far_from_end_with_step};

    require_params(make_step_params(requests, params_shape()), {1, 2}, {2, 4});
}

TEST_CASE(
    "a decoding request within max_decode_tokens of its next cycle end takes part only without unfinished steps"
) {
    request_progress near_end_with_step = decoding(0, 14);
    near_end_with_step.prefill_end_position = 12;
    near_end_with_step.cycle_tokens = 16;
    near_end_with_step.unfinished_step_count = 1;
    near_end_with_step.unfinished_input_token_count = 2;
    request_progress near_end_without_step = decoding(1, 14);
    near_end_without_step.cycle_tokens = 16;
    request_progress far_from_end_with_step = decoding(2, 10);
    far_from_end_with_step.prefill_end_position = 9;
    far_from_end_with_step.cycle_tokens = 16;
    far_from_end_with_step.unfinished_step_count = 1;
    far_from_end_with_step.unfinished_input_token_count = 1;
    const std::vector<request_progress> requests{near_end_with_step, near_end_without_step, far_from_end_with_step};

    require_params(make_step_params(requests, params_shape()), {1, 2}, {1, 2});
}

TEST_CASE("a request whose unfinished step ends at a cycle end takes no further step until that step completes") {
    request_progress decoding_after_step = decoding(0, 16);
    decoding_after_step.prefill_end_position = 10;
    decoding_after_step.cycle_tokens = 16;
    decoding_after_step.unfinished_step_count = 1;
    decoding_after_step.unfinished_input_token_count = 1;
    request_progress decoding_after_output = decoding(1, 16);
    decoding_after_output.prefill_end_position = 10;
    decoding_after_output.cycle_tokens = 16;
    request_progress prefilling_after_step = prefilling(2, 8, 20);
    prefilling_after_step.cycle_tokens = 8;
    prefilling_after_step.unfinished_step_count = 1;
    prefilling_after_step.unfinished_input_token_count = 4;
    request_progress prefilling_after_output = prefilling(3, 8, 20);
    prefilling_after_output.cycle_tokens = 8;
    const std::vector<request_progress> requests{
        decoding_after_step,
        decoding_after_output,
        prefilling_after_step,
        prefilling_after_output,
    };

    require_params(make_step_params(requests, params_shape()), {1, 3}, {2, 8});
}

TEST_CASE("a prefill chunk ends at the next cycle end of its request") {
    request_progress first_cycle = prefilling(0, 0, 20);
    first_cycle.cycle_tokens = 4;
    request_progress later_cycle = prefilling(1, 6, 20);
    later_cycle.cycle_tokens = 8;
    const std::vector<request_progress> requests{first_cycle, later_cycle};

    require_params(make_step_params(requests, params_shape()), {0, 1}, {4, 2});
}

TEST_CASE(
    "the input tokens of a request in its unfinished steps and in the new step are at most the larger of "
    "max_decode_tokens and max_prefill_tokens"
) {
    SECTION("with more prefill tokens than decode tokens") {
        request_progress prefilling_at_bound = prefilling(0, 8, 20);
        prefilling_at_bound.unfinished_step_count = 1;
        prefilling_at_bound.unfinished_input_token_count = 8;
        request_progress decoding_at_bound = decoding(1, 20);
        decoding_at_bound.prefill_end_position = 14;
        decoding_at_bound.unfinished_step_count = 4;
        decoding_at_bound.unfinished_input_token_count = 8;
        request_progress prefilling_below_bound = prefilling(2, 5, 20);
        prefilling_below_bound.unfinished_step_count = 1;
        prefilling_below_bound.unfinished_input_token_count = 5;
        request_progress decoding_below_bound = decoding(3, 20);
        decoding_below_bound.prefill_end_position = 15;
        decoding_below_bound.unfinished_step_count = 4;
        decoding_below_bound.unfinished_input_token_count = 7;
        const std::vector<request_progress> requests{
            prefilling_at_bound,
            decoding_at_bound,
            prefilling_below_bound,
            decoding_below_bound,
        };

        require_params(make_step_params(requests, params_shape()), {3, 2}, {1, 3});
    }
    SECTION("with more decode tokens than prefill tokens") {
        engine_shape shape = params_shape();
        shape.max_decode_tokens = 4;
        shape.max_prefill_tokens = 2;
        request_progress decoding_without_steps = decoding(0, 20);
        request_progress decoding_with_step = decoding(1, 20);
        decoding_with_step.prefill_end_position = 18;
        decoding_with_step.unfinished_step_count = 1;
        decoding_with_step.unfinished_input_token_count = 1;
        request_progress prefilling_with_step = prefilling(2, 3, 20);
        prefilling_with_step.unfinished_step_count = 1;
        prefilling_with_step.unfinished_input_token_count = 3;
        const std::vector<request_progress> requests{decoding_without_steps, decoding_with_step, prefilling_with_step};

        require_params(make_step_params(requests, shape), {0, 1, 2}, {4, 1, 1});
    }
}

TEST_CASE(
    "with max_decode_tokens 1 every decoding request takes 1 input token, and a request one token before its next "
    "cycle end takes part only without unfinished steps"
) {
    engine_shape shape = params_shape();
    shape.max_decode_tokens = 1;
    request_progress far_from_cycle_end = decoding(0, 10);
    far_from_cycle_end.prefill_end_position = 9;
    far_from_cycle_end.unfinished_step_count = 1;
    far_from_cycle_end.unfinished_input_token_count = 1;
    request_progress decoding_before_cycle_end_with_step = decoding(3, 15);
    decoding_before_cycle_end_with_step.prefill_end_position = 12;
    decoding_before_cycle_end_with_step.cycle_tokens = 16;
    decoding_before_cycle_end_with_step.unfinished_step_count = 1;
    decoding_before_cycle_end_with_step.unfinished_input_token_count = 1;
    request_progress before_cycle_end_with_step = prefilling(1, 15, 20);
    before_cycle_end_with_step.cycle_tokens = 16;
    before_cycle_end_with_step.unfinished_step_count = 1;
    before_cycle_end_with_step.unfinished_input_token_count = 3;
    request_progress two_before_cycle_end_with_step = prefilling(2, 14, 20);
    two_before_cycle_end_with_step.cycle_tokens = 16;
    two_before_cycle_end_with_step.unfinished_step_count = 1;
    two_before_cycle_end_with_step.unfinished_input_token_count = 2;
    const std::vector<request_progress> requests{
        far_from_cycle_end,
        before_cycle_end_with_step,
        two_before_cycle_end_with_step,
        decoding_before_cycle_end_with_step,
    };

    require_params(make_step_params(requests, shape), {0, 2}, {1, 2});
}

TEST_CASE("a decoding request with unfinished steps decodes as a decoding request without unfinished steps") {
    request_progress with_step = decoding(0, 10);
    with_step.prefill_end_position = 9;
    with_step.unfinished_step_count = 1;
    with_step.unfinished_input_token_count = 1;
    request_progress with_two_steps = decoding(1, 12);
    with_two_steps.prefill_end_position = 8;
    with_two_steps.unfinished_step_count = 2;
    with_two_steps.unfinished_input_token_count = 4;
    request_progress without_step = decoding(2, 10);
    const std::vector<request_progress> requests{with_step, with_two_steps, without_step};

    require_params(make_step_params(requests, params_shape()), {0, 1, 2}, {2, 2, 2});
}

TEST_CASE("a request whose unfinished prefill chunk reaches its prefill end decodes in the next step") {
    request_progress reaching = prefilling(0, 10, 10);
    reaching.unfinished_step_count = 1;
    reaching.unfinished_input_token_count = 4;
    const std::vector<request_progress> requests{reaching};

    require_params(make_step_params(requests, params_shape()), {0}, {2});
}

TEST_CASE(
    "the generated tokens of a decoding request count the input tokens of its unfinished steps as generated tokens"
) {
    request_progress generated_all = decoding(0, 12);
    generated_all.prefill_end_position = 10;
    generated_all.max_generated_tokens = 3;
    generated_all.unfinished_step_count = 1;
    generated_all.unfinished_input_token_count = 2;
    request_progress one_more = decoding(1, 12);
    one_more.prefill_end_position = 10;
    one_more.max_generated_tokens = 4;
    one_more.unfinished_step_count = 1;
    one_more.unfinished_input_token_count = 2;
    request_progress two_more = decoding(2, 12);
    two_more.prefill_end_position = 10;
    two_more.max_generated_tokens = 5;
    two_more.unfinished_step_count = 1;
    two_more.unfinished_input_token_count = 2;
    const std::vector<request_progress> requests{generated_all, one_more, two_more};

    require_params(make_step_params(requests, params_shape()), {1, 2}, {1, 2});
}

TEST_CASE("a request whose unfinished prefill chunk ends before its prefill end takes a further prefill chunk") {
    request_progress continuing = prefilling(0, 4, 20);
    continuing.unfinished_step_count = 1;
    continuing.unfinished_input_token_count = 4;
    const std::vector<request_progress> requests{continuing};

    require_params(make_step_params(requests, params_shape()), {0}, {4});
}

TEST_CASE("the params have no request when no request can take part") {
    SECTION("without a request") {
        require_params(make_step_params(std::vector<request_progress>(), params_shape()), {}, {});
    }
    SECTION("with requests that cannot take part") {
        request_progress generated_all = decoding(0, 10);
        generated_all.max_generated_tokens = 1;
        request_progress at_window = decoding(1, 64);
        at_window.cycle_tokens = 128;
        request_progress at_token_bound = prefilling(2, 8, 20);
        at_token_bound.unfinished_step_count = 1;
        at_token_bound.unfinished_input_token_count = 8;
        request_progress decoding_at_token_bound = decoding(3, 20);
        decoding_at_token_bound.prefill_end_position = 12;
        decoding_at_token_bound.unfinished_step_count = 4;
        decoding_at_token_bound.unfinished_input_token_count = 8;
        const std::vector<request_progress> requests{
            generated_all,
            at_window,
            at_token_bound,
            decoding_at_token_bound,
        };

        require_params(make_step_params(requests, params_shape()), {}, {});
    }
}

}  // namespace pulsarlm::core::testing
