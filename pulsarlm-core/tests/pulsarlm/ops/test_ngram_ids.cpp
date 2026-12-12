#include "pulsarlm/ops.hpp"

#include "pulsarlm/ops/recurrent_fixtures.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace pulsarlm::ops::testing {

namespace {

constexpr std::int64_t eos = 2;
constexpr std::int64_t heads_per_group = 2;
constexpr std::int64_t window_offset = 32;

/*!
 * @brief The host values of an ngram_hash.
 */
struct host_hash {
    std::vector<std::int64_t> multipliers;  // [ngram_size]
    std::vector<std::int64_t> head_vocab_sizes;  // [ids]
    std::vector<std::int64_t> head_offsets;  // [ids]

    std::int64_t ngram_size() const {
        return static_cast<std::int64_t>(this->multipliers.size());
    }

    std::int64_t ids() const {
        return static_cast<std::int64_t>(this->head_vocab_sizes.size());
    }
};

/*!
 * @brief A hash whose multiplier 0 is 2^62 + 3 and whose other multipliers are random, so that many mixes are
 * negative.
 */
host_hash make_hash(std::int64_t ngram_size, std::mt19937_64& rng) {
    host_hash hash;
    hash.multipliers.push_back((std::int64_t{1} << 62) + 3);
    for (std::int64_t k = 1; k < ngram_size; k++) {
        hash.multipliers.push_back(static_cast<std::int64_t>(rng()));
    }
    std::int64_t offset = 0;
    for (std::int64_t h = 0; h < (ngram_size - 1) * heads_per_group; h++) {
        const auto size = static_cast<std::int64_t>(1000 + rng() % 1000000);
        hash.head_vocab_sizes.push_back(size);
        hash.head_offsets.push_back(offset);
        offset += size;
    }
    return hash;
}

/*!
 * @return Context token k of the token at position of history, which is eos when one of the k tokens before the
 * token is eos or lies before position 0.
 */
std::int64_t context_token(const std::vector<std::int64_t>& history, std::int64_t position, std::int64_t k) {
    for (std::int64_t j = 1; j <= k; j++) {
        if (position - j < 0 || history[static_cast<std::size_t>(position - j)] == eos) {
            return eos;
        }
    }
    return history[static_cast<std::size_t>(position - k)];
}

/*!
 * @return The mix of order n of the token at position of history.
 */
std::int64_t
mix(const host_hash& hash, const std::vector<std::int64_t>& history, std::int64_t position, std::int64_t n) {
    std::uint64_t mixed = 0;
    for (std::int64_t k = 0; k < n; k++) {
        mixed ^= static_cast<std::uint64_t>(context_token(history, position, k)) *
            static_cast<std::uint64_t>(hash.multipliers[static_cast<std::size_t>(k)]);
    }
    return static_cast<std::int64_t>(mixed);
}

/*!
 * @return The ids of the token at position of history.
 */
std::vector<std::int64_t>
reference_ids(const host_hash& hash, const std::vector<std::int64_t>& history, std::int64_t position) {
    std::vector<std::int64_t> ids;
    for (std::int64_t h = 0; h < hash.ids(); h++) {
        const std::int64_t mixed = mix(hash, history, position, h / heads_per_group + 2);
        const std::int64_t size = hash.head_vocab_sizes[static_cast<std::size_t>(h)];
        const std::int64_t remainder = mixed % size;
        ids.push_back((remainder < 0 ? remainder + size : remainder) + hash.head_offsets[static_cast<std::size_t>(h)]);
    }
    return ids;
}

/*!
 * @return The token window before position of history, with eos before position 0.
 */
std::vector<std::int64_t>
window_before(const std::vector<std::int64_t>& history, std::int64_t position, std::int64_t window) {
    std::vector<std::int64_t> entries;
    for (std::int64_t j = 0; j < window; j++) {
        const std::int64_t entry = position - window + j;
        entries.push_back(entry < 0 ? eos : history[static_cast<std::size_t>(entry)]);
    }
    return entries;
}

/*!
 * @return A random token that is eos with probability 1/6.
 */
std::int64_t random_token(std::mt19937_64& rng) {
    return rng() % 6 == 0 ? eos : static_cast<std::int64_t>(rng() % 100000);
}

/*!
 * @brief The block memory of an ngram_ids batch filled with random bytes, the token history of each request with its
 * token window in the last decode block of the request, and the bytes that the memory starts with.
 *
 * Every odd request with history tokens has eos at a place of its token window that depends on the request.
 */
class ngram_batch {
  public:
    ngram_batch(const recurrent_case& c, const host_hash& hash, std::mt19937_64& rng)
    : c(c),
      hash(hash),
      blocks(c, (window_offset + (hash.ngram_size() - 1) * 8 + 16 + 15) / 16 * 16, window_offset) {
        this->blocks.memory.bytes().random_(0, 256);
        const std::int64_t window = hash.ngram_size() - 1;
        for (std::size_t request = 0; request < c.max_running_requests(); request++) {
            const std::int64_t first = c.history_positions[request];
            std::vector<std::int64_t> history;
            for (std::int64_t position = 0; position < first + c.token_count(request); position++) {
                history.push_back(random_token(rng));
            }
            const auto eos_place = first - 1 - static_cast<std::int64_t>(request / 2) % window;
            if (request % 2 == 1 && eos_place >= 0) {
                history[static_cast<std::size_t>(eos_place)] = eos;
            }
            if (first > 0) {
                this->window_in(this->blocks.memory.bytes(), request, c.max_decode_tokens - 1)
                    .copy_(at::tensor(window_before(history, first, window), at::kLong));
            }
            this->histories.push_back(history);
        }
        this->before = this->blocks.memory.bytes().clone();
    }

    /*!
     * @return The input tokens of the batch, followed by random padding tokens.
     */
    at::Tensor tokens(std::mt19937_64& rng) const {
        std::vector<std::int64_t> values;
        for (std::size_t request = 0; request < this->c.max_running_requests(); request++) {
            const auto first = static_cast<std::size_t>(this->c.history_positions[request]);
            const std::vector<std::int64_t>& history = this->histories[request];
            values.insert(values.end(), history.begin() + static_cast<std::ptrdiff_t>(first), history.end());
        }
        for (std::int64_t t = 0; t < this->c.padding_tokens; t++) {
            values.push_back(random_token(rng));
        }
        return int64_device(values);
    }

    at::Tensor run(const at::Tensor& tokens) const {
        return cuda::ngram_ids(
            tokens,
            cuda::ngram_hash{
                .multipliers = int64_device(this->hash.multipliers),
                .head_vocab_sizes = int64_device(this->hash.head_vocab_sizes),
                .head_offsets = int64_device(this->hash.head_offsets),
                .eos_token_id = eos,
            },
            cuda::recurrent_state_block_list{
                .request_offsets = this->blocks.request_offsets,
                .request_history_positions = this->blocks.history_positions,
                .sequence_block_ptrs = this->blocks.sequence.block_ptrs,
                .sequence_offsets = this->blocks.sequence_offsets(),
                .page_size = this->c.page_size,
                .max_decode_tokens = this->c.max_decode_tokens,
            },
            window_offset
        );
    }

    at::Tensor window_in(const at::Tensor& bytes, std::size_t request, std::int64_t block) const {
        return view_bytes(bytes, this->blocks.content(request, block), at::kLong, {this->hash.ngram_size() - 1});
    }

    const recurrent_case& c;
    const host_hash& hash;
    recurrent_blocks blocks;
    std::vector<std::vector<std::int64_t>> histories;
    at::Tensor before;
};

/*!
 * @brief Runs ngram_ids on a random batch and requires the ids of the input tokens and the memory of the blocks that
 * the op defines, with every other byte of the memory unchanged.
 */
void check_ngram_ids(const recurrent_case& c, std::int64_t ngram_size) {
    std::mt19937_64 rng(static_cast<std::uint64_t>(ngram_size));
    const host_hash hash = make_hash(ngram_size, rng);
    const ngram_batch b(c, hash, rng);
    const at::Tensor out = b.run(b.tokens(rng));
    REQUIRE(out.scalar_type() == at::kLong);
    REQUIRE((out.sizes() == at::IntArrayRef{c.total_tokens(), hash.ids()}));

    const std::int64_t window = ngram_size - 1;
    const at::Tensor host_out = out.cpu();
    const at::Tensor expected = b.before.clone();
    std::int64_t negative_mixes = 0;
    std::int64_t row = 0;
    for (std::size_t request = 0; request < c.max_running_requests(); request++) {
        const std::int64_t first = c.history_positions[request];
        const std::int64_t n = c.token_count(request);
        const std::vector<std::int64_t>& history = b.histories[request];
        CAPTURE(request);
        for (std::int64_t t = 0; t < n; t++) {
            const std::vector<std::int64_t> ids = reference_ids(hash, history, first + t);
            REQUIRE(at::equal(host_out.select(0, row + t), at::tensor(ids, at::kLong)));
            negative_mixes += mix(hash, history, first + t, ngram_size) < 0 ? 1 : 0;
        }
        row += n;
        if (n == 0) {
            continue;
        }
        auto expect_window = [&](std::int64_t block, std::int64_t count) {
            b.window_in(expected, request, block).copy_(at::tensor(window_before(history, first + count, window)));
        };
        if (n <= c.max_decode_tokens) {
            for (std::int64_t t = 0; t < n; t++) {
                expect_window(c.max_decode_tokens - n + t, t + 1);
            }
        } else {
            expect_window(c.max_decode_tokens - 1, n);
        }
        const std::int64_t page_end = c.page_end_tokens(request);
        if (page_end > 0) {
            expect_window(c.max_decode_tokens + 1, page_end);
        }
    }
    REQUIRE(negative_mixes > 0);
    REQUIRE(at::equal(b.blocks.memory.bytes(), expected));
}

}  // namespace

TEST_CASE(
    "ngram_ids continues each request from its last decode block and writes the windows of its decode blocks and page "
    "end"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::int64_t ngram_size = GENERATE(2, 3, 4);
    const recurrent_case c = GENERATE(decode_case(1), decode_case(3), mixed_case(), prefill_case());
    CAPTURE(ngram_size, c.max_decode_tokens, c.token_counts);
    check_ngram_ids(c, ngram_size);
}

}  // namespace pulsarlm::ops::testing
