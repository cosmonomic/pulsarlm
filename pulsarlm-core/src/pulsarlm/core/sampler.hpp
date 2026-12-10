#pragma once

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/sampling_params.hpp"

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace pulsarlm::core {

// A row's seed and the number of tokens drawn with it before. Rows with equal draws and probabilities draw equal
// tokens, whatever the other rows are.
struct sampling_draw {
    std::uint64_t seed;
    std::uint64_t count;
};

// seed, or a nondeterministic one without it.
std::uint64_t sampling_seed(std::optional<std::uint64_t> seed);

/*!
 * @brief The independent random streams of sampling.
 */
enum class noise_stream { target, draft, acceptance };

// The device tensors a sample draws by: per row its temperature (fp32, 0 for argmax), top_k (int64, the largest int64
// keeps every token) and top_p (fp32, 2 keeps every token), its seed then its draw count (int64 [2, rows]), and whether
// any drawing row keeps fewer tokens than the vocabulary. In a step, the rows are the requests, and a draw count is the
// index of the first token that the request generates in the step.
struct sampling_inputs {
    at::Tensor temperatures;
    at::Tensor top_k;
    at::Tensor top_p;
    at::Tensor draws;
    bool filters;
};

// params' temperature, top_k and top_p as sampling_inputs holds them.
float input_temperature(const sampling_params& params) noexcept;
std::int64_t input_top_k(const sampling_params& params) noexcept;
float input_top_p(const sampling_params& params) noexcept;
// Whether a row sampled by params draws and keeps fewer tokens than the vocabulary.
bool filters(const sampling_params& params) noexcept;

// The sampling inputs of params and draws on device, copied there on the current stream.
sampling_inputs
make_sampling_inputs(std::span<const sampling_params> params, std::span<const sampling_draw> draws, at::Device device);

// One token per row of logits [rows, vocab], drawn by inputs: int64 [rows] on the logits' device. Reads nothing back to
// the host, so a CUDA graph can capture it.
at::Tensor sample(const at::Tensor& logits, const sampling_inputs& inputs);

// sample with the noise of stream.
at::Tensor sample(const at::Tensor& logits, const sampling_inputs& inputs, noise_stream stream);

// sample by the inputs of params and draws. Queues its work on the current stream and does not wait for it.
at::Tensor
sample(const at::Tensor& logits, std::span<const sampling_params> params, std::span<const sampling_draw> draws);

// The tokens each request verifying its drafts accepts: its pending token's sample and the samples of the drafts
// that match, through the first stop token, at most max_accepted_token_counts. verified [sequences, rows] holds
// each row's sample and drafted [sequences, rows - 1] the drafts, both int64; stop_tokens is int64 and may be
// empty. Returns int64 [sequences], each at least 1. Reads nothing back to the host, so a CUDA graph can capture it.
at::Tensor count_accepted_tokens(
    const at::Tensor& verified,
    const at::Tensor& drafted,
    const at::Tensor& stop_tokens,
    const at::Tensor& max_accepted_token_counts
);

/*!
 * @brief Draws one token per row of logits that the GPUs of a communicator split by vocabulary rows, with the same
 * result as one GPU with the whole vocabulary.
 */
class sampler {
  public:
    /*!
     * @param vocab_rows [first, last), the token ids of the columns of the logits on this GPU, as lm_head::vocab_rows()
     * returns them.
     * @param stream The random stream of the draws.
     */
    sampler(communicator&& comm, std::pair<std::int64_t, std::int64_t> vocab_rows, noise_stream stream);

    /*!
     * @brief Queues the draws on stream, and reads nothing on the host.
     *
     * @param logits [rows, vocabulary rows of this GPU].
     * @return int64 [rows], the token id of each row, drawn by the temperature, the filters and the draws of inputs.
     */
    at::Tensor operator()(const at::Tensor& logits, const sampling_inputs& inputs, c10::cuda::CUDAStream stream);

  private:
    communicator comm;
    std::pair<std::int64_t, std::int64_t> vocab_rows;
    noise_stream stream;
};

}  // namespace pulsarlm::core
