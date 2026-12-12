#include "pulsarlm/core/shard.hpp"

#include "pulsarlm/core/draft_sampler.hpp"
#include "pulsarlm/core/eviction.hpp"
#include "pulsarlm/core/rejection_sampler.hpp"
#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/sampler.hpp"
#include "pulsarlm/core/step.hpp"
#include "pulsarlm/core/step_graph_set.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <exception>
#include <format>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>

namespace pulsarlm::core {

namespace {

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

std::size_t descriptor_bytes(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.bytes; }, descriptor);
}

/*!
 * @return The descriptors of the model followed by those of the draft model.
 * @throws std::invalid_argument When check_block_descriptors is false for them.
 */
std::vector<block_descriptor> make_checked_descriptors(const model_modules& modules) {
    const std::span<const block_descriptor> model_descriptors = modules.model->block_descriptors();
    std::vector<block_descriptor> descriptors(model_descriptors.begin(), model_descriptors.end());
    if (modules.draft_model != nullptr) {
        const std::span<const block_descriptor> draft_descriptors = modules.draft_model->block_descriptors();
        descriptors.insert(descriptors.end(), draft_descriptors.begin(), draft_descriptors.end());
    }
    if (!check_block_descriptors(descriptors)) {
        throw std::invalid_argument("the block descriptors of the model and the draft model are not valid");
    }
    return descriptors;
}

request_table make_shard_request_table(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    const model_modules& modules,
    const communicator& comm,
    at::Device device
) {
    if (modules.draft_model == nullptr) {
        return make_request_table(shape, descriptors, 0, at::kFloat, comm, device);
    }
    return make_request_table(
        shape,
        descriptors,
        modules.draft_model->draft_hidden_dim(),
        modules.draft_model->draft_hidden_dtype(),
        comm,
        device
    );
}

std::optional<draft_sampler>
make_shard_drafter(const model_modules& modules, const communicator& comm, const engine_shape& shape) {
    if (modules.draft_model == nullptr) {
        return std::nullopt;
    }
    return std::optional<draft_sampler>(
        std::in_place,
        *modules.draft_model,
        *modules.lm_head,
        communicator(comm),
        shape.page_size
    );
}

template <typename element_type> std::vector<element_type> host_vector(const at::Tensor& tensor) {
    const at::Tensor host = tensor.cpu().contiguous();
    return std::vector<element_type>(host.data_ptr<element_type>(), host.data_ptr<element_type>() + host.numel());
}

c10::cuda::CUDAStream make_stream_other_than(c10::cuda::CUDAStream other) {
    c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool(false, other.device_index());
    while (stream == other) {
        stream = c10::cuda::getStreamFromPool(false, other.device_index());
    }
    return stream;
}

void copy_device_bytes(std::int64_t destination, std::int64_t source, std::size_t bytes, c10::cuda::CUDAStream stream) {
    C10_CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void*>(destination),
        reinterpret_cast<const void*>(source),
        bytes,
        cudaMemcpyDeviceToDevice,
        stream.stream()
    ));
}

bool evicts(const eviction_policy& policy) {
    return policy.eviction_threshold > 0.0 || policy.max_context_capacity > 0;
}

bool evicts(const request_params& params) {
    return params.threshold_quantile > -std::numeric_limits<double>::infinity() || params.capacity_pages > 0;
}

bool measures_mass(const request_params& params) {
    return params.threshold_quantile > -std::numeric_limits<double>::infinity();
}

/*!
 * @return The number of pages of params.tokens that the request can reuse from hot blocks, as shard::add_request
 * describes them.
 */
std::uint64_t reusable_page_count(const add_request_params& params, std::size_t page_size) {
    const eviction_policy& policy = params.eviction;
    std::uint64_t pages = (params.tokens.size() - 1) / page_size;
    if (!evicts(policy)) {
        return pages;
    }
    const std::uint64_t start = params.state.token_count;
    const std::uint64_t cycle_end = (start / policy.cycle_tokens + 1) * policy.cycle_tokens;
    pages = std::min(pages, (cycle_end - start) / page_size - 1);
    if (policy.eviction_threshold > 0.0) {
        const std::uint64_t mass_tokens = policy.mass_tokens.value_or(policy.cycle_tokens);
        pages = std::min(pages, cycle_end > start + mass_tokens ? (cycle_end - mass_tokens - start) / page_size : 0);
    }
    return pages;
}

/*!
 * @return Whether the request samples from fewer tokens than the vocabulary, which is core::filters of the sampling
 * params that the request started with.
 */
bool filters_vocabulary(const request_params& params) {
    return params.temperature > 0.0F &&
        (params.top_k != static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) || params.top_p < 1.0F);
}

/*!
 * @return The number of tokens that a request with token_count computed and kept tokens has generated.
 */
std::uint64_t generated_token_count(const request_params& params, std::uint64_t token_count) {
    return token_count >= params.prefill_end_position ? token_count - params.prefill_end_position + 1 : 0;
}

std::uint64_t page_count(std::uint64_t tokens, std::size_t page_size) {
    return (tokens + page_size - 1) / page_size;
}

std::vector<digest> keyed_page_digests(std::span<const std::optional<block_key>> keys) {
    std::vector<digest> page_digests;
    for (const std::optional<block_key>& key : keys) {
        if (key.has_value()) {
            page_digests.push_back(key->page_digest);
        }
    }
    return page_digests;
}

/*!
 * @return The values of field in the request slots request_slots in pinned host memory, at index i the values in
 * request_slots[i], once the copy that the call queues on the current stream completes.
 */
at::Tensor download_request_slots(const at::Tensor& field, std::span<const std::int64_t> request_slots) {
    std::vector<at::Tensor> rows;
    for (const std::int64_t request_slot : request_slots) {
        rows.push_back(field[request_slot]);
    }
    const at::Tensor gathered = at::stack(rows);
    at::Tensor host = at::empty(gathered.sizes(), gathered.options().device(at::kCPU).pinned_memory(true));
    host.copy_(gathered, true);
    return host;
}

template <typename element_type>
std::vector<element_type> host_entries(const at::Tensor& host_row, std::int64_t offset, std::int64_t count) {
    const element_type* first = host_row.data_ptr<element_type>() + offset;
    return std::vector<element_type>(first, first + count);
}

}  // namespace

/*!
 * @brief The part of the shard that the thread of the shard builds, uses and destroys.
 */
class shard_state {
  public:
    using allocation_error = block_manager::allocation_error;
    using add_result_type = std::expected<
        std::vector<std::uint32_t>,
        std::variant<block_manager::allocation_error, block_store::block_store_io_error>>;
    using store_result_type = std::expected<std::optional<state_record>, block_store::block_store_io_error>;

    shard_state(
        at::Device device,
        c10::cuda::CUDAStream compute_stream,
        c10::cuda::CUDAStream copy_stream,
        model_modules&& modules,
        const communicator& comm,
        const engine_shape& shape,
        std::span<const std::int64_t> stop_tokens,
        std::size_t block_capacity_bytes,
        block_store& store,
        retry_policy store_retry_policy
    );
    shard_state(const shard_state&) = delete;
    shard_state& operator=(const shard_state&) = delete;
    ~shard_state();

    std::span<const block_descriptor> block_descriptors() const noexcept;
    task<add_result_type> add_request(
        std::uint32_t request_slot,
        add_request_params params,
        const block_store::lease& lease,
        std::stop_token cancellation
    );
    task<void> start_request(std::uint32_t request_slot, std::uint32_t hot_page_count);
    task<std::vector<std::uint32_t>> prepare(step_params params);
    task<step_output> step(step_params params);
    task<store_result_type> store_blocks(std::uint32_t request_slot);
    task<void> remove_request(std::uint32_t request_slot);
    block_cache::statistics_type statistics() const;

  private:
    /*!
     * @brief The host side of a request from add_request until remove_request.
     */
    struct request_record {
        /*!
         * @brief The tokens that the request still computes before it generates and that no step has taken yet.
         */
        std::vector<std::int64_t> prefill_tokens;
        /*!
         * @brief The number of tokens that the completed steps computed and kept, with the tokens of the stored state.
         */
        std::uint64_t history_position;
        /*!
         * @brief The number of input tokens of the request in its steps that have not completed.
         */
        std::uint64_t unfinished_input_token_count;
        digest last_page_digest;
        /*!
         * @brief The kept tokens of the page after the last complete page.
         */
        std::vector<std::int64_t> page_tokens;
        /*!
         * @brief The last generated token, which is the next input token of a decoding request.
         */
        std::int64_t next_token;
        /*!
         * @brief The stored state that the request started with.
         */
        state_record state;
        /*!
         * @brief The token count of the last state that store_blocks returned for the request, or the token count of
         * this->state before store_blocks returns a state.
         */
        std::uint64_t last_state_token_count;
        /*!
         * @brief The blocks that prepare allocated for the next step, with this request as request 0, or nothing when
         * prepare gave the request no blocks for the next step.
         */
        std::optional<block_manager::new_block_list> prepared_blocks;
        const block_store::lease* lease;
        std::stop_token cancellation;
    };

    at::Device device;
    engine_shape shape;
    c10::cuda::CUDAStream compute_stream;
    c10::cuda::CUDAStream copy_stream;
    model_modules modules;
    std::vector<block_descriptor> descriptors;
    communicator comm;
    request_table table;
    std::vector<std::int32_t> layout_offsets;
    std::vector<std::int64_t> layout_mass_offsets;  // [layouts + 1, 2]
    std::vector<std::int64_t> layout_head_offsets;  // [layouts + 1]
    rejection_sampler verifier;
    std::optional<draft_sampler> drafter;
    at::Tensor stop_tokens;
    std::vector<std::int64_t> host_stop_tokens;
    block_manager manager;
    step_graph_set graphs;
    std::vector<std::optional<request_record>> records;  // [max_running_requests]
    /*!
     * @brief The params of the request in each request slot, which write_request_params copies to the table.
     */
    at::Tensor params_buffer;  // pinned uint8 [max_running_requests x sizeof(request_params)]

    request_record& record(std::uint32_t request_slot);
    request_params& pinned_params(std::uint32_t request_slot);
    void write_request_slot(std::uint32_t request_slot, std::uint32_t hot_page_count);
    request_params make_request_params(const add_request_params& params) const;
    void write_eviction_state(std::int64_t request_slot, const state_record& state);
    void copy_resumed_state(std::uint32_t request_slot);
    /*!
     * @brief The values of block_ptrs, block_rope_positions, block_counts, rope_positions, mass_sums, mass_norms,
     * density_counts, density_means, density_m2s, score_counts, score_means and score_m2s in some request slots of the
     * table, in pinned host memory, in this order.
     */
    using request_slot_download_type = std::array<at::Tensor, 12>;

    /*!
     * @brief Queues the download of request_slots on the compute stream.
     */
    request_slot_download_type queue_request_slot_download(std::span<const std::int64_t> request_slots);
    /*!
     * @brief Reads the blocks of a request after the eviction at a cycle end from entry row of download, one list for
     * each layout in the order of the descriptors.
     * @pre The download is complete.
     */
    std::vector<std::vector<std::int64_t>>
    read_kept_block_ptrs(const request_slot_download_type& download, std::int64_t row) const;
    /*!
     * @brief Queues core::add_blocks on the compute stream, outside a step graph, with the appended blocks of
     * prepared_blocks, and without their pending page-end blocks.
     * @param prepared_blocks The blocks that prepare allocated for the request in each request slot of
     * request_slots, with that request as request 0.
     */
    void add_prepared_blocks(
        std::span<const std::uint32_t> request_slots,
        std::span<const block_manager::new_block_list> prepared_blocks
    );
    /*!
     * @brief Reads the state of the request in request_slot at its latest complete page from entry 0 of download.
     * @pre The download is complete, and no step with the request has not completed.
     */
    state_record make_page_end_state(std::uint32_t request_slot, const request_slot_download_type& download);
};

shard_state::shard_state(
    at::Device device,
    c10::cuda::CUDAStream compute_stream,
    c10::cuda::CUDAStream copy_stream,
    model_modules&& modules,
    const communicator& comm,
    const engine_shape& shape,
    std::span<const std::int64_t> stop_tokens,
    std::size_t block_capacity_bytes,
    block_store& store,
    retry_policy store_retry_policy
)
: device(device),
  shape(shape),
  compute_stream(compute_stream),
  copy_stream(copy_stream),
  modules(std::move(modules)),
  descriptors(make_checked_descriptors(this->modules)),
  comm(comm),
  table(make_shard_request_table(shape, this->descriptors, this->modules, this->comm, device)),
  layout_offsets(host_vector<std::int32_t>(this->table.layout_offsets)),
  layout_mass_offsets(host_vector<std::int64_t>(this->table.layout_mass_offsets)),
  layout_head_offsets(host_vector<std::int64_t>(this->table.layout_head_offsets)),
  verifier(communicator(comm), this->modules.lm_head->vocab_rows()),
  drafter(make_shard_drafter(this->modules, comm, shape)),
  stop_tokens(at::tensor(std::vector<std::int64_t>(stop_tokens.begin(), stop_tokens.end()), at::kLong).to(device)),
  host_stop_tokens(stop_tokens.begin(), stop_tokens.end()),
  manager(device, this->descriptors, shape, block_capacity_bytes, store, copy_stream, store_retry_policy),
  graphs(
      this->table,
      *this->modules.model,
      *this->modules.lm_head,
      this->verifier,
      this->drafter.has_value() ? &*this->drafter : nullptr,
      this->comm,
      this->stop_tokens,
      shape,
      this->descriptors,
      compute_stream
  ),
  records(shape.max_running_requests),
  params_buffer(
      at::empty(
          {static_cast<std::int64_t>(shape.max_running_requests * sizeof(request_params))},
          at::TensorOptions().dtype(at::kByte).pinned_memory(true)
      )
  ) {}

shard_state::~shard_state() {
    cudaStreamSynchronize(this->compute_stream.stream());
    cudaStreamSynchronize(this->copy_stream.stream());
}

std::span<const block_descriptor> shard_state::block_descriptors() const noexcept {
    return this->descriptors;
}

shard_state::request_record& shard_state::record(std::uint32_t request_slot) {
    assert(request_slot < this->records.size() && this->records[request_slot].has_value());
    return *this->records[request_slot];
}

request_params& shard_state::pinned_params(std::uint32_t request_slot) {
    assert(request_slot < this->records.size());
    return static_cast<request_params*>(this->params_buffer.data_ptr())[request_slot];
}

void shard_state::write_request_slot(std::uint32_t request_slot, std::uint32_t hot_page_count) {
    c10::cuda::CUDAStreamGuard guard(this->compute_stream);
    const state_record& state = this->record(request_slot).state;
    const std::size_t page_size = this->shape.page_size;
    const std::size_t request_blocks = static_cast<std::size_t>(this->layout_offsets.back());
    std::vector<std::int64_t> block_ptrs(request_blocks, 0);
    std::vector<std::int32_t> block_rope_positions(request_blocks, 0);
    std::vector<std::int32_t> block_counts;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const std::span<const std::int64_t> layout_blocks = this->manager.block_ptrs(
            request_slot,
            descriptor_layout_id(this->descriptors[position])
        );
        const auto offset = static_cast<std::size_t>(this->layout_offsets[position]);
        std::ranges::copy(layout_blocks, block_ptrs.begin() + offset);
        if (std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position])) {
            // The ops address the page-end block of the head page and the pending page-end block by their index after
            // the decode blocks, so the count covers both. Steps leave these two entries naming blocks that the manager
            // has released since, and no op reads or writes them unless a step replaces the pending one.
            block_counts.push_back(static_cast<std::int32_t>(this->shape.max_decode_tokens + 2));
        } else {
            const std::vector<std::int32_t>& stored_rope_positions = state.layout_states[position].rope_positions;
            const std::size_t hot_blocks = std::min<std::size_t>(hot_page_count, layout_blocks.size());
            const std::size_t stored_blocks = layout_blocks.size() - hot_blocks;
            assert(stored_blocks <= stored_rope_positions.size());
            std::ranges::copy(
                std::span(stored_rope_positions).last(stored_blocks),
                block_rope_positions.begin() + offset
            );
            for (std::size_t i = 0; i < hot_blocks; i++) {
                const std::size_t hot_page = hot_page_count - hot_blocks + i;
                block_rope_positions[offset + stored_blocks + i] = static_cast<std::int32_t>(
                    state.rope_position + static_cast<std::int64_t>(hot_page * page_size)
                );
            }
            block_counts.push_back(static_cast<std::int32_t>(layout_blocks.size()));
        }
    }
    const std::uint64_t hot_token_count = static_cast<std::uint64_t>(hot_page_count) * page_size;

    const auto row = static_cast<std::int64_t>(request_slot);
    this->table.block_ptrs[row].copy_(at::tensor(block_ptrs, at::kLong), true);
    this->table.block_rope_positions[row].copy_(at::tensor(block_rope_positions, at::kInt), true);
    this->table.block_counts[row].copy_(at::tensor(block_counts, at::kInt), true);
    write_request_params(this->table, request_slot, this->pinned_params(request_slot), this->compute_stream);
    this->table.tokens[row].fill_(0);
    this->table.draft_hidden[row].zero_();
    this->table.history_positions[row].fill_(static_cast<std::int64_t>(state.token_count + hot_token_count));
    this->table.rope_positions[row].fill_(state.rope_position + static_cast<std::int64_t>(hot_token_count));
    this->write_eviction_state(row, state);
}

request_params shard_state::make_request_params(const add_request_params& params) const {
    const std::size_t page_size = this->shape.page_size;
    const eviction_policy& policy = params.eviction;
    assert(policy.max_context_capacity >= 0);
    const std::uint64_t cycle_pages = page_count(policy.cycle_tokens, page_size);
    const double threshold_quantile = policy.eviction_threshold == 0.0 ? -std::numeric_limits<double>::infinity()
                                                                       : normal_quantile(policy.eviction_threshold);
    return request_params{
        .temperature = input_temperature(params.sampling),
        .top_p = input_top_p(params.sampling),
        .top_k = static_cast<std::uint64_t>(input_top_k(params.sampling)),
        .seed = *params.sampling.seed,
        .prefill_end_position = params.state.token_count + params.tokens.size(),
        .max_generated_tokens = params.max_generated_tokens,
        .cycle_tokens = policy.cycle_tokens,
        .mass_tokens = policy.mass_tokens.value_or(policy.cycle_tokens),
        .mass_start_position = params.state.token_count + params.state.tail_tokens.size(),
        .min_samples = std::max<std::uint64_t>(2, policy.eviction_warmup * cycle_pages),
        .threshold_quantile = threshold_quantile,
        .attention_mass_decay = policy.attention_mass_decay,
        .sink_pages = static_cast<std::uint32_t>(page_count(policy.n_sink, page_size)),
        .working_pages = static_cast<std::uint32_t>(page_count(policy.n_working, page_size)),
        .capacity_pages = static_cast<std::uint32_t>(
            page_count(static_cast<std::uint64_t>(policy.max_context_capacity), page_size)
        ),
    };
}

void shard_state::write_eviction_state(std::int64_t request_slot, const state_record& state) {
    std::vector<float> mass_sums(static_cast<std::size_t>(this->table.mass_sums.size(1)), 0.0F);
    std::vector<float> mass_norms(static_cast<std::size_t>(this->table.mass_norms.size(1)), 0.0F);
    std::vector<std::int64_t> density_counts(static_cast<std::size_t>(this->table.density_counts.size(1)), 0);
    std::vector<double> density_means(static_cast<std::size_t>(this->table.density_means.size(1)), 0.0);
    std::vector<double> density_m2s(density_means.size(), 0.0);
    std::vector<std::int64_t> score_counts(density_counts.size(), 0);
    std::vector<double> score_means(density_counts.size(), 0.0);
    std::vector<double> score_m2s(density_counts.size(), 0.0);
    std::size_t kv_index = 0;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const auto* kv = std::get_if<kv_block_descriptor>(&this->descriptors[position]);
        if (kv == nullptr) {
            continue;
        }
        const std::optional<eviction_state>& eviction = state.layout_states[position].eviction;
        if (eviction.has_value()) {
            const std::size_t blocks = state.layout_states[position].page_digests.size() +
                (state.tail_tokens.empty() ? 0 : 1);
            assert(eviction->mass_norms.size() == blocks);
            assert(eviction->mass_sums.size() == blocks * kv->query_heads);
            assert(eviction->density_means.size() == kv->query_heads);
            assert(eviction->density_m2s.size() == kv->query_heads);
            std::ranges::copy(eviction->mass_sums, mass_sums.begin() + this->layout_mass_offsets[2 * position]);
            std::ranges::copy(eviction->mass_norms, mass_norms.begin() + this->layout_mass_offsets[2 * position + 1]);
            std::ranges::copy(eviction->density_means, density_means.begin() + this->layout_head_offsets[position]);
            std::ranges::copy(eviction->density_m2s, density_m2s.begin() + this->layout_head_offsets[position]);
            density_counts[kv_index] = static_cast<std::int64_t>(eviction->density_count);
            score_counts[kv_index] = static_cast<std::int64_t>(eviction->score_count);
            score_means[kv_index] = eviction->score_mean;
            score_m2s[kv_index] = eviction->score_m2;
        }
        kv_index++;
    }
    this->table.mass_sums[request_slot].copy_(at::tensor(mass_sums, at::kFloat), true);
    this->table.mass_norms[request_slot].copy_(at::tensor(mass_norms, at::kFloat), true);
    this->table.density_counts[request_slot].copy_(at::tensor(density_counts, at::kLong), true);
    this->table.density_means[request_slot].copy_(at::tensor(density_means, at::kDouble), true);
    this->table.density_m2s[request_slot].copy_(at::tensor(density_m2s, at::kDouble), true);
    this->table.score_counts[request_slot].copy_(at::tensor(score_counts, at::kLong), true);
    this->table.score_means[request_slot].copy_(at::tensor(score_means, at::kDouble), true);
    this->table.score_m2s[request_slot].copy_(at::tensor(score_m2s, at::kDouble), true);
}

void shard_state::copy_resumed_state(std::uint32_t request_slot) {
    const std::size_t max_decode_tokens = this->shape.max_decode_tokens;
    for (const block_descriptor& descriptor : this->descriptors) {
        const std::span<const std::int64_t> layout_blocks = this->manager.block_ptrs(
            request_slot,
            descriptor_layout_id(descriptor)
        );
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor) &&
            layout_blocks.size() > max_decode_tokens) {
            copy_device_bytes(
                layout_blocks[max_decode_tokens - 1],
                layout_blocks[max_decode_tokens],
                descriptor_bytes(descriptor),
                this->compute_stream
            );
        }
        if (std::holds_alternative<hidden_state_block_descriptor>(descriptor) && !layout_blocks.empty() &&
            this->table.draft_hidden.size(1) > 0) {
            const at::Tensor row = this->table.draft_hidden[static_cast<std::int64_t>(request_slot)];
            copy_device_bytes(
                reinterpret_cast<std::int64_t>(row.data_ptr()),
                layout_blocks.back(),
                static_cast<std::size_t>(row.numel()) * row.element_size(),
                this->compute_stream
            );
        }
    }
}

task<shard_state::add_result_type> shard_state::add_request(
    std::uint32_t request_slot,
    add_request_params params,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    const std::size_t page_size = this->shape.page_size;
    const eviction_policy& policy = params.eviction;
    assert(request_slot < this->records.size() && !this->records[request_slot].has_value());
    assert(!params.tokens.empty());
    assert(params.state.token_count % page_size == 0);
    assert(policy.cycle_tokens > 0 && policy.cycle_tokens % page_size == 0);
    assert(policy.n_working >= policy.cycle_tokens);
    assert(policy.max_context_capacity >= 0);
    assert(static_cast<std::uint64_t>(policy.max_context_capacity) <= this->shape.max_context_window);
    assert(
        policy.max_context_capacity == 0 ||
        static_cast<std::uint64_t>(policy.max_context_capacity) >=
            policy.n_sink + policy.n_working + policy.cycle_tokens
    );
    assert(params.sampling.seed.has_value());
    assert(
        params.max_generated_tokens >= 1 &&
        params.max_generated_tokens <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
    );
    assert(params.tokens.size() >= params.state.tail_tokens.size());
    assert(
        std::ranges::equal(params.state.tail_tokens, std::span(params.tokens).first(params.state.tail_tokens.size()))
    );
    assert(params.state.layout_states.size() == this->descriptors.size());

    std::vector<std::vector<block_key>> block_keys;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const layout_state& layout = params.state.layout_states[position];
        assert(layout.layout_id == descriptor_layout_id(this->descriptors[position]));
        if (const auto* window = std::get_if<sliding_window_block_descriptor>(&this->descriptors[position])) {
            assert(policy.n_working >= window->window_size);
        }
        std::vector<block_key>& layout_keys = block_keys.emplace_back();
        for (const digest& page_digest : layout.page_digests) {
            layout_keys.push_back(block_key{.page_digest = page_digest, .layout_id = layout.layout_id});
        }
    }

    const std::vector<digest> hot_page_digests = make_page_digests(
        params.last_page_digest,
        std::span(params.tokens).first(reusable_page_count(params, page_size) * page_size),
        page_size
    );
    add_result_type added = co_await this->manager.add_request(
        request_slot,
        lease,
        block_keys,
        params.state.token_count,
        hot_page_digests,
        cancellation
    );
    if (!added.has_value()) {
        co_return added;
    }
    this->pinned_params(request_slot) = this->make_request_params(params);
    const std::uint64_t start_token_count = params.state.token_count;
    this->records[request_slot] = request_record{
        .prefill_tokens = std::move(params.tokens),
        .history_position = start_token_count,
        .unfinished_input_token_count = 0,
        .last_page_digest = params.last_page_digest,
        .page_tokens = {},
        .next_token = 0,
        .state = std::move(params.state),
        .last_state_token_count = start_token_count,
        .prepared_blocks = std::nullopt,
        .lease = &lease,
        .cancellation = std::move(cancellation),
    };
    co_return added;
}

task<void> shard_state::start_request(std::uint32_t request_slot, std::uint32_t hot_page_count) {
    request_record& request = this->record(request_slot);
    const std::size_t page_size = this->shape.page_size;
    const std::size_t hot_token_count = static_cast<std::size_t>(hot_page_count) * page_size;
    assert(hot_token_count < request.prefill_tokens.size());
    this->manager.release_hot_pages(request_slot, hot_page_count);
    const std::vector<digest> hot_page_digests = make_page_digests(
        request.last_page_digest,
        std::span(request.prefill_tokens).first(hot_token_count),
        page_size
    );
    if (!hot_page_digests.empty()) {
        request.last_page_digest = hot_page_digests.back();
    }
    request.prefill_tokens.erase(
        request.prefill_tokens.begin(),
        request.prefill_tokens.begin() + static_cast<std::ptrdiff_t>(hot_token_count)
    );
    request.history_position = request.state.token_count + hot_token_count;
    this->write_request_slot(request_slot, hot_page_count);
    if (request.history_position > 0) {
        this->copy_resumed_state(request_slot);
    }
    co_return;
}

shard_state::request_slot_download_type
shard_state::queue_request_slot_download(std::span<const std::int64_t> request_slots) {
    c10::cuda::CUDAStreamGuard guard(this->compute_stream);
    return request_slot_download_type{
        download_request_slots(this->table.block_ptrs, request_slots),
        download_request_slots(this->table.block_rope_positions, request_slots),
        download_request_slots(this->table.block_counts, request_slots),
        download_request_slots(this->table.rope_positions, request_slots),
        download_request_slots(this->table.mass_sums, request_slots),
        download_request_slots(this->table.mass_norms, request_slots),
        download_request_slots(this->table.density_counts, request_slots),
        download_request_slots(this->table.density_means, request_slots),
        download_request_slots(this->table.density_m2s, request_slots),
        download_request_slots(this->table.score_counts, request_slots),
        download_request_slots(this->table.score_means, request_slots),
        download_request_slots(this->table.score_m2s, request_slots),
    };
}

std::vector<std::vector<std::int64_t>>
shard_state::read_kept_block_ptrs(const request_slot_download_type& download, std::int64_t row) const {
    const at::Tensor& block_ptrs = download[0];
    const at::Tensor& block_counts = download[2];
    std::vector<std::vector<std::int64_t>> kept_block_ptrs;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        std::vector<std::int64_t>& kept = kept_block_ptrs.emplace_back();
        if (std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position])) {
            continue;
        }
        const std::int64_t count = block_counts[row].data_ptr<std::int32_t>()[position];
        kept = host_entries<std::int64_t>(block_ptrs[row], this->layout_offsets[position], count);
    }
    return kept_block_ptrs;
}

void shard_state::add_prepared_blocks(
    std::span<const std::uint32_t> request_slots,
    std::span<const block_manager::new_block_list> prepared_blocks
) {
    assert(request_slots.size() == prepared_blocks.size());
    c10::cuda::CUDAStreamGuard guard(this->compute_stream);
    std::vector<std::int32_t> appended_block_request_slots;
    std::vector<std::int32_t> appended_block_layouts;
    std::vector<std::int32_t> appended_block_offsets;
    std::vector<std::int64_t> appended_block_ptrs;
    for (std::size_t i = 0; i < request_slots.size(); i++) {
        const std::uint32_t request_slot = request_slots[i];
        const block_manager::new_block_list& new_blocks = prepared_blocks[i];
        std::vector<std::int32_t> list_ends(this->descriptors.size(), 0);
        for (std::size_t j = 0; j < new_blocks.appended_block_ptrs.size(); j++) {
            const std::uint32_t layout = new_blocks.appended_layout_indices[j];
            appended_block_request_slots.push_back(static_cast<std::int32_t>(request_slot));
            appended_block_layouts.push_back(static_cast<std::int32_t>(layout));
            appended_block_offsets.push_back(list_ends[layout]);
            appended_block_ptrs.push_back(new_blocks.appended_block_ptrs[j]);
            list_ends[layout]++;
        }
    }
    if (appended_block_ptrs.empty()) {
        return;
    }
    const at::TensorOptions options = at::device(this->device);
    add_blocks(
        this->table,
        queue_step_params{
            .request_slots = at::empty({0}, options.dtype(at::kInt)),
            .input_token_counts = at::empty({0}, options.dtype(at::kInt)),
            .prefill_tokens = at::empty({0}, options.dtype(at::kLong)),
            .appended_block_request_slots = at::tensor(appended_block_request_slots, at::kInt).to(this->device),
            .appended_block_layouts = at::tensor(appended_block_layouts, at::kInt).to(this->device),
            .appended_block_offsets = at::tensor(appended_block_offsets, at::kInt).to(this->device),
            .appended_block_ptrs = at::tensor(appended_block_ptrs, at::kLong).to(this->device),
            .replaced_block_request_slots = at::empty({0}, options.dtype(at::kInt)),
            .replaced_block_indices = at::empty({0}, options.dtype(at::kInt)),
            .replaced_block_ptrs = at::empty({0}, options.dtype(at::kLong)),
        },
        this->compute_stream
    );
}

task<std::vector<std::uint32_t>> shard_state::prepare(step_params params) {
    const std::size_t requests = params.request_slots.size();
    const std::size_t max_decode_tokens = this->shape.max_decode_tokens;
    assert(requests >= 1 && requests <= this->shape.max_running_requests);
    assert(params.input_token_counts.size() == requests);
    std::vector<std::uint32_t> unfit_request_slots;
    bool drafts = false;
    for (std::size_t i = 0; i < requests; i++) {
        const std::uint32_t request_slot = params.request_slots[i];
        request_record& request = this->record(request_slot);
        const request_params& table_params = this->pinned_params(request_slot);
        const std::uint64_t count = params.input_token_counts[i];
        const std::uint64_t bound = request.history_position + request.unfinished_input_token_count;
        assert(!request.prepared_blocks.has_value());
        assert(count >= 1);
        assert(
            request.unfinished_input_token_count + count <= std::max(max_decode_tokens, this->shape.max_prefill_tokens)
        );
        if (request.prefill_tokens.empty()) {
            assert(count == 1 || count == max_decode_tokens);
            assert(generated_token_count(table_params, bound) < table_params.max_generated_tokens);
            assert(
                request.unfinished_input_token_count > 0 ||
                std::ranges::find(this->host_stop_tokens, request.next_token) == this->host_stop_tokens.end()
            );
            drafts = drafts || (count == max_decode_tokens && max_decode_tokens > 1);
        } else {
            assert(count <= request.prefill_tokens.size());
        }
        const std::uint64_t cycle_tokens = table_params.cycle_tokens;
        const std::uint64_t next_cycle_end = (bound / cycle_tokens + 1) * cycle_tokens;
        assert(request.unfinished_input_token_count == 0 || bound % cycle_tokens != 0);
        assert(request.unfinished_input_token_count == 0 || bound + max_decode_tokens < next_cycle_end);
        assert(bound + count <= next_cycle_end);
        assert(!request.prefill_tokens.empty() || count == 1 || bound + count < next_cycle_end);

        std::expected<block_manager::new_block_list, allocation_error> allocated = this->manager.allocate_blocks(
            std::span<const std::uint32_t>(&request_slot, 1),
            std::span<const std::uint64_t>(&bound, 1),
            std::span<const std::uint64_t>(&count, 1)
        );
        if (!allocated.has_value()) {
            unfit_request_slots.push_back(request_slot);
            continue;
        }
        request.prepared_blocks = std::move(*allocated);
    }
    assert(!drafts || this->drafter.has_value());
    co_return unfit_request_slots;
}

task<step_output> shard_state::step(step_params params) {
    const std::size_t requests = params.request_slots.size();
    const std::size_t max_decode_tokens = this->shape.max_decode_tokens;
    assert(params.input_token_counts.size() == requests);
    std::vector<std::uint32_t> left_out_request_slots;
    std::vector<block_manager::new_block_list> left_out_prepared_blocks;
    for (std::uint32_t request_slot = 0; request_slot < this->records.size(); request_slot++) {
        std::optional<request_record>& record = this->records[request_slot];
        if (record.has_value() && record->prepared_blocks.has_value() &&
            std::ranges::find(params.request_slots, request_slot) == params.request_slots.end()) {
            left_out_request_slots.push_back(request_slot);
            left_out_prepared_blocks.push_back(std::move(*record->prepared_blocks));
            record->prepared_blocks.reset();
        }
    }
    std::vector<std::int64_t> evicting_request_slots;
    std::vector<std::optional<std::int64_t>> download_rows(requests);
    bool drafts = false;
    bool filters = false;
    for (std::size_t i = 0; i < requests; i++) {
        const request_record& request = this->record(params.request_slots[i]);
        const request_params& table_params = this->pinned_params(params.request_slots[i]);
        const std::uint32_t count = params.input_token_counts[i];
        const std::uint64_t bound = request.history_position + request.unfinished_input_token_count;
        assert(request.prepared_blocks.has_value());
        if (request.prefill_tokens.empty()) {
            drafts = drafts || (count == max_decode_tokens && max_decode_tokens > 1);
        }
        if (evicts(table_params)) {
            const std::uint64_t cycle_tokens = table_params.cycle_tokens;
            const std::uint64_t next_cycle_end = (bound / cycle_tokens + 1) * cycle_tokens;
            if (bound + count == next_cycle_end) {
                download_rows[i] = static_cast<std::int64_t>(evicting_request_slots.size());
                evicting_request_slots.push_back(static_cast<std::int64_t>(params.request_slots[i]));
            }
        }
        filters = filters || filters_vocabulary(table_params);
    }

    std::vector<std::vector<std::int64_t>> chunk_tokens(requests);
    std::optional<queue_step_output> output;
    std::optional<request_slot_download_type> download;
    if (requests > 0) {
        std::vector<std::int32_t> request_slots;
        std::vector<std::int32_t> request_input_token_counts;
        std::vector<std::int64_t> prefill_tokens;
        std::vector<std::int32_t> appended_block_request_slots;
        std::vector<std::int32_t> appended_block_layouts;
        std::vector<std::int32_t> appended_block_offsets;
        std::vector<std::int64_t> appended_block_ptrs;
        std::vector<std::int32_t> replaced_block_request_slots;
        std::vector<std::int32_t> replaced_block_indices;
        std::vector<std::int64_t> replaced_block_ptrs;
        for (std::size_t i = 0; i < requests; i++) {
            const std::uint32_t request_slot = params.request_slots[i];
            request_record& request = this->record(request_slot);
            const std::uint32_t count = params.input_token_counts[i];
            request_slots.push_back(static_cast<std::int32_t>(request_slot));
            request_input_token_counts.push_back(static_cast<std::int32_t>(count));
            if (request.prefill_tokens.empty()) {
                prefill_tokens.insert(prefill_tokens.end(), count, std::int64_t{0});
            } else {
                const auto chunk_end = request.prefill_tokens.begin() + count;
                chunk_tokens[i].assign(request.prefill_tokens.begin(), chunk_end);
                request.prefill_tokens.erase(request.prefill_tokens.begin(), chunk_end);
                prefill_tokens.insert(prefill_tokens.end(), chunk_tokens[i].begin(), chunk_tokens[i].end());
            }
            request.unfinished_input_token_count += count;

            const block_manager::new_block_list& new_blocks = *request.prepared_blocks;
            std::vector<std::int32_t> list_ends(this->descriptors.size(), 0);
            for (std::size_t j = 0; j < new_blocks.appended_block_ptrs.size(); j++) {
                const std::uint32_t layout = new_blocks.appended_layout_indices[j];
                appended_block_request_slots.push_back(static_cast<std::int32_t>(request_slot));
                appended_block_layouts.push_back(static_cast<std::int32_t>(layout));
                appended_block_offsets.push_back(list_ends[layout]);
                appended_block_ptrs.push_back(new_blocks.appended_block_ptrs[j]);
                list_ends[layout]++;
            }
            for (std::size_t j = 0; j < new_blocks.pending_block_ptrs.size(); j++) {
                replaced_block_request_slots.push_back(static_cast<std::int32_t>(request_slot));
                replaced_block_indices.push_back(
                    this->layout_offsets[new_blocks.pending_layout_indices[j]] +
                    static_cast<std::int32_t>(max_decode_tokens) + 1
                );
                replaced_block_ptrs.push_back(new_blocks.pending_block_ptrs[j]);
            }
            request.prepared_blocks.reset();
        }

        output = this->graphs.queue_step_graph(
            step_graph_set::queue_step_graph_params{
                .request_slots = request_slots,
                .input_token_counts = request_input_token_counts,
                .prefill_tokens = prefill_tokens,
                .appended_block_request_slots = appended_block_request_slots,
                .appended_block_layouts = appended_block_layouts,
                .appended_block_offsets = appended_block_offsets,
                .appended_block_ptrs = appended_block_ptrs,
                .replaced_block_request_slots = replaced_block_request_slots,
                .replaced_block_indices = replaced_block_indices,
                .replaced_block_ptrs = replaced_block_ptrs,
                .drafts = drafts,
                .filters = filters,
            }
        );
        for (const std::int64_t evicting_request_slot : evicting_request_slots) {
            this->graphs.queue_eviction_graph(static_cast<std::uint32_t>(evicting_request_slot));
        }
        if (!evicting_request_slots.empty()) {
            download = this->queue_request_slot_download(evicting_request_slots);
        }
    }
    if (!left_out_request_slots.empty()) {
        this->add_prepared_blocks(left_out_request_slots, left_out_prepared_blocks);
    }
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "a step on the compute stream of the shard failed: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }

    const std::size_t page_size = this->shape.page_size;
    step_output result{.generated_tokens = std::vector<std::vector<std::int64_t>>(requests)};
    for (std::size_t i = 0; i < requests; i++) {
        const std::uint32_t request_slot = params.request_slots[i];
        request_record& request = this->record(request_slot);
        const request_params& table_params = this->pinned_params(request_slot);
        const std::uint32_t count = params.input_token_counts[i];
        const auto generated_count = static_cast<std::size_t>(output->generated_counts.data_ptr<std::int32_t>()[i]);
        const std::int64_t* generated = output->generated_tokens.data_ptr<std::int64_t>() + i * max_decode_tokens;
        assert(generated_count <= max_decode_tokens);

        std::vector<std::int64_t> kept_tokens;
        if (!chunk_tokens[i].empty()) {
            kept_tokens = std::move(chunk_tokens[i]);
            assert(
                generated_count == (request.history_position + count >= table_params.prefill_end_position ? 1U : 0U)
            );
        } else if (generated_count > 0) {
            kept_tokens.push_back(request.next_token);
            kept_tokens.insert(kept_tokens.end(), generated, generated + generated_count - 1);
        }
        std::vector<digest> completed_page_digests;
        for (const std::int64_t token : kept_tokens) {
            request.page_tokens.push_back(token);
            if (request.page_tokens.size() == page_size) {
                request.last_page_digest = make_digest(request.last_page_digest, request.page_tokens);
                completed_page_digests.push_back(request.last_page_digest);
                request.page_tokens.clear();
            }
        }
        assert(
            generated_token_count(table_params, request.history_position) + generated_count <=
            table_params.max_generated_tokens
        );
        assert(request.unfinished_input_token_count >= count);
        request.unfinished_input_token_count -= count;
        request.history_position += kept_tokens.size();
        if (generated_count > 0) {
            request.next_token = generated[generated_count - 1];
        }
        result.generated_tokens[i].assign(generated, generated + generated_count);

        const auto window_layouts = static_cast<std::size_t>(output->dropped_block_counts.size(1));
        const std::int32_t* dropped_block_counts = output->dropped_block_counts.data_ptr<std::int32_t>() +
            i * window_layouts;
        const std::vector<std::uint32_t> request_dropped_block_counts(
            dropped_block_counts,
            dropped_block_counts + window_layouts
        );
        const std::vector<std::vector<std::int64_t>> kept_block_ptrs = download_rows[i].has_value()
            ? this->read_kept_block_ptrs(*download, *download_rows[i])
            : std::vector<std::vector<std::int64_t>>();
        this->manager.complete_step(
            block_manager::complete_step_params{
                .request_id = request_slot,
                .lease = *request.lease,
                .completed_page_digests = completed_page_digests,
                .dropped_block_counts = request_dropped_block_counts,
                .kept_block_ptrs = kept_block_ptrs,
            }
        );
    }

    const std::vector<std::uint32_t> no_dropped_block_counts(
        static_cast<std::size_t>(std::ranges::count_if(
            this->descriptors,
            [](const block_descriptor& descriptor) {
                return std::holds_alternative<sliding_window_block_descriptor>(descriptor);
            }
        )),
        0
    );
    for (const std::uint32_t request_slot : left_out_request_slots) {
        this->manager.complete_step(
            block_manager::complete_step_params{
                .request_id = request_slot,
                .lease = *this->record(request_slot).lease,
                .completed_page_digests = {},
                .dropped_block_counts = no_dropped_block_counts,
                .kept_block_ptrs = {},
            }
        );
    }
    co_return result;
}

state_record shard_state::make_page_end_state(std::uint32_t request_slot, const request_slot_download_type& download) {
    const auto& [block_ptrs, block_rope_positions, block_counts, rope_positions, mass_sums, mass_norms, density_counts, density_means, density_m2s, score_counts, score_means, score_m2s] =
        download;
    const std::size_t page_size = this->shape.page_size;
    const request_record& request = this->record(request_slot);
    const request_params& params = this->pinned_params(request_slot);
    const bool measures = measures_mass(params);
    const std::uint64_t history_position = request.history_position;
    const std::uint64_t token_count = history_position / page_size * page_size;
    const std::uint64_t cycle_end = (history_position / params.cycle_tokens + 1) * params.cycle_tokens;
    assert(request.page_tokens.size() == history_position - token_count);
    state_record state{
        .token_count = token_count,
        .rope_position = rope_positions[0].item<std::int64_t>() -
            static_cast<std::int64_t>(history_position - token_count),
        .tail_tokens = measures && history_position + params.mass_tokens > cycle_end ? request.page_tokens
                                                                                     : std::vector<std::int64_t>(),
        .layout_states = {},
    };
    const std::size_t tail_blocks = state.tail_tokens.empty() ? 0 : 1;
    std::size_t kv_index = 0;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const block_descriptor& descriptor = this->descriptors[position];
        const std::uint32_t layout_id = descriptor_layout_id(descriptor);
        layout_state& layout = state.layout_states.emplace_back(
            layout_state{
                .layout_id = layout_id,
                .page_digests = keyed_page_digests(this->manager.block_keys(request_slot, layout_id)),
                .rope_positions = {},
                .eviction = std::nullopt,
            }
        );
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            continue;
        }
        const std::size_t complete_blocks = layout.page_digests.size();
        const std::int64_t offset = this->layout_offsets[position];
        assert(
            complete_blocks + tail_blocks <=
            static_cast<std::size_t>(block_counts[0].data_ptr<std::int32_t>()[position])
        );
        std::size_t first_block = 0;
        if (const auto* window = std::get_if<sliding_window_block_descriptor>(&descriptor)) {
            const std::uint64_t passed_pages = token_count > window->window_size
                ? (token_count - window->window_size) / page_size
                : 0;
            const std::size_t listed_pages = std::min<std::size_t>(
                complete_blocks,
                token_count / page_size - passed_pages
            );
            first_block = complete_blocks - listed_pages;
            layout.page_digests.erase(
                layout.page_digests.begin(),
                layout.page_digests.begin() + static_cast<std::ptrdiff_t>(first_block)
            );
        }
        layout.rope_positions = host_entries<std::int32_t>(
            block_rope_positions[0],
            offset + static_cast<std::int64_t>(first_block),
            static_cast<std::int64_t>(complete_blocks - first_block)
        );
        const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
        if (kv == nullptr) {
            continue;
        }
        if (measures) {
            const auto query_heads = static_cast<std::int64_t>(kv->query_heads);
            const std::int64_t head_offset = this->layout_head_offsets[position];
            const auto mass_blocks = static_cast<std::int64_t>(complete_blocks + tail_blocks);
            layout.eviction = eviction_state{
                .mass_sums = host_entries<float>(
                    mass_sums[0],
                    this->layout_mass_offsets[2 * position],
                    mass_blocks * query_heads
                ),
                .mass_norms = host_entries<float>(
                    mass_norms[0],
                    this->layout_mass_offsets[2 * position + 1],
                    mass_blocks
                ),
                .density_count = static_cast<std::uint64_t>(density_counts[0].data_ptr<std::int64_t>()[kv_index]),
                .density_means = host_entries<double>(density_means[0], head_offset, query_heads),
                .density_m2s = host_entries<double>(density_m2s[0], head_offset, query_heads),
                .score_count = static_cast<std::uint64_t>(score_counts[0].data_ptr<std::int64_t>()[kv_index]),
                .score_mean = score_means[0].data_ptr<double>()[kv_index],
                .score_m2 = score_m2s[0].data_ptr<double>()[kv_index],
            };
        }
        kv_index++;
    }
    return state;
}

task<shard_state::store_result_type> shard_state::store_blocks(std::uint32_t request_slot) {
    const request_record& request = this->record(request_slot);
    const std::expected<void, block_store::block_store_io_error> stored = co_await this->manager.store_blocks(
        request_slot,
        *request.lease,
        request.cancellation
    );
    if (!stored.has_value()) {
        co_return std::unexpected(stored.error());
    }
    const request_record& stored_request = this->record(request_slot);
    const std::uint64_t token_count = stored_request.history_position / this->shape.page_size * this->shape.page_size;
    if (token_count <= stored_request.last_state_token_count) {
        co_return std::optional<state_record>();
    }
    const std::array<std::int64_t, 1> request_slots{static_cast<std::int64_t>(request_slot)};
    const request_slot_download_type download = this->queue_request_slot_download(request_slots);
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "the download of a request slot on the compute stream of the shard failed: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }
    state_record state = this->make_page_end_state(request_slot, download);
    this->record(request_slot).last_state_token_count = state.token_count;
    co_return std::optional<state_record>(std::move(state));
}

task<void> shard_state::remove_request(std::uint32_t request_slot) {
    assert(request_slot < this->records.size() && this->records[request_slot].has_value());
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "the compute stream of the shard failed before a request ended: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }
    this->manager.remove_request(request_slot);
    this->records[request_slot].reset();
}

block_cache::statistics_type shard_state::statistics() const {
    return this->manager.statistics();
}

shard::shard(
    at::Device device,
    std::move_only_function<model_modules()> make_modules,
    communicator&& comm,
    const engine_shape& shape,
    std::span<const std::int64_t> stop_tokens,
    std::size_t block_capacity_bytes,
    block_store& store,
    retry_policy store_retry_policy
) {
    std::promise<void> setup;
    std::future<void> setup_done = setup.get_future();
    this->shard_thread = std::thread([this,
                                      device,
                                      make_modules = std::move(make_modules),
                                      comm = std::move(comm),
                                      shape,
                                      stop_tokens = std::vector<std::int64_t>(stop_tokens.begin(), stop_tokens.end()),
                                      block_capacity_bytes,
                                      &store,
                                      store_retry_policy,
                                      setup = std::move(setup)]() mutable {
        c10::cuda::CUDAGuard device_guard(device);
        try {
            const c10::cuda::CUDAStream compute_stream = c10::cuda::getStreamFromPool(false, device.index());
            const c10::cuda::CUDAStream copy_stream = make_stream_other_than(compute_stream);
            c10::cuda::CUDAStreamGuard stream_guard(compute_stream);
            this->state = std::make_unique<shard_state>(
                device,
                compute_stream,
                copy_stream,
                make_modules(),
                comm,
                shape,
                stop_tokens,
                block_capacity_bytes,
                store,
                store_retry_policy
            );
        } catch (...) {
            setup.set_exception(std::current_exception());
            return;
        }
        setup.set_value();
        const std::exception_ptr panic = this->shard_loop.run();
        if (panic != nullptr) {
            std::rethrow_exception(panic);
        }
        this->state.reset();
    });
    try {
        setup_done.get();
    } catch (...) {
        this->shard_thread.join();
        throw;
    }
}

shard::~shard() {
    this->shard_loop.stop();
    this->shard_thread.join();
}

event_loop& shard::loop() noexcept {
    return this->shard_loop;
}

std::span<const block_descriptor> shard::block_descriptors() const noexcept {
    return this->state->block_descriptors();
}

task<std::expected<
    std::vector<std::uint32_t>,
    std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
shard::add_request(
    std::uint32_t request_slot,
    add_request_params params,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    return this->state->add_request(request_slot, std::move(params), lease, std::move(cancellation));
}

task<void> shard::start_request(std::uint32_t request_slot, std::uint32_t hot_page_count) {
    return this->state->start_request(request_slot, hot_page_count);
}

task<std::vector<std::uint32_t>> shard::prepare(step_params params) {
    return this->state->prepare(std::move(params));
}

task<step_output> shard::step(step_params params) {
    return this->state->step(std::move(params));
}

task<std::expected<std::optional<state_record>, block_store::block_store_io_error>>
shard::store_blocks(std::uint32_t request_slot) {
    return this->state->store_blocks(request_slot);
}

task<void> shard::remove_request(std::uint32_t request_slot) {
    return this->state->remove_request(request_slot);
}

block_cache::statistics_type shard::statistics() const {
    return this->state->statistics();
}

}  // namespace pulsarlm::core
