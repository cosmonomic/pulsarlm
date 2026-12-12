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
#include <map>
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
    using add_result_type = std::
        expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>;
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
    task<std::expected<step_result, allocation_error>> step(step_plan plan);
    task<store_result_type> store_blocks(std::uint32_t request_slot);
    task<void> remove_request(std::uint32_t request_slot);
    block_cache::statistics_type statistics() const;

  private:
    /*!
     * @brief The host side of a running request.
     */
    struct request_record {
        /*!
         * @brief The tokens that the request still computes before it generates.
         */
        std::vector<std::int64_t> prefill_tokens;
        /*!
         * @brief The number of tokens that the steps computed and kept, with the tokens of the stored state.
         */
        std::uint64_t token_count;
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
         * @brief The state at the last cycle end of the request, or the state that the request started with when
         * the request has ended no cycle since add_request.
         */
        state_record state;
        /*!
         * @brief The token count of the state that the request started with.
         */
        std::uint64_t start_token_count;
        const block_store::lease* lease;
        std::stop_token cancellation;
    };

    using step_buffer_type = std::pair<step_change, step_output>;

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
    block_manager manager;
    step_graph_set graphs;
    std::vector<std::size_t> size_buckets;
    /*!
     * @brief The pinned host buffers of no step in progress, by size bucket.
     */
    std::map<std::size_t, std::vector<step_buffer_type>> free_step_buffers;
    std::vector<std::optional<request_record>> records;  // [max_running_requests]
    /*!
     * @brief The params of the request in each request slot, which write_request_params copies to the table.
     */
    at::Tensor params_buffer;  // pinned uint8 [max_running_requests x sizeof(request_params)]

    request_record& record(std::uint32_t request_slot);
    request_params& pinned_params(std::uint32_t request_slot);
    void write_request_slot(std::uint32_t request_slot, const add_request_params& params);
    request_params make_request_params(const add_request_params& params) const;
    void write_eviction_state(std::int64_t request_slot, const state_record& state);
    void copy_resumed_state(std::uint32_t request_slot);
    step_buffer_type take_step_buffers(std::size_t size_bucket);
    void fill_step_change(
        step_change& change,
        const step_plan& plan,
        std::span<const std::uint64_t> token_counts,
        const block_manager::new_block_list& new_blocks
    );
    std::vector<block_manager::request_change>
    keep_step_tokens(const step_plan& plan, const step_output& output, step_result& result);
    /*!
     * @brief The values of block_ptrs, block_rope_positions, block_counts, rope_positions, mass_sums, mass_norms,
     * density_counts, density_means, density_m2s, score_counts, score_means and score_m2s in some request slots of the
     * table, in pinned host memory, in this order.
     */
    using request_slot_download_type = std::array<at::Tensor, 12>;

    /*!
     * @brief Queues the download of the request slots of the requests of the plan at the indices evicting_requests on
     * the compute stream.
     */
    request_slot_download_type
    queue_request_slot_download(const step_plan& plan, std::span<const std::size_t> evicting_requests);
    /*!
     * @brief Sets the kept blocks of the changes of the requests at the indices evicting_requests, and their entries
     * of cycle_end_states to their states without page digests.
     * @pre The download is complete, and keep_step_tokens has counted the tokens of the step.
     */
    void read_cycle_end_states(
        const step_plan& plan,
        std::span<const std::size_t> evicting_requests,
        const request_slot_download_type& download,
        std::vector<block_manager::request_change>& changes,
        std::vector<std::optional<state_record>>& cycle_end_states
    );
    task<std::vector<block_manager::request_change>> run_step(
        const step_plan& plan,
        std::span<const std::uint64_t> token_counts,
        std::span<const std::size_t> evicting_requests,
        const block_manager::new_block_list& new_blocks,
        std::size_t size_bucket,
        bool drafts,
        bool filters,
        step_result& result,
        std::vector<std::optional<state_record>>& cycle_end_states
    );
    state_record make_page_end_state(std::uint32_t request_slot) const;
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
  size_buckets(make_input_size_buckets(shape)),
  free_step_buffers(),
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

void shard_state::write_request_slot(std::uint32_t request_slot, const add_request_params& params) {
    c10::cuda::CUDAStreamGuard guard(this->compute_stream);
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
            // the step blocks, so the count covers both. Steps leave these two entries naming blocks that the manager
            // has released since, and no op reads or writes them unless a step replaces the pending one.
            block_counts.push_back(static_cast<std::int32_t>(this->shape.max_decode_tokens + 2));
        } else {
            const std::vector<std::int32_t>& rope_positions = params.state.layout_states[position].rope_positions;
            assert(rope_positions.size() == layout_blocks.size());
            std::ranges::copy(rope_positions, block_rope_positions.begin() + offset);
            block_counts.push_back(static_cast<std::int32_t>(layout_blocks.size()));
        }
    }

    const auto row = static_cast<std::int64_t>(request_slot);
    this->table.block_ptrs[row].copy_(at::tensor(block_ptrs, at::kLong), true);
    this->table.block_rope_positions[row].copy_(at::tensor(block_rope_positions, at::kInt), true);
    this->table.block_counts[row].copy_(at::tensor(block_counts, at::kInt), true);
    request_params& pinned = this->pinned_params(request_slot);
    pinned = this->make_request_params(params);
    write_request_params(this->table, request_slot, pinned, this->compute_stream);
    this->table.tokens[row].fill_(0);
    this->table.draft_hidden[row].zero_();
    this->table.history_positions[row].fill_(static_cast<std::int64_t>(params.state.token_count));
    this->table.rope_positions[row].fill_(params.state.rope_position);
    this->write_eviction_state(row, params.state);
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
        .seed = sampling_seed(params.sampling.seed),
        .prefill_end_position = params.state.token_count + params.tokens.size(),
        .max_generated_tokens = params.max_generated_tokens,
        .cycle_tokens = policy.cycle_tokens,
        .mass_tokens = policy.mass_tokens.value_or(policy.cycle_tokens),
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
            const std::size_t blocks = state.layout_states[position].page_digests.size();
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
    assert(!evicts(policy) || this->shape.max_evicting_requests > 0);
    assert(!evicts(policy) || params.state.token_count % policy.cycle_tokens == 0);
    assert(params.state.layout_states.size() == this->descriptors.size());

    std::vector<std::vector<block_key>> block_keys;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const layout_state& layout = params.state.layout_states[position];
        assert(layout.layout_id == descriptor_layout_id(this->descriptors[position]));
        if (const auto* window = std::get_if<sliding_window_block_descriptor>(&this->descriptors[position])) {
            assert(policy.n_working >= window->window);
        }
        std::vector<block_key>& layout_keys = block_keys.emplace_back();
        for (const digest& page_digest : layout.page_digests) {
            layout_keys.push_back(block_key{.page_digest = page_digest, .layout_id = layout.layout_id});
        }
    }

    add_result_type added = co_await this->manager
                                .add_request(request_slot, lease, block_keys, params.state.token_count, cancellation);
    if (!added.has_value()) {
        co_return added;
    }
    this->write_request_slot(request_slot, params);
    if (params.state.token_count > 0) {
        this->copy_resumed_state(request_slot);
    }
    const std::uint64_t start_token_count = params.state.token_count;
    this->records[request_slot] = request_record{
        .prefill_tokens = std::move(params.tokens),
        .token_count = start_token_count,
        .last_page_digest = params.last_page_digest,
        .page_tokens = {},
        .next_token = 0,
        .state = std::move(params.state),
        .start_token_count = start_token_count,
        .lease = &lease,
        .cancellation = std::move(cancellation),
    };
    co_return {};
}

shard_state::step_buffer_type shard_state::take_step_buffers(std::size_t size_bucket) {
    std::vector<step_buffer_type>& free_buffers = this->free_step_buffers[size_bucket];
    if (free_buffers.empty()) {
        return step_buffer_type(
            make_step_change(this->shape, this->descriptors, size_bucket, at::Device(at::kCPU)),
            make_host_step_output(this->shape)
        );
    }
    step_buffer_type buffers = std::move(free_buffers.back());
    free_buffers.pop_back();
    return buffers;
}

void shard_state::fill_step_change(
    step_change& change,
    const step_plan& plan,
    std::span<const std::uint64_t> token_counts,
    const block_manager::new_block_list& new_blocks
) {
    const auto scratch_request_slot = static_cast<std::int32_t>(this->shape.max_running_requests);
    const std::size_t page_size = this->shape.page_size;
    const std::size_t requests = plan.request_slots.size();

    std::int32_t* request_slots = change.request_slots.data_ptr<std::int32_t>();
    std::int32_t* input_token_counts = change.input_token_counts.data_ptr<std::int32_t>();
    std::int32_t* written_block_counts = change.written_block_counts.data_ptr<std::int32_t>();
    std::int64_t* prefill_tokens = change.prefill_tokens.data_ptr<std::int64_t>();
    change.prefill_tokens.zero_();
    std::size_t token_offset = 0;
    for (std::size_t i = 0; i < this->shape.max_running_requests; i++) {
        if (i >= requests) {
            request_slots[i] = scratch_request_slot;
            input_token_counts[i] = 0;
            written_block_counts[i] = 0;
            continue;
        }
        const request_record& request = this->record(plan.request_slots[i]);
        const std::uint32_t count = plan.input_token_counts[i];
        const bool decodes = request.prefill_tokens.empty();
        request_slots[i] = static_cast<std::int32_t>(plan.request_slots[i]);
        input_token_counts[i] = static_cast<std::int32_t>(count);
        const std::uint64_t pages = (token_counts[i] + page_size - 1) / page_size;
        written_block_counts[i] = static_cast<std::int32_t>(pages - request.token_count / page_size);
        if (!decodes) {
            std::copy_n(request.prefill_tokens.begin(), count, prefill_tokens + token_offset);
        }
        token_offset += count;
    }

    const std::size_t appended_capacity = static_cast<std::size_t>(change.appended_block_request_slots.size(0));
    assert(new_blocks.appended_block_ptrs.size() <= appended_capacity);
    std::int32_t* appended_request_slots = change.appended_block_request_slots.data_ptr<std::int32_t>();
    std::int32_t* appended_layouts = change.appended_block_layouts.data_ptr<std::int32_t>();
    std::int32_t* appended_offsets = change.appended_block_offsets.data_ptr<std::int32_t>();
    std::int64_t* appended_ptrs = change.appended_block_ptrs.data_ptr<std::int64_t>();
    std::vector<std::int32_t> list_offsets(requests * this->descriptors.size(), 0);
    for (std::size_t j = 0; j < appended_capacity; j++) {
        if (j >= new_blocks.appended_block_ptrs.size()) {
            appended_request_slots[j] = scratch_request_slot;
            appended_layouts[j] = 0;
            appended_offsets[j] = 0;
            appended_ptrs[j] = 0;
            continue;
        }
        const std::uint32_t request_index = new_blocks.appended_request_indices[j];
        const std::uint32_t layout = new_blocks.appended_layout_indices[j];
        std::int32_t& list_offset = list_offsets[request_index * this->descriptors.size() + layout];
        appended_request_slots[j] = static_cast<std::int32_t>(plan.request_slots[request_index]);
        appended_layouts[j] = static_cast<std::int32_t>(layout);
        appended_offsets[j] = list_offset;
        appended_ptrs[j] = new_blocks.appended_block_ptrs[j];
        list_offset++;
    }

    const std::size_t replaced_capacity = static_cast<std::size_t>(change.replaced_block_request_slots.size(0));
    assert(new_blocks.pending_block_ptrs.size() <= replaced_capacity);
    std::int32_t* replaced_request_slots = change.replaced_block_request_slots.data_ptr<std::int32_t>();
    std::int32_t* replaced_indices = change.replaced_block_indices.data_ptr<std::int32_t>();
    std::int64_t* replaced_ptrs = change.replaced_block_ptrs.data_ptr<std::int64_t>();
    for (std::size_t j = 0; j < replaced_capacity; j++) {
        if (j >= new_blocks.pending_block_ptrs.size()) {
            replaced_request_slots[j] = scratch_request_slot;
            replaced_indices[j] = 0;
            replaced_ptrs[j] = 0;
            continue;
        }
        const std::uint32_t layout = new_blocks.pending_layout_indices[j];
        replaced_request_slots[j] = static_cast<std::int32_t>(
            plan.request_slots[new_blocks.pending_request_indices[j]]
        );
        replaced_indices[j] = this->layout_offsets[layout] + static_cast<std::int32_t>(this->shape.max_decode_tokens) +
            1;
        replaced_ptrs[j] = new_blocks.pending_block_ptrs[j];
    }

    const auto window_layouts = static_cast<std::size_t>(change.dropped_block_counts.size(1));
    assert(new_blocks.dropped_block_counts.size() == requests * window_layouts);
    std::int32_t* dropped_counts = change.dropped_block_counts.data_ptr<std::int32_t>();
    for (std::size_t j = 0; j < this->shape.max_running_requests * window_layouts; j++) {
        dropped_counts[j] = j < new_blocks.dropped_block_counts.size()
            ? static_cast<std::int32_t>(new_blocks.dropped_block_counts[j])
            : 0;
    }
}

std::vector<block_manager::request_change>
shard_state::keep_step_tokens(const step_plan& plan, const step_output& output, step_result& result) {
    const std::size_t page_size = this->shape.page_size;
    const std::size_t max_decode_tokens = this->shape.max_decode_tokens;
    const std::int32_t* generated_counts = output.generated_counts.data_ptr<std::int32_t>();
    const std::int64_t* generated_tokens = output.generated_tokens.data_ptr<std::int64_t>();
    std::vector<block_manager::request_change> changes(plan.request_slots.size());
    for (std::size_t i = 0; i < plan.request_slots.size(); i++) {
        request_record& request = this->record(plan.request_slots[i]);
        const auto generated_count = static_cast<std::size_t>(generated_counts[i]);
        const std::int64_t* generated = generated_tokens + i * max_decode_tokens;
        assert(generated_count <= max_decode_tokens);

        std::vector<std::int64_t> kept_tokens;
        if (request.prefill_tokens.empty()) {
            assert(generated_count >= 1);
            kept_tokens.push_back(request.next_token);
            kept_tokens.insert(kept_tokens.end(), generated, generated + generated_count - 1);
        } else {
            const auto chunk_end = request.prefill_tokens.begin() + plan.input_token_counts[i];
            kept_tokens.assign(request.prefill_tokens.begin(), chunk_end);
            request.prefill_tokens.erase(request.prefill_tokens.begin(), chunk_end);
            assert(generated_count == (request.prefill_tokens.empty() ? 1 : 0));
        }

        for (const std::int64_t token : kept_tokens) {
            request.page_tokens.push_back(token);
            if (request.page_tokens.size() == page_size) {
                request.last_page_digest = make_digest(request.last_page_digest, request.page_tokens);
                changes[i].completed_page_digests.push_back(request.last_page_digest);
                request.page_tokens.clear();
            }
        }
        assert(
            generated_token_count(this->pinned_params(plan.request_slots[i]), request.token_count) + generated_count <=
            this->pinned_params(plan.request_slots[i]).max_generated_tokens
        );
        request.token_count += kept_tokens.size();
        if (generated_count > 0) {
            request.next_token = generated[generated_count - 1];
        }
        result.generated_tokens[i].assign(generated, generated + generated_count);
    }
    return changes;
}

shard_state::request_slot_download_type
shard_state::queue_request_slot_download(const step_plan& plan, std::span<const std::size_t> evicting_requests) {
    std::vector<std::int64_t> request_slots;
    for (const std::size_t i : evicting_requests) {
        request_slots.push_back(static_cast<std::int64_t>(plan.request_slots[i]));
    }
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

void shard_state::read_cycle_end_states(
    const step_plan& plan,
    std::span<const std::size_t> evicting_requests,
    const request_slot_download_type& download,
    std::vector<block_manager::request_change>& changes,
    std::vector<std::optional<state_record>>& cycle_end_states
) {
    const auto& [block_ptrs, block_rope_positions, block_counts, rope_positions, mass_sums, mass_norms, density_counts, density_means, density_m2s, score_counts, score_means, score_m2s] =
        download;
    for (std::size_t k = 0; k < evicting_requests.size(); k++) {
        const std::size_t i = evicting_requests[k];
        const request_record& request = this->record(plan.request_slots[i]);
        const auto row = static_cast<std::int64_t>(k);
        const bool measures = measures_mass(this->pinned_params(plan.request_slots[i]));
        state_record state{
            .token_count = request.token_count,
            .rope_position = rope_positions[row].item<std::int64_t>(),
            .layout_states = {},
        };
        std::vector<std::vector<std::int64_t>> kept_block_ptrs;
        std::size_t kv_index = 0;
        for (std::size_t position = 0; position < this->descriptors.size(); position++) {
            const block_descriptor& descriptor = this->descriptors[position];
            layout_state& layout = state.layout_states.emplace_back(
                layout_state{
                    .layout_id = descriptor_layout_id(descriptor),
                    .page_digests = {},
                    .rope_positions = {},
                    .eviction = std::nullopt,
                }
            );
            std::vector<std::int64_t>& kept = kept_block_ptrs.emplace_back();
            if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
                continue;
            }
            const std::int64_t offset = this->layout_offsets[position];
            const std::int64_t count = block_counts[row].data_ptr<std::int32_t>()[position];
            kept = host_entries<std::int64_t>(block_ptrs[row], offset, count);
            layout.rope_positions = host_entries<std::int32_t>(block_rope_positions[row], offset, count);
            if (const auto* window = std::get_if<sliding_window_block_descriptor>(&descriptor)) {
                const std::int64_t window_start = state.rope_position - static_cast<std::int64_t>(window->window);
                const auto passed_end = std::ranges::find_if(
                    layout.rope_positions,
                    [window_start,
                     page_size = static_cast<std::int64_t>(this->shape.page_size)](std::int32_t position) {
                        return position + page_size > window_start;
                    }
                );
                layout.rope_positions.erase(layout.rope_positions.begin(), passed_end);
            }
            const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
            if (kv == nullptr) {
                continue;
            }
            if (measures) {
                const auto query_heads = static_cast<std::int64_t>(kv->query_heads);
                const std::int64_t head_offset = this->layout_head_offsets[position];
                layout.eviction = eviction_state{
                    .mass_sums = host_entries<float>(
                        mass_sums[row],
                        this->layout_mass_offsets[2 * position],
                        count * query_heads
                    ),
                    .mass_norms = host_entries<float>(
                        mass_norms[row],
                        this->layout_mass_offsets[2 * position + 1],
                        count
                    ),
                    .density_count = static_cast<std::uint64_t>(density_counts[row].data_ptr<std::int64_t>()[kv_index]),
                    .density_means = host_entries<double>(density_means[row], head_offset, query_heads),
                    .density_m2s = host_entries<double>(density_m2s[row], head_offset, query_heads),
                    .score_count = static_cast<std::uint64_t>(score_counts[row].data_ptr<std::int64_t>()[kv_index]),
                    .score_mean = score_means[row].data_ptr<double>()[kv_index],
                    .score_m2 = score_m2s[row].data_ptr<double>()[kv_index],
                };
            }
            kv_index++;
        }
        changes[i].kept_block_ptrs = std::move(kept_block_ptrs);
        cycle_end_states[i] = std::move(state);
    }
}

task<std::vector<block_manager::request_change>> shard_state::run_step(
    const step_plan& plan,
    std::span<const std::uint64_t> token_counts,
    std::span<const std::size_t> evicting_requests,
    const block_manager::new_block_list& new_blocks,
    std::size_t size_bucket,
    bool drafts,
    bool filters,
    step_result& result,
    std::vector<std::optional<state_record>>& cycle_end_states
) {
    step_buffer_type buffers = this->take_step_buffers(size_bucket);
    this->fill_step_change(buffers.first, plan, token_counts, new_blocks);
    this->graphs.queue(buffers.first, drafts, filters, buffers.second);
    const std::optional<request_slot_download_type> download = evicting_requests.empty()
        ? std::nullopt
        : std::optional<request_slot_download_type>(this->queue_request_slot_download(plan, evicting_requests));
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "a step on the compute stream of the shard failed: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }
    std::vector<block_manager::request_change> changes = this->keep_step_tokens(plan, buffers.second, result);
    this->free_step_buffers[size_bucket].push_back(std::move(buffers));
    if (download.has_value()) {
        this->read_cycle_end_states(plan, evicting_requests, *download, changes, cycle_end_states);
    }
    co_return changes;
}

task<std::expected<step_result, shard_state::allocation_error>> shard_state::step(step_plan plan) {
    const std::size_t requests = plan.request_slots.size();
    assert(requests >= 1 && requests <= this->shape.max_running_requests);
    assert(plan.input_token_counts.size() == requests);
    std::vector<std::uint64_t> token_counts;
    std::vector<std::uint64_t> history_positions;
    std::vector<std::uint64_t> input_token_counts;
    std::vector<std::reference_wrapper<const block_store::lease>> leases;
    std::vector<std::size_t> evicting_requests;
    std::size_t input_tokens = 0;
    bool drafts = false;
    bool filters = false;
    for (std::size_t i = 0; i < requests; i++) {
        const request_record& request = this->record(plan.request_slots[i]);
        const request_params& params = this->pinned_params(plan.request_slots[i]);
        const std::uint32_t count = plan.input_token_counts[i];
        assert(count >= 1);
        if (request.prefill_tokens.empty()) {
            assert(count == 1 || count == this->shape.max_decode_tokens);
            assert(generated_token_count(params, request.token_count) < params.max_generated_tokens);
            drafts = drafts || (count == this->shape.max_decode_tokens && this->shape.max_decode_tokens > 1);
        } else {
            assert(count <= request.prefill_tokens.size());
        }
        if (evicts(params)) {
            const std::uint64_t cycle_tokens = params.cycle_tokens;
            const std::uint64_t next_cycle_end = (request.token_count / cycle_tokens + 1) * cycle_tokens;
            assert(request.token_count + count <= next_cycle_end);
            assert(!request.prefill_tokens.empty() || count == 1 || request.token_count + count < next_cycle_end);
            if (request.token_count + count == next_cycle_end) {
                evicting_requests.push_back(i);
            }
        }
        filters = filters || filters_vocabulary(params);
        token_counts.push_back(request.token_count + count);
        history_positions.push_back(request.token_count);
        input_token_counts.push_back(count);
        leases.push_back(std::cref(*request.lease));
        input_tokens += count;
    }
    assert(evicting_requests.size() <= this->shape.max_evicting_requests);
    assert(!drafts || this->drafter.has_value());
    const auto size_bucket = std::ranges::lower_bound(this->size_buckets, input_tokens);
    assert(size_bucket != this->size_buckets.end());

    step_result result{.generated_tokens = std::vector<std::vector<std::int64_t>>(requests)};
    std::vector<std::optional<state_record>> cycle_end_states(requests);
    const std::expected<void, allocation_error> grown = co_await this->manager.grow_requests(
        plan.request_slots,
        leases,
        history_positions,
        input_token_counts,
        [this,
         &plan,
         &token_counts,
         &evicting_requests,
         &result,
         &cycle_end_states,
         size_bucket = *size_bucket,
         drafts,
         filters](const block_manager::new_block_list& new_blocks) {
            return this->run_step(
                plan,
                token_counts,
                evicting_requests,
                new_blocks,
                size_bucket,
                drafts,
                filters,
                result,
                cycle_end_states
            );
        }
    );
    if (!grown.has_value()) {
        co_return std::unexpected(grown.error());
    }
    for (const std::size_t i : evicting_requests) {
        const std::uint32_t request_slot = plan.request_slots[i];
        state_record& state = *cycle_end_states[i];
        for (std::size_t position = 0; position < this->descriptors.size(); position++) {
            layout_state& layout = state.layout_states[position];
            const std::span<const std::optional<block_key>> keys = this->manager.block_keys(
                request_slot,
                layout.layout_id
            );
            layout.page_digests = keyed_page_digests(keys);
            assert(
                std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position]) ||
                layout.page_digests.size() == keys.size()
            );
            if (std::holds_alternative<sliding_window_block_descriptor>(this->descriptors[position])) {
                assert(layout.page_digests.size() >= layout.rope_positions.size());
                layout.page_digests.erase(
                    layout.page_digests.begin(),
                    layout.page_digests.end() - static_cast<std::ptrdiff_t>(layout.rope_positions.size())
                );
            }
            assert(
                std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position]) ||
                layout.page_digests.size() == layout.rope_positions.size()
            );
        }
        this->record(request_slot).state = std::move(state);
    }
    co_return result;
}

state_record shard_state::make_page_end_state(std::uint32_t request_slot) const {
    const std::size_t page_size = this->shape.page_size;
    const request_record& request = *this->records[request_slot];
    const std::uint64_t token_count = request.token_count / page_size * page_size;
    state_record state{
        .token_count = token_count,
        .rope_position = request.state.rope_position +
            static_cast<std::int64_t>(token_count - request.state.token_count),
        .layout_states = {},
    };
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const layout_state& start = request.state.layout_states[position];
        layout_state& layout = state.layout_states.emplace_back(
            layout_state{
                .layout_id = start.layout_id,
                .page_digests = keyed_page_digests(this->manager.block_keys(request_slot, start.layout_id)),
                .rope_positions = {},
                .eviction = std::nullopt,
            }
        );
        if (std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position])) {
            continue;
        }
        if (const auto* window = std::get_if<sliding_window_block_descriptor>(&this->descriptors[position])) {
            const std::uint64_t passed_pages = token_count > window->window ? (token_count - window->window) / page_size
                                                                            : 0;
            const std::size_t listed_pages = std::min<std::size_t>(
                layout.page_digests.size(),
                token_count / page_size - passed_pages
            );
            layout.page_digests.erase(
                layout.page_digests.begin(),
                layout.page_digests.end() - static_cast<std::ptrdiff_t>(listed_pages)
            );
            for (std::size_t i = 0; i < listed_pages; i++) {
                layout.rope_positions.push_back(
                    static_cast<std::int32_t>(
                        state.rope_position - static_cast<std::int64_t>((listed_pages - i) * page_size)
                    )
                );
            }
            continue;
        }
        assert(layout.page_digests.size() >= start.rope_positions.size());
        layout.rope_positions = start.rope_positions;
        while (layout.rope_positions.size() < layout.page_digests.size()) {
            layout.rope_positions.push_back(
                layout.rope_positions.empty() ? 0 : layout.rope_positions.back() + static_cast<std::int32_t>(page_size)
            );
        }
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
    if (evicts(this->pinned_params(request_slot))) {
        if (stored_request.state.token_count == stored_request.start_token_count) {
            co_return std::optional<state_record>();
        }
        co_return std::optional<state_record>(stored_request.state);
    }
    state_record state = this->make_page_end_state(request_slot);
    if (state.token_count <= stored_request.start_token_count) {
        co_return std::optional<state_record>();
    }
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

struct shard::implementation_type {
    event_loop loop;
    std::thread thread;
    std::unique_ptr<shard_state> state;
};

shard::shard(
    at::Device device,
    std::move_only_function<model_modules()> make_modules,
    communicator&& comm,
    const engine_shape& shape,
    std::span<const std::int64_t> stop_tokens,
    std::size_t block_capacity_bytes,
    block_store& store,
    retry_policy store_retry_policy
)
: implementation(std::make_unique<implementation_type>()) {
    std::promise<void> setup;
    std::future<void> setup_done = setup.get_future();
    implementation_type& shared = *this->implementation;
    this->implementation->thread = std::thread(
        [&shared,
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
                shared.state = std::make_unique<shard_state>(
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
            const std::exception_ptr panic = shared.loop.run();
            if (panic != nullptr) {
                std::rethrow_exception(panic);
            }
            shared.state.reset();
        }
    );
    try {
        setup_done.get();
    } catch (...) {
        this->implementation->thread.join();
        throw;
    }
}

shard::~shard() {
    this->implementation->loop.stop();
    this->implementation->thread.join();
}

event_loop& shard::loop() noexcept {
    return this->implementation->loop;
}

std::span<const block_descriptor> shard::block_descriptors() const noexcept {
    return this->implementation->state->block_descriptors();
}

task<std::expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>>
shard::add_request(
    std::uint32_t request_slot,
    add_request_params params,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    return this->implementation->state->add_request(request_slot, std::move(params), lease, std::move(cancellation));
}

task<std::expected<step_result, block_manager::allocation_error>> shard::step(step_plan plan) {
    return this->implementation->state->step(std::move(plan));
}

task<std::expected<std::optional<state_record>, block_store::block_store_io_error>>
shard::store_blocks(std::uint32_t request_slot) {
    return this->implementation->state->store_blocks(request_slot);
}

task<void> shard::remove_request(std::uint32_t request_slot) {
    return this->implementation->state->remove_request(request_slot);
}

block_cache::statistics_type shard::statistics() const {
    return this->implementation->state->statistics();
}

}  // namespace pulsarlm::core
