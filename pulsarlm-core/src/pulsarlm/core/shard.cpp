#include "pulsarlm/core/shard.hpp"

#include "pulsarlm/core/draft_sampler.hpp"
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
#include <cassert>
#include <exception>
#include <format>
#include <future>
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

std::vector<std::int32_t> host_layout_offsets(const request_table& table) {
    const at::Tensor offsets = table.layout_offsets.cpu();
    return std::vector<std::int32_t>(
        offsets.data_ptr<std::int32_t>(),
        offsets.data_ptr<std::int32_t>() + offsets.numel()
    );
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

}  // namespace

/*!
 * @brief The part of the shard that the thread of the shard builds, uses and destroys.
 */
class shard_state {
  public:
    using allocation_error = block_manager::allocation_error;
    using add_result_type = std::
        expected<void, std::variant<block_manager::allocation_error, block_store::block_store_io_error>>;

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
        shard::request_slot_id_type request_slot_id,
        add_request_params start,
        const block_store::lease& lease,
        std::stop_token cancellation
    );
    task<std::expected<step_result, allocation_error>> step(step_plan plan);
    task<std::expected<std::vector<std::vector<block_key>>, block_store::block_store_io_error>>
    store_blocks(shard::request_slot_id_type request_slot_id);
    task<void> remove_request(shard::request_slot_id_type request_slot_id);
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
        /*!
         * @brief The RoPE position of a token minus its history position.
         */
        std::int64_t rope_shift;
        digest last_page_digest;
        /*!
         * @brief The kept tokens of the page after the last complete page.
         */
        std::vector<std::int64_t> page_tokens;
        /*!
         * @brief The last generated token, which is the next input token of a decoding request.
         */
        std::int64_t next_token;
        std::uint64_t remaining_tokens;
        sampling_params sampling;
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
    communicator table_comm;
    request_table table;
    std::vector<std::int32_t> layout_offsets;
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

    request_record& record(shard::request_slot_id_type request_slot_id);
    void write_row(shard::request_slot_id_type request_slot_id, const add_request_params& start);
    void copy_resumed_state(shard::request_slot_id_type request_slot_id);
    step_buffer_type take_step_buffers(std::size_t size_bucket);
    void fill_step_change(
        step_change& change,
        const step_plan& plan,
        std::span<const std::uint64_t> token_counts,
        const block_manager::new_block_list& new_blocks
    );
    std::vector<std::vector<digest>>
    keep_step_tokens(const step_plan& plan, const step_output& output, step_result& result);
    task<std::vector<std::vector<digest>>> run_step(
        const step_plan& plan,
        std::span<const std::uint64_t> token_counts,
        const block_manager::new_block_list& new_blocks,
        std::size_t size_bucket,
        bool drafts,
        bool filters,
        step_result& result
    );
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
  table_comm(),
  table(make_shard_request_table(shape, this->descriptors, this->modules, this->table_comm, device)),
  layout_offsets(host_layout_offsets(this->table)),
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
      this->table_comm,
      this->stop_tokens,
      shape,
      this->descriptors,
      compute_stream
  ),
  size_buckets(make_input_size_buckets(shape)),
  free_step_buffers(),
  records(shape.max_running_requests) {}

shard_state::~shard_state() {
    cudaStreamSynchronize(this->compute_stream.stream());
    cudaStreamSynchronize(this->copy_stream.stream());
}

std::span<const block_descriptor> shard_state::block_descriptors() const noexcept {
    return this->descriptors;
}

shard_state::request_record& shard_state::record(shard::request_slot_id_type request_slot_id) {
    assert(request_slot_id < this->records.size() && this->records[request_slot_id].has_value());
    return *this->records[request_slot_id];
}

void shard_state::write_row(shard::request_slot_id_type request_slot_id, const add_request_params& start) {
    c10::cuda::CUDAStreamGuard guard(this->compute_stream);
    const std::size_t slot_blocks = static_cast<std::size_t>(this->layout_offsets.back());
    std::vector<std::int64_t> block_ptrs(slot_blocks, 0);
    std::vector<std::int32_t> block_rope_positions(slot_blocks, 0);
    std::vector<std::int32_t> block_counts;
    for (std::size_t position = 0; position < this->descriptors.size(); position++) {
        const std::span<const std::int64_t> layout_blocks = this->manager.block_ptrs(
            request_slot_id,
            descriptor_layout_id(this->descriptors[position])
        );
        const auto offset = static_cast<std::size_t>(this->layout_offsets[position]);
        std::ranges::copy(layout_blocks, block_ptrs.begin() + offset);
        if (std::holds_alternative<recurrent_state_block_descriptor>(this->descriptors[position])) {
            // The ops address the page-end block of the head page and the pending page-end block by their index after
            // the draft slots, so the count covers both. Steps leave these two entries naming blocks that the manager
            // has released since, and no op reads or writes them unless a step replaces the pending one.
            block_counts.push_back(static_cast<std::int32_t>(this->shape.draft_slots + 2));
        } else {
            const std::vector<std::int32_t>& rope_positions = start.block_rope_positions[position];
            assert(rope_positions.size() == layout_blocks.size());
            std::ranges::copy(rope_positions, block_rope_positions.begin() + offset);
            block_counts.push_back(static_cast<std::int32_t>(layout_blocks.size()));
        }
    }

    const auto slot = static_cast<std::int64_t>(request_slot_id);
    this->table.block_ptrs[slot].copy_(at::tensor(block_ptrs, at::kLong), true);
    this->table.block_rope_positions[slot].copy_(at::tensor(block_rope_positions, at::kInt), true);
    this->table.block_counts[slot].copy_(at::tensor(block_counts, at::kInt), true);
    this->table.temperatures[slot].fill_(input_temperature(start.sampling));
    this->table.top_k[slot].fill_(input_top_k(start.sampling));
    this->table.top_p[slot].fill_(input_top_p(start.sampling));
    this->table.seeds[slot].fill_(static_cast<std::int64_t>(sampling_seed(start.sampling.seed)));
    this->table.tokens[slot].fill_(0);
    this->table.draft_hidden[slot].zero_();
    this->table.history_positions[slot].fill_(static_cast<std::int64_t>(start.token_count));
    this->table.rope_positions[slot].fill_(start.rope_position);
    this->table.draw_counts[slot].fill_(0);
    this->table.remaining_tokens[slot].fill_(static_cast<std::int64_t>(start.max_generated_tokens));
}

void shard_state::copy_resumed_state(shard::request_slot_id_type request_slot_id) {
    const std::size_t draft_slots = this->shape.draft_slots;
    for (const block_descriptor& descriptor : this->descriptors) {
        const std::span<const std::int64_t> layout_blocks = this->manager.block_ptrs(
            request_slot_id,
            descriptor_layout_id(descriptor)
        );
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor) &&
            layout_blocks.size() > draft_slots) {
            copy_device_bytes(
                layout_blocks[draft_slots - 1],
                layout_blocks[draft_slots],
                descriptor_bytes(descriptor),
                this->compute_stream
            );
        }
        if (std::holds_alternative<hidden_state_block_descriptor>(descriptor) && !layout_blocks.empty() &&
            this->table.draft_hidden.size(1) > 0) {
            const at::Tensor row = this->table.draft_hidden[static_cast<std::int64_t>(request_slot_id)];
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
    shard::request_slot_id_type request_slot_id,
    add_request_params start,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    assert(request_slot_id < this->records.size() && !this->records[request_slot_id].has_value());
    assert(!start.tokens.empty());
    assert(start.token_count % this->shape.page_size == 0);
    assert(start.block_keys.size() == this->descriptors.size());
    assert(start.block_rope_positions.size() == this->descriptors.size());

    add_result_type added = co_await this->manager
                                .add_request(request_slot_id, lease, start.block_keys, start.token_count, cancellation);
    if (!added.has_value()) {
        co_return added;
    }
    this->write_row(request_slot_id, start);
    if (start.token_count > 0) {
        this->copy_resumed_state(request_slot_id);
    }
    this->records[request_slot_id] = request_record{
        .prefill_tokens = std::move(start.tokens),
        .token_count = start.token_count,
        .rope_shift = start.rope_position - static_cast<std::int64_t>(start.token_count),
        .last_page_digest = start.last_page_digest,
        .page_tokens = {},
        .next_token = 0,
        .remaining_tokens = start.max_generated_tokens,
        .sampling = start.sampling,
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
    const auto scratch_slot = static_cast<std::int32_t>(this->shape.max_running_requests);
    const std::size_t page_size = this->shape.page_size;
    const std::size_t requests = plan.request_slot_ids.size();

    std::int32_t* request_slot_ids = change.request_slot_ids.data_ptr<std::int32_t>();
    std::int32_t* input_token_counts = change.input_token_counts.data_ptr<std::int32_t>();
    bool* reads_table_tokens = change.reads_table_tokens.data_ptr<bool>();
    bool* drafts = change.drafts.data_ptr<bool>();
    bool* generates = change.generates.data_ptr<bool>();
    std::int32_t* written_block_counts = change.written_block_counts.data_ptr<std::int32_t>();
    std::int64_t* prefill_tokens = change.prefill_tokens.data_ptr<std::int64_t>();
    change.prefill_tokens.zero_();
    std::size_t token_offset = 0;
    for (std::size_t i = 0; i < this->shape.max_running_requests; i++) {
        if (i >= requests) {
            request_slot_ids[i] = scratch_slot;
            input_token_counts[i] = 0;
            reads_table_tokens[i] = false;
            drafts[i] = false;
            generates[i] = false;
            written_block_counts[i] = 0;
            continue;
        }
        const request_record& request = this->record(plan.request_slot_ids[i]);
        const std::uint32_t count = plan.input_token_counts[i];
        const bool decodes = request.prefill_tokens.empty();
        request_slot_ids[i] = static_cast<std::int32_t>(plan.request_slot_ids[i]);
        input_token_counts[i] = static_cast<std::int32_t>(count);
        reads_table_tokens[i] = decodes;
        drafts[i] = decodes && count == this->shape.draft_slots && this->shape.draft_slots > 1;
        generates[i] = decodes || count == request.prefill_tokens.size();
        const std::uint64_t pages = (token_counts[i] + page_size - 1) / page_size;
        written_block_counts[i] = static_cast<std::int32_t>(pages - request.token_count / page_size);
        if (!decodes) {
            std::copy_n(request.prefill_tokens.begin(), count, prefill_tokens + token_offset);
        }
        token_offset += count;
    }
    std::fill_n(change.evicting_slot_ids.data_ptr<std::int32_t>(), change.evicting_slot_ids.numel(), scratch_slot);

    const std::size_t appended_capacity = static_cast<std::size_t>(change.appended_block_slots.size(0));
    assert(new_blocks.appended_block_ptrs.size() <= appended_capacity);
    std::int32_t* appended_slots = change.appended_block_slots.data_ptr<std::int32_t>();
    std::int32_t* appended_layouts = change.appended_block_layouts.data_ptr<std::int32_t>();
    std::int32_t* appended_offsets = change.appended_block_offsets.data_ptr<std::int32_t>();
    std::int64_t* appended_ptrs = change.appended_block_ptrs.data_ptr<std::int64_t>();
    std::int32_t* appended_rope_positions = change.appended_block_rope_positions.data_ptr<std::int32_t>();
    std::vector<std::int32_t> list_offsets(requests * this->descriptors.size(), 0);
    for (std::size_t j = 0; j < appended_capacity; j++) {
        if (j >= new_blocks.appended_block_ptrs.size()) {
            appended_slots[j] = scratch_slot;
            appended_layouts[j] = 0;
            appended_offsets[j] = 0;
            appended_ptrs[j] = 0;
            appended_rope_positions[j] = 0;
            continue;
        }
        const std::uint32_t request_index = new_blocks.appended_request_indices[j];
        const std::uint32_t layout = new_blocks.appended_layout_indices[j];
        const request_record& request = this->record(plan.request_slot_ids[request_index]);
        std::int32_t& list_offset = list_offsets[request_index * this->descriptors.size() + layout];
        appended_slots[j] = static_cast<std::int32_t>(plan.request_slot_ids[request_index]);
        appended_layouts[j] = static_cast<std::int32_t>(layout);
        appended_offsets[j] = list_offset;
        appended_ptrs[j] = new_blocks.appended_block_ptrs[j];
        appended_rope_positions[j] = static_cast<std::int32_t>(
            static_cast<std::int64_t>(new_blocks.appended_pages[j] * page_size) + request.rope_shift
        );
        list_offset++;
    }

    const std::size_t replaced_capacity = static_cast<std::size_t>(change.replaced_block_slots.size(0));
    assert(new_blocks.pending_block_ptrs.size() <= replaced_capacity);
    std::int32_t* replaced_slots = change.replaced_block_slots.data_ptr<std::int32_t>();
    std::int32_t* replaced_indices = change.replaced_block_indices.data_ptr<std::int32_t>();
    std::int64_t* replaced_ptrs = change.replaced_block_ptrs.data_ptr<std::int64_t>();
    for (std::size_t j = 0; j < replaced_capacity; j++) {
        if (j >= new_blocks.pending_block_ptrs.size()) {
            replaced_slots[j] = scratch_slot;
            replaced_indices[j] = 0;
            replaced_ptrs[j] = 0;
            continue;
        }
        const std::uint32_t layout = new_blocks.pending_layout_indices[j];
        replaced_slots[j] = static_cast<std::int32_t>(plan.request_slot_ids[new_blocks.pending_request_indices[j]]);
        replaced_indices[j] = this->layout_offsets[layout] + static_cast<std::int32_t>(this->shape.draft_slots) + 1;
        replaced_ptrs[j] = new_blocks.pending_block_ptrs[j];
    }
}

std::vector<std::vector<digest>>
shard_state::keep_step_tokens(const step_plan& plan, const step_output& output, step_result& result) {
    const std::size_t page_size = this->shape.page_size;
    const std::size_t draft_slots = this->shape.draft_slots;
    const std::int32_t* generated_counts = output.generated_counts.data_ptr<std::int32_t>();
    const std::int64_t* generated_tokens = output.generated_tokens.data_ptr<std::int64_t>();
    std::vector<std::vector<digest>> page_digests(plan.request_slot_ids.size());
    for (std::size_t i = 0; i < plan.request_slot_ids.size(); i++) {
        request_record& request = this->record(plan.request_slot_ids[i]);
        const auto generated_count = static_cast<std::size_t>(generated_counts[i]);
        const std::int64_t* generated = generated_tokens + i * draft_slots;
        assert(generated_count <= draft_slots);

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
                page_digests[i].push_back(request.last_page_digest);
                request.page_tokens.clear();
            }
        }
        request.token_count += kept_tokens.size();
        if (generated_count > 0) {
            assert(request.remaining_tokens >= generated_count);
            request.next_token = generated[generated_count - 1];
            request.remaining_tokens -= generated_count;
        }
        result.generated_tokens[i].assign(generated, generated + generated_count);
    }
    return page_digests;
}

task<std::vector<std::vector<digest>>> shard_state::run_step(
    const step_plan& plan,
    std::span<const std::uint64_t> token_counts,
    const block_manager::new_block_list& new_blocks,
    std::size_t size_bucket,
    bool drafts,
    bool filters,
    step_result& result
) {
    step_buffer_type buffers = this->take_step_buffers(size_bucket);
    this->fill_step_change(buffers.first, plan, token_counts, new_blocks);
    this->graphs.queue(buffers.first, drafts, filters, buffers.second);
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "a step on the compute stream of the shard failed: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }
    std::vector<std::vector<digest>> page_digests = this->keep_step_tokens(plan, buffers.second, result);
    this->free_step_buffers[size_bucket].push_back(std::move(buffers));
    co_return page_digests;
}

task<std::expected<step_result, shard_state::allocation_error>> shard_state::step(step_plan plan) {
    const std::size_t requests = plan.request_slot_ids.size();
    assert(requests >= 1 && requests <= this->shape.max_running_requests);
    assert(plan.input_token_counts.size() == requests);
    std::vector<std::uint64_t> token_counts;
    std::size_t input_tokens = 0;
    bool drafts = false;
    bool filters = false;
    for (std::size_t i = 0; i < requests; i++) {
        const request_record& request = this->record(plan.request_slot_ids[i]);
        const std::uint32_t count = plan.input_token_counts[i];
        assert(count >= 1);
        if (request.prefill_tokens.empty()) {
            assert(count == 1 || count == this->shape.draft_slots);
            assert(request.remaining_tokens >= 1);
            drafts = drafts || (count == this->shape.draft_slots && this->shape.draft_slots > 1);
        } else {
            assert(count <= request.prefill_tokens.size());
        }
        filters = filters || core::filters(request.sampling);
        token_counts.push_back(request.token_count + count);
        input_tokens += count;
    }
    assert(!drafts || this->drafter.has_value());
    const auto size_bucket = std::ranges::lower_bound(this->size_buckets, input_tokens);
    assert(size_bucket != this->size_buckets.end());

    step_result result{.generated_tokens = std::vector<std::vector<std::int64_t>>(requests)};
    const std::expected<void, allocation_error> grown = co_await this->manager.grow_requests(
        plan.request_slot_ids,
        token_counts,
        [this, &plan, &token_counts, &result, size_bucket = *size_bucket, drafts, filters](
            const block_manager::new_block_list& new_blocks
        ) { return this->run_step(plan, token_counts, new_blocks, size_bucket, drafts, filters, result); }
    );
    if (!grown.has_value()) {
        co_return std::unexpected(grown.error());
    }
    co_return result;
}

task<std::expected<std::vector<std::vector<block_key>>, block_store::block_store_io_error>>
shard_state::store_blocks(shard::request_slot_id_type request_slot_id) {
    const request_record& request = this->record(request_slot_id);
    const std::expected<void, block_store::block_store_io_error> stored = co_await this->manager.store_blocks(
        request_slot_id,
        *request.lease,
        request.cancellation
    );
    if (!stored.has_value()) {
        co_return std::unexpected(stored.error());
    }
    std::vector<std::vector<block_key>> keys;
    for (const block_descriptor& descriptor : this->descriptors) {
        std::vector<block_key>& layout_keys = keys.emplace_back();
        for (const std::optional<block_key>& key :
             this->manager.block_keys(request_slot_id, descriptor_layout_id(descriptor))) {
            if (key.has_value()) {
                layout_keys.push_back(*key);
            }
        }
    }
    co_return keys;
}

task<void> shard_state::remove_request(shard::request_slot_id_type request_slot_id) {
    assert(request_slot_id < this->records.size() && this->records[request_slot_id].has_value());
    const std::expected<void, cudaError_t> synchronized = co_await synchronize(this->compute_stream.stream());
    if (!synchronized.has_value()) {
        throw std::runtime_error(
            std::format(
                "the compute stream of the shard failed before a request ended: {}",
                cudaGetErrorString(synchronized.error())
            )
        );
    }
    this->manager.remove_request(request_slot_id);
    this->records[request_slot_id].reset();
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
    request_slot_id_type request_slot_id,
    add_request_params start,
    const block_store::lease& lease,
    std::stop_token cancellation
) {
    return this->implementation->state->add_request(request_slot_id, std::move(start), lease, std::move(cancellation));
}

task<std::expected<step_result, block_manager::allocation_error>> shard::step(step_plan plan) {
    return this->implementation->state->step(std::move(plan));
}

task<std::expected<std::vector<std::vector<block_key>>, block_store::block_store_io_error>>
shard::store_blocks(request_slot_id_type request_slot_id) {
    return this->implementation->state->store_blocks(request_slot_id);
}

task<void> shard::remove_request(request_slot_id_type request_slot_id) {
    return this->implementation->state->remove_request(request_slot_id);
}

block_cache::statistics_type shard::statistics() const {
    return this->implementation->state->statistics();
}

}  // namespace pulsarlm::core
