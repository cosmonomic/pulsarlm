#include "pulsarlm/core/scheduler.hpp"

#include "pulsarlm/core/request_table.hpp"
#include "pulsarlm/core/sampler.hpp"

#include <algorithm>
#include <cassert>
#include <exception>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace pulsarlm::core {

namespace {

std::uint64_t next_cycle_end(std::uint64_t history_position, std::uint64_t cycle_tokens) {
    return (history_position / cycle_tokens + 1) * cycle_tokens;
}

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

std::vector<std::vector<block_descriptor>> make_shard_descriptors(std::span<const std::unique_ptr<shard>> shards) {
    std::vector<std::vector<block_descriptor>> descriptors;
    for (const std::unique_ptr<shard>& target : shards) {
        const std::span<const block_descriptor> shard_descriptors = target->block_descriptors();
        descriptors.emplace_back(shard_descriptors.begin(), shard_descriptors.end());
    }
    return descriptors;
}

/*!
 * @brief Checks the params of submit after a negative max_context_capacity became shape.max_context_window.
 * @throws std::invalid_argument When the engine does not accept params.
 */
void check_submit_params(
    const submit_params& params,
    const engine_shape& shape,
    std::size_t vocab_size,
    std::span<const std::vector<block_descriptor>> shard_descriptors
) {
    if (params.tokens.empty()) {
        throw std::invalid_argument("a request needs at least one token");
    }
    for (const std::int64_t token : params.tokens) {
        if (token < 0 || static_cast<std::uint64_t>(token) >= vocab_size) {
            throw std::invalid_argument("a token of the request is outside the vocabulary of the model");
        }
    }
    const eviction_policy& policy = params.eviction;
    if (policy.cycle_tokens == 0 || policy.cycle_tokens % shape.page_size != 0) {
        throw std::invalid_argument("cycle_tokens must be a positive multiple of the page size");
    }
    if (policy.mass_tokens.has_value() && (*policy.mass_tokens < 1 || *policy.mass_tokens > policy.cycle_tokens)) {
        throw std::invalid_argument("mass_tokens must be at least 1 and at most cycle_tokens");
    }
    if (policy.n_working < policy.cycle_tokens) {
        throw std::invalid_argument("n_working must be at least cycle_tokens");
    }
    for (const std::vector<block_descriptor>& descriptors : shard_descriptors) {
        for (const block_descriptor& descriptor : descriptors) {
            const auto* window = std::get_if<sliding_window_block_descriptor>(&descriptor);
            if (window != nullptr && policy.n_working < window->window_size) {
                throw std::invalid_argument("n_working must be at least the window of every sliding window layer");
            }
        }
    }
    if (!(policy.eviction_threshold >= 0.0 && policy.eviction_threshold <= 1.0)) {
        throw std::invalid_argument("eviction_threshold must be at least 0 and at most 1");
    }
    if (!(policy.attention_mass_decay > 0.0 && policy.attention_mass_decay <= 1.0)) {
        throw std::invalid_argument("attention_mass_decay must be above 0 and at most 1");
    }
    assert(policy.max_context_capacity >= 0);
    const auto capacity = static_cast<std::uint64_t>(policy.max_context_capacity);
    if (capacity > shape.max_context_window) {
        throw std::invalid_argument("max_context_capacity must be at most the context window of the engine");
    }
    if (capacity > 0 &&
        (capacity < policy.n_sink || capacity - policy.n_sink < policy.n_working ||
         capacity - policy.n_sink - policy.n_working < policy.cycle_tokens)) {
        throw std::invalid_argument(
            "max_context_capacity must be 0 or at least n_sink plus n_working plus cycle_tokens"
        );
    }
    if (!params.initial_digest.has_value() && capacity == 0 && params.tokens.size() >= shape.max_context_window) {
        throw std::invalid_argument("the tokens of the request do not fit the context window of the engine");
    }
}

/*!
 * @return The number of query heads that the ranks before rank have for the kv layout layout_id, and the number
 * that all ranks have together.
 */
std::pair<std::size_t, std::size_t> query_head_range(
    std::span<const std::vector<block_descriptor>> shard_descriptors,
    std::size_t rank,
    std::uint32_t layout_id
) {
    std::size_t offset = 0;
    std::size_t total = 0;
    for (std::size_t other_rank = 0; other_rank < shard_descriptors.size(); other_rank++) {
        for (const block_descriptor& descriptor : shard_descriptors[other_rank]) {
            const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
            if (kv == nullptr || kv->layout_id != layout_id) {
                continue;
            }
            if (other_rank < rank) {
                offset += kv->query_heads;
            }
            total += kv->query_heads;
        }
    }
    return {offset, total};
}

/*!
 * @return The columns [offset, offset + query_heads) of each row of values, which has rows of row_size entries.
 */
template <typename value_type>
std::vector<value_type>
take_columns(std::span<const value_type> values, std::size_t row_size, std::size_t offset, std::size_t query_heads) {
    std::vector<value_type> columns;
    for (std::size_t row_start = 0; row_start < values.size(); row_start += row_size) {
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(row_start + offset);
        columns.insert(columns.end(), first, first + static_cast<std::ptrdiff_t>(query_heads));
    }
    return columns;
}

/*!
 * @return Each of the rows of left followed by the same row of right, where left has rows of left_size entries and
 * right has rows of right_size entries.
 */
template <typename value_type>
std::vector<value_type> append_columns(
    std::span<const value_type> left,
    std::size_t left_size,
    std::span<const value_type> right,
    std::size_t right_size,
    std::size_t rows
) {
    std::vector<value_type> joined;
    for (std::size_t row = 0; row < rows; row++) {
        joined.insert(joined.end(), left.begin() + row * left_size, left.begin() + (row + 1) * left_size);
        joined.insert(joined.end(), right.begin() + row * right_size, right.begin() + (row + 1) * right_size);
    }
    return joined;
}

/*!
 * @return The state of each shard for a request without a stored state.
 */
std::vector<state_record> make_empty_states(std::span<const std::vector<block_descriptor>> shard_descriptors) {
    std::vector<state_record> states;
    for (const std::vector<block_descriptor>& descriptors : shard_descriptors) {
        state_record& state = states.emplace_back(
            state_record{.token_count = 0, .rope_position = 0, .tail_tokens = {}, .layout_states = {}}
        );
        for (const block_descriptor& descriptor : descriptors) {
            state.layout_states.push_back(
                layout_state{
                    .layout_id = descriptor_layout_id(descriptor),
                    .page_digests = {},
                    .rope_positions = {},
                    .eviction = std::nullopt,
                }
            );
        }
    }
    return states;
}

/*!
 * @return The descriptor of the layout layout_id on the first shard that has the layout, or null when no shard has
 * it.
 */
const block_descriptor*
find_descriptor(std::span<const std::vector<block_descriptor>> shard_descriptors, std::uint32_t layout_id) {
    for (const std::vector<block_descriptor>& descriptors : shard_descriptors) {
        for (const block_descriptor& descriptor : descriptors) {
            if (descriptor_layout_id(descriptor) == layout_id) {
                return &descriptor;
            }
        }
    }
    return nullptr;
}

/*!
 * @brief Checks a decoded stored state against everything that shard::add_request, shard::start_request and
 * block_manager::add_request require of the state.
 *
 * @param state_page_digests The digests of the pages of the history up to the page that the state ends at, as far
 * as the scheduler knows them, the last one being the digest of the state.
 * @pre record.token_count is a multiple of shape.page_size, and record has fewer tail tokens than shape.page_size.
 * @return Whether the shards can start a request with policy from record.
 */
bool fits_shards(
    const state_record& record,
    std::span<const std::vector<block_descriptor>> shard_descriptors,
    const engine_shape& shape,
    const eviction_policy& policy,
    std::span<const digest> state_page_digests
) {
    assert(!state_page_digests.empty());
    const std::size_t page_size = shape.page_size;
    const bool measures_mass = policy.eviction_threshold > 0.0;
    if (record.rope_position < 0 || static_cast<std::uint64_t>(record.rope_position) >= shape.max_context_window) {
        return false;
    }
    const auto rope_position = static_cast<std::uint64_t>(record.rope_position);
    if (!record.tail_tokens.empty() && !measures_mass) {
        return false;
    }
    for (const std::vector<block_descriptor>& descriptors : shard_descriptors) {
        for (const block_descriptor& descriptor : descriptors) {
            if (std::ranges::count(record.layout_states, descriptor_layout_id(descriptor), &layout_state::layout_id) !=
                1) {
                return false;
            }
        }
    }
    const std::size_t tail_blocks = record.tail_tokens.empty() ? 0 : 1;
    for (const layout_state& layout : record.layout_states) {
        const block_descriptor* descriptor = find_descriptor(shard_descriptors, layout.layout_id);
        if (descriptor == nullptr) {
            return false;
        }
        const std::size_t pages = layout.page_digests.size();
        if (pages > layout_block_capacity(*descriptor, shape)) {
            return false;
        }
        std::vector<digest> sorted_digests = layout.page_digests;
        std::ranges::sort(sorted_digests, [](const digest& a, const digest& b) {
            return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
        });
        if (std::ranges::adjacent_find(sorted_digests) != sorted_digests.end()) {
            return false;
        }
        const auto* kv = std::get_if<kv_block_descriptor>(descriptor);
        if (layout.eviction.has_value() != (kv != nullptr && measures_mass)) {
            return false;
        }
        if (std::holds_alternative<recurrent_state_block_descriptor>(*descriptor)) {
            if (pages > 1 || !layout.rope_positions.empty() ||
                (pages == 1 && layout.page_digests[0] != state_page_digests.back())) {
                return false;
            }
            continue;
        }
        if (layout.rope_positions.size() != pages) {
            return false;
        }
        for (std::size_t i = 0; i < pages; i++) {
            const std::int32_t position = layout.rope_positions[i];
            if (position < 0 || static_cast<std::uint64_t>(position) >= rope_position ||
                (i > 0 && position <= layout.rope_positions[i - 1])) {
                return false;
            }
        }
        if (std::holds_alternative<sliding_window_block_descriptor>(*descriptor)) {
            if (pages > record.token_count / page_size) {
                return false;
            }
            const std::size_t known_pages = std::min(pages, state_page_digests.size());
            if (!std::ranges::equal(
                    std::span(layout.page_digests).last(known_pages),
                    state_page_digests.last(known_pages)
                )) {
                return false;
            }
        } else if (pages * page_size > rope_position) {
            return false;
        }
        if (kv != nullptr && layout.eviction.has_value()) {
            const eviction_state& eviction = *layout.eviction;
            const auto [offset, total] = query_head_range(shard_descriptors, 0, layout.layout_id);
            const std::size_t blocks = pages + tail_blocks;
            if (eviction.mass_norms.size() != blocks || eviction.mass_sums.size() != blocks * total ||
                eviction.density_means.size() != total || eviction.density_m2s.size() != total) {
                return false;
            }
        }
    }
    return true;
}

/*!
 * @brief Splits a stored state into the state of each shard, in the form of add_request_params::state.
 * @pre fits_shards is true for the record.
 */
std::vector<state_record>
split_state_record(const state_record& record, std::span<const std::vector<block_descriptor>> shard_descriptors) {
    std::vector<state_record> states;
    for (std::size_t rank = 0; rank < shard_descriptors.size(); rank++) {
        state_record& state = states.emplace_back(
            state_record{
                .token_count = record.token_count,
                .rope_position = record.rope_position,
                .tail_tokens = record.tail_tokens,
                .layout_states = {},
            }
        );
        for (const block_descriptor& descriptor : shard_descriptors[rank]) {
            const std::uint32_t layout_id = descriptor_layout_id(descriptor);
            const auto found = std::ranges::find(record.layout_states, layout_id, &layout_state::layout_id);
            assert(found != record.layout_states.end());
            layout_state& layout = state.layout_states.emplace_back(*found);
            const auto* kv = std::get_if<kv_block_descriptor>(&descriptor);
            if (kv == nullptr || !layout.eviction.has_value()) {
                continue;
            }
            eviction_state& eviction = *layout.eviction;
            const auto [offset, total] = query_head_range(shard_descriptors, rank, layout_id);
            eviction.mass_sums = take_columns<float>(eviction.mass_sums, total, offset, kv->query_heads);
            eviction.density_means = take_columns<double>(eviction.density_means, total, offset, kv->query_heads);
            eviction.density_m2s = take_columns<double>(eviction.density_m2s, total, offset, kv->query_heads);
        }
    }
    return states;
}

/*!
 * @brief Joins the states of the shards into one record, which names each layout once. An eviction state has the
 * query heads of every shard with the layout in the order of the shards, and its other fields from the first such
 * shard.
 * @pre The states are in the order of the shards, in the form of add_request_params::state.
 */
state_record join_state_records(std::span<const state_record> states) {
    assert(!states.empty());
    state_record record{
        .token_count = states[0].token_count,
        .rope_position = states[0].rope_position,
        .tail_tokens = states[0].tail_tokens,
        .layout_states = {},
    };
    for (const state_record& state : states) {
        for (const layout_state& layout : state.layout_states) {
            const auto found = std::ranges::find(record.layout_states, layout.layout_id, &layout_state::layout_id);
            if (found == record.layout_states.end()) {
                record.layout_states.push_back(layout);
                continue;
            }
            if (!found->eviction.has_value() || !layout.eviction.has_value()) {
                continue;
            }
            eviction_state& joined = *found->eviction;
            const eviction_state& added = *layout.eviction;
            const std::size_t joined_heads = joined.density_means.size();
            const std::size_t added_heads = added.density_means.size();
            joined.mass_sums = append_columns<float>(
                joined.mass_sums,
                joined_heads,
                added.mass_sums,
                added_heads,
                joined.mass_norms.size()
            );
            joined.density_means
                .insert(joined.density_means.end(), added.density_means.begin(), added.density_means.end());
            joined.density_m2s.insert(joined.density_m2s.end(), added.density_m2s.begin(), added.density_m2s.end());
        }
    }
    return record;
}

std::vector<block_key> record_block_keys(const state_record& record) {
    std::vector<block_key> keys;
    for (const layout_state& layout : record.layout_states) {
        for (const digest& page_digest : layout.page_digests) {
            keys.push_back(block_key{.page_digest = page_digest, .layout_id = layout.layout_id});
        }
    }
    return keys;
}

/*!
 * @brief Calls block_store::write_state with a copy of record that lives until the write completes.
 */
task<std::expected<void, block_store::block_store_io_error>> write_record_copy(
    block_store& store,
    const block_store::lease& writer,
    const digest& last_page_digest,
    std::vector<std::byte> record,
    std::span<const block_key> block_keys,
    std::stop_token cancellation
) {
    co_return co_await store
        .write_state(writer, last_page_digest, std::move(record), block_keys, std::move(cancellation));
}

template <typename call_type>
auto pass_to_every_shard(std::span<const std::unique_ptr<shard>> shards, const call_type& call) {
    std::vector<std::invoke_result_t<const call_type&, shard&>> pending;
    for (const std::unique_ptr<shard>& target : shards) {
        pending.push_back(call(*target));
    }
    return pending;
}

template <typename value_type>
task<std::vector<value_type>> wait_for_results(std::vector<external_task<value_type>> pending) {
    std::vector<value_type> results;
    for (external_task<value_type>& result : pending) {
        results.push_back(co_await std::move(result));
    }
    co_return results;
}

task<void> wait_for_completion(std::vector<external_task<void>> pending) {
    for (external_task<void>& completion : pending) {
        co_await std::move(completion);
    }
}

}  // namespace

step_params make_step_params(std::span<const request_progress> requests, const engine_shape& shape) {
    const std::uint64_t max_decode_tokens = shape.max_decode_tokens;
    const std::uint64_t max_unfinished_input_tokens = std::max(shape.max_decode_tokens, shape.max_prefill_tokens);
    std::uint64_t prefill_budget = shape.max_prefill_tokens;
    step_params decoding{.request_slots = {}, .input_token_counts = {}};
    step_params prefilling{.request_slots = {}, .input_token_counts = {}};
    for (const request_progress& request : requests) {
        const std::uint64_t bound = request.history_position_bound;
        const std::uint64_t cycle_end = next_cycle_end(bound, request.cycle_tokens);
        const bool near_cycle_end = bound + max_decode_tokens >= cycle_end;
        if (request.unfinished_step_count > 0 && (near_cycle_end || bound % request.cycle_tokens == 0)) {
            continue;
        }
        if (request.rope_position_bound >= shape.max_context_window ||
            request.unfinished_input_token_count >= max_unfinished_input_tokens) {
            continue;
        }
        const std::uint64_t token_room = std::min(
            shape.max_context_window - request.rope_position_bound,
            max_unfinished_input_tokens - request.unfinished_input_token_count
        );
        if (bound >= request.prefill_end_position) {
            const std::uint64_t generated_tokens = bound - request.prefill_end_position + 1;
            if (generated_tokens >= request.max_generated_tokens) {
                continue;
            }
            const bool drafts = max_decode_tokens > 1 && !near_cycle_end &&
                max_decode_tokens <= request.max_generated_tokens - generated_tokens && max_decode_tokens <= token_room;
            decoding.request_slots.push_back(request.request_slot);
            decoding.input_token_counts.push_back(drafts ? static_cast<std::uint32_t>(max_decode_tokens) : 1U);
        } else {
            const std::uint64_t chunk = std::min(
                {request.prefill_end_position - bound, prefill_budget, cycle_end - bound, token_room}
            );
            if (chunk == 0) {
                continue;
            }
            prefill_budget -= chunk;
            prefilling.request_slots.push_back(request.request_slot);
            prefilling.input_token_counts.push_back(static_cast<std::uint32_t>(chunk));
        }
    }
    decoding.request_slots
        .insert(decoding.request_slots.end(), prefilling.request_slots.begin(), prefilling.request_slots.end());
    decoding.input_token_counts.insert(
        decoding.input_token_counts.end(),
        prefilling.input_token_counts.begin(),
        prefilling.input_token_counts.end()
    );
    return decoding;
}

scheduler::scheduler(
    std::span<const std::unique_ptr<shard>> shards,
    block_store& store,
    const engine_shape& shape,
    const digest& engine_digest,
    std::span<const std::int64_t> stop_tokens,
    std::size_t vocab_size,
    std::size_t max_unfinished_steps,
    retry_policy store_retry_policy
)
: shards(shards),
  shard_descriptors(make_shard_descriptors(shards)),
  store(store),
  shape(shape),
  engine_digest(engine_digest),
  stop_tokens(stop_tokens.begin(), stop_tokens.end()),
  vocab_size(vocab_size),
  store_retry_policy(store_retry_policy),
  requests(),
  waiting_requests(),
  request_slots(shape.max_running_requests),
  next_request_id(0),
  next_start_number(0),
  slot_release_count(0),
  step_permits(max_unfinished_steps),
  unfinished_steps(),
  next_step_number(0),
  change(),
  unfinished_served_step_count(0),
  runs_steps(false),
  rotation_start(0),
  loop(),
  thread() {
    assert(!shards.empty());
    assert(max_unfinished_steps >= 1);
    this->thread = std::thread([this] {
        const std::exception_ptr panic = this->loop.run();
        if (panic != nullptr) {
            std::rethrow_exception(panic);
        }
    });
}

scheduler::~scheduler() {
    this->loop.stop();
    this->thread.join();
}

void scheduler::submit(
    submit_params params,
    std::unique_ptr<request_callbacks>&& callbacks,
    std::stop_token cancellation
) {
    if (params.eviction.max_context_capacity < 0) {
        params.eviction.max_context_capacity = static_cast<std::int64_t>(this->shape.max_context_window);
    }
    check_submit_params(params, this->shape, this->vocab_size, this->shard_descriptors);
    params.sampling.seed = sampling_seed(params.sampling.seed);
    this->loop.spawn(this->accept_request(std::move(params), std::move(callbacks), std::move(cancellation)));
}

scheduler::request_record* scheduler::find_request(std::uint64_t request_id) {
    const auto found = this->requests.find(request_id);
    return found == this->requests.end() ? nullptr : found->second.get();
}

scheduler::request_record& scheduler::slot_request(std::uint32_t request_slot) {
    assert(request_slot < this->request_slots.size() && this->request_slots[request_slot].has_value());
    request_record* request = this->find_request(*this->request_slots[request_slot]);
    assert(request != nullptr);
    return *request;
}

bool scheduler::has_running_request() const {
    return std::ranges::any_of(this->requests, [](const auto& entry) {
        return entry.second->phase == request_phase::running;
    });
}

void scheduler::notify_change() {
    if (this->change.has_value()) {
        this->change->set();
    }
}

task<void> scheduler::wait_for_change() {
    this->change.emplace();
    co_await *this->change;
}

void scheduler::ensure_step_loop() {
    if (!this->runs_steps) {
        this->runs_steps = true;
        this->loop.spawn(this->run_steps());
    }
}

std::optional<std::uint32_t> scheduler::free_request_slot() const {
    for (std::uint32_t request_slot = 0; request_slot < this->request_slots.size(); request_slot++) {
        if (!this->request_slots[request_slot].has_value()) {
            return request_slot;
        }
    }
    return std::nullopt;
}

void scheduler::serve_waiting_requests() {
    while (!this->waiting_requests.empty()) {
        request_record* request = this->find_request(this->waiting_requests.front());
        assert(request != nullptr && request->phase == request_phase::waiting);
        const std::optional<std::uint32_t> request_slot = this->free_request_slot();
        const bool slots_taken = std::ranges::any_of(this->request_slots, [](const auto& holder) {
            return holder.has_value();
        });
        const bool may_retry = !request->retry_release_count.has_value() ||
            this->slot_release_count > *request->retry_release_count || !slots_taken;
        if (!may_retry || !request_slot.has_value()) {
            return;
        }
        this->waiting_requests.pop_front();
        request->phase = request_phase::starting;
        request->attempt_release_count = this->slot_release_count;
        request->retry_release_count.reset();
        request->request_slot = request_slot;
        this->request_slots[*request_slot] = request->request_id;
        this->loop.spawn(this->start_request(request->request_id));
    }
}

void scheduler::release_request_slot(request_record& request) {
    assert(request.request_slot.has_value());
    this->request_slots[*request.request_slot].reset();
    request.request_slot.reset();
    request.lease.reset();
    this->slot_release_count++;
}

request_error scheduler::store_failure(const request_record& request) const {
    return request.cancellation.stop_requested() ? request_error::cancelled : request_error::store_error;
}

digest scheduler::page_digest_at(request_record& request, std::size_t token_count) {
    const std::size_t page_size = this->shape.page_size;
    assert(token_count % page_size == 0 && token_count <= request.tokens.size());
    if (token_count < request.digested_token_count) {
        request.digested_token_count = 0;
        request.digested_page_digest = request.initial_digest.value_or(request.root_digest);
    }
    const std::vector<digest> page_digests = make_page_digests(
        request.digested_page_digest,
        std::span(request.tokens).subspan(request.digested_token_count, token_count - request.digested_token_count),
        page_size
    );
    if (!page_digests.empty()) {
        request.digested_page_digest = page_digests.back();
    }
    request.digested_token_count = token_count;
    return request.digested_page_digest;
}

request_end scheduler::make_request_end(request_record& request) {
    const std::size_t page_size = this->shape.page_size;
    const std::size_t computed_token_count = request.history_position - request.history_offset;
    assert(computed_token_count <= request.tokens.size());
    const std::size_t page_end = computed_token_count / page_size * page_size;
    return request_end{
        .last_page_digest = this->page_digest_at(request, page_end),
        .tail_token_count = request.tokens.size() - page_end,
    };
}

std::vector<request_progress> scheduler::make_progress() const {
    std::vector<request_progress> progress;
    const auto slot_count = static_cast<std::uint32_t>(this->request_slots.size());
    for (std::uint32_t i = 0; i < slot_count; i++) {
        const std::uint32_t request_slot = (this->rotation_start + i) % slot_count;
        if (!this->request_slots[request_slot].has_value()) {
            continue;
        }
        const request_record& request = *this->requests.at(*this->request_slots[request_slot]);
        if (request.phase != request_phase::running || request.stores_blocks || request.cancellation.stop_requested()) {
            continue;
        }
        progress.push_back(
            request_progress{
                .request_slot = request_slot,
                .history_position_bound = request.history_position + request.unfinished_input_token_count,
                .rope_position_bound = request.rope_position + request.unfinished_input_token_count,
                .prefill_end_position = request.prefill_end_position,
                .max_generated_tokens = request.start_max_generated_tokens,
                .cycle_tokens = request.eviction.cycle_tokens,
                .unfinished_step_count = request.unfinished_step_count,
                .unfinished_input_token_count = request.unfinished_input_token_count,
            }
        );
    }
    return progress;
}

void scheduler::end_request(request_record& request, std::optional<request_error> error) {
    assert(request.phase == request_phase::running);
    request.phase = request_phase::ending;
    request.error = error;
    this->loop.spawn(this->finish_request(request.request_id));
    this->notify_change();
}

void scheduler::end_waiting_request(std::uint64_t request_id, request_error error) {
    request_record& request = *this->requests.at(request_id);
    assert(request.phase == request_phase::waiting && !request.request_slot.has_value());
    std::erase(this->waiting_requests, request_id);
    request.statistics.total_token_count = request.tokens.size();
    request.callbacks->on_end(std::unexpected(error), request.statistics);
    this->requests.erase(request_id);
    this->serve_waiting_requests();
}

void scheduler::end_starting_request(request_record& request, request_error error) {
    assert(request.phase == request_phase::starting);
    const std::uint64_t request_id = request.request_id;
    this->release_request_slot(request);
    request.statistics.total_token_count = request.tokens.size();
    request.callbacks->on_end(
        std::unexpected(request.cancellation.stop_requested() ? request_error::cancelled : error),
        request.statistics
    );
    this->requests.erase(request_id);
    this->serve_waiting_requests();
    this->notify_change();
}

void scheduler::preempt_latest_request() {
    const bool starts_requests = std::ranges::any_of(this->requests, [](const auto& entry) {
        return entry.second->phase == request_phase::starting;
    });
    if (starts_requests) {
        return;
    }
    request_record* latest = nullptr;
    for (const auto& [request_id, request] : this->requests) {
        if (request->phase != request_phase::running || request->cancellation.stop_requested()) {
            continue;
        }
        if (latest == nullptr || request->start_number > latest->start_number) {
            latest = request.get();
        }
    }
    if (latest == nullptr) {
        return;
    }
    const std::uint64_t latest_id = latest->request_id;
    const bool other_slot_holders = std::ranges::any_of(this->request_slots, [latest_id](const auto& holder) {
        return holder.has_value() && *holder != latest_id;
    });
    if (!other_slot_holders) {
        this->end_request(*latest, request_error::oom);
        return;
    }
    latest->phase = request_phase::preempting;
    latest->attempt_release_count = this->slot_release_count;
    this->loop.spawn(this->preempt_request(latest_id));
}

task<void> scheduler::accept_request(
    submit_params params,
    std::unique_ptr<request_callbacks> callbacks,
    std::stop_token cancellation
) {
    const std::uint64_t request_id = this->next_request_id++;
    const digest root_digest = make_root_digest(this->engine_digest, params.eviction);
    const std::size_t submitted_token_count = params.tokens.size();
    const auto unlimited_generated_tokens = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    const std::uint64_t max_generated_tokens = std::clamp<std::uint64_t>(
        params.max_tokens.value_or(unlimited_generated_tokens),
        1,
        unlimited_generated_tokens
    );
    auto request = std::unique_ptr<request_record>(new request_record{
        .request_id = request_id,
        .initial_digest = params.initial_digest,
        .root_digest = root_digest,
        .tokens = std::move(params.tokens),
        .submitted_token_count = submitted_token_count,
        .sampling = params.sampling,
        .eviction = params.eviction,
        .max_generated_tokens = max_generated_tokens,
        .generated_token_count = 0,
        .delivers_tokens = !params.max_tokens.has_value() || *params.max_tokens > 0,
        .callbacks = std::move(callbacks),
        .cancellation = std::stop_source(),
        .caller_cancellation = std::nullopt,
        .phase = request_phase::waiting,
        .error = std::nullopt,
        .attempt_release_count = 0,
        .retry_release_count = std::nullopt,
        .request_slot = std::nullopt,
        .lease = std::nullopt,
        .start_number = 0,
        .history_offset = 0,
        .history_position = 0,
        .rope_position = 0,
        .prefill_end_position = 0,
        .start_max_generated_tokens = 0,
        .unfinished_step_count = 0,
        .unfinished_input_token_count = 0,
        .last_step_number = std::nullopt,
        .stores_blocks = false,
        .state_store = std::nullopt,
        .digested_token_count = 0,
        .digested_page_digest = params.initial_digest.value_or(root_digest),
        .recomputed_token_end = 0,
        .started = false,
        .statistics = request_statistics{
            .total_token_count = submitted_token_count,
            .cached_token_count = 0,
            .hot_token_count = 0,
            .drafted_token_count = 0,
            .accepted_draft_count = 0,
            .step_duration = std::chrono::steady_clock::duration::zero(),
            .preemption_count = 0,
            .recomputed_token_count = 0,
        },
    });
    request_record& accepted = *request;
    this->requests.emplace(request_id, std::move(request));
    this->waiting_requests.push_back(request_id);
    accepted.caller_cancellation.emplace(
        cancellation,
        std::function<void()>([this, request_id, source = accepted.cancellation]() mutable {
            source.request_stop();
            this->loop.spawn(this->cancel_request(request_id));
        })
    );
    this->serve_waiting_requests();
    co_return;
}

task<void> scheduler::cancel_request(std::uint64_t request_id) {
    request_record* request = this->find_request(request_id);
    if (request == nullptr) {
        co_return;
    }
    if (request->phase == request_phase::waiting) {
        this->end_waiting_request(request_id, request_error::cancelled);
    } else if (request->phase == request_phase::running) {
        this->end_request(*request, request_error::cancelled);
    }
}

task<std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, request_error>>
scheduler::find_state(request_record& request, std::span<const digest> page_digests) {
    std::expected<
        std::optional<std::pair<std::size_t, std::vector<std::byte>>>,
        retry_error<block_store::block_store_io_error>>
        found = co_await retry(
            this->store_retry_policy,
            request.cancellation.get_token(),
            [this, &request, page_digests](std::stop_token attempt_cancellation) {
                return this->store.find_state(*request.lease, page_digests, std::move(attempt_cancellation));
            }
        );
    if (!found.has_value()) {
        co_return std::unexpected(this->store_failure(request));
    }
    co_return std::move(*found);
}

task<std::expected<std::optional<scheduler::start_state_type>, request_error>>
scheduler::find_start_state(request_record& request) {
    const std::size_t page_size = this->shape.page_size;
    const std::span<const std::int64_t> tokens(request.tokens);
    const digest chain_start = request.initial_digest.value_or(request.root_digest);
    std::vector<digest> page_digests;
    if (request.initial_digest.has_value()) {
        page_digests.push_back(*request.initial_digest);
    }
    const std::vector<digest> token_page_digests = make_page_digests(
        chain_start,
        tokens.first(tokens.size() - 1),
        page_size
    );
    page_digests.insert(page_digests.end(), token_page_digests.begin(), token_page_digests.end());
    const std::size_t first_page_end = request.initial_digest.has_value() ? 0 : page_size;

    while (!page_digests.empty()) {
        std::expected<std::optional<std::pair<std::size_t, std::vector<std::byte>>>, request_error>
            found = co_await this->find_state(request, page_digests);
        if (!found.has_value()) {
            co_return std::unexpected(found.error());
        }
        if (!found->has_value()) {
            break;
        }
        const auto& [state_page, record_bytes] = **found;
        assert(state_page < page_digests.size());
        std::expected<state_record, state_decode_error> decoded = decode_state_record(record_bytes);
        if (!decoded.has_value() || decoded->token_count % page_size != 0 || decoded->tail_tokens.size() >= page_size) {
            co_return std::unexpected(request_error::invalid_state);
        }
        const std::size_t covered_token_count = first_page_end + state_page * page_size;
        if (decoded->token_count < covered_token_count ||
            (!request.initial_digest.has_value() && decoded->token_count != covered_token_count) ||
            !fits_shards(
                *decoded,
                this->shard_descriptors,
                this->shape,
                request.eviction,
                std::span<const digest>(page_digests).first(state_page + 1)
            )) {
            co_return std::unexpected(request_error::invalid_state);
        }
        const std::span<const std::int64_t> tokens_after = tokens.subspan(covered_token_count);
        if (std::ranges::starts_with(tokens_after, decoded->tail_tokens)) {
            const digest state_digest = page_digests[state_page];
            co_return start_state_type(std::move(*decoded), covered_token_count, state_digest);
        }
        page_digests.resize(state_page);
    }
    if (request.initial_digest.has_value()) {
        co_return std::unexpected(request_error::missing_state);
    }
    co_return std::nullopt;
}

task<void> scheduler::remove_from_shards(std::uint32_t request_slot, std::vector<bool> holding_shards) {
    std::vector<external_task<void>> removals;
    for (std::size_t rank = 0; rank < this->shards.size(); rank++) {
        if (holding_shards[rank]) {
            shard& target = *this->shards[rank];
            removals.push_back(run_on(target.loop(), target.remove_request(request_slot)));
        }
    }
    co_await wait_for_completion(std::move(removals));
}

task<void> scheduler::start_request(std::uint64_t request_id) {
    using add_result_type = std::expected<
        std::vector<std::uint32_t>,
        std::variant<block_manager::allocation_error, block_store::block_store_io_error>>;
    const std::size_t page_size = this->shape.page_size;
    request_record& request = *this->requests.at(request_id);
    assert(request.phase == request_phase::starting && request.request_slot.has_value());
    const std::uint32_t request_slot = *request.request_slot;
    request.lease.emplace(this->store.open_lease());

    std::expected<std::optional<start_state_type>, request_error> found = co_await this->find_start_state(request);
    if (!found.has_value()) {
        this->end_starting_request(request, found.error());
        co_return;
    }
    const bool has_state = found->has_value();
    state_record state = has_state
        ? std::move(std::get<0>(**found))
        : state_record{.token_count = 0, .rope_position = 0, .tail_tokens = {}, .layout_states = {}};
    const std::size_t covered_token_count = has_state ? std::get<1>(**found) : 0;
    const digest last_page_digest = has_state ? std::get<2>(**found) : request.root_digest;
    const std::span<const std::int64_t> tokens_after = std::span<const std::int64_t>(request.tokens)
                                                           .subspan(covered_token_count);

    if (!request.started && request.initial_digest.has_value() && request.eviction.max_context_capacity == 0 &&
        static_cast<std::uint64_t>(state.rope_position) + tokens_after.size() >= this->shape.max_context_window) {
        this->end_starting_request(request, request_error::context_exceeded);
        co_return;
    }
    std::vector<state_record> shard_states = has_state ? split_state_record(state, this->shard_descriptors)
                                                       : make_empty_states(this->shard_descriptors);

    const std::uint64_t start_max_generated_tokens = request.max_generated_tokens - request.generated_token_count;
    std::vector<external_task<add_result_type>> pending_adds;
    for (std::size_t rank = 0; rank < this->shards.size(); rank++) {
        shard& target = *this->shards[rank];
        pending_adds.push_back(run_on(
            target.loop(),
            target.add_request(
                request_slot,
                add_request_params{
                    .tokens = std::vector<std::int64_t>(tokens_after.begin(), tokens_after.end()),
                    .sampling = request.sampling,
                    .max_generated_tokens = start_max_generated_tokens,
                    .eviction = request.eviction,
                    .last_page_digest = last_page_digest,
                    .state = std::move(shard_states[rank]),
                },
                *request.lease,
                request.cancellation.get_token()
            )
        ));
    }
    const std::vector<add_result_type> added = co_await wait_for_results(std::move(pending_adds));

    std::vector<bool> holding_shards;
    bool store_failed = false;
    bool allocation_failed = false;
    for (const add_result_type& result : added) {
        holding_shards.push_back(result.has_value());
        if (!result.has_value()) {
            store_failed = store_failed || std::holds_alternative<block_store::block_store_io_error>(result.error());
            allocation_failed = allocation_failed ||
                std::holds_alternative<block_manager::allocation_error>(result.error());
        }
    }
    if (request.cancellation.stop_requested() || store_failed || allocation_failed) {
        co_await this->remove_from_shards(request_slot, holding_shards);
        if (request.cancellation.stop_requested() || store_failed) {
            this->end_starting_request(request, this->store_failure(request));
            co_return;
        }
        const bool other_slot_holders = std::ranges::any_of(
            this->request_slots,
            [request_id](const std::optional<std::uint64_t>& holder) {
                return holder.has_value() && *holder != request_id;
            }
        );
        if (!other_slot_holders && this->slot_release_count == request.attempt_release_count) {
            this->end_starting_request(request, request_error::oom);
            co_return;
        }
        this->release_request_slot(request);
        request.phase = request_phase::waiting;
        request.retry_release_count = request.attempt_release_count + 1;
        this->waiting_requests.push_front(request_id);
        this->serve_waiting_requests();
        this->notify_change();
        co_return;
    }

    std::vector<std::uint32_t> hot_page_counts = *added[0];
    for (const add_result_type& result : added) {
        std::erase_if(hot_page_counts, [&result](std::uint32_t count) {
            return std::ranges::find(*result, count) == result->end();
        });
    }
    assert(!hot_page_counts.empty());
    const std::uint32_t hot_page_count = std::ranges::max(hot_page_counts);
    co_await wait_for_completion(pass_to_every_shard(this->shards, [request_slot, hot_page_count](shard& target) {
        return run_on(target.loop(), target.start_request(request_slot, hot_page_count));
    }));

    const std::uint64_t hot_token_count = std::uint64_t{hot_page_count} * page_size;
    request.history_offset = state.token_count - covered_token_count;
    request.history_position = state.token_count + hot_token_count;
    request.rope_position = static_cast<std::uint64_t>(state.rope_position) + hot_token_count;
    request.prefill_end_position = state.token_count + tokens_after.size();
    request.start_max_generated_tokens = start_max_generated_tokens;
    request.unfinished_step_count = 0;
    request.unfinished_input_token_count = 0;
    request.start_number = this->next_start_number++;
    if (!request.started) {
        request.statistics.cached_token_count = covered_token_count + hot_token_count;
        request.statistics.hot_token_count = hot_token_count;
    }
    request.started = true;
    request.phase = request_phase::running;
    if (request.cancellation.stop_requested()) {
        this->end_request(request, request_error::cancelled);
        co_return;
    }
    this->ensure_step_loop();
    this->notify_change();
}

task<void> scheduler::run_steps() {
    while (true) {
        co_await this->step_permits;
        const std::vector<request_progress> progress = this->make_progress();
        const step_params params = make_step_params(progress, this->shape);
        if (params.request_slots.empty()) {
            this->step_permits.release();
            if (!this->has_running_request() && this->unfinished_served_step_count == 0) {
                this->runs_steps = false;
                co_return;
            }
            co_await this->wait_for_change();
            continue;
        }

        const std::uint64_t step_number = this->next_step_number++;
        this->unfinished_steps.try_emplace(step_number);
        for (const std::uint32_t request_slot : params.request_slots) {
            this->slot_request(request_slot).last_step_number = step_number;
        }
        const std::vector<std::vector<std::uint32_t>> unserved = co_await wait_for_results(
            pass_to_every_shard(this->shards, [&params](shard& target) {
                return run_on(target.loop(), target.prepare(params));
            })
        );
        step_params served{.request_slots = {}, .input_token_counts = {}};
        for (std::size_t i = 0; i < params.request_slots.size(); i++) {
            const std::uint32_t request_slot = params.request_slots[i];
            const bool is_unserved = std::ranges::any_of(unserved, [request_slot](const auto& shard_unserved) {
                return std::ranges::find(shard_unserved, request_slot) != shard_unserved.end();
            });
            if (is_unserved) {
                continue;
            }
            served.request_slots.push_back(request_slot);
            served.input_token_counts.push_back(params.input_token_counts[i]);
            request_record& request = this->slot_request(request_slot);
            if (request.history_position + request.unfinished_input_token_count < request.prefill_end_position) {
                this->rotation_start = (request_slot + 1) % static_cast<std::uint32_t>(this->request_slots.size());
            }
            request.unfinished_step_count++;
            request.unfinished_input_token_count += params.input_token_counts[i];
        }
        const bool other_steps_unfinished = this->unfinished_served_step_count > 0;
        if (!served.request_slots.empty()) {
            this->unfinished_served_step_count++;
        }

        const std::chrono::steady_clock::time_point step_start = std::chrono::steady_clock::now();
        std::vector<external_task<step_output>> outputs = pass_to_every_shard(this->shards, [&served](shard& target) {
            return run_on(target.loop(), target.step(served));
        });
        this->loop.spawn(this->apply_step(step_number, served, step_start, std::move(outputs)));

        if (served.request_slots.empty()) {
            const bool removes_requests = std::ranges::any_of(this->requests, [](const auto& entry) {
                const request_record& request = *entry.second;
                return request.phase == request_phase::ending || request.phase == request_phase::preempting ||
                    (request.phase == request_phase::running && request.cancellation.stop_requested());
            });
            if (!other_steps_unfinished && !removes_requests && this->has_running_request()) {
                this->preempt_latest_request();
            }
            co_await this->wait_for_change();
        }
    }
}

task<void> scheduler::apply_step(
    std::uint64_t step_number,
    step_params params,
    std::chrono::steady_clock::time_point step_start,
    std::vector<external_task<step_output>> outputs
) {
    const std::vector<step_output> results = co_await wait_for_results(std::move(outputs));
    if (step_number > 0) {
        const auto previous = this->unfinished_steps.find(step_number - 1);
        if (previous != this->unfinished_steps.end()) {
            co_await previous->second;
        }
    }
    const std::chrono::steady_clock::duration step_duration = std::chrono::steady_clock::now() - step_start;
    for (std::size_t i = 0; i < params.request_slots.size(); i++) {
        this->apply_request_output(
            this->slot_request(params.request_slots[i]),
            params.input_token_counts[i],
            results[0].generated_tokens[i],
            step_duration
        );
    }
    const auto applied = this->unfinished_steps.find(step_number);
    assert(applied != this->unfinished_steps.end());
    applied->second.set();
    this->unfinished_steps.erase(applied);
    this->step_permits.release();
    if (!params.request_slots.empty()) {
        this->unfinished_served_step_count--;
        this->notify_change();
    }
}

void scheduler::apply_request_output(
    request_record& request,
    std::uint32_t input_token_count,
    std::span<const std::int64_t> generated_tokens,
    std::chrono::steady_clock::duration step_duration
) {
    assert(request.unfinished_step_count > 0 && request.unfinished_input_token_count >= input_token_count);
    request.unfinished_step_count--;
    request.unfinished_input_token_count -= input_token_count;
    if (request.phase != request_phase::running || request.cancellation.stop_requested()) {
        return;
    }
    const bool decodes = request.history_position >= request.prefill_end_position;
    const std::uint64_t kept_token_count = decodes ? generated_tokens.size() : input_token_count;
    const std::uint64_t token_position = request.history_position - request.history_offset;
    if (token_position < request.recomputed_token_end) {
        request.statistics.recomputed_token_count += std::min<std::uint64_t>(
            kept_token_count,
            request.recomputed_token_end - token_position
        );
    }
    request.history_position += kept_token_count;
    request.rope_position += kept_token_count;

    const auto is_stop_token = [this](std::int64_t token) {
        return std::ranges::find(this->stop_tokens, token) != this->stop_tokens.end();
    };
    assert(
        generated_tokens.empty() ||
        std::ranges::none_of(generated_tokens.first(generated_tokens.size() - 1), is_stop_token)
    );
    const bool stopped = !generated_tokens.empty() && is_stop_token(generated_tokens.back());
    request.generated_token_count += generated_tokens.size();
    const std::span<const std::int64_t> delivered_tokens = request.delivers_tokens ? generated_tokens
                                                                                   : std::span<const std::int64_t>();
    request.tokens.insert(request.tokens.end(), delivered_tokens.begin(), delivered_tokens.end());

    const bool drafted = decodes && input_token_count > 1;
    const step_statistics statistics{
        .computed_token_count = kept_token_count,
        .drafted_token_count = drafted ? input_token_count - 1U : 0U,
        .accepted_draft_count = drafted ? generated_tokens.size() - 1 : 0,
        .step_duration = step_duration,
    };
    request.statistics.drafted_token_count += statistics.drafted_token_count;
    request.statistics.accepted_draft_count += statistics.accepted_draft_count;
    request.statistics.step_duration += step_duration;
    request.callbacks->on_step(delivered_tokens, statistics);

    if (stopped || request.generated_token_count >= request.max_generated_tokens) {
        this->end_request(request, std::nullopt);
        return;
    }
    if (request.history_position % request.eviction.cycle_tokens == 0) {
        assert(request.unfinished_step_count == 0);
        request.stores_blocks = true;
        std::optional<shared_task<void>> previous_store = request.state_store;
        request.state_store = this->loop.spawn(
            this->store_cycle_end_state(request.request_id, std::move(previous_store))
        );
        return;
    }
    if (request.rope_position >= this->shape.max_context_window) {
        this->end_request(request, std::nullopt);
    }
}

task<void> scheduler::wait_for_request_steps(request_record& request) {
    if (!request.last_step_number.has_value()) {
        co_return;
    }
    const auto unfinished = this->unfinished_steps.find(*request.last_step_number);
    if (unfinished != this->unfinished_steps.end()) {
        co_await unfinished->second;
    }
}

task<std::expected<std::optional<std::vector<state_record>>, request_error>>
scheduler::store_blocks_on_shards(request_record& request) {
    const std::uint32_t request_slot = *request.request_slot;
    std::vector<store_result_type> results = co_await wait_for_results(
        pass_to_every_shard(this->shards, [request_slot](shard& target) {
            return run_on(target.loop(), target.store_blocks(request_slot));
        })
    );
    std::vector<state_record> states;
    for (store_result_type& result : results) {
        if (!result.has_value()) {
            co_return std::unexpected(this->store_failure(request));
        }
        if (result->has_value()) {
            states.push_back(std::move(**result));
        }
    }
    if (states.empty()) {
        co_return std::nullopt;
    }
    assert(states.size() == this->shards.size());
    co_return std::optional<std::vector<state_record>>(std::move(states));
}

task<std::optional<request_error>>
scheduler::write_state(request_record& request, std::span<const state_record> states) {
    const state_record record = join_state_records(states);
    const std::vector<std::byte> bytes = encode_state_record(record);
    const std::vector<block_key> block_keys = record_block_keys(record);
    const digest last_page_digest = this->page_digest_at(request, record.token_count - request.history_offset);
    std::expected<void, retry_error<block_store::block_store_io_error>> written = co_await retry(
        this->store_retry_policy,
        request.cancellation.get_token(),
        [this, &request, &bytes, &block_keys, &last_page_digest](std::stop_token attempt_cancellation) {
            return write_record_copy(
                this->store,
                *request.lease,
                last_page_digest,
                bytes,
                block_keys,
                std::move(attempt_cancellation)
            );
        }
    );
    if (!written.has_value()) {
        co_return this->store_failure(request);
    }
    co_return std::nullopt;
}

task<void> scheduler::store_cycle_end_state(std::uint64_t request_id, std::optional<shared_task<void>> previous_store) {
    if (previous_store.has_value()) {
        co_await *previous_store;
    }
    request_record& request = *this->requests.at(request_id);
    std::expected<std::optional<std::vector<state_record>>, request_error>
        stored = co_await this->store_blocks_on_shards(request);
    request.stores_blocks = false;
    this->notify_change();
    if (!stored.has_value()) {
        if (request.phase == request_phase::running) {
            this->end_request(request, stored.error());
        } else if (!request.error.has_value()) {
            request.error = stored.error();
        }
        co_return;
    }
    if (request.phase == request_phase::running) {
        if (stored->has_value()) {
            request.rope_position = static_cast<std::uint64_t>((**stored)[0].rope_position);
        }
        if (request.rope_position >= this->shape.max_context_window) {
            this->end_request(request, std::nullopt);
        }
    }
    if (!stored->has_value() || request.error.has_value()) {
        co_return;
    }
    const std::optional<request_error> failure = co_await this->write_state(request, **stored);
    if (!failure.has_value()) {
        co_return;
    }
    if (request.phase == request_phase::running) {
        this->end_request(request, failure);
    } else if (!request.error.has_value()) {
        request.error = failure;
    }
}

task<void> scheduler::finish_request(std::uint64_t request_id) {
    request_record& request = *this->requests.at(request_id);
    assert(request.phase == request_phase::ending);
    co_await this->wait_for_request_steps(request);
    if (request.state_store.has_value()) {
        const shared_task<void> state_store = *request.state_store;
        co_await state_store;
    }
    if (!request.error.has_value()) {
        std::expected<std::optional<std::vector<state_record>>, request_error>
            stored = co_await this->store_blocks_on_shards(request);
        if (!stored.has_value()) {
            request.error = stored.error();
        } else if (stored->has_value()) {
            request.error = co_await this->write_state(request, **stored);
        }
    }
    co_await this->remove_from_shards(*request.request_slot, std::vector<bool>(this->shards.size(), true));
    this->release_request_slot(request);

    request.statistics.total_token_count = request.tokens.size();
    if (request.error.has_value()) {
        request.callbacks->on_end(std::unexpected(*request.error), request.statistics);
    } else {
        request.callbacks->on_end(this->make_request_end(request), request.statistics);
    }
    this->requests.erase(request_id);
    this->serve_waiting_requests();
    this->notify_change();
}

task<void> scheduler::preempt_request(std::uint64_t request_id) {
    request_record& request = *this->requests.at(request_id);
    assert(request.phase == request_phase::preempting);
    co_await this->wait_for_request_steps(request);
    if (request.state_store.has_value()) {
        const shared_task<void> state_store = *request.state_store;
        co_await state_store;
    }
    co_await this->remove_from_shards(*request.request_slot, std::vector<bool>(this->shards.size(), true));
    this->release_request_slot(request);
    request.state_store.reset();
    request.last_step_number.reset();
    if (request.error.has_value() || request.cancellation.stop_requested()) {
        request.statistics.total_token_count = request.tokens.size();
        request.callbacks->on_end(
            std::unexpected(request.error.value_or(request_error::cancelled)),
            request.statistics
        );
        this->requests.erase(request_id);
        this->serve_waiting_requests();
        this->notify_change();
        co_return;
    }
    request.statistics.preemption_count++;
    request.recomputed_token_end = std::max<std::size_t>(
        request.recomputed_token_end,
        request.history_position - request.history_offset
    );
    request.phase = request_phase::waiting;
    request.retry_release_count = request.attempt_release_count + 1;
    this->waiting_requests.push_front(request_id);
    this->serve_waiting_requests();
    this->notify_change();
}

}  // namespace pulsarlm::core
