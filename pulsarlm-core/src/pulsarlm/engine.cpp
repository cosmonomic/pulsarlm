#include "pulsarlm/engine.hpp"

#include "pulsarlm/communicator.hpp"
#include "pulsarlm/core/scheduler.hpp"
#include "pulsarlm/core/shard.hpp"
#include "pulsarlm/digest.hpp"

#include <c10/cuda/CUDAGuard.h>

#include <cstddef>
#include <exception>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pulsarlm {

namespace {

/*!
 * @brief Runs body(rank) for every rank of size ranks at the same time, each on its own thread.
 * @throws The exception of the lowest rank whose body threw, once every thread ended.
 */
template <typename body_type> void run_on_every_rank(std::size_t size, const body_type& body) {
    std::vector<std::exception_ptr> exceptions(size);
    std::vector<std::thread> threads;
    for (std::size_t rank = 0; rank < size; rank++) {
        threads.emplace_back([&body, &exceptions, rank] {
            try {
                body(rank);
            } catch (...) {
                exceptions[rank] = std::current_exception();
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (const std::exception_ptr& exception : exceptions) {
        if (exception != nullptr) {
            std::rethrow_exception(exception);
        }
    }
}

void check_engine_params(const engine_params& params) {
    if (params.devices.empty()) {
        throw std::invalid_argument("the engine has no device");
    }
    for (std::size_t first = 0; first < params.devices.size(); first++) {
        for (std::size_t second = first + 1; second < params.devices.size(); second++) {
            if (params.devices[first] == params.devices[second]) {
                throw std::invalid_argument("the devices of the engine name one GPU twice");
            }
        }
    }
    if (params.shape.max_decode_tokens > params.shape.page_size) {
        throw std::invalid_argument("max_decode_tokens is larger than page_size");
    }
}

std::vector<communicator> make_communicators(std::span<const at::Device> devices) {
    if (devices.size() == 1) {
        return std::vector<communicator>(1);
    }
    return communicator::make(devices);
}

std::vector<model_module_set> make_modules(engine_params& params, std::span<const communicator> communicators) {
    const std::size_t size = params.devices.size();
    std::vector<model_module_set> modules(size);
    run_on_every_rank(size, [&params, communicators, &modules, size](std::size_t rank) {
        const c10::cuda::CUDAGuard device_guard(params.devices[rank]);
        const std::unordered_map<std::string, at::Tensor> weights = params.weight_loader(rank, size);
        modules[rank] = make_model(
            params.model_config,
            weights,
            communicator(communicators[rank]),
            params.shape.page_size,
            params.shape.max_decode_tokens,
            params.shape.max_running_requests,
            params.shape.max_context_window
        );
    });
    return modules;
}

/*!
 * @return The block descriptors of every rank, concatenated in rank order.
 * @throws std::invalid_argument When the block descriptors of a rank are not valid.
 */
std::vector<block_descriptor> make_engine_descriptors(std::span<const model_module_set> modules) {
    std::vector<block_descriptor> descriptors;
    for (const model_module_set& rank_modules : modules) {
        const std::vector<block_descriptor> rank_descriptors = block_descriptors(rank_modules);
        if (!check_block_descriptors(rank_descriptors)) {
            throw std::invalid_argument("the block descriptors of the model are not valid");
        }
        descriptors.insert(descriptors.end(), rank_descriptors.begin(), rank_descriptors.end());
    }
    return descriptors;
}

std::vector<std::unique_ptr<core::shard>> make_shards(
    const engine_params& params,
    std::vector<model_module_set>&& modules,
    std::vector<communicator>&& communicators,
    block_store& store
) {
    const std::size_t size = params.devices.size();
    std::vector<std::unique_ptr<core::shard>> shards(size);
    run_on_every_rank(size, [&params, &modules, &communicators, &store, &shards](std::size_t rank) {
        shards[rank] = std::make_unique<core::shard>(
            params.devices[rank],
            std::move(modules[rank]),
            std::move(communicators[rank]),
            params.shape,
            params.stop_tokens,
            params.block_capacity_bytes,
            store,
            params.store_retry_policy
        );
    });
    return shards;
}

}  // namespace

engine::engine(engine_params&& params)
: store(),
  shards(),
  scheduler() {
    check_engine_params(params);
    std::vector<communicator> communicators = make_communicators(params.devices);
    std::vector<model_module_set> modules = make_modules(params, communicators);
    this->store = params.block_store_factory(make_engine_descriptors(modules));
    const digest engine_digest = make_engine_digest(params.model_hash, params.shape.page_size, params.kv_dtype);
    this->shards = make_shards(params, std::move(modules), std::move(communicators), *this->store);
    this->scheduler = std::make_unique<core::scheduler>(
        this->shards,
        *this->store,
        params.shape,
        engine_digest,
        params.stop_tokens,
        vocab_size(params.model_config),
        params.max_unfinished_steps,
        params.store_retry_policy
    );
}

engine::~engine() = default;

void engine::submit(
    submit_params&& params,
    std::unique_ptr<request_callbacks>&& callbacks,
    std::stop_token cancellation
) {
    this->scheduler->submit(std::move(params), std::move(callbacks), std::move(cancellation));
}

engine_statistics engine::statistics() const {
    engine_statistics result{
        .block_caches = {},
        .block_store = {},
    };
    for (const std::unique_ptr<core::shard>& shard : this->shards) {
        std::promise<block_cache_statistics> answer;
        std::future<block_cache_statistics> answered = answer.get_future();
        shard->loop().spawn([](const core::shard& asked, std::promise<block_cache_statistics> answering) -> task<void> {
            answering.set_value(asked.statistics());
            co_return;
        }(*shard, std::move(answer)));
        result.block_caches.push_back(answered.get());
    }
    result.block_store = this->store->statistics();
    return result;
}

}  // namespace pulsarlm
