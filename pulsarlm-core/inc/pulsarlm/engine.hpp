#pragma once

#include <ATen/core/Tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

#include "pulsarlm/block_cache_statistics.hpp"
#include "pulsarlm/block_store.hpp"
#include "pulsarlm/engine_shape.hpp"
#include "pulsarlm/event_loop.hpp"
#include "pulsarlm/model.hpp"
#include "pulsarlm/request_callbacks.hpp"
#include "pulsarlm/submit_params.hpp"

namespace pulsarlm {

namespace core {
class scheduler;
class shard;
}  // namespace core

/*!
 * @brief The parameters of the constructor of engine.
 */
struct engine_params {
    any_model_config model_config;
    /*!
     * @brief Returns the weights of one rank, with the names of Hugging Face, on the device of that rank. For more
     * than one rank, the weights are the slices of the rank. The engine calls the loader once for every rank, each
     * call on its own thread, and the calls run at the same time.
     */
    std::move_only_function<std::unordered_map<std::string, at::Tensor>(std::size_t rank, std::size_t size)>
        weight_loader;
    /*!
     * @brief The GPU of every rank, in the order of the ranks.
     */
    std::vector<at::Device> devices;
    /*!
     * @brief Makes the block store of the engine, which accepts addresses on a GPU. The engine calls the factory
     * once, with the block descriptors of every GPU.
     */
    std::move_only_function<std::unique_ptr<block_store>(std::span<const block_descriptor> descriptors)>
        block_store_factory;
    /*!
     * @brief The hash of the files of the model, which is part of the digest of the engine.
     */
    std::string model_hash;
    /*!
     * @brief The dtype of the keys and values in the blocks, which is the dtype of the weights.
     */
    at::ScalarType kv_dtype;
    engine_shape shape;
    /*!
     * @brief The tokens that end a request when the request generates one of them.
     */
    std::vector<std::int64_t> stop_tokens;
    /*!
     * @brief The largest amount of device memory that all blocks of one GPU together can take.
     */
    std::size_t block_capacity_bytes;
    /*!
     * @brief The largest number of steps whose output the engine has not applied, at least 1.
     */
    std::size_t max_unfinished_steps;
    /*!
     * @brief The retry policy of every call of the block store.
     */
    retry_policy store_retry_policy;
};

/*!
 * @brief The counters and sizes of the parts of an engine.
 */
struct engine_statistics {
    /*!
     * @brief The statistics of the block cache of every GPU, in the order of the ranks.
     */
    std::vector<block_cache_statistics> block_caches;
    pulsarlm::block_store::statistics_type block_store;
};

/*!
 * @brief Runs requests on the model of one checkpoint, on one GPU or on several GPUs of one node.
 */
class engine {
  public:
    /*!
     * @brief Loads the weights, builds the model on every GPU, makes the block store, and captures the step graphs.
     * Returns when the engine can take requests.
     *
     * An exception of params.weight_loader or of params.block_store_factory leaves the constructor unchanged.
     *
     * @pre params.weight_loader and params.block_store_factory are not empty, and params.block_store_factory returns
     * a store.
     * @pre params.max_unfinished_steps is at least 1.
     * @throws std::invalid_argument When params.devices is empty or names a GPU twice, when
     * params.shape.max_decode_tokens is larger than params.shape.page_size, or when the block descriptors of the
     * model are not valid.
     * @throws std::runtime_error When the driver cannot reserve the block memory or the capture of a graph fails.
     */
    explicit engine(engine_params&& params);
    engine(const engine&) = delete;
    engine& operator=(const engine&) = delete;

    /*!
     * @pre No request is waiting or running.
     */
    ~engine();

    /*!
     * @brief Adds a request. The request waits while shape.max_running_requests requests are running, and the
     * waiting requests start in the order of their calls of submit. Every thread can call the function.
     *
     * The engine accepts params when tokens is not empty, every token is at least 0 and less than the number of
     * tokens of the model, eviction is a policy that the engine accepts after a negative max_context_capacity became
     * shape.max_context_window, and, for params without an initial_digest and a policy without a
     * max_context_capacity, tokens has fewer than shape.max_context_window tokens.
     *
     * @param callbacks The output of the request. The engine calls on_end once for every request that submit
     * accepted.
     * @param cancellation Ends the request with request_error::cancelled when the caller requests a stop.
     * @throws std::invalid_argument When the engine does not accept params.
     */
    void submit(submit_params&& params, std::unique_ptr<request_callbacks>&& callbacks, std::stop_token cancellation);

    /*!
     * @brief Waits until the thread of every shard and the block store have answered. The parts of the result are not
     * of one instant.
     * @pre The calling thread is not a thread of the engine or of the block store.
     */
    engine_statistics statistics() const;

  private:
    std::unique_ptr<block_store> store;
    std::vector<std::unique_ptr<core::shard>> shards;
    std::unique_ptr<core::scheduler> scheduler;
};

}  // namespace pulsarlm
