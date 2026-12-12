#include "pulsarlm/core/request_table.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <type_traits>
#include <variant>
#include <vector>

namespace pulsarlm::core {

std::size_t layout_block_capacity(const block_descriptor& descriptor, const engine_shape& shape) {
    assert(shape.page_size >= 1);
    const std::size_t context_pages = (shape.max_context_window + shape.page_size - 1) / shape.page_size;
    return std::visit(
        [&](const auto& kind) -> std::size_t {
            using kind_type = std::decay_t<decltype(kind)>;
            if constexpr (std::is_same_v<kind_type, sliding_window_block_descriptor>) {
                const std::size_t step_tokens = std::max(shape.max_decode_tokens, shape.max_prefill_tokens);
                const std::size_t window_pages = (kind.window_size + step_tokens + shape.page_size - 1) /
                    shape.page_size;
                return std::min(context_pages, window_pages + 1);
            } else if constexpr (std::is_same_v<kind_type, recurrent_state_block_descriptor>) {
                return shape.max_decode_tokens + 2;
            } else {
                return context_pages;
            }
        },
        descriptor
    );
}

namespace {

std::uint32_t descriptor_layout_id(const block_descriptor& descriptor) {
    return std::visit([](const auto& kind) { return kind.layout_id; }, descriptor);
}

std::span<const std::uint32_t> descriptor_followed_layout_ids(const block_descriptor& descriptor) {
    return std::visit(
        [](const auto& kind) -> std::span<const std::uint32_t> {
            if constexpr (requires { kind.followed_layout_ids; }) {
                return kind.followed_layout_ids;
            } else {
                return {};
            }
        },
        descriptor
    );
}

at::Tensor make_layout_kinds(std::span<const block_descriptor> descriptors, at::Device device) {
    std::vector<std::uint8_t> kinds;
    for (const block_descriptor& descriptor : descriptors) {
        kinds.push_back(static_cast<std::uint8_t>(descriptor.index()));
    }
    return at::tensor(kinds, at::dtype(at::kByte)).to(device);
}

at::Tensor make_followed_layouts(std::span<const block_descriptor> descriptors, at::Device device) {
    const std::size_t layouts = descriptors.size();
    std::map<std::uint32_t, std::size_t> positions;
    for (std::size_t d = 0; d < layouts; d++) {
        positions.emplace(descriptor_layout_id(descriptors[d]), d);
    }
    std::vector<std::uint8_t> followed(layouts * layouts, 0);
    for (std::size_t d = 0; d < layouts; d++) {
        for (const std::uint32_t id : descriptor_followed_layout_ids(descriptors[d])) {
            followed[d * layouts + positions.at(id)] = 1;
        }
    }
    bool grown = true;
    while (grown) {
        grown = false;
        for (std::size_t d = 0; d < layouts; d++) {
            for (std::size_t e = 0; e < layouts; e++) {
                for (std::size_t f = 0; f < layouts; f++) {
                    if (followed[d * layouts + e] != 0 && followed[e * layouts + f] != 0 &&
                        followed[d * layouts + f] == 0) {
                        followed[d * layouts + f] = 1;
                        grown = true;
                    }
                }
            }
        }
    }
    const auto size = static_cast<std::int64_t>(layouts);
    return at::tensor(followed, at::dtype(at::kByte)).to(at::kBool).view({size, size}).to(device);
}

/*!
 * @return The layout ids of the kv layouts of every rank of comm, those of rank g at [g x kv layouts, (g + 1) x kv
 * layouts), in the order of the descriptors. Empty when no rank has a kv layout.
 */
std::vector<std::int64_t>
gather_kv_layout_ids(std::span<const block_descriptor> descriptors, const communicator& comm, at::Device device) {
    std::vector<std::int64_t> kv_layout_ids;
    for (const block_descriptor& descriptor : descriptors) {
        if (std::holds_alternative<kv_block_descriptor>(descriptor)) {
            kv_layout_ids.push_back(descriptor_layout_id(descriptor));
        }
    }
    if (comm.size() == 1 || kv_layout_ids.empty()) {
        return kv_layout_ids;
    }
    const at::Tensor gathered = comm.all_gather(at::tensor(kv_layout_ids, at::dtype(at::kLong)).to(device)).cpu();
    return std::vector<std::int64_t>(
        gathered.data_ptr<std::int64_t>(),
        gathered.data_ptr<std::int64_t>() + gathered.numel()
    );
}

at::Tensor make_replica_layout_indices(
    std::span<const std::int64_t> gathered_ids,
    std::int64_t kv_layouts,
    const communicator& comm,
    at::Device device
) {
    const auto ranks = static_cast<std::int64_t>(comm.size());
    const auto rank = static_cast<std::int64_t>(comm.rank());
    std::vector<std::int64_t> indices(static_cast<std::size_t>(kv_layouts * ranks), -1);
    for (std::int64_t k = 0; k < kv_layouts; k++) {
        for (std::int64_t g = 0; g < ranks; g++) {
            for (std::int64_t j = 0; j < kv_layouts; j++) {
                if (gathered_ids[g * kv_layouts + j] == gathered_ids[rank * kv_layouts + k]) {
                    indices[static_cast<std::size_t>(k * ranks + g)] = j;
                }
            }
        }
    }
    return at::tensor(indices, at::dtype(at::kLong)).view({kv_layouts, ranks}).to(device);
}

bool find_replica_layouts(std::span<const std::int64_t> gathered_ids, std::int64_t kv_layouts, std::int64_t ranks) {
    for (std::int64_t g = 0; g < ranks; g++) {
        for (std::int64_t other = g + 1; other < ranks; other++) {
            for (std::int64_t k = 0; k < kv_layouts; k++) {
                for (std::int64_t j = 0; j < kv_layouts; j++) {
                    if (gathered_ids[g * kv_layouts + k] == gathered_ids[other * kv_layouts + j]) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

device_array<request_params> make_initial_params(std::size_t size, at::Device device) {
    const request_params initial{
        .temperature = 0.0F,
        .top_p = 0.0F,
        .top_k = 0,
        .seed = 0,
        .prefill_end_position = 0,
        .max_generated_tokens = 0,
        .cycle_tokens = 1,
        .mass_tokens = 0,
        .mass_start_position = 0,
        .min_samples = 0,
        .threshold_quantile = -std::numeric_limits<double>::infinity(),
        .attention_mass_decay = 0.0,
        .sink_pages = 0,
        .working_pages = 0,
        .capacity_pages = 0,
    };
    const std::vector<request_params> values(size, initial);
    device_array<request_params> params(device, size);
    const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream(device.index());
    C10_CUDA_CHECK(cudaMemcpyAsync(
        params.data(),
        values.data(),
        size * sizeof(request_params),
        cudaMemcpyHostToDevice,
        stream.stream()
    ));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    return params;
}

}  // namespace

request_table make_request_table(
    const engine_shape& shape,
    std::span<const block_descriptor> descriptors,
    std::size_t draft_hidden_dim,
    at::ScalarType hidden_dtype,
    const communicator& comm,
    at::Device device
) {
    assert(shape.max_decode_tokens >= 1);
    assert(shape.max_running_requests >= 1);
    assert(check_block_descriptors(descriptors));

    std::vector<std::int32_t> layout_offsets{0};
    std::vector<std::int64_t> layout_mass_widths;
    std::vector<std::int64_t> recurrent_layout_offsets;
    std::vector<std::int64_t> sliding_window_layouts;
    std::vector<std::int64_t> sliding_window_sizes;
    std::vector<std::int64_t> layout_mass_offsets{0, 0};
    std::vector<std::int64_t> layout_head_offsets{0};
    std::int64_t mass_columns = 0;
    std::int64_t kv_blocks = 0;
    std::int64_t query_heads = 0;
    std::int64_t kv_layouts = 0;
    for (const block_descriptor& descriptor : descriptors) {
        const std::size_t capacity = layout_block_capacity(descriptor, shape);
        if (std::holds_alternative<recurrent_state_block_descriptor>(descriptor)) {
            recurrent_layout_offsets.push_back(layout_offsets.back());
        }
        if (const auto* sliding_window = std::get_if<sliding_window_block_descriptor>(&descriptor)) {
            sliding_window_layouts.push_back(static_cast<std::int64_t>(layout_offsets.size() - 1));
            sliding_window_sizes.push_back(static_cast<std::int64_t>(sliding_window->window_size));
        }
        layout_offsets.push_back(layout_offsets.back() + static_cast<std::int32_t>(capacity));
        if (const auto* kv = std::get_if<kv_block_descriptor>(&descriptor)) {
            const auto layout_query_heads = static_cast<std::int64_t>(kv->query_heads);
            layout_mass_widths.push_back(static_cast<std::int64_t>(shape.max_decode_tokens) * layout_query_heads);
            layout_mass_widths.push_back(static_cast<std::int64_t>(shape.max_decode_tokens));
            mass_columns += static_cast<std::int64_t>(capacity) * layout_query_heads;
            kv_blocks += static_cast<std::int64_t>(capacity);
            query_heads += layout_query_heads;
            kv_layouts++;
        } else {
            layout_mass_widths.push_back(0);
            layout_mass_widths.push_back(0);
        }
        layout_mass_offsets.push_back(mass_columns);
        layout_mass_offsets.push_back(kv_blocks);
        layout_head_offsets.push_back(query_heads);
    }

    const std::vector<std::int64_t> gathered_ids = gather_kv_layout_ids(descriptors, comm, device);
    const std::int64_t request_slot_count = static_cast<std::int64_t>(shape.max_running_requests) + 1;
    const std::int64_t request_blocks = layout_offsets.back();
    const std::int64_t layouts = static_cast<std::int64_t>(descriptors.size());
    const std::int64_t hidden_columns = static_cast<std::int64_t>(draft_hidden_dim);
    const at::TensorOptions options = at::device(device);

    return request_table{
        .params = make_initial_params(shape.max_running_requests + 1, device),
        .block_ptrs = at::zeros({request_slot_count, request_blocks}, options.dtype(at::kLong)),
        .block_rope_positions = at::zeros({request_slot_count, request_blocks}, options.dtype(at::kInt)),
        .block_counts = at::zeros({request_slot_count, layouts}, options.dtype(at::kInt)),
        .tokens = at::zeros({request_slot_count}, options.dtype(at::kLong)),
        .draft_hidden = at::zeros({request_slot_count, hidden_columns}, options.dtype(hidden_dtype)),
        .history_positions = at::zeros({request_slot_count}, options.dtype(at::kLong)),
        .rope_positions = at::zeros({request_slot_count}, options.dtype(at::kLong)),
        .mass_sums = at::zeros({request_slot_count, mass_columns}, options.dtype(at::kFloat)),
        .mass_norms = at::zeros({request_slot_count, kv_blocks}, options.dtype(at::kFloat)),
        .density_counts = at::zeros({request_slot_count, kv_layouts}, options.dtype(at::kLong)),
        .density_means = at::zeros({request_slot_count, query_heads}, options.dtype(at::kDouble)),
        .density_m2s = at::zeros({request_slot_count, query_heads}, options.dtype(at::kDouble)),
        .score_counts = at::zeros({request_slot_count, kv_layouts}, options.dtype(at::kLong)),
        .score_means = at::zeros({request_slot_count, kv_layouts}, options.dtype(at::kDouble)),
        .score_m2s = at::zeros({request_slot_count, kv_layouts}, options.dtype(at::kDouble)),
        .layout_offsets = at::tensor(layout_offsets, at::dtype(at::kInt)).to(device),
        .layout_mass_widths = at::tensor(layout_mass_widths, at::dtype(at::kLong)).view({layouts, 2}).to(device),
        .layout_mass_offsets = at::tensor(layout_mass_offsets, at::dtype(at::kLong)).view({layouts + 1, 2}).to(device),
        .layout_head_offsets = at::tensor(layout_head_offsets, at::dtype(at::kLong)).to(device),
        .recurrent_layout_offsets = at::tensor(recurrent_layout_offsets, at::dtype(at::kLong)).to(device),
        .sliding_window_layouts = at::tensor(sliding_window_layouts, at::dtype(at::kLong)).to(device),
        .sliding_window_sizes = at::tensor(sliding_window_sizes, at::dtype(at::kLong)).to(device),
        .layout_kinds = make_layout_kinds(descriptors, device),
        .followed_layouts = make_followed_layouts(descriptors, device),
        .replica_layout_indices = make_replica_layout_indices(gathered_ids, kv_layouts, comm, device),
        .max_decode_tokens = shape.max_decode_tokens,
        .page_size = shape.page_size,
        .context_pages = (shape.max_context_window + shape.page_size - 1) / shape.page_size,
        .has_replica_layouts = find_replica_layouts(gathered_ids, kv_layouts, static_cast<std::int64_t>(comm.size())),
    };
}

void write_request_params(
    request_table& table,
    std::uint32_t request_slot,
    const request_params& params,
    c10::cuda::CUDAStream stream
) {
    assert(request_slot + 1 < table.params.size());
    C10_CUDA_CHECK(cudaMemcpyAsync(
        &table.params[request_slot],
        &params,
        sizeof(request_params),
        cudaMemcpyHostToDevice,
        stream.stream()
    ));
}

}  // namespace pulsarlm::core
