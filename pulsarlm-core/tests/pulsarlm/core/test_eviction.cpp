#include "pulsarlm/core/eviction.hpp"

#include "pulsarlm/core/cuda_fixtures.hpp"
#include "pulsarlm/core/step_fixtures.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace pulsarlm::core::testing {

namespace {

// The ranks of one device spin on each other, and a kernel that loads lazily meanwhile can wait for them forever.
[[maybe_unused]] const bool eager_module_loading = setenv("CUDA_MODULE_LOADING", "EAGER", 1) == 0;

constexpr std::int64_t page_size = 4;
constexpr std::int32_t scratch_request_slot = 3;
constexpr double infinity = std::numeric_limits<double>::infinity();

const auto kv_kind = static_cast<std::uint8_t>(block_descriptor(kv_block_descriptor{}).index());
const auto sliding_window_kind = static_cast<std::uint8_t>(block_descriptor(sliding_window_block_descriptor{}).index());
const auto recurrent_state_kind = static_cast<std::uint8_t>(
    block_descriptor(recurrent_state_block_descriptor{}).index()
);

using density_rows = std::vector<std::vector<double>>;  // [blocks, query heads]

engine_shape eviction_shape(std::size_t max_evicting_requests) {
    return engine_shape{
        .page_size = static_cast<std::size_t>(page_size),
        .max_decode_tokens = 1,
        .max_running_requests = 3,
        .max_context_window = 64,
        .max_prefill_tokens = 8,
        .max_evicting_requests = max_evicting_requests,
    };
}

kv_block_descriptor kv_layout(std::uint32_t layout_id, std::size_t query_heads) {
    return kv_block_descriptor{.bytes = 64, .layout_id = layout_id, .query_heads = query_heads};
}

request_table make_table(const std::vector<block_descriptor>& descriptors, const communicator& comm) {
    return make_request_table(eviction_shape(2), descriptors, 0, at::kFloat, comm, device);
}

/*!
 * @return A table of one GPU whose layouts of one page per block have room for 640 pages.
 */
request_table make_long_table(const std::vector<block_descriptor>& descriptors) {
    engine_shape shape = eviction_shape(2);
    shape.max_context_window = 640 * static_cast<std::size_t>(page_size);
    return make_request_table(shape, descriptors, 0, at::kFloat, communicator(), device);
}

at::Tensor make_evicting_request_slots(const std::vector<std::int32_t>& evicting_request_slots) {
    return at::tensor(evicting_request_slots, at::dtype(at::kInt)).to(device);
}

/*!
 * @brief The constants of the layouts of a table, on the host.
 */
class host_layouts {
  public:
    std::vector<std::uint8_t> kinds;
    std::vector<std::int32_t> offsets;
    std::vector<std::int64_t> mass_offsets;
    std::vector<std::int64_t> head_offsets;
    std::vector<std::uint8_t> followed;
    std::vector<std::int64_t> replicas;
    std::vector<std::int64_t> kv_layouts;
    std::int64_t ranks;

    explicit host_layouts(const request_table& table)
    : kinds(host_copy<std::uint8_t>(table.layout_kinds)),
      offsets(host_copy<std::int32_t>(table.layout_offsets)),
      mass_offsets(host_copy<std::int64_t>(table.layout_mass_offsets)),
      head_offsets(host_copy<std::int64_t>(table.layout_head_offsets)),
      followed(host_copy<std::uint8_t>(table.followed_layouts.to(at::kByte))),
      replicas(host_copy<std::int64_t>(table.replica_layout_indices)),
      ranks(table.replica_layout_indices.size(1)) {
        for (std::size_t d = 0; d < this->kinds.size(); d++) {
            if (this->kinds[d] == kv_kind) {
                this->kv_layouts.push_back(static_cast<std::int64_t>(d));
            }
        }
    }

    std::int64_t layouts() const {
        return static_cast<std::int64_t>(this->kinds.size());
    }

    std::int64_t heads(std::int64_t d) const {
        return this->head_offsets[d + 1] - this->head_offsets[d];
    }

    std::int64_t kv_index(std::int64_t d) const {
        return std::ranges::find(this->kv_layouts, d) - this->kv_layouts.begin();
    }

    bool follows(std::int64_t d) const {
        for (std::int64_t e = 0; e < this->layouts(); e++) {
            if (this->followed[d * this->layouts() + e] != 0) {
                return true;
            }
        }
        return false;
    }
};

double score_of_density(double density, double mean, double m2, std::int64_t samples) {
    return (density - mean) / std::sqrt(m2 / static_cast<double>(samples - 1));
}

void add_welford_sample(std::int64_t& count, double& mean, double& m2, double x) {
    count++;
    const double delta = x - mean;
    mean += delta / static_cast<double>(count);
    m2 += delta * (x - mean);
}

/*!
 * @brief Steps A to I of the eviction of the request in request slot s on the host tables of the first
 * tables.size() ranks, with the params policy[s]. A rank after them contributes no page and no score.
 */
void evict_request_on_host(
    std::vector<request_table>& tables,
    const std::vector<request_params>& policy,
    std::int64_t s
) {
    const auto ranks = static_cast<std::int64_t>(tables.size());
    std::vector<host_layouts> layouts;
    for (const request_table& table : tables) {
        layouts.emplace_back(table);
    }
    const request_params& params = policy[s];
    const std::int64_t cycle_pages = static_cast<std::int64_t>(params.cycle_tokens) / page_size;
    const auto sink = static_cast<std::int64_t>(params.sink_pages);
    const auto working = static_cast<std::int64_t>(params.working_pages);
    const auto capacity = static_cast<std::int64_t>(params.capacity_pages);
    const double quantile = params.threshold_quantile;
    const auto min_samples = static_cast<std::int64_t>(params.min_samples);

    // [rank][kv layout][block]
    std::vector<std::vector<std::vector<double>>> sample_scores(ranks);
    std::vector<std::vector<std::vector<double>>> eviction_scores(ranks);
    for (std::int64_t g = 0; g < ranks; g++) {
        request_table& table = tables[g];
        const host_layouts& geometry = layouts[g];
        auto counts = table.block_counts.accessor<std::int32_t, 2>();
        auto sums = table.mass_sums.accessor<float, 2>();
        auto norms = table.mass_norms.accessor<float, 2>();
        auto density_counts = table.density_counts.accessor<std::int64_t, 2>();
        auto means = table.density_means.accessor<double, 2>();
        auto m2s = table.density_m2s.accessor<double, 2>();
        for (std::size_t k = 0; k < geometry.kv_layouts.size(); k++) {
            const std::int64_t d = geometry.kv_layouts[k];
            const std::int64_t n = counts[s][d];
            const std::int64_t heads = geometry.heads(d);
            const std::int64_t sums_start = geometry.mass_offsets[2 * d];
            const std::int64_t norms_start = geometry.mass_offsets[2 * d + 1];
            const std::int64_t heads_start = geometry.head_offsets[d];
            const auto density = [&](std::int64_t i, std::int64_t q) {
                return static_cast<double>(sums[s][sums_start + i * heads + q]) /
                    static_cast<double>(norms[s][norms_start + i]);
            };
            const auto score = [&](std::int64_t i) {
                double best = -infinity;
                for (std::int64_t q = 0; q < heads; q++) {
                    const double m2 = m2s[s][heads_start + q];
                    if (m2 > 0.0) {
                        const double value = score_of_density(
                            density(i, q),
                            means[s][heads_start + q],
                            m2,
                            density_counts[s][k]
                        );
                        best = std::max(best, value);
                    }
                }
                return best;
            };
            std::vector<double> samples(n, -infinity);
            std::vector<double> evictions(n, -infinity);
            if (quantile > -infinity) {
                for (std::int64_t i = std::max(sink, n - 2 * cycle_pages); i < n - cycle_pages; i++) {
                    if (norms[s][norms_start + i] == 0.0F) {
                        continue;
                    }
                    density_counts[s][k]++;
                    for (std::int64_t q = 0; q < heads; q++) {
                        const double x = density(i, q);
                        const double delta = x - means[s][heads_start + q];
                        means[s][heads_start + q] += delta / static_cast<double>(density_counts[s][k]);
                        m2s[s][heads_start + q] += delta * (x - means[s][heads_start + q]);
                    }
                    if (density_counts[s][k] >= min_samples) {
                        samples[i] = score(i);
                    }
                }
            }
            for (std::int64_t i = 0; i < n; i++) {
                if (density_counts[s][k] >= min_samples && norms[s][norms_start + i] > 0.0F) {
                    evictions[i] = score(i);
                }
            }
            sample_scores[g].push_back(samples);
            eviction_scores[g].push_back(evictions);
        }
    }

    const auto replica_score = [&](const std::vector<std::vector<std::vector<double>>>& scores,
                                   std::int64_t g,
                                   std::int64_t k,
                                   std::int64_t i) {
        double best = -infinity;
        const std::int64_t communicator_ranks = layouts[g].ranks;
        for (std::int64_t other = 0; other < communicator_ranks; other++) {
            const std::int64_t replica = layouts[g].replicas[k * communicator_ranks + other];
            if (replica >= 0 && other < ranks && i < static_cast<std::int64_t>(scores[other][replica].size())) {
                best = std::max(best, scores[other][replica][i]);
            }
        }
        return best;
    };

    // [rank][layout][block]
    std::vector<std::vector<std::vector<bool>>> kept(ranks);
    for (std::int64_t g = 0; g < ranks; g++) {
        request_table& table = tables[g];
        const host_layouts& geometry = layouts[g];
        auto counts = table.block_counts.accessor<std::int32_t, 2>();
        auto norms = table.mass_norms.accessor<float, 2>();
        auto score_counts = table.score_counts.accessor<std::int64_t, 2>();
        auto score_means = table.score_means.accessor<double, 2>();
        auto score_m2s = table.score_m2s.accessor<double, 2>();
        for (std::int64_t d = 0; d < geometry.layouts(); d++) {
            kept[g].emplace_back(counts[s][d], true);
        }
        for (std::size_t k = 0; k < geometry.kv_layouts.size(); k++) {
            const std::int64_t d = geometry.kv_layouts[k];
            const std::int64_t n = counts[s][d];
            const auto kv = static_cast<std::int64_t>(k);
            if (quantile > -infinity) {
                for (std::int64_t i = std::max(sink, n - 2 * cycle_pages); i < n - cycle_pages; i++) {
                    const double score = replica_score(sample_scores, g, kv, i);
                    if (score > -infinity) {
                        add_welford_sample(score_counts[s][k], score_means[s][k], score_m2s[s][k], score);
                    }
                }
            }
            if (quantile > -infinity && n > sink + working && score_counts[s][k] >= min_samples) {
                const double threshold = quantile == infinity ? infinity
                                                              : score_means[s][k] +
                        quantile * std::sqrt(score_m2s[s][k] / static_cast<double>(score_counts[s][k] - 1));
                for (std::int64_t i = sink; i < n - working; i++) {
                    const double score = replica_score(eviction_scores, g, kv, i);
                    if (norms[s][geometry.mass_offsets[2 * d + 1] + i] == 0.0F ||
                        (score > -infinity && score < threshold)) {
                        kept[g][d][i] = false;
                    }
                }
            }
        }
    }

    const auto page_of = [&](std::int64_t g, std::int64_t d, std::int64_t i) {
        return tables[g].block_rope_positions[s][layouts[g].offsets[d] + i].item<std::int32_t>() / page_size;
    };
    const auto kept_pages = [&](std::int64_t g, std::int64_t d) {
        std::set<std::int64_t> pages;
        for (std::size_t i = 0; i < kept[g][d].size(); i++) {
            if (kept[g][d][i]) {
                pages.insert(page_of(g, d, static_cast<std::int64_t>(i)));
            }
        }
        return pages;
    };
    for (std::int64_t g = 0; g < ranks; g++) {
        const host_layouts& geometry = layouts[g];
        for (std::int64_t d = 0; d < geometry.layouts(); d++) {
            if (!geometry.follows(d)) {
                continue;
            }
            std::set<std::int64_t> followed_pages;
            for (std::int64_t e = 0; e < geometry.layouts(); e++) {
                const bool page_kind = geometry.kinds[e] == kv_kind || geometry.kinds[e] == sliding_window_kind;
                if (geometry.followed[d * geometry.layouts() + e] != 0 && page_kind) {
                    followed_pages.merge(kept_pages(g, e));
                }
            }
            for (std::size_t i = 0; i < kept[g][d].size(); i++) {
                kept[g][d][i] = followed_pages.contains(page_of(g, d, static_cast<std::int64_t>(i)));
            }
        }
    }

    std::set<std::int64_t> listed;
    for (std::int64_t g = 0; g < ranks; g++) {
        for (std::int64_t d = 0; d < layouts[g].layouts(); d++) {
            if (layouts[g].kinds[d] != recurrent_state_kind) {
                listed.merge(kept_pages(g, d));
            }
        }
    }
    if (capacity > 0) {
        const std::vector<std::int64_t> ascending(listed.begin(), listed.end());
        const auto listed_count = static_cast<std::int64_t>(ascending.size());
        std::int64_t excess = std::max<std::int64_t>(0, listed_count - (capacity - cycle_pages));
        for (std::int64_t rank = sink; rank < listed_count - working && excess > 0; rank++) {
            listed.erase(ascending[rank]);
            excess--;
        }
    }
    std::map<std::int64_t, std::int64_t> new_ranks;
    for (const std::int64_t page : listed) {
        new_ranks.emplace(page, static_cast<std::int64_t>(new_ranks.size()));
    }

    for (std::int64_t g = 0; g < ranks; g++) {
        request_table& table = tables[g];
        const host_layouts& geometry = layouts[g];
        auto counts = table.block_counts.accessor<std::int32_t, 2>();
        auto ptrs = table.block_ptrs.accessor<std::int64_t, 2>();
        auto positions = table.block_rope_positions.accessor<std::int32_t, 2>();
        auto sums = table.mass_sums.accessor<float, 2>();
        auto norms = table.mass_norms.accessor<float, 2>();
        for (std::int64_t d = 0; d < geometry.layouts(); d++) {
            if (geometry.kinds[d] == recurrent_state_kind) {
                continue;
            }
            const std::int64_t n = counts[s][d];
            const std::int64_t offset = geometry.offsets[d];
            const std::int64_t heads = geometry.kinds[d] == kv_kind ? geometry.heads(d) : 0;
            const std::int64_t sums_start = geometry.mass_offsets[2 * d];
            const std::int64_t norms_start = geometry.mass_offsets[2 * d + 1];
            std::vector<std::int64_t> moved_ptrs;
            std::vector<std::int32_t> moved_positions;
            std::vector<float> moved_sums;
            std::vector<float> moved_norms;
            for (std::int64_t i = 0; i < n; i++) {
                const std::int64_t page = page_of(g, d, i);
                if (!kept[g][d][i] || !new_ranks.contains(page)) {
                    continue;
                }
                moved_ptrs.push_back(ptrs[s][offset + i]);
                moved_positions.push_back(static_cast<std::int32_t>(new_ranks.at(page) * page_size));
                if (geometry.kinds[d] == kv_kind) {
                    moved_norms.push_back(norms[s][norms_start + i]);
                    for (std::int64_t q = 0; q < heads; q++) {
                        moved_sums.push_back(sums[s][sums_start + i * heads + q]);
                    }
                }
            }
            const auto remaining = static_cast<std::int64_t>(moved_ptrs.size());
            for (std::int64_t j = 0; j < remaining; j++) {
                ptrs[s][offset + j] = moved_ptrs[j];
                positions[s][offset + j] = moved_positions[j];
            }
            if (geometry.kinds[d] == kv_kind) {
                for (std::int64_t j = 0; j < n; j++) {
                    norms[s][norms_start + j] = j < remaining ? moved_norms[j] : 0.0F;
                    for (std::int64_t q = 0; q < heads; q++) {
                        sums[s][sums_start + j * heads + q] = j < remaining ? moved_sums[j * heads + q] : 0.0F;
                    }
                }
            }
            counts[s][d] = static_cast<std::int32_t>(remaining);
        }
        table.rope_positions[s].fill_(static_cast<std::int64_t>(listed.size()) * page_size);
    }
}

/*!
 * @return Host copies of tables after the eviction of evicting_request_slots that the host reference computes, with the
 * params of the first table as the policy of every table.
 */
std::vector<request_table>
evict_on_host(std::span<const request_table> tables, const std::vector<std::int32_t>& evicting_request_slots) {
    const std::vector<request_params> policy = download_request_params(tables.front());
    std::vector<request_table> host_tables;
    for (const request_table& table : tables) {
        host_tables.push_back(copy_table(table, host_device));
    }
    for (const std::int32_t request_slot : evicting_request_slots) {
        if (request_slot != scratch_request_slot) {
            evict_request_on_host(host_tables, policy, request_slot);
        }
    }
    return host_tables;
}

bool close_moments(const at::Tensor& actual, const at::Tensor& expected) {
    const std::vector<double> actual_values = host_copy<double>(actual);
    const std::vector<double> expected_values = host_copy<double>(expected);
    for (std::size_t i = 0; i < actual_values.size(); i++) {
        const double a = actual_values[i];
        const double b = expected_values[i];
        if (a != b && std::abs(a - b) > 1e-9 * std::max(std::abs(a), std::abs(b))) {
            return false;
        }
    }
    return true;
}

/*!
 * @return An empty string when actual matches expected, otherwise the name of the first field that differs. The
 * entries of block_ptrs and block_rope_positions after the end of each list are left out.
 */
std::string table_mismatch(const request_table& actual, const request_table& expected) {
    const request_table host = copy_table(actual, host_device);
    if (!at::equal(host.block_counts, expected.block_counts)) {
        return "block_counts";
    }
    const host_layouts geometry(host);
    const auto counts = host.block_counts.accessor<std::int32_t, 2>();
    for (std::int64_t request_slot = 0; request_slot < host.block_counts.size(0); request_slot++) {
        for (std::int64_t d = 0; d < geometry.layouts(); d++) {
            const std::int64_t offset = geometry.offsets[d];
            const std::int64_t n = counts[request_slot][d];
            if (!at::equal(
                    host.block_ptrs[request_slot].narrow(0, offset, n),
                    expected.block_ptrs[request_slot].narrow(0, offset, n)
                )) {
                return std::format("block_ptrs of request_slot {} and layout {}", request_slot, d);
            }
            if (!at::equal(
                    host.block_rope_positions[request_slot].narrow(0, offset, n),
                    expected.block_rope_positions[request_slot].narrow(0, offset, n)
                )) {
                return std::format("block_rope_positions of request_slot {} and layout {}", request_slot, d);
            }
        }
    }
    const std::vector<at::Tensor> host_fields = table_fields(host);
    const std::vector<at::Tensor> expected_fields = table_fields(expected);
    for (std::size_t field = 2; field < host_fields.size(); field++) {
        const bool moments = host_fields[field].scalar_type() == at::kDouble && host_fields[field].dim() == 2;
        const bool equal = moments ? close_moments(host_fields[field], expected_fields[field])
                                   : at::equal(host_fields[field], expected_fields[field]);
        if (!equal) {
            return std::format("field {} of table_fields", field);
        }
    }
    return "";
}

std::vector<std::int64_t> page_range(std::int64_t first, std::int64_t end) {
    std::vector<std::int64_t> pages;
    for (std::int64_t page = first; page < end; page++) {
        pages.push_back(page);
    }
    return pages;
}

std::int64_t block_ptr(std::int64_t request_slot, std::int64_t layout, std::int64_t page) {
    return 1'000'000 * (request_slot + 1) + 1'000 * (layout + 1) + page;
}

/*!
 * @brief Gives layout d of the request in the request slot request_slot one block for each page of pages, in that
 * order.
 */
void set_blocks(
    request_table& table,
    std::int64_t request_slot,
    std::int64_t d,
    const std::vector<std::int64_t>& pages
) {
    const host_layouts geometry(table);
    std::vector<std::int64_t> ptrs;
    std::vector<std::int32_t> positions;
    for (const std::int64_t page : pages) {
        ptrs.push_back(block_ptr(request_slot, d, page));
        positions.push_back(static_cast<std::int32_t>(page * page_size));
    }
    const auto n = static_cast<std::int64_t>(pages.size());
    assign(table.block_ptrs[request_slot].narrow(0, geometry.offsets[d], n), ptrs);
    assign(table.block_rope_positions[request_slot].narrow(0, geometry.offsets[d], n), positions);
    table.block_counts[request_slot][d].fill_(static_cast<std::int32_t>(n));
}

/*!
 * @brief Sets the history of the request in the request slot request_slot to history_pages full pages, so that its RoPE
 * position follows the last of them.
 */
void set_history(request_table& table, std::int64_t request_slot, std::int64_t history_pages) {
    table.history_positions[request_slot].fill_(history_pages * page_size);
    table.rope_positions[request_slot].fill_(history_pages * page_size);
}

void set_policy(
    request_table& table,
    std::uint32_t request_slot,
    std::uint64_t cycle_tokens,
    std::uint32_t sink_pages,
    std::uint32_t working_pages,
    std::uint32_t capacity_pages,
    double threshold_quantile,
    std::uint64_t min_samples
) {
    upload_request_params(
        table,
        request_slot,
        request_params{
            .temperature = 0.0F,
            .top_p = 0.0F,
            .top_k = 0,
            .seed = 0,
            .prefill_end_position = 0,
            .max_generated_tokens = 0,
            .cycle_tokens = cycle_tokens,
            .mass_tokens = cycle_tokens,
            .min_samples = min_samples,
            .threshold_quantile = threshold_quantile,
            .attention_mass_decay = 0.5,
            .sink_pages = sink_pages,
            .working_pages = working_pages,
            .capacity_pages = capacity_pages,
        }
    );
}

void set_capacity_pages(request_table& table, std::uint32_t request_slot, std::uint32_t capacity_pages) {
    request_params params = download_request_params(table)[request_slot];
    params.capacity_pages = capacity_pages;
    upload_request_params(table, request_slot, params);
}

/*!
 * @brief Sets the accumulated mass of the blocks of kv layout d of the request in the request slot request_slot, so
 * that block i has the norm norms[i] and the density densities[i][q] in query head q.
 */
void set_mass(
    request_table& table,
    std::int64_t request_slot,
    std::int64_t d,
    const density_rows& densities,
    const std::vector<float>& norms
) {
    const host_layouts geometry(table);
    const std::int64_t heads = geometry.heads(d);
    std::vector<float> sums;
    for (std::size_t i = 0; i < densities.size(); i++) {
        for (std::int64_t q = 0; q < heads; q++) {
            sums.push_back(static_cast<float>(densities[i][q] * static_cast<double>(norms[i])));
        }
    }
    const auto n = static_cast<std::int64_t>(norms.size());
    assign(table.mass_sums[request_slot].narrow(0, geometry.mass_offsets[2 * d], n * heads), sums);
    assign(table.mass_norms[request_slot].narrow(0, geometry.mass_offsets[2 * d + 1], n), norms);
}

void set_zero_norm(request_table& table, std::int64_t request_slot, std::int64_t d, std::int64_t block) {
    const host_layouts geometry(table);
    const std::int64_t heads = geometry.heads(d);
    table.mass_sums[request_slot].narrow(0, geometry.mass_offsets[2 * d] + block * heads, heads).zero_();
    table.mass_norms[request_slot][geometry.mass_offsets[2 * d + 1] + block].fill_(0.0F);
}

density_rows random_densities(std::int64_t blocks, std::int64_t heads, std::mt19937& generator) {
    std::uniform_real_distribution<double> distribution(0.0, 2.0);
    density_rows densities(blocks, std::vector<double>(heads));
    for (std::vector<double>& row : densities) {
        for (double& density : row) {
            density = distribution(generator);
        }
    }
    return densities;
}

std::vector<float> random_norms(std::int64_t blocks, std::mt19937& generator) {
    std::uniform_real_distribution<float> distribution(0.5F, 2.0F);
    std::vector<float> norms(blocks);
    for (float& norm : norms) {
        norm = distribution(generator);
    }
    return norms;
}

/*!
 * @brief Densities of one query head whose score is about -0.9 at the pages of low_pages and about 2 elsewhere, with
 * the density moments of set_unit_moments.
 */
density_rows low_densities_at(std::int64_t blocks, const std::set<std::int64_t>& low_pages) {
    density_rows densities;
    for (std::int64_t i = 0; i < blocks; i++) {
        densities.push_back({low_pages.contains(i) ? 0.1 : 3.0});
    }
    return densities;
}

/*!
 * @brief Gives kv layout d of the request in the request slot request_slot density moments of mean 1 and standard
 * deviation 1 in each query head, and score moments of mean 0 and standard deviation 1, each from 101 samples.
 */
void set_unit_moments(request_table& table, std::int64_t request_slot, std::int64_t d) {
    const host_layouts geometry(table);
    const std::int64_t k = geometry.kv_index(d);
    table.density_counts[request_slot][k].fill_(101);
    table.density_means[request_slot].narrow(0, geometry.head_offsets[d], geometry.heads(d)).fill_(1.0);
    table.density_m2s[request_slot].narrow(0, geometry.head_offsets[d], geometry.heads(d)).fill_(100.0);
    table.score_counts[request_slot][k].fill_(101);
    table.score_means[request_slot][k].fill_(0.0);
    table.score_m2s[request_slot][k].fill_(100.0);
}

std::vector<std::int64_t> list_pages(const request_table& table, std::int64_t request_slot, std::int64_t d) {
    const host_layouts geometry(table);
    const std::int64_t n = table.block_counts[request_slot][d].item<std::int32_t>();
    std::vector<std::int64_t> pages;
    for (const std::int32_t position :
         host_copy<std::int32_t>(table.block_rope_positions[request_slot].narrow(0, geometry.offsets[d], n))) {
        pages.push_back(position / page_size);
    }
    return pages;
}

std::vector<std::int64_t> list_ptrs(const request_table& table, std::int64_t request_slot, std::int64_t d) {
    const host_layouts geometry(table);
    const std::int64_t n = table.block_counts[request_slot][d].item<std::int32_t>();
    return host_copy<std::int64_t>(table.block_ptrs[request_slot].narrow(0, geometry.offsets[d], n));
}

std::vector<std::int64_t>
block_ptrs_of_pages(std::int64_t request_slot, std::int64_t d, const std::vector<std::int64_t>& pages) {
    std::vector<std::int64_t> ptrs;
    for (const std::int64_t page : pages) {
        ptrs.push_back(block_ptr(request_slot, d, page));
    }
    return ptrs;
}

/*!
 * @brief Runs evict_pages on table for evicting_request_slots on the current stream and returns the host reference of
 * the same eviction, computed from table before the call.
 */
request_table evict_and_expect(request_table& table, const std::vector<std::int32_t>& evicting_request_slots) {
    std::vector<request_table> expected = evict_on_host(std::span(&table, 1), evicting_request_slots);
    evict_pages(
        table,
        make_evicting_request_slots(evicting_request_slots),
        communicator(),
        c10::cuda::getCurrentCUDAStream()
    );
    return std::move(expected.front());
}

/*!
 * @brief Makes the tables of two ranks on one GPU, each from its own descriptors.
 */
std::vector<request_table> make_rank_tables(
    const std::vector<std::vector<block_descriptor>>& descriptors,
    const std::vector<communicator>& communicators,
    const engine_shape& shape = eviction_shape(2)
) {
    std::vector<request_table> tables(descriptors.size());
    run_on_ranks(descriptors.size(), [&](std::size_t rank) {
        tables[rank] = make_request_table(shape, descriptors[rank], 0, at::kFloat, communicators[rank], device);
    });
    return tables;
}

/*!
 * @brief Runs evict_pages on every rank for evicting_request_slots, each rank on its own thread.
 */
void evict_on_ranks(
    std::vector<request_table>& tables,
    const std::vector<communicator>& communicators,
    const std::vector<std::int32_t>& evicting_request_slots
) {
    const at::Tensor request_slots = make_evicting_request_slots(evicting_request_slots);
    c10::cuda::device_synchronize();
    run_on_ranks(tables.size(), [&](std::size_t rank) {
        evict_pages(tables[rank], request_slots, communicators[rank], c10::cuda::getCurrentCUDAStream());
    });
}

std::vector<block_descriptor> one_kv_layout() {
    return {kv_layout(0, 2)};
}

std::vector<block_descriptor> two_kv_layouts() {
    return {kv_layout(0, 1), kv_layout(1, 1)};
}

/*!
 * @brief Two kv layouts of one query head that evict pages 2 and 3, and pages 3 and 5, of the request with the request
 * id 0, which has 10 pages. Every later layout of descriptors has a block for each of the 10 pages, except a sliding
 * window layout, which has the last 3 pages, and a recurrent state layout, which has 3 blocks.
 */
void set_two_evicting_kv_layouts(request_table& table, const std::vector<block_descriptor>& descriptors) {
    set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
    set_history(table, 0, 10);
    for (std::int64_t d = 0; d < static_cast<std::int64_t>(descriptors.size()); d++) {
        if (std::holds_alternative<sliding_window_block_descriptor>(descriptors[d])) {
            set_blocks(table, 0, d, page_range(7, 10));
        } else if (std::holds_alternative<recurrent_state_block_descriptor>(descriptors[d])) {
            const host_layouts geometry(table);
            assign(table.block_ptrs[0].narrow(0, geometry.offsets[d], 3), std::vector<std::int64_t>{70, 71, 72});
            table.block_counts[0][d].fill_(3);
        } else {
            set_blocks(table, 0, d, page_range(0, 10));
        }
    }
    const std::vector<float> norms(10, 1.0F);
    set_mass(table, 0, 0, low_densities_at(10, {2, 3}), norms);
    set_unit_moments(table, 0, 0);
    if (descriptors.size() > 1 && std::holds_alternative<kv_block_descriptor>(descriptors[1])) {
        set_mass(table, 0, 1, low_densities_at(10, {3, 5}), norms);
        set_unit_moments(table, 0, 1);
    }
}

std::vector<std::int64_t> pages_times(const std::vector<std::int64_t>& pages) {
    std::vector<std::int64_t> positions;
    for (const std::int64_t page : pages) {
        positions.push_back(page * page_size);
    }
    return positions;
}

}  // namespace

TEST_CASE("an eviction that names no request leaves the table unchanged") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = two_kv_layouts();
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);
    const request_table before = copy_table(table, device);

    evict_pages(
        table,
        make_evicting_request_slots({scratch_request_slot, scratch_request_slot}),
        communicator(),
        c10::cuda::getCurrentCUDAStream()
    );

    REQUIRE(bitwise_equal_tables(table, before));
}

TEST_CASE("sampling over two consecutive cycle ends adds the pages before the last cycle to the moments") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(7);
    set_policy(table, 0, 16, 1, 4, 0, 0.0, 2);
    set_history(table, 0, 4);
    set_blocks(table, 0, 0, page_range(0, 4));
    set_mass(table, 0, 0, random_densities(4, 2, generator), random_norms(4, generator));

    const request_table first_expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, first_expected) == "");
    REQUIRE(table.density_counts[0][0].item<std::int64_t>() == 0);
    REQUIRE_FALSE(at::any(table.density_means != 0).item<bool>());
    REQUIRE(table.score_counts[0][0].item<std::int64_t>() == 0);

    const density_rows densities = random_densities(8, 2, generator);
    set_history(table, 0, 8);
    set_blocks(table, 0, 0, page_range(0, 8));
    set_mass(table, 0, 0, densities, random_norms(8, generator));
    set_zero_norm(table, 0, 0, 2);
    const std::vector<float> sums = host_copy<float>(table.mass_sums[0]);
    const std::vector<float> norms = host_copy<float>(table.mass_norms[0]);

    const request_table second_expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, second_expected) == "");
    REQUIRE(table.density_counts[0][0].item<std::int64_t>() == 2);
    const std::vector<double> means = host_copy<double>(table.density_means[0]);
    for (std::int64_t q = 0; q < 2; q++) {
        const double first = static_cast<double>(sums[2 + q]) / static_cast<double>(norms[1]);
        const double second = static_cast<double>(sums[6 + q]) / static_cast<double>(norms[3]);
        REQUIRE(std::abs(means[q] - (first + second) / 2.0) <= 1e-12);
    }
    REQUIRE(table.score_counts[0][0].item<std::int64_t>() == 1);
    REQUIRE(table.block_counts[0][0].item<std::int32_t>() == 8);
}

TEST_CASE("a layout samples no score before its density moments warm up and evicts nothing before its scores do") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(11);
    set_policy(table, 0, 12, 1, 3, 0, 0.0, 3);
    set_history(table, 0, 9);
    set_blocks(table, 0, 0, page_range(0, 9));
    set_mass(table, 0, 0, random_densities(9, 2, generator), random_norms(9, generator));
    set_zero_norm(table, 0, 0, 2);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE(table.density_counts[0][0].item<std::int64_t>() == 3);
    REQUIRE(table.score_counts[0][0].item<std::int64_t>() == 1);
    REQUIRE((list_pages(table, 0, 0) == page_range(0, 9)));
}

TEST_CASE("after the warm-up a kv layout evicts the pages below the threshold and the pages of norm 0") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{kv_layout(0, 2), kv_layout(1, 1)};
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(13);
    set_policy(table, 0, 8, 2, 3, 0, 0.0, 2);
    set_history(table, 0, 12);
    set_blocks(table, 0, 0, page_range(0, 12));
    set_blocks(table, 0, 1, page_range(0, 12));
    density_rows first_densities = random_densities(12, 2, generator);
    first_densities[6] = {0.05, 0.1};
    set_mass(table, 0, 0, first_densities, random_norms(12, generator));
    set_mass(table, 0, 1, random_densities(12, 1, generator), random_norms(12, generator));
    set_zero_norm(table, 0, 0, 4);
    set_zero_norm(table, 0, 1, 8);
    set_zero_norm(table, 0, 1, 9);
    for (const std::int64_t d : {0, 1}) {
        set_unit_moments(table, 0, d);
    }
    table.density_m2s[0][2].fill_(0.0);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    const std::vector<std::int64_t> first_ptrs = list_ptrs(table, 0, 0);
    REQUIRE(first_ptrs.size() < 11);
    REQUIRE(std::ranges::find(first_ptrs, block_ptr(0, 0, 6)) == first_ptrs.end());
    REQUIRE(
        (std::vector<std::int64_t>(first_ptrs.begin(), first_ptrs.begin() + 2) == block_ptrs_of_pages(0, 0, {0, 1}))
    );
    REQUIRE(
        (std::vector<std::int64_t>(first_ptrs.end() - 3, first_ptrs.end()) == block_ptrs_of_pages(0, 0, {9, 10, 11}))
    );
    REQUIRE(std::ranges::find(first_ptrs, block_ptr(0, 0, 4)) == first_ptrs.end());
    REQUIRE((list_ptrs(table, 0, 1) == block_ptrs_of_pages(0, 1, {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11})));
}

TEST_CASE("an infinite quantile evicts every unprotected page with a score, and a quantile of minus infinity none") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(17);
    for (const std::int64_t request_slot : {0, 1}) {
        set_history(table, request_slot, 10);
        set_blocks(table, request_slot, 0, page_range(0, 10));
        set_mass(table, request_slot, 0, random_densities(10, 2, generator), random_norms(10, generator));
        set_unit_moments(table, request_slot, 0);
    }
    set_policy(table, 0, 8, 1, 3, 0, infinity, 2);
    set_policy(table, 1, 8, 1, 3, 0, -infinity, 2);
    const request_table before = copy_table(table, host_device);

    const request_table expected = evict_and_expect(table, {0, 1});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 7, 8, 9})));
    REQUIRE((list_ptrs(table, 1, 0) == block_ptrs_of_pages(1, 0, page_range(0, 10))));
    for (const auto& [actual, original] : {
             std::pair{table.density_counts, before.density_counts},
             std::pair{table.density_means, before.density_means},
             std::pair{table.density_m2s, before.density_m2s},
             std::pair{table.score_counts, before.score_counts},
             std::pair{table.score_means, before.score_means},
             std::pair{table.score_m2s, before.score_m2s},
         }) {
        REQUIRE(at::equal(actual[1].cpu(), original[1]));
    }
}

TEST_CASE("a page that one of two kv layouts keeps keeps its position, and a page that both evict leaves no gap") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = two_kv_layouts();
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 0) == std::vector<std::int64_t>{0, 1, 3, 4, 5, 6, 7, 8}));
    REQUIRE((list_ptrs(table, 0, 1) == block_ptrs_of_pages(0, 1, {0, 1, 2, 4, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 1) == std::vector<std::int64_t>{0, 1, 2, 3, 5, 6, 7, 8}));
    REQUIRE(table.rope_positions[0].item<std::int64_t>() == 9 * page_size);
}

TEST_CASE("a follower keeps a block while a layout that it follows keeps the page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 1),
        kv_layout(1, 1),
        index_key_block_descriptor{.bytes = 64, .layout_id = 2, .followed_layout_ids = {0, 1}},
        draft_kv_block_descriptor{.bytes = 64, .layout_id = 3, .followed_layout_ids = {0}},
        hidden_state_block_descriptor{.bytes = 64, .layout_id = 4, .followed_layout_ids = {3}},
    };
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 2) == block_ptrs_of_pages(0, 2, {0, 1, 2, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 2) == page_range(0, 9)));
    REQUIRE((list_ptrs(table, 0, 3) == block_ptrs_of_pages(0, 3, {0, 1, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 3) == list_pages(table, 0, 0)));
    REQUIRE((list_ptrs(table, 0, 4) == block_ptrs_of_pages(0, 4, {0, 1, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 4) == list_pages(table, 0, 0)));
}

TEST_CASE("a sliding window layout loses no block and a recurrent state layout stays untouched") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 1),
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 8},
        recurrent_state_block_descriptor{.bytes = 64, .layout_id = 2},
    };
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);
    const std::vector<std::int64_t> recurrent_ptrs = host_copy<std::int64_t>(table.block_ptrs[0].narrow(0, 19, 3));

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(table, 0, 1) == block_ptrs_of_pages(0, 1, {7, 8, 9})));
    REQUIRE((list_pages(table, 0, 1) == std::vector<std::int64_t>{5, 6, 7}));
    REQUIRE(table.block_counts[0][2].item<std::int32_t>() == 3);
    REQUIRE((host_copy<std::int64_t>(table.block_ptrs[0].narrow(0, 19, 3)) == recurrent_ptrs));
}

TEST_CASE(
    "a sliding window list that reaches before the working window loses only the pages that the age rule removes"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 1),
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 32},
    };
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);
    set_blocks(table, 0, 1, page_range(2, 10));
    set_capacity_pages(table, 0, 10);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 0) == std::vector<std::int64_t>{0, 2, 3, 4, 5, 6, 7}));
    REQUIRE((list_ptrs(table, 0, 1) == block_ptrs_of_pages(0, 1, {3, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 1) == page_range(1, 8)));
    REQUIRE(table.rope_positions[0].item<std::int64_t>() == 8 * page_size);
}

TEST_CASE("the capacity evicts the oldest unprotected pages until the pages of one cycle fit") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();

    SECTION("a request without a threshold evicts by age only, and never its sink and working pages") {
        request_table table = make_table(descriptors, communicator());
        set_policy(table, 0, 8, 1, 2, 8, -infinity, 2);
        set_history(table, 0, 10);
        set_blocks(table, 0, 0, page_range(0, 10));
        set_policy(table, 1, 8, 2, 3, 3, -infinity, 2);
        set_history(table, 1, 6);
        set_blocks(table, 1, 0, page_range(0, 6));

        const request_table expected = evict_and_expect(table, {0, 1});

        REQUIRE(table_mismatch(table, expected) == "");
        REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 5, 6, 7, 8, 9})));
        REQUIRE((list_pages(table, 0, 0) == page_range(0, 6)));
        REQUIRE(table.rope_positions[0].item<std::int64_t>() == 6 * page_size);
        REQUIRE((list_ptrs(table, 1, 0) == block_ptrs_of_pages(1, 0, {0, 1, 3, 4, 5})));
        REQUIRE(table.rope_positions[1].item<std::int64_t>() == 5 * page_size);
    }

    SECTION("after the eviction by score only the pages above the capacity go") {
        const std::vector<block_descriptor> one_head{kv_layout(0, 1)};
        request_table one_head_table = make_table(one_head, communicator());
        set_two_evicting_kv_layouts(one_head_table, one_head);
        set_capacity_pages(one_head_table, 0, 9);

        const request_table expected = evict_and_expect(one_head_table, {0, scratch_request_slot});

        REQUIRE(table_mismatch(one_head_table, expected) == "");
        REQUIRE((list_ptrs(one_head_table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 4, 5, 6, 7, 8, 9})));
        REQUIRE((list_pages(one_head_table, 0, 0) == page_range(0, 7)));
    }
}

TEST_CASE("the compaction moves the remaining blocks up with their mass and clears the mass after them") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(23);
    set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
    set_history(table, 0, 10);
    set_blocks(table, 0, 0, page_range(0, 10));
    density_rows densities = random_densities(10, 2, generator);
    for (const std::int64_t page : {2, 3}) {
        densities[page] = {0.05, 0.1};
    }
    for (const std::int64_t page : {1, 4, 5, 6}) {
        densities[page] = {3.0, 3.5};
    }
    set_mass(table, 0, 0, densities, random_norms(10, generator));
    set_unit_moments(table, 0, 0);
    const std::vector<float> sums = host_copy<float>(table.mass_sums[0]);
    const std::vector<float> norms = host_copy<float>(table.mass_norms[0]);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    const std::vector<std::int64_t> kept_pages{0, 1, 4, 5, 6, 7, 8, 9};
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, kept_pages)));
    std::vector<float> expected_sums(32, 0.0F);
    std::vector<float> expected_norms(16, 0.0F);
    for (std::size_t j = 0; j < kept_pages.size(); j++) {
        const auto page = static_cast<std::size_t>(kept_pages[j]);
        expected_norms[j] = norms[page];
        expected_sums[2 * j] = sums[2 * page];
        expected_sums[2 * j + 1] = sums[2 * page + 1];
    }
    REQUIRE((host_copy<float>(table.mass_sums[0]) == expected_sums));
    REQUIRE((host_copy<float>(table.mass_norms[0]) == expected_norms));
}

TEST_CASE("one call evicts two requests with different policies and changes no other request slot") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = one_kv_layout();
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(29);
    for (const std::int64_t request_slot : {0, 1, 2}) {
        set_history(table, request_slot, 10);
        set_blocks(table, request_slot, 0, page_range(0, 10));
        set_mass(table, request_slot, 0, random_densities(10, 2, generator), random_norms(10, generator));
        set_unit_moments(table, request_slot, 0);
    }
    set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
    set_policy(table, 1, 8, 2, 2, 0, 0.0, 2);
    set_policy(table, 2, 4, 0, 2, 7, -1.0, 3);
    const request_table before = copy_table(table, host_device);
    const std::vector<std::int32_t> evicting_request_slots{2, 0, scratch_request_slot};

    std::vector<request_table> expected = evict_on_host(std::span(&table, 1), evicting_request_slots);
    evict_pages(
        table,
        make_evicting_request_slots(evicting_request_slots),
        communicator(),
        c10::cuda::getCurrentCUDAStream()
    );

    REQUIRE(table_mismatch(table, expected.front()) == "");
    REQUIRE(list_ptrs(table, 0, 0).size() < 10);
    REQUIRE(list_ptrs(table, 2, 0).size() <= 6);
    const std::vector<at::Tensor> fields = table_fields(table);
    const std::vector<at::Tensor> fields_before = table_fields(before);
    for (std::size_t field = 0; field < fields.size(); field++) {
        if (fields[field].dim() >= 1 && fields[field].size(0) == table.block_counts.size(0)) {
            REQUIRE(
                at::equal(
                    fields[field][1].cpu().contiguous().flatten().view(at::kByte),
                    fields_before[field][1].contiguous().flatten().view(at::kByte)
                )
            );
            REQUIRE(
                at::equal(
                    fields[field][scratch_request_slot].cpu().contiguous().flatten().view(at::kByte),
                    fields_before[field][scratch_request_slot].contiguous().flatten().view(at::kByte)
                )
            );
        }
    }
}

TEST_CASE("two ranks with a replica of one kv layout evict the same pages by the larger score of the two") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<block_descriptor>> descriptors(2, one_kv_layout());
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> tables = make_rank_tables(descriptors, communicators);
    std::mt19937 generator(31);
    const std::vector<float> norms = random_norms(10, generator);
    for (std::size_t rank = 0; rank < 2; rank++) {
        request_table& table = tables[rank];
        density_rows densities = random_densities(10, 2, generator);
        densities[3] = {0.05, 0.1};
        densities[5] = rank == 0 ? std::vector<double>{3.0, 0.1} : std::vector<double>{0.05, 0.1};
        set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
        set_history(table, 0, 10);
        set_blocks(table, 0, 0, page_range(0, 10));
        set_mass(table, 0, 0, densities, norms);
        set_unit_moments(table, 0, 0);
    }
    const std::vector<std::int32_t> evicting_request_slots{0, scratch_request_slot};
    const std::vector<request_table> expected = evict_on_host(tables, evicting_request_slots);

    evict_on_ranks(tables, communicators, evicting_request_slots);

    REQUIRE(table_mismatch(tables[0], expected[0]) == "");
    REQUIRE(table_mismatch(tables[1], expected[1]) == "");
    REQUIRE((list_ptrs(tables[0], 0, 0) == list_ptrs(tables[1], 0, 0)));
    const std::vector<std::int64_t> ptrs = list_ptrs(tables[0], 0, 0);
    REQUIRE(std::ranges::find(ptrs, block_ptr(0, 0, 3)) == ptrs.end());
    REQUIRE(std::ranges::find(ptrs, block_ptr(0, 0, 5)) != ptrs.end());
    REQUIRE((list_pages(tables[0], 0, 0) == list_pages(tables[1], 0, 0)));
    REQUIRE(at::equal(tables[0].score_counts.cpu(), tables[1].score_counts.cpu()));
    REQUIRE(at::equal(tables[0].score_means.cpu(), tables[1].score_means.cpu()));
    REQUIRE(at::equal(tables[0].score_m2s.cpu(), tables[1].score_m2s.cpu()));
    REQUIRE(at::equal(tables[0].rope_positions.cpu(), tables[1].rope_positions.cpu()));
}

TEST_CASE("two ranks without a shared kv layout keep a page that either of them keeps") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<block_descriptor>> descriptors{{kv_layout(0, 1)}, {kv_layout(1, 1)}};
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> tables = make_rank_tables(descriptors, communicators);
    const std::vector<std::set<std::int64_t>> low_pages{{2, 3}, {3, 5}};
    for (std::size_t rank = 0; rank < 2; rank++) {
        request_table& table = tables[rank];
        set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
        set_history(table, 0, 10);
        set_blocks(table, 0, 0, page_range(0, 10));
        set_mass(table, 0, 0, low_densities_at(10, low_pages[rank]), std::vector<float>(10, 1.0F));
        set_unit_moments(table, 0, 0);
    }
    const std::vector<std::int32_t> evicting_request_slots{0, scratch_request_slot};
    const std::vector<request_table> expected = evict_on_host(tables, evicting_request_slots);

    evict_on_ranks(tables, communicators, evicting_request_slots);

    REQUIRE(table_mismatch(tables[0], expected[0]) == "");
    REQUIRE(table_mismatch(tables[1], expected[1]) == "");
    REQUIRE((list_ptrs(tables[0], 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(tables[0], 0, 0) == std::vector<std::int64_t>{0, 1, 3, 4, 5, 6, 7, 8}));
    REQUIRE((list_ptrs(tables[1], 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 2, 4, 6, 7, 8, 9})));
    REQUIRE((list_pages(tables[1], 0, 0) == std::vector<std::int64_t>{0, 1, 2, 3, 5, 6, 7, 8}));
    REQUIRE(tables[0].rope_positions[0].item<std::int64_t>() == 9 * page_size);
    REQUIRE(tables[1].rope_positions[0].item<std::int64_t>() == 9 * page_size);
}

TEST_CASE("two evictions of equal tables give bitwise equal tables") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 3),
        kv_layout(1, 2),
        index_key_block_descriptor{.bytes = 64, .layout_id = 2, .followed_layout_ids = {0, 1}},
    };
    std::vector<request_table> tables;
    for (std::size_t run = 0; run < 2; run++) {
        request_table& table = tables.emplace_back(make_table(descriptors, communicator()));
        std::mt19937 generator(37);
        for (const std::int64_t request_slot : {0, 2}) {
            set_policy(table, request_slot, 8, 1, 3, 13, 0.5, 2);
            set_history(table, request_slot, 16);
            for (const std::int64_t d : {0, 1, 2}) {
                set_blocks(table, request_slot, d, page_range(0, 16));
            }
            set_mass(table, request_slot, 0, random_densities(16, 3, generator), random_norms(16, generator));
            set_mass(table, request_slot, 1, random_densities(16, 2, generator), random_norms(16, generator));
            set_unit_moments(table, request_slot, 0);
            set_unit_moments(table, request_slot, 1);
        }
        evict_pages(table, make_evicting_request_slots({2, 0}), communicator(), c10::cuda::getCurrentCUDAStream());
    }

    REQUIRE(list_ptrs(tables[0], 0, 0).size() < 16);
    REQUIRE(bitwise_equal_tables(tables[0], tables[1]));
}

TEST_CASE("an eviction of two ranks that a CUDA graph captures and replays equals the eager eviction") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<block_descriptor>> descriptors{
        {kv_layout(0, 2), kv_layout(2, 1)},
        {kv_layout(0, 1), kv_layout(1, 1)},
    };
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> eager_tables = make_rank_tables(descriptors, communicators);
    std::mt19937 generator(41);
    for (std::size_t rank = 0; rank < 2; rank++) {
        request_table& table = eager_tables[rank];
        for (const std::int64_t request_slot : {0, 1}) {
            set_policy(table, request_slot, 8, 1, 3, request_slot == 0 ? 0 : 7, 0.0, 2);
            set_history(table, request_slot, 12);
            for (const std::int64_t d : {0, 1}) {
                set_blocks(table, request_slot, d, page_range(0, 12));
                set_mass(
                    table,
                    request_slot,
                    d,
                    random_densities(12, host_layouts(table).heads(d), generator),
                    random_norms(12, generator)
                );
                set_unit_moments(table, request_slot, d);
            }
        }
    }
    std::vector<request_table> replayed_tables;
    for (std::size_t rank = 0; rank < 2; rank++) {
        replayed_tables.push_back(copy_table(eager_tables[rank], device));
    }
    const at::Tensor evicting_request_slots = make_evicting_request_slots({1, 0});
    c10::cuda::device_synchronize();

    run_on_ranks(2, [&](std::size_t rank) {
        const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
        evict_pages(eager_tables[rank], evicting_request_slots, communicators[rank], stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        evict_pages(replayed_tables[rank], evicting_request_slots, communicators[rank], stream);
        graph.capture_end();
        graph.replay();
        stream.synchronize();
    });

    REQUIRE(list_ptrs(eager_tables[0], 0, 0).size() < 12);
    REQUIRE(bitwise_equal_tables(eager_tables[0], replayed_tables[0]));
    REQUIRE(bitwise_equal_tables(eager_tables[1], replayed_tables[1]));
}

TEST_CASE("a request of 600 pages evicts the pages below the threshold over its whole list and its follower follows") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 2),
        index_key_block_descriptor{.bytes = 64, .layout_id = 1, .followed_layout_ids = {0}},
    };
    request_table table = make_long_table(descriptors);
    std::mt19937 generator(43);
    set_policy(table, 0, 40, 1, 10, 0, 0.0, 2);
    set_history(table, 0, 600);
    set_blocks(table, 0, 0, page_range(0, 600));
    set_blocks(table, 0, 1, page_range(0, 600));
    density_rows densities = random_densities(600, 2, generator);
    for (std::int64_t page = 3; page < 590; page += 7) {
        densities[page] = {0.05, 0.1};
    }
    set_mass(table, 0, 0, densities, random_norms(600, generator));
    set_zero_norm(table, 0, 0, 500);
    set_unit_moments(table, 0, 0);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    const std::vector<std::int64_t> ptrs = list_ptrs(table, 0, 0);
    REQUIRE(ptrs.size() <= 600 - 84);
    for (const std::int64_t page : {3, 297, 500, 584}) {
        REQUIRE(std::ranges::find(ptrs, block_ptr(0, 0, page)) == ptrs.end());
    }
    REQUIRE((list_pages(table, 0, 0) == page_range(0, static_cast<std::int64_t>(ptrs.size()))));
    REQUIRE((list_pages(table, 0, 1) == list_pages(table, 0, 0)));
    REQUIRE(table.rope_positions[0].item<std::int64_t>() == static_cast<std::int64_t>(ptrs.size()) * page_size);
}

TEST_CASE("a kv layout of 300 query heads samples and evicts like the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{kv_layout(0, 300)};
    request_table table = make_table(descriptors, communicator());
    std::mt19937 generator(47);
    set_policy(table, 0, 16, 1, 4, 0, 0.0, 2);
    set_history(table, 0, 12);
    set_blocks(table, 0, 0, page_range(0, 12));
    density_rows densities = random_densities(12, 300, generator);
    densities[3] = std::vector<double>(300, 0.05);
    set_mass(table, 0, 0, densities, random_norms(12, generator));
    set_unit_moments(table, 0, 0);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE(table.density_counts[0][0].item<std::int64_t>() == 105);
    const std::vector<std::int64_t> ptrs = list_ptrs(table, 0, 0);
    REQUIRE(std::ranges::find(ptrs, block_ptr(0, 0, 3)) == ptrs.end());
}

TEST_CASE("a follower of a sliding window layout keeps a block while the sliding window layout has the page") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 1),
        sliding_window_block_descriptor{.bytes = 64, .layout_id = 1, .window_size = 8},
        index_key_block_descriptor{.bytes = 64, .layout_id = 2, .followed_layout_ids = {1}},
    };
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 2) == block_ptrs_of_pages(0, 2, {7, 8, 9})));
    REQUIRE((list_pages(table, 0, 2) == list_pages(table, 0, 1)));
}

TEST_CASE(
    "a layout of a follower kind that follows no layout keeps its blocks under the mass rule but not the age rule"
) {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors{
        kv_layout(0, 1),
        hidden_state_block_descriptor{.bytes = 64, .layout_id = 1, .followed_layout_ids = {}},
    };
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);
    set_capacity_pages(table, 0, 11);

    const request_table expected = evict_and_expect(table, {0, scratch_request_slot});

    REQUIRE(table_mismatch(table, expected) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(table, 0, 1) == block_ptrs_of_pages(0, 1, {0, 2, 3, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_pages(table, 0, 1) == page_range(0, 9)));
}

TEST_CASE("an engine without evicting requests evicts nothing") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<block_descriptor> descriptors = two_kv_layouts();
    request_table table = make_table(descriptors, communicator());
    set_two_evicting_kv_layouts(table, descriptors);
    const request_table before = copy_table(table, device);

    evict_pages(table, make_evicting_request_slots({}), communicator(), c10::cuda::getCurrentCUDAStream());

    REQUIRE(bitwise_equal_tables(table, before));
}

TEST_CASE("replicas whose scores need two gathers evict by the larger score of the two ranks") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    engine_shape shape = eviction_shape(2);
    shape.max_context_window = 65536 * static_cast<std::size_t>(page_size);
    const std::vector<std::vector<block_descriptor>> descriptors{
        {kv_layout(0, 1), kv_layout(1, 1), kv_layout(2, 1)},
        {kv_layout(2, 1), kv_layout(1, 1), kv_layout(3, 1)},
    };
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> tables = make_rank_tables(descriptors, communicators, shape);
    const std::size_t layout_bytes = 2 * 2 * 65536 * sizeof(double);
    REQUIRE(tables[0].has_replica_layouts);
    REQUIRE(communicators[0].captures_all_gather(2 * layout_bytes));
    REQUIRE_FALSE(communicators[0].captures_all_gather(3 * layout_bytes));
    const std::vector<std::vector<std::set<std::int64_t>>> low_pages{
        {{2}, {3, 4}, {5}},
        {{4, 5}, {3}, {2}},
    };
    for (std::size_t rank = 0; rank < 2; rank++) {
        request_table& table = tables[rank];
        set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
        set_history(table, 0, 10);
        for (const std::int64_t d : {0, 1, 2}) {
            set_blocks(table, 0, d, page_range(0, 10));
            set_mass(table, 0, d, low_densities_at(10, low_pages[rank][d]), std::vector<float>(10, 1.0F));
            set_unit_moments(table, 0, d);
        }
    }
    const std::vector<std::int32_t> evicting_request_slots{0, scratch_request_slot};
    const std::vector<request_table> expected = evict_on_host(tables, evicting_request_slots);

    evict_on_ranks(tables, communicators, evicting_request_slots);

    REQUIRE(table_mismatch(tables[0], expected[0]) == "");
    REQUIRE(table_mismatch(tables[1], expected[1]) == "");
    REQUIRE((list_ptrs(tables[0], 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 3, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(tables[0], 0, 1) == block_ptrs_of_pages(0, 1, {0, 1, 2, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(tables[1], 0, 1) == block_ptrs_of_pages(0, 1, {0, 1, 2, 4, 5, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(tables[0], 0, 2) == block_ptrs_of_pages(0, 2, {0, 1, 2, 3, 4, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(tables[1], 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 2, 3, 4, 6, 7, 8, 9})));
    REQUIRE((list_ptrs(tables[1], 0, 2) == block_ptrs_of_pages(0, 2, {0, 1, 3, 4, 5, 6, 7, 8, 9})));
}

TEST_CASE("ranks without a shared kv layout queue no all-gather") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    const std::vector<std::vector<block_descriptor>> descriptors{{kv_layout(0, 1)}, {kv_layout(1, 1)}};
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> tables = make_rank_tables(descriptors, communicators);
    REQUIRE_FALSE(tables[0].has_replica_layouts);
    request_table& table = tables[0];
    set_policy(table, 0, 8, 1, 3, 0, 0.0, 2);
    set_history(table, 0, 10);
    set_blocks(table, 0, 0, page_range(0, 10));
    set_mass(table, 0, 0, low_densities_at(10, {2, 3}), std::vector<float>(10, 1.0F));
    set_unit_moments(table, 0, 0);
    const std::vector<std::int32_t> evicting_request_slots{0, scratch_request_slot};
    const std::vector<request_table> expected = evict_on_host(std::span(&table, 1), evicting_request_slots);
    const at::Tensor request_slots = make_evicting_request_slots(evicting_request_slots);
    c10::cuda::device_synchronize();

    // Rank 1 queues only the all-reduce of an empty page mask, so a gather of rank 0 would wait forever.
    run_on_ranks(2, [&](std::size_t rank) {
        if (rank == 0) {
            evict_pages(table, request_slots, communicators[0], c10::cuda::getCurrentCUDAStream());
        } else {
            at::Tensor no_pages = at::zeros({2, 16}, at::device(device).dtype(at::kFloat));
            communicators[1].all_reduce(no_pages);
        }
    });

    REQUIRE(table_mismatch(table, expected.front()) == "");
    REQUIRE((list_ptrs(table, 0, 0) == block_ptrs_of_pages(0, 0, {0, 1, 4, 5, 6, 7, 8, 9})));
}

TEST_CASE("two ranks evict one request of 5 pages eagerly and in a replayed CUDA graph like the reference") {
    if (c10::cuda::device_count() == 0) {
        SKIP("no CUDA device");
    }
    engine_shape shape = eviction_shape(1);
    shape.max_context_window = 5 * static_cast<std::size_t>(page_size);
    const std::vector<std::vector<block_descriptor>> descriptors(2, one_kv_layout());
    const std::vector<communicator> communicators = communicator::make_on_one_device(device, 2);
    std::vector<request_table> eager_tables = make_rank_tables(descriptors, communicators, shape);
    std::mt19937 generator(53);
    for (request_table& table : eager_tables) {
        density_rows densities = random_densities(5, 2, generator);
        densities[2] = {0.05, 0.1};
        set_policy(table, 0, 4, 1, 1, 0, 0.0, 2);
        set_history(table, 0, 5);
        set_blocks(table, 0, 0, page_range(0, 5));
        set_mass(table, 0, 0, densities, random_norms(5, generator));
        set_unit_moments(table, 0, 0);
    }
    const std::vector<std::int32_t> evicting_request_slots{0};
    const std::vector<request_table> expected = evict_on_host(eager_tables, evicting_request_slots);
    std::vector<request_table> replayed_tables;
    for (std::size_t rank = 0; rank < 2; rank++) {
        replayed_tables.push_back(copy_table(eager_tables[rank], device));
    }
    const at::Tensor request_slots = make_evicting_request_slots(evicting_request_slots);
    c10::cuda::device_synchronize();

    run_on_ranks(2, [&](std::size_t rank) {
        const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream();
        evict_pages(eager_tables[rank], request_slots, communicators[rank], stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        evict_pages(replayed_tables[rank], request_slots, communicators[rank], stream);
        graph.capture_end();
        graph.replay();
        stream.synchronize();
    });

    for (std::size_t rank = 0; rank < 2; rank++) {
        REQUIRE(table_mismatch(eager_tables[rank], expected[rank]) == "");
        REQUIRE(bitwise_equal_tables(eager_tables[rank], replayed_tables[rank]));
        const std::vector<std::int64_t> ptrs = list_ptrs(eager_tables[rank], 0, 0);
        REQUIRE(std::ranges::find(ptrs, block_ptr(0, 0, 2)) == ptrs.end());
    }
}

TEST_CASE("normal_quantile is minus infinity at 0, plus infinity at 1 and 0 at one half") {
    REQUIRE(normal_quantile(0.0) == -std::numeric_limits<double>::infinity());
    REQUIRE(normal_quantile(1.0) == std::numeric_limits<double>::infinity());
    REQUIRE(std::abs(normal_quantile(0.5)) <= 1e-15);
}

TEST_CASE("normal_quantile is symmetric around one half") {
    for (const double probability : {1.0 / 1024, 0.015625, 0.0625, 0.125, 0.25, 0.375}) {
        REQUIRE(std::abs(normal_quantile(probability) + normal_quantile(1.0 - probability)) <= 1e-12);
    }
}

TEST_CASE("normal_quantile equals known quantiles of the standard normal distribution") {
    REQUIRE(std::abs(normal_quantile(0.975) - 1.959963984540054) <= 1e-12);
    REQUIRE(std::abs(normal_quantile(0.8) - 0.8416212335729143) <= 1e-12);
    REQUIRE(std::abs(normal_quantile(0.025) + 1.959963984540054) <= 1e-12);
    REQUIRE(std::abs(normal_quantile(0.001) + 3.090232306167813) <= 1e-12);
}

}  // namespace pulsarlm::core::testing
