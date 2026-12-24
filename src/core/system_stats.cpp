// src/core/system_stats.cpp - bounded host-only link/kernel statistics (CBO-03 CPU/dry part).
#include "basalt/core/system_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace basalt::core {
namespace {

template <typename T>
T percentile_nearest_rank(const std::vector<T>& values, uint64_t p_num, uint64_t p_den) {
    if (values.empty()) return T{};
    std::vector<T> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    const uint64_t n = static_cast<uint64_t>(sorted.size());
    uint64_t rank = (n * p_num + p_den - 1) / p_den;
    if (rank == 0) rank = 1;
    if (rank > n) rank = n;
    return sorted[static_cast<size_t>(rank - 1)];
}

bool link_row_matches(const LinkStats& row, const LinkKey& key) {
    return row.src_device_id == key.src_device_id && row.dst_device_id == key.dst_device_id &&
           row.path_kind == key.path_kind && row.size_bucket_bytes == key.size_bucket_bytes &&
           row.contention_regime == key.contention_regime;
}

bool kernel_row_matches(const KernelStats& row, const KernelKey& key) {
    return row.device_id == key.device_id && row.model_id == key.model_id &&
           row.kernel_id == key.kernel_id && row.operation == key.operation &&
           row.phase == key.phase && row.tensor_layout_id == key.tensor_layout_id &&
           row.quant_format == key.quant_format && row.rows_bucket == key.rows_bucket &&
           row.shape_id == key.shape_id;
}

void add_saturated(uint64_t& value, uint64_t increment, uint64_t& overflow) {
    if (std::numeric_limits<uint64_t>::max() - value < increment) {
        value = std::numeric_limits<uint64_t>::max();
        if (overflow != std::numeric_limits<uint64_t>::max()) ++overflow;
    } else {
        value += increment;
    }
}

}  // namespace

SystemStatsSnapshot::SystemStatsSnapshot(uint64_t generation_, uint64_t stats_epoch_,
                                         uint64_t overflow_count_, std::string topology_hash_,
                                         std::string engine_commit_, std::vector<LinkStats> links_,
                                         std::vector<KernelStats> kernels_)
    : generation(generation_),
      stats_epoch(stats_epoch_),
      overflow_count(overflow_count_),
      topology_hash(std::move(topology_hash_)),
      engine_commit(std::move(engine_commit_)),
      links(std::move(links_)),
      kernels(std::move(kernels_)) {}

const LinkStats* find_link(const SystemStatsSnapshot& snapshot, const LinkKey& key) {
    for (const LinkStats& row : snapshot.links) {
        if (link_row_matches(row, key)) return &row;
    }
    return nullptr;
}

const KernelStats* find_kernel(const SystemStatsSnapshot& snapshot, const KernelKey& key) {
    for (const KernelStats& row : snapshot.kernels) {
        if (kernel_row_matches(row, key)) return &row;
    }
    return nullptr;
}

SystemStatsCollector::SystemStatsCollector(SystemStatsConfig config)
    : topology_hash_(std::move(config.topology_hash)),
      engine_commit_(std::move(config.engine_commit)),
      link_capacity_(config.link_capacity),
      kernel_capacity_(config.kernel_capacity),
      samples_per_key_(config.samples_per_key) {
    if (topology_hash_.empty()) throw std::invalid_argument("system stats topology hash required");
    if (engine_commit_.empty()) throw std::invalid_argument("system stats engine commit required");
    if (link_capacity_ == 0 || kernel_capacity_ == 0)
        throw std::invalid_argument("system stats row capacities must be nonzero");
    if (samples_per_key_ == 0)
        throw std::invalid_argument("system stats samples_per_key must be nonzero");
    links_.reserve(link_capacity_);
    kernels_.reserve(kernel_capacity_);
}

const char* SystemStatsCollector::schema_version() { return "cbo-system-stats-v1"; }

bool SystemStatsCollector::valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
        default:
            return false;
    }
}

bool SystemStatsCollector::valid_path_kind(TransferPathKind kind) {
    switch (kind) {
        case TransferPathKind::pinned:
        case TransferPathKind::pageable:
        case TransferPathKind::p2p:
            return true;
        default:
            return false;
    }
}

bool SystemStatsCollector::valid_contention(ContentionRegime regime) {
    switch (regime) {
        case ContentionRegime::isolated:
        case ContentionRegime::concurrent_dma:
        case ContentionRegime::full_duplex:
        case ContentionRegime::cpu_compute:
            return true;
        default:
            return false;
    }
}

bool SystemStatsCollector::valid_quant_format(QuantFormat format) {
    switch (format) {
        case QuantFormat::mx_fp4:
        case QuantFormat::nv_fp4:
        case QuantFormat::mx_fp8:
        case QuantFormat::bf16:
        case QuantFormat::fp16:
        case QuantFormat::fp32:
            return true;
        default:
            return false;
    }
}

bool SystemStatsCollector::valid_link_key(const LinkKey& key) {
    if (key.src_device_id.empty() || key.dst_device_id.empty()) return false;
    if (key.src_device_id == key.dst_device_id) return false;  // links are not local compute
    if (!valid_path_kind(key.path_kind) || !valid_contention(key.contention_regime)) return false;
    return key.size_bucket_bytes > 0;
}

bool SystemStatsCollector::valid_link_sample(const LinkKey& key, const LinkSample& sample) {
    if (sample.actual_bytes == 0 || sample.actual_bytes > key.size_bucket_bytes) return false;
    return true;
}

bool SystemStatsCollector::valid_kernel_key(const KernelKey& key) {
    if (key.device_id.empty() || key.model_id.empty()) return false;
    if (key.kernel_id == 0 || key.operation == 0 || key.tensor_layout_id == 0 ||
        key.rows_bucket == 0)
        return false;
    if (!valid_phase(key.phase) || !valid_quant_format(key.quant_format)) return false;
    return true;
}

bool SystemStatsCollector::valid_kernel_sample(const KernelSample& sample) {
    if (!std::isfinite(sample.occupancy_ratio_sampled)) return false;
    if (sample.occupancy_ratio_sampled < 0.0 || sample.occupancy_ratio_sampled > 1.0) return false;
    return true;
}

bool SystemStatsCollector::same_link_key(const LinkEntry& entry, const LinkKey& key) {
    return entry.key.src_device_id == key.src_device_id &&
           entry.key.dst_device_id == key.dst_device_id && entry.key.path_kind == key.path_kind &&
           entry.key.size_bucket_bytes == key.size_bucket_bytes &&
           entry.key.contention_regime == key.contention_regime;
}

bool SystemStatsCollector::same_kernel_key(const KernelEntry& entry, const KernelKey& key) {
    return entry.key.device_id == key.device_id && entry.key.model_id == key.model_id &&
           entry.key.kernel_id == key.kernel_id && entry.key.operation == key.operation &&
           entry.key.phase == key.phase && entry.key.tensor_layout_id == key.tensor_layout_id &&
           entry.key.quant_format == key.quant_format &&
           entry.key.rows_bucket == key.rows_bucket && entry.key.shape_id == key.shape_id;
}

bool SystemStatsCollector::same_link_caps(const LinkCapabilities& a, const LinkCapabilities& b) {
    return a.p2p_supported == b.p2p_supported && a.pinned_supported == b.pinned_supported &&
           a.negotiated_gen == b.negotiated_gen && a.negotiated_lanes == b.negotiated_lanes;
}

bool SystemStatsCollector::same_kernel_fixed(const KernelEntry& entry, const KernelSample& sample) {
    return entry.workspace_bytes == sample.workspace_bytes &&
           entry.quality_gate_id == sample.quality_gate_id && entry.supported == sample.supported &&
           entry.hidden_dim == sample.hidden_dim &&
           entry.intermediate_dim == sample.intermediate_dim;
}

SystemStatsCollector::LinkEntry* SystemStatsCollector::find_link_entry(const LinkKey& key) {
    for (LinkEntry& entry : links_) {
        if (same_link_key(entry, key)) return &entry;
    }
    return nullptr;
}

SystemStatsCollector::KernelEntry* SystemStatsCollector::find_kernel_entry(const KernelKey& key) {
    for (KernelEntry& entry : kernels_) {
        if (same_kernel_key(entry, key)) return &entry;
    }
    return nullptr;
}

void SystemStatsCollector::note_overflow() {
    if (overflow_ != std::numeric_limits<uint64_t>::max()) ++overflow_;
}

bool SystemStatsCollector::record_link(const LinkKey& key, const LinkSample& sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid_link_key(key) || !valid_link_sample(key, sample)) return false;
    if (have_sample_time_ && sample.observed_ns < last_sample_ns_) return false;

    LinkEntry* entry = find_link_entry(key);
    if (entry == nullptr) {
        if (links_.size() >= link_capacity_) {
            note_overflow();
            return false;
        }
    } else if (!same_link_caps(entry->capabilities, sample.capabilities)) {
        return false;
    }
    if (entry != nullptr && entry->latencies.size() >= samples_per_key_) {
        note_overflow();
        return false;
    }

    const double bandwidth =
        sample.duration_ns == 0
            ? 0.0
            : static_cast<double>(sample.actual_bytes) * 1e9 / static_cast<double>(sample.duration_ns);
    if (!std::isfinite(bandwidth) || bandwidth < 0.0) return false;

    if (entry == nullptr) {
        links_.push_back(LinkEntry{});
        entry = &links_.back();
        entry->key = key;
        entry->stats_epoch = epoch_;
        entry->capabilities = sample.capabilities;
    }
    add_saturated(entry->measured_bytes, sample.actual_bytes, overflow_);
    add_saturated(entry->host_stage_bytes, sample.host_stage_bytes, overflow_);
    if (sample.in_flight_bytes > entry->in_flight_bytes)
        entry->in_flight_bytes = sample.in_flight_bytes;
    if (sample.active_transfers > entry->active_transfers)
        entry->active_transfers = sample.active_transfers;
    entry->last_sample_ns = sample.observed_ns;
    entry->latencies.push_back(sample.duration_ns);
    entry->queue_waits.push_back(sample.queue_wait_ns);
    entry->bandwidths.push_back(bandwidth);
    last_sample_ns_ = sample.observed_ns;
    have_sample_time_ = true;
    return true;
}

bool SystemStatsCollector::record_kernel(const KernelKey& key, const KernelSample& sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!valid_kernel_key(key) || !valid_kernel_sample(sample)) return false;
    if (have_sample_time_ && sample.observed_ns < last_sample_ns_) return false;

    KernelEntry* entry = find_kernel_entry(key);
    if (entry == nullptr) {
        if (kernels_.size() >= kernel_capacity_) {
            note_overflow();
            return false;
        }
    } else if (!same_kernel_fixed(*entry, sample)) {
        return false;
    }
    if (entry != nullptr && entry->times.size() >= samples_per_key_) {
        note_overflow();
        return false;
    }

    const double bandwidth =
        sample.duration_ns == 0
            ? 0.0
            : static_cast<double>(sample.measured_bytes) * 1e9 /
                  static_cast<double>(sample.duration_ns);
    const double flops_rate =
        sample.duration_ns == 0
            ? 0.0
            : static_cast<double>(sample.measured_flops) * 1e9 /
                  static_cast<double>(sample.duration_ns);
    if (!std::isfinite(bandwidth) || bandwidth < 0.0 || !std::isfinite(flops_rate) ||
        flops_rate < 0.0)
        return false;

    if (entry == nullptr) {
        kernels_.push_back(KernelEntry{});
        entry = &kernels_.back();
        entry->key = key;
        entry->stats_epoch = epoch_;
        entry->workspace_bytes = sample.workspace_bytes;
        entry->quality_gate_id = sample.quality_gate_id;
        entry->supported = sample.supported;
        entry->hidden_dim = sample.hidden_dim;
        entry->intermediate_dim = sample.intermediate_dim;
    }
    entry->last_sample_ns = sample.observed_ns;
    entry->times.push_back(sample.duration_ns);
    entry->launches.push_back(sample.launch_ns);
    entry->bandwidths.push_back(bandwidth);
    entry->flops_rates.push_back(flops_rate);
    entry->occupancies.push_back(sample.occupancy_ratio_sampled);
    last_sample_ns_ = sample.observed_ns;
    have_sample_time_ = true;
    return true;
}

LinkStats SystemStatsCollector::make_link_stats(const LinkEntry& entry) const {
    LinkStats row;
    row.stats_epoch = entry.stats_epoch;
    row.topology_hash = topology_hash_;
    row.src_device_id = entry.key.src_device_id;
    row.dst_device_id = entry.key.dst_device_id;
    row.path_kind = entry.key.path_kind;
    row.size_bucket_bytes = entry.key.size_bucket_bytes;
    row.contention_regime = entry.key.contention_regime;
    row.p2p_supported = entry.capabilities.p2p_supported;
    row.pinned_supported = entry.capabilities.pinned_supported;
    row.negotiated_gen = entry.capabilities.negotiated_gen;
    row.negotiated_lanes = entry.capabilities.negotiated_lanes;
    row.measured_bytes = entry.measured_bytes;
    row.sample_count = static_cast<uint64_t>(entry.latencies.size());
    row.latency_ns_p50 = percentile_nearest_rank(entry.latencies, 50, 100);
    row.latency_ns_p95 = percentile_nearest_rank(entry.latencies, 95, 100);
    row.bandwidth_bytes_per_s_p50 = percentile_nearest_rank(entry.bandwidths, 50, 100);
    row.bandwidth_bytes_per_s_p10 = percentile_nearest_rank(entry.bandwidths, 10, 100);
    row.queue_wait_ns_p95 = percentile_nearest_rank(entry.queue_waits, 95, 100);
    row.host_stage_bytes = entry.host_stage_bytes;
    row.in_flight_bytes = entry.in_flight_bytes;
    row.active_transfers = entry.active_transfers;
    row.last_sample_ns = entry.last_sample_ns;
    row.valid = !entry.latencies.empty();
    return row;
}

KernelStats SystemStatsCollector::make_kernel_stats(const KernelEntry& entry) const {
    KernelStats row;
    row.stats_epoch = entry.stats_epoch;
    row.engine_commit = engine_commit_;
    row.topology_hash = topology_hash_;
    row.device_id = entry.key.device_id;
    row.model_id = entry.key.model_id;
    row.kernel_id = entry.key.kernel_id;
    row.operation = entry.key.operation;
    row.phase = entry.key.phase;
    row.tensor_layout_id = entry.key.tensor_layout_id;
    row.quant_format = entry.key.quant_format;
    row.rows_bucket = entry.key.rows_bucket;
    row.shape_id = entry.key.shape_id;
    row.hidden_dim = entry.hidden_dim;
    row.intermediate_dim = entry.intermediate_dim;
    row.sample_count = static_cast<uint64_t>(entry.times.size());
    row.time_ns_p50 = percentile_nearest_rank(entry.times, 50, 100);
    row.time_ns_p95 = percentile_nearest_rank(entry.times, 95, 100);
    row.bandwidth_bytes_per_s = percentile_nearest_rank(entry.bandwidths, 50, 100);
    row.measured_flops_per_s = percentile_nearest_rank(entry.flops_rates, 50, 100);
    row.workspace_bytes = entry.workspace_bytes;
    row.launch_ns = percentile_nearest_rank(entry.launches, 50, 100);
    row.occupancy_ratio_sampled = percentile_nearest_rank(entry.occupancies, 50, 100);
    row.quality_gate_id = entry.quality_gate_id;
    row.supported = entry.supported;
    row.last_sample_ns = entry.last_sample_ns;
    row.valid = !entry.times.empty();
    return row;
}

SystemStatsSnapshot SystemStatsCollector::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<LinkStats> links;
    links.reserve(links_.size());
    for (const LinkEntry& entry : links_) links.push_back(make_link_stats(entry));
    std::vector<KernelStats> kernels;
    kernels.reserve(kernels_.size());
    for (const KernelEntry& entry : kernels_) kernels.push_back(make_kernel_stats(entry));
    if (generation_ == std::numeric_limits<uint64_t>::max()) {
        note_overflow();
    } else {
        ++generation_;
    }
    return SystemStatsSnapshot(generation_, epoch_, overflow_, topology_hash_, engine_commit_,
                               std::move(links), std::move(kernels));
}

void SystemStatsCollector::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    links_.clear();
    kernels_.clear();
    if (epoch_ != std::numeric_limits<uint64_t>::max()) ++epoch_;
    generation_ = 0;
    overflow_ = 0;
}

bool SystemStatsCollector::update_topology(const std::string& topology_hash,
                                           const std::string& engine_commit) {
    if (topology_hash.empty() || engine_commit.empty())
        throw std::invalid_argument("system stats topology/engine ids must be non-empty");
    std::lock_guard<std::mutex> lock(mutex_);
    if (topology_hash == topology_hash_ && engine_commit == engine_commit_) return false;
    topology_hash_ = topology_hash;
    engine_commit_ = engine_commit;
    links_.clear();
    kernels_.clear();
    if (epoch_ != std::numeric_limits<uint64_t>::max()) ++epoch_;
    generation_ = 0;
    overflow_ = 0;
    return true;
}

bool SystemStatsCollector::invalidate_kernel_layout(const std::string& model_id) {
    if (model_id.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t before = kernels_.size();
    kernels_.erase(std::remove_if(kernels_.begin(), kernels_.end(),
                                  [&model_id](const KernelEntry& entry) {
                                      return entry.key.model_id == model_id;
                                  }),
                   kernels_.end());
    return kernels_.size() != before;
}

size_t SystemStatsCollector::allocated_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t bytes = sizeof(SystemStatsCollector);
    const auto add_bytes = [&bytes](size_t count, size_t item_size) {
        if (item_size != 0 && count > (std::numeric_limits<size_t>::max() - bytes) / item_size) {
            bytes = std::numeric_limits<size_t>::max();
        } else {
            bytes += count * item_size;
        }
    };
    add_bytes(links_.capacity(), sizeof(LinkEntry));
    add_bytes(kernels_.capacity(), sizeof(KernelEntry));
    for (const LinkEntry& entry : links_) {
        add_bytes(entry.latencies.capacity(), sizeof(uint64_t));
        add_bytes(entry.queue_waits.capacity(), sizeof(uint64_t));
        add_bytes(entry.bandwidths.capacity(), sizeof(double));
    }
    for (const KernelEntry& entry : kernels_) {
        add_bytes(entry.times.capacity(), sizeof(uint64_t));
        add_bytes(entry.launches.capacity(), sizeof(uint64_t));
        add_bytes(entry.bandwidths.capacity(), sizeof(double));
        add_bytes(entry.flops_rates.capacity(), sizeof(double));
        add_bytes(entry.occupancies.capacity(), sizeof(double));
    }
    return bytes;
}

}  // namespace basalt::core
