// src/core/cbo03_passive_ingress.cpp - bounded dry-only CBO-03 passive ingress.
#include "basalt/core/cbo03_passive_ingress.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "passive ingress ring requires lock-free 64-bit atomics");

namespace basalt::core {
namespace {

bool token_char_allowed(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '.' || c == '_' || c == ':' || c == '-';
}

bool valid_ingress_token(const Cbo03IngressToken& token) {
    size_t length = 0;
    while (length < kCbo03IngressTokenBytes && token.bytes[length] != '\0') {
        if (!token_char_allowed(token.bytes[length])) return false;
        ++length;
    }
    if (length == 0 || length == kCbo03IngressTokenBytes) return false;
    for (size_t i = length + 1; i < kCbo03IngressTokenBytes; ++i) {
        if (token.bytes[i] != '\0') return false;
    }
    return true;
}

bool valid_duration_source(Cbo03DurationSource source) {
    switch (source) {
        case Cbo03DurationSource::same_device_event:
        case Cbo03DurationSource::host_observed_completion:
            return true;
        default:
            return false;
    }
}

bool valid_ingress_path_kind(TransferPathKind kind) {
    switch (kind) {
        case TransferPathKind::pinned:
        case TransferPathKind::pageable:
        case TransferPathKind::p2p:
            return true;
        default:
            return false;
    }
}

bool valid_ingress_contention(ContentionRegime regime) {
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

bool valid_ingress_phase(ExpertPhase phase) {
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

bool valid_ingress_quant_format(QuantFormat format) {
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

bool valid_link_record(const Cbo03LinkRecord& record) {
    if (!valid_ingress_token(record.src_device_id) ||
        !valid_ingress_token(record.dst_device_id)) {
        return false;
    }
    // Compare canonical tokens without allocating: both are validated NUL-terminated.
    bool same_devices = true;
    for (size_t i = 0; i < kCbo03IngressTokenBytes; ++i) {
        if (record.src_device_id.bytes[i] != record.dst_device_id.bytes[i]) {
            same_devices = false;
            break;
        }
    }
    if (same_devices) return false;
    if (!valid_ingress_path_kind(record.path_kind)) return false;
    if (!valid_ingress_contention(record.contention_regime)) return false;
    if (record.size_bucket_bytes == 0) return false;
    if (record.actual_bytes == 0 || record.actual_bytes > record.size_bucket_bytes) return false;
    if (!valid_duration_source(record.duration_source)) return false;
    return true;
}

bool valid_kernel_record(const Cbo03KernelRecord& record) {
    if (!valid_ingress_token(record.device_id) || !valid_ingress_token(record.model_id)) {
        return false;
    }
    if (record.kernel_id == 0 || record.operation == 0 || record.tensor_layout_id == 0 ||
        record.rows_bucket == 0) {
        return false;
    }
    if (!valid_ingress_phase(record.phase)) return false;
    if (!valid_ingress_quant_format(record.quant_format)) return false;
    if (record.quality_gate_id == 0) return false;
    if (record.hidden_dim == 0 || record.intermediate_dim == 0) return false;
    if (!std::isfinite(record.occupancy_ratio_sampled)) return false;
    if (record.occupancy_ratio_sampled < 0.0 || record.occupancy_ratio_sampled > 1.0) return false;
    if (!valid_duration_source(record.duration_source)) return false;
    return true;
}

std::string token_string(const Cbo03IngressToken& token) {
    size_t length = 0;
    while (length < kCbo03IngressTokenBytes && token.bytes[length] != '\0') ++length;
    return std::string(token.bytes, length);
}

void bump_saturated(std::atomic<uint64_t>& counter) {
    uint64_t current = counter.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = cbo03_ingress_saturating_increment(current);
        if (counter.compare_exchange_weak(current, next, std::memory_order_relaxed,
                                          std::memory_order_relaxed)) {
            return;
        }
    }
}

}  // namespace

const char* cbo03_passive_ingress_schema_version() { return "cbo03-passive-ingress-v1"; }

uint64_t cbo03_ingress_saturating_increment(uint64_t value) {
    return value == std::numeric_limits<uint64_t>::max() ? value : value + 1;
}

Cbo03PassiveIngress::Cbo03PassiveIngress(const Cbo03PassiveIngressConfig& config)
    : link_capacity_(config.link_capacity), kernel_capacity_(config.kernel_capacity) {
    if (link_capacity_ == 0 || kernel_capacity_ == 0) {
        throw std::invalid_argument("passive ingress capacities must be nonzero");
    }
    link_slots_.resize(link_capacity_);
    kernel_slots_.resize(kernel_capacity_);
}

const char* Cbo03PassiveIngress::schema_version() {
    return cbo03_passive_ingress_schema_version();
}

Cbo03PushResult Cbo03PassiveIngress::push_link(const Cbo03LinkRecord& record) {
    if (!valid_link_record(record)) {
        bump_saturated(links_rejected_);
        return Cbo03PushResult::rejected_invalid;
    }
    const uint64_t head = link_head_.load(std::memory_order_relaxed);
    const uint64_t tail = link_tail_.load(std::memory_order_acquire);
    if (head == std::numeric_limits<uint64_t>::max() || tail > head ||
        head - tail >= static_cast<uint64_t>(link_capacity_)) {
        bump_saturated(links_dropped_);
        return Cbo03PushResult::dropped_full;
    }
    link_slots_[static_cast<size_t>(head % static_cast<uint64_t>(link_capacity_))] = record;
    link_head_.store(head + 1, std::memory_order_release);
    return Cbo03PushResult::accepted;
}

Cbo03PushResult Cbo03PassiveIngress::push_kernel(const Cbo03KernelRecord& record) {
    if (!valid_kernel_record(record)) {
        bump_saturated(kernels_rejected_);
        return Cbo03PushResult::rejected_invalid;
    }
    const uint64_t head = kernel_head_.load(std::memory_order_relaxed);
    const uint64_t tail = kernel_tail_.load(std::memory_order_acquire);
    if (head == std::numeric_limits<uint64_t>::max() || tail > head ||
        head - tail >= static_cast<uint64_t>(kernel_capacity_)) {
        bump_saturated(kernels_dropped_);
        return Cbo03PushResult::dropped_full;
    }
    kernel_slots_[static_cast<size_t>(head % static_cast<uint64_t>(kernel_capacity_))] = record;
    kernel_head_.store(head + 1, std::memory_order_release);
    return Cbo03PushResult::accepted;
}

size_t Cbo03PassiveIngress::drain_links(SystemStatsCollector& collector, size_t max_records) {
    if (max_records == 0) return 0;
    uint64_t tail = link_tail_.load(std::memory_order_relaxed);
    size_t processed = 0;
    while (processed < max_records) {
        const uint64_t head = link_head_.load(std::memory_order_acquire);
        if (tail >= head) break;
        const Cbo03LinkRecord record =
            link_slots_[static_cast<size_t>(tail % static_cast<uint64_t>(link_capacity_))];
        LinkKey key;
        key.src_device_id = token_string(record.src_device_id);
        key.dst_device_id = token_string(record.dst_device_id);
        key.path_kind = record.path_kind;
        key.size_bucket_bytes = record.size_bucket_bytes;
        key.contention_regime = record.contention_regime;
        LinkSample sample;
        sample.observed_ns = record.observed_ns;
        sample.actual_bytes = record.actual_bytes;
        sample.duration_ns = record.duration_ns;
        sample.queue_wait_ns = record.queue_wait_ns;
        sample.host_stage_bytes = record.host_stage_bytes;
        sample.in_flight_bytes = record.in_flight_bytes;
        sample.active_transfers = record.active_transfers;
        sample.capabilities = record.capabilities;
        if (!collector.record_link(key, sample)) bump_saturated(links_collector_rejected_);
        tail += 1;
        link_tail_.store(tail, std::memory_order_release);
        ++processed;
    }
    return processed;
}

size_t Cbo03PassiveIngress::drain_kernels(SystemStatsCollector& collector, size_t max_records) {
    if (max_records == 0) return 0;
    uint64_t tail = kernel_tail_.load(std::memory_order_relaxed);
    size_t processed = 0;
    while (processed < max_records) {
        const uint64_t head = kernel_head_.load(std::memory_order_acquire);
        if (tail >= head) break;
        const Cbo03KernelRecord record =
            kernel_slots_[static_cast<size_t>(tail % static_cast<uint64_t>(kernel_capacity_))];
        KernelKey key;
        key.device_id = token_string(record.device_id);
        key.model_id = token_string(record.model_id);
        key.kernel_id = record.kernel_id;
        key.operation = record.operation;
        key.phase = record.phase;
        key.tensor_layout_id = record.tensor_layout_id;
        key.quant_format = record.quant_format;
        key.rows_bucket = record.rows_bucket;
        key.shape_id = record.shape_id;
        KernelSample sample;
        sample.observed_ns = record.observed_ns;
        sample.duration_ns = record.duration_ns;
        sample.launch_ns = record.launch_ns;
        sample.workspace_bytes = record.workspace_bytes;
        sample.measured_bytes = record.measured_bytes;
        sample.measured_flops = record.measured_flops;
        sample.occupancy_ratio_sampled = record.occupancy_ratio_sampled;
        sample.quality_gate_id = record.quality_gate_id;
        sample.supported = record.supported;
        sample.hidden_dim = record.hidden_dim;
        sample.intermediate_dim = record.intermediate_dim;
        if (!collector.record_kernel(key, sample)) bump_saturated(kernels_collector_rejected_);
        tail += 1;
        kernel_tail_.store(tail, std::memory_order_release);
        ++processed;
    }
    return processed;
}

uint64_t Cbo03PassiveIngress::pending_links() const {
    const uint64_t tail = link_tail_.load(std::memory_order_acquire);
    const uint64_t head = link_head_.load(std::memory_order_acquire);
    return head >= tail ? head - tail : 0;
}

uint64_t Cbo03PassiveIngress::pending_kernels() const {
    const uint64_t tail = kernel_tail_.load(std::memory_order_acquire);
    const uint64_t head = kernel_head_.load(std::memory_order_acquire);
    return head >= tail ? head - tail : 0;
}

Cbo03PassiveIngressStats Cbo03PassiveIngress::stats() const {
    Cbo03PassiveIngressStats stats;
    stats.links_dropped = links_dropped_.load(std::memory_order_relaxed);
    stats.links_rejected = links_rejected_.load(std::memory_order_relaxed);
    stats.links_collector_rejected = links_collector_rejected_.load(std::memory_order_relaxed);
    stats.kernels_dropped = kernels_dropped_.load(std::memory_order_relaxed);
    stats.kernels_rejected = kernels_rejected_.load(std::memory_order_relaxed);
    stats.kernels_collector_rejected = kernels_collector_rejected_.load(std::memory_order_relaxed);
    return stats;
}

size_t Cbo03PassiveIngress::allocated_bytes() const {
    const size_t max = std::numeric_limits<size_t>::max();
    size_t bytes = sizeof(Cbo03PassiveIngress);
    const auto add_bytes = [&bytes, max](size_t count, size_t item_size) {
        if (item_size != 0 && count > (max - bytes) / item_size) {
            bytes = max;
        } else {
            bytes += count * item_size;
        }
    };
    add_bytes(link_slots_.capacity(), sizeof(Cbo03LinkRecord));
    add_bytes(kernel_slots_.capacity(), sizeof(Cbo03KernelRecord));
    return bytes;
}

}  // namespace basalt::core
