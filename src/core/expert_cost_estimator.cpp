// src/core/expert_cost_estimator.cpp - pure CBO-05 host cost estimator/cost DAG.
#include "basalt/core/expert_cost_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-expert-cost-estimator-v1";
constexpr double kNsPerSecond = 1e9;

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

bool valid_path_kind(TransferPathKind kind) {
    switch (kind) {
        case TransferPathKind::pinned:
        case TransferPathKind::pageable:
        case TransferPathKind::p2p:
            return true;
    }
    return false;
}

bool valid_contention(ContentionRegime regime) {
    switch (regime) {
        case ContentionRegime::isolated:
        case ContentionRegime::concurrent_dma:
        case ContentionRegime::full_duplex:
        case ContentionRegime::cpu_compute:
            return true;
    }
    return false;
}

bool valid_quant_format(QuantFormat format) {
    switch (format) {
        case QuantFormat::mx_fp4:
        case QuantFormat::nv_fp4:
        case QuantFormat::mx_fp8:
        case QuantFormat::bf16:
        case QuantFormat::fp16:
        case QuantFormat::fp32:
            return true;
    }
    return false;
}

bool valid_link_key_shape(const LinkKey& key, std::string& err) {
    if (key.src_device_id.empty() || key.dst_device_id.empty()) {
        err = "link key requires non-empty src/dst device IDs";
        return false;
    }
    if (key.src_device_id == key.dst_device_id) {
        err = "link key src and dst must differ";
        return false;
    }
    if (!valid_path_kind(key.path_kind) || !valid_contention(key.contention_regime)) {
        err = "link key has invalid path_kind/contention_regime";
        return false;
    }
    if (key.size_bucket_bytes == 0) {
        err = "link key size_bucket_bytes must be nonzero";
        return false;
    }
    return true;
}

bool valid_path_request(const LinkPathRequest& path, const char* name, std::string& err) {
    if (!path.enabled) return true;
    if (!valid_link_key_shape(path.key, err)) {
        err = std::string(name) + ": " + err;
        return false;
    }
    if (path.bytes == 0 || path.bytes > path.key.size_bucket_bytes) {
        err = std::string(name) + ": bytes must be >0 and <= size bucket";
        return false;
    }
    return true;
}

bool valid_path_endpoints(const LinkPathRequest& path, const char* name, const std::string& src,
                          const std::string& dst, std::string& err) {
    if (!path.enabled) return true;
    if (src.empty() || dst.empty()) {
        err = std::string(name) + ": route device context missing for enabled path";
        return false;
    }
    if (path.key.src_device_id != src || path.key.dst_device_id != dst) {
        err = std::string(name) + ": link key endpoints do not match route device context";
        return false;
    }
    return true;
}

bool valid_kernel_key(const KernelKey& key) {
    if (key.device_id.empty() || key.model_id.empty()) return false;
    if (key.kernel_id == 0 || key.operation == 0 || key.tensor_layout_id == 0 ||
        key.rows_bucket == 0)
        return false;
    if (!valid_phase(key.phase) || !valid_quant_format(key.quant_format)) return false;
    return true;
}

KernelKey make_kernel_key(const RouteCostRequest& request, const std::string& device_id,
                          uint32_t kernel_id, uint32_t operation) {
    KernelKey key;
    key.device_id = device_id;
    key.model_id = request.model_id;
    key.kernel_id = kernel_id;
    key.operation = operation;
    key.phase = request.phase;
    key.tensor_layout_id = request.tensor_layout_id;
    key.quant_format = request.quant_format;
    key.rows_bucket = request.rows_bucket;
    key.shape_id = request.shape_id;
    return key;
}

struct LinkResourceKey {
    std::string src;
    std::string dst;
    TransferPathKind path = TransferPathKind::pinned;
    ContentionRegime contention = ContentionRegime::isolated;

    bool operator<(const LinkResourceKey& other) const {
        return std::tie(src, dst, path, contention) <
               std::tie(other.src, other.dst, other.path, other.contention);
    }
};

struct LinkUse {
    LinkResourceKey resource;
    double nominal_ns = 0.0;
    double conservative_ns = 0.0;
    uint64_t bytes = 0;
};

struct EvalDetail {
    CandidateCost cost;
    double selected_compute_ns = 0.0;
    double selected_transfer_ns = 0.0;
    double local_compute_ns = 0.0;
    double peer_compute_ns = 0.0;
    double cpu_compute_ns = 0.0;
    std::vector<LinkUse> links;
};

bool fail_candidate(CandidateCost& cost, CostReason reason) {
    const CostCandidateKind kind = cost.kind;
    cost = CandidateCost{};
    cost.kind = kind;
    cost.eligible = false;
    cost.reason = reason;
    return false;
}

bool lookup_kernel(const RouteCostRequest& request, const SystemStatsSnapshot& snapshot,
                   const std::string& device_id, uint32_t kernel_id, uint32_t operation,
                   const KernelStats*& out_row, CostReason& reason, std::string& err) {
    out_row = nullptr;
    const KernelKey key = make_kernel_key(request, device_id, kernel_id, operation);
    if (!valid_kernel_key(key)) {
        reason = CostReason::insufficient_stats;
        err = "kernel key has empty/invalid call context";
        return false;
    }
    const KernelStats* row = find_kernel(snapshot, key);
    if (row == nullptr || !row->valid || row->sample_count == 0) {
        reason = CostReason::insufficient_stats;
        err = "kernel measurement unknown (no row/samples)";
        return false;
    }
    if (row->topology_hash != snapshot.topology_hash ||
        row->engine_commit != snapshot.engine_commit ||
        row->stats_epoch != snapshot.stats_epoch) {
        reason = CostReason::stale_generation;
        err = "kernel row topology/engine/epoch mismatch";
        return false;
    }
    if (!row->supported) {
        reason = CostReason::unsupported_layout;
        err = "kernel path marked unsupported";
        return false;
    }
    if (row->quality_gate_id == 0) {
        reason = CostReason::insufficient_stats;
        err = "kernel quality gate id unknown (0)";
        return false;
    }
    if (row->time_ns_p95 < row->time_ns_p50) {
        reason = CostReason::insufficient_stats;
        err = "kernel p95 < p50";
        return false;
    }
    out_row = row;
    return true;
}

bool lookup_link(const LinkPathRequest& path, const SystemStatsSnapshot& snapshot, bool peer_path,
                 const LinkStats*& out_row, CostReason& reason, std::string& err) {
    out_row = nullptr;
    if (path.key.path_kind == TransferPathKind::p2p && !peer_path) {
        reason = CostReason::unsupported_layout;
        err = "p2p link key is only valid for peer paths";
        return false;
    }
    const LinkStats* row = find_link(snapshot, path.key);
    if (row == nullptr || !row->valid || row->sample_count == 0) {
        reason = CostReason::insufficient_stats;
        err = "link measurement unknown (no row/samples)";
        return false;
    }
    if (row->topology_hash != snapshot.topology_hash ||
        row->stats_epoch != snapshot.stats_epoch) {
        reason = CostReason::stale_generation;
        err = "link row topology/epoch mismatch";
        return false;
    }
    if (path.key.path_kind == TransferPathKind::p2p) {
        if (!row->p2p_supported) {
            reason = CostReason::peer_unavailable;
            err = "p2p path capability not supported";
            return false;
        }
    } else if (path.key.path_kind == TransferPathKind::pinned) {
        if (!row->pinned_supported) {
            reason = CostReason::unsupported_layout;
            err = "pinned host path not supported";
            return false;
        }
    }
    if (!(row->bandwidth_bytes_per_s_p50 > 0.0) ||
        !(row->bandwidth_bytes_per_s_p10 > 0.0) ||
        !std::isfinite(row->bandwidth_bytes_per_s_p50) ||
        !std::isfinite(row->bandwidth_bytes_per_s_p10) ||
        row->bandwidth_bytes_per_s_p10 > row->bandwidth_bytes_per_s_p50 ||
        row->latency_ns_p95 < row->latency_ns_p50) {
        reason = CostReason::insufficient_stats;
        err = "link bandwidth/latency percentiles invalid or unknown";
        return false;
    }
    out_row = row;
    return true;
}

bool make_link_use(const LinkPathRequest& path, const SystemStatsSnapshot& snapshot, bool peer_path,
                   LinkUse& out, CostReason& reason, std::string& err) {
    const LinkStats* row = nullptr;
    if (!lookup_link(path, snapshot, peer_path, row, reason, err)) return false;
    const double bytes = static_cast<double>(path.bytes);
    const double nominal = static_cast<double>(row->latency_ns_p50) +
                           bytes / row->bandwidth_bytes_per_s_p50 * kNsPerSecond +
                           static_cast<double>(row->queue_wait_ns_p95) +
                           static_cast<double>(path.extra_ns);
    const double conservative = static_cast<double>(row->latency_ns_p95) +
                                bytes / row->bandwidth_bytes_per_s_p10 * kNsPerSecond +
                                static_cast<double>(row->queue_wait_ns_p95) +
                                static_cast<double>(path.extra_ns);
    if (!finite_nonneg(nominal) || !finite_nonneg(conservative)) {
        reason = CostReason::insufficient_stats;
        err = "link cost is non-finite";
        return false;
    }
    out.resource = LinkResourceKey{path.key.src_device_id, path.key.dst_device_id,
                                   path.key.path_kind, path.key.contention_regime};
    out.nominal_ns = nominal;
    out.conservative_ns = conservative;
    out.bytes = path.bytes;
    return true;
}

void add_kernel_cost(const KernelStats& row, CandidateCost& cost) {
    cost.nominal_compute_ns = static_cast<double>(row.time_ns_p50) +
                              static_cast<double>(row.launch_ns);
    cost.conservative_compute_ns = static_cast<double>(row.time_ns_p95) +
                                   static_cast<double>(row.launch_ns);
    cost.workspace_bytes = row.workspace_bytes;
}

void add_link_cost(const LinkUse& use, CandidateCost& cost, EvalDetail& detail) {
    cost.nominal_transfer_ns += use.nominal_ns;
    cost.conservative_transfer_ns += use.conservative_ns;
    cost.transfer_bytes_per_load += static_cast<double>(use.bytes);
    detail.links.push_back(use);
}

EvalDetail evaluate_candidate(CostCandidateKind kind, const RouteCostRequest& request,
                              const SystemStatsSnapshot& snapshot, const CostEstimatorConfig& config) {
    EvalDetail detail;
    CandidateCost& cost = detail.cost;
    cost.kind = kind;

    bool enabled = false;
    switch (kind) {
        case CostCandidateKind::local:
            enabled = true;
            break;
        case CostCandidateKind::host_to_gpu:
            enabled = request.host_copy_enabled;
            break;
        case CostCandidateKind::cpu_execution:
            enabled = request.cpu_execution_enabled;
            break;
        case CostCandidateKind::peer_execution:
            enabled = request.peer_execution_enabled;
            break;
        case CostCandidateKind::peer_weight_copy:
            enabled = request.peer_weight_copy_enabled;
            break;
    }
    if (!enabled) {
        fail_candidate(cost, CostReason::not_requested);
        return detail;
    }

    CostReason reason = CostReason::accept;
    std::string err;
    const KernelStats* local_kernel = nullptr;
    const KernelStats* peer_kernel = nullptr;
    const KernelStats* cpu_kernel = nullptr;
    LinkUse host_link, activation_link, result_link, cpu_in_link, cpu_out_link, weight_link;

    switch (kind) {
        case CostCandidateKind::local:
            if (!lookup_kernel(request, snapshot, request.local_device_id, request.local_kernel_id,
                               request.local_operation, local_kernel, reason, err)) {
                fail_candidate(cost, reason);
                cost.low_confidence_fallback = false;
                return detail;
            }
            add_kernel_cost(*local_kernel, cost);
            break;
        case CostCandidateKind::host_to_gpu:
            if (!lookup_kernel(request, snapshot, request.local_device_id, request.local_kernel_id,
                               request.local_operation, local_kernel, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            if (!make_link_use(request.host_to_local, snapshot, false, host_link, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            add_kernel_cost(*local_kernel, cost);
            add_link_cost(host_link, cost, detail);
            cost.fixed_overhead_ns = request.host_unpack_ns;
            break;
        case CostCandidateKind::cpu_execution:
            if (!request.cpu_supported) {
                fail_candidate(cost, CostReason::unsupported_layout);
                return detail;
            }
            if (!lookup_kernel(request, snapshot, request.cpu_device_id, request.cpu_kernel_id,
                               request.cpu_operation, cpu_kernel, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            if (!make_link_use(request.local_to_cpu, snapshot, false, cpu_in_link, reason, err) ||
                !make_link_use(request.cpu_to_local, snapshot, false, cpu_out_link, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            add_kernel_cost(*cpu_kernel, cost);
            add_link_cost(cpu_in_link, cost, detail);
            add_link_cost(cpu_out_link, cost, detail);
            cost.fixed_overhead_ns = request.cpu_sync_ns;
            break;
        case CostCandidateKind::peer_execution:
            if (!lookup_kernel(request, snapshot, request.peer_device_id, request.peer_kernel_id,
                               request.peer_operation, peer_kernel, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            if (!make_link_use(request.local_to_peer, snapshot, true, activation_link, reason, err) ||
                !make_link_use(request.peer_to_local, snapshot, true, result_link, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            add_kernel_cost(*peer_kernel, cost);
            add_link_cost(activation_link, cost, detail);
            add_link_cost(result_link, cost, detail);
            cost.fixed_overhead_ns = request.peer_sync_ns;
            break;
        case CostCandidateKind::peer_weight_copy:
            if (!lookup_kernel(request, snapshot, request.local_device_id, request.local_kernel_id,
                               request.local_operation, local_kernel, reason, err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            if (!make_link_use(request.peer_to_local_weights, snapshot, true, weight_link, reason,
                               err)) {
                fail_candidate(cost, reason);
                return detail;
            }
            add_kernel_cost(*local_kernel, cost);
            add_link_cost(weight_link, cost, detail);
            break;
    }

    cost.nominal_ns = cost.nominal_compute_ns + cost.nominal_transfer_ns +
                      static_cast<double>(cost.fixed_overhead_ns);
    cost.conservative_ns = cost.conservative_compute_ns + cost.conservative_transfer_ns +
                           static_cast<double>(cost.fixed_overhead_ns);
    if (!finite_nonneg(cost.nominal_ns) || !finite_nonneg(cost.conservative_ns)) {
        fail_candidate(cost, CostReason::insufficient_stats);
        return detail;
    }
    cost.uncertainty_ns = std::max(0.0, cost.conservative_ns - cost.nominal_ns);
    cost.low_confidence_fallback = request.confidence < config.min_confidence;
    detail.selected_compute_ns = cost.low_confidence_fallback ? cost.conservative_compute_ns
                                                              : cost.nominal_compute_ns;
    detail.selected_transfer_ns = cost.low_confidence_fallback ? cost.conservative_transfer_ns
                                                               : cost.nominal_transfer_ns;
    cost.selected_ns = detail.selected_compute_ns + detail.selected_transfer_ns +
                       static_cast<double>(cost.fixed_overhead_ns);
    cost.horizon_selected_ns = cost.selected_ns * request.expected_distinct_loads;
    cost.total_transfer_bytes = cost.transfer_bytes_per_load * request.expected_distinct_loads;
    if (!finite_nonneg(cost.selected_ns) || !finite_nonneg(cost.uncertainty_ns) ||
        !finite_nonneg(cost.horizon_selected_ns) || !finite_nonneg(cost.total_transfer_bytes)) {
        fail_candidate(cost, CostReason::insufficient_stats);
        return detail;
    }
    cost.eligible = true;
    cost.reason = cost.low_confidence_fallback ? CostReason::insufficient_stats
                                               : CostReason::accept;

    switch (kind) {
        case CostCandidateKind::local:
        case CostCandidateKind::peer_weight_copy:
            detail.local_compute_ns = detail.selected_compute_ns;
            detail.peer_compute_ns = 0.0;
            detail.cpu_compute_ns = 0.0;
            break;
        case CostCandidateKind::host_to_gpu:
            detail.local_compute_ns = detail.selected_compute_ns;
            detail.peer_compute_ns = 0.0;
            detail.cpu_compute_ns = static_cast<double>(request.host_unpack_ns);
            break;
        case CostCandidateKind::peer_execution:
            detail.local_compute_ns = 0.0;
            detail.peer_compute_ns = detail.selected_compute_ns +
                                     static_cast<double>(request.peer_sync_ns);
            detail.cpu_compute_ns = 0.0;
            break;
        case CostCandidateKind::cpu_execution:
            detail.local_compute_ns = 0.0;
            detail.peer_compute_ns = 0.0;
            detail.cpu_compute_ns = detail.selected_compute_ns +
                                    static_cast<double>(request.cpu_sync_ns);
            break;
    }
    return detail;
}

CostReason combine_overall_reason(const std::vector<CandidateCost>& candidates,
                                  bool& low_confidence_any) {
    bool any_accept = false;
    bool any_insufficient = false;
    bool any_stale = false;
    bool any_peer = false;
    bool any_unsupported = false;
    low_confidence_any = false;
    for (const CandidateCost& candidate : candidates) {
        if (candidate.low_confidence_fallback) low_confidence_any = true;
        if (candidate.reason == CostReason::accept && candidate.eligible) any_accept = true;
        if (candidate.reason == CostReason::insufficient_stats) any_insufficient = true;
        if (candidate.reason == CostReason::stale_generation) any_stale = true;
        if (candidate.reason == CostReason::peer_unavailable) any_peer = true;
        if (candidate.reason == CostReason::unsupported_layout) any_unsupported = true;
    }
    if (any_accept) return CostReason::accept;
    if (any_stale) return CostReason::stale_generation;
    if (any_peer) return CostReason::peer_unavailable;
    if (any_unsupported) return CostReason::unsupported_layout;
    if (any_insufficient) return CostReason::insufficient_stats;
    return CostReason::not_requested;
}

}  // namespace

const char* expert_cost_schema_version() { return kSchema; }

const char* cost_reason_code(CostReason reason) {
    switch (reason) {
        case CostReason::accept:
            return "ACCEPT";
        case CostReason::insufficient_stats:
            return "INSUFFICIENT_STATS";
        case CostReason::unsupported_layout:
            return "UNSUPPORTED_LAYOUT";
        case CostReason::peer_unavailable:
            return "PEER_UNAVAILABLE";
        case CostReason::stale_generation:
            return "STALE_GENERATION";
        case CostReason::not_requested:
            return "NOT_REQUESTED";
    }
    return "UNKNOWN";
}

bool cold_presence_probability(double per_request_probability, uint64_t requests, double& out,
                               std::string& err) {
    if (!std::isfinite(per_request_probability) || per_request_probability < 0.0 ||
        per_request_probability > 1.0) {
        err = "cold per-request probability must be finite in [0,1]";
        return false;
    }
    if (requests == 0 || per_request_probability == 0.0) {
        out = 0.0;
        return true;
    }
    if (per_request_probability == 1.0) {
        out = 1.0;
        return true;
    }
    const double b = static_cast<double>(requests);
    const double p = -std::expm1(b * std::log1p(-per_request_probability));
    if (!finite_nonneg(p) || p > 1.0) {
        err = "cold presence probability computation invalid";
        return false;
    }
    out = p;
    return true;
}

bool forecast_demand_from_stats(const ExpertStats& stats, uint64_t observed_rounds,
                                const DemandFitParams& params, DemandForecast& out,
                                std::string& err) {
    if (!finite_nonneg(params.fast_time_weight) || !finite_nonneg(params.slow_time_weight) ||
        !finite_nonneg(params.fast_rounds_weight) || !finite_nonneg(params.slow_rounds_weight)) {
        err = "demand weights must be finite and >=0";
        return false;
    }
    const double weight_sum = params.fast_time_weight + params.slow_time_weight +
                              params.fast_rounds_weight + params.slow_rounds_weight;
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
        err = "demand weight sum must be >0 and finite";
        return false;
    }
    if (!finite_nonneg(params.layer_prior_rows_per_round) ||
        !(params.prior_strength > 0.0) || !std::isfinite(params.prior_strength) ||
        params.forecast_horizon_rounds == 0) {
        err = "demand prior/horizon parameters invalid";
        return false;
    }
    if (!std::isfinite(params.cold_per_request_probability) ||
        params.cold_per_request_probability < 0.0 ||
        params.cold_per_request_probability > 1.0) {
        err = "cold per-request probability must be finite in [0,1]";
        return false;
    }
    if (!(params.min_confidence > 0.0) || params.min_confidence > 1.0 ||
        !std::isfinite(params.min_confidence)) {
        err = "min_confidence must be finite in (0,1]";
        return false;
    }
    if (!finite_nonneg(stats.heat_time_fast) || !finite_nonneg(stats.heat_time_slow) ||
        !finite_nonneg(stats.heat_rounds_fast) || !finite_nonneg(stats.heat_rounds_slow)) {
        err = "collector heat fields must be finite and >=0";
        return false;
    }
    if (!std::isfinite(stats.confidence) || stats.confidence < 0.0 || stats.confidence > 1.0) {
        err = "collector confidence must be finite in [0,1]";
        return false;
    }
    const double weighted = params.fast_time_weight * stats.heat_time_fast +
                            params.slow_time_weight * stats.heat_time_slow +
                            params.fast_rounds_weight * stats.heat_rounds_fast +
                            params.slow_rounds_weight * stats.heat_rounds_slow;
    if (!finite_nonneg(weighted)) {
        err = "weighted heat is non-finite";
        return false;
    }
    const double rate = (weighted + params.prior_strength * params.layer_prior_rows_per_round) /
                        (weight_sum + params.prior_strength);
    if (!finite_nonneg(rate)) {
        err = "shrunk demand rate is non-finite";
        return false;
    }
    if (observed_rounds > 0 && stats.selected_rounds_total > observed_rounds) {
        err = "collector selected_rounds_total exceeds observed_rounds";
        return false;
    }
    double presence = params.cold_per_request_probability;
    if (observed_rounds > 0) {
        presence = static_cast<double>(stats.selected_rounds_total) /
                   static_cast<double>(observed_rounds);
    }
    double cold = 0.0;
    if (!cold_presence_probability(params.cold_per_request_probability, params.cold_requests,
                                   cold, err)) {
        return false;
    }
    const double horizon = static_cast<double>(params.forecast_horizon_rounds);
    const double expected_rows = horizon * rate;
    const double expected_loads = observed_rounds > 0 ? horizon * presence : cold;
    if (!finite_nonneg(expected_rows) || !finite_nonneg(expected_loads)) {
        err = "demand forecast is non-finite";
        return false;
    }
    out.weighted_heat_rows = weighted;
    out.rate_rows_per_round = rate;
    out.presence_per_round = presence;
    out.expected_routed_rows = expected_rows;
    out.expected_distinct_loads = expected_loads;
    out.cold_presence_probability = cold;
    out.confidence = stats.confidence;
    out.low_confidence = stats.confidence < params.min_confidence;
    out.sample_count = stats.sample_count;
    return true;
}

bool validate_route_request(const RouteCostRequest& request, const SystemStatsSnapshot& snapshot,
                            const CostEstimatorConfig& config, std::string& err) {
    if (!(config.min_confidence > 0.0) || config.min_confidence > 1.0 ||
        !std::isfinite(config.min_confidence)) {
        err = "estimator min_confidence must be finite in (0,1]";
        return false;
    }
    if (snapshot.topology_hash.empty() || snapshot.engine_commit.empty()) {
        err = "snapshot topology_hash/engine_commit missing";
        return false;
    }
    if (snapshot.overflow_count != 0) {
        err = "system stats snapshot reported overflow";
        return false;
    }
    if (request.model_id.empty()) {
        err = "route model_id required";
        return false;
    }
    if (!valid_phase(request.phase) || !valid_quant_format(request.quant_format)) {
        err = "route phase/quant_format invalid";
        return false;
    }
    if (request.tensor_layout_id == 0 || request.rows_bucket == 0) {
        err = "route tensor_layout_id/rows_bucket must be nonzero";
        return false;
    }
    if (request.local_device_id.empty() || request.local_kernel_id == 0 ||
        request.local_operation == 0) {
        err = "route local device/kernel/operation context incomplete";
        return false;
    }
    if (request.peer_execution_enabled &&
        (request.peer_device_id.empty() || request.peer_kernel_id == 0 ||
         request.peer_operation == 0)) {
        err = "peer_execution_enabled requires peer device/kernel/operation";
        return false;
    }
    if (request.cpu_execution_enabled &&
        (request.cpu_device_id.empty() || request.cpu_kernel_id == 0 ||
         request.cpu_operation == 0)) {
        err = "cpu_execution_enabled requires CPU device/kernel/operation";
        return false;
    }
    if (request.host_copy_enabled && !request.host_to_local.enabled) {
        err = "host_copy_enabled requires host_to_local path";
        return false;
    }
    if (request.peer_execution_enabled &&
        (!request.local_to_peer.enabled || !request.peer_to_local.enabled)) {
        err = "peer_execution_enabled requires local_to_peer and peer_to_local paths";
        return false;
    }
    if (request.cpu_execution_enabled &&
        (!request.local_to_cpu.enabled || !request.cpu_to_local.enabled)) {
        err = "cpu_execution_enabled requires local_to_cpu and cpu_to_local paths";
        return false;
    }
    if (request.peer_weight_copy_enabled &&
        (request.peer_device_id.empty() || !request.peer_to_local_weights.enabled)) {
        err = "peer_weight_copy_enabled requires peer_device_id and peer_to_local_weights path";
        return false;
    }
    if (!valid_path_request(request.host_to_local, "host_to_local", err) ||
        !valid_path_request(request.local_to_peer, "local_to_peer", err) ||
        !valid_path_request(request.peer_to_local, "peer_to_local", err) ||
        !valid_path_request(request.local_to_cpu, "local_to_cpu", err) ||
        !valid_path_request(request.cpu_to_local, "cpu_to_local", err) ||
        !valid_path_request(request.peer_to_local_weights, "peer_to_local_weights", err)) {
        return false;
    }
    if (!request.peer_device_id.empty() && request.peer_device_id == request.local_device_id) {
        err = "route peer_device_id must differ from local_device_id";
        return false;
    }
    if (request.host_to_local.enabled &&
        request.host_to_local.key.dst_device_id != request.local_device_id) {
        err = "host_to_local: link key dst_device_id must match local_device_id";
        return false;
    }
    if (!valid_path_endpoints(request.local_to_peer, "local_to_peer", request.local_device_id,
                              request.peer_device_id, err) ||
        !valid_path_endpoints(request.peer_to_local, "peer_to_local", request.peer_device_id,
                              request.local_device_id, err) ||
        !valid_path_endpoints(request.local_to_cpu, "local_to_cpu", request.local_device_id,
                              request.cpu_device_id, err) ||
        !valid_path_endpoints(request.cpu_to_local, "cpu_to_local", request.cpu_device_id,
                              request.local_device_id, err) ||
        !valid_path_endpoints(request.peer_to_local_weights, "peer_to_local_weights",
                              request.peer_device_id, request.local_device_id, err)) {
        return false;
    }
    if (!finite_nonneg(request.expected_distinct_loads) ||
        request.expected_distinct_loads <= 0.0) {
        err = "expected_distinct_loads must be finite and >0";
        return false;
    }
    if (!finite_nonneg(request.expected_routed_rows) ||
        request.expected_routed_rows < request.expected_distinct_loads) {
        err = "expected_routed_rows must be finite and >= expected_distinct_loads";
        return false;
    }
    if (!std::isfinite(request.confidence) || request.confidence < 0.0 || request.confidence > 1.0) {
        err = "route confidence must be finite in [0,1]";
        return false;
    }
    return true;
}

bool estimate_route_cost(const RouteCostRequest& request, const SystemStatsSnapshot& snapshot,
                         const CostEstimatorConfig& config, RouteCostEstimate& out,
                         std::string& err) {
    out = RouteCostEstimate{};
    if (!validate_route_request(request, snapshot, config, err)) return false;

    out.candidates.resize(5);
    const CostCandidateKind kinds[5] = {
        CostCandidateKind::local, CostCandidateKind::host_to_gpu,
        CostCandidateKind::cpu_execution, CostCandidateKind::peer_execution,
        CostCandidateKind::peer_weight_copy};
    for (size_t i = 0; i < 5; ++i) {
        EvalDetail detail = evaluate_candidate(kinds[i], request, snapshot, config);
        out.candidates[i] = detail.cost;
    }
    bool low_confidence_any = false;
    out.reason = combine_overall_reason(out.candidates, low_confidence_any);
    out.valid = true;
    out.expected_distinct_loads = request.expected_distinct_loads;
    out.expected_routed_rows = request.expected_routed_rows;
    out.confidence = request.confidence;
    out.low_confidence_fallback = low_confidence_any;
    return true;
}

bool estimate_round_cost(const RoundCostRequest& request, const SystemStatsSnapshot& snapshot,
                         const CostEstimatorConfig& config, RoundCostEstimate& out,
                         std::string& err) {
    out = RoundCostEstimate{};
    if (request.routes.empty()) {
        err = "round estimate requires at least one route";
        return false;
    }
    double serial_sum = 0.0;
    double local_lane = 0.0;
    double peer_lane = 0.0;
    double cpu_lane = 0.0;
    double total_bytes = 0.0;
    std::map<LinkResourceKey, double> dma_by_resource;
    bool low_confidence_any = false;

    for (const RoundRouteRequest& rr : request.routes) {
        RouteCostEstimate route;
        if (!estimate_route_cost(rr.route, snapshot, config, route, err)) return false;
        const CandidateCost* chosen = nullptr;
        for (const CandidateCost& candidate : route.candidates) {
            if (candidate.kind == rr.candidate) {
                chosen = &candidate;
                break;
            }
        }
        if (chosen == nullptr || !chosen->eligible) {
            out.valid = false;
            out.reason = chosen == nullptr ? CostReason::unsupported_layout : chosen->reason;
            err = "round candidate unavailable: ";
            err += chosen == nullptr ? "unknown candidate kind" : cost_reason_code(chosen->reason);
            return false;
        }
        EvalDetail detail = evaluate_candidate(rr.candidate, rr.route, snapshot, config);
        const double loads = rr.route.expected_distinct_loads;
        serial_sum += chosen->selected_ns * loads;
        local_lane += detail.local_compute_ns * loads;
        peer_lane += detail.peer_compute_ns * loads;
        cpu_lane += detail.cpu_compute_ns * loads;
        total_bytes += chosen->total_transfer_bytes;
        for (const LinkUse& use : detail.links) {
            const double selected_transfer = chosen->low_confidence_fallback
                                                 ? use.conservative_ns
                                                 : use.nominal_ns;
            dma_by_resource[use.resource] += selected_transfer * loads;
        }
        if (chosen->low_confidence_fallback) low_confidence_any = true;
    }

    double dma_max = 0.0;
    for (const auto& entry : dma_by_resource) {
        dma_max = std::max(dma_max, entry.second);
    }
    const double sync = static_cast<double>(request.unoverlapped_sync_ns);
    const double lane_bound = std::max(std::max(local_lane, peer_lane),
                                       std::max(cpu_lane, dma_max)) + sync;
    const double critical = serial_sum + sync;
    if (!finite_nonneg(serial_sum) || !finite_nonneg(lane_bound) ||
        !finite_nonneg(critical) || !finite_nonneg(total_bytes)) {
        err = "round estimate non-finite";
        return false;
    }
    out.valid = true;
    out.reason = low_confidence_any ? CostReason::insufficient_stats : CostReason::accept;
    out.critical_path_ns = critical;
    out.serial_sum_ns = serial_sum;
    out.lane_bound_ns = lane_bound;
    out.local_compute_lane_ns = local_lane;
    out.peer_compute_lane_ns = peer_lane;
    out.cpu_compute_lane_ns = cpu_lane;
    out.dma_max_shared_resource_ns = dma_max;
    out.total_transfer_bytes = total_bytes;
    out.route_count = request.routes.size();
    return true;
}

bool report_prediction_error(double predicted_ns, double observed_ns, PredictionError& out,
                             std::string& err) {
    out = PredictionError{};
    if (!finite_nonneg(predicted_ns) || !finite_nonneg(observed_ns)) {
        err = "prediction error inputs must be finite and >=0";
        return false;
    }
    out.signed_error_ns = predicted_ns - observed_ns;
    out.abs_error_ns = std::fabs(out.signed_error_ns);
    if (!std::isfinite(out.signed_error_ns) || !finite_nonneg(out.abs_error_ns)) {
        out = PredictionError{};
        err = "prediction error output non-finite";
        return false;
    }
    if (observed_ns > 0.0) {
        const double relative = out.abs_error_ns / observed_ns;
        if (!finite_nonneg(relative)) {
            out = PredictionError{};
            err = "prediction error relative value non-finite";
            return false;
        }
        out.relative_error = relative;
        out.relative_defined = true;
    } else {
        out.relative_error = 0.0;
        out.relative_defined = false;
    }
    return true;
}

}  // namespace basalt::core
