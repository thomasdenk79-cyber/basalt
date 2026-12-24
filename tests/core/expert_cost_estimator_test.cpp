// tests/core/expert_cost_estimator_test.cpp - exact host-only checks for CBO-05.
#include "basalt/core/expert_cost_estimator.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define REQUIRE(c)                                                            \
    do {                                                                      \
        const bool require_ok = static_cast<bool>(c);                         \
        if (!require_ok) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
            return;                                                           \
        }                                                                     \
    } while (0)

static bool near(double a, double b, double eps = 1e-6) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
}

static KernelKey make_kernel_key(const std::string& device, uint32_t kernel_id,
                                 uint32_t operation, ExpertPhase phase, uint32_t layout,
                                 QuantFormat quant, uint32_t rows_bucket) {
    KernelKey key;
    key.device_id = device;
    key.model_id = "model-hash-synth";
    key.kernel_id = kernel_id;
    key.operation = operation;
    key.phase = phase;
    key.tensor_layout_id = layout;
    key.quant_format = quant;
    key.rows_bucket = rows_bucket;
    key.shape_id = 0;
    return key;
}

static KernelStats make_kernel(const KernelKey& key, bool supported, uint64_t p50, uint64_t p95,
                               uint64_t launch, uint64_t workspace) {
    KernelStats row;
    row.stats_epoch = 11;
    row.engine_commit = "engine-synth-1";
    row.topology_hash = "topo-synth-1";
    row.device_id = key.device_id;
    row.model_id = key.model_id;
    row.kernel_id = key.kernel_id;
    row.operation = key.operation;
    row.phase = key.phase;
    row.tensor_layout_id = key.tensor_layout_id;
    row.quant_format = key.quant_format;
    row.rows_bucket = key.rows_bucket;
    row.shape_id = key.shape_id;
    row.hidden_dim = 512;
    row.intermediate_dim = 1024;
    row.sample_count = 2;
    row.time_ns_p50 = p50;
    row.time_ns_p95 = p95;
    row.bandwidth_bytes_per_s = 1.0e9;
    row.measured_flops_per_s = 1.0e12;
    row.workspace_bytes = workspace;
    row.launch_ns = launch;
    row.occupancy_ratio_sampled = 0.6;
    row.quality_gate_id = 7;
    row.supported = supported;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static LinkStats make_link(const LinkKey& key, bool p2p, bool pinned, uint64_t lat50,
                           uint64_t lat95, double bw50, double bw10, uint64_t queue95) {
    LinkStats row;
    row.stats_epoch = 11;
    row.topology_hash = "topo-synth-1";
    row.src_device_id = key.src_device_id;
    row.dst_device_id = key.dst_device_id;
    row.path_kind = key.path_kind;
    row.size_bucket_bytes = key.size_bucket_bytes;
    row.contention_regime = key.contention_regime;
    row.p2p_supported = p2p;
    row.pinned_supported = pinned;
    row.negotiated_gen = p2p ? 5 : 4;
    row.negotiated_lanes = p2p ? 16 : 8;
    row.measured_bytes = key.size_bucket_bytes;
    row.sample_count = 2;
    row.latency_ns_p50 = lat50;
    row.latency_ns_p95 = lat95;
    row.bandwidth_bytes_per_s_p50 = bw50;
    row.bandwidth_bytes_per_s_p10 = bw10;
    row.queue_wait_ns_p95 = queue95;
    row.host_stage_bytes = 0;
    row.in_flight_bytes = 0;
    row.active_transfers = 1;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static LinkKey make_link_key(const std::string& src, const std::string& dst,
                             TransferPathKind path, uint64_t bucket,
                             ContentionRegime contention = ContentionRegime::isolated) {
    LinkKey key;
    key.src_device_id = src;
    key.dst_device_id = dst;
    key.path_kind = path;
    key.size_bucket_bytes = bucket;
    key.contention_regime = contention;
    return key;
}

static LinkPathRequest make_path(const LinkKey& key, uint64_t bytes, uint64_t extra = 0) {
    LinkPathRequest path;
    path.enabled = true;
    path.key = key;
    path.bytes = bytes;
    path.extra_ns = extra;
    return path;
}

static SystemStatsSnapshot make_snapshot(std::vector<LinkStats> links,
                                         std::vector<KernelStats> kernels) {
    return SystemStatsSnapshot(3, 11, 0, "topo-synth-1", "engine-synth-1", std::move(links),
                               std::move(kernels));
}

static RouteCostRequest base_request(const SystemStatsSnapshot& snapshot) {
    (void)snapshot;
    RouteCostRequest request;
    request.model_id = "model-hash-synth";
    request.phase = ExpertPhase::decode;
    request.tensor_layout_id = 11;
    request.quant_format = QuantFormat::mx_fp4;
    request.rows_bucket = 4;
    request.shape_id = 0;
    request.local_device_id = "GPU-a";
    request.local_kernel_id = 101;
    request.local_operation = 201;
    request.peer_device_id = "GPU-b";
    request.peer_kernel_id = 101;
    request.peer_operation = 201;
    request.cpu_device_id = "CPU-NUMA0";
    request.cpu_kernel_id = 301;
    request.cpu_operation = 401;
    request.expected_distinct_loads = 2.5;
    request.expected_routed_rows = 10.0;
    request.confidence = 0.8;
    return request;
}

static KernelKey local_key() {
    return make_kernel_key("GPU-a", 101, 201, ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}
static KernelKey peer_key() {
    return make_kernel_key("GPU-b", 101, 201, ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}
static KernelKey cpu_key() {
    return make_kernel_key("CPU-NUMA0", 301, 401, ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}

static LinkKey host_key(uint64_t bucket = 1024) {
    return make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, bucket);
}
static LinkKey a_to_b_key(uint64_t bucket = 1024) {
    return make_link_key("GPU-a", "GPU-b", TransferPathKind::p2p, bucket);
}
static LinkKey b_to_a_key(uint64_t bucket = 1024) {
    return make_link_key("GPU-b", "GPU-a", TransferPathKind::p2p, bucket);
}
static LinkKey gpu_to_cpu_key(uint64_t bucket = 1024) {
    return make_link_key("GPU-a", "CPU-NUMA0", TransferPathKind::pinned, bucket);
}

static SystemStatsSnapshot full_snapshot() {
    std::vector<LinkStats> links;
    links.push_back(
        make_link(host_key(), false, true, 100, 200, 2.0e9, 1.0e9, 10));  // CPU->GPU-a pinned
    links.push_back(
        make_link(a_to_b_key(), true, false, 100, 200, 1.0e9, 0.5e9, 20));  // GPU-a->GPU-b p2p
    links.push_back(
        make_link(b_to_a_key(), true, false, 80, 120, 2.0e9, 1.0e9, 10));  // GPU-b->GPU-a p2p
    links.push_back(
        make_link(gpu_to_cpu_key(), false, true, 10, 20, 1.0e9, 1.0e9, 0));  // GPU-a->CPU pinned
    std::vector<KernelStats> kernels;
    kernels.push_back(make_kernel(local_key(), true, 11000, 12000, 500, 4194304));
    kernels.push_back(make_kernel(peer_key(), true, 3000, 4000, 100, 1048576));
    kernels.push_back(make_kernel(cpu_key(), true, 20000, 25000, 200, 2048));
    return make_snapshot(std::move(links), std::move(kernels));
}

static RouteCostRequest full_request() {
    RouteCostRequest request = base_request(full_snapshot());
    request.host_copy_enabled = true;
    request.host_to_local = make_path(host_key(), 1000, 5);
    request.host_unpack_ns = 300;
    request.peer_execution_enabled = true;
    request.local_to_peer = make_path(a_to_b_key(), 256, 0);
    request.peer_to_local = make_path(b_to_a_key(), 128, 0);
    request.peer_sync_ns = 50;
    request.peer_weight_copy_enabled = true;
    request.peer_to_local_weights = make_path(b_to_a_key(), 900, 0);
    request.cpu_execution_enabled = true;
    request.cpu_supported = true;
    request.local_to_cpu = make_path(gpu_to_cpu_key(), 64, 0);
    request.cpu_to_local = make_path(host_key(), 32, 0);
    request.cpu_sync_ns = 30;
    return request;
}

static const CandidateCost* find_candidate(const RouteCostEstimate& estimate,
                                           CostCandidateKind kind) {
    for (const CandidateCost& candidate : estimate.candidates) {
        if (candidate.kind == kind) return &candidate;
    }
    return nullptr;
}

static void cold_formula_and_errors() {
    double out = -1.0;
    std::string err;
    CHECK(cold_presence_probability(0.25, 4, out, err));
    CHECK(near(out, 0.68359375));
    CHECK(out < 1.0 && out != 1.0);  // never 4 requests -> 4 loads / 100%
    CHECK(cold_presence_probability(0.25, 0, out, err) && out == 0.0);
    CHECK(cold_presence_probability(0.0, 4, out, err) && out == 0.0);
    CHECK(cold_presence_probability(1.0, 4, out, err) && out == 1.0);
    CHECK(!cold_presence_probability(-0.1, 4, out, err));
    CHECK(!cold_presence_probability(1.1, 4, out, err));
    CHECK(!cold_presence_probability(std::numeric_limits<double>::quiet_NaN(), 4, out, err));
}

static void forecast_demand_exact() {
    ExpertStats stats;
    stats.layer_id = 0;
    stats.expert_id = 7;
    stats.phase = ExpertPhase::decode;
    stats.heat_time_fast = 10.0;
    stats.heat_time_slow = 20.0;
    stats.heat_rounds_fast = 30.0;
    stats.heat_rounds_slow = 40.0;
    stats.selected_rounds_total = 3;
    stats.confidence = 0.8;
    stats.sample_count = 7;

    DemandFitParams params;
    params.fast_time_weight = 0.25;
    params.slow_time_weight = 0.25;
    params.fast_rounds_weight = 0.25;
    params.slow_rounds_weight = 0.25;
    params.layer_prior_rows_per_round = 5.0;
    params.prior_strength = 3.0;
    params.forecast_horizon_rounds = 4;
    params.cold_per_request_probability = 0.25;
    params.cold_requests = 4;
    params.min_confidence = 0.5;

    DemandForecast forecast;
    std::string err;
    REQUIRE(forecast_demand_from_stats(stats, 10, params, forecast, err));
    CHECK(near(forecast.weighted_heat_rows, 25.0));
    CHECK(near(forecast.rate_rows_per_round, 10.0));  // (25 + 3*5) / (1 + 3)
    CHECK(near(forecast.presence_per_round, 0.3));    // 3 / 10 rounds
    CHECK(near(forecast.expected_routed_rows, 40.0));
    CHECK(near(forecast.expected_distinct_loads, 1.2));
    CHECK(forecast.expected_routed_rows != forecast.expected_distinct_loads);
    CHECK(near(forecast.cold_presence_probability, 0.68359375));
    CHECK(forecast.confidence == 0.8 && !forecast.low_confidence);
    CHECK(forecast.sample_count == 7);

    stats.confidence = 0.4;
    REQUIRE(forecast_demand_from_stats(stats, 10, params, forecast, err));
    CHECK(forecast.low_confidence);

    DemandForecast cold = forecast;
    REQUIRE(forecast_demand_from_stats(stats, 0, params, cold, err));
    CHECK(near(cold.expected_distinct_loads, 0.68359375));  // cold fallback only
    CHECK(near(cold.presence_per_round, 0.25));

    DemandFitParams bad = params;
    bad.fast_time_weight = bad.slow_time_weight = bad.fast_rounds_weight = bad.slow_rounds_weight =
        0.0;
    CHECK(!forecast_demand_from_stats(stats, 10, bad, forecast, err));
    bad = params;
    bad.prior_strength = 0.0;
    CHECK(!forecast_demand_from_stats(stats, 10, bad, forecast, err));
    bad = params;
    bad.forecast_horizon_rounds = 0;
    CHECK(!forecast_demand_from_stats(stats, 10, bad, forecast, err));
    bad = params;
    bad.min_confidence = 0.0;
    CHECK(!forecast_demand_from_stats(stats, 10, bad, forecast, err));
    stats.confidence = 1.5;
    CHECK(!forecast_demand_from_stats(stats, 10, params, forecast, err));
}

static void exact_candidate_costs() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    RouteCostRequest request = full_request();
    CostEstimatorConfig config{0.5};
    RouteCostEstimate estimate;
    std::string err;
    REQUIRE(estimate_route_cost(request, snapshot, config, estimate, err));
    CHECK(estimate.valid && estimate.reason == CostReason::accept);
    CHECK(!estimate.low_confidence_fallback);
    REQUIRE(estimate.candidates.size() == 5);

    const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(local->eligible && local->reason == CostReason::accept);
    CHECK(near(local->nominal_compute_ns, 11500.0));
    CHECK(near(local->conservative_compute_ns, 12500.0));
    CHECK(near(local->nominal_transfer_ns, 0.0));
    CHECK(near(local->nominal_ns, 11500.0));
    CHECK(near(local->conservative_ns, 12500.0));
    CHECK(near(local->selected_ns, 11500.0));
    CHECK(near(local->uncertainty_ns, 1000.0));
    CHECK(near(local->horizon_selected_ns, 28750.0));  // 11500 * 2.5
    CHECK(local->transfer_bytes_per_load == 0.0 && local->total_transfer_bytes == 0.0);
    CHECK(local->workspace_bytes == 4194304);

    const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
    REQUIRE(host != nullptr);
    CHECK(host->eligible && host->reason == CostReason::accept);
    CHECK(near(host->nominal_transfer_ns, 615.0));       // 100 + 500 + 10 + 5
    CHECK(near(host->conservative_transfer_ns, 1215.0)); // 200 + 1000 + 10 + 5
    CHECK(host->fixed_overhead_ns == 300);
    CHECK(near(host->nominal_ns, 12415.0));       // 11500 + 615 + 300
    CHECK(near(host->conservative_ns, 14015.0));  // 12500 + 1215 + 300
    CHECK(near(host->horizon_selected_ns, 31037.5));
    CHECK(near(host->transfer_bytes_per_load, 1000.0));
    CHECK(near(host->total_transfer_bytes, 2500.0));
    CHECK(host->workspace_bytes == 4194304);

    const CandidateCost* cpu = find_candidate(estimate, CostCandidateKind::cpu_execution);
    REQUIRE(cpu != nullptr);
    CHECK(cpu->eligible && cpu->reason == CostReason::accept);
    CHECK(near(cpu->nominal_compute_ns, 20200.0));
    CHECK(near(cpu->conservative_compute_ns, 25200.0));
    CHECK(near(cpu->nominal_transfer_ns, 200.0));       // (10+64) + (100+16+10)
    CHECK(near(cpu->conservative_transfer_ns, 326.0));  // (20+64) + (200+32+10)
    CHECK(cpu->fixed_overhead_ns == 30);
    CHECK(near(cpu->nominal_ns, 20430.0));
    CHECK(near(cpu->conservative_ns, 25556.0));
    CHECK(near(cpu->transfer_bytes_per_load, 96.0));
    CHECK(cpu->workspace_bytes == 2048);

    const CandidateCost* peer = find_candidate(estimate, CostCandidateKind::peer_execution);
    REQUIRE(peer != nullptr);
    CHECK(peer->eligible && peer->reason == CostReason::accept);
    CHECK(near(peer->nominal_compute_ns, 3100.0));
    CHECK(near(peer->conservative_compute_ns, 4100.0));
    CHECK(near(peer->nominal_transfer_ns, 530.0));       // 376 + 154
    CHECK(near(peer->conservative_transfer_ns, 990.0));  // 732 + 258
    CHECK(peer->fixed_overhead_ns == 50);
    CHECK(near(peer->nominal_ns, 3680.0));
    CHECK(near(peer->conservative_ns, 5140.0));
    CHECK(near(peer->transfer_bytes_per_load, 384.0));
    CHECK(peer->workspace_bytes == 1048576);

    const CandidateCost* weight =
        find_candidate(estimate, CostCandidateKind::peer_weight_copy);
    REQUIRE(weight != nullptr);
    CHECK(weight->eligible && weight->reason == CostReason::accept);
    CHECK(near(weight->nominal_transfer_ns, 540.0));       // 80 + 450 + 10
    CHECK(near(weight->conservative_transfer_ns, 1030.0)); // 120 + 900 + 10
    CHECK(near(weight->nominal_ns, 12040.0));
    CHECK(near(weight->conservative_ns, 13530.0));
    CHECK(near(weight->transfer_bytes_per_load, 900.0));
    CHECK(weight->workspace_bytes == 4194304);
}

static void low_confidence_fallback() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    RouteCostRequest request = full_request();
    request.confidence = 0.2;
    CostEstimatorConfig config{0.5};
    RouteCostEstimate estimate;
    std::string err;
    REQUIRE(estimate_route_cost(request, snapshot, config, estimate, err));
    CHECK(estimate.valid && estimate.low_confidence_fallback);
    CHECK(estimate.reason == CostReason::insufficient_stats);
    const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(local->eligible && local->low_confidence_fallback);
    CHECK(local->reason == CostReason::insufficient_stats);
    CHECK(near(local->selected_ns, 12500.0));
    CHECK(near(local->horizon_selected_ns, 31250.0));
    const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
    REQUIRE(host != nullptr);
    CHECK(host->eligible && near(host->selected_ns, 14015.0));

    CostEstimatorConfig bad{0.0};
    CHECK(!validate_route_request(request, snapshot, bad, err));
    bad.min_confidence = 1.1;
    CHECK(!validate_route_request(request, snapshot, bad, err));
}

static void unknown_measurement_never_zero() {
    SystemStatsSnapshot empty = make_snapshot({}, {});
    RouteCostRequest request = base_request(empty);
    CostEstimatorConfig config{0.5};
    RouteCostEstimate estimate;
    std::string err;
    REQUIRE(estimate_route_cost(request, empty, config, estimate, err));
    CHECK(estimate.valid);
    const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(!local->eligible);
    CHECK(local->reason == CostReason::insufficient_stats);
    CHECK(local->nominal_ns == 0.0 && local->conservative_ns == 0.0);
    CHECK(local->selected_ns == 0.0);
    const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
    REQUIRE(host != nullptr);
    CHECK(!host->eligible && host->reason == CostReason::not_requested);
    // missing links on enabled peer/CPU paths must also stay ineligible
    RouteCostRequest enabled = full_request();
    SystemStatsSnapshot partial = make_snapshot({}, {});
    REQUIRE(estimate_route_cost(enabled, partial, config, estimate, err));
    for (const CandidateCost& candidate : estimate.candidates) {
        CHECK(!candidate.eligible);
        CHECK(candidate.reason != CostReason::accept);
    }
}

static void stale_unsupported_and_capabilities() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    RouteCostRequest request = full_request();
    CostEstimatorConfig config{0.5};
    RouteCostEstimate estimate;
    std::string err;

    // stale epoch on local kernel
    std::vector<LinkStats> links(snapshot.links.begin(), snapshot.links.end());
    std::vector<KernelStats> kernels(snapshot.kernels.begin(), snapshot.kernels.end());
    kernels[0].stats_epoch = 10;
    SystemStatsSnapshot stale = make_snapshot(links, kernels);
    REQUIRE(estimate_route_cost(request, stale, config, estimate, err));
    const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(!local->eligible && local->reason == CostReason::stale_generation);

    // unsupported kernel layout
    kernels.assign(snapshot.kernels.begin(), snapshot.kernels.end());
    kernels[0].supported = false;
    SystemStatsSnapshot unsupported = make_snapshot(links, kernels);
    REQUIRE(estimate_route_cost(request, unsupported, config, estimate, err));
    local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(!local->eligible && local->reason == CostReason::unsupported_layout);

    // p2p capability missing => peer candidates peer_unavailable
    kernels.assign(snapshot.kernels.begin(), snapshot.kernels.end());
    links.assign(snapshot.links.begin(), snapshot.links.end());
    links[1].p2p_supported = false;
    links[2].p2p_supported = false;
    SystemStatsSnapshot no_p2p = make_snapshot(links, kernels);
    REQUIRE(estimate_route_cost(request, no_p2p, config, estimate, err));
    const CandidateCost* peer = find_candidate(estimate, CostCandidateKind::peer_execution);
    REQUIRE(peer != nullptr);
    CHECK(!peer->eligible && peer->reason == CostReason::peer_unavailable);
    const CandidateCost* weight =
        find_candidate(estimate, CostCandidateKind::peer_weight_copy);
    REQUIRE(weight != nullptr);
    CHECK(!weight->eligible && weight->reason == CostReason::peer_unavailable);

    // pinned capability missing => host path unsupported_layout
    links.assign(snapshot.links.begin(), snapshot.links.end());
    links[0].pinned_supported = false;
    SystemStatsSnapshot no_pinned = make_snapshot(links, kernels);
    REQUIRE(estimate_route_cost(request, no_pinned, config, estimate, err));
    const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
    REQUIRE(host != nullptr);
    CHECK(!host->eligible && host->reason == CostReason::unsupported_layout);

    // CPU catalog support false => unsupported_layout
    RouteCostRequest no_cpu = full_request();
    no_cpu.cpu_supported = false;
    REQUIRE(estimate_route_cost(no_cpu, snapshot, config, estimate, err));
    const CandidateCost* cpu = find_candidate(estimate, CostCandidateKind::cpu_execution);
    REQUIRE(cpu != nullptr);
    CHECK(!cpu->eligible && cpu->reason == CostReason::unsupported_layout);

    // p2p key used on host path => unsupported_layout, local still fine
    RouteCostRequest bad_path = full_request();
    bad_path.host_to_local.key.path_kind = TransferPathKind::p2p;
    REQUIRE(estimate_route_cost(bad_path, snapshot, config, estimate, err));
    host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
    REQUIRE(host != nullptr);
    CHECK(!host->eligible && host->reason == CostReason::unsupported_layout);
    local = find_candidate(estimate, CostCandidateKind::local);
    REQUIRE(local != nullptr);
    CHECK(local->eligible);
}

static void validation_errors() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    CostEstimatorConfig config{0.5};
    RouteCostRequest request = full_request();
    RouteCostEstimate estimate;
    std::string err;
    CHECK(!estimate_route_cost(RouteCostRequest{}, snapshot, config, estimate, err));
    RouteCostRequest bad = request;
    bad.expected_distinct_loads = 11.0;
    bad.expected_routed_rows = 10.0;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.expected_distinct_loads = 0.0;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.confidence = 1.5;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.host_copy_enabled = true;
    bad.host_to_local.enabled = false;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.host_to_local.bytes = 0;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.host_to_local.bytes = 2048;  // > bucket 1024
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    bad = request;
    bad.tensor_layout_id = 0;
    CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    SystemStatsSnapshot no_topo = SystemStatsSnapshot(3, 11, 0, "", "engine-synth-1", {}, {});
    CHECK(!estimate_route_cost(request, no_topo, config, estimate, err));
}

static void round_shared_links() {
    const SystemStatsSnapshot base = full_snapshot();
    std::vector<LinkStats> links(base.links.begin(), base.links.end());
    std::vector<KernelStats> kernels(base.kernels.begin(), base.kernels.end());
    // second host link class: same physical resource (src/dst/path/contention), different bucket
    links.push_back(make_link(host_key(4096), false, true, 100, 200, 1.0e9, 1.0e9, 10));
    SystemStatsSnapshot snapshot = make_snapshot(links, kernels);
    RouteCostRequest r1 = full_request();
    r1.expected_distinct_loads = 1.0;
    r1.expected_routed_rows = 2.0;
    r1.host_copy_enabled = true;
    r1.host_to_local = make_path(host_key(1024), 1000, 0);  // nominal 100 + 1000 + 10 = 1110? bw50=2e9 -> 500
    r1.host_unpack_ns = 0;
    r1.peer_execution_enabled = false;
    r1.peer_weight_copy_enabled = false;
    r1.cpu_execution_enabled = false;
    RouteCostRequest r2 = r1;
    r2.host_to_local = make_path(host_key(4096), 2000, 0);  // nominal 100 + 2000 + 10 = 2110

    RoundCostRequest round;
    round.routes.push_back(RoundRouteRequest{r1, CostCandidateKind::host_to_gpu});
    round.routes.push_back(RoundRouteRequest{r2, CostCandidateKind::host_to_gpu});
    round.unoverlapped_sync_ns = 50;
    CostEstimatorConfig config{0.5};
    RoundCostEstimate estimate;
    std::string err;
    REQUIRE(estimate_round_cost(round, snapshot, config, estimate, err));
    CHECK(estimate.valid && estimate.reason == CostReason::accept);
    CHECK(estimate.route_count == 2);
    // route1 host nominal = 11500 local kernel + 610 transfer = 12110
    // route2 host nominal = 11500 + 2110 = 13610
    CHECK(near(estimate.serial_sum_ns, 25720.0));
    CHECK(near(estimate.critical_path_ns, 25770.0));
    CHECK(near(estimate.local_compute_lane_ns, 23000.0));
    CHECK(near(estimate.cpu_compute_lane_ns, 0.0));
    CHECK(near(estimate.dma_max_shared_resource_ns, 2720.0));  // same resource sum 610 + 2110
    CHECK(near(estimate.lane_bound_ns, 23050.0));  // max(23000, 2720) + 50
    CHECK(near(estimate.total_transfer_bytes, 3000.0));
    CHECK(estimate.critical_path_ns >= estimate.lane_bound_ns);

    // different resource (full-duplex contention class) takes max instead of sum
    LinkKey host_alt =
        make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, 4096,
                      ContentionRegime::full_duplex);
    links.push_back(make_link(host_alt, false, true, 100, 200, 1.0e9, 1.0e9, 10));
    SystemStatsSnapshot snapshot_diff = make_snapshot(links, kernels);
    RouteCostRequest r3 = r2;
    r3.host_to_local = make_path(host_alt, 2000, 0);
    RoundCostRequest round_diff;
    round_diff.routes.push_back(RoundRouteRequest{r1, CostCandidateKind::host_to_gpu});
    round_diff.routes.push_back(RoundRouteRequest{r3, CostCandidateKind::host_to_gpu});
    round_diff.unoverlapped_sync_ns = 50;
    REQUIRE(estimate_round_cost(round_diff, snapshot_diff, config, estimate, err));
    CHECK(near(estimate.dma_max_shared_resource_ns, 2110.0));  // max(610, 2110)
    CHECK(near(estimate.peer_compute_lane_ns, 0.0));

    // F4: peer compute lane diagnostic is populated for a peer-execution round.
    RouteCostRequest peer_route = full_request();
    peer_route.expected_distinct_loads = 2.0;
    RoundCostRequest peer_round;
    peer_round.routes.push_back(RoundRouteRequest{peer_route, CostCandidateKind::peer_execution});
    peer_round.unoverlapped_sync_ns = 25;
    REQUIRE(estimate_round_cost(peer_round, snapshot, config, estimate, err));
    CHECK(estimate.valid);
    CHECK(near(estimate.peer_compute_lane_ns, 6300.0));  // (3000 p50 + 100 launch + 50 sync) * 2
    CHECK(near(estimate.local_compute_lane_ns, 0.0));
    CHECK(near(estimate.cpu_compute_lane_ns, 0.0));
    CHECK(estimate.critical_path_ns >= estimate.lane_bound_ns);

    // round failures fail closed
    RoundCostRequest empty;
    CHECK(!estimate_round_cost(empty, snapshot_diff, config, estimate, err));
    RoundCostRequest bad_candidate;
    r1.peer_execution_enabled = false;
    bad_candidate.routes.push_back(RoundRouteRequest{r1, CostCandidateKind::peer_execution});
    CHECK(!estimate_round_cost(bad_candidate, snapshot_diff, config, estimate, err));
}

static void fail_closed_validation_gaps() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    CostEstimatorConfig config{0.5};
    RouteCostEstimate estimate;
    std::string err;

    // F1: inverted link bandwidth p10 > p50 must fail closed, not lower conservative cost.
    {
        std::vector<LinkStats> links(snapshot.links.begin(), snapshot.links.end());
        links[0].bandwidth_bytes_per_s_p10 = 4.0e9;  // p50 is 2.0e9
        std::vector<KernelStats> kernels(snapshot.kernels.begin(), snapshot.kernels.end());
        SystemStatsSnapshot inverted = make_snapshot(links, kernels);
        RouteCostRequest request = full_request();
        REQUIRE(estimate_route_cost(request, inverted, config, estimate, err));
        const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
        REQUIRE(host != nullptr);
        CHECK(!host->eligible && host->reason == CostReason::insufficient_stats);
        const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
        REQUIRE(local != nullptr);
        CHECK(local->eligible);
    }

    // F2: enabled paths must bind to the directed route device context.
    {
        RouteCostRequest bad = full_request();
        bad.host_to_local.key.dst_device_id = "GPU-c";
        CHECK(!validate_route_request(bad, snapshot, config, err));
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));

        bad = full_request();
        bad.peer_to_local = make_path(a_to_b_key(), 128, 0);  // wrong direction
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));

        bad = full_request();
        bad.peer_device_id = bad.local_device_id;
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));

        bad = full_request();
        bad.local_to_cpu = make_path(host_key(), 64, 0);  // CPU->GPU instead of GPU->CPU
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));

        bad = full_request();
        bad.peer_to_local_weights = make_path(a_to_b_key(), 900, 0);  // local->peer
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));

        bad = full_request();
        bad.peer_device_id.clear();
        bad.peer_execution_enabled = false;
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    }

    // F3: finite inputs must not produce non-finite derived outputs with success.
    {
        RouteCostRequest request = base_request(snapshot);
        request.expected_distinct_loads = 1e308;
        request.expected_routed_rows = 1e308;
        CHECK(estimate_route_cost(request, snapshot, config, estimate, err));
        for (const CandidateCost& candidate : estimate.candidates) {
            CHECK(!candidate.eligible);
            CHECK(candidate.reason == CostReason::insufficient_stats ||
                  candidate.reason == CostReason::not_requested);
            CHECK(std::isfinite(candidate.horizon_selected_ns));
            CHECK(std::isfinite(candidate.total_transfer_bytes));
        }
        PredictionError pe;
        CHECK(!report_prediction_error(1e308, 1e-308, pe, err));
        CHECK(pe.signed_error_ns == 0.0 && pe.abs_error_ns == 0.0);
        CHECK(pe.relative_error == 0.0 && !pe.relative_defined);
    }

    // F4: impossible collector presence must be rejected, not clamped to 1.0.
    {
        ExpertStats stats;
        stats.layer_id = 0;
        stats.expert_id = 7;
        stats.phase = ExpertPhase::decode;
        stats.heat_time_fast = 10.0;
        stats.heat_time_slow = 20.0;
        stats.heat_rounds_fast = 30.0;
        stats.heat_rounds_slow = 40.0;
        stats.selected_rounds_total = 20;
        stats.confidence = 0.8;
        stats.sample_count = 7;
        DemandFitParams params;
        params.fast_time_weight = 0.25;
        params.slow_time_weight = 0.25;
        params.fast_rounds_weight = 0.25;
        params.slow_rounds_weight = 0.25;
        params.layer_prior_rows_per_round = 5.0;
        params.prior_strength = 3.0;
        params.forecast_horizon_rounds = 4;
        params.cold_per_request_probability = 0.25;
        params.cold_requests = 4;
        params.min_confidence = 0.5;
        DemandForecast forecast;
        CHECK(!forecast_demand_from_stats(stats, 10, params, forecast, err));
        stats.selected_rounds_total = 10;
        CHECK(forecast_demand_from_stats(stats, 10, params, forecast, err));
        CHECK(forecast.presence_per_round == 1.0);
    }

    // Exact demand invariant: no epsilon acceptance when routed rows < distinct loads.
    {
        RouteCostRequest bad = base_request(snapshot);
        bad.expected_distinct_loads = 5e-13;
        bad.expected_routed_rows = 0.0;
        CHECK(!validate_route_request(bad, snapshot, config, err));
        CHECK(!estimate_route_cost(bad, snapshot, config, estimate, err));
    }
}

static void overflow_and_quality_gate_fail_closed() {
    const SystemStatsSnapshot snapshot = full_snapshot();
    const CostEstimatorConfig config{0.5};
    const RouteCostRequest request = full_request();
    RouteCostEstimate estimate;
    std::string err;

    // F3: non-zero snapshot overflow_count means incomplete/saturated calibration
    // and must fail closed at estimator/replay validation entry (matches CBO-02 replay).
    for (const uint64_t overflow : {uint64_t{1}, std::numeric_limits<uint64_t>::max()}) {
        SystemStatsSnapshot bad(3, 11, overflow, snapshot.topology_hash, snapshot.engine_commit,
                                snapshot.links, snapshot.kernels);
        err.clear();
        CHECK(!validate_route_request(request, bad, config, err));
        CHECK(err.find("overflow") != std::string::npos);
        CHECK(!estimate_route_cost(request, bad, config, estimate, err));
        CHECK(!estimate.valid);
        CHECK(err.find("overflow") != std::string::npos);
        RoundCostRequest round;
        round.routes.push_back(RoundRouteRequest{request, CostCandidateKind::local});
        round.unoverlapped_sync_ns = 50;
        RoundCostEstimate round_estimate;
        CHECK(!estimate_round_cost(round, bad, config, round_estimate, err));
        CHECK(!round_estimate.valid);
        CHECK(err.find("overflow") != std::string::npos);
    }

    // F2: kernel quality_gate_id==0 is unknown/unrecorded provenance and must not
    // make a candidate eligible; remaining nonzero-gate candidates stay usable.
    {
        std::vector<LinkStats> links(snapshot.links.begin(), snapshot.links.end());
        std::vector<KernelStats> kernels(snapshot.kernels.begin(), snapshot.kernels.end());
        kernels[0].quality_gate_id = 0;  // local device kernel (index 0)
        SystemStatsSnapshot missing_local_gate = make_snapshot(links, kernels);
        REQUIRE(estimate_route_cost(request, missing_local_gate, config, estimate, err));
        CHECK(estimate.valid);
        const CandidateCost* local = find_candidate(estimate, CostCandidateKind::local);
        REQUIRE(local != nullptr);
        CHECK(!local->eligible && local->reason == CostReason::insufficient_stats);
        const CandidateCost* host = find_candidate(estimate, CostCandidateKind::host_to_gpu);
        REQUIRE(host != nullptr);
        CHECK(!host->eligible && host->reason == CostReason::insufficient_stats);
        const CandidateCost* weight =
            find_candidate(estimate, CostCandidateKind::peer_weight_copy);
        REQUIRE(weight != nullptr);
        CHECK(!weight->eligible && weight->reason == CostReason::insufficient_stats);
        const CandidateCost* peer = find_candidate(estimate, CostCandidateKind::peer_execution);
        REQUIRE(peer != nullptr);
        CHECK(peer->eligible);
        const CandidateCost* cpu = find_candidate(estimate, CostCandidateKind::cpu_execution);
        REQUIRE(cpu != nullptr);
        CHECK(cpu->eligible);

        for (KernelStats& row : kernels) row.quality_gate_id = 0;
        SystemStatsSnapshot no_gates = make_snapshot(links, kernels);
        REQUIRE(estimate_route_cost(request, no_gates, config, estimate, err));
        CHECK(estimate.valid);
        for (const CandidateCost& candidate : estimate.candidates) {
            CHECK(!candidate.eligible);
            CHECK(candidate.reason == CostReason::insufficient_stats);
        }
    }
}

static void prediction_error_and_codes() {
    PredictionError error;
    std::string err;
    CHECK(report_prediction_error(120.0, 100.0, error, err));
    CHECK(near(error.signed_error_ns, 20.0));
    CHECK(near(error.abs_error_ns, 20.0));
    CHECK(error.relative_defined && near(error.relative_error, 0.2));
    CHECK(report_prediction_error(80.0, 100.0, error, err));
    CHECK(near(error.signed_error_ns, -20.0));
    CHECK(near(error.abs_error_ns, 20.0));
    CHECK(error.relative_defined && near(error.relative_error, 0.2));
    CHECK(report_prediction_error(5.0, 0.0, error, err));
    CHECK(!error.relative_defined && near(error.abs_error_ns, 5.0));
    CHECK(!report_prediction_error(-1.0, 1.0, error, err));
    CHECK(!report_prediction_error(std::numeric_limits<double>::quiet_NaN(), 1.0, error, err));
    CHECK(std::string(expert_cost_schema_version()) == "cbo-expert-cost-estimator-v1");
    CHECK(std::string(cost_reason_code(CostReason::accept)) == "ACCEPT");
    CHECK(std::string(cost_reason_code(CostReason::insufficient_stats)) == "INSUFFICIENT_STATS");
    CHECK(std::string(cost_reason_code(CostReason::unsupported_layout)) == "UNSUPPORTED_LAYOUT");
    CHECK(std::string(cost_reason_code(CostReason::peer_unavailable)) == "PEER_UNAVAILABLE");
    CHECK(std::string(cost_reason_code(CostReason::stale_generation)) == "STALE_GENERATION");
}

int main() {
    const struct {
        const char* name;
        void (*fn)();
    } tests[] = {
        {"cold_formula_and_errors", cold_formula_and_errors},
        {"forecast_demand_exact", forecast_demand_exact},
        {"exact_candidate_costs", exact_candidate_costs},
        {"low_confidence_fallback", low_confidence_fallback},
        {"unknown_measurement_never_zero", unknown_measurement_never_zero},
        {"stale_unsupported_and_capabilities", stale_unsupported_and_capabilities},
        {"validation_errors", validation_errors},
        {"fail_closed_validation_gaps", fail_closed_validation_gaps},
        {"overflow_and_quality_gate_fail_closed", overflow_and_quality_gate_fail_closed},
        {"round_shared_links", round_shared_links},
        {"prediction_error_and_codes", prediction_error_and_codes},
    };
    for (const auto& test : tests) {
        const int before = g_fail;
        ++g_run;
        test.fn();
        if (g_fail == before) ++g_passed;
        std::printf("%s %s\n", g_fail == before ? "PASS" : "FAIL", test.name);
    }
    std::printf("summary %d/%d passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
