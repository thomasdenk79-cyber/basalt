// tests/core/trace_cost_plan_replay_test.cpp - host-only checks for CBO-07 trace cost/plan replay.
#include "basalt/core/trace_cost_plan_replay.hpp"

#include "basalt/core/cbo07_trace_fixture.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;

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

static bool near(double a, double b, double eps = 1e-9) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
}

static ReplayConfig make_config(uint32_t train = 50, uint32_t validation = 33,
                                uint32_t holdout = 17) {
    ReplayConfig config;
    config.split = ReplaySplitPercent{train, validation, holdout};
    config.seed = 1214;
    config.max_rounds = 4096;
    config.max_events = 16384;
    config.max_string_bytes = 128;
    return config;
}

static TraceIdentity make_identity() {
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1", "topo-synth-1",
                         "run-synth-1"};
}

static TraceExpectation make_expectation() {
    TraceExpectation expected;
    expected.identity = make_identity();
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static ExpertHeatConfig make_heat() { return ExpertHeatConfig{10, 30, 2, 4}; }

static TraceRound round_of(uint64_t request, uint32_t layer, ExpertPhase phase, uint64_t round_id,
                           std::optional<uint64_t> elapsed) {
    TraceRound round;
    round.request_seq = request;
    round.layer_id = layer;
    round.phase = phase;
    round.round_id = round_id;
    round.elapsed_ns = elapsed;
    return round;
}

static TraceEvent event_of(uint64_t request, uint32_t layer, ExpertPhase phase, uint64_t round_id,
                           uint32_t expert, uint64_t rows) {
    TraceEvent event;
    event.request_seq = request;
    event.layer_id = layer;
    event.phase = phase;
    event.round_id = round_id;
    event.expert_id = expert;
    event.rows = rows;
    event.tier = TraceTier::gpu_local;
    return event;
}

// Six requests (split 50/33/17 -> 3/1/2) on one decode stream: req1 routes experts
// 0(2 rows) and 1(1 row), req2 expert 0(3), req3 empty, req4 expert 1(4), req5 expert
// 0(1), req6 expert 1(2).
static TraceLog make_manual_trace() {
    TraceLog log;
    for (uint64_t r = 1; r <= 6; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
    }
    log.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 2),
        event_of(1, 0, ExpertPhase::decode, 1, 1, 1),
        event_of(2, 0, ExpertPhase::decode, 2, 0, 3),
        event_of(4, 0, ExpertPhase::decode, 4, 1, 4),
        event_of(5, 0, ExpertPhase::decode, 5, 0, 1),
        event_of(6, 0, ExpertPhase::decode, 6, 1, 2),
    };
    return log;
}

static TraceStatsReplayRequest manual_stats_request() {
    TraceStatsReplayRequest request;
    request.replay = make_config(50, 33, 17);
    request.heat = make_heat();
    request.capacity = 16;
    request.clock_mode = TraceStatsClockMode::none;
    request.catalog = {
        TraceStatsExpertSpec{0, 0, 100},
        TraceStatsExpertSpec{0, 1, 200},
    };
    return request;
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
    row.hidden_dim = 128;
    row.intermediate_dim = 256;
    row.sample_count = 4;
    row.time_ns_p50 = p50;
    row.time_ns_p95 = p95;
    row.bandwidth_bytes_per_s = 1.0e9;
    row.measured_flops_per_s = 1.0e12;
    row.workspace_bytes = workspace;
    row.launch_ns = launch;
    row.occupancy_ratio_sampled = 0.5;
    row.quality_gate_id = 1;
    row.supported = supported;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static LinkKey make_link_key(const std::string& src, const std::string& dst, TransferPathKind path,
                             uint64_t bucket,
                             ContentionRegime contention = ContentionRegime::isolated) {
    LinkKey key;
    key.src_device_id = src;
    key.dst_device_id = dst;
    key.path_kind = path;
    key.size_bucket_bytes = bucket;
    key.contention_regime = contention;
    return key;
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

static LinkPathRequest make_path(const LinkKey& key, uint64_t bytes, uint64_t extra = 0) {
    LinkPathRequest path;
    path.enabled = true;
    path.key = key;
    path.bytes = bytes;
    path.extra_ns = extra;
    return path;
}

static KernelKey local_key() {
    return make_kernel_key("GPU-a", 101, 201, ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}
static LinkKey host_key() {
    return make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, 1024);
}

// Local conservative per-load cost 12500 ns; host staging alternative 14015 ns
// (12500 + 1215 transfer + 300 host unpack); migration extra 1515 ns.
static SystemStatsSnapshot make_system_snapshot_for(const TraceIdentity& identity,
                                                    bool with_local = true) {
    std::vector<LinkStats> links;
    LinkStats link = make_link(host_key(), false, true, 100, 200, 2.0e9, 1.0e9, 10);
    link.topology_hash = identity.topology_hash;
    links.push_back(link);
    std::vector<KernelStats> kernels;
    if (with_local) {
        KernelKey key = local_key();
        key.model_id = identity.model_id;
        KernelStats row = make_kernel(key, true, 11000, 12000, 500, 4194304);
        row.engine_commit = identity.engine_commit;
        row.topology_hash = identity.topology_hash;
        kernels.push_back(row);
    }
    return SystemStatsSnapshot(3, 11, 0, identity.topology_hash, identity.engine_commit,
                               std::move(links), std::move(kernels));
}

static SystemStatsSnapshot make_system_snapshot(bool with_local = true) {
    return make_system_snapshot_for(make_identity(), with_local);
}

static RouteCostRequest base_route() {
    RouteCostRequest route;
    route.model_id = "model-hash-synth";
    route.phase = ExpertPhase::decode;
    route.tensor_layout_id = 11;
    route.quant_format = QuantFormat::mx_fp4;
    route.rows_bucket = 4;
    route.shape_id = 0;
    route.local_device_id = "GPU-a";
    route.local_kernel_id = 101;
    route.local_operation = 201;
    route.host_copy_enabled = true;
    route.host_to_local = make_path(host_key(), 1000, 5);
    route.host_unpack_ns = 300;
    return route;
}

static DemandFitParams base_demand() {
    DemandFitParams params;
    params.fast_rounds_weight = 1.0;
    params.layer_prior_rows_per_round = 3.0;
    params.prior_strength = 2.0;
    params.forecast_horizon_rounds = 5;
    params.cold_per_request_probability = 0.25;
    params.cold_requests = 2;
    params.min_confidence = 0.1;
    return params;
}

static ExpertPlanConfig base_plan() {
    ExpertPlanConfig config;
    config.policy = ExpertPlanPolicy::cost_per_byte;
    config.capacity_bytes = 250;
    config.shortlist_limit = 8;
    config.max_admissions = 4;
    config.max_migration_bytes = 1024;
    return config;
}

static ExpertPlanExpert base_plan_row(uint32_t expert, uint64_t alloc_bytes) {
    ExpertPlanExpert row;
    row.layer_id = 0;
    row.expert_id = expert;
    row.device_id = "GPU-a";
    row.alloc_bytes = alloc_bytes;
    row.resident = false;
    row.static_priority = 1.0;
    return row;
}

static TraceCostPlanReplayRequest base_request() {
    TraceCostPlanReplayRequest request;
    request.stats = manual_stats_request();
    request.phase = ExpertPhase::decode;
    request.estimator.min_confidence = 0.1;
    request.demand = base_demand();
    request.plan = base_plan();
    request.budget_generation = 9;
    request.expected_budget_generation = 9;
    TraceCostExpertSpec e0;
    e0.layer_id = 0;
    e0.expert_id = 0;
    e0.route = base_route();
    e0.plan_row = base_plan_row(0, 100);
    TraceCostExpertSpec e1;
    e1.layer_id = 0;
    e1.expert_id = 1;
    e1.route = base_route();
    e1.plan_row = base_plan_row(1, 200);
    request.experts = {e0, e1};
    return request;
}

static const TraceCostExpertResult* find_result(const TraceCostPlanSegment& segment,
                                                uint32_t layer, uint32_t expert) {
    for (const TraceCostExpertResult& result : segment.experts) {
        if (result.layer_id == layer && result.expert_id == expert) return &result;
    }
    return nullptr;
}

static const ExpertStats* find_stats(const TraceStatsSnapshot& snapshot, uint32_t layer,
                                     uint32_t expert, ExpertPhase phase) {
    for (const ExpertStats& row : snapshot.experts) {
        if (row.layer_id == layer && row.expert_id == expert && row.phase == phase) return &row;
    }
    return nullptr;
}

static bool is_reset_report(const TraceCostPlanReplayReport& report) {
    return report.identity.model_id.empty() && report.source_label.empty() &&
           report.catalog_size == 0 && report.stats.train.snapshot.experts.empty() &&
           report.train.experts.empty() && report.validation.experts.empty() &&
           report.holdout.experts.empty() && report.total.experts.empty() &&
           !report.train.plan.valid && !report.total.plan.valid;
}

static void test_schema() {
    CHECK(std::string(trace_cost_plan_schema_version()) == "cbo-trace-cost-plan-replay-v1");
}

static void test_exact_segment_cost_plan() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    const TraceCostPlanReplayRequest request = base_request();
    TraceCostPlanReplayReport report;
    std::string err = "stale";
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   report, err));
    CHECK(err.empty());
    CHECK(report.identity.model_id == "model-hash-synth");
    CHECK(report.stats_epoch == 11);
    CHECK(report.placement_generation == 7);
    CHECK(report.source_label == "trace");
    CHECK(!report.synthetic_fixture);
    CHECK(report.trace_complete);
    CHECK(report.catalog_size == 2);
    CHECK(report.phase == ExpertPhase::decode);
    CHECK(report.budget_generation == 9);
    CHECK(report.expected_budget_generation == 9);

    // Train segment: both experts observed over 3 rounds.
    REQUIRE(report.train.experts.size() == 2);
    CHECK(report.train.stats_generation == 1);
    CHECK(report.train.stats_epoch == 0);
    CHECK(report.train.experts[0].layer_id == 0 && report.train.experts[0].expert_id == 0);
    CHECK(report.train.experts[1].layer_id == 0 && report.train.experts[1].expert_id == 1);
    const TraceCostExpertResult* train_e0 = find_result(report.train, 0, 0);
    const TraceCostExpertResult* train_e1 = find_result(report.train, 0, 1);
    REQUIRE(train_e0 != nullptr && train_e1 != nullptr);
    CHECK(train_e0->observed_rounds == 3);
    CHECK(train_e1->observed_rounds == 3);
    CHECK(train_e0->priced.last_used_round == 2);
    CHECK(train_e0->priced.selected_rounds_total == 2);
    CHECK(train_e0->priced.cost_known);
    CHECK(near(train_e0->priced.benefit_ns,
               1515.0 * train_e0->forecast.expected_distinct_loads));
    CHECK(near(train_e0->priced.migration_cost_ns, 1515.0));
    CHECK(near(train_e0->priced.uncertainty_ns, 0.0));
    CHECK(near(train_e0->forecast.expected_distinct_loads, 5.0 * 2.0 / 3.0));
    CHECK(train_e0->priced.alloc_bytes == 100);
    CHECK(train_e1->priced.alloc_bytes == 200);
    CHECK(near(train_e1->priced.benefit_ns,
               1515.0 * train_e1->forecast.expected_distinct_loads));

    // Reference composition through the public estimator/wiring/planner APIs.
    TraceStatsReplayReport stats_report;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), request.stats, "trace", false,
                                      stats_report, err));
    const ExpertStats* s0 = find_stats(stats_report.train.snapshot, 0, 0, ExpertPhase::decode);
    REQUIRE(s0 != nullptr);
    DemandForecast f0;
    REQUIRE(forecast_demand_from_stats(*s0, 3, request.demand, f0, err));
    CHECK(near(train_e0->forecast.rate_rows_per_round, f0.rate_rows_per_round));
    CHECK(near(train_e0->forecast.expected_routed_rows, f0.expected_routed_rows));
    CHECK(train_e0->forecast.sample_count == f0.sample_count);
    CHECK(train_e0->forecast.low_confidence == f0.low_confidence);

    // Train plan: capacity 250 admits only the cheaper expert 0 (100 bytes).
    const ExpertPlan& train_plan = report.train.plan;
    CHECK(train_plan.valid);
    CHECK(train_plan.policy == ExpertPlanPolicy::cost_per_byte);
    CHECK(train_plan.changed);
    CHECK(train_plan.reason == ExpertPlanReason::accept);
    CHECK(train_plan.stats_generation == 1);
    CHECK(train_plan.budget_generation == 9);
    CHECK(train_plan.admitted_count == 1);
    REQUIRE(train_plan.admits.size() == 1);
    CHECK(train_plan.admits[0].expert_id == 0);
    CHECK(train_plan.admits[0].alloc_bytes == 100);
    CHECK(train_plan.admitted_bytes == 100);
    CHECK(train_plan.evicted_count == 0);
    CHECK(train_plan.current_resident_bytes == 0);
    CHECK(train_plan.resulting_resident_bytes == 100);
    CHECK(train_plan.net_gain_ns > 0.0);
    CHECK(near(train_plan.net_gain_ns, train_plan.planned_value_ns -
                                           train_plan.baseline_value_ns -
                                           train_plan.migration_cost_ns));

    // Validation segment: request 4 only -> expert 1 alone.
    REQUIRE(report.validation.experts.size() == 1);
    const TraceCostExpertResult* val_e1 = find_result(report.validation, 0, 1);
    REQUIRE(val_e1 != nullptr);
    CHECK(val_e1->observed_rounds == 1);
    CHECK(val_e1->priced.last_used_round == 1);
    CHECK(report.validation.plan.valid && report.validation.plan.changed);
    REQUIRE(report.validation.plan.admits.size() == 1);
    CHECK(report.validation.plan.admits[0].expert_id == 1);
    CHECK(report.validation.plan.admitted_bytes == 200);
    CHECK(report.validation.plan.resulting_resident_bytes == 200);

    // Holdout segment: requests 5 and 6 -> both experts, one selected round each.
    REQUIRE(report.holdout.experts.size() == 2);
    const TraceCostExpertResult* hold_e0 = find_result(report.holdout, 0, 0);
    const TraceCostExpertResult* hold_e1 = find_result(report.holdout, 0, 1);
    REQUIRE(hold_e0 != nullptr && hold_e1 != nullptr);
    CHECK(hold_e0->observed_rounds == 2);
    CHECK(hold_e1->observed_rounds == 2);
    CHECK(report.holdout.plan.valid && report.holdout.plan.changed);
    CHECK(report.holdout.plan.admitted_count == 1);
    REQUIRE(report.holdout.plan.admits.size() == 1);
    CHECK(report.holdout.plan.admits[0].expert_id == 0);

    // Total segment: 6 rounds, both experts selected in 3 rounds.
    REQUIRE(report.total.experts.size() == 2);
    const TraceCostExpertResult* total_e0 = find_result(report.total, 0, 0);
    const TraceCostExpertResult* total_e1 = find_result(report.total, 0, 1);
    REQUIRE(total_e0 != nullptr && total_e1 != nullptr);
    CHECK(total_e0->observed_rounds == 6);
    CHECK(total_e1->observed_rounds == 6);
    CHECK(total_e0->priced.last_used_round == 5);
    CHECK(total_e1->priced.last_used_round == 6);
    CHECK(report.total.plan.valid && report.total.plan.changed);
    CHECK(report.total.plan.admitted_count == 1);
    REQUIRE(report.total.plan.admits.size() == 1);
    CHECK(report.total.plan.admits[0].expert_id == 0);
}

static void test_deterministic_order_and_immutability() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    TraceCostPlanReplayRequest request = base_request();
    // Caller demand fields on the route template are ignored and must stay untouched.
    request.experts[0].route.expected_distinct_loads = 999.0;
    request.experts[0].route.expected_routed_rows = 999.0;
    request.experts[0].route.confidence = 0.77;
    const TraceCostPlanReplayRequest original = request;

    TraceCostPlanReplayReport first;
    TraceCostPlanReplayReport second;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   first, err));
    CHECK(near(first.train.experts[0].forecast.expected_distinct_loads, 5.0 * 2.0 / 3.0));
    CHECK(near(request.experts[0].route.expected_distinct_loads, 999.0));
    CHECK(near(request.experts[0].route.confidence, 0.77));
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   second, err));

    request.experts = {original.experts[1], original.experts[0]};
    TraceCostPlanReplayReport reversed;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   reversed, err));

    CHECK(first.train.experts.size() == reversed.train.experts.size());
    for (size_t i = 0; i < first.train.experts.size(); ++i) {
        CHECK(first.train.experts[i].layer_id == reversed.train.experts[i].layer_id);
        CHECK(first.train.experts[i].expert_id == reversed.train.experts[i].expert_id);
        CHECK(near(first.train.experts[i].priced.benefit_ns,
                   reversed.train.experts[i].priced.benefit_ns));
        CHECK(near(first.train.experts[i].forecast.expected_distinct_loads,
                   reversed.train.experts[i].forecast.expected_distinct_loads));
    }
    CHECK(first.train.plan.admitted_count == reversed.train.plan.admitted_count);
    REQUIRE(first.train.plan.admits.size() == 1);
    REQUIRE(reversed.train.plan.admits.size() == 1);
    CHECK(first.train.plan.admits[0].expert_id == reversed.train.plan.admits[0].expert_id);
    CHECK(near(first.train.plan.net_gain_ns, reversed.train.plan.net_gain_ns));
    CHECK(first.total.plan.admitted_count == reversed.total.plan.admitted_count);
    CHECK(near(first.train.experts[0].priced.benefit_ns,
               second.train.experts[0].priced.benefit_ns));
}

static void test_unknown_cost_fail_closed() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot missing_local = make_system_snapshot(false);
    TraceCostPlanReplayRequest request = base_request();
    request.experts[0].plan_row.resident = true;  // resident row must stay protected
    TraceCostPlanReplayReport report;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, missing_local, "trace", false,
                                   report, err));
    const TraceCostExpertResult* train_e0 = find_result(report.train, 0, 0);
    REQUIRE(train_e0 != nullptr);
    CHECK(!train_e0->priced.cost_known);
    CHECK(near(train_e0->priced.benefit_ns, 0.0));
    CHECK(near(train_e0->priced.migration_cost_ns, 0.0));
    CHECK(near(train_e0->priced.uncertainty_ns, 0.0));
    CHECK(report.train.plan.valid);
    CHECK(report.train.plan.admitted_count == 0);
    CHECK(report.train.plan.evicted_count == 0);
    CHECK(report.train.plan.reason == ExpertPlanReason::insufficient_stats);
    CHECK(report.train.plan.current_resident_bytes == 100);
    CHECK(report.train.plan.resulting_resident_bytes == 100);

    // Local present but no alternative weight path: absent rows are unknown, never zero cost.
    TraceCostPlanReplayRequest no_path = base_request();
    no_path.experts[0].route.host_copy_enabled = false;
    no_path.experts[0].route.host_to_local.enabled = false;
    no_path.experts[1].route = no_path.experts[0].route;
    TraceCostPlanReplayReport no_path_report;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), no_path, make_system_snapshot(),
                                   "trace", false, no_path_report, err));
    const TraceCostExpertResult* np_e0 = find_result(no_path_report.train, 0, 0);
    REQUIRE(np_e0 != nullptr);
    CHECK(!np_e0->priced.cost_known);
    CHECK(near(np_e0->priced.benefit_ns, 0.0));
    CHECK(no_path_report.train.plan.admitted_count == 0);
}

static void test_low_confidence_conservative() {
    const TraceLog log = make_manual_trace();
    TraceCostPlanReplayRequest request = base_request();
    request.demand.min_confidence = 0.9;
    request.estimator.min_confidence = 0.9;
    TraceCostPlanReplayReport report;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, make_system_snapshot(),
                                   "trace", false, report, err));
    const TraceCostExpertResult* train_e0 = find_result(report.train, 0, 0);
    REQUIRE(train_e0 != nullptr);
    CHECK(train_e0->forecast.low_confidence);
    CHECK(train_e0->estimate.low_confidence_fallback);
    // Conservative wiring uses conservative candidate costs; benefit is still positive
    // because the host alternative conservative cost (14015) exceeds local (12500).
    CHECK(train_e0->priced.cost_known);
    CHECK(near(train_e0->priced.benefit_ns,
               1515.0 * train_e0->forecast.expected_distinct_loads));
}

static TraceLog make_phase_trace() {
    TraceLog log;
    for (uint64_t r = 1; r <= 4; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::prefill, r, std::nullopt));
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
        log.events.push_back(event_of(r, 0, ExpertPhase::prefill, r, 1, 2));
        log.events.push_back(event_of(r, 0, ExpertPhase::decode, r, 0, 1));
    }
    return log;
}

static void test_phase_filter_and_mixed_rejection() {
    const TraceLog log = make_phase_trace();
    TraceCostPlanReplayRequest request;
    request.stats.replay = make_config(50, 25, 25);
    request.stats.heat = make_heat();
    request.stats.capacity = 16;
    request.stats.clock_mode = TraceStatsClockMode::none;
    request.stats.catalog = {
        TraceStatsExpertSpec{0, 0, 100},
        TraceStatsExpertSpec{0, 1, 200},
    };
    request.phase = ExpertPhase::decode;
    request.estimator.min_confidence = 0.1;
    request.demand = base_demand();
    request.plan = base_plan();
    request.budget_generation = 9;
    request.expected_budget_generation = 9;
    TraceCostExpertSpec spec;
    spec.layer_id = 0;
    spec.expert_id = 0;
    spec.route = base_route();
    spec.plan_row = base_plan_row(0, 100);
    request.experts = {spec};

    TraceCostPlanReplayReport report;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, make_system_snapshot(),
                                   "trace", false, report, err));
    CHECK(report.phase == ExpertPhase::decode);
    REQUIRE(report.total.experts.size() == 1);
    CHECK(report.total.experts[0].expert_id == 0);
    CHECK(report.total.experts[0].observed_rounds == 4);
    // The stats report still contains both phases, but only decode was planned.
    REQUIRE(report.stats.total.snapshot.experts.size() == 2);

    // Prefill replay uses the prefill expert and prefill route context.
    TraceCostPlanReplayRequest prefill = request;
    prefill.phase = ExpertPhase::prefill;
    TraceCostExpertSpec pspec;
    pspec.layer_id = 0;
    pspec.expert_id = 1;
    pspec.route = base_route();
    pspec.route.phase = ExpertPhase::prefill;
    pspec.plan_row = base_plan_row(1, 200);
    prefill.experts = {pspec};
    TraceCostPlanReplayReport prefill_report;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), prefill, make_system_snapshot(),
                                   "trace", false, prefill_report, err));
    REQUIRE(prefill_report.total.experts.size() == 1);
    CHECK(prefill_report.total.experts[0].expert_id == 1);
    CHECK(prefill_report.total.experts[0].observed_rounds == 4);

    // Route phase must match the selected phase.
    TraceCostPlanReplayRequest mixed = request;
    mixed.experts[0].route.phase = ExpertPhase::prefill;
    TraceCostPlanReplayReport out;
    CHECK(!replay_trace_cost_plan(log, make_expectation(), mixed, make_system_snapshot(), "trace",
                                  false, out, err));
    CHECK(!err.empty());
    CHECK(is_reset_report(out));

    // Observed decode expert 0 missing from caller specs fails closed.
    TraceCostPlanReplayRequest missing = request;
    TraceCostExpertSpec unobserved;
    unobserved.layer_id = 0;
    unobserved.expert_id = 1;
    unobserved.route = base_route();
    unobserved.plan_row = base_plan_row(1, 200);
    missing.experts = {unobserved};
    CHECK(!replay_trace_cost_plan(log, make_expectation(), missing, make_system_snapshot(),
                                  "trace", false, out, err));
    CHECK(!err.empty());
    CHECK(is_reset_report(out));
}

static void test_validation_failures_and_reset() {
    const TraceLog base_log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    const TraceCostPlanReplayRequest good = base_request();
    TraceCostPlanReplayReport out;
    std::string err;
    REQUIRE(replay_trace_cost_plan(base_log, make_expectation(), good, system, "trace", false, out,
                                   err));

    // F3: non-zero system snapshot overflow fails closed before any segment is processed.
    {
        SystemStatsSnapshot overflow(3, 11, 1, system.topology_hash, system.engine_commit,
                                      system.links, system.kernels);
        err = "stale";
        CHECK(!replay_trace_cost_plan(base_log, make_expectation(), good, overflow, "trace",
                                      false, out, err));
        CHECK(err.find("overflow") != std::string::npos);
        CHECK(is_reset_report(out));
    }

    const auto expect_fail = [&](const TraceLog& log, const TraceCostPlanReplayRequest& request,
                                 const SystemStatsSnapshot& snapshot) {
        err = "stale";
        const bool ok = replay_trace_cost_plan(log, make_expectation(), request, snapshot,
                                               "trace", false, out, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(is_reset_report(out));
    };

    TraceCostPlanReplayRequest bad = good;
    bad.stats.capacity = 0;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.phase = static_cast<ExpertPhase>(7);
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.min_confidence = 0.5;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.fast_time_weight = -1.0;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.forecast_horizon_rounds = 0;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.prior_strength = 0.0;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.cold_per_request_probability = -0.1;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.slow_rounds_weight = std::numeric_limits<double>::infinity();
    expect_fail(base_log, bad, system);

    bad = good;
    bad.demand.fast_rounds_weight = std::numeric_limits<double>::max();
    bad.demand.slow_rounds_weight = std::numeric_limits<double>::max();
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts.clear();
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts.push_back(good.experts[0]);
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].plan_row.expert_id = 5;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[1].plan_row.device_id = "GPU-b";
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].plan_row.alloc_bytes = 101;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].plan_row.static_priority = std::numeric_limits<double>::quiet_NaN();
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].plan_row.pinned = true;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].route.phase = ExpertPhase::prefill;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].route.model_id = "model-other";
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts[0].route.host_to_local.key.dst_device_id = "GPU-b";
    expect_fail(base_log, bad, system);

    bad = good;
    bad.plan.capacity_bytes = 0;
    expect_fail(base_log, bad, system);

    bad = good;
    bad.experts.pop_back();  // observed expert 1 has no spec
    expect_fail(base_log, bad, system);

    // System snapshot identity must match the trace identity.
    const SystemStatsSnapshot wrong_topology(3, 11, 0, "topo-other", "engine-synth-1",
                                             system.links, system.kernels);
    expect_fail(base_log, good, wrong_topology);
    const SystemStatsSnapshot wrong_engine(3, 11, 0, "topo-synth-1", "engine-other",
                                           system.links, system.kernels);
    expect_fail(base_log, good, wrong_engine);

    // Forecast whose decayed rate makes expected_routed_rows < expected_distinct_loads
    // fails closed in the estimator route validation instead of being clamped.
    TraceLog decay_log;
    for (uint64_t r = 1; r <= 3; ++r) {
        decay_log.rounds.push_back(
            round_of(r, 0, ExpertPhase::decode, r, uint64_t{1000} * (r - 1)));
    }
    decay_log.events.push_back(event_of(1, 0, ExpertPhase::decode, 1, 0, 1));
    TraceCostPlanReplayRequest decay = good;
    decay.stats.replay = make_config(34, 33, 33);
    decay.stats.heat = ExpertHeatConfig{10, 1000, 1000, 1000};
    decay.stats.clock_mode = TraceStatsClockMode::elapsed_ns;
    decay.stats.catalog = {TraceStatsExpertSpec{0, 0, 100}};
    decay.demand.fast_time_weight = 1.0;
    decay.demand.fast_rounds_weight = 0.0;
    decay.demand.layer_prior_rows_per_round = 0.0;
    decay.demand.prior_strength = 1.0;
    decay.experts = {good.experts[0]};
    expect_fail(decay_log, decay, system);
}

static void test_no_op_and_stale_generation() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    TraceCostPlanReplayRequest request = base_request();
    request.plan.policy = ExpertPlanPolicy::no_op;
    TraceCostPlanReplayReport report;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   report, err));
    for (const TraceCostPlanSegment* segment :
         {&report.train, &report.validation, &report.holdout, &report.total}) {
        CHECK(segment->plan.valid);
        CHECK(!segment->plan.changed);
        CHECK(segment->plan.reason == ExpertPlanReason::legacy);
        CHECK(segment->plan.admitted_count == 0);
    }

    request = base_request();
    request.expected_budget_generation = 10;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   report, err));
    CHECK(report.train.plan.valid);
    CHECK(!report.train.plan.changed);
    CHECK(report.train.plan.reason == ExpertPlanReason::stale_generation);
    CHECK(report.total.plan.reason == ExpertPlanReason::stale_generation);

    request = base_request();
    request.plan.link_pressure = true;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   report, err));
    CHECK(report.train.plan.valid);
    CHECK(!report.train.plan.changed);
    CHECK(report.train.plan.reason == ExpertPlanReason::link_pressure);
}

static void test_cbo07_fixture_integration() {
    Cbo07TraceFixtureSpec spec;
    spec.regime = CboConcurrencyRegime::c2;
    spec.locality = CboExpertLocality::correlated;
    spec.shape = CboWorkloadShape::steady;
    spec.timing = CboTimingMode::active_time_pauses;
    spec.phase_mix = CboPhaseMix::decode_only;
    spec.requests = 12;
    spec.layers = 1;
    spec.experts_per_layer = 4;
    spec.seed = 7;
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));

    TraceExpectation expected;
    expected.identity = info.identity;
    expected.stats_epoch = 11;
    expected.placement_generation = 7;

    std::map<uint32_t, bool> seen;
    std::vector<TraceStatsExpertSpec> catalog;
    std::vector<TraceCostExpertSpec> specs;
    for (const TraceEvent& event : log.events) {
        if (seen.emplace(event.expert_id, true).second) {
            catalog.push_back(
                TraceStatsExpertSpec{event.layer_id, event.expert_id, 100u + 10u * event.expert_id});
        }
    }
    REQUIRE(!catalog.empty());
    for (const TraceStatsExpertSpec& entry : catalog) {
        TraceCostExpertSpec cost;
        cost.layer_id = entry.layer_id;
        cost.expert_id = entry.expert_id;
        cost.route = base_route();
        cost.route.model_id = info.identity.model_id;
        cost.plan_row = base_plan_row(entry.expert_id, entry.alloc_bytes);
        cost.plan_row.layer_id = entry.layer_id;
        specs.push_back(cost);
    }

    TraceCostPlanReplayRequest request;
    request.stats.replay = make_config(50, 33, 17);
    request.stats.heat = make_heat();
    request.stats.capacity = 64;
    request.stats.clock_mode = TraceStatsClockMode::elapsed_ns;
    request.stats.catalog = catalog;
    request.phase = ExpertPhase::decode;
    request.estimator.min_confidence = 0.1;
    request.demand = base_demand();
    request.plan = base_plan();
    request.plan.capacity_bytes = 400;
    request.budget_generation = 9;
    request.expected_budget_generation = 9;
    request.experts = specs;

    TraceCostPlanReplayReport report;
    REQUIRE(replay_trace_cost_plan(log, expected, request,
                                   make_system_snapshot_for(info.identity), info.label, true,
                                   report, err));
    CHECK(err.empty());
    CHECK(report.synthetic_fixture);
    CHECK(report.source_label == info.label);
    CHECK(report.phase == ExpertPhase::decode);
    CHECK(report.trace_complete);
    CHECK(!report.train.experts.empty());
    CHECK(!report.validation.experts.empty());
    CHECK(!report.holdout.experts.empty());
    CHECK(!report.total.experts.empty());
    CHECK(report.train.plan.valid);
    CHECK(report.validation.plan.valid);
    CHECK(report.holdout.plan.valid);
    CHECK(report.total.plan.valid);
    for (const TraceCostExpertResult& result : report.total.experts) {
        CHECK(result.observed_rounds == 12);
        CHECK(result.priced.cost_known);
        CHECK(result.estimate.valid);
        CHECK(result.forecast.expected_distinct_loads > 0.0);
        CHECK(result.forecast.expected_routed_rows >=
              result.forecast.expected_distinct_loads);
    }
}

static void test_zero_observation_demand_validation() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    TraceCostPlanReplayRequest request = base_request();
    request.phase = ExpertPhase::prefill;
    for (TraceCostExpertSpec& spec : request.experts) {
        spec.route.phase = ExpertPhase::prefill;
    }
    TraceCostPlanReplayReport report;
    std::string err;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   report, err));
    CHECK(err.empty());
    // Decode-only trace: prefill has zero observed rows in every segment, yet valid
    // demand parameters still produce four valid empty no-change plans and keep stats.
    CHECK(report.phase == ExpertPhase::prefill);
    CHECK(report.train.experts.empty());
    CHECK(report.validation.experts.empty());
    CHECK(report.holdout.experts.empty());
    CHECK(report.total.experts.empty());
    CHECK(report.train.plan.valid);
    CHECK(report.validation.plan.valid);
    CHECK(report.holdout.plan.valid);
    CHECK(report.total.plan.valid);
    CHECK(report.stats.total.snapshot.experts.size() == 2);

    const auto expect_fail = [&](const TraceCostPlanReplayRequest& bad, const char* needle) {
        err = "stale";
        const bool ok = replay_trace_cost_plan(log, make_expectation(), bad, system, "trace",
                                               false, report, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(err.find(needle) != std::string::npos);
        CHECK(is_reset_report(report));
    };

    TraceCostPlanReplayRequest bad = request;
    bad.demand.fast_rounds_weight = 0.0;
    expect_fail(bad, "demand weight sum must be >0 and finite");

    bad = request;
    bad.demand.fast_time_weight = 0.0;
    bad.demand.slow_time_weight = 0.0;
    bad.demand.fast_rounds_weight = 0.0;
    bad.demand.slow_rounds_weight = 0.0;
    expect_fail(bad, "demand weight sum must be >0 and finite");

    bad = request;
    bad.demand.forecast_horizon_rounds = 0;
    expect_fail(bad, "demand prior/horizon parameters invalid");

    bad = request;
    bad.demand.prior_strength = 0.0;
    expect_fail(bad, "demand prior/horizon parameters invalid");

    bad = request;
    bad.demand.layer_prior_rows_per_round = -1.0;
    expect_fail(bad, "demand prior/horizon parameters invalid");

    bad = request;
    bad.demand.cold_per_request_probability = 1.5;
    expect_fail(bad, "cold per-request probability must be finite in [0,1]");

    bad = request;
    bad.demand.fast_rounds_weight = std::numeric_limits<double>::quiet_NaN();
    expect_fail(bad, "demand weights must be finite and >=0");
}

static void test_deterministic_json_renderer() {
    const TraceLog log = make_manual_trace();
    const SystemStatsSnapshot system = make_system_snapshot();
    const TraceCostPlanReplayRequest request = base_request();
    TraceCostPlanReplayReport r1;
    TraceCostPlanReplayReport r2;
    std::string err = "stale";
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   r1, err));
    CHECK(err.empty());
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), request, system, "trace", false,
                                   r2, err));
    const std::string j1 = render_trace_cost_plan_replay_json(r1);
    const std::string j2 = render_trace_cost_plan_replay_json(r2);
    CHECK(j1 == j2);
    CHECK(render_trace_cost_plan_replay_json(r1) == j1);
    CHECK(j1.back() == '\n');
    CHECK(j1.find("\"schema\":\"cbo-trace-cost-plan-replay-v1\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"trace-cost-plan-replay-report\"") != std::string::npos);
    CHECK(j1.find("\"scope\":\"cpu-offline-single-phase-trace-stats-cost-plan-"
                  "no-hardware-tps\"") != std::string::npos);
    CHECK(j1.find("\"ordering\":\"canonical-segment-expert-order\"") != std::string::npos);
    CHECK(j1.find("\"source\":\"trace\"") != std::string::npos);
    CHECK(j1.find("\"synthetic_fixture\":false") != std::string::npos);
    CHECK(j1.find("\"trace_dropped_events\":0") != std::string::npos);
    CHECK(j1.find("\"trace_complete\":true") != std::string::npos);
    CHECK(j1.find("\"identity\":{\"model_id\":\"model-hash-synth\"") != std::string::npos);
    CHECK(j1.find("\"topology_hash\":\"topo-synth-1\"") != std::string::npos);
    CHECK(j1.find("\"run_id\":\"run-synth-1\"") != std::string::npos);
    CHECK(j1.find("\"stats_epoch\":11") != std::string::npos);
    CHECK(j1.find("\"placement_generation\":7") != std::string::npos);
    CHECK(j1.find("\"replay_config\":{\"split_train_pct\":50,\"split_validation_pct\":33,"
                  "\"split_holdout_pct\":17,\"seed\":1214,\"max_rounds\":4096,"
                  "\"max_events\":16384,\"max_string_bytes\":128}") !=
          std::string::npos);
    CHECK(j1.find("\"clock_mode\":\"none\"") != std::string::npos);
    CHECK(j1.find("\"catalog_size\":2") != std::string::npos);
    CHECK(j1.find("\"phase\":\"decode\"") != std::string::npos);
    CHECK(j1.find("\"budget_generation\":9") != std::string::npos);
    CHECK(j1.find("\"expected_budget_generation\":9") != std::string::npos);
    CHECK(j1.find("\"stats\":{\"identity\":") != std::string::npos);
    CHECK(j1.find("\"snapshot\":{\"generation\":1,\"epoch\":0,\"overflow_count\":0,"
                  "\"experts\":[{\"layer_id\":0,\"expert_id\":0,\"phase\":\"decode\"") !=
          std::string::npos);
    CHECK(j1.find("\"rounds\":[{\"layer_id\":0,\"phase\":\"decode\",\"round_id\":1,"
                  "\"elapsed_ns\":null}") != std::string::npos);
    CHECK(j1.find("\"round_count\":3,\"empty_round_count\":1,\"route_event_count\":3,"
                  "\"routed_rows_total\":6") != std::string::npos);
    CHECK(j1.find("\"segments\":{\"train\":{\"stats_generation\":1,\"stats_epoch\":0,"
                  "\"experts\":[{\"layer_id\":0,\"expert_id\":0,\"observed_rounds\":3,") !=
          std::string::npos);
    CHECK(j1.find("\"forecast\":{\"weighted_heat_rows\":") != std::string::npos);
    CHECK(j1.find("\"estimate\":{\"valid\":true,\"reason\":\"ACCEPT\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"local\",\"eligible\":true,\"reason\":\"ACCEPT\"") !=
          std::string::npos);
    CHECK(j1.find("\"kind\":\"host_to_gpu\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"cpu_execution\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"peer_execution\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"peer_weight_copy\"") != std::string::npos);
    CHECK(j1.find("\"priced\":{\"layer_id\":0,\"expert_id\":0,\"device_id\":\"GPU-a\",") !=
          std::string::npos);
    CHECK(j1.find("\"cost_known\":true") != std::string::npos);
    CHECK(j1.find("\"plan\":{\"valid\":true,\"policy\":\"COST_PER_BYTE\","
                  "\"reason\":\"ACCEPT\",\"changed\":true,") != std::string::npos);
    CHECK(j1.find("\"admits\":[{" ) != std::string::npos);
    CHECK(j1.find("\"evicts\":[") != std::string::npos);
    CHECK(j1.find("\"shortlist\":[{\"layer_id\":") != std::string::npos);
    CHECK(j1.find("\"reason\":\"ACCEPT\"") != std::string::npos);

    // Valid unobserved phase renders four valid empty no-change cost segments.
    TraceCostPlanReplayRequest prefill = request;
    prefill.phase = ExpertPhase::prefill;
    for (TraceCostExpertSpec& spec : prefill.experts) {
        spec.route.phase = ExpertPhase::prefill;
    }
    TraceCostPlanReplayReport prefill_report;
    REQUIRE(replay_trace_cost_plan(log, make_expectation(), prefill, system, "trace", false,
                                   prefill_report, err));
    const std::string jp = render_trace_cost_plan_replay_json(prefill_report);
    CHECK(jp.find("\"phase\":\"prefill\"") != std::string::npos);
    CHECK(jp.find("\"experts\":[]") != std::string::npos);
    size_t empty_expert_segments = 0;
    for (size_t pos = 0; (pos = jp.find("\"experts\":[],\"plan\":", pos)) !=
                         std::string::npos;
         pos += 1) {
        ++empty_expert_segments;
    }
    CHECK(empty_expert_segments == 4);
    CHECK(jp.find("\"plan\":{\"valid\":true,\"policy\":\"COST_PER_BYTE\","
                  "\"reason\":\"NO_GAIN\",\"changed\":false,") != std::string::npos);

    // Dropped-event completeness caveat is rendered.
    TraceLog dropped = log;
    dropped.dropped_events = 5;
    TraceCostPlanReplayReport dropped_report;
    REQUIRE(replay_trace_cost_plan(dropped, make_expectation(), request, system, "trace",
                                   false, dropped_report, err));
    const std::string jd = render_trace_cost_plan_replay_json(dropped_report);
    CHECK(jd.find("\"trace_dropped_events\":5") != std::string::npos);
    CHECK(jd.find("\"trace_complete\":false") != std::string::npos);

    // Elapsed-ns clock mode renders measured numeric round elapsed values.
    TraceLog timed = log;
    for (size_t i = 0; i < timed.rounds.size(); ++i) {
        timed.rounds[i].elapsed_ns = static_cast<uint64_t>(i + 1) * 1000;
    }
    TraceCostPlanReplayRequest timed_request = request;
    timed_request.stats.clock_mode = TraceStatsClockMode::elapsed_ns;
    TraceCostPlanReplayReport timed_report;
    REQUIRE(replay_trace_cost_plan(timed, make_expectation(), timed_request, system, "trace",
                                   false, timed_report, err));
    const std::string jt = render_trace_cost_plan_replay_json(timed_report);
    CHECK(jt.find("\"clock_mode\":\"elapsed_ns\"") != std::string::npos);
    // Fresh segment collectors reset round ordinals: train ends at round 3 (3000 ns),
    // validation at 1 (4000 ns), holdout at 2 (6000 ns), total at 6 (6000 ns).
    CHECK(jt.find("\"round_id\":3,\"elapsed_ns\":3000}") != std::string::npos);
    CHECK(jt.find("\"round_id\":1,\"elapsed_ns\":4000}") != std::string::npos);
    CHECK(jt.find("\"round_id\":2,\"elapsed_ns\":6000}") != std::string::npos);
    CHECK(jt.find("\"round_id\":6,\"elapsed_ns\":6000}") != std::string::npos);
    CHECK(jt.find("\"elapsed_ns\":null") == std::string::npos);

    // Manual unvalidated strings/doubles still render valid JSON: escaped strings and
    // non-finite doubles as JSON null, never raw NaN/Inf tokens.
    TraceCostPlanReplayReport escaped = r1;
    escaped.source_label = "a\"b\\c\n\x01";
    escaped.identity.run_id = "r\"\\\t\x1f";
    if (!escaped.train.experts.empty()) {
        escaped.train.experts[0].priced.device_id = "dev\"\\\n\x02";
        escaped.train.experts[0].forecast.rate_rows_per_round =
            std::numeric_limits<double>::infinity();
        escaped.train.experts[0].estimate.candidates[0].selected_ns =
            -std::numeric_limits<double>::infinity();
    }
    if (!escaped.train.plan.admits.empty()) {
        escaped.train.plan.admits[0].device_id = "mv\"\\\x03";
    }
    escaped.train.plan.net_gain_ns = std::numeric_limits<double>::quiet_NaN();
    const std::string je = render_trace_cost_plan_replay_json(escaped);
    CHECK(je.find("\"source\":\"a\\\"b\\\\c\\n\\u0001\"") != std::string::npos);
    CHECK(je.find("\"run_id\":\"r\\\"\\\\\\t\\u001f\"") != std::string::npos);
    CHECK(je.find("\"device_id\":\"dev\\\"\\\\\\n\\u0002\"") != std::string::npos);
    CHECK(je.find("\"device_id\":\"mv\\\"\\\\\\u0003\"") != std::string::npos);
    CHECK(je.find("\"net_gain_ns\":null") != std::string::npos);
    CHECK(je.find("\"rate_rows_per_round\":null") != std::string::npos);
    CHECK(je.find("\"selected_ns\":null") != std::string::npos);
    CHECK(je.find(":nan") == std::string::npos);
    CHECK(je.find(":inf") == std::string::npos);
    CHECK(je.find("\"source\":\"a\"b") == std::string::npos);
    CHECK(je.back() == '\n');
    for (size_t i = 0; i + 1 < je.size(); ++i) {
        CHECK(static_cast<unsigned char>(je[i]) >= 0x20);
    }
}

int main() {
    test_schema();
    test_exact_segment_cost_plan();
    test_deterministic_order_and_immutability();
    test_unknown_cost_fail_closed();
    test_low_confidence_conservative();
    test_phase_filter_and_mixed_rejection();
    test_validation_failures_and_reset();
    test_no_op_and_stale_generation();
    test_cbo07_fixture_integration();
    test_zero_observation_demand_validation();
    test_deterministic_json_renderer();
    ++g_run;
    if (g_fail == 0) {
        std::printf("trace_cost_plan_replay_test: 11/11 PASS\n");
        return 0;
    }
    std::printf("trace_cost_plan_replay_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
