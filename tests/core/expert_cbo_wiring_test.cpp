// tests/core/expert_cbo_wiring_test.cpp - host-only checks for CBO-06 cost-gate wiring.
#include "basalt/core/expert_cbo_wiring.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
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

static CandidateCost candidate(CostCandidateKind kind, bool eligible, double conservative_ns,
                               double transfer_ns = 0.0) {
    CandidateCost c;
    c.kind = kind;
    c.eligible = eligible;
    c.reason = eligible ? CostReason::accept : CostReason::insufficient_stats;
    c.nominal_ns = conservative_ns;
    c.conservative_ns = conservative_ns;
    c.selected_ns = conservative_ns;
    c.uncertainty_ns = 0.0;
    c.horizon_selected_ns = conservative_ns;
    c.conservative_transfer_ns = transfer_ns;
    return c;
}

static RouteCostEstimate estimate(double loads, bool local_ok, bool host_ok, bool peer_copy_ok) {
    RouteCostEstimate e;
    e.valid = true;
    e.expected_distinct_loads = loads;
    e.candidates.push_back(candidate(CostCandidateKind::local, local_ok, 10.0));
    e.candidates.push_back(
        candidate(CostCandidateKind::host_to_gpu, host_ok, 30.0, 20.0));
    e.candidates.push_back(candidate(CostCandidateKind::cpu_execution, false, 0.0));
    e.candidates.push_back(candidate(CostCandidateKind::peer_execution, false, 0.0));
    e.candidates.push_back(
        candidate(CostCandidateKind::peer_weight_copy, peer_copy_ok, 25.0, 15.0));
    return e;
}

static ExpertPlanExpert base_expert(bool resident) {
    ExpertPlanExpert e;
    e.layer_id = 2;
    e.expert_id = 7;
    e.device_id = "GPU-a";
    e.alloc_bytes = 512;
    e.resident = resident;
    e.benefit_ns = 999.0;  // overwritten by wiring
    e.migration_cost_ns = 0.0;
    e.uncertainty_ns = 999.0;
    e.cost_known = false;
    return e;
}

static void test_stats_copy() {
    ExpertStats stats;
    stats.layer_id = 2;
    stats.expert_id = 7;
    stats.last_used_round = 41;
    stats.selected_rounds_total = 9;
    stats.heat_time_fast = 1.5;
    stats.heat_time_slow = 2.5;
    stats.heat_rounds_fast = 3.5;
    stats.heat_rounds_slow = 4.5;
    ExpertPlanExpert row = base_expert(true);
    row.alloc_bytes = 777;
    row.pinned = true;
    row.static_priority = 12.0;
    std::string err;
    REQUIRE(apply_expert_stats_to_plan_expert(stats, row, err));
    CHECK(err.empty());
    CHECK(row.last_used_round == 41);
    CHECK(row.selected_rounds_total == 9);
    CHECK(near(row.heat_time_fast, 1.5));
    CHECK(near(row.heat_rounds_slow, 4.5));
    CHECK(row.alloc_bytes == 777);
    CHECK(row.pinned);
    CHECK(near(row.static_priority, 12.0));

    stats.expert_id = 8;
    const ExpertPlanExpert before = row;
    CHECK(!apply_expert_stats_to_plan_expert(stats, row, err));
    CHECK(!err.empty());
    CHECK(row.expert_id == before.expert_id && near(row.heat_time_fast, 1.5));

    stats.expert_id = 7;
    stats.heat_time_slow = std::numeric_limits<double>::infinity();
    CHECK(!apply_expert_stats_to_plan_expert(stats, row, err));
}

static void test_price_resident_and_absent() {
    const RouteCostEstimate e = estimate(5.0, true, true, true);
    std::string err;
    ExpertPlanExpert out;

    // Resident: local horizon 50, best alternative 25*5=125 -> benefit 75, migration 0.
    ExpertPlanExpert resident = base_expert(true);
    REQUIRE(price_plan_expert_from_cost(resident, e, out, err));
    CHECK(out.resident);
    CHECK(out.cost_known);
    CHECK(near(out.benefit_ns, 75.0));
    CHECK(near(out.uncertainty_ns, 0.0));
    CHECK(near(out.migration_cost_ns, 0.0));
    CHECK(out.alloc_bytes == 512);

    // Absent: same benefit; migration min(30-10, 25-10) = 15.
    ExpertPlanExpert absent = base_expert(false);
    REQUIRE(price_plan_expert_from_cost(absent, e, out, err));
    CHECK(!out.resident);
    CHECK(out.cost_known);
    CHECK(near(out.benefit_ns, 75.0));
    CHECK(near(out.uncertainty_ns, 0.0));
    CHECK(near(out.migration_cost_ns, 15.0));
}

static void test_unknowns_never_zero_cost() {
    std::string err;
    ExpertPlanExpert out;

    RouteCostEstimate no_local = estimate(5.0, false, true, true);
    REQUIRE(price_plan_expert_from_cost(base_expert(false), no_local, out, err));
    CHECK(!out.cost_known);
    CHECK(near(out.benefit_ns, 0.0));
    CHECK(near(out.migration_cost_ns, 0.0));
    CHECK(near(out.uncertainty_ns, 0.0));

    RouteCostEstimate no_path = estimate(5.0, true, false, false);
    REQUIRE(price_plan_expert_from_cost(base_expert(false), no_path, out, err));
    CHECK(!out.cost_known);
    CHECK(near(out.benefit_ns, 0.0));
    CHECK(near(out.migration_cost_ns, 0.0));

    // Resident with no measured alternative still known via local execution: benefit 0.
    REQUIRE(price_plan_expert_from_cost(base_expert(true), no_path, out, err));
    CHECK(out.cost_known);
    CHECK(near(out.benefit_ns, 0.0));
    CHECK(near(out.migration_cost_ns, 0.0));
}

static void test_validation_failures() {
    std::string err;
    ExpertPlanExpert out;

    RouteCostEstimate invalid;
    invalid.valid = false;
    CHECK(!price_plan_expert_from_cost(base_expert(false), invalid, out, err));
    CHECK(!err.empty());
    CHECK(!out.cost_known && near(out.benefit_ns, 0.0));

    RouteCostEstimate wrong_order = estimate(5.0, true, true, true);
    std::swap(wrong_order.candidates[0], wrong_order.candidates[1]);
    CHECK(!price_plan_expert_from_cost(base_expert(false), wrong_order, out, err));

    RouteCostEstimate bad_loads = estimate(0.0, true, true, true);
    CHECK(!price_plan_expert_from_cost(base_expert(false), bad_loads, out, err));

    RouteCostEstimate nan_cost = estimate(5.0, true, true, true);
    nan_cost.candidates[0].conservative_ns = std::numeric_limits<double>::quiet_NaN();
    CHECK(!price_plan_expert_from_cost(base_expert(false), nan_cost, out, err));

    RouteCostEstimate negative_migration = estimate(5.0, true, true, true);
    negative_migration.candidates[4].conservative_ns = 5.0;  // below local 10
    CHECK(!price_plan_expert_from_cost(base_expert(false), negative_migration, out, err));
}

static void test_request_wiring_and_planner() {
    ExpertPlanRequest base;
    base.config.policy = ExpertPlanPolicy::cost_per_byte;
    base.config.capacity_bytes = 2048;
    base.config.shortlist_limit = 8;
    base.config.max_admissions = 1;
    base.config.max_migration_bytes = 2048;
    base.config.admit_hysteresis_ns = 0.0;
    base.config.evict_hysteresis_ns = 0.0;
    base.stats_generation = 5;
    base.expected_stats_generation = 5;
    base.budget_generation = 6;
    base.expected_budget_generation = 6;

    ExpertPlanExpert r = base_expert(true);
    r.expert_id = 1;
    r.resident = true;
    ExpertPlanExpert a = base_expert(false);
    a.expert_id = 2;
    a.alloc_bytes = 1024;
    base.experts = {r, a};

    std::vector<RouteCostEstimate> estimates = {estimate(5.0, true, true, true),
                                                estimate(2.0, true, true, true)};
    ExpertPlanRequest wired;
    std::string err;
    REQUIRE(wire_plan_request_from_costs(base, estimates, wired, err));
    CHECK(wired.stats_generation == 5);
    CHECK(wired.budget_generation == 6);
    CHECK(wired.experts.size() == 2);
    CHECK(wired.experts[0].resident && near(wired.experts[0].benefit_ns, 75.0));
    CHECK(near(wired.experts[0].migration_cost_ns, 0.0));
    // Absent expert: local horizon 20, best alt 50 -> benefit 30; migration 15.
    CHECK(near(wired.experts[1].benefit_ns, 30.0));
    CHECK(near(wired.experts[1].migration_cost_ns, 15.0));

    ExpertPlan plan;
    REQUIRE(plan_expert_residency(wired, plan, err));
    CHECK(plan.valid);
    CHECK(plan.changed);
    CHECK(plan.admitted_count == 1);
    CHECK(plan.admits.size() == 1 && plan.admits[0].expert_id == 2);
    CHECK(plan.evicted_count == 0);

    // Size mismatch fails closed and resets output.
    estimates.pop_back();
    CHECK(!wire_plan_request_from_costs(base, estimates, wired, err));
    CHECK(!wired.config.capacity_bytes && wired.experts.empty());

    // Invalid final request (resident bytes over capacity) fails closed.
    base.config.capacity_bytes = 256;
    estimates = {estimate(5.0, true, true, true), estimate(2.0, true, true, true)};
    CHECK(!wire_plan_request_from_costs(base, estimates, wired, err));
    CHECK(!wired.config.capacity_bytes && wired.experts.empty());
}

static KernelKey make_kernel_key() {
    KernelKey key;
    key.device_id = "GPU-a";
    key.model_id = "model-hash-synth";
    key.kernel_id = 101;
    key.operation = 201;
    key.phase = ExpertPhase::decode;
    key.tensor_layout_id = 11;
    key.quant_format = QuantFormat::mx_fp4;
    key.rows_bucket = 4;
    key.shape_id = 0;
    return key;
}

static LinkKey make_host_link_key() {
    LinkKey key;
    key.src_device_id = "CPU-NUMA0";
    key.dst_device_id = "GPU-a";
    key.path_kind = TransferPathKind::pinned;
    key.size_bucket_bytes = 1024;
    key.contention_regime = ContentionRegime::isolated;
    return key;
}

static SystemStatsSnapshot make_snapshot() {
    KernelStats kernel;
    kernel.stats_epoch = 11;
    kernel.engine_commit = "engine-synth-1";
    kernel.topology_hash = "topo-synth-1";
    const KernelKey kk = make_kernel_key();
    kernel.device_id = kk.device_id;
    kernel.model_id = kk.model_id;
    kernel.kernel_id = kk.kernel_id;
    kernel.operation = kk.operation;
    kernel.phase = kk.phase;
    kernel.tensor_layout_id = kk.tensor_layout_id;
    kernel.quant_format = kk.quant_format;
    kernel.rows_bucket = kk.rows_bucket;
    kernel.shape_id = kk.shape_id;
    kernel.hidden_dim = 512;
    kernel.intermediate_dim = 1024;
    kernel.sample_count = 2;
    kernel.time_ns_p50 = 100;
    kernel.time_ns_p95 = 120;
    kernel.bandwidth_bytes_per_s = 1.0e9;
    kernel.measured_flops_per_s = 1.0e12;
    kernel.workspace_bytes = 4096;
    kernel.launch_ns = 10;
    kernel.occupancy_ratio_sampled = 0.6;
    kernel.quality_gate_id = 7;
    kernel.supported = true;
    kernel.last_sample_ns = 1000;
    kernel.valid = true;

    LinkStats link;
    link.stats_epoch = 11;
    link.topology_hash = "topo-synth-1";
    const LinkKey lk = make_host_link_key();
    link.src_device_id = lk.src_device_id;
    link.dst_device_id = lk.dst_device_id;
    link.path_kind = lk.path_kind;
    link.size_bucket_bytes = lk.size_bucket_bytes;
    link.contention_regime = lk.contention_regime;
    link.p2p_supported = false;
    link.pinned_supported = true;
    link.negotiated_gen = 4;
    link.negotiated_lanes = 8;
    link.measured_bytes = 1024;
    link.sample_count = 2;
    link.latency_ns_p50 = 100;
    link.latency_ns_p95 = 150;
    link.bandwidth_bytes_per_s_p50 = 2.0e9;
    link.bandwidth_bytes_per_s_p10 = 1.0e9;
    link.queue_wait_ns_p95 = 10;
    link.host_stage_bytes = 0;
    link.in_flight_bytes = 0;
    link.active_transfers = 1;
    link.last_sample_ns = 1000;
    link.valid = true;
    return SystemStatsSnapshot(3, 11, 0, "topo-synth-1", "engine-synth-1", {link}, {kernel});
}

static void test_estimator_roundtrip() {
    const SystemStatsSnapshot snapshot = make_snapshot();
    RouteCostRequest route;
    route.model_id = "model-hash-synth";
    route.phase = ExpertPhase::decode;
    route.tensor_layout_id = 11;
    route.quant_format = QuantFormat::mx_fp4;
    route.rows_bucket = 4;
    route.local_device_id = "GPU-a";
    route.local_kernel_id = 101;
    route.local_operation = 201;
    route.cpu_device_id = "CPU-NUMA0";
    route.expected_distinct_loads = 2.0;
    route.expected_routed_rows = 8.0;
    route.confidence = 0.8;
    route.host_copy_enabled = true;
    route.host_to_local.enabled = true;
    route.host_to_local.key = make_host_link_key();
    route.host_to_local.bytes = 1024;

    CostEstimatorConfig config;
    config.min_confidence = 0.5;
    RouteCostEstimate est;
    std::string err;
    REQUIRE(estimate_route_cost(route, snapshot, config, est, err));
    CHECK(est.valid);
    CHECK(est.candidates[0].eligible);
    CHECK(est.candidates[1].eligible);

    ExpertPlanExpert out;
    REQUIRE(price_plan_expert_from_cost(base_expert(false), est, out, err));
    CHECK(out.cost_known);
    CHECK(out.benefit_ns > 0.0);
    CHECK(out.migration_cost_ns > 0.0);
    CHECK(near(out.uncertainty_ns, 0.0));
}

int main() {
    test_stats_copy();
    test_price_resident_and_absent();
    test_unknowns_never_zero_cost();
    test_validation_failures();
    test_request_wiring_and_planner();
    test_estimator_roundtrip();
    ++g_run;
    if (g_fail == 0) {
        ++g_passed;
        std::printf("expert_cbo_wiring_test: 6/6 PASS\n");
        return 0;
    }
    std::printf("expert_cbo_wiring_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
