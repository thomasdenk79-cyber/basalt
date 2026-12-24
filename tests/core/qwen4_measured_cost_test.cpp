// tests/core/qwen4_measured_cost_test.cpp - host-only checks for CBO-06 Qwen4 measured costs.
#include "basalt/core/qwen4_measured_cost.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
            return;                                                           \
        }                                                                     \
    } while (0)

static Qwen4TierViewInput base_view() {
    Qwen4TierViewInput v;
    v.layers = 2;
    v.experts = 3;
    v.adapt_decay = 0.85;
    v.peer_adapt_decay_given = false;
    v.peer_adapt_decay = -1.0;
    v.model_id = "model-hash-test";
    v.layout_id = "layout-test-1";
    v.stats_epoch = 7;
    v.placement_generation = 11;
    v.usage_generation = 13;
    v.stats_generation = 17;
    v.budget_generation = 19;
    v.usage = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    v.main.device_id = "GPU-aaaa-uuid";
    v.main.residency = {0, kQwen4NotResident, 2, kQwen4NotResident, 4, kQwen4NotResident};
    v.main.alloc_bytes = {100, 200, 300, 400, 500, 600};
    v.peers.resize(1);
    v.peers[0].device_id = "GPU-bbbb-uuid";
    v.peers[0].residency.assign(6, kQwen4NotResident);
    v.peers[0].alloc_bytes = {100, 200, 300, 400, 500, 600};
    return v;
}

static ExpertPlanConfig plan_config(ExpertPlanPolicy policy) {
    ExpertPlanConfig c;
    c.policy = policy;
    c.capacity_bytes = 1200;
    c.shortlist_limit = 8;
    c.max_admissions = 4;
    c.max_migration_bytes = 2048;
    c.admit_hysteresis_ns = 5.0;
    c.evict_hysteresis_ns = 2.0;
    c.link_pressure = false;
    return c;
}

static Qwen4MeasuredCostConfig config_for(const Qwen4TierViewInput& v) {
    Qwen4MeasuredCostConfig c;
    c.adapter.plan = plan_config(ExpertPlanPolicy::legacy_lru);
    c.adapter.device_id = "GPU-aaaa-uuid";
    c.adapter.replay_fitted_policy = true;
    c.adapter.expected_stats_generation = v.stats_generation;
    c.adapter.expected_budget_generation = v.budget_generation;
    c.estimator.min_confidence = 0.5;
    c.demand.fast_rounds_weight = 1.0;
    c.demand.layer_prior_rows_per_round = 1.0;
    c.demand.prior_strength = 1.0;
    c.demand.forecast_horizon_rounds = 10;
    c.demand.cold_per_request_probability = 0.0;
    c.demand.cold_requests = 0;
    c.demand.min_confidence = 0.5;
    c.phase = ExpertPhase::decode;
    c.route_template = RouteCostRequest{};
    c.route_template.model_id = "model-hash-test";
    c.route_template.phase = ExpertPhase::decode;
    c.route_template.tensor_layout_id = 1;
    c.route_template.quant_format = QuantFormat::bf16;
    c.route_template.rows_bucket = 1;
    c.route_template.local_device_id = "GPU-aaaa-uuid";
    c.route_template.local_kernel_id = 11;
    c.route_template.local_operation = 3;
    c.route_template.host_copy_enabled = true;
    c.route_template.host_to_local.enabled = true;
    c.route_template.host_to_local.key.src_device_id = "CPU-NUMA0";
    c.route_template.host_to_local.key.dst_device_id = "GPU-aaaa-uuid";
    c.route_template.host_to_local.key.path_kind = TransferPathKind::pinned;
    c.route_template.host_to_local.key.size_bucket_bytes = 1024;
    c.route_template.host_to_local.key.contention_regime = ContentionRegime::isolated;
    c.route_template.host_to_local.bytes = 128;
    c.route_template.host_to_local.extra_ns = 5;
    c.route_template.host_unpack_ns = 300;
    c.expected_stats_generation = 4;
    c.expected_stats_epoch = 2;
    c.expected_system_generation = 6;
    c.expected_system_stats_epoch = 3;
    return c;
}

static StatsSnapshot make_stats() {
    std::vector<ExpertStats> experts;
    for (uint32_t layer = 0; layer < 2; ++layer) {
        for (uint32_t expert = 0; expert < 3; ++expert) {
            ExpertStats row;
            row.layer_id = layer;
            row.expert_id = expert;
            row.phase = ExpertPhase::decode;
            row.selected_rows_total = 10;
            row.selected_rounds_total = layer == 0 ? 5 : 2;
            row.compute_rows_total = 10;
            row.last_used_round = layer == 0 ? 10 : 5;
            row.heat_rounds_fast = 4.0;
            row.heat_time_fast = 0.0;
            row.heat_time_slow = 0.0;
            row.heat_rounds_slow = 0.0;
            row.alloc_bytes = 100 + 100 * (layer * 3 + expert);
            row.sample_count = 3;
            row.confidence = 0.8;
            experts.push_back(row);
        }
    }
    // Extra non-selected-phase rows must be ignored by phase selection.
    ExpertStats prefill;
    prefill.layer_id = 0;
    prefill.expert_id = 0;
    prefill.phase = ExpertPhase::prefill;
    prefill.heat_rounds_fast = 99.0;
    prefill.confidence = 1.0;
    experts.push_back(prefill);
    std::vector<ExpertRoundStats> rounds;
    ExpertRoundStats r0{0, ExpertPhase::decode, 10, std::nullopt};
    ExpertRoundStats r1{1, ExpertPhase::decode, 5, std::nullopt};
    ExpertRoundStats other{0, ExpertPhase::prefill, 20, std::nullopt};
    rounds.push_back(r0);
    rounds.push_back(r1);
    rounds.push_back(other);
    return StatsSnapshot(4, 2, 0, std::move(experts), std::move(rounds));
}

static LinkStats host_link_stats() {
    LinkStats row;
    row.stats_epoch = 3;
    row.topology_hash = "topo-dry";
    row.src_device_id = "CPU-NUMA0";
    row.dst_device_id = "GPU-aaaa-uuid";
    row.path_kind = TransferPathKind::pinned;
    row.size_bucket_bytes = 1024;
    row.contention_regime = ContentionRegime::isolated;
    row.p2p_supported = false;
    row.pinned_supported = true;
    row.negotiated_gen = 4;
    row.negotiated_lanes = 8;
    row.measured_bytes = 256;
    row.sample_count = 2;
    row.latency_ns_p50 = 100;
    row.latency_ns_p95 = 200;
    row.bandwidth_bytes_per_s_p50 = 2.0e9;
    row.bandwidth_bytes_per_s_p10 = 1.0e9;
    row.queue_wait_ns_p95 = 10;
    row.host_stage_bytes = 256;
    row.in_flight_bytes = 256;
    row.active_transfers = 1;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static KernelStats local_kernel_stats() {
    KernelStats row;
    row.stats_epoch = 3;
    row.engine_commit = "engine-dry";
    row.topology_hash = "topo-dry";
    row.device_id = "GPU-aaaa-uuid";
    row.model_id = "model-hash-test";
    row.kernel_id = 11;
    row.operation = 3;
    row.phase = ExpertPhase::decode;
    row.tensor_layout_id = 1;
    row.quant_format = QuantFormat::bf16;
    row.rows_bucket = 1;
    row.shape_id = 0;
    row.hidden_dim = 512;
    row.intermediate_dim = 1024;
    row.sample_count = 2;
    row.time_ns_p50 = 11000;
    row.time_ns_p95 = 12000;
    row.bandwidth_bytes_per_s = 1.0e9;
    row.measured_flops_per_s = 2.0e12;
    row.workspace_bytes = 0;
    row.launch_ns = 500;
    row.occupancy_ratio_sampled = 0.6;
    row.quality_gate_id = 7;
    row.supported = true;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static SystemStatsSnapshot make_system(bool with_measurements = true) {
    std::vector<LinkStats> links;
    std::vector<KernelStats> kernels;
    if (with_measurements) {
        links.push_back(host_link_stats());
        kernels.push_back(local_kernel_stats());
    }
    return SystemStatsSnapshot(6, 3, 0, "topo-dry", "engine-dry", std::move(links),
                               std::move(kernels));
}

static void owner_scope_and_costed_plan() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig config = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, config, out, err));
    CHECK(err.empty());
    CHECK(out.valid);
    CHECK(std::string(qwen4_measured_cost_schema_version()) == "cbo06-qwen4-measured-cost-v1");
    CHECK(out.stats_generation == 4 && out.stats_epoch == 2);
    CHECK(out.system_generation == 6 && out.system_stats_epoch == 3);
    CHECK(out.owner.valid && out.owner.rows.size() == 12);
    CHECK(out.request.experts.size() == 6);
    CHECK(out.rows.size() == 6);
    CHECK(out.request.config.policy == ExpertPlanPolicy::legacy_lru);
    CHECK(out.plan.valid && out.plan.policy == ExpertPlanPolicy::legacy_lru);

    for (size_t i = 0; i < 6; ++i) {
        const uint32_t layer = static_cast<uint32_t>(i / 3);
        const uint32_t expert = static_cast<uint32_t>(i % 3);
        const Qwen4MeasuredCostRow& row = out.rows[i];
        CHECK(row.layer_id == layer && row.expert_id == expert);
        CHECK(row.observed_rounds == (layer == 0 ? 10u : 5u));
        CHECK(std::fabs(row.forecast.rate_rows_per_round - 2.5) < 1e-12);
        CHECK(std::fabs(row.forecast.expected_routed_rows - 25.0) < 1e-12);
        CHECK(std::fabs(row.forecast.expected_distinct_loads - (layer == 0 ? 5.0 : 4.0)) < 1e-12);
        CHECK(std::fabs(row.forecast.confidence - 0.8) < 1e-12);
        CHECK(!row.forecast.low_confidence);
        CHECK(row.estimate.valid && row.estimate.candidates.size() == 5);
        CHECK(row.estimate.candidates[0].eligible);  // local measured
        CHECK(row.estimate.candidates[1].eligible);  // host-to-gpu measured
        CHECK(row.estimate.reason == CostReason::accept);
        const ExpertPlanExpert& priced = out.rows[i].priced;
        CHECK(priced.layer_id == layer && priced.expert_id == expert);
        CHECK(priced.cost_known);
        CHECK(priced.benefit_ns > 0.0);
        CHECK(priced.selected_rounds_total == (layer == 0 ? 5u : 2u));
        CHECK(priced.last_used_round == (layer == 0 ? 10u : 5u));
        CHECK(std::fabs(priced.heat_rounds_fast - 4.0) < 1e-12);
        if (i % 2 == 0) {
            CHECK(priced.resident);
            CHECK(priced.migration_cost_ns == 0.0);
        } else {
            CHECK(!priced.resident);
            CHECK(priced.migration_cost_ns > 0.0);
        }
    }
    CHECK(out.owner.rows[0].device_id == "GPU-aaaa-uuid");
    CHECK(out.owner.rows[6].device_id == "GPU-bbbb-uuid");
}

static void unknown_cost_stays_unknown() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot empty = make_system(false);
    const Qwen4MeasuredCostConfig config = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, empty, config, out, err));
    CHECK(out.valid && out.rows.size() == 6);
    for (const Qwen4MeasuredCostRow& row : out.rows) {
        CHECK(row.estimate.valid);
        CHECK(!row.estimate.candidates[0].eligible);
        CHECK(!row.estimate.candidates[1].eligible);
        CHECK(!row.priced.cost_known);
        CHECK(row.priced.benefit_ns == 0.0);
        CHECK(row.priced.migration_cost_ns == 0.0);
    }
    CHECK(out.plan.valid);
    CHECK(!out.plan.changed);
    CHECK(out.plan.admits.empty() && out.plan.evicts.empty());

    // Resident row with only local measured is known with zero benefit; absent row
    // without any weight path remains unknown (never zero-cost).
    SystemStatsSnapshot local_only =
        SystemStatsSnapshot(6, 3, 0, "topo-dry", "engine-dry", {}, {local_kernel_stats()});
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, local_only, config, out, err));
    CHECK(out.valid);
    CHECK(out.rows[0].priced.resident && out.rows[0].priced.cost_known);
    CHECK(out.rows[0].priced.benefit_ns == 0.0);
    CHECK(!out.rows[1].priced.resident && !out.rows[1].priced.cost_known);
}

static void low_confidence_fallback_costed() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    std::vector<ExpertStats> experts;
    for (uint32_t layer = 0; layer < 2; ++layer) {
        for (uint32_t expert = 0; expert < 3; ++expert) {
            ExpertStats row;
            row.layer_id = layer;
            row.expert_id = expert;
            row.phase = ExpertPhase::decode;
            row.selected_rounds_total = 5;
            row.heat_rounds_fast = 4.0;
            row.alloc_bytes = 100;
            row.sample_count = 1;
            row.confidence = 0.25;
            experts.push_back(row);
        }
    }
    std::vector<ExpertRoundStats> rounds;
    rounds.push_back(ExpertRoundStats{0, ExpertPhase::decode, 10, std::nullopt});
    rounds.push_back(ExpertRoundStats{1, ExpertPhase::decode, 10, std::nullopt});
    const StatsSnapshot stats(4, 2, 0, std::move(experts), std::move(rounds));
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig config = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, config, out, err));
    for (const Qwen4MeasuredCostRow& row : out.rows) {
        CHECK(row.forecast.low_confidence);
        CHECK(row.estimate.low_confidence_fallback);
        CHECK(row.estimate.reason == CostReason::insufficient_stats);
        CHECK(row.estimate.candidates[0].eligible);
        CHECK(row.priced.cost_known);
    }
}

static void generation_and_overflow_binding_fail_closed() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig good = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;

    Qwen4MeasuredCostConfig c = good;
    c.expected_stats_generation = 99;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    CHECK(!out.valid && out.rows.empty() && !out.plan.valid && !err.empty());

    c = good;
    c.expected_stats_epoch = 99;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.expected_system_generation = 99;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.expected_system_stats_epoch = 99;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));

    const StatsSnapshot stats_overflow(4, 2, 1, stats.experts, stats.rounds);
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, good, out, err));
    CHECK(!build_qwen4_measured_cost_plan(v, stats_overflow, system, good, out, err));
    CHECK(!out.valid && out.rows.empty());
    const SystemStatsSnapshot system_overflow(6, 3, 1, system.topology_hash,
                                              system.engine_commit, system.links,
                                              system.kernels);
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system_overflow, good, out, err));
    CHECK(!out.valid && out.rows.empty());
}

static void template_bindings_fail_closed() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig good = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;

    Qwen4MeasuredCostConfig c = good;
    c.route_template.model_id = "other-model";
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.route_template.phase = ExpertPhase::prefill;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.route_template.local_device_id = "GPU-bbbb-uuid";
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.route_template.expected_distinct_loads = 1.0;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.route_template.expected_routed_rows = 1.0;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.route_template.confidence = 0.5;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    c = good;
    c.phase = static_cast<ExpertPhase>(99);
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    CHECK(!out.valid && out.rows.empty() && !out.plan.valid && !err.empty());
}

static void phase_and_missing_stats_fail_closed() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig good = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;

    // Wrong phase (prefill) has only one stats row/round and must fail closed.
    Qwen4MeasuredCostConfig c = good;
    c.phase = ExpertPhase::prefill;
    c.route_template.phase = ExpertPhase::prefill;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));

    // Missing expert stats row.
    std::vector<ExpertStats> missing = stats.experts;
    for (size_t i = 0; i < missing.size(); ++i) {
        if (missing[i].phase == ExpertPhase::decode && missing[i].layer_id == 1 &&
            missing[i].expert_id == 2) {
            missing.erase(missing.begin() + static_cast<long>(i));
            break;
        }
    }
    const StatsSnapshot stats_missing(4, 2, 0, std::move(missing), stats.rounds);
    CHECK(!build_qwen4_measured_cost_plan(v, stats_missing, system, good, out, err));

    // Duplicate expert stats row.
    std::vector<ExpertStats> dup = stats.experts;
    dup.push_back(dup[0]);
    const StatsSnapshot stats_dup(4, 2, 0, std::move(dup), stats.rounds);
    CHECK(!build_qwen4_measured_cost_plan(v, stats_dup, system, good, out, err));

    // Extra phase expert outside the owner catalog.
    std::vector<ExpertStats> extra = stats.experts;
    ExpertStats foreign = extra[0];
    foreign.expert_id = 99;
    extra.push_back(foreign);
    const StatsSnapshot stats_extra(4, 2, 0, std::move(extra), stats.rounds);
    CHECK(!build_qwen4_measured_cost_plan(v, stats_extra, system, good, out, err));

    // Missing round row for layer 1.
    std::vector<ExpertRoundStats> rounds = stats.rounds;
    rounds.erase(rounds.begin() + 1);
    const StatsSnapshot stats_no_round(4, 2, 0, stats.experts, std::move(rounds));
    CHECK(!build_qwen4_measured_cost_plan(v, stats_no_round, system, good, out, err));

    // Zero round id and duplicate round row.
    std::vector<ExpertRoundStats> zero_round = stats.rounds;
    zero_round[0].round_id = 0;
    const StatsSnapshot stats_zero(4, 2, 0, stats.experts, std::move(zero_round));
    CHECK(!build_qwen4_measured_cost_plan(v, stats_zero, system, good, out, err));
    std::vector<ExpertRoundStats> dup_round = stats.rounds;
    dup_round.push_back(dup_round[0]);
    const StatsSnapshot stats_dup_round(4, 2, 0, stats.experts, std::move(dup_round));
    CHECK(!build_qwen4_measured_cost_plan(v, stats_dup_round, system, good, out, err));
    CHECK(!out.valid && out.rows.empty() && !out.plan.valid && !err.empty());
}

static void no_op_and_policy_gate() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    Qwen4MeasuredCostConfig c = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;

    c.adapter.plan = plan_config(ExpertPlanPolicy::no_op);
    c.adapter.replay_fitted_policy = false;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    CHECK(out.valid && out.plan.valid && !out.plan.changed);
    CHECK(out.plan.reason == ExpertPlanReason::legacy);

    c.adapter.plan = plan_config(ExpertPlanPolicy::cost_per_byte);
    c.adapter.replay_fitted_policy = false;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    CHECK(!out.valid && !out.plan.valid);

    c.adapter.replay_fitted_policy = true;
    c.adapter.plan.link_pressure = true;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, c, out, err));
    CHECK(out.valid && out.plan.valid && !out.plan.changed);
    CHECK(out.plan.reason == ExpertPlanReason::link_pressure);
}

static void failure_resets_output() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig good = config_for(v);
    Qwen4MeasuredCostResult out;
    std::string err;
    REQUIRE(build_qwen4_measured_cost_plan(v, stats, system, good, out, err));
    CHECK(out.valid && !out.rows.empty());
    Qwen4MeasuredCostConfig bad = good;
    bad.expected_stats_generation = 12345;
    CHECK(!build_qwen4_measured_cost_plan(v, stats, system, bad, out, err));
    CHECK(!out.valid && out.rows.empty() && out.request.experts.empty());
    CHECK(!out.plan.valid && !out.owner.valid);
    CHECK(out.stats_generation == 0 && out.system_generation == 0);
}

int main() {
    owner_scope_and_costed_plan();
    unknown_cost_stays_unknown();
    low_confidence_fallback_costed();
    generation_and_overflow_binding_fail_closed();
    template_bindings_fail_closed();
    phase_and_missing_stats_fail_closed();
    no_op_and_policy_gate();
    failure_resets_output();
    std::printf("qwen4_measured_cost_test: %d/%d groups passed\n", g_run - g_fail, g_run);
    return g_fail == 0 ? 0 : 1;
}
