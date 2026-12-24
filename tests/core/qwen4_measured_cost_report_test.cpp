// tests/core/qwen4_measured_cost_report_test.cpp - host-only checks for the
// CBO-06 Qwen4 measured-cost canonical report renderer.
#include "basalt/core/qwen4_measured_cost_report.hpp"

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

static Qwen4MeasuredCostConfig config_for(const Qwen4TierViewInput& v) {
    ExpertPlanConfig plan;
    plan.policy = ExpertPlanPolicy::legacy_lru;
    plan.capacity_bytes = 1200;
    plan.shortlist_limit = 8;
    plan.max_admissions = 4;
    plan.max_migration_bytes = 2048;
    plan.admit_hysteresis_ns = 5.0;
    plan.evict_hysteresis_ns = 2.0;
    plan.link_pressure = false;
    Qwen4MeasuredCostConfig c;
    c.adapter.plan = plan;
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
            row.alloc_bytes = 100 + 100 * (layer * 3 + expert);
            row.sample_count = 3;
            row.confidence = 0.8;
            experts.push_back(row);
        }
    }
    std::vector<ExpertRoundStats> rounds;
    rounds.push_back(ExpertRoundStats{0, ExpertPhase::decode, 10, std::nullopt});
    rounds.push_back(ExpertRoundStats{1, ExpertPhase::decode, 5, std::nullopt});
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

static bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

static void schema_and_canonical_report() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig config = config_for(v);
    std::string out1;
    std::string out2;
    std::string err;

    REQUIRE(render_qwen4_measured_cost_report_json(v, stats, system, config,
                                                  size_t{1} << 20, out1, err));
    CHECK(err.empty());
    CHECK(!out1.empty());
    CHECK(std::string(qwen4_measured_cost_report_schema_version()) ==
          "cbo06-qwen4-measured-cost-report-v1");
    const std::string prefix =
        "{\"schema\":\"cbo06-qwen4-measured-cost-report-v1\",\"scope\":"
        "\"offline-cpu-dry-no-hardware-tps\",\"phase\":\"decode\",\"provenance\":";
    CHECK(out1.compare(0, prefix.size(), prefix) == 0);
    CHECK(contains(out1, "\"stats_generation\":4,\"stats_epoch\":2,"
                         "\"system_generation\":6,\"system_stats_epoch\":3"));
    CHECK(contains(out1, "\"model_id\":\"model-hash-test\",\"layout_id\":\"layout-test-1\""));
    CHECK(contains(out1, "\"placement_generation\":11,\"usage_generation\":13,"
                         "\"stats_generation\":17,\"budget_generation\":19"));
    CHECK(contains(out1, "\"row_count\":12"));
    CHECK(contains(out1, "\"policy\":\"LEGACY_LRU\",\"reason\":\"ACCEPT\",\"changed\":true"));
    CHECK(contains(out1, "\"current_resident_bytes\":900,\"resulting_resident_bytes\":1100,"
                         "\"admitted_bytes\":200,\"evicted_bytes\":0"));
    CHECK(contains(out1, "\"admitted_count\":1,\"evicted_count\":0"));
    CHECK(contains(out1, "\"admits\":[{\"layer_id\":0"));
    CHECK(contains(out1, "\"evicts\":[]"));
    CHECK(contains(out1, "\"observed_rounds\":10"));
    CHECK(contains(out1, "\"observed_rounds\":5"));
    CHECK(contains(out1, "\"expected_distinct_loads\":5"));
    CHECK(contains(out1, "\"expected_routed_rows\":25"));
    CHECK(contains(out1, "\"confidence\":0.8"));
    CHECK(contains(out1, "\"kind\":\"local\""));
    CHECK(contains(out1, "\"kind\":\"host_to_gpu\""));
    CHECK(contains(out1, "\"kind\":\"cpu_execution\""));
    CHECK(contains(out1, "\"kind\":\"peer_execution\""));
    CHECK(contains(out1, "\"kind\":\"peer_weight_copy\""));
    CHECK(contains(out1, "\"cost_known\":true"));
    CHECK(out1.back() == '}');
    CHECK(out1.find('\n') == std::string::npos);
    CHECK(!contains(out1, ":nan"));
    CHECK(!contains(out1, ":inf"));
    CHECK(!contains(out1, ":null"));

    CHECK(render_qwen4_measured_cost_report_json(v, stats, system, config,
                                                 size_t{1} << 20, out2, err));
    CHECK(err.empty());
    CHECK(out1 == out2);
    CHECK(out1.size() > 4000);

    // Exact size succeeds, one byte below fails closed with cleared output.
    CHECK(render_qwen4_measured_cost_report_json(v, stats, system, config,
                                                 out1.size(), out2, err));
    CHECK(err.empty() && out2 == out1);
    out2 = "stale";
    CHECK(!render_qwen4_measured_cost_report_json(v, stats, system, config,
                                                  out1.size() - 1, out2, err));
    CHECK(out2.empty());
    CHECK(contains(err, "max_bytes"));
    err.clear();
    out2 = "stale";
    CHECK(!render_qwen4_measured_cost_report_json(v, stats, system, config, 0,
                                                  out2, err));
    CHECK(out2.empty() && !err.empty());
}

static void unknown_cost_no_moves_report() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot empty = make_system(false);
    const Qwen4MeasuredCostConfig config = config_for(v);
    std::string out;
    std::string err;
    REQUIRE(render_qwen4_measured_cost_report_json(v, stats, empty, config,
                                                   size_t{1} << 20, out, err));
    CHECK(err.empty());
    CHECK(contains(out, "\"cost_known\":false"));
    CHECK(contains(out, "\"benefit_ns\":0,\"migration_cost_ns\":0,\"uncertainty_ns\":0"));
    CHECK(contains(out, "\"changed\":false"));
    CHECK(contains(out, "\"admitted_bytes\":0,\"evicted_bytes\":0"));
    CHECK(contains(out, "\"admits\":[],\"evicts\":[]"));
}

static void failure_resets_output() {
    ++g_run;
    const Qwen4TierViewInput v = base_view();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    const Qwen4MeasuredCostConfig good = config_for(v);
    std::string out = "stale";
    std::string err;

    Qwen4MeasuredCostConfig bad = good;
    bad.expected_system_generation = 12345;
    CHECK(!render_qwen4_measured_cost_report_json(v, stats, system, bad,
                                                  size_t{1} << 20, out, err));
    CHECK(out.empty());
    CHECK(!err.empty());
    err.clear();
    out = "stale";
    bad = good;
    bad.phase = ExpertPhase::prefill;
    bad.route_template.phase = ExpertPhase::prefill;
    CHECK(!render_qwen4_measured_cost_report_json(v, stats, system, bad,
                                                  size_t{1} << 20, out, err));
    CHECK(out.empty() && !err.empty());
    err.clear();
    out = "stale";
    Qwen4TierViewInput bad_view = v;
    bad_view.main.device_id = "GPU bad token with spaces";
    CHECK(!render_qwen4_measured_cost_report_json(bad_view, stats, system, good,
                                                  size_t{1} << 20, out, err));
    CHECK(out.empty() && !err.empty());
    err.clear();
    out = "stale";
    const SystemStatsSnapshot wrong_epoch =
        SystemStatsSnapshot(6, 9, 0, "topo-dry", "engine-dry",
                            system.links, system.kernels);
    CHECK(!render_qwen4_measured_cost_report_json(v, stats, wrong_epoch, good,
                                                  size_t{1} << 20, out, err));
    CHECK(out.empty() && !err.empty());

    // Recovery succeeds after failures with cleared error.
    err = "old";
    REQUIRE(render_qwen4_measured_cost_report_json(v, stats, system, good,
                                                   size_t{1} << 20, out, err));
    CHECK(err.empty() && !out.empty());
}

int main() {
    schema_and_canonical_report();
    unknown_cost_no_moves_report();
    failure_resets_output();
    std::printf("qwen4_measured_cost_report_test: %d groups, %d failed\n",
                g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
