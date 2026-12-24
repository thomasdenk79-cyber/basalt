// tests/core/cbo07_regime_prediction_test.cpp - host-only checks for CBO-07 regime prediction join.
#include "basalt/core/cbo07_regime_prediction.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

static bool near(double a, double b, double eps = 1e-12) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
}

static ReplayConfig make_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{50, 33, 17};
    config.seed = 1214;
    config.max_rounds = 4096;
    config.max_events = 16384;
    config.max_string_bytes = 128;
    return config;
}

static TraceIdentity make_identity(unsigned regime) {
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1", "topo-synth-1",
                         "run-c" + std::to_string(regime + 1)};
}

static TraceExpectation make_expectation(const TraceIdentity& identity) {
    TraceExpectation expected;
    expected.identity = identity;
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

// Same shape but only request 1 routes experts: validation (req4) and holdout
// (req5-6) segments observe no expert of the selected phase.
static TraceLog make_sparse_trace() {
    TraceLog log;
    for (uint64_t r = 1; r <= 6; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
    }
    log.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 2),
        event_of(1, 0, ExpertPhase::decode, 1, 1, 1),
    };
    return log;
}

static TraceStatsReplayRequest manual_stats_request() {
    TraceStatsReplayRequest request;
    request.replay = make_config();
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
                             uint64_t bucket) {
    LinkKey key;
    key.src_device_id = src;
    key.dst_device_id = dst;
    key.path_kind = path;
    key.size_bucket_bytes = bucket;
    key.contention_regime = ContentionRegime::isolated;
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
static LinkKey host_key() { return make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, 1024); }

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

static DemandFitParams base_demand(double min_confidence = 0.1) {
    DemandFitParams params;
    params.fast_rounds_weight = 1.0;
    params.layer_prior_rows_per_round = 3.0;
    params.prior_strength = 2.0;
    params.forecast_horizon_rounds = 5;
    params.cold_per_request_probability = 0.25;
    params.cold_requests = 2;
    params.min_confidence = min_confidence;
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

static TraceCostPlanReplayRequest base_request(double min_confidence = 0.1,
                                               bool host_copy = true) {
    TraceCostPlanReplayRequest request;
    request.stats = manual_stats_request();
    request.phase = ExpertPhase::decode;
    request.estimator.min_confidence = min_confidence;
    request.demand = base_demand(min_confidence);
    request.plan = base_plan();
    request.budget_generation = 9;
    request.expected_budget_generation = 9;
    TraceCostExpertSpec e0;
    e0.layer_id = 0;
    e0.expert_id = 0;
    e0.route = base_route();
    e0.route.host_copy_enabled = host_copy;
    e0.plan_row = base_plan_row(0, 100);
    TraceCostExpertSpec e1;
    e1.layer_id = 0;
    e1.expert_id = 1;
    e1.route = base_route();
    e1.route.host_copy_enabled = host_copy;
    e1.plan_row = base_plan_row(1, 200);
    request.experts = {e0, e1};
    return request;
}

static Cbo07RegimeTable make_regime_table(const TraceLog& log) {
    AblationFitRequest req;
    req.replay = make_config();
    req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    req.catalog = {
        AblationExpertSpec{0, 0, 100, 1.0},
        AblationExpertSpec{0, 1, 200, 1.0},
    };
    AblationCandidateSpec nocache;
    nocache.candidate_id = "nocache";
    nocache.policy.policy = AblationPolicy::no_cache;
    nocache.policy.capacity_bytes = 250;
    AblationCandidateSpec lru;
    lru.candidate_id = "lru";
    lru.policy.policy = AblationPolicy::lru;
    lru.policy.capacity_bytes = 250;
    req.candidates = {nocache, lru};
    std::vector<Cbo07RegimeTableEntry> entries;
    for (unsigned r = 0; r < 8; ++r) {
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(r);
        entry.baseline_candidate_index = 0;
        std::string err;
        if (!fit_placement_ablation(log, make_expectation(make_identity(r)), req, "trace",
                                    false, entry.fit, err)) {
            CHECK(false);
            return {};
        }
        CHECK(err.empty());
        entries.push_back(std::move(entry));
    }
    Cbo07RegimeTable table;
    std::string err;
    if (!build_cbo07_regime_table(entries, table, err)) {
        CHECK(false);
        return {};
    }
    CHECK(err.empty());
    return table;
}

static TraceCostPlanReplayReport make_plan_report(const TraceLog& log,
                                                  const TraceIdentity& identity,
                                                  double min_confidence = 0.1,
                                                  bool host_copy = true,
                                                  bool with_local = true) {
    TraceCostPlanReplayReport report;
    std::string err;
    if (!replay_trace_cost_plan(log, make_expectation(identity),
                               base_request(min_confidence, host_copy),
                               make_system_snapshot_for(identity, with_local), "trace", false,
                               report, err)) {
        CHECK(false);
        return {};
    }
    CHECK(err.empty());
    return report;
}

static std::vector<Cbo07RegimePredictionEntry> make_entries(const TraceLog& log,
                                                            double min_confidence = 0.1,
                                                            bool host_copy = true,
                                                            bool with_local = true) {
    std::vector<Cbo07RegimePredictionEntry> entries;
    for (unsigned r = 0; r < 8; ++r) {
        Cbo07RegimePredictionEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(r);
        entry.plan = make_plan_report(log, make_identity(r), min_confidence, host_copy,
                                      with_local);
        entries.push_back(std::move(entry));
    }
    return entries;
}

static bool segment_matches_plan(const Cbo07RegimePredictionSegment& got,
                                 const TraceCostPlanSegment& plan) {
    if (got.observed_experts != plan.experts.size()) return false;
    if (got.predicted_baseline_value_ns != plan.plan.baseline_value_ns ||
        got.predicted_planned_value_ns != plan.plan.planned_value_ns ||
        got.predicted_migration_cost_ns != plan.plan.migration_cost_ns ||
        got.predicted_net_gain_ns != plan.plan.net_gain_ns ||
        got.admitted_bytes != plan.plan.admitted_bytes ||
        got.evicted_bytes != plan.plan.evicted_bytes ||
        got.admitted_count != plan.plan.admitted_count ||
        got.evicted_count != plan.plan.evicted_count) {
        return false;
    }
    if (plan.experts.empty()) {
        return !got.confidence_known && !got.predicted_critical_path_known &&
               got.low_confidence_experts == 0 && got.cost_unknown_experts == 0;
    }
    uint64_t low = 0;
    uint64_t unknown = 0;
    double conf_min = plan.experts[0].estimate.confidence;
    long double cp_sum = 0.0L;
    bool cp_known = true;
    for (const TraceCostExpertResult& e : plan.experts) {
        if (e.estimate.low_confidence_fallback) ++low;
        if (!e.priced.cost_known) ++unknown;
        if (e.estimate.confidence < conf_min) conf_min = e.estimate.confidence;
        const CandidateCost& local = e.estimate.candidates[0];
        if (!local.eligible || !std::isfinite(local.horizon_selected_ns)) {
            cp_known = false;
        } else {
            cp_sum += static_cast<long double>(local.horizon_selected_ns);
        }
    }
    if (got.low_confidence_experts != low || got.cost_unknown_experts != unknown) return false;
    if (!got.confidence_known || !near(got.confidence_min, conf_min)) return false;
    if (got.predicted_critical_path_known != cp_known) return false;
    if (cp_known && !near(got.predicted_critical_path_ns, static_cast<double>(cp_sum))) {
        return false;
    }
    return true;
}

static bool is_reset(const Cbo07RegimePredictionReport& report) {
    return report.schema_version.empty() && report.model_id.empty() &&
           report.pack_sha256.empty() && report.engine_commit.empty() &&
           report.topology_hash.empty() && report.phase.empty() && report.clock_mode.empty() &&
           report.seed == 0 && report.rows.empty();
}

static void test_schema_and_exact_prediction_join() {
    CHECK(std::string(cbo07_regime_prediction_schema_version()) == "cbo07-regime-prediction-v1");
    const TraceLog log = make_manual_trace();
    const Cbo07RegimeTable table = make_regime_table(log);
    const std::vector<Cbo07RegimePredictionEntry> plan_entries = make_entries(log);
    Cbo07RegimePredictionReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
    CHECK(err.empty());
    CHECK(report.schema_version == "cbo07-regime-prediction-v1");
    CHECK(report.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(report.model_id == "model-hash-synth");
    CHECK(report.pack_sha256 == "pack-sha-synth");
    CHECK(report.engine_commit == "engine-synth-1");
    CHECK(report.topology_hash == "topo-synth-1");
    CHECK(report.phase == "decode");
    CHECK(report.clock_mode == "none");
    CHECK(report.seed == 1214);
    REQUIRE(report.rows.size() == 8);
    for (size_t r = 0; r < report.rows.size(); ++r) {
        const Cbo07RegimePredictionRow& row = report.rows[r];
        CHECK(static_cast<unsigned>(row.regime) == r);
        CHECK(row.concurrency_slots == r + 1);
        CHECK(row.selected_candidate_id == table.rows[r].selected_candidate_id);
        CHECK(segment_matches_plan(row.train, plan_entries[r].plan.train));
        CHECK(segment_matches_plan(row.validation, plan_entries[r].plan.validation));
        CHECK(segment_matches_plan(row.holdout, plan_entries[r].plan.holdout));
        CHECK(segment_matches_plan(row.total, plan_entries[r].plan.total));
        CHECK(row.train.observed_experts == 2);
        CHECK(row.validation.observed_experts == 1);
        CHECK(row.holdout.observed_experts == 2);
        CHECK(row.total.observed_experts == 2);
        CHECK(row.total.confidence_known);
        CHECK(row.total.confidence_min > 0.0 && row.total.confidence_min <= 1.0);
        CHECK(row.total.predicted_critical_path_known);
        CHECK(row.total.predicted_critical_path_ns > 0.0);
        CHECK(row.total.low_confidence_experts == 0);
        CHECK(row.total.cost_unknown_experts == 0);
        CHECK(row.total.predicted_net_gain_ns >= 0.0);
    }
    const std::string j1 = render_cbo07_regime_prediction_json(report);
    const std::string j2 = render_cbo07_regime_prediction_json(report);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cbo07-regime-prediction-v1\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"cbo07-regime-prediction\"") != std::string::npos);
    CHECK(j1.find("\"prediction_scope\":\"sum-over-observed-experts-of-local-candidate-"
                 "horizon-selected-ns-serial-diagnostic\"") != std::string::npos);
    CHECK(j1.find("\"confidence_known\":true,\"confidence_min\":0.") != std::string::npos);
    CHECK(j1.find("\"predicted_critical_path_ns\":null") == std::string::npos);
    CHECK(j1.back() == '\n');
}

static void test_empty_segment_nulls() {
    const TraceLog log = make_sparse_trace();
    const Cbo07RegimeTable table = make_regime_table(log);
    const std::vector<Cbo07RegimePredictionEntry> plan_entries = make_entries(log);
    Cbo07RegimePredictionReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
    REQUIRE(report.rows.size() == 8);
    for (const Cbo07RegimePredictionRow& row : report.rows) {
        CHECK(row.total.observed_experts == 2);
        CHECK(row.train.observed_experts == 2);
        CHECK(row.validation.observed_experts == 0);
        CHECK(row.holdout.observed_experts == 0);
        CHECK(!row.validation.confidence_known);
        CHECK(!row.holdout.confidence_known);
        CHECK(!row.validation.predicted_critical_path_known);
        CHECK(!row.holdout.predicted_critical_path_known);
        CHECK(row.validation.confidence_min == 0.0);
        CHECK(row.validation.predicted_critical_path_ns == 0.0);
    }
    const std::string json = render_cbo07_regime_prediction_json(report);
    CHECK(json.find("\"regime\":\"c1\"") != std::string::npos);
    CHECK(json.find("\"validation\":{\"observed_experts\":0,\"low_confidence_experts\":0,"
                    "\"cost_unknown_experts\":0,\"confidence_known\":false,"
                    "\"confidence_min\":null,\"predicted_critical_path_known\":false,"
                    "\"predicted_critical_path_ns\":null") != std::string::npos);
}

static void test_low_confidence_and_unknown_cost_counted() {
    const TraceLog log = make_manual_trace();
    const Cbo07RegimeTable table = make_regime_table(log);

    // min_confidence 0.9 makes every observed expert use conservative fallback.
    {
        const auto plan_entries = make_entries(log, 0.9, true, true);
        Cbo07RegimePredictionReport report;
        std::string err;
        REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
        for (const Cbo07RegimePredictionRow& row : report.rows) {
            CHECK(row.total.low_confidence_experts == row.total.observed_experts);
            CHECK(row.validation.low_confidence_experts == 1);
            CHECK(row.total.confidence_min < 0.9);
            CHECK(row.total.predicted_critical_path_known);
            CHECK(segment_matches_plan(row.total, plan_entries[0].plan.total));
        }
    }
    // No host-copy path => absent rows have unknown weight path cost.
    {
        const auto plan_entries = make_entries(log, 0.1, false, true);
        Cbo07RegimePredictionReport report;
        std::string err;
        REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
        for (const Cbo07RegimePredictionRow& row : report.rows) {
            CHECK(row.total.cost_unknown_experts == row.total.observed_experts);
            CHECK(row.total.confidence_known);
            CHECK(row.total.predicted_critical_path_known);
        }
    }
    // Missing local kernel => local candidate ineligible: predicted CP unknown (null).
    {
        const auto plan_entries = make_entries(log, 0.1, true, false);
        Cbo07RegimePredictionReport report;
        std::string err;
        REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
        for (const Cbo07RegimePredictionRow& row : report.rows) {
            CHECK(row.total.observed_experts == 2);
            CHECK(!row.total.predicted_critical_path_known);
            CHECK(row.total.predicted_critical_path_ns == 0.0);
            CHECK(row.total.confidence_known);
            CHECK(row.total.cost_unknown_experts == row.total.observed_experts);
        }
        const std::string json = render_cbo07_regime_prediction_json(report);
        CHECK(json.find("\"predicted_critical_path_known\":false") != std::string::npos);
        CHECK(json.find("\"predicted_critical_path_ns\":null") != std::string::npos);
    }
    // Review F1: low confidence with every candidate ineligible (no local kernel, no
    // enabled host/cpu/peer candidate) yields forecast.low_confidence=true but the
    // accepted route estimate flag stays false. This valid accepted report must build
    // with unknown/null CP and confidence_known true, never be rejected.
    {
        const auto plan_entries = make_entries(log, 0.9, true, false);
        Cbo07RegimePredictionReport report;
        std::string err;
        REQUIRE(build_cbo07_regime_prediction(table, plan_entries, report, err));
        for (const Cbo07RegimePredictionRow& row : report.rows) {
            CHECK(row.total.observed_experts == 2);
            CHECK(row.train.observed_experts == 2);
            CHECK(row.total.confidence_known);
            CHECK(row.total.confidence_min < 0.9);
            CHECK(!row.total.predicted_critical_path_known);
            CHECK(row.total.predicted_critical_path_ns == 0.0);
            CHECK(row.total.low_confidence_experts == 0);
            CHECK(row.total.cost_unknown_experts == row.total.observed_experts);
            CHECK(row.validation.low_confidence_experts == 0);
            CHECK(row.validation.cost_unknown_experts == row.validation.observed_experts);
        }
        const std::string json = render_cbo07_regime_prediction_json(report);
        CHECK(json.find("\"confidence_known\":true,\"confidence_min\":0.") !=
              std::string::npos);
        CHECK(json.find("\"predicted_critical_path_known\":false") != std::string::npos);
        CHECK(json.find("\"predicted_critical_path_ns\":null") != std::string::npos);

        // A forged route fallback flag with no eligible candidate is rejected.
        auto forged = plan_entries;
        forged[0].plan.train.experts[0].estimate.low_confidence_fallback = true;
        Cbo07RegimePredictionReport out;
        std::string local_err;
        CHECK(!build_cbo07_regime_prediction(table, forged, out, local_err));
        CHECK(!local_err.empty());
        CHECK(is_reset(out));
        // An ineligible candidate claiming fallback is rejected as well.
        forged = plan_entries;
        forged[0].plan.train.experts[0].estimate.candidates[1].low_confidence_fallback = true;
        out = {};
        local_err.clear();
        CHECK(!build_cbo07_regime_prediction(table, forged, out, local_err));
        CHECK(!local_err.empty());
        CHECK(is_reset(out));
    }
}

static Cbo07RegimeTable make_dummy_table() {
    Cbo07RegimeTable t;
    t.schema_version = cbo07_regime_table_schema_version();
    t.objective = AblationSelectionObjective::minimize_source_load_bytes;
    for (unsigned r = 0; r < 8; ++r) {
        Cbo07RegimeRow row;
        row.regime = static_cast<CboConcurrencyRegime>(r);
        row.concurrency_slots = r + 1;
        row.selected_candidate_id = "lru";
        row.baseline_candidate_id = "nocache";
        row.selected.identity = TraceIdentity{"model", "pack", "engine", "topo",
                                              "run-" + std::to_string(r + 1)};
        row.baseline.identity = row.selected.identity;
        row.selected.replay_config = make_config();
        row.baseline.replay_config = make_config();
        row.selected.stats_epoch = 11;
        row.baseline.stats_epoch = 11;
        row.selected.placement_generation = 7;
        row.baseline.placement_generation = 7;
        row.selected.source_label = "trace";
        row.baseline.source_label = "trace";
        row.selected.synthetic_fixture = false;
        row.baseline.synthetic_fixture = false;
        row.selected.trace_dropped_events = 0;
        row.baseline.trace_dropped_events = 0;
        row.selected.trace_complete = true;
        row.baseline.trace_complete = true;
        row.selected.catalog_size = 2;
        row.baseline.catalog_size = 2;
        t.rows.push_back(std::move(row));
    }
    return t;
}

static void test_validation_failures_reset_output() {
    const TraceLog log = make_manual_trace();
    const Cbo07RegimeTable table = make_regime_table(log);
    const auto good_entries = make_entries(log);
    Cbo07RegimePredictionReport good;
    std::string err;
    REQUIRE(build_cbo07_regime_prediction(table, good_entries, good, err));

    auto expect_fail = [&](const Cbo07RegimeTable& t,
                           const std::vector<Cbo07RegimePredictionEntry>& e) {
        Cbo07RegimePredictionReport out = good;
        std::string local_err;
        const bool ok = build_cbo07_regime_prediction(t, e, out, local_err);
        CHECK(!ok);
        CHECK(!local_err.empty());
        CHECK(is_reset(out));
    };

    {
        Cbo07RegimeTable t = table;
        t.schema_version = "wrong";
        expect_fail(t, good_entries);
    }
    {
        Cbo07RegimeTable t = table;
        t.rows.resize(7);
        expect_fail(t, good_entries);
    }
    {
        Cbo07RegimeTable t = table;
        std::swap(t.rows[0], t.rows[1]);
        expect_fail(t, good_entries);
    }
    {
        Cbo07RegimeTable t = table;
        t.rows[0].selected_candidate_id.clear();
        expect_fail(t, good_entries);
    }
    {
        Cbo07RegimeTable t = table;
        t.rows[0].baseline.identity.run_id = "other";
        expect_fail(t, good_entries);
    }
    {
        Cbo07RegimeTable t = table;
        t.rows[1].selected.catalog_size = 3;
        t.rows[1].baseline.catalog_size = 3;
        expect_fail(t, good_entries);
    }
    {
        auto e = good_entries;
        e.pop_back();
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[1].regime = CboConcurrencyRegime::c1;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.identity.run_id = "other";
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.replay_config.seed = 9;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.catalog_size = 3;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[1].plan.phase = ExpertPhase::prefill;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.clock_mode = TraceStatsClockMode::elapsed_ns;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.train.plan.valid = false;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.train.stats_generation += 1;
        expect_fail(table, e);
    }
    // N1: accepted per-segment nested snapshot epoch is the fresh-collector epoch 0,
    // distinct from the caller-expected report/table stats_epoch. Mutating one
    // segment+nested epoch pair or all four pairs consistently must still fail.
    {
        auto e = good_entries;
        e[0].plan.train.stats_epoch += 1;
        e[0].plan.stats.train.snapshot.epoch += 1;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.train.stats_epoch = 1;
        e[0].plan.validation.stats_epoch = 1;
        e[0].plan.holdout.stats_epoch = 1;
        e[0].plan.total.stats_epoch = 1;
        e[0].plan.stats.train.snapshot.epoch = 1;
        e[0].plan.stats.validation.snapshot.epoch = 1;
        e[0].plan.stats.holdout.snapshot.epoch = 1;
        e[0].plan.stats.total.snapshot.epoch = 1;
        expect_fail(table, e);
    }
    // N2: forged plan net gain breaking planned - baseline - migration is rejected.
    {
        auto e = good_entries;
        e[0].plan.train.plan.net_gain_ns += 123.0;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.total.experts[0].estimate.confidence =
            std::numeric_limits<double>::quiet_NaN();
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.total.experts[0].observed_rounds = 0;
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        std::swap(e[0].plan.total.experts[0], e[0].plan.total.experts[1]);
        expect_fail(table, e);
    }
    {
        auto e = good_entries;
        e[0].plan.total.experts[0].estimate.candidates[0].eligible = false;
        Cbo07RegimePredictionReport report;
        std::string local_err;
        const bool ok = build_cbo07_regime_prediction(table, e, report, local_err);
        CHECK(ok);
        CHECK(!report.rows[0].total.predicted_critical_path_known);
    }
    {
        Cbo07RegimeTable dummy = make_dummy_table();
        Cbo07RegimePredictionReport out = good;
        std::string local_err;
        const bool ok = build_cbo07_regime_prediction(dummy, good_entries, out, local_err);
        CHECK(!ok);
        CHECK(is_reset(out));
    }
}

static void test_render_escaping_and_manual_nulls() {
    Cbo07RegimePredictionReport report;
    report.schema_version = "cbo07-regime-prediction-v1";
    report.model_id = "m\"\\\n";
    report.phase = "decode";
    report.rows.resize(1);
    Cbo07RegimePredictionRow& row = report.rows[0];
    row.regime = CboConcurrencyRegime::c1;
    row.concurrency_slots = 1;
    row.selected_candidate_id = "id\t";
    row.train.confidence_known = true;
    row.train.confidence_min = std::numeric_limits<double>::infinity();
    row.train.predicted_critical_path_known = true;
    row.train.predicted_critical_path_ns = std::numeric_limits<double>::quiet_NaN();
    const std::string json = render_cbo07_regime_prediction_json(report);
    CHECK(json.find("m\\\"\\\\\\n") != std::string::npos);
    CHECK(json.find("id\\t") != std::string::npos);
    CHECK(json.find("\"confidence_min\":null") != std::string::npos);
    CHECK(json.find("\"predicted_critical_path_ns\":null") != std::string::npos);
    CHECK(json.back() == '\n');
}

int main() {
    ++g_run;
    test_schema_and_exact_prediction_join();
    ++g_run;
    test_empty_segment_nulls();
    ++g_run;
    test_low_confidence_and_unknown_cost_counted();
    ++g_run;
    test_validation_failures_reset_output();
    ++g_run;
    test_render_escaping_and_manual_nulls();
    if (g_fail == 0) {
        std::printf("cbo07_regime_prediction_test: %d/%d PASS\n", g_run, g_run);
        return 0;
    }
    std::printf("cbo07_regime_prediction_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
