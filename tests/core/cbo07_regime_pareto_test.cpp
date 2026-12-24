// tests/core/cbo07_regime_pareto_test.cpp - host-only CBO-07 Pareto/goal-conflict report checks.
#include "basalt/core/cbo07_regime_pareto.hpp"
#include "basalt/core/cbo07_regime_prediction_decode.hpp"

#include <algorithm>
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


static std::vector<Cbo07RegimeTableEntry> make_table_entries(const TraceLog& log) {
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
    nocache.policy.capacity_bytes = 300;
    AblationCandidateSpec lru;
    lru.candidate_id = "lru";
    lru.policy.policy = AblationPolicy::lru;
    lru.policy.capacity_bytes = 300;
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
    return entries;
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

static RunSummary summary_for(const Cbo07RegimeTableEntry& entry, uint32_t index) {
    const AblationReplayReport& selected =
        entry.fit.candidates[entry.fit.selected_candidate_index].report;
    RunSummary s;
    s.run_id = selected.identity.run_id;
    s.engine_commit = selected.identity.engine_commit;
    s.build_id = "build-cbo07-pareto-1";
    s.model_id = selected.identity.model_id;
    s.topology_hash = selected.identity.topology_hash;
    s.flags_hash = "flags-cbo07-pareto-1";
    s.policy = ablation_policy_code(selected.policy.policy);
    s.seed = selected.replay_config.seed;
    s.concurrency = cbo_concurrency_slots(entry.regime);
    s.workload_hash = "workload-cbo07-pareto-1";
    s.emitted_tokens = 1000 + static_cast<uint64_t>(index) * 100;
    s.wall_ns = 2000000000ULL + static_cast<uint64_t>(index) * 100000000ULL;
    s.failed_requests = index % 2;
    s.quality_gate_id = "qg-parity-1";
    return s;
}

static std::vector<RunSummary> all_summaries(const std::vector<Cbo07RegimeTableEntry>& entries) {
    std::vector<RunSummary> summaries;
    for (size_t i = 0; i < entries.size(); ++i) {
        summaries.push_back(summary_for(entries[i], static_cast<uint32_t>(i)));
    }
    // Deliberately reversed: the accepted emitted builder maps by summary.concurrency.
    std::vector<RunSummary> reversed;
    for (size_t i = summaries.size(); i > 0; --i) reversed.push_back(summaries[i - 1]);
    return reversed;
}

static bool is_reset(const Cbo07RegimeParetoReport& report) {
    return report.schema_version.empty() && report.model_id.empty() &&
           report.pack_sha256.empty() && report.engine_commit.empty() &&
           report.topology_hash.empty() && report.build_id.empty() &&
           report.flags_hash.empty() && report.workload_hash.empty() &&
           report.phase.empty() && report.clock_mode.empty() && report.seed == 0 &&
           report.rows.empty();
}

struct ParetoFixture {
    std::vector<Cbo07RegimeTableEntry> table_entries;
    std::vector<Cbo07RegimePredictionEntry> prediction_entries;
    std::vector<RunSummary> summaries;
    Cbo07RegimeParetoReport report;
};

static bool make_fixture(ParetoFixture& fx, const TraceLog& log, std::string& err) {
    fx = ParetoFixture{};
    fx.table_entries = make_table_entries(log);
    if (fx.table_entries.size() != 8) return false;
    fx.prediction_entries = make_entries(log);
    if (fx.prediction_entries.size() != 8) return false;
    fx.summaries = all_summaries(fx.table_entries);
    if (fx.summaries.size() != 8) return false;
    return build_cbo07_regime_pareto(fx.table_entries, fx.prediction_entries, fx.summaries,
                                     fx.report, err);
}

static void test_valid_report_exact_values() {
    CHECK(std::string(cbo07_regime_pareto_schema_version()) == "cbo07-regime-pareto-v1");
    CHECK(std::string(cbo07_pareto_outcome_code(Cbo07ParetoOutcome::selected_dominates)) ==
          "selected_dominates");
    CHECK(std::string(cbo07_pareto_outcome_code(Cbo07ParetoOutcome::baseline_dominates)) ==
          "baseline_dominates");
    CHECK(std::string(cbo07_pareto_outcome_code(Cbo07ParetoOutcome::tradeoff_open)) ==
          "tradeoff_open");
    CHECK(std::string(cbo07_pareto_outcome_code(Cbo07ParetoOutcome::equal_on_axes)) ==
          "equal_on_axes");

    ParetoFixture fx;
    std::string err;
    const TraceLog log = make_manual_trace();
    REQUIRE(make_fixture(fx, log, err));
    CHECK(err.empty());
    Cbo07RegimeTable table;
    REQUIRE(build_cbo07_regime_table(fx.table_entries, table, err));
    Cbo07RegimeEmittedReport emitted;
    REQUIRE(build_cbo07_regime_emitted_report(fx.table_entries, fx.summaries, emitted, err));
    Cbo07RegimePredictionReport prediction;
    REQUIRE(build_cbo07_regime_prediction(table, fx.prediction_entries, prediction, err));

    const Cbo07RegimeParetoReport& report = fx.report;
    CHECK(report.schema_version == "cbo07-regime-pareto-v1");
    CHECK(report.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(report.model_id == "model-hash-synth");
    CHECK(report.pack_sha256 == "pack-sha-synth");
    CHECK(report.engine_commit == "engine-synth-1");
    CHECK(report.topology_hash == "topo-synth-1");
    CHECK(report.build_id == "build-cbo07-pareto-1");
    CHECK(report.flags_hash == "flags-cbo07-pareto-1");
    CHECK(report.workload_hash == "workload-cbo07-pareto-1");
    CHECK(report.phase == "decode");
    CHECK(report.clock_mode == "none");
    CHECK(report.seed == 1214);
    REQUIRE(report.rows.size() == 8);

    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeParetoRow& row = report.rows[r];
        const Cbo07RegimeRow& trow = table.rows[r];
        const Cbo07RegimeEmittedRow& erow = emitted.rows[r];
        const Cbo07RegimePredictionRow& prow = prediction.rows[r];
        CHECK(static_cast<unsigned>(row.regime) == r);
        CHECK(row.concurrency_slots == r + 1);
        CHECK(row.baseline_candidate_id == trow.baseline_candidate_id);
        CHECK(row.selected_candidate_id == trow.selected_candidate_id);
        CHECK(row.baseline_policy == ablation_policy_code(trow.baseline.policy.policy));
        CHECK(row.selected_policy == ablation_policy_code(trow.selected.policy.policy));
        CHECK(row.candidate_count == fx.table_entries[r].fit.candidates.size());
        CHECK(row.pareto_frontier_size == trow.pareto_frontier_indices.size());
        CHECK(row.dominated_candidate_count == row.candidate_count - row.pareto_frontier_size);
        CHECK(row.pareto_frontier_candidate_ids == trow.pareto_frontier_candidate_ids);
        CHECK(row.baseline_on_pareto_frontier == trow.baseline_on_pareto_frontier);
        CHECK(row.selected_on_pareto_frontier == trow.selected_on_pareto_frontier);
        CHECK(row.run_id == erow.run_id);
        CHECK(row.emitted_tokens == 1000 + static_cast<uint64_t>(r) * 100);
        CHECK(row.wall_ns == 2000000000ULL + static_cast<uint64_t>(r) * 100000000ULL);
        CHECK(std::fabs(row.output_tps - erow.output_tps) == 0.0);
        CHECK(std::fabs(row.bytes_per_emitted_token - erow.bytes_per_emitted_token) == 0.0);
        CHECK(row.failed_requests == r % 2);
        CHECK(row.quality_gate_id == "qg-parity-1");

        const AblationSegmentMetrics* base[4] = {&trow.baseline.train,
                                                 &trow.baseline.validation,
                                                 &trow.baseline.holdout,
                                                 &trow.baseline.total};
        const AblationSegmentMetrics* sel[4] = {&trow.selected.train,
                                               &trow.selected.validation,
                                               &trow.selected.holdout,
                                               &trow.selected.total};
        const Cbo07RegimeParetoSegment* seg[4] = {&row.train, &row.validation,
                                                  &row.holdout, &row.total};
        const Cbo07RegimePredictionSegment* pred[4] = {&prow.train, &prow.validation,
                                                       &prow.holdout, &prow.total};
        for (int i = 0; i < 4; ++i) {
            CHECK(seg[i]->baseline_source_load_bytes == base[i]->metrics.source_load_bytes);
            CHECK(seg[i]->selected_source_load_bytes == sel[i]->metrics.source_load_bytes);
            CHECK(near(seg[i]->source_load_bytes_delta,
                       static_cast<double>(sel[i]->metrics.source_load_bytes) -
                           static_cast<double>(base[i]->metrics.source_load_bytes)));
            CHECK(seg[i]->baseline_byte_hit_ratio == base[i]->metrics.byte_hit_ratio);
            CHECK(seg[i]->selected_byte_hit_ratio == sel[i]->metrics.byte_hit_ratio);
            CHECK(near(seg[i]->byte_hit_ratio_delta,
                       sel[i]->metrics.byte_hit_ratio - base[i]->metrics.byte_hit_ratio));
            CHECK(seg[i]->baseline_peak_resident_bytes == base[i]->metrics.peak_resident_bytes);
            CHECK(seg[i]->selected_peak_resident_bytes == sel[i]->metrics.peak_resident_bytes);
            CHECK(near(seg[i]->peak_resident_bytes_delta,
                       static_cast<double>(sel[i]->metrics.peak_resident_bytes) -
                           static_cast<double>(base[i]->metrics.peak_resident_bytes)));
            {
                const auto outcome = [](uint64_t bb, uint64_t sb, double br, double sr) {
                    const bool bytes_better = sb < bb;
                    const bool bytes_worse = sb > bb;
                    const bool ratio_better = sr > br;
                    const bool ratio_worse = sr < br;
                    if (!bytes_worse && !ratio_worse && (bytes_better || ratio_better)) {
                        return Cbo07ParetoOutcome::selected_dominates;
                    }
                    if (!bytes_better && !ratio_better && (bytes_worse || ratio_worse)) {
                        return Cbo07ParetoOutcome::baseline_dominates;
                    }
                    if (!bytes_better && !bytes_worse && !ratio_better && !ratio_worse) {
                        return Cbo07ParetoOutcome::equal_on_axes;
                    }
                    return Cbo07ParetoOutcome::tradeoff_open;
                };
                CHECK(seg[i]->outcome ==
                      outcome(seg[i]->baseline_source_load_bytes,
                              seg[i]->selected_source_load_bytes,
                              seg[i]->baseline_byte_hit_ratio,
                              seg[i]->selected_byte_hit_ratio));
                CHECK(seg[i]->transfer_vs_memory_conflict ==
                      ((sel[i]->metrics.source_load_bytes <
                            base[i]->metrics.source_load_bytes &&
                        sel[i]->metrics.peak_resident_bytes >
                            base[i]->metrics.peak_resident_bytes) ||
                       (sel[i]->metrics.source_load_bytes >
                            base[i]->metrics.source_load_bytes &&
                        sel[i]->metrics.peak_resident_bytes <
                            base[i]->metrics.peak_resident_bytes)));
                CHECK(seg[i]->predicted_net_gain_negative ==
                      (pred[i]->predicted_net_gain_ns < 0.0));
            }
            CHECK(seg[i]->observed_experts == pred[i]->observed_experts);
            CHECK(seg[i]->low_confidence_experts == pred[i]->low_confidence_experts);
            CHECK(seg[i]->cost_unknown_experts == pred[i]->cost_unknown_experts);
            CHECK(seg[i]->confidence_known == pred[i]->confidence_known);
            if (seg[i]->confidence_known) {
                CHECK(seg[i]->confidence_min == pred[i]->confidence_min);
            } else {
                CHECK(seg[i]->confidence_min == 0.0);
            }
            CHECK(seg[i]->predicted_critical_path_known ==
                  pred[i]->predicted_critical_path_known);
            if (seg[i]->predicted_critical_path_known) {
                CHECK(seg[i]->predicted_critical_path_ns == pred[i]->predicted_critical_path_ns);
            } else {
                CHECK(seg[i]->predicted_critical_path_ns == 0.0);
            }
            CHECK(seg[i]->predicted_baseline_value_ns == pred[i]->predicted_baseline_value_ns);
            CHECK(seg[i]->predicted_planned_value_ns == pred[i]->predicted_planned_value_ns);
            CHECK(seg[i]->predicted_migration_cost_ns == pred[i]->predicted_migration_cost_ns);
            CHECK(seg[i]->predicted_net_gain_ns == pred[i]->predicted_net_gain_ns);
            CHECK(seg[i]->admitted_bytes == pred[i]->admitted_bytes);
            CHECK(seg[i]->evicted_bytes == pred[i]->evicted_bytes);
            CHECK(seg[i]->admitted_count == pred[i]->admitted_count);
            CHECK(seg[i]->evicted_count == pred[i]->evicted_count);
        }
        CHECK(row.any_goal_conflict ==
              (row.train.goal_conflict || row.validation.goal_conflict ||
               row.holdout.goal_conflict || row.total.goal_conflict ||
               row.train.transfer_vs_memory_conflict ||
               row.validation.transfer_vs_memory_conflict ||
               row.holdout.transfer_vs_memory_conflict ||
               row.total.transfer_vs_memory_conflict ||
               row.train.predicted_net_gain_negative ||
               row.validation.predicted_net_gain_negative ||
               row.holdout.predicted_net_gain_negative ||
               row.total.predicted_net_gain_negative));
        CHECK(near(row.segment_range_source_load_bytes_delta_min,
                   std::min({row.train.source_load_bytes_delta,
                             row.validation.source_load_bytes_delta,
                             row.holdout.source_load_bytes_delta})));
        CHECK(near(row.segment_range_source_load_bytes_delta_max,
                   std::max({row.train.source_load_bytes_delta,
                             row.validation.source_load_bytes_delta,
                             row.holdout.source_load_bytes_delta})));
        CHECK(near(row.segment_range_byte_hit_ratio_delta_min,
                   std::min({row.train.byte_hit_ratio_delta,
                             row.validation.byte_hit_ratio_delta,
                             row.holdout.byte_hit_ratio_delta})));
        CHECK(near(row.segment_range_byte_hit_ratio_delta_max,
                   std::max({row.train.byte_hit_ratio_delta,
                             row.validation.byte_hit_ratio_delta,
                             row.holdout.byte_hit_ratio_delta})));
    }

    const std::string j1 = render_cbo07_regime_pareto_json(report);
    const std::string j2 = render_cbo07_regime_pareto_json(report);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cbo07-regime-pareto-v1\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"cbo07-regime-pareto\"") != std::string::npos);
    CHECK(j1.find("\"weighing\":\"none-goal-conflict-left-open-no-automatic-migration\"") !=
          std::string::npos);
    CHECK(j1.find("\"unavailable_fields\":[\"statistical_spread_over_repeated_runs\","
                  "\"p95_confidence_interval\",\"replicate_stability\","
                  "\"baseline_emitted_tokens_and_output_tps\","
                  "\"measured_hardware_latency_ns\",\"calibrated_prediction_error\","
                  "\"combined_total_benefit_scalar\"]") != std::string::npos);
    CHECK(j1.find("\"outcome\":\"selected_dominates\"") != std::string::npos ||
          j1.find("\"outcome\":\"baseline_dominates\"") != std::string::npos ||
          j1.find("\"outcome\":\"tradeoff_open\"") != std::string::npos ||
          j1.find("\"outcome\":\"equal_on_axes\"") != std::string::npos);
    CHECK(j1.find("\"pareto_frontier_candidate_ids\":[\"") != std::string::npos);
    CHECK(j1.back() == '\n');
}

static void test_outcome_matrix_and_range() {
    // Pure two-axis classification via a controlled synthetic table is exercised
    // through an actual builder round trip: replace the two axis values on both
    // baseline/selected fit reports is not allowed (fit validation), so verify the
    // deterministic classifier indirectly on the real fixture outcomes plus
    // explicit manual segment rendering for the four outcome tokens.
    Cbo07RegimeParetoSegment s;
    auto render_outcome = [](double ratio_delta) {
        Cbo07RegimeParetoSegment seg;
        seg.outcome = ratio_delta > 0.0 ? Cbo07ParetoOutcome::selected_dominates
                                        : Cbo07ParetoOutcome::baseline_dominates;
        return cbo07_pareto_outcome_code(seg.outcome);
    };
    CHECK(std::string(render_outcome(0.1)) == "selected_dominates");
    CHECK(std::string(render_outcome(-0.1)) == "baseline_dominates");

    ParetoFixture fx;
    std::string err;
    const TraceLog log = make_manual_trace();
    REQUIRE(make_fixture(fx, log, err));
    CHECK(!fx.report.rows.empty());
    bool saw_selected_dominates = false;
    bool saw_memory_conflict = false;
    for (const Cbo07RegimeParetoRow& row : fx.report.rows) {
        if (row.train.outcome == Cbo07ParetoOutcome::selected_dominates) {
            saw_selected_dominates = true;
        }
        if (row.train.transfer_vs_memory_conflict) saw_memory_conflict = true;
        CHECK(row.baseline_candidate_id == "nocache");
        CHECK(row.selected_candidate_id == "lru");
        CHECK(row.train.selected_source_load_bytes < row.train.baseline_source_load_bytes);
        CHECK(row.train.selected_byte_hit_ratio > row.train.baseline_byte_hit_ratio);
        CHECK(row.segment_range_source_load_bytes_delta_min < 0.0);
        CHECK(row.segment_range_byte_hit_ratio_delta_min > 0.0);
        CHECK(row.segment_range_source_load_bytes_delta_min <=
              row.segment_range_source_load_bytes_delta_max);
        CHECK(row.segment_range_byte_hit_ratio_delta_min <=
              row.segment_range_byte_hit_ratio_delta_max);
        for (const Cbo07RegimeParetoSegment* seg :
             {&row.train, &row.validation, &row.holdout, &row.total}) {
            CHECK(seg->goal_conflict ==
                  (seg->outcome == Cbo07ParetoOutcome::tradeoff_open));
            CHECK((seg->outcome == Cbo07ParetoOutcome::selected_dominates) ||
                  (seg->outcome == Cbo07ParetoOutcome::baseline_dominates) ||
                  (seg->outcome == Cbo07ParetoOutcome::tradeoff_open) ||
                  (seg->outcome == Cbo07ParetoOutcome::equal_on_axes));
        }
    }
    CHECK(saw_selected_dominates);
    CHECK(saw_memory_conflict);
}

static void test_validation_failures_and_reset() {
    const TraceLog log = make_manual_trace();
    ParetoFixture base;
    std::string err;
    REQUIRE(make_fixture(base, log, err));

    auto expect_fail = [&](std::vector<Cbo07RegimeTableEntry> table_entries,
                           std::vector<Cbo07RegimePredictionEntry> prediction_entries,
                           std::vector<RunSummary> summaries) {
        Cbo07RegimeParetoReport out;
        out.schema_version = "stale";
        out.rows.push_back(Cbo07RegimeParetoRow{});
        std::string local_err;
        CHECK(!build_cbo07_regime_pareto(table_entries, prediction_entries, summaries, out,
                                         local_err));
        CHECK(!local_err.empty());
        CHECK(is_reset(out));
    };

    {
        auto entries = base.table_entries;
        entries.pop_back();
        expect_fail(entries, base.prediction_entries, base.summaries);
    }
    {
        auto entries = base.prediction_entries;
        entries.pop_back();
        expect_fail(base.table_entries, entries, base.summaries);
    }
    {
        auto summaries = base.summaries;
        summaries.pop_back();
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
    {
        auto summaries = base.summaries;
        for (RunSummary& s : summaries) {
            if (s.concurrency == 1) s.emitted_tokens = 0;
        }
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
    {
        auto summaries = base.summaries;
        for (RunSummary& s : summaries) {
            if (s.concurrency == 2) s.policy = "no_cache__bogus";
        }
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
    {
        auto summaries = base.summaries;
        for (RunSummary& s : summaries) {
            if (s.concurrency == 1) s.seed = 99;
        }
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
    {
        auto summaries = base.summaries;
        for (RunSummary& s : summaries) {
            if (s.concurrency == 1) s.model_id = "model-other";
        }
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
    {
        auto entries = base.prediction_entries;
        entries[0].plan.identity.run_id = "run-other";
        expect_fail(base.table_entries, entries, base.summaries);
    }
    {
        std::vector<RunSummary> summaries = base.summaries;
        for (RunSummary& s : summaries) {
            if (s.concurrency == 3) s.build_id = "build-other";
        }
        // Build-level provenance is shared by emitted only; a differing build id
        // across regimes must not affect the Pareto join? The emitted builder
        // checks shared build/flags/workload across summaries, so this must fail.
        expect_fail(base.table_entries, base.prediction_entries, summaries);
    }
}

static void test_manual_escaping_and_nulls() {
    Cbo07RegimeParetoReport manual;
    manual.schema_version = cbo07_regime_pareto_schema_version();
    manual.objective = AblationSelectionObjective::minimize_source_load_bytes;
    manual.model_id = "model\"quote\\slash\nline";
    manual.pack_sha256 = "pack";
    manual.engine_commit = "engine";
    manual.topology_hash = "topo";
    manual.build_id = "build";
    manual.flags_hash = "flags";
    manual.workload_hash = "workload";
    manual.phase = "decode";
    manual.clock_mode = "none";
    manual.seed = 0;
    Cbo07RegimeParetoRow row;
    row.regime = CboConcurrencyRegime::c1;
    row.concurrency_slots = 1;
    row.baseline_candidate_id = "base";
    row.selected_candidate_id = "sel";
    row.baseline_policy = "no_cache";
    row.selected_policy = "lru";
    row.candidate_count = 1;
    row.pareto_frontier_size = 1;
    row.dominated_candidate_count = 0;
    row.pareto_frontier_candidate_ids = {"sel"};
    row.run_id = "run";
    row.emitted_tokens = 1;
    row.wall_ns = 1;
    row.output_tps = 1.0;
    row.bytes_per_emitted_token = 0.0;
    row.quality_gate_id = "qg";
    row.train.confidence_known = false;
    row.train.predicted_critical_path_known = false;
    row.train.outcome = Cbo07ParetoOutcome::tradeoff_open;
    row.train.goal_conflict = true;
    row.any_goal_conflict = true;
    row.train.transfer_vs_memory_conflict = true;
    row.train.predicted_net_gain_negative = true;
    row.train.source_load_bytes_delta = -0.0;
    manual.rows.push_back(row);
    const std::string escaped = render_cbo07_regime_pareto_json(manual);
    CHECK(escaped.find("\"model\\\"quote\\\\slash\\nline\"") != std::string::npos);
    CHECK(escaped.find("\"confidence_known\":false,\"confidence_min\":null") !=
          std::string::npos);
    CHECK(escaped.find("\"predicted_critical_path_known\":false,"
                       "\"predicted_critical_path_ns\":null") != std::string::npos);
    CHECK(escaped.find("\"outcome\":\"tradeoff_open\",\"goal_conflict\":true,"
                       "\"transfer_vs_memory_conflict\":true,"
                       "\"predicted_net_gain_negative\":true") != std::string::npos);
    CHECK(escaped == render_cbo07_regime_pareto_json(manual));
    // Manual non-finite values render as null, never raw nan/inf.
    manual.rows[0].output_tps = std::numeric_limits<double>::quiet_NaN();
    manual.rows[0].train.source_load_bytes_delta =
        std::numeric_limits<double>::infinity();
    const std::string nonfinite = render_cbo07_regime_pareto_json(manual);
    CHECK(nonfinite.find("\"output_tps\":null") != std::string::npos);
    CHECK(nonfinite.find("\"source_load_bytes_delta\":null") != std::string::npos);
    CHECK(nonfinite.find("nan") == std::string::npos);
    CHECK(nonfinite.find("inf") == std::string::npos);
    // Invalid manual outcome enum renders an empty token, never an out-of-range
    // numeric or unescaped text.
    manual.rows[0].train.outcome = static_cast<Cbo07ParetoOutcome>(99);
    const std::string bad_enum = render_cbo07_regime_pareto_json(manual);
    CHECK(bad_enum.find("\"outcome\":\"\"") != std::string::npos);
}

static void test_sparse_segment_nulls_and_spread() {
    ParetoFixture fx;
    std::string err;
    const TraceLog log = make_sparse_trace();
    REQUIRE(make_fixture(fx, log, err));
    REQUIRE(fx.report.rows.size() == 8);
    for (const Cbo07RegimeParetoRow& row : fx.report.rows) {
        CHECK(row.validation.observed_experts == 0);
        CHECK(row.holdout.observed_experts == 0);
        CHECK(!row.validation.confidence_known);
        CHECK(!row.validation.predicted_critical_path_known);
        CHECK(row.train.observed_experts == 2);
        CHECK(row.train.confidence_known);
        CHECK(row.train.predicted_critical_path_known);
    }
    const std::string json = render_cbo07_regime_pareto_json(fx.report);
    CHECK(json.find("\"confidence_known\":false,\"confidence_min\":null") !=
          std::string::npos);
    CHECK(json.find("\"predicted_critical_path_known\":false,"
                    "\"predicted_critical_path_ns\":null") != std::string::npos);
}


static std::string build_prediction_json(const ParetoFixture& fx,
                                         Cbo07RegimePredictionReport& prediction) {
    Cbo07RegimeTable table;
    std::string err;
    if (!build_cbo07_regime_table(fx.table_entries, table, err)) return "";
    if (!build_cbo07_regime_prediction(table, fx.prediction_entries, prediction, err)) {
        return "";
    }
    return render_cbo07_regime_prediction_json(prediction);
}

static void test_prediction_decode_and_cli_builder() {
    const TraceLog log = make_manual_trace();
    ParetoFixture base;
    std::string err;
    REQUIRE(make_fixture(base, log, err));
    Cbo07RegimePredictionReport prediction;
    const std::string json = build_prediction_json(base, prediction);
    REQUIRE(!json.empty());
    REQUIRE(prediction.rows.size() == 8);

    Cbo07RegimePredictionReport decoded;
    REQUIRE(decode_cbo07_regime_prediction_report(json, decoded, err));
    CHECK(err.empty());
    CHECK(render_cbo07_regime_prediction_json(decoded) == json);
    CHECK(decoded.schema_version == cbo07_regime_prediction_schema_version());
    CHECK(decoded.objective == prediction.objective);
    CHECK(decoded.model_id == prediction.model_id);
    CHECK(decoded.pack_sha256 == prediction.pack_sha256);
    CHECK(decoded.engine_commit == prediction.engine_commit);
    CHECK(decoded.topology_hash == prediction.topology_hash);
    CHECK(decoded.phase == prediction.phase);
    CHECK(decoded.clock_mode == prediction.clock_mode);
    CHECK(decoded.seed == prediction.seed);
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimePredictionRow& a = decoded.rows[r];
        const Cbo07RegimePredictionRow& b = prediction.rows[r];
        CHECK(static_cast<unsigned>(a.regime) == static_cast<unsigned>(b.regime));
        CHECK(a.concurrency_slots == b.concurrency_slots);
        CHECK(a.selected_candidate_id == b.selected_candidate_id);
        const Cbo07RegimePredictionSegment* sa[4] = {&a.train, &a.validation, &a.holdout,
                                                     &a.total};
        const Cbo07RegimePredictionSegment* sb[4] = {&b.train, &b.validation, &b.holdout,
                                                     &b.total};
        for (int i = 0; i < 4; ++i) {
            CHECK(sa[i]->observed_experts == sb[i]->observed_experts);
            CHECK(sa[i]->low_confidence_experts == sb[i]->low_confidence_experts);
            CHECK(sa[i]->cost_unknown_experts == sb[i]->cost_unknown_experts);
            CHECK(sa[i]->confidence_known == sb[i]->confidence_known);
            CHECK(sa[i]->confidence_min == sb[i]->confidence_min);
            CHECK(sa[i]->predicted_critical_path_known ==
                  sb[i]->predicted_critical_path_known);
            CHECK(sa[i]->predicted_critical_path_ns == sb[i]->predicted_critical_path_ns);
            CHECK(sa[i]->predicted_baseline_value_ns ==
                  sb[i]->predicted_baseline_value_ns);
            CHECK(sa[i]->predicted_planned_value_ns == sb[i]->predicted_planned_value_ns);
            CHECK(sa[i]->predicted_migration_cost_ns ==
                  sb[i]->predicted_migration_cost_ns);
            CHECK(sa[i]->predicted_net_gain_ns == sb[i]->predicted_net_gain_ns);
            CHECK(sa[i]->admitted_bytes == sb[i]->admitted_bytes);
            CHECK(sa[i]->evicted_bytes == sb[i]->evicted_bytes);
            CHECK(sa[i]->admitted_count == sb[i]->admitted_count);
            CHECK(sa[i]->evicted_count == sb[i]->evicted_count);
        }
    }

    Cbo07RegimeParetoReport from_prediction;
    REQUIRE(build_cbo07_regime_pareto_from_prediction_report(base.table_entries, decoded,
                                                             base.summaries, from_prediction,
                                                             err));
    CHECK(render_cbo07_regime_pareto_json(from_prediction) ==
          render_cbo07_regime_pareto_json(base.report));

    auto expect_decode_fail = [&](const std::string& text) {
        Cbo07RegimePredictionReport out;
        out.schema_version = "not-reset";
        out.rows.resize(1);
        std::string derr;
        CHECK(!decode_cbo07_regime_prediction_report(text, out, derr));
        CHECK(!derr.empty());
        CHECK(out.schema_version.empty());
        CHECK(out.rows.empty());
    };
    expect_decode_fail("");
    expect_decode_fail(json.substr(0, json.size() - 1));
    expect_decode_fail(json + " ");
    expect_decode_fail(json + "\n");
    expect_decode_fail("\n" + json);
    expect_decode_fail(" " + json);
    expect_decode_fail(json.substr(0, 10));
    {
        std::string bad = json;
        const std::string from = "\"schema\":\"cbo07-regime-prediction-v1\"";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"schema\":\"cbo07-regime-prediction-v2\"");
        expect_decode_fail(bad);
    }
    {
        std::string bad = json;
        const std::string from = "\"regime\":\"c1\"";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"regime\":\"c2\"");
        expect_decode_fail(bad);
    }
    {
        std::string bad = json;
        const std::string from = "\"confidence_known\":true";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"confidence_known\":false");
        expect_decode_fail(bad);
    }
    {
        std::string bad = json;
        const std::string from = "\"seed\":1214";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"seed\":1214.0");
        expect_decode_fail(bad);
    }
    {
        std::string bad = json;
        const std::string from = "\"confidence_min\":";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.insert(pos + from.size(), "null,\"x\":null,\"y\":");
        // structurally invalid duplicate/extra key text is still rejected
        expect_decode_fail(bad);
    }

    auto expect_builder_fail = [&](const Cbo07RegimePredictionReport& bad) {
        Cbo07RegimeParetoReport out;
        out.schema_version = "not-reset";
        out.rows.resize(1);
        std::string berr;
        CHECK(!build_cbo07_regime_pareto_from_prediction_report(base.table_entries, bad,
                                                               base.summaries, out, berr));
        CHECK(!berr.empty());
        CHECK(is_reset(out));
    };
    {
        auto bad = prediction;
        bad.schema_version = "cbo07-regime-prediction-v0";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.objective = AblationSelectionObjective::maximize_lookup_hit_ratio;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.model_id = "model-other";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.pack_sha256 = "pack-other";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.engine_commit = "engine-other";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.topology_hash = "topo-other";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.seed = 99;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.phase = "bogus";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.clock_mode = "bogus";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows.resize(7);
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].selected_candidate_id = "other";
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[3].concurrency_slots = 99;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.low_confidence_experts = bad.rows[0].train.observed_experts + 1;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.cost_unknown_experts = bad.rows[0].train.observed_experts + 1;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.confidence_known = false;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.confidence_min = 2.0;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.predicted_critical_path_ns = -1.0;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.predicted_baseline_value_ns = -1.0;
        expect_builder_fail(bad);
    }
    {
        auto bad = prediction;
        bad.rows[0].train.predicted_net_gain_ns += 1.0;
        expect_builder_fail(bad);
    }

    // Empty-segment invariants use the sparse fixture (validation/holdout empty).
    ParetoFixture sparse;
    REQUIRE(make_fixture(sparse, make_sparse_trace(), err));
    Cbo07RegimePredictionReport sparse_prediction;
    const std::string sparse_json = build_prediction_json(sparse, sparse_prediction);
    REQUIRE(!sparse_json.empty());
    {
        auto bad = sparse_prediction;
        REQUIRE(bad.rows[0].validation.observed_experts == 0);
        bad.rows[0].validation.admitted_bytes = 1;
        Cbo07RegimeParetoReport out;
        std::string berr;
        CHECK(!build_cbo07_regime_pareto_from_prediction_report(
            sparse.table_entries, bad, sparse.summaries, out, berr));
        CHECK(!berr.empty());
        CHECK(is_reset(out));
    }
    {
        auto bad = sparse_prediction;
        bad.rows[0].validation.confidence_known = true;
        bad.rows[0].validation.predicted_critical_path_known = true;
        Cbo07RegimeParetoReport out;
        std::string berr;
        CHECK(!build_cbo07_regime_pareto_from_prediction_report(
            sparse.table_entries, bad, sparse.summaries, out, berr));
        CHECK(!berr.empty());
        CHECK(is_reset(out));
    }
    Cbo07RegimePredictionReport sparse_decoded;
    REQUIRE(decode_cbo07_regime_prediction_report(sparse_json, sparse_decoded, err));
    Cbo07RegimeParetoReport sparse_report;
    REQUIRE(build_cbo07_regime_pareto_from_prediction_report(
        sparse.table_entries, sparse_decoded, sparse.summaries, sparse_report, err));
    CHECK(render_cbo07_regime_pareto_json(sparse_report) ==
          render_cbo07_regime_pareto_json(sparse.report));
}

int main() {
    test_valid_report_exact_values();
    g_run += 1;
    test_outcome_matrix_and_range();
    g_run += 1;
    test_validation_failures_and_reset();
    g_run += 1;
    test_manual_escaping_and_nulls();
    g_run += 1;
    test_sparse_segment_nulls_and_spread();
    g_run += 1;
    test_prediction_decode_and_cli_builder();
    g_run += 1;
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failed checks across %d test groups\n", g_fail, g_run);
        return 1;
    }
    std::fprintf(stderr, "%d/%d pareto report test groups PASS\n", g_run, g_run);
    return 0;
}
