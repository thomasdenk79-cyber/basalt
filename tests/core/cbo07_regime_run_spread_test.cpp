// tests/core/cbo07_regime_run_spread_test.cpp - host-only CBO-07 replicated
// run_summary throughput spread report checks.
#include "basalt/core/cbo07_regime_run_spread.hpp"

#include <algorithm>
#include <array>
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
static int g_checks = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define REQUIRE(c)                                                            \
    do {                                                                      \
        ++g_checks;                                                           \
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
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1",
                         "topo-synth-1", "run-c" + std::to_string(regime + 1)};
}

static TraceExpectation make_expectation(const TraceIdentity& identity) {
    TraceExpectation expected;
    expected.identity = identity;
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static TraceRound round_of(uint64_t request, uint32_t layer, ExpertPhase phase,
                           uint64_t round_id, std::optional<uint64_t> elapsed) {
    TraceRound round;
    round.request_seq = request;
    round.layer_id = layer;
    round.phase = phase;
    round.round_id = round_id;
    round.elapsed_ns = elapsed;
    return round;
}

static TraceEvent event_of(uint64_t request, uint32_t layer, ExpertPhase phase,
                           uint64_t round_id, uint32_t expert, uint64_t rows) {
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
        if (!fit_placement_ablation(log, make_expectation(make_identity(r)), req,
                                    "trace", false, entry.fit, err)) {
            CHECK(false);
            return {};
        }
        CHECK(err.empty());
        entries.push_back(std::move(entry));
    }
    return entries;
}

static RunSummary summary_for(const Cbo07RegimeTableEntry& entry, uint32_t index,
                              uint32_t replicate) {
    const AblationReplayReport& selected =
        entry.fit.candidates[entry.fit.selected_candidate_index].report;
    RunSummary s;
    s.run_id = selected.identity.run_id;
    s.engine_commit = selected.identity.engine_commit;
    s.build_id = "build-cbo07-spread-1";
    s.model_id = selected.identity.model_id;
    s.topology_hash = selected.identity.topology_hash;
    s.flags_hash = "flags-cbo07-spread-1";
    s.policy = ablation_policy_code(selected.policy.policy);
    s.seed = selected.replay_config.seed;
    s.concurrency = cbo_concurrency_slots(entry.regime);
    s.workload_hash = "workload-cbo07-spread-1";
    s.emitted_tokens = 1000 + static_cast<uint64_t>(index) * 100 +
                       static_cast<uint64_t>(replicate) * 7;
    s.wall_ns = 2000000000ULL + static_cast<uint64_t>(index) * 100000000ULL +
                static_cast<uint64_t>(replicate) * 50000000ULL;
    s.failed_requests = (index + replicate) % 2;
    s.quality_gate_id = "qg-parity-1";
    return s;
}

static std::vector<std::vector<RunSummary>> make_replicate_sets(
    const std::vector<Cbo07RegimeTableEntry>& entries, size_t count) {
    std::vector<std::vector<RunSummary>> sets;
    for (size_t r = 0; r < count; ++r) {
        std::vector<RunSummary> set;
        for (size_t i = 0; i < entries.size(); ++i) {
            set.push_back(summary_for(entries[i], static_cast<uint32_t>(i),
                                      static_cast<uint32_t>(r)));
        }
        sets.push_back(std::move(set));
    }
    return sets;
}

static RunSummary summary_custom(const Cbo07RegimeTableEntry& entry, uint32_t index,
                                 uint64_t emitted, uint64_t wall) {
    RunSummary s = summary_for(entry, index, 0);
    s.emitted_tokens = emitted;
    s.wall_ns = wall;
    return s;
}

static bool is_reset(const Cbo07RunSpreadReport& report) {
    return report.schema_version.empty() && report.model_id.empty() &&
           report.topology_hash.empty() && report.engine_commit.empty() &&
           report.build_id.empty() && report.flags_hash.empty() &&
           report.workload_hash.empty() && report.quality_gate_id.empty() &&
           report.seed == 0 && report.replicate_count == 0 && report.rows.empty();
}

static Cbo07RunMetricSpread expected_spread(const std::vector<double>& values) {
    std::vector<long double> sorted;
    sorted.reserve(values.size());
    for (const double v : values) sorted.push_back(static_cast<long double>(v));
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    Cbo07RunMetricSpread out;
    out.min = static_cast<double>(sorted.front());
    out.max = static_cast<double>(sorted.back());
    const long double median =
        (n % 2 == 1) ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0L;
    size_t rank = (95 * n + 99) / 100;
    if (rank < 1) rank = 1;
    if (rank > n) rank = n;
    long double sum = 0.0L;
    for (const long double v : sorted) sum += v;
    const long double mean = sum / static_cast<long double>(n);
    long double sq = 0.0L;
    for (const long double v : sorted) {
        const long double d = v - mean;
        sq += d * d;
    }
    const long double sd = std::sqrt(sq / static_cast<long double>(n - 1));
    out.median = static_cast<double>(median);
    out.p95 = static_cast<double>(sorted[rank - 1]);
    out.mean = static_cast<double>(mean);
    out.sample_stddev = static_cast<double>(sd);
    out.coefficient_of_variation_known = mean > 0.0L;
    out.coefficient_of_variation =
        out.coefficient_of_variation_known ? static_cast<double>(sd / mean) : 0.0;
    return out;
}

static void expect_same_spread(const Cbo07RunMetricSpread& a,
                               const Cbo07RunMetricSpread& b) {
    CHECK(a.min == b.min);
    CHECK(a.max == b.max);
    CHECK(near(a.median, b.median, 1e-11));
    CHECK(near(a.p95, b.p95, 1e-11));
    CHECK(near(a.mean, b.mean, 1e-11));
    CHECK(near(a.sample_stddev, b.sample_stddev, 1e-11));
    CHECK(a.coefficient_of_variation_known == b.coefficient_of_variation_known);
    if (a.coefficient_of_variation_known) {
        CHECK(near(a.coefficient_of_variation, b.coefficient_of_variation, 1e-11));
    } else {
        CHECK(a.coefficient_of_variation == 0.0);
    }
}

static void test_valid_statistics() {
    CHECK(std::string(cbo07_regime_run_spread_schema_version()) ==
          "cbo07-regime-run-spread-v1");
    const std::vector<Cbo07RegimeTableEntry> entries = make_table_entries(make_manual_trace());
    REQUIRE(entries.size() == 8);
    auto sets = make_replicate_sets(entries, 3);
    Cbo07RunSpreadReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_run_spread(entries, sets, report, err));
    CHECK(err.empty());
    CHECK(report.schema_version == "cbo07-regime-run-spread-v1");
    CHECK(report.replicate_count == 3);
    CHECK(report.rows.size() == 8);
    CHECK(report.model_id == "model-hash-synth");
    CHECK(report.topology_hash == "topo-synth-1");
    CHECK(report.engine_commit == "engine-synth-1");
    CHECK(report.build_id == "build-cbo07-spread-1");
    CHECK(report.flags_hash == "flags-cbo07-spread-1");
    CHECK(report.workload_hash == "workload-cbo07-spread-1");
    CHECK(report.quality_gate_id == "qg-parity-1");
    CHECK(report.seed == 1214);

    Cbo07RegimeEmittedReport emitted;
    REQUIRE(build_cbo07_regime_emitted_report(entries, sets[0], emitted, err));
    for (size_t i = 0; i < 8; ++i) {
        const Cbo07RunSpreadRow& row = report.rows[i];
        CHECK(static_cast<unsigned>(row.regime) == i);
        CHECK(row.concurrency_slots == static_cast<uint32_t>(i + 1));
        CHECK(row.replicate_count == 3);
        CHECK(row.replicates.size() == 3);
        CHECK(row.selected_candidate_id == emitted.rows[i].selected_candidate_id);
        CHECK(row.policy == emitted.rows[i].policy);
        CHECK(row.source_load_bytes == emitted.rows[i].source_load_bytes);
        CHECK(row.byte_hit_ratio == emitted.rows[i].byte_hit_ratio);
        CHECK(row.failed_requests_total ==
              ((i + 0) % 2 + (i + 1) % 2 + (i + 2) % 2));
        std::vector<double> emitted_values, wall_values, tps_values, bytes_values;
        for (size_t r = 0; r < 3; ++r) {
            const Cbo07RunSpreadReplicate& rep = row.replicates[r];
            CHECK(rep.replicate_index == r + 1);
            CHECK(rep.run_id == emitted.rows[i].run_id);
            const uint64_t expected_emitted = 1000 + i * 100 + r * 7;
            const uint64_t expected_wall =
                2000000000ULL + i * 100000000ULL + r * 50000000ULL;
            CHECK(rep.emitted_tokens == expected_emitted);
            CHECK(rep.wall_ns == expected_wall);
            CHECK(rep.source_load_bytes == row.source_load_bytes);
            CHECK(rep.failed_requests == (i + r) % 2);
            CHECK(rep.quality_gate_id == "qg-parity-1");
            CHECK(near(rep.output_tps,
                       static_cast<double>(static_cast<long double>(expected_emitted) *
                                          1.0e9L / expected_wall),
                       1e-12));
            CHECK(near(rep.bytes_per_emitted_token,
                       static_cast<double>(static_cast<long double>(row.source_load_bytes) /
                                          expected_emitted),
                       1e-12));
            emitted_values.push_back(static_cast<double>(expected_emitted));
            wall_values.push_back(static_cast<double>(expected_wall));
            tps_values.push_back(rep.output_tps);
            bytes_values.push_back(rep.bytes_per_emitted_token);
        }
        expect_same_spread(row.emitted_tokens, expected_spread(emitted_values));
        expect_same_spread(row.wall_ns, expected_spread(wall_values));
        expect_same_spread(row.output_tps, expected_spread(tps_values));
        expect_same_spread(row.bytes_per_emitted_token, expected_spread(bytes_values));
    }
    const std::string first = render_cbo07_regime_run_spread_json(report);
    CHECK(first.back() == '\n');
    CHECK(first.find("\"schema\":\"cbo07-regime-run-spread-v1\"") != std::string::npos);
    CHECK(first.find("\"confidence_interval_95\"") != std::string::npos);
    CHECK(render_cbo07_regime_run_spread_json(report) == first);
}

static void test_even_median_and_p95() {
    const std::vector<Cbo07RegimeTableEntry> entries = make_table_entries(make_manual_trace());
    REQUIRE(entries.size() == 8);
    const std::array<uint64_t, 4> emitted{1000, 1001, 1002, 1010};
    std::vector<std::vector<RunSummary>> sets;
    for (size_t r = 0; r < 4; ++r) {
        std::vector<RunSummary> set;
        for (size_t i = 0; i < 8; ++i) {
            if (i == 0) {
                set.push_back(summary_custom(entries[i], static_cast<uint32_t>(i),
                                              emitted[r], 2000000000ULL));
            } else {
                set.push_back(summary_custom(entries[i], static_cast<uint32_t>(i),
                                             1000ULL, 2000000000ULL));
            }
        }
        sets.push_back(std::move(set));
    }
    Cbo07RunSpreadReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_run_spread(entries, sets, report, err));
    const Cbo07RunSpreadRow& c1 = report.rows[0];
    CHECK(near(c1.emitted_tokens.median, 1001.5, 1e-12));
    CHECK(c1.emitted_tokens.p95 == 1010.0);
    CHECK(c1.emitted_tokens.min == 1000.0);
    CHECK(c1.emitted_tokens.max == 1010.0);
    CHECK(near(c1.emitted_tokens.mean, 1003.25, 1e-12));
    const std::vector<double> values{1000.0, 1001.0, 1002.0, 1010.0};
    expect_same_spread(c1.emitted_tokens, expected_spread(values));
    const Cbo07RunSpreadRow& c2 = report.rows[1];
    CHECK(c2.emitted_tokens.min == 1000.0);
    CHECK(c2.emitted_tokens.max == 1000.0);
    CHECK(c2.emitted_tokens.median == 1000.0);
    CHECK(c2.emitted_tokens.p95 == 1000.0);
    CHECK(c2.emitted_tokens.sample_stddev == 0.0);
    CHECK(c2.emitted_tokens.coefficient_of_variation_known);
    CHECK(c2.emitted_tokens.coefficient_of_variation == 0.0);
}

static void test_requires_two_replicates() {
    const std::vector<Cbo07RegimeTableEntry> entries = make_table_entries(make_manual_trace());
    REQUIRE(entries.size() == 8);
    Cbo07RunSpreadReport out;
    std::string err;
    out.schema_version = "sentinel";
    CHECK(!build_cbo07_regime_run_spread(entries, {}, out, err));
    CHECK(!err.empty());
    CHECK(is_reset(out));
    auto one = make_replicate_sets(entries, 1);
    out.schema_version = "sentinel";
    CHECK(!build_cbo07_regime_run_spread(entries, one, out, err));
    CHECK(!err.empty());
    CHECK(is_reset(out));
}

static void test_validation_failures() {
    const std::vector<Cbo07RegimeTableEntry> entries = make_table_entries(make_manual_trace());
    REQUIRE(entries.size() == 8);
    auto good_sets = make_replicate_sets(entries, 3);
    Cbo07RunSpreadReport out;
    auto expect_fail = [&](const std::vector<Cbo07RegimeTableEntry>& e,
                           const std::vector<std::vector<RunSummary>>& s) {
        Cbo07RunSpreadReport local = out;
        std::string local_err;
        const bool ok = build_cbo07_regime_run_spread(e, s, local, local_err);
        CHECK(!ok);
        CHECK(!local_err.empty());
        CHECK(is_reset(local));
    };
    { auto e = entries; e.pop_back(); expect_fail(e, good_sets); }
    { auto e = entries; e.push_back(e[0]); expect_fail(e, good_sets); }
    { auto e = entries; e[3].regime = e[2].regime; expect_fail(e, good_sets); }
    { auto e = entries; e[0].fit.objective = static_cast<AblationSelectionObjective>(99); expect_fail(e, good_sets); }
    { auto e = entries; e[0].fit.selected_candidate_index = 99; expect_fail(e, good_sets); }
    { auto e = entries; e[1].fit.trace_complete = false; expect_fail(e, good_sets); }
    { auto s = good_sets; s.resize(1); expect_fail(entries, s); }
    { auto s = good_sets; s[0].pop_back(); expect_fail(entries, s); }
    { auto s = good_sets; s[1].push_back(s[1][0]); expect_fail(entries, s); }
    { auto s = good_sets; s[0][1].concurrency = 1; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].model_id = "other-model"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].topology_hash = "other-topo"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].engine_commit = "other-engine"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].build_id = "other-build"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].flags_hash = "other-flags"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].workload_hash = "other-workload"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].seed += 1; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].policy = "static_profile"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].emitted_tokens = 0; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].wall_ns = 0; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].run_id = "wrong-run"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].quality_gate_id = "qg-other"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].quality_gate_id = "bad/token"; expect_fail(entries, s); }
    { auto s = good_sets; s[1][0].flags_hash.clear(); expect_fail(entries, s); }
}

static void test_renderer_manual_escape_and_nulls() {
    Cbo07RunSpreadReport report;
    report.schema_version = "manual";
    report.objective = AblationSelectionObjective::maximize_byte_hit_ratio;
    report.model_id = "quote\"slash\\newline\nend";
    report.topology_hash = "tab\there";
    report.engine_commit = "ctrl\x01" "end";
    report.build_id = "build";
    report.flags_hash = "flags";
    report.workload_hash = "workload";
    report.quality_gate_id = "qg";
    report.seed = 7;
    report.replicate_count = 2;
    Cbo07RunSpreadRow row;
    row.regime = CboConcurrencyRegime::c8;
    row.concurrency_slots = 8;
    row.selected_candidate_id = "cand";
    row.policy = "static";
    row.source_load_bytes = 123;
    row.byte_hit_ratio = 0.5;
    row.failed_requests_total = 3;
    row.replicate_count = 2;
    Cbo07RunSpreadReplicate rep;
    rep.replicate_index = 1;
    rep.run_id = "run";
    rep.emitted_tokens = 10;
    rep.wall_ns = 100;
    rep.output_tps = 1.0e8;
    rep.source_load_bytes = 123;
    rep.bytes_per_emitted_token = 12.3;
    rep.failed_requests = 1;
    rep.quality_gate_id = "qg";
    row.replicates.push_back(rep);
    rep.replicate_index = 2;
    rep.emitted_tokens = 20;
    row.replicates.push_back(rep);
    row.emitted_tokens.min = -0.0;
    row.emitted_tokens.max = std::numeric_limits<double>::infinity();
    row.emitted_tokens.median = std::numeric_limits<double>::quiet_NaN();
    row.emitted_tokens.mean = 15.0;
    row.emitted_tokens.sample_stddev = 7.0710678118654755;
    row.emitted_tokens.coefficient_of_variation_known = false;
    row.emitted_tokens.coefficient_of_variation = 0.4;
    row.wall_ns.mean = 0.0;
    row.output_tps.mean = 1.0e8;
    row.bytes_per_emitted_token.mean = 10.0;
    report.rows.push_back(row);
    const std::string rendered = render_cbo07_regime_run_spread_json(report);
    CHECK(rendered.back() == '\n');
    CHECK(rendered.find("\"min\":0") != std::string::npos);
    CHECK(rendered.find("\"max\":null") != std::string::npos);
    CHECK(rendered.find("\"median\":null") != std::string::npos);
    CHECK(rendered.find("\"coefficient_of_variation_known\":false") !=
          std::string::npos);
    CHECK(rendered.find("\"coefficient_of_variation\":null") != std::string::npos);
    CHECK(rendered.find("\\\"slash\\\\newline\\nend") != std::string::npos);
    CHECK(rendered.find("\\t") != std::string::npos);
    CHECK(rendered.find("\\u0001") != std::string::npos);
    CHECK(render_cbo07_regime_run_spread_json(report) == rendered);
}

int main() {
    test_valid_statistics();
    test_even_median_and_p95();
    test_requires_two_replicates();
    test_validation_failures();
    test_renderer_manual_escape_and_nulls();
    if (g_fail != 0) {
        std::fprintf(stderr, "cbo07_regime_run_spread_test: %d/%d checks failed\n",
                     g_fail, g_checks);
        return 1;
    }
    std::printf("cbo07_regime_run_spread_test: %d checks passed\n", g_checks);
    return 0;
}
