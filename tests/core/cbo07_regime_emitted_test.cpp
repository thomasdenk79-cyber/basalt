// tests/core/cbo07_regime_emitted_test.cpp - host-only CBO-07 emitted-token join checks.
#include "basalt/core/cbo07_regime_emitted.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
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

static Cbo07TraceFixtureSpec base_spec(CboConcurrencyRegime regime) {
    Cbo07TraceFixtureSpec spec;
    spec.regime = regime;
    spec.locality = CboExpertLocality::correlated;
    spec.shape = CboWorkloadShape::steady;
    spec.timing = CboTimingMode::equalized_speed;
    spec.phase_mix = CboPhaseMix::decode_only;
    spec.requests = 12;
    spec.layers = 1;
    spec.experts_per_layer = 16;
    spec.seed = 1214;
    return spec;
}

static ReplayConfig replay_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 10000;
    config.max_events = 10000;
    config.max_string_bytes = 256;
    return config;
}

static std::vector<AblationExpertSpec> catalog() {
    std::vector<AblationExpertSpec> out;
    for (uint32_t e = 0; e < 16; ++e) {
        AblationExpertSpec spec;
        spec.layer_id = 0;
        spec.expert_id = e;
        spec.alloc_bytes = 1000 + static_cast<uint64_t>(e) * 100;
        spec.static_priority = static_cast<double>(16 - e);
        out.push_back(spec);
    }
    return out;
}

static AblationPolicyConfig policy_config(AblationPolicy policy, uint64_t capacity) {
    AblationPolicyConfig config;
    config.policy = policy;
    config.capacity_bytes = capacity;
    return config;
}

static std::vector<AblationCandidateSpec> candidates() {
    AblationPolicyConfig heat = policy_config(AblationPolicy::decayed_heat, 3200);
    heat.ageing = AblationAgeingMode::rounds;
    heat.round_fast_half_life = 2;
    heat.round_slow_half_life = 4;
    heat.rounds_fast_weight = 1.0;
    heat.rounds_slow_weight = 0.5;
    return {
        AblationCandidateSpec{"nocache", policy_config(AblationPolicy::no_cache, 4096)},
        AblationCandidateSpec{"static", policy_config(AblationPolicy::static_profile, 3200)},
        AblationCandidateSpec{"lru", policy_config(AblationPolicy::lru, 3200)},
        AblationCandidateSpec{"lfu", policy_config(AblationPolicy::lfu, 3200)},
        AblationCandidateSpec{"heat", heat},
    };
}

static bool make_entry(CboConcurrencyRegime regime, Cbo07RegimeTableEntry& entry,
                       std::string& err) {
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    if (!make_cbo07_trace_fixture(base_spec(regime), log, info, err)) return false;
    TraceExpectation expected;
    expected.identity = info.identity;
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    AblationFitRequest request;
    request.replay = replay_config();
    request.objective = AblationSelectionObjective::minimize_source_load_bytes;
    request.catalog = catalog();
    request.candidates = candidates();
    entry = Cbo07RegimeTableEntry{};
    entry.regime = regime;
    entry.baseline_candidate_index = 0;
    return fit_placement_ablation(log, expected, request, info.label, true, entry.fit, err);
}

static std::vector<Cbo07RegimeTableEntry> all_entries() {
    std::vector<Cbo07RegimeTableEntry> entries;
    for (uint32_t r = 0; r < 8; ++r) {
        Cbo07RegimeTableEntry entry;
        std::string err;
        if (!make_entry(static_cast<CboConcurrencyRegime>(r), entry, err)) {
            std::fprintf(stderr, "fixture setup failed: %s\n", err.c_str());
            return {};
        }
        entries.push_back(entry);
    }
    return entries;
}

static RunSummary summary_for(const Cbo07RegimeTableEntry& entry, uint32_t index) {
    const AblationReplayReport& selected =
        entry.fit.candidates[entry.fit.selected_candidate_index].report;
    RunSummary s;
    s.run_id = selected.identity.run_id;
    s.engine_commit = selected.identity.engine_commit;
    s.build_id = "build-cbo07-emitted-1";
    s.model_id = selected.identity.model_id;
    s.topology_hash = selected.identity.topology_hash;
    s.flags_hash = "flags-cbo07-emitted-1";
    s.policy = ablation_policy_code(selected.policy.policy);
    s.seed = selected.replay_config.seed;
    s.concurrency = cbo_concurrency_slots(entry.regime);
    s.workload_hash = "workload-cbo07-emitted-1";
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
    // Deliberately reversed: the builder maps by summary.concurrency.
    std::vector<RunSummary> reversed;
    for (size_t i = summaries.size(); i > 0; --i) reversed.push_back(summaries[i - 1]);
    return reversed;
}

static void test_valid_join_and_render() {
    const std::vector<Cbo07RegimeTableEntry> entries = all_entries();
    REQUIRE(entries.size() == 8);
    std::vector<RunSummary> summaries = all_summaries(entries);
    Cbo07RegimeEmittedReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_emitted_report(entries, summaries, report, err));
    CHECK(err.empty());
    CHECK(report.schema_version == cbo07_regime_emitted_schema_version());
    CHECK(report.rows.size() == 8);
    CHECK(report.model_id == "model-hash-synthetic");
    CHECK(report.topology_hash == "topo-synthetic-1");
    CHECK(report.engine_commit == "engine-synthetic-1");
    CHECK(report.build_id == "build-cbo07-emitted-1");
    CHECK(report.flags_hash == "flags-cbo07-emitted-1");
    CHECK(report.workload_hash == "workload-cbo07-emitted-1");
    CHECK(report.seed == 1214);
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeTableEntry& entry = entries[r];
        const AblationReplayReport& selected =
            entry.fit.candidates[entry.fit.selected_candidate_index].report;
        const Cbo07RegimeEmittedRow& row = report.rows[r];
        CHECK(row.regime == static_cast<CboConcurrencyRegime>(r));
        CHECK(row.concurrency_slots == static_cast<uint32_t>(r + 1));
        CHECK(row.selected_candidate_id == entry.fit.selected_candidate_id);
        CHECK(row.policy == ablation_policy_code(selected.policy.policy));
        CHECK(row.run_id == selected.identity.run_id);
        CHECK(row.emitted_tokens == 1000 + static_cast<uint64_t>(r) * 100);
        CHECK(row.wall_ns == 2000000000ULL + static_cast<uint64_t>(r) * 100000000ULL);
        const double expected_tps =
            static_cast<double>(row.emitted_tokens) * 1e9 / static_cast<double>(row.wall_ns);
        CHECK(std::fabs(row.output_tps - expected_tps) < 1e-9);
        CHECK(row.source_load_bytes == selected.total.metrics.source_load_bytes);
        const double expected_bpt =
            static_cast<double>(selected.total.metrics.source_load_bytes) /
            static_cast<double>(row.emitted_tokens);
        CHECK(std::fabs(row.bytes_per_emitted_token - expected_bpt) < 1e-12);
        CHECK(row.byte_hit_ratio == selected.total.metrics.byte_hit_ratio);
        CHECK(row.failed_requests == r % 2);
        CHECK(row.quality_gate_id == "qg-parity-1");
    }
    const std::string rendered = render_cbo07_regime_emitted_json(report);
    CHECK(rendered == render_cbo07_regime_emitted_json(report));
    CHECK(rendered.find("\"schema\":\"cbo07-regime-emitted-v1\"") != std::string::npos);
    CHECK(rendered.find("\"kind\":\"cbo07-regime-emitted\"") != std::string::npos);
    CHECK(rendered.find("\"unavailable_fields\":[\"host_bytes\",\"peer_bytes\","
                        "\"predicted_critical_path_ns\",\"confidence\"]") != std::string::npos);
    CHECK(rendered.find("\"emitted_tokens\":1000") != std::string::npos);
    CHECK(rendered.find("\"bytes_per_emitted_token\":") != std::string::npos);
    CHECK(rendered.find("\"host_bytes\":null") != std::string::npos);
    CHECK(rendered.back() == '\n');
}

static void test_validation_failures_and_reset() {
    const std::vector<Cbo07RegimeTableEntry> entries = all_entries();
    REQUIRE(entries.size() == 8);
    const std::vector<RunSummary> base = all_summaries(entries);

    auto expect_fail = [&](std::vector<RunSummary> summaries) {
        Cbo07RegimeEmittedReport out;
        out.schema_version = "stale";
        out.rows.push_back(Cbo07RegimeEmittedRow{});
        std::string err;
        CHECK(!build_cbo07_regime_emitted_report(entries, summaries, out, err));
        CHECK(!err.empty());
        CHECK(out.schema_version.empty());
        CHECK(out.rows.empty());
        CHECK(out.model_id.empty());
    };

    {
        auto s = base;
        s[0].concurrency = 0;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].concurrency = 9;
        expect_fail(s);
    }
    {
        auto s = base;
        s[1].concurrency = s[0].concurrency;
        expect_fail(s);
    }
    {
        auto s = base;
        s.pop_back();
        expect_fail(s);
    }
    {
        auto s = base;
        s.push_back(s[0]);
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].run_id = "run-wrong";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].model_id = "model-wrong";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].topology_hash = "topo-wrong";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].engine_commit = "engine-wrong";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].seed = 999;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].policy = "not_a_policy";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].workload_hash = "workload-other";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].build_id = "build-other";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].flags_hash = "flags-other";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].emitted_tokens = 0;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].wall_ns = 0;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].prefill_tps = std::numeric_limits<double>::quiet_NaN();
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].stats_overhead_ratio = -0.5;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].proposed_tokens = 10;
        s[0].accepted_tokens = 11;
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].quality_gate_id.clear();
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].quality_gate_id = "qg-tampered-9";
        expect_fail(s);
    }
    {
        auto s = base;
        s[0].run_id = "bad token";
        expect_fail(s);
    }
    {
        std::vector<Cbo07RegimeTableEntry> bad = entries;
        bad.pop_back();
        Cbo07RegimeEmittedReport out;
        std::string err;
        CHECK(!build_cbo07_regime_emitted_report(bad, base, out, err));
        CHECK(!err.empty());
        CHECK(out.rows.empty());
    }
}

static void test_numeric_edges_and_escaping() {
    const std::vector<Cbo07RegimeTableEntry> entries = all_entries();
    REQUIRE(entries.size() == 8);
    auto summaries = all_summaries(entries);
    size_t c1_index = summaries.size();
    for (size_t i = 0; i < summaries.size(); ++i) {
        if (summaries[i].concurrency == 1) c1_index = i;
    }
    REQUIRE(c1_index < summaries.size());
    summaries[c1_index].emitted_tokens = std::numeric_limits<uint64_t>::max();
    summaries[c1_index].wall_ns = 1;
    summaries[c1_index].proposed_tokens = 5;
    summaries[c1_index].accepted_tokens = 5;
    summaries[c1_index].prefill_tps = 0.0;
    summaries[c1_index].stats_overhead_ratio = 0.0;
    Cbo07RegimeEmittedReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_emitted_report(entries, summaries, report, err));
    const Cbo07RegimeEmittedRow& row = report.rows[0];
    CHECK(std::isfinite(row.output_tps));
    CHECK(std::isfinite(row.bytes_per_emitted_token));
    CHECK(row.output_tps > 0.0);
    CHECK(row.bytes_per_emitted_token >= 0.0);

    Cbo07RegimeEmittedReport manual;
    manual.schema_version = cbo07_regime_emitted_schema_version();
    manual.objective = AblationSelectionObjective::minimize_source_load_bytes;
    manual.model_id = "model\"quote\\slash\nline";
    manual.topology_hash = "topo";
    manual.engine_commit = "engine";
    manual.build_id = "build";
    manual.flags_hash = "flags";
    manual.workload_hash = "work";
    manual.seed = 0;
    Cbo07RegimeEmittedRow manual_row;
    manual_row.regime = CboConcurrencyRegime::c1;
    manual_row.concurrency_slots = 1;
    manual_row.selected_candidate_id = "cand";
    manual_row.policy = "no_cache";
    manual_row.run_id = "run";
    manual_row.seed = 0;
    manual_row.emitted_tokens = 1;
    manual_row.wall_ns = 1;
    manual_row.output_tps = 1.0;
    manual_row.source_load_bytes = 0;
    manual_row.bytes_per_emitted_token = 0.0;
    manual_row.byte_hit_ratio = 0.0;
    manual_row.failed_requests = 0;
    manual_row.quality_gate_id = "qg";
    manual.rows.push_back(manual_row);
    const std::string escaped = render_cbo07_regime_emitted_json(manual);
    CHECK(escaped.find("\"model\\\"quote\\\\slash\\nline\"") != std::string::npos);
    CHECK(escaped == render_cbo07_regime_emitted_json(manual));
}

int main() {
    test_valid_join_and_render();
    g_run += 1;
    test_validation_failures_and_reset();
    g_run += 1;
    test_numeric_edges_and_escaping();
    g_run += 1;
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failed checks across %d test groups\n", g_fail, g_run);
        return 1;
    }
    std::fprintf(stderr, "%d/%d emitted-token report test groups PASS\n", g_run, g_run);
    return 0;
}
