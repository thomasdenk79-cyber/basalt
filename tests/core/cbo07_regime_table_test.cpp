// tests/core/cbo07_regime_table_test.cpp - host-only C1-C8 regime table checks.
#include "basalt/core/cbo07_regime_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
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
    if (!fit_placement_ablation(log, expected, request, info.label, true, entry.fit, err)) {
        return false;
    }
    return true;
}

static std::vector<Cbo07RegimeTableEntry> all_entries() {
    std::vector<Cbo07RegimeTableEntry> entries;
    for (uint32_t r = 0; r < 8; ++r) {
        Cbo07RegimeTableEntry entry;
        std::string err;
        const bool ok = make_entry(static_cast<CboConcurrencyRegime>(r), entry, err);
        CHECK(ok);
        if (!ok) {
            std::fprintf(stderr, "fixture/fit setup failed for regime %u: %s\n", r,
                         err.c_str());
            return entries;
        }
        entries.push_back(std::move(entry));
    }
    return entries;
}

static bool frontier_member(const AblationFitReport& fit, size_t idx) {
    const AblationMetrics& a = fit.candidates[idx].report.train.metrics;
    for (size_t j = 0; j < fit.candidates.size(); ++j) {
        if (j == idx) continue;
        const AblationMetrics& b = fit.candidates[j].report.train.metrics;
        const bool no_worse = b.source_load_bytes <= a.source_load_bytes &&
                              b.byte_hit_ratio >= a.byte_hit_ratio;
        const bool strict = b.source_load_bytes < a.source_load_bytes ||
                            b.byte_hit_ratio > a.byte_hit_ratio;
        if (no_worse && strict) return false;
    }
    return true;
}

void test_build_and_schema() {
    CHECK(std::string(cbo07_regime_table_schema_version()) == "cbo07-regime-table-v1");
    const std::vector<Cbo07RegimeTableEntry> entries = all_entries();
    Cbo07RegimeTable table;
    std::string err = "stale";
    REQUIRE(build_cbo07_regime_table(entries, table, err));
    CHECK(err.empty());
    CHECK(table.schema_version == "cbo07-regime-table-v1");
    CHECK(table.objective == AblationSelectionObjective::minimize_source_load_bytes);
    REQUIRE(table.rows.size() == 8);
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeRow& row = table.rows[r];
        const Cbo07RegimeTableEntry& entry = entries[r];
        CHECK(row.regime == static_cast<CboConcurrencyRegime>(r));
        CHECK(row.concurrency_slots == static_cast<uint32_t>(r + 1));
        CHECK(row.selected_candidate_index == entry.fit.selected_candidate_index);
        CHECK(row.selected_candidate_id == entry.fit.selected_candidate_id);
        CHECK(row.baseline_candidate_index == entry.baseline_candidate_index);
        CHECK(row.baseline_candidate_id ==
              entry.fit.candidates[entry.baseline_candidate_index].candidate_id);
        CHECK(row.selected_candidate_id != row.baseline_candidate_id);
        CHECK(row.selected.train.metrics.source_load_bytes ==
              entry.fit.candidates[entry.fit.selected_candidate_index]
                  .report.train.metrics.source_load_bytes);
        CHECK(row.baseline.train.metrics.source_load_bytes ==
              entry.fit.candidates[entry.baseline_candidate_index]
                  .report.train.metrics.source_load_bytes);
        CHECK(row.pareto_frontier_indices.size() ==
              row.pareto_frontier_candidate_ids.size());
        CHECK(!row.pareto_frontier_indices.empty());
        for (size_t k = 0; k < row.pareto_frontier_indices.size(); ++k) {
            const size_t idx = row.pareto_frontier_indices[k];
            CHECK(idx < entry.fit.candidates.size());
            CHECK(frontier_member(entry.fit, idx));
            CHECK(row.pareto_frontier_candidate_ids[k] ==
                  entry.fit.candidates[idx].candidate_id);
            if (k > 0) CHECK(row.pareto_frontier_indices[k - 1] < idx);
        }
        bool selected_member = false;
        bool baseline_member = false;
        for (size_t idx = 0; idx < entry.fit.candidates.size(); ++idx) {
            const bool member = frontier_member(entry.fit, idx);
            const bool listed = std::find(row.pareto_frontier_indices.begin(),
                                          row.pareto_frontier_indices.end(),
                                          idx) != row.pareto_frontier_indices.end();
            CHECK(member == listed);
        }
        for (const size_t idx : row.pareto_frontier_indices) {
            if (idx == row.selected_candidate_index) selected_member = true;
            if (idx == row.baseline_candidate_index) baseline_member = true;
        }
        CHECK(row.selected_on_pareto_frontier == selected_member);
        CHECK(row.baseline_on_pareto_frontier == baseline_member);
    }
}

void test_json_determinism_and_escaping() {
    const std::vector<Cbo07RegimeTableEntry> entries = all_entries();
    Cbo07RegimeTable table;
    std::string err;
    REQUIRE(build_cbo07_regime_table(entries, table, err));
    const std::string j1 = render_cbo07_regime_table_json(table);
    const std::string j2 = render_cbo07_regime_table_json(table);
    CHECK(j1 == j2);
    CHECK(j1.back() == '\n');
    CHECK(j1.find("\"schema\":\"cbo07-regime-table-v1\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"cbo07-regime-table\"") != std::string::npos);
    CHECK(j1.find("\"scope\":\"cpu-offline-dry-reporting-no-hardware-tps\"") !=
          std::string::npos);
    CHECK(j1.find("\"ordering\":\"canonical-c1-to-c8\"") != std::string::npos);
    CHECK(j1.find("\"selection_scope\":\"train-only\"") != std::string::npos);
    CHECK(j1.find("\"pareto\":{\"cost\":\"minimize_source_load_bytes\","
                  "\"benefit\":\"maximize_byte_hit_ratio\",\"segment\":\"train\"}") !=
          std::string::npos);
    CHECK(j1.find("\"unavailable_fields\":[\"host_bytes\",\"peer_bytes\","
                  "\"predicted_critical_path_ns\",\"confidence\",\"emitted_tokens\","
                  "\"bytes_per_emitted_token\"]") != std::string::npos);
    CHECK(j1.find("\"objective\":\"minimize_source_load_bytes\"") != std::string::npos);
    CHECK(j1.find("\"regime_count\":8") != std::string::npos);
    const char* names[] = {"c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"};
    size_t last_pos = 0;
    for (const char* name : names) {
        const std::string needle = std::string("\"regime\":\"") + name + "\"";
        const size_t pos = j1.find(needle);
        CHECK(pos != std::string::npos);
        CHECK(pos > last_pos);
        last_pos = pos;
    }
    CHECK(j1.find("\"host_bytes\":null") != std::string::npos);
    CHECK(j1.find("\"peer_bytes\":null") != std::string::npos);
    CHECK(j1.find("\"predicted_critical_path_ns\":null") != std::string::npos);
    CHECK(j1.find("\"confidence\":null") != std::string::npos);
    CHECK(j1.find("\"emitted_tokens\":null") != std::string::npos);
    CHECK(j1.find("\"bytes_per_emitted_token\":null") != std::string::npos);
    CHECK(j1.find("\"before\":{\"schema\":\"cbo-placement-ablation-report-v1\"") !=
          std::string::npos);
    CHECK(j1.find("\"after\":{\"schema\":\"cbo-placement-ablation-report-v1\"") !=
          std::string::npos);

    Cbo07RegimeTable manual = table;
    manual.rows[0].selected_candidate_id = "x\"y\\z\n\t";
    const std::string escaped = render_cbo07_regime_table_json(manual);
    CHECK(escaped.find("\"selected_candidate_id\":\"x\\\"y\\\\z\\n\\t\"") !=
          std::string::npos);
}

void test_validation_failures_and_reset() {
    const std::vector<Cbo07RegimeTableEntry> base = all_entries();
    auto expect_fail = [&](const std::vector<Cbo07RegimeTableEntry>& entries,
                           const char* label) {
        Cbo07RegimeTable out;
        out.schema_version = "dirty";
        out.rows.resize(3);
        std::string err = "stale";
        const bool ok = build_cbo07_regime_table(entries, out, err);
        if (ok || err.empty() || err == "stale" || !out.rows.empty() ||
            !out.schema_version.empty()) {
            std::fprintf(stderr, "FAIL negative case %s ok=%d err=%s\n", label,
                         ok ? 1 : 0, err.c_str());
            ++g_fail;
        }
    };

    std::vector<Cbo07RegimeTableEntry> seven(base.begin(), base.end() - 1);
    expect_fail(seven, "missing_regime");

    std::vector<Cbo07RegimeTableEntry> eight(base.begin(), base.end());
    eight[7].regime = CboConcurrencyRegime::c1;
    expect_fail(eight, "duplicate_regime");

    eight = base;
    eight[3].regime = static_cast<CboConcurrencyRegime>(8);
    expect_fail(eight, "invalid_regime");

    eight = base;
    eight[2].baseline_candidate_index = eight[2].fit.candidates.size();
    expect_fail(eight, "baseline_out_of_range");

    eight = base;
    eight[2].fit.selected_candidate_index = eight[2].fit.candidates.size();
    expect_fail(eight, "selected_out_of_range");

    eight = base;
    eight[2].fit.selected_candidate_id = "wrong";
    expect_fail(eight, "selected_id_mismatch");

    eight = base;
    eight[1].fit.candidates.clear();
    expect_fail(eight, "empty_candidates");

    eight = base;
    {
        const size_t selected = eight[2].fit.selected_candidate_index;
        const size_t other = selected == 0 ? 1 : 0;
        eight[2].fit.candidates[other].candidate_id =
            eight[2].fit.candidates[selected].candidate_id;
        expect_fail(eight, "duplicate_candidate_id");
    }

    eight = base;
    eight[2].fit.objective = AblationSelectionObjective::maximize_byte_hit_ratio;
    expect_fail(eight, "objective_mismatch");

    eight = base;
    eight[2].fit.catalog_size += 1;
    for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
        candidate.report.catalog_size += 1;
    }
    expect_fail(eight, "catalog_mismatch");

    eight = base;
    eight[2].fit.replay_config.seed += 1;
    for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
        candidate.report.replay_config.seed += 1;
    }
    expect_fail(eight, "replay_config_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.stats_epoch += 1;
    expect_fail(eight, "provenance_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.train.metrics.byte_hit_ratio = 1.5;
    expect_fail(eight, "ratio_out_of_range");

    eight = base;
    eight[2].fit.candidates[0].report.holdout.metrics.lookup_hit_ratio =
        std::numeric_limits<double>::quiet_NaN();
    expect_fail(eight, "ratio_nan");
}

void test_hardening_failures_and_reset() {
    const std::vector<Cbo07RegimeTableEntry> base = all_entries();
    REQUIRE(base.size() == 8);
    auto expect_fail = [&](const std::vector<Cbo07RegimeTableEntry>& entries,
                           const char* label) {
        Cbo07RegimeTable out;
        out.schema_version = "dirty";
        out.rows.resize(3);
        std::string err = "stale";
        const bool ok = build_cbo07_regime_table(entries, out, err);
        if (ok || err.empty() || err == "stale" || !out.rows.empty() ||
            !out.schema_version.empty()) {
            std::fprintf(stderr, "FAIL hardened negative case %s ok=%d err=%s\n",
                         label, ok ? 1 : 0, err.c_str());
            ++g_fail;
        }
    };

    std::vector<Cbo07RegimeTableEntry> eight = base;
    eight[2].fit.candidates[0].report.policy.policy =
        static_cast<AblationPolicy>(99);
    expect_fail(eight, "policy_enum");

    eight = base;
    eight[2].fit.candidates[0].report.policy.ageing =
        static_cast<AblationAgeingMode>(7);
    expect_fail(eight, "ageing_enum");

    eight = base;
    eight[2].fit.candidates[0].report.policy.capacity_bytes = 0;
    expect_fail(eight, "zero_capacity");

    eight = base;
    eight[2].fit.candidates[0].report.policy.policy = AblationPolicy::decayed_heat;
    eight[2].fit.candidates[0].report.policy.ageing = AblationAgeingMode::rounds;
    eight[2].fit.candidates[0].report.policy.rounds_fast_weight = 1.0;
    eight[2].fit.candidates[0].report.policy.round_slow_half_life = 0;
    expect_fail(eight, "policy_half_life");

    eight = base;
    eight[2].fit.trace_dropped_events = 1;
    eight[2].fit.trace_complete = true;
    expect_fail(eight, "fit_completeness_contradiction");

    eight = base;
    eight[2].fit.trace_dropped_events = 1;
    eight[2].fit.trace_complete = false;
    for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
        candidate.report.trace_dropped_events = 1;
        candidate.report.trace_complete = true;
    }
    expect_fail(eight, "candidate_completeness_contradiction");

    eight = base;
    {
        const size_t selected = eight[2].fit.selected_candidate_index;
        eight[2].fit.selected_candidate_id = "bad id";
        eight[2].fit.candidates[selected].candidate_id = "bad id";
    }
    expect_fail(eight, "candidate_id_token");

    eight = base;
    {
        const size_t selected = eight[2].fit.selected_candidate_index;
        size_t worse = eight[2].fit.candidates.size();
        for (size_t i = 0; i < eight[2].fit.candidates.size(); ++i) {
            if (i == selected) continue;
            const AblationMetrics& a =
                eight[2].fit.candidates[i].report.train.metrics;
            const AblationMetrics& s =
                eight[2].fit.candidates[selected].report.train.metrics;
            const bool not_better =
                a.source_load_bytes > s.source_load_bytes ||
                (a.source_load_bytes == s.source_load_bytes && i > selected);
            if (not_better) {
                worse = i;
                break;
            }
        }
        CHECK(worse < eight[2].fit.candidates.size());
        if (worse < eight[2].fit.candidates.size()) {
            eight[2].fit.selected_candidate_index = worse;
            eight[2].fit.selected_candidate_id =
                eight[2].fit.candidates[worse].candidate_id;
        }
    }
    expect_fail(eight, "non_optimal_selection");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationMetrics& m = candidate.report.train.metrics;
            if (m.lookup_hits < m.route_event_count) {
                m.lookup_hits += 1;
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
    }
    expect_fail(eight, "ratio_counter_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.train.metrics.source_load_bytes += 1;
    expect_fail(eight, "byte_counter_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.validation.phases[0].lookup_hits += 1;
    expect_fail(eight, "phase_sum_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.total.metrics.round_count += 1;
    expect_fail(eight, "total_additive_mismatch");

    eight = base;
    eight[2].fit.candidates[0].report.train.metrics.peak_resident_bytes =
        eight[2].fit.candidates[0].report.policy.capacity_bytes + 1;
    expect_fail(eight, "peak_over_capacity");

    eight = base;
    eight[2].fit.candidates[0].report.holdout.metrics.final_resident_bytes =
        eight[2].fit.candidates[0].report.holdout.metrics.peak_resident_bytes + 1;
    expect_fail(eight, "final_over_peak");

    eight = base;
    eight[2].fit.candidates[0].report.train.metrics.bypass_count += 1;
    expect_fail(eight, "admission_bypass_mismatch");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationMetrics& m = candidate.report.train.metrics;
            if (m.unique_load_hit_count > 0) {
                m.distinct_experts_accessed += 1;
                mutated = true;
                break;
            }
        }
        if (!mutated) {
            AblationMetrics& m = eight[2].fit.candidates[0].report.train.metrics;
            m.unique_load_hit_count = m.distinct_experts_accessed + 1;
            mutated = true;
        }
        CHECK(mutated);
    }
    expect_fail(eight, "unique_ratio_counter_mismatch");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationMetrics& m = candidate.report.train.metrics;
            if (m.route_event_count < std::numeric_limits<uint64_t>::max()) {
                m.distinct_experts_accessed = m.route_event_count + 1;
                m.unique_load_hit_count = 0;
                m.unique_load_hit_ratio = 0.0;
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
    }
    expect_fail(eight, "distinct_over_route_events");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationMetrics& m = candidate.report.train.metrics;
            if (m.distinct_experts_accessed > m.lookup_hits) {
                m.unique_load_hit_count = m.lookup_hits + 1;
                m.unique_load_hit_ratio =
                    static_cast<double>(m.unique_load_hit_count) /
                    static_cast<double>(m.distinct_experts_accessed);
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
    }
    expect_fail(eight, "unique_hits_over_lookup_hits");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationReplayReport& r = candidate.report;
            const uint64_t max_peak =
                std::max({r.train.metrics.peak_resident_bytes,
                          r.validation.metrics.peak_resident_bytes,
                          r.holdout.metrics.peak_resident_bytes});
            if (max_peak < r.policy.capacity_bytes) {
                r.total.metrics.peak_resident_bytes = max_peak + 1;
                mutated = true;
                break;
            }
        }
        CHECK(mutated);
    }
    expect_fail(eight, "total_peak_not_segment_max");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            AblationReplayReport& r = candidate.report;
            if (r.total.metrics.peak_resident_bytes >
                r.holdout.metrics.final_resident_bytes) {
                r.total.metrics.final_resident_bytes =
                    r.holdout.metrics.final_resident_bytes + 1;
                mutated = true;
                break;
            }
        }
        if (!mutated) {
            for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
                AblationReplayReport& r = candidate.report;
                if (r.holdout.metrics.final_resident_bytes > 0) {
                    r.holdout.metrics.final_resident_bytes -= 1;
                    mutated = true;
                    break;
                }
            }
        }
        CHECK(mutated);
    }
    expect_fail(eight, "total_final_not_holdout_final");

    eight = base;
    {
        bool mutated = false;
        for (AblationFitCandidate& candidate : eight[2].fit.candidates) {
            auto& phases = candidate.report.total.phases;
            for (size_t i = 0; i < phases.size(); ++i) {
                if (phases[i].round_count > 0) {
                    const size_t other = (i + 1) % phases.size();
                    phases[i].round_count -= 1;
                    phases[other].round_count += 1;
                    mutated = true;
                    break;
                }
            }
            if (mutated) break;
        }
        CHECK(mutated);
    }
    expect_fail(eight, "total_phase_not_segment_sum");

    eight = base;
    for (Cbo07RegimeTableEntry& entry : eight) {
        entry.fit.replay_config.split.train = 61;
        for (AblationFitCandidate& candidate : entry.fit.candidates) {
            candidate.report.replay_config.split.train = 61;
        }
    }
    expect_fail(eight, "replay_config_split_sum");

    eight = base;
    for (Cbo07RegimeTableEntry& entry : eight) {
        entry.fit.replay_config.max_rounds = 0;
        for (AblationFitCandidate& candidate : entry.fit.candidates) {
            candidate.report.replay_config.max_rounds = 0;
        }
    }
    expect_fail(eight, "replay_config_zero_max_rounds");

    eight = base;
    for (Cbo07RegimeTableEntry& entry : eight) {
        entry.fit.catalog_size = 0;
        for (AblationFitCandidate& candidate : entry.fit.candidates) {
            candidate.report.catalog_size = 0;
        }
    }
    expect_fail(eight, "catalog_size_zero");

    Cbo07RegimeTable table;
    std::string err;
    CHECK(build_cbo07_regime_table(base, table, err));
    CHECK(err.empty());
    CHECK(table.rows.size() == 8);
}

int main() {
    test_build_and_schema();
    g_run += 1;
    test_json_determinism_and_escaping();
    g_run += 1;
    test_validation_failures_and_reset();
    g_run += 1;
    test_hardening_failures_and_reset();
    g_run += 1;
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failed checks across %d test groups\n", g_fail, g_run);
        return 1;
    }
    std::fprintf(stderr, "%d/%d regime table test groups PASS\n", g_run, g_run);
    return 0;
}
