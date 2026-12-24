// tests/core/placement_ablation_fit_test.cpp - CBO-07 train-only ablation selection tests.
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace basalt::core;

int g_failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::cerr << "FAIL line " << line << ": " << expression << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

TraceIdentity test_identity() {
    return synthetic_trace_identity(SyntheticTraceScenario::all_phases_tiers, 1214);
}

TraceExpectation test_expectation() {
    TraceExpectation expected;
    expected.identity = test_identity();
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    return expected;
}

ReplayConfig test_replay_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 2000;
    config.max_events = 2000;
    config.max_string_bytes = 128;
    return config;
}

AblationExpertSpec expert(uint32_t expert_id, uint64_t bytes, double priority = 0.0) {
    AblationExpertSpec spec;
    spec.expert_id = expert_id;
    spec.alloc_bytes = bytes;
    spec.static_priority = priority;
    return spec;
}

AblationPolicyConfig policy_config(AblationPolicy policy, uint64_t capacity) {
    AblationPolicyConfig config;
    config.policy = policy;
    config.capacity_bytes = capacity;
    return config;
}

AblationPolicyConfig heat_rounds_config(uint64_t capacity, uint64_t fast_half_life,
                                        uint64_t slow_half_life, double fast_weight,
                                        double slow_weight) {
    AblationPolicyConfig config;
    config.policy = AblationPolicy::decayed_heat;
    config.capacity_bytes = capacity;
    config.ageing = AblationAgeingMode::rounds;
    config.round_fast_half_life = fast_half_life;
    config.round_slow_half_life = slow_half_life;
    config.rounds_fast_weight = fast_weight;
    config.rounds_slow_weight = slow_weight;
    return config;
}

AblationCandidateSpec candidate(std::string id, AblationPolicyConfig policy) {
    AblationCandidateSpec spec;
    spec.candidate_id = std::move(id);
    spec.policy = policy;
    return spec;
}

AblationFitRequest fit_request(AblationSelectionObjective objective,
                             std::vector<AblationExpertSpec> catalog,
                             std::vector<AblationCandidateSpec> candidates) {
    AblationFitRequest request;
    request.replay = test_replay_config();
    request.objective = objective;
    request.catalog = std::move(catalog);
    request.candidates = std::move(candidates);
    return request;
}

struct TraceBuilder {
    TraceLog log;
    std::map<std::pair<uint32_t, uint8_t>, uint64_t> next_round;
    uint64_t auto_time = 0;

    void seq(uint64_t request, uint32_t expert_id) {
        auto_time += 1000;
        const uint64_t round_id = ++next_round[{0, static_cast<uint8_t>(ExpertPhase::decode)}];
        TraceRound r;
        r.request_seq = request;
        r.layer_id = 0;
        r.phase = ExpertPhase::decode;
        r.round_id = round_id;
        r.elapsed_ns = auto_time;
        log.rounds.push_back(r);
        TraceEvent e;
        e.request_seq = request;
        e.layer_id = 0;
        e.phase = ExpertPhase::decode;
        e.round_id = round_id;
        e.expert_id = expert_id;
        e.rows = 1;
        e.tier = TraceTier::gpu_local;
        log.events.push_back(e);
    }
};

std::vector<AblationExpertSpec> three_experts() {
    return {expert(0, 100, 3.0), expert(1, 100, 2.0), expert(2, 100, 1.0)};
}

size_t state_count(const AblationFitReport& report) {
    return report.candidates.size();
}

void test_validation_and_failure_reset() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(2, 0);
    b.seq(3, 0);
    b.seq(4, 0);
    b.seq(5, 0);

    AblationFitReport out;
    out.source_label = "sentinel";
    out.selected_candidate_id = "sentinel";
    out.candidates.resize(1);
    std::string err;

    AblationFitRequest empty =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(), {});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), empty, "valid", true, out, err));
    CHECK(!err.empty());
    CHECK(out.source_label.empty());
    CHECK(out.selected_candidate_id.empty());
    CHECK(out.candidates.empty());

    AblationFitRequest unknown =
        fit_request(static_cast<AblationSelectionObjective>(99), three_experts(),
                    {candidate("lru", policy_config(AblationPolicy::lru, 100))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), unknown, "valid", true, out, err));
    CHECK(!err.empty());
    CHECK(state_count(out) == 0);

    AblationFitRequest bad_id =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("bad id", policy_config(AblationPolicy::lru, 100))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), bad_id, "valid", true, out, err));
    CHECK(!err.empty());

    AblationFitRequest bad_slash =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("a/b", policy_config(AblationPolicy::lru, 100))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), bad_slash, "valid", true, out,
                                  err));
    CHECK(!err.empty());

    AblationFitRequest long_id =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate(std::string(65, 'a'), policy_config(AblationPolicy::lru, 100))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), long_id, "valid", true, out, err));
    CHECK(!err.empty());

    AblationFitRequest duplicate =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("same", policy_config(AblationPolicy::lru, 100)),
                     candidate("same", policy_config(AblationPolicy::no_cache, 100))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), duplicate, "valid", true, out,
                                  err));
    CHECK(!err.empty());

    AblationFitRequest bad_policy =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("ok", policy_config(AblationPolicy::lru, 100)),
                     candidate("broken", policy_config(AblationPolicy::lru, 0))});
    CHECK(!fit_placement_ablation(b.log, test_expectation(), bad_policy, "valid", true, out,
                                  err));
    CHECK(!err.empty());
    CHECK(err.find("broken") != std::string::npos);
    CHECK(state_count(out) == 0);
    CHECK(out.selected_candidate_id.empty());

    CHECK(std::string(placement_ablation_fit_schema_version()) ==
          "cbo-placement-ablation-fit-report-v1");
    CHECK(std::string(ablation_selection_objective_code(
                  AblationSelectionObjective::minimize_source_load_bytes)) ==
          "minimize_source_load_bytes");
    CHECK(std::string(ablation_selection_objective_code(
                  AblationSelectionObjective::maximize_lookup_hit_ratio)) ==
          "maximize_lookup_hit_ratio");
    CHECK(std::string(ablation_selection_objective_code(
                  AblationSelectionObjective::maximize_byte_hit_ratio)) ==
          "maximize_byte_hit_ratio");
}

void test_train_only_selection_and_invariance() {
    // Same train prefix (requests 1..3), different untouched validation/holdout.
    TraceBuilder a;
    a.seq(1, 0);
    a.seq(2, 0);
    a.seq(3, 0);
    a.seq(4, 1);
    a.seq(5, 2);

    TraceBuilder b;
    b.seq(1, 0);
    b.seq(2, 0);
    b.seq(3, 0);
    b.seq(4, 1);
    b.seq(4, 1);
    b.seq(5, 2);
    b.seq(5, 2);

    const AblationFitRequest req =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("nocache", policy_config(AblationPolicy::no_cache, 100)),
                     candidate("lru", policy_config(AblationPolicy::lru, 100))});
    AblationFitReport ra;
    AblationFitReport rb;
    std::string err;
    CHECK(fit_placement_ablation(a.log, test_expectation(), req, "trace-a", true, ra, err));
    CHECK(fit_placement_ablation(b.log, test_expectation(), req, "trace-b", true, rb, err));
    CHECK(ra.selected_candidate_index == 1);
    CHECK(ra.selected_candidate_id == "lru");
    CHECK(rb.selected_candidate_index == 1);
    CHECK(rb.selected_candidate_id == "lru");
    CHECK(ra.candidates[0].report.train.metrics.source_load_bytes ==
          rb.candidates[0].report.train.metrics.source_load_bytes);
    CHECK(ra.candidates[1].report.train.metrics.source_load_bytes ==
          rb.candidates[1].report.train.metrics.source_load_bytes);
    CHECK(ra.candidates[1].report.train.metrics.source_load_bytes == 100);
    CHECK(ra.candidates[1].report.validation.metrics.route_event_count == 1);
    CHECK(rb.candidates[1].report.validation.metrics.route_event_count == 2);
    CHECK(ra.candidates[1].report.holdout.metrics.route_event_count == 1);
    CHECK(rb.candidates[1].report.holdout.metrics.route_event_count == 2);
    CHECK(render_placement_ablation_fit_json(ra) != render_placement_ablation_fit_json(rb));

    // Candidate reports equal direct replay results (no hidden modification).
    AblationReplayRequest direct_req;
    direct_req.replay = req.replay;
    direct_req.policy = req.candidates[1].policy;
    direct_req.catalog = req.catalog;
    AblationReplayReport direct;
    CHECK(replay_placement_ablation(a.log, test_expectation(), direct_req, "trace-a", true,
                                    direct, err));
    CHECK(render_placement_ablation_json(direct) ==
          render_placement_ablation_json(ra.candidates[1].report));

    // Different train with exact tie -> deterministic lower input index (nocache).
    TraceBuilder c;
    c.seq(1, 0);
    c.seq(2, 1);
    c.seq(3, 2);
    c.seq(4, 0);
    c.seq(5, 1);
    AblationFitReport rc;
    CHECK(fit_placement_ablation(c.log, test_expectation(), req, "trace-c", true, rc, err));
    CHECK(rc.candidates[0].report.train.metrics.source_load_bytes == 300);
    CHECK(rc.candidates[1].report.train.metrics.source_load_bytes == 300);
    CHECK(rc.selected_candidate_index == 0);
    CHECK(rc.selected_candidate_id == "nocache");
}

void test_objectives_and_expected_selection() {
    // Train: repeated top-priority expert 0 with one short switch to expert 1.
    // static_profile keeps expert 0 resident; LRU evicts it on expert 1.
    TraceBuilder static_wins;
    static_wins.seq(1, 0);
    static_wins.seq(1, 0);
    static_wins.seq(1, 0);
    static_wins.seq(2, 0);
    static_wins.seq(2, 1);
    static_wins.seq(3, 0);
    static_wins.seq(3, 0);
    static_wins.seq(4, 0);
    static_wins.seq(4, 1);
    static_wins.seq(5, 0);
    static_wins.seq(5, 1);

    const std::vector<AblationCandidateSpec> candidates = {
        candidate("nocache", policy_config(AblationPolicy::no_cache, 100)),
        candidate("lru", policy_config(AblationPolicy::lru, 100)),
        candidate("static", policy_config(AblationPolicy::static_profile, 100)),
        candidate("heat_r4", heat_rounds_config(100, 4, 16, 1.0, 0.5)),
    };
    const AblationSelectionObjective objectives[] = {
        AblationSelectionObjective::minimize_source_load_bytes,
        AblationSelectionObjective::maximize_lookup_hit_ratio,
        AblationSelectionObjective::maximize_byte_hit_ratio,
    };
    for (const AblationSelectionObjective objective : objectives) {
        AblationFitReport report;
        std::string err;
        const AblationFitRequest req = fit_request(objective, three_experts(), candidates);
        CHECK(fit_placement_ablation(static_wins.log, test_expectation(), req, "static", true,
                                     report, err));
        CHECK(report.candidates.size() == candidates.size());
        CHECK(report.selected_candidate_index < report.candidates.size());
        CHECK(report.selected_candidate_id ==
              report.candidates[report.selected_candidate_index].candidate_id);
        const AblationMetrics& selected =
            report.candidates[report.selected_candidate_index].report.train.metrics;
        for (size_t i = 0; i < report.candidates.size(); ++i) {
            const AblationMetrics& m = report.candidates[i].report.train.metrics;
            if (objective == AblationSelectionObjective::minimize_source_load_bytes) {
                CHECK(selected.source_load_bytes <= m.source_load_bytes);
            } else if (objective == AblationSelectionObjective::maximize_lookup_hit_ratio) {
                CHECK(selected.lookup_hit_ratio >= m.lookup_hit_ratio);
            } else {
                CHECK(selected.byte_hit_ratio >= m.byte_hit_ratio);
            }
        }
        for (const AblationFitCandidate& c : report.candidates) {
            CHECK(c.report.train.metrics.route_event_count == 7);
        }
    }

    // Second train pattern: top-priority expert 0 is rare; LRU keeps frequent expert 1.
    TraceBuilder lru_wins;
    lru_wins.seq(1, 1);
    lru_wins.seq(1, 1);
    lru_wins.seq(1, 1);
    lru_wins.seq(2, 1);
    lru_wins.seq(2, 0);
    lru_wins.seq(3, 1);
    lru_wins.seq(3, 1);
    lru_wins.seq(4, 1);
    lru_wins.seq(4, 0);
    lru_wins.seq(5, 1);
    lru_wins.seq(5, 0);
    AblationFitReport lru_report;
    std::string err;
    const AblationFitRequest lru_req =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("nocache", policy_config(AblationPolicy::no_cache, 100)),
                     candidate("lru", policy_config(AblationPolicy::lru, 100)),
                     candidate("static", policy_config(AblationPolicy::static_profile, 100))});
    CHECK(fit_placement_ablation(lru_wins.log, test_expectation(), lru_req, "lru", true,
                                 lru_report, err));
    CHECK(lru_report.selected_candidate_index == 1);
    CHECK(lru_report.selected_candidate_id == "lru");
    CHECK(lru_report.candidates[1].report.train.metrics.source_load_bytes <
          lru_report.candidates[2].report.train.metrics.source_load_bytes);
}

void test_canonical_json_and_determinism() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(2, 1);
    b.seq(3, 0);
    b.seq(3, 2);
    b.seq(4, 0);
    b.seq(4, 1);
    b.seq(5, 0);
    b.seq(5, 2);
    const AblationFitRequest req =
        fit_request(AblationSelectionObjective::maximize_byte_hit_ratio, three_experts(),
                    {candidate("static", policy_config(AblationPolicy::static_profile, 200)),
                     candidate("lru", policy_config(AblationPolicy::lru, 200)),
                     candidate("heat_r4", heat_rounds_config(200, 4, 16, 1.0, 0.5))});
    AblationFitReport r1;
    AblationFitReport r2;
    std::string err;
    CHECK(fit_placement_ablation(b.log, test_expectation(), req, "stable-fit", true, r1, err));
    CHECK(fit_placement_ablation(b.log, test_expectation(), req, "stable-fit", true, r2, err));
    const std::string j1 = render_placement_ablation_fit_json(r1);
    const std::string j2 = render_placement_ablation_fit_json(r2);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cbo-placement-ablation-fit-report-v1\"") != std::string::npos);
    CHECK(j1.find("\"kind\":\"placement-ablation-fit-report\"") != std::string::npos);
    CHECK(j1.find("\"scope\":\"cpu-offline-train-only-ablation-selection-no-hardware-tps\"") !=
          std::string::npos);
    CHECK(j1.find("\"ordering\":\"canonical-trace-order\"") != std::string::npos);
    CHECK(j1.find("\"source\":\"stable-fit\"") != std::string::npos);
    CHECK(j1.find("\"synthetic_fixture\":true") != std::string::npos);
    CHECK(j1.find("\"trace_dropped_events\":0") != std::string::npos);
    CHECK(j1.find("\"trace_complete\":true") != std::string::npos);
    CHECK(j1.find("\"identity\":{\"model_id\":\"model-hash-synthetic\","
                  "\"pack_sha256\":\"pack-sha-synthetic\","
                  "\"engine_commit\":\"engine-synthetic-1\","
                  "\"topology_hash\":\"topo-synthetic-1\","
                  "\"run_id\":\"run-synthetic-1214\"}") != std::string::npos);
    CHECK(j1.find("\"stats_epoch\":7") != std::string::npos);
    CHECK(j1.find("\"placement_generation\":3") != std::string::npos);
    CHECK(j1.find("\"replay_config\":{\"split_train_pct\":60,\"split_validation_pct\":20,"
                  "\"split_holdout_pct\":20,\"seed\":1214,\"max_rounds\":2000,"
                  "\"max_events\":2000,\"max_string_bytes\":128}") != std::string::npos);
    CHECK(j1.find("\"objective\":\"maximize_byte_hit_ratio\"") != std::string::npos);
    CHECK(j1.find("\"catalog_size\":3") != std::string::npos);
    CHECK(j1.find("\"selected_candidate_index\":") != std::string::npos);
    CHECK(j1.find("\"selected_candidate_id\":\"") != std::string::npos);
    CHECK(j1.find("\"candidate_id\":\"static\"") != std::string::npos);
    CHECK(j1.find("\"candidate_id\":\"lru\"") != std::string::npos);
    CHECK(j1.find("\"candidate_id\":\"heat_r4\"") != std::string::npos);
    CHECK(j1.find("\"schema\":\"cbo-placement-ablation-report-v1\"") != std::string::npos);
    CHECK(j1.find("\"segments\":{\"train\":") != std::string::npos);
    CHECK(j1.back() == '\n');
    CHECK(r1.selected_candidate_id ==
          r1.candidates[r1.selected_candidate_index].candidate_id);
}

void test_completeness_and_json_escaping() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(2, 2);
    b.seq(3, 0);
    b.seq(3, 1);
    b.log.dropped_events = 3;
    const AblationFitRequest req =
        fit_request(AblationSelectionObjective::minimize_source_load_bytes, three_experts(),
                    {candidate("static", policy_config(AblationPolicy::static_profile, 200)),
                     candidate("lru", policy_config(AblationPolicy::lru, 200))});
    AblationFitReport report;
    std::string err;
    CHECK(fit_placement_ablation(b.log, test_expectation(), req, "fit-dropped", true, report,
                                 err));
    CHECK(report.trace_dropped_events == 3);
    CHECK(!report.trace_complete);
    CHECK(report.candidates.size() == 2);
    CHECK(report.candidates[0].report.trace_dropped_events == 3);
    CHECK(!report.candidates[0].report.trace_complete);
    const std::string j1 = render_placement_ablation_fit_json(report);
    CHECK(j1.find("\"trace_dropped_events\":3") != std::string::npos);
    CHECK(j1.find("\"trace_complete\":false") != std::string::npos);

    b.log.dropped_events = 0;
    AblationFitReport complete;
    CHECK(fit_placement_ablation(b.log, test_expectation(), req, "fit-complete", true, complete,
                                 err));
    CHECK(complete.trace_dropped_events == 0);
    CHECK(complete.trace_complete);
    const std::string j2 = render_placement_ablation_fit_json(complete);
    CHECK(j2.find("\"trace_dropped_events\":0") != std::string::npos);
    CHECK(j2.find("\"trace_complete\":true") != std::string::npos);

    // Manual unvalidated report strings still render valid JSON (escaped, not raw).
    AblationFitReport escaped = report;
    escaped.source_label = "src\"\\\r";
    escaped.identity.model_id = "id\"\\\n\003";
    escaped.identity.run_id = "run\"\t";
    escaped.selected_candidate_id = "sel\"\\\n\x02";
    escaped.candidates[0].candidate_id = "cand\"\\\t";
    escaped.candidates[0].report.source_label = "fit\"\\\n\x01";
    const std::string j3 = render_placement_ablation_fit_json(escaped);
    CHECK(j3.find("\"source\":\"src\\\"\\\\\\r\"") != std::string::npos);
    CHECK(j3.find("\"identity\":{\"model_id\":\"id\\\"\\\\\\n\\u0003\"") != std::string::npos);
    CHECK(j3.find("\"run_id\":\"run\\\"\\t\"") != std::string::npos);
    CHECK(j3.find("\"selected_candidate_id\":\"sel\\\"\\\\\\n\\u0002\"") != std::string::npos);
    CHECK(j3.find("\"candidate_id\":\"cand\\\"\\\\\\t\"") != std::string::npos);
    CHECK(j3.find("\"source\":\"fit\\\"\\\\\\n\\u0001\"") != std::string::npos);
    CHECK(j3.back() == '\n');
    for (size_t i = 0; i + 1 < j3.size(); ++i) {
        CHECK(static_cast<unsigned char>(j3[i]) >= 0x20);
    }
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };
    const TestCase tests[] = {
        {"validation_and_failure_reset", test_validation_and_failure_reset},
        {"train_only_selection_and_invariance", test_train_only_selection_and_invariance},
        {"objectives_and_expected_selection", test_objectives_and_expected_selection},
        {"canonical_json_and_determinism", test_canonical_json_and_determinism},
        {"completeness_and_json_escaping", test_completeness_and_json_escaping},
    };
    int failed_groups = 0;
    for (const TestCase& test : tests) {
        const int before = g_failures;
        test.fn();
        if (g_failures == before) {
            std::cout << "PASS " << test.name << "\n";
        } else {
            std::cout << "FAIL " << test.name << "\n";
            ++failed_groups;
        }
    }
    if (failed_groups == 0) {
        std::cout << "ALL " << (sizeof(tests) / sizeof(tests[0])) << " PASS\n";
    }
    return failed_groups == 0 ? 0 : 1;
}
