// tests/core/cbo06_replay_fit_report_test.cpp - host-only checks for the
// canonical CBO-06 replay-fitted plan selection report renderer.
#include "basalt/core/cbo06_replay_fit_report.hpp"
#include "basalt/core/cbo06_replay_fit_wiring.hpp"
#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/placement_ablation_fit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;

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

static TraceIdentity test_identity() {
    TraceIdentity id;
    id.model_id = "model-hash-test";
    id.pack_sha256 = "pack-sha-test";
    id.engine_commit = "engine-test-1";
    id.topology_hash = "topo-test-1";
    id.run_id = "run-test-1";
    return id;
}

static ReplayFittedPlanSelection basic_selection() {
    ReplayFittedPlanSelection selection;
    selection.selected_candidate_id = "heat-candidate";
    selection.selected_candidate_index = 2;
    selection.objective = AblationSelectionObjective::maximize_byte_hit_ratio;
    selection.identity = test_identity();
    selection.stats_epoch = 9;
    selection.placement_generation = 4;
    selection.plan.policy = ExpertPlanPolicy::decayed_heat;
    selection.plan.capacity_bytes = 4096;
    selection.plan.shortlist_limit = 16;
    selection.plan.max_admissions = 3;
    selection.plan.max_migration_bytes = 8192;
    selection.plan.admit_hysteresis_ns = 12.5;
    selection.plan.evict_hysteresis_ns = 0.25;
    selection.plan.time_fast_weight = 0.0;
    selection.plan.time_slow_weight = 0.5;
    selection.plan.rounds_fast_weight = 1.0;
    selection.plan.rounds_slow_weight = 0.125;
    selection.plan.link_pressure = true;
    return selection;
}

static void test_exact_canonical_render_and_determinism() {
    REQUIRE(std::string(cbo06_replay_fit_report_schema_version()) ==
            "cbo06-replay-fitted-plan-v1");
    const ReplayFittedPlanSelection selection = basic_selection();
    const std::string rendered =
        render_cbo06_replay_fit_selection_json(selection);
    const std::string expected =
        "{\"schema\":\"cbo06-replay-fitted-plan-v1\","
        "\"kind\":\"cbo06-replay-fitted-plan-selection\","
        "\"scope\":\"cpu-offline-dry-wiring-no-hardware-tps\","
        "\"objective\":\"maximize_byte_hit_ratio\","
        "\"selected_candidate_index\":2,"
        "\"selected_candidate_id\":\"heat-candidate\","
        "\"identity\":{\"model_id\":\"model-hash-test\","
        "\"pack_sha256\":\"pack-sha-test\","
        "\"engine_commit\":\"engine-test-1\","
        "\"topology_hash\":\"topo-test-1\","
        "\"run_id\":\"run-test-1\"},"
        "\"stats_epoch\":9,\"placement_generation\":4,"
        "\"plan\":{\"policy\":\"DECAYED_HEAT\","
        "\"capacity_bytes\":4096,\"shortlist_limit\":16,"
        "\"max_admissions\":3,\"max_migration_bytes\":8192,"
        "\"admit_hysteresis_ns\":12.5,\"evict_hysteresis_ns\":0.25,"
        "\"time_fast_weight\":0,\"time_slow_weight\":0.5,"
        "\"rounds_fast_weight\":1,\"rounds_slow_weight\":0.125,"
        "\"link_pressure\":true},"
        "\"unavailable_fields\":[\"runtime_hook\",\"residency_mutation\","
        "\"planner_plan_result\",\"calibrated_latency\",\"measured_tps\"]}\n";
    CHECK(rendered == expected);
    CHECK(rendered == render_cbo06_replay_fit_selection_json(selection));
    CHECK(!rendered.empty() && rendered.back() == '\n');
}

static void test_escaping_nonfinite_and_policy_codes() {
    ReplayFittedPlanSelection selection = basic_selection();
    selection.identity.model_id = std::string("mod\"el\\test\n\x01\x1f", 14);
    selection.identity.pack_sha256 = "pack\tvalue\r";
    selection.identity.engine_commit = "engine";
    selection.identity.topology_hash = "topo";
    selection.identity.run_id = "run";
    selection.plan.admit_hysteresis_ns =
        std::numeric_limits<double>::quiet_NaN();
    selection.plan.evict_hysteresis_ns =
        std::numeric_limits<double>::infinity();
    selection.plan.time_fast_weight = 3.0e-9;
    const std::string rendered =
        render_cbo06_replay_fit_selection_json(selection);
    CHECK(rendered.find("mod\\\"el\\\\test\\n\\u0001\\u001f") != std::string::npos);
    CHECK(rendered.find("\"pack_sha256\":\"pack\\tvalue\\r\"") !=
          std::string::npos);
    CHECK(rendered.find("\"admit_hysteresis_ns\":null") != std::string::npos);
    CHECK(rendered.find("\"evict_hysteresis_ns\":null") != std::string::npos);
    CHECK(rendered.find("\"time_fast_weight\":3e-09") != std::string::npos);
    for (size_t i = 0; i + 1 < rendered.size(); ++i) {
        CHECK(static_cast<unsigned char>(rendered[i]) >= 0x20);
    }

    const std::pair<ExpertPlanPolicy, const char*> policies[] = {
        {ExpertPlanPolicy::no_op, "NO_OP"},
        {ExpertPlanPolicy::legacy_lru, "LEGACY_LRU"},
        {ExpertPlanPolicy::static_profile, "STATIC_PROFILE"},
        {ExpertPlanPolicy::lfu, "LFU"},
        {ExpertPlanPolicy::decayed_heat, "DECAYED_HEAT"},
        {ExpertPlanPolicy::cost_per_byte, "COST_PER_BYTE"},
    };
    for (const auto& [policy, code] : policies) {
        ReplayFittedPlanSelection p = basic_selection();
        p.plan.policy = policy;
        p.plan.link_pressure = false;
        const std::string text = render_cbo06_replay_fit_selection_json(p);
        CHECK(text.find(std::string("\"policy\":\"") + code + "\"") !=
              std::string::npos);
        CHECK(text.find("\"link_pressure\":false") != std::string::npos);
    }
}

struct TraceBuilder {
    TraceLog log;
    uint64_t round = 0;
    uint64_t time = 0;

    void seq(uint64_t request, uint32_t layer, uint32_t expert_id) {
        time += 1000;
        TraceRound r;
        r.request_seq = request;
        r.layer_id = layer;
        r.phase = ExpertPhase::decode;
        r.round_id = ++round;
        r.elapsed_ns = time;
        log.rounds.push_back(r);
        TraceEvent e;
        e.request_seq = request;
        e.layer_id = layer;
        e.phase = ExpertPhase::decode;
        e.round_id = round;
        e.expert_id = expert_id;
        e.rows = 1;
        e.tier = TraceTier::gpu_local;
        log.events.push_back(e);
    }
};

static bool make_fit_report(AblationFitReport& out) {
    TraceBuilder b;
    for (uint64_t request = 1; request <= 10; ++request) {
        b.seq(request, 1, 0);
        if (request % 2 == 0) b.seq(request, 1, 1);
    }
    TraceExpectation expected;
    expected.identity = test_identity();
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    AblationPolicyConfig lru;
    lru.policy = AblationPolicy::lru;
    lru.capacity_bytes = 100;
    AblationPolicyConfig no_cache;
    no_cache.policy = AblationPolicy::no_cache;
    no_cache.capacity_bytes = 100;
    AblationFitRequest req;
    req.replay.split = ReplaySplitPercent{60, 20, 20};
    req.replay.seed = 1214;
    req.replay.max_rounds = 2000;
    req.replay.max_events = 2000;
    req.replay.max_string_bytes = 128;
    req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    req.catalog.push_back(AblationExpertSpec{1, 0, 100, 3.0});
    req.catalog.push_back(AblationExpertSpec{1, 1, 100, 2.0});
    req.candidates.push_back(AblationCandidateSpec{"lru", lru});
    req.candidates.push_back(AblationCandidateSpec{"none", no_cache});
    std::string err;
    return fit_placement_ablation(b.log, expected, req, "trace-test", true, out,
                                  err);
}

static void test_wired_fit_report_roundtrip() {
    AblationFitReport fit;
    REQUIRE(make_fit_report(fit));
    ExpertPlanConfig infra;
    infra.shortlist_limit = 8;
    infra.max_admissions = 3;
    infra.max_migration_bytes = 4096;
    infra.admit_hysteresis_ns = 5.0;
    infra.evict_hysteresis_ns = 2.0;
    infra.link_pressure = false;
    ReplayFittedPlanSelection selection;
    std::string err;
    REQUIRE(wire_selected_ablation_fit_to_plan_config(fit, infra, selection, err));
    const std::string rendered =
        render_cbo06_replay_fit_selection_json(selection);
    const std::string expected =
        "{\"schema\":\"cbo06-replay-fitted-plan-v1\","
        "\"kind\":\"cbo06-replay-fitted-plan-selection\","
        "\"scope\":\"cpu-offline-dry-wiring-no-hardware-tps\","
        "\"objective\":\"minimize_source_load_bytes\","
        "\"selected_candidate_index\":0,"
        "\"selected_candidate_id\":\"lru\","
        "\"identity\":{\"model_id\":\"model-hash-test\","
        "\"pack_sha256\":\"pack-sha-test\","
        "\"engine_commit\":\"engine-test-1\","
        "\"topology_hash\":\"topo-test-1\","
        "\"run_id\":\"run-test-1\"},"
        "\"stats_epoch\":7,\"placement_generation\":3,"
        "\"plan\":{\"policy\":\"LEGACY_LRU\","
        "\"capacity_bytes\":100,\"shortlist_limit\":8,"
        "\"max_admissions\":3,\"max_migration_bytes\":4096,"
        "\"admit_hysteresis_ns\":5,\"evict_hysteresis_ns\":2,"
        "\"time_fast_weight\":0,\"time_slow_weight\":0,"
        "\"rounds_fast_weight\":0,\"rounds_slow_weight\":0,"
        "\"link_pressure\":false},"
        "\"unavailable_fields\":[\"runtime_hook\",\"residency_mutation\","
        "\"planner_plan_result\",\"calibrated_latency\",\"measured_tps\"]}\n";
    CHECK(rendered == expected);
}

int main() {
    test_exact_canonical_render_and_determinism();
    test_escaping_nonfinite_and_policy_codes();
    test_wired_fit_report_roundtrip();
    if (g_fail == 0) {
        std::printf("cbo06_replay_fit_report_test: 3/3 PASS\n");
        return 0;
    }
    std::printf("cbo06_replay_fit_report_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
