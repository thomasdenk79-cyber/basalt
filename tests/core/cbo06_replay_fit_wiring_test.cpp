// tests/core/cbo06_replay_fit_wiring_test.cpp - host-only checks for CBO-06
// replay-fitted policy selection -> planner config wiring.
#include "basalt/core/cbo06_replay_fit_wiring.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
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

static AblationPolicyConfig heat_rounds(uint64_t capacity, double fast_w, double slow_w) {
    AblationPolicyConfig c;
    c.policy = AblationPolicy::decayed_heat;
    c.capacity_bytes = capacity;
    c.ageing = AblationAgeingMode::rounds;
    c.round_fast_half_life = 4;
    c.round_slow_half_life = 16;
    c.rounds_fast_weight = fast_w;
    c.rounds_slow_weight = slow_w;
    return c;
}

static ExpertPlanConfig infrastructure() {
    ExpertPlanConfig c;
    c.shortlist_limit = 8;
    c.max_admissions = 3;
    c.max_migration_bytes = 4096;
    c.admit_hysteresis_ns = 5.0;
    c.evict_hysteresis_ns = 2.0;
    c.link_pressure = false;
    return c;
}

static TraceIdentity test_identity() {
    TraceIdentity id;
    id.model_id = "model-hash-test";
    id.pack_sha256 = "pack-sha-test";
    id.engine_commit = "engine-test-1";
    id.topology_hash = "topo-test-1";
    id.run_id = "run-test-1";
    return id;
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

static AblationFitRequest fit_request(std::vector<AblationCandidateSpec> candidates) {
    AblationFitRequest req;
    req.replay.split = ReplaySplitPercent{60, 20, 20};
    req.replay.seed = 1214;
    req.replay.max_rounds = 2000;
    req.replay.max_events = 2000;
    req.replay.max_string_bytes = 128;
    req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    req.catalog.push_back(AblationExpertSpec{1, 0, 100, 3.0});
    req.catalog.push_back(AblationExpertSpec{1, 1, 100, 2.0});
    req.candidates = std::move(candidates);
    return req;
}

static AblationCandidateSpec candidate(const char* id, AblationPolicyConfig policy) {
    AblationCandidateSpec c;
    c.candidate_id = id;
    c.policy = policy;
    return c;
}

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
    AblationFitRequest req = fit_request({candidate("lru", lru), candidate("none", no_cache)});
    std::string err;
    return fit_placement_ablation(b.log, expected, req, "trace-test", true, out, err);
}

static void test_policy_mapping_and_preservation() {
    const ExpertPlanConfig infra = infrastructure();

    AblationPolicyConfig lru;
    lru.policy = AblationPolicy::lru;
    lru.capacity_bytes = 1234;
    lru.time_fast_weight = 0.5;  // copied verbatim although ignored by lru
    ExpertPlanConfig out;
    std::string err = "stale";
    REQUIRE(map_ablation_policy_to_plan_config(lru, infra, out, err));
    CHECK(err.empty());
    CHECK(out.policy == ExpertPlanPolicy::legacy_lru);
    CHECK(out.capacity_bytes == 1234);
    CHECK(out.time_fast_weight == 0.5);
    CHECK(out.shortlist_limit == 8);
    CHECK(out.max_admissions == 3);
    CHECK(out.max_migration_bytes == 4096);
    CHECK(out.admit_hysteresis_ns == 5.0);
    CHECK(out.evict_hysteresis_ns == 2.0);
    CHECK(out.link_pressure == false);

    AblationPolicyConfig sp;
    sp.policy = AblationPolicy::static_profile;
    sp.capacity_bytes = 77;
    REQUIRE(map_ablation_policy_to_plan_config(sp, infra, out, err));
    CHECK(out.policy == ExpertPlanPolicy::static_profile);
    CHECK(out.capacity_bytes == 77);

    AblationPolicyConfig lfu;
    lfu.policy = AblationPolicy::lfu;
    lfu.capacity_bytes = 88;
    REQUIRE(map_ablation_policy_to_plan_config(lfu, infra, out, err));
    CHECK(out.policy == ExpertPlanPolicy::lfu);

    const AblationPolicyConfig heat = heat_rounds(4096, 0.25, 0.75);
    REQUIRE(map_ablation_policy_to_plan_config(heat, infra, out, err));
    CHECK(out.policy == ExpertPlanPolicy::decayed_heat);
    CHECK(out.capacity_bytes == 4096);
    CHECK(out.time_fast_weight == 0.0);
    CHECK(out.time_slow_weight == 0.0);
    CHECK(out.rounds_fast_weight == 0.25);
    CHECK(out.rounds_slow_weight == 0.75);
    CHECK(std::string(cbo06_replay_fit_wiring_schema_version()) ==
          "cbo06-replay-fit-wiring-v1");
}

static void test_mapping_rejections_and_reset() {
    const ExpertPlanConfig infra = infrastructure();
    ExpertPlanConfig out;
    out.capacity_bytes = 999;  // must be reset on every failure
    std::string err;

    AblationPolicyConfig no_cache;
    no_cache.policy = AblationPolicy::no_cache;
    no_cache.capacity_bytes = 100;
    CHECK(!map_ablation_policy_to_plan_config(no_cache, infra, out, err));
    CHECK(!err.empty());
    CHECK(out.capacity_bytes == 0);
    CHECK(out.policy == ExpertPlanPolicy::no_op);

    AblationPolicyConfig bad_policy;
    bad_policy.policy = static_cast<AblationPolicy>(99);
    bad_policy.capacity_bytes = 100;
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(bad_policy, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig zero_capacity;
    zero_capacity.policy = AblationPolicy::lru;
    zero_capacity.capacity_bytes = 0;
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(zero_capacity, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig bad_ageing;
    bad_ageing.policy = AblationPolicy::lru;
    bad_ageing.capacity_bytes = 100;
    bad_ageing.ageing = static_cast<AblationAgeingMode>(99);
    CHECK(!map_ablation_policy_to_plan_config(bad_ageing, infra, out, err));

    AblationPolicyConfig neg_weight;
    neg_weight.policy = AblationPolicy::lru;
    neg_weight.capacity_bytes = 100;
    neg_weight.time_fast_weight = -0.1;
    CHECK(!map_ablation_policy_to_plan_config(neg_weight, infra, out, err));

    AblationPolicyConfig nan_weight;
    nan_weight.policy = AblationPolicy::lru;
    nan_weight.capacity_bytes = 100;
    nan_weight.rounds_fast_weight = std::numeric_limits<double>::quiet_NaN();
    CHECK(!map_ablation_policy_to_plan_config(nan_weight, infra, out, err));

    AblationPolicyConfig bad_heat = heat_rounds(100, 1.0, 1.0);
    bad_heat.time_fast_weight = 0.1;  // rounds mode requires zero time weights
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(bad_heat, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig bad_half_life = heat_rounds(100, 0.5, 0.5);
    bad_half_life.round_slow_half_life = 0;
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(bad_half_life, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig zero_sum = heat_rounds(100, 0.0, 0.0);
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(zero_sum, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig active_bad;
    active_bad.policy = AblationPolicy::decayed_heat;
    active_bad.capacity_bytes = 100;
    active_bad.ageing = AblationAgeingMode::active_time;
    active_bad.time_fast_half_life_ns = 10;
    active_bad.time_slow_half_life_ns = 20;
    active_bad.time_fast_weight = 1.0;
    active_bad.rounds_fast_weight = 0.2;  // active_time requires zero round weights
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(active_bad, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig combined = active_bad;
    combined.ageing = AblationAgeingMode::combined;
    combined.rounds_fast_weight = 0.5;
    combined.round_slow_half_life = 0;  // missing combined round half-life
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(combined, infra, out, err));
    CHECK(out.capacity_bytes == 0);

    AblationPolicyConfig valid_heat = heat_rounds(100, 1.0, 2.0);
    ExpertPlanConfig bad_infra = infrastructure();
    bad_infra.shortlist_limit = 0;
    out.capacity_bytes = 999;
    CHECK(!map_ablation_policy_to_plan_config(valid_heat, bad_infra, out, err));
    CHECK(out.capacity_bytes == 0);

    bad_infra = infrastructure();
    bad_infra.shortlist_limit = kExpertPlanMaxShortlist + 1;
    CHECK(!map_ablation_policy_to_plan_config(valid_heat, bad_infra, out, err));

    bad_infra = infrastructure();
    bad_infra.admit_hysteresis_ns = -1.0;
    CHECK(!map_ablation_policy_to_plan_config(valid_heat, bad_infra, out, err));

    bad_infra = infrastructure();
    bad_infra.evict_hysteresis_ns = std::numeric_limits<double>::infinity();
    CHECK(!map_ablation_policy_to_plan_config(valid_heat, bad_infra, out, err));
}

static void test_fit_wiring_roundtrip_and_forgeries() {
    AblationFitReport fit;
    REQUIRE(make_fit_report(fit));
    CHECK(fit.selected_candidate_id == "lru");
    CHECK(fit.selected_candidate_index == 0);
    CHECK(fit.candidates.size() == 2);

    ReplayFittedPlanSelection selection;
    std::string err = "stale";
    REQUIRE(wire_selected_ablation_fit_to_plan_config(fit, infrastructure(), selection, err));
    CHECK(err.empty());
    CHECK(selection.selected_candidate_id == "lru");
    CHECK(selection.selected_candidate_index == 0);
    CHECK(selection.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(selection.identity.model_id == "model-hash-test");
    CHECK(selection.stats_epoch == 7);
    CHECK(selection.placement_generation == 3);
    CHECK(selection.plan.policy == ExpertPlanPolicy::legacy_lru);
    CHECK(selection.plan.capacity_bytes == 100);
    CHECK(selection.plan.shortlist_limit == 8);

    // Empty candidate set fails closed with reset output.
    AblationFitReport empty;
    empty.identity = fit.identity;
    empty.candidates.clear();
    selection.plan.capacity_bytes = 999;
    std::string empty_err;
    CHECK(!wire_selected_ablation_fit_to_plan_config(empty, infrastructure(), selection,
                                                     empty_err));
    CHECK(!empty_err.empty());
    CHECK(selection.plan.capacity_bytes == 0);
    CHECK(selection.selected_candidate_id.empty());

    // Forged selected id fails closed.
    AblationFitReport wrong_id = fit;
    wrong_id.selected_candidate_id = "none";
    selection.plan.capacity_bytes = 999;
    CHECK(!wire_selected_ablation_fit_to_plan_config(wrong_id, infrastructure(), selection,
                                                     err));
    CHECK(selection.plan.capacity_bytes == 0);

    // Forged index/objective consistency fails closed (none has higher source_load_bytes,
    // so claiming it selected under minimize_source_load_bytes is rejected).
    AblationFitReport wrong_index = fit;
    wrong_index.selected_candidate_index = 1;
    wrong_index.selected_candidate_id = "none";
    selection.plan.capacity_bytes = 999;
    CHECK(!wire_selected_ablation_fit_to_plan_config(wrong_index, infrastructure(),
                                                     selection, err));
    CHECK(selection.plan.capacity_bytes == 0);

    // Forged out-of-range index fails closed.
    AblationFitReport out_of_range = fit;
    out_of_range.selected_candidate_index = 2;
    CHECK(!wire_selected_ablation_fit_to_plan_config(out_of_range, infrastructure(),
                                                     selection, err));

    // Forged objective enum fails closed.
    AblationFitReport bad_objective = fit;
    bad_objective.objective = static_cast<AblationSelectionObjective>(99);
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad_objective, infrastructure(),
                                                     selection, err));

    // Provenance mismatch between top-level report and selected candidate report.
    AblationFitReport epoch_mismatch = fit;
    epoch_mismatch.stats_epoch = 8;
    CHECK(!wire_selected_ablation_fit_to_plan_config(epoch_mismatch, infrastructure(),
                                                     selection, err));

    AblationFitReport generation_mismatch = fit;
    generation_mismatch.candidates[0].report.placement_generation = 4;
    CHECK(!wire_selected_ablation_fit_to_plan_config(generation_mismatch, infrastructure(),
                                                     selection, err));

    AblationFitReport identity_mismatch = fit;
    identity_mismatch.candidates[0].report.identity.run_id = "run-other";
    CHECK(!wire_selected_ablation_fit_to_plan_config(identity_mismatch, infrastructure(),
                                                     selection, err));

    // Selected report policy without a planner equivalent fails closed.
    AblationFitReport no_cache_fit = fit;
    no_cache_fit.candidates[0].report.policy.policy = AblationPolicy::no_cache;
    selection.plan.capacity_bytes = 999;
    CHECK(!wire_selected_ablation_fit_to_plan_config(no_cache_fit, infrastructure(),
                                                     selection, err));
    CHECK(selection.plan.capacity_bytes == 0);

    // Mapped invalid infrastructure fails closed.
    AblationFitReport heat_fit = fit;
    AblationPolicyConfig heat = heat_rounds(100, 1.0, 2.0);
    heat_fit.candidates[0].report.policy = heat;
    ExpertPlanConfig bad_infra = infrastructure();
    bad_infra.shortlist_limit = 0;
    CHECK(!wire_selected_ablation_fit_to_plan_config(heat_fit, bad_infra, selection, err));
}

static void test_planner_accepts_mapped_config() {
    AblationPolicyConfig lru;
    lru.policy = AblationPolicy::lru;
    lru.capacity_bytes = 100;
    ExpertPlanConfig mapped;
    std::string err;
    REQUIRE(map_ablation_policy_to_plan_config(lru, infrastructure(), mapped, err));

    ExpertPlanRequest request;
    request.config = mapped;
    request.stats_generation = 2;
    request.expected_stats_generation = 2;
    request.budget_generation = 5;
    request.expected_budget_generation = 5;
    ExpertPlanExpert row;
    row.layer_id = 1;
    row.expert_id = 0;
    row.device_id = "GPU-a";
    row.alloc_bytes = 100;
    row.resident = false;
    row.last_used_round = 4;
    row.benefit_ns = 500.0;
    row.migration_cost_ns = 50.0;
    row.uncertainty_ns = 0.0;
    row.cost_known = true;
    request.experts.push_back(row);

    ExpertPlan plan;
    REQUIRE(plan_expert_residency(request, plan, err));
    CHECK(plan.valid);
    CHECK(plan.policy == ExpertPlanPolicy::legacy_lru);
    CHECK(plan.changed);
    CHECK(plan.admitted_count == 1);
    CHECK(plan.admitted_bytes == 100);
    CHECK(plan.net_gain_ns == 450.0);
}


static void test_full_fit_validation_and_aliasing() {
    // Output aliasing infrastructure is rejected without mutating the object.
    AblationPolicyConfig lru;
    lru.policy = AblationPolicy::lru;
    lru.capacity_bytes = 1234;
    ExpertPlanConfig aliased = infrastructure();
    aliased.capacity_bytes = 777;
    aliased.shortlist_limit = 8;
    std::string err;
    CHECK(!map_ablation_policy_to_plan_config(lru, aliased, aliased, err));
    CHECK(err.find("alias") != std::string::npos);
    CHECK(aliased.capacity_bytes == 777);
    CHECK(aliased.shortlist_limit == 8);
    CHECK(aliased.policy == ExpertPlanPolicy::no_op);
    AblationPolicyConfig no_cache;
    no_cache.policy = AblationPolicy::no_cache;
    no_cache.capacity_bytes = 100;
    CHECK(!map_ablation_policy_to_plan_config(no_cache, aliased, aliased, err));
    CHECK(aliased.capacity_bytes == 777);

    AblationFitReport fit;
    REQUIRE(make_fit_report(fit));
    ReplayFittedPlanSelection selection;
    selection.selected_candidate_id = "keep";
    selection.plan.capacity_bytes = 777;
    selection.plan.shortlist_limit = 8;
    CHECK(!wire_selected_ablation_fit_to_plan_config(fit, selection.plan, selection, err));
    CHECK(err.find("alias") != std::string::npos);
    CHECK(selection.selected_candidate_id == "keep");
    CHECK(selection.plan.capacity_bytes == 777);
    CHECK(selection.plan.shortlist_limit == 8);

    // Non-selected candidate invalid/duplicate ids fail closed with reset output.
    AblationFitReport bad = fit;
    bad.candidates[1].candidate_id = "bad id";
    selection.plan.capacity_bytes = 999;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    CHECK(selection.plan.capacity_bytes == 0);
    bad = fit;
    bad.candidates[1].candidate_id.clear();
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].candidate_id = std::string(65, 'a');
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].candidate_id = "lru";  // duplicate of selected candidate id
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));

    // Non-selected provenance and header consistency fail closed.
    bad = fit;
    bad.candidates[1].report.identity.run_id = "run-other";
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.stats_epoch = 9;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.placement_generation = 4;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.source_label = "other";
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.synthetic_fixture = !bad.candidates[1].report.synthetic_fixture;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.trace_dropped_events = 1;
    bad.candidates[1].report.trace_complete = false;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.catalog_size = 99;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.replay_config.seed = 999;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.replay_config.split.train = 50;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));

    // Non-selected policy configuration is validated fail-closed.
    bad = fit;
    bad.candidates[1].report.policy.capacity_bytes = 0;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.policy.policy = static_cast<AblationPolicy>(99);
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));

    // Completeness contradictions fail closed; a consistent dropped-event fit is accepted.
    bad = fit;
    bad.trace_complete = false;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.trace_dropped_events = 1;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    AblationFitReport dropped = fit;
    dropped.trace_dropped_events = 1;
    dropped.trace_complete = false;
    for (auto& c : dropped.candidates) {
        c.report.trace_dropped_events = 1;
        c.report.trace_complete = false;
    }
    CHECK(wire_selected_ablation_fit_to_plan_config(dropped, infrastructure(), selection, err));
    CHECK(selection.selected_candidate_id == "lru");

    // Non-finite or out-of-range ratios on any segment/candidate fail closed.
    bad = fit;
    bad.candidates[0].report.train.metrics.lookup_hit_ratio =
        std::numeric_limits<double>::quiet_NaN();
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    CHECK(selection.plan.capacity_bytes == 0);
    bad = fit;
    bad.candidates[1].report.validation.metrics.byte_hit_ratio = 1.5;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[1].report.holdout.metrics.unique_load_hit_ratio = -0.1;
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
    bad = fit;
    bad.candidates[0].report.total.metrics.lookup_hit_ratio =
        std::numeric_limits<double>::infinity();
    CHECK(!wire_selected_ablation_fit_to_plan_config(bad, infrastructure(), selection, err));
}

int main() {
    test_policy_mapping_and_preservation();
    test_mapping_rejections_and_reset();
    test_fit_wiring_roundtrip_and_forgeries();
    test_planner_accepts_mapped_config();
    test_full_fit_validation_and_aliasing();
    if (g_fail == 0) {
        std::printf("cbo06_replay_fit_wiring_test: 5/5 PASS\n");
        return 0;
    }
    std::printf("cbo06_replay_fit_wiring_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
