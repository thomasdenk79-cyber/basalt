// tests/core/cbo08_shadow_contract_test.cpp - host-only pure CBO-08 shadow
// capability/config validator and canonical cbo08-shadow-explain-v1 renderer
// tests. Synthetic CPU-only values; no CUDA, owner, runtime hook, file or I/O.
#include "basalt/core/cbo08_shadow_contract.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;

#define CHECK(c)                                                               \
    do {                                                                       \
        ++g_run;                                                               \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

#define REQUIRE(c)                                                             \
    do {                                                                       \
        ++g_run;                                                               \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            ++g_fail;                                                          \
            return;                                                            \
        }                                                                      \
    } while (0)

static bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

static ExpertCboShadowCapabilityInput base_capability(
    ExpertCboShadowOwnerKind owner = ExpertCboShadowOwnerKind::expert_tier) {
    ExpertCboShadowCapabilityInput c;
    c.owner_kind = owner;
    c.model_id = "model-synth-1";
    c.pack_sha256 = "pack-abc123";
    c.engine_commit = "engine-abc123";
    c.topology_hash = "topo-abc123";
    c.safe_point_observation = true;
    c.residency_read_access = true;
    // Intentionally unsorted: capability validation must canonicalize order.
    c.supported_phases = {ExpertPhase::decode, ExpertPhase::prefill};
    return c;
}

static ExpertCboShadowConfig base_config(ExpertCboShadowMode mode = ExpertCboShadowMode::summary) {
    ExpertCboShadowConfig c;
    c.config_version = cbo08_shadow_config_schema_version();
    c.mode = mode;
    c.available_stats_bytes = uint64_t{64} << 20;
    c.max_stats_bytes = 0;
    c.stats_capacity_rows = 16;
    c.stats_capacity_rounds = 8;
    c.max_records = 8;
    c.max_record_bytes = 4096;
    c.heat = ExpertHeatConfig{1000000, 10000000, 10, 100};
    c.demand.fast_time_weight = 0.25;
    c.demand.slow_time_weight = 0.25;
    c.demand.fast_rounds_weight = 0.25;
    c.demand.slow_rounds_weight = 0.25;
    c.demand.layer_prior_rows_per_round = 1.0;
    c.demand.prior_strength = 1.0;
    c.demand.forecast_horizon_rounds = 10;
    c.demand.cold_per_request_probability = 0.5;
    c.demand.cold_requests = 2;
    c.demand.min_confidence = 0.5;
    c.estimator.min_confidence = 0.5;
    c.plan.policy = ExpertPlanPolicy::legacy_lru;
    c.plan.capacity_bytes = uint64_t{1} << 20;
    c.plan.shortlist_limit = 8;
    c.plan.max_admissions = 4;
    c.plan.max_migration_bytes = uint64_t{1} << 20;
    c.plan.admit_hysteresis_ns = 1.0;
    c.plan.evict_hysteresis_ns = 1.0;
    c.plan.time_fast_weight = 0.25;
    c.plan.time_slow_weight = 0.25;
    c.plan.rounds_fast_weight = 0.25;
    c.plan.rounds_slow_weight = 0.25;
    c.plan.link_pressure = false;
    return c;
}

static RouteCostEstimate base_route() {
    RouteCostEstimate r;
    r.valid = true;
    r.reason = CostReason::accept;
    r.expected_distinct_loads = 4.0;
    r.expected_routed_rows = 8.0;
    r.confidence = 0.75;
    r.low_confidence_fallback = false;
    return r;
}

static RoundCostEstimate base_round() {
    RoundCostEstimate r;
    r.valid = true;
    r.reason = CostReason::accept;
    r.critical_path_ns = 1234.5;
    r.total_transfer_bytes = 4096.0;
    r.route_count = 1;
    return r;
}

static ExpertPlan base_plan(uint64_t stats_generation = 3, uint64_t budget_generation = 4) {
    ExpertPlan p;
    p.valid = true;
    p.policy = ExpertPlanPolicy::legacy_lru;
    p.reason = ExpertPlanReason::accept;
    p.changed = true;
    p.stats_generation = stats_generation;
    p.budget_generation = budget_generation;
    p.current_resident_bytes = 2048;
    p.resulting_resident_bytes = 9216;
    p.admitted_bytes = 8192;
    p.evicted_bytes = 1024;
    p.baseline_value_ns = 1000.0;
    p.planned_value_ns = 253000.0;
    p.migration_cost_ns = 2000.0;
    p.net_gain_ns = 250000.0;
    p.admitted_count = 1;
    p.evicted_count = 1;
    p.shortlist_count = 1;

    ExpertPlanMove admit;
    admit.layer_id = 2;
    admit.expert_id = 1;
    admit.device_id = "gpu";
    admit.alloc_bytes = 8192;
    admit.score = 1.0;
    admit.net_gain_ns = 250000.0;
    p.admits.push_back(admit);

    ExpertPlanMove evict;
    evict.layer_id = 1;
    evict.expert_id = 1;
    evict.device_id = "gpu";
    evict.alloc_bytes = 1024;
    evict.score = 0.5;
    p.evicts.push_back(evict);

    ExpertPlanDecision decision;
    decision.layer_id = 2;
    decision.expert_id = 1;
    decision.device_id = "gpu";
    decision.score = 1.0;
    decision.reason = ExpertPlanReason::accept;
    p.shortlist.push_back(decision);
    return p;
}

static ExpertCboShadowEvaluationInput base_input() {
    ExpertCboShadowEvaluationInput i;
    i.config = base_config();
    i.capability = base_capability();
    i.run_id = "run-synth-1";
    i.record_seq = 7;
    i.phase = ExpertPhase::decode;
    i.stats_generation = 3;
    i.stats_epoch = 0;
    i.expected_stats_generation = 3;
    i.expected_stats_epoch = 0;
    i.budget_generation = 4;
    i.expected_budget_generation = 4;
    i.placement_generation = 5;
    i.expected_placement_generation = 5;
    i.stats_allocated_bytes = 1024;
    i.stats_overflow_count = 0;
    i.estimate_reason = CostReason::accept;
    i.plan_reason = ExpertPlanReason::accept;
    i.route_estimate = base_route();
    i.round_estimate = base_round();
    i.plan = base_plan();
    i.emitted_tokens = 4321;
    return i;
}

static bool render_input(const ExpertCboShadowEvaluationInput& input, std::string& out,
                         std::string& err, size_t max_bytes = size_t{1} << 20) {
    return render_expert_cbo_shadow_json(input, max_bytes, out, err);
}

static ExpertCboShadowCapability sentinel_capability() {
    ExpertCboShadowCapability c;
    c.supported = true;
    c.owner_kind = ExpertCboShadowOwnerKind::expert_tier;
    c.model_id = "stale";
    c.pack_sha256 = "stale";
    c.engine_commit = "stale";
    c.topology_hash = "stale";
    c.safe_point_observation = true;
    c.residency_read_access = true;
    c.supported_phases = {ExpertPhase::decode};
    c.reason = ExpertCboShadowReason::accept;
    return c;
}

static ExpertCboShadowValidatedConfig sentinel_validated() {
    ExpertCboShadowValidatedConfig v;
    v.enabled = true;
    v.mode = ExpertCboShadowMode::trace;
    v.effective_stats_budget_bytes = 99;
    v.minimum_stats_budget_bytes = 99;
    v.config.config_version = "stale";
    return v;
}

static ExpertCboShadowRecord sentinel_record() {
    ExpertCboShadowRecord r;
    r.mode = ExpertCboShadowMode::summary;
    r.run_id = "stale";
    return r;
}

static void schema_and_tokens() {
    CHECK(std::string(cbo08_shadow_config_schema_version()) == "cbo08-shadow-config-v1");
    CHECK(std::string(cbo08_shadow_explain_schema_version()) == "cbo08-shadow-explain-v1");
    CHECK(std::string(cbo08_shadow_mode_token(ExpertCboShadowMode::off)) == "off");
    CHECK(std::string(cbo08_shadow_mode_token(ExpertCboShadowMode::minimal)) == "minimal");
    CHECK(std::string(cbo08_shadow_mode_token(ExpertCboShadowMode::summary)) == "summary");
    CHECK(std::string(cbo08_shadow_mode_token(ExpertCboShadowMode::trace)) == "trace");
    CHECK(std::string(cbo08_shadow_mode_token(static_cast<ExpertCboShadowMode>(99))) == "invalid");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::unknown)) == "unknown");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::expert_tier)) == "expert_tier");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::peer_experts)) == "peer_experts");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::expert_cache)) == "expert_cache");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::qwen4_tier_adapter)) == "qwen4_tier_adapter");
    CHECK(std::string(cbo08_shadow_owner_token(ExpertCboShadowOwnerKind::none)) == "none");
    CHECK(std::string(cbo08_shadow_owner_token(static_cast<ExpertCboShadowOwnerKind>(99))) == "invalid");
    CHECK(std::string(cbo08_shadow_status_token(ExpertCboShadowStatus::ok)) == "ok");
    CHECK(std::string(cbo08_shadow_status_token(ExpertCboShadowStatus::unavailable)) == "unavailable");
    CHECK(std::string(cbo08_shadow_status_token(static_cast<ExpertCboShadowStatus>(99))) == "invalid");
}

static void reason_and_policy_tokens() {
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::accept)) == "accept");
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::insufficient_stats)) == "insufficient_stats");
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::unsupported_layout)) == "unsupported_layout");
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::peer_unavailable)) == "peer_unavailable");
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::stale_generation)) == "stale_generation");
    CHECK(std::string(cbo08_shadow_cost_reason_token(CostReason::not_requested)) == "not_requested");
    CHECK(std::string(cbo08_shadow_cost_reason_token(static_cast<CostReason>(99))) == "invalid");

    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::legacy)) == "legacy");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::accept)) == "accept");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::no_gain)) == "no_gain");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::insufficient_stats)) == "insufficient_stats");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::kv_pressure)) == "kv_pressure");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::link_pressure)) == "link_pressure");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::cooldown)) == "cooldown");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::protected_expert)) == "protected");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::stale_generation)) == "stale_generation");
    CHECK(std::string(cbo08_shadow_plan_reason_token(ExpertPlanReason::budget)) == "budget");
    CHECK(std::string(cbo08_shadow_plan_reason_token(static_cast<ExpertPlanReason>(99))) == "invalid");

    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::no_op)) == "no_op");
    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::legacy_lru)) == "legacy_lru");
    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::static_profile)) == "static_profile");
    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::lfu)) == "lfu");
    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::decayed_heat)) == "decayed_heat");
    CHECK(std::string(cbo08_shadow_plan_policy_token(ExpertPlanPolicy::cost_per_byte)) == "cost_per_byte");
    CHECK(std::string(cbo08_shadow_plan_policy_token(static_cast<ExpertPlanPolicy>(99))) == "invalid");

    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::accept)) == "accept");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::insufficient_stats)) == "insufficient_stats");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::unsupported_layout)) == "unsupported_layout");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::peer_unavailable)) == "peer_unavailable");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::stale_generation)) == "stale_generation");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::not_requested)) == "not_requested");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::legacy)) == "legacy");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::no_gain)) == "no_gain");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::kv_pressure)) == "kv_pressure");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::link_pressure)) == "link_pressure");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::cooldown)) == "cooldown");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::protected_expert)) == "protected");
    CHECK(std::string(cbo08_shadow_reason_token(ExpertCboShadowReason::budget)) == "budget");
    CHECK(std::string(cbo08_shadow_reason_token(static_cast<ExpertCboShadowReason>(99))) == "invalid");
}

static void capability_valid_and_unsupported() {
    const ExpertCboShadowOwnerKind owners[] = {
        ExpertCboShadowOwnerKind::expert_tier, ExpertCboShadowOwnerKind::peer_experts,
        ExpertCboShadowOwnerKind::expert_cache, ExpertCboShadowOwnerKind::qwen4_tier_adapter};
    for (const auto owner : owners) {
        ExpertCboShadowCapability cap = sentinel_capability();
        std::string err = "stale";
        REQUIRE(validate_expert_cbo_shadow_capability(base_capability(owner), cap, err));
        CHECK(err.empty());
        CHECK(cap.supported);
        CHECK(cap.owner_kind == owner);
        CHECK(cap.reason == ExpertCboShadowReason::accept);
        CHECK(cap.model_id == "model-synth-1");
        REQUIRE(cap.supported_phases.size() == 2);
        CHECK(cap.supported_phases[0] == ExpertPhase::prefill);
        CHECK(cap.supported_phases[1] == ExpertPhase::decode);
    }
    {
        ExpertCboShadowCapability cap;
        std::string err = "stale";
        ExpertCboShadowCapabilityInput in = base_capability(ExpertCboShadowOwnerKind::none);
        REQUIRE(validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(err.empty());
        CHECK(!cap.supported);
        CHECK(cap.reason == ExpertCboShadowReason::unsupported_layout);
    }
    {
        ExpertCboShadowCapability cap;
        std::string err;
        ExpertCboShadowCapabilityInput in = base_capability(ExpertCboShadowOwnerKind::unknown);
        REQUIRE(validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(!cap.supported && cap.reason == ExpertCboShadowReason::unsupported_layout);
    }
    for (int which = 0; which < 2; ++which) {
        ExpertCboShadowCapability cap;
        std::string err;
        ExpertCboShadowCapabilityInput in = base_capability();
        if (which == 0) in.safe_point_observation = false;
        else in.residency_read_access = false;
        REQUIRE(validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(err.empty());
        CHECK(!cap.supported && cap.reason == ExpertCboShadowReason::insufficient_stats);
    }
}

static void capability_malformed_failures() {
    const std::string bad_tokens[] = {"", "bad token", "bad/token", "bad\"token",
                                      "bad\ntoken", std::string(129, 'a')};
    for (const std::string& bad : bad_tokens) {
        for (int field = 0; field < 4; ++field) {
            ExpertCboShadowCapabilityInput in = base_capability();
            if (field == 0) in.model_id = bad;
            if (field == 1) in.pack_sha256 = bad;
            if (field == 2) in.engine_commit = bad;
            if (field == 3) in.topology_hash = bad;
            ExpertCboShadowCapability cap = sentinel_capability();
            std::string err;
            CHECK(!validate_expert_cbo_shadow_capability(in, cap, err));
            CHECK(!err.empty());
            CHECK(!cap.supported && cap.model_id.empty() && cap.supported_phases.empty());
        }
    }
    {
        ExpertCboShadowCapabilityInput in = base_capability();
        in.owner_kind = static_cast<ExpertCboShadowOwnerKind>(99);
        ExpertCboShadowCapability cap = sentinel_capability();
        std::string err;
        CHECK(!validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(!err.empty() && !cap.supported);
    }
    {
        ExpertCboShadowCapabilityInput in = base_capability();
        in.supported_phases.clear();
        ExpertCboShadowCapability cap = sentinel_capability();
        std::string err;
        CHECK(!validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(!err.empty() && !cap.supported);
    }
    {
        ExpertCboShadowCapabilityInput in = base_capability();
        in.supported_phases = {ExpertPhase::decode, ExpertPhase::decode};
        ExpertCboShadowCapability cap = sentinel_capability();
        std::string err;
        CHECK(!validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(!err.empty() && !cap.supported);
    }
    {
        ExpertCboShadowCapabilityInput in = base_capability();
        in.supported_phases = {static_cast<ExpertPhase>(99)};
        ExpertCboShadowCapability cap = sentinel_capability();
        std::string err;
        CHECK(!validate_expert_cbo_shadow_capability(in, cap, err));
        CHECK(!err.empty() && !cap.supported);
    }
    // Recovery after failure clears error and repopulates output.
    ExpertCboShadowCapability cap;
    std::string err = "old";
    REQUIRE(validate_expert_cbo_shadow_capability(base_capability(), cap, err));
    CHECK(err.empty() && cap.supported && cap.model_id == "model-synth-1");
}

static void config_valid_modes_and_budget() {
    {
        ExpertCboShadowValidatedConfig out = sentinel_validated();
        std::string err = "stale";
        ExpertCboShadowConfig off = base_config(ExpertCboShadowMode::off);
        off.available_stats_bytes = 0;
        off.stats_capacity_rows = 0;
        REQUIRE(validate_expert_cbo_shadow_config(off, out, err));
        CHECK(err.empty());
        CHECK(!out.enabled);
        CHECK(out.mode == ExpertCboShadowMode::off);
        CHECK(out.effective_stats_budget_bytes == 0);
        CHECK(out.minimum_stats_budget_bytes == 0);
    }
    for (const auto mode : {ExpertCboShadowMode::minimal, ExpertCboShadowMode::summary,
                            ExpertCboShadowMode::trace}) {
        ExpertCboShadowValidatedConfig out = sentinel_validated();
        std::string err;
        REQUIRE(validate_expert_cbo_shadow_config(base_config(mode), out, err));
        CHECK(err.empty());
        CHECK(out.enabled && out.mode == mode);
        CHECK(out.effective_stats_budget_bytes == (uint64_t{64} << 20));
        CHECK(out.minimum_stats_budget_bytes > 0);
        CHECK(out.config.mode == mode);
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.max_stats_bytes = uint64_t{32} << 20;
        ExpertCboShadowValidatedConfig out;
        std::string err;
        REQUIRE(validate_expert_cbo_shadow_config(cfg, out, err));
        CHECK(out.effective_stats_budget_bytes == (uint64_t{32} << 20));
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.max_stats_bytes = cfg.available_stats_bytes;
        ExpertCboShadowValidatedConfig out;
        std::string err;
        REQUIRE(validate_expert_cbo_shadow_config(cfg, out, err));
        CHECK(out.effective_stats_budget_bytes == cfg.available_stats_bytes);
    }
    {
        const uint64_t table = 16 * sizeof(ExpertStats) + 8 * sizeof(ExpertRoundStats);
        const uint64_t minimum = 2 * table + 8 * 4096;
        ExpertCboShadowConfig cfg = base_config();
        cfg.available_stats_bytes = minimum;
        ExpertCboShadowValidatedConfig out;
        std::string err;
        REQUIRE(validate_expert_cbo_shadow_config(cfg, out, err));
        CHECK(out.minimum_stats_budget_bytes == minimum);
        CHECK(out.effective_stats_budget_bytes == minimum);
        cfg.available_stats_bytes = minimum - 1;
        out = sentinel_validated();
        err.clear();
        CHECK(!validate_expert_cbo_shadow_config(cfg, out, err));
        CHECK(!err.empty() && !out.enabled && out.effective_stats_budget_bytes == 0);
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.plan.policy = ExpertPlanPolicy::legacy_lru;
        cfg.plan.time_fast_weight = 0.0;
        cfg.plan.time_slow_weight = 0.0;
        cfg.plan.rounds_fast_weight = 0.0;
        cfg.plan.rounds_slow_weight = 0.0;
        ExpertCboShadowValidatedConfig out;
        std::string err;
        CHECK(validate_expert_cbo_shadow_config(cfg, out, err));
        cfg.plan.policy = ExpertPlanPolicy::decayed_heat;
        out = sentinel_validated();
        err.clear();
        CHECK(!validate_expert_cbo_shadow_config(cfg, out, err));
        CHECK(!err.empty() && !out.enabled);
    }
}

static void config_malformed_failures() {
    auto expect_fail = [](const ExpertCboShadowConfig& cfg) {
        ExpertCboShadowValidatedConfig out = sentinel_validated();
        std::string err;
        const bool ok = validate_expert_cbo_shadow_config(cfg, out, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(!out.enabled && out.effective_stats_budget_bytes == 0 &&
              out.minimum_stats_budget_bytes == 0 && out.config.config_version.empty());
    };
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.config_version = "wrong";
        expect_fail(cfg);
        cfg.config_version.clear();
        expect_fail(cfg);
        cfg.config_version = cbo08_shadow_config_schema_version();
        cfg.mode = static_cast<ExpertCboShadowMode>(99);
        expect_fail(cfg);
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.available_stats_bytes = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.max_stats_bytes = cfg.available_stats_bytes + 1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.max_stats_bytes = 1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.stats_capacity_rows = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.stats_capacity_rounds = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.max_records = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.max_record_bytes = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.stats_capacity_rows = std::numeric_limits<uint64_t>::max();
        expect_fail(cfg);
        cfg = base_config();
        cfg.max_records = std::numeric_limits<uint64_t>::max();
        cfg.max_record_bytes = 2;
        expect_fail(cfg);
    }
    for (int field = 0; field < 4; ++field) {
        ExpertCboShadowConfig cfg = base_config();
        if (field == 0) cfg.heat.time_fast_half_life_ns = 0;
        if (field == 1) cfg.heat.time_slow_half_life_ns = 0;
        if (field == 2) cfg.heat.round_fast_half_life = 0;
        if (field == 3) cfg.heat.round_slow_half_life = 0;
        expect_fail(cfg);
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.demand.fast_time_weight = 0;
        cfg.demand.slow_time_weight = 0;
        cfg.demand.fast_rounds_weight = 0;
        cfg.demand.slow_rounds_weight = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.slow_time_weight = -1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.fast_time_weight = std::numeric_limits<double>::quiet_NaN();
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.fast_time_weight = 1e308;
        cfg.demand.slow_time_weight = 1e308;
        cfg.demand.fast_rounds_weight = 1e308;
        cfg.demand.slow_rounds_weight = 1e308;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.layer_prior_rows_per_round = -1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.prior_strength = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.prior_strength = std::numeric_limits<double>::infinity();
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.forecast_horizon_rounds = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.cold_per_request_probability = -0.1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.cold_per_request_probability = 1.1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.cold_per_request_probability = std::numeric_limits<double>::quiet_NaN();
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.min_confidence = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.demand.min_confidence = 1.1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.estimator.min_confidence = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.estimator.min_confidence = 1.1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.estimator.min_confidence = std::numeric_limits<double>::quiet_NaN();
        expect_fail(cfg);
    }
    {
        ExpertCboShadowConfig cfg = base_config();
        cfg.plan.policy = static_cast<ExpertPlanPolicy>(99);
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.capacity_bytes = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.shortlist_limit = 0;
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.shortlist_limit = kExpertPlanMaxShortlist + 1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.admit_hysteresis_ns = -1;
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.evict_hysteresis_ns = std::numeric_limits<double>::quiet_NaN();
        expect_fail(cfg);
        cfg = base_config();
        cfg.plan.time_fast_weight = -1;
        expect_fail(cfg);
    }
    // Recovery after failures.
    ExpertCboShadowValidatedConfig out;
    std::string err = "old";
    REQUIRE(validate_expert_cbo_shadow_config(base_config(), out, err));
    CHECK(err.empty() && out.enabled);
}

static void minimal_record_and_canonical_json() {
    const ExpertCboShadowEvaluationInput input = base_input();
    ExpertCboShadowRecord record;
    std::string err = "stale";
    REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
    CHECK(err.empty());
    CHECK(record.status == ExpertCboShadowStatus::ok);
    CHECK(record.reason == ExpertCboShadowReason::accept);
    CHECK(record.estimate_reason == CostReason::accept);
    CHECK(record.plan_reason == ExpertPlanReason::accept);
    CHECK(record.owner_kind == ExpertCboShadowOwnerKind::expert_tier);
    CHECK(record.mode == ExpertCboShadowMode::summary);
    CHECK(record.has_estimate_fields);
    CHECK(record.plan_policy == ExpertPlanPolicy::legacy_lru);
    CHECK(record.plan_changed);
    CHECK(record.predicted_critical_path_ns == 1234.5);
    CHECK(record.predicted_net_gain_ns == 250000.0);
    CHECK(record.predicted_transfer_bytes == 4096.0);
    CHECK(record.predicted_admitted_bytes == 8192);
    CHECK(record.predicted_evicted_bytes == 1024);
    CHECK(record.confidence == 0.75);
    CHECK(!record.low_confidence_fallback);
    CHECK(!record.stats_degraded);
    CHECK(!record.observed_critical_path_ns.has_value());
    CHECK(!record.prediction_error_ns.has_value());
    CHECK(!record.relative_defined.has_value());
    CHECK(!record.relative_error.has_value());

    std::string out;
    err = "stale";
    REQUIRE(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, out, err));
    CHECK(err.empty());
    CHECK(out ==
          "{\"schema\":\"cbo08-shadow-explain-v1\",\"mode\":\"summary\","
          "\"execution_state\":\"shadow_only\",\"status\":\"ok\","
          "\"reason_code\":\"accept\",\"estimate_reason\":\"accept\","
          "\"plan_reason\":\"accept\",\"run_id\":\"run-synth-1\","
          "\"model_id\":\"model-synth-1\",\"pack_sha256\":\"pack-abc123\","
          "\"engine_commit\":\"engine-abc123\",\"topology_hash\":\"topo-abc123\","
          "\"owner_kind\":\"expert_tier\",\"record_seq\":7,"
          "\"stats_generation\":3,\"stats_epoch\":0,\"budget_generation\":4,"
          "\"placement_generation\":5,\"phase\":\"decode\","
          "\"stats_budget_bytes\":67108864,\"stats_allocated_bytes\":1024,"
          "\"stats_overflow_count\":0,\"stats_degraded\":false,"
          "\"plan_policy\":\"legacy_lru\",\"plan_changed\":true,"
          "\"predicted_critical_path_ns\":1234.5,\"predicted_net_gain_ns\":250000,"
          "\"predicted_transfer_bytes\":4096,\"predicted_admitted_bytes\":8192,"
          "\"predicted_evicted_bytes\":1024,\"confidence\":0.75,"
          "\"low_confidence_fallback\":false,\"emitted_tokens\":4321}");
    CHECK(!contains(out, "\n"));
    CHECK(out.front() == '{' && out.back() == '}');
    CHECK(out.find(":nan") == std::string::npos);
    CHECK(out.find(":inf") == std::string::npos);
    CHECK(out.find(":null") == std::string::npos);

    // Convenience renderer produces identical bytes; validation accepts record.
    std::string direct;
    REQUIRE(render_input(input, direct, err));
    CHECK(err.empty() && direct == out);
    CHECK(validate_expert_cbo_shadow_record(record, err));
    CHECK(err.empty());
}

static void record_modes_and_optional_fields() {
    for (const auto mode : {ExpertCboShadowMode::minimal, ExpertCboShadowMode::summary,
                            ExpertCboShadowMode::trace}) {
        ExpertCboShadowEvaluationInput input = base_input();
        input.config.mode = mode;
        std::string out;
        std::string err;
        REQUIRE(render_input(input, out, err));
        CHECK(err.empty());
        CHECK(contains(out, std::string("\"mode\":\"") + cbo08_shadow_mode_token(mode) + "\""));
        CHECK(contains(out, "\"execution_state\":\"shadow_only\""));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.emitted_tokens.reset();
        std::string out;
        std::string err;
        REQUIRE(render_input(input, out, err));
        CHECK(!contains(out, "emitted_tokens"));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.emitted_tokens = 0;
        std::string out;
        std::string err;
        REQUIRE(render_input(input, out, err));
        CHECK(contains(out, "\"emitted_tokens\":0"));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.run_id = "run.with:dots-dash_1";
        input.capability.model_id = "model.v2:tag";
        std::string out;
        std::string err;
        REQUIRE(render_input(input, out, err));
        CHECK(contains(out, "\"run_id\":\"run.with:dots-dash_1\""));
        CHECK(contains(out, "\"model_id\":\"model.v2:tag\""));
    }
}

static void unavailable_matrix() {
    auto expect_unavailable = [](const ExpertCboShadowEvaluationInput& input,
                                 ExpertCboShadowReason expected_reason,
                                 const std::string& expected_status_fragment,
                                 bool expected_degraded) {
        ExpertCboShadowRecord record;
        std::string err = "stale";
        const bool ok = evaluate_expert_cbo_shadow_record(input, record, err);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(record.status == ExpertCboShadowStatus::unavailable);
        CHECK(record.reason == expected_reason);
        CHECK(!record.has_estimate_fields);
        CHECK(record.stats_degraded == expected_degraded);
        CHECK(record.stats_degraded ==
              (record.stats_overflow_count > 0 ||
               record.stats_allocated_bytes > record.stats_budget_bytes));
        std::string out;
        err = "stale";
        if (ok) {
            CHECK(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, out, err));
            CHECK(err.empty());
            CHECK(contains(out, "\"status\":\"unavailable\""));
            CHECK(contains(out, expected_status_fragment));
            CHECK(contains(out, std::string("\"reason_code\":\"") +
                                     cbo08_shadow_reason_token(expected_reason) + "\""));
            CHECK(!contains(out, "plan_policy"));
            CHECK(!contains(out, "plan_changed"));
            CHECK(!contains(out, "predicted_critical_path_ns"));
            CHECK(!contains(out, "predicted_net_gain_ns"));
            CHECK(!contains(out, "predicted_transfer_bytes"));
            CHECK(!contains(out, "predicted_admitted_bytes"));
            CHECK(!contains(out, "predicted_evicted_bytes"));
            CHECK(!contains(out, "low_confidence_fallback"));
            CHECK(!contains(out, "\"confidence\""));
            CHECK(!contains(out, "observed_critical_path_ns"));
            CHECK(!contains(out, "prediction_error_ns"));
            CHECK(!contains(out, "relative_defined"));
        }
    };
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.capability = base_capability(ExpertCboShadowOwnerKind::none);
        expect_unavailable(input, ExpertCboShadowReason::unsupported_layout,
                           "\"owner_kind\":\"none\"", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.capability.owner_kind = ExpertCboShadowOwnerKind::unknown;
        expect_unavailable(input, ExpertCboShadowReason::unsupported_layout,
                           "\"owner_kind\":\"unknown\"", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.capability.safe_point_observation = false;
        expect_unavailable(input, ExpertCboShadowReason::insufficient_stats, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.capability.supported_phases = {ExpertPhase::prefill};
        expect_unavailable(input, ExpertCboShadowReason::unsupported_layout,
                           "\"phase\":\"decode\"", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.stats_allocated_bytes = (uint64_t{64} << 20) + 1;
        expect_unavailable(input, ExpertCboShadowReason::budget,
                           "\"stats_degraded\":true", true);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.stats_overflow_count = 1;
        expect_unavailable(input, ExpertCboShadowReason::insufficient_stats,
                           "\"stats_degraded\":true", true);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.expected_stats_generation = 99;
        input.estimate_reason = CostReason::accept;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation,
                           "\"reason_code\":\"stale_generation\"", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.stats_generation = 0;
        input.expected_stats_generation = 0;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.expected_stats_epoch = 9;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.expected_budget_generation = 99;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.expected_placement_generation = 99;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.placement_generation = 0;
        input.expected_placement_generation = 0;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    // Deterministic precedence: capability > phase > budget > overflow > stale.
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.capability = base_capability(ExpertCboShadowOwnerKind::none);
        input.stats_allocated_bytes = input.config.available_stats_bytes + 1;
        input.expected_placement_generation = 99;
        expect_unavailable(input, ExpertCboShadowReason::unsupported_layout, "", true);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.stats_allocated_bytes = input.config.available_stats_bytes + 1;
        input.stats_overflow_count = 2;
        input.expected_placement_generation = 99;
        expect_unavailable(input, ExpertCboShadowReason::budget, "", true);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.stats_overflow_count = 2;
        input.expected_placement_generation = 99;
        expect_unavailable(input, ExpertCboShadowReason::insufficient_stats, "", true);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.expected_placement_generation = 99;
        input.route_estimate.reset();
        input.round_estimate.reset();
        input.estimate_reason = CostReason::insufficient_stats;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    // Missing estimate maps accepted CostReason; missing plan maps accepted
    // unavailable ExpertPlanReason.
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.route_estimate.reset();
        input.round_estimate.reset();
        input.estimate_reason = CostReason::insufficient_stats;
        expect_unavailable(input, ExpertCboShadowReason::insufficient_stats, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.route_estimate.reset();
        input.round_estimate.reset();
        input.estimate_reason = CostReason::not_requested;
        expect_unavailable(input, ExpertCboShadowReason::not_requested, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.route_estimate.reset();
        input.round_estimate.reset();
        input.estimate_reason = CostReason::peer_unavailable;
        expect_unavailable(input, ExpertCboShadowReason::peer_unavailable, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.plan.reset();
        input.plan_reason = ExpertPlanReason::budget;
        expect_unavailable(input, ExpertCboShadowReason::budget, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.plan.reset();
        input.plan_reason = ExpertPlanReason::stale_generation;
        expect_unavailable(input, ExpertCboShadowReason::stale_generation, "", false);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.plan.reset();
        input.plan_reason = ExpertPlanReason::insufficient_stats;
        expect_unavailable(input, ExpertCboShadowReason::insufficient_stats, "", false);
    }
}

static void analyze_prediction_error() {
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.observed_critical_path_ns = 1000.0;
        ExpertCboShadowRecord record;
        std::string err;
        REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(err.empty());
        REQUIRE(record.observed_critical_path_ns.has_value());
        REQUIRE(record.prediction_error_ns.has_value());
        REQUIRE(record.relative_defined.has_value());
        REQUIRE(record.relative_error.has_value());
        CHECK(*record.observed_critical_path_ns == 1000.0);
        CHECK(*record.prediction_error_ns == 234.5);
        CHECK(*record.relative_defined);
        CHECK(*record.relative_error == 0.2345);
        std::string out;
        REQUIRE(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, out, err));
        CHECK(contains(out, "\"observed_critical_path_ns\":1000,"
                            "\"prediction_error_ns\":234.5,"
                            "\"relative_defined\":true,\"relative_error\":0.2345}"));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.observed_critical_path_ns = 0.0;
        ExpertCboShadowRecord record;
        std::string err;
        REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(record.observed_critical_path_ns.has_value() &&
              *record.observed_critical_path_ns == 0.0);
        CHECK(record.prediction_error_ns.has_value() &&
              *record.prediction_error_ns == 1234.5);
        CHECK(record.relative_defined.has_value() && !*record.relative_defined);
        CHECK(!record.relative_error.has_value());
        std::string out;
        REQUIRE(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, out, err));
        CHECK(contains(out, "\"observed_critical_path_ns\":0,"
                            "\"prediction_error_ns\":1234.5,"
                            "\"relative_defined\":false}"));
        CHECK(!contains(out, "relative_error"));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.observed_critical_path_ns = 1234.5;
        std::string out;
        std::string err;
        REQUIRE(render_input(input, out, err));
        CHECK(contains(out, "\"prediction_error_ns\":0,"));
        CHECK(contains(out, "\"relative_defined\":true,\"relative_error\":0}"));
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.route_estimate->low_confidence_fallback = true;
        input.route_estimate->reason = CostReason::insufficient_stats;
        input.round_estimate->reason = CostReason::insufficient_stats;
        input.estimate_reason = CostReason::insufficient_stats;
        ExpertCboShadowRecord record;
        std::string err;
        REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(record.status == ExpertCboShadowStatus::ok);
        CHECK(record.low_confidence_fallback);
        CHECK(record.estimate_reason == CostReason::insufficient_stats);
        CHECK(record.reason == ExpertCboShadowReason::accept);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.round_estimate->reason = CostReason::insufficient_stats;
        input.estimate_reason = CostReason::insufficient_stats;
        ExpertCboShadowRecord record;
        std::string err;
        REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(record.status == ExpertCboShadowStatus::ok);
        CHECK(record.low_confidence_fallback);
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.plan->reason = ExpertPlanReason::no_gain;
        input.plan_reason = ExpertPlanReason::no_gain;
        input.plan->changed = false;
        input.plan->resulting_resident_bytes = input.plan->current_resident_bytes;
        input.plan->admitted_bytes = 0;
        input.plan->evicted_bytes = 0;
        input.plan->planned_value_ns = input.plan->baseline_value_ns;
        input.plan->migration_cost_ns = 0.0;
        input.plan->net_gain_ns = 0.0;
        input.plan->admitted_count = 0;
        input.plan->evicted_count = 0;
        input.plan->admits.clear();
        input.plan->evicts.clear();
        input.plan->shortlist[0].reason = ExpertPlanReason::no_gain;
        ExpertCboShadowRecord record;
        std::string err;
        REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(record.status == ExpertCboShadowStatus::ok);
        CHECK(record.reason == ExpertCboShadowReason::no_gain);
        CHECK(!record.plan_changed);
        std::string out;
        REQUIRE(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, out, err));
        CHECK(contains(out, "\"reason_code\":\"no_gain\""));
    }
    {
        const double bad_values[] = {-1.0, std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity()};
        for (const double bad : bad_values) {
            ExpertCboShadowEvaluationInput input = base_input();
            input.observed_critical_path_ns = bad;
            ExpertCboShadowRecord record = sentinel_record();
            std::string err;
            CHECK(!evaluate_expert_cbo_shadow_record(input, record, err));
            CHECK(!err.empty() && record.run_id.empty());
        }
    }
    {
        ExpertCboShadowEvaluationInput input = base_input();
        input.plan.reset();
        input.plan_reason = ExpertPlanReason::budget;
        input.observed_critical_path_ns = 1000.0;
        ExpertCboShadowRecord record = sentinel_record();
        std::string err;
        CHECK(!evaluate_expert_cbo_shadow_record(input, record, err));
        CHECK(!err.empty() && record.run_id.empty());
    }
}

static void max_bytes_and_output_reset() {
    ExpertCboShadowRecord record;
    std::string err;
    ExpertCboShadowEvaluationInput input = base_input();
    REQUIRE(evaluate_expert_cbo_shadow_record(input, record, err));
    std::string full;
    REQUIRE(render_expert_cbo_shadow_record_json(record, size_t{1} << 20, full, err));
    REQUIRE(render_expert_cbo_shadow_record_json(record, full.size(), full, err));
    const std::string expected = full;
    std::string out = "stale";
    CHECK(!render_expert_cbo_shadow_record_json(record, full.size() - 1, out, err));
    CHECK(out.empty() && !err.empty() && contains(err, "max_bytes"));
    err.clear();
    out = "stale";
    CHECK(!render_expert_cbo_shadow_record_json(record, 0, out, err));
    CHECK(out.empty() && !err.empty());
    err.clear();
    out = "stale";
    REQUIRE(render_expert_cbo_shadow_record_json(record, full.size(), out, err));
    CHECK(err.empty() && out == expected);
    // Convenience renderer also clears on evaluation failure.
    ExpertCboShadowEvaluationInput bad = base_input();
    bad.record_seq = 0;
    out = "stale";
    err.clear();
    CHECK(!render_input(bad, out, err));
    CHECK(out.empty() && !err.empty());
}

static void record_tamper_validation() {
    ExpertCboShadowRecord good;
    std::string err;
    ExpertCboShadowEvaluationInput input = base_input();
    REQUIRE(evaluate_expert_cbo_shadow_record(input, good, err));
    CHECK(validate_expert_cbo_shadow_record(good, err));
    auto reject = [](const ExpertCboShadowRecord& record) {
        std::string error;
        CHECK(!validate_expert_cbo_shadow_record(record, error));
        CHECK(!error.empty());
        std::string out = "stale";
        error.clear();
        CHECK(!render_expert_cbo_shadow_record_json(record, 4096, out, error));
        CHECK(out.empty() && !error.empty());
    };
    {
        auto r = good;
        r.mode = ExpertCboShadowMode::off;
        reject(r);
        r = good;
        r.mode = static_cast<ExpertCboShadowMode>(99);
        reject(r);
        r = good;
        r.owner_kind = static_cast<ExpertCboShadowOwnerKind>(99);
        reject(r);
        r = good;
        r.status = static_cast<ExpertCboShadowStatus>(99);
        reject(r);
        r = good;
        r.reason = static_cast<ExpertCboShadowReason>(99);
        reject(r);
        r = good;
        r.reason = ExpertCboShadowReason::no_gain;
        reject(r);
        r = good;
        r.estimate_reason = CostReason::peer_unavailable;
        reject(r);
        r = good;
        r.plan_reason = static_cast<ExpertPlanReason>(99);
        reject(r);
        r = good;
        r.run_id = "bad token";
        reject(r);
        r = good;
        r.model_id.clear();
        reject(r);
        r = good;
        r.pack_sha256 = "bad/path";
        reject(r);
        r = good;
        r.engine_commit = std::string(129, 'a');
        reject(r);
        r = good;
        r.topology_hash = "bad\"quote";
        reject(r);
        r = good;
        r.record_seq = 0;
        reject(r);
        r = good;
        r.phase = static_cast<ExpertPhase>(99);
        reject(r);
        r = good;
        r.stats_budget_bytes = 0;
        reject(r);
        r = good;
        r.stats_generation = 0;
        reject(r);
        r = good;
        r.budget_generation = 0;
        reject(r);
        r = good;
        r.placement_generation = 0;
        reject(r);
        r = good;
        r.stats_degraded = true;
        reject(r);
        r = good;
        r.has_estimate_fields = false;
        reject(r);
        r = good;
        r.plan_policy = static_cast<ExpertPlanPolicy>(99);
        reject(r);
        r = good;
        r.plan_changed = false;
        reject(r);
        r = good;
        r.predicted_admitted_bytes = 0;
        reject(r);
        r = good;
        r.reason = ExpertCboShadowReason::no_gain;
        r.plan_reason = ExpertPlanReason::no_gain;
        r.plan_changed = false;
        r.predicted_admitted_bytes = 0;
        reject(r);
        r = good;
        r.predicted_critical_path_ns = -1;
        reject(r);
        r = good;
        r.predicted_critical_path_ns = std::numeric_limits<double>::quiet_NaN();
        reject(r);
        r = good;
        r.predicted_net_gain_ns = std::numeric_limits<double>::infinity();
        reject(r);
        r = good;
        r.predicted_transfer_bytes = -0.5;
        reject(r);
        r = good;
        r.confidence = 1.01;
        reject(r);
        r = good;
        r.confidence = -0.1;
        reject(r);
        r = good;
        r.observed_critical_path_ns = 100.0;
        reject(r);
        r = good;
        r.prediction_error_ns = 12.0;
        reject(r);
        r = good;
        r.relative_defined = true;
        reject(r);
        r = good;
        r.relative_error = 0.1;
        reject(r);
    }
    {
        ExpertCboShadowEvaluationInput bad = base_input();
        bad.observed_critical_path_ns = 1000.0;
        ExpertCboShadowRecord r;
        REQUIRE(evaluate_expert_cbo_shadow_record(bad, r, err));
        auto x = r;
        x.relative_error.reset();
        reject(x);
        x = r;
        *x.relative_defined = false;
        x.relative_error.reset();
        reject(x);
        x = r;
        *x.prediction_error_ns += 1.0;
        reject(x);
        x = r;
        *x.relative_error += 0.1;
        reject(x);
        x = r;
        *x.relative_error = -0.5;
        reject(x);
        x = r;
        *x.prediction_error_ns = std::numeric_limits<double>::quiet_NaN();
        reject(x);
        x = r;
        x.observed_critical_path_ns.reset();
        reject(x);
        x = r;
        x.prediction_error_ns.reset();
        reject(x);
    }
    {
        ExpertCboShadowEvaluationInput bad = base_input();
        bad.observed_critical_path_ns = 0.0;
        ExpertCboShadowRecord r;
        REQUIRE(evaluate_expert_cbo_shadow_record(bad, r, err));
        auto x = r;
        *x.relative_defined = true;
        x.relative_error = 0.0;
        reject(x);
    }
    {
        ExpertCboShadowEvaluationInput low = base_input();
        low.route_estimate->reason = CostReason::insufficient_stats;
        low.round_estimate->reason = CostReason::insufficient_stats;
        low.estimate_reason = CostReason::insufficient_stats;
        ExpertCboShadowRecord r;
        REQUIRE(evaluate_expert_cbo_shadow_record(low, r, err));
        auto x = r;
        x.low_confidence_fallback = false;
        reject(x);
    }
    {
        ExpertCboShadowEvaluationInput bad = base_input();
        bad.capability = base_capability(ExpertCboShadowOwnerKind::none);
        ExpertCboShadowRecord r;
        REQUIRE(evaluate_expert_cbo_shadow_record(bad, r, err));
        CHECK(validate_expert_cbo_shadow_record(r, err));
        auto x = r;
        x.reason = ExpertCboShadowReason::accept;
        reject(x);
        x = r;
        x.has_estimate_fields = true;
        reject(x);
        x = r;
        x.predicted_critical_path_ns = 1.0;
        reject(x);
        x = r;
        x.plan_changed = true;
        reject(x);
        x = r;
        x.confidence = 0.5;
        reject(x);
        x = r;
        x.observed_critical_path_ns = 10.0;
        reject(x);
        x = r;
        x.prediction_error_ns = 1.0;
        reject(x);
        x = r;
        x.relative_defined = false;
        reject(x);
        x = r;
        x.relative_error = 0.2;
        reject(x);
    }
}

static void determinism_and_recovery() {
    ExpertCboShadowEvaluationInput input = base_input();
    input.observed_critical_path_ns = 1500.0;
    std::string out1, out2, err;
    REQUIRE(render_input(input, out1, err));
    CHECK(err.empty());
    REQUIRE(render_input(input, out2, err));
    CHECK(err.empty());
    CHECK(out1 == out2);
    ExpertCboShadowRecord r1, r2;
    REQUIRE(evaluate_expert_cbo_shadow_record(input, r1, err));
    REQUIRE(evaluate_expert_cbo_shadow_record(input, r2, err));
    std::string j1, j2;
    REQUIRE(render_expert_cbo_shadow_record_json(r1, size_t{1} << 20, j1, err));
    REQUIRE(render_expert_cbo_shadow_record_json(r2, size_t{1} << 20, j2, err));
    CHECK(j1 == j2 && j1 == out1);

    // Malformed evaluation failures clear output and recover cleanly.
    auto expect_eval_fail = [](const ExpertCboShadowEvaluationInput& bad) {
        ExpertCboShadowRecord record = sentinel_record();
        std::string error = "stale";
        const bool ok = evaluate_expert_cbo_shadow_record(bad, record, error);
        CHECK(!ok);
        CHECK(!error.empty());
        CHECK(record.run_id.empty() && record.mode == ExpertCboShadowMode::off);
    };
    {
        ExpertCboShadowEvaluationInput bad = base_input();
        bad.config.mode = ExpertCboShadowMode::off;
        expect_eval_fail(bad);
        bad = base_input();
        bad.run_id = "bad token";
        expect_eval_fail(bad);
        bad = base_input();
        bad.record_seq = 0;
        expect_eval_fail(bad);
        bad = base_input();
        bad.phase = static_cast<ExpertPhase>(99);
        expect_eval_fail(bad);
        bad = base_input();
        bad.estimate_reason = static_cast<CostReason>(99);
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan_reason = static_cast<ExpertPlanReason>(99);
        expect_eval_fail(bad);
        bad = base_input();
        bad.route_estimate.reset();
        bad.round_estimate.reset();
        bad.estimate_reason = CostReason::accept;
        expect_eval_fail(bad);
        bad = base_input();
        bad.route_estimate.reset();
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate.reset();
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan.reset();
        bad.plan_reason = ExpertPlanReason::legacy;
        expect_eval_fail(bad);
        bad = base_input();
        bad.route_estimate->valid = false;
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate->valid = false;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->valid = false;
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate->reason = CostReason::insufficient_stats;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->reason = ExpertPlanReason::budget;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->stats_generation = 99;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->budget_generation = 99;
        expect_eval_fail(bad);
        bad = base_input();
        bad.route_estimate->confidence = 1.5;
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate->critical_path_ns = -1;
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate->route_count = 0;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->net_gain_ns = std::numeric_limits<double>::quiet_NaN();
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->policy = ExpertPlanPolicy::static_profile;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->admitted_count = 0;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->admitted_bytes = 1;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->resulting_resident_bytes = 0;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->changed = false;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->baseline_value_ns = std::numeric_limits<double>::quiet_NaN();
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->net_gain_ns = 1.0;
        expect_eval_fail(bad);
        bad = base_input();
        bad.plan->shortlist.clear();
        expect_eval_fail(bad);
        bad = base_input();
        bad.round_estimate->reason = CostReason::insufficient_stats;
        bad.estimate_reason = CostReason::insufficient_stats;
        bad.plan.reset();
        bad.plan_reason = ExpertPlanReason::budget;
        bad.observed_critical_path_ns = 1000.0;
        expect_eval_fail(bad);
    }
    ExpertCboShadowRecord recovered;
    err = "old";
    REQUIRE(evaluate_expert_cbo_shadow_record(base_input(), recovered, err));
    CHECK(err.empty() && recovered.status == ExpertCboShadowStatus::ok);
}

int main() {
    schema_and_tokens();
    reason_and_policy_tokens();
    capability_valid_and_unsupported();
    capability_malformed_failures();
    config_valid_modes_and_budget();
    config_malformed_failures();
    minimal_record_and_canonical_json();
    record_modes_and_optional_fields();
    unavailable_matrix();
    analyze_prediction_error();
    max_bytes_and_output_reset();
    record_tamper_validation();
    determinism_and_recovery();
    std::printf("cbo08_shadow_contract_test: %d groups, %d failed checks\n", g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
