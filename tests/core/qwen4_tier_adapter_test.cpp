// tests/core/qwen4_tier_adapter_test.cpp - host-only checks for the Qwen4 tier adapter.
#include "basalt/core/qwen4_tier_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

static Qwen4DeviceView make_device(const char* id, int32_t base_slot) {
    Qwen4DeviceView d;
    d.device_id = id;
    d.residency = {base_slot, kQwen4NotResident, base_slot + 2,
                   kQwen4NotResident, base_slot + 4, kQwen4NotResident};
    d.alloc_bytes = {100, 200, 300, 400, 500, 600};
    return d;
}

static Qwen4TierViewInput base_view() {
    Qwen4TierViewInput v;
    v.layers = 2;
    v.experts = 3;
    v.adapt_decay = 0.85;
    v.peer_adapt_decay_given = false;
    v.peer_adapt_decay = -1.0;  // sentinel ignored when the flag is absent
    v.model_id = "model-hash-test";
    v.layout_id = "layout-test-1";
    v.stats_epoch = 7;
    v.placement_generation = 11;
    v.usage_generation = 13;
    v.stats_generation = 17;
    v.budget_generation = 19;
    v.usage = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    v.main = make_device("GPU-aaaa-uuid", 0);
    v.peers.push_back(make_device("GPU-bbbb-uuid", 10));
    v.peers.push_back(make_device("GPU-cccc-uuid", 20));
    return v;
}

static ExpertPlanConfig base_plan_config(ExpertPlanPolicy policy = ExpertPlanPolicy::no_op) {
    ExpertPlanConfig c;
    c.policy = policy;
    c.capacity_bytes = 4096;
    c.shortlist_limit = 8;
    c.max_admissions = 4;
    c.max_migration_bytes = 2048;
    c.admit_hysteresis_ns = 5.0;
    c.evict_hysteresis_ns = 2.0;
    c.link_pressure = false;
    return c;
}

static Qwen4AdapterConfig base_adapter_config() {
    Qwen4AdapterConfig cfg;
    cfg.plan = base_plan_config();
    cfg.device_id = "GPU-aaaa-uuid";
    cfg.replay_fitted_policy = false;
    cfg.expected_stats_generation = 17;
    cfg.expected_budget_generation = 19;
    return cfg;
}

static void set_grid(Qwen4TierViewInput& v, uint32_t layers, uint32_t experts) {
    v.layers = layers;
    v.experts = experts;
    const size_t rows = static_cast<size_t>(layers) * experts;
    v.usage.assign(rows, 1.0f);
    v.peer_usage.clear();
    const auto reset_device = [rows](Qwen4DeviceView& d) {
        d.residency.assign(rows, kQwen4NotResident);
        for (size_t i = 0; i < rows; i += 2) d.residency[i] = static_cast<int32_t>(i);
        d.pinned_mask.clear();
        d.protected_mask.clear();
        d.in_use_mask.clear();
        d.pending_mask.clear();
        d.inflight_mask.clear();
        d.evicting_mask.clear();
        d.xq_mask.clear();
        d.cooldown_mask.clear();
        d.alloc_bytes.assign(rows, 0);
        for (size_t i = 0; i < rows; ++i) d.alloc_bytes[i] = 100 * (i + 1);
        d.profile_rank.clear();
    };
    reset_device(v.main);
    for (Qwen4DeviceView& p : v.peers) reset_device(p);
}

static bool same_rows(const std::vector<Qwen4OwnerRow>& a,
                      const std::vector<Qwen4OwnerRow>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const Qwen4OwnerRow& x = a[i];
        const Qwen4OwnerRow& y = b[i];
        if (x.layer_id != y.layer_id || x.expert_id != y.expert_id ||
            x.device_id != y.device_id || x.tier != y.tier ||
            x.residency_slot != y.residency_slot || x.resident != y.resident ||
            x.pinned != y.pinned || x.protected_hot != y.protected_hot ||
            x.in_use != y.in_use || x.cooldown != y.cooldown ||
            x.alloc_bytes != y.alloc_bytes || x.cost_known != y.cost_known ||
            x.traffic_fresh != y.traffic_fresh) {
            return false;
        }
    }
    return true;
}

static bool same_experts(const std::vector<ExpertPlanExpert>& a,
                         const std::vector<ExpertPlanExpert>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const ExpertPlanExpert& x = a[i];
        const ExpertPlanExpert& y = b[i];
        if (x.layer_id != y.layer_id || x.expert_id != y.expert_id ||
            x.device_id != y.device_id || x.alloc_bytes != y.alloc_bytes ||
            x.resident != y.resident || x.pinned != y.pinned ||
            x.protected_hot != y.protected_hot || x.in_use != y.in_use ||
            x.cooldown != y.cooldown || x.last_used_round != y.last_used_round ||
            x.selected_rounds_total != y.selected_rounds_total ||
            x.static_priority != y.static_priority || x.heat_time_fast != y.heat_time_fast ||
            x.heat_time_slow != y.heat_time_slow ||
            x.heat_rounds_fast != y.heat_rounds_fast ||
            x.heat_rounds_slow != y.heat_rounds_slow || x.benefit_ns != y.benefit_ns ||
            x.migration_cost_ns != y.migration_cost_ns ||
            x.uncertainty_ns != y.uncertainty_ns || x.cost_known != y.cost_known) {
            return false;
        }
    }
    return true;
}

static bool expect_invalid(const Qwen4TierViewInput& v) {
    std::string err;
    const bool ok = validate_qwen4_tier_view(v, err);
    return !ok && !err.empty();
}

static void validation_and_schema() {
    std::string err;
    CHECK(std::string(qwen4_tier_adapter_schema_version()) == "cbo06-qwen4-tier-adapter-v1");
    CHECK(std::string(qwen4_tier_role_code(Qwen4TierRole::main)) == "MAIN");
    CHECK(std::string(qwen4_tier_role_code(Qwen4TierRole::primary_peer)) == "PRIMARY_PEER");
    CHECK(std::string(qwen4_tier_role_code(Qwen4TierRole::deeper_xpeer)) == "DEEPER_XPEER");
    CHECK(std::string(qwen4_tier_role_code(static_cast<Qwen4TierRole>(9))) == "UNKNOWN");

    Qwen4TierViewInput base = base_view();
    err = "sentinel";
    CHECK(validate_qwen4_tier_view(base, err));
    CHECK(err.empty());
    err.clear();

    Qwen4TierViewInput v = base;
    v.layers = 0;
    CHECK(expect_invalid(v));
    v = base;
    v.experts = 0;
    CHECK(expect_invalid(v));
    v = base;
    v.layers = std::numeric_limits<uint32_t>::max();
    v.experts = 1;
    CHECK(expect_invalid(v));

    v = base;
    v.usage.pop_back();
    CHECK(expect_invalid(v));
    v = base;
    v.usage[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(expect_invalid(v));
    v = base;
    v.usage[1] = std::numeric_limits<float>::infinity();
    CHECK(expect_invalid(v));
    v = base;
    v.usage[2] = -1.0f;
    CHECK(expect_invalid(v));
    v = base;
    v.usage[3] = -0.0f;
    CHECK(expect_invalid(v));

    v = base;
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 0.7;
    v.peer_usage = {1.0f, 2.0f, 3.0f};  // wrong shape
    CHECK(expect_invalid(v));
    v = base;
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 0.7;
    v.peer_usage = v.usage;
    v.peer_usage[0] = -1.0f;
    CHECK(expect_invalid(v));
    v = base;
    v.peers.clear();
    v.peer_usage = v.usage;
    CHECK(expect_invalid(v));

    v = base;
    v.adapt_decay = 1.1;
    CHECK(expect_invalid(v));
    v = base;
    v.adapt_decay = -0.1;
    CHECK(expect_invalid(v));
    v = base;
    v.adapt_decay = std::numeric_limits<double>::quiet_NaN();
    CHECK(expect_invalid(v));
    v = base;
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 1.1;
    CHECK(expect_invalid(v));
    v = base;
    v.peer_adapt_decay_given = false;
    v.peer_adapt_decay = -9.0;  // sentinel ignored when flag absent
    CHECK(validate_qwen4_tier_view(v, err));

    v = base;
    v.model_id.clear();
    CHECK(expect_invalid(v));
    v = base;
    v.model_id = "bad/path";
    CHECK(expect_invalid(v));
    v = base;
    v.model_id = "bad token";
    CHECK(expect_invalid(v));
    v = base;
    v.model_id = "bad@token";
    CHECK(expect_invalid(v));
    v = base;
    v.model_id.assign(kQwen4MaxTokenBytes + 1, 'x');
    CHECK(expect_invalid(v));
    v = base;
    v.layout_id = "bad-layout@";
    CHECK(expect_invalid(v));

    v = base;
    v.main.device_id.clear();
    CHECK(expect_invalid(v));
    v = base;
    v.peers[0].device_id = v.main.device_id;
    CHECK(expect_invalid(v));
    v = base;
    v.peers[1].device_id = v.peers[0].device_id;
    CHECK(expect_invalid(v));

    v = base;
    v.main.residency.pop_back();
    CHECK(expect_invalid(v));
    v = base;
    v.main.residency[0] = -2;
    CHECK(expect_invalid(v));
    v = base;
    v.main.residency[2] = v.main.residency[0];
    CHECK(expect_invalid(v));
    v = base;
    v.main.pinned_mask.assign(6, 0);
    v.main.pinned_mask[0] = 2;
    CHECK(expect_invalid(v));
    v = base;
    v.main.pinned_mask.assign(6, 0);
    v.main.pinned_mask[1] = 1;  // absent row
    CHECK(expect_invalid(v));
    v = base;
    v.main.protected_mask.assign(5, 0);
    CHECK(expect_invalid(v));
    v = base;
    v.main.alloc_bytes[0] = 0;
    CHECK(expect_invalid(v));
    v = base;
    v.main.alloc_bytes.pop_back();
    CHECK(expect_invalid(v));
    v = base;
    v.main.profile_rank = {1.0, 2.0, 3.0};
    CHECK(expect_invalid(v));
    v = base;
    v.main.profile_rank.assign(6, 1.0);
    v.main.profile_rank[0] = -1.0;
    CHECK(expect_invalid(v));
    v = base;
    v.main.profile_rank.assign(6, 1.0);
    v.main.profile_rank[0] = std::numeric_limits<double>::infinity();
    CHECK(expect_invalid(v));

    // Attribute early exit: a zero-value run without payload returns.
    Qwen4TierViewInput empty;
    CHECK(expect_invalid(empty));
}

static void peer_decay_invariant() {
    std::string err;
    Qwen4PeerDecayCheck check;
    Qwen4TierViewInput v = base_view();

    // No peer_usage: malformed/foreign peer table unavailable, fallback to usage.
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(err.empty());
    CHECK(check.valid);
    CHECK(!check.peer_usage_present);
    CHECK(!check.peer_traffic_fresh_available);
    CHECK(check.fallback_to_usage);
    CHECK(!check.equality_required);
    CHECK(!check.equality_holds);
    CHECK(check.primary_peer_only);
    CHECK(!check.peer_adapt_decay_given);
    CHECK(check.adapt_decay == 0.85);
    CHECK(check.peer_adapt_decay == 0.85);

    // Flag given + empty peer_usage: explicit fallback; effective factor is given.
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 0.7;
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(check.valid && !check.peer_usage_present && !check.peer_traffic_fresh_available);
    CHECK(check.fallback_to_usage && !check.equality_required && !check.equality_holds);
    CHECK(check.peer_adapt_decay_given && check.peer_adapt_decay == 0.7);
    Qwen4OwnerSnapshot snap;
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(snap.valid && !snap.peer_usage_present && !snap.peer_traffic_fresh_available);
    CHECK(snap.peer_fallback_to_usage && snap.peer_adapt_decay_given);
    CHECK(snap.adapt_decay == 0.85 && snap.peer_adapt_decay == 0.7);
    for (const Qwen4OwnerRow& row : snap.rows) {
        if (row.tier == Qwen4TierRole::primary_peer) {
            CHECK(row.device_id == "GPU-bbbb-uuid");
        }
        CHECK(!row.traffic_fresh);
    }

    // Default equality: exact equal tables pass; bit-different values fail closed.
    v = base_view();
    v.peer_usage = v.usage;
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(check.valid && check.peer_usage_present && check.peer_traffic_fresh_available);
    CHECK(!check.fallback_to_usage && check.equality_required && check.equality_holds);
    CHECK(check.primary_peer_only && !check.peer_adapt_decay_given);
    CHECK(check.peer_adapt_decay == 0.85);
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(snap.valid && snap.peer_usage_present && snap.peer_traffic_fresh_available);
    CHECK(!snap.peer_fallback_to_usage);
    for (const Qwen4OwnerRow& row : snap.rows) {
        const bool is_primary = row.tier == Qwen4TierRole::primary_peer;
        CHECK(row.traffic_fresh == is_primary);
    }

    v.peer_usage[4] = std::nextafter(v.usage[4], 10.0f);
    check.valid = true;
    check.peer_usage_present = true;
    err.clear();
    CHECK(!qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(!err.empty());
    CHECK(!check.valid && !check.peer_usage_present && !check.peer_traffic_fresh_available);
    CHECK(!check.equality_required && !check.equality_holds);
    CHECK(!validate_qwen4_tier_view(v, err));
    CHECK(!build_qwen4_owner_snapshot(v, snap, err));
    CHECK(!snap.valid && snap.rows.empty());

    // Flag given: differing peer table is allowed and primary peer only is fresh.
    v = base_view();
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 0.7;
    v.peer_usage = v.usage;
    v.peer_usage[0] = 99.0f;
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(check.valid && check.peer_usage_present && check.peer_traffic_fresh_available);
    CHECK(!check.fallback_to_usage && !check.equality_required && !check.equality_holds);
    CHECK(check.primary_peer_only && check.peer_adapt_decay_given);
    CHECK(check.adapt_decay == 0.85 && check.peer_adapt_decay == 0.7);
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(snap.valid && snap.peer_traffic_fresh_available);
    for (const Qwen4OwnerRow& row : snap.rows) {
        CHECK(row.traffic_fresh == (row.tier == Qwen4TierRole::primary_peer));
    }

    // Given + equal tables: allowed, equality diagnostic stays true.
    v.peer_usage = v.usage;
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(check.valid && !check.equality_required && check.equality_holds);

    // Peer usage present without any primary peer device view is rejected.
    v = base_view();
    v.peers.clear();
    v.peer_usage = v.usage;
    CHECK(!qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(!err.empty() && !check.valid);
}

static void residency_snapshot_and_tier_separation() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    Qwen4OwnerSnapshot snap;
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(err.empty() && snap.valid);
    CHECK(snap.model_id == "model-hash-test" && snap.layout_id == "layout-test-1");
    CHECK(snap.stats_epoch == 7 && snap.placement_generation == 11);
    CHECK(snap.usage_generation == 13 && snap.stats_generation == 17);
    CHECK(snap.budget_generation == 19);
    CHECK(snap.rows.size() == 18);
    CHECK(std::string(qwen4_tier_role_code(snap.rows[0].tier)) == "MAIN");
    for (size_t i = 0; i < snap.rows.size(); ++i) {
        const Qwen4OwnerRow& row = snap.rows[i];
        const size_t device_index = i / 6;
        const size_t row_index = i % 6;
        CHECK(row.layer_id == row_index / 3);
        CHECK(row.expert_id == row_index % 3);
        CHECK(row.device_id == (device_index == 0   ? "GPU-aaaa-uuid"
                                : device_index == 1 ? "GPU-bbbb-uuid"
                                                    : "GPU-cccc-uuid"));
        CHECK(row.tier == (device_index == 0   ? Qwen4TierRole::main
                            : device_index == 1 ? Qwen4TierRole::primary_peer
                                                : Qwen4TierRole::deeper_xpeer));
        const int32_t base_slot = static_cast<int32_t>(device_index * 10);
        const bool resident = row_index == 0 || row_index == 2 || row_index == 4;
        CHECK(row.resident == resident);
        CHECK(row.residency_slot == (resident ? base_slot + static_cast<int32_t>(row_index)
                                              : kQwen4NotResident));
        CHECK(row.alloc_bytes == static_cast<uint64_t>(100 * (row_index + 1)));
        CHECK(!row.cost_known);
        CHECK(!row.pinned && !row.protected_hot && !row.in_use && !row.cooldown);
        CHECK(!row.traffic_fresh);
    }
    // Same (layer, expert) catalog key exists separately on each tier/device.
    CHECK(snap.rows[0].layer_id == 0 && snap.rows[0].expert_id == 0);
    CHECK(snap.rows[6].layer_id == 0 && snap.rows[6].expert_id == 0);
    CHECK(snap.rows[12].layer_id == 0 && snap.rows[12].expert_id == 0);
    CHECK(snap.rows[0].device_id != snap.rows[6].device_id);
    CHECK(snap.rows[6].device_id != snap.rows[12].device_id);
}

static void protection_flag_mapping() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    set_grid(v, 2, 4);  // 8 rows; even rows resident
    v.main.pinned_mask.assign(8, 0);
    v.main.protected_mask.assign(8, 0);
    v.main.in_use_mask.assign(8, 0);
    v.main.pending_mask.assign(8, 0);
    v.main.inflight_mask.assign(8, 0);
    v.main.evicting_mask.assign(8, 0);
    v.main.xq_mask.assign(8, 0);
    v.main.cooldown_mask.assign(8, 0);
    v.main.pinned_mask[0] = 1;
    v.main.protected_mask[1] = 1;
    v.main.in_use_mask[2] = 1;
    v.main.pending_mask[3] = 1;
    v.main.inflight_mask[4] = 1;
    v.main.evicting_mask[5] = 1;
    v.main.xq_mask[6] = 1;
    v.main.cooldown_mask[7] = 1;

    Qwen4OwnerSnapshot snap;
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(snap.valid && snap.rows.size() == 24);
    for (size_t i = 0; i < 8; ++i) {
        const Qwen4OwnerRow& row = snap.rows[i];
        CHECK(row.tier == Qwen4TierRole::main);
        CHECK(row.resident == (i % 2 == 0));
        CHECK(row.pinned == (i == 0));
        CHECK(row.protected_hot == (i == 1));
        CHECK(row.in_use == (i >= 2 && i <= 6));
        CHECK(row.cooldown == (i == 7));
    }
    for (size_t i = 8; i < snap.rows.size(); ++i) {
        CHECK(!snap.rows[i].pinned && !snap.rows[i].protected_hot);
        CHECK(!snap.rows[i].in_use && !snap.rows[i].cooldown);
    }

    Qwen4AdapterConfig cfg = base_adapter_config();
    ExpertPlanRequest req;
    CHECK(build_qwen4_plan_request(v, cfg, req, err));
    CHECK(err.empty() && req.experts.size() == 8);
    for (size_t i = 0; i < 8; ++i) {
        const ExpertPlanExpert& e = req.experts[i];
        CHECK(e.pinned == (i == 0));
        CHECK(e.protected_hot == (i == 1));
        CHECK(e.in_use == (i >= 2 && i <= 6));
        CHECK(e.cooldown == (i == 7));
        CHECK(!e.cost_known);
    }
    CHECK(validate_plan_request(req, err));

    // Planner protection gates: replay-fitted LFU still never evicts/alters these.
    cfg.plan.policy = ExpertPlanPolicy::lfu;
    cfg.replay_fitted_policy = true;
    ExpertPlanRequest lfu_req;
    CHECK(build_qwen4_plan_request(v, cfg, lfu_req, err));
    ExpertPlan plan;
    CHECK(plan_expert_residency(lfu_req, plan, err));
    CHECK(plan.valid && !plan.changed && plan.admits.empty() && plan.evicts.empty());

    // Pinned on an absent row is rejected fail-closed.
    Qwen4TierViewInput bad = v;
    bad.main.pinned_mask[1] = 1;  // row 1 is absent
    CHECK(!validate_qwen4_tier_view(bad, err));
}

static void planner_handoff_and_unknown_cost() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    Qwen4AdapterConfig cfg = base_adapter_config();
    ExpertPlanRequest req;
    CHECK(build_qwen4_plan_request(v, cfg, req, err));
    CHECK(err.empty());
    CHECK(req.config.policy == ExpertPlanPolicy::no_op);
    CHECK(req.config.capacity_bytes == 4096 && req.config.shortlist_limit == 8);
    CHECK(req.config.max_admissions == 4 && req.config.max_migration_bytes == 2048);
    CHECK(req.config.admit_hysteresis_ns == 5.0 && req.config.evict_hysteresis_ns == 2.0);
    CHECK(req.stats_generation == 17 && req.expected_stats_generation == 17);
    CHECK(req.budget_generation == 19 && req.expected_budget_generation == 19);
    REQUIRE(req.experts.size() == 6);
    for (size_t i = 0; i < req.experts.size(); ++i) {
        const ExpertPlanExpert& e = req.experts[i];
        CHECK(e.layer_id == i / 3 && e.expert_id == i % 3);
        CHECK(e.device_id == "GPU-aaaa-uuid");
        CHECK(e.alloc_bytes == static_cast<uint64_t>(100 * (i + 1)));
        CHECK(e.resident == (i == 0 || i == 2 || i == 4));
        CHECK(e.last_used_round == 0 && e.selected_rounds_total == 0);
        CHECK(e.static_priority == 0.0);
        CHECK(e.heat_time_fast == 0.0 && e.heat_time_slow == 0.0);
        CHECK(e.heat_rounds_fast == 0.0 && e.heat_rounds_slow == 0.0);
        CHECK(e.benefit_ns == 0.0 && e.migration_cost_ns == 0.0 && e.uncertainty_ns == 0.0);
        CHECK(!e.cost_known);
    }
    CHECK(validate_plan_request(req, err));
    ExpertPlan plan;
    CHECK(plan_expert_residency(req, plan, err));
    CHECK(plan.valid && !plan.changed && plan.admits.empty() && plan.evicts.empty());
    CHECK(plan.reason == ExpertPlanReason::legacy);
    CHECK(plan.current_resident_bytes == 900);

    // No-op handoff with optional profile rank maps priority but still no moves.
    Qwen4TierViewInput prof = base_view();
    prof.main.profile_rank = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    ExpertPlanRequest prof_req;
    CHECK(build_qwen4_plan_request(prof, cfg, prof_req, err));
    REQUIRE(prof_req.experts.size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        CHECK(prof_req.experts[i].static_priority == 10.0 * static_cast<double>(i + 1));
    }

    // Replay-fitted non-noop with all unknown costs: no moves, residents protected.
    cfg.replay_fitted_policy = true;
    cfg.plan.policy = ExpertPlanPolicy::lfu;
    ExpertPlanRequest lfu_req;
    CHECK(build_qwen4_plan_request(v, cfg, lfu_req, err));
    ExpertPlan lfu_plan;
    CHECK(plan_expert_residency(lfu_req, lfu_plan, err));
    CHECK(lfu_plan.valid && !lfu_plan.changed);
    CHECK(lfu_plan.admits.empty() && lfu_plan.evicts.empty());
    CHECK(lfu_plan.admitted_count == 0 && lfu_plan.evicted_count == 0);

    // Selecting a peer scope builds rows only for that device view.
    cfg = base_adapter_config();
    cfg.device_id = "GPU-bbbb-uuid";
    ExpertPlanRequest peer_req;
    CHECK(build_qwen4_plan_request(v, cfg, peer_req, err));
    REQUIRE(peer_req.experts.size() == 6);
    for (size_t i = 0; i < peer_req.experts.size(); ++i) {
        const ExpertPlanExpert& e = peer_req.experts[i];
        CHECK(e.device_id == "GPU-bbbb-uuid");
        CHECK(e.resident == (i == 0 || i == 2 || i == 4));
    }
    CHECK(validate_plan_request(peer_req, err));

    // Mixed-device planner request remains rejected by the planner contract.
    ExpertPlanRequest mixed = req;
    mixed.experts[0].device_id = "GPU-bbbb-uuid";
    CHECK(!validate_plan_request(mixed, err));
    CHECK(!err.empty());
}

static void policy_gate_and_config_validation() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    const ExpertPlanPolicy non_noop[] = {
        ExpertPlanPolicy::legacy_lru, ExpertPlanPolicy::static_profile,
        ExpertPlanPolicy::lfu, ExpertPlanPolicy::decayed_heat,
        ExpertPlanPolicy::cost_per_byte};
    for (const ExpertPlanPolicy policy : non_noop) {
        Qwen4AdapterConfig cfg = base_adapter_config();
        cfg.plan.policy = policy;
        cfg.replay_fitted_policy = false;
        ExpertPlanRequest req;
        req.stats_generation = 999;
        req.experts.push_back(ExpertPlanExpert{});
        CHECK(!build_qwen4_plan_request(v, cfg, req, err));
        CHECK(!err.empty());
        CHECK(req.experts.empty() && req.stats_generation == 0);
    }

    Qwen4AdapterConfig cfg = base_adapter_config();
    cfg.plan.policy = ExpertPlanPolicy::decayed_heat;
    cfg.replay_fitted_policy = true;
    cfg.plan.time_fast_weight = 1.0;
    cfg.plan.time_slow_weight = 0.0;
    cfg.plan.rounds_fast_weight = 0.0;
    cfg.plan.rounds_slow_weight = 0.0;
    ExpertPlanRequest req;
    CHECK(build_qwen4_plan_request(v, cfg, req, err));
    CHECK(err.empty());
    CHECK(req.config.time_fast_weight == 1.0);
    CHECK(req.config.time_slow_weight == 0.0);
    CHECK(req.config.rounds_fast_weight == 0.0);
    CHECK(req.config.rounds_slow_weight == 0.0);
    for (const ExpertPlanExpert& e : req.experts) {
        CHECK(e.heat_time_fast == 0.0 && e.heat_time_slow == 0.0);
        CHECK(e.heat_rounds_fast == 0.0 && e.heat_rounds_slow == 0.0);
    }

    // Replay-fitted static profile/lfu/cost-per-byte are accepted; no_op too.
    const ExpertPlanPolicy allowed[] = {ExpertPlanPolicy::no_op, ExpertPlanPolicy::legacy_lru,
                                        ExpertPlanPolicy::static_profile, ExpertPlanPolicy::lfu,
                                        ExpertPlanPolicy::cost_per_byte};
    for (const ExpertPlanPolicy policy : allowed) {
        cfg = base_adapter_config();
        cfg.plan.policy = policy;
        cfg.replay_fitted_policy = true;
        CHECK(build_qwen4_plan_request(v, cfg, req, err));
    }

    // Planner validation failures fail closed and reset output.
    cfg = base_adapter_config();
    cfg.plan.capacity_bytes = 0;
    req.experts.push_back(ExpertPlanExpert{});
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty());
    cfg = base_adapter_config();
    cfg.plan.shortlist_limit = 0;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.plan.shortlist_limit = kExpertPlanMaxShortlist + 1;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.plan.admit_hysteresis_ns = -1.0;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.plan.evict_hysteresis_ns = std::numeric_limits<double>::quiet_NaN();
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.plan.policy = ExpertPlanPolicy::decayed_heat;
    cfg.replay_fitted_policy = true;  // zero weights are rejected by planner
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.plan.capacity_bytes = 100;  // resident 900 bytes exceed capacity
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));

    // Config device selection checks.
    cfg = base_adapter_config();
    cfg.device_id.clear();
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.device_id = "bad/device";
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    cfg = base_adapter_config();
    cfg.device_id = "GPU-dddd-uuid";
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty());
}

static void generation_binding_and_stale_fail_closed() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    v.stats_epoch = std::numeric_limits<uint64_t>::max();
    v.placement_generation = 123456;
    v.usage_generation = 654321;
    v.stats_generation = 777;
    v.budget_generation = 888;
    Qwen4AdapterConfig cfg = base_adapter_config();
    cfg.expected_stats_generation = 777;
    cfg.expected_budget_generation = 888;
    ExpertPlanRequest req;
    req.experts.push_back(ExpertPlanExpert{});
    CHECK(build_qwen4_plan_request(v, cfg, req, err));
    CHECK(err.empty() && req.experts.size() == 6);
    CHECK(req.stats_generation == 777 && req.expected_stats_generation == 777);
    CHECK(req.budget_generation == 888 && req.expected_budget_generation == 888);
    Qwen4OwnerSnapshot snap;
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(snap.stats_epoch == std::numeric_limits<uint64_t>::max());
    CHECK(snap.placement_generation == 123456 && snap.usage_generation == 654321);
    CHECK(snap.stats_generation == 777 && snap.budget_generation == 888);

    cfg.expected_stats_generation = 778;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty() && req.stats_generation == 0);
    cfg = base_adapter_config();
    cfg.expected_stats_generation = 777;
    cfg.expected_budget_generation = 888;
    cfg.expected_budget_generation = 889;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty() && req.budget_generation == 0);
    v.stats_generation = 778;
    cfg.expected_stats_generation = 777;
    cfg.expected_budget_generation = 888;
    CHECK(!build_qwen4_plan_request(v, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty());
}

static void allocation_callback_and_determinism() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    v.alloc_bytes = [](uint32_t layer, uint32_t expert) -> uint64_t {
        return 10 + static_cast<uint64_t>(layer) * 100 + static_cast<uint64_t>(expert);
    };
    v.peers[0].alloc_bytes.clear();
    v.peers[1].alloc_bytes.clear();  // main still uses its table override

    Qwen4OwnerSnapshot snap;
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(err.empty() && snap.valid && snap.rows.size() == 18);
    for (size_t i = 0; i < 18; ++i) {
        const Qwen4OwnerRow& row = snap.rows[i];
        if (i < 6) {
            CHECK(row.alloc_bytes == static_cast<uint64_t>(100 * ((i % 6) + 1)));
        } else {
            CHECK(row.alloc_bytes == 10 + static_cast<uint64_t>(row.layer_id) * 100 +
                                        static_cast<uint64_t>(row.expert_id));
        }
    }
    Qwen4AdapterConfig cfg = base_adapter_config();
    cfg.device_id = "GPU-bbbb-uuid";
    ExpertPlanRequest req1;
    ExpertPlanRequest req2;
    CHECK(build_qwen4_plan_request(v, cfg, req1, err));
    CHECK(build_qwen4_plan_request(v, cfg, req2, err));
    CHECK(same_experts(req1.experts, req2.experts));
    CHECK(req1.experts[0].alloc_bytes == 10 && req1.experts[1].alloc_bytes == 11 &&
          req1.experts[3].alloc_bytes == 110 && req1.experts[4].alloc_bytes == 111);

    Qwen4OwnerSnapshot snap1;
    Qwen4OwnerSnapshot snap2;
    CHECK(build_qwen4_owner_snapshot(v, snap1, err));
    CHECK(build_qwen4_owner_snapshot(v, snap2, err));
    CHECK(same_rows(snap1.rows, snap2.rows));

    // Callback returning zero or missing callback/table fails closed/reset.
    Qwen4TierViewInput bad = v;
    bad.alloc_bytes = [](uint32_t, uint32_t) -> uint64_t { return 0; };
    bad.main.alloc_bytes.clear();
    CHECK(!build_qwen4_owner_snapshot(bad, snap, err));
    CHECK(!err.empty() && !snap.valid && snap.rows.empty());
    ExpertPlanRequest req;
    req.experts.push_back(ExpertPlanExpert{});
    bad = v;
    bad.main.alloc_bytes.clear();
    bad.alloc_bytes = nullptr;
    CHECK(!build_qwen4_owner_snapshot(bad, snap, err));
    CHECK(!build_qwen4_plan_request(bad, cfg, req, err));
    CHECK(!err.empty() && !snap.valid && req.experts.empty());
    bad = v;
    bad.alloc_bytes = [](uint32_t, uint32_t) -> uint64_t { return 0; };
    bad.main.alloc_bytes.clear();
    CHECK(!build_qwen4_plan_request(bad, cfg, req, err));
    CHECK(!err.empty() && req.experts.empty());
}

static void no_mutation_and_failure_reset() {
    std::string err;
    Qwen4TierViewInput v = base_view();
    v.peer_adapt_decay_given = true;
    v.peer_adapt_decay = 0.7;
    v.peer_usage = v.usage;
    v.peer_usage[1] = 8.0f;
    v.main.protected_mask.assign(6, 0);
    v.main.protected_mask[0] = 1;
    v.peers[0].pending_mask.assign(6, 0);
    v.peers[0].pending_mask[2] = 1;
    v.main.profile_rank = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const Qwen4TierViewInput before = v;

    Qwen4PeerDecayCheck check;
    Qwen4OwnerSnapshot snap;
    ExpertPlanRequest req;
    Qwen4AdapterConfig cfg = base_adapter_config();
    CHECK(validate_qwen4_tier_view(v, err));
    CHECK(qwen4_peer_decay_compatibility_check(v, check, err));
    CHECK(build_qwen4_owner_snapshot(v, snap, err));
    CHECK(build_qwen4_plan_request(v, cfg, req, err));
    CHECK(v.layers == before.layers && v.experts == before.experts);
    CHECK(v.adapt_decay == before.adapt_decay);
    CHECK(v.peer_adapt_decay_given == before.peer_adapt_decay_given);
    CHECK(v.peer_adapt_decay == before.peer_adapt_decay);
    CHECK(v.model_id == before.model_id && v.layout_id == before.layout_id);
    CHECK(v.stats_epoch == before.stats_epoch &&
          v.placement_generation == before.placement_generation &&
          v.usage_generation == before.usage_generation &&
          v.stats_generation == before.stats_generation &&
          v.budget_generation == before.budget_generation);
    CHECK(v.usage == before.usage && v.peer_usage == before.peer_usage);
    CHECK(v.main.device_id == before.main.device_id);
    CHECK(v.main.residency == before.main.residency);
    CHECK(v.main.protected_mask == before.main.protected_mask);
    CHECK(v.main.alloc_bytes == before.main.alloc_bytes);
    CHECK(v.main.profile_rank == before.main.profile_rank);
    CHECK(v.peers.size() == before.peers.size());
    for (size_t i = 0; i < v.peers.size(); ++i) {
        CHECK(v.peers[i].device_id == before.peers[i].device_id);
        CHECK(v.peers[i].residency == before.peers[i].residency);
        CHECK(v.peers[i].pending_mask == before.peers[i].pending_mask);
        CHECK(v.peers[i].alloc_bytes == before.peers[i].alloc_bytes);
    }
    CHECK(static_cast<bool>(v.alloc_bytes) == static_cast<bool>(before.alloc_bytes));

    Qwen4TierViewInput bad = v;
    bad.layers = 0;
    check.valid = true;
    check.peer_usage_present = true;
    CHECK(!qwen4_peer_decay_compatibility_check(bad, check, err));
    CHECK(!err.empty() && !check.valid && !check.peer_usage_present);
    check.valid = true;
    err.clear();
    CHECK(!validate_qwen4_tier_view(bad, err));
    CHECK(!err.empty());
    snap.valid = true;
    snap.model_id = "sentinel";
    snap.rows.push_back(Qwen4OwnerRow{});
    CHECK(!build_qwen4_owner_snapshot(bad, snap, err));
    CHECK(!err.empty() && !snap.valid && snap.model_id.empty() && snap.rows.empty());
    req.stats_generation = 99;
    req.experts.push_back(ExpertPlanExpert{});
    CHECK(!build_qwen4_plan_request(bad, cfg, req, err));
    CHECK(!err.empty() && req.stats_generation == 0 && req.experts.empty());

    // Top-level validation error is cleared on the next successful call.
    err = "sentinel";
    CHECK(validate_qwen4_tier_view(v, err));
    CHECK(err.empty());
}

static void phase_observation_out_of_scope() {
    std::string err;
    Qwen4TierViewInput a = base_view();
    Qwen4TierViewInput b = base_view();
    b.usage = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};
    b.adapt_decay = 0.5;
    b.main.profile_rank.clear();
    a.main.profile_rank.clear();
    Qwen4OwnerSnapshot sa;
    Qwen4OwnerSnapshot sb;
    CHECK(build_qwen4_owner_snapshot(a, sa, err));
    CHECK(build_qwen4_owner_snapshot(b, sb, err));
    CHECK(same_rows(sa.rows, sb.rows));
    CHECK(sa.rows.size() == sb.rows.size());
    Qwen4AdapterConfig cfg = base_adapter_config();
    ExpertPlanRequest ra;
    ExpertPlanRequest rb;
    CHECK(build_qwen4_plan_request(a, cfg, ra, err));
    CHECK(build_qwen4_plan_request(b, cfg, rb, err));
    CHECK(same_experts(ra.experts, rb.experts));
    for (const ExpertPlanExpert& e : ra.experts) {
        CHECK(e.heat_time_fast == 0.0 && e.heat_time_slow == 0.0);
        CHECK(e.heat_rounds_fast == 0.0 && e.heat_rounds_slow == 0.0);
    }
}

int main() {
    struct Test {
        const char* name;
        void (*fn)();
    };
    const Test tests[] = {
        {"validation_and_schema", validation_and_schema},
        {"peer_decay_invariant", peer_decay_invariant},
        {"residency_snapshot_and_tier_separation", residency_snapshot_and_tier_separation},
        {"protection_flag_mapping", protection_flag_mapping},
        {"planner_handoff_and_unknown_cost", planner_handoff_and_unknown_cost},
        {"policy_gate_and_config_validation", policy_gate_and_config_validation},
        {"generation_binding_and_stale_fail_closed", generation_binding_and_stale_fail_closed},
        {"allocation_callback_and_determinism", allocation_callback_and_determinism},
        {"no_mutation_and_failure_reset", no_mutation_and_failure_reset},
        {"phase_observation_out_of_scope", phase_observation_out_of_scope},
    };
    for (const Test& test : tests) {
        ++g_run;
        const int before = g_fail;
        test.fn();
        if (g_fail == before) {
            std::printf("PASS %s\n", test.name);
        }
    }
    std::printf("SUMMARY run=%d failed_checks=%d\n", g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
