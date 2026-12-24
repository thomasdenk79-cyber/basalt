// tests/core/expert_placement_planner_test.cpp - exact host-only checks for CBO-06 step.
#include "basalt/core/expert_placement_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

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

static bool near(double a, double b, double eps = 1e-6) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
}

static ExpertPlanExpert make_expert(uint32_t layer, uint32_t expert, const std::string& device,
                                    uint64_t bytes, bool resident, double benefit_ns) {
    ExpertPlanExpert e;
    e.layer_id = layer;
    e.expert_id = expert;
    e.device_id = device;
    e.alloc_bytes = bytes;
    e.resident = resident;
    e.benefit_ns = benefit_ns;
    return e;
}

static ExpertPlanConfig base_config(ExpertPlanPolicy policy, uint64_t capacity) {
    ExpertPlanConfig c;
    c.policy = policy;
    c.capacity_bytes = capacity;
    c.shortlist_limit = 16;
    c.max_admissions = 16;
    c.max_migration_bytes = capacity;
    return c;
}

static ExpertPlanRequest make_request(const ExpertPlanConfig& config,
                                      std::vector<ExpertPlanExpert> experts) {
    ExpertPlanRequest req;
    req.config = config;
    req.experts = std::move(experts);
    return req;
}

// Test-only exhaustive reference over small inputs: fixed residents stay, every
// optional resident/candidate subset is enumerated within capacity.
static double exact_best_total_value(const ExpertPlanRequest& req) {
    long double fixed_bytes = 0;
    long double fixed_value = 0;
    struct Optional {
        uint64_t bytes;
        long double value;
    };
    std::vector<Optional> optional;
    for (const ExpertPlanExpert& e : req.experts) {
        if (e.resident) {
            const bool droppable =
                !e.pinned && !e.protected_hot && !e.in_use && !e.cooldown && e.cost_known;
            const long double value =
                e.cost_known ? std::max(0.0L, (long double)e.benefit_ns - (long double)e.uncertainty_ns)
                             : 0.0L;
            if (droppable) {
                optional.push_back(Optional{e.alloc_bytes, value});
            } else {
                fixed_bytes += e.alloc_bytes;
                fixed_value += value;
            }
        } else if (!e.in_use && !e.cooldown && e.cost_known) {
            const long double value = (long double)e.benefit_ns - (long double)e.uncertainty_ns -
                                      (long double)e.migration_cost_ns;
            optional.push_back(Optional{e.alloc_bytes, value});
        }
    }
    long double best = fixed_value;  // no optional item (all droppable/absent ignored)
    const size_t n = optional.size();
    for (size_t mask = 0; mask < (size_t{1} << n); ++mask) {
        long double bytes = fixed_bytes;
        long double value = fixed_value;
        for (size_t i = 0; i < n; ++i) {
            if (mask & (size_t{1} << i)) {
                bytes += optional[i].bytes;
                value += optional[i].value;
            }
        }
        if (bytes <= (long double)req.config.capacity_bytes && value > best) best = value;
    }
    return (double)best;
}

static void no_op_legacy_plan() {
    ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::no_op, 200);
    cfg.max_admissions = 0;
    ExpertPlanRequest req = make_request(
        cfg, {make_expert(1, 1, "gpu0", 100, true, 40),
              make_expert(1, 2, "gpu0", 80, true, 30),
              make_expert(2, 1, "gpu0", 50, false, 1000)});
    ExpertPlan plan;
    std::string err;
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(plan.valid);
    CHECK(plan.policy == ExpertPlanPolicy::no_op);
    CHECK(plan.reason == ExpertPlanReason::legacy);
    CHECK(!plan.changed);
    CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
    CHECK(plan.current_resident_bytes == 180);
    CHECK(plan.resulting_resident_bytes == 180);
    CHECK(near(plan.baseline_value_ns, 70.0));
    CHECK(near(plan.planned_value_ns, 70.0));
    CHECK(near(plan.migration_cost_ns, 0.0));
    CHECK(near(plan.net_gain_ns, 0.0));
    CHECK(std::string(expert_planner_schema_version()) == "cbo-expert-placement-planner-v1");
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::no_op)) == "NO_OP");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::legacy)) == "LEGACY");
}

static void policy_scores_and_ordering() {
    std::string err;
    // LRU: newest last_used_round ranks first; higher score wins the single free slot.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::legacy_lru, 100);
        cfg.shortlist_limit = 2;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 500),
                  make_expert(1, 2, "gpu", 100, false, 100)});
        req.experts[0].last_used_round = 10;
        req.experts[1].last_used_round = 50;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        REQUIRE(plan.shortlist.size() == 2);
        CHECK(plan.shortlist[0].expert_id == 2 && plan.shortlist[0].score == 50.0);
        CHECK(plan.shortlist[1].expert_id == 1 && plan.shortlist[1].score == 10.0);
        CHECK(plan.truncated_absent_count == 0);
        CHECK(plan.admitted_count == 1 && plan.changed);
        CHECK(plan.admits[0].expert_id == 2 && plan.admits[0].score == 50.0);
    }
    // LFU ranks by selected_rounds_total.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::lfu, 100);
        cfg.shortlist_limit = 2;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 500),
                  make_expert(1, 2, "gpu", 100, false, 100)});
        req.experts[0].selected_rounds_total = 5;
        req.experts[1].selected_rounds_total = 50;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.shortlist[0].expert_id == 2 && plan.shortlist[0].score == 50.0);
        CHECK(plan.admitted_count == 1 && plan.admits[0].expert_id == 2);
    }
    // Static profile ranks by caller profile priority.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::static_profile, 100);
        cfg.shortlist_limit = 2;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 500),
                  make_expert(1, 2, "gpu", 100, false, 100)});
        req.experts[0].static_priority = 1.5;
        req.experts[1].static_priority = 2.25;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.shortlist[0].expert_id == 2 && near(plan.shortlist[0].score, 2.25));
        CHECK(plan.admitted_count == 1 && plan.admits[0].expert_id == 2);
    }
    // Decayed heat uses only caller-fitted weights on the four collector heat fields.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::decayed_heat, 100);
        cfg.shortlist_limit = 2;
        cfg.time_fast_weight = 0.5;
        cfg.time_slow_weight = 1.5;
        cfg.rounds_fast_weight = 2.0;
        cfg.rounds_slow_weight = 0.25;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 500),
                  make_expert(1, 2, "gpu", 100, false, 100)});
        req.experts[0].heat_time_fast = 2.0;
        req.experts[0].heat_time_slow = 4.0;
        req.experts[0].heat_rounds_fast = 1.0;
        req.experts[0].heat_rounds_slow = 8.0;
        // score = 1 + 6 + 2 + 2 = 11
        req.experts[1].heat_time_fast = 10.0;
        req.experts[1].heat_time_slow = 20.0;
        req.experts[1].heat_rounds_fast = 5.0;
        req.experts[1].heat_rounds_slow = 4.0;
        // score = 5 + 30 + 10 + 1 = 46
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.shortlist[0].expert_id == 2 && near(plan.shortlist[0].score, 46.0));
        CHECK(plan.shortlist[1].expert_id == 1 && near(plan.shortlist[1].score, 11.0));
        CHECK(plan.admitted_count == 1 && plan.admits[0].expert_id == 2);
    }
    // Cost per byte ranks by conservative net ns / alloc_bytes; resident uses value density.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 200);
        cfg.shortlist_limit = 4;
        ExpertPlanExpert resident = make_expert(1, 1, "gpu", 50, true, 200);
        resident.uncertainty_ns = 50;  // value 150 -> 3.0 ns/byte
        ExpertPlanExpert absent = make_expert(1, 2, "gpu", 100, false, 300);
        absent.uncertainty_ns = 20;
        absent.migration_cost_ns = 30;  // net 250 -> 2.5 ns/byte
        ExpertPlanRequest req = make_request(cfg, {resident, absent});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        REQUIRE(plan.shortlist.size() == 1);
        CHECK(plan.shortlist[0].expert_id == 2 && near(plan.shortlist[0].score, 2.5));
        CHECK(plan.changed && plan.admitted_count == 1);
        CHECK(near(plan.net_gain_ns, 250.0));
        CHECK(near(plan.planned_value_ns, 150.0 + 280.0));
        CHECK(near(plan.migration_cost_ns, 30.0));
    }
    // Shortlist cap truncated the lower-ranked candidate.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::lfu, 1000);
        cfg.shortlist_limit = 2;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 10),
                  make_expert(1, 2, "gpu", 100, false, 20),
                  make_expert(1, 3, "gpu", 100, false, 30)});
        req.experts[0].selected_rounds_total = 3;
        req.experts[1].selected_rounds_total = 2;
        req.experts[2].selected_rounds_total = 1;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.shortlist_count == 2 && plan.truncated_absent_count == 1);
        CHECK(plan.shortlist[0].expert_id == 1 && plan.shortlist[1].expert_id == 2);
        CHECK(plan.admitted_count == 2 && plan.admitted_bytes == 200);
    }
}

static void capacity_and_hysteresis() {
    std::string err;
    // One-for-one swap: gain 120 - victim 50 = 70 > admit 10 + evict 20.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        cfg.admit_hysteresis_ns = 10;
        cfg.evict_hysteresis_ns = 20;
        ExpertPlanExpert resident = make_expert(1, 1, "gpu", 100, true, 50);
        ExpertPlanExpert candidate = make_expert(1, 2, "gpu", 100, false, 120);
        ExpertPlanRequest req = make_request(cfg, {resident, candidate});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed);
        CHECK(plan.reason == ExpertPlanReason::accept);
        REQUIRE(plan.admits.size() == 1 && plan.evicts.size() == 1);
        CHECK(plan.admits[0].expert_id == 2 && plan.evicts[0].expert_id == 1);
        CHECK(near(plan.admits[0].net_gain_ns, 70.0));
        CHECK(near(plan.baseline_value_ns, 50.0));
        CHECK(near(plan.planned_value_ns, 120.0));
        CHECK(near(plan.net_gain_ns, 70.0));
        CHECK(plan.current_resident_bytes == 100 && plan.resulting_resident_bytes == 100);
        CHECK(plan.admitted_bytes == 100 && plan.evicted_bytes == 100);
    }
    // Exact equality to the hysteresis gate is rejected (strict >), no eviction/change.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        cfg.admit_hysteresis_ns = 10;
        cfg.evict_hysteresis_ns = 20;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, true, 50),
                  make_expert(1, 2, "gpu", 100, false, 80)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.admits.empty() && plan.evicts.empty());
        CHECK(plan.reason == ExpertPlanReason::no_gain);
        REQUIRE(plan.shortlist.size() == 1);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::no_gain);
        CHECK(plan.resulting_resident_bytes == 100);
        CHECK(near(plan.net_gain_ns, 0.0));
    }
    // Free-capacity admission subtracts migration/uncertainty; equality rejected.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 200);
        cfg.admit_hysteresis_ns = 75;
        ExpertPlanExpert candidate = make_expert(1, 2, "gpu", 50, false, 100);
        candidate.migration_cost_ns = 10;
        candidate.uncertainty_ns = 15;  // net 75
        ExpertPlanRequest req = make_request(cfg, {candidate});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.reason == ExpertPlanReason::no_gain);
        req.config.admit_hysteresis_ns = 74.9;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed);
        CHECK(near(plan.net_gain_ns, 75.0));
        CHECK(near(plan.baseline_value_ns, 0.0));
        CHECK(near(plan.planned_value_ns, 85.0));
        CHECK(near(plan.migration_cost_ns, 10.0));
        CHECK(plan.resulting_resident_bytes == 50);
    }
    // Candidate larger than total capacity cannot be admitted even after all evictions.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        cfg.max_migration_bytes = 1000;  // isolate the capacity guard from the budget
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, true, 10),
                  make_expert(1, 2, "gpu", 150, false, 1000)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.reason == ExpertPlanReason::kv_pressure);
        REQUIRE(plan.shortlist.size() == 1);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::kv_pressure);
        CHECK(plan.resulting_resident_bytes == 100);
    }
}

static void exact_small_optimum() {
    std::string err;
    // Uniform sizes: greedy by value density equals exhaustive optimum on two slots.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 20);
        cfg.max_admissions = 8;
        cfg.max_migration_bytes = 1000;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 10, true, 50),
                  make_expert(1, 2, "gpu", 10, true, 40),
                  make_expert(1, 3, "gpu", 10, false, 90),
                  make_expert(1, 4, "gpu", 10, false, 80),
                  make_expert(1, 5, "gpu", 10, false, 10)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 2 && plan.evicted_count == 2);
        CHECK(near(plan.planned_value_ns, 170.0));
        CHECK(near(plan.net_gain_ns, 80.0));
        CHECK(near(plan.planned_value_ns - plan.migration_cost_ns, exact_best_total_value(req)));
    }
    // One-for-many swap: a large candidate replaces two smaller residents plus retention.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanExpert big = make_expert(1, 9, "gpu", 80, false, 100);
        big.migration_cost_ns = 10;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 40, true, 20),
                  make_expert(1, 2, "gpu", 40, true, 20),
                  make_expert(1, 3, "gpu", 20, true, 15), big});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed);
        CHECK(plan.admitted_count == 1 && plan.evicted_count == 2);
        CHECK(plan.evicts[0].expert_id == 1 && plan.evicts[1].expert_id == 2);
        CHECK(near(plan.baseline_value_ns, 55.0));
        CHECK(near(plan.planned_value_ns, 115.0));
        CHECK(near(plan.migration_cost_ns, 10.0));
        CHECK(near(plan.net_gain_ns, 50.0));
        CHECK(near(plan.admitted_bytes, 80));
        CHECK(near(plan.evicted_bytes, 80));
        REQUIRE(plan.admits.size() == 1);
        CHECK(near(plan.admits[0].net_gain_ns, 50.0));
        CHECK(near(plan.planned_value_ns - plan.migration_cost_ns, exact_best_total_value(req)));
    }
    // Two smaller candidates beat one larger candidate inside the same capacity.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 60, false, 70),
                  make_expert(1, 2, "gpu", 50, false, 60),
                  make_expert(1, 3, "gpu", 50, false, 55)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 2 && plan.evicted_count == 0);
        CHECK(plan.admits[0].expert_id == 2 && plan.admits[1].expert_id == 3);
        CHECK(near(plan.planned_value_ns, 115.0));
        CHECK(near(plan.planned_value_ns - plan.migration_cost_ns, exact_best_total_value(req)));
    }
    // Documented greedy limitation: variable-size density ordering can miss the exact
    // optimum (brute force 99 vs greedy 60); no optimality claim is made for this step.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 60, false, 60),
                  make_expert(2, 1, "gpu", 50, false, 50),
                  make_expert(3, 1, "gpu", 50, false, 49)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 1);
        CHECK(plan.admits[0].layer_id == 1 && plan.admits[0].expert_id == 1);
        CHECK(near(plan.planned_value_ns, 60.0));
        CHECK(near(exact_best_total_value(req), 99.0));
        CHECK(exact_best_total_value(req) > plan.planned_value_ns);
    }
}

static void bounded_shortlist_and_budget() {
    std::string err;
    // High-benefit low-priority candidate outside the bounded shortlist is ignored.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::legacy_lru, 1000);
        cfg.shortlist_limit = 1;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 10),
                  make_expert(1, 2, "gpu", 100, false, 1000)});
        req.experts[0].last_used_round = 100;
        req.experts[1].last_used_round = 1;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.shortlist_count == 1 && plan.truncated_absent_count == 1);
        CHECK(plan.admitted_count == 1 && plan.admits[0].expert_id == 1);
        CHECK(near(plan.net_gain_ns, 10.0));
    }
    // Admission count budget limits the epoch to one admit.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 1000);
        cfg.max_admissions = 1;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 100),
                  make_expert(1, 2, "gpu", 100, false, 90)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 1 && plan.admits[0].expert_id == 1);
        REQUIRE(plan.shortlist.size() == 2);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::accept);
        CHECK(plan.shortlist[1].reason == ExpertPlanReason::budget);
        CHECK(plan.resulting_resident_bytes == 100);
    }
    // Byte budget skips an oversized candidate and still admits a later smaller one.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 1000);
        cfg.max_admissions = 5;
        cfg.max_migration_bytes = 100;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 80, false, 100),
                  make_expert(1, 2, "gpu", 80, false, 90),
                  make_expert(1, 3, "gpu", 20, false, 30)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 2);
        // Score order: expert 3 (30/20 = 1.5), expert 1 (100/80 = 1.25),
        // expert 2 (90/80 = 1.125) is skipped by the byte budget.
        CHECK(plan.shortlist[0].expert_id == 3 &&
              plan.shortlist[0].reason == ExpertPlanReason::accept);
        CHECK(plan.shortlist[1].expert_id == 1 &&
              plan.shortlist[1].reason == ExpertPlanReason::accept);
        CHECK(plan.shortlist[2].expert_id == 2 &&
              plan.shortlist[2].reason == ExpertPlanReason::budget);
        CHECK(plan.admitted_bytes == 100 && plan.admitted_bytes <= cfg.max_migration_bytes);
        CHECK(plan.admits[0].expert_id == 1 && plan.admits[1].expert_id == 3);
    }
    // Freeze budget (0 admits) reports budget and never evicts to make room.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        cfg.max_admissions = 0;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, true, 10),
                  make_expert(1, 2, "gpu", 100, false, 1000)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.evicts.empty() && plan.admits.empty());
        CHECK(plan.reason == ExpertPlanReason::budget);
        REQUIRE(plan.shortlist.size() == 1);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::budget);
        CHECK(plan.resulting_resident_bytes == 100);
    }
}

static void protection_gates() {
    std::string err;
    // Four protected/unpriced residents fill the 100-byte tier and cannot be evicted:
    // a 40-byte candidate has no capacity -> kv_pressure without touching residents.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanExpert pinned = make_expert(1, 1, "gpu", 20, true, 10);
        pinned.pinned = true;
        ExpertPlanExpert hot = make_expert(1, 2, "gpu", 20, true, 10);
        hot.protected_hot = true;
        ExpertPlanExpert active = make_expert(1, 3, "gpu", 20, true, 10);
        active.in_use = true;
        ExpertPlanExpert cooling = make_expert(1, 4, "gpu", 20, true, 10);
        cooling.cooldown = true;
        ExpertPlanExpert unknown = make_expert(1, 5, "gpu", 20, true, 10);
        unknown.cost_known = false;
        ExpertPlanRequest req = make_request(
            cfg, {pinned, hot, active, cooling, unknown,
                  make_expert(1, 7, "gpu", 40, false, 200)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.reason == ExpertPlanReason::kv_pressure);
        REQUIRE(plan.shortlist.size() == 1);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::kv_pressure);
        CHECK(plan.evicts.empty() && plan.resulting_resident_bytes == 100);
    }
    // A 20-byte candidate evicts only the ordinary evictable resident; protected rows
    // (pinned, hot, in_use, cooldown) all stay resident.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanExpert pinned = make_expert(1, 1, "gpu", 20, true, 10);
        pinned.pinned = true;
        ExpertPlanExpert hot = make_expert(1, 2, "gpu", 20, true, 10);
        hot.protected_hot = true;
        ExpertPlanExpert active = make_expert(1, 3, "gpu", 20, true, 10);
        active.in_use = true;
        ExpertPlanExpert cooling = make_expert(1, 4, "gpu", 20, true, 10);
        cooling.cooldown = true;
        ExpertPlanRequest req = make_request(
            cfg, {pinned, hot, active, cooling,
                  make_expert(1, 6, "gpu", 20, true, 10),
                  make_expert(1, 7, "gpu", 20, false, 200)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed && plan.admitted_count == 1 && plan.evicted_count == 1);
        REQUIRE(plan.evicts.size() == 1);
        CHECK(plan.evicts[0].expert_id == 6);
        CHECK(plan.evicts[0].alloc_bytes == 20);
        CHECK(near(plan.baseline_value_ns, 50.0));
        CHECK(near(plan.planned_value_ns, 240.0));
        CHECK(near(plan.net_gain_ns, 190.0));
        CHECK(plan.resulting_resident_bytes == 100);
    }
    // Clean assertions on unpriced resident value accounting.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 80);
        ExpertPlanExpert unknown = make_expert(1, 1, "gpu", 20, true, 500);
        unknown.cost_known = false;
        ExpertPlanRequest req = make_request(
            cfg, {unknown, make_expert(1, 2, "gpu", 20, true, 30),
                  make_expert(1, 3, "gpu", 60, false, 200)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.changed);
        CHECK(near(plan.baseline_value_ns, 30.0));  // unpriced resident contributes 0
        CHECK(near(plan.planned_value_ns, 200.0));
        REQUIRE(plan.evicts.size() == 1);
        CHECK(plan.evicts[0].expert_id == 2);
    }
    // Absent rows with active ref, cooldown or unknown cost fail closed.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 1000);
        ExpertPlanExpert active = make_expert(1, 1, "gpu", 10, false, 100);
        active.in_use = true;
        ExpertPlanExpert cooling = make_expert(1, 2, "gpu", 10, false, 100);
        cooling.cooldown = true;
        ExpertPlanExpert unknown = make_expert(1, 3, "gpu", 10, false, 100);
        unknown.cost_known = false;
        ExpertPlanRequest req = make_request(cfg, {active, cooling, unknown});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.admits.empty());
        REQUIRE(plan.shortlist.size() == 3);
        CHECK(plan.shortlist[0].reason == ExpertPlanReason::protected_expert);
        CHECK(plan.shortlist[1].reason == ExpertPlanReason::cooldown);
        CHECK(plan.shortlist[2].reason == ExpertPlanReason::insufficient_stats);
        CHECK(plan.reason == ExpertPlanReason::insufficient_stats);
    }
    // Foreground link pressure freezes every migration.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 1000);
        cfg.link_pressure = true;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 10, false, 100)});
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(!plan.changed && plan.reason == ExpertPlanReason::link_pressure);
        CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
    }
}

static void stale_and_unknown_fail_closed() {
    std::string err;
    // Stats or budget generation mismatch returns an unchanged stale plan.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 100, false, 100)});
        req.stats_generation = 5;
        req.expected_stats_generation = 4;
        ExpertPlan plan;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.reason == ExpertPlanReason::stale_generation);
        CHECK(!plan.changed && plan.admits.empty() && plan.evicts.empty());
        CHECK(plan.shortlist.empty() && plan.shortlist_count == 0);
        req.stats_generation = req.expected_stats_generation = 4;
        req.budget_generation = 2;
        req.expected_budget_generation = 1;
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(plan.reason == ExpertPlanReason::stale_generation && !plan.changed);
    }
    // Non-finite derived sums fail closed (finite inputs can still overflow a double).
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 1000);
        const double huge = 1e308;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 10, true, huge),
                  make_expert(1, 2, "gpu", 10, true, huge)});
        ExpertPlan plan;
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
        req.experts.pop_back();
        REQUIRE(plan_expert_residency(req, plan, err));
        CHECK(near(plan.baseline_value_ns, huge));
    }
    // Huge decayed-heat product -> non-finite policy score is rejected fail-closed.
    {
        ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::decayed_heat, 1000);
        cfg.time_fast_weight = 1e308;
        ExpertPlanRequest req = make_request(
            cfg, {make_expert(1, 1, "gpu", 10, false, 10)});
        req.experts[0].heat_time_fast = 1e308;
        ExpertPlan plan;
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
    }
}

static void validation_errors() {
    std::string err;
    ExpertPlanRequest good = make_request(base_config(ExpertPlanPolicy::legacy_lru, 100),
                                          {make_expert(1, 1, "gpu", 50, false, 10)});
    CHECK(validate_plan_request(good, err));
    ExpertPlan plan;

    auto expects_invalid = [&](const ExpertPlanRequest& req) {
        err.clear();
        const bool ok = validate_plan_request(req, err);
        CHECK(!ok && !err.empty());
        ExpertPlan scratch;
        std::string plan_err;
        CHECK(!plan_expert_residency(req, scratch, plan_err));
        CHECK(!scratch.valid && !scratch.changed);
        CHECK(scratch.admits.empty() && scratch.evicts.empty() && scratch.shortlist.empty());
    };

    ExpertPlanRequest bad = good;
    bad.config.capacity_bytes = 0;
    expects_invalid(bad);
    bad = good;
    bad.config.shortlist_limit = 0;
    expects_invalid(bad);
    bad = good;
    bad.config.shortlist_limit = kExpertPlanMaxShortlist + 1;
    expects_invalid(bad);
    bad = good;
    bad.config.admit_hysteresis_ns = -1.0;
    expects_invalid(bad);
    bad = good;
    bad.config.evict_hysteresis_ns = std::numeric_limits<double>::quiet_NaN();
    expects_invalid(bad);
    bad = good;
    bad.config.time_fast_weight = -1.0;
    expects_invalid(bad);
    bad = good;
    bad.config.policy = ExpertPlanPolicy::decayed_heat;
    expects_invalid(bad);  // zero heat-weight sum
    bad.config.policy = ExpertPlanPolicy::legacy_lru;
    CHECK(validate_plan_request(bad, err));  // weights not required outside decayed_heat
    bad = good;
    bad.config.policy = static_cast<ExpertPlanPolicy>(99);
    expects_invalid(bad);
    bad = good;
    bad.experts[0].device_id.clear();
    expects_invalid(bad);
    bad = good;
    bad.experts[0].alloc_bytes = 0;
    expects_invalid(bad);
    bad = make_request(good.config, {make_expert(1, 1, "gpu", 50, false, 10)});
    bad.experts[0].pinned = true;
    expects_invalid(bad);
    bad = make_request(good.config, {make_expert(1, 1, "gpu", 50, true, 10)});
    bad.experts[0].migration_cost_ns = 1.0;
    expects_invalid(bad);
    bad = make_request(good.config,
                       {make_expert(1, 1, "gpu", 50, false, 10),
                        make_expert(1, 1, "gpu", 50, false, 20)});
    expects_invalid(bad);
    bad = make_request(good.config,
                       {make_expert(1, 1, "gpu-a", 50, false, 10),
                        make_expert(1, 2, "gpu-b", 50, false, 10)});
    expects_invalid(bad);  // mixed device_id with one pooled capacity rejected
    bad = make_request(good.config,
                       {make_expert(1, 1, "gpu-a", 50, false, 10),
                        make_expert(1, 1, "gpu-b", 50, false, 10)});
    expects_invalid(bad);  // same key on different devices rejected
    bad = good;
    bad.experts[0].benefit_ns = -1.0;
    expects_invalid(bad);
    bad = good;
    bad.experts[0].uncertainty_ns = std::numeric_limits<double>::infinity();
    expects_invalid(bad);
    bad = good;
    bad.experts[0].static_priority = std::numeric_limits<double>::quiet_NaN();
    expects_invalid(bad);
    bad = make_request(good.config, {make_expert(1, 1, "gpu", 150, true, 10)});
    expects_invalid(bad);  // resident bytes exceed capacity
    // Code strings.
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::legacy_lru)) == "LEGACY_LRU");
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::static_profile)) ==
          "STATIC_PROFILE");
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::lfu)) == "LFU");
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::decayed_heat)) == "DECAYED_HEAT");
    CHECK(std::string(expert_plan_policy_code(ExpertPlanPolicy::cost_per_byte)) ==
          "COST_PER_BYTE");
    CHECK(std::string(expert_plan_policy_code(static_cast<ExpertPlanPolicy>(99))) == "UNKNOWN");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::accept)) == "ACCEPT");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::no_gain)) == "NO_GAIN");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::insufficient_stats)) ==
          "INSUFFICIENT_STATS");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::kv_pressure)) == "KV_PRESSURE");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::link_pressure)) ==
          "LINK_PRESSURE");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::cooldown)) == "COOLDOWN");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::protected_expert)) ==
          "PROTECTED");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::stale_generation)) ==
          "STALE_GENERATION");
    CHECK(std::string(expert_plan_reason_code(ExpertPlanReason::budget)) == "BUDGET");
}

static void deterministic_ties_and_shuffle() {
    std::string err;
    ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 30);
    cfg.shortlist_limit = 8;
    std::vector<ExpertPlanExpert> experts = {
        make_expert(1, 1, "gpu", 10, true, 20),
        make_expert(1, 2, "gpu", 10, true, 20),
        make_expert(2, 1, "gpu", 10, true, 20),
        make_expert(2, 2, "gpu", 10, false, 40),
        make_expert(2, 3, "gpu", 10, false, 40),
        make_expert(1, 3, "gpu", 10, false, 40),
    };
    ExpertPlanRequest req = make_request(cfg, experts);
    ExpertPlan first;
    REQUIRE(plan_expert_residency(req, first, err));
    CHECK(first.changed);
    // Repeat with reversed and rotated order: identical ordered plans.
    for (int round = 0; round < 3; ++round) {
        std::reverse(req.experts.begin(), req.experts.end());
        if (round == 1) std::rotate(req.experts.begin(), req.experts.begin() + 2, req.experts.end());
        ExpertPlan next;
        REQUIRE(plan_expert_residency(req, next, err));
        CHECK(next.changed == first.changed);
        CHECK(next.reason == first.reason);
        CHECK(next.admitted_count == first.admitted_count);
        CHECK(next.evicted_count == first.evicted_count);
        CHECK(next.shortlist.size() == first.shortlist.size());
        for (size_t i = 0; i < next.shortlist.size(); ++i) {
            CHECK(next.shortlist[i].layer_id == first.shortlist[i].layer_id);
            CHECK(next.shortlist[i].expert_id == first.shortlist[i].expert_id);
            CHECK(next.shortlist[i].device_id == first.shortlist[i].device_id);
            CHECK(near(next.shortlist[i].score, first.shortlist[i].score));
            CHECK(next.shortlist[i].reason == first.shortlist[i].reason);
        }
        REQUIRE(next.admits.size() == first.admits.size());
        REQUIRE(next.evicts.size() == first.evicts.size());
        for (size_t i = 0; i < next.admits.size(); ++i) {
            CHECK(next.admits[i].layer_id == first.admits[i].layer_id);
            CHECK(next.admits[i].expert_id == first.admits[i].expert_id);
            CHECK(near(next.admits[i].net_gain_ns, first.admits[i].net_gain_ns));
        }
        for (size_t i = 0; i < next.evicts.size(); ++i) {
            CHECK(next.evicts[i].layer_id == first.evicts[i].layer_id);
            CHECK(next.evicts[i].expert_id == first.evicts[i].expert_id);
        }
        CHECK(near(next.net_gain_ns, first.net_gain_ns));
    }
}

static void scenario_cold_phase_churn() {
    std::string err;
    // Cold start: unknown stats keep legacy placement (no admission), then known
    // positive candidates fill free capacity; evicted rows with remigration cost do
    // not bounce back on the next plan (no thrash/churn).
    ExpertPlanConfig cfg = base_config(ExpertPlanPolicy::cost_per_byte, 100);
    std::vector<ExpertPlanExpert> experts = {
        make_expert(1, 1, "gpu", 50, false, 200),
        make_expert(1, 2, "gpu", 50, false, 100),
    };
    for (auto& e : experts) e.cost_known = false;
    ExpertPlanRequest req = make_request(cfg, experts);
    ExpertPlan plan;
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(!plan.changed && plan.reason == ExpertPlanReason::insufficient_stats);
    for (auto& e : req.experts) e.cost_known = true;
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(plan.changed && plan.admitted_count == 2);
    // Apply plan to the test state: both are now resident and occupy capacity.
    for (auto& e : req.experts) e.resident = true;
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(!plan.changed && plan.reason == ExpertPlanReason::no_gain);

    // Phase change: a new hotter candidate replaces the lowest-density resident, and
    // the evicted row with a positive remigration cost is not re-admitted next epoch.
    req.experts.push_back(make_expert(2, 1, "gpu", 50, false, 500));
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(plan.changed && plan.admitted_count == 1 && plan.evicted_count == 1);
    REQUIRE(plan.evicts.size() == 1);
    CHECK(plan.evicts[0].expert_id == 2);
    for (auto& e : req.experts) {
        if (e.layer_id == 1 && e.expert_id == 2) {
            e.resident = false;
            e.migration_cost_ns = 500;  // re-admitting after eviction costs too much
            e.benefit_ns = 100;
        } else if (e.layer_id == 2 && e.expert_id == 1) {
            e.resident = true;
        }
    }
    REQUIRE(plan_expert_residency(req, plan, err));
    CHECK(!plan.changed);
    CHECK(plan.admits.empty() && plan.evicts.empty());
}

static void fail_closed_planning_output() {
    std::string err;
    ExpertPlan plan;
    // Seed a stale successful plan to ensure failed calls reset the caller output.
    plan.valid = true;
    plan.changed = true;
    plan.reason = ExpertPlanReason::accept;
    plan.admits.push_back(ExpertPlanMove{1, 9, "gpu", 10, 1.0, 1.0});
    plan.evicts.push_back(ExpertPlanMove{1, 8, "gpu", 10, 1.0, 0.0});
    plan.shortlist.push_back(ExpertPlanDecision{1, 9, "gpu", 1.0, ExpertPlanReason::accept});

    // Non-finite policy score from finite inputs (decayed heat product overflow).
    {
        ExpertPlanRequest req = make_request(
            base_config(ExpertPlanPolicy::decayed_heat, 100),
            {make_expert(1, 1, "gpu", 10, false, 10)});
        req.config.time_fast_weight = 1e308;
        req.config.time_slow_weight = 0.0;
        req.config.rounds_fast_weight = 0.0;
        req.config.rounds_slow_weight = 0.0;
        req.experts[0].heat_time_fast = 1e308;
        err.clear();
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
        CHECK(!plan.valid && !plan.changed);
        CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
        CHECK(plan.admitted_count == 0 && plan.evicted_count == 0);
    }
    // Baseline value overflow from two finite huge residents.
    {
        const double huge = 1e308;
        ExpertPlanRequest req = make_request(
            base_config(ExpertPlanPolicy::cost_per_byte, 1000),
            {make_expert(1, 1, "gpu", 10, true, huge),
             make_expert(1, 2, "gpu", 10, true, huge)});
        err.clear();
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
        CHECK(!plan.valid && !plan.changed);
        CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
    }
    // Overflow after the first admission fits: no partial valid plan may escape.
    {
        const double huge = 1.5e308;
        ExpertPlanRequest req = make_request(
            base_config(ExpertPlanPolicy::cost_per_byte, 100),
            {make_expert(1, 1, "gpu", 50, false, huge),
             make_expert(1, 2, "gpu", 50, false, huge)});
        req.config.max_migration_bytes = 100;
        err.clear();
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
        CHECK(!plan.valid && !plan.changed);
        CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
        CHECK(plan.admitted_count == 0 && plan.evicted_count == 0);
        CHECK(plan.admitted_bytes == 0 && plan.evicted_bytes == 0);
    }
    // Mixed-device pool is rejected by validation and planning fail-closed.
    {
        ExpertPlanRequest req = make_request(
            base_config(ExpertPlanPolicy::cost_per_byte, 100),
            {make_expert(1, 1, "gpu-a", 100, true, 10),
             make_expert(1, 2, "gpu-b", 100, false, 500)});
        err.clear();
        CHECK(!validate_plan_request(req, err));
        CHECK(!err.empty());
        err.clear();
        CHECK(!plan_expert_residency(req, plan, err));
        CHECK(!err.empty());
        CHECK(!plan.valid && !plan.changed);
        CHECK(plan.admits.empty() && plan.evicts.empty() && plan.shortlist.empty());
    }
}

int main() {
    const struct {
        const char* name;
        void (*fn)();
    } tests[] = {
        {"no_op_legacy_plan", no_op_legacy_plan},
        {"policy_scores_and_ordering", policy_scores_and_ordering},
        {"capacity_and_hysteresis", capacity_and_hysteresis},
        {"exact_small_optimum", exact_small_optimum},
        {"bounded_shortlist_and_budget", bounded_shortlist_and_budget},
        {"protection_gates", protection_gates},
        {"stale_and_unknown_fail_closed", stale_and_unknown_fail_closed},
        {"validation_errors", validation_errors},
        {"deterministic_ties_and_shuffle", deterministic_ties_and_shuffle},
        {"scenario_cold_phase_churn", scenario_cold_phase_churn},
        {"fail_closed_planning_output", fail_closed_planning_output},
    };
    for (const auto& test : tests) {
        const int before = g_fail;
        ++g_run;
        test.fn();
        if (g_fail == before) ++g_passed;
        std::printf("%s %s\n", g_fail == before ? "PASS" : "FAIL", test.name);
    }
    std::printf("summary %d/%d passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
