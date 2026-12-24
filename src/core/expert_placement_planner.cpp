// src/core/expert_placement_planner.cpp - pure CBO-06 residency planning step.
#include "basalt/core/expert_placement_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-expert-placement-planner-v1";

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_policy(ExpertPlanPolicy policy) {
    switch (policy) {
        case ExpertPlanPolicy::no_op:
        case ExpertPlanPolicy::legacy_lru:
        case ExpertPlanPolicy::static_profile:
        case ExpertPlanPolicy::lfu:
        case ExpertPlanPolicy::decayed_heat:
        case ExpertPlanPolicy::cost_per_byte:
            return true;
    }
    return false;
}

bool checked_add_bytes(uint64_t& acc, uint64_t value, const char* what, std::string& err) {
    if (std::numeric_limits<uint64_t>::max() - acc < value) {
        err = std::string("byte accounting overflow in ") + what;
        return false;
    }
    acc += value;
    return true;
}

bool checked_double(long double value, double& out, const char* what, std::string& err) {
    const long double max_d = static_cast<long double>(std::numeric_limits<double>::max());
    if (!std::isfinite(value) || std::fabs(value) > max_d) {
        err = std::string("non-finite derived ") + what;
        return false;
    }
    out = static_cast<double>(value);
    return true;
}

using Key = std::tuple<uint32_t, uint32_t, std::string>;

Key key_of(const ExpertPlanExpert& e) { return {e.layer_id, e.expert_id, e.device_id}; }

bool key_less(const ExpertPlanExpert* a, const ExpertPlanExpert* b) {
    return key_of(*a) < key_of(*b);
}

// Conservative horizon value of an already resident priced row; unpriced rows
// contribute no claimable value. Negative (uncertainty > benefit) is floored at 0.
long double conservative_value(const ExpertPlanExpert& e) {
    if (!e.cost_known) return 0.0L;
    const long double value =
        static_cast<long double>(e.benefit_ns) - static_cast<long double>(e.uncertainty_ns);
    return value > 0.0L ? value : 0.0L;
}

// Policy ranking score; unit is policy-specific (rounds, priority, decayed rows or
// ns/byte for cost_per_byte). Never used as an acceptance gate.
long double policy_score(const ExpertPlanExpert& e, const ExpertPlanConfig& config) {
    switch (config.policy) {
        case ExpertPlanPolicy::no_op:
            return 0.0L;
        case ExpertPlanPolicy::legacy_lru:
            return static_cast<long double>(e.last_used_round);
        case ExpertPlanPolicy::static_profile:
            return static_cast<long double>(e.static_priority);
        case ExpertPlanPolicy::lfu:
            return static_cast<long double>(e.selected_rounds_total);
        case ExpertPlanPolicy::decayed_heat:
            return static_cast<long double>(config.time_fast_weight) * e.heat_time_fast +
                   static_cast<long double>(config.time_slow_weight) * e.heat_time_slow +
                   static_cast<long double>(config.rounds_fast_weight) * e.heat_rounds_fast +
                   static_cast<long double>(config.rounds_slow_weight) * e.heat_rounds_slow;
        case ExpertPlanPolicy::cost_per_byte: {
            long double value = 0.0L;
            if (e.resident) {
                value = conservative_value(e);
            } else if (e.cost_known) {
                value = static_cast<long double>(e.benefit_ns) -
                        static_cast<long double>(e.uncertainty_ns) -
                        static_cast<long double>(e.migration_cost_ns);
            }
            return value / static_cast<long double>(e.alloc_bytes);
        }
    }
    return 0.0L;
}

bool validate_plan_request_impl(const ExpertPlanRequest& request, std::string& err,
                                uint64_t& resident_bytes) {
    const ExpertPlanConfig& c = request.config;
    if (!valid_policy(c.policy)) {
        err = "unknown expert plan policy";
        return false;
    }
    if (c.capacity_bytes == 0) {
        err = "capacity_bytes must be > 0";
        return false;
    }
    if (c.shortlist_limit == 0 || c.shortlist_limit > kExpertPlanMaxShortlist) {
        err = "shortlist_limit must be in [1, " + std::to_string(kExpertPlanMaxShortlist) + "]";
        return false;
    }
    if (!finite_nonneg(c.admit_hysteresis_ns) || !finite_nonneg(c.evict_hysteresis_ns)) {
        err = "admit/evict hysteresis must be finite and >= 0";
        return false;
    }
    if (!finite_nonneg(c.time_fast_weight) || !finite_nonneg(c.time_slow_weight) ||
        !finite_nonneg(c.rounds_fast_weight) || !finite_nonneg(c.rounds_slow_weight)) {
        err = "heat weights must be finite and >= 0";
        return false;
    }
    if (c.policy == ExpertPlanPolicy::decayed_heat) {
        const long double sum = static_cast<long double>(c.time_fast_weight) +
                                c.time_slow_weight + c.rounds_fast_weight + c.rounds_slow_weight;
        if (!std::isfinite(sum) || !(sum > 0.0L)) {
            err = "decayed_heat requires finite positive heat-weight sum";
            return false;
        }
    }

    std::vector<const ExpertPlanExpert*> sorted;
    sorted.reserve(request.experts.size());
    resident_bytes = 0;
    std::string request_device_id;
    for (const ExpertPlanExpert& e : request.experts) {
        if (e.device_id.empty()) {
            err = "expert device_id must be non-empty";
            return false;
        }
        if (request_device_id.empty()) {
            request_device_id = e.device_id;
        } else if (e.device_id != request_device_id) {
            err = "all experts must share one device_id per plan request";
            return false;
        }
        if (e.alloc_bytes == 0) {
            err = "expert alloc_bytes must be > 0";
            return false;
        }
        if (e.pinned && !e.resident) {
            err = "pinned expert must be resident";
            return false;
        }
        if (e.resident && e.migration_cost_ns != 0.0) {
            err = "resident expert migration_cost_ns must be 0";
            return false;
        }
        if (!finite_nonneg(e.static_priority) || !finite_nonneg(e.heat_time_fast) ||
            !finite_nonneg(e.heat_time_slow) || !finite_nonneg(e.heat_rounds_fast) ||
            !finite_nonneg(e.heat_rounds_slow) || !finite_nonneg(e.benefit_ns) ||
            !finite_nonneg(e.migration_cost_ns) || !finite_nonneg(e.uncertainty_ns)) {
            err = "expert numeric fields must be finite and >= 0";
            return false;
        }
        if (e.resident && !checked_add_bytes(resident_bytes, e.alloc_bytes, "resident_bytes", err)) {
            return false;
        }
        sorted.push_back(&e);
    }
    std::sort(sorted.begin(), sorted.end(), key_less);
    for (size_t i = 1; i < sorted.size(); ++i) {
        if (key_of(*sorted[i - 1]) == key_of(*sorted[i])) {
            err = "duplicate expert key";
            return false;
        }
    }
    if (resident_bytes > c.capacity_bytes) {
        err = "current resident bytes exceed capacity_bytes";
        return false;
    }
    return true;
}

struct EvictionEntry {
    const ExpertPlanExpert* expert = nullptr;
    double score = 0.0;
    long double value = 0.0L;
    bool live = true;
};

}  // namespace

const char* expert_planner_schema_version() { return kSchema; }

const char* expert_plan_policy_code(ExpertPlanPolicy policy) {
    switch (policy) {
        case ExpertPlanPolicy::no_op:
            return "NO_OP";
        case ExpertPlanPolicy::legacy_lru:
            return "LEGACY_LRU";
        case ExpertPlanPolicy::static_profile:
            return "STATIC_PROFILE";
        case ExpertPlanPolicy::lfu:
            return "LFU";
        case ExpertPlanPolicy::decayed_heat:
            return "DECAYED_HEAT";
        case ExpertPlanPolicy::cost_per_byte:
            return "COST_PER_BYTE";
    }
    return "UNKNOWN";
}

const char* expert_plan_reason_code(ExpertPlanReason reason) {
    switch (reason) {
        case ExpertPlanReason::legacy:
            return "LEGACY";
        case ExpertPlanReason::accept:
            return "ACCEPT";
        case ExpertPlanReason::no_gain:
            return "NO_GAIN";
        case ExpertPlanReason::insufficient_stats:
            return "INSUFFICIENT_STATS";
        case ExpertPlanReason::kv_pressure:
            return "KV_PRESSURE";
        case ExpertPlanReason::link_pressure:
            return "LINK_PRESSURE";
        case ExpertPlanReason::cooldown:
            return "COOLDOWN";
        case ExpertPlanReason::protected_expert:
            return "PROTECTED";
        case ExpertPlanReason::stale_generation:
            return "STALE_GENERATION";
        case ExpertPlanReason::budget:
            return "BUDGET";
    }
    return "UNKNOWN";
}

bool validate_plan_request(const ExpertPlanRequest& request, std::string& err) {
    uint64_t resident_bytes = 0;
    return validate_plan_request_impl(request, err, resident_bytes);
}

bool plan_expert_residency(const ExpertPlanRequest& request, ExpertPlan& out, std::string& err) {
    err.clear();
    out = ExpertPlan{};
    const ExpertPlanConfig& c = request.config;
    uint64_t resident_bytes = 0;
    if (!validate_plan_request_impl(request, err, resident_bytes)) return false;

    ExpertPlan plan{};
    plan.policy = c.policy;
    plan.stats_generation = request.stats_generation;
    plan.budget_generation = request.budget_generation;
    plan.current_resident_bytes = resident_bytes;
    plan.resulting_resident_bytes = resident_bytes;

    long double baseline_value = 0.0L;
    for (const ExpertPlanExpert& e : request.experts) {
        if (e.resident) baseline_value += conservative_value(e);
    }
    long double planned_value = baseline_value;
    long double migration_cost = 0.0L;

    auto finish = [&](ExpertPlanReason reason) -> bool {
        plan.reason = reason;
        if (!checked_double(baseline_value, plan.baseline_value_ns, "baseline_value_ns", err)) {
            return false;
        }
        if (!checked_double(planned_value, plan.planned_value_ns, "planned_value_ns", err)) {
            return false;
        }
        if (!checked_double(migration_cost, plan.migration_cost_ns, "migration_cost_ns", err)) {
            return false;
        }
        return checked_double(planned_value - baseline_value - migration_cost, plan.net_gain_ns,
                              "net_gain_ns", err);
    };

    // The caller-visible output is reset above and replaced only on success so a
    // failed planning call never exposes valid=true or partial moves/counts.
    auto commit = [&](bool ok) -> bool {
        if (!ok) return false;
        plan.valid = true;
        out = std::move(plan);
        return true;
    };

    // Fail-closed gates: stale stats/budget generation or measured foreground link
    // pressure keep the current residency untouched.
    if (request.stats_generation != request.expected_stats_generation ||
        request.budget_generation != request.expected_budget_generation) {
        return commit(finish(ExpertPlanReason::stale_generation));
    }
    if (c.link_pressure) return commit(finish(ExpertPlanReason::link_pressure));
    if (c.policy == ExpertPlanPolicy::no_op) return commit(finish(ExpertPlanReason::legacy));

    // Precompute checked policy scores (overflow/finite guard).
    std::vector<const ExpertPlanExpert*> absent;
    std::vector<EvictionEntry> eviction_pool;
    for (const ExpertPlanExpert& e : request.experts) {
        double score = 0.0;
        if (!checked_double(policy_score(e, c), score, "policy_score", err)) return false;
        if (e.resident) {
            const bool evictable = !e.pinned && !e.protected_hot && !e.in_use && !e.cooldown &&
                                   e.cost_known;
            if (evictable) eviction_pool.push_back(EvictionEntry{&e, score, conservative_value(e), true});
        } else {
            absent.push_back(&e);
        }
    }

    // Deterministic shortlist order: score descending, then catalog key ascending.
    const auto by_score_desc = [](const std::pair<const ExpertPlanExpert*, double>& a,
                                  const std::pair<const ExpertPlanExpert*, double>& b) {
        if (a.second != b.second) return a.second > b.second;
        return key_less(a.first, b.first);
    };
    std::vector<std::pair<const ExpertPlanExpert*, double>> ranked_absent;
    ranked_absent.reserve(absent.size());
    for (const ExpertPlanExpert* e : absent) {
        double score = 0.0;
        if (!checked_double(policy_score(*e, c), score, "policy_score", err)) return false;
        ranked_absent.emplace_back(e, score);
    }
    std::sort(ranked_absent.begin(), ranked_absent.end(), by_score_desc);
    const size_t shortlisted = std::min(ranked_absent.size(), c.shortlist_limit);
    plan.shortlist_count = shortlisted;
    plan.truncated_absent_count = ranked_absent.size() - shortlisted;
    plan.shortlist.reserve(shortlisted);

    // Eviction heap order: lowest score first, then catalog key ascending.
    std::sort(eviction_pool.begin(), eviction_pool.end(),
              [](const EvictionEntry& a, const EvictionEntry& b) {
                  if (a.score != b.score) return a.score < b.score;
                  return key_less(a.expert, b.expert);
              });

    uint64_t current_bytes = resident_bytes;
    uint64_t admitted_count = 0;
    uint64_t admitted_bytes = 0;
    uint64_t evicted_count = 0;
    uint64_t evicted_bytes = 0;

    for (size_t rank = 0; rank < shortlisted; ++rank) {
        const ExpertPlanExpert& cand = *ranked_absent[rank].first;
        const double cand_score = ranked_absent[rank].second;
        ExpertPlanDecision decision;
        decision.layer_id = cand.layer_id;
        decision.expert_id = cand.expert_id;
        decision.device_id = cand.device_id;
        decision.score = cand_score;

        if (cand.in_use) {
            decision.reason = ExpertPlanReason::protected_expert;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }
        if (cand.cooldown) {
            decision.reason = ExpertPlanReason::cooldown;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }
        if (!cand.cost_known) {
            decision.reason = ExpertPlanReason::insufficient_stats;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }

        const long double benefit = static_cast<long double>(cand.benefit_ns);
        const long double uncertainty = static_cast<long double>(cand.uncertainty_ns);
        const long double migration = static_cast<long double>(cand.migration_cost_ns);
        const long double admit_net = benefit - uncertainty - migration;
        const long double admit_hysteresis = static_cast<long double>(c.admit_hysteresis_ns);
        const long double evict_hysteresis = static_cast<long double>(c.evict_hysteresis_ns);
        if (!(admit_net > admit_hysteresis)) {
            decision.reason = ExpertPlanReason::no_gain;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }

        // Per-epoch migration budgets; 0 freezes admissions.
        if (admitted_count >= c.max_admissions ||
            cand.alloc_bytes > c.max_migration_bytes - admitted_bytes) {
            decision.reason = ExpertPlanReason::budget;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }

        // Capacity and one-for-many victims among live original evictable residents.
        uint64_t free_bytes = c.capacity_bytes - current_bytes;
        std::vector<size_t> victim_indices;
        long double victim_loss = 0.0L;
        if (free_bytes < cand.alloc_bytes) {
            uint64_t need = cand.alloc_bytes - free_bytes;
            for (size_t i = 0; i < eviction_pool.size() && need > 0; ++i) {
                if (!eviction_pool[i].live) continue;
                victim_indices.push_back(i);
                victim_loss += eviction_pool[i].value;
                const uint64_t freed = eviction_pool[i].expert->alloc_bytes;
                need = freed >= need ? 0 : need - freed;
            }
        }
        if (free_bytes < cand.alloc_bytes && victim_indices.empty()) {
            decision.reason = ExpertPlanReason::kv_pressure;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }
        // Recompute remaining need over selected victims for clarity; if any need
        // remains after every evictable victim, the tier is under pressure.
        {
            uint64_t available = free_bytes;
            for (size_t idx : victim_indices) available += eviction_pool[idx].expert->alloc_bytes;
            if (available < cand.alloc_bytes) {
                decision.reason = ExpertPlanReason::kv_pressure;
                plan.shortlist.push_back(std::move(decision));
                continue;
            }
        }
        const long double gate =
            admit_hysteresis + (victim_indices.empty() ? 0.0L : evict_hysteresis);
        const long double total_gain = admit_net - victim_loss;
        if (!(total_gain > gate)) {
            decision.reason = ExpertPlanReason::no_gain;
            plan.shortlist.push_back(std::move(decision));
            continue;
        }

        // Accept: apply in working state. New admits are not evicted in this epoch.
        for (size_t idx : victim_indices) {
            EvictionEntry& victim = eviction_pool[idx];
            victim.live = false;
            if (!checked_add_bytes(evicted_bytes, victim.expert->alloc_bytes, "evicted_bytes", err)) {
                return false;
            }
            current_bytes -= victim.expert->alloc_bytes;
            planned_value -= victim.value;
            ++evicted_count;
            ExpertPlanMove move;
            move.layer_id = victim.expert->layer_id;
            move.expert_id = victim.expert->expert_id;
            move.device_id = victim.expert->device_id;
            move.alloc_bytes = victim.expert->alloc_bytes;
            move.score = victim.score;
            move.net_gain_ns = 0.0;
            plan.evicts.push_back(std::move(move));
        }
        if (!checked_add_bytes(current_bytes, cand.alloc_bytes, "current_bytes", err) ||
            !checked_add_bytes(admitted_bytes, cand.alloc_bytes, "admitted_bytes", err)) {
            return false;
        }
        ++admitted_count;
        const long double candidate_value = std::max(0.0L, benefit - uncertainty);
        planned_value += candidate_value;
        migration_cost += migration;
        ExpertPlanMove move;
        move.layer_id = cand.layer_id;
        move.expert_id = cand.expert_id;
        move.device_id = cand.device_id;
        move.alloc_bytes = cand.alloc_bytes;
        move.score = cand_score;
        if (!checked_double(total_gain, move.net_gain_ns, "move net_gain_ns", err)) return false;
        plan.admits.push_back(std::move(move));

        decision.reason = ExpertPlanReason::accept;
        plan.shortlist.push_back(std::move(decision));
    }

    const auto move_less = [](const ExpertPlanMove& a, const ExpertPlanMove& b) {
        return std::make_tuple(a.layer_id, a.expert_id, a.device_id) <
               std::make_tuple(b.layer_id, b.expert_id, b.device_id);
    };
    std::sort(plan.admits.begin(), plan.admits.end(), move_less);
    std::sort(plan.evicts.begin(), plan.evicts.end(), move_less);

    plan.changed = !plan.admits.empty();
    plan.admitted_count = admitted_count;
    plan.evicted_count = evicted_count;
    plan.admitted_bytes = admitted_bytes;
    plan.evicted_bytes = evicted_bytes;
    plan.resulting_resident_bytes = resident_bytes - evicted_bytes + admitted_bytes;

    if (plan.changed) return commit(finish(ExpertPlanReason::accept));

    // No-change summary reason precedence (per-candidate reasons are authoritative).
    bool saw_budget = false, saw_pressure = false, saw_stats = false, saw_cooldown = false,
         saw_protected = false;
    for (const ExpertPlanDecision& d : plan.shortlist) {
        switch (d.reason) {
            case ExpertPlanReason::budget:
                saw_budget = true;
                break;
            case ExpertPlanReason::kv_pressure:
                saw_pressure = true;
                break;
            case ExpertPlanReason::insufficient_stats:
                saw_stats = true;
                break;
            case ExpertPlanReason::cooldown:
                saw_cooldown = true;
                break;
            case ExpertPlanReason::protected_expert:
                saw_protected = true;
                break;
            default:
                break;
        }
    }
    ExpertPlanReason summary = ExpertPlanReason::no_gain;
    if (saw_budget) {
        summary = ExpertPlanReason::budget;
    } else if (saw_pressure) {
        summary = ExpertPlanReason::kv_pressure;
    } else if (saw_stats) {
        summary = ExpertPlanReason::insufficient_stats;
    } else if (saw_cooldown) {
        summary = ExpertPlanReason::cooldown;
    } else if (saw_protected) {
        summary = ExpertPlanReason::protected_expert;
    }
    return commit(finish(summary));
}

}  // namespace basalt::core
