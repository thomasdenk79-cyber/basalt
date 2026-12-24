// src/core/expert_cbo_wiring.cpp - pure CBO-06 replay-fitted cost-gate wiring.
#include "basalt/core/expert_cbo_wiring.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-expert-cost-wiring-v1";

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_candidate_order(const std::vector<CandidateCost>& candidates) {
    static constexpr CostCandidateKind kOrder[5] = {
        CostCandidateKind::local, CostCandidateKind::host_to_gpu,
        CostCandidateKind::cpu_execution, CostCandidateKind::peer_execution,
        CostCandidateKind::peer_weight_copy};
    if (candidates.size() != 5) return false;
    for (size_t i = 0; i < 5; ++i) {
        if (candidates[i].kind != kOrder[i]) return false;
    }
    return true;
}

bool valid_candidate_numbers(const CandidateCost& c) {
    return finite_nonneg(c.nominal_compute_ns) && finite_nonneg(c.conservative_compute_ns) &&
           finite_nonneg(c.nominal_transfer_ns) && finite_nonneg(c.conservative_transfer_ns) &&
           finite_nonneg(c.nominal_ns) && finite_nonneg(c.conservative_ns) &&
           finite_nonneg(c.selected_ns) && finite_nonneg(c.uncertainty_ns) &&
           finite_nonneg(c.horizon_selected_ns) && finite_nonneg(c.transfer_bytes_per_load) &&
           finite_nonneg(c.total_transfer_bytes);
}

void reset_expert(ExpertPlanExpert& out) {
    out = ExpertPlanExpert{};
    out.cost_known = false;
}

}  // namespace

const char* expert_cbo_wiring_schema_version() { return kSchema; }

bool apply_expert_stats_to_plan_expert(const ExpertStats& stats, ExpertPlanExpert& row,
                                       std::string& err) {
    err.clear();
    if (stats.layer_id != row.layer_id || stats.expert_id != row.expert_id) {
        err = "expert stats key does not match planner row";
        return false;
    }
    if (!finite_nonneg(stats.heat_time_fast) || !finite_nonneg(stats.heat_time_slow) ||
        !finite_nonneg(stats.heat_rounds_fast) || !finite_nonneg(stats.heat_rounds_slow)) {
        err = "expert stats heat values must be finite and >= 0";
        return false;
    }
    row.last_used_round = stats.last_used_round;
    row.selected_rounds_total = stats.selected_rounds_total;
    row.heat_time_fast = stats.heat_time_fast;
    row.heat_time_slow = stats.heat_time_slow;
    row.heat_rounds_fast = stats.heat_rounds_fast;
    row.heat_rounds_slow = stats.heat_rounds_slow;
    return true;
}

bool price_plan_expert_from_cost(const ExpertPlanExpert& base, const RouteCostEstimate& estimate,
                                 ExpertPlanExpert& out, std::string& err) {
    reset_expert(out);
    err.clear();
    if (!estimate.valid) {
        err = "route cost estimate is invalid";
        return false;
    }
    if (!finite_nonneg(estimate.expected_distinct_loads) ||
        !(estimate.expected_distinct_loads > 0.0)) {
        err = "route cost estimate expected_distinct_loads must be finite and > 0";
        return false;
    }
    if (!valid_candidate_order(estimate.candidates)) {
        err = "route cost estimate candidates must be the five classes in order";
        return false;
    }
    for (const CandidateCost& candidate : estimate.candidates) {
        if (!valid_candidate_numbers(candidate)) {
            err = "route cost estimate contains non-finite or negative values";
            return false;
        }
    }

    const double loads = estimate.expected_distinct_loads;
    const CandidateCost& local = estimate.candidates[0];
    if (!local.eligible) {
        // Unknown local execution is never treated as zero cost.
        out = base;
        out.benefit_ns = 0.0;
        out.uncertainty_ns = 0.0;
        out.migration_cost_ns = 0.0;
        out.cost_known = false;
        return true;
    }

    const long double local_horizon =
        static_cast<long double>(local.conservative_ns) * static_cast<long double>(loads);
    const long double max_d = static_cast<long double>(std::numeric_limits<double>::max());
    if (!std::isfinite(local_horizon) || local_horizon < 0.0L || local_horizon > max_d) {
        err = "non-finite local conservative horizon ns";
        return false;
    }

    bool have_alt = false;
    long double best_alt = 0.0L;
    for (size_t i = 1; i < estimate.candidates.size(); ++i) {
        const CandidateCost& alt = estimate.candidates[i];
        if (!alt.eligible) continue;
        const long double horizon =
            static_cast<long double>(alt.conservative_ns) * static_cast<long double>(loads);
        if (!std::isfinite(horizon) || horizon < 0.0L || horizon > max_d) {
            err = "non-finite alternative conservative horizon ns";
            return false;
        }
        if (!have_alt || horizon < best_alt) {
            have_alt = true;
            best_alt = horizon;
        }
    }
    const long double benefit = have_alt ? std::max(0.0L, best_alt - local_horizon) : 0.0L;
    if (!std::isfinite(benefit) || benefit > max_d) {
        err = "non-finite derived benefit ns";
        return false;
    }

    long double migration = 0.0L;
    bool cost_known = true;
    if (!base.resident) {
        bool have_path = false;
        long double best_migration = 0.0L;
        for (size_t i = 0; i < estimate.candidates.size(); ++i) {
            const CandidateCost& candidate = estimate.candidates[i];
            if (candidate.kind != CostCandidateKind::host_to_gpu &&
                candidate.kind != CostCandidateKind::peer_weight_copy) {
                continue;
            }
            if (!candidate.eligible) continue;
            const long double extra = static_cast<long double>(candidate.conservative_ns) -
                                      static_cast<long double>(local.conservative_ns);
            if (!std::isfinite(extra)) {
                err = "non-finite migration cost ns";
                return false;
            }
            if (extra < -1e-9L) {
                err = "negative migration cost ns";
                return false;
            }
            const long double clamped = extra > 0.0L ? extra : 0.0L;
            if (!have_path || clamped < best_migration) {
                have_path = true;
                best_migration = clamped;
            }
        }
        if (!have_path) {
            // No measured path to bring weights local: unknown, never zero cost.
            out = base;
            out.benefit_ns = 0.0;
            out.uncertainty_ns = 0.0;
            out.migration_cost_ns = 0.0;
            out.cost_known = false;
            return true;
        }
        migration = best_migration;
    }

    if (!std::isfinite(migration) || migration < 0.0L || migration > max_d) {
        err = "non-finite derived migration cost ns";
        return false;
    }

    out = base;
    out.benefit_ns = static_cast<double>(benefit);
    out.uncertainty_ns = 0.0;
    out.migration_cost_ns = static_cast<double>(migration);
    out.cost_known = cost_known;
    return true;
}

bool wire_plan_request_from_costs(const ExpertPlanRequest& base_request,
                                  const std::vector<RouteCostEstimate>& estimates,
                                  ExpertPlanRequest& out, std::string& err) {
    out = ExpertPlanRequest{};
    err.clear();
    if (estimates.size() != base_request.experts.size()) {
        err = "route estimate count does not match planner expert count";
        return false;
    }
    ExpertPlanRequest result;
    result.config = base_request.config;
    result.stats_generation = base_request.stats_generation;
    result.expected_stats_generation = base_request.expected_stats_generation;
    result.budget_generation = base_request.budget_generation;
    result.expected_budget_generation = base_request.expected_budget_generation;
    result.experts.reserve(base_request.experts.size());
    for (size_t i = 0; i < base_request.experts.size(); ++i) {
        ExpertPlanExpert wired;
        if (!price_plan_expert_from_cost(base_request.experts[i], estimates[i], wired, err)) {
            out = ExpertPlanRequest{};
            return false;
        }
        result.experts.push_back(std::move(wired));
    }
    if (!validate_plan_request(result, err)) {
        out = ExpertPlanRequest{};
        return false;
    }
    out = std::move(result);
    return true;
}

}  // namespace basalt::core
