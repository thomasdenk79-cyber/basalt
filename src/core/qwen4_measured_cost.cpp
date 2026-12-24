// src/core/qwen4_measured_cost.cpp - host-only CBO-06 Qwen4 measured-cost adapter.
#include "basalt/core/qwen4_measured_cost.hpp"

#include <cmath>
#include <map>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-qwen4-measured-cost-v1";

bool valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

void reset_result(Qwen4MeasuredCostResult& out) {
    out = Qwen4MeasuredCostResult{};
}

using ExpertKey = std::pair<uint32_t, uint32_t>;

}  // namespace

const char* qwen4_measured_cost_schema_version() { return kSchema; }

bool build_qwen4_measured_cost_plan(const Qwen4TierViewInput& input,
                                   const StatsSnapshot& stats,
                                   const SystemStatsSnapshot& system,
                                   const Qwen4MeasuredCostConfig& config,
                                   Qwen4MeasuredCostResult& out, std::string& err) {
    err.clear();
    reset_result(out);
    if (!valid_phase(config.phase)) {
        err = "selected phase is invalid";
        return false;
    }
    if (stats.overflow_count != 0) {
        err = "expert stats snapshot reported overflow";
        return false;
    }
    if (stats.generation != config.expected_stats_generation) {
        err = "stale expert stats generation";
        return false;
    }
    if (stats.epoch != config.expected_stats_epoch) {
        err = "stale expert stats epoch";
        return false;
    }
    if (system.overflow_count != 0) {
        err = "system stats snapshot reported overflow";
        return false;
    }
    if (system.generation != config.expected_system_generation) {
        err = "stale system stats generation";
        return false;
    }
    if (system.stats_epoch != config.expected_system_stats_epoch) {
        err = "stale system stats epoch";
        return false;
    }
    if (config.route_template.model_id != input.model_id) {
        err = "route template model_id must match owner input model_id";
        return false;
    }
    if (config.route_template.phase != config.phase) {
        err = "route template phase must match measured cost phase";
        return false;
    }
    if (config.route_template.local_device_id != config.adapter.device_id) {
        err = "route template local_device_id must match adapter device_id";
        return false;
    }
    if (config.route_template.expected_distinct_loads != 0.0 ||
        config.route_template.expected_routed_rows != 0.0 ||
        config.route_template.confidence != 0.0) {
        err = "route template demand/confidence fields must be zero (computed per row)";
        return false;
    }

    Qwen4OwnerSnapshot owner;
    if (!build_qwen4_owner_snapshot(input, owner, err)) return false;

    ExpertPlanRequest base;
    if (!build_qwen4_plan_request(input, config.adapter, base, err)) return false;

    std::map<uint32_t, uint64_t> rounds_by_layer;
    for (const ExpertRoundStats& round : stats.rounds) {
        if (round.phase != config.phase) continue;
        if (round.round_id == 0) {
            err = "stats round row has zero round_id";
            return false;
        }
        if (!rounds_by_layer.emplace(round.layer_id, round.round_id).second) {
            err = "duplicate stats round rows for one layer/phase";
            return false;
        }
    }

    std::map<ExpertKey, const ExpertStats*> stats_by_key;
    for (const ExpertStats& row : stats.experts) {
        if (row.phase != config.phase) continue;
        if (!stats_by_key.emplace(ExpertKey{row.layer_id, row.expert_id}, &row).second) {
            err = "duplicate expert stats rows for one layer/expert/phase";
            return false;
        }
    }

    std::map<ExpertKey, bool> expected_keys;
    for (const ExpertPlanExpert& row : base.experts) {
        expected_keys.emplace(ExpertKey{row.layer_id, row.expert_id}, true);
    }
    for (const auto& entry : stats_by_key) {
        if (expected_keys.find(entry.first) == expected_keys.end()) {
            err = "stats expert row is not present in the owner catalog";
            return false;
        }
    }

    std::vector<ExpertPlanExpert> stats_rows;
    stats_rows.reserve(base.experts.size());
    std::vector<RouteCostEstimate> estimates;
    estimates.reserve(base.experts.size());
    std::vector<Qwen4MeasuredCostRow> rows;
    rows.reserve(base.experts.size());

    for (const ExpertPlanExpert& base_row : base.experts) {
        const ExpertKey key{base_row.layer_id, base_row.expert_id};
        const auto stats_it = stats_by_key.find(key);
        if (stats_it == stats_by_key.end()) {
            err = "missing expert stats row for selected phase";
            return false;
        }
        const auto round_it = rounds_by_layer.find(base_row.layer_id);
        if (round_it == rounds_by_layer.end()) {
            err = "missing shared (layer, phase) round row";
            return false;
        }

        Qwen4MeasuredCostRow row;
        row.layer_id = base_row.layer_id;
        row.expert_id = base_row.expert_id;
        row.observed_rounds = round_it->second;
        const ExpertStats& expert_stats = *stats_it->second;
        if (!forecast_demand_from_stats(expert_stats, row.observed_rounds, config.demand,
                                        row.forecast, err)) {
            return false;
        }
        RouteCostRequest route = config.route_template;
        route.expected_distinct_loads = row.forecast.expected_distinct_loads;
        route.expected_routed_rows = row.forecast.expected_routed_rows;
        route.confidence = row.forecast.confidence;
        if (!estimate_route_cost(route, system, config.estimator, row.estimate, err)) {
            return false;
        }
        ExpertPlanExpert stats_row = base_row;
        if (!apply_expert_stats_to_plan_expert(expert_stats, stats_row, err)) return false;
        stats_rows.push_back(std::move(stats_row));
        estimates.push_back(row.estimate);
        rows.push_back(std::move(row));
    }

    ExpertPlanRequest stats_request = base;
    stats_request.experts = std::move(stats_rows);
    ExpertPlanRequest wired;
    if (!wire_plan_request_from_costs(stats_request, estimates, wired, err)) return false;
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i].priced = wired.experts[i];
    }
    ExpertPlan plan;
    if (!plan_expert_residency(wired, plan, err)) return false;

    Qwen4MeasuredCostResult result;
    result.valid = true;
    result.owner = std::move(owner);
    result.request = std::move(wired);
    result.plan = std::move(plan);
    result.stats_generation = stats.generation;
    result.stats_epoch = stats.epoch;
    result.system_generation = system.generation;
    result.system_stats_epoch = system.stats_epoch;
    result.rows = std::move(rows);
    out = std::move(result);
    return true;
}

}  // namespace basalt::core
