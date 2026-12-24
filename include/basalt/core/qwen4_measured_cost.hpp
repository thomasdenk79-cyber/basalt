// include/basalt/core/qwen4_measured_cost.hpp - host-only CBO-06 measured-cost
// input adapter for Qwen4 owner views.
//
// Partial CBO-06 CPU-only step joining the accepted Qwen4 tier adapter, the accepted
// CBO-02 immutable ExpertStats snapshot, the accepted CBO-03 immutable
// SystemStatsSnapshot and the accepted CBO-05 estimator / CBO-06 cost-gate wiring.
// It builds one single-device costed ExpertPlanRequest and a dry placement plan for
// an already validated Qwen4 owner view. The adapter is pure, read-only, default-off
// and disconnected from Engine/Session/serve/CLI. It never mutates or copies the
// existing Qwen4 residency, usage, peer_usage, pending/in-flight, protection or
// allocator state, and it adds no flag, policy default or runtime hook.
//
// Missing or malformed measurements stay fail-closed: generation/epoch binding,
// phase selection, exact per-expert stats/round presence, zero snapshot overflow,
// finite demand/estimator parameters and measured plan validation are required.
// Missing route measurements stay unknown via cost_known=false, never zero cost.
// No hardware/TPS/residency claim is made; fixtures stay dry/synthetic.
//
// Every public field documents unit, source, update trigger, consumer, decision and
// test (REV12 answer 4).
#pragma once

#include "basalt/core/expert_cbo_wiring.hpp"
#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/expert_stats.hpp"
#include "basalt/core/qwen4_tier_adapter.hpp"
#include "basalt/core/system_stats.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this host-only measured-cost adapter contract.
const char* qwen4_measured_cost_schema_version();

/// Caller-supplied mandatory measured-cost configuration. All parameters are
/// explicit; no threshold, horizon, weight or half-life default is added.
struct Qwen4MeasuredCostConfig {
    /// §8.4 accepted Qwen4 owner adapter configuration; unit: Qwen4AdapterConfig struct; source: caller existing owner view/config; trigger: build_qwen4_measured_cost_plan adapter validation and builder; consumer: build_qwen4_plan_request owner rows/device scope/policy gate/generations; decision: selects one device scope and required replay_fitted_policy gate; test: owner_scope_and_costed_plan.
    Qwen4AdapterConfig adapter;
    /// §8.4 CBO-05 estimator confidence threshold; unit: ratio (0,1]; source: caller replay-fitted estimator config; trigger: estimate_route_cost validation and low-confidence fallback; consumer: estimate_route_cost low-confidence conservative fallback; decision: selects conservative p95/p10 versus nominal cost; test: owner_scope_and_costed_plan, low_confidence_fallback_costed.
    CostEstimatorConfig estimator;
    /// §8.4 replay-fitted demand parameters; unit: mixed ns/rounds/ratio weights; source: caller replay fit; trigger: forecast_demand_from_stats per-row validation; consumer: per-row DemandForecast; decision: determines expected routed rows and distinct loads for cost estimation; test: owner_scope_and_costed_plan.
    DemandFitParams demand;
    /// §8.4 selected phase for stats/round/cost context; unit: ExpertPhase enum; source: caller phase selection; trigger: phase validation and stats/round/template phase match; consumer: stats row filter, round denominator, route estimate phase; decision: binds all rows to one phase; test: phase_and_missing_stats_fail_closed.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 same-call route context template for the selected device scope; unit: RouteCostRequest struct; source: caller layout/quant/rows/kernel/link/overhead context; trigger: template binding checks and per-row demand overwrite; consumer: estimate_route_cost; decision: supplies measured keys while demand fields are computed per row; test: owner_scope_and_costed_plan, template_bindings_fail_closed.
    RouteCostRequest route_template;
    /// §8.4 expected CBO-02 snapshot generation; unit: generation counter; source: caller expected stats snapshot generation; trigger: exact equality with stats.generation; consumer: stats stale binding guard; decision: rejects stale stats snapshots fail-closed; test: generation_and_overflow_binding_fail_closed.
    uint64_t expected_stats_generation = 0;
    /// §8.4 expected CBO-02 snapshot epoch; unit: epoch counter; source: caller expected stats snapshot epoch; trigger: exact equality with stats.epoch; consumer: stats reset-epoch binding guard; decision: rejects snapshots from another reset epoch fail-closed; test: generation_and_overflow_binding_fail_closed.
    uint64_t expected_stats_epoch = 0;
    /// §8.4 expected CBO-03 snapshot generation; unit: generation counter; source: caller expected system snapshot generation; trigger: exact equality with system.generation; consumer: system stats stale binding guard; decision: rejects stale system snapshots fail-closed; test: generation_and_overflow_binding_fail_closed.
    uint64_t expected_system_generation = 0;
    /// §8.4 expected CBO-03 snapshot epoch; unit: epoch counter; source: caller expected system snapshot stats_epoch; trigger: exact equality with system.stats_epoch; consumer: system topology/epoch binding guard; decision: rejects snapshots from another topology epoch fail-closed; test: generation_and_overflow_binding_fail_closed.
    uint64_t expected_system_stats_epoch = 0;
};

/// One deterministic per-expert measured-cost result in catalog order. Ephemeral
/// for one call; retains no owner state copy or mutation methods.
struct Qwen4MeasuredCostRow {
    /// §8.4 catalog layer key; unit: layer ID; source: base owner plan row; trigger: build_qwen4_measured_cost_plan row loop; consumer: result rows and tests; decision: deterministic catalog ordering; test: owner_scope_and_costed_plan.
    uint32_t layer_id = 0;
    /// §8.4 catalog expert key; unit: expert ID; source: base owner plan row; trigger: build_qwen4_measured_cost_plan row loop; consumer: result rows and tests; decision: deterministic catalog ordering; test: owner_scope_and_costed_plan.
    uint32_t expert_id = 0;
    /// §8.4 shared layer/phase observed round denominator; unit: observed rounds; source: CBO-02 ExpertRoundStats.round_id for selected phase/layer; trigger: rounds_by_layer lookup; consumer: forecast_demand_from_stats presence denominator; decision: presence-based distinct loads; test: owner_scope_and_costed_plan.
    uint64_t observed_rounds = 0;
    /// §8.4 per-row CBO-05 demand forecast; unit: DemandForecast struct; source: forecast_demand_from_stats over CBO-02 ExpertStats row; trigger: per-row forecast step; consumer: route demand fields and result report; decision: computes expected rows/loads/confidence; test: owner_scope_and_costed_plan, low_confidence_fallback_costed.
    DemandForecast forecast;
    /// §8.4 per-row CBO-05 route cost estimate; unit: RouteCostEstimate struct; source: estimate_route_cost over template and forecast; trigger: per-row estimate step; consumer: price_plan_expert_from_cost and result report; decision: measured vs unknown route cost; test: owner_scope_and_costed_plan, unknown_cost_stays_unknown.
    RouteCostEstimate estimate;
    /// §8.4 final costed planner row; unit: ExpertPlanExpert struct; source: wired ExpertPlanRequest row; trigger: wire_plan_request_from_costs; consumer: result report and plan input; decision: benefits/migration/cost_known; test: owner_scope_and_costed_plan, unknown_cost_stays_unknown.
    ExpertPlanExpert priced;
};

/// Complete validated measured-cost adapter result. On failure the whole result is
/// reset to default (fail-closed).
struct Qwen4MeasuredCostResult {
    /// §8.4 result success flag; unit: bool; source: set true only after complete validated commit; trigger: build_qwen4_measured_cost_plan final commit; consumer: caller retry/reset semantics; decision: false means fail-closed no result; test: owner_scope_and_costed_plan, failure_resets_output.
    bool valid = false;
    /// §8.4 validated derived owner snapshot; unit: Qwen4OwnerSnapshot struct; source: build_qwen4_owner_snapshot; trigger: owner snapshot step; consumer: result provenance; decision: read-only owner catalog view; test: owner_scope_and_costed_plan.
    Qwen4OwnerSnapshot owner;
    /// §8.4 costed single-device planner request; unit: ExpertPlanRequest struct; source: wire_plan_request_from_costs over stats-enriched owner rows and estimates; trigger: request wiring step; consumer: plan_expert_residency and result report; decision: measured benefit/migration/cost_known; test: owner_scope_and_costed_plan.
    ExpertPlanRequest request;
    /// §8.4 dry residency plan over costed request; unit: ExpertPlan struct; source: plan_expert_residency; trigger: final planning step; consumer: result report and dry replay; decision: proposed admits/evicts without mutation; test: owner_scope_and_costed_plan, no_op_and_policy_gate.
    ExpertPlan plan;
    /// §8.4 echoed CBO-02 snapshot generation; unit: generation counter; source: stats.generation; trigger: result commit; consumer: result provenance; decision: binds cost input snapshot; test: generation_and_overflow_binding_fail_closed.
    uint64_t stats_generation = 0;
    /// §8.4 echoed CBO-02 snapshot epoch; unit: epoch counter; source: stats.epoch; trigger: result commit; consumer: result provenance; decision: binds stats reset epoch; test: generation_and_overflow_binding_fail_closed.
    uint64_t stats_epoch = 0;
    /// §8.4 echoed CBO-03 snapshot generation; unit: generation counter; source: system.generation; trigger: result commit; consumer: result provenance; decision: binds measured system snapshot; test: generation_and_overflow_binding_fail_closed.
    uint64_t system_generation = 0;
    /// §8.4 echoed CBO-03 snapshot epoch; unit: epoch counter; source: system.stats_epoch; trigger: result commit; consumer: result provenance; decision: binds topology/epoch; test: generation_and_overflow_binding_fail_closed.
    uint64_t system_stats_epoch = 0;
    /// §8.4 deterministic per-expert costed rows in catalog order; unit: Qwen4MeasuredCostRow vector; source: per-row forecast/estimate/wired row; trigger: row loop; consumer: result report and tests; decision: per-expert cost evidence; test: owner_scope_and_costed_plan, unknown_cost_stays_unknown.
    std::vector<Qwen4MeasuredCostRow> rows;
};

/// Build a measured-cost single-device plan request and dry plan from one validated
/// Qwen4 owner view, one CBO-02 immutable stats snapshot and one CBO-03 immutable
/// system stats snapshot. Fails closed (false with non-empty err and out reset) on
/// malformed/stale/overflowed snapshots, phase mismatch, missing/duplicate/extra
/// phase stats or round rows, template demand/identity mismatch, invalid demand or
/// estimator config, unknown cost-gated planning failure or any invalid input.
/// Never mutates inputs and never adds a runtime hook, flag or default.
bool build_qwen4_measured_cost_plan(const Qwen4TierViewInput& input,
                                   const StatsSnapshot& stats,
                                   const SystemStatsSnapshot& system,
                                   const Qwen4MeasuredCostConfig& config,
                                   Qwen4MeasuredCostResult& out, std::string& err);

}  // namespace basalt::core
