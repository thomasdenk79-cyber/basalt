// include/basalt/core/expert_cbo_wiring.hpp - pure host-only CBO-06 replay-fitted
// estimator-to-planner cost-gate wiring.
//
// Partial CBO-06/CBO-07 CPU-only step: fills ExpertPlanExpert policy fields from an
// immutable ExpertStats row and pricing fields (benefit_ns, migration_cost_ns,
// uncertainty_ns, cost_known) from a CBO-05 RouteCostEstimate produced with
// caller/replay-fitted DemandFitParams and CostEstimatorConfig. This helper is a pure
// function: no residency mutation, runtime hook, allocation policy, hidden threshold
// or default is added and no hardware/TPS claim is made. Missing local or weight-path
// measurements remain unknown (cost_known=false), never zero cost; the planner then
// refuses admission and protects resident rows.
//
// Every field below names its unit, source/update trigger and consumer (REV12 4):
// - benefit_ns: unit ns; source: CBO-05 conservative horizon ns difference between
//   the cheapest eligible non-local candidate and local execution; trigger: caller
//   after estimate_route_cost; consumer: planner conservative value/net gain;
//   test resident_benefit_and_absent_migration. Conservative values already include
//   p95/p10 and low-confidence fallback, so uncertainty_ns is 0 (no double deduction).
// - migration_cost_ns: unit ns; source: 0 for resident rows, otherwise the smallest
//   conservative extra per-load cost of an eligible host_to_gpu/peer_weight_copy
//   path over local execution (one-time admission cost); trigger: caller/planner
//   request build; consumer: planner admission net gain; test absent_no_path_unknown.
// - uncertainty_ns: unit ns; source: 0 because conservative_ns is used directly;
//   trigger: wiring; consumer: planner conservative value; test exact fields.
// - cost_known: unit bool; source: local eligibility plus, for absent rows, at least
//   one eligible weight path; trigger: wiring; consumer: planner fail-closed guard;
//   test local_unknown_never_zero.
#pragma once

#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/expert_stats.hpp"

#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this pure wiring contract.
const char* expert_cbo_wiring_schema_version();

/// Copy recency/heat policy fields from one phase-specific ExpertStats row into a
/// caller-supplied planner row. Keys (layer_id, expert_id) must match; the caller
/// selects the phase row. alloc_bytes, residency/protection flags, device_id and
/// static_priority remain caller owned and are not overwritten. Fails closed without
/// modifying row on key mismatch or non-finite/negative heat values.
bool apply_expert_stats_to_plan_expert(const ExpertStats& stats, ExpertPlanExpert& row,
                                       std::string& err);

/// Price one planner row from a CBO-05 route estimate. Preserves caller key, bytes,
/// residency/protection and policy fields. Fails closed and resets out on malformed
/// estimate, wrong candidate order or non-finite/negative derived values. A valid
/// estimate whose local or weight-path measurements are unknown yields
/// cost_known=false with zero benefit/migration/uncertainty (never zero cost).
bool price_plan_expert_from_cost(const ExpertPlanExpert& base, const RouteCostEstimate& estimate,
                                 ExpertPlanExpert& out, std::string& err);

/// Wire every planner row to its route estimate in caller order, then validate the
/// complete request. Fails closed and resets out on size mismatch, any estimate error
/// or final request validation error. Never mutates inputs.
bool wire_plan_request_from_costs(const ExpertPlanRequest& base_request,
                                  const std::vector<RouteCostEstimate>& estimates,
                                  ExpertPlanRequest& out, std::string& err);

}  // namespace basalt::core
