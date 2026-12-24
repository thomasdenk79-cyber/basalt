// include/basalt/core/trace_cost_plan_replay.hpp - chronological CBO-04 trace ->
// CBO-02 segment stats -> CBO-05 cost estimates -> CBO-06 cost-gated planner replay.
//
// Partial CBO-07 offline replay-wiring step (CPU-only): for one caller-selected
// ExpertPhase, takes the isolated train/validation/holdout/total ExpertStats snapshots
// produced by trace_stats_replay, forecasts routed demand per observed expert with
// caller/replay-fitted DemandFitParams, prices each expert route with the CBO-05
// estimator over a caller-supplied CBO-03 SystemStatsSnapshot, applies the stats/heat
// and conservative cost fields through the CBO-06 cost-gate wiring, and asks the pure
// CBO-06 planner for a residency plan per segment. Nothing here mutates residency,
// emits events, allocates GPU memory, changes a serving path or claims hardware/TPS.
//
// Phase scope: ExpertStats rows are keyed by (layer_id, expert_id, phase) while the
// CBO-06 planner row key is (layer_id, expert_id, device_id). To avoid inventing a
// cross-phase merge policy, one call replays exactly one caller-selected phase; rows
// of other phases in the same trace are ignored (never merged). Callers replay each
// phase separately with the same capacity/config and must not combine the resulting
// phase-scoped plans into one residency action set.
//
// Segment isolation: each of the four segments is forecast/priced/planned only from
// its own isolated stats snapshot; no validation/holdout statistics leak into train.
// Every heat half-life, capacity, catalog byte count, demand weight/prior/horizon,
// confidence threshold, planner policy/capacity/hysteresis/budget/shortlist, hardware
// context and link/kernel calibration row is explicit caller input. No threshold,
// weight, horizon, half-life, capacity or policy default is hidden here. Missing local
// or weight-path measurements stay unknown (cost_known=false), never zero cost.
// Synthetic fixtures remain dry-only.
#pragma once

#include "basalt/core/expert_cbo_wiring.hpp"
#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/system_stats.hpp"
#include "basalt/core/trace_stats_replay.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this trace->stats->cost->plan replay adapter.
const char* trace_cost_plan_schema_version();

/// One caller-supplied expert context for the selected phase, keyed by
/// (layer_id, expert_id) within request.phase.
/// - route: CBO-05 route context template (model/phase/layout/quant/rows bucket,
///   device/kernel/operation ids, candidate switches and directed link paths). Its
///   expected_distinct_loads, expected_routed_rows and confidence fields are overwritten
///   from the segment forecast/stats row on every replay; caller values there are
///   ignored. route.phase must equal request.phase and route.model_id must equal the
///   validated trace identity model_id. Unit/provenance of every remaining field is
///   documented in expert_cost_estimator.hpp; consumer: estimate_route_cost; test:
///   exact_segment_cost_plan and validation_failures_and_reset.
/// - plan_row: caller structural planner row. layer_id/expert_id must match the spec
///   key, device_id must be non-empty and identical across all specs (one capacity
///   pool), alloc_bytes must equal the matching trace catalog alloc_bytes, and
///   resident/pinned/protected_hot/in_use/cooldown/static_priority remain caller owned.
///   last_used_round, selected_rounds_total and heat_* are overwritten from the segment
///   ExpertStats row by apply_expert_stats_to_plan_expert; benefit_ns, migration_cost_ns,
///   uncertainty_ns and cost_known are overwritten by price_plan_expert_from_cost. Unit/
///   provenance of the retained fields is documented in expert_placement_planner.hpp;
///   consumer: planner request; test: exact_segment_cost_plan.
struct TraceCostExpertSpec {
    /// §8.4 caller layer key for one selected-phase expert spec; unit layer ID; source: caller TraceCostExpertSpec layer_id; trigger validate_request duplicate/key/plan_row match and catalog lookup; consumer: ExpertKey lookup and plan_row key binding; test exact_segment_cost_plan, validation_failures_and_reset.
    uint32_t layer_id = 0;
    /// §8.4 caller expert key for one selected-phase expert spec; unit expert ID; source: caller TraceCostExpertSpec expert_id; trigger validate_request duplicate/key/plan_row match and catalog lookup; consumer: ExpertKey lookup and plan_row key binding; test exact_segment_cost_plan, validation_failures_and_reset.
    uint32_t expert_id = 0;
    /// §8.4 caller CBO-05 route template for the selected-phase expert with demand and confidence overwritten per segment; unit RouteCostRequest struct; source: caller TraceCostExpertSpec route; trigger validate_request route phase/model/template probe and segment replay overwrite; consumer: estimate_route_cost input; test exact_segment_cost_plan, low_confidence_conservative, phase_filter_and_mixed_rejection, validation_failures_and_reset.
    RouteCostRequest route;
    /// §8.4 caller structural planner row whose stats and cost fields are overwritten per segment; unit ExpertPlanExpert struct; source: caller TraceCostExpertSpec plan_row; trigger validate_request key/device/alloc/pinned/static checks and apply_expert_stats_to_plan_expert plus price_plan_expert_from_cost; consumer: segment planner request rows and report priced row; test exact_segment_cost_plan, unknown_cost_fail_closed, validation_failures_and_reset.
    ExpertPlanExpert plan_row;
};

/// Complete caller-supplied replay request. Every field is mandatory explicit input.
struct TraceCostPlanReplayRequest {
    /// §8.4 caller trace-to-stats request reused unchanged for the isolated replay; unit TraceStatsReplayRequest struct; source: caller TraceCostPlanReplayRequest stats; trigger replay_trace_expert_stats and request catalog alloc validation; consumer: replay_trace_expert_stats input and catalog lookup; test exact_segment_cost_plan, validation_failures_and_reset, zero_observation_demand_validation.
    TraceStatsReplayRequest stats;
    /// §8.4 caller selected phase replayed for row filtering and route binding; unit ExpertPhase enum; source: caller TraceCostPlanReplayRequest phase; trigger validate_request valid_phase and route phase equality plus segment row filter; consumer: segment phase filter, route phase binding and report phase echo; test phase_filter_and_mixed_rejection, validation_failures_and_reset, zero_observation_demand_validation.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 caller CBO-05 estimator policy with min_confidence equal to demand; unit CostEstimatorConfig struct; source: caller TraceCostPlanReplayRequest estimator; trigger validate_request confidence equality and route template probe plus estimate_route_cost; consumer: estimate_route_cost input; test exact_segment_cost_plan, low_confidence_conservative, validation_failures_and_reset.
    CostEstimatorConfig estimator;
    /// §8.4 caller replay-fitted CBO-05 demand forecast parameters validated upfront; unit DemandFitParams struct; source: caller TraceCostPlanReplayRequest demand; trigger validate_request validate_demand_params and forecast_demand_from_stats; consumer: forecast_demand_from_stats input; test exact_segment_cost_plan, validation_failures_and_reset, zero_observation_demand_validation.
    DemandFitParams demand;
    /// §8.4 caller CBO-06 planner policy capacity hysteresis and heat configuration; unit ExpertPlanConfig struct; source: caller TraceCostPlanReplayRequest plan; trigger validate_request validate_plan_request and plan_expert_residency; consumer: segment planner request configuration; test exact_segment_cost_plan, no_op_and_stale_generation, validation_failures_and_reset.
    ExpertPlanConfig plan;
    /// §8.4 caller planner budget generation passed through to every segment plan; unit generation counter; source: caller TraceCostPlanReplayRequest budget_generation; trigger validate_request plan probe and process_segment base request binding; consumer: planner budget_generation binding and report echo; test exact_segment_cost_plan, no_op_and_stale_generation.
    uint64_t budget_generation = 0;
    /// §8.4 caller expected budget generation passed through for stale guard; unit generation counter; source: caller TraceCostPlanReplayRequest expected_budget_generation; trigger validate_request plan probe and process_segment base request binding; consumer: planner expected_budget_generation stale check and report echo; test exact_segment_cost_plan, no_op_and_stale_generation.
    uint64_t expected_budget_generation = 0;
    /// §8.4 caller one spec per traced expert of the selected phase; unit TraceCostExpertSpec structs; source: caller TraceCostPlanReplayRequest experts; trigger validate_request required non-empty and unique key checks plus process_segment observed expert join; consumer: per-expert forecast cost and plan join; test exact_segment_cost_plan, phase_filter_and_mixed_rejection, validation_failures_and_reset.
    std::vector<TraceCostExpertSpec> experts;
};

/// Per-expert replay result for one segment and the selected phase.
struct TraceCostExpertResult {
    /// §8.4 replayed expert layer key copied from the segment ExpertStats row; unit layer ID; source: segment ExpertStats layer_id; trigger process_segment selected-phase row iteration; consumer: deterministic expert sort and cost segment render; test exact_segment_cost_plan, deterministic_order_and_immutability.
    uint32_t layer_id = 0;
    /// §8.4 replayed expert key copied from the segment ExpertStats row; unit expert ID; source: segment ExpertStats expert_id; trigger process_segment selected-phase row iteration; consumer: deterministic expert sort and cost segment render; test exact_segment_cost_plan, deterministic_order_and_immutability.
    uint32_t expert_id = 0;
    /// §8.4 matching layer and phase observed-round denominator from the segment round row; unit rounds; source: segment snapshot round row round_id; trigger process_segment rounds_by_layer map; consumer: forecast_demand_from_stats observed rounds denominator; test exact_segment_cost_plan, phase_filter_and_mixed_rejection.
    uint64_t observed_rounds = 0;
    /// §8.4 CBO-05 demand forecast computed from this segment ExpertStats row; unit DemandForecast struct; source: forecast_demand_from_stats over segment ExpertStats; trigger process_segment forecast step; consumer: route demand overwrite and report forecast field; test exact_segment_cost_plan, low_confidence_conservative, zero_observation_demand_validation.
    DemandForecast forecast;
    /// §8.4 CBO-05 route cost estimate with forecast demand and caller route context; unit RouteCostEstimate struct; source: estimate_route_cost over caller route and segment forecast; trigger process_segment estimate step; consumer: price_plan_expert_from_cost and report estimate field; test exact_segment_cost_plan, unknown_cost_fail_closed, low_confidence_conservative.
    RouteCostEstimate estimate;
    /// §8.4 planner row after segment stats heat and conservative cost wiring; unit ExpertPlanExpert struct; source: price_plan_expert_from_cost over apply_expert_stats_to_plan_expert row; trigger process_segment wiring step; consumer: CBO-06 plan input and report priced row; test exact_segment_cost_plan, unknown_cost_fail_closed.
    ExpertPlanExpert priced;
};

/// Cost-gated plan replay for one isolated chronological segment.
struct TraceCostPlanSegment {
    /// §8.4 fresh segment collector snapshot generation bound into the planner request; unit generation counter; source: segment snapshot generation; trigger process_segment snapshot read and base planner request binding; consumer: planner stats_generation binding and report segment echo; test exact_segment_cost_plan, no_op_and_stale_generation.
    uint64_t stats_generation = 0;
    /// §8.4 fresh segment collector snapshot epoch echoed for provenance; unit epoch counter; source: segment snapshot epoch; trigger process_segment snapshot read; consumer: report segment stats_epoch provenance and cost segment render; test exact_segment_cost_plan, deterministic_order_and_immutability.
    uint64_t stats_epoch = 0;
    /// §8.4 observed selected-phase experts of this segment sorted by layer and expert; unit TraceCostExpertResult structs; source: process_segment forecast cost and wiring loop; trigger process_segment selected-phase row sort; consumer: report segment experts and plan row construction; test exact_segment_cost_plan, deterministic_order_and_immutability, zero_observation_demand_validation.
    std::vector<TraceCostExpertResult> experts;
    /// §8.4 CBO-06 cost-gated residency plan for this isolated segment; unit ExpertPlan struct; source: plan_expert_residency over wired segment rows; trigger process_segment plan step; consumer: offline before-and-after plan analysis and report segment plan; test exact_segment_cost_plan, no_op_and_stale_generation, unknown_cost_fail_closed, low_confidence_conservative.
    ExpertPlan plan;
};

/// Complete deterministic adapter report. On failure the whole report is reset.
struct TraceCostPlanReplayReport {
    /// §8.4 validated trace identity echoed from the stats replay report; unit TraceIdentity struct; source: stats report identity; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render identity; test exact_segment_cost_plan, deterministic_json_renderer.
    TraceIdentity identity;
    /// §8.4 stats replay epoch echoed for report provenance; unit epoch counter; source: stats report stats_epoch; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render stats_epoch; test exact_segment_cost_plan, deterministic_json_renderer.
    uint64_t stats_epoch = 0;
    /// §8.4 stats replay placement generation echoed for report provenance; unit generation counter; source: stats report placement_generation; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render placement_generation; test exact_segment_cost_plan, deterministic_json_renderer.
    uint64_t placement_generation = 0;
    /// §8.4 caller source label echoed for report provenance; unit string label; source: caller replay_trace_cost_plan source_label via stats report; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and JSON-safe render source; test exact_segment_cost_plan, deterministic_json_renderer.
    std::string source_label;
    /// §8.4 caller synthetic fixture flag echoed for report provenance; unit boolean; source: caller replay_trace_cost_plan synthetic_fixture via stats report; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and synthetic dry-only render flag; test exact_segment_cost_plan, deterministic_json_renderer.
    bool synthetic_fixture = false;
    /// §8.4 dropped trace events echoed from the stats replay for completeness caveat; unit events; source: stats report trace_dropped_events; trigger replay_trace_cost_plan stats result copy; consumer: report completeness caveat and render trace_dropped_events; test deterministic_json_renderer, exact_segment_cost_plan.
    uint64_t trace_dropped_events = 0;
    /// §8.4 trace completeness flag echoed from the stats replay; unit boolean; source: stats report trace_complete; trigger replay_trace_cost_plan stats result copy; consumer: report completeness caveat and render trace_complete; test deterministic_json_renderer, exact_segment_cost_plan.
    bool trace_complete = true;
    /// §8.4 replay split seed and bounds echoed from the stats replay; unit ReplayConfig struct; source: stats report replay_config; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render replay_config; test exact_segment_cost_plan, deterministic_json_renderer.
    ReplayConfig replay_config;
    /// §8.4 stats clock mode echoed from the stats replay; unit TraceStatsClockMode enum; source: stats report clock_mode; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render clock_mode; test exact_segment_cost_plan, deterministic_json_renderer.
    TraceStatsClockMode clock_mode = TraceStatsClockMode::none;
    /// §8.4 trace catalog entry count echoed from the stats replay; unit entries; source: stats report catalog_size; trigger replay_trace_cost_plan stats result copy; consumer: report provenance and render catalog_size; test exact_segment_cost_plan, deterministic_json_renderer.
    size_t catalog_size = 0;
    /// §8.4 replayed phase echoed from the request for report provenance; unit ExpertPhase enum; source: caller request phase; trigger replay_trace_cost_plan report fill; consumer: report provenance and segment phase scope record; test exact_segment_cost_plan, phase_filter_and_mixed_rejection, deterministic_json_renderer.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 planner budget generation passed through from the request; unit generation counter; source: caller request budget_generation; trigger replay_trace_cost_plan report fill; consumer: report provenance and segment plan budget binding echo; test exact_segment_cost_plan, no_op_and_stale_generation.
    uint64_t budget_generation = 0;
    /// §8.4 planner expected budget generation passed through from the request; unit generation counter; source: caller request expected_budget_generation; trigger replay_trace_cost_plan report fill; consumer: report provenance and stale guard expectation echo; test exact_segment_cost_plan, no_op_and_stale_generation.
    uint64_t expected_budget_generation = 0;
    /// §8.4 full isolated trace-to-stats adapter report used as replay input; unit TraceStatsReplayReport struct; source: replay_trace_expert_stats result; trigger replay_trace_cost_plan stats result move; consumer: segment forecasts and report provenance; test exact_segment_cost_plan, deterministic_order_and_immutability.
    TraceStatsReplayReport stats;
    /// §8.4 cost-gated plan replay for the isolated earlier train segment; unit TraceCostPlanSegment struct; source: process_segment over stats train segment; trigger replay_trace_cost_plan train process_segment call; consumer: report train segment and render segments train; test exact_segment_cost_plan, deterministic_json_renderer.
    TraceCostPlanSegment train;
    /// §8.4 cost-gated plan replay for the isolated later validation segment; unit TraceCostPlanSegment struct; source: process_segment over stats validation segment; trigger replay_trace_cost_plan validation process_segment call; consumer: report validation segment and render segments validation; test exact_segment_cost_plan, deterministic_json_renderer.
    TraceCostPlanSegment validation;
    /// §8.4 cost-gated plan replay for the isolated final holdout segment; unit TraceCostPlanSegment struct; source: process_segment over stats holdout segment; trigger replay_trace_cost_plan holdout process_segment call; consumer: report holdout segment and render segments holdout; test exact_segment_cost_plan, deterministic_json_renderer.
    TraceCostPlanSegment holdout;
    /// §8.4 cost-gated plan replay over all chronological rounds in the total segment; unit TraceCostPlanSegment struct; source: process_segment over stats total segment; trigger replay_trace_cost_plan total process_segment call; consumer: report total segment and render segments total; test exact_segment_cost_plan, cbo07_fixture_integration, deterministic_json_renderer.
    TraceCostPlanSegment total;
};

/// Replay a canonical TraceLog through trace->stats, CBO-05 forecast/estimator and
/// CBO-06 cost-gate wiring/planner for request.phase. Calls replay_trace_expert_stats
/// first; then validates request consistency fail-closed (phase, min_confidence
/// equality, demand fit parameters independent of segment contents, unique keys,
/// route/plan key and model/phase binding, catalog alloc_bytes equality, same plan
/// device, static route template validity, every observed expert row of the selected
/// phase covered by a spec, and estimator route consistency expected_routed_rows >=
/// expected_distinct_loads per forecast). Fails closed (false
/// with non-empty err and out reset to default) on any invalid input or any
/// forecast/estimate/wiring/planning failure. Never mutates log/request/system; clears
/// err on success. Rendering is a separate pure function; no CLI is exposed here.
bool replay_trace_cost_plan(const TraceLog& log, const TraceExpectation& expected,
                            const TraceCostPlanReplayRequest& request,
                            const SystemStatsSnapshot& system,
                            const std::string& source_label, bool synthetic_fixture,
                            TraceCostPlanReplayReport& out, std::string& err);

/// Render a report as deterministic canonical JSON with fixed key order, canonical
/// numeric formatting, JSON-safe string escaping, non-finite doubles as null (valid
/// JSON) and a trailing newline. Includes provenance, the nested isolated stats
/// report segments/snapshots and all cost/plan segments in canonical expert/segment
/// order. Pure offline CPU-only rendering; no residency action, runtime hook, GPU or
/// TPS claim. Same report always yields identical bytes; manual unvalidated report
/// tokens still render escaped valid JSON.
std::string render_trace_cost_plan_replay_json(const TraceCostPlanReplayReport& report);

}  // namespace basalt::core
