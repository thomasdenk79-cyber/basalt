// include/basalt/core/cbo06_replay_fit_wiring.hpp - pure host-only CBO-06
// replay-fitted policy selection -> planner config wiring.
//
// Partial CBO-06/CBO-07 CPU-only step: maps the selected candidate policy of a
// CBO-07 placement-ablation fit report (AblationFitReport produced by
// fit_placement_ablation) onto a CBO-06 ExpertPlanConfig. The caller supplies the
// mandatory non-policy planner infrastructure parameters (shortlist_limit,
// max_admissions, max_migration_bytes, admit/evict hysteresis, link_pressure);
// only policy, capacity_bytes and the four heat weights are copied from the
// replay-fitted selected ablation policy. Ablation ageing mode and half-lives stay
// CBO-02/CBO-03 collector heat calibration input: the planner consumes already
// decayed heat values, so this helper does not invent or copy half-lives into
// fields the planner does not have. No runtime hook, residency mutation, threshold,
// default or hardware/TPS claim is added.
//
// Policy mapping is explicit and fail-closed:
//   static_profile -> static_profile, lru -> legacy_lru, lfu -> lfu,
//   decayed_heat   -> decayed_heat
//   no_cache has no CBO-06 planner equivalent and is rejected (it is a replay
//   no-residency baseline, not the planner's legacy no-op).
#pragma once

#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/placement_ablation_fit.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// Schema identifier for this pure replay-fitted selection wiring contract.
const char* cbo06_replay_fit_wiring_schema_version();

/// Result of wiring one selected fit candidate into a planner config.
/// Every field documents unit, source/update trigger and consumer (REV12 4):
/// - selected_candidate_id: unit caller token; source: fit report
///   selected_candidate_id; trigger: successful fit selection; consumer: report/
///   provenance binding to the chosen fit candidate; test fit_roundtrip.
/// - selected_candidate_index: unit candidate index; source: fit report
///   selected_candidate_index; trigger: verified train-only selection; consumer:
///   candidate provenance; test forged_selection_rejected.
/// - objective: unit enum; source: fit report objective; trigger: caller fit
///   request; consumer: selection provenance; test fit_roundtrip.
/// - identity/stats_epoch/placement_generation: unit identity/epoch/generation;
///   source: fit report top-level values bound to the selected candidate report;
///   trigger: fit_placement_ablation; consumer: plan/stats provenance binding;
///   test forged_selection_rejected.
/// - plan: unit struct; source: caller infrastructure with policy, capacity_bytes
///   and heat weights replaced by the validated selected ablation policy; trigger:
///   wiring; consumer: CBO-06 plan_expert_residency request config; test
///   fit_roundtrip/planner_accepts_mapped_config.
struct ReplayFittedPlanSelection {
    /// §8.4 validated selected candidate identifier; unit candidate identifier
    /// token; source: selected fit candidate_id matching fit report
    /// selected_candidate_id; trigger: successful wiring after train-only
    /// selection check; consumer: render_cbo06_replay_fit_selection_json
    /// provenance binding; test fit_roundtrip.
    std::string selected_candidate_id;
    /// §8.4 selected candidate index; unit candidate index in fit report
    /// candidates; source: validated fit report selected_candidate_index equal to
    /// train-only objective winner; trigger: successful wiring after train-only
    /// selection check; consumer: render_cbo06_replay_fit_selection_json candidate
    /// index provenance; test forged_selection_rejected.
    size_t selected_candidate_index = 0;
    /// §8.4 selected objective; unit enum; source: validated fit report objective;
    /// trigger: successful wiring; consumer: render_cbo06_replay_fit_selection_json
    /// objective provenance; test fit_roundtrip.
    AblationSelectionObjective objective = AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 fit trace identity; unit TraceIdentity struct; source: fit report
    /// top-level identity matching every candidate report; trigger: successful
    /// wiring; consumer: render_cbo06_replay_fit_selection_json identity provenance
    /// and plan binding; test forged_selection_rejected.
    TraceIdentity identity;
    /// §8.4 statistics epoch; unit monotonic stats epoch counter; source: fit
    /// report top-level stats_epoch matching every candidate report; trigger:
    /// successful wiring; consumer: render_cbo06_replay_fit_selection_json stats
    /// epoch provenance; test forged_selection_rejected.
    uint64_t stats_epoch = 0;
    /// §8.4 placement generation; unit monotonic placement generation counter;
    /// source: fit report top-level placement_generation matching every candidate
    /// report; trigger: successful wiring; consumer:
    /// render_cbo06_replay_fit_selection_json placement generation provenance;
    /// test forged_selection_rejected.
    uint64_t placement_generation = 0;
    /// §8.4 mapped planner config; unit ExpertPlanConfig struct; source: caller
    /// infrastructure with policy, capacity_bytes and four heat weights replaced
    /// from selected ablation policy; trigger: successful wiring and planner config
    /// validation; consumer: render_cbo06_replay_fit_selection_json plan output and
    /// CBO-06 plan_expert_residency request config; test
    /// planner_accepts_mapped_config.
    ExpertPlanConfig plan;
};

/// Map one already validated-position AblationPolicyConfig onto a planner config.
/// Copies policy, capacity_bytes and the four heat weights verbatim; preserves the
/// caller infrastructure's shortlist/budget/hysteresis/link_pressure fields.
/// Fails closed with `err` and resets `out` on unsupported policy (no_cache),
/// unknown enums, malformed ablation weights/half-lives/ageing mode, or an invalid
/// resulting planner config (checked with validate_plan_request on an empty row
/// set). Never mutates other inputs. Passing the same object as `out` and
/// `infrastructure` is rejected fail-closed before any write, leaving that object
/// unchanged (no input mutation and no destructive reset).
bool map_ablation_policy_to_plan_config(const AblationPolicyConfig& ablation,
                                        const ExpertPlanConfig& infrastructure,
                                        ExpertPlanConfig& out, std::string& err);

/// Wire the selected candidate of a CBO-07 fit report into planner config.
/// Validates the complete fit report fail-closed before mapping: valid objective,
/// non-empty candidates, unique portable candidate ids, every candidate's
/// identity/epoch/generation and source/completeness/replay-config/catalog_size
/// fields matching the top-level report, `trace_complete == (trace_dropped_events
/// == 0)` on the report and every candidate, valid ablation policy configuration
/// for every candidate (no_cache remains allowed for non-selected candidates;
/// only the mapped selected policy must have a planner equivalent), finite
/// in-range lookup/unique-load/byte hit ratios on all four segments of every
/// candidate, a selected-candidate id matching the selected index, and a selected
/// index consistent with the deterministic train-only objective comparison
/// (strict comparison, lower index wins ties). Rejects the output aliasing the
/// infrastructure plan fail-closed before any write (leaving `out` unchanged);
/// on every other failure resets `out` and reports non-empty `err`.
bool wire_selected_ablation_fit_to_plan_config(const AblationFitReport& fit,
                                               const ExpertPlanConfig& infrastructure,
                                               ReplayFittedPlanSelection& out,
                                               std::string& err);

}  // namespace basalt::core
