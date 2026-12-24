// include/basalt/core/placement_ablation_fit.hpp - CBO-07 train-only ablation selection.
//
// Partial CBO-07 CPU-only step: evaluate caller-supplied AblationPolicyConfig
// candidates with replay_placement_ablation, choose one using ONLY the chronological
// train-segment metric selected by the caller, and retain the untouched
// validation/holdout segment reports for independent inspection. Candidate ranking
// never reads validation or holdout metrics, so later segments cannot influence the
// selected policy. Every candidate parameter (policy, capacity, ageing mode,
// half-lives, weights) is supplied by the caller; there are no hidden defaults,
// fitted constants, fixed grids or windows in this helper.
//
// Safe deterministic tie-break: when two candidates have an exactly equal train
// objective value, the lower input index wins. Callers that need another ordering
// must order candidates explicitly. No hardware, runtime hook, residency state,
// allocation policy or threshold is added; this is offline dry replay only.
#pragma once

#include "basalt/core/placement_ablation.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic fit report renderer.
const char* placement_ablation_fit_schema_version();

/// Caller-selected train-only objective over known AblationMetrics fields. Every
/// metric has an explicit unit and consumer documented in placement_ablation.hpp.
enum class AblationSelectionObjective : uint8_t {
    /// Minimize source_load_bytes on the train segment; unit bytes; consumer:
    /// traffic/source-volume comparison; test train_only_selection_and_invariance.
    minimize_source_load_bytes,
    /// Maximize lookup_hit_ratio on the train segment; unit ratio; consumer:
    /// event-hit comparison; test objectives_select_expected_candidates.
    maximize_lookup_hit_ratio,
    /// Maximize byte_hit_ratio on the train segment; unit ratio; consumer:
    /// byte-weighted hit comparison; test objectives_select_expected_candidates.
    maximize_byte_hit_ratio,
};

/// Stable lowercase code for report/CLI output.
const char* ablation_selection_objective_code(AblationSelectionObjective objective);

/// One named candidate policy supplied by the caller. `candidate_id` must be a
/// non-empty portable token (ASCII letters/digits/_/./-, <= 64 bytes) unique within
/// the request; unit label; trigger caller; consumer: report selection; test
/// validation_and_failure_reset. `policy` is validated per candidate by replay.
struct AblationCandidateSpec {
    /// Caller candidate id validated as non-empty portable token <=64 bytes and unique in request; unit ID; source: caller AblationCandidateSpec; trigger fit validation; consumer: candidate identity and selected_candidate_id; test test_validation_and_failure_reset.
    std::string candidate_id;
    /// Candidate ablation policy supplied by caller and validated per candidate by replay; unit policy config; source: caller AblationCandidateSpec; trigger per-candidate replay validation; consumer: candidate replay report and train-only comparison; test test_objectives_and_expected_selection.
    AblationPolicyConfig policy;
};

/// Complete fit request. ReplayConfig (split/bounds/seed), catalog and candidates
/// are caller input; no fitted parameters are implied.
struct AblationFitRequest {
    /// Caller replay split/bounds/seed config forwarded unchanged to every candidate replay; unit replay config; source: caller AblationFitRequest; trigger fit report build; consumer: candidate replay input and echoed report replay_config; test test_canonical_json_and_determinism.
    ReplayConfig replay;
    /// Caller-selected train-only objective enum validated before any replay; unit enum token; source: caller AblationFitRequest; trigger fit validation; consumer: train metric ranking and echoed report objective; test test_objectives_and_expected_selection.
    AblationSelectionObjective objective = AblationSelectionObjective::minimize_source_load_bytes;
    /// Caller ablation expert catalog forwarded to every candidate replay; unit expert specs; source: caller AblationFitRequest; trigger per-candidate replay; consumer: candidate replay catalog and report catalog_size; test test_train_only_selection_and_invariance.
    std::vector<AblationExpertSpec> catalog;
    /// Non-empty caller candidate specs with unique ids and caller policies; unit candidate specs; source: caller AblationFitRequest; trigger fit validation and replay; consumer: evaluated candidates vector and train-only selection; test test_validation_and_failure_reset.
    std::vector<AblationCandidateSpec> candidates;
};

/// One evaluated candidate with its full causal replay report (train, validation,
/// holdout and total segments). `candidate_id` echoes the validated caller token;
/// `report` is the unchanged CBO-07 replay output for this candidate policy.
struct AblationFitCandidate {
    /// Echoed validated caller candidate id for this evaluated candidate; unit ID; source: caller AblationCandidateSpec; trigger report build; consumer: selected_candidate_id and canonical JSON candidate_id; test test_canonical_json_and_determinism.
    std::string candidate_id;
    /// Unchanged CBO-07 ablation replay report for this candidate policy; unit report record; source: replay_placement_ablation; trigger candidate replay; consumer: train-segment objective ranking and nested JSON report; test test_train_only_selection_and_invariance.
    AblationReplayReport report;
};

/// Complete deterministic fit report. `selected_candidate_index` points into
/// `candidates` and was chosen strictly from `candidates[i].report.train` using
/// `objective` with lower-index tie-break; validation/holdout were not read for
/// selection. No hardware or throughput claim is made.
struct AblationFitReport {
    /// Trace identity echoed from caller expectation; unit identity record; source: TraceExpectation identity; trigger report build; consumer: provenance identity in report JSON; test test_canonical_json_and_determinism.
    TraceIdentity identity;
    /// Statistics epoch echoed from caller expectation; unit epoch counter; source: TraceExpectation stats_epoch; trigger report build; consumer: provenance epoch in report JSON; test test_canonical_json_and_determinism.
    uint64_t stats_epoch = 0;
    /// Placement generation echoed from caller expectation; unit generation counter; source: TraceExpectation placement_generation; trigger report build; consumer: provenance generation in report JSON; test test_canonical_json_and_determinism.
    uint64_t placement_generation = 0;
    /// Caller-supplied source label copied into the fit report; unit label token; source: fit_placement_ablation source_label argument; trigger report build; consumer: JSON source provenance; test test_completeness_and_json_escaping.
    std::string source_label;
    /// Caller-supplied synthetic fixture flag copied into the fit report; unit bool; source: fit_placement_ablation synthetic_fixture argument; trigger report build; consumer: synthetic provenance caveat in report JSON; test test_canonical_json_and_determinism.
    bool synthetic_fixture = false;
    /// Input trace dropped event count copied from the validated trace log; unit events; source: TraceLog dropped_events; trigger report build; consumer: trace completeness caveat in report JSON; test test_completeness_and_json_escaping.
    uint64_t trace_dropped_events = 0;
    /// Trace completeness flag derived as input dropped_events equal to zero; unit bool; source: TraceLog dropped_events; trigger report build; consumer: trace completeness caveat in report JSON; test test_completeness_and_json_escaping.
    bool trace_complete = true;
    /// Echoed caller replay config used for every candidate replay; unit replay config; source: caller AblationFitRequest replay; trigger report build; consumer: report JSON replay_config provenance; test test_canonical_json_and_determinism.
    ReplayConfig replay_config;
    /// Echoed validated caller train-only objective; unit enum token; source: caller AblationFitRequest objective; trigger report build; consumer: train-only selection result and report JSON objective; test test_objectives_and_expected_selection.
    AblationSelectionObjective objective = AblationSelectionObjective::minimize_source_load_bytes;
    /// Catalog size reported by the first candidate replay; unit experts; source: AblationReplayReport catalog_size; trigger first candidate replay; consumer: report JSON catalog size provenance; test test_canonical_json_and_determinism.
    size_t catalog_size = 0;
    /// Input index of the train-only winning candidate with lower-index tie-break; unit index; source: candidate train metrics and request objective; trigger fit selection; consumer: report JSON selected_candidate_index and candidates lookup; test test_train_only_selection_and_invariance.
    size_t selected_candidate_index = 0;
    /// Candidate id of the train-only winning candidate; unit ID; source: selected AblationFitCandidate candidate_id; trigger fit selection; consumer: report JSON selected_candidate_id; test test_train_only_selection_and_invariance.
    std::string selected_candidate_id;
    /// Evaluated candidates in caller input order with validated ids and full replay reports; unit candidate records; source: request candidates and replay_placement_ablation; trigger fit replay; consumer: report JSON candidate list and selection lookup; test test_train_only_selection_and_invariance.
    std::vector<AblationFitCandidate> candidates;
};

/// Evaluate every candidate fail-closed and select one by train-only objective.
/// On any invalid request/candidate id/objective/policy/replay replay error, returns
/// false with `err` and resets `out` to default (no partial candidates retained).
bool fit_placement_ablation(const TraceLog& log, const TraceExpectation& expected,
                            const AblationFitRequest& request, const std::string& source_label,
                            bool synthetic_fixture, AblationFitReport& out, std::string& err);

/// Render the fit report as deterministic canonical JSON (fixed key order, nested
/// canonical CBO-07 candidate reports, trailing newline). Same report always yields
/// the same bytes. Requires a report produced by fit_placement_ablation.
std::string render_placement_ablation_fit_json(const AblationFitReport& report);

}  // namespace basalt::core
