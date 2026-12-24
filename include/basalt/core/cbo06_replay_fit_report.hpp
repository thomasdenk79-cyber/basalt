// include/basalt/core/cbo06_replay_fit_report.hpp - deterministic canonical
// JSON renderer for a replay-fitted CBO-06 plan selection -> planner config.
//
// Partial CBO-06/CBO-07 CPU-only reporting step: renders the result of
// wire_selected_ablation_fit_to_plan_config (ReplayFittedPlanSelection) as a
// canonical `cbo06-replay-fitted-plan-v1` JSON document for reproducible offline
// inspection. This is a read-only report of mapping provenance and the resolved
// planner configuration; it does not run the planner, mutate residency, add a
// runtime hook or claim hardware throughput.
#pragma once

#include "basalt/core/cbo06_replay_fit_wiring.hpp"

#include <string>

namespace basalt::core {

/// Schema identifier for the deterministic replay-fitted plan renderer.
const char* cbo06_replay_fit_report_schema_version();

/// Render one replay-fitted selection and resolved planner config as
/// deterministic canonical JSON with fixed key order, safe string escaping and
/// a trailing newline. Same input yields identical bytes. The CLI path always
/// validates through wire_selected_ablation_fit_to_plan_config before rendering;
/// manual unvalidated input stays the caller trust boundary.
std::string render_cbo06_replay_fit_selection_json(
    const ReplayFittedPlanSelection& selection);

}  // namespace basalt::core
