// include/basalt/core/cbo07_regime_table.hpp - CBO-07 deterministic C1-C8 regime
// table and train-only Pareto frontier over placement-ablation fit reports.
//
// Partial CBO-07 CPU-only reporting step: consumes one caller-supplied
// AblationFitReport per C1..C8 concurrency regime, verifies that every report is
// internally consistent and shares one replay config/objective/catalog size, and
// reports before (caller-selected baseline candidate) vs after (fit-selected
// candidate) ablation metrics per chronological segment. Fit reports are also
// revalidated fail-closed against the accepted replay invariants (counter/ratio
// relations, structural replay config, positive catalog size, total peak/final
// and per-phase segment equality). The Pareto frontier is
// computed ONLY from the train segment over two explicit, non-added axes:
// minimize source_load_bytes and maximize byte_hit_ratio. Validation/holdout are
// copied for inspection and never read for frontier membership or selection.
//
// Schema completeness: this ablation table has no host/peer transfer split,
// predicted critical-path ns, confidence or emitted-token counts. Those fields are
// rendered as explicit JSON null (never zero) so consumers cannot mistake missing
// data for a measured value. No hardware, throughput/TPS, runtime hook, residency
// action or fixed threshold is added here; synthetic fixtures remain dry-only.
#pragma once

#include "basalt/core/cbo07_trace_fixture.hpp"
#include "basalt/core/placement_ablation_fit.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic regime table renderer.
const char* cbo07_regime_table_schema_version();

/// One caller-supplied regime entry. `fit` must be one internally consistent fit
/// report for `regime`; `baseline_candidate_index` selects the "before" candidate
/// from `fit.candidates` and must be in range. All fields are explicit input.
struct Cbo07RegimeTableEntry {
    /// §8.4 concurrency regime input; unit enum regime C1 to C8; source: caller
    /// Cbo07RegimeTableEntry field; trigger: build_cbo07_regime_table invocation;
    /// consumer: exact-once C1 to C8 coverage check, canonical row ordering and
    /// cbo_concurrency_slots width; test test_build_and_schema,
    /// test_validation_failures_and_reset.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 per-regime placement-ablation fit input; unit AblationFitReport from
    /// accepted fit_placement_ablation; source: caller Cbo07RegimeTableEntry field;
    /// trigger: build_cbo07_regime_table invocation; consumer: fail-closed fit
    /// objective, candidate, provenance, train-optimum and cross-regime consistency
    /// validation plus selected, baseline and Pareto row derivation; test
    /// test_build_and_schema, test_validation_failures_and_reset,
    /// test_hardening_failures_and_reset.
    AblationFitReport fit;
    /// §8.4 baseline candidate selector; unit candidate index into fit candidates;
    /// source: caller Cbo07RegimeTableEntry field; trigger:
    /// build_cbo07_regime_table invocation; consumer: range check and before-side
    /// baseline candidate id and replay report selection; test
    /// test_build_and_schema, test_validation_failures_and_reset.
    size_t baseline_candidate_index = 0;
};

/// One canonical C1..C8 row. `selected`/`baseline` retain the full replay reports
/// (including provenance and policies) for the "after" and "before" sides.
struct Cbo07RegimeRow {
    /// §8.4 row concurrency regime; unit enum regime C1 to C8; source: entry
    /// regime copy; trigger: build_cbo07_regime_table invocation; consumer:
    /// canonical JSON regime label and row ordering; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 derived active slot count; unit active agent slots count 1 to 8;
    /// source: cbo_concurrency_slots of regime; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// concurrency_slots field and slot-width reporting; test
    /// test_build_and_schema, test_json_determinism_and_escaping.
    uint32_t concurrency_slots = 0;
    /// §8.4 selected after candidate index; unit candidate index into fit
    /// candidates; source: fit selected_candidate_index; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// selected_candidate_index and selected-on-frontier membership check; test
    /// test_build_and_schema, test_json_determinism_and_escaping.
    size_t selected_candidate_index = 0;
    /// §8.4 selected after candidate id; unit safe ASCII candidate id token;
    /// source: fit selected_candidate_id; trigger: build_cbo07_regime_table
    /// invocation; consumer: canonical JSON selected_candidate_id field; test
    /// test_build_and_schema, test_json_determinism_and_escaping.
    std::string selected_candidate_id;
    /// §8.4 baseline before candidate index; unit candidate index into fit
    /// candidates; source: entry baseline_candidate_index; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// baseline_candidate_index and baseline-on-frontier membership check; test
    /// test_build_and_schema, test_json_determinism_and_escaping.
    size_t baseline_candidate_index = 0;
    /// §8.4 baseline before candidate id; unit safe ASCII candidate id token;
    /// source: fit candidates at baseline_candidate_index; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// baseline_candidate_id field; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    std::string baseline_candidate_id;
    /// §8.4 before-side replay report; unit AblationReplayReport from fit;
    /// source: fit baseline candidate report; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON before object
    /// rendering and before/after metric comparison; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    AblationReplayReport baseline;
    /// §8.4 after-side replay report; unit AblationReplayReport from fit;
    /// source: fit selected candidate report; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON after object
    /// rendering and before/after metric comparison; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    AblationReplayReport selected;
    /// §8.4 train-only Pareto frontier indices; unit candidate indices in ascending
    /// input order; source: train segment metrics of fit candidates; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// pareto_frontier_indices and selected/baseline frontier flags; test
    /// test_build_and_schema. Equal metric points do not dominate each other, so
    /// both remain listed.
    std::vector<size_t> pareto_frontier_indices;
    /// §8.4 train-only Pareto frontier ids; unit safe ASCII candidate id tokens;
    /// source: fit candidate ids matching pareto_frontier_indices; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// pareto_frontier_candidate_ids; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    std::vector<std::string> pareto_frontier_candidate_ids;
    /// §8.4 selected candidate frontier membership; unit bool; source: membership
    /// of selected_candidate_index in pareto_frontier_indices; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// selected_on_pareto_frontier flag; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    bool selected_on_pareto_frontier = false;
    /// §8.4 baseline candidate frontier membership; unit bool; source: membership
    /// of baseline_candidate_index in pareto_frontier_indices; trigger:
    /// build_cbo07_regime_table invocation; consumer: canonical JSON
    /// baseline_on_pareto_frontier flag; test test_build_and_schema,
    /// test_json_determinism_and_escaping.
    bool baseline_on_pareto_frontier = false;
};

/// Complete deterministic table in canonical C1..C8 order. On validation failure
/// `out` is reset to default and `err` is non-empty.
struct Cbo07RegimeTable {
    /// §8.4 table schema identifier; unit schema token cbo07-regime-table-v1;
    /// source: internal kSchema constant on successful build; trigger: successful
    /// build_cbo07_regime_table invocation; consumer: canonical JSON schema and kind
    /// header and caller schema checks; test test_build_and_schema,
    /// test_json_determinism_and_escaping, test_validation_failures_and_reset.
    std::string schema_version;
    /// §8.4 shared selection objective; unit enum AblationSelectionObjective from
    /// first fitted entry; source: validated shared fit objective across regimes;
    /// trigger: successful build_cbo07_regime_table invocation; consumer:
    /// canonical JSON objective field and train-only selection provenance; test
    /// test_build_and_schema, test_json_determinism_and_escaping,
    /// test_validation_failures_and_reset.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 canonical regime rows; unit canonical C1 to C8 rows; source: built rows
    /// ordered by regime; trigger: successful build_cbo07_regime_table invocation;
    /// consumer: canonical JSON rows and regime_count rendering and downstream
    /// CBO-07 report joins; test test_build_and_schema,
    /// test_json_determinism_and_escaping, test_validation_failures_and_reset.
    std::vector<Cbo07RegimeRow> rows;
};

/// Build a complete C1..C8 table fail-closed. Requires exactly one entry for each
/// of c1..c8 (no missing/duplicate/invalid regime), portable ASCII candidate id
/// tokens (<=64 bytes, unique per fit), valid selected/baseline indices and
/// consistent fit/candidate provenance (identity/epoch/generation/source/completeness/
/// replay config/catalog size). Revalidates each candidate policy config (valid
/// policy/ageing enums, capacity > 0, finite non-negative weights with the replay
/// ageing-mode/half-life rules), derived trace-completeness flags, train-only
/// selection optimality (strict objective with lower-index tie-break) and metric
/// consistency (derived ratios from counters, hit/miss/byte/admission/bypass sums,
/// resident bounds, per-phase sums and additive segment totals). Returns false with
/// `err` and resets `out` on any violation.
bool build_cbo07_regime_table(const std::vector<Cbo07RegimeTableEntry>& entries,
                              Cbo07RegimeTable& out, std::string& err);

/// Render the table as deterministic canonical JSON with fixed key order, safe
/// string escaping, explicit null placeholders for unavailable schema fields and a
/// trailing newline. Pure offline CPU-only rendering; same table yields identical
/// bytes. Manual unvalidated input strings still render as escaped valid JSON.
std::string render_cbo07_regime_table_json(const Cbo07RegimeTable& table);

}  // namespace basalt::core
