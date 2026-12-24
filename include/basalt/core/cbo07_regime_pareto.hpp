// include/basalt/core/cbo07_regime_pareto.hpp - CBO-07 C1-C8 Pareto/goal-conflict
// and chronological-segment change report over the accepted regime table,
// emitted-token report and predicted critical-path/confidence report.
//
// Partial CBO-07 CPU-only reporting step (spec §8.5, REV12 answer 5): for each
// C1..C8 regime it reports the caller-selected baseline candidate versus the
// train-selected candidate in separate, never-added units:
//   - the two accepted train Pareto axes (source_load_bytes, byte_hit_ratio)
//     with exact baseline/selected values, signed deltas and a deterministic
//     dominance/trade-off outcome per chronological segment;
//   - resident-memory peak bytes as a separate memory axis (no weighing);
//   - echoed CBO-06 planner ns/bytes diagnostics and emitted-token throughput
//     from the accepted prediction/emitted reports (separate units, never summed);
//   - train-only frontier membership and dominated-candidate counts.
// Dominated candidates are those outside the accepted train Pareto frontier for
// (minimize source_load_bytes, maximize byte_hit_ratio); validation/holdout are
// copied for inspection only and never used for frontier membership or selection.
// Note: for one validated trace total_access_bytes is identical across policies,
// so source_load_bytes and byte_hit_ratio are mathematically related and a
// two-axis trade-off_open is not expected on accepted inputs; the report still
// classifies both axes generally and flags cross-unit goal conflicts separately
// (transfer bytes improved while peak resident memory worsened, or conservative
// planner net gain negative). There is no hidden weighting, fixed threshold,
// combined scalar score or automatic migration decision: goal conflicts stay open
// ("weighing":"none").
// "Spread" here is only the deterministic range of the baseline->selected delta
// across the three chronological segments (train/validation/holdout); repeated-run
// statistical spread, p95 CI, replicate stability and calibrated confidence are
// unavailable in deterministic offline replay and remain explicit null/unavailable
// fields. Synthetic fixtures remain dry-only and no hardware/TPS claim is made.
#pragma once

#include "basalt/core/cbo07_regime_emitted.hpp"
#include "basalt/core/cbo07_regime_prediction.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/run_summary_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic Pareto/goal-conflict report renderer.
const char* cbo07_regime_pareto_schema_version();

/// Deterministic two-axis outcome between baseline and selected candidate for one
/// segment, computed only from the accepted Pareto axes:
/// source_load_bytes (lower is better) and byte_hit_ratio (higher is better).
enum class Cbo07ParetoOutcome {
    /// Selected is <= baseline on source bytes and >= on byte hit ratio with at
    /// least one strict improvement.
    selected_dominates,
    /// Baseline is <= selected on source bytes and >= on byte hit ratio with at
    /// least one strict improvement.
    baseline_dominates,
    /// One axis improves while the other worsens; no weighing is applied.
    tradeoff_open,
    /// Both Pareto axes are exactly equal; neither dominates.
    equal_on_axes,
};

/// Stable JSON token for an outcome ("selected_dominates", "baseline_dominates",
/// "tradeoff_open" or "equal_on_axes"). Returns "" for an invalid enum value.
const char* cbo07_pareto_outcome_code(Cbo07ParetoOutcome outcome);

/// One chronological segment (train/validation/holdout/total) of one regime.
/// `class` = report value; keys are (regime, segment); all values are derived
/// fail-closed from validated accepted reports; no hidden measurement is added.
struct Cbo07RegimeParetoSegment {
    /// Exact baseline total source load bytes; unit bytes; source: accepted
    /// regime table baseline metrics; trigger table build; consumer: Pareto axis/
    /// delta; test valid_report_exact_values.
    uint64_t baseline_source_load_bytes = 0;
    /// Exact selected total source load bytes; unit bytes; source: accepted
    /// regime table selected metrics; trigger table build; consumer: Pareto axis/
    /// delta; test valid_report_exact_values.
    uint64_t selected_source_load_bytes = 0;
    /// Signed change selected - baseline; unit bytes (signed double, exact for
    /// magnitudes <= 2^53); source: table metrics; trigger report build; consumer:
    /// per-scenario change/range reporting; test valid_report_exact_values. Rounded
    /// to +0.0 when equal; exact values remain in the two fields above.
    double source_load_bytes_delta = 0.0;
    /// Exact baseline total byte hit ratio; unit ratio [0,1]; source: accepted
    /// table baseline metrics; trigger table build; consumer: Pareto axis/delta;
    /// test valid_report_exact_values.
    double baseline_byte_hit_ratio = 0.0;
    /// Exact selected total byte hit ratio; unit ratio [0,1]; source: accepted
    /// table selected metrics; trigger table build; consumer: Pareto axis/delta;
    /// test valid_report_exact_values.
    double selected_byte_hit_ratio = 0.0;
    /// Signed change selected - baseline; unit ratio [0,1]; source: table metrics;
    /// trigger report build; consumer: change/range/outcome; test
    /// valid_report_exact_values and outcome_matrix.
    double byte_hit_ratio_delta = 0.0;
    /// Exact baseline peak resident bytes; unit bytes; source: accepted table
    /// baseline metrics; trigger table build; consumer: separate memory axis (not
    /// weighed against the two Pareto axes); test valid_report_exact_values.
    uint64_t baseline_peak_resident_bytes = 0;
    /// Exact selected peak resident bytes; unit bytes; source: accepted table
    /// selected metrics; trigger table build; consumer: separate memory axis; test
    /// valid_report_exact_values.
    uint64_t selected_peak_resident_bytes = 0;
    /// Signed change selected - baseline peak bytes; unit bytes; source: table
    /// metrics; trigger report build; consumer: separate memory report; test
    /// valid_report_exact_values.
    double peak_resident_bytes_delta = 0.0;
    /// Dominance/trade-off outcome on the two Pareto axes; unit enum token;
    /// source: table metrics; trigger report build; consumer: §8.5 goal-conflict
    /// reporting (no automatic adoption); test outcome_matrix.
    Cbo07ParetoOutcome outcome = Cbo07ParetoOutcome::equal_on_axes;
    /// True exactly when outcome == tradeoff_open; unit bool; source: report
    /// build; trigger report build; consumer: Pareto conflict-left-open reporting;
    /// test outcome_matrix_and_range.
    bool goal_conflict = false;
    /// True when transfer bytes and resident memory move in opposite beneficial
    /// directions (source_load_bytes decreased while peak_resident_bytes increased,
    /// or vice versa); unit bool; source: table metrics; trigger report build;
    /// consumer: cross-unit goal-conflict reporting left open without weighing;
    /// test outcome_matrix_and_range.
    bool transfer_vs_memory_conflict = false;
    /// True when the echoed planner conservative net gain is negative; unit bool;
    /// source: accepted prediction segment; trigger planner replay; consumer:
    /// cross-unit conflict/regression flag left open without hidden weighting;
    /// test prediction_echo_matches.
    bool predicted_net_gain_negative = false;
    /// Echoed observed expert count; unit experts; source: accepted prediction
    /// segment; trigger plan replay; consumer: confidence caveat; test
    /// prediction_echo_matches.
    uint64_t observed_experts = 0;
    /// Echoed route low-confidence-fallback count; unit experts; source: accepted
    /// prediction segment; trigger plan replay; consumer: confidence caveat; test
    /// prediction_echo_matches.
    uint64_t low_confidence_experts = 0;
    /// Echoed unknown-cost expert count; unit experts; source: accepted prediction
    /// segment; trigger plan replay; consumer: cost-unknown caveat; test
    /// prediction_echo_matches.
    uint64_t cost_unknown_experts = 0;
    /// Echoed collector heuristic confidence availability; unit bool; source:
    /// accepted prediction segment; trigger plan replay; consumer: nullable JSON
    /// confidence_min; test prediction_echo_matches.
    bool confidence_known = false;
    /// Echoed collector heuristic minimum confidence; unit ratio [0,1]; source:
    /// accepted prediction segment; trigger plan replay; consumer: confidence
    /// caveat (not calibrated residual confidence); test prediction_echo_matches.
    /// Rendered as JSON null when confidence_known is false.
    double confidence_min = 0.0;
    /// Echoed predicted critical-path availability; unit bool; source: accepted
    /// prediction segment; trigger plan replay; consumer: nullable JSON
    /// predicted_critical_path_ns; test prediction_echo_matches.
    bool predicted_critical_path_known = false;
    /// Echoed serial local-baseline horizon CP diagnostic; unit ns; source:
    /// accepted prediction segment; trigger plan replay; consumer: predicted-local
    /// diagnostic (not hardware TPS); test prediction_echo_matches. Rendered as
    /// JSON null when predicted_critical_path_known is false.
    double predicted_critical_path_ns = 0.0;
    /// Echoed planner conservative baseline value; unit ns; source: accepted
    /// prediction segment; trigger planner replay; consumer: ns report axis; test
    /// prediction_echo_matches.
    double predicted_baseline_value_ns = 0.0;
    /// Echoed planner conservative planned value; unit ns; source: accepted
    /// prediction segment; trigger planner replay; consumer: ns report axis; test
    /// prediction_echo_matches.
    double predicted_planned_value_ns = 0.0;
    /// Echoed planner migration cost; unit ns; source: accepted prediction segment;
    /// trigger planner replay; consumer: ns report axis; test
    /// prediction_echo_matches.
    double predicted_migration_cost_ns = 0.0;
    /// Echoed planner conservative net gain; unit ns; source: accepted prediction
    /// segment; trigger planner replay; consumer: ns Pareto-benefit context (never
    /// added to bytes/ratios); test prediction_echo_matches.
    double predicted_net_gain_ns = 0.0;
    /// Echoed planner admitted bytes; unit bytes; source: accepted prediction
    /// segment; trigger planner replay; consumer: churn/memory report; test
    /// prediction_echo_matches.
    uint64_t admitted_bytes = 0;
    /// Echoed planner evicted bytes; unit bytes; source: accepted prediction
    /// segment; trigger planner replay; consumer: churn/memory report; test
    /// prediction_echo_matches.
    uint64_t evicted_bytes = 0;
    /// Echoed planner admitted row count; unit rows; source: accepted prediction
    /// segment; trigger planner replay; consumer: action-count report; test
    /// prediction_echo_matches.
    uint64_t admitted_count = 0;
    /// Echoed planner evicted row count; unit rows; source: accepted prediction
    /// segment; trigger planner replay; consumer: action-count report; test
    /// prediction_echo_matches.
    uint64_t evicted_count = 0;
};

/// One canonical C1..C8 regime row. All fields are report values derived from
/// the accepted builders or copied from their validated reports.
struct Cbo07RegimeParetoRow {
    /// Canonical C1..C8 regime; unit enum; source: accepted table; trigger report
    /// build; consumer: canonical ordering; test valid_report_exact_values.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// Concurrency slots (1..8); unit slots; source: accepted table; trigger
    /// report build; consumer: scenario identity; test valid_report_exact_values.
    uint32_t concurrency_slots = 0;
    /// Caller-selected baseline candidate id; unit ID; source: accepted table;
    /// trigger report build; consumer: baseline identity; test
    /// valid_report_exact_values.
    std::string baseline_candidate_id;
    /// Train-selected candidate id; unit ID; source: accepted table; trigger
    /// report build; consumer: selected identity; test valid_report_exact_values.
    std::string selected_candidate_id;
    /// Baseline ablation policy code; unit policy token; source: accepted table
    /// baseline policy; trigger report build; consumer: policy report; test
    /// valid_report_exact_values.
    std::string baseline_policy;
    /// Selected ablation policy code; unit policy token; source: accepted table
    /// selected policy; trigger report build; consumer: policy report; test
    /// valid_report_exact_values.
    std::string selected_policy;
    /// Number of caller candidates in this regime fit; unit candidates; source:
    /// validated table entry; trigger report build; consumer: dominated count
    /// denominator; test valid_report_exact_values.
    size_t candidate_count = 0;
    /// Non-dominated candidates on the train two-axis frontier; unit candidates;
    /// source: accepted table frontier lists; trigger report build; consumer:
    /// dominated-candidate reporting; test valid_report_exact_values.
    size_t pareto_frontier_size = 0;
    /// candidate_count - pareto_frontier_size (dominated/discarded variants on
    /// train axes); unit candidates; source: derived; trigger report build;
    /// consumer: §8.5 dominated-variant report; test valid_report_exact_values.
    size_t dominated_candidate_count = 0;
    /// Candidate ids on the train frontier in input index order; unit IDs; source:
    /// accepted table; trigger report build; consumer: frontier reporting; test
    /// valid_report_exact_values.
    std::vector<std::string> pareto_frontier_candidate_ids;
    /// Baseline candidate is on the train Pareto frontier; unit bool; source:
    /// accepted table; trigger report build; consumer: frontier report; test
    /// valid_report_exact_values.
    bool baseline_on_pareto_frontier = false;
    /// Selected candidate is on the train Pareto frontier; unit bool; source:
    /// accepted table; trigger report build; consumer: frontier report; test
    /// valid_report_exact_values.
    bool selected_on_pareto_frontier = false;
    /// True when any segment has outcome tradeoff_open or either cross-unit goal
    /// conflict flag; unit bool; source: derived; trigger report build; consumer:
    /// goal-conflict-left-open flag; test outcome_matrix_and_range.
    bool any_goal_conflict = false;
    /// Minimum signed byte-load delta across train/validation/holdout; unit bytes;
    /// source: derived from segment deltas; trigger report build; consumer:
    /// deterministic chronological-segment change range (not statistical spread/
    /// CI); test valid_report_exact_values.
    double segment_range_source_load_bytes_delta_min = 0.0;
    /// Maximum signed byte-load delta across train/validation/holdout; unit bytes;
    /// source: derived; trigger report build; consumer: chronological-segment
    /// change range (not statistical spread/CI); test valid_report_exact_values.
    double segment_range_source_load_bytes_delta_max = 0.0;
    /// Minimum byte-hit-ratio delta across train/validation/holdout; unit ratio;
    /// source: derived; trigger report build; consumer: chronological-segment
    /// change range (not statistical spread/CI); test valid_report_exact_values.
    double segment_range_byte_hit_ratio_delta_min = 0.0;
    /// Maximum byte-hit-ratio delta across train/validation/holdout; unit ratio;
    /// source: derived; trigger report build; consumer: chronological-segment
    /// change range (not statistical spread/CI); test valid_report_exact_values.
    double segment_range_byte_hit_ratio_delta_max = 0.0;
    /// Benchmark run id echoed from the accepted emitted report; unit ID; source:
    /// accepted emitted row; trigger run_summary join; consumer: run provenance;
    /// test valid_report_exact_values.
    std::string run_id;
    /// Benchmark valid emitted tokens; unit tokens; source: accepted emitted row;
    /// trigger benchmark summary; consumer: output_tps denominator; test
    /// valid_report_exact_values.
    uint64_t emitted_tokens = 0;
    /// Benchmark measured wall time; unit ns; source: accepted emitted row;
    /// trigger benchmark summary; consumer: output_tps denominator; test
    /// valid_report_exact_values.
    uint64_t wall_ns = 0;
    /// Derived valid output throughput; unit tokens/s; source: accepted emitted
    /// row; trigger benchmark summary; consumer: §6 valid-output throughput
    /// reporting (never weighed into ns/bytes); test valid_report_exact_values.
    double output_tps = 0.0;
    /// Selected total replay bytes per emitted token; unit bytes/token; source:
    /// accepted emitted row; trigger report join; consumer: §8.5 reporting;
    /// test valid_report_exact_values.
    double bytes_per_emitted_token = 0.0;
    /// Benchmark failed request count; unit requests; source: accepted emitted
    /// row; trigger benchmark summary; consumer: comparability report; test
    /// valid_report_exact_values.
    uint64_t failed_requests = 0;
    /// Benchmark quality gate id; unit ID; source: accepted emitted row; trigger
    /// benchmark summary; consumer: comparability report; test
    /// valid_report_exact_values.
    std::string quality_gate_id;
    /// Train segment baseline/selected axes, outcome and prediction echo; unit
    /// mixed fields documented above; source: accepted reports; trigger report
    /// build; consumer: per-segment Pareto reporting; test
    /// valid_report_exact_values.
    Cbo07RegimeParetoSegment train;
    /// Validation segment (inspection only; never frontier/selection input); unit
    /// as documented above; source: accepted reports; trigger report build;
    /// consumer: per-segment reporting; test valid_report_exact_values.
    Cbo07RegimeParetoSegment validation;
    /// Holdout segment (inspection only; never frontier/selection input); unit as
    /// documented above; source: accepted reports; trigger report build;
    /// consumer: per-segment reporting; test valid_report_exact_values.
    Cbo07RegimeParetoSegment holdout;
    /// Additive total segment; unit as documented above; source: accepted reports;
    /// trigger report build; consumer: per-run Pareto reporting; test
    /// valid_report_exact_values.
    Cbo07RegimeParetoSegment total;
};

/// Complete deterministic report in canonical C1..C8 order. On validation failure
/// `out` is reset to default and `err` is non-empty.
struct Cbo07RegimeParetoReport {
    /// Schema identifier `cbo07-regime-pareto-v1`; unit token; source: builder;
    /// trigger report build; consumer: renderer/consumers; test
    /// valid_report_exact_values.
    std::string schema_version;
    /// Selection objective echoed from the accepted table; unit enum; source:
    /// accepted table; trigger report build; consumer: report context; test
    /// valid_report_exact_values.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// Model id echoed from accepted emitted/prediction report; unit ID; source:
    /// accepted reports; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    std::string model_id;
    /// Pack checksum token echoed from accepted prediction report; unit ID;
    /// source: accepted prediction report; trigger report build; consumer:
    /// provenance; test valid_report_exact_values.
    std::string pack_sha256;
    /// Engine commit token echoed from accepted reports; unit ID; source:
    /// accepted reports; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    std::string engine_commit;
    /// Topology token echoed from accepted reports; unit ID; source: accepted
    /// reports; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    std::string topology_hash;
    /// Benchmark build id echoed from accepted emitted report; unit ID; source:
    /// accepted emitted report; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    std::string build_id;
    /// Benchmark flags hash echoed from accepted emitted report; unit ID; source:
    /// accepted emitted report; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    std::string flags_hash;
    /// Benchmark workload hash echoed from accepted emitted report; unit ID;
    /// source: accepted emitted report; trigger report build; consumer:
    /// provenance; test valid_report_exact_values.
    std::string workload_hash;
    /// Expert phase echoed from accepted prediction report; unit token; source:
    /// accepted prediction report; trigger report build; consumer: provenance;
    /// test valid_report_exact_values.
    std::string phase;
    /// Clock mode echoed from accepted prediction report; unit token; source:
    /// accepted prediction report; trigger report build; consumer: provenance;
    /// test valid_report_exact_values.
    std::string clock_mode;
    /// Replay/benchmark seed echoed from accepted reports; unit seed; source:
    /// accepted reports; trigger report build; consumer: provenance; test
    /// valid_report_exact_values.
    uint64_t seed = 0;
    /// Canonical C1..C8 rows; unit rows; source: derived; trigger report build;
    /// consumer: renderer; test valid_report_exact_values.
    std::vector<Cbo07RegimeParetoRow> rows;
};

/// Build the Pareto/goal-conflict report fail-closed. Rebuilds and validates the
/// accepted regime table from `table_entries`, the accepted emitted-token report
/// from `table_entries`/`summaries` and the accepted prediction report from the
/// rebuilt table/`prediction_entries`, verifies the shared provenance and row
/// selected-candidate/axis agreement, then derives per-segment deltas and
/// outcomes. Any invalid input, inconsistent cross-report value or non-finite
/// delta returns false with `err` and resets `out`. Never mutates inputs.
bool build_cbo07_regime_pareto(const std::vector<Cbo07RegimeTableEntry>& table_entries,
                               const std::vector<Cbo07RegimePredictionEntry>& prediction_entries,
                               const std::vector<RunSummary>& summaries,
                               Cbo07RegimeParetoReport& out, std::string& err);

/// Build the same Pareto/goal-conflict report from a decoded canonical
/// `cbo07-regime-prediction-v1` report instead of raw prediction plan entries.
/// Rebuilds and validates the accepted regime table and emitted-token report
/// from `table_entries`/`summaries`, re-validates every prediction segment's
/// documented invariants (empty-segment zero change, nullable confidence and
/// critical path, finite non-negative planner values, net-gain identity) and
/// cross-binds the prediction report's schema, provenance, objective, canonical
/// C1..C8 rows and selected-candidate ids to the rebuilt accepted reports, then
/// derives per-segment deltas and outcomes. Any invalid input, inconsistent
/// cross-report value or non-finite delta returns false with `err` and resets
/// `out`. Never mutates inputs.
bool build_cbo07_regime_pareto_from_prediction_report(
    const std::vector<Cbo07RegimeTableEntry>& table_entries,
    const Cbo07RegimePredictionReport& prediction, const std::vector<RunSummary>& summaries,
    Cbo07RegimeParetoReport& out, std::string& err);

/// Render the report as deterministic canonical JSON with fixed key order, JSON-
/// safe string escaping, canonical finite doubles, explicit null for unknown
/// confidence/critical-path values and a trailing newline. Non-finite manual
/// values render as null. Same report always yields identical bytes.
std::string render_cbo07_regime_pareto_json(const Cbo07RegimeParetoReport& report);

}  // namespace basalt::core
