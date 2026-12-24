// include/basalt/core/cbo07_regime_prediction.hpp - CBO-07 C1-C8 predicted
// critical-path/confidence summary joined from trace->stats->cost->plan replay reports.
//
// Partial CBO-07 CPU-only reporting step: joins the accepted deterministic C1-C8
// regime table (train-only ablation selection) with one already validated
// TraceCostPlanReplayReport per C1..C8 concurrency regime for one shared
// ExpertPhase. For every regime and chronological segment it aggregates only data
// already produced by the accepted CBO-02/03/04/05/06/07 components:
//   - predicted_critical_path_ns: serial local-baseline horizon diagnostic, the
//     saturating sum over observed experts of the local candidate's
//     `horizon_selected_ns` (CBO-05 `selected_ns`, nominal unless that route used
//     low-confidence conservative fallback, times forecast expected_distinct_loads).
//     It is unknown (JSON null) when no expert was observed or when any observed
//     expert has no eligible/finite local candidate; it is never synthesized as 0.
//   - confidence_min: conservative minimum over observed experts of the collector
//     heuristic `estimate.confidence` (unit ratio [0,1]); unknown (null) when the
//     segment observed no expert. This echoes the sample/age heuristic documented in
//     expert_stats.cpp, not a calibrated residual-error confidence.
//   - plan conservative values/migration/net gain and admitted/evicted bytes from
//     the accepted CBO-06 planner segment (units ns/bytes, never added to bytes).
// Provenance is fail-closed: the plan reports must match the table row selected trace
// identity/replay config/catalog size/epoch/generation/source/completeness, share
// one model/pack/engine/topology identity, one replay config/catalog size, one phase
// and one clock mode across C1..C8. Each segment's plan/nested snapshot epoch pair
// must be the fresh-collector epoch 0 produced by replay_trace_expert_stats (the
// report/table stats_epoch is the caller-expected epoch echoed separately), and the
// echoed plan net gain must satisfy planned - baseline - migration within double
// rounding. No hardware measurement, runtime hook, residency
// mutation, hidden threshold/default or throughput/TPS claim is added. Synthetic
// fixtures remain dry-only; output schema stays separate from the accepted regime
// table/emitted-token report schemas.
#pragma once

#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/trace_cost_plan_replay.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic prediction summary renderer.
const char* cbo07_regime_prediction_schema_version();

/// One caller plan report per C1..C8 regime. `plan` must have been produced by
/// replay_trace_cost_plan for the matching trace identity/config/catalog/phase.
struct Cbo07RegimePredictionEntry {
    /// §8.4 caller plan entry regime key; unit: enum regime C1 to C8; source:
    /// caller-supplied Cbo07RegimePredictionEntry keyed to one C1 to C8 regime;
    /// trigger: caller builds eight entries before build_cbo07_regime_prediction;
    /// consumer: duplicate/missing regime lookup and C1 to C8 plan entry dispatch;
    /// test test_schema_and_exact_prediction_join,
    /// test_validation_failures_reset_output.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 caller replay plan report for the matching regime; unit: validated
    /// TraceCostPlanReplayReport object; source: accepted replay_trace_cost_plan
    /// output for matching trace identity config catalog and phase; trigger: caller
    /// plan replay; consumer: provenance equality against selected regime table row
    /// and segment summarization input; test test_schema_and_exact_prediction_join,
    /// test_validation_failures_reset_output.
    TraceCostPlanReplayReport plan;
};

/// One chronological segment prediction summary. Every field is either echoed
/// from the validated plan segment or derived exactly as documented below.
struct Cbo07RegimePredictionSegment {
    /// Observed experts of the shared phase in this segment; unit experts; source:
    /// plan segment expert rows; trigger prediction join; consumer: confidence/CP
    /// denominator; test exact_prediction_join.
    uint64_t observed_experts = 0;
    /// Observed experts whose route estimate used conservative low-confidence
    /// fallback (`estimate.low_confidence_fallback`); unit experts; source: CBO-05
    /// estimate; trigger prediction join; consumer: confidence caveat; test
    /// low_confidence_and_unknown_cost_counted. The accepted estimator leaves this
    /// route flag false when every candidate is ineligible, even if forecast
    /// low_confidence is true, so the counter follows the estimate flag (0 there).
    uint64_t low_confidence_experts = 0;
    /// Observed experts with `priced.cost_known == false` (missing/unknown cost
    /// measurement); unit experts; source: CBO-06 cost-gating output; trigger
    /// prediction join; consumer: unknown-cost caveat; test
    /// low_confidence_and_unknown_cost_counted.
    uint64_t cost_unknown_experts = 0;
    /// True only when observed_experts > 0, so confidence_min is defined; unit
    /// bool; source: prediction join; trigger join; consumer: nullable JSON field;
    /// test exact_prediction_join and empty_segment_nulls.
    bool confidence_known = false;
    /// Minimum over observed experts of `estimate.confidence` (conservative);
    /// unit ratio [0,1]; source: CBO-05 estimate / collector heuristic; trigger
    /// join; consumer: conservative fallback caveat/report; test
    /// exact_prediction_join and empty_segment_nulls. Valid only when
    /// confidence_known; not a calibrated residual-error confidence.
    double confidence_min = 0.0;
    /// True only when observed_experts > 0 and every observed expert has an
    /// eligible finite local candidate horizon cost; unit bool; source: CBO-05
    /// candidate rows; trigger join; consumer: nullable JSON field; test
    /// exact_prediction_join, unknown_local_candidate_null and empty_segment_nulls.
    bool predicted_critical_path_known = false;
    /// Sum over observed experts of the local candidate's `horizon_selected_ns`
    /// in long double, stored as finite double; unit ns; source: CBO-05 local
    /// candidate `horizon_selected_ns`; trigger join; consumer: offline predicted
    /// local-baseline horizon critical-path diagnostic (never hardware TPS); test
    /// exact_prediction_join. Valid only when predicted_critical_path_known.
    double predicted_critical_path_ns = 0.0;
    /// Planner segment conservative baseline value; unit ns; source: CBO-06 plan;
    /// trigger planner replay; consumer: offline value/net-gain report; test
    /// exact_prediction_join and echo_plan_values.
    double predicted_baseline_value_ns = 0.0;
    /// Planner segment conservative planned value; unit ns; source: CBO-06 plan;
    /// trigger planner replay; consumer: offline value/net-gain report; test
    /// exact_prediction_join and echo_plan_values.
    double predicted_planned_value_ns = 0.0;
    /// Planner segment admitted migration cost; unit ns; source: CBO-06 plan;
    /// trigger planner replay; consumer: offline cost report; test
    /// exact_prediction_join and echo_plan_values.
    double predicted_migration_cost_ns = 0.0;
    /// Planner segment conservative net gain; unit ns (signed finite); source:
    /// CBO-06 plan; trigger planner replay; consumer: offline Pareto/benefit
    /// report; test exact_prediction_join and echo_plan_values. Validated against
    /// planned - baseline - migration up to 8*epsilon*scale double rounding.
    double predicted_net_gain_ns = 0.0;
    /// Planner segment admitted bytes; unit bytes; source: CBO-06 plan; trigger
    /// planner replay; consumer: migration/memory report; test echo_plan_values.
    uint64_t admitted_bytes = 0;
    /// Planner segment evicted bytes; unit bytes; source: CBO-06 plan; trigger
    /// planner replay; consumer: churn/memory report; test echo_plan_values.
    uint64_t evicted_bytes = 0;
    /// Planner segment admitted row count; unit rows; source: CBO-06 plan;
    /// trigger planner replay; consumer: explain/report; test echo_plan_values.
    uint64_t admitted_count = 0;
    /// Planner segment evicted row count; unit rows; source: CBO-06 plan;
    /// trigger planner replay; consumer: explain/report; test echo_plan_values.
    uint64_t evicted_count = 0;
};

/// One canonical C1..C8 prediction row.
struct Cbo07RegimePredictionRow {
    /// §8.4 copied concurrency regime; unit: enum regime C1 to C8; source:
    /// validated Cbo07RegimeRow regime of matching regime table row; trigger:
    /// successful build_cbo07_regime_prediction invocation; consumer: canonical C1
    /// to C8 row ordering and JSON regime label; test
    /// test_schema_and_exact_prediction_join.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 copied active slot count; unit: concurrency slots count 1 to 8; source:
    /// validated Cbo07RegimeRow concurrency_slots of matching regime table row;
    /// trigger: successful build_cbo07_regime_prediction invocation; consumer:
    /// canonical JSON concurrency_slots field and row concurrency metadata; test
    /// test_schema_and_exact_prediction_join.
    uint32_t concurrency_slots = 0;
    /// §8.4 copied selected candidate id; unit: safe ASCII candidate id token;
    /// source: validated Cbo07RegimeRow selected_candidate_id of matching regime
    /// table row; trigger: successful build_cbo07_regime_prediction invocation;
    /// consumer: canonical JSON selected_candidate_id field and row identity; test
    /// test_schema_and_exact_prediction_join.
    std::string selected_candidate_id;
    /// §8.4 chronological train segment prediction; unit:
    /// Cbo07RegimePredictionSegment report object; source: matching validated plan
    /// report train segment and nested stats train snapshot; trigger: successful
    /// build_cbo07_regime_prediction invocation; consumer: canonical JSON train
    /// segment reporting; test test_schema_and_exact_prediction_join,
    /// test_empty_segment_nulls.
    Cbo07RegimePredictionSegment train;
    /// §8.4 chronological validation segment prediction; unit:
    /// Cbo07RegimePredictionSegment report object; source: matching validated plan
    /// report validation segment and nested stats validation snapshot; trigger:
    /// successful build_cbo07_regime_prediction invocation; consumer: canonical JSON
    /// validation segment reporting; test test_schema_and_exact_prediction_join,
    /// test_empty_segment_nulls.
    Cbo07RegimePredictionSegment validation;
    /// §8.4 chronological holdout segment prediction; unit:
    /// Cbo07RegimePredictionSegment report object; source: matching validated plan
    /// report holdout segment and nested stats holdout snapshot; trigger: successful
    /// build_cbo07_regime_prediction invocation; consumer: canonical JSON holdout
    /// segment reporting; test test_schema_and_exact_prediction_join,
    /// test_empty_segment_nulls.
    Cbo07RegimePredictionSegment holdout;
    /// §8.4 chronological total segment prediction; unit:
    /// Cbo07RegimePredictionSegment report object; source: matching validated plan
    /// report total segment and nested stats total snapshot; trigger: successful
    /// build_cbo07_regime_prediction invocation; consumer: canonical JSON total
    /// segment reporting; test test_schema_and_exact_prediction_join,
    /// test_empty_segment_nulls.
    Cbo07RegimePredictionSegment total;
};

/// Complete deterministic prediction report in canonical C1..C8 order. On
/// validation failure `out` is reset to default and `err` is non-empty.
struct Cbo07RegimePredictionReport {
    /// §8.4 report schema identifier; unit: schema string
    /// cbo07-regime-prediction-v1; source: fixed kSchema constant; trigger:
    /// successful build_cbo07_regime_prediction invocation; consumer: canonical JSON
    /// schema field and schema provenance; test
    /// test_schema_and_exact_prediction_join.
    std::string schema_version;
    /// §8.4 copied ablation selection objective; unit: enum objective token; source:
    /// validated Cbo07RegimeTable objective; trigger: successful
    /// build_cbo07_regime_prediction invocation; consumer: canonical JSON objective
    /// field and regime table context; test test_schema_and_exact_prediction_join.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 shared trace model identifier; unit: safe ASCII model id token; source:
    /// shared selected trace identity model_id from validated regime table; trigger:
    /// successful build_cbo07_regime_prediction invocation; consumer: canonical JSON
    /// model_id field and provenance check; test
    /// test_schema_and_exact_prediction_join.
    std::string model_id;
    /// §8.4 shared trace pack hash; unit: safe ASCII pack sha256 token; source:
    /// shared selected trace identity pack_sha256 from validated regime table;
    /// trigger: successful build_cbo07_regime_prediction invocation; consumer:
    /// canonical JSON pack_sha256 field and provenance check; test
    /// test_schema_and_exact_prediction_join.
    std::string pack_sha256;
    /// §8.4 shared trace engine commit; unit: safe ASCII engine commit token; source:
    /// shared selected trace identity engine_commit from validated regime table;
    /// trigger: successful build_cbo07_regime_prediction invocation; consumer:
    /// canonical JSON engine_commit field and provenance check; test
    /// test_schema_and_exact_prediction_join.
    std::string engine_commit;
    /// §8.4 shared trace topology hash; unit: safe ASCII topology hash token; source:
    /// shared selected trace identity topology_hash from validated regime table;
    /// trigger: successful build_cbo07_regime_prediction invocation; consumer:
    /// canonical JSON topology_hash field and provenance check; test
    /// test_schema_and_exact_prediction_join.
    std::string topology_hash;
    /// §8.4 shared plan phase code; unit: phase code token prefill decode verify
    /// draft; source: shared validated plan report phase; trigger: successful
    /// build_cbo07_regime_prediction invocation; consumer: canonical JSON phase field
    /// and cross-regime phase equality check; test
    /// test_schema_and_exact_prediction_join.
    std::string phase;
    /// §8.4 shared plan clock mode code; unit: clock mode code token none or
    /// elapsed_ns; source: shared validated plan report clock_mode; trigger:
    /// successful build_cbo07_regime_prediction invocation; consumer: canonical JSON
    /// clock_mode field and cross-regime clock mode equality check; test
    /// test_schema_and_exact_prediction_join.
    std::string clock_mode;
    /// §8.4 shared replay seed; unit: replay seed integer; source: shared validated
    /// plan replay_config seed; trigger: successful build_cbo07_regime_prediction
    /// invocation; consumer: canonical JSON seed field and provenance check; test
    /// test_schema_and_exact_prediction_join.
    uint64_t seed = 0;
    /// §8.4 canonical prediction rows; unit: canonical C1 to C8 prediction row
    /// list; source: derived Cbo07RegimePredictionRow entries from validated table
    /// and plan reports; trigger: successful build_cbo07_regime_prediction
    /// invocation; consumer: canonical JSON rows array and regime_count; test
    /// test_schema_and_exact_prediction_join, test_empty_segment_nulls,
    /// test_validation_failures_reset_output.
    std::vector<Cbo07RegimePredictionRow> rows;
};

/// Validate the accepted regime table, all eight plan reports and their shared
/// provenance fail-closed, then derive the C1..C8 prediction summary. On any
/// invalid input or non-finite derived value returns false with `err` and resets
/// `out` to default. Never mutates inputs.
bool build_cbo07_regime_prediction(const Cbo07RegimeTable& table,
                                   const std::vector<Cbo07RegimePredictionEntry>& entries,
                                   Cbo07RegimePredictionReport& out, std::string& err);

/// Render the prediction report as deterministic canonical JSON with fixed key
/// order, JSON-safe string escaping, canonical finite doubles, explicit null for
/// unknown confidence/critical-path values and a trailing newline. Manual
/// unvalidated report values still render as escaped valid JSON (non-finite
/// doubles render as null). Same report always yields identical bytes.
std::string render_cbo07_regime_prediction_json(const Cbo07RegimePredictionReport& report);

}  // namespace basalt::core
