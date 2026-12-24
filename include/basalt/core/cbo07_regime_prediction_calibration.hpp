// include/basalt/core/cbo07_regime_prediction_calibration.hpp - CBO-07 residual-
// error calibrated caveat join over accepted prediction and calibration reports.
//
// Partial CBO-07/§8.4/§8.5 CPU-only reporting step: joins one validated
// `cbo07-regime-prediction-v1` report with one validated
// `cbo07-prediction-calibration-v1` report by shared ExpertPhase token and
// C1..C8 regime key. For every prediction row and chronological segment it
// echoes the collector heuristic confidence, predicted critical path and
// observed/low-confidence/cost-unknown counts, and when the matching
// (phase, regime) calibration group exists it exposes the residual-error
// statistics (p50/p95 absolute error ns, signed mean bias, underprediction
// coverage, optional relative errors) plus one derived one-sided conservative
// diagnostic `residual_adjusted_upper_ns` = predicted_critical_path_ns +
// calibration_abs_error_ns_p95 when both are known. Missing groups, unknown
// critical path, empty segments and undefined relative errors stay explicit
// JSON null/unknown, never fabricated zero. No threshold, scalar
// calibrated-confidence override, migration decision, runtime hook, hardware
// measurement or throughput/TPS claim is added; synthetic fixtures remain dry
// only. Reports in different phases or regimes are never pooled.
#pragma once

#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_prediction.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic calibrated prediction caveat renderer.
const char* cbo07_regime_prediction_calibration_schema_version();

/// One chronological segment caveat joined for one phase/regime group. All
/// fields are echoed from validated reports or derived by the documented sum.
struct Cbo07RegimePredictionCalibrationSegment {
    /// §8.4 echoed observed expert count; unit experts; source validated prediction segment; trigger join; consumer observed-expert caveat; decision context only (no threshold); test test_valid_join_exact_values.
    uint64_t observed_experts = 0;
    /// §8.4 echoed route low-confidence-fallback count; unit experts; source validated prediction segment; trigger join; consumer low-confidence caveat; decision context only (no threshold); test test_valid_join_exact_values.
    uint64_t low_confidence_experts = 0;
    /// §8.4 echoed unknown-cost expert count; unit experts; source validated prediction segment; trigger join; consumer unknown-cost caveat; decision context only (no threshold); test test_valid_join_exact_values.
    uint64_t cost_unknown_experts = 0;
    /// §8.4 echoed collector heuristic confidence availability; unit bool; source validated prediction segment; trigger join; consumer nullable JSON confidence_min; decision context only (not calibrated residual confidence); test test_valid_join_exact_values.
    bool confidence_known = false;
    /// §8.4 echoed collector heuristic minimum confidence; unit ratio [0,1]; source validated prediction segment; trigger join; consumer nullable JSON confidence_min; decision context only (not calibrated residual confidence); test test_valid_join_exact_values.
    double confidence_min = 0.0;
    /// §8.4 echoed predicted critical-path availability; unit bool; source validated prediction segment; trigger join; consumer nullable JSON predicted_critical_path_ns; decision gates residual_adjusted_upper_ns only; test test_valid_join_exact_values.
    bool predicted_critical_path_known = false;
    /// §8.4 echoed serial local-baseline horizon critical-path diagnostic; unit ns; source validated prediction segment; trigger join; consumer nullable JSON predicted_critical_path_ns and upper-sum input; decision context only (not hardware TPS); test test_valid_join_exact_values.
    double predicted_critical_path_ns = 0.0;
    /// True only when a matching (phase, regime) calibration group exists; unit bool; source validated calibration report lookup; trigger join; consumer nullable calibration JSON fields and upper sum; decision prevents missing-group zero misinterpretation; test test_missing_group_and_cross_phase_not_used.
    bool calibration_group_found = false;
    /// Matching calibration group sample count; internal 0 when not found; unit samples; source matched calibration group; trigger join; consumer calibration_sample_count report; decision sample-size context only (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    uint64_t calibration_sample_count = 0;
    /// Matching calibration group relative-error sample count; internal 0 when not found; unit samples; source matched calibration group; trigger join; consumer relative-error denominator report; decision relative-error availability context; test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    uint64_t calibration_relative_error_count = 0;
    /// True only when matched group has relative_error_count > 0; unit bool; source matched calibration group; trigger join; consumer nullable relative_error_p50/p95 JSON fields; decision prevents zero-cost relative-error misinterpretation; test test_valid_join_exact_values.
    bool calibration_relative_error_known = false;
    /// Matching calibration group underprediction count; internal 0 when not found; unit samples; source matched calibration group; trigger join; consumer conservative coverage report; decision descriptive coverage only (no threshold); test test_valid_join_exact_values.
    uint64_t calibration_underprediction_count = 0;
    /// Matching calibration group underprediction ratio; internal 0.0 and JSON null when group not found; unit ratio [0,1]; source matched calibration group; trigger join; consumer conservative coverage report; decision descriptive only (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    double calibration_underprediction_ratio = 0.0;
    /// Matching calibration group signed prediction bias mean; internal 0.0 and JSON null when group not found; unit ns; source matched calibration group; trigger join; consumer bias caveat report; decision descriptive only (no correction); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    double calibration_signed_error_ns_mean = 0.0;
    /// Matching calibration group median absolute error; internal 0.0 and JSON null when group not found; unit ns; source matched calibration group; trigger join; consumer error-spread caveat; decision descriptive only (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    double calibration_abs_error_ns_p50 = 0.0;
    /// Matching calibration group nearest-rank p95 absolute error; internal 0.0 and JSON null when group not found; unit ns; source matched calibration group; trigger join; consumer upper-sum input and tail caveat; decision one-sided upper diagnostic only (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    double calibration_abs_error_ns_p95 = 0.0;
    /// Matching calibration group median relative absolute error; internal 0.0 and JSON null when not found or relative unknown; unit ratio; source matched calibration group; trigger join; consumer optional normalized caveat; decision descriptive only (no threshold); test test_valid_join_exact_values.
    double calibration_relative_error_p50 = 0.0;
    /// Matching calibration group nearest-rank p95 relative absolute error; internal 0.0 and JSON null when not found or relative unknown; unit ratio; source matched calibration group; trigger join; consumer optional normalized tail caveat; decision descriptive only (no threshold); test test_valid_join_exact_values.
    double calibration_relative_error_p95 = 0.0;
    /// True only when predicted_critical_path_known and calibration_group_found and the derived sum is finite; unit bool; source derived join; trigger join; consumer nullable JSON residual_adjusted_upper_ns; decision explicit availability instead of fabricated zero; test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    bool residual_adjusted_upper_ns_known = false;
    /// Derived one-sided conservative diagnostic predicted_critical_path_ns + calibration_abs_error_ns_p95 when known; internal 0.0 and JSON null otherwise; unit ns; source derived long-double sum; trigger join; consumer calibrated residual upper caveat (not confidence interval, significance test or hardware TPS); decision descriptive caveat only (no threshold or override); test test_valid_join_exact_values.
    double residual_adjusted_upper_ns = 0.0;
};

/// One canonical C1..C8 joined row. All fields are echoed from the validated
/// prediction report or derived as documented above.
struct Cbo07RegimePredictionCalibrationRow {
    /// §8.4 canonical regime key; unit enum C1..C8; source validated prediction row; trigger join; consumer canonical row ordering and JSON regime label; decision identifies matching calibration group; test test_valid_join_exact_values.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 canonical slot count; unit slots 1..8; source validated prediction row; trigger join; consumer JSON concurrency_slots; decision regime context only; test test_valid_join_exact_values.
    uint32_t concurrency_slots = 0;
    /// §8.4 echoed selected candidate id; unit safe token; source validated prediction row; trigger join; consumer JSON selected_candidate_id; decision candidate provenance context; test test_valid_join_exact_values.
    std::string selected_candidate_id;
    /// §8.4 chronological train segment caveat; unit report object; source validated prediction segment + matched calibration group; trigger join; consumer canonical JSON train segment; decision per-segment residual caveat; test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    Cbo07RegimePredictionCalibrationSegment train;
    /// §8.4 chronological validation segment caveat; unit report object; source validated prediction segment + matched calibration group; trigger join; consumer canonical JSON validation segment; decision per-segment residual caveat; test test_valid_join_exact_values.
    Cbo07RegimePredictionCalibrationSegment validation;
    /// §8.4 chronological holdout segment caveat; unit report object; source validated prediction segment + matched calibration group; trigger join; consumer canonical JSON holdout segment; decision per-segment residual caveat; test test_valid_join_exact_values.
    Cbo07RegimePredictionCalibrationSegment holdout;
    /// §8.4 chronological total segment caveat; unit report object; source validated prediction segment + matched calibration group; trigger join; consumer canonical JSON total segment; decision per-segment residual caveat; test test_valid_join_exact_values.
    Cbo07RegimePredictionCalibrationSegment total;
};

/// Complete deterministic joined caveat report in canonical C1..C8 order.
struct Cbo07RegimePredictionCalibrationReport {
    /// Report schema identifier; unit schema token cbo07-regime-prediction-calibration-v1; source fixed kSchema; trigger successful build; consumer canonical JSON schema field; decision provenance; test test_valid_join_exact_values.
    std::string schema_version;
    /// §8.4 copied ablation objective; unit enum objective token; source validated prediction report; trigger join; consumer canonical JSON objective; decision provenance context; test test_valid_join_exact_values.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 copied model id; unit safe token; source validated prediction report; trigger join; consumer canonical JSON model_id; decision provenance; test test_valid_join_exact_values.
    std::string model_id;
    /// §8.4 copied pack sha256; unit safe token; source validated prediction report; trigger join; consumer canonical JSON pack_sha256; decision provenance; test test_valid_join_exact_values.
    std::string pack_sha256;
    /// §8.4 copied engine commit; unit safe token; source validated prediction report; trigger join; consumer canonical JSON engine_commit; decision provenance; test test_valid_join_exact_values.
    std::string engine_commit;
    /// §8.4 copied topology hash; unit safe token; source validated prediction report; trigger join; consumer canonical JSON topology_hash; decision provenance; test test_valid_join_exact_values.
    std::string topology_hash;
    /// §8.4 copied shared phase token; unit phase code; source validated prediction report; trigger join; consumer calibration group lookup key and JSON phase; decision prevents cross-phase calibration pooling; test test_missing_group_and_cross_phase_not_used.
    std::string phase;
    /// §8.4 copied clock mode token; unit clock code; source validated prediction report; trigger join; consumer canonical JSON clock_mode; decision provenance context; test test_valid_join_exact_values.
    std::string clock_mode;
    /// §8.4 copied replay seed; unit integer; source validated prediction report; trigger join; consumer canonical JSON seed; decision provenance; test test_valid_join_exact_values.
    uint64_t seed = 0;
    /// Total paired samples in the supplied calibration report; unit samples; source validated calibration report; trigger join; consumer canonical JSON calibration_sample_count; decision report denominator context; test test_valid_join_exact_values.
    uint64_t calibration_sample_count = 0;
    /// Number of C1..C8 regimes with a matching phase/regime calibration group; unit regimes; source derived join; trigger join; consumer canonical JSON matched_regime_count; decision coverage context (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    uint64_t matched_regime_count = 0;
    /// Number of 32 chronological segment slots with a matching calibration group; unit segments; source derived join; trigger join; consumer canonical JSON matched_segment_count; decision coverage context (no threshold); test test_valid_join_exact_values, test_missing_group_and_cross_phase_not_used.
    uint64_t matched_segment_count = 0;
    /// Canonical C1..C8 rows; unit row vector (8 when valid); source validated prediction rows + join; trigger build; consumer canonical JSON rows array and regime_count; decision complete report; test test_valid_join_exact_values, test_validation_failures_reset_output.
    std::vector<Cbo07RegimePredictionCalibrationRow> rows;
};

/// Validate the supplied prediction and calibration reports fail-closed, join
/// calibration groups by shared phase and regime, and derive the caveat report.
/// On any invalid field, non-canonical order, missing/provenance mismatch or
/// non-finite derived value returns false with non-empty err and resets out.
/// Never mutates inputs and adds no threshold, default, decision or runtime use.
bool build_cbo07_regime_prediction_calibration(
    const Cbo07RegimePredictionReport& prediction,
    const Cbo07PredictionCalibrationReport& calibration,
    Cbo07RegimePredictionCalibrationReport& out, std::string& err);

/// Render the caveat report as deterministic canonical JSON with fixed key
/// order, JSON-safe escaping, canonical finite doubles, explicit null for every
/// unknown value and a trailing newline. Same report always yields identical
/// bytes; manual unvalidated values still render escaped-valid JSON.
std::string render_cbo07_regime_prediction_calibration_json(
    const Cbo07RegimePredictionCalibrationReport& report);

}  // namespace basalt::core
