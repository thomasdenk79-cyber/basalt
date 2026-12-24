// include/basalt/core/cbo07_regime_calibrated_pareto.hpp - CBO-07 C1-C8 dry
// consumer wiring joined Pareto/goal-conflict report with the strict canonical
// residual-error calibrated prediction caveat report.
//
// Partial CBO-07/§8.4/§8.5 CPU-only reporting step: consumes one canonical
// `cbo07-regime-prediction-calibration-v1` JSON document through the accepted
// strict decoder and one already validated `cbo07-regime-pareto-v1` report. For
// every C1..C8 regime and chronological segment (train/validation/holdout/total)
// it exposes the accepted Pareto axes/outcome/goal-conflict flags together with
// the matched residual-error calibration caveat fields in separate, never-added
// units: source load bytes, byte hit ratio, peak resident bytes, planner ns
// diagnostics, heuristic collector confidence and one-sided residual-adjusted
// upper ns diagnostic. Provenance, canonical row/slot/selected-candidate
// identity and echoed prediction values (observed/low-confidence/cost-unknown
// counts, heuristic confidence, predicted critical path) must agree fail-closed
// between both reports. No threshold, hidden scalar weighing, scalar calibrated
// confidence, migration decision, runtime hook, hardware measurement or TPS
// claim is added; synthetic fixtures remain dry-only and goal conflicts stay
// open ("weighing":"none").
#pragma once

#include "basalt/core/cbo07_regime_pareto.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic calibrated Pareto consumer renderer.
const char* cbo07_regime_calibrated_pareto_schema_version();

/// One chronological segment of one regime: accepted Pareto axes/outcomes plus
/// the matched residual-error calibration caveat in separate units.
struct Cbo07RegimeCalibratedParetoSegment {
    /// §8.4 baseline total source load bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer Pareto axis/delta report; decision presentation only (no weighing/threshold); test test_valid_consumer_exact_values.
    uint64_t baseline_source_load_bytes = 0;
    /// §8.4 selected total source load bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer Pareto axis/delta report; decision presentation only (no weighing/threshold); test test_valid_consumer_exact_values.
    uint64_t selected_source_load_bytes = 0;
    /// §8.4 signed selected - baseline source load bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer per-segment change report; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    double source_load_bytes_delta = 0.0;
    /// §8.4 baseline total byte hit ratio; unit ratio [0,1]; source accepted Pareto segment; trigger consumer join; consumer Pareto axis/delta report; decision presentation only (no weighing/threshold); test test_valid_consumer_exact_values.
    double baseline_byte_hit_ratio = 0.0;
    /// §8.4 selected total byte hit ratio; unit ratio [0,1]; source accepted Pareto segment; trigger consumer join; consumer Pareto axis/delta report; decision presentation only (no weighing/threshold); test test_valid_consumer_exact_values.
    double selected_byte_hit_ratio = 0.0;
    /// §8.4 signed selected - baseline byte hit ratio; unit ratio [0,1]; source accepted Pareto segment; trigger consumer join; consumer per-segment change report; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    double byte_hit_ratio_delta = 0.0;
    /// §8.4 baseline peak resident bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer separate memory axis report; decision presentation only (not weighed against Pareto axes); test test_valid_consumer_exact_values.
    uint64_t baseline_peak_resident_bytes = 0;
    /// §8.4 selected peak resident bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer separate memory axis report; decision presentation only (not weighed against Pareto axes); test test_valid_consumer_exact_values.
    uint64_t selected_peak_resident_bytes = 0;
    /// §8.4 signed selected - baseline peak resident bytes; unit bytes; source accepted Pareto segment; trigger consumer join; consumer separate memory change report; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    double peak_resident_bytes_delta = 0.0;
    /// §8.4 accepted two-axis Pareto outcome; unit enum token; source accepted Pareto segment; trigger consumer join; consumer §8.5 goal-conflict report; decision presentation only (no automatic adoption); test test_valid_consumer_exact_values.
    Cbo07ParetoOutcome outcome = Cbo07ParetoOutcome::equal_on_axes;
    /// §8.4 accepted Pareto goal-conflict flag; unit bool; source accepted Pareto segment; trigger consumer join; consumer conflict-left-open report; decision presentation only (conflict stays open); test test_valid_consumer_exact_values.
    bool goal_conflict = false;
    /// §8.4 accepted transfer-vs-memory conflict flag; unit bool; source accepted Pareto segment; trigger consumer join; consumer cross-unit conflict report; decision presentation only (no hidden weighting); test test_valid_consumer_exact_values.
    bool transfer_vs_memory_conflict = false;
    /// §8.4 accepted negative planner net-gain flag; unit bool; source accepted Pareto segment; trigger consumer join; consumer cross-unit regression flag; decision presentation only (not added to bytes/ratios); test test_valid_consumer_exact_values.
    bool predicted_net_gain_negative = false;
    /// §8.4 echoed observed expert count; unit experts; source accepted caveat segment cross-checked against Pareto echo; trigger consumer join; consumer coverage caveat; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    uint64_t observed_experts = 0;
    /// §8.4 echoed route low-confidence-fallback expert count; unit experts; source accepted caveat segment cross-checked against Pareto echo; trigger consumer join; consumer confidence caveat; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    uint64_t low_confidence_experts = 0;
    /// §8.4 echoed unknown-cost expert count; unit experts; source accepted caveat segment cross-checked against Pareto echo; trigger consumer join; consumer unknown-cost caveat; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    uint64_t cost_unknown_experts = 0;
    /// §8.4 echoed heuristic collector confidence availability; unit bool; source accepted caveat segment cross-checked against Pareto echo; trigger consumer join; consumer nullable confidence_min JSON; decision presentation only (not calibrated confidence); test test_valid_consumer_exact_values.
    bool confidence_known = false;
    /// §8.4 echoed heuristic collector minimum confidence; unit ratio [0,1]; source accepted caveat segment; trigger consumer join; consumer nullable confidence_min JSON; decision presentation only (no threshold); test test_valid_consumer_exact_values.
    double confidence_min = 0.0;
    /// §8.4 echoed predicted critical-path availability; unit bool; source accepted caveat segment cross-checked against Pareto echo; trigger consumer join; consumer nullable predicted_critical_path_ns JSON; decision gates upper diagnostic only; test test_valid_consumer_exact_values.
    bool predicted_critical_path_known = false;
    /// §8.4 echoed predicted local-baseline horizon critical-path diagnostic; unit ns; source accepted caveat segment; trigger consumer join; consumer nullable predicted_critical_path_ns JSON; decision presentation only (not hardware TPS); test test_valid_consumer_exact_values.
    double predicted_critical_path_ns = 0.0;
    /// §8.4 matching phase/regime calibration group availability; unit bool; source accepted caveat segment; trigger consumer join; consumer nullable calibration JSON fields; decision prevents missing-group zero misinterpretation; test test_valid_consumer_exact_values.
    bool calibration_group_found = false;
    /// §8.4 matched calibration group sample count; internal 0 when not found; unit samples; source accepted caveat segment; trigger consumer join; consumer calibration_sample_count report; decision descriptive only (no threshold); test test_valid_consumer_exact_values.
    uint64_t calibration_sample_count = 0;
    /// §8.4 matched calibration relative-error sample count; internal 0 when not found; unit samples; source accepted caveat segment; trigger consumer join; consumer relative-error denominator report; decision descriptive only; test test_valid_consumer_exact_values.
    uint64_t calibration_relative_error_count = 0;
    /// §8.4 matched calibration relative-error availability; unit bool; source accepted caveat segment; trigger consumer join; consumer nullable relative_error JSON fields; decision prevents fabricated relative zero; test test_valid_consumer_exact_values.
    bool calibration_relative_error_known = false;
    /// §8.4 matched calibration underprediction count; internal 0 when not found; unit samples; source accepted caveat segment; trigger consumer join; consumer coverage report; decision descriptive only (no threshold); test test_valid_consumer_exact_values.
    uint64_t calibration_underprediction_count = 0;
    /// §8.4 matched calibration underprediction ratio; internal 0.0 and JSON null when not found; unit ratio [0,1]; source accepted caveat segment; trigger consumer join; consumer coverage report; decision descriptive only (no threshold); test test_valid_consumer_exact_values.
    double calibration_underprediction_ratio = 0.0;
    /// §8.4 matched calibration signed prediction bias mean; internal 0.0 and JSON null when not found; unit ns; source accepted caveat segment; trigger consumer join; consumer bias caveat report; decision descriptive only (no correction); test test_valid_consumer_exact_values.
    double calibration_signed_error_ns_mean = 0.0;
    /// §8.4 matched calibration median absolute error; internal 0.0 and JSON null when not found; unit ns; source accepted caveat segment; trigger consumer join; consumer error-spread caveat; decision descriptive only (no threshold); test test_valid_consumer_exact_values.
    double calibration_abs_error_ns_p50 = 0.0;
    /// §8.4 matched calibration nearest-rank p95 absolute error; internal 0.0 and JSON null when not found; unit ns; source accepted caveat segment; trigger consumer join; consumer upper-sum input and tail caveat; decision descriptive only (no threshold); test test_valid_consumer_exact_values.
    double calibration_abs_error_ns_p95 = 0.0;
    /// §8.4 matched calibration median relative absolute error; internal 0.0 and JSON null when not found or relative unknown; unit ratio; source accepted caveat segment; trigger consumer join; consumer optional relative caveat; decision descriptive only; test test_valid_consumer_exact_values.
    double calibration_relative_error_p50 = 0.0;
    /// §8.4 matched calibration nearest-rank p95 relative absolute error; internal 0.0 and JSON null when not found or relative unknown; unit ratio; source accepted caveat segment; trigger consumer join; consumer optional relative tail caveat; decision descriptive only; test test_valid_consumer_exact_values.
    double calibration_relative_error_p95 = 0.0;
    /// §8.4 residual-adjusted upper critical-path availability; unit bool; source accepted caveat segment; trigger consumer join; consumer nullable residual_adjusted_upper_ns JSON; decision explicit availability instead of fabricated zero; test test_valid_consumer_exact_values.
    bool residual_adjusted_upper_ns_known = false;
    /// §8.4 one-sided conservative residual-adjusted upper diagnostic; internal 0.0 and JSON null when not known; unit ns; source accepted caveat segment; trigger consumer join; consumer calibrated residual upper caveat (not confidence interval/significance/hardware TPS); decision descriptive only (no threshold/override); test test_valid_consumer_exact_values.
    double residual_adjusted_upper_ns = 0.0;
};

/// One canonical C1..C8 row of the calibrated Pareto consumer report.
struct Cbo07RegimeCalibratedParetoRow {
    /// §8.4 canonical regime key; unit enum C1..C8; source accepted Pareto/caveat rows; trigger consumer join; consumer canonical row ordering/JSON regime; decision identifies joined scenario; test test_valid_consumer_exact_values.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 canonical slot count; unit slots 1..8; source accepted Pareto/caveat rows; trigger consumer join; consumer JSON concurrency_slots; decision scenario identity; test test_valid_consumer_exact_values.
    uint32_t concurrency_slots = 0;
    /// §8.4 baseline candidate id echoed from accepted Pareto row; unit ID; source accepted Pareto row; trigger consumer join; consumer JSON baseline_candidate_id; decision provenance context; test test_valid_consumer_exact_values.
    std::string baseline_candidate_id;
    /// §8.4 selected candidate id cross-checked from both reports; unit ID; source accepted Pareto/caveat rows; trigger consumer join; consumer JSON selected_candidate_id; decision provenance context; test test_valid_consumer_exact_values.
    std::string selected_candidate_id;
    /// §8.4 baseline policy token echoed from accepted Pareto row; unit token; source accepted Pareto row; trigger consumer join; consumer JSON baseline_policy; decision provenance context; test test_valid_consumer_exact_values.
    std::string baseline_policy;
    /// §8.4 selected policy token echoed from accepted Pareto row; unit token; source accepted Pareto row; trigger consumer join; consumer JSON selected_policy; decision provenance context; test test_valid_consumer_exact_values.
    std::string selected_policy;
    /// §8.4 chronological train segment; unit object; source joined Pareto/caveat segments; trigger consumer join; consumer canonical JSON train segment; decision per-segment §8.5 caveat presentation; test test_valid_consumer_exact_values.
    Cbo07RegimeCalibratedParetoSegment train;
    /// §8.4 chronological validation segment; unit object; source joined Pareto/caveat segments; trigger consumer join; consumer canonical JSON validation segment; decision per-segment §8.5 caveat presentation; test test_valid_consumer_exact_values.
    Cbo07RegimeCalibratedParetoSegment validation;
    /// §8.4 chronological holdout segment; unit object; source joined Pareto/caveat segments; trigger consumer join; consumer canonical JSON holdout segment; decision per-segment §8.5 caveat presentation; test test_valid_consumer_exact_values.
    Cbo07RegimeCalibratedParetoSegment holdout;
    /// §8.4 chronological total segment; unit object; source joined Pareto/caveat segments; trigger consumer join; consumer canonical JSON total segment; decision per-segment §8.5 caveat presentation; test test_valid_consumer_exact_values.
    Cbo07RegimeCalibratedParetoSegment total;
};

/// Complete deterministic calibrated Pareto consumer report in canonical C1..C8 order.
struct Cbo07RegimeCalibratedParetoReport {
    /// §8.4 schema identifier cbo07-regime-calibrated-pareto-v1; unit token; source fixed kSchema; trigger successful consumer join; consumer canonical JSON schema field; decision provenance; test test_valid_consumer_exact_values.
    std::string schema_version;
    /// §8.4 copied ablation objective; unit enum token; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON objective; decision provenance; test test_valid_consumer_exact_values.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 copied model id; unit safe token; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON model_id; decision provenance; test test_valid_consumer_exact_values.
    std::string model_id;
    /// §8.4 copied pack sha256; unit safe token; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON pack_sha256; decision provenance; test test_valid_consumer_exact_values.
    std::string pack_sha256;
    /// §8.4 copied engine commit; unit safe token; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON engine_commit; decision provenance; test test_valid_consumer_exact_values.
    std::string engine_commit;
    /// §8.4 copied topology hash; unit safe token; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON topology_hash; decision provenance; test test_valid_consumer_exact_values.
    std::string topology_hash;
    /// §8.4 copied shared phase token; unit phase code; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON phase; decision prevents cross-phase caveat mixing; test test_valid_consumer_exact_values.
    std::string phase;
    /// §8.4 copied clock mode token; unit clock code; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON clock_mode; decision provenance; test test_valid_consumer_exact_values.
    std::string clock_mode;
    /// §8.4 copied replay seed; unit integer; source accepted Pareto/caveat reports; trigger consumer join; consumer canonical JSON seed; decision provenance; test test_valid_consumer_exact_values.
    uint64_t seed = 0;
    /// §8.4 total paired calibration samples; unit samples; source accepted caveat report; trigger consumer join; consumer canonical JSON calibration_sample_count; decision report context; test test_valid_consumer_exact_values.
    uint64_t calibration_sample_count = 0;
    /// §8.4 regimes with a matched calibration group; unit regimes; source accepted caveat report; trigger consumer join; consumer canonical JSON matched_regime_count; decision coverage context (no threshold); test test_valid_consumer_exact_values.
    uint64_t matched_regime_count = 0;
    /// §8.4 segment slots with a matched calibration group; unit segments; source accepted caveat report; trigger consumer join; consumer canonical JSON matched_segment_count; decision coverage context (no threshold); test test_valid_consumer_exact_values.
    uint64_t matched_segment_count = 0;
    /// §8.4 canonical C1..C8 rows; unit row vector (8 when valid); source joined reports; trigger consumer join; consumer canonical JSON rows/regime_count; decision complete report; test test_valid_consumer_exact_values.
    std::vector<Cbo07RegimeCalibratedParetoRow> rows;
};

/// Strictly decode the canonical caveat JSON with the accepted decoder, validate
/// the accepted Pareto report and its shared provenance/identity/echo agreement,
/// and assemble the dry §8.4/§8.5 calibrated Pareto consumer report. Any decode
/// or cross-report inconsistency returns false with non-empty err and resets out.
/// Never mutates inputs and adds no threshold, weighing, decision or runtime use.
bool build_cbo07_regime_calibrated_pareto(
    const std::string& caveat_canonical_json, const Cbo07RegimeParetoReport& pareto,
    Cbo07RegimeCalibratedParetoReport& out, std::string& err);

/// Render the consumer report as deterministic canonical JSON with fixed key
/// order, JSON-safe escaping, canonical finite doubles, explicit null for
/// unknown caveat values and trailing newline. Non-finite manual values render
/// as null. Same report always yields identical bytes.
std::string render_cbo07_regime_calibrated_pareto_json(
    const Cbo07RegimeCalibratedParetoReport& report);

}  // namespace basalt::core
