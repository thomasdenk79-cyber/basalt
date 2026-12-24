// include/basalt/core/cbo07_prediction_calibration.hpp - CBO-07 residual-error
// calibration report over paired predicted/observed cost samples.
//
// Partial CBO-07/CBO-05 CPU-only reporting step (spec §6.2 replay predict-error
// p50/p95 and calibration by regime): groups caller-supplied paired predicted and
// observed critical-path costs by (ExpertPhase, C1..C8 concurrency regime) and
// reports deterministic residual-error statistics computed through the accepted
// CBO-05 report_prediction_error helper. Per group it exposes sample and relative-
// error denominators, conservative underprediction coverage, mean signed bias,
// absolute-error p50/p95 and relative-error p50/p95 (relative only when observed
// cost is positive; otherwise explicit unknown/null, never zero).
//
// This is a report over caller-supplied samples, not a calibrated-confidence
// override, migration threshold, hidden parameter or runtime decision. No
// hardware measurement, GPU call, trace, placement action or throughput/TPS claim
// is made; synthetic fixtures remain dry-only. p50 is the middle sorted value or
// the long-double average of the two middle values; p95 is nearest-rank
// ceil(0.95*n). No numeric value is added across units or regimes.
//
// Every public field documents unit, source, update trigger, consumer,
// decision and test (REV12 answer 4).
#pragma once

#include "basalt/core/cbo07_trace_fixture.hpp"
#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/expert_stats.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic residual-error calibration renderer.
const char* cbo07_prediction_calibration_schema_version();

/// One caller-supplied paired predicted/observed cost sample for one phase and
/// concurrency regime. All values are explicit caller input; no measurement is
/// fabricated or inferred here.
struct Cbo07PredictionCalibrationSample {
    /// §8.4 calibration regime phase key; unit: ExpertPhase enum; source: caller paired prediction/observation sample; trigger: build_cbo07_prediction_calibration grouping; consumer: canonical group ordering and phase JSON token; decision: separates prefill/decode/verify/draft calibration; test: test_exact_grouped_statistics_and_order.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 calibration regime concurrency key; unit: CboConcurrencyRegime enum C1..C8; source: caller paired prediction/observation sample; trigger: build_cbo07_prediction_calibration grouping; consumer: canonical group ordering and regime JSON token; decision: separates C1..C8 calibration; test: test_exact_grouped_statistics_and_order.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 predicted critical-path cost; unit: ns; source: caller CBO-05/CBO-07 prediction output; trigger: per-sample report_prediction_error computation; consumer: signed/absolute/relative residual error statistics; decision: reports prediction bias and error spread (no threshold); test: test_exact_grouped_statistics_and_order, test_validation_failures_reset_output.
    double predicted_ns = 0.0;
    /// §8.4 observed critical-path cost; unit: ns; source: caller measured or fixture-observed reference cost; trigger: per-sample report_prediction_error computation; consumer: signed/absolute/relative residual error statistics and underprediction count; decision: reference for residual error and conservative coverage (no threshold); test: test_exact_grouped_statistics_and_order, test_zero_observed_relative_unknown.
    double observed_ns = 0.0;
};

/// Deterministic residual-error statistics for one (phase, C1..C8 regime) group.
/// All fields are derived from validated caller samples; none is a threshold or
/// runtime policy input.
struct Cbo07PredictionCalibrationGroup {
    /// Canonical calibration group phase key; unit: ExpertPhase enum; source: group key; trigger: group emission; consumer: canonical JSON phase token; decision: selects regime scope; test: test_exact_grouped_statistics_and_order.
    ExpertPhase phase = ExpertPhase::decode;
    /// Canonical calibration group concurrency key; unit: CboConcurrencyRegime enum C1..C8; source: group key; trigger: group emission; consumer: canonical JSON regime token; decision: selects regime scope; test: test_exact_grouped_statistics_and_order.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// Total paired samples in this group; unit: samples; source: validated caller samples; trigger: group accumulation; consumer: p50/p95 indices, mean and underprediction ratio denominator; decision: sample-size denominator and report count; test: test_exact_grouped_statistics_and_order, test_even_odd_median_and_nearest_rank_p95.
    uint64_t sample_count = 0;
    /// Samples with positive observed_ns where relative error is defined; unit: samples; source: report_prediction_error relative_defined flag; trigger: group accumulation; consumer: relative-error quantile denominator and relative_error_known; decision: distinguishes unknown relative error from zero; test: test_exact_grouped_statistics_and_order, test_zero_observed_relative_unknown.
    uint64_t relative_error_count = 0;
    /// True only when relative_error_count > 0; unit: bool; source: relative_error_count; trigger: group finalization; consumer: nullable JSON relative_error_p50/p95 fields; decision: prevents zero-cost relative-error misinterpretation; test: test_zero_observed_relative_unknown.
    bool relative_error_known = false;
    /// Samples where predicted_ns < observed_ns; unit: samples; source: per-sample comparison of predicted and observed ns; trigger: group accumulation; consumer: conservative coverage report and underprediction_ratio numerator; decision: reports how often prediction understates cost (not a gate); test: test_exact_grouped_statistics_and_order.
    uint64_t underprediction_count = 0;
    /// underprediction_count / sample_count; unit: ratio [0,1]; source: derived group counts; trigger: group finalization; consumer: conservative coverage report; decision: descriptive coverage only, no threshold or decision; test: test_exact_grouped_statistics_and_order.
    double underprediction_ratio = 0.0;
    /// Arithmetic mean of predicted minus observed across group samples; unit: ns; source: per-sample report_prediction_error signed_error_ns; trigger: group finalization in long double; consumer: signed prediction-bias report; decision: descriptive bias only, no threshold or correction; test: test_exact_grouped_statistics_and_order.
    double signed_error_ns_mean = 0.0;
    /// Median absolute error; unit: ns; source: per-sample report_prediction_error abs_error_ns; trigger: group finalization sorted median; consumer: prediction-error p50 report; decision: descriptive error spread only, no threshold; test: test_exact_grouped_statistics_and_order, test_even_odd_median_and_nearest_rank_p95.
    double abs_error_ns_p50 = 0.0;
    /// Nearest-rank 95th percentile absolute error; unit: ns; source: per-sample report_prediction_error abs_error_ns; trigger: group finalization sorted nearest-rank; consumer: prediction-error p95 tail report; decision: descriptive tail error only, no threshold; test: test_exact_grouped_statistics_and_order, test_even_odd_median_and_nearest_rank_p95.
    double abs_error_ns_p95 = 0.0;
    /// Median relative absolute error when relative_error_known; internal 0.0 and JSON null otherwise; unit: ratio; source: per-sample report_prediction_error relative_error; trigger: group finalization sorted median over defined samples; consumer: relative prediction-error p50 report; decision: descriptive normalized error only, no threshold; test: test_zero_observed_relative_unknown, test_even_odd_median_and_nearest_rank_p95.
    double relative_error_p50 = 0.0;
    /// Nearest-rank 95th percentile relative absolute error when relative_error_known; internal 0.0 and JSON null otherwise; unit: ratio; source: per-sample report_prediction_error relative_error; trigger: group finalization sorted nearest-rank over defined samples; consumer: relative prediction-error p95 tail report; decision: descriptive normalized tail error only, no threshold; test: test_zero_observed_relative_unknown, test_even_odd_median_and_nearest_rank_p95.
    double relative_error_p95 = 0.0;
};

/// Complete deterministic residual-error calibration report grouped by canonical
/// phase then C1..C8 order. Caller supplies all samples; the report is not a
/// calibrated-confidence override or migration decision.
struct Cbo07PredictionCalibrationReport {
    /// Total validated paired samples across all groups; unit: samples; source: validated caller sample count; trigger: report finalization; consumer: canonical JSON sample_count; decision: report total sample denominator; test: test_exact_grouped_statistics_and_order.
    uint64_t sample_count = 0;
    /// Number of emitted phase/regime groups; unit: groups; source: group map size; trigger: report finalization; consumer: canonical JSON group_count; decision: canonical group count; test: test_exact_grouped_statistics_and_order.
    uint64_t group_count = 0;
    /// Validated groups in canonical prefill/decode/verify/draft then C1..C8 order; unit: Cbo07PredictionCalibrationGroup vector; source: grouped validated samples; trigger: report finalization; consumer: canonical JSON groups array; decision: per-regime residual-error report; test: test_exact_grouped_statistics_and_order, test_determinism_and_order_independence.
    std::vector<Cbo07PredictionCalibrationGroup> groups;
};

/// Validate every sample (phase/regime key, finite non-negative ns, CBO-05
/// residual error), group by (phase, C1..C8 concurrency regime) and compute exact
/// deterministic statistics. Fails closed (false with non-empty err and out reset
/// to default) on empty samples, invalid phase/regime enum values, negative or
/// non-finite costs, non-finite derived outputs or any report_prediction_error
/// rejection. Never mutates samples and adds no threshold, default or action.
bool build_cbo07_prediction_calibration(
    const std::vector<Cbo07PredictionCalibrationSample>& samples,
    Cbo07PredictionCalibrationReport& out, std::string& err);

/// Render the calibration report as deterministic canonical JSON with fixed key
/// order, explicit null for unknown relative error, canonical finite doubles and a
/// trailing newline. Same report always yields identical bytes; manual invalid
/// relative_error_known combinations still render safe null/escaped-valid JSON.
std::string render_cbo07_prediction_calibration_json(
    const Cbo07PredictionCalibrationReport& report);

}  // namespace basalt::core
