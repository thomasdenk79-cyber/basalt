// include/basalt/core/cbo07_prediction_calibration_codec.hpp - bounded CBO-07
// paired predicted/observed cost sample CSV import/export for the residual-error
// calibration report (spec §6.2 calibration input codec).
//
// Partial CBO-07 CPU-only step: strict deterministic CSV wire format for the
// caller-supplied Cbo07PredictionCalibrationSample rows consumed by
// build_cbo07_prediction_calibration. It carries only phase, concurrency regime
// and the two non-negative ns costs; no prompt, token, host, path or identity
// data exists in this schema. No runtime hook, estimator change, threshold,
// calibrated-confidence override or hardware measurement is added here; the
// caller supplies observed/predicted values externally.
//
// Wire format cbo07-prediction-calibration-samples-csv-v1: 5-field header
//   schema,phase,regime,predicted_ns,observed_ns
// followed by one canonical row per sample with the same schema token:
//   cbo07-prediction-calibration-samples-csv-v1,<phase>,<regime>,<pred>,<obs>
// phase is prefill|decode|verify|draft; regime is c1..c8; predicted_ns and
// observed_ns are canonical shortest-roundtrip non-negative finite doubles (no
// sign, -0, hex, leading zeros or non-canonical trailing forms). Rows are sorted
// canonically by (phase code order, regime c1..c8, predicted_ns, observed_ns);
// equal rows are allowed (distinct samples may share values) and import requires
// non-decreasing canonical order, so import->export reproduces exact input bytes.
// Import fails closed on config caps, LF/final-newline/NUL/CR structure, header,
// row count, schema, enum, non-canonical or negative number, ordering and any
// empty line. Every error resets out and fills err; success clears err.
#pragma once

#include "basalt/core/cbo07_prediction_calibration.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the paired-sample CSV wire format.
const char* cbo07_prediction_calibration_samples_schema_version();

/// Explicit bounds; no hidden retention defaults before measurement (spec §5).
/// Both values must be > 0; every cap failure resets out and fills err.
struct Cbo07CalibrationSamplesCodecConfig {
    /// §8.4 caller byte cap for the complete CSV input or exported output; unit bytes; source: caller Cbo07CalibrationSamplesCodecConfig max_bytes; trigger: valid_config and export/import length checks; consumer: bounded CSV input and output size guard; decision: fail closed above cap; test test_caps_and_failure_reset.
    size_t max_bytes = 0;
    /// §8.4 caller data row cap (header excluded); unit samples; source: caller Cbo07CalibrationSamplesCodecConfig max_rows; trigger: valid_config and export/import row count checks; consumer: bounded sample row count guard; decision: fail closed above cap; test test_caps_and_failure_reset.
    size_t max_rows = 0;
};

/// Export validated samples as deterministic canonical CSV rows sorted by
/// (phase, c1..c8 regime, predicted_ns, observed_ns). Empty sample vectors emit a
/// header-only document; non-finite/negative/invalid-enum rows, invalid config
/// and byte/row cap overflow fail closed with out cleared and non-empty err.
bool export_cbo07_prediction_calibration_samples_csv(
    const std::vector<Cbo07PredictionCalibrationSample>& samples,
    const Cbo07CalibrationSamplesCodecConfig& config,
    std::string& out, std::string& err);

/// Import and validate one canonical `cbo07-prediction-calibration-samples-csv-v1`
/// document into caller samples. Enforces exact structure, schema, phase/regime
/// enums, canonical non-negative finite doubles, non-decreasing canonical order
/// and caller byte/row caps. On failure returns false, clears out and fills err;
/// on success returns true, clears err and out re-exports to the exact input bytes.
bool import_cbo07_prediction_calibration_samples_csv(
    const std::string& text,
    const Cbo07CalibrationSamplesCodecConfig& config,
    std::vector<Cbo07PredictionCalibrationSample>& out, std::string& err);

}  // namespace basalt::core
