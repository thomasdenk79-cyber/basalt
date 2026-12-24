// include/basalt/core/cbo07_prediction_calibration_decode.hpp - strict canonical
// decoder for CBO-07 residual-error calibration report JSON.
//
// Partial CBO-07/CBO-05 CPU-only reporting support: decodes exactly one
// canonical `cbo07-prediction-calibration-v1` JSON document emitted by
// render_cbo07_prediction_calibration_json. Input must be canonical bytes;
// unknown/missing/duplicate keys, non-canonical tokens/layout, non-finite
// numbers, invalid phase/regime order or inconsistent relative fields fail
// closed. On success the decoded report re-renders to the exact input bytes.
// No defaults, measurements, thresholds, hardware assumptions or runtime hooks
// live here.
#pragma once

#include "basalt/core/cbo07_prediction_calibration.hpp"

#include <string>

namespace basalt::core {

/// Decode one canonical `cbo07-prediction-calibration-v1` JSON document. On
/// failure returns false with non-empty err and resets out to default. On
/// success out re-renders to the exact input bytes.
bool decode_cbo07_prediction_calibration_report(
    const std::string& text, Cbo07PredictionCalibrationReport& out,
    std::string& err);

}  // namespace basalt::core
