// include/basalt/core/cbo07_regime_prediction_calibration_decode.hpp - strict
// canonical decoder for CBO-07 residual-error calibrated prediction caveat JSON.
//
// Partial CBO-07/§8.4/§8.5 CPU-only reporting support: decodes exactly one
// canonical `cbo07-regime-prediction-calibration-v1` JSON document emitted by
// render_cbo07_regime_prediction_calibration_json. Input must be canonical
// bytes; any unknown, missing, duplicate or non-canonical token/whitespace/
// layout fails closed because the decoded report is re-rendered and compared
// byte-for-byte. Semantic invariants of the joined caveat report (counts,
// nullable known flags, relative/underprediction ratios, per-row calibration
// consistency and the one-sided residual-adjusted upper sum) are validated
// before success. The decoded report is the accepted offline dry caveat; no
// threshold, scalar calibrated confidence, migration decision, runtime hook,
// hardware measurement or TPS claim is added.
#pragma once

#include "basalt/core/cbo07_regime_prediction_calibration.hpp"

#include <string>

namespace basalt::core {

/// Decode one canonical `cbo07-regime-prediction-calibration-v1` JSON document.
/// On failure returns false with non-empty `err` and resets `out` to default.
/// On success `out` re-renders to the exact input bytes.
bool decode_cbo07_regime_prediction_calibration_report(
    const std::string& text, Cbo07RegimePredictionCalibrationReport& out,
    std::string& err);

}  // namespace basalt::core
