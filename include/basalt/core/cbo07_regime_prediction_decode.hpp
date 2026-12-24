// include/basalt/core/cbo07_regime_prediction_decode.hpp - strict canonical
// decoder for CBO-07 C1-C8 prediction report JSON consumed by the reproducible
// Pareto/goal-conflict report CLI.
//
// Partial CBO-07 CPU-only reporting support: decodes exactly one canonical
// `cbo07-regime-prediction-v1` JSON document emitted by
// render_cbo07_regime_prediction_json. Input must be canonical bytes; any
// unknown, missing, duplicate or non-canonical token/whitespace/layout fails
// closed because the decoded report is re-rendered and compared byte-for-byte.
// The decoded report is the accepted offline prediction summary; the Pareto
// builder re-validates its segment invariants and cross-binds provenance and
// selected-candidate identities to the rebuilt accepted table/emitted reports.
// No defaults, measurements, hardware assumptions or runtime hooks live here.
#pragma once

#include "basalt/core/cbo07_regime_prediction.hpp"

#include <string>

namespace basalt::core {

/// Decode one canonical `cbo07-regime-prediction-v1` JSON document. On failure
/// returns false with non-empty `err` and resets `out` to default. On success
/// `out` re-renders to the exact input bytes.
bool decode_cbo07_regime_prediction_report(const std::string& text,
                                           Cbo07RegimePredictionReport& out,
                                           std::string& err);

}  // namespace basalt::core
