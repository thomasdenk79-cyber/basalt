// include/basalt/core/cbo07_regime_table_fit_decode.hpp - strict canonical
// decoder for CBO-07 placement-ablation-fit reports consumed by the reproducible
// regime-table CLI.
//
// Partial CBO-07 CPU-only reporting support: decodes exactly one canonical
// `cbo-placement-ablation-fit-report-v1` JSON document emitted by
// render_placement_ablation_fit_json. Input must be canonical bytes; any unknown,
// missing, duplicate or non-canonical token/whitespace/layout fails closed because
// the decoded report is re-rendered and compared byte-for-byte. No defaults,
// measurements, hardware assumptions or runtime hooks live here.
#pragma once

#include "basalt/core/placement_ablation_fit.hpp"

#include <string>

namespace basalt::core {

/// Maximum candidate entries accepted by this decoder. The shared JSON reader
/// keeps at most 64 array items; larger fit reports fail closed instead of being
/// silently truncated.
constexpr size_t kCbo07MaxDecodedCandidates = 64;

/// Decode one canonical fit report JSON document. On failure returns false with
/// non-empty `err` and resets `out` to default. On success `out` re-renders to the
/// exact input bytes.
bool decode_cbo07_placement_ablation_fit_report(const std::string& text,
                                                AblationFitReport& out, std::string& err);

}  // namespace basalt::core
