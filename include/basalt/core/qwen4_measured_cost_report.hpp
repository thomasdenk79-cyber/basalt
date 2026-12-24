// include/basalt/core/qwen4_measured_cost_report.hpp - deterministic canonical
// JSON report renderer for the CBO-06 Qwen4 measured-cost input adapter.
//
// Partial CBO-06 CPU-only reporting step. The renderer builds one measured-cost
// result through the accepted build_qwen4_measured_cost_plan contract and emits
// one canonical JSON report with fixed key order, JSON-safe string escaping and
// finite-only numeric output. There is no second trust path: every report is
// produced from a freshly validated builder result, and any builder failure,
// inconsistent echo/row binding, non-finite number or byte-cap breach fails
// closed with empty output and a non-empty error. No runtime hook, flag,
// default, placement action, hardware/TPS claim or measurement is added.
#pragma once

#include "basalt/core/qwen4_measured_cost.hpp"

#include <cstddef>
#include <string>

namespace basalt::core {

/// Schema identifier for the canonical measured-cost report JSON.
const char* qwen4_measured_cost_report_schema_version();

/// Validate inputs through build_qwen4_measured_cost_plan and render the
/// deterministic report into `out` (no trailing newline). `max_bytes` must be
/// positive and bounds the complete rendered output. On any failure `out` is
/// cleared and `err` is non-empty. Offline CPU-only, default-off, read-only.
bool render_qwen4_measured_cost_report_json(
    const Qwen4TierViewInput& input, const StatsSnapshot& stats,
    const SystemStatsSnapshot& system, const Qwen4MeasuredCostConfig& config,
    size_t max_bytes, std::string& out, std::string& err);

}  // namespace basalt::core
