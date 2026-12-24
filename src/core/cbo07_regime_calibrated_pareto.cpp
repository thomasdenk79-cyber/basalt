// src/core/cbo07_regime_calibrated_pareto.cpp - CBO-07 C1-C8 dry §8.4/§8.5
// consumer wiring of accepted Pareto and residual-error calibrated prediction
// caveat reports through the accepted strict caveat decoder.
#include "basalt/core/cbo07_regime_calibrated_pareto.hpp"

#include "basalt/core/cbo07_regime_prediction_calibration_decode.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-calibrated-pareto-v1";
constexpr const char* kRemovedSchema = "cbo07-regime-pareto-v1";
constexpr const char* kCalibratedStatus =
    "unavailable_one_sided_residual_upper_diagnostic_only";

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool finite_any(double value) { return std::isfinite(value); }
bool finite_nonneg(double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool close_double(double a, double b) {
    if (!finite_any(a) || !finite_any(b)) return false;
    const double scale = 1.0 + std::fabs(a) + std::fabs(b);
    return std::fabs(a - b) <= 8.0 * 2.220446049250313e-16 * scale;
}

bool near_ratio(double a, double b) { return close_double(a, b); }

bool valid_outcome(Cbo07ParetoOutcome outcome) {
    const char* code = cbo07_pareto_outcome_code(outcome);
    return code != nullptr && code[0] != '\0';
}

bool valid_segment(const Cbo07RegimeParetoSegment& p,
                   const Cbo07RegimePredictionCalibrationSegment& c,
                   const char* what, std::string& err) {
    const std::string prefix(what);
    if (!finite_any(p.source_load_bytes_delta) ||
        !finite_any(p.byte_hit_ratio_delta) ||
        !finite_any(p.peak_resident_bytes_delta)) {
        return fail(err, prefix + " Pareto delta must be finite");
    }
    const double expected_bytes =
        static_cast<double>(p.selected_source_load_bytes) -
        static_cast<double>(p.baseline_source_load_bytes);
    const double expected_peak =
        static_cast<double>(p.selected_peak_resident_bytes) -
        static_cast<double>(p.baseline_peak_resident_bytes);
    if (!close_double(p.source_load_bytes_delta, expected_bytes) ||
        !close_double(p.peak_resident_bytes_delta, expected_peak)) {
        return fail(err, prefix + " Pareto byte delta mismatch");
    }
    if (!finite_any(p.baseline_byte_hit_ratio) ||
        !finite_any(p.selected_byte_hit_ratio) ||
        p.baseline_byte_hit_ratio < 0.0 || p.baseline_byte_hit_ratio > 1.0 ||
        p.selected_byte_hit_ratio < 0.0 || p.selected_byte_hit_ratio > 1.0 ||
        !near_ratio(p.byte_hit_ratio_delta,
                    p.selected_byte_hit_ratio - p.baseline_byte_hit_ratio)) {
        return fail(err, prefix + " Pareto hit-ratio mismatch");
    }
    if (!valid_outcome(p.outcome)) {
        return fail(err, prefix + " Pareto outcome is invalid");
    }
    if (p.goal_conflict != (p.outcome == Cbo07ParetoOutcome::tradeoff_open)) {
        return fail(err, prefix + " Pareto goal-conflict flag mismatch");
    }
    const bool bytes_better =
        p.selected_source_load_bytes < p.baseline_source_load_bytes;
    const bool bytes_worse =
        p.selected_source_load_bytes > p.baseline_source_load_bytes;
    const bool ratio_better =
        p.selected_byte_hit_ratio > p.baseline_byte_hit_ratio;
    const bool ratio_worse =
        p.selected_byte_hit_ratio < p.baseline_byte_hit_ratio;
    Cbo07ParetoOutcome expected_outcome = Cbo07ParetoOutcome::tradeoff_open;
    if (!bytes_worse && !ratio_worse && (bytes_better || ratio_better)) {
        expected_outcome = Cbo07ParetoOutcome::selected_dominates;
    } else if (!bytes_better && !ratio_better && (bytes_worse || ratio_worse)) {
        expected_outcome = Cbo07ParetoOutcome::baseline_dominates;
    } else if (!bytes_better && !bytes_worse && !ratio_better && !ratio_worse) {
        expected_outcome = Cbo07ParetoOutcome::equal_on_axes;
    }
    if (p.outcome != expected_outcome) {
        return fail(err, prefix + " Pareto outcome inconsistent with axes");
    }
    const bool bytes_reduced =
        p.selected_source_load_bytes < p.baseline_source_load_bytes;
    const bool bytes_increased =
        p.selected_source_load_bytes > p.baseline_source_load_bytes;
    const bool memory_increased =
        p.selected_peak_resident_bytes > p.baseline_peak_resident_bytes;
    const bool memory_reduced =
        p.selected_peak_resident_bytes < p.baseline_peak_resident_bytes;
    const bool expected_transfer_conflict =
        (bytes_reduced && memory_increased) ||
        (bytes_increased && memory_reduced);
    if (p.transfer_vs_memory_conflict != expected_transfer_conflict) {
        return fail(err, prefix + " Pareto transfer-vs-memory conflict mismatch");
    }
    if (!finite_nonneg(p.predicted_baseline_value_ns) ||
        !finite_nonneg(p.predicted_planned_value_ns) ||
        !finite_nonneg(p.predicted_migration_cost_ns) ||
        !finite_any(p.predicted_net_gain_ns)) {
        return fail(err, prefix + " Pareto planner value is invalid");
    }
    const double expected_net =
        p.predicted_planned_value_ns - p.predicted_baseline_value_ns -
        p.predicted_migration_cost_ns;
    if (!close_double(p.predicted_net_gain_ns, expected_net)) {
        return fail(err, prefix + " Pareto net-gain identity mismatch");
    }
    if (p.predicted_net_gain_negative != (p.predicted_net_gain_ns < 0.0)) {
        return fail(err, prefix + " Pareto negative net-gain flag mismatch");
    }
    if (p.observed_experts != c.observed_experts ||
        p.low_confidence_experts != c.low_confidence_experts ||
        p.cost_unknown_experts != c.cost_unknown_experts) {
        return fail(err, prefix + " Pareto/caveat expert counts disagree");
    }
    if (p.confidence_known != c.confidence_known) {
        return fail(err, prefix + " Pareto/caveat confidence availability disagrees");
    }
    if (p.confidence_known) {
        if (!finite_nonneg(p.confidence_min) || p.confidence_min > 1.0 ||
            !near_ratio(p.confidence_min, c.confidence_min)) {
            return fail(err, prefix + " Pareto/caveat heuristic confidence disagrees");
        }
    } else if (p.confidence_min != 0.0) {
        return fail(err, prefix + " Pareto unknown confidence must be zero internal");
    }
    if (p.predicted_critical_path_known != c.predicted_critical_path_known) {
        return fail(err, prefix + " Pareto/caveat critical-path availability disagrees");
    }
    if (p.predicted_critical_path_known) {
        if (!finite_nonneg(p.predicted_critical_path_ns) ||
            !near_ratio(p.predicted_critical_path_ns,
                        c.predicted_critical_path_ns)) {
            return fail(err, prefix + " Pareto/caveat predicted critical path disagrees");
        }
    } else if (p.predicted_critical_path_ns != 0.0) {
        return fail(err, prefix + " Pareto unknown critical path must be zero internal");
    }
    return true;
}

void append_json_string(std::string& out, const std::string& value) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4) & 0x0f]);
                    out.push_back(kHex[ch & 0x0f]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_double(std::string& out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) out.append(buffer, result.ptr);
    else out += "null";
}

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

void append_segment(std::string& out,
                    const Cbo07RegimeCalibratedParetoSegment& s) {
    out += "{\"baseline_source_load_bytes\":";
    out += std::to_string(s.baseline_source_load_bytes);
    out += ",\"selected_source_load_bytes\":";
    out += std::to_string(s.selected_source_load_bytes);
    out += ",\"source_load_bytes_delta\":";
    append_double(out, s.source_load_bytes_delta);
    out += ",\"baseline_byte_hit_ratio\":";
    append_double(out, s.baseline_byte_hit_ratio);
    out += ",\"selected_byte_hit_ratio\":";
    append_double(out, s.selected_byte_hit_ratio);
    out += ",\"byte_hit_ratio_delta\":";
    append_double(out, s.byte_hit_ratio_delta);
    out += ",\"baseline_peak_resident_bytes\":";
    out += std::to_string(s.baseline_peak_resident_bytes);
    out += ",\"selected_peak_resident_bytes\":";
    out += std::to_string(s.selected_peak_resident_bytes);
    out += ",\"peak_resident_bytes_delta\":";
    append_double(out, s.peak_resident_bytes_delta);
    out += ",\"outcome\":";
    append_json_string(out, cbo07_pareto_outcome_code(s.outcome));
    out += ",\"goal_conflict\":";
    append_bool(out, s.goal_conflict);
    out += ",\"transfer_vs_memory_conflict\":";
    append_bool(out, s.transfer_vs_memory_conflict);
    out += ",\"predicted_net_gain_negative\":";
    append_bool(out, s.predicted_net_gain_negative);
    out += ",\"observed_experts\":";
    out += std::to_string(s.observed_experts);
    out += ",\"low_confidence_experts\":";
    out += std::to_string(s.low_confidence_experts);
    out += ",\"cost_unknown_experts\":";
    out += std::to_string(s.cost_unknown_experts);
    out += ",\"confidence_known\":";
    append_bool(out, s.confidence_known);
    out += ",\"confidence_min\":";
    if (s.confidence_known) append_double(out, s.confidence_min);
    else out += "null";
    out += ",\"predicted_critical_path_known\":";
    append_bool(out, s.predicted_critical_path_known);
    out += ",\"predicted_critical_path_ns\":";
    if (s.predicted_critical_path_known) {
        append_double(out, s.predicted_critical_path_ns);
    } else {
        out += "null";
    }
    out += ",\"calibration_group_found\":";
    append_bool(out, s.calibration_group_found);
    out += ",\"calibration_sample_count\":";
    out += std::to_string(s.calibration_group_found ? s.calibration_sample_count : 0);
    out += ",\"calibration_relative_error_count\":";
    out += std::to_string(s.calibration_group_found
                              ? s.calibration_relative_error_count
                              : 0);
    out += ",\"calibration_relative_error_known\":";
    append_bool(out, s.calibration_group_found && s.calibration_relative_error_known);
    out += ",\"calibration_underprediction_count\":";
    out += std::to_string(s.calibration_group_found
                              ? s.calibration_underprediction_count
                              : 0);
    out += ",\"calibration_underprediction_ratio\":";
    if (s.calibration_group_found) {
        append_double(out, s.calibration_underprediction_ratio);
    } else {
        out += "null";
    }
    out += ",\"calibration_signed_error_ns_mean\":";
    if (s.calibration_group_found) {
        append_double(out, s.calibration_signed_error_ns_mean);
    } else {
        out += "null";
    }
    out += ",\"calibration_abs_error_ns_p50\":";
    if (s.calibration_group_found) append_double(out, s.calibration_abs_error_ns_p50);
    else out += "null";
    out += ",\"calibration_abs_error_ns_p95\":";
    if (s.calibration_group_found) append_double(out, s.calibration_abs_error_ns_p95);
    else out += "null";
    out += ",\"calibration_relative_error_p50\":";
    if (s.calibration_group_found && s.calibration_relative_error_known) {
        append_double(out, s.calibration_relative_error_p50);
    } else {
        out += "null";
    }
    out += ",\"calibration_relative_error_p95\":";
    if (s.calibration_group_found && s.calibration_relative_error_known) {
        append_double(out, s.calibration_relative_error_p95);
    } else {
        out += "null";
    }
    out += ",\"residual_adjusted_upper_ns_known\":";
    append_bool(out, s.residual_adjusted_upper_ns_known);
    out += ",\"residual_adjusted_upper_ns\":";
    if (s.residual_adjusted_upper_ns_known) {
        append_double(out, s.residual_adjusted_upper_ns);
    } else {
        out += "null";
    }
    out += "}";
}

Cbo07RegimeCalibratedParetoSegment join_segment(
    const Cbo07RegimeParetoSegment& p,
    const Cbo07RegimePredictionCalibrationSegment& c) {
    Cbo07RegimeCalibratedParetoSegment out;
    out.baseline_source_load_bytes = p.baseline_source_load_bytes;
    out.selected_source_load_bytes = p.selected_source_load_bytes;
    out.source_load_bytes_delta = p.source_load_bytes_delta;
    out.baseline_byte_hit_ratio = p.baseline_byte_hit_ratio;
    out.selected_byte_hit_ratio = p.selected_byte_hit_ratio;
    out.byte_hit_ratio_delta = p.byte_hit_ratio_delta;
    out.baseline_peak_resident_bytes = p.baseline_peak_resident_bytes;
    out.selected_peak_resident_bytes = p.selected_peak_resident_bytes;
    out.peak_resident_bytes_delta = p.peak_resident_bytes_delta;
    out.outcome = p.outcome;
    out.goal_conflict = p.goal_conflict;
    out.transfer_vs_memory_conflict = p.transfer_vs_memory_conflict;
    out.predicted_net_gain_negative = p.predicted_net_gain_negative;
    out.observed_experts = c.observed_experts;
    out.low_confidence_experts = c.low_confidence_experts;
    out.cost_unknown_experts = c.cost_unknown_experts;
    out.confidence_known = c.confidence_known;
    out.confidence_min = c.confidence_known ? c.confidence_min : 0.0;
    out.predicted_critical_path_known = c.predicted_critical_path_known;
    out.predicted_critical_path_ns =
        c.predicted_critical_path_known ? c.predicted_critical_path_ns : 0.0;
    out.calibration_group_found = c.calibration_group_found;
    out.calibration_sample_count =
        c.calibration_group_found ? c.calibration_sample_count : 0;
    out.calibration_relative_error_count =
        c.calibration_group_found ? c.calibration_relative_error_count : 0;
    out.calibration_relative_error_known =
        c.calibration_group_found && c.calibration_relative_error_known;
    out.calibration_underprediction_count =
        c.calibration_group_found ? c.calibration_underprediction_count : 0;
    out.calibration_underprediction_ratio =
        c.calibration_group_found ? c.calibration_underprediction_ratio : 0.0;
    out.calibration_signed_error_ns_mean =
        c.calibration_group_found ? c.calibration_signed_error_ns_mean : 0.0;
    out.calibration_abs_error_ns_p50 =
        c.calibration_group_found ? c.calibration_abs_error_ns_p50 : 0.0;
    out.calibration_abs_error_ns_p95 =
        c.calibration_group_found ? c.calibration_abs_error_ns_p95 : 0.0;
    out.calibration_relative_error_p50 =
        c.calibration_group_found && c.calibration_relative_error_known
            ? c.calibration_relative_error_p50
            : 0.0;
    out.calibration_relative_error_p95 =
        c.calibration_group_found && c.calibration_relative_error_known
            ? c.calibration_relative_error_p95
            : 0.0;
    out.residual_adjusted_upper_ns_known = c.residual_adjusted_upper_ns_known;
    out.residual_adjusted_upper_ns =
        c.residual_adjusted_upper_ns_known ? c.residual_adjusted_upper_ns : 0.0;
    return out;
}

}  // namespace

const char* cbo07_regime_calibrated_pareto_schema_version() { return kSchema; }

bool build_cbo07_regime_calibrated_pareto(
    const std::string& caveat_canonical_json, const Cbo07RegimeParetoReport& pareto,
    Cbo07RegimeCalibratedParetoReport& out, std::string& err) {
    err.clear();
    Cbo07RegimePredictionCalibrationReport caveat;
    if (!decode_cbo07_regime_prediction_calibration_report(caveat_canonical_json, caveat,
                                                            err)) {
        out = Cbo07RegimeCalibratedParetoReport{};
        return false;
    }
    const std::string what = "calibrated Pareto consumer";
    if (pareto.schema_version != kRemovedSchema ||
        pareto.schema_version != cbo07_regime_pareto_schema_version()) {
        out = Cbo07RegimeCalibratedParetoReport{};
        return fail(err, what + " Pareto schema mismatch");
    }
    if (pareto.objective != caveat.objective || pareto.model_id != caveat.model_id ||
        pareto.pack_sha256 != caveat.pack_sha256 ||
        pareto.engine_commit != caveat.engine_commit ||
        pareto.topology_hash != caveat.topology_hash || pareto.phase != caveat.phase ||
        pareto.clock_mode != caveat.clock_mode || pareto.seed != caveat.seed) {
        out = Cbo07RegimeCalibratedParetoReport{};
        return fail(err, what + " Pareto/caveat provenance mismatch");
    }
    if (pareto.rows.size() != 8 || caveat.rows.size() != 8) {
        out = Cbo07RegimeCalibratedParetoReport{};
        return fail(err, what + " requires exactly eight canonical C1..C8 rows");
    }
    Cbo07RegimeCalibratedParetoReport report;
    report.schema_version = kSchema;
    report.objective = caveat.objective;
    report.model_id = caveat.model_id;
    report.pack_sha256 = caveat.pack_sha256;
    report.engine_commit = caveat.engine_commit;
    report.topology_hash = caveat.topology_hash;
    report.phase = caveat.phase;
    report.clock_mode = caveat.clock_mode;
    report.seed = caveat.seed;
    report.calibration_sample_count = caveat.calibration_sample_count;
    report.matched_regime_count = caveat.matched_regime_count;
    report.matched_segment_count = caveat.matched_segment_count;
    report.rows.reserve(8);
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeParetoRow& prow = pareto.rows[r];
        const Cbo07RegimePredictionCalibrationRow& crow = caveat.rows[r];
        if (static_cast<unsigned>(prow.regime) != r ||
            static_cast<unsigned>(crow.regime) != r ||
            prow.concurrency_slots != static_cast<uint32_t>(r + 1) ||
            crow.concurrency_slots != static_cast<uint32_t>(r + 1) ||
            prow.selected_candidate_id != crow.selected_candidate_id ||
            prow.baseline_candidate_id.empty() || prow.selected_candidate_id.empty() ||
            prow.baseline_policy.empty() || prow.selected_policy.empty()) {
            out = Cbo07RegimeCalibratedParetoReport{};
            return fail(err, what + " row identity/order mismatch");
        }
        const std::string prefix = what + " " + cbo_concurrency_regime_name(prow.regime);
        if (!valid_segment(prow.train, crow.train, (prefix + " train").c_str(), err) ||
            !valid_segment(prow.validation, crow.validation,
                           (prefix + " validation").c_str(), err) ||
            !valid_segment(prow.holdout, crow.holdout, (prefix + " holdout").c_str(),
                           err) ||
            !valid_segment(prow.total, crow.total, (prefix + " total").c_str(), err)) {
            out = Cbo07RegimeCalibratedParetoReport{};
            return false;
        }
        Cbo07RegimeCalibratedParetoRow row;
        row.regime = prow.regime;
        row.concurrency_slots = prow.concurrency_slots;
        row.baseline_candidate_id = prow.baseline_candidate_id;
        row.selected_candidate_id = prow.selected_candidate_id;
        row.baseline_policy = prow.baseline_policy;
        row.selected_policy = prow.selected_policy;
        row.train = join_segment(prow.train, crow.train);
        row.validation = join_segment(prow.validation, crow.validation);
        row.holdout = join_segment(prow.holdout, crow.holdout);
        row.total = join_segment(prow.total, crow.total);
        report.rows.push_back(std::move(row));
    }
    out = std::move(report);
    return true;
}

std::string render_cbo07_regime_calibrated_pareto_json(
    const Cbo07RegimeCalibratedParetoReport& report) {
    std::string out;
    out.reserve(16384);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-calibrated-pareto-consumer\","
           "\"scope\":\"cpu-offline-dry-c1-c8-pareto-joined-with-residual-error-"
           "calibrated-prediction-caveat-no-weighing-no-threshold-no-hardware-tps\","
           "\"ordering\":\"canonical-c1-to-c8-then-train-validation-holdout-total\","
           "\"weighing\":\"none\","
           "\"confidence_scope\":\"echoed-collector-heuristic-confidence-and-one-"
           "sided-residual-adjusted-upper-diagnostic-only\","
           "\"calibrated_confidence_status\":\"";
    out += kCalibratedStatus;
    out += "\",\"unavailable_fields\":[\"scalar_calibrated_confidence\","
           "\"confidence_interval_95\",\"significance_test\","
           "\"hardware_tps_prediction\",\"combined_scalar_weighing\"],"
           "\"objective\":\"";
    out += ablation_selection_objective_code(report.objective);
    out += "\",\"model_id\":";
    append_json_string(out, report.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, report.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, report.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, report.topology_hash);
    out += ",\"phase\":";
    append_json_string(out, report.phase);
    out += ",\"clock_mode\":";
    append_json_string(out, report.clock_mode);
    out += ",\"seed\":";
    out += std::to_string(report.seed);
    out += ",\"calibration_sample_count\":";
    out += std::to_string(report.calibration_sample_count);
    out += ",\"matched_regime_count\":";
    out += std::to_string(report.matched_regime_count);
    out += ",\"matched_segment_count\":";
    out += std::to_string(report.matched_segment_count);
    out += ",\"regime_count\":";
    out += std::to_string(report.rows.size());
    out += ",\"rows\":[";
    for (size_t r = 0; r < report.rows.size(); ++r) {
        const Cbo07RegimeCalibratedParetoRow& row = report.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"baseline_candidate_id\":";
        append_json_string(out, row.baseline_candidate_id);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"baseline_policy\":";
        append_json_string(out, row.baseline_policy);
        out += ",\"selected_policy\":";
        append_json_string(out, row.selected_policy);
        out += ",\"segments\":{\"train\":";
        append_segment(out, row.train);
        out += ",\"validation\":";
        append_segment(out, row.validation);
        out += ",\"holdout\":";
        append_segment(out, row.holdout);
        out += ",\"total\":";
        append_segment(out, row.total);
        out += "}}";
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
