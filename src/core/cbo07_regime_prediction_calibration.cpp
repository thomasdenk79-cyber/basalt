// src/core/cbo07_regime_prediction_calibration.cpp - deterministic CBO-07
// residual-error calibrated caveat join over validated prediction/calibration.
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-prediction-calibration-v1";

bool fail(Cbo07RegimePredictionCalibrationReport& out, std::string& err,
          const std::string& message) {
    out = Cbo07RegimePredictionCalibrationReport{};
    err = message;
    return false;
}

bool finite_any(double value) { return std::isfinite(value); }
bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_objective(AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return true;
    }
    return false;
}

bool valid_phase_code(const std::string& phase) {
    return phase == "prefill" || phase == "decode" || phase == "verify" ||
           phase == "draft";
}

bool valid_clock_code(const std::string& clock_mode) {
    return clock_mode == "none" || clock_mode == "elapsed_ns";
}

bool phase_from_code(const std::string& phase, ExpertPhase& out) {
    if (phase == "prefill") {
        out = ExpertPhase::prefill;
        return true;
    }
    if (phase == "decode") {
        out = ExpertPhase::decode;
        return true;
    }
    if (phase == "verify") {
        out = ExpertPhase::verify;
        return true;
    }
    if (phase == "draft") {
        out = ExpertPhase::draft;
        return true;
    }
    return false;
}

int phase_order(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return 0;
        case ExpertPhase::decode: return 1;
        case ExpertPhase::verify: return 2;
        case ExpertPhase::draft: return 3;
    }
    return -1;
}

bool valid_regime(CboConcurrencyRegime regime) {
    return static_cast<unsigned>(regime) <= 7u;
}

bool valid_prediction_segment(const Cbo07RegimePredictionSegment& s,
                              const std::string& what, std::string& err) {
    if (s.low_confidence_experts > s.observed_experts ||
        s.cost_unknown_experts > s.observed_experts) {
        err = what + " low-confidence/cost-unknown counts exceed observed experts";
        return false;
    }
    if (s.observed_experts == 0) {
        if (s.confidence_known || s.confidence_min != 0.0 ||
            s.predicted_critical_path_known || s.predicted_critical_path_ns != 0.0 ||
            s.predicted_baseline_value_ns != 0.0 ||
            s.predicted_planned_value_ns != 0.0 ||
            s.predicted_migration_cost_ns != 0.0 || s.predicted_net_gain_ns != 0.0 ||
            s.admitted_bytes != 0 || s.evicted_bytes != 0 || s.admitted_count != 0 ||
            s.evicted_count != 0) {
            err = what + " empty segment must have zero values and unknown confidence/cp";
            return false;
        }
        return true;
    }
    if (!s.confidence_known || !finite_nonneg(s.confidence_min) ||
        s.confidence_min > 1.0) {
        err = what + " confidence must be known and finite in [0,1]";
        return false;
    }
    if (s.predicted_critical_path_known) {
        if (!finite_nonneg(s.predicted_critical_path_ns)) {
            err = what + " predicted critical path must be finite non-negative";
            return false;
        }
    } else if (s.predicted_critical_path_ns != 0.0) {
        err = what + " unknown predicted critical path must be zero";
        return false;
    }
    if (!finite_nonneg(s.predicted_baseline_value_ns) ||
        !finite_nonneg(s.predicted_planned_value_ns) ||
        !finite_nonneg(s.predicted_migration_cost_ns) ||
        !finite_any(s.predicted_net_gain_ns)) {
        err = what + " planner value is non-finite or negative";
        return false;
    }
    const double expected_net = s.predicted_planned_value_ns -
                                s.predicted_baseline_value_ns -
                                s.predicted_migration_cost_ns;
    double scale = 1.0;
    scale = std::max(scale, std::fabs(s.predicted_planned_value_ns));
    scale = std::max(scale, std::fabs(s.predicted_baseline_value_ns));
    scale = std::max(scale, std::fabs(s.predicted_migration_cost_ns));
    scale = std::max(scale, std::fabs(s.predicted_net_gain_ns));
    if (!std::isfinite(expected_net) ||
        std::fabs(s.predicted_net_gain_ns - expected_net) >
            8.0 * std::numeric_limits<double>::epsilon() * scale) {
        err = what + " predicted net gain identity mismatch";
        return false;
    }
    return true;
}

bool validate_prediction(const Cbo07RegimePredictionReport& prediction,
                         std::string& err) {
    if (prediction.schema_version != cbo07_regime_prediction_schema_version()) {
        err = "prediction report schema mismatch";
        return false;
    }
    if (!valid_objective(prediction.objective)) {
        err = "prediction report objective invalid";
        return false;
    }
    if (!valid_phase_code(prediction.phase) ||
        !valid_clock_code(prediction.clock_mode)) {
        err = "prediction report phase/clock mode invalid";
        return false;
    }
    if (prediction.rows.size() != 8) {
        err = "prediction report requires eight canonical C1..C8 rows";
        return false;
    }
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimePredictionRow& row = prediction.rows[r];
        const unsigned raw = static_cast<unsigned>(row.regime);
        if (raw != r || !valid_regime(row.regime) ||
            row.concurrency_slots != static_cast<uint32_t>(r + 1)) {
            err = "prediction report rows are not canonical C1..C8";
            return false;
        }
        const std::string base = "prediction report c" + std::to_string(r + 1);
        if (!valid_prediction_segment(row.train, base + " train", err) ||
            !valid_prediction_segment(row.validation, base + " validation", err) ||
            !valid_prediction_segment(row.holdout, base + " holdout", err) ||
            !valid_prediction_segment(row.total, base + " total", err)) {
            return false;
        }
    }
    return true;
}

bool valid_cover_finite(double value) {
    return finite_nonneg(value) && value <= 1.0;
}

bool validate_calibration(const Cbo07PredictionCalibrationReport& calibration,
                          std::string& err) {
    if (calibration.groups.empty() ||
        calibration.groups.size() > 32 ||
        calibration.group_count != static_cast<uint64_t>(calibration.groups.size())) {
        err = "calibration report groups/group_count invalid";
        return false;
    }
    int last_phase = -1;
    int last_regime = -1;
    uint64_t sum_samples = 0;
    for (const Cbo07PredictionCalibrationGroup& group : calibration.groups) {
        const int po = phase_order(group.phase);
        const unsigned rr = static_cast<unsigned>(group.regime);
        if (po < 0 || rr > 7u) {
            err = "calibration group phase/regime invalid";
            return false;
        }
        const int ri = static_cast<int>(rr);
        if (last_phase >= 0 &&
            (po < last_phase || (po == last_phase && ri <= last_regime))) {
            err = "calibration groups are not canonical unique phase/regime order";
            return false;
        }
        last_phase = po;
        last_regime = ri;
        if (group.sample_count == 0 ||
            group.relative_error_count > group.sample_count ||
            group.underprediction_count > group.sample_count) {
            err = "calibration group counts invalid";
            return false;
        }
        if (group.relative_error_known != (group.relative_error_count > 0)) {
            err = "calibration group relative_error_known mismatch";
            return false;
        }
        if (sum_samples >
            std::numeric_limits<uint64_t>::max() - group.sample_count) {
            err = "calibration report sample_count overflow";
            return false;
        }
        sum_samples += group.sample_count;
        const double expected_ratio = static_cast<double>(
            static_cast<long double>(group.underprediction_count) /
            static_cast<long double>(group.sample_count));
        if (!valid_cover_finite(group.underprediction_ratio) ||
            std::fabs(group.underprediction_ratio - expected_ratio) >
                8.0 * std::numeric_limits<double>::epsilon()) {
            err = "calibration group underprediction_ratio inconsistent";
            return false;
        }
        if (!finite_any(group.signed_error_ns_mean) ||
            !finite_nonneg(group.abs_error_ns_p50) ||
            !finite_nonneg(group.abs_error_ns_p95) ||
            group.abs_error_ns_p50 > group.abs_error_ns_p95) {
            err = "calibration group absolute error statistics invalid";
            return false;
        }
        if (group.relative_error_known) {
            if (!finite_nonneg(group.relative_error_p50) ||
                !finite_nonneg(group.relative_error_p95) ||
                group.relative_error_p50 > group.relative_error_p95) {
                err = "calibration group relative error statistics invalid";
                return false;
            }
        } else if (group.relative_error_p50 != 0.0 ||
                   group.relative_error_p95 != 0.0) {
            err = "calibration group unknown relative error must be zero internally";
            return false;
        }
    }
    if (sum_samples != calibration.sample_count) {
        err = "calibration report sample_count does not match groups";
        return false;
    }
    return true;
}

const Cbo07PredictionCalibrationGroup* find_group(
    const Cbo07PredictionCalibrationReport& calibration, ExpertPhase phase,
    CboConcurrencyRegime regime) {
    for (const Cbo07PredictionCalibrationGroup& group : calibration.groups) {
        if (group.phase == phase && group.regime == regime) return &group;
    }
    return nullptr;
}

bool fill_segment(const Cbo07RegimePredictionSegment& source,
                  const Cbo07PredictionCalibrationGroup* group,
                  Cbo07RegimePredictionCalibrationSegment& out, std::string& err) {
    out = Cbo07RegimePredictionCalibrationSegment{};
    out.observed_experts = source.observed_experts;
    out.low_confidence_experts = source.low_confidence_experts;
    out.cost_unknown_experts = source.cost_unknown_experts;
    out.confidence_known = source.confidence_known;
    out.confidence_min = source.confidence_known ? source.confidence_min : 0.0;
    out.predicted_critical_path_known = source.predicted_critical_path_known;
    out.predicted_critical_path_ns =
        source.predicted_critical_path_known ? source.predicted_critical_path_ns
                                             : 0.0;
    if (group != nullptr) {
        out.calibration_group_found = true;
        out.calibration_sample_count = group->sample_count;
        out.calibration_relative_error_count = group->relative_error_count;
        out.calibration_relative_error_known = group->relative_error_known;
        out.calibration_underprediction_count = group->underprediction_count;
        out.calibration_underprediction_ratio = group->underprediction_ratio;
        out.calibration_signed_error_ns_mean = group->signed_error_ns_mean;
        out.calibration_abs_error_ns_p50 = group->abs_error_ns_p50;
        out.calibration_abs_error_ns_p95 = group->abs_error_ns_p95;
        if (group->relative_error_known) {
            out.calibration_relative_error_p50 = group->relative_error_p50;
            out.calibration_relative_error_p95 = group->relative_error_p95;
        }
    }
    if (out.predicted_critical_path_known && out.calibration_group_found) {
        const long double sum =
            static_cast<long double>(out.predicted_critical_path_ns) +
            static_cast<long double>(out.calibration_abs_error_ns_p95);
        const double upper = static_cast<double>(sum);
        if (!finite_nonneg(upper)) {
            err = "residual adjusted upper critical path is non-finite";
            return false;
        }
        out.residual_adjusted_upper_ns_known = true;
        out.residual_adjusted_upper_ns = upper;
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
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "null";
    }
}

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

void append_segment(std::string& out,
                    const Cbo07RegimePredictionCalibrationSegment& s) {
    out += "{\"observed_experts\":";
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
    if (s.predicted_critical_path_known) append_double(out, s.predicted_critical_path_ns);
    else out += "null";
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
    if (s.calibration_group_found) append_double(out, s.calibration_underprediction_ratio);
    else out += "null";
    out += ",\"calibration_signed_error_ns_mean\":";
    if (s.calibration_group_found) append_double(out, s.calibration_signed_error_ns_mean);
    else out += "null";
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
    out.push_back('}');
}

}  // namespace

const char* cbo07_regime_prediction_calibration_schema_version() { return kSchema; }

bool build_cbo07_regime_prediction_calibration(
    const Cbo07RegimePredictionReport& prediction,
    const Cbo07PredictionCalibrationReport& calibration,
    Cbo07RegimePredictionCalibrationReport& out, std::string& err) {
    out = Cbo07RegimePredictionCalibrationReport{};
    err.clear();
    if (!validate_prediction(prediction, err)) {
        out = Cbo07RegimePredictionCalibrationReport{};
        return false;
    }
    if (!validate_calibration(calibration, err)) {
        out = Cbo07RegimePredictionCalibrationReport{};
        return false;
    }
    ExpertPhase phase = ExpertPhase::decode;
    if (!phase_from_code(prediction.phase, phase)) {
        return fail(out, err, "prediction report phase mapping failed");
    }

    Cbo07RegimePredictionCalibrationReport report;
    report.schema_version = kSchema;
    report.objective = prediction.objective;
    report.model_id = prediction.model_id;
    report.pack_sha256 = prediction.pack_sha256;
    report.engine_commit = prediction.engine_commit;
    report.topology_hash = prediction.topology_hash;
    report.phase = prediction.phase;
    report.clock_mode = prediction.clock_mode;
    report.seed = prediction.seed;
    report.calibration_sample_count = calibration.sample_count;
    report.rows.reserve(8);
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimePredictionRow& prow = prediction.rows[r];
        const Cbo07PredictionCalibrationGroup* group =
            find_group(calibration, phase, prow.regime);
        Cbo07RegimePredictionCalibrationRow row;
        row.regime = prow.regime;
        row.concurrency_slots = prow.concurrency_slots;
        row.selected_candidate_id = prow.selected_candidate_id;
        if (!fill_segment(prow.train, group, row.train, err) ||
            !fill_segment(prow.validation, group, row.validation, err) ||
            !fill_segment(prow.holdout, group, row.holdout, err) ||
            !fill_segment(prow.total, group, row.total, err)) {
            out = Cbo07RegimePredictionCalibrationReport{};
            return false;
        }
        if (group != nullptr) {
            ++report.matched_regime_count;
            report.matched_segment_count += 4;
        }
        report.rows.push_back(std::move(row));
    }
    out = std::move(report);
    return true;
}

std::string render_cbo07_regime_prediction_calibration_json(
    const Cbo07RegimePredictionCalibrationReport& report) {
    std::string out;
    out.reserve(16384);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-prediction-calibration\",\"scope\":"
           "\"cpu-offline-dry-c1-c8-predicted-critical-path-joined-with-phase-regime-"
           "residual-error-calibration-no-threshold-no-hardware-tps\","
           "\"ordering\":\"canonical-c1-to-c8-then-train-validation-holdout-total\","
           "\"confidence_scope\":\"residual-error-band-conservative-upper-sum-only-no-"
           "scalar-calibrated-confidence\","
           "\"calibration_scope\":\"matched-by-shared-phase-and-c1-to-c8-regime-no-"
           "cross-phase-or-cross-regime-pooling\","
           "\"unavailable_fields\":[\"calibrated_confidence\","
           "\"confidence_interval_95\",\"significance_test\","
           "\"hardware_tps_prediction\"],\"objective\":\"";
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
        const Cbo07RegimePredictionCalibrationRow& row = report.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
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
