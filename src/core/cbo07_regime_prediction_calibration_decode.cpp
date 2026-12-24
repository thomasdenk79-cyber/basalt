// src/core/cbo07_regime_prediction_calibration_decode.cpp - strict canonical
// decoder for cbo07-regime-prediction-calibration-v1 caveat reports.
#include "basalt/core/cbo07_regime_prediction_calibration_decode.hpp"

#include "basalt/core/model_file.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

namespace basalt::core {
namespace {

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool require_object(const Json& value, const char* what, std::string& err) {
    if (!value.is_object()) return fail(err, std::string(what) + " must be an object");
    return true;
}

bool require_exact_keys(const Json& object, std::initializer_list<const char*> keys,
                        const char* what, std::string& err) {
    if (!require_object(object, what, err)) return false;
    if (object.members.size() != keys.size()) {
        return fail(err, std::string(what) + " has unexpected or missing keys");
    }
    for (const char* key : keys) {
        if (object.get(key) == nullptr) {
            return fail(err, std::string(what) + " missing key " + key);
        }
    }
    return true;
}

const Json& member(const Json& object, const char* key) { return *object.get(key); }

bool read_u64(const Json& value, uint64_t& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Int || value.neg) {
        return fail(err, std::string(what) + " must be an unsigned integer");
    }
    out = value.u;
    return true;
}

bool read_bool(const Json& value, bool& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Bool) {
        return fail(err, std::string(what) + " must be a boolean");
    }
    out = value.b;
    return true;
}

bool read_string(const Json& value, std::string& out, const char* what, std::string& err) {
    if (value.type != Json::Type::String) {
        return fail(err, std::string(what) + " must be a string");
    }
    out = value.s;
    return true;
}

bool read_exact_string(const Json& value, const char* expected, const char* what,
                       std::string& err) {
    std::string text;
    if (!read_string(value, text, what, err)) return false;
    if (text != expected) return fail(err, std::string(what) + " mismatch");
    return true;
}

bool read_double(const Json& value, double& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Int && value.type != Json::Type::Float) {
        return fail(err, std::string(what) + " must be a number");
    }
    const double number = value.num();
    if (!std::isfinite(number)) {
        return fail(err, std::string(what) + " must be finite");
    }
    out = number;
    return true;
}

bool read_nullable_double(const Json& value, bool known, double& out, const char* what,
                          std::string& err) {
    if (!known) {
        if (value.type != Json::Type::Null) {
            return fail(err, std::string(what) + " must be null when unknown");
        }
        out = 0.0;
        return true;
    }
    return read_double(value, out, what, err);
}

bool read_u64_field(const Json& object, const char* key, uint64_t& out, const char* what,
                    std::string& err) {
    return read_u64(member(object, key), out, what, err);
}

bool read_bool_field(const Json& object, const char* key, bool& out, const char* what,
                     std::string& err) {
    return read_bool(member(object, key), out, what, err);
}

bool read_string_field(const Json& object, const char* key, std::string& out,
                       const char* what, std::string& err) {
    return read_string(member(object, key), out, what, err);
}

bool phase_from_code(const std::string& code, ExpertPhase& out) {
    if (code == "prefill") {
        out = ExpertPhase::prefill;
        return true;
    }
    if (code == "decode") {
        out = ExpertPhase::decode;
        return true;
    }
    if (code == "verify") {
        out = ExpertPhase::verify;
        return true;
    }
    if (code == "draft") {
        out = ExpertPhase::draft;
        return true;
    }
    return false;
}

bool valid_phase_code(const std::string& code) {
    ExpertPhase phase = ExpertPhase::decode;
    return phase_from_code(code, phase);
}

bool valid_clock_code(const std::string& code) {
    return code == "none" || code == "elapsed_ns";
}

bool objective_from_code(const std::string& code, AblationSelectionObjective& out) {
    if (code == "minimize_source_load_bytes") {
        out = AblationSelectionObjective::minimize_source_load_bytes;
        return true;
    }
    if (code == "maximize_lookup_hit_ratio") {
        out = AblationSelectionObjective::maximize_lookup_hit_ratio;
        return true;
    }
    if (code == "maximize_byte_hit_ratio") {
        out = AblationSelectionObjective::maximize_byte_hit_ratio;
        return true;
    }
    return false;
}

bool regime_from_code(const std::string& code, CboConcurrencyRegime& out) {
    static constexpr std::array<const char*, 8> kNames{
        "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"};
    for (size_t i = 0; i < kNames.size(); ++i) {
        if (code == kNames[i]) {
            out = static_cast<CboConcurrencyRegime>(i);
            return true;
        }
    }
    return false;
}

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool same_double(double a, double b) { return a == b; }

bool decode_segment(const Json& object, Cbo07RegimePredictionCalibrationSegment& out,
                    std::string& err) {
    if (!require_exact_keys(
            object,
            {"observed_experts", "low_confidence_experts", "cost_unknown_experts",
             "confidence_known", "confidence_min", "predicted_critical_path_known",
             "predicted_critical_path_ns", "calibration_group_found",
             "calibration_sample_count", "calibration_relative_error_count",
             "calibration_relative_error_known", "calibration_underprediction_count",
             "calibration_underprediction_ratio", "calibration_signed_error_ns_mean",
             "calibration_abs_error_ns_p50", "calibration_abs_error_ns_p95",
             "calibration_relative_error_p50", "calibration_relative_error_p95",
             "residual_adjusted_upper_ns_known", "residual_adjusted_upper_ns"},
            "caveat segment", err)) {
        return false;
    }
    if (!read_u64_field(object, "observed_experts", out.observed_experts,
                        "caveat segment observed_experts", err) ||
        !read_u64_field(object, "low_confidence_experts", out.low_confidence_experts,
                        "caveat segment low_confidence_experts", err) ||
        !read_u64_field(object, "cost_unknown_experts", out.cost_unknown_experts,
                        "caveat segment cost_unknown_experts", err) ||
        !read_bool_field(object, "confidence_known", out.confidence_known,
                         "caveat segment confidence_known", err) ||
        !read_nullable_double(member(object, "confidence_min"), out.confidence_known,
                              out.confidence_min, "caveat segment confidence_min",
                              err) ||
        !read_bool_field(object, "predicted_critical_path_known",
                         out.predicted_critical_path_known,
                         "caveat segment predicted_critical_path_known", err) ||
        !read_nullable_double(member(object, "predicted_critical_path_ns"),
                              out.predicted_critical_path_known,
                              out.predicted_critical_path_ns,
                              "caveat segment predicted_critical_path_ns", err) ||
        !read_bool_field(object, "calibration_group_found",
                         out.calibration_group_found,
                         "caveat segment calibration_group_found", err) ||
        !read_u64_field(object, "calibration_sample_count",
                        out.calibration_sample_count,
                        "caveat segment calibration_sample_count", err) ||
        !read_u64_field(object, "calibration_relative_error_count",
                        out.calibration_relative_error_count,
                        "caveat segment calibration_relative_error_count", err) ||
        !read_bool_field(object, "calibration_relative_error_known",
                         out.calibration_relative_error_known,
                         "caveat segment calibration_relative_error_known", err) ||
        !read_u64_field(object, "calibration_underprediction_count",
                        out.calibration_underprediction_count,
                        "caveat segment calibration_underprediction_count", err) ||
        !read_nullable_double(member(object, "calibration_underprediction_ratio"),
                              out.calibration_group_found,
                              out.calibration_underprediction_ratio,
                              "caveat segment calibration_underprediction_ratio",
                              err) ||
        !read_nullable_double(member(object, "calibration_signed_error_ns_mean"),
                              out.calibration_group_found,
                              out.calibration_signed_error_ns_mean,
                              "caveat segment calibration_signed_error_ns_mean",
                              err) ||
        !read_nullable_double(member(object, "calibration_abs_error_ns_p50"),
                              out.calibration_group_found,
                              out.calibration_abs_error_ns_p50,
                              "caveat segment calibration_abs_error_ns_p50", err) ||
        !read_nullable_double(member(object, "calibration_abs_error_ns_p95"),
                              out.calibration_group_found,
                              out.calibration_abs_error_ns_p95,
                              "caveat segment calibration_abs_error_ns_p95", err) ||
        !read_bool_field(object, "residual_adjusted_upper_ns_known",
                         out.residual_adjusted_upper_ns_known,
                         "caveat segment residual_adjusted_upper_ns_known", err) ||
        !read_nullable_double(member(object, "residual_adjusted_upper_ns"),
                              out.residual_adjusted_upper_ns_known,
                              out.residual_adjusted_upper_ns,
                              "caveat segment residual_adjusted_upper_ns", err)) {
        return false;
    }
    const bool relative_known =
        out.calibration_group_found && out.calibration_relative_error_known;
    if (!read_nullable_double(member(object, "calibration_relative_error_p50"),
                              relative_known, out.calibration_relative_error_p50,
                              "caveat segment calibration_relative_error_p50", err) ||
        !read_nullable_double(member(object, "calibration_relative_error_p95"),
                              relative_known, out.calibration_relative_error_p95,
                              "caveat segment calibration_relative_error_p95", err)) {
        return false;
    }

    if (out.low_confidence_experts > out.observed_experts ||
        out.cost_unknown_experts > out.observed_experts) {
        return fail(err, "caveat segment counts exceed observed experts");
    }
    if (out.observed_experts == 0) {
        if (out.confidence_known || out.confidence_min != 0.0 ||
            out.predicted_critical_path_known ||
            out.predicted_critical_path_ns != 0.0) {
            return fail(err, "caveat segment empty segment must be unknown confidence/cp");
        }
    } else {
        if (!out.confidence_known || !finite_nonneg(out.confidence_min) ||
            out.confidence_min > 1.0) {
            return fail(err, "caveat segment confidence must be known in [0,1]");
        }
        if (out.predicted_critical_path_known &&
            !finite_nonneg(out.predicted_critical_path_ns)) {
            return fail(err, "caveat segment critical path must be finite non-negative");
        }
    }
    if (!out.predicted_critical_path_known &&
        out.predicted_critical_path_ns != 0.0) {
        return fail(err, "caveat segment unknown critical path must be zero");
    }
    if (out.calibration_group_found) {
        if (out.calibration_sample_count == 0 ||
            out.calibration_relative_error_count > out.calibration_sample_count ||
            out.calibration_underprediction_count > out.calibration_sample_count ||
            out.calibration_relative_error_known !=
                (out.calibration_relative_error_count > 0)) {
            return fail(err, "caveat segment calibration counts/relative flag invalid");
        }
        const double expected_ratio = static_cast<double>(
            static_cast<long double>(out.calibration_underprediction_count) /
            static_cast<long double>(out.calibration_sample_count));
        if (!finite_nonneg(out.calibration_underprediction_ratio) ||
            out.calibration_underprediction_ratio > 1.0 ||
            std::fabs(out.calibration_underprediction_ratio - expected_ratio) >
                8.0 * std::numeric_limits<double>::epsilon()) {
            return fail(err, "caveat segment calibration underprediction ratio invalid");
        }
        if (!finite_nonneg(out.calibration_abs_error_ns_p50) ||
            !finite_nonneg(out.calibration_abs_error_ns_p95) ||
            out.calibration_abs_error_ns_p50 > out.calibration_abs_error_ns_p95) {
            return fail(err, "caveat segment calibration p50/p95 range invalid");
        }
        if (out.calibration_relative_error_known) {
            if (!finite_nonneg(out.calibration_relative_error_p50) ||
                !finite_nonneg(out.calibration_relative_error_p95) ||
                out.calibration_relative_error_p50 >
                    out.calibration_relative_error_p95) {
                return fail(err, "caveat segment calibration relative range invalid");
            }
        } else if (out.calibration_relative_error_p50 != 0.0 ||
                   out.calibration_relative_error_p95 != 0.0) {
            return fail(err, "caveat segment unknown relative error must be zero");
        }
    } else {
        if (out.calibration_sample_count != 0 ||
            out.calibration_relative_error_count != 0 ||
            out.calibration_relative_error_known ||
            out.calibration_underprediction_count != 0 ||
            out.calibration_relative_error_p50 != 0.0 ||
            out.calibration_relative_error_p95 != 0.0) {
            return fail(err, "caveat segment missing group fields must be zero/unknown");
        }
    }
    const bool upper_expected =
        out.calibration_group_found && out.predicted_critical_path_known;
    if (out.residual_adjusted_upper_ns_known != upper_expected) {
        return fail(err, "caveat segment residual upper availability mismatch");
    }
    if (upper_expected) {
        const double expected_upper = static_cast<double>(
            static_cast<long double>(out.predicted_critical_path_ns) +
            static_cast<long double>(out.calibration_abs_error_ns_p95));
        if (!finite_nonneg(expected_upper) ||
            !same_double(out.residual_adjusted_upper_ns, expected_upper)) {
            return fail(err, "caveat segment residual upper sum mismatch");
        }
    } else if (out.residual_adjusted_upper_ns != 0.0) {
        return fail(err, "caveat segment absent residual upper must be zero");
    }
    return true;
}

bool same_calibration_block(const Cbo07RegimePredictionCalibrationSegment& a,
                            const Cbo07RegimePredictionCalibrationSegment& b) {
    return a.calibration_group_found == b.calibration_group_found &&
           a.calibration_sample_count == b.calibration_sample_count &&
           a.calibration_relative_error_count == b.calibration_relative_error_count &&
           a.calibration_relative_error_known == b.calibration_relative_error_known &&
           a.calibration_underprediction_count == b.calibration_underprediction_count &&
           same_double(a.calibration_underprediction_ratio,
                       b.calibration_underprediction_ratio) &&
           same_double(a.calibration_signed_error_ns_mean,
                       b.calibration_signed_error_ns_mean) &&
           same_double(a.calibration_abs_error_ns_p50,
                       b.calibration_abs_error_ns_p50) &&
           same_double(a.calibration_abs_error_ns_p95,
                       b.calibration_abs_error_ns_p95) &&
           same_double(a.calibration_relative_error_p50,
                       b.calibration_relative_error_p50) &&
           same_double(a.calibration_relative_error_p95,
                       b.calibration_relative_error_p95);
}

bool decode(const std::string& text, Cbo07RegimePredictionCalibrationReport& out,
            std::string& err) {
    Json root;
    if (!parse_json(text.data(), text.size(), root, err)) {
        err = "caveat report json: " + err;
        return false;
    }
    if (!require_exact_keys(
            root,
            {"schema", "kind", "scope", "ordering", "confidence_scope",
             "calibration_scope", "unavailable_fields", "objective", "model_id",
             "pack_sha256", "engine_commit", "topology_hash", "phase", "clock_mode",
             "seed", "calibration_sample_count", "matched_regime_count",
             "matched_segment_count", "regime_count", "rows"},
            "caveat report", err)) {
        return false;
    }
    if (!read_exact_string(member(root, "schema"),
                           cbo07_regime_prediction_calibration_schema_version(),
                           "caveat report schema", err) ||
        !read_exact_string(member(root, "kind"),
                           "cbo07-regime-prediction-calibration",
                           "caveat report kind", err) ||
        !read_exact_string(
            member(root, "scope"),
            "cpu-offline-dry-c1-c8-predicted-critical-path-joined-with-phase-regime-"
            "residual-error-calibration-no-threshold-no-hardware-tps",
            "caveat report scope", err) ||
        !read_exact_string(
            member(root, "ordering"),
            "canonical-c1-to-c8-then-train-validation-holdout-total",
            "caveat report ordering", err) ||
        !read_exact_string(
            member(root, "confidence_scope"),
            "residual-error-band-conservative-upper-sum-only-no-scalar-calibrated-"
            "confidence",
            "caveat report confidence_scope", err) ||
        !read_exact_string(
            member(root, "calibration_scope"),
            "matched-by-shared-phase-and-c1-to-c8-regime-no-cross-phase-or-cross-"
            "regime-pooling",
            "caveat report calibration_scope", err)) {
        return false;
    }
    out.schema_version = cbo07_regime_prediction_calibration_schema_version();
    const Json& unavailable = member(root, "unavailable_fields");
    if (!unavailable.is_array() || unavailable.count != 4 ||
        unavailable.items.size() != 4) {
        return fail(err, "caveat report unavailable_fields must be four items");
    }
    static constexpr std::array<const char*, 4> kUnavailable{
        "calibrated_confidence", "confidence_interval_95", "significance_test",
        "hardware_tps_prediction"};
    for (size_t i = 0; i < kUnavailable.size(); ++i) {
        if (!read_exact_string(unavailable.items[i], kUnavailable[i],
                               "caveat report unavailable_fields", err)) {
            return false;
        }
    }
    std::string objective_code;
    if (!read_string_field(root, "objective", objective_code, "caveat report", err) ||
        !objective_from_code(objective_code, out.objective)) {
        return fail(err, "caveat report objective invalid");
    }
    if (!read_string_field(root, "model_id", out.model_id, "caveat report", err) ||
        !read_string_field(root, "pack_sha256", out.pack_sha256, "caveat report", err) ||
        !read_string_field(root, "engine_commit", out.engine_commit,
                           "caveat report", err) ||
        !read_string_field(root, "topology_hash", out.topology_hash, "caveat report",
                           err) ||
        !read_string_field(root, "phase", out.phase, "caveat report", err) ||
        !read_string_field(root, "clock_mode", out.clock_mode, "caveat report", err)) {
        return false;
    }
    if (!valid_phase_code(out.phase) || !valid_clock_code(out.clock_mode)) {
        return fail(err, "caveat report phase/clock mode invalid");
    }
    uint64_t regime_count = 0;
    if (!read_u64_field(root, "seed", out.seed, "caveat report", err) ||
        !read_u64_field(root, "calibration_sample_count", out.calibration_sample_count,
                        "caveat report", err) ||
        !read_u64_field(root, "matched_regime_count", out.matched_regime_count,
                        "caveat report", err) ||
        !read_u64_field(root, "matched_segment_count", out.matched_segment_count,
                        "caveat report", err) ||
        !read_u64_field(root, "regime_count", regime_count, "caveat report", err)) {
        return false;
    }
    const Json& rows = member(root, "rows");
    if (!rows.is_array() || rows.count != rows.items.size() || rows.count != 8 ||
        regime_count != 8) {
        return fail(err, "caveat report rows/regime_count must be eight");
    }
    out.rows.clear();
    out.rows.reserve(8);
    uint64_t matched_regimes = 0;
    uint64_t matched_segments = 0;
    uint64_t matched_sample_sum = 0;
    for (size_t r = 0; r < 8; ++r) {
        const Json& item = rows.items[r];
        if (!require_exact_keys(item,
                                {"regime", "concurrency_slots",
                                 "selected_candidate_id", "segments"},
                                "caveat row", err)) {
            return false;
        }
        Cbo07RegimePredictionCalibrationRow row;
        std::string regime_code;
        uint64_t slots = 0;
        if (!read_string_field(item, "regime", regime_code, "caveat row", err) ||
            !regime_from_code(regime_code, row.regime) ||
            static_cast<unsigned>(row.regime) != r) {
            return fail(err, "caveat rows are not canonical C1..C8 order");
        }
        if (!read_u64_field(item, "concurrency_slots", slots, "caveat row", err) ||
            slots != r + 1) {
            return fail(err, "caveat row concurrency_slots invalid");
        }
        row.concurrency_slots = static_cast<uint32_t>(slots);
        if (!read_string_field(item, "selected_candidate_id", row.selected_candidate_id,
                               "caveat row", err)) {
            return false;
        }
        const Json& segments = member(item, "segments");
        if (!require_exact_keys(
                segments, {"train", "validation", "holdout", "total"},
                "caveat row segments", err)) {
            return false;
        }
        if (!decode_segment(member(segments, "train"), row.train, err) ||
            !decode_segment(member(segments, "validation"), row.validation, err) ||
            !decode_segment(member(segments, "holdout"), row.holdout, err) ||
            !decode_segment(member(segments, "total"), row.total, err)) {
            err = "caveat row " + regime_code + ": " + err;
            return false;
        }
        const bool found = row.train.calibration_group_found;
        if (row.validation.calibration_group_found != found ||
            row.holdout.calibration_group_found != found ||
            row.total.calibration_group_found != found ||
            !same_calibration_block(row.train, row.validation) ||
            !same_calibration_block(row.train, row.holdout) ||
            !same_calibration_block(row.train, row.total)) {
            return fail(err, "caveat row calibration block inconsistent across segments");
        }
        if (found) {
            ++matched_regimes;
            matched_segments += 4;
            if (matched_sample_sum >
                std::numeric_limits<uint64_t>::max() -
                    row.train.calibration_sample_count) {
                return fail(err, "caveat report matched sample sum overflow");
            }
            matched_sample_sum += row.train.calibration_sample_count;
        }
        out.rows.push_back(std::move(row));
    }
    if (out.matched_regime_count != matched_regimes ||
        out.matched_segment_count != matched_segments) {
        return fail(err, "caveat report matched regime/segment counts mismatch");
    }
    if (matched_sample_sum > out.calibration_sample_count) {
        return fail(err, "caveat report calibration_sample_count below matched groups");
    }
    const std::string rendered =
        render_cbo07_regime_prediction_calibration_json(out);
    if (rendered != text) {
        return fail(err, "non-canonical caveat report bytes");
    }
    return true;
}

}  // namespace

bool decode_cbo07_regime_prediction_calibration_report(
    const std::string& text, Cbo07RegimePredictionCalibrationReport& out,
    std::string& err) {
    out = Cbo07RegimePredictionCalibrationReport{};
    err.clear();
    Cbo07RegimePredictionCalibrationReport decoded;
    std::string decode_err;
    if (!decode(text, decoded, decode_err)) {
        out = Cbo07RegimePredictionCalibrationReport{};
        err = decode_err.empty() ? "invalid caveat report" : decode_err;
        return false;
    }
    out = std::move(decoded);
    return true;
}

}  // namespace basalt::core
