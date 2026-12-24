// src/core/cbo07_prediction_calibration_decode.cpp - strict canonical
// cbo07-prediction-calibration-v1 decoder.
#include "basalt/core/cbo07_prediction_calibration_decode.hpp"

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

bool read_double_field(const Json& object, const char* key, double& out, const char* what,
                       std::string& err) {
    return read_double(member(object, key), out, what, err);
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

int phase_order(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return 0;
        case ExpertPhase::decode: return 1;
        case ExpertPhase::verify: return 2;
        case ExpertPhase::draft: return 3;
    }
    return -1;
}

bool decode_group(const Json& object, Cbo07PredictionCalibrationGroup& out,
                  std::string& err) {
    if (!require_exact_keys(object,
                            {"phase", "regime", "sample_count", "relative_error_count",
                             "relative_error_known", "underprediction_count",
                             "underprediction_ratio", "signed_error_ns_mean",
                             "abs_error_ns_p50", "abs_error_ns_p95",
                             "relative_error_p50", "relative_error_p95"},
                            "calibration group", err)) {
        return false;
    }
    std::string phase_code;
    std::string regime_code;
    if (!read_string_field(object, "phase", phase_code, "calibration group", err) ||
        !read_string_field(object, "regime", regime_code, "calibration group", err) ||
        !phase_from_code(phase_code, out.phase) ||
        !regime_from_code(regime_code, out.regime)) {
        return fail(err, "calibration group phase/regime invalid");
    }
    if (!read_u64_field(object, "sample_count", out.sample_count, "calibration group",
                        err) ||
        !read_u64_field(object, "relative_error_count", out.relative_error_count,
                        "calibration group", err) ||
        !read_bool_field(object, "relative_error_known", out.relative_error_known,
                         "calibration group", err) ||
        !read_u64_field(object, "underprediction_count", out.underprediction_count,
                        "calibration group", err) ||
        !read_double_field(object, "underprediction_ratio", out.underprediction_ratio,
                           "calibration group", err) ||
        !read_double_field(object, "signed_error_ns_mean", out.signed_error_ns_mean,
                           "calibration group", err) ||
        !read_double_field(object, "abs_error_ns_p50", out.abs_error_ns_p50,
                           "calibration group", err) ||
        !read_double_field(object, "abs_error_ns_p95", out.abs_error_ns_p95,
                           "calibration group", err) ||
        !read_nullable_double(member(object, "relative_error_p50"),
                              out.relative_error_known, out.relative_error_p50,
                              "calibration group", err) ||
        !read_nullable_double(member(object, "relative_error_p95"),
                              out.relative_error_known, out.relative_error_p95,
                              "calibration group", err)) {
        return false;
    }
    if (out.sample_count == 0 ||
        out.relative_error_count > out.sample_count ||
        out.underprediction_count > out.sample_count ||
        out.relative_error_known != (out.relative_error_count > 0)) {
        return fail(err, "calibration group counts/relative flag inconsistent");
    }
    const double expected_ratio = static_cast<double>(
        static_cast<long double>(out.underprediction_count) /
        static_cast<long double>(out.sample_count));
    if (!std::isfinite(out.underprediction_ratio) || out.underprediction_ratio < 0.0 ||
        out.underprediction_ratio > 1.0 ||
        std::fabs(out.underprediction_ratio - expected_ratio) >
            8.0 * std::numeric_limits<double>::epsilon() ||
        out.abs_error_ns_p50 < 0.0 ||
        out.abs_error_ns_p95 < 0.0 || out.abs_error_ns_p50 > out.abs_error_ns_p95) {
        return fail(err, "calibration group numeric range invalid");
    }
    if (out.relative_error_known) {
        if (out.relative_error_p50 < 0.0 || out.relative_error_p95 < 0.0 ||
            out.relative_error_p50 > out.relative_error_p95) {
            return fail(err, "calibration group relative range invalid");
        }
    } else if (out.relative_error_p50 != 0.0 || out.relative_error_p95 != 0.0) {
        return fail(err, "calibration group unknown relative values must be null");
    }
    return true;
}

bool decode(const std::string& text, Cbo07PredictionCalibrationReport& out,
            std::string& err) {
    Json root;
    if (!parse_json(text.data(), text.size(), root, err)) {
        err = "calibration report json: " + err;
        return false;
    }
    if (!require_exact_keys(root,
                            {"schema", "kind", "scope", "ordering", "p50_method",
                             "p95_method", "relative_error_rule",
                             "calibration_scope", "unavailable_fields",
                             "sample_count", "group_count", "groups"},
                            "calibration report", err)) {
        return false;
    }
    if (!read_exact_string(member(root, "schema"),
                           cbo07_prediction_calibration_schema_version(),
                           "calibration report", err) ||
        !read_exact_string(member(root, "kind"), "cbo07-prediction-calibration",
                           "calibration report", err) ||
        !read_exact_string(member(root, "scope"),
                           "cpu-offline-paired-predicted-observed-ns-residual-error-per-"
                           "phase-and-c1-to-c8-regime",
                           "calibration report", err) ||
        !read_exact_string(member(root, "ordering"),
                           "canonical-prefill-decode-verify-draft-then-c1-to-c8",
                           "calibration report", err) ||
        !read_exact_string(member(root, "p50_method"),
                           "median-middle-or-average-two-middle-sorted",
                           "calibration report", err) ||
        !read_exact_string(member(root, "p95_method"), "nearest-rank-ceil(0.95*n)",
                           "calibration report", err) ||
        !read_exact_string(member(root, "relative_error_rule"),
                           "abs(predicted-observed)/observed-only-when-observed-gt-0",
                           "calibration report", err) ||
        !read_exact_string(member(root, "calibration_scope"),
                           "caller-supplied-paired-cost-residual-report-no-threshold-no-"
                           "runtime-decision",
                           "calibration report", err)) {
        return false;
    }
    const Json& unavailable = member(root, "unavailable_fields");
    if (!unavailable.is_array() || unavailable.count != 5 ||
        unavailable.items.size() != 5) {
        return fail(err, "calibration report unavailable_fields must be five items");
    }
    static constexpr std::array<const char*, 5> kUnavailable{
        "confidence_interval_95", "significance_test",
        "calibrated_confidence_override", "migration_threshold",
        "hardware_tps_prediction"};
    for (size_t i = 0; i < kUnavailable.size(); ++i) {
        if (!read_exact_string(unavailable.items[i], kUnavailable[i],
                               "calibration report unavailable_fields", err)) {
            return false;
        }
    }
    if (!read_u64_field(root, "sample_count", out.sample_count, "calibration report",
                        err) ||
        !read_u64_field(root, "group_count", out.group_count, "calibration report",
                        err)) {
        return false;
    }
    const Json& groups = member(root, "groups");
    if (!groups.is_array() || groups.count != groups.items.size() ||
        groups.count == 0 || groups.count > 32 ||
        out.group_count != groups.count) {
        return fail(err, "calibration report groups/group_count invalid");
    }
    out.groups.clear();
    out.groups.reserve(groups.count);
    int last_phase = -1;
    int last_regime = -1;
    uint64_t sum_samples = 0;
    for (size_t i = 0; i < groups.items.size(); ++i) {
        const Json& item = groups.items[i];
        const char* what = "calibration group";
        if (!require_exact_keys(item,
                                {"phase", "regime", "sample_count",
                                 "relative_error_count", "relative_error_known",
                                 "underprediction_count", "underprediction_ratio",
                                 "signed_error_ns_mean", "abs_error_ns_p50",
                                 "abs_error_ns_p95", "relative_error_p50",
                                 "relative_error_p95"},
                                what, err)) {
            return false;
        }
        Cbo07PredictionCalibrationGroup group;
        if (!decode_group(item, group, err)) {
            err = "calibration group " + std::to_string(i) + ": " + err;
            return false;
        }
        const int po = phase_order(group.phase);
        const int ri = static_cast<int>(static_cast<unsigned>(group.regime));
        if (last_phase >= 0 &&
            (po < last_phase || (po == last_phase && ri <= last_regime))) {
            return fail(err, "calibration groups are not canonical unique phase/regime order");
        }
        last_phase = po;
        last_regime = ri;
        if (sum_samples >
            std::numeric_limits<uint64_t>::max() - group.sample_count) {
            return fail(err, "calibration report sample_count overflow");
        }
        sum_samples += group.sample_count;
        out.groups.push_back(std::move(group));
    }
    if (sum_samples != out.sample_count) {
        return fail(err, "calibration report sample_count does not match groups");
    }
    const std::string rendered = render_cbo07_prediction_calibration_json(out);
    if (rendered != text) {
        return fail(err, "non-canonical calibration report bytes");
    }
    return true;
}

}  // namespace

bool decode_cbo07_prediction_calibration_report(
    const std::string& text, Cbo07PredictionCalibrationReport& out,
    std::string& err) {
    out = Cbo07PredictionCalibrationReport{};
    err.clear();
    Cbo07PredictionCalibrationReport decoded;
    std::string decode_err;
    if (!decode(text, decoded, decode_err)) {
        out = Cbo07PredictionCalibrationReport{};
        err = decode_err.empty() ? "invalid calibration report" : decode_err;
        return false;
    }
    out = std::move(decoded);
    return true;
}

}  // namespace basalt::core
