// src/core/cbo07_prediction_calibration.cpp - deterministic CBO-07 residual-error
// calibration over caller-supplied paired predicted/observed cost samples.
#include "basalt/core/cbo07_prediction_calibration.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-prediction-calibration-v1";

bool fail(Cbo07PredictionCalibrationReport& out, std::string& err,
          const std::string& message) {
    out = Cbo07PredictionCalibrationReport{};
    err = message;
    return false;
}

const char* phase_code(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return nullptr;
}

struct Accumulator {
    uint64_t sample_count = 0;
    uint64_t relative_error_count = 0;
    uint64_t underprediction_count = 0;
    long double signed_sum = 0.0L;
    std::vector<double> abs_errors;
    std::vector<double> relative_errors;
};

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

// Nearest-rank p95 rank ceil(0.95 * n) using integer arithmetic, with overflow-safe
// decomposition n = 100q + r.
bool p95_index(size_t n, size_t& index, std::string& err) {
    if (n == 0) {
        err = "cannot compute p95 of empty sample list";
        return false;
    }
    const size_t q = n / 100;
    const size_t r = n % 100;
    if (q > (std::numeric_limits<size_t>::max() - 95) / 95) {
        err = "p95 rank overflow";
        return false;
    }
    const size_t rank = q * 95 + (r * 95 + 99) / 100;
    if (rank == 0 || rank > n) {
        err = "derived p95 rank out of range";
        return false;
    }
    index = rank - 1;
    return true;
}

bool sorted_quantiles(std::vector<double> values, double& p50, double& p95,
                      std::string& err) {
    if (values.empty()) {
        err = "cannot summarize empty sample list";
        return false;
    }
    for (const double value : values) {
        if (!finite_nonneg(value)) {
            err = "sample metric must be finite and non-negative";
            return false;
        }
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    long double mid = 0.0L;
    if (n % 2 == 1) {
        mid = static_cast<long double>(values[n / 2]);
    } else {
        mid = (static_cast<long double>(values[n / 2 - 1]) +
               static_cast<long double>(values[n / 2])) /
              2.0L;
    }
    p50 = static_cast<double>(mid);
    if (!finite_nonneg(p50)) {
        err = "derived p50 is non-finite or negative";
        return false;
    }
    size_t index = 0;
    if (!p95_index(n, index, err)) return false;
    p95 = values[index];
    if (!finite_nonneg(p95)) {
        err = "derived p95 is non-finite or negative";
        return false;
    }
    return true;
}

void append_double(std::string& out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    if (value == 0.0) value = 0.0;  // normalize negative zero
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "null";
    }
}

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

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

}  // namespace

const char* cbo07_prediction_calibration_schema_version() { return kSchema; }

bool build_cbo07_prediction_calibration(
    const std::vector<Cbo07PredictionCalibrationSample>& samples,
    Cbo07PredictionCalibrationReport& out, std::string& err) {
    out = Cbo07PredictionCalibrationReport{};
    err.clear();
    if (samples.empty()) {
        return fail(out, err, "prediction calibration requires non-empty samples");
    }

    std::map<std::pair<int, int>, Accumulator> groups;
    uint64_t total_samples = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        const Cbo07PredictionCalibrationSample& sample = samples[i];
        const char* pcode = phase_code(sample.phase);
        if (pcode == nullptr) {
            return fail(out, err, "invalid calibration phase");
        }
        const char* rcode = cbo_concurrency_regime_name(sample.regime);
        if (rcode == nullptr || rcode[0] == '\0') {
            return fail(out, err, "invalid calibration concurrency regime");
        }
        if (!finite_nonneg(sample.predicted_ns) ||
            !finite_nonneg(sample.observed_ns)) {
            return fail(out, err,
                        "predicted_ns and observed_ns must be finite and non-negative");
        }
        PredictionError pe;
        std::string perr;
        if (!report_prediction_error(sample.predicted_ns, sample.observed_ns, pe,
                                     perr)) {
            return fail(out, err, perr);
        }
        const std::pair<int, int> key{static_cast<int>(sample.phase),
                                      static_cast<int>(sample.regime)};
        Accumulator& acc = groups[key];
        ++acc.sample_count;
        ++total_samples;
        if (sample.predicted_ns < sample.observed_ns) {
            ++acc.underprediction_count;
        }
        acc.signed_sum += static_cast<long double>(pe.signed_error_ns);
        acc.abs_errors.push_back(pe.abs_error_ns);
        if (pe.relative_defined) {
            ++acc.relative_error_count;
            acc.relative_errors.push_back(pe.relative_error);
        }
    }
    if (total_samples == 0) {
        return fail(out, err, "prediction calibration produced no samples");
    }

    Cbo07PredictionCalibrationReport report;
    report.sample_count = total_samples;
    report.groups.reserve(groups.size());
    static constexpr ExpertPhase kPhases[] = {ExpertPhase::prefill,
                                              ExpertPhase::decode,
                                              ExpertPhase::verify,
                                              ExpertPhase::draft};
    for (const ExpertPhase phase : kPhases) {
        for (int r = 0; r < 8; ++r) {
            const CboConcurrencyRegime regime =
                static_cast<CboConcurrencyRegime>(r);
            const auto found =
                groups.find(std::make_pair(static_cast<int>(phase), r));
            if (found == groups.end()) continue;
            const Accumulator& acc = found->second;
            Cbo07PredictionCalibrationGroup group;
            group.phase = phase;
            group.regime = regime;
            group.sample_count = acc.sample_count;
            group.relative_error_count = acc.relative_error_count;
            group.relative_error_known = acc.relative_error_count > 0;
            group.underprediction_count = acc.underprediction_count;
            const long double ratio =
                static_cast<long double>(acc.underprediction_count) /
                static_cast<long double>(acc.sample_count);
            group.underprediction_ratio = static_cast<double>(ratio);
            if (!std::isfinite(group.underprediction_ratio) ||
                group.underprediction_ratio < 0.0 ||
                group.underprediction_ratio > 1.0) {
                return fail(out, err, "derived underprediction ratio is invalid");
            }
            const long double mean_signed =
                acc.signed_sum / static_cast<long double>(acc.sample_count);
            group.signed_error_ns_mean = static_cast<double>(mean_signed);
            if (!std::isfinite(group.signed_error_ns_mean)) {
                return fail(out, err, "derived signed error mean is non-finite");
            }
            std::string qerr;
            if (!sorted_quantiles(acc.abs_errors, group.abs_error_ns_p50,
                                  group.abs_error_ns_p95, qerr)) {
                return fail(out, err, qerr);
            }
            if (group.relative_error_known) {
                if (!sorted_quantiles(acc.relative_errors, group.relative_error_p50,
                                      group.relative_error_p95, qerr)) {
                    return fail(out, err, qerr);
                }
            } else {
                group.relative_error_p50 = 0.0;
                group.relative_error_p95 = 0.0;
            }
            report.groups.push_back(std::move(group));
        }
    }
    if (report.groups.empty()) {
        return fail(out, err, "prediction calibration produced no groups");
    }
    report.group_count = static_cast<uint64_t>(report.groups.size());
    out = std::move(report);
    return true;
}

std::string render_cbo07_prediction_calibration_json(
    const Cbo07PredictionCalibrationReport& report) {
    std::string out;
    out.reserve(4096);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-prediction-calibration\",\"scope\":"
           "\"cpu-offline-paired-predicted-observed-ns-residual-error-per-phase-and-c1-to-c8-regime\","
           "\"ordering\":\"canonical-prefill-decode-verify-draft-then-c1-to-c8\","
           "\"p50_method\":\"median-middle-or-average-two-middle-sorted\","
           "\"p95_method\":\"nearest-rank-ceil(0.95*n)\","
           "\"relative_error_rule\":\"abs(predicted-observed)/observed-only-when-observed-gt-0\","
           "\"calibration_scope\":\"caller-supplied-paired-cost-residual-report-no-threshold-no-runtime-decision\","
           "\"unavailable_fields\":[\"confidence_interval_95\",\"significance_test\","
           "\"calibrated_confidence_override\",\"migration_threshold\","
           "\"hardware_tps_prediction\"],\"sample_count\":";
    out += std::to_string(report.sample_count);
    out += ",\"group_count\":";
    out += std::to_string(report.groups.size());
    out += ",\"groups\":[";
    for (size_t i = 0; i < report.groups.size(); ++i) {
        if (i != 0) out.push_back(',');
        const Cbo07PredictionCalibrationGroup& group = report.groups[i];
        const char* pcode = phase_code(group.phase);
        const char* rcode = cbo_concurrency_regime_name(group.regime);
        out += "{\"phase\":";
        append_json_string(out, pcode != nullptr ? pcode : "");
        out += ",\"regime\":";
        append_json_string(out, rcode != nullptr ? rcode : "");
        out += ",\"sample_count\":";
        out += std::to_string(group.sample_count);
        out += ",\"relative_error_count\":";
        out += std::to_string(group.relative_error_count);
        out += ",\"relative_error_known\":";
        append_bool(out, group.relative_error_known);
        out += ",\"underprediction_count\":";
        out += std::to_string(group.underprediction_count);
        out += ",\"underprediction_ratio\":";
        append_double(out, group.underprediction_ratio);
        out += ",\"signed_error_ns_mean\":";
        append_double(out, group.signed_error_ns_mean);
        out += ",\"abs_error_ns_p50\":";
        append_double(out, group.abs_error_ns_p50);
        out += ",\"abs_error_ns_p95\":";
        append_double(out, group.abs_error_ns_p95);
        out += ",\"relative_error_p50\":";
        if (group.relative_error_known && group.relative_error_count > 0) {
            append_double(out, group.relative_error_p50);
        } else {
            out += "null";
        }
        out += ",\"relative_error_p95\":";
        if (group.relative_error_known && group.relative_error_count > 0) {
            append_double(out, group.relative_error_p95);
        } else {
            out += "null";
        }
        out.push_back('}');
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
