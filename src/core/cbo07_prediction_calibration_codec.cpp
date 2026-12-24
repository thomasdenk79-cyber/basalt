// src/core/cbo07_prediction_calibration_codec.cpp - bounded CBO-07 paired
// predicted/observed sample CSV import/export.
#include "basalt/core/cbo07_prediction_calibration_codec.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-prediction-calibration-samples-csv-v1";
constexpr const char* kHeader = "schema,phase,regime,predicted_ns,observed_ns";

bool fail(std::string& out, std::string& err, const std::string& message) {
    out.clear();
    err = message;
    return false;
}

template <typename T>
bool fail_vec(std::vector<T>& out, std::string& err, const std::string& message) {
    out.clear();
    err = message;
    return false;
}

bool valid_config(const Cbo07CalibrationSamplesCodecConfig& config, std::string& err) {
    if (config.max_bytes == 0) {
        err = "max_bytes must be positive";
        return false;
    }
    if (config.max_rows == 0) {
        err = "max_rows must be positive";
        return false;
    }
    return true;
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

uint8_t phase_ordinal(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return 0;
        case ExpertPhase::decode: return 1;
        case ExpertPhase::verify: return 2;
        case ExpertPhase::draft: return 3;
    }
    return 255;
}

bool phase_from(std::string_view text, ExpertPhase& out) {
    if (text == "prefill") out = ExpertPhase::prefill;
    else if (text == "decode") out = ExpertPhase::decode;
    else if (text == "verify") out = ExpertPhase::verify;
    else if (text == "draft") out = ExpertPhase::draft;
    else return false;
    return true;
}

uint8_t regime_ordinal(CboConcurrencyRegime regime) {
    switch (regime) {
        case CboConcurrencyRegime::c1: return 0;
        case CboConcurrencyRegime::c2: return 1;
        case CboConcurrencyRegime::c3: return 2;
        case CboConcurrencyRegime::c4: return 3;
        case CboConcurrencyRegime::c5: return 4;
        case CboConcurrencyRegime::c6: return 5;
        case CboConcurrencyRegime::c7: return 6;
        case CboConcurrencyRegime::c8: return 7;
    }
    return 255;
}

bool finite_nonneg(double value) {
    return std::isfinite(value) && value >= 0.0 && !std::signbit(value);
}

bool canonical_double(double value, std::string& out) {
    if (!finite_nonneg(value)) return false;
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return false;
    out.assign(buffer, result.ptr);
    return true;
}

bool parse_canonical_double(std::string_view text, double& out) {
    if (text.empty()) return false;
    for (const char ch : text) {
        const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' ||
                        ch == '+' || ch == '-';
        if (!ok) return false;
    }
    if (text.front() == '+' || text.front() == '-') return false;
    double value = 0.0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value, std::chars_format::general);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (!finite_nonneg(value)) return false;
    char buffer[64];
    const auto formatted = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (formatted.ec != std::errc() ||
        std::string_view(buffer, static_cast<size_t>(formatted.ptr - buffer)) != text) {
        return false;
    }
    out = value;
    return true;
}

bool valid_sample(const Cbo07PredictionCalibrationSample& sample) {
    if (phase_code(sample.phase) == nullptr) return false;
    if (regime_ordinal(sample.regime) == 255) return false;
    return finite_nonneg(sample.predicted_ns) && finite_nonneg(sample.observed_ns);
}

bool canonical_less(const Cbo07PredictionCalibrationSample& a,
                    const Cbo07PredictionCalibrationSample& b) {
    const std::pair<uint8_t, uint8_t> ka{phase_ordinal(a.phase), regime_ordinal(a.regime)};
    const std::pair<uint8_t, uint8_t> kb{phase_ordinal(b.phase), regime_ordinal(b.regime)};
    if (ka != kb) return ka < kb;
    if (a.predicted_ns != b.predicted_ns) return a.predicted_ns < b.predicted_ns;
    return a.observed_ns < b.observed_ns;
}

bool split_fields(std::string_view line, std::vector<std::string_view>& fields) {
    fields.clear();
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    return true;
}

}  // namespace

const char* cbo07_prediction_calibration_samples_schema_version() { return kSchema; }

bool export_cbo07_prediction_calibration_samples_csv(
    const std::vector<Cbo07PredictionCalibrationSample>& samples,
    const Cbo07CalibrationSamplesCodecConfig& config,
    std::string& out, std::string& err) {
    out.clear();
    err.clear();
    std::string config_err;
    if (!valid_config(config, config_err)) return fail(out, err, config_err);
    if (samples.size() > config.max_rows) {
        return fail(out, err, "sample count exceeds max_rows");
    }
    for (const Cbo07PredictionCalibrationSample& sample : samples) {
        if (!valid_sample(sample)) {
            return fail(out, err, "sample contains invalid phase/regime or non-finite/negative cost");
        }
        if (phase_code(sample.phase) == nullptr) {
            return fail(out, err, "sample phase is invalid");
        }
        if (cbo_concurrency_regime_name(sample.regime) == nullptr ||
            std::string_view(cbo_concurrency_regime_name(sample.regime)).empty()) {
            return fail(out, err, "sample regime is invalid");
        }
    }
    std::vector<Cbo07PredictionCalibrationSample> sorted = samples;
    std::sort(sorted.begin(), sorted.end(), canonical_less);

    std::string text;
    text.reserve(std::string_view(kHeader).size() + 1 + sorted.size() * 64);
    text += kHeader;
    text.push_back('\n');
    if (text.size() > config.max_bytes) {
        return fail(out, err, "exported CSV exceeds max_bytes");
    }
    for (const Cbo07PredictionCalibrationSample& sample : sorted) {
        const char* pcode = phase_code(sample.phase);
        const char* rcode = cbo_concurrency_regime_name(sample.regime);
        std::string predicted;
        std::string observed;
        if (pcode == nullptr || rcode == nullptr || std::string_view(rcode).empty() ||
            !canonical_double(sample.predicted_ns, predicted) ||
            !canonical_double(sample.observed_ns, observed)) {
            return fail(out, err, "sample cannot be canonically rendered");
        }
        std::string line;
        line.reserve(std::string_view(kSchema).size() + 48);
        line += kSchema;
        line.push_back(',');
        line += pcode;
        line.push_back(',');
        line += rcode;
        line.push_back(',');
        line += predicted;
        line.push_back(',');
        line += observed;
        if (text.size() + line.size() + 1 > config.max_bytes) {
            return fail(out, err, "exported CSV exceeds max_bytes");
        }
        text += line;
        text.push_back('\n');
    }
    out = std::move(text);
    err.clear();
    return true;
}

bool import_cbo07_prediction_calibration_samples_csv(
    const std::string& text,
    const Cbo07CalibrationSamplesCodecConfig& config,
    std::vector<Cbo07PredictionCalibrationSample>& out, std::string& err) {
    out.clear();
    err.clear();
    std::string config_err;
    if (!valid_config(config, config_err)) return fail_vec(out, err, config_err);
    if (text.empty()) return fail_vec(out, err, "empty CSV input");
    if (text.size() > config.max_bytes) {
        return fail_vec(out, err, "CSV input exceeds max_bytes");
    }
    for (const char ch : text) {
        if (ch == '\0') return fail_vec(out, err, "CSV input contains NUL byte");
        if (ch == '\r') return fail_vec(out, err, "CSV input must use LF line endings only");
    }
    if (text.back() != '\n') {
        return fail_vec(out, err, "CSV input must end with a final newline");
    }

    std::vector<Cbo07PredictionCalibrationSample> parsed;
    size_t line_start = 0;
    size_t line_index = 0;
    bool have_previous = false;
    Cbo07PredictionCalibrationSample previous;
    while (line_start < text.size()) {
        const size_t newline = text.find('\n', line_start);
        if (newline == std::string::npos) {
            return fail_vec(out, err, "CSV input must end with a final newline");
        }
        const std::string_view line(text.data() + line_start, newline - line_start);
        line_start = newline + 1;
        if (line.empty()) {
            return fail_vec(out, err, "CSV input contains an empty line");
        }
        if (line_index == 0) {
            if (line != kHeader) {
                return fail_vec(out, err, "CSV header mismatch");
            }
            ++line_index;
            continue;
        }
        std::vector<std::string_view> fields;
        split_fields(line, fields);
        if (fields.size() != 5) {
            return fail_vec(out, err, "CSV sample row must have exactly 5 fields");
        }
        for (const std::string_view field : fields) {
            if (field.empty()) return fail_vec(out, err, "CSV sample row has empty field");
        }
        if (fields[0] != kSchema) {
            return fail_vec(out, err, "CSV sample schema token mismatch");
        }
        Cbo07PredictionCalibrationSample sample;
        if (!phase_from(fields[1], sample.phase)) {
            return fail_vec(out, err, "CSV sample phase is invalid");
        }
        if (!cbo_concurrency_regime_from_name(fields[2], sample.regime)) {
            return fail_vec(out, err, "CSV sample regime is invalid");
        }
        if (!parse_canonical_double(fields[3], sample.predicted_ns) ||
            !parse_canonical_double(fields[4], sample.observed_ns)) {
            return fail_vec(out, err, "CSV sample cost is not canonical non-negative finite");
        }
        if (parsed.size() >= config.max_rows) {
            return fail_vec(out, err, "CSV sample count exceeds max_rows");
        }
        if (have_previous && canonical_less(sample, previous)) {
            return fail_vec(out, err, "CSV samples are not in canonical order");
        }
        parsed.push_back(sample);
        previous = sample;
        have_previous = true;
        ++line_index;
    }
    out = std::move(parsed);
    err.clear();
    return true;
}

}  // namespace basalt::core
