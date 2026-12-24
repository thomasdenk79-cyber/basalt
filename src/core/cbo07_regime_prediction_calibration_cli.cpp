// src/core/cbo07_regime_prediction_calibration_cli.cpp - reproducible CBO-07
// residual-error calibrated prediction caveat CLI over two canonical JSON reports.
//
// Reads one canonical `cbo07-regime-prediction-v1` JSON report and one canonical
// `cbo07-prediction-calibration-v1` JSON report, validates both strictly and
// prints the deterministic canonical `cbo07-regime-prediction-calibration-v1`
// join JSON. Offline CPU only; no model, GPU, hardware, runtime hook, threshold
// or throughput measurement. Every option and byte bound is explicit; no
// defaults exist and unknown/duplicate/positional options, unbounded reads,
// malformed or non-canonical reports fail closed.
#include "basalt/core/cbo07_prediction_calibration_decode.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_prediction_decode.hpp"
#include "placement_ablation_cli_common.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <set>
#include <string>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: cbo07_regime_prediction_calibration_cli "
          "--max-prediction-bytes N --max-calibration-bytes N "
          "--prediction FILE --calibration FILE\n"
          "The --prediction file must be one canonical "
          "cbo07-regime-prediction-v1 JSON document; the --calibration file must "
          "be one canonical cbo07-prediction-calibration-v1 JSON document. Both "
          "are validated strictly and joined by shared phase and C1..C8 regime; "
          "the canonical cbo07-regime-prediction-calibration-v1 caveat report is "
          "printed on stdout. No options are optional and no defaults exist; "
          "unknown/duplicate/positional options and non-canonical or malformed "
          "input are rejected.\n";
}

bool read_bounded_file(const std::string& path, size_t max_bytes, std::string& out,
                       std::string& err) {
    if (max_bytes == 0) {
        err = "max bytes must be positive";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "cannot open input file";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        err = "cannot determine input file size";
        return false;
    }
    if (static_cast<uint64_t>(size) > static_cast<uint64_t>(max_bytes)) {
        err = "input file exceeds max bytes";
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(size), '\0');
    if (size > 0 && !file.read(&out[0], static_cast<std::streamsize>(size))) {
        err = "cannot read input file";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {
        "--max-prediction-bytes", "--max-calibration-bytes", "--prediction",
        "--calibration"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    std::string max_pred_text, max_cal_text, prediction_path, calibration_path;
    if (!require_option(options, "--max-prediction-bytes", max_pred_text) ||
        !require_option(options, "--max-calibration-bytes", max_cal_text) ||
        !require_option(options, "--prediction", prediction_path) ||
        !require_option(options, "--calibration", calibration_path)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: missing required option\n";
        print_usage(std::cerr);
        return 2;
    }
    size_t max_pred_bytes = 0;
    size_t max_cal_bytes = 0;
    if (!parse_size(max_pred_text, max_pred_bytes) || max_pred_bytes == 0) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: malformed "
                     "--max-prediction-bytes\n";
        return 2;
    }
    if (!parse_size(max_cal_text, max_cal_bytes) || max_cal_bytes == 0) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: malformed "
                     "--max-calibration-bytes\n";
        return 2;
    }

    std::string raw_prediction;
    if (!read_bounded_file(prediction_path, max_pred_bytes, raw_prediction, err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: prediction: " << err
                  << "\n";
        return 1;
    }
    Cbo07RegimePredictionReport prediction;
    if (!decode_cbo07_regime_prediction_report(raw_prediction, prediction, err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: prediction: " << err
                  << "\n";
        return 1;
    }

    std::string raw_calibration;
    if (!read_bounded_file(calibration_path, max_cal_bytes, raw_calibration, err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: calibration: " << err
                  << "\n";
        return 1;
    }
    Cbo07PredictionCalibrationReport calibration;
    if (!decode_cbo07_prediction_calibration_report(raw_calibration, calibration,
                                                    err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: calibration: " << err
                  << "\n";
        return 1;
    }

    Cbo07RegimePredictionCalibrationReport report;
    if (!build_cbo07_regime_prediction_calibration(prediction, calibration, report,
                                                   err)) {
        std::cerr << "cbo07_regime_prediction_calibration_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_regime_prediction_calibration_json(report);
    return 0;
}
