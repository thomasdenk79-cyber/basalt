// src/core/cbo07_prediction_calibration_cli.cpp - reproducible CBO-07 residual-
// error calibration report CLI over paired predicted/observed sample CSV input.
//
// Reads one canonical `cbo07-prediction-calibration-samples-csv-v1` CSV file,
// validates it through the strict bounded codec and prints the deterministic
// canonical residual-error calibration report JSON (`cbo07-prediction-calibration-
// v1`). Offline CPU only; no model, GPU, hardware, runtime hook or throughput
// measurement. Every option and codec bound is explicit; no defaults exist, and
// unknown/duplicate/positional options, unbounded reads, malformed or out-of-order
// CSV, tampered schema tokens and empty samples fail closed.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_prediction_calibration_codec.hpp"
#include "placement_ablation_cli_common.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: cbo07_prediction_calibration_cli --max-bytes N "
          "--max-rows N --samples FILE\n"
          "The --samples file must be one canonical "
          "cbo07-prediction-calibration-samples-csv-v1 CSV document; every "
          "phase/regime/cost row is validated and non-empty samples produce the "
          "canonical cbo07-prediction-calibration-v1 report on stdout. No "
          "options are optional and no defaults exist; unknown/duplicate/"
          "positional options and non-canonical or malformed input are rejected.\n";
}

bool read_bounded_file(const std::string& path, size_t max_bytes, std::string& out,
                       std::string& err) {
    if (max_bytes == 0) {
        err = "max bytes must be positive";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "cannot open samples file";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        err = "cannot determine samples file size";
        return false;
    }
    if (static_cast<uint64_t>(size) > static_cast<uint64_t>(max_bytes)) {
        err = "samples file exceeds max-bytes";
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(size), '\0');
    if (size > 0 && !file.read(&out[0], static_cast<std::streamsize>(size))) {
        err = "cannot read samples file";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {"--max-bytes", "--max-rows", "--samples"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_prediction_calibration_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    std::string max_bytes_text, max_rows_text, samples_path;
    if (!require_option(options, "--max-bytes", max_bytes_text) ||
        !require_option(options, "--max-rows", max_rows_text) ||
        !require_option(options, "--samples", samples_path)) {
        std::cerr << "cbo07_prediction_calibration_cli: missing required option\n";
        print_usage(std::cerr);
        return 2;
    }
    size_t max_bytes = 0;
    size_t max_rows = 0;
    if (!parse_size(max_bytes_text, max_bytes) || max_bytes == 0) {
        std::cerr << "cbo07_prediction_calibration_cli: malformed --max-bytes\n";
        return 2;
    }
    if (!parse_size(max_rows_text, max_rows) || max_rows == 0) {
        std::cerr << "cbo07_prediction_calibration_cli: malformed --max-rows\n";
        return 2;
    }

    std::string csv;
    if (!read_bounded_file(samples_path, max_bytes, csv, err)) {
        std::cerr << "cbo07_prediction_calibration_cli: " << err << "\n";
        return 1;
    }
    Cbo07CalibrationSamplesCodecConfig config;
    config.max_bytes = max_bytes;
    config.max_rows = max_rows;
    std::vector<Cbo07PredictionCalibrationSample> samples;
    if (!import_cbo07_prediction_calibration_samples_csv(csv, config, samples, err)) {
        std::cerr << "cbo07_prediction_calibration_cli: " << err << "\n";
        return 1;
    }
    Cbo07PredictionCalibrationReport report;
    if (!build_cbo07_prediction_calibration(samples, report, err)) {
        std::cerr << "cbo07_prediction_calibration_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_prediction_calibration_json(report);
    return 0;
}
