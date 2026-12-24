// src/core/cbo07_regime_calibrated_pareto_cli.cpp - reproducible CBO-07
// calibrated-confidence Pareto dry report CLI over canonical fit/summary/
// prediction/calibration reports.
//
// Reads eight canonical `cbo-placement-ablation-fit-report-v1` JSON reports
// (one explicit file per C1..C8 concurrency regime), one explicit baseline
// candidate index per regime, eight canonical `run_summary` CSV records (one
// explicit file per C1..C8 regime), one canonical `cbo07-regime-prediction-v1`
// JSON report and one canonical `cbo07-prediction-calibration-v1` JSON report.
// It rebuilds the accepted Pareto report and the accepted residual-error
// calibrated prediction caveat report through their existing builders, then
// prints the deterministic canonical `cbo07-regime-calibrated-pareto-v1` dry
// consumer JSON. Offline CPU only; no model, GPU, hardware, runtime hook,
// threshold, weighing or throughput measurement. Every option and codec bound
// is explicit; strict parsing rejects unknown flags, non-decimal indices,
// non-canonical or tampered reports and unbounded reads.
#include "basalt/core/cbo07_prediction_calibration_decode.hpp"
#include "basalt/core/cbo07_regime_calibrated_pareto.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_prediction_decode.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/run_summary_codec.hpp"
#include "placement_ablation_cli_common.hpp"

#include <array>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

constexpr std::array<const char*, 8> kRegimeNames{"c1", "c2", "c3", "c4",
                                                  "c5", "c6", "c7", "c8"};

void print_usage(std::ostream& os) {
    os << "usage: cbo07_regime_calibrated_pareto_cli --max-report-bytes N "
          "--max-summary-bytes N --max-summary-string-bytes N "
          "--fit-c1 FILE ... --fit-c8 FILE --baseline-c1 N ... --baseline-c8 N "
          "--summary-c1 FILE ... --summary-c8 FILE --prediction FILE "
          "--calibration FILE\n"
          "Each --fit-cN file must be the exact canonical output of "
          "cbo_placement_ablation_fit (cbo-placement-ablation-fit-report-v1). "
          "Each --summary-cN file must be one canonical run_summary CSV line exported "
          "by export_run_summary_csv. --prediction FILE must be the exact canonical "
          "output of render_cbo07_regime_prediction_json "
          "(cbo07-regime-prediction-v1) for the same eight regimes (bounded by "
          "--max-report-bytes like each fit file). --calibration FILE must be the "
          "exact canonical output of render_cbo07_prediction_calibration_json "
          "(cbo07-prediction-calibration-v1, also bounded by --max-report-bytes). "
          "Each --baseline-cN selects the explicit baseline candidate index in that "
          "fit; fits must share objective, catalog size, replay config and identity; "
          "summaries must match the selected trace identity, seed, policy and "
          "concurrency; the rebuilt Pareto report and residual-error calibrated "
          "prediction caveat report must match provenance, canonical C1..C8 rows, "
          "selected candidate ids and echoed segment values. The deterministic "
          "cbo07-regime-calibrated-pareto-v1 dry consumer report is printed on "
          "stdout. No options are optional and no defaults exist; "
          "unknown/duplicate/positional options and non-canonical or malformed "
          "inputs are rejected.\n";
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
    std::set<std::string> allowed = {"--max-report-bytes", "--max-summary-bytes",
                                     "--max-summary-string-bytes", "--prediction",
                                     "--calibration"};
    for (const char* name : kRegimeNames) {
        allowed.insert(std::string("--fit-") + name);
        allowed.insert(std::string("--baseline-") + name);
        allowed.insert(std::string("--summary-") + name);
    }
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: missing " << key
                      << "\n";
            return false;
        }
        return true;
    };

    std::string max_report_text, max_summary_text, max_summary_string_text;
    if (!require("--max-report-bytes", max_report_text)) return 2;
    if (!require("--max-summary-bytes", max_summary_text)) return 2;
    if (!require("--max-summary-string-bytes", max_summary_string_text)) return 2;
    size_t max_report_bytes = 0, max_summary_bytes = 0, max_summary_string_bytes = 0;
    if (!parse_size(max_report_text, max_report_bytes) || max_report_bytes == 0) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: malformed "
                     "--max-report-bytes\n";
        return 2;
    }
    if (!parse_size(max_summary_text, max_summary_bytes) || max_summary_bytes == 0) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: malformed "
                     "--max-summary-bytes\n";
        return 2;
    }
    if (!parse_size(max_summary_string_text, max_summary_string_bytes) ||
        max_summary_string_bytes == 0) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: malformed "
                     "--max-summary-string-bytes\n";
        return 2;
    }

    std::array<std::string, 8> fit_paths;
    std::array<std::string, 8> summary_paths;
    std::array<size_t, 8> baseline_indices{};
    for (size_t i = 0; i < 8; ++i) {
        const std::string fit_key = std::string("--fit-") + kRegimeNames[i];
        const std::string baseline_key = std::string("--baseline-") + kRegimeNames[i];
        const std::string summary_key = std::string("--summary-") + kRegimeNames[i];
        if (!require(fit_key, fit_paths[i])) return 2;
        std::string baseline_text;
        if (!require(baseline_key, baseline_text)) return 2;
        if (!parse_size(baseline_text, baseline_indices[i])) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: malformed "
                      << baseline_key << "\n";
            return 2;
        }
        if (!require(summary_key, summary_paths[i])) return 2;
    }
    std::string prediction_path;
    std::string calibration_path;
    if (!require("--prediction", prediction_path)) return 2;
    if (!require("--calibration", calibration_path)) return 2;

    std::vector<Cbo07RegimeTableEntry> entries;
    entries.reserve(8);
    std::vector<RunSummary> summaries;
    summaries.reserve(8);
    const RunSummaryCodecConfig summary_config{max_summary_bytes,
                                               max_summary_string_bytes};
    for (size_t i = 0; i < 8; ++i) {
        std::string raw_fit;
        if (!read_bounded_file(fit_paths[i], max_report_bytes, raw_fit, err)) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(i);
        entry.baseline_candidate_index = baseline_indices[i];
        if (!decode_cbo07_placement_ablation_fit_report(raw_fit, entry.fit, err)) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }

        std::string raw_summary;
        if (!read_bounded_file(summary_paths[i], max_summary_bytes, raw_summary, err)) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: " << kRegimeNames[i]
                      << " summary: " << err << "\n";
            return 1;
        }
        const RunSummaryExpectation expectation{entry.fit.identity.run_id,
                                                entry.fit.identity.engine_commit,
                                                entry.fit.identity.model_id,
                                                entry.fit.identity.topology_hash};
        RunSummary summary;
        if (!import_run_summary_csv(raw_summary, expectation, summary_config, summary,
                                    err)) {
            std::cerr << "cbo07_regime_calibrated_pareto_cli: " << kRegimeNames[i]
                      << " summary: " << err << "\n";
            return 1;
        }
        entries.push_back(std::move(entry));
        summaries.push_back(std::move(summary));
    }

    std::string raw_prediction;
    if (!read_bounded_file(prediction_path, max_report_bytes, raw_prediction, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: prediction: " << err
                  << "\n";
        return 1;
    }
    Cbo07RegimePredictionReport prediction;
    if (!decode_cbo07_regime_prediction_report(raw_prediction, prediction, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: prediction: " << err
                  << "\n";
        return 1;
    }

    std::string raw_calibration;
    if (!read_bounded_file(calibration_path, max_report_bytes, raw_calibration, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: calibration: " << err
                  << "\n";
        return 1;
    }
    Cbo07PredictionCalibrationReport calibration;
    if (!decode_cbo07_prediction_calibration_report(raw_calibration, calibration,
                                                    err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: calibration: " << err
                  << "\n";
        return 1;
    }

    Cbo07RegimeParetoReport pareto;
    if (!build_cbo07_regime_pareto_from_prediction_report(entries, prediction,
                                                          summaries, pareto, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: " << err << "\n";
        return 1;
    }
    Cbo07RegimePredictionCalibrationReport caveat;
    if (!build_cbo07_regime_prediction_calibration(prediction, calibration, caveat,
                                                   err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: " << err << "\n";
        return 1;
    }
    const std::string caveat_json =
        render_cbo07_regime_prediction_calibration_json(caveat);
    Cbo07RegimeCalibratedParetoReport report;
    if (!build_cbo07_regime_calibrated_pareto(caveat_json, pareto, report, err)) {
        std::cerr << "cbo07_regime_calibrated_pareto_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_regime_calibrated_pareto_json(report);
    return 0;
}
