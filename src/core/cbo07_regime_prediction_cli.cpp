// src/core/cbo07_regime_prediction_cli.cpp - reproducible CBO-07 raw-plan
// prediction CLI over canonical fit, baseline and raw plan replay inputs.
//
// Reads eight canonical `cbo-placement-ablation-fit-report-v1` JSON reports
// (one explicit file per C1..C8 concurrency regime), one explicit baseline
// candidate index per regime and eight canonical `cbo-trace-cost-plan-replay-v1`
// JSON reports (one per regime). It rebuilds the accepted regime table, decodes
// every raw plan through the bounded strict Stage C1 decoder with explicit
// array/string limits and file-size bounds checked before allocation, calls the
// accepted prediction builder and prints the deterministic canonical
// `cbo07-regime-prediction-v1` JSON. Offline CPU only; no model, GPU, hardware,
// runtime hook, threshold or throughput measurement. Every option and codec
// bound is explicit; strict parsing rejects unknown flags, non-decimal indices,
// non-canonical or tampered reports and unbounded reads.
#include "basalt/core/cbo07_regime_prediction.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_cost_plan_decode.hpp"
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
    os << "usage: cbo07_regime_prediction_cli --max-report-bytes N "
          "--max-plan-bytes N --max-plan-array-items N --max-plan-string-bytes N "
          "--fit-c1 FILE ... --fit-c8 FILE --baseline-c1 N ... --baseline-c8 N "
          "--plan-c1 FILE ... --plan-c8 FILE\n"
          "Each --fit-cN file must be the exact canonical output of "
          "cbo_placement_ablation_fit (cbo-placement-ablation-fit-report-v1), "
          "bounded by --max-report-bytes. Each --baseline-cN selects the explicit "
          "baseline candidate index in that fit; fits must share objective, catalog "
          "size, replay config and identity. Each --plan-cN file must be the exact "
          "canonical output of render_trace_cost_plan_replay_json "
          "(cbo-trace-cost-plan-replay-v1), bounded before allocation by "
          "--max-plan-bytes and decoded with explicit --max-plan-array-items and "
          "--max-plan-string-bytes limits; plans must match the selected regime-table "
          "trace provenance and share one phase and clock mode. The deterministic "
          "cbo07-regime-prediction-v1 dry diagnostic report is printed on stdout. "
          "No options are optional and no defaults exist; unknown/duplicate/"
          "positional options and non-canonical or malformed inputs are rejected.\n";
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
    std::set<std::string> allowed = {"--max-report-bytes", "--max-plan-bytes",
                                     "--max-plan-array-items",
                                     "--max-plan-string-bytes"};
    for (const char* name : kRegimeNames) {
        allowed.insert(std::string("--fit-") + name);
        allowed.insert(std::string("--baseline-") + name);
        allowed.insert(std::string("--plan-") + name);
    }
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_regime_prediction_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "cbo07_regime_prediction_cli: missing " << key << "\n";
            return false;
        }
        return true;
    };

    std::string max_report_text, max_plan_text, max_plan_array_text,
        max_plan_string_text;
    if (!require("--max-report-bytes", max_report_text)) return 2;
    if (!require("--max-plan-bytes", max_plan_text)) return 2;
    if (!require("--max-plan-array-items", max_plan_array_text)) return 2;
    if (!require("--max-plan-string-bytes", max_plan_string_text)) return 2;
    size_t max_report_bytes = 0, max_plan_bytes = 0, max_plan_array_items = 0,
           max_plan_string_bytes = 0;
    if (!parse_size(max_report_text, max_report_bytes) || max_report_bytes == 0) {
        std::cerr << "cbo07_regime_prediction_cli: malformed "
                     "--max-report-bytes\n";
        return 2;
    }
    if (!parse_size(max_plan_text, max_plan_bytes) || max_plan_bytes == 0) {
        std::cerr << "cbo07_regime_prediction_cli: malformed --max-plan-bytes\n";
        return 2;
    }
    if (!parse_size(max_plan_array_text, max_plan_array_items) ||
        max_plan_array_items == 0) {
        std::cerr << "cbo07_regime_prediction_cli: malformed "
                     "--max-plan-array-items\n";
        return 2;
    }
    if (!parse_size(max_plan_string_text, max_plan_string_bytes) ||
        max_plan_string_bytes == 0) {
        std::cerr << "cbo07_regime_prediction_cli: malformed "
                     "--max-plan-string-bytes\n";
        return 2;
    }

    std::array<std::string, 8> fit_paths;
    std::array<std::string, 8> plan_paths;
    std::array<size_t, 8> baseline_indices{};
    for (size_t i = 0; i < 8; ++i) {
        const std::string fit_key = std::string("--fit-") + kRegimeNames[i];
        const std::string baseline_key = std::string("--baseline-") + kRegimeNames[i];
        const std::string plan_key = std::string("--plan-") + kRegimeNames[i];
        if (!require(fit_key, fit_paths[i])) return 2;
        std::string baseline_text;
        if (!require(baseline_key, baseline_text)) return 2;
        if (!parse_size(baseline_text, baseline_indices[i])) {
            std::cerr << "cbo07_regime_prediction_cli: malformed " << baseline_key
                      << "\n";
            return 2;
        }
        if (!require(plan_key, plan_paths[i])) return 2;
    }

    std::vector<Cbo07RegimeTableEntry> table_entries;
    table_entries.reserve(8);
    for (size_t i = 0; i < 8; ++i) {
        std::string raw_fit;
        if (!read_bounded_file(fit_paths[i], max_report_bytes, raw_fit, err)) {
            std::cerr << "cbo07_regime_prediction_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(i);
        entry.baseline_candidate_index = baseline_indices[i];
        if (!decode_cbo07_placement_ablation_fit_report(raw_fit, entry.fit, err)) {
            std::cerr << "cbo07_regime_prediction_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }
        table_entries.push_back(std::move(entry));
    }

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(table_entries, table, err)) {
        std::cerr << "cbo07_regime_prediction_cli: " << err << "\n";
        return 1;
    }

    const TraceCostPlanDecodeLimits plan_limits{max_plan_bytes, max_plan_array_items,
                                                max_plan_string_bytes};
    std::vector<Cbo07RegimePredictionEntry> prediction_entries;
    prediction_entries.reserve(8);
    for (size_t i = 0; i < 8; ++i) {
        std::string raw_plan;
        if (!read_bounded_file(plan_paths[i], max_plan_bytes, raw_plan, err)) {
            std::cerr << "cbo07_regime_prediction_cli: " << kRegimeNames[i]
                      << " plan: " << err << "\n";
            return 1;
        }
        Cbo07RegimePredictionEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(i);
        if (!decode_trace_cost_plan_replay_report(raw_plan, plan_limits, entry.plan,
                                                  err)) {
            std::cerr << "cbo07_regime_prediction_cli: " << kRegimeNames[i]
                      << " plan: " << err << "\n";
            return 1;
        }
        prediction_entries.push_back(std::move(entry));
    }

    Cbo07RegimePredictionReport report;
    if (!build_cbo07_regime_prediction(table, prediction_entries, report, err)) {
        std::cerr << "cbo07_regime_prediction_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_regime_prediction_json(report);
    return 0;
}
