// src/core/cbo07_regime_table_cli.cpp - reproducible CBO-07 C1-C8 regime table CLI.
//
// Reads eight canonical `cbo-placement-ablation-fit-report-v1` JSON reports (one
// explicit file per C1..C8 concurrency regime), one explicit baseline candidate
// index per regime and prints the deterministic canonical regime table JSON with
// the train-only Pareto frontier. Offline CPU only; no model, GPU or hardware
// measurement. Every option is explicit; strict parsing rejects unknown flags,
// non-decimal indices, non-canonical or tampered reports and unbounded reads.
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "placement_ablation_cli_common.hpp"

#include <array>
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
    os << "usage: cbo07_regime_table --max-report-bytes N "
          "--fit-c1 FILE ... --fit-c8 FILE --baseline-c1 N ... --baseline-c8 N\n"
          "Each --fit-cN file must be the exact canonical output of "
          "cbo_placement_ablation_fit (cbo-placement-ablation-fit-report-v1). "
          "Each --baseline-cN selects the explicit baseline candidate index in that "
          "fit; fits must share objective, catalog size, replay config and identity. "
          "No options are optional and no defaults exist; unknown/duplicate/positional "
          "options and non-canonical or malformed reports are rejected.\n";
}

bool read_bounded_file(const std::string& path, size_t max_bytes, std::string& out,
                       std::string& err) {
    if (max_bytes == 0) {
        err = "max report bytes must be positive";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "cannot open fit report file";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        err = "cannot determine fit report file size";
        return false;
    }
    if (static_cast<uint64_t>(size) > static_cast<uint64_t>(max_bytes)) {
        err = "fit report file exceeds max-report-bytes";
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(size), '\0');
    if (size > 0 && !file.read(&out[0], static_cast<std::streamsize>(size))) {
        err = "cannot read fit report file";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::set<std::string> allowed = {"--max-report-bytes"};
    for (const char* name : kRegimeNames) {
        allowed.insert(std::string("--fit-") + name);
        allowed.insert(std::string("--baseline-") + name);
    }
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_regime_table: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "cbo07_regime_table: missing " << key << "\n";
            return false;
        }
        return true;
    };

    std::string max_report_text;
    if (!require("--max-report-bytes", max_report_text)) return 2;
    size_t max_report_bytes = 0;
    if (!parse_size(max_report_text, max_report_bytes) || max_report_bytes == 0) {
        std::cerr << "cbo07_regime_table: malformed --max-report-bytes\n";
        return 2;
    }

    std::array<std::string, 8> fit_paths;
    std::array<size_t, 8> baseline_indices{};
    for (size_t i = 0; i < 8; ++i) {
        const std::string fit_key = std::string("--fit-") + kRegimeNames[i];
        const std::string baseline_key = std::string("--baseline-") + kRegimeNames[i];
        if (!require(fit_key, fit_paths[i])) return 2;
        std::string baseline_text;
        if (!require(baseline_key, baseline_text)) return 2;
        if (!parse_size(baseline_text, baseline_indices[i])) {
            std::cerr << "cbo07_regime_table: malformed " << baseline_key << "\n";
            return 2;
        }
    }

    std::vector<Cbo07RegimeTableEntry> entries;
    entries.reserve(8);
    for (size_t i = 0; i < 8; ++i) {
        std::string raw;
        if (!read_bounded_file(fit_paths[i], max_report_bytes, raw, err)) {
            std::cerr << "cbo07_regime_table: " << kRegimeNames[i] << ": " << err << "\n";
            return 1;
        }
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(i);
        entry.baseline_candidate_index = baseline_indices[i];
        if (!decode_cbo07_placement_ablation_fit_report(raw, entry.fit, err)) {
            std::cerr << "cbo07_regime_table: " << kRegimeNames[i] << ": " << err << "\n";
            return 1;
        }
        entries.push_back(std::move(entry));
    }

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(entries, table, err)) {
        std::cerr << "cbo07_regime_table: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_regime_table_json(table);
    return 0;
}
