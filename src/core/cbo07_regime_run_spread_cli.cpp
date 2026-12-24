// src/core/cbo07_regime_run_spread_cli.cpp - reproducible CBO-07 C1-C8 replicated
// run_summary throughput spread report CLI.
//
// Reads eight canonical `cbo-placement-ablation-fit-report-v1` JSON reports (one
// explicit file per C1..C8 concurrency regime), one explicit baseline candidate
// index per regime and N>=2 explicit complete replicate sets of canonical
// `run_summary` CSV records (`--summary-cK-rR FILE`), then prints the deterministic
// canonical spread report JSON (`cbo07-regime-run-spread-v1`). Offline CPU only;
// no model, GPU, hardware or throughput measurement is performed here. Every
// option and codec bound is explicit; strict parsing rejects unknown flags,
// non-decimal indices/counts, non-canonical or tampered reports, missing/extra
// replicate files and unbounded reads.
#include "basalt/core/cbo07_regime_run_spread.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/run_summary_codec.hpp"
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
constexpr size_t kMaxReplicateBound = 4096;

void print_usage(std::ostream& os) {
    os << "usage: cbo07_regime_run_spread_cli --max-report-bytes N "
          "--max-summary-bytes N --max-summary-string-bytes N --max-replicates N "
          "--replicates N --fit-c1 FILE ... --fit-c8 FILE --baseline-c1 N ... "
          "--baseline-c8 N --summary-c1-r1 FILE ... --summary-c8-r1 FILE ... "
          "--summary-c1-rN FILE ... --summary-c8-rN FILE\n"
          "Each --fit-cN file must be the exact canonical output of "
          "cbo_placement_ablation_fit (cbo-placement-ablation-fit-report-v1). "
          "Each --summary-cN-rR file must be one canonical run_summary CSV line "
          "exported by export_run_summary_csv. --replicates N (2..--max-replicates, "
          "with --max-replicates <= 4096 safety bound) selects N complete replicate "
          "sets; every --summary-cN-rR option for 1..N and c1..c8 is required and no "
          "other summary options are accepted. All replicate sets must share one "
          "build/model/topology/flags/workload/seed/quality-gate identity. No "
          "options are optional and no defaults exist; unknown/duplicate/positional "
          "options and non-canonical or malformed inputs are rejected.\n";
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

bool prescan_value(int argc, char** argv, const char* key, std::string& out) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == key) {
            if (i + 1 >= argc) return false;
            out = argv[i + 1];
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        const std::string only = argv[1];
        if (only == "--help" || only == "-h") {
            print_usage(std::cout);
            return 0;
        }
    }

    std::string replicates_text, max_replicates_text;
    if (!prescan_value(argc, argv, "--replicates", replicates_text) ||
        !prescan_value(argc, argv, "--max-replicates", max_replicates_text)) {
        std::cerr << "cbo07_regime_run_spread_cli: missing --replicates or "
                     "--max-replicates\n";
        print_usage(std::cerr);
        return 2;
    }
    size_t replicates = 0, max_replicates = 0;
    if (!parse_size(replicates_text, replicates) || replicates < 2) {
        std::cerr << "cbo07_regime_run_spread_cli: malformed --replicates (requires >=2)\n";
        return 2;
    }
    if (!parse_size(max_replicates_text, max_replicates) || max_replicates < 2 ||
        max_replicates > kMaxReplicateBound) {
        std::cerr << "cbo07_regime_run_spread_cli: malformed --max-replicates "
                     "(requires 2..4096)\n";
        return 2;
    }
    if (replicates > max_replicates) {
        std::cerr << "cbo07_regime_run_spread_cli: --replicates exceeds "
                     "--max-replicates\n";
        return 2;
    }

    std::set<std::string> allowed = {
        "--max-report-bytes", "--max-summary-bytes", "--max-summary-string-bytes",
        "--max-replicates", "--replicates"};
    for (const char* name : kRegimeNames) {
        allowed.insert(std::string("--fit-") + name);
        allowed.insert(std::string("--baseline-") + name);
    }
    for (size_t r = 1; r <= replicates; ++r) {
        for (const char* name : kRegimeNames) {
            allowed.insert(std::string("--summary-") + name + "-r" +
                           std::to_string(r));
        }
    }
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo07_regime_run_spread_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "cbo07_regime_run_spread_cli: missing " << key << "\n";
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
        std::cerr << "cbo07_regime_run_spread_cli: malformed --max-report-bytes\n";
        return 2;
    }
    if (!parse_size(max_summary_text, max_summary_bytes) || max_summary_bytes == 0) {
        std::cerr << "cbo07_regime_run_spread_cli: malformed --max-summary-bytes\n";
        return 2;
    }
    if (!parse_size(max_summary_string_text, max_summary_string_bytes) ||
        max_summary_string_bytes == 0) {
        std::cerr << "cbo07_regime_run_spread_cli: malformed "
                     "--max-summary-string-bytes\n";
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
            std::cerr << "cbo07_regime_run_spread_cli: malformed " << baseline_key
                      << "\n";
            return 2;
        }
    }

    std::vector<Cbo07RegimeTableEntry> entries;
    entries.reserve(8);
    for (size_t i = 0; i < 8; ++i) {
        std::string raw_fit;
        if (!read_bounded_file(fit_paths[i], max_report_bytes, raw_fit, err)) {
            std::cerr << "cbo07_regime_run_spread_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(i);
        entry.baseline_candidate_index = baseline_indices[i];
        if (!decode_cbo07_placement_ablation_fit_report(raw_fit, entry.fit, err)) {
            std::cerr << "cbo07_regime_run_spread_cli: " << kRegimeNames[i]
                      << " fit: " << err << "\n";
            return 1;
        }
        entries.push_back(std::move(entry));
    }

    const RunSummaryCodecConfig summary_config{max_summary_bytes,
                                               max_summary_string_bytes};
    std::vector<std::vector<RunSummary>> replicate_sets(replicates);
    for (size_t r = 1; r <= replicates; ++r) {
        replicate_sets[r - 1].reserve(8);
        for (size_t i = 0; i < 8; ++i) {
            const std::string summary_key = std::string("--summary-") +
                                            kRegimeNames[i] + "-r" +
                                            std::to_string(r);
            std::string summary_path;
            if (!require(summary_key, summary_path)) return 2;
            std::string raw_summary;
            if (!read_bounded_file(summary_path, max_summary_bytes, raw_summary, err)) {
                std::cerr << "cbo07_regime_run_spread_cli: " << kRegimeNames[i]
                          << " r" << r << " summary: " << err << "\n";
                return 1;
            }
            const Cbo07RegimeTableEntry& entry = entries[i];
            const RunSummaryExpectation expectation{
                entry.fit.identity.run_id, entry.fit.identity.engine_commit,
                entry.fit.identity.model_id, entry.fit.identity.topology_hash};
            RunSummary summary;
            if (!import_run_summary_csv(raw_summary, expectation, summary_config,
                                        summary, err)) {
                std::cerr << "cbo07_regime_run_spread_cli: " << kRegimeNames[i]
                          << " r" << r << " summary: " << err << "\n";
                return 1;
            }
            replicate_sets[r - 1].push_back(std::move(summary));
        }
    }

    Cbo07RunSpreadReport report;
    if (!build_cbo07_regime_run_spread(entries, replicate_sets, report, err)) {
        std::cerr << "cbo07_regime_run_spread_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo07_regime_run_spread_json(report);
    return 0;
}
