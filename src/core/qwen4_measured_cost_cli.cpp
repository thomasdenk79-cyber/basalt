// src/core/qwen4_measured_cost_cli.cpp - reproducible CBO-06 Qwen4 measured-cost
// CLI over one canonical JSON input bundle and the two accepted snapshot CSVs.
//
// Reads the canonical `cbo06-qwen4-measured-cost-input-v1` JSON bundle plus the
// accepted CBO-02 expert and CBO-03 system snapshot CSV files under explicit
// caller-supplied byte/row/string/array limits checked before allocation. It
// decodes the bundle through the bounded strict Stage I1 codec, requires the
// snapshot identity model token to equal the owner model token, imports both
// snapshots through the accepted CSV codecs, calls the accepted measured-cost
// report renderer and prints the deterministic canonical
// `cbo06-qwen4-measured-cost-report-v1` JSON plus one LF. Offline CPU only; no
// model, GPU, hardware, runtime hook, threshold or throughput measurement. Every
// option and codec bound is explicit; strict parsing rejects unknown flags,
// non-decimal limits, non-canonical or tampered inputs and unbounded reads.
#include "basalt/core/qwen4_measured_cost_input.hpp"
#include "basalt/core/qwen4_measured_cost_report.hpp"
#include "basalt/core/stats_snapshot_codec.hpp"
#include "placement_ablation_cli_common.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <utility>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: qwen4_measured_cost_cli --input FILE --stats-csv FILE "
          "--system-csv FILE --max-input-bytes N --max-array-items N "
          "--max-string-bytes N --max-stats-bytes N --max-stats-rows N "
          "--max-system-bytes N --max-system-rows N "
          "--max-snapshot-string-bytes N --max-report-bytes N\n"
          "The --input file must be the exact canonical output of "
          "render_qwen4_measured_cost_input_json "
          "(cbo06-qwen4-measured-cost-input-v1), bounded before allocation by "
          "--max-input-bytes and decoded with explicit --max-array-items and "
          "--max-string-bytes limits. Its snapshot identity model_id must equal "
          "the owner model_id. The --stats-csv and --system-csv files must be "
          "the exact canonical outputs of the accepted CBO-02/CBO-03 snapshot "
          "exporters matching the bundle identity/expectations, bounded before "
          "allocation by --max-stats-bytes/--max-system-bytes and imported with "
          "explicit row and token limits. The deterministic "
          "cbo06-qwen4-measured-cost-report-v1 report is printed on stdout with "
          "one trailing LF, bounded by --max-report-bytes before that LF. No "
          "options are optional and no defaults exist; unknown/duplicate/"
          "positional options and non-canonical or malformed inputs are "
          "rejected.\n";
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

int fail_option(const char* option, const std::string& message) {
    std::cerr << "qwen4_measured_cost_cli: " << option << ": " << message << "\n";
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {
        "--input", "--stats-csv", "--system-csv", "--max-input-bytes",
        "--max-array-items", "--max-string-bytes", "--max-stats-bytes",
        "--max-stats-rows", "--max-system-bytes", "--max-system-rows",
        "--max-snapshot-string-bytes", "--max-report-bytes"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "qwen4_measured_cost_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "qwen4_measured_cost_cli: missing " << key << "\n";
            print_usage(std::cerr);
            return false;
        }
        return true;
    };

    std::string input_path, stats_csv_path, system_csv_path;
    if (!require("--input", input_path)) return 2;
    if (!require("--stats-csv", stats_csv_path)) return 2;
    if (!require("--system-csv", system_csv_path)) return 2;

    struct LimitOption {
        const char* name;
        size_t* value;
    };
    size_t max_input_bytes = 0;
    size_t max_array_items = 0;
    size_t max_string_bytes = 0;
    size_t max_stats_bytes = 0;
    size_t max_stats_rows = 0;
    size_t max_system_bytes = 0;
    size_t max_system_rows = 0;
    size_t max_snapshot_string_bytes = 0;
    size_t max_report_bytes = 0;
    const LimitOption limits[] = {
        {"--max-input-bytes", &max_input_bytes},
        {"--max-array-items", &max_array_items},
        {"--max-string-bytes", &max_string_bytes},
        {"--max-stats-bytes", &max_stats_bytes},
        {"--max-stats-rows", &max_stats_rows},
        {"--max-system-bytes", &max_system_bytes},
        {"--max-system-rows", &max_system_rows},
        {"--max-snapshot-string-bytes", &max_snapshot_string_bytes},
        {"--max-report-bytes", &max_report_bytes}};
    for (const LimitOption& limit : limits) {
        std::string text;
        if (!require(limit.name, text)) return 2;
        if (!parse_size(text, *limit.value) || *limit.value == 0) {
            std::cerr << "qwen4_measured_cost_cli: malformed " << limit.name << "\n";
            print_usage(std::cerr);
            return 2;
        }
    }

    // 1. Bounded read and canonical decode of the input bundle.
    std::string input_text;
    if (!read_bounded_file(input_path, max_input_bytes, input_text, err)) {
        return fail_option("--input", err);
    }
    Qwen4MeasuredCostInputBundle bundle;
    const Qwen4MeasuredCostInputLimits input_limits{max_input_bytes, max_array_items,
                                                    max_string_bytes};
    if (!decode_qwen4_measured_cost_input_json(input_text, input_limits, bundle, err)) {
        return fail_option("--input", err);
    }

    // 2. Single explicit cross-check: snapshot identity model must match owner.
    if (bundle.snapshot_identity.model_id != bundle.owner.model_id) {
        return fail_option("--input", "snapshot model_id does not match owner model_id");
    }

    // 3. Bounded read and accepted import of the expert snapshot CSV.
    std::string stats_text;
    if (!read_bounded_file(stats_csv_path, max_stats_bytes, stats_text, err)) {
        return fail_option("--stats-csv", err);
    }
    SnapshotExpectation stats_expected;
    stats_expected.identity = bundle.snapshot_identity;
    stats_expected.stats_epoch = bundle.stats_expected_epoch;
    stats_expected.placement_generation = bundle.stats_expected_placement_generation;
    const SnapshotCodecConfig stats_codec{max_stats_bytes, max_stats_rows,
                                          max_snapshot_string_bytes};
    ExpertSnapshotImport stats_import;
    if (!import_expert_snapshot_csv(stats_text, stats_expected, stats_codec, stats_import,
                                    err)) {
        return fail_option("--stats-csv", err);
    }

    // 4. Bounded read and accepted import of the system snapshot CSV.
    std::string system_text;
    if (!read_bounded_file(system_csv_path, max_system_bytes, system_text, err)) {
        return fail_option("--system-csv", err);
    }
    SnapshotExpectation system_expected;
    system_expected.identity = bundle.snapshot_identity;
    system_expected.stats_epoch = bundle.system_expected_epoch;
    system_expected.placement_generation = bundle.system_expected_placement_generation;
    const SnapshotCodecConfig system_codec{max_system_bytes, max_system_rows,
                                           max_snapshot_string_bytes};
    SystemSnapshotImport system_import;
    if (!import_system_snapshot_csv(system_text, system_expected, system_codec,
                                    system_import, err)) {
        return fail_option("--system-csv", err);
    }

    // 5. Immutable accepted snapshots and accepted report renderer.
    const StatsSnapshot stats_snapshot(stats_import.generation, stats_import.stats_epoch,
                                       stats_import.overflow_count,
                                       std::move(stats_import.experts),
                                       std::move(stats_import.rounds));
    const SystemStatsSnapshot system_snapshot(
        system_import.generation, system_import.stats_epoch, system_import.overflow_count,
        system_import.topology_hash, system_import.engine_commit,
        std::move(system_import.links), std::move(system_import.kernels));
    std::string report;
    if (!render_qwen4_measured_cost_report_json(bundle.owner, stats_snapshot, system_snapshot,
                                                bundle.config, max_report_bytes, report, err)) {
        return fail_option("report", err);
    }
    std::cout << report << '\n';
    return 0;
}
