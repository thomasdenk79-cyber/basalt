// src/core/cbo03_dry_calibration_cli.cpp - host-only dry calibration sample
// CSV to canonical snapshot CSV CLI.
//
// Thin offline CPU-only wrapper over build_cbo03_dry_calibration_csv. Reads a
// regular file with its size checked against --max-input-bytes before
// allocation, calls the bounded library with all four explicit limits, and on
// success writes the exact accepted snapshot CSV verbatim to stdout (single
// final LF, no extra LF). No defaults, hidden limits, file output, model, GPU,
// network, runtime hook or measurement. Failures leave stdout empty and emit a
// short token-free diagnostic on stderr.
#include "basalt/core/cbo03_dry_calibration.hpp"
#include "placement_ablation_cli_common.hpp"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <system_error>
#include <utility>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: cbo03_dry_calibration_cli --input FILE --max-input-bytes N "
          "--max-output-bytes N --max-rows N --max-string-bytes N\n"
          "The --input file must be a regular file containing the canonical "
          "cbo03-calibration-samples-csv-v1 LF-only raw sample stream, bounded "
          "before allocation by --max-input-bytes. The deterministic canonical "
          "cbo-stats-snapshot-csv-v1 snapshot CSV is written verbatim to stdout "
          "including its single final LF, bounded by --max-output-bytes. Every "
          "limit is mandatory and explicit; no options are optional and no "
          "defaults exist. Unknown/duplicate/positional options, malformed or "
          "zero limits, unsafe/non-canonical inputs and oversized reads fail "
          "closed with empty stdout.\n";
}

bool read_bounded_regular_file(const std::string& path, size_t max_bytes, std::string& out,
                               std::string& err) {
    if (max_bytes == 0) {
        err = "max bytes must be positive";
        return false;
    }
    std::error_code ec;
    const std::filesystem::file_status status = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::is_regular_file(status)) {
        err = "input must be a regular file";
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
    std::cerr << "cbo03_dry_calibration_cli: " << option << ": " << message << "\n";
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {"--input", "--max-input-bytes", "--max-output-bytes",
                                           "--max-rows", "--max-string-bytes"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo03_dry_calibration_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const std::string& key, std::string& out) -> bool {
        if (!require_option(options, key.c_str(), out)) {
            std::cerr << "cbo03_dry_calibration_cli: missing " << key << "\n";
            print_usage(std::cerr);
            return false;
        }
        return true;
    };

    std::string input_path;
    if (!require("--input", input_path)) return 2;

    size_t max_input_bytes = 0;
    size_t max_output_bytes = 0;
    size_t max_rows = 0;
    size_t max_string_bytes = 0;
    struct LimitOption {
        const char* name;
        size_t* value;
    };
    const LimitOption limits[] = {
        {"--max-input-bytes", &max_input_bytes},
        {"--max-output-bytes", &max_output_bytes},
        {"--max-rows", &max_rows},
        {"--max-string-bytes", &max_string_bytes}};
    for (const LimitOption& limit : limits) {
        std::string text;
        if (!require(limit.name, text)) return 2;
        if (!parse_size(text, *limit.value) || *limit.value == 0) {
            std::cerr << "cbo03_dry_calibration_cli: malformed " << limit.name << "\n";
            print_usage(std::cerr);
            return 2;
        }
    }

    std::string input_text;
    if (!read_bounded_regular_file(input_path, max_input_bytes, input_text, err)) {
        return fail_option("--input", err);
    }
    const Cbo03CalibrationLimits calibration_limits{max_input_bytes, max_output_bytes, max_rows,
                                                    max_string_bytes};
    std::string out_csv;
    if (!build_cbo03_dry_calibration_csv(input_text, calibration_limits, out_csv, err)) {
        return fail_option("build", err);
    }
    std::cout.write(out_csv.data(), static_cast<std::streamsize>(out_csv.size()));
    return 0;
}
