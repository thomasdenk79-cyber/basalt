// src/core/cbo06_replay_fit_cli.cpp - reproducible CBO-06 replay-fitted plan
// selection CLI.
//
// Reads one canonical `cbo-placement-ablation-fit-report-v1` JSON document,
// strict-decodes it, wires the selected train-only ablation candidate onto
// caller-supplied planner infrastructure via the accepted fail-closed wiring
// helper and prints deterministic canonical `cbo06-replay-fitted-plan-v1` JSON
// (replay-fitted plan selection report). Offline CPU only; no model, GPU, residency
// mutation, runtime hook or hardware throughput measurement. Every option is
// explicit and required; unknown/duplicate/positional options, malformed
// numbers and unbounded reads fail closed.
#include "basalt/core/cbo06_replay_fit_report.hpp"
#include "basalt/core/cbo06_replay_fit_wiring.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "placement_ablation_cli_common.hpp"

#include <fstream>
#include <iostream>
#include <set>
#include <string>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: cbo06_replay_fit_cli --max-report-bytes N --fit FILE "
          "--shortlist-limit N --max-admissions N --max-migration-bytes N "
          "--admit-hysteresis-ns D --evict-hysteresis-ns D --link-pressure 0|1\n"
          "The --fit file must be the exact canonical output of "
          "cbo_placement_ablation_fit (cbo-placement-ablation-fit-report-v1). "
          "Policy, capacity_bytes and the four heat weights come from the fit's "
          "selected candidate; the explicit infrastructure flags supply the "
          "remaining mandatory planner parameters. --link-pressure accepts only 0 "
          "or 1. No options are optional and no defaults exist; unknown/duplicate/"
          "positional options and non-canonical or malformed inputs are rejected.\n";
}

bool read_bounded_file(const std::string& path, size_t max_bytes, std::string& out,
                       std::string& err) {
    if (max_bytes == 0) {
        err = "max-report-bytes must be positive";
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

bool parse_link_pressure(std::string_view text, bool& out) {
    if (text == "0") {
        out = false;
        return true;
    }
    if (text == "1") {
        out = true;
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {
        "--max-report-bytes", "--fit", "--shortlist-limit", "--max-admissions",
        "--max-migration-bytes", "--admit-hysteresis-ns", "--evict-hysteresis-ns",
        "--link-pressure"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo06_replay_fit_cli: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const char* key, std::string& out) -> bool {
        if (!require_option(options, key, out)) {
            std::cerr << "cbo06_replay_fit_cli: missing " << key << "\n";
            return false;
        }
        return true;
    };

    std::string max_report_text, fit_path, shortlist_text, max_admissions_text;
    std::string max_migration_text, admit_hysteresis_text, evict_hysteresis_text;
    std::string link_pressure_text;
    if (!require("--max-report-bytes", max_report_text)) return 2;
    if (!require("--fit", fit_path)) return 2;
    if (!require("--shortlist-limit", shortlist_text)) return 2;
    if (!require("--max-admissions", max_admissions_text)) return 2;
    if (!require("--max-migration-bytes", max_migration_text)) return 2;
    if (!require("--admit-hysteresis-ns", admit_hysteresis_text)) return 2;
    if (!require("--evict-hysteresis-ns", evict_hysteresis_text)) return 2;
    if (!require("--link-pressure", link_pressure_text)) return 2;

    size_t max_report_bytes = 0;
    if (!parse_size(max_report_text, max_report_bytes) || max_report_bytes == 0) {
        std::cerr << "cbo06_replay_fit_cli: malformed --max-report-bytes\n";
        return 2;
    }

    ExpertPlanConfig infrastructure;
    if (!parse_size(shortlist_text, infrastructure.shortlist_limit)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --shortlist-limit\n";
        return 2;
    }
    if (!parse_u64(max_admissions_text, infrastructure.max_admissions)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --max-admissions\n";
        return 2;
    }
    if (!parse_u64(max_migration_text, infrastructure.max_migration_bytes)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --max-migration-bytes\n";
        return 2;
    }
    if (!parse_decimal_nonneg(admit_hysteresis_text,
                              infrastructure.admit_hysteresis_ns)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --admit-hysteresis-ns\n";
        return 2;
    }
    if (!parse_decimal_nonneg(evict_hysteresis_text,
                              infrastructure.evict_hysteresis_ns)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --evict-hysteresis-ns\n";
        return 2;
    }
    if (!parse_link_pressure(link_pressure_text, infrastructure.link_pressure)) {
        std::cerr << "cbo06_replay_fit_cli: malformed --link-pressure (expected 0 or 1)\n";
        return 2;
    }

    std::string raw;
    if (!read_bounded_file(fit_path, max_report_bytes, raw, err)) {
        std::cerr << "cbo06_replay_fit_cli: " << err << "\n";
        return 1;
    }
    AblationFitReport fit;
    if (!decode_cbo07_placement_ablation_fit_report(raw, fit, err)) {
        std::cerr << "cbo06_replay_fit_cli: " << err << "\n";
        return 1;
    }
    ReplayFittedPlanSelection selection;
    if (!wire_selected_ablation_fit_to_plan_config(fit, infrastructure, selection,
                                                   err)) {
        std::cerr << "cbo06_replay_fit_cli: " << err << "\n";
        return 1;
    }
    std::cout << render_cbo06_replay_fit_selection_json(selection);
    return 0;
}
