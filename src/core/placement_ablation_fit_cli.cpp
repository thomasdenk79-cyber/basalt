// src/core/placement_ablation_fit_cli.cpp - reproducible CBO-07 train-only fit CLI.
//
// Reads a cbo-trace-events-csv-v1 trace (or an explicitly synthetic fixture), an
// explicit caller catalog and candidate CSV, evaluates every candidate fail-closed
// with the deterministic causal placement ablation replay, selects one using ONLY
// the train segment objective and prints the canonical JSON fit report with the
// untouched validation/holdout reports retained. Offline CPU only; no model, GPU or
// hardware measurement. Every option/candidate value is explicit; strict parsing
// rejects unknown flags, non-decimal weights and fixture-mode identity flags.
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_event_codec.hpp"
#include "basalt/core/trace_replay_fixture.hpp"
#include "placement_ablation_cli_common.hpp"

#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;
using namespace basalt::core::placement_cli;

void print_usage(std::ostream& os) {
    os << "usage: cbo_placement_ablation_fit (--trace FILE --model-id ID --pack-sha256 SHA "
          "--engine-commit SHA --topology-hash HASH --run-id ID --stats-epoch N "
          "--placement-generation N | --fixture NAME) --split TRAIN,VALIDATION,HOLDOUT "
          "--seed N --max-rounds N --max-events N --max-string-bytes N "
          "--max-bytes N --max-rows N --catalog FILE --candidates FILE "
          "--objective minimize_source_load_bytes|maximize_lookup_hit_ratio|"
          "maximize_byte_hit_ratio\n"
          "fixtures: high_locality low_locality burst_idle all_phases_tiers\n"
          "catalog CSV header: layer_id,expert_id,alloc_bytes,static_priority\n"
          "candidates CSV header: candidate_id,policy,capacity_bytes,ageing,"
          "time_fast_half_life_ns,time_slow_half_life_ns,round_fast_half_life,"
          "round_slow_half_life,time_fast_weight,time_slow_weight,rounds_fast_weight,"
          "rounds_slow_weight\n"
          "fixture mode fixes stats_epoch=1, placement_generation=1, "
          "identity=model-hash-synthetic/pack-sha-synthetic/engine-synthetic-1/"
          "topo-synthetic-1/run-synthetic-<seed>, source=synthetic-<fixture>; "
          "trace-only identity flags are rejected in fixture mode\n"
          "unknown/duplicate/positional options and non-decimal/signed/hex/whitespace "
          "weights are rejected\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::set<std::string> allowed = {
        "--trace", "--model-id", "--pack-sha256", "--engine-commit", "--topology-hash",
        "--run-id", "--stats-epoch", "--placement-generation", "--fixture", "--split",
        "--seed", "--max-rounds", "--max-events", "--max-string-bytes", "--max-bytes",
        "--max-rows", "--catalog", "--candidates", "--objective"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo_placement_ablation_fit: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const char* key, std::string& out) -> bool {
        if (!require_option(options, key, out)) {
            std::cerr << "cbo_placement_ablation_fit: missing " << key << "\n";
            return false;
        }
        return true;
    };

    std::string split_text, seed_text, max_rounds_text, max_events_text, max_string_text;
    std::string max_bytes_text, max_rows_text;
    if (!require("--split", split_text) || !require("--seed", seed_text) ||
        !require("--max-rounds", max_rounds_text) || !require("--max-events", max_events_text) ||
        !require("--max-string-bytes", max_string_text) || !require("--max-bytes", max_bytes_text) ||
        !require("--max-rows", max_rows_text)) {
        return 2;
    }

    ReplayConfig replay_config;
    if (!parse_split(split_text, replay_config.split) ||
        !parse_u64(seed_text, replay_config.seed) ||
        !parse_size(max_rounds_text, replay_config.max_rounds) ||
        !parse_size(max_events_text, replay_config.max_events) ||
        !parse_size(max_string_text, replay_config.max_string_bytes)) {
        std::cerr << "cbo_placement_ablation_fit: malformed numeric replay option\n";
        return 2;
    }
    TraceCodecConfig codec_config;
    if (!parse_size(max_bytes_text, codec_config.max_bytes) ||
        !parse_size(max_rows_text, codec_config.max_rows) ||
        !parse_size(max_string_text, codec_config.max_string_bytes)) {
        std::cerr << "cbo_placement_ablation_fit: malformed numeric codec option\n";
        return 2;
    }

    std::string catalog_path, candidates_path, objective_text;
    if (!require("--catalog", catalog_path) ||
        !require("--candidates", candidates_path) ||
        !require("--objective", objective_text)) {
        return 2;
    }
    AblationSelectionObjective objective = AblationSelectionObjective::minimize_source_load_bytes;
    if (!parse_objective(objective_text, objective)) {
        std::cerr << "cbo_placement_ablation_fit: malformed objective option\n";
        return 2;
    }

    LoadedTrace loaded;
    int load_rc = 2;
    if (!load_trace_or_fixture(options, replay_config, codec_config, loaded, load_rc, err)) {
        std::cerr << "cbo_placement_ablation_fit: " << err << "\n";
        return load_rc;
    }

    std::vector<AblationExpertSpec> catalog;
    if (!read_catalog(catalog_path, replay_config.max_string_bytes, catalog, err)) {
        std::cerr << "cbo_placement_ablation_fit: " << err << "\n";
        return 1;
    }
    std::vector<AblationCandidateSpec> candidates;
    if (!read_candidates(candidates_path, replay_config.max_string_bytes, candidates, err)) {
        std::cerr << "cbo_placement_ablation_fit: " << err << "\n";
        return 1;
    }

    AblationFitRequest request;
    request.replay = replay_config;
    request.objective = objective;
    request.catalog = std::move(catalog);
    request.candidates = std::move(candidates);
    AblationFitReport report;
    if (!fit_placement_ablation(loaded.log, loaded.expected, request, loaded.source_label,
                                loaded.synthetic_fixture, report, err)) {
        std::cerr << "cbo_placement_ablation_fit: " << err << "\n";
        return 1;
    }
    std::cout << render_placement_ablation_fit_json(report);
    return 0;
}
