// src/core/placement_ablation_cli.cpp - reproducible CBO-07 offline ablation CLI.
//
// Reads a cbo-trace-events-csv-v1 trace (or builds an explicitly synthetic fixture)
// plus an explicit caller catalog and policy configuration, runs the deterministic
// causal placement ablation replay, and prints the canonical JSON report. Offline
// CPU only; no model, GPU or hardware measurement. Every replay, catalog and policy
// value is required on the command line; options are strict (no unknown flags, no
// hidden defaults, no fixture-mode identity flags). Fixture mode fixes identity,
// stats_epoch=1, placement_generation=1 and source=synthetic-<fixture>.
#include "basalt/core/placement_ablation.hpp"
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
    os << "usage: cbo_placement_ablation (--trace FILE --model-id ID --pack-sha256 SHA "
          "--engine-commit SHA --topology-hash HASH --run-id ID --stats-epoch N "
          "--placement-generation N | --fixture NAME) --split TRAIN,VALIDATION,HOLDOUT "
          "--seed N --max-rounds N --max-events N --max-string-bytes N "
          "--max-bytes N --max-rows N --catalog FILE --policy POLICY "
          "--capacity-bytes N --ageing rounds|active_time|combined "
          "--time-fast-half-life-ns N --time-slow-half-life-ns N "
          "--round-fast-half-life N --round-slow-half-life N "
          "--time-fast-weight X --time-slow-weight X --rounds-fast-weight X "
          "--rounds-slow-weight X\n"
          "fixtures: high_locality low_locality burst_idle all_phases_tiers\n"
          "catalog CSV header: layer_id,expert_id,alloc_bytes,static_priority\n"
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
        "--max-rows", "--catalog", "--policy", "--capacity-bytes", "--ageing",
        "--time-fast-half-life-ns", "--time-slow-half-life-ns", "--round-fast-half-life",
        "--round-slow-half-life", "--time-fast-weight", "--time-slow-weight",
        "--rounds-fast-weight", "--rounds-slow-weight"};
    ParsedOptions options;
    bool help = false;
    std::string err;
    if (!parse_strict_options(argc, argv, allowed, options, help, err)) {
        std::cerr << "cbo_placement_ablation: " << err << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (help) {
        print_usage(std::cout);
        return 0;
    }

    auto require = [&](const char* key, std::string& out) -> bool {
        if (!require_option(options, key, out)) {
            std::cerr << "cbo_placement_ablation: missing " << key << "\n";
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
        std::cerr << "cbo_placement_ablation: malformed numeric replay option\n";
        return 2;
    }
    TraceCodecConfig codec_config;
    if (!parse_size(max_bytes_text, codec_config.max_bytes) ||
        !parse_size(max_rows_text, codec_config.max_rows) ||
        !parse_size(max_string_text, codec_config.max_string_bytes)) {
        std::cerr << "cbo_placement_ablation: malformed numeric codec option\n";
        return 2;
    }

    std::string catalog_path, policy_text, capacity_text, ageing_text;
    std::string time_fast_hl_text, time_slow_hl_text, round_fast_hl_text, round_slow_hl_text;
    std::string time_fast_w_text, time_slow_w_text, rounds_fast_w_text, rounds_slow_w_text;
    if (!require("--catalog", catalog_path) || !require("--policy", policy_text) ||
        !require("--capacity-bytes", capacity_text) || !require("--ageing", ageing_text) ||
        !require("--time-fast-half-life-ns", time_fast_hl_text) ||
        !require("--time-slow-half-life-ns", time_slow_hl_text) ||
        !require("--round-fast-half-life", round_fast_hl_text) ||
        !require("--round-slow-half-life", round_slow_hl_text) ||
        !require("--time-fast-weight", time_fast_w_text) ||
        !require("--time-slow-weight", time_slow_w_text) ||
        !require("--rounds-fast-weight", rounds_fast_w_text) ||
        !require("--rounds-slow-weight", rounds_slow_w_text)) {
        return 2;
    }

    AblationPolicyConfig policy;
    if (!parse_policy(policy_text, policy.policy) ||
        !parse_u64(capacity_text, policy.capacity_bytes) ||
        !parse_ageing(ageing_text, policy.ageing) ||
        !parse_u64(time_fast_hl_text, policy.time_fast_half_life_ns) ||
        !parse_u64(time_slow_hl_text, policy.time_slow_half_life_ns) ||
        !parse_u64(round_fast_hl_text, policy.round_fast_half_life) ||
        !parse_u64(round_slow_hl_text, policy.round_slow_half_life) ||
        !parse_decimal_nonneg(time_fast_w_text, policy.time_fast_weight) ||
        !parse_decimal_nonneg(time_slow_w_text, policy.time_slow_weight) ||
        !parse_decimal_nonneg(rounds_fast_w_text, policy.rounds_fast_weight) ||
        !parse_decimal_nonneg(rounds_slow_w_text, policy.rounds_slow_weight)) {
        std::cerr << "cbo_placement_ablation: malformed policy option\n";
        return 2;
    }

    LoadedTrace loaded;
    int load_rc = 2;
    if (!load_trace_or_fixture(options, replay_config, codec_config, loaded, load_rc, err)) {
        std::cerr << "cbo_placement_ablation: " << err << "\n";
        return load_rc;
    }

    std::vector<AblationExpertSpec> catalog;
    if (!read_catalog(catalog_path, replay_config.max_string_bytes, catalog, err)) {
        std::cerr << "cbo_placement_ablation: " << err << "\n";
        return 1;
    }

    AblationReplayRequest request;
    request.replay = replay_config;
    request.policy = policy;
    request.catalog = std::move(catalog);
    AblationReplayReport report;
    if (!replay_placement_ablation(loaded.log, loaded.expected, request, loaded.source_label,
                                   loaded.synthetic_fixture, report, err)) {
        std::cerr << "cbo_placement_ablation: " << err << "\n";
        return 1;
    }
    std::cout << render_placement_ablation_json(report);
    return 0;
}
