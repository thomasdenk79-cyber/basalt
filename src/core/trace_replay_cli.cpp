// src/core/trace_replay_cli.cpp - reproducible CBO-04 offline trace replay CLI.
//
// Reads a cbo-trace-events-csv-v1 trace (or builds an explicitly synthetic fixture),
// validates it through the codec, runs the deterministic replay core, and prints the
// canonical JSON report. Offline CPU only; no model, GPU or hardware measurement.
#include "basalt/core/trace_event_codec.hpp"
#include "basalt/core/trace_replay.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <string_view>

namespace {

using namespace basalt::core;

void print_usage(std::ostream& os) {
    os << "usage: cbo_trace_replay (--trace FILE --model-id ID --pack-sha256 SHA "
          "--engine-commit SHA --topology-hash HASH --run-id ID --stats-epoch N "
          "--placement-generation N | --fixture NAME) --split TRAIN,VALIDATION,HOLDOUT "
          "--seed N --max-rounds N --max-events N --max-string-bytes N "
          "--max-bytes N --max-rows N\n"
          "fixtures: high_locality low_locality burst_idle all_phases_tiers\n";
}

bool parse_u64(std::string_view text, uint64_t& out) {
    if (text.empty()) return false;
    if (text.size() > 1 && text.front() == '0') return false;
    if (text.front() == '+' || text.front() == '-') return false;
    uint64_t value = 0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc() || result.ptr != last) return false;
    out = value;
    return true;
}

bool parse_size(std::string_view text, size_t& out) {
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    out = static_cast<size_t>(value);
    return true;
}

bool parse_u32(std::string_view text, uint32_t& out) {
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > 0xffffffffULL) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

bool parse_split(std::string_view text, ReplaySplitPercent& split) {
    const size_t first = text.find(',');
    if (first == std::string_view::npos) return false;
    const size_t second = text.find(',', first + 1);
    if (second == std::string_view::npos) return false;
    if (text.find(',', second + 1) != std::string_view::npos) return false;
    return parse_u32(text.substr(0, first), split.train) &&
           parse_u32(text.substr(first + 1, second - first - 1), split.validation) &&
           parse_u32(text.substr(second + 1), split.holdout);
}

bool read_trace_file(const std::string& path, size_t max_bytes, std::string& out,
                     std::string& err) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "cannot open trace file";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        err = "cannot determine trace file size";
        return false;
    }
    if (static_cast<uint64_t>(size) > static_cast<uint64_t>(max_bytes)) {
        err = "trace file exceeds max_bytes";
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.assign(static_cast<size_t>(size), '\0');
    if (size > 0 && !file.read(&out[0], static_cast<std::streamsize>(size))) {
        err = "cannot read trace file";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            print_usage(std::cout);
            return 0;
        }
        if (key.size() < 3 || key.compare(0, 2, "--") != 0 || i + 1 >= argc) {
            std::cerr << "cbo_trace_replay: invalid argument\n";
            print_usage(std::cerr);
            return 2;
        }
        if (args.count(key) != 0) {
            std::cerr << "cbo_trace_replay: duplicate argument " << key << "\n";
            return 2;
        }
        args[key] = argv[++i];
    }

    auto require = [&](const char* key, std::string& out) -> bool {
        const auto found = args.find(key);
        if (found == args.end() || found->second.empty()) {
            std::cerr << "cbo_trace_replay: missing " << key << "\n";
            return false;
        }
        out = found->second;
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
        std::cerr << "cbo_trace_replay: malformed numeric replay option\n";
        return 2;
    }
    TraceCodecConfig codec_config;
    if (!parse_size(max_bytes_text, codec_config.max_bytes) ||
        !parse_size(max_rows_text, codec_config.max_rows) ||
        !parse_size(max_string_text, codec_config.max_string_bytes)) {
        std::cerr << "cbo_trace_replay: malformed numeric codec option\n";
        return 2;
    }

    const bool trace_mode = args.count("--trace") != 0;
    const bool fixture_mode = args.count("--fixture") != 0;
    if (trace_mode == fixture_mode) {
        std::cerr << "cbo_trace_replay: pass exactly one of --trace or --fixture\n";
        return 2;
    }

    std::string err;
    TraceLog log;
    TraceExpectation expected;
    std::string source_label;
    bool synthetic_fixture = false;

    if (fixture_mode) {
        std::string fixture_name;
        if (!require("--fixture", fixture_name)) return 2;
        SyntheticTraceScenario scenario = SyntheticTraceScenario::high_locality;
        if (!synthetic_trace_scenario_from_name(fixture_name, scenario)) {
            std::cerr << "cbo_trace_replay: unknown fixture " << fixture_name << "\n";
            return 2;
        }
        if (!make_synthetic_trace(scenario, replay_config.seed, log, err)) {
            std::cerr << "cbo_trace_replay: " << err << "\n";
            return 1;
        }
        expected.identity = synthetic_trace_identity(scenario, replay_config.seed);
        expected.stats_epoch = 1;
        expected.placement_generation = 1;
        source_label = std::string("synthetic-") + fixture_name;
        synthetic_fixture = true;
        std::string csv;
        if (!export_trace_events_csv(log, expected.identity, expected.stats_epoch,
                                     expected.placement_generation, codec_config, csv, err)) {
            std::cerr << "cbo_trace_replay: fixture export failed: " << err << "\n";
            return 1;
        }
        TraceLog roundtripped;
        if (!import_trace_events_csv(csv, expected, codec_config, roundtripped, err)) {
            std::cerr << "cbo_trace_replay: fixture import failed: " << err << "\n";
            return 1;
        }
        log = std::move(roundtripped);
    } else {
        std::string trace_path, model_id, pack_sha, engine_commit, topology_hash, run_id;
        std::string stats_epoch_text, placement_generation_text;
        if (!require("--trace", trace_path) || !require("--model-id", model_id) ||
            !require("--pack-sha256", pack_sha) || !require("--engine-commit", engine_commit) ||
            !require("--topology-hash", topology_hash) || !require("--run-id", run_id) ||
            !require("--stats-epoch", stats_epoch_text) ||
            !require("--placement-generation", placement_generation_text)) {
            return 2;
        }
        expected.identity = TraceIdentity{model_id, pack_sha, engine_commit, topology_hash, run_id};
        if (!parse_u64(stats_epoch_text, expected.stats_epoch) ||
            !parse_u64(placement_generation_text, expected.placement_generation)) {
            std::cerr << "cbo_trace_replay: malformed identity numeric option\n";
            return 2;
        }
        std::string text;
        if (!read_trace_file(trace_path, codec_config.max_bytes, text, err)) {
            std::cerr << "cbo_trace_replay: " << err << "\n";
            return 1;
        }
        if (!import_trace_events_csv(text, expected, codec_config, log, err)) {
            std::cerr << "cbo_trace_replay: " << err << "\n";
            return 1;
        }
        source_label = "trace";
        synthetic_fixture = false;
    }

    ReplayReport report;
    if (!replay_trace(log, expected, replay_config, source_label, synthetic_fixture, report, err)) {
        std::cerr << "cbo_trace_replay: " << err << "\n";
        return 1;
    }
    std::cout << render_trace_replay_report_json(report);
    return 0;
}
