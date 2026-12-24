// src/core/placement_ablation_cli_common.hpp - shared strict CLI support for
// the reproducible CBO-07 offline ablation and ablation-fit tools.
//
// Offline CPU only: numeric/CSV/option parsing for caller-supplied replay,
// identity, catalog, policy and candidate inputs. No defaults, thresholds,
// hardware assumptions or measurement code live here.
#pragma once

#include "basalt/core/placement_ablation.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_event_codec.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core::placement_cli {

struct ParsedOptions {
    std::map<std::string, std::string> values;
};

// Strict option parser: every argument must be a known `--name value` pair,
// values are non-empty and duplicate/unknown/positional arguments fail closed.
// `--help`/`-h` is accepted only as the sole argument. There are no hidden
// defaults and no silently ignored options or fixture-mode identity flags.
inline bool parse_strict_options(int argc, char** argv,
                                 const std::set<std::string>& allowed,
                                 ParsedOptions& out, bool& help, std::string& err) {
    help = false;
    out.values.clear();
    if (argc == 2) {
        const std::string only = argv[1];
        if (only == "--help" || only == "-h") {
            help = true;
            return true;
        }
    }
    if (argc < 2) {
        err = "invalid argument: no options supplied";
        return false;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            err = "invalid argument: --help must be used alone";
            return false;
        }
        if (key.size() < 3 || key.compare(0, 2, "--") != 0) {
            err = "invalid argument: " + key;
            return false;
        }
        if (allowed.count(key) == 0) {
            err = "unknown argument: " + key;
            return false;
        }
        if (i + 1 >= argc) {
            err = "invalid argument: missing value for " + key;
            return false;
        }
        const std::string value = argv[++i];
        if (value.empty()) {
            err = "invalid argument: empty value for " + key;
            return false;
        }
        if (out.values.count(key) != 0) {
            err = "duplicate argument: " + key;
            return false;
        }
        out.values.emplace(key, value);
    }
    return true;
}

inline bool require_option(const ParsedOptions& options, const char* key,
                           std::string& out) {
    const auto found = options.values.find(key);
    if (found == options.values.end()) return false;
    out = found->second;
    return true;
}

inline bool parse_u64(std::string_view text, uint64_t& out) {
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

inline bool parse_size(std::string_view text, size_t& out) {
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    out = static_cast<size_t>(value);
    return true;
}

inline bool parse_u32(std::string_view text, uint32_t& out) {
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > 0xffffffffULL) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

// Strict non-negative decimal parser: no sign (including -0), no hex floats,
// no whitespace, no/NaN/Inf/overflow; a leading '+'/'-' and signbit are rejected.
// Ordinary decimal and scientific forms such as 0, 0.5, 1.000000 and 1e-3 are
// accepted; std::from_chars ensures the whole token is consumed.
inline bool parse_decimal_nonneg(std::string_view text, double& out) {
    if (text.empty()) return false;
    if (text.front() == '+' || text.front() == '-') return false;
    for (const char ch : text) {
        const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' ||
                        ch == '+' || ch == '-';
        if (!ok) return false;
    }
    double value = 0.0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value, std::chars_format::general);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (!std::isfinite(value) || value < 0.0 || std::signbit(value)) return false;
    out = value;
    return true;
}

inline bool parse_split(std::string_view text, ReplaySplitPercent& split) {
    const size_t first = text.find(',');
    if (first == std::string_view::npos) return false;
    const size_t second = text.find(',', first + 1);
    if (second == std::string_view::npos) return false;
    if (text.find(',', second + 1) != std::string_view::npos) return false;
    return parse_u32(text.substr(0, first), split.train) &&
           parse_u32(text.substr(first + 1, second - first - 1), split.validation) &&
           parse_u32(text.substr(second + 1), split.holdout);
}

inline bool parse_policy(std::string_view text, AblationPolicy& out) {
    if (text == "no_cache") out = AblationPolicy::no_cache;
    else if (text == "static_profile") out = AblationPolicy::static_profile;
    else if (text == "lru") out = AblationPolicy::lru;
    else if (text == "lfu") out = AblationPolicy::lfu;
    else if (text == "decayed_heat") out = AblationPolicy::decayed_heat;
    else return false;
    return true;
}

inline bool parse_ageing(std::string_view text, AblationAgeingMode& out) {
    if (text == "rounds") out = AblationAgeingMode::rounds;
    else if (text == "active_time") out = AblationAgeingMode::active_time;
    else if (text == "combined") out = AblationAgeingMode::combined;
    else return false;
    return true;
}

inline bool parse_objective(std::string_view text, AblationSelectionObjective& out) {
    if (text == "minimize_source_load_bytes") {
        out = AblationSelectionObjective::minimize_source_load_bytes;
    } else if (text == "maximize_lookup_hit_ratio") {
        out = AblationSelectionObjective::maximize_lookup_hit_ratio;
    } else if (text == "maximize_byte_hit_ratio") {
        out = AblationSelectionObjective::maximize_byte_hit_ratio;
    } else {
        return false;
    }
    return true;
}

inline bool read_trace_file(const std::string& path, size_t max_bytes, std::string& out,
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

inline bool read_catalog(const std::string& path, size_t max_string_bytes,
                         std::vector<AblationExpertSpec>& out, std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "catalog path is empty";
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "cannot open catalog file";
        return false;
    }
    std::string line;
    if (!std::getline(file, line)) {
        err = "catalog file is empty";
        return false;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "layer_id,expert_id,alloc_bytes,static_priority") {
        err = "catalog header must be layer_id,expert_id,alloc_bytes,static_priority";
        return false;
    }
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            err = "catalog contains an empty row";
            return false;
        }
        if (line.size() > max_string_bytes) {
            err = "catalog row exceeds max_string_bytes";
            return false;
        }
        const size_t first = line.find(',');
        if (first == std::string::npos) {
            err = "catalog row has too few fields";
            return false;
        }
        const size_t second = line.find(',', first + 1);
        if (second == std::string::npos) {
            err = "catalog row has too few fields";
            return false;
        }
        const size_t third = line.find(',', second + 1);
        if (third == std::string::npos) {
            err = "catalog row has too few fields";
            return false;
        }
        if (line.find(',', third + 1) != std::string::npos) {
            err = "catalog row has too many fields";
            return false;
        }
        AblationExpertSpec spec;
        if (!parse_u32(std::string_view(line).substr(0, first), spec.layer_id) ||
            !parse_u32(std::string_view(line).substr(first + 1, second - first - 1),
                       spec.expert_id) ||
            !parse_u64(std::string_view(line).substr(second + 1, third - second - 1),
                       spec.alloc_bytes) ||
            !parse_decimal_nonneg(std::string_view(line).substr(third + 1),
                                  spec.static_priority)) {
            err = "catalog row has a malformed field";
            return false;
        }
        out.push_back(spec);
    }
    if (out.empty()) {
        err = "catalog has no rows";
        return false;
    }
    return true;
}

inline bool split_csv_fields(std::string_view line, size_t expected,
                             std::vector<std::string_view>& fields) {
    fields.clear();
    size_t start = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] != ',') continue;
        fields.push_back(line.substr(start, i - start));
        if (fields.size() > expected) return false;
        start = i + 1;
    }
    fields.push_back(line.substr(start));
    return fields.size() == expected;
}

// Candidate CSV for the fit CLI:
// candidate_id,policy,capacity_bytes,ageing,time_fast_half_life_ns,
// time_slow_half_life_ns,round_fast_half_life,round_slow_half_life,
// time_fast_weight,time_slow_weight,rounds_fast_weight,rounds_slow_weight
inline bool read_candidates(const std::string& path, size_t max_string_bytes,
                            std::vector<AblationCandidateSpec>& out, std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "candidates path is empty";
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "cannot open candidates file";
        return false;
    }
    std::string line;
    if (!std::getline(file, line)) {
        err = "candidates file is empty";
        return false;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "candidate_id,policy,capacity_bytes,ageing,time_fast_half_life_ns,"
                "time_slow_half_life_ns,round_fast_half_life,round_slow_half_life,"
                "time_fast_weight,time_slow_weight,rounds_fast_weight,"
                "rounds_slow_weight") {
        err = "candidates header must be candidate_id,policy,capacity_bytes,ageing,"
              "time_fast_half_life_ns,time_slow_half_life_ns,round_fast_half_life,"
              "round_slow_half_life,time_fast_weight,time_slow_weight,"
              "rounds_fast_weight,rounds_slow_weight";
        return false;
    }
    std::vector<std::string_view> f;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            err = "candidates file contains an empty row";
            return false;
        }
        if (line.size() > max_string_bytes) {
            err = "candidates row exceeds max_string_bytes";
            return false;
        }
        if (!split_csv_fields(line, 12, f)) {
            err = "candidates row must have exactly 12 fields";
            return false;
        }
        if (f[0].empty()) {
            err = "candidates row has an empty candidate_id";
            return false;
        }
        AblationCandidateSpec candidate;
        candidate.candidate_id = std::string(f[0]);
        if (!parse_policy(f[1], candidate.policy.policy) ||
            !parse_u64(f[2], candidate.policy.capacity_bytes) ||
            !parse_ageing(f[3], candidate.policy.ageing) ||
            !parse_u64(f[4], candidate.policy.time_fast_half_life_ns) ||
            !parse_u64(f[5], candidate.policy.time_slow_half_life_ns) ||
            !parse_u64(f[6], candidate.policy.round_fast_half_life) ||
            !parse_u64(f[7], candidate.policy.round_slow_half_life) ||
            !parse_decimal_nonneg(f[8], candidate.policy.time_fast_weight) ||
            !parse_decimal_nonneg(f[9], candidate.policy.time_slow_weight) ||
            !parse_decimal_nonneg(f[10], candidate.policy.rounds_fast_weight) ||
            !parse_decimal_nonneg(f[11], candidate.policy.rounds_slow_weight)) {
            err = "candidates row has a malformed field";
            return false;
        }
        out.push_back(std::move(candidate));
    }
    if (out.empty()) {
        err = "candidates file has no rows";
        return false;
    }
    return true;
}

struct LoadedTrace {
    TraceLog log;
    TraceExpectation expected;
    std::string source_label;
    bool synthetic_fixture = false;
};

// Load either an explicit synthetic fixture or a validated CSV trace with its
// explicit identity. Fixture mode documents fixed identity/stats_epoch=1/
// placement_generation=1/source=synthetic-<fixture> and rejects trace identity
// flags rather than silently ignoring them. Returns rc 2 for option/config
// errors and rc 1 for file/import errors when false.
inline bool load_trace_or_fixture(const ParsedOptions& options,
                                  const ReplayConfig& replay,
                                  const TraceCodecConfig& codec,
                                  LoadedTrace& out, int& rc, std::string& err) {
    rc = 2;
    const bool trace_mode = options.values.count("--trace") != 0;
    const bool fixture_mode = options.values.count("--fixture") != 0;
    if (trace_mode == fixture_mode) {
        err = "pass exactly one of --trace or --fixture";
        return false;
    }
    if (fixture_mode) {
        static const std::set<std::string> kTraceOnly = {
            "--model-id", "--pack-sha256", "--engine-commit", "--topology-hash",
            "--run-id", "--stats-epoch", "--placement-generation"};
        for (const auto& entry : options.values) {
            if (kTraceOnly.count(entry.first) != 0) {
                err = "fixture mode does not accept " + entry.first +
                      " (fixture mode fixes stats_epoch=1 placement_generation=1 "
                      "source=synthetic-<fixture>)";
                return false;
            }
        }
        std::string fixture_name;
        require_option(options, "--fixture", fixture_name);
        SyntheticTraceScenario scenario = SyntheticTraceScenario::high_locality;
        if (!synthetic_trace_scenario_from_name(fixture_name, scenario)) {
            err = "unknown fixture " + fixture_name;
            return false;
        }
        if (!make_synthetic_trace(scenario, replay.seed, out.log, err)) {
            rc = 1;
            return false;
        }
        out.expected.identity = synthetic_trace_identity(scenario, replay.seed);
        out.expected.stats_epoch = 1;
        out.expected.placement_generation = 1;
        out.source_label = std::string("synthetic-") + fixture_name;
        out.synthetic_fixture = true;
        std::string csv;
        if (!export_trace_events_csv(out.log, out.expected.identity, out.expected.stats_epoch,
                                     out.expected.placement_generation, codec, csv, err)) {
            err = "fixture export failed: " + err;
            rc = 1;
            return false;
        }
        TraceLog roundtripped;
        if (!import_trace_events_csv(csv, out.expected, codec, roundtripped, err)) {
            err = "fixture import failed: " + err;
            rc = 1;
            return false;
        }
        out.log = std::move(roundtripped);
        return true;
    }

    std::string trace_path, model_id, pack_sha, engine_commit, topology_hash, run_id;
    std::string stats_epoch_text, placement_generation_text;
    const char* required[] = {"--trace", "--model-id", "--pack-sha256", "--engine-commit",
                              "--topology-hash", "--run-id", "--stats-epoch",
                              "--placement-generation"};
    for (const char* key : required) {
        std::string value;
        if (!require_option(options, key, value)) {
            err = std::string("missing ") + key;
            return false;
        }
        const std::string name(key);
        if (name == "--trace") trace_path = value;
        else if (name == "--model-id") model_id = value;
        else if (name == "--pack-sha256") pack_sha = value;
        else if (name == "--engine-commit") engine_commit = value;
        else if (name == "--topology-hash") topology_hash = value;
        else if (name == "--run-id") run_id = value;
        else if (name == "--stats-epoch") stats_epoch_text = value;
        else if (name == "--placement-generation") placement_generation_text = value;
    }
    out.expected.identity =
        TraceIdentity{model_id, pack_sha, engine_commit, topology_hash, run_id};
    if (!parse_u64(stats_epoch_text, out.expected.stats_epoch) ||
        !parse_u64(placement_generation_text, out.expected.placement_generation)) {
        err = "malformed identity numeric option";
        return false;
    }
    std::string text;
    if (!read_trace_file(trace_path, codec.max_bytes, text, err)) {
        rc = 1;
        return false;
    }
    if (!import_trace_events_csv(text, out.expected, codec, out.log, err)) {
        rc = 1;
        return false;
    }
    out.source_label = "trace";
    out.synthetic_fixture = false;
    return true;
}

}  // namespace basalt::core::placement_cli
