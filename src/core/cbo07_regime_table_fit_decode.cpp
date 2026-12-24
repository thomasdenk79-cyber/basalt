// src/core/cbo07_regime_table_fit_decode.cpp - strict canonical fit-report
// decoder for the CBO-07 reproducible regime-table CLI.
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"

#include "basalt/core/model_file.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool require_object(const Json& value, const char* what, std::string& err) {
    if (!value.is_object()) return fail(err, std::string(what) + " must be an object");
    return true;
}

bool require_exact_keys(const Json& object, std::initializer_list<const char*> keys,
                        const char* what, std::string& err) {
    if (!require_object(object, what, err)) return false;
    if (object.members.size() != keys.size()) {
        return fail(err, std::string(what) + " has unexpected or missing keys");
    }
    for (const char* key : keys) {
        if (object.get(key) == nullptr) {
            return fail(err, std::string(what) + " missing key " + key);
        }
    }
    return true;
}

const Json& member(const Json& object, const char* key) { return *object.get(key); }

bool read_u64(const Json& value, uint64_t& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Int || value.neg) {
        return fail(err, std::string(what) + " must be an unsigned integer");
    }
    out = value.u;
    return true;
}

bool read_u32(const Json& value, uint32_t& out, const char* what, std::string& err) {
    uint64_t raw = 0;
    if (!read_u64(value, raw, what, err)) return false;
    if (raw > std::numeric_limits<uint32_t>::max()) {
        return fail(err, std::string(what) + " exceeds uint32 range");
    }
    out = static_cast<uint32_t>(raw);
    return true;
}

bool read_size(const Json& value, size_t& out, const char* what, std::string& err) {
    uint64_t raw = 0;
    if (!read_u64(value, raw, what, err)) return false;
    if (raw > std::numeric_limits<size_t>::max()) {
        return fail(err, std::string(what) + " exceeds size_t range");
    }
    out = static_cast<size_t>(raw);
    return true;
}

bool read_bool(const Json& value, bool& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Bool) {
        return fail(err, std::string(what) + " must be a boolean");
    }
    out = value.b;
    return true;
}

bool read_string(const Json& value, std::string& out, const char* what, std::string& err) {
    if (value.type != Json::Type::String) {
        return fail(err, std::string(what) + " must be a string");
    }
    out = value.s;
    return true;
}

bool read_exact_string(const Json& value, const char* expected, const char* what,
                       std::string& err) {
    std::string text;
    if (!read_string(value, text, what, err)) return false;
    if (text != expected) return fail(err, std::string(what) + " mismatch");
    return true;
}

bool read_double(const Json& value, double& out, const char* what, std::string& err) {
    if (value.type != Json::Type::Int && value.type != Json::Type::Float) {
        return fail(err, std::string(what) + " must be a number");
    }
    const double number = value.num();
    if (!std::isfinite(number)) {
        return fail(err, std::string(what) + " must be finite");
    }
    out = number;
    return true;
}

bool read_u64_field(const Json& object, const char* key, uint64_t& out,
                    const char* what, std::string& err) {
    return read_u64(member(object, key), out, what, err);
}

bool read_size_field(const Json& object, const char* key, size_t& out,
                     const char* what, std::string& err) {
    return read_size(member(object, key), out, what, err);
}

bool read_bool_field(const Json& object, const char* key, bool& out,
                     const char* what, std::string& err) {
    return read_bool(member(object, key), out, what, err);
}

bool read_string_field(const Json& object, const char* key, std::string& out,
                       const char* what, std::string& err) {
    return read_string(member(object, key), out, what, err);
}

bool read_double_field(const Json& object, const char* key, double& out,
                       const char* what, std::string& err) {
    return read_double(member(object, key), out, what, err);
}

bool read_identity(const Json& object, TraceIdentity& out, const char* what,
                   std::string& err) {
    if (!require_exact_keys(object,
                            {"model_id", "pack_sha256", "engine_commit", "topology_hash",
                             "run_id"},
                            what, err)) {
        return false;
    }
    return read_string_field(object, "model_id", out.model_id, what, err) &&
           read_string_field(object, "pack_sha256", out.pack_sha256, what, err) &&
           read_string_field(object, "engine_commit", out.engine_commit, what, err) &&
           read_string_field(object, "topology_hash", out.topology_hash, what, err) &&
           read_string_field(object, "run_id", out.run_id, what, err);
}

bool read_replay_config(const Json& object, ReplayConfig& out, const char* what,
                        std::string& err) {
    if (!require_exact_keys(object,
                            {"split_train_pct", "split_validation_pct",
                             "split_holdout_pct", "seed", "max_rounds", "max_events",
                             "max_string_bytes"},
                            what, err)) {
        return false;
    }
    return read_u32(member(object, "split_train_pct"), out.split.train, what, err) &&
           read_u32(member(object, "split_validation_pct"), out.split.validation, what,
                    err) &&
           read_u32(member(object, "split_holdout_pct"), out.split.holdout, what, err) &&
           read_u64_field(object, "seed", out.seed, what, err) &&
           read_size_field(object, "max_rounds", out.max_rounds, what, err) &&
           read_size_field(object, "max_events", out.max_events, what, err) &&
           read_size_field(object, "max_string_bytes", out.max_string_bytes, what, err);
}

bool read_objective(const Json& value, AblationSelectionObjective& out,
                    std::string& err) {
    std::string code;
    if (!read_string(value, code, "fit objective", err)) return false;
    const std::array<AblationSelectionObjective, 3> values{
        AblationSelectionObjective::minimize_source_load_bytes,
        AblationSelectionObjective::maximize_lookup_hit_ratio,
        AblationSelectionObjective::maximize_byte_hit_ratio};
    for (const AblationSelectionObjective candidate : values) {
        if (code == ablation_selection_objective_code(candidate)) {
            out = candidate;
            return true;
        }
    }
    return fail(err, "unknown fit objective");
}

bool read_policy(const Json& object, AblationPolicyConfig& out, const char* what,
                 std::string& err) {
    if (!require_exact_keys(object,
                            {"policy", "capacity_bytes", "ageing",
                             "time_fast_half_life_ns", "time_slow_half_life_ns",
                             "round_fast_half_life", "round_slow_half_life",
                             "time_fast_weight", "time_slow_weight",
                             "rounds_fast_weight", "rounds_slow_weight"},
                            what, err)) {
        return false;
    }
    std::string policy_code;
    if (!read_string_field(object, "policy", policy_code, what, err)) return false;
    const std::array<AblationPolicy, 5> policies{
        AblationPolicy::no_cache, AblationPolicy::static_profile, AblationPolicy::lru,
        AblationPolicy::lfu, AblationPolicy::decayed_heat};
    bool have_policy = false;
    for (const AblationPolicy candidate : policies) {
        if (policy_code == ablation_policy_code(candidate)) {
            out.policy = candidate;
            have_policy = true;
            break;
        }
    }
    if (!have_policy) return fail(err, std::string(what) + " unknown policy");
    std::string ageing_code;
    if (!read_string_field(object, "ageing", ageing_code, what, err)) return false;
    const std::array<AblationAgeingMode, 3> ageings{
        AblationAgeingMode::rounds, AblationAgeingMode::active_time,
        AblationAgeingMode::combined};
    bool have_ageing = false;
    for (const AblationAgeingMode candidate : ageings) {
        if (ageing_code == ablation_ageing_mode_code(candidate)) {
            out.ageing = candidate;
            have_ageing = true;
            break;
        }
    }
    if (!have_ageing) return fail(err, std::string(what) + " unknown ageing mode");
    return read_u64_field(object, "capacity_bytes", out.capacity_bytes, what, err) &&
           read_u64_field(object, "time_fast_half_life_ns", out.time_fast_half_life_ns,
                          what, err) &&
           read_u64_field(object, "time_slow_half_life_ns", out.time_slow_half_life_ns,
                          what, err) &&
           read_u64_field(object, "round_fast_half_life", out.round_fast_half_life, what,
                          err) &&
           read_u64_field(object, "round_slow_half_life", out.round_slow_half_life, what,
                          err) &&
           read_double_field(object, "time_fast_weight", out.time_fast_weight, what, err) &&
           read_double_field(object, "time_slow_weight", out.time_slow_weight, what, err) &&
           read_double_field(object, "rounds_fast_weight", out.rounds_fast_weight, what,
                             err) &&
           read_double_field(object, "rounds_slow_weight", out.rounds_slow_weight, what,
                             err);
}

bool read_metrics(const Json& object, AblationMetrics& out, const char* what,
                  std::string& err) {
    if (!require_exact_keys(object,
                            {"round_count", "route_event_count", "lookup_hits",
                             "lookup_misses", "unique_load_hit_count",
                             "distinct_experts_accessed", "total_access_bytes",
                             "hit_access_bytes", "source_load_bytes",
                             "admission_count", "admission_bytes", "eviction_count",
                             "eviction_bytes", "bypass_count", "peak_resident_bytes",
                             "final_resident_bytes", "lookup_hit_ratio",
                             "unique_load_hit_ratio", "byte_hit_ratio"},
                            what, err)) {
        return false;
    }
    return read_u64_field(object, "round_count", out.round_count, what, err) &&
           read_u64_field(object, "route_event_count", out.route_event_count, what, err) &&
           read_u64_field(object, "lookup_hits", out.lookup_hits, what, err) &&
           read_u64_field(object, "lookup_misses", out.lookup_misses, what, err) &&
           read_u64_field(object, "unique_load_hit_count", out.unique_load_hit_count,
                          what, err) &&
           read_u64_field(object, "distinct_experts_accessed",
                          out.distinct_experts_accessed, what, err) &&
           read_u64_field(object, "total_access_bytes", out.total_access_bytes, what,
                          err) &&
           read_u64_field(object, "hit_access_bytes", out.hit_access_bytes, what, err) &&
           read_u64_field(object, "source_load_bytes", out.source_load_bytes, what, err) &&
           read_u64_field(object, "admission_count", out.admission_count, what, err) &&
           read_u64_field(object, "admission_bytes", out.admission_bytes, what, err) &&
           read_u64_field(object, "eviction_count", out.eviction_count, what, err) &&
           read_u64_field(object, "eviction_bytes", out.eviction_bytes, what, err) &&
           read_u64_field(object, "bypass_count", out.bypass_count, what, err) &&
           read_u64_field(object, "peak_resident_bytes", out.peak_resident_bytes, what,
                          err) &&
           read_u64_field(object, "final_resident_bytes", out.final_resident_bytes, what,
                          err) &&
           read_double_field(object, "lookup_hit_ratio", out.lookup_hit_ratio, what, err) &&
           read_double_field(object, "unique_load_hit_ratio", out.unique_load_hit_ratio,
                             what, err) &&
           read_double_field(object, "byte_hit_ratio", out.byte_hit_ratio, what, err);
}

bool read_phase(const Json& object, AblationPhaseMetrics& out, const char* what,
                std::string& err) {
    if (!require_exact_keys(object,
                            {"round_count", "lookup_hits", "lookup_misses",
                             "source_load_bytes", "hit_access_bytes", "admission_count",
                             "eviction_count"},
                            what, err)) {
        return false;
    }
    return read_u64_field(object, "round_count", out.round_count, what, err) &&
           read_u64_field(object, "lookup_hits", out.lookup_hits, what, err) &&
           read_u64_field(object, "lookup_misses", out.lookup_misses, what, err) &&
           read_u64_field(object, "source_load_bytes", out.source_load_bytes, what, err) &&
           read_u64_field(object, "hit_access_bytes", out.hit_access_bytes, what, err) &&
           read_u64_field(object, "admission_count", out.admission_count, what, err) &&
           read_u64_field(object, "eviction_count", out.eviction_count, what, err);
}

bool read_segment(const Json& object, AblationSegmentMetrics& out, const char* what,
                  std::string& err) {
    if (!require_exact_keys(object, {"metrics", "phases"}, what, err)) return false;
    if (!read_metrics(member(object, "metrics"), out.metrics, what, err)) return false;
    const Json& phases = member(object, "phases");
    if (!phases.is_array() || phases.count != 4 || phases.items.size() != 4) {
        return fail(err, std::string(what) + " phases must be an array of four objects");
    }
    for (size_t i = 0; i < 4; ++i) {
        if (!read_phase(phases.items[i], out.phases[i], what, err)) return false;
    }
    return true;
}

bool read_report(const Json& object, AblationReplayReport& out, const char* what,
                 std::string& err) {
    if (!require_exact_keys(object,
                            {"schema", "kind", "scope", "ordering", "source",
                             "synthetic_fixture", "trace_dropped_events",
                             "trace_complete", "identity", "stats_epoch",
                             "placement_generation", "replay_config", "policy",
                             "catalog_size", "segments"},
                            what, err)) {
        return false;
    }
    if (!read_exact_string(member(object, "schema"), placement_ablation_schema_version(),
                           what, err) ||
        !read_exact_string(member(object, "kind"), "placement-ablation-report", what,
                           err) ||
        !read_exact_string(member(object, "scope"),
                           "cpu-offline-causal-trace-replay-ablations-no-hardware-tps",
                           what, err) ||
        !read_exact_string(member(object, "ordering"), "canonical-trace-order", what,
                           err)) {
        return false;
    }
    if (!read_string_field(object, "source", out.source_label, what, err) ||
        !read_bool_field(object, "synthetic_fixture", out.synthetic_fixture, what, err) ||
        !read_u64_field(object, "trace_dropped_events", out.trace_dropped_events, what,
                        err) ||
        !read_bool_field(object, "trace_complete", out.trace_complete, what, err)) {
        return false;
    }
    if (!read_identity(member(object, "identity"), out.identity, what, err)) return false;
    if (!read_u64_field(object, "stats_epoch", out.stats_epoch, what, err) ||
        !read_u64_field(object, "placement_generation", out.placement_generation, what,
                        err)) {
        return false;
    }
    if (!read_replay_config(member(object, "replay_config"), out.replay_config, what,
                            err)) {
        return false;
    }
    if (!read_policy(member(object, "policy"), out.policy, what, err)) return false;
    if (!read_size_field(object, "catalog_size", out.catalog_size, what, err)) return false;
    if (!require_exact_keys(member(object, "segments"),
                            {"train", "validation", "holdout", "total"}, what, err)) {
        return false;
    }
    const Json& segments = member(object, "segments");
    return read_segment(member(segments, "train"), out.train, what, err) &&
           read_segment(member(segments, "validation"), out.validation, what, err) &&
           read_segment(member(segments, "holdout"), out.holdout, what, err) &&
           read_segment(member(segments, "total"), out.total, what, err);
}

bool decode(const std::string& text, AblationFitReport& out, std::string& err) {
    Json root;
    if (!parse_json(text.data(), text.size(), root, err)) {
        err = "fit report json: " + err;
        return false;
    }
    if (!require_exact_keys(root,
                            {"schema", "kind", "scope", "ordering", "source",
                             "synthetic_fixture", "trace_dropped_events",
                             "trace_complete", "identity", "stats_epoch",
                             "placement_generation", "replay_config", "objective",
                             "catalog_size", "selected_candidate_index",
                             "selected_candidate_id", "candidates"},
                            "fit report", err)) {
        return false;
    }
    if (!read_exact_string(member(root, "schema"),
                           placement_ablation_fit_schema_version(), "fit report", err) ||
        !read_exact_string(member(root, "kind"), "placement-ablation-fit-report",
                           "fit report", err) ||
        !read_exact_string(member(root, "scope"),
                           "cpu-offline-train-only-ablation-selection-no-hardware-tps",
                           "fit report", err) ||
        !read_exact_string(member(root, "ordering"), "canonical-trace-order",
                           "fit report", err)) {
        return false;
    }
    if (!read_string_field(root, "source", out.source_label, "fit report", err) ||
        !read_bool_field(root, "synthetic_fixture", out.synthetic_fixture, "fit report",
                         err) ||
        !read_u64_field(root, "trace_dropped_events", out.trace_dropped_events,
                        "fit report", err) ||
        !read_bool_field(root, "trace_complete", out.trace_complete, "fit report", err)) {
        return false;
    }
    if (!read_identity(member(root, "identity"), out.identity, "fit report", err)) {
        return false;
    }
    if (!read_u64_field(root, "stats_epoch", out.stats_epoch, "fit report", err) ||
        !read_u64_field(root, "placement_generation", out.placement_generation,
                        "fit report", err)) {
        return false;
    }
    if (!read_replay_config(member(root, "replay_config"), out.replay_config,
                            "fit report", err)) {
        return false;
    }
    if (!read_objective(member(root, "objective"), out.objective, err)) return false;
    if (!read_size_field(root, "catalog_size", out.catalog_size, "fit report", err) ||
        !read_size_field(root, "selected_candidate_index", out.selected_candidate_index,
                         "fit report", err) ||
        !read_string_field(root, "selected_candidate_id", out.selected_candidate_id,
                           "fit report", err)) {
        return false;
    }
    const Json& candidates = member(root, "candidates");
    if (!candidates.is_array()) return fail(err, "fit report candidates must be an array");
    if (candidates.count != candidates.items.size() ||
        candidates.items.size() > kCbo07MaxDecodedCandidates) {
        return fail(err, "fit report candidates exceed bounded decode limit");
    }
    out.candidates.clear();
    out.candidates.reserve(candidates.items.size());
    for (size_t i = 0; i < candidates.items.size(); ++i) {
        const Json& item = candidates.items[i];
        const char* what = "fit report candidate";
        if (!require_exact_keys(item, {"candidate_id", "report"}, what, err)) return false;
        AblationFitCandidate candidate;
        if (!read_string_field(item, "candidate_id", candidate.candidate_id, what, err)) {
            return false;
        }
        if (!read_report(member(item, "report"), candidate.report, what, err)) return false;
        out.candidates.push_back(std::move(candidate));
    }
    const std::string rendered = render_placement_ablation_fit_json(out);
    if (rendered != text) {
        return fail(err, "non-canonical fit report bytes");
    }
    return true;
}

}  // namespace

bool decode_cbo07_placement_ablation_fit_report(const std::string& text,
                                                AblationFitReport& out, std::string& err) {
    out = AblationFitReport{};
    err.clear();
    AblationFitReport decoded;
    std::string decode_err;
    if (!decode(text, decoded, decode_err)) {
        out = AblationFitReport{};
        err = decode_err.empty() ? "invalid fit report" : decode_err;
        return false;
    }
    out = std::move(decoded);
    return true;
}

}  // namespace basalt::core
