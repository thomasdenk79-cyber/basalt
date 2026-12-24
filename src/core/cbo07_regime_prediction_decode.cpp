// src/core/cbo07_regime_prediction_decode.cpp - strict canonical
// cbo07-regime-prediction-v1 decoder for the reproducible Pareto report CLI.
#include "basalt/core/cbo07_regime_prediction_decode.hpp"

#include "basalt/core/model_file.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>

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
    if (raw > static_cast<uint64_t>(0xffffffffu)) {
        return fail(err, std::string(what) + " exceeds uint32 range");
    }
    out = static_cast<uint32_t>(raw);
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

bool read_u64_field(const Json& object, const char* key, uint64_t& out, const char* what,
                    std::string& err) {
    return read_u64(member(object, key), out, what, err);
}

bool read_bool_field(const Json& object, const char* key, bool& out, const char* what,
                     std::string& err) {
    return read_bool(member(object, key), out, what, err);
}

bool read_string_field(const Json& object, const char* key, std::string& out,
                       const char* what, std::string& err) {
    return read_string(member(object, key), out, what, err);
}

bool read_double_field(const Json& object, const char* key, double& out, const char* what,
                       std::string& err) {
    return read_double(member(object, key), out, what, err);
}

bool read_objective(const Json& value, AblationSelectionObjective& out, std::string& err) {
    std::string code;
    if (!read_string(value, code, "prediction objective", err)) return false;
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
    return fail(err, "unknown prediction objective");
}

bool read_nullable_double(const Json& value, bool known, double& out, const char* what,
                          std::string& err) {
    if (!known) {
        if (value.type != Json::Type::Null) {
            return fail(err, std::string(what) + " must be null when unknown");
        }
        out = 0.0;
        return true;
    }
    return read_double(value, out, what, err);
}

bool read_segment(const Json& object, Cbo07RegimePredictionSegment& out, const char* what,
                  std::string& err) {
    if (!require_exact_keys(object,
                            {"observed_experts", "low_confidence_experts",
                             "cost_unknown_experts", "confidence_known",
                             "confidence_min", "predicted_critical_path_known",
                             "predicted_critical_path_ns",
                             "predicted_baseline_value_ns", "predicted_planned_value_ns",
                             "predicted_migration_cost_ns", "predicted_net_gain_ns",
                             "admitted_bytes", "evicted_bytes", "admitted_count",
                             "evicted_count"},
                            what, err)) {
        return false;
    }
    return read_u64_field(object, "observed_experts", out.observed_experts, what, err) &&
           read_u64_field(object, "low_confidence_experts", out.low_confidence_experts,
                          what, err) &&
           read_u64_field(object, "cost_unknown_experts", out.cost_unknown_experts, what,
                          err) &&
           read_bool_field(object, "confidence_known", out.confidence_known, what, err) &&
           read_nullable_double(member(object, "confidence_min"), out.confidence_known,
                                out.confidence_min, what, err) &&
           read_bool_field(object, "predicted_critical_path_known",
                           out.predicted_critical_path_known, what, err) &&
           read_nullable_double(member(object, "predicted_critical_path_ns"),
                                out.predicted_critical_path_known,
                                out.predicted_critical_path_ns, what, err) &&
           read_double_field(object, "predicted_baseline_value_ns",
                             out.predicted_baseline_value_ns, what, err) &&
           read_double_field(object, "predicted_planned_value_ns",
                             out.predicted_planned_value_ns, what, err) &&
           read_double_field(object, "predicted_migration_cost_ns",
                             out.predicted_migration_cost_ns, what, err) &&
           read_double_field(object, "predicted_net_gain_ns", out.predicted_net_gain_ns,
                             what, err) &&
           read_u64_field(object, "admitted_bytes", out.admitted_bytes, what, err) &&
           read_u64_field(object, "evicted_bytes", out.evicted_bytes, what, err) &&
           read_u64_field(object, "admitted_count", out.admitted_count, what, err) &&
           read_u64_field(object, "evicted_count", out.evicted_count, what, err);
}

bool decode(const std::string& text, Cbo07RegimePredictionReport& out, std::string& err) {
    Json root;
    if (!parse_json(text.data(), text.size(), root, err)) {
        err = "prediction report json: " + err;
        return false;
    }
    if (!require_exact_keys(root,
                            {"schema", "kind", "scope", "ordering", "prediction_scope",
                             "confidence_scope", "unavailable_fields", "objective",
                             "model_id", "pack_sha256", "engine_commit",
                             "topology_hash", "phase", "clock_mode", "seed",
                             "regime_count", "rows"},
                            "prediction report", err)) {
        return false;
    }
    if (!read_exact_string(member(root, "schema"),
                           cbo07_regime_prediction_schema_version(), "prediction report",
                           err) ||
        !read_exact_string(member(root, "kind"), "cbo07-regime-prediction",
                           "prediction report", err) ||
        !read_exact_string(member(root, "scope"),
                           "cpu-offline-dry-c1-c8-predicted-local-baseline-horizon-ns-"
                           "and-heuristic-collector-confidence-no-hardware-tps",
                           "prediction report", err) ||
        !read_exact_string(member(root, "ordering"), "canonical-c1-to-c8",
                           "prediction report", err) ||
        !read_exact_string(member(root, "prediction_scope"),
                           "sum-over-observed-experts-of-local-candidate-horizon-"
                           "selected-ns-serial-diagnostic",
                           "prediction report", err) ||
        !read_exact_string(member(root, "confidence_scope"),
                           "min-over-observed-experts-of-collector-sample-age-"
                           "heuristic-not-calibrated-residual",
                           "prediction report", err)) {
        return false;
    }
    const Json& unavailable = member(root, "unavailable_fields");
    if (!unavailable.is_array() || unavailable.count != 4 ||
        unavailable.items.size() != 4) {
        return fail(err, "prediction report unavailable_fields must be four items");
    }
    static constexpr std::array<const char*, 4> kUnavailable{
        "host_bytes", "peer_bytes", "calibrated_confidence", "emitted_tokens"};
    for (size_t i = 0; i < kUnavailable.size(); ++i) {
        if (!read_exact_string(unavailable.items[i], kUnavailable[i],
                               "prediction report unavailable_fields", err)) {
            return false;
        }
    }
    out.schema_version = cbo07_regime_prediction_schema_version();
    if (!read_objective(member(root, "objective"), out.objective, err) ||
        !read_string_field(root, "model_id", out.model_id, "prediction report", err) ||
        !read_string_field(root, "pack_sha256", out.pack_sha256, "prediction report",
                           err) ||
        !read_string_field(root, "engine_commit", out.engine_commit, "prediction report",
                           err) ||
        !read_string_field(root, "topology_hash", out.topology_hash, "prediction report",
                           err) ||
        !read_string_field(root, "phase", out.phase, "prediction report", err) ||
        !read_string_field(root, "clock_mode", out.clock_mode, "prediction report", err) ||
        !read_u64_field(root, "seed", out.seed, "prediction report", err)) {
        return false;
    }
    uint64_t regime_count = 0;
    if (!read_u64_field(root, "regime_count", regime_count, "prediction report", err)) {
        return false;
    }
    const Json& rows = member(root, "rows");
    if (!rows.is_array() || rows.count != 8 || rows.items.size() != 8 ||
        regime_count != 8) {
        return fail(err, "prediction report rows must be eight canonical C1..C8 rows");
    }
    out.rows.clear();
    out.rows.reserve(8);
    for (size_t r = 0; r < 8; ++r) {
        const Json& item = rows.items[r];
        const char* what = "prediction report row";
        if (!require_exact_keys(item,
                                {"regime", "concurrency_slots", "selected_candidate_id",
                                 "segments"},
                                what, err)) {
            return false;
        }
        Cbo07RegimePredictionRow row;
        std::string regime_code;
        if (!read_string_field(item, "regime", regime_code, what, err)) return false;
        static constexpr std::array<const char*, 8> kRegimeNames{
            "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"};
        if (regime_code != kRegimeNames[r]) {
            return fail(err, "prediction report row regime is not canonical C1..C8");
        }
        row.regime = static_cast<CboConcurrencyRegime>(r);
        if (!read_u32(member(item, "concurrency_slots"), row.concurrency_slots, what,
                      err) ||
            !read_string_field(item, "selected_candidate_id", row.selected_candidate_id,
                               what, err)) {
            return false;
        }
        const Json& segments = member(item, "segments");
        if (!require_exact_keys(segments, {"train", "validation", "holdout", "total"},
                                what, err)) {
            return false;
        }
        if (!read_segment(member(segments, "train"), row.train, what, err) ||
            !read_segment(member(segments, "validation"), row.validation, what, err) ||
            !read_segment(member(segments, "holdout"), row.holdout, what, err) ||
            !read_segment(member(segments, "total"), row.total, what, err)) {
            return false;
        }
        out.rows.push_back(std::move(row));
    }
    if (render_cbo07_regime_prediction_json(out) != text) {
        return fail(err, "non-canonical prediction report bytes");
    }
    return true;
}

}  // namespace

bool decode_cbo07_regime_prediction_report(const std::string& text,
                                           Cbo07RegimePredictionReport& out,
                                           std::string& err) {
    out = Cbo07RegimePredictionReport{};
    err.clear();
    Cbo07RegimePredictionReport decoded;
    std::string decode_err;
    if (!decode(text, decoded, decode_err)) {
        out = Cbo07RegimePredictionReport{};
        err = decode_err.empty() ? "invalid prediction report" : decode_err;
        return false;
    }
    out = std::move(decoded);
    return true;
}

}  // namespace basalt::core
