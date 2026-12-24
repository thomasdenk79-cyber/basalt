// src/core/placement_ablation_fit.cpp - CBO-07 train-only ablation selection.
#include "basalt/core/placement_ablation_fit.hpp"

#include <cctype>
#include <set>
#include <string>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-placement-ablation-fit-report-v1";
constexpr size_t kMaxCandidateIdBytes = 64;

bool valid_objective(AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return true;
    }
    return false;
}

bool valid_candidate_id(const std::string& id) {
    if (id.empty() || id.size() > kMaxCandidateIdBytes) return false;
    for (const unsigned char ch : id) {
        if (std::isalnum(ch) != 0) continue;
        if (ch == '_' || ch == '-' || ch == '.') continue;
        return false;
    }
    return true;
}

// Strict train-only comparison. Ties return false so the lower input index wins.
bool train_metric_better(const AblationMetrics& candidate, const AblationMetrics& incumbent,
                         AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
            return candidate.source_load_bytes < incumbent.source_load_bytes;
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
            return candidate.lookup_hit_ratio > incumbent.lookup_hit_ratio;
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return candidate.byte_hit_ratio > incumbent.byte_hit_ratio;
    }
    return false;
}

void append_json_string(std::string& out, const std::string& value) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4) & 0x0f]);
                    out.push_back(kHex[ch & 0x0f]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_nested_report(std::string& out, const AblationReplayReport& report) {
    std::string rendered = render_placement_ablation_json(report);
    if (!rendered.empty() && rendered.back() == '\n') rendered.pop_back();
    out += rendered;
}

}  // namespace

const char* placement_ablation_fit_schema_version() { return kSchema; }

const char* ablation_selection_objective_code(AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
            return "minimize_source_load_bytes";
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
            return "maximize_lookup_hit_ratio";
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return "maximize_byte_hit_ratio";
    }
    return "";
}

bool fit_placement_ablation(const TraceLog& log, const TraceExpectation& expected,
                            const AblationFitRequest& request, const std::string& source_label,
                            bool synthetic_fixture, AblationFitReport& out, std::string& err) {
    out = AblationFitReport{};
    err.clear();
    if (!valid_objective(request.objective)) {
        err = "unknown ablation selection objective";
        return false;
    }
    if (request.candidates.empty()) {
        err = "ablation fit requires at least one candidate";
        return false;
    }

    std::set<std::string> seen_ids;
    for (const AblationCandidateSpec& candidate : request.candidates) {
        if (!valid_candidate_id(candidate.candidate_id)) {
            err = "invalid ablation candidate id";
            return false;
        }
        if (!seen_ids.insert(candidate.candidate_id).second) {
            err = "duplicate ablation candidate id";
            return false;
        }
    }

    AblationFitReport report;
    report.identity = expected.identity;
    report.stats_epoch = expected.stats_epoch;
    report.placement_generation = expected.placement_generation;
    report.source_label = source_label;
    report.synthetic_fixture = synthetic_fixture;
    report.trace_dropped_events = log.dropped_events;
    report.trace_complete = log.dropped_events == 0;
    report.replay_config = request.replay;
    report.objective = request.objective;
    report.candidates.reserve(request.candidates.size());

    size_t incumbent_index = 0;
    bool have_incumbent = false;
    for (const AblationCandidateSpec& candidate : request.candidates) {
        AblationReplayRequest replay_request;
        replay_request.replay = request.replay;
        replay_request.policy = candidate.policy;
        replay_request.catalog = request.catalog;
        AblationReplayReport replay_report;
        std::string replay_err;
        if (!replay_placement_ablation(log, expected, replay_request, source_label,
                                       synthetic_fixture, replay_report, replay_err)) {
            out = AblationFitReport{};
            err = "candidate " + candidate.candidate_id + ": " + replay_err;
            return false;
        }
        const size_t current_index = report.candidates.size();
        if (!have_incumbent) {
            report.catalog_size = replay_report.catalog_size;
        }
        const bool better =
            !have_incumbent ||
            train_metric_better(replay_report.train.metrics,
                                report.candidates[incumbent_index].report.train.metrics,
                                request.objective);
        report.candidates.push_back(
            AblationFitCandidate{candidate.candidate_id, std::move(replay_report)});
        if (better) {
            incumbent_index = current_index;
            have_incumbent = true;
        }
    }

    report.selected_candidate_index = incumbent_index;
    report.selected_candidate_id = report.candidates[incumbent_index].candidate_id;
    out = std::move(report);
    return true;
}

std::string render_placement_ablation_fit_json(const AblationFitReport& report) {
    std::string out;
    out.reserve(4096);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"placement-ablation-fit-report\",\"scope\":"
           "\"cpu-offline-train-only-ablation-selection-no-hardware-tps\","
           "\"ordering\":\"canonical-trace-order\",\"source\":";
    append_json_string(out, report.source_label);
    out += ",\"synthetic_fixture\":";
    out += report.synthetic_fixture ? "true" : "false";
    out += ",\"trace_dropped_events\":";
    out += std::to_string(report.trace_dropped_events);
    out += ",\"trace_complete\":";
    out += report.trace_complete ? "true" : "false";
    out += ",\"identity\":{\"model_id\":";
    append_json_string(out, report.identity.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, report.identity.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, report.identity.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, report.identity.topology_hash);
    out += ",\"run_id\":";
    append_json_string(out, report.identity.run_id);
    out += "},\"stats_epoch\":";
    out += std::to_string(report.stats_epoch);
    out += ",\"placement_generation\":";
    out += std::to_string(report.placement_generation);
    out += ",\"replay_config\":{\"split_train_pct\":";
    out += std::to_string(report.replay_config.split.train);
    out += ",\"split_validation_pct\":";
    out += std::to_string(report.replay_config.split.validation);
    out += ",\"split_holdout_pct\":";
    out += std::to_string(report.replay_config.split.holdout);
    out += ",\"seed\":";
    out += std::to_string(report.replay_config.seed);
    out += ",\"max_rounds\":";
    out += std::to_string(report.replay_config.max_rounds);
    out += ",\"max_events\":";
    out += std::to_string(report.replay_config.max_events);
    out += ",\"max_string_bytes\":";
    out += std::to_string(report.replay_config.max_string_bytes);
    out += "},\"objective\":\"";
    out += ablation_selection_objective_code(report.objective);
    out += "\",\"catalog_size\":";
    out += std::to_string(report.catalog_size);
    out += ",\"selected_candidate_index\":";
    out += std::to_string(report.selected_candidate_index);
    out += ",\"selected_candidate_id\":";
    append_json_string(out, report.selected_candidate_id);
    out += ",\"candidates\":[";
    for (size_t i = 0; i < report.candidates.size(); ++i) {
        if (i != 0) out += ',';
        out += "{\"candidate_id\":";
        append_json_string(out, report.candidates[i].candidate_id);
        out += ",\"report\":";
        append_nested_report(out, report.candidates[i].report);
        out += '}';
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
