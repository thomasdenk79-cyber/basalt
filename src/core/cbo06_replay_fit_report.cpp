// src/core/cbo06_replay_fit_report.cpp - canonical JSON renderer for the
// replay-fitted CBO-06 plan selection and resolved planner config.
#include "basalt/core/cbo06_replay_fit_report.hpp"

#include <charconv>
#include <cmath>
#include <string>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-replay-fitted-plan-v1";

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

void append_double(std::string& out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "null";
    }
}

}  // namespace

const char* cbo06_replay_fit_report_schema_version() { return kSchema; }

std::string render_cbo06_replay_fit_selection_json(
    const ReplayFittedPlanSelection& selection) {
    const ExpertPlanConfig& plan = selection.plan;
    std::string out;
    out.reserve(4096);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo06-replay-fitted-plan-selection\",\"scope\":"
           "\"cpu-offline-dry-wiring-no-hardware-tps\",\"objective\":\"";
    out += ablation_selection_objective_code(selection.objective);
    out += "\",\"selected_candidate_index\":";
    out += std::to_string(selection.selected_candidate_index);
    out += ",\"selected_candidate_id\":";
    append_json_string(out, selection.selected_candidate_id);
    out += ",\"identity\":{\"model_id\":";
    append_json_string(out, selection.identity.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, selection.identity.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, selection.identity.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, selection.identity.topology_hash);
    out += ",\"run_id\":";
    append_json_string(out, selection.identity.run_id);
    out += "},\"stats_epoch\":";
    out += std::to_string(selection.stats_epoch);
    out += ",\"placement_generation\":";
    out += std::to_string(selection.placement_generation);
    out += ",\"plan\":{\"policy\":\"";
    out += expert_plan_policy_code(plan.policy);
    out += "\",\"capacity_bytes\":";
    out += std::to_string(plan.capacity_bytes);
    out += ",\"shortlist_limit\":";
    out += std::to_string(plan.shortlist_limit);
    out += ",\"max_admissions\":";
    out += std::to_string(plan.max_admissions);
    out += ",\"max_migration_bytes\":";
    out += std::to_string(plan.max_migration_bytes);
    out += ",\"admit_hysteresis_ns\":";
    append_double(out, plan.admit_hysteresis_ns);
    out += ",\"evict_hysteresis_ns\":";
    append_double(out, plan.evict_hysteresis_ns);
    out += ",\"time_fast_weight\":";
    append_double(out, plan.time_fast_weight);
    out += ",\"time_slow_weight\":";
    append_double(out, plan.time_slow_weight);
    out += ",\"rounds_fast_weight\":";
    append_double(out, plan.rounds_fast_weight);
    out += ",\"rounds_slow_weight\":";
    append_double(out, plan.rounds_slow_weight);
    out += ",\"link_pressure\":";
    out += plan.link_pressure ? "true" : "false";
    out += "},\"unavailable_fields\":[\"runtime_hook\",\"residency_mutation\","
           "\"planner_plan_result\",\"calibrated_latency\",\"measured_tps\"]}\n";
    return out;
}

}  // namespace basalt::core
