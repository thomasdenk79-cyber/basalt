// src/core/qwen4_measured_cost_report.cpp - canonical JSON renderer for the
// CBO-06 Qwen4 measured-cost input adapter result.
#include "basalt/core/qwen4_measured_cost_report.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-qwen4-measured-cost-report-v1";

void append_string(std::string& out, const std::string& value) {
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

void append_bool(std::string& out, bool value) {
    out += value ? "true" : "false";
}

void append_u64(std::string& out, uint64_t value) {
    out += std::to_string(value);
}

bool append_finite_double(std::string& out, double value) {
    if (!std::isfinite(value)) return false;
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return false;
    out.append(buffer, result.ptr);
    return true;
}

const char* phase_code(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return nullptr;
}

const char* candidate_kind_code(CostCandidateKind kind) {
    switch (kind) {
        case CostCandidateKind::local: return "local";
        case CostCandidateKind::host_to_gpu: return "host_to_gpu";
        case CostCandidateKind::cpu_execution: return "cpu_execution";
        case CostCandidateKind::peer_execution: return "peer_execution";
        case CostCandidateKind::peer_weight_copy: return "peer_weight_copy";
    }
    return nullptr;
}

bool validate_result_shape(const Qwen4TierViewInput& input,
                           const Qwen4MeasuredCostConfig& config,
                           const Qwen4MeasuredCostResult& result,
                           std::string& err) {
    const char* phase = phase_code(config.phase);
    if (phase == nullptr || phase_code(config.route_template.phase) == nullptr) {
        err = "invalid selected phase";
        return false;
    }
    if (!result.valid || !result.owner.valid || !result.plan.valid) {
        err = "builder result is not valid";
        return false;
    }
    if (result.stats_generation != config.expected_stats_generation ||
        result.stats_epoch != config.expected_stats_epoch ||
        result.system_generation != config.expected_system_generation ||
        result.system_stats_epoch != config.expected_system_stats_epoch) {
        err = "result snapshot echo mismatch";
        return false;
    }
    if (result.owner.model_id != input.model_id ||
        result.owner.layout_id != input.layout_id ||
        result.owner.stats_epoch != input.stats_epoch ||
        result.owner.placement_generation != input.placement_generation ||
        result.owner.usage_generation != input.usage_generation ||
        result.owner.stats_generation != input.stats_generation ||
        result.owner.budget_generation != input.budget_generation) {
        err = "owner snapshot echo mismatch";
        return false;
    }
    if (result.request.config.policy != config.adapter.plan.policy ||
        result.request.stats_generation != config.adapter.expected_stats_generation ||
        result.request.expected_stats_generation != config.adapter.expected_stats_generation ||
        result.request.budget_generation != config.adapter.expected_budget_generation ||
        result.request.expected_budget_generation != config.adapter.expected_budget_generation) {
        err = "request echo mismatch";
        return false;
    }
    if (result.plan.policy != result.request.config.policy ||
        result.plan.stats_generation != result.request.stats_generation ||
        result.plan.budget_generation != result.request.budget_generation) {
        err = "plan echo mismatch";
        return false;
    }
    if (result.rows.size() != result.request.experts.size()) {
        err = "result row count mismatch";
        return false;
    }
    for (size_t i = 0; i < result.rows.size(); ++i) {
        const Qwen4MeasuredCostRow& row = result.rows[i];
        const ExpertPlanExpert& request_row = result.request.experts[i];
        if (row.layer_id != request_row.layer_id ||
            row.expert_id != request_row.expert_id ||
            row.priced.layer_id != request_row.layer_id ||
            row.priced.expert_id != request_row.expert_id ||
            row.priced.device_id != request_row.device_id ||
            !row.estimate.valid ||
            cost_reason_code(row.estimate.reason) == nullptr) {
            err = "result row binding mismatch";
            return false;
        }
        if (row.estimate.candidates.size() != 5) {
            err = "result estimate candidate count mismatch";
            return false;
        }
        for (const CandidateCost& candidate : row.estimate.candidates) {
            if (candidate_kind_code(candidate.kind) == nullptr ||
                cost_reason_code(candidate.reason) == nullptr) {
                err = "unknown candidate kind or reason";
                return false;
            }
        }
    }
    if (result.plan.admits.size() != result.plan.admitted_count ||
        result.plan.evicts.size() != result.plan.evicted_count) {
        err = "plan move count mismatch";
        return false;
    }
    uint64_t admitted = 0;
    for (const ExpertPlanMove& move : result.plan.admits) {
        if (move.alloc_bytes > std::numeric_limits<uint64_t>::max() - admitted) {
            err = "admitted byte sum overflow";
            return false;
        }
        admitted += move.alloc_bytes;
    }
    uint64_t evicted = 0;
    for (const ExpertPlanMove& move : result.plan.evicts) {
        if (move.alloc_bytes > std::numeric_limits<uint64_t>::max() - evicted) {
            err = "evicted byte sum overflow";
            return false;
        }
        evicted += move.alloc_bytes;
    }
    if (admitted != result.plan.admitted_bytes ||
        evicted != result.plan.evicted_bytes) {
        err = "plan byte sum mismatch";
        return false;
    }
    if (result.plan.current_resident_bytes < result.plan.evicted_bytes ||
        result.plan.current_resident_bytes - result.plan.evicted_bytes >
            std::numeric_limits<uint64_t>::max() - result.plan.admitted_bytes ||
        result.plan.current_resident_bytes - result.plan.evicted_bytes +
                result.plan.admitted_bytes != result.plan.resulting_resident_bytes) {
        err = "plan resident byte accounting mismatch";
        return false;
    }
    for (const ExpertPlanDecision& decision : result.plan.shortlist) {
        const char* reason = expert_plan_reason_code(decision.reason);
        if (reason == nullptr || reason[0] == '\0') {
            err = "unknown shortlist reason";
            return false;
        }
    }
    if (expert_plan_policy_code(result.plan.policy) == nullptr ||
        expert_plan_reason_code(result.plan.reason) == nullptr) {
        err = "unknown policy or reason code";
        return false;
    }
    return true;
}

bool append_move(std::string& out, const ExpertPlanMove& move) {
    out += "{\"layer_id\":";
    append_u64(out, move.layer_id);
    out += ",\"expert_id\":";
    append_u64(out, move.expert_id);
    out += ",\"device_id\":";
    append_string(out, move.device_id);
    out += ",\"alloc_bytes\":";
    append_u64(out, move.alloc_bytes);
    out += ",\"score\":";
    if (!append_finite_double(out, move.score)) return false;
    out += ",\"net_gain_ns\":";
    if (!append_finite_double(out, move.net_gain_ns)) return false;
    out += "}";
    return true;
}

bool append_decision(std::string& out, const ExpertPlanDecision& decision) {
    out += "{\"layer_id\":";
    append_u64(out, decision.layer_id);
    out += ",\"expert_id\":";
    append_u64(out, decision.expert_id);
    out += ",\"device_id\":";
    append_string(out, decision.device_id);
    out += ",\"score\":";
    if (!append_finite_double(out, decision.score)) return false;
    out += ",\"reason\":";
    append_string(out, expert_plan_reason_code(decision.reason));
    out += "}";
    return true;
}

bool append_forecast(std::string& out, const DemandForecast& f) {
    out += "{\"weighted_heat_rows\":";
    if (!append_finite_double(out, f.weighted_heat_rows)) return false;
    out += ",\"rate_rows_per_round\":";
    if (!append_finite_double(out, f.rate_rows_per_round)) return false;
    out += ",\"presence_per_round\":";
    if (!append_finite_double(out, f.presence_per_round)) return false;
    out += ",\"expected_routed_rows\":";
    if (!append_finite_double(out, f.expected_routed_rows)) return false;
    out += ",\"expected_distinct_loads\":";
    if (!append_finite_double(out, f.expected_distinct_loads)) return false;
    out += ",\"cold_presence_probability\":";
    if (!append_finite_double(out, f.cold_presence_probability)) return false;
    out += ",\"confidence\":";
    if (!append_finite_double(out, f.confidence)) return false;
    out += ",\"low_confidence\":";
    append_bool(out, f.low_confidence);
    out += ",\"sample_count\":";
    append_u64(out, f.sample_count);
    out += "}";
    return true;
}

bool append_candidate(std::string& out, const CandidateCost& c) {
    out += "{\"kind\":";
    append_string(out, candidate_kind_code(c.kind));
    out += ",\"eligible\":";
    append_bool(out, c.eligible);
    out += ",\"reason\":";
    append_string(out, cost_reason_code(c.reason));
    out += ",\"low_confidence_fallback\":";
    append_bool(out, c.low_confidence_fallback);
    out += ",\"nominal_compute_ns\":";
    if (!append_finite_double(out, c.nominal_compute_ns)) return false;
    out += ",\"conservative_compute_ns\":";
    if (!append_finite_double(out, c.conservative_compute_ns)) return false;
    out += ",\"nominal_transfer_ns\":";
    if (!append_finite_double(out, c.nominal_transfer_ns)) return false;
    out += ",\"conservative_transfer_ns\":";
    if (!append_finite_double(out, c.conservative_transfer_ns)) return false;
    out += ",\"fixed_overhead_ns\":";
    append_u64(out, c.fixed_overhead_ns);
    out += ",\"nominal_ns\":";
    if (!append_finite_double(out, c.nominal_ns)) return false;
    out += ",\"conservative_ns\":";
    if (!append_finite_double(out, c.conservative_ns)) return false;
    out += ",\"selected_ns\":";
    if (!append_finite_double(out, c.selected_ns)) return false;
    out += ",\"uncertainty_ns\":";
    if (!append_finite_double(out, c.uncertainty_ns)) return false;
    out += ",\"horizon_selected_ns\":";
    if (!append_finite_double(out, c.horizon_selected_ns)) return false;
    out += ",\"transfer_bytes_per_load\":";
    if (!append_finite_double(out, c.transfer_bytes_per_load)) return false;
    out += ",\"total_transfer_bytes\":";
    if (!append_finite_double(out, c.total_transfer_bytes)) return false;
    out += ",\"workspace_bytes\":";
    append_u64(out, c.workspace_bytes);
    out += "}";
    return true;
}

bool append_estimate(std::string& out, const RouteCostEstimate& e) {
    out += "{\"valid\":";
    append_bool(out, e.valid);
    out += ",\"reason\":";
    append_string(out, cost_reason_code(e.reason));
    out += ",\"expected_distinct_loads\":";
    if (!append_finite_double(out, e.expected_distinct_loads)) return false;
    out += ",\"expected_routed_rows\":";
    if (!append_finite_double(out, e.expected_routed_rows)) return false;
    out += ",\"confidence\":";
    if (!append_finite_double(out, e.confidence)) return false;
    out += ",\"low_confidence_fallback\":";
    append_bool(out, e.low_confidence_fallback);
    out += ",\"candidates\":[";
    for (size_t i = 0; i < e.candidates.size(); ++i) {
        if (i != 0) out.push_back(',');
        if (!append_candidate(out, e.candidates[i])) return false;
    }
    out += "]}";
    return true;
}

bool append_priced(std::string& out, const ExpertPlanExpert& p) {
    out += "{\"layer_id\":" + std::to_string(p.layer_id);
    out += ",\"expert_id\":" + std::to_string(p.expert_id);
    out += ",\"device_id\":";
    append_string(out, p.device_id);
    out += ",\"alloc_bytes\":" + std::to_string(p.alloc_bytes);
    out += ",\"resident\":";
    append_bool(out, p.resident);
    out += ",\"pinned\":";
    append_bool(out, p.pinned);
    out += ",\"protected_hot\":";
    append_bool(out, p.protected_hot);
    out += ",\"in_use\":";
    append_bool(out, p.in_use);
    out += ",\"cooldown\":";
    append_bool(out, p.cooldown);
    out += ",\"last_used_round\":" + std::to_string(p.last_used_round);
    out += ",\"selected_rounds_total\":" + std::to_string(p.selected_rounds_total);
    out += ",\"static_priority\":";
    if (!append_finite_double(out, p.static_priority)) return false;
    out += ",\"heat_time_fast\":";
    if (!append_finite_double(out, p.heat_time_fast)) return false;
    out += ",\"heat_time_slow\":";
    if (!append_finite_double(out, p.heat_time_slow)) return false;
    out += ",\"heat_rounds_fast\":";
    if (!append_finite_double(out, p.heat_rounds_fast)) return false;
    out += ",\"heat_rounds_slow\":";
    if (!append_finite_double(out, p.heat_rounds_slow)) return false;
    out += ",\"benefit_ns\":";
    if (!append_finite_double(out, p.benefit_ns)) return false;
    out += ",\"migration_cost_ns\":";
    if (!append_finite_double(out, p.migration_cost_ns)) return false;
    out += ",\"uncertainty_ns\":";
    if (!append_finite_double(out, p.uncertainty_ns)) return false;
    out += ",\"cost_known\":";
    append_bool(out, p.cost_known);
    out += "}";
    return true;
}

bool append_row(std::string& out, const Qwen4MeasuredCostRow& row) {
    out += "{\"layer_id\":" + std::to_string(row.layer_id);
    out += ",\"expert_id\":" + std::to_string(row.expert_id);
    out += ",\"observed_rounds\":" + std::to_string(row.observed_rounds);
    out += ",\"forecast\":";
    if (!append_forecast(out, row.forecast)) return false;
    out += ",\"estimate\":";
    if (!append_estimate(out, row.estimate)) return false;
    out += ",\"priced\":";
    if (!append_priced(out, row.priced)) return false;
    out += "}";
    return true;
}

}  // namespace

const char* qwen4_measured_cost_report_schema_version() { return kSchema; }

bool render_qwen4_measured_cost_report_json(
    const Qwen4TierViewInput& input, const StatsSnapshot& stats,
    const SystemStatsSnapshot& system, const Qwen4MeasuredCostConfig& config,
    size_t max_bytes, std::string& out, std::string& err) {
    out.clear();
    err.clear();
    if (max_bytes == 0) {
        err = "max_bytes must be positive";
        return false;
    }
    Qwen4MeasuredCostResult result;
    if (!build_qwen4_measured_cost_plan(input, stats, system, config, result, err)) {
        if (err.empty()) err = "measured-cost builder failed";
        return false;
    }
    if (!validate_result_shape(input, config, result, err)) return false;

    const ExpertPlanConfig& plan_config = result.request.config;
    const ExpertPlan& plan = result.plan;
    const Qwen4OwnerSnapshot& owner = result.owner;

    std::string text;
    text.reserve(16384);
    text += "{\"schema\":";
    append_string(text, kSchema);
    text += ",\"scope\":\"offline-cpu-dry-no-hardware-tps\"";
    text += ",\"phase\":";
    append_string(text, phase_code(config.phase));
    text += ",\"provenance\":{\"stats_generation\":";
    append_u64(text, result.stats_generation);
    text += ",\"stats_epoch\":";
    append_u64(text, result.stats_epoch);
    text += ",\"system_generation\":";
    append_u64(text, result.system_generation);
    text += ",\"system_stats_epoch\":";
    append_u64(text, result.system_stats_epoch);
    text += "},\"owner\":{\"model_id\":";
    append_string(text, owner.model_id);
    text += ",\"layout_id\":";
    append_string(text, owner.layout_id);
    text += ",\"stats_epoch\":";
    append_u64(text, owner.stats_epoch);
    text += ",\"placement_generation\":";
    append_u64(text, owner.placement_generation);
    text += ",\"usage_generation\":";
    append_u64(text, owner.usage_generation);
    text += ",\"stats_generation\":";
    append_u64(text, owner.stats_generation);
    text += ",\"budget_generation\":";
    append_u64(text, owner.budget_generation);
    text += ",\"peer_usage_present\":";
    append_bool(text, owner.peer_usage_present);
    text += ",\"peer_traffic_fresh_available\":";
    append_bool(text, owner.peer_traffic_fresh_available);
    text += ",\"peer_fallback_to_usage\":";
    append_bool(text, owner.peer_fallback_to_usage);
    text += ",\"peer_adapt_decay_given\":";
    append_bool(text, owner.peer_adapt_decay_given);
    text += ",\"adapt_decay\":";
    if (!append_finite_double(text, owner.adapt_decay)) {
        err = "non-finite owner adapt_decay";
        return false;
    }
    text += ",\"peer_adapt_decay\":";
    if (!append_finite_double(text, owner.peer_adapt_decay)) {
        err = "non-finite owner peer_adapt_decay";
        return false;
    }
    text += ",\"row_count\":" + std::to_string(owner.rows.size()) + "}";
    text += ",\"route\":{\"model_id\":";
    append_string(text, config.route_template.model_id);
    text += ",\"phase\":";
    append_string(text, phase_code(config.route_template.phase));
    text += ",\"tensor_layout_id\":" + std::to_string(config.route_template.tensor_layout_id);
    text += ",\"quant_format\":" + std::to_string(static_cast<unsigned>(config.route_template.quant_format));
    text += ",\"rows_bucket\":" + std::to_string(config.route_template.rows_bucket);
    text += ",\"local_device_id\":";
    append_string(text, config.route_template.local_device_id);
    text += ",\"local_kernel_id\":" + std::to_string(config.route_template.local_kernel_id);
    text += ",\"local_operation\":" + std::to_string(config.route_template.local_operation);
    text += ",\"host_copy_enabled\":";
    append_bool(text, config.route_template.host_copy_enabled);
    text += ",\"host_unpack_ns\":" + std::to_string(config.route_template.host_unpack_ns);
    text += ",\"peer_sync_ns\":" + std::to_string(config.route_template.peer_sync_ns);
    text += ",\"cpu_sync_ns\":" + std::to_string(config.route_template.cpu_sync_ns) + "}";

    text += ",\"config\":{\"policy\":";
    append_string(text, expert_plan_policy_code(plan_config.policy));
    text += ",\"capacity_bytes\":" + std::to_string(plan_config.capacity_bytes);
    text += ",\"shortlist_limit\":" + std::to_string(plan_config.shortlist_limit);
    text += ",\"max_admissions\":" + std::to_string(plan_config.max_admissions);
    text += ",\"max_migration_bytes\":" + std::to_string(plan_config.max_migration_bytes);
    text += ",\"admit_hysteresis_ns\":";
    if (!append_finite_double(text, plan_config.admit_hysteresis_ns)) {
        err = "non-finite plan admit_hysteresis_ns";
        return false;
    }
    text += ",\"evict_hysteresis_ns\":";
    if (!append_finite_double(text, plan_config.evict_hysteresis_ns)) {
        err = "non-finite plan evict_hysteresis_ns";
        return false;
    }
    text += ",\"time_fast_weight\":";
    if (!append_finite_double(text, plan_config.time_fast_weight)) {
        err = "non-finite plan time_fast_weight";
        return false;
    }
    text += ",\"time_slow_weight\":";
    if (!append_finite_double(text, plan_config.time_slow_weight)) {
        err = "non-finite plan time_slow_weight";
        return false;
    }
    text += ",\"rounds_fast_weight\":";
    if (!append_finite_double(text, plan_config.rounds_fast_weight)) {
        err = "non-finite plan rounds_fast_weight";
        return false;
    }
    text += ",\"rounds_slow_weight\":";
    if (!append_finite_double(text, plan_config.rounds_slow_weight)) {
        err = "non-finite plan rounds_slow_weight";
        return false;
    }
    text += ",\"link_pressure\":";
    append_bool(text, plan_config.link_pressure);
    text += "}";

    text += ",\"plan\":{\"policy\":";
    append_string(text, expert_plan_policy_code(plan.policy));
    text += ",\"reason\":";
    append_string(text, expert_plan_reason_code(plan.reason));
    text += ",\"changed\":";
    append_bool(text, plan.changed);
    text += ",\"stats_generation\":" + std::to_string(plan.stats_generation);
    text += ",\"budget_generation\":" + std::to_string(plan.budget_generation);
    text += ",\"current_resident_bytes\":" + std::to_string(plan.current_resident_bytes);
    text += ",\"resulting_resident_bytes\":" + std::to_string(plan.resulting_resident_bytes);
    text += ",\"admitted_bytes\":" + std::to_string(plan.admitted_bytes);
    text += ",\"evicted_bytes\":" + std::to_string(plan.evicted_bytes);
    text += ",\"baseline_value_ns\":";
    if (!append_finite_double(text, plan.baseline_value_ns)) {
        err = "non-finite plan baseline_value_ns";
        return false;
    }
    text += ",\"planned_value_ns\":";
    if (!append_finite_double(text, plan.planned_value_ns)) {
        err = "non-finite plan planned_value_ns";
        return false;
    }
    text += ",\"migration_cost_ns\":";
    if (!append_finite_double(text, plan.migration_cost_ns)) {
        err = "non-finite plan migration_cost_ns";
        return false;
    }
    text += ",\"net_gain_ns\":";
    if (!append_finite_double(text, plan.net_gain_ns)) {
        err = "non-finite plan net_gain_ns";
        return false;
    }
    text += ",\"admitted_count\":" + std::to_string(plan.admitted_count);
    text += ",\"evicted_count\":" + std::to_string(plan.evicted_count);
    text += ",\"shortlist_count\":" + std::to_string(plan.shortlist_count);
    text += ",\"truncated_absent_count\":" + std::to_string(plan.truncated_absent_count);
    text += ",\"admits\":[";
    for (size_t i = 0; i < plan.admits.size(); ++i) {
        if (i != 0) text.push_back(',');
        if (!append_move(text, plan.admits[i])) {
            err = "non-finite admitted move number";
            return false;
        }
    }
    text += "],\"evicts\":[";
    for (size_t i = 0; i < plan.evicts.size(); ++i) {
        if (i != 0) text.push_back(',');
        if (!append_move(text, plan.evicts[i])) {
            err = "non-finite evicted move number";
            return false;
        }
    }
    text += "],\"shortlist\":[";
    for (size_t i = 0; i < plan.shortlist.size(); ++i) {
        if (i != 0) text.push_back(',');
        if (!append_decision(text, plan.shortlist[i])) {
            err = "non-finite shortlist number";
            return false;
        }
    }
    text += "]}";

    text += ",\"rows\":[";
    for (size_t i = 0; i < result.rows.size(); ++i) {
        if (i != 0) text.push_back(',');
        if (!append_row(text, result.rows[i])) {
            err = "non-finite row number";
            return false;
        }
    }
    text += "]}";

    if (text.size() > max_bytes) {
        err = "rendered report exceeds max_bytes";
        return false;
    }
    out = std::move(text);
    return true;
}

}  // namespace basalt::core
