// src/core/trace_cost_plan_replay.cpp - chronological trace -> stats -> cost -> plan replay.
#include "basalt/core/trace_cost_plan_replay.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <system_error>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-trace-cost-plan-replay-v1";

struct ExpertKey {
    uint32_t layer = 0;
    uint32_t expert = 0;
    bool operator<(const ExpertKey& other) const {
        return layer < other.layer || (layer == other.layer && expert < other.expert);
    }
};

bool valid_phase(ExpertPhase phase) {
    return phase == ExpertPhase::prefill || phase == ExpertPhase::decode ||
           phase == ExpertPhase::verify || phase == ExpertPhase::draft;
}

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool build_catalog_map(const std::vector<TraceStatsExpertSpec>& catalog,
                       std::map<ExpertKey, uint64_t>& out, std::string& err) {
    out.clear();
    for (const TraceStatsExpertSpec& spec : catalog) {
        const ExpertKey key{spec.layer_id, spec.expert_id};
        if (!out.emplace(key, spec.alloc_bytes).second) {
            err = "trace catalog has duplicate (layer_id, expert_id)";
            return false;
        }
    }
    return true;
}

bool validate_demand_params(const DemandFitParams& demand, std::string& err) {
    if (!finite_nonneg(demand.fast_time_weight) || !finite_nonneg(demand.slow_time_weight) ||
        !finite_nonneg(demand.fast_rounds_weight) || !finite_nonneg(demand.slow_rounds_weight)) {
        err = "demand weights must be finite and >=0";
        return false;
    }
    const double weight_sum = demand.fast_time_weight + demand.slow_time_weight +
                              demand.fast_rounds_weight + demand.slow_rounds_weight;
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
        err = "demand weight sum must be >0 and finite";
        return false;
    }
    if (!finite_nonneg(demand.layer_prior_rows_per_round) ||
        !(demand.prior_strength > 0.0) || !std::isfinite(demand.prior_strength) ||
        demand.forecast_horizon_rounds == 0) {
        err = "demand prior/horizon parameters invalid";
        return false;
    }
    if (!std::isfinite(demand.cold_per_request_probability) ||
        demand.cold_per_request_probability < 0.0 ||
        demand.cold_per_request_probability > 1.0) {
        err = "cold per-request probability must be finite in [0,1]";
        return false;
    }
    if (!(demand.min_confidence > 0.0) || demand.min_confidence > 1.0 ||
        !std::isfinite(demand.min_confidence)) {
        err = "min_confidence must be finite in (0,1]";
        return false;
    }
    return true;
}

bool validate_request(const TraceCostPlanReplayRequest& request,
                      const SystemStatsSnapshot& system, const TraceIdentity& identity,
                      const std::map<ExpertKey, uint64_t>& catalog, std::string& err) {
    if (!valid_phase(request.phase)) {
        err = "request phase is invalid";
        return false;
    }
    if (!(request.estimator.min_confidence > 0.0) ||
        !(request.estimator.min_confidence <= 1.0) ||
        !std::isfinite(request.estimator.min_confidence)) {
        err = "estimator min_confidence must be finite in (0,1]";
        return false;
    }
    if (request.estimator.min_confidence != request.demand.min_confidence) {
        err = "estimator and demand min_confidence must match";
        return false;
    }
    // Validate demand fit parameters independent of segment contents: without this
    // an invalid demand config would be accepted whenever the selected phase has zero
    // observed rows in every segment because forecast_demand_from_stats never runs.
    if (!validate_demand_params(request.demand, err)) {
        return false;
    }
    if (system.topology_hash != identity.topology_hash) {
        err = "system snapshot topology_hash does not match trace identity";
        return false;
    }
    if (system.engine_commit != identity.engine_commit) {
        err = "system snapshot engine_commit does not match trace identity";
        return false;
    }
    if (request.experts.empty()) {
        err = "at least one expert spec is required";
        return false;
    }

    std::map<ExpertKey, bool> seen;
    std::string device_id;
    for (const TraceCostExpertSpec& spec : request.experts) {
        const ExpertKey key{spec.layer_id, spec.expert_id};
        if (!seen.emplace(key, true).second) {
            err = "duplicate expert spec key (layer_id, expert_id)";
            return false;
        }
        if (spec.plan_row.layer_id != spec.layer_id ||
            spec.plan_row.expert_id != spec.expert_id) {
            err = "expert spec key does not match plan_row key";
            return false;
        }
        if (spec.plan_row.device_id.empty()) {
            err = "plan_row device_id must be non-empty";
            return false;
        }
        if (device_id.empty()) {
            device_id = spec.plan_row.device_id;
        } else if (spec.plan_row.device_id != device_id) {
            err = "all expert specs must share one plan_row device_id";
            return false;
        }
        if (spec.plan_row.alloc_bytes == 0) {
            err = "plan_row alloc_bytes must be > 0";
            return false;
        }
        const auto catalog_it = catalog.find(key);
        if (catalog_it == catalog.end()) {
            err = "expert spec key is missing from the trace catalog";
            return false;
        }
        if (catalog_it->second != spec.plan_row.alloc_bytes) {
            err = "plan_row alloc_bytes must equal the trace catalog alloc_bytes";
            return false;
        }
        if (!finite_nonneg(spec.plan_row.static_priority)) {
            err = "plan_row static_priority must be finite and >= 0";
            return false;
        }
        if (spec.plan_row.pinned && !spec.plan_row.resident) {
            err = "plan_row pinned expert must be resident";
            return false;
        }
        if (spec.route.phase != request.phase) {
            err = "route phase must equal the selected replay phase";
            return false;
        }
        if (spec.route.model_id != identity.model_id) {
            err = "route model_id must equal the trace identity model_id";
            return false;
        }
        RouteCostRequest probe = spec.route;
        probe.expected_distinct_loads = 1.0;
        probe.expected_routed_rows = 1.0;
        probe.confidence = 0.0;
        std::string route_err;
        if (!validate_route_request(probe, system, request.estimator, route_err)) {
            err = "route template invalid: " + route_err;
            return false;
        }
    }

    // Validate the planner configuration once, independent of segment contents.
    ExpertPlanRequest plan_probe;
    plan_probe.config = request.plan;
    plan_probe.stats_generation = 1;
    plan_probe.expected_stats_generation = 1;
    plan_probe.budget_generation = request.budget_generation;
    plan_probe.expected_budget_generation = request.expected_budget_generation;
    std::string plan_err;
    if (!validate_plan_request(plan_probe, plan_err)) {
        err = "planner configuration invalid: " + plan_err;
        return false;
    }
    return true;
}

bool process_segment(const TraceStatsSegment& segment,
                     const TraceCostPlanReplayRequest& request,
                     const SystemStatsSnapshot& system,
                     const std::map<ExpertKey, const TraceCostExpertSpec*>& spec_by_key,
                     TraceCostPlanSegment& out_segment, std::string& err) {
    out_segment = TraceCostPlanSegment{};
    out_segment.stats_generation = segment.snapshot.generation;
    out_segment.stats_epoch = segment.snapshot.epoch;

    std::map<uint32_t, uint64_t> rounds_by_layer;
    for (const ExpertRoundStats& round : segment.snapshot.rounds) {
        if (round.phase != request.phase) continue;
        if (round.round_id == 0) {
            err = "segment round row has zero round_id";
            return false;
        }
        if (!rounds_by_layer.emplace(round.layer_id, round.round_id).second) {
            err = "segment has duplicate round rows for one layer/phase";
            return false;
        }
    }

    std::vector<const ExpertStats*> rows;
    for (const ExpertStats& row : segment.snapshot.experts) {
        if (row.phase == request.phase) rows.push_back(&row);
    }
    std::sort(rows.begin(), rows.end(), [](const ExpertStats* a, const ExpertStats* b) {
        if (a->layer_id != b->layer_id) return a->layer_id < b->layer_id;
        return a->expert_id < b->expert_id;
    });

    ExpertPlanRequest base;
    base.config = request.plan;
    base.stats_generation = segment.snapshot.generation;
    base.expected_stats_generation = segment.snapshot.generation;
    base.budget_generation = request.budget_generation;
    base.expected_budget_generation = request.expected_budget_generation;
    base.experts.reserve(rows.size());

    std::vector<RouteCostEstimate> estimates;
    estimates.reserve(rows.size());

    for (const ExpertStats* row : rows) {
        const ExpertKey key{row->layer_id, row->expert_id};
        const auto spec_it = spec_by_key.find(key);
        if (spec_it == spec_by_key.end()) {
            err = "observed expert row is missing from the caller specs";
            return false;
        }
        const TraceCostExpertSpec& spec = *spec_it->second;
        const auto round_it = rounds_by_layer.find(row->layer_id);
        if (round_it == rounds_by_layer.end()) {
            err = "observed expert row has no matching (layer, phase) round row";
            return false;
        }

        TraceCostExpertResult result;
        result.layer_id = row->layer_id;
        result.expert_id = row->expert_id;
        result.observed_rounds = round_it->second;

        if (!forecast_demand_from_stats(*row, result.observed_rounds, request.demand,
                                        result.forecast, err)) {
            out_segment = TraceCostPlanSegment{};
            return false;
        }
        RouteCostRequest route = spec.route;
        route.expected_distinct_loads = result.forecast.expected_distinct_loads;
        route.expected_routed_rows = result.forecast.expected_routed_rows;
        route.confidence = result.forecast.confidence;
        if (!estimate_route_cost(route, system, request.estimator, result.estimate, err)) {
            out_segment = TraceCostPlanSegment{};
            return false;
        }
        ExpertPlanExpert row_in = spec.plan_row;
        if (!apply_expert_stats_to_plan_expert(*row, row_in, err)) {
            out_segment = TraceCostPlanSegment{};
            return false;
        }
        if (!price_plan_expert_from_cost(row_in, result.estimate, result.priced, err)) {
            out_segment = TraceCostPlanSegment{};
            return false;
        }
        base.experts.push_back(std::move(row_in));
        estimates.push_back(result.estimate);
        out_segment.experts.push_back(std::move(result));
    }

    ExpertPlanRequest wired;
    if (!wire_plan_request_from_costs(base, estimates, wired, err)) {
        out_segment = TraceCostPlanSegment{};
        return false;
    }
    if (!plan_expert_residency(wired, out_segment.plan, err)) {
        out_segment = TraceCostPlanSegment{};
        return false;
    }
    return true;
}

const char* phase_code(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return "unknown";
}

const char* candidate_kind_code(CostCandidateKind kind) {
    switch (kind) {
        case CostCandidateKind::local: return "local";
        case CostCandidateKind::host_to_gpu: return "host_to_gpu";
        case CostCandidateKind::cpu_execution: return "cpu_execution";
        case CostCandidateKind::peer_execution: return "peer_execution";
        case CostCandidateKind::peer_weight_copy: return "peer_weight_copy";
    }
    return "unknown";
}

void append_u64(std::string& out, uint64_t value) { out += std::to_string(value); }

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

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

void append_key(std::string& out, const char* key, bool& first) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    out += key;
    out += "\":";
}

void append_u64_field(std::string& out, const char* key, uint64_t value, bool& first) {
    append_key(out, key, first);
    append_u64(out, value);
}

void append_bool_field(std::string& out, const char* key, bool value, bool& first) {
    append_key(out, key, first);
    append_bool(out, value);
}

void append_double_field(std::string& out, const char* key, double value, bool& first) {
    append_key(out, key, first);
    append_double(out, value);
}

void append_string_field(std::string& out, const char* key, const std::string& value,
                         bool& first) {
    append_key(out, key, first);
    append_json_string(out, value);
}

void append_identity(std::string& out, const TraceIdentity& identity) {
    out += "{\"model_id\":";
    append_json_string(out, identity.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, identity.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, identity.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, identity.topology_hash);
    out += ",\"run_id\":";
    append_json_string(out, identity.run_id);
    out += '}';
}

void append_replay_config(std::string& out, const ReplayConfig& config) {
    out += "{\"split_train_pct\":";
    append_u64(out, config.split.train);
    out += ",\"split_validation_pct\":";
    append_u64(out, config.split.validation);
    out += ",\"split_holdout_pct\":";
    append_u64(out, config.split.holdout);
    out += ",\"seed\":";
    append_u64(out, config.seed);
    out += ",\"max_rounds\":";
    append_u64(out, config.max_rounds);
    out += ",\"max_events\":";
    append_u64(out, config.max_events);
    out += ",\"max_string_bytes\":";
    append_u64(out, config.max_string_bytes);
    out += '}';
}

void append_expert_stats(std::string& out, const ExpertStats& row) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", row.layer_id, first);
    append_u64_field(out, "expert_id", row.expert_id, first);
    append_key(out, "phase", first);
    append_json_string(out, phase_code(row.phase));
    append_u64_field(out, "selected_rows_total", row.selected_rows_total, first);
    append_u64_field(out, "selected_rounds_total", row.selected_rounds_total, first);
    append_u64_field(out, "compute_rows_total", row.compute_rows_total, first);
    append_u64_field(out, "last_used_round", row.last_used_round, first);
    append_double_field(out, "heat_time_fast", row.heat_time_fast, first);
    append_double_field(out, "heat_time_slow", row.heat_time_slow, first);
    append_double_field(out, "heat_rounds_fast", row.heat_rounds_fast, first);
    append_double_field(out, "heat_rounds_slow", row.heat_rounds_slow, first);
    append_u64_field(out, "alloc_bytes", row.alloc_bytes, first);
    append_u64_field(out, "sample_count", row.sample_count, first);
    append_double_field(out, "confidence", row.confidence, first);
    out.push_back('}');
}

void append_round_stats(std::string& out, const ExpertRoundStats& row) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", row.layer_id, first);
    append_key(out, "phase", first);
    append_json_string(out, phase_code(row.phase));
    append_u64_field(out, "round_id", row.round_id, first);
    append_key(out, "elapsed_ns", first);
    if (row.elapsed_ns) {
        append_u64(out, *row.elapsed_ns);
    } else {
        out += "null";
    }
    out.push_back('}');
}

void append_stats_snapshot(std::string& out, const TraceStatsSnapshot& snapshot) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "generation", snapshot.generation, first);
    append_u64_field(out, "epoch", snapshot.epoch, first);
    append_u64_field(out, "overflow_count", snapshot.overflow_count, first);
    append_key(out, "experts", first);
    out.push_back('[');
    for (size_t i = 0; i < snapshot.experts.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_expert_stats(out, snapshot.experts[i]);
    }
    out.push_back(']');
    append_key(out, "rounds", first);
    out.push_back('[');
    for (size_t i = 0; i < snapshot.rounds.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_round_stats(out, snapshot.rounds[i]);
    }
    out.push_back(']');
    out.push_back('}');
}

void append_stats_segment(std::string& out, const TraceStatsSegment& segment) {
    out.push_back('{');
    bool first = true;
    append_key(out, "snapshot", first);
    append_stats_snapshot(out, segment.snapshot);
    append_u64_field(out, "round_count", segment.round_count, first);
    append_u64_field(out, "empty_round_count", segment.empty_round_count, first);
    append_u64_field(out, "route_event_count", segment.route_event_count, first);
    append_u64_field(out, "routed_rows_total", segment.routed_rows_total, first);
    out.push_back('}');
}

void append_stats_report(std::string& out, const TraceStatsReplayReport& report) {
    out.push_back('{');
    bool first = true;
    append_key(out, "identity", first);
    append_identity(out, report.identity);
    append_u64_field(out, "stats_epoch", report.stats_epoch, first);
    append_u64_field(out, "placement_generation", report.placement_generation, first);
    append_string_field(out, "source", report.source_label, first);
    append_bool_field(out, "synthetic_fixture", report.synthetic_fixture, first);
    append_u64_field(out, "trace_dropped_events", report.trace_dropped_events, first);
    append_bool_field(out, "trace_complete", report.trace_complete, first);
    append_key(out, "replay_config", first);
    append_replay_config(out, report.replay_config);
    append_key(out, "clock_mode", first);
    append_json_string(out, trace_stats_clock_mode_code(report.clock_mode));
    append_u64_field(out, "catalog_size", report.catalog_size, first);
    append_key(out, "segments", first);
    out += "{\"train\":";
    append_stats_segment(out, report.train);
    out += ",\"validation\":";
    append_stats_segment(out, report.validation);
    out += ",\"holdout\":";
    append_stats_segment(out, report.holdout);
    out += ",\"total\":";
    append_stats_segment(out, report.total);
    out.push_back('}');
    out.push_back('}');
}

void append_forecast(std::string& out, const DemandForecast& forecast) {
    out.push_back('{');
    bool first = true;
    append_double_field(out, "weighted_heat_rows", forecast.weighted_heat_rows, first);
    append_double_field(out, "rate_rows_per_round", forecast.rate_rows_per_round, first);
    append_double_field(out, "presence_per_round", forecast.presence_per_round, first);
    append_double_field(out, "expected_routed_rows", forecast.expected_routed_rows, first);
    append_double_field(out, "expected_distinct_loads", forecast.expected_distinct_loads, first);
    append_double_field(out, "cold_presence_probability",
                        forecast.cold_presence_probability, first);
    append_double_field(out, "confidence", forecast.confidence, first);
    append_bool_field(out, "low_confidence", forecast.low_confidence, first);
    append_u64_field(out, "sample_count", forecast.sample_count, first);
    out.push_back('}');
}

void append_candidate(std::string& out, const CandidateCost& candidate) {
    out.push_back('{');
    bool first = true;
    append_key(out, "kind", first);
    append_json_string(out, candidate_kind_code(candidate.kind));
    append_bool_field(out, "eligible", candidate.eligible, first);
    append_key(out, "reason", first);
    append_json_string(out, cost_reason_code(candidate.reason));
    append_bool_field(out, "low_confidence_fallback", candidate.low_confidence_fallback,
                      first);
    append_double_field(out, "nominal_compute_ns", candidate.nominal_compute_ns, first);
    append_double_field(out, "conservative_compute_ns", candidate.conservative_compute_ns,
                        first);
    append_double_field(out, "nominal_transfer_ns", candidate.nominal_transfer_ns, first);
    append_double_field(out, "conservative_transfer_ns", candidate.conservative_transfer_ns,
                        first);
    append_u64_field(out, "fixed_overhead_ns", candidate.fixed_overhead_ns, first);
    append_double_field(out, "nominal_ns", candidate.nominal_ns, first);
    append_double_field(out, "conservative_ns", candidate.conservative_ns, first);
    append_double_field(out, "selected_ns", candidate.selected_ns, first);
    append_double_field(out, "uncertainty_ns", candidate.uncertainty_ns, first);
    append_double_field(out, "horizon_selected_ns", candidate.horizon_selected_ns, first);
    append_double_field(out, "transfer_bytes_per_load", candidate.transfer_bytes_per_load,
                        first);
    append_double_field(out, "total_transfer_bytes", candidate.total_transfer_bytes, first);
    append_u64_field(out, "workspace_bytes", candidate.workspace_bytes, first);
    out.push_back('}');
}

void append_estimate(std::string& out, const RouteCostEstimate& estimate) {
    out.push_back('{');
    bool first = true;
    append_bool_field(out, "valid", estimate.valid, first);
    append_key(out, "reason", first);
    append_json_string(out, cost_reason_code(estimate.reason));
    append_double_field(out, "expected_distinct_loads", estimate.expected_distinct_loads,
                        first);
    append_double_field(out, "expected_routed_rows", estimate.expected_routed_rows, first);
    append_double_field(out, "confidence", estimate.confidence, first);
    append_bool_field(out, "low_confidence_fallback", estimate.low_confidence_fallback,
                      first);
    append_key(out, "candidates", first);
    out.push_back('[');
    for (size_t i = 0; i < estimate.candidates.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_candidate(out, estimate.candidates[i]);
    }
    out.push_back(']');
    out.push_back('}');
}

void append_plan_expert(std::string& out, const ExpertPlanExpert& row) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", row.layer_id, first);
    append_u64_field(out, "expert_id", row.expert_id, first);
    append_string_field(out, "device_id", row.device_id, first);
    append_u64_field(out, "alloc_bytes", row.alloc_bytes, first);
    append_bool_field(out, "resident", row.resident, first);
    append_bool_field(out, "pinned", row.pinned, first);
    append_bool_field(out, "protected_hot", row.protected_hot, first);
    append_bool_field(out, "in_use", row.in_use, first);
    append_bool_field(out, "cooldown", row.cooldown, first);
    append_u64_field(out, "last_used_round", row.last_used_round, first);
    append_u64_field(out, "selected_rounds_total", row.selected_rounds_total, first);
    append_double_field(out, "static_priority", row.static_priority, first);
    append_double_field(out, "heat_time_fast", row.heat_time_fast, first);
    append_double_field(out, "heat_time_slow", row.heat_time_slow, first);
    append_double_field(out, "heat_rounds_fast", row.heat_rounds_fast, first);
    append_double_field(out, "heat_rounds_slow", row.heat_rounds_slow, first);
    append_double_field(out, "benefit_ns", row.benefit_ns, first);
    append_double_field(out, "migration_cost_ns", row.migration_cost_ns, first);
    append_double_field(out, "uncertainty_ns", row.uncertainty_ns, first);
    append_bool_field(out, "cost_known", row.cost_known, first);
    out.push_back('}');
}

void append_plan_move(std::string& out, const ExpertPlanMove& move) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", move.layer_id, first);
    append_u64_field(out, "expert_id", move.expert_id, first);
    append_string_field(out, "device_id", move.device_id, first);
    append_u64_field(out, "alloc_bytes", move.alloc_bytes, first);
    append_double_field(out, "score", move.score, first);
    append_double_field(out, "net_gain_ns", move.net_gain_ns, first);
    out.push_back('}');
}

void append_plan_decision(std::string& out, const ExpertPlanDecision& decision) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", decision.layer_id, first);
    append_u64_field(out, "expert_id", decision.expert_id, first);
    append_string_field(out, "device_id", decision.device_id, first);
    append_double_field(out, "score", decision.score, first);
    append_key(out, "reason", first);
    append_json_string(out, expert_plan_reason_code(decision.reason));
    out.push_back('}');
}

void append_plan(std::string& out, const ExpertPlan& plan) {
    out.push_back('{');
    bool first = true;
    append_bool_field(out, "valid", plan.valid, first);
    append_key(out, "policy", first);
    append_json_string(out, expert_plan_policy_code(plan.policy));
    append_key(out, "reason", first);
    append_json_string(out, expert_plan_reason_code(plan.reason));
    append_bool_field(out, "changed", plan.changed, first);
    append_u64_field(out, "stats_generation", plan.stats_generation, first);
    append_u64_field(out, "budget_generation", plan.budget_generation, first);
    append_u64_field(out, "current_resident_bytes", plan.current_resident_bytes, first);
    append_u64_field(out, "resulting_resident_bytes", plan.resulting_resident_bytes, first);
    append_u64_field(out, "admitted_bytes", plan.admitted_bytes, first);
    append_u64_field(out, "evicted_bytes", plan.evicted_bytes, first);
    append_double_field(out, "baseline_value_ns", plan.baseline_value_ns, first);
    append_double_field(out, "planned_value_ns", plan.planned_value_ns, first);
    append_double_field(out, "migration_cost_ns", plan.migration_cost_ns, first);
    append_double_field(out, "net_gain_ns", plan.net_gain_ns, first);
    append_u64_field(out, "admitted_count", plan.admitted_count, first);
    append_u64_field(out, "evicted_count", plan.evicted_count, first);
    append_u64_field(out, "shortlist_count", plan.shortlist_count, first);
    append_u64_field(out, "truncated_absent_count", plan.truncated_absent_count, first);
    append_key(out, "admits", first);
    out.push_back('[');
    for (size_t i = 0; i < plan.admits.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_plan_move(out, plan.admits[i]);
    }
    out.push_back(']');
    append_key(out, "evicts", first);
    out.push_back('[');
    for (size_t i = 0; i < plan.evicts.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_plan_move(out, plan.evicts[i]);
    }
    out.push_back(']');
    append_key(out, "shortlist", first);
    out.push_back('[');
    for (size_t i = 0; i < plan.shortlist.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_plan_decision(out, plan.shortlist[i]);
    }
    out.push_back(']');
    out.push_back('}');
}

void append_cost_expert(std::string& out, const TraceCostExpertResult& result) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "layer_id", result.layer_id, first);
    append_u64_field(out, "expert_id", result.expert_id, first);
    append_u64_field(out, "observed_rounds", result.observed_rounds, first);
    append_key(out, "forecast", first);
    append_forecast(out, result.forecast);
    append_key(out, "estimate", first);
    append_estimate(out, result.estimate);
    append_key(out, "priced", first);
    append_plan_expert(out, result.priced);
    out.push_back('}');
}

void append_cost_segment(std::string& out, const TraceCostPlanSegment& segment) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "stats_generation", segment.stats_generation, first);
    append_u64_field(out, "stats_epoch", segment.stats_epoch, first);
    append_key(out, "experts", first);
    out.push_back('[');
    for (size_t i = 0; i < segment.experts.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_cost_expert(out, segment.experts[i]);
    }
    out.push_back(']');
    append_key(out, "plan", first);
    append_plan(out, segment.plan);
    out.push_back('}');
}

}  // namespace

const char* trace_cost_plan_schema_version() { return kSchema; }

bool replay_trace_cost_plan(const TraceLog& log, const TraceExpectation& expected,
                            const TraceCostPlanReplayRequest& request,
                            const SystemStatsSnapshot& system,
                            const std::string& source_label, bool synthetic_fixture,
                            TraceCostPlanReplayReport& out, std::string& err) {
    out = TraceCostPlanReplayReport{};
    err.clear();

    TraceStatsReplayReport stats_report;
    if (!replay_trace_expert_stats(log, expected, request.stats, source_label,
                                   synthetic_fixture, stats_report, err)) {
        return false;
    }

    std::map<ExpertKey, uint64_t> catalog;
    if (!build_catalog_map(request.stats.catalog, catalog, err)) {
        return false;
    }
    if (!validate_request(request, system, stats_report.identity, catalog, err)) {
        return false;
    }

    std::map<ExpertKey, const TraceCostExpertSpec*> spec_by_key;
    for (const TraceCostExpertSpec& spec : request.experts) {
        spec_by_key.emplace(ExpertKey{spec.layer_id, spec.expert_id}, &spec);
    }

    TraceCostPlanReplayReport report;
    report.identity = stats_report.identity;
    report.stats_epoch = stats_report.stats_epoch;
    report.placement_generation = stats_report.placement_generation;
    report.source_label = stats_report.source_label;
    report.synthetic_fixture = stats_report.synthetic_fixture;
    report.trace_dropped_events = stats_report.trace_dropped_events;
    report.trace_complete = stats_report.trace_complete;
    report.replay_config = stats_report.replay_config;
    report.clock_mode = stats_report.clock_mode;
    report.catalog_size = stats_report.catalog_size;
    report.phase = request.phase;
    report.budget_generation = request.budget_generation;
    report.expected_budget_generation = request.expected_budget_generation;
    report.stats = std::move(stats_report);

    if (!process_segment(report.stats.train, request, system, spec_by_key, report.train, err) ||
        !process_segment(report.stats.validation, request, system, spec_by_key,
                         report.validation, err) ||
        !process_segment(report.stats.holdout, request, system, spec_by_key, report.holdout,
                         err) ||
        !process_segment(report.stats.total, request, system, spec_by_key, report.total, err)) {
        return false;
    }
    out = std::move(report);
    return true;
}

std::string render_trace_cost_plan_replay_json(const TraceCostPlanReplayReport& report) {
    std::string out;
    out.reserve(4096);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"trace-cost-plan-replay-report\",\"scope\":"
           "\"cpu-offline-single-phase-trace-stats-cost-plan-no-hardware-tps\","
           "\"ordering\":\"canonical-segment-expert-order\",\"source\":";
    append_json_string(out, report.source_label);
    out += ",\"synthetic_fixture\":";
    append_bool(out, report.synthetic_fixture);
    out += ",\"trace_dropped_events\":";
    append_u64(out, report.trace_dropped_events);
    out += ",\"trace_complete\":";
    append_bool(out, report.trace_complete);
    out += ",\"identity\":";
    append_identity(out, report.identity);
    out += ",\"stats_epoch\":";
    append_u64(out, report.stats_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, report.placement_generation);
    out += ",\"replay_config\":";
    append_replay_config(out, report.replay_config);
    out += ",\"clock_mode\":";
    append_json_string(out, trace_stats_clock_mode_code(report.clock_mode));
    out += ",\"catalog_size\":";
    append_u64(out, report.catalog_size);
    out += ",\"phase\":";
    append_json_string(out, phase_code(report.phase));
    out += ",\"budget_generation\":";
    append_u64(out, report.budget_generation);
    out += ",\"expected_budget_generation\":";
    append_u64(out, report.expected_budget_generation);
    out += ",\"stats\":";
    append_stats_report(out, report.stats);
    out += ",\"segments\":{\"train\":";
    append_cost_segment(out, report.train);
    out += ",\"validation\":";
    append_cost_segment(out, report.validation);
    out += ",\"holdout\":";
    append_cost_segment(out, report.holdout);
    out += ",\"total\":";
    append_cost_segment(out, report.total);
    out += "}}\n";
    return out;
}

}  // namespace basalt::core
