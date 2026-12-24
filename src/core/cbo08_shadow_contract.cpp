// src/core/cbo08_shadow_contract.cpp - pure host-only CBO-08 shadow contract.
#include "basalt/core/cbo08_shadow_contract.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kConfigSchema = "cbo08-shadow-config-v1";
constexpr const char* kExplainSchema = "cbo08-shadow-explain-v1";
constexpr const char* kExecutionState = "shadow_only";

bool safe_token(const std::string& value) {
    if (value.empty() || value.size() > kCbo08MaxTokenBytes) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool finite_nonneg(double value) {
    return std::isfinite(value) && value >= 0.0 && !std::signbit(value);
}

bool finite_ratio(double value) {
    return finite_nonneg(value) && value <= 1.0;
}

bool valid_phase(ExpertPhase phase) {
    if (static_cast<unsigned>(phase) > static_cast<unsigned>(ExpertPhase::draft)) return false;
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

int phase_order(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return 0;
        case ExpertPhase::decode: return 1;
        case ExpertPhase::verify: return 2;
        case ExpertPhase::draft: return 3;
    }
    return -1;
}

bool valid_owner(ExpertCboShadowOwnerKind owner) {
    if (static_cast<unsigned>(owner) > static_cast<unsigned>(ExpertCboShadowOwnerKind::none))
        return false;
    switch (owner) {
        case ExpertCboShadowOwnerKind::unknown:
        case ExpertCboShadowOwnerKind::expert_tier:
        case ExpertCboShadowOwnerKind::peer_experts:
        case ExpertCboShadowOwnerKind::expert_cache:
        case ExpertCboShadowOwnerKind::qwen4_tier_adapter:
        case ExpertCboShadowOwnerKind::none:
            return true;
    }
    return false;
}

bool owner_is_real(ExpertCboShadowOwnerKind owner) {
    switch (owner) {
        case ExpertCboShadowOwnerKind::expert_tier:
        case ExpertCboShadowOwnerKind::peer_experts:
        case ExpertCboShadowOwnerKind::expert_cache:
        case ExpertCboShadowOwnerKind::qwen4_tier_adapter:
            return true;
        default:
            return false;
    }
}

bool valid_mode(ExpertCboShadowMode mode) {
    if (static_cast<unsigned>(mode) > static_cast<unsigned>(ExpertCboShadowMode::trace))
        return false;
    switch (mode) {
        case ExpertCboShadowMode::off:
        case ExpertCboShadowMode::minimal:
        case ExpertCboShadowMode::summary:
        case ExpertCboShadowMode::trace:
            return true;
    }
    return false;
}

bool valid_status(ExpertCboShadowStatus status) {
    if (static_cast<unsigned>(status) > static_cast<unsigned>(ExpertCboShadowStatus::unavailable))
        return false;
    switch (status) {
        case ExpertCboShadowStatus::ok:
        case ExpertCboShadowStatus::unavailable:
            return true;
    }
    return false;
}

bool valid_cost_reason(CostReason reason) {
    if (static_cast<unsigned>(reason) > static_cast<unsigned>(CostReason::not_requested))
        return false;
    switch (reason) {
        case CostReason::accept:
        case CostReason::insufficient_stats:
        case CostReason::unsupported_layout:
        case CostReason::peer_unavailable:
        case CostReason::stale_generation:
        case CostReason::not_requested:
            return true;
    }
    return false;
}

bool valid_plan_reason(ExpertPlanReason reason) {
    if (static_cast<unsigned>(reason) > static_cast<unsigned>(ExpertPlanReason::budget))
        return false;
    switch (reason) {
        case ExpertPlanReason::legacy:
        case ExpertPlanReason::accept:
        case ExpertPlanReason::no_gain:
        case ExpertPlanReason::insufficient_stats:
        case ExpertPlanReason::kv_pressure:
        case ExpertPlanReason::link_pressure:
        case ExpertPlanReason::cooldown:
        case ExpertPlanReason::protected_expert:
        case ExpertPlanReason::stale_generation:
        case ExpertPlanReason::budget:
            return true;
    }
    return false;
}

bool valid_plan_policy(ExpertPlanPolicy policy) {
    if (static_cast<unsigned>(policy) > static_cast<unsigned>(ExpertPlanPolicy::cost_per_byte))
        return false;
    switch (policy) {
        case ExpertPlanPolicy::no_op:
        case ExpertPlanPolicy::legacy_lru:
        case ExpertPlanPolicy::static_profile:
        case ExpertPlanPolicy::lfu:
        case ExpertPlanPolicy::decayed_heat:
        case ExpertPlanPolicy::cost_per_byte:
            return true;
    }
    return false;
}

bool valid_shadow_reason(ExpertCboShadowReason reason) {
    if (static_cast<unsigned>(reason) > static_cast<unsigned>(ExpertCboShadowReason::budget))
        return false;
    switch (reason) {
        case ExpertCboShadowReason::accept:
        case ExpertCboShadowReason::insufficient_stats:
        case ExpertCboShadowReason::unsupported_layout:
        case ExpertCboShadowReason::peer_unavailable:
        case ExpertCboShadowReason::stale_generation:
        case ExpertCboShadowReason::not_requested:
        case ExpertCboShadowReason::legacy:
        case ExpertCboShadowReason::no_gain:
        case ExpertCboShadowReason::kv_pressure:
        case ExpertCboShadowReason::link_pressure:
        case ExpertCboShadowReason::cooldown:
        case ExpertCboShadowReason::protected_expert:
        case ExpertCboShadowReason::budget:
            return true;
    }
    return false;
}

ExpertCboShadowReason shadow_reason_from_cost(CostReason reason) {
    switch (reason) {
        case CostReason::accept: return ExpertCboShadowReason::accept;
        case CostReason::insufficient_stats: return ExpertCboShadowReason::insufficient_stats;
        case CostReason::unsupported_layout: return ExpertCboShadowReason::unsupported_layout;
        case CostReason::peer_unavailable: return ExpertCboShadowReason::peer_unavailable;
        case CostReason::stale_generation: return ExpertCboShadowReason::stale_generation;
        case CostReason::not_requested: return ExpertCboShadowReason::not_requested;
    }
    return ExpertCboShadowReason::insufficient_stats;
}

ExpertCboShadowReason shadow_reason_from_plan(ExpertPlanReason reason) {
    switch (reason) {
        case ExpertPlanReason::legacy: return ExpertCboShadowReason::legacy;
        case ExpertPlanReason::accept: return ExpertCboShadowReason::accept;
        case ExpertPlanReason::no_gain: return ExpertCboShadowReason::no_gain;
        case ExpertPlanReason::insufficient_stats: return ExpertCboShadowReason::insufficient_stats;
        case ExpertPlanReason::kv_pressure: return ExpertCboShadowReason::kv_pressure;
        case ExpertPlanReason::link_pressure: return ExpertCboShadowReason::link_pressure;
        case ExpertPlanReason::cooldown: return ExpertCboShadowReason::cooldown;
        case ExpertPlanReason::protected_expert: return ExpertCboShadowReason::protected_expert;
        case ExpertPlanReason::stale_generation: return ExpertCboShadowReason::stale_generation;
        case ExpertPlanReason::budget: return ExpertCboShadowReason::budget;
    }
    return ExpertCboShadowReason::insufficient_stats;
}

bool unavailable_reason_allowed(ExpertCboShadowReason reason) {
    switch (reason) {
        case ExpertCboShadowReason::insufficient_stats:
        case ExpertCboShadowReason::unsupported_layout:
        case ExpertCboShadowReason::peer_unavailable:
        case ExpertCboShadowReason::stale_generation:
        case ExpertCboShadowReason::not_requested:
        case ExpertCboShadowReason::budget:
            return true;
        default:
            return false;
    }
}

bool plan_unavailable_reason_allowed(ExpertPlanReason reason) {
    return reason == ExpertPlanReason::insufficient_stats ||
           reason == ExpertPlanReason::stale_generation || reason == ExpertPlanReason::budget;
}

bool contains_phase(const std::vector<ExpertPhase>& phases, ExpertPhase phase) {
    for (const ExpertPhase candidate : phases)
        if (candidate == phase) return true;
    return false;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool validate_demand_params(const DemandFitParams& params, std::string& err) {
    if (!finite_nonneg(params.fast_time_weight) || !finite_nonneg(params.slow_time_weight) ||
        !finite_nonneg(params.fast_rounds_weight) || !finite_nonneg(params.slow_rounds_weight)) {
        err = "demand weights must be finite and >= 0";
        return false;
    }
    const double weight_sum = params.fast_time_weight + params.slow_time_weight +
                              params.fast_rounds_weight + params.slow_rounds_weight;
    if (!finite_nonneg(weight_sum) || !(weight_sum > 0.0)) {
        err = "demand weight sum must be finite and > 0";
        return false;
    }
    if (!finite_nonneg(params.layer_prior_rows_per_round) ||
        !(params.prior_strength > 0.0) || !std::isfinite(params.prior_strength) ||
        params.forecast_horizon_rounds == 0) {
        err = "demand prior/horizon parameters invalid";
        return false;
    }
    if (!finite_ratio(params.cold_per_request_probability)) {
        err = "cold per-request probability must be finite in [0,1]";
        return false;
    }
    if (!finite_ratio(params.min_confidence) || !(params.min_confidence > 0.0)) {
        err = "demand min_confidence must be finite in (0,1]";
        return false;
    }
    // Reuse the accepted cold fallback validation for extreme request counts.
    double ignored = 0.0;
    std::string cold_err;
    if (!cold_presence_probability(params.cold_per_request_probability, params.cold_requests,
                                   ignored, cold_err)) {
        err = "cold fallback parameters invalid";
        return false;
    }
    return true;
}

bool validate_estimator_config(const CostEstimatorConfig& config, std::string& err) {
    if (!finite_ratio(config.min_confidence) || !(config.min_confidence > 0.0)) {
        err = "estimator min_confidence must be finite in (0,1]";
        return false;
    }
    return true;
}

bool validate_plan_config(const ExpertPlanConfig& config, std::string& err) {
    if (!valid_plan_policy(config.policy)) {
        err = "unknown expert plan policy";
        return false;
    }
    if (config.capacity_bytes == 0) {
        err = "capacity_bytes must be > 0";
        return false;
    }
    if (config.shortlist_limit == 0 || config.shortlist_limit > kExpertPlanMaxShortlist) {
        err = "shortlist_limit out of range";
        return false;
    }
    if (!finite_nonneg(config.admit_hysteresis_ns) || !finite_nonneg(config.evict_hysteresis_ns)) {
        err = "admit/evict hysteresis must be finite and >= 0";
        return false;
    }
    if (!finite_nonneg(config.time_fast_weight) || !finite_nonneg(config.time_slow_weight) ||
        !finite_nonneg(config.rounds_fast_weight) || !finite_nonneg(config.rounds_slow_weight)) {
        err = "heat weights must be finite and >= 0";
        return false;
    }
    if (config.policy == ExpertPlanPolicy::decayed_heat) {
        const long double sum = static_cast<long double>(config.time_fast_weight) +
                                config.time_slow_weight + config.rounds_fast_weight +
                                config.rounds_slow_weight;
        if (!std::isfinite(sum) || !(sum > 0.0L)) {
            err = "decayed_heat requires finite positive heat-weight sum";
            return false;
        }
    }
    return true;
}

bool validate_route_estimate_shape(const RouteCostEstimate& estimate, std::string& err) {
    if (!estimate.valid) {
        err = "route estimate must be valid when supplied";
        return false;
    }
    if (!valid_cost_reason(estimate.reason) || !finite_ratio(estimate.confidence) ||
        !finite_nonneg(estimate.expected_distinct_loads) ||
        !finite_nonneg(estimate.expected_routed_rows)) {
        err = "route estimate fields invalid";
        return false;
    }
    return true;
}

bool validate_round_estimate_shape(const RoundCostEstimate& estimate, std::string& err) {
    if (!estimate.valid) {
        err = "round estimate must be valid when supplied";
        return false;
    }
    if (!valid_cost_reason(estimate.reason) || !finite_nonneg(estimate.critical_path_ns) ||
        !finite_nonneg(estimate.total_transfer_bytes) || estimate.route_count == 0) {
        err = "round estimate fields invalid";
        return false;
    }
    return true;
}

bool validate_plan_shape(const ExpertPlan& plan, std::string& err) {
    if (!plan.valid) {
        err = "plan must be valid when supplied";
        return false;
    }
    if (!valid_plan_policy(plan.policy) || !valid_plan_reason(plan.reason) ||
        !std::isfinite(plan.baseline_value_ns) || !std::isfinite(plan.planned_value_ns) ||
        !std::isfinite(plan.migration_cost_ns) || !std::isfinite(plan.net_gain_ns)) {
        err = "plan fields invalid";
        return false;
    }
    if (plan.admitted_count != plan.admits.size() || plan.evicted_count != plan.evicts.size() ||
        plan.shortlist_count != plan.shortlist.size()) {
        err = "plan counts do not match plan rows";
        return false;
    }
    uint64_t admitted_bytes = 0;
    for (const ExpertPlanMove& move : plan.admits) {
        if (!finite_nonneg(move.score) || !finite_nonneg(move.net_gain_ns) ||
            !checked_add_u64(admitted_bytes, move.alloc_bytes, admitted_bytes)) {
            err = "plan admit rows invalid";
            return false;
        }
    }
    uint64_t evicted_bytes = 0;
    for (const ExpertPlanMove& move : plan.evicts) {
        if (!finite_nonneg(move.score) || !finite_nonneg(move.net_gain_ns) ||
            !checked_add_u64(evicted_bytes, move.alloc_bytes, evicted_bytes)) {
            err = "plan evict rows invalid";
            return false;
        }
    }
    if (admitted_bytes != plan.admitted_bytes || evicted_bytes != plan.evicted_bytes) {
        err = "plan byte totals do not match plan rows";
        return false;
    }
    const uint64_t resulting =
        plan.current_resident_bytes + plan.admitted_bytes - plan.evicted_bytes;
    if (plan.evicted_bytes > plan.current_resident_bytes + plan.admitted_bytes ||
        resulting != plan.resulting_resident_bytes) {
        err = "plan resulting resident bytes inconsistent";
        return false;
    }
    if (plan.changed != (!plan.admits.empty() || !plan.evicts.empty())) {
        err = "plan changed flag inconsistent with plan rows";
        return false;
    }
    if (!plan.admits.empty() && plan.shortlist.empty()) {
        err = "plan admits require a shortlist";
        return false;
    }
    const long double expected_gain = static_cast<long double>(plan.planned_value_ns) -
                                      static_cast<long double>(plan.baseline_value_ns) -
                                      static_cast<long double>(plan.migration_cost_ns);
    const long double gain_error =
        std::fabsl(static_cast<long double>(plan.net_gain_ns) - expected_gain);
    if (!(gain_error <= 1e-9L * (1.0L + std::fabsl(expected_gain)))) {
        err = "plan net gain inconsistent with plan values";
        return false;
    }
    return true;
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

void append_key(std::string& out, const char* key, bool first) {
    if (!first) out.push_back(',');
    append_json_string(out, std::string(key));
    out.push_back(':');
}

bool append_double(std::string& out, double value) {
    if (!std::isfinite(value)) return false;
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return false;
    out.append(buffer, result.ptr);
    return true;
}

template <typename T>
void reset_output(T& out) {
    out = T{};
}

}  // namespace

const char* cbo08_shadow_config_schema_version() { return kConfigSchema; }
const char* cbo08_shadow_explain_schema_version() { return kExplainSchema; }

const char* cbo08_shadow_mode_token(ExpertCboShadowMode mode) {
    switch (mode) {
        case ExpertCboShadowMode::off: return "off";
        case ExpertCboShadowMode::minimal: return "minimal";
        case ExpertCboShadowMode::summary: return "summary";
        case ExpertCboShadowMode::trace: return "trace";
    }
    return "invalid";
}

const char* cbo08_shadow_owner_token(ExpertCboShadowOwnerKind owner) {
    switch (owner) {
        case ExpertCboShadowOwnerKind::unknown: return "unknown";
        case ExpertCboShadowOwnerKind::expert_tier: return "expert_tier";
        case ExpertCboShadowOwnerKind::peer_experts: return "peer_experts";
        case ExpertCboShadowOwnerKind::expert_cache: return "expert_cache";
        case ExpertCboShadowOwnerKind::qwen4_tier_adapter: return "qwen4_tier_adapter";
        case ExpertCboShadowOwnerKind::none: return "none";
    }
    return "invalid";
}

const char* cbo08_shadow_status_token(ExpertCboShadowStatus status) {
    switch (status) {
        case ExpertCboShadowStatus::ok: return "ok";
        case ExpertCboShadowStatus::unavailable: return "unavailable";
    }
    return "invalid";
}

const char* cbo08_shadow_reason_token(ExpertCboShadowReason reason) {
    switch (reason) {
        case ExpertCboShadowReason::accept: return "accept";
        case ExpertCboShadowReason::insufficient_stats: return "insufficient_stats";
        case ExpertCboShadowReason::unsupported_layout: return "unsupported_layout";
        case ExpertCboShadowReason::peer_unavailable: return "peer_unavailable";
        case ExpertCboShadowReason::stale_generation: return "stale_generation";
        case ExpertCboShadowReason::not_requested: return "not_requested";
        case ExpertCboShadowReason::legacy: return "legacy";
        case ExpertCboShadowReason::no_gain: return "no_gain";
        case ExpertCboShadowReason::kv_pressure: return "kv_pressure";
        case ExpertCboShadowReason::link_pressure: return "link_pressure";
        case ExpertCboShadowReason::cooldown: return "cooldown";
        case ExpertCboShadowReason::protected_expert: return "protected";
        case ExpertCboShadowReason::budget: return "budget";
    }
    return "invalid";
}

const char* cbo08_shadow_cost_reason_token(CostReason reason) {
    if (!valid_cost_reason(reason)) return "invalid";
    switch (reason) {
        case CostReason::accept: return "accept";
        case CostReason::insufficient_stats: return "insufficient_stats";
        case CostReason::unsupported_layout: return "unsupported_layout";
        case CostReason::peer_unavailable: return "peer_unavailable";
        case CostReason::stale_generation: return "stale_generation";
        case CostReason::not_requested: return "not_requested";
    }
    return "invalid";
}

const char* cbo08_shadow_plan_reason_token(ExpertPlanReason reason) {
    if (!valid_plan_reason(reason)) return "invalid";
    switch (reason) {
        case ExpertPlanReason::legacy: return "legacy";
        case ExpertPlanReason::accept: return "accept";
        case ExpertPlanReason::no_gain: return "no_gain";
        case ExpertPlanReason::insufficient_stats: return "insufficient_stats";
        case ExpertPlanReason::kv_pressure: return "kv_pressure";
        case ExpertPlanReason::link_pressure: return "link_pressure";
        case ExpertPlanReason::cooldown: return "cooldown";
        case ExpertPlanReason::protected_expert: return "protected";
        case ExpertPlanReason::stale_generation: return "stale_generation";
        case ExpertPlanReason::budget: return "budget";
    }
    return "invalid";
}

const char* cbo08_shadow_plan_policy_token(ExpertPlanPolicy policy) {
    if (!valid_plan_policy(policy)) return "invalid";
    switch (policy) {
        case ExpertPlanPolicy::no_op: return "no_op";
        case ExpertPlanPolicy::legacy_lru: return "legacy_lru";
        case ExpertPlanPolicy::static_profile: return "static_profile";
        case ExpertPlanPolicy::lfu: return "lfu";
        case ExpertPlanPolicy::decayed_heat: return "decayed_heat";
        case ExpertPlanPolicy::cost_per_byte: return "cost_per_byte";
    }
    return "invalid";
}

bool validate_expert_cbo_shadow_capability(const ExpertCboShadowCapabilityInput& input,
                                           ExpertCboShadowCapability& out, std::string& err) {
    err.clear();
    reset_output(out);
    if (!valid_owner(input.owner_kind)) {
        err = "capability owner_kind invalid";
        return false;
    }
    if (!safe_token(input.model_id) || !safe_token(input.pack_sha256) ||
        !safe_token(input.engine_commit) || !safe_token(input.topology_hash)) {
        err = "capability identity token invalid";
        return false;
    }
    if (input.supported_phases.empty()) {
        err = "capability supported_phases must be non-empty";
        return false;
    }
    std::vector<ExpertPhase> phases;
    phases.reserve(input.supported_phases.size());
    for (const ExpertPhase phase : input.supported_phases) {
        if (!valid_phase(phase)) {
            err = "capability supported phase invalid";
            return false;
        }
        if (contains_phase(phases, phase)) {
            err = "capability supported phase duplicate";
            return false;
        }
        phases.push_back(phase);
    }
    for (size_t i = 1; i < phases.size(); ++i) {
        const ExpertPhase value = phases[i];
        size_t j = i;
        while (j > 0 && phase_order(phases[j - 1]) > phase_order(value)) {
            phases[j] = phases[j - 1];
            --j;
        }
        phases[j] = value;
    }

    ExpertCboShadowCapability cap;
    cap.owner_kind = input.owner_kind;
    cap.model_id = input.model_id;
    cap.pack_sha256 = input.pack_sha256;
    cap.engine_commit = input.engine_commit;
    cap.topology_hash = input.topology_hash;
    cap.safe_point_observation = input.safe_point_observation;
    cap.residency_read_access = input.residency_read_access;
    cap.supported_phases = std::move(phases);
    if (!owner_is_real(input.owner_kind)) {
        cap.supported = false;
        cap.reason = ExpertCboShadowReason::unsupported_layout;
    } else if (!input.safe_point_observation || !input.residency_read_access) {
        cap.supported = false;
        cap.reason = ExpertCboShadowReason::insufficient_stats;
    } else {
        cap.supported = true;
        cap.reason = ExpertCboShadowReason::accept;
    }
    out = std::move(cap);
    return true;
}

bool validate_expert_cbo_shadow_config(const ExpertCboShadowConfig& config,
                                       ExpertCboShadowValidatedConfig& out, std::string& err) {
    err.clear();
    reset_output(out);
    if (config.config_version != kConfigSchema) {
        err = "shadow config_version mismatch";
        return false;
    }
    if (!valid_mode(config.mode)) {
        err = "shadow mode invalid";
        return false;
    }
    if (config.mode == ExpertCboShadowMode::off) {
        out.enabled = false;
        out.mode = config.mode;
        out.effective_stats_budget_bytes = 0;
        out.minimum_stats_budget_bytes = 0;
        out.config = config;
        return true;
    }
    if (config.available_stats_bytes == 0) {
        err = "available_stats_bytes must be > 0 when enabled";
        return false;
    }
    if (config.max_stats_bytes > config.available_stats_bytes) {
        err = "max_stats_bytes exceeds available_stats_bytes";
        return false;
    }
    const uint64_t effective = config.max_stats_bytes == 0 ? config.available_stats_bytes
                                                           : config.max_stats_bytes;
    if (config.stats_capacity_rows == 0 || config.stats_capacity_rounds == 0) {
        err = "stats row/round capacity must be > 0";
        return false;
    }
    if (config.max_records == 0 || config.max_record_bytes == 0) {
        err = "max_records and max_record_bytes must be > 0";
        return false;
    }
    if (config.heat.time_fast_half_life_ns == 0 || config.heat.time_slow_half_life_ns == 0 ||
        config.heat.round_fast_half_life == 0 || config.heat.round_slow_half_life == 0) {
        err = "collector half-lives must be nonzero";
        return false;
    }
    if (!validate_demand_params(config.demand, err)) return false;
    if (!validate_estimator_config(config.estimator, err)) return false;
    if (!validate_plan_config(config.plan, err)) return false;

    uint64_t row_bytes = 0;
    uint64_t round_bytes = 0;
    uint64_t queue_bytes = 0;
    uint64_t table_bytes = 0;
    uint64_t two_tables = 0;
    uint64_t minimum = 0;
    const uint64_t expert_row_size = static_cast<uint64_t>(sizeof(ExpertStats));
    const uint64_t round_row_size = static_cast<uint64_t>(sizeof(ExpertRoundStats));
    if (!checked_mul_u64(config.stats_capacity_rows, expert_row_size, row_bytes) ||
        !checked_mul_u64(config.stats_capacity_rounds, round_row_size, round_bytes) ||
        !checked_mul_u64(config.max_records, config.max_record_bytes, queue_bytes) ||
        !checked_add_u64(row_bytes, round_bytes, table_bytes) ||
        !checked_add_u64(table_bytes, table_bytes, two_tables) ||
        !checked_add_u64(two_tables, queue_bytes, minimum)) {
        err = "stats budget arithmetic overflow";
        return false;
    }
    if (minimum > effective) {
        err = "effective stats budget below required collector/snapshot/queue bytes";
        return false;
    }

    ExpertCboShadowValidatedConfig validated;
    validated.enabled = true;
    validated.mode = config.mode;
    validated.effective_stats_budget_bytes = effective;
    validated.minimum_stats_budget_bytes = minimum;
    validated.config = config;
    out = std::move(validated);
    return true;
}

bool evaluate_expert_cbo_shadow_record(const ExpertCboShadowEvaluationInput& input,
                                       ExpertCboShadowRecord& out, std::string& err) {
    err.clear();
    reset_output(out);

    ExpertCboShadowValidatedConfig validated;
    if (!validate_expert_cbo_shadow_config(input.config, validated, err)) return false;
    if (!validated.enabled) {
        err = "shadow mode is off";
        return false;
    }
    ExpertCboShadowCapability capability;
    if (!validate_expert_cbo_shadow_capability(input.capability, capability, err)) return false;
    if (!safe_token(input.run_id)) {
        err = "run_id token invalid";
        return false;
    }
    if (input.record_seq == 0) {
        err = "record_seq must be > 0";
        return false;
    }
    if (!valid_phase(input.phase)) {
        err = "phase invalid";
        return false;
    }
    if (!valid_cost_reason(input.estimate_reason)) {
        err = "estimate_reason invalid";
        return false;
    }
    if (!valid_plan_reason(input.plan_reason)) {
        err = "plan_reason invalid";
        return false;
    }
    if (input.route_estimate.has_value() != input.round_estimate.has_value()) {
        err = "route and round estimates must be supplied together";
        return false;
    }
    if (input.route_estimate.has_value() &&
        !validate_route_estimate_shape(*input.route_estimate, err)) {
        return false;
    }
    if (input.round_estimate.has_value() &&
        !validate_round_estimate_shape(*input.round_estimate, err)) {
        return false;
    }
    if (input.plan.has_value() && !validate_plan_shape(*input.plan, err)) return false;
    if (input.plan.has_value() && input.plan->policy != validated.config.plan.policy) {
        err = "plan policy does not match configured plan policy";
        return false;
    }
    if (input.observed_critical_path_ns.has_value() &&
        !finite_nonneg(*input.observed_critical_path_ns)) {
        err = "observed_critical_path_ns must be finite and >= 0";
        return false;
    }

    const bool estimate_supplied = input.route_estimate.has_value();
    if (estimate_supplied && input.round_estimate->reason != input.estimate_reason) {
        err = "estimate_reason does not match round estimate reason";
        return false;
    }
    if (!estimate_supplied && input.estimate_reason == CostReason::accept) {
        err = "estimate_reason accept requires supplied estimates";
        return false;
    }
    const bool plan_supplied = input.plan.has_value();
    if (plan_supplied && input.plan->reason != input.plan_reason) {
        err = "plan_reason does not match plan reason";
        return false;
    }

    ExpertCboShadowRecord record;
    record.mode = validated.mode;
    record.owner_kind = capability.owner_kind;
    record.run_id = input.run_id;
    record.model_id = capability.model_id;
    record.pack_sha256 = capability.pack_sha256;
    record.engine_commit = capability.engine_commit;
    record.topology_hash = capability.topology_hash;
    record.record_seq = input.record_seq;
    record.stats_generation = input.stats_generation;
    record.stats_epoch = input.stats_epoch;
    record.budget_generation = input.budget_generation;
    record.placement_generation = input.placement_generation;
    record.phase = input.phase;
    record.stats_budget_bytes = validated.effective_stats_budget_bytes;
    record.stats_allocated_bytes = input.stats_allocated_bytes;
    record.stats_overflow_count = input.stats_overflow_count;
    record.stats_degraded = input.stats_overflow_count > 0 ||
                            input.stats_allocated_bytes > validated.effective_stats_budget_bytes;
    record.estimate_reason = input.estimate_reason;
    record.plan_reason = input.plan_reason;
    record.emitted_tokens = input.emitted_tokens;

    const bool over_budget = input.stats_allocated_bytes > validated.effective_stats_budget_bytes;
    const bool overflow = input.stats_overflow_count > 0;
    const bool generation_ok =
        input.stats_generation > 0 && input.expected_stats_generation > 0 &&
        input.stats_generation == input.expected_stats_generation &&
        input.stats_epoch == input.expected_stats_epoch && input.budget_generation > 0 &&
        input.expected_budget_generation > 0 &&
        input.budget_generation == input.expected_budget_generation &&
        input.placement_generation > 0 && input.expected_placement_generation > 0 &&
        input.placement_generation == input.expected_placement_generation;

    bool blocking = false;
    ExpertCboShadowReason block_reason = ExpertCboShadowReason::insufficient_stats;
    if (!capability.supported) {
        blocking = true;
        block_reason = capability.reason;
    } else if (!contains_phase(capability.supported_phases, input.phase)) {
        blocking = true;
        block_reason = ExpertCboShadowReason::unsupported_layout;
    } else if (over_budget) {
        blocking = true;
        block_reason = ExpertCboShadowReason::budget;
    } else if (overflow) {
        blocking = true;
        block_reason = ExpertCboShadowReason::insufficient_stats;
    } else if (!generation_ok) {
        blocking = true;
        block_reason = ExpertCboShadowReason::stale_generation;
    }
    if (!blocking && !estimate_supplied) {
        blocking = true;
        block_reason = shadow_reason_from_cost(input.estimate_reason);
    }
    if (!blocking && !plan_supplied) {
        if (plan_unavailable_reason_allowed(input.plan_reason)) {
            blocking = true;
            block_reason = shadow_reason_from_plan(input.plan_reason);
        } else {
            err = "plan absent requires an unavailable plan_reason";
            return false;
        }
    }

    if (blocking) {
        if (input.observed_critical_path_ns.has_value()) {
            err = "observed measurement requires an ok record";
            return false;
        }
        record.status = ExpertCboShadowStatus::unavailable;
        record.reason = block_reason;
        out = std::move(record);
        return true;
    }

    if (input.route_estimate->valid != true || input.round_estimate->valid != true ||
        input.plan->valid != true) {
        err = "accepted outputs must be valid";
        return false;
    }
    if (input.plan->stats_generation != input.stats_generation ||
        input.plan->budget_generation != input.budget_generation) {
        err = "plan generation echo mismatch";
        return false;
    }
    if (!valid_plan_policy(input.plan->policy)) {
        err = "plan policy invalid";
        return false;
    }

    record.status = ExpertCboShadowStatus::ok;
    record.reason = shadow_reason_from_plan(input.plan_reason);
    record.has_estimate_fields = true;
    record.plan_policy = input.plan->policy;
    record.plan_changed = input.plan->changed;
    record.predicted_critical_path_ns = input.round_estimate->critical_path_ns;
    record.predicted_net_gain_ns = input.plan->net_gain_ns;
    record.predicted_transfer_bytes = input.round_estimate->total_transfer_bytes;
    record.predicted_admitted_bytes = input.plan->admitted_bytes;
    record.predicted_evicted_bytes = input.plan->evicted_bytes;
    record.confidence = input.route_estimate->confidence;
    record.low_confidence_fallback = input.route_estimate->low_confidence_fallback ||
                                     input.round_estimate->reason ==
                                         CostReason::insufficient_stats;

    if (input.observed_critical_path_ns.has_value()) {
        PredictionError error;
        std::string error_text;
        if (!report_prediction_error(record.predicted_critical_path_ns,
                                     *input.observed_critical_path_ns, error, error_text)) {
            err = "prediction error calculation failed";
            return false;
        }
        record.observed_critical_path_ns = *input.observed_critical_path_ns;
        record.prediction_error_ns = error.signed_error_ns;
        record.relative_defined = error.relative_defined;
        if (error.relative_defined) record.relative_error = error.relative_error;
    }
    if (!validate_expert_cbo_shadow_record(record, err)) return false;
    out = std::move(record);
    return true;
}

bool validate_expert_cbo_shadow_record(const ExpertCboShadowRecord& record, std::string& err) {
    err.clear();
    if (!valid_mode(record.mode) || record.mode == ExpertCboShadowMode::off) {
        err = "record mode invalid";
        return false;
    }
    if (!valid_owner(record.owner_kind)) {
        err = "record owner_kind invalid";
        return false;
    }
    if (!valid_status(record.status)) {
        err = "record status invalid";
        return false;
    }
    if (!valid_shadow_reason(record.reason)) {
        err = "record reason invalid";
        return false;
    }
    if (!valid_cost_reason(record.estimate_reason) || !valid_plan_reason(record.plan_reason)) {
        err = "record estimate/plan reason invalid";
        return false;
    }
    if (!safe_token(record.run_id) || !safe_token(record.model_id) ||
        !safe_token(record.pack_sha256) || !safe_token(record.engine_commit) ||
        !safe_token(record.topology_hash)) {
        err = "record provenance token invalid";
        return false;
    }
    if (record.record_seq == 0) {
        err = "record_seq must be > 0";
        return false;
    }
    if (!valid_phase(record.phase)) {
        err = "record phase invalid";
        return false;
    }
    if (record.stats_budget_bytes == 0) {
        err = "record stats_budget_bytes must be > 0";
        return false;
    }
    const bool degraded = record.stats_overflow_count > 0 ||
                          record.stats_allocated_bytes > record.stats_budget_bytes;
    if (record.stats_degraded != degraded) {
        err = "record stats_degraded mismatch";
        return false;
    }
    if (record.status == ExpertCboShadowStatus::ok) {
        if (!record.has_estimate_fields) {
            err = "ok record requires estimate fields";
            return false;
        }
        if (!valid_plan_policy(record.plan_policy)) {
            err = "record plan_policy invalid";
            return false;
        }
        if (!finite_nonneg(record.predicted_critical_path_ns) ||
            !std::isfinite(record.predicted_net_gain_ns) ||
            !finite_nonneg(record.predicted_transfer_bytes) || !finite_ratio(record.confidence)) {
            err = "record predicted field invalid";
            return false;
        }
        if (record.stats_generation == 0 || record.budget_generation == 0 ||
            record.placement_generation == 0) {
            err = "ok record generations must be > 0";
            return false;
        }
        if (record.estimate_reason == CostReason::insufficient_stats &&
            !record.low_confidence_fallback) {
            err = "ok record low_confidence_fallback must reflect insufficient stats";
            return false;
        }
        if (record.reason == ExpertCboShadowReason::accept &&
            (!record.plan_changed || record.predicted_admitted_bytes == 0)) {
            err = "accept record requires a changed plan with admissions";
            return false;
        }
        if (record.reason == ExpertCboShadowReason::no_gain &&
            (record.plan_changed || record.predicted_admitted_bytes != 0 ||
             record.predicted_evicted_bytes != 0 || record.predicted_net_gain_ns != 0.0)) {
            err = "no_gain record requires an unchanged plan with zero net gain";
            return false;
        }
        if (record.reason != shadow_reason_from_plan(record.plan_reason)) {
            err = "ok record reason does not match plan_reason";
            return false;
        }
        if (record.estimate_reason != CostReason::accept &&
            record.estimate_reason != CostReason::insufficient_stats) {
            err = "ok record estimate_reason invalid";
            return false;
        }
        if (record.stats_degraded) {
            err = "ok record cannot be degraded";
            return false;
        }
        if (record.observed_critical_path_ns.has_value()) {
            if (!finite_nonneg(*record.observed_critical_path_ns) ||
                !record.prediction_error_ns.has_value() || !record.relative_defined.has_value()) {
                err = "record analyze fields incomplete";
                return false;
            }
            if (!std::isfinite(*record.prediction_error_ns)) {
                err = "record prediction_error_ns invalid";
                return false;
            }
            if (*record.relative_defined) {
                if (!record.relative_error.has_value() || !finite_nonneg(*record.relative_error)) {
                    err = "record relative_error missing or invalid";
                    return false;
                }
            } else if (record.relative_error.has_value()) {
                err = "record relative_error must be absent when undefined";
                return false;
            }
            PredictionError expected_error;
            std::string expected_text;
            if (!report_prediction_error(record.predicted_critical_path_ns,
                                         *record.observed_critical_path_ns, expected_error,
                                         expected_text) ||
                expected_error.signed_error_ns != *record.prediction_error_ns ||
                expected_error.relative_defined != *record.relative_defined ||
                (expected_error.relative_defined &&
                 expected_error.relative_error != *record.relative_error)) {
                err = "record analyze fields do not match prediction error";
                return false;
            }
        } else if (record.prediction_error_ns.has_value() || record.relative_defined.has_value() ||
                   record.relative_error.has_value()) {
            err = "record analyze fields present without observation";
            return false;
        }
        return true;
    }

    if (record.has_estimate_fields) {
        err = "unavailable record cannot carry estimate fields";
        return false;
    }
    if (record.plan_policy != ExpertPlanPolicy::no_op || record.plan_changed ||
        record.predicted_critical_path_ns != 0.0 || record.predicted_net_gain_ns != 0.0 ||
        record.predicted_transfer_bytes != 0.0 || record.predicted_admitted_bytes != 0 ||
        record.predicted_evicted_bytes != 0 || record.confidence != 0.0 ||
        record.low_confidence_fallback) {
        err = "unavailable record carries predicted fields";
        return false;
    }
    if (!unavailable_reason_allowed(record.reason)) {
        err = "unavailable record reason invalid";
        return false;
    }
    if (record.observed_critical_path_ns.has_value() || record.prediction_error_ns.has_value() ||
        record.relative_defined.has_value() || record.relative_error.has_value()) {
        err = "unavailable record carries analyze fields";
        return false;
    }
    return true;
}

bool render_expert_cbo_shadow_record_json(const ExpertCboShadowRecord& record, size_t max_bytes,
                                          std::string& out, std::string& err) {
    err.clear();
    out.clear();
    if (max_bytes == 0) {
        err = "max_bytes must be > 0";
        return false;
    }
    if (!validate_expert_cbo_shadow_record(record, err)) return false;

    std::string text;
    text.reserve(768);
    bool first = true;
    text.push_back('{');
    append_key(text, "schema", first);
    first = false;
    append_json_string(text, kExplainSchema);
    append_key(text, "mode", false);
    append_json_string(text, cbo08_shadow_mode_token(record.mode));
    append_key(text, "execution_state", false);
    append_json_string(text, kExecutionState);
    append_key(text, "status", false);
    append_json_string(text, cbo08_shadow_status_token(record.status));
    append_key(text, "reason_code", false);
    append_json_string(text, cbo08_shadow_reason_token(record.reason));
    append_key(text, "estimate_reason", false);
    append_json_string(text, cbo08_shadow_cost_reason_token(record.estimate_reason));
    append_key(text, "plan_reason", false);
    append_json_string(text, cbo08_shadow_plan_reason_token(record.plan_reason));
    append_key(text, "run_id", false);
    append_json_string(text, record.run_id);
    append_key(text, "model_id", false);
    append_json_string(text, record.model_id);
    append_key(text, "pack_sha256", false);
    append_json_string(text, record.pack_sha256);
    append_key(text, "engine_commit", false);
    append_json_string(text, record.engine_commit);
    append_key(text, "topology_hash", false);
    append_json_string(text, record.topology_hash);
    append_key(text, "owner_kind", false);
    append_json_string(text, cbo08_shadow_owner_token(record.owner_kind));
    append_key(text, "record_seq", false);
    text += std::to_string(record.record_seq);
    append_key(text, "stats_generation", false);
    text += std::to_string(record.stats_generation);
    append_key(text, "stats_epoch", false);
    text += std::to_string(record.stats_epoch);
    append_key(text, "budget_generation", false);
    text += std::to_string(record.budget_generation);
    append_key(text, "placement_generation", false);
    text += std::to_string(record.placement_generation);
    append_key(text, "phase", false);
    switch (record.phase) {
        case ExpertPhase::prefill: append_json_string(text, "prefill"); break;
        case ExpertPhase::decode: append_json_string(text, "decode"); break;
        case ExpertPhase::verify: append_json_string(text, "verify"); break;
        case ExpertPhase::draft: append_json_string(text, "draft"); break;
    }
    append_key(text, "stats_budget_bytes", false);
    text += std::to_string(record.stats_budget_bytes);
    append_key(text, "stats_allocated_bytes", false);
    text += std::to_string(record.stats_allocated_bytes);
    append_key(text, "stats_overflow_count", false);
    text += std::to_string(record.stats_overflow_count);
    append_key(text, "stats_degraded", false);
    text += record.stats_degraded ? "true" : "false";
    if (record.status == ExpertCboShadowStatus::ok) {
        append_key(text, "plan_policy", false);
        append_json_string(text, cbo08_shadow_plan_policy_token(record.plan_policy));
        append_key(text, "plan_changed", false);
        text += record.plan_changed ? "true" : "false";
        append_key(text, "predicted_critical_path_ns", false);
        if (!append_double(text, record.predicted_critical_path_ns)) {
            err = "predicted_critical_path_ns non-finite";
            return false;
        }
        append_key(text, "predicted_net_gain_ns", false);
        if (!append_double(text, record.predicted_net_gain_ns)) {
            err = "predicted_net_gain_ns non-finite";
            return false;
        }
        append_key(text, "predicted_transfer_bytes", false);
        if (!append_double(text, record.predicted_transfer_bytes)) {
            err = "predicted_transfer_bytes non-finite";
            return false;
        }
        append_key(text, "predicted_admitted_bytes", false);
        text += std::to_string(record.predicted_admitted_bytes);
        append_key(text, "predicted_evicted_bytes", false);
        text += std::to_string(record.predicted_evicted_bytes);
        append_key(text, "confidence", false);
        if (!append_double(text, record.confidence)) {
            err = "confidence non-finite";
            return false;
        }
        append_key(text, "low_confidence_fallback", false);
        text += record.low_confidence_fallback ? "true" : "false";
    }
    if (record.emitted_tokens.has_value()) {
        append_key(text, "emitted_tokens", false);
        text += std::to_string(*record.emitted_tokens);
    }
    if (record.status == ExpertCboShadowStatus::ok &&
        record.observed_critical_path_ns.has_value()) {
        append_key(text, "observed_critical_path_ns", false);
        if (!append_double(text, *record.observed_critical_path_ns)) {
            err = "observed_critical_path_ns non-finite";
            return false;
        }
        append_key(text, "prediction_error_ns", false);
        if (!append_double(text, *record.prediction_error_ns)) {
            err = "prediction_error_ns non-finite";
            return false;
        }
        append_key(text, "relative_defined", false);
        text += *record.relative_defined ? "true" : "false";
        if (record.relative_defined.has_value() && *record.relative_defined) {
            append_key(text, "relative_error", false);
            if (!append_double(text, *record.relative_error)) {
                err = "relative_error non-finite";
                return false;
            }
        }
    }
    text.push_back('}');
    if (text.size() > max_bytes) {
        err = "rendered record exceeds max_bytes";
        return false;
    }
    out = std::move(text);
    return true;
}

bool render_expert_cbo_shadow_json(const ExpertCboShadowEvaluationInput& input, size_t max_bytes,
                                   std::string& out, std::string& err) {
    err.clear();
    out.clear();
    ExpertCboShadowRecord record;
    if (!evaluate_expert_cbo_shadow_record(input, record, err)) return false;
    return render_expert_cbo_shadow_record_json(record, max_bytes, out, err);
}

}  // namespace basalt::core
