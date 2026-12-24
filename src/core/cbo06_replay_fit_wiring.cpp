// src/core/cbo06_replay_fit_wiring.cpp - pure CBO-06 replay-fitted policy wiring.
#include "basalt/core/cbo06_replay_fit_wiring.hpp"

#include <cctype>
#include <cmath>
#include <set>
#include <string>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-replay-fit-wiring-v1";

bool finite_nonneg(double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_ablation_policy(AblationPolicy policy) {
    switch (policy) {
        case AblationPolicy::no_cache:
        case AblationPolicy::static_profile:
        case AblationPolicy::lru:
        case AblationPolicy::lfu:
        case AblationPolicy::decayed_heat:
            return true;
    }
    return false;
}

bool valid_ageing(AblationAgeingMode mode) {
    switch (mode) {
        case AblationAgeingMode::rounds:
        case AblationAgeingMode::active_time:
        case AblationAgeingMode::combined:
            return true;
    }
    return false;
}

bool valid_objective(AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return true;
    }
    return false;
}

// Same portable candidate-id rule as fit_placement_ablation.
bool valid_candidate_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (const unsigned char ch : id) {
        if (std::isalnum(ch) != 0) continue;
        if (ch == '_' || ch == '-' || ch == '.') continue;
        return false;
    }
    return true;
}

bool same_identity(const TraceIdentity& a, const TraceIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.run_id == b.run_id;
}

bool finite_ratio(double value) {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

bool valid_segment_metrics(const AblationMetrics& metrics) {
    return finite_ratio(metrics.lookup_hit_ratio) &&
           finite_ratio(metrics.unique_load_hit_ratio) &&
           finite_ratio(metrics.byte_hit_ratio);
}

bool valid_report_metrics(const AblationReplayReport& report) {
    return valid_segment_metrics(report.train.metrics) &&
           valid_segment_metrics(report.validation.metrics) &&
           valid_segment_metrics(report.holdout.metrics) &&
           valid_segment_metrics(report.total.metrics);
}

bool same_replay_config(const ReplayConfig& a, const ReplayConfig& b) {
    return a.split.train == b.split.train && a.split.validation == b.split.validation &&
           a.split.holdout == b.split.holdout && a.seed == b.seed &&
           a.max_rounds == b.max_rounds && a.max_events == b.max_events &&
           a.max_string_bytes == b.max_string_bytes;
}

bool validate_ablation_policy(const AblationPolicyConfig& c, std::string& err);

// Validates one fit candidate against the complete fit-report contract. All
// candidates (selected or not) must carry validated provenance/config/metrics;
// only the selected candidate's policy additionally has to be mappable.
bool validate_fit_candidate(const AblationFitReport& fit, size_t index,
                            const AblationFitCandidate& candidate, std::string& err) {
    const std::string prefix = "fit candidate " + std::to_string(index) + ": ";
    const AblationReplayReport& report = candidate.report;
    if (!same_identity(report.identity, fit.identity) ||
        report.stats_epoch != fit.stats_epoch ||
        report.placement_generation != fit.placement_generation) {
        err = prefix + "provenance does not match fit report";
        return false;
    }
    if (report.source_label != fit.source_label ||
        report.synthetic_fixture != fit.synthetic_fixture ||
        report.trace_dropped_events != fit.trace_dropped_events ||
        report.trace_complete != fit.trace_complete ||
        report.catalog_size != fit.catalog_size ||
        !same_replay_config(report.replay_config, fit.replay_config)) {
        err = prefix + "report header does not match fit report";
        return false;
    }
    if (report.trace_complete != (report.trace_dropped_events == 0)) {
        err = prefix + "trace_complete contradicts trace_dropped_events";
        return false;
    }
    std::string policy_err;
    if (!validate_ablation_policy(report.policy, policy_err)) {
        err = prefix + "invalid ablation policy: " + policy_err;
        return false;
    }
    if (!valid_report_metrics(report)) {
        err = prefix + "non-finite or out-of-range segment metrics";
        return false;
    }
    return true;
}

bool weight_sum_positive(double a, double b, std::string& err, const char* what) {
    const long double sum = static_cast<long double>(a) + static_cast<long double>(b);
    if (!std::isfinite(sum)) {
        err = std::string("non-finite ") + what + " weight sum";
        return false;
    }
    if (sum <= 0.0L) {
        err = std::string(what) + " weights must have a positive sum";
        return false;
    }
    return true;
}

// Mirrors the accepted CBO-07 ablation policy validation; rejects unknown enums
// and any malformed decayed-heat ageing/weight/half-life combination.
bool validate_ablation_policy(const AblationPolicyConfig& c, std::string& err) {
    if (!valid_ablation_policy(c.policy)) {
        err = "unknown ablation policy";
        return false;
    }
    if (c.capacity_bytes == 0) {
        err = "ablation capacity_bytes must be > 0";
        return false;
    }
    if (!valid_ageing(c.ageing)) {
        err = "unknown ablation ageing mode";
        return false;
    }
    if (!finite_nonneg(c.time_fast_weight) || !finite_nonneg(c.time_slow_weight) ||
        !finite_nonneg(c.rounds_fast_weight) || !finite_nonneg(c.rounds_slow_weight)) {
        err = "ablation heat weights must be finite and >= 0";
        return false;
    }
    if (c.policy != AblationPolicy::decayed_heat) return true;

    switch (c.ageing) {
        case AblationAgeingMode::rounds:
            if (c.time_fast_weight != 0.0 || c.time_slow_weight != 0.0) {
                err = "rounds ageing requires zero time weights";
                return false;
            }
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight, err,
                                     "rounds")) {
                return false;
            }
            if (c.round_fast_half_life == 0 || c.round_slow_half_life == 0) {
                err = "rounds ageing requires positive round half-lives";
                return false;
            }
            break;
        case AblationAgeingMode::active_time:
            if (c.rounds_fast_weight != 0.0 || c.rounds_slow_weight != 0.0) {
                err = "active_time ageing requires zero rounds weights";
                return false;
            }
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight, err, "time")) {
                return false;
            }
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0) {
                err = "active_time ageing requires positive time half-lives";
                return false;
            }
            break;
        case AblationAgeingMode::combined:
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight, err, "time")) {
                return false;
            }
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight, err,
                                     "rounds")) {
                return false;
            }
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0 ||
                c.round_fast_half_life == 0 || c.round_slow_half_life == 0) {
                err = "combined ageing requires positive time and round half-lives";
                return false;
            }
            break;
    }
    return true;
}

// Strict train-only comparison matching fit_placement_ablation; ties return false
// so the lower input index wins.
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

}  // namespace

const char* cbo06_replay_fit_wiring_schema_version() { return kSchema; }

bool map_ablation_policy_to_plan_config(const AblationPolicyConfig& ablation,
                                        const ExpertPlanConfig& infrastructure,
                                        ExpertPlanConfig& out, std::string& err) {
    if (&out == &infrastructure) {
        err = "out aliases infrastructure";
        return false;
    }
    err.clear();
    out = ExpertPlanConfig{};
    if (!validate_ablation_policy(ablation, err)) return false;

    ExpertPlanPolicy policy = ExpertPlanPolicy::no_op;
    switch (ablation.policy) {
        case AblationPolicy::no_cache:
            err = "ablation no_cache has no CBO-06 planner policy equivalent";
            return false;
        case AblationPolicy::static_profile:
            policy = ExpertPlanPolicy::static_profile;
            break;
        case AblationPolicy::lru:
            policy = ExpertPlanPolicy::legacy_lru;
            break;
        case AblationPolicy::lfu:
            policy = ExpertPlanPolicy::lfu;
            break;
        case AblationPolicy::decayed_heat:
            policy = ExpertPlanPolicy::decayed_heat;
            break;
    }

    ExpertPlanConfig mapped = infrastructure;
    mapped.policy = policy;
    mapped.capacity_bytes = ablation.capacity_bytes;
    mapped.time_fast_weight = ablation.time_fast_weight;
    mapped.time_slow_weight = ablation.time_slow_weight;
    mapped.rounds_fast_weight = ablation.rounds_fast_weight;
    mapped.rounds_slow_weight = ablation.rounds_slow_weight;

    ExpertPlanRequest probe;
    probe.config = mapped;
    std::string planner_err;
    if (!validate_plan_request(probe, planner_err)) {
        err = "mapped planner config invalid: " + planner_err;
        return false;
    }
    out = mapped;
    return true;
}

bool wire_selected_ablation_fit_to_plan_config(const AblationFitReport& fit,
                                               const ExpertPlanConfig& infrastructure,
                                               ReplayFittedPlanSelection& out,
                                               std::string& err) {
    if (&out.plan == &infrastructure) {
        err = "out aliases infrastructure";
        return false;
    }
    err.clear();
    out = ReplayFittedPlanSelection{};
    if (!valid_objective(fit.objective)) {
        err = "fit report objective is invalid";
        return false;
    }
    if (fit.candidates.empty()) {
        err = "fit report has no candidates";
        return false;
    }
    if (fit.trace_complete != (fit.trace_dropped_events == 0)) {
        err = "fit trace_complete contradicts trace_dropped_events";
        return false;
    }
    std::set<std::string> seen_ids;
    for (size_t i = 0; i < fit.candidates.size(); ++i) {
        const AblationFitCandidate& candidate = fit.candidates[i];
        if (!valid_candidate_id(candidate.candidate_id)) {
            err = "fit candidate " + std::to_string(i) + ": invalid candidate id";
            return false;
        }
        if (!seen_ids.insert(candidate.candidate_id).second) {
            err = "fit candidate " + std::to_string(i) + ": duplicate candidate id";
            return false;
        }
        if (!validate_fit_candidate(fit, i, candidate, err)) return false;
    }
    if (fit.selected_candidate_index >= fit.candidates.size()) {
        err = "fit selected_candidate_index out of range";
        return false;
    }
    const AblationFitCandidate& selected = fit.candidates[fit.selected_candidate_index];
    if (selected.candidate_id != fit.selected_candidate_id) {
        err = "fit selected_candidate_id does not match selected candidate";
        return false;
    }

    size_t expected_index = 0;
    for (size_t i = 1; i < fit.candidates.size(); ++i) {
        if (train_metric_better(fit.candidates[i].report.train.metrics,
                                fit.candidates[expected_index].report.train.metrics,
                                fit.objective)) {
            expected_index = i;
        }
    }
    if (expected_index != fit.selected_candidate_index) {
        err = "fit selected index does not match train-only objective";
        return false;
    }

    ExpertPlanConfig mapped_plan;
    if (!map_ablation_policy_to_plan_config(selected.report.policy, infrastructure,
                                            mapped_plan, err)) {
        return false;
    }

    out.selected_candidate_id = selected.candidate_id;
    out.selected_candidate_index = fit.selected_candidate_index;
    out.objective = fit.objective;
    out.identity = fit.identity;
    out.stats_epoch = fit.stats_epoch;
    out.placement_generation = fit.placement_generation;
    out.plan = mapped_plan;
    return true;
}

}  // namespace basalt::core
