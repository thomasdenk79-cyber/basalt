// src/core/cbo07_regime_table.cpp - CBO-07 C1-C8 regime table + train Pareto.
#include "basalt/core/cbo07_regime_table.hpp"

#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-table-v1";

bool valid_objective(AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return true;
    }
    return false;
}

bool same_replay_config(const ReplayConfig& a, const ReplayConfig& b) {
    return a.split.train == b.split.train && a.split.validation == b.split.validation &&
           a.split.holdout == b.split.holdout && a.seed == b.seed &&
           a.max_rounds == b.max_rounds && a.max_events == b.max_events &&
           a.max_string_bytes == b.max_string_bytes;
}

bool valid_replay_config(const ReplayConfig& c) {
    const uint64_t pct_sum = static_cast<uint64_t>(c.split.train) +
                             static_cast<uint64_t>(c.split.validation) +
                             static_cast<uint64_t>(c.split.holdout);
    if (c.split.train == 0 || c.split.validation == 0 || c.split.holdout == 0 ||
        pct_sum != 100) {
        return false;
    }
    return c.max_rounds != 0 && c.max_events != 0 && c.max_string_bytes != 0;
}

bool same_identity(const TraceIdentity& a, const TraceIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit &&
           a.topology_hash == b.topology_hash && a.run_id == b.run_id;
}

bool valid_policy(AblationPolicy policy) {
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

bool finite_nonneg(double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool weight_sum_positive(double a, double b) {
    const long double sum = static_cast<long double>(a) + static_cast<long double>(b);
    return std::isfinite(sum) && sum > 0.0L;
}

// Revalidates the same fail-closed policy constraints replay enforces, so a
// caller-forged fit report cannot smuggle an invalid enum, zero capacity,
// inconsistent ageing mode or non-finite/invalid heat weights into the table.
bool valid_policy_config(const AblationPolicyConfig& c) {
    if (!valid_policy(c.policy)) return false;
    if (c.capacity_bytes == 0) return false;
    if (!valid_ageing(c.ageing)) return false;
    if (!finite_nonneg(c.time_fast_weight) || !finite_nonneg(c.time_slow_weight) ||
        !finite_nonneg(c.rounds_fast_weight) || !finite_nonneg(c.rounds_slow_weight)) {
        return false;
    }
    if (c.policy != AblationPolicy::decayed_heat) return true;
    switch (c.ageing) {
        case AblationAgeingMode::rounds:
            if (c.time_fast_weight != 0.0 || c.time_slow_weight != 0.0) return false;
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight)) {
                return false;
            }
            if (c.round_fast_half_life == 0 || c.round_slow_half_life == 0) return false;
            break;
        case AblationAgeingMode::active_time:
            if (c.rounds_fast_weight != 0.0 || c.rounds_slow_weight != 0.0) return false;
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight)) return false;
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0) return false;
            break;
        case AblationAgeingMode::combined:
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight)) return false;
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight)) {
                return false;
            }
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0 ||
                c.round_fast_half_life == 0 || c.round_slow_half_life == 0) {
                return false;
            }
            break;
    }
    return true;
}

bool valid_candidate_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (const unsigned char ch : id) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.') {
            continue;
        }
        return false;
    }
    return true;
}

bool add_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (std::numeric_limits<uint64_t>::max() - a < b) return false;
    out = a + b;
    return true;
}

bool add_three_checked(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
    uint64_t partial = 0;
    return add_checked(a, b, partial) && add_checked(partial, c, out);
}

bool ratio_matches(double stored, uint64_t numerator, uint64_t denominator) {
    const double expected = denominator == 0
                                ? 0.0
                                : static_cast<double>(numerator) /
                                      static_cast<double>(denominator);
    return std::isfinite(stored) && stored >= 0.0 && stored <= 1.0 && stored == expected;
}

bool phase_sums_match(const AblationSegmentMetrics& s) {
    uint64_t rounds = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t source = 0;
    uint64_t hit_bytes = 0;
    uint64_t admissions = 0;
    uint64_t evictions = 0;
    for (const AblationPhaseMetrics& p : s.phases) {
        if (!add_checked(rounds, p.round_count, rounds) ||
            !add_checked(hits, p.lookup_hits, hits) ||
            !add_checked(misses, p.lookup_misses, misses) ||
            !add_checked(source, p.source_load_bytes, source) ||
            !add_checked(hit_bytes, p.hit_access_bytes, hit_bytes) ||
            !add_checked(admissions, p.admission_count, admissions) ||
            !add_checked(evictions, p.eviction_count, evictions)) {
            return false;
        }
    }
    const AblationMetrics& m = s.metrics;
    return rounds == m.round_count && hits == m.lookup_hits &&
           misses == m.lookup_misses && source == m.source_load_bytes &&
           hit_bytes == m.hit_access_bytes && admissions == m.admission_count &&
           evictions == m.eviction_count;
}

bool valid_metrics(const AblationMetrics& m, uint64_t capacity_bytes) {
    if (!ratio_matches(m.lookup_hit_ratio, m.lookup_hits, m.route_event_count) ||
        !ratio_matches(m.unique_load_hit_ratio, m.unique_load_hit_count,
                       m.distinct_experts_accessed) ||
        !ratio_matches(m.byte_hit_ratio, m.hit_access_bytes, m.total_access_bytes)) {
        return false;
    }
    if (m.lookup_hits > m.route_event_count ||
        m.lookup_misses != m.route_event_count - m.lookup_hits) {
        return false;
    }
    if (m.distinct_experts_accessed > m.route_event_count) return false;
    if (m.unique_load_hit_count > m.distinct_experts_accessed) return false;
    if (m.unique_load_hit_count > m.lookup_hits) return false;
    if (m.hit_access_bytes > m.total_access_bytes ||
        m.source_load_bytes != m.total_access_bytes - m.hit_access_bytes) {
        return false;
    }
    if (m.admission_count > m.lookup_misses ||
        m.bypass_count != m.lookup_misses - m.admission_count) {
        return false;
    }
    return m.peak_resident_bytes <= capacity_bytes &&
           m.final_resident_bytes <= m.peak_resident_bytes;
}

bool valid_segment(const AblationSegmentMetrics& s, uint64_t capacity_bytes) {
    return valid_metrics(s.metrics, capacity_bytes) && phase_sums_match(s);
}

bool additive_totals_match(const AblationReplayReport& r) {
    auto sum_matches = [&](uint64_t AblationMetrics::*field) -> bool {
        uint64_t sum = 0;
        return add_three_checked(r.train.metrics.*field, r.validation.metrics.*field,
                                 r.holdout.metrics.*field, sum) &&
               sum == r.total.metrics.*field;
    };
    return sum_matches(&AblationMetrics::round_count) &&
           sum_matches(&AblationMetrics::route_event_count) &&
           sum_matches(&AblationMetrics::lookup_hits) &&
           sum_matches(&AblationMetrics::lookup_misses) &&
           sum_matches(&AblationMetrics::total_access_bytes) &&
           sum_matches(&AblationMetrics::hit_access_bytes) &&
           sum_matches(&AblationMetrics::source_load_bytes) &&
           sum_matches(&AblationMetrics::admission_count) &&
           sum_matches(&AblationMetrics::admission_bytes) &&
           sum_matches(&AblationMetrics::eviction_count) &&
           sum_matches(&AblationMetrics::eviction_bytes) &&
           sum_matches(&AblationMetrics::bypass_count);
}

bool phase_totals_match_segments(const AblationReplayReport& r) {
    for (size_t phase = 0; phase < r.total.phases.size(); ++phase) {
        const AblationPhaseMetrics& t = r.total.phases[phase];
        const AblationPhaseMetrics& tr = r.train.phases[phase];
        const AblationPhaseMetrics& va = r.validation.phases[phase];
        const AblationPhaseMetrics& ho = r.holdout.phases[phase];
        auto sum_ok = [&](uint64_t AblationPhaseMetrics::*field) -> bool {
            uint64_t sum = 0;
            return add_three_checked(tr.*field, va.*field, ho.*field, sum) &&
                   sum == t.*field;
        };
        if (!sum_ok(&AblationPhaseMetrics::round_count) ||
            !sum_ok(&AblationPhaseMetrics::lookup_hits) ||
            !sum_ok(&AblationPhaseMetrics::lookup_misses) ||
            !sum_ok(&AblationPhaseMetrics::source_load_bytes) ||
            !sum_ok(&AblationPhaseMetrics::hit_access_bytes) ||
            !sum_ok(&AblationPhaseMetrics::admission_count) ||
            !sum_ok(&AblationPhaseMetrics::eviction_count)) {
            return false;
        }
    }
    return true;
}

bool valid_report(const AblationReplayReport& r) {
    if (!valid_policy_config(r.policy)) return false;
    if (r.trace_complete != (r.trace_dropped_events == 0)) return false;
    if (!valid_replay_config(r.replay_config)) return false;
    if (r.catalog_size == 0) return false;
    const uint64_t capacity = r.policy.capacity_bytes;
    if (!valid_segment(r.train, capacity) || !valid_segment(r.validation, capacity) ||
        !valid_segment(r.holdout, capacity) || !valid_segment(r.total, capacity)) {
        return false;
    }
    const uint64_t max_segment_peak =
        std::max(r.train.metrics.peak_resident_bytes,
                 std::max(r.validation.metrics.peak_resident_bytes,
                          r.holdout.metrics.peak_resident_bytes));
    if (r.total.metrics.peak_resident_bytes != max_segment_peak) return false;
    if (r.total.metrics.final_resident_bytes !=
        r.holdout.metrics.final_resident_bytes) {
        return false;
    }
    if (!phase_totals_match_segments(r)) return false;
    return additive_totals_match(r);
}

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

bool report_matches_fit(const AblationReplayReport& r, const AblationFitReport& fit) {
    return same_identity(r.identity, fit.identity) &&
           r.stats_epoch == fit.stats_epoch &&
           r.placement_generation == fit.placement_generation &&
           r.source_label == fit.source_label &&
           r.synthetic_fixture == fit.synthetic_fixture &&
           r.trace_dropped_events == fit.trace_dropped_events &&
           r.trace_complete == fit.trace_complete &&
           same_replay_config(r.replay_config, fit.replay_config) &&
           r.catalog_size == fit.catalog_size;
}

// Dominates only when at least as good on both explicit train axes and strictly
// better on one. Identical points remain mutually non-dominated.
bool dominates(const AblationMetrics& a, const AblationMetrics& b) {
    const bool no_worse = a.source_load_bytes <= b.source_load_bytes &&
                          a.byte_hit_ratio >= b.byte_hit_ratio;
    const bool strictly_better = a.source_load_bytes < b.source_load_bytes ||
                                 a.byte_hit_ratio > b.byte_hit_ratio;
    return no_worse && strictly_better;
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

const char* cbo07_regime_table_schema_version() { return kSchema; }

bool build_cbo07_regime_table(const std::vector<Cbo07RegimeTableEntry>& entries,
                              Cbo07RegimeTable& out, std::string& err) {
    out = Cbo07RegimeTable{};
    if (entries.size() != 8) {
        err = "regime table requires exactly eight C1..C8 entries";
        return false;
    }
    unsigned seen_mask = 0;
    bool have_reference = false;
    AblationSelectionObjective reference_objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    size_t reference_catalog = 0;
    ReplayConfig reference_config;
    std::vector<const Cbo07RegimeTableEntry*> by_regime(8, nullptr);

    for (const Cbo07RegimeTableEntry& entry : entries) {
        const unsigned raw = static_cast<unsigned>(entry.regime);
        if (raw > 7u) {
            err = "invalid concurrency regime";
            return false;
        }
        const unsigned bit = 1u << raw;
        if ((seen_mask & bit) != 0u) {
            err = "duplicate concurrency regime";
            return false;
        }
        seen_mask |= bit;
        by_regime[raw] = &entry;
        const AblationFitReport& fit = entry.fit;
        if (!valid_objective(fit.objective)) {
            err = "invalid fit objective";
            return false;
        }
        if (fit.trace_complete != (fit.trace_dropped_events == 0)) {
            err = "fit completeness flag contradicts dropped-event count";
            return false;
        }
        if (fit.candidates.empty()) {
            err = "fit has no candidates";
            return false;
        }
        if (fit.selected_candidate_index >= fit.candidates.size()) {
            err = "selected candidate index out of range";
            return false;
        }
        if (entry.baseline_candidate_index >= fit.candidates.size()) {
            err = "baseline candidate index out of range";
            return false;
        }
        if (fit.selected_candidate_id.empty() ||
            fit.selected_candidate_id !=
                fit.candidates[fit.selected_candidate_index].candidate_id) {
            err = "selected candidate id mismatch";
            return false;
        }
        std::set<std::string> ids;
        for (const AblationFitCandidate& candidate : fit.candidates) {
            if (!valid_candidate_id(candidate.candidate_id)) {
                err = "invalid candidate id token";
                return false;
            }
            if (!ids.insert(candidate.candidate_id).second) {
                err = "duplicate candidate id";
                return false;
            }
            if (!report_matches_fit(candidate.report, fit) ||
                !valid_report(candidate.report)) {
                err = "candidate report provenance or metrics mismatch";
                return false;
            }
        }
        size_t incumbent = 0;
        bool have_incumbent = false;
        for (size_t i = 0; i < fit.candidates.size(); ++i) {
            if (!have_incumbent ||
                train_metric_better(fit.candidates[i].report.train.metrics,
                                    fit.candidates[incumbent].report.train.metrics,
                                    fit.objective)) {
                incumbent = i;
                have_incumbent = true;
            }
        }
        if (!have_incumbent || incumbent != fit.selected_candidate_index) {
            err = "selected candidate is not the train-only optimum";
            return false;
        }
        if (!have_reference) {
            reference_objective = fit.objective;
            reference_catalog = fit.catalog_size;
            reference_config = fit.replay_config;
            have_reference = true;
        } else if (fit.objective != reference_objective ||
                   fit.catalog_size != reference_catalog ||
                   !same_replay_config(fit.replay_config, reference_config)) {
            err = "regime fits use inconsistent objective/catalog/replay config";
            return false;
        }
    }
    if (seen_mask != 0xffu) {
        err = "regime table is missing one or more C1..C8 entries";
        return false;
    }

    Cbo07RegimeTable table;
    table.schema_version = kSchema;
    table.objective = reference_objective;
    table.rows.reserve(8);
    for (unsigned raw = 0; raw < 8u; ++raw) {
        const Cbo07RegimeTableEntry& entry = *by_regime[raw];
        const AblationFitReport& fit = entry.fit;
        Cbo07RegimeRow row;
        row.regime = entry.regime;
        row.concurrency_slots = cbo_concurrency_slots(entry.regime);
        row.selected_candidate_index = fit.selected_candidate_index;
        row.selected_candidate_id = fit.selected_candidate_id;
        row.baseline_candidate_index = entry.baseline_candidate_index;
        row.baseline_candidate_id =
            fit.candidates[entry.baseline_candidate_index].candidate_id;
        row.baseline = fit.candidates[entry.baseline_candidate_index].report;
        row.selected = fit.candidates[fit.selected_candidate_index].report;
        for (size_t i = 0; i < fit.candidates.size(); ++i) {
            bool dominated = false;
            for (size_t j = 0; j < fit.candidates.size(); ++j) {
                if (i == j) continue;
                if (dominates(fit.candidates[j].report.train.metrics,
                              fit.candidates[i].report.train.metrics)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                row.pareto_frontier_indices.push_back(i);
                row.pareto_frontier_candidate_ids.push_back(
                    fit.candidates[i].candidate_id);
            }
        }
        row.selected_on_pareto_frontier = false;
        row.baseline_on_pareto_frontier = false;
        for (const size_t idx : row.pareto_frontier_indices) {
            if (idx == row.selected_candidate_index) {
                row.selected_on_pareto_frontier = true;
            }
            if (idx == row.baseline_candidate_index) {
                row.baseline_on_pareto_frontier = true;
            }
        }
        table.rows.push_back(std::move(row));
    }
    out = std::move(table);
    err.clear();
    return true;
}

std::string render_cbo07_regime_table_json(const Cbo07RegimeTable& table) {
    std::string out;
    out.reserve(16384);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-table\",\"scope\":"
           "\"cpu-offline-dry-reporting-no-hardware-tps\",\"ordering\":"
           "\"canonical-c1-to-c8\",\"selection_scope\":\"train-only\","
           "\"pareto\":{\"cost\":\"minimize_source_load_bytes\","
           "\"benefit\":\"maximize_byte_hit_ratio\",\"segment\":\"train\"},"
           "\"unavailable_fields\":[\"host_bytes\",\"peer_bytes\","
           "\"predicted_critical_path_ns\",\"confidence\",\"emitted_tokens\","
           "\"bytes_per_emitted_token\"],\"objective\":\"";
    out += ablation_selection_objective_code(table.objective);
    out += "\",\"regime_count\":";
    out += std::to_string(table.rows.size());
    out += ",\"rows\":[";
    for (size_t r = 0; r < table.rows.size(); ++r) {
        const Cbo07RegimeRow& row = table.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"selected_candidate_index\":";
        out += std::to_string(row.selected_candidate_index);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"baseline_candidate_index\":";
        out += std::to_string(row.baseline_candidate_index);
        out += ",\"baseline_candidate_id\":";
        append_json_string(out, row.baseline_candidate_id);
        out += ",\"pareto_frontier_indices\":[";
        for (size_t i = 0; i < row.pareto_frontier_indices.size(); ++i) {
            if (i != 0) out += ',';
            out += std::to_string(row.pareto_frontier_indices[i]);
        }
        out += "],\"pareto_frontier_candidate_ids\":[";
        for (size_t i = 0; i < row.pareto_frontier_candidate_ids.size(); ++i) {
            if (i != 0) out += ',';
            append_json_string(out, row.pareto_frontier_candidate_ids[i]);
        }
        out += "],\"selected_on_pareto_frontier\":";
        out += row.selected_on_pareto_frontier ? "true" : "false";
        out += ",\"baseline_on_pareto_frontier\":";
        out += row.baseline_on_pareto_frontier ? "true" : "false";
        out += ",\"before\":";
        append_nested_report(out, row.baseline);
        out += ",\"after\":";
        append_nested_report(out, row.selected);
        out += ",\"host_bytes\":null,\"peer_bytes\":null,"
               "\"predicted_critical_path_ns\":null,\"confidence\":null,"
               "\"emitted_tokens\":null,\"bytes_per_emitted_token\":null}";
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
