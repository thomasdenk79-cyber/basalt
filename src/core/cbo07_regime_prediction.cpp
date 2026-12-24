// src/core/cbo07_regime_prediction.cpp - CBO-07 C1-C8 predicted CP/confidence join.
#include "basalt/core/cbo07_regime_prediction.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-prediction-v1";

bool safe_token(const std::string& value, size_t max_len = 128) {
    if (value.empty() || value.size() > max_len) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool finite_nonneg(const double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool finite_ratio(const double value) {
    return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

bool finite_any(const double value) { return std::isfinite(value); }

bool same_replay_config(const ReplayConfig& a, const ReplayConfig& b) {
    return a.split.train == b.split.train && a.split.validation == b.split.validation &&
           a.split.holdout == b.split.holdout && a.seed == b.seed &&
           a.max_rounds == b.max_rounds && a.max_events == b.max_events &&
           a.max_string_bytes == b.max_string_bytes;
}

bool same_identity(const TraceIdentity& a, const TraceIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit &&
           a.topology_hash == b.topology_hash && a.run_id == b.run_id;
}

bool same_shared_identity(const TraceIdentity& a, const TraceIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash;
}

bool valid_objective(const AblationSelectionObjective objective) {
    switch (objective) {
        case AblationSelectionObjective::minimize_source_load_bytes:
        case AblationSelectionObjective::maximize_lookup_hit_ratio:
        case AblationSelectionObjective::maximize_byte_hit_ratio:
            return true;
    }
    return false;
}

bool valid_phase(const ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

bool valid_clock_mode(const TraceStatsClockMode mode) {
    switch (mode) {
        case TraceStatsClockMode::none:
        case TraceStatsClockMode::elapsed_ns:
            return true;
    }
    return false;
}

const char* phase_code(const ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return "unknown";
}

const char* clock_mode_code(const TraceStatsClockMode mode) {
    switch (mode) {
        case TraceStatsClockMode::none: return "none";
        case TraceStatsClockMode::elapsed_ns: return "elapsed_ns";
    }
    return "unknown";
}

bool valid_candidate_order(const std::vector<CandidateCost>& candidates) {
    if (candidates.size() != 5) return false;
    static constexpr std::array<CostCandidateKind, 5> kOrder = {
        CostCandidateKind::local, CostCandidateKind::host_to_gpu,
        CostCandidateKind::cpu_execution, CostCandidateKind::peer_execution,
        CostCandidateKind::peer_weight_copy};
    for (size_t i = 0; i < kOrder.size(); ++i) {
        if (candidates[i].kind != kOrder[i]) return false;
    }
    return true;
}

bool valid_forecast(const DemandForecast& f) {
    return finite_nonneg(f.weighted_heat_rows) && finite_nonneg(f.rate_rows_per_round) &&
           finite_ratio(f.presence_per_round) && finite_nonneg(f.expected_routed_rows) &&
           finite_nonneg(f.expected_distinct_loads) &&
           finite_ratio(f.cold_presence_probability) && finite_ratio(f.confidence) &&
           f.expected_routed_rows >= f.expected_distinct_loads;
}

bool valid_estimate(const TraceCostExpertResult& result, double& local_horizon_ns,
                    bool& local_horizon_known) {
    const RouteCostEstimate& e = result.estimate;
    if (!e.valid || !finite_nonneg(e.expected_distinct_loads) ||
        !finite_nonneg(e.expected_routed_rows) || !finite_ratio(e.confidence)) {
        return false;
    }
    if (e.expected_distinct_loads != result.forecast.expected_distinct_loads ||
        e.expected_routed_rows != result.forecast.expected_routed_rows ||
        e.confidence != result.forecast.confidence) {
        return false;
    }
    if (!valid_candidate_order(e.candidates)) return false;
    bool any_eligible = false;
    for (const CandidateCost& c : e.candidates) {
        if (!finite_nonneg(c.nominal_compute_ns) ||
            !finite_nonneg(c.conservative_compute_ns) ||
            !finite_nonneg(c.nominal_transfer_ns) ||
            !finite_nonneg(c.conservative_transfer_ns) || !finite_nonneg(c.nominal_ns) ||
            !finite_nonneg(c.conservative_ns) || !finite_nonneg(c.selected_ns) ||
            !finite_nonneg(c.uncertainty_ns) || !finite_nonneg(c.horizon_selected_ns) ||
            !finite_nonneg(c.transfer_bytes_per_load) ||
            !finite_nonneg(c.total_transfer_bytes) ||
            (!c.eligible && c.low_confidence_fallback) ||
            (c.eligible && c.low_confidence_fallback != e.low_confidence_fallback)) {
            return false;
        }
        if (c.eligible) any_eligible = true;
    }
    // Accepted CBO-05 sets each succeeded candidate's low_confidence_fallback from
    // request.confidence < min_confidence and derives the route flag only from
    // candidates that evaluated successfully. When every candidate is ineligible the
    // route flag stays false even though forecast.low_confidence can be true, so the
    // equality is checked only when at least one candidate is eligible (and a route
    // flag of true still requires an eligible candidate).
    if (any_eligible) {
        if (e.low_confidence_fallback != result.forecast.low_confidence) return false;
    } else if (e.low_confidence_fallback) {
        return false;
    }
    const CandidateCost& local = e.candidates[0];
    const double expected_horizon = local.selected_ns * e.expected_distinct_loads;
    if (expected_horizon != local.horizon_selected_ns) return false;
    local_horizon_known = local.eligible && finite_nonneg(local.horizon_selected_ns);
    local_horizon_ns = local_horizon_known ? local.horizon_selected_ns : 0.0;
    return true;
}

bool valid_priced(const ExpertPlanExpert& priced) {
    return finite_nonneg(priced.benefit_ns) && finite_nonneg(priced.migration_cost_ns) &&
           finite_nonneg(priced.uncertainty_ns);
}

bool summarize_segment(const TraceCostPlanSegment& segment,
                       const TraceStatsSegment& stats_segment, uint64_t budget_generation,
                       Cbo07RegimePredictionSegment& out, std::string& err) {
    out = Cbo07RegimePredictionSegment{};
    if (segment.stats_generation != stats_segment.snapshot.generation ||
        segment.stats_epoch != stats_segment.snapshot.epoch) {
        err = "plan segment stats generation/epoch does not match stats snapshot";
        return false;
    }
    // replay_trace_expert_stats creates one fresh collector per chronological segment,
    // so every segment/nested snapshot epoch is the fresh-collector epoch 0. The plan
    // report's top-level stats_epoch is the caller-expected epoch echoed from the trace
    // expectation (e.g. 11), not this snapshot epoch; binding each segment pair to 0
    // rejects a mutated segment+nested epoch pair even when mutated consistently.
    if (segment.stats_epoch != 0) {
        err = "plan segment stats_epoch must be fresh-collector snapshot epoch 0";
        return false;
    }
    const ExpertPlan& plan = segment.plan;
    if (!plan.valid) {
        err = "plan segment is not valid";
        return false;
    }
    if (plan.stats_generation != segment.stats_generation ||
        plan.budget_generation != budget_generation) {
        err = "plan segment generation binding mismatch";
        return false;
    }
    if (!finite_nonneg(plan.baseline_value_ns) || !finite_nonneg(plan.planned_value_ns) ||
        !finite_nonneg(plan.migration_cost_ns) || !finite_any(plan.net_gain_ns)) {
        err = "plan segment value is non-finite or negative";
        return false;
    }
    // The accepted planner computes net_gain = planned - baseline - migration in long
    // double and rounds each value separately to double; allow only rounding-scale
    // drift of the double difference, never an arbitrary forged echo.
    {
        const double expected_net =
            plan.planned_value_ns - plan.baseline_value_ns - plan.migration_cost_ns;
        double scale = 1.0;
        scale = std::max(scale, std::fabs(plan.planned_value_ns));
        scale = std::max(scale, std::fabs(plan.baseline_value_ns));
        scale = std::max(scale, std::fabs(plan.migration_cost_ns));
        scale = std::max(scale, std::fabs(plan.net_gain_ns));
        if (!std::isfinite(expected_net) ||
            std::fabs(plan.net_gain_ns - expected_net) >
                8.0 * std::numeric_limits<double>::epsilon() * scale) {
            err = "plan segment net gain identity mismatch";
            return false;
        }
    }

    out.predicted_baseline_value_ns = plan.baseline_value_ns;
    out.predicted_planned_value_ns = plan.planned_value_ns;
    out.predicted_migration_cost_ns = plan.migration_cost_ns;
    out.predicted_net_gain_ns = plan.net_gain_ns;
    out.admitted_bytes = plan.admitted_bytes;
    out.evicted_bytes = plan.evicted_bytes;
    out.admitted_count = plan.admitted_count;
    out.evicted_count = plan.evicted_count;
    out.observed_experts = static_cast<uint64_t>(segment.experts.size());
    if (segment.experts.empty()) {
        if (plan.changed || plan.baseline_value_ns != 0.0 || plan.planned_value_ns != 0.0 ||
            plan.migration_cost_ns != 0.0 || plan.net_gain_ns != 0.0 ||
            plan.admitted_bytes != 0 || plan.evicted_bytes != 0 || plan.admitted_count != 0 ||
            plan.evicted_count != 0 || !plan.admits.empty() || !plan.evicts.empty()) {
            err = "empty plan segment has non-empty changes/values";
            return false;
        }
        out.confidence_known = false;
        out.predicted_critical_path_known = false;
        return true;
    }

    bool have_previous = false;
    bool have_confidence = false;
    uint32_t previous_layer = 0;
    uint32_t previous_expert = 0;
    double confidence_min = 0.0;
    long double critical_sum = 0.0L;
    bool all_local_known = true;
    for (const TraceCostExpertResult& result : segment.experts) {
        if (have_previous) {
            if (result.layer_id < previous_layer ||
                (result.layer_id == previous_layer && result.expert_id <= previous_expert)) {
                err = "plan segment experts are not strictly sorted by layer/expert";
                return false;
            }
        }
        have_previous = true;
        previous_layer = result.layer_id;
        previous_expert = result.expert_id;
        if (result.observed_rounds == 0 || !valid_forecast(result.forecast)) {
            err = "plan segment expert forecast/round denominator invalid";
            return false;
        }
        double local_horizon_ns = 0.0;
        bool local_known = false;
        if (!valid_estimate(result, local_horizon_ns, local_known) ||
            !valid_priced(result.priced) || result.priced.layer_id != result.layer_id ||
            result.priced.expert_id != result.expert_id) {
            err = "plan segment expert estimate/priced row invalid";
            return false;
        }
        if (!have_confidence || result.estimate.confidence < confidence_min) {
            confidence_min = result.estimate.confidence;
            have_confidence = true;
        }
        if (result.estimate.low_confidence_fallback) ++out.low_confidence_experts;
        if (!result.priced.cost_known) ++out.cost_unknown_experts;
        if (!local_known) {
            all_local_known = false;
        } else {
            critical_sum += static_cast<long double>(local_horizon_ns);
        }
    }
    out.confidence_known = true;
    out.confidence_min = confidence_min;
    if (all_local_known) {
        const double critical = static_cast<double>(critical_sum);
        if (!finite_nonneg(critical)) {
            err = "predicted critical path sum is non-finite";
            return false;
        }
        out.predicted_critical_path_known = true;
        out.predicted_critical_path_ns = critical;
    } else {
        out.predicted_critical_path_known = false;
        out.predicted_critical_path_ns = 0.0;
    }
    return true;
}

bool validate_table(const Cbo07RegimeTable& table, std::string& err) {
    if (table.schema_version != cbo07_regime_table_schema_version()) {
        err = "regime table schema mismatch";
        return false;
    }
    if (!valid_objective(table.objective)) {
        err = "regime table objective invalid";
        return false;
    }
    if (table.rows.size() != 8) {
        err = "regime table requires exactly eight C1..C8 rows";
        return false;
    }
    bool have_reference = false;
    ReplayConfig reference_config;
    size_t reference_catalog = 0;
    TraceIdentity reference_identity;
    for (size_t r = 0; r < table.rows.size(); ++r) {
        const Cbo07RegimeRow& row = table.rows[r];
        const unsigned raw = static_cast<unsigned>(row.regime);
        if (raw != r || raw > 7u ||
            row.concurrency_slots != cbo_concurrency_slots(row.regime) ||
            row.concurrency_slots != static_cast<uint32_t>(r + 1)) {
            err = "regime table rows are not canonical C1..C8";
            return false;
        }
        if (!safe_token(row.selected_candidate_id, 64) ||
            !safe_token(row.baseline_candidate_id, 64)) {
            err = "regime table candidate id token is empty or unsafe";
            return false;
        }
        const AblationReplayReport& selected = row.selected;
        const AblationReplayReport& baseline = row.baseline;
        if (!same_identity(selected.identity, baseline.identity) ||
            !same_replay_config(selected.replay_config, baseline.replay_config) ||
            selected.stats_epoch != baseline.stats_epoch ||
            selected.placement_generation != baseline.placement_generation ||
            selected.source_label != baseline.source_label ||
            selected.synthetic_fixture != baseline.synthetic_fixture ||
            selected.trace_dropped_events != baseline.trace_dropped_events ||
            selected.trace_complete != baseline.trace_complete ||
            selected.catalog_size != baseline.catalog_size) {
            err = "regime table selected/baseline provenance mismatch";
            return false;
        }
        if (selected.trace_complete != (selected.trace_dropped_events == 0) ||
            selected.catalog_size == 0) {
            err = "regime table row completeness/catalog invalid";
            return false;
        }
        if (!safe_token(selected.identity.model_id) ||
            !safe_token(selected.identity.pack_sha256) ||
            !safe_token(selected.identity.engine_commit) ||
            !safe_token(selected.identity.topology_hash) ||
            !safe_token(selected.identity.run_id)) {
            err = "regime table identity token is empty or unsafe";
            return false;
        }
        if (!have_reference) {
            have_reference = true;
            reference_config = selected.replay_config;
            reference_catalog = selected.catalog_size;
            reference_identity = selected.identity;
        } else if (!same_replay_config(selected.replay_config, reference_config) ||
                   selected.catalog_size != reference_catalog ||
                   !same_shared_identity(selected.identity, reference_identity)) {
            err = "regime table rows do not share model/pack/engine/topology/config/catalog";
            return false;
        }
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

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

void append_segment(std::string& out, const Cbo07RegimePredictionSegment& s) {
    out += "{\"observed_experts\":";
    out += std::to_string(s.observed_experts);
    out += ",\"low_confidence_experts\":";
    out += std::to_string(s.low_confidence_experts);
    out += ",\"cost_unknown_experts\":";
    out += std::to_string(s.cost_unknown_experts);
    out += ",\"confidence_known\":";
    append_bool(out, s.confidence_known);
    out += ",\"confidence_min\":";
    if (s.confidence_known) {
        append_double(out, s.confidence_min);
    } else {
        out += "null";
    }
    out += ",\"predicted_critical_path_known\":";
    append_bool(out, s.predicted_critical_path_known);
    out += ",\"predicted_critical_path_ns\":";
    if (s.predicted_critical_path_known) {
        append_double(out, s.predicted_critical_path_ns);
    } else {
        out += "null";
    }
    out += ",\"predicted_baseline_value_ns\":";
    append_double(out, s.predicted_baseline_value_ns);
    out += ",\"predicted_planned_value_ns\":";
    append_double(out, s.predicted_planned_value_ns);
    out += ",\"predicted_migration_cost_ns\":";
    append_double(out, s.predicted_migration_cost_ns);
    out += ",\"predicted_net_gain_ns\":";
    append_double(out, s.predicted_net_gain_ns);
    out += ",\"admitted_bytes\":";
    out += std::to_string(s.admitted_bytes);
    out += ",\"evicted_bytes\":";
    out += std::to_string(s.evicted_bytes);
    out += ",\"admitted_count\":";
    out += std::to_string(s.admitted_count);
    out += ",\"evicted_count\":";
    out += std::to_string(s.evicted_count);
    out.push_back('}');
}

}  // namespace

const char* cbo07_regime_prediction_schema_version() { return kSchema; }

bool build_cbo07_regime_prediction(const Cbo07RegimeTable& table,
                                   const std::vector<Cbo07RegimePredictionEntry>& entries,
                                   Cbo07RegimePredictionReport& out, std::string& err) {
    out = Cbo07RegimePredictionReport{};
    err.clear();
    if (!validate_table(table, err)) {
        out = Cbo07RegimePredictionReport{};
        return false;
    }
    if (entries.size() != 8) {
        err = "regime prediction requires exactly eight C1..C8 entries";
        out = Cbo07RegimePredictionReport{};
        return false;
    }

    std::array<const Cbo07RegimePredictionEntry*, 8> by_regime{};
    for (const Cbo07RegimePredictionEntry& entry : entries) {
        const unsigned raw = static_cast<unsigned>(entry.regime);
        if (raw > 7u) {
            err = "invalid concurrency regime";
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        if (by_regime[raw] != nullptr) {
            err = "duplicate concurrency regime";
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        by_regime[raw] = &entry;
    }

    Cbo07RegimePredictionReport report;
    report.schema_version = kSchema;
    report.objective = table.objective;
    report.rows.reserve(8);
    bool have_phase = false;
    ExpertPhase shared_phase = ExpertPhase::decode;
    TraceStatsClockMode shared_clock = TraceStatsClockMode::none;

    for (unsigned raw = 0; raw < 8u; ++raw) {
        const Cbo07RegimeRow& table_row = table.rows[raw];
        const Cbo07RegimePredictionEntry& entry = *by_regime[raw];
        const TraceCostPlanReplayReport& plan = entry.plan;
        const AblationReplayReport& selected = table_row.selected;

        if (!same_identity(plan.identity, selected.identity) ||
            plan.stats_epoch != selected.stats_epoch ||
            plan.placement_generation != selected.placement_generation ||
            !same_replay_config(plan.replay_config, selected.replay_config) ||
            plan.catalog_size != selected.catalog_size ||
            plan.source_label != selected.source_label ||
            plan.synthetic_fixture != selected.synthetic_fixture ||
            plan.trace_dropped_events != selected.trace_dropped_events ||
            plan.trace_complete != selected.trace_complete) {
            err = "plan report provenance does not match regime table selected trace";
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        if (!valid_phase(plan.phase) || !valid_clock_mode(plan.clock_mode)) {
            err = "plan report phase/clock mode invalid";
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        if (!have_phase) {
            have_phase = true;
            shared_phase = plan.phase;
            shared_clock = plan.clock_mode;
            report.model_id = selected.identity.model_id;
            report.pack_sha256 = selected.identity.pack_sha256;
            report.engine_commit = selected.identity.engine_commit;
            report.topology_hash = selected.identity.topology_hash;
            report.phase = phase_code(plan.phase);
            report.clock_mode = clock_mode_code(plan.clock_mode);
            report.seed = plan.replay_config.seed;
        } else if (plan.phase != shared_phase || plan.clock_mode != shared_clock) {
            err = "plan reports do not share one phase/clock mode";
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        const TraceStatsReplayReport& stats = plan.stats;
        if (!same_identity(stats.identity, plan.identity) ||
            stats.stats_epoch != plan.stats_epoch ||
            stats.placement_generation != plan.placement_generation ||
            !same_replay_config(stats.replay_config, plan.replay_config) ||
            stats.clock_mode != plan.clock_mode || stats.catalog_size != plan.catalog_size ||
            stats.source_label != plan.source_label ||
            stats.synthetic_fixture != plan.synthetic_fixture ||
            stats.trace_dropped_events != plan.trace_dropped_events ||
            stats.trace_complete != plan.trace_complete) {
            err = "plan report nested stats provenance mismatch";
            out = Cbo07RegimePredictionReport{};
            return false;
        }

        Cbo07RegimePredictionRow row;
        row.regime = table_row.regime;
        row.concurrency_slots = table_row.concurrency_slots;
        row.selected_candidate_id = table_row.selected_candidate_id;
        if (!summarize_segment(plan.train, stats.train, plan.budget_generation, row.train,
                               err) ||
            !summarize_segment(plan.validation, stats.validation, plan.budget_generation,
                               row.validation, err) ||
            !summarize_segment(plan.holdout, stats.holdout, plan.budget_generation,
                               row.holdout, err) ||
            !summarize_segment(plan.total, stats.total, plan.budget_generation, row.total,
                               err)) {
            out = Cbo07RegimePredictionReport{};
            return false;
        }
        report.rows.push_back(std::move(row));
    }
    out = std::move(report);
    return true;
}

std::string render_cbo07_regime_prediction_json(const Cbo07RegimePredictionReport& report) {
    std::string out;
    out.reserve(8192);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-prediction\",\"scope\":"
           "\"cpu-offline-dry-c1-c8-predicted-local-baseline-horizon-ns-and-heuristic-"
           "collector-confidence-no-hardware-tps\",\"ordering\":\"canonical-c1-to-c8\","
           "\"prediction_scope\":\"sum-over-observed-experts-of-local-candidate-"
           "horizon-selected-ns-serial-diagnostic\",\"confidence_scope\":\"min-over-"
           "observed-experts-of-collector-sample-age-heuristic-not-calibrated-residual\","
           "\"unavailable_fields\":[\"host_bytes\",\"peer_bytes\","
           "\"calibrated_confidence\",\"emitted_tokens\"],\"objective\":\"";
    out += ablation_selection_objective_code(report.objective);
    out += "\",\"model_id\":";
    append_json_string(out, report.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, report.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, report.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, report.topology_hash);
    out += ",\"phase\":";
    append_json_string(out, report.phase);
    out += ",\"clock_mode\":";
    append_json_string(out, report.clock_mode);
    out += ",\"seed\":";
    out += std::to_string(report.seed);
    out += ",\"regime_count\":";
    out += std::to_string(report.rows.size());
    out += ",\"rows\":[";
    for (size_t r = 0; r < report.rows.size(); ++r) {
        const Cbo07RegimePredictionRow& row = report.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"segments\":{\"train\":";
        append_segment(out, row.train);
        out += ",\"validation\":";
        append_segment(out, row.validation);
        out += ",\"holdout\":";
        append_segment(out, row.holdout);
        out += ",\"total\":";
        append_segment(out, row.total);
        out += "}}";
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
