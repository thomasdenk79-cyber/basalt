// src/core/cbo07_regime_pareto.cpp - CBO-07 C1-C8 Pareto/goal-conflict report.
#include "basalt/core/cbo07_regime_pareto.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-pareto-v1";

bool finite_any(const double value) { return std::isfinite(value); }

double canonical_zero(double value) { return value == 0.0 ? 0.0 : value; }

double signed_byte_delta(uint64_t baseline, uint64_t selected) {
    const long double delta = static_cast<long double>(selected) -
                              static_cast<long double>(baseline);
    return canonical_zero(static_cast<double>(delta));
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

Cbo07ParetoOutcome classify_outcome(uint64_t baseline_bytes, uint64_t selected_bytes,
                                    double baseline_ratio, double selected_ratio) {
    const bool bytes_better = selected_bytes < baseline_bytes;
    const bool bytes_worse = selected_bytes > baseline_bytes;
    const bool ratio_better = selected_ratio > baseline_ratio;
    const bool ratio_worse = selected_ratio < baseline_ratio;
    if (!bytes_worse && !ratio_worse && (bytes_better || ratio_better)) {
        return Cbo07ParetoOutcome::selected_dominates;
    }
    if (!bytes_better && !ratio_better && (bytes_worse || ratio_worse)) {
        return Cbo07ParetoOutcome::baseline_dominates;
    }
    if (!bytes_better && !bytes_worse && !ratio_better && !ratio_worse) {
        return Cbo07ParetoOutcome::equal_on_axes;
    }
    return Cbo07ParetoOutcome::tradeoff_open;
}

// Derive one chronological segment from validated accepted reports. Fails closed
// on a non-finite delta (cannot occur for validated table metrics, but keeps the
// builder safe if accepted metrics ever change).
bool fill_segment(const AblationSegmentMetrics& baseline, const AblationSegmentMetrics& selected,
                  const Cbo07RegimePredictionSegment& prediction,
                  Cbo07RegimeParetoSegment& out, std::string& err) {
    out = Cbo07RegimeParetoSegment{};
    const AblationMetrics& b = baseline.metrics;
    const AblationMetrics& s = selected.metrics;
    out.baseline_source_load_bytes = b.source_load_bytes;
    out.selected_source_load_bytes = s.source_load_bytes;
    out.source_load_bytes_delta = signed_byte_delta(b.source_load_bytes, s.source_load_bytes);
    out.baseline_byte_hit_ratio = b.byte_hit_ratio;
    out.selected_byte_hit_ratio = s.byte_hit_ratio;
    out.byte_hit_ratio_delta = canonical_zero(s.byte_hit_ratio - b.byte_hit_ratio);
    out.baseline_peak_resident_bytes = b.peak_resident_bytes;
    out.selected_peak_resident_bytes = s.peak_resident_bytes;
    out.peak_resident_bytes_delta =
        signed_byte_delta(b.peak_resident_bytes, s.peak_resident_bytes);
    if (!finite_any(out.source_load_bytes_delta) ||
        !finite_any(out.byte_hit_ratio_delta) ||
        !finite_any(out.peak_resident_bytes_delta)) {
        err = "pareto segment delta is non-finite";
        return false;
    }
    out.outcome = classify_outcome(b.source_load_bytes, s.source_load_bytes,
                                   b.byte_hit_ratio, s.byte_hit_ratio);
    out.goal_conflict = out.outcome == Cbo07ParetoOutcome::tradeoff_open;
    const bool bytes_reduced = s.source_load_bytes < b.source_load_bytes;
    const bool bytes_increased = s.source_load_bytes > b.source_load_bytes;
    const bool memory_increased = s.peak_resident_bytes > b.peak_resident_bytes;
    const bool memory_reduced = s.peak_resident_bytes < b.peak_resident_bytes;
    out.transfer_vs_memory_conflict =
        (bytes_reduced && memory_increased) || (bytes_increased && memory_reduced);
    out.predicted_net_gain_negative = prediction.predicted_net_gain_ns < 0.0;

    // Echo the accepted prediction segment unchanged (separate units, never added).
    out.observed_experts = prediction.observed_experts;
    out.low_confidence_experts = prediction.low_confidence_experts;
    out.cost_unknown_experts = prediction.cost_unknown_experts;
    out.confidence_known = prediction.confidence_known;
    out.confidence_min = prediction.confidence_known ? prediction.confidence_min : 0.0;
    out.predicted_critical_path_known = prediction.predicted_critical_path_known;
    out.predicted_critical_path_ns =
        prediction.predicted_critical_path_known ? prediction.predicted_critical_path_ns : 0.0;
    out.predicted_baseline_value_ns = prediction.predicted_baseline_value_ns;
    out.predicted_planned_value_ns = prediction.predicted_planned_value_ns;
    out.predicted_migration_cost_ns = prediction.predicted_migration_cost_ns;
    out.predicted_net_gain_ns = prediction.predicted_net_gain_ns;
    out.admitted_bytes = prediction.admitted_bytes;
    out.evicted_bytes = prediction.evicted_bytes;
    out.admitted_count = prediction.admitted_count;
    out.evicted_count = prediction.evicted_count;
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

void append_segment(std::string& out, const Cbo07RegimeParetoSegment& s) {
    out += "{\"baseline_source_load_bytes\":";
    out += std::to_string(s.baseline_source_load_bytes);
    out += ",\"selected_source_load_bytes\":";
    out += std::to_string(s.selected_source_load_bytes);
    out += ",\"source_load_bytes_delta\":";
    append_double(out, s.source_load_bytes_delta);
    out += ",\"baseline_byte_hit_ratio\":";
    append_double(out, s.baseline_byte_hit_ratio);
    out += ",\"selected_byte_hit_ratio\":";
    append_double(out, s.selected_byte_hit_ratio);
    out += ",\"byte_hit_ratio_delta\":";
    append_double(out, s.byte_hit_ratio_delta);
    out += ",\"baseline_peak_resident_bytes\":";
    out += std::to_string(s.baseline_peak_resident_bytes);
    out += ",\"selected_peak_resident_bytes\":";
    out += std::to_string(s.selected_peak_resident_bytes);
    out += ",\"peak_resident_bytes_delta\":";
    append_double(out, s.peak_resident_bytes_delta);
    out += ",\"outcome\":";
    append_json_string(out, cbo07_pareto_outcome_code(s.outcome));
    out += ",\"goal_conflict\":";
    append_bool(out, s.goal_conflict);
    out += ",\"transfer_vs_memory_conflict\":";
    append_bool(out, s.transfer_vs_memory_conflict);
    out += ",\"predicted_net_gain_negative\":";
    append_bool(out, s.predicted_net_gain_negative);
    out += ",\"observed_experts\":";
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

const char* cbo07_regime_pareto_schema_version() { return kSchema; }

const char* cbo07_pareto_outcome_code(const Cbo07ParetoOutcome outcome) {
    switch (outcome) {
        case Cbo07ParetoOutcome::selected_dominates:
            return "selected_dominates";
        case Cbo07ParetoOutcome::baseline_dominates:
            return "baseline_dominates";
        case Cbo07ParetoOutcome::tradeoff_open:
            return "tradeoff_open";
        case Cbo07ParetoOutcome::equal_on_axes:
            return "equal_on_axes";
    }
    return "";
}

bool valid_phase_code(const std::string& phase) {
    return phase == "prefill" || phase == "decode" || phase == "verify" ||
           phase == "draft";
}

bool valid_clock_code(const std::string& clock_mode) {
    return clock_mode == "none" || clock_mode == "elapsed_ns";
}

bool finite_nonneg(const double value) { return std::isfinite(value) && value >= 0.0; }

bool valid_prediction_segment(const Cbo07RegimePredictionSegment& s,
                              const std::string& what, std::string& err) {
    if (s.low_confidence_experts > s.observed_experts ||
        s.cost_unknown_experts > s.observed_experts) {
        err = what + " low-confidence/cost-unknown counts exceed observed experts";
        return false;
    }
    if (s.observed_experts == 0) {
        if (s.confidence_known || s.confidence_min != 0.0 ||
            s.predicted_critical_path_known || s.predicted_critical_path_ns != 0.0 ||
            s.predicted_baseline_value_ns != 0.0 ||
            s.predicted_planned_value_ns != 0.0 ||
            s.predicted_migration_cost_ns != 0.0 || s.predicted_net_gain_ns != 0.0 ||
            s.admitted_bytes != 0 || s.evicted_bytes != 0 || s.admitted_count != 0 ||
            s.evicted_count != 0) {
            err = what + " empty segment must have zero values and unknown confidence/cp";
            return false;
        }
        return true;
    }
    if (!s.confidence_known || !finite_nonneg(s.confidence_min) ||
        s.confidence_min > 1.0) {
        err = what + " confidence must be known and finite in [0,1]";
        return false;
    }
    if (s.predicted_critical_path_known) {
        if (!finite_nonneg(s.predicted_critical_path_ns)) {
            err = what + " predicted critical path must be finite non-negative";
            return false;
        }
    } else if (s.predicted_critical_path_ns != 0.0) {
        err = what + " unknown predicted critical path must be zero";
        return false;
    }
    if (!finite_nonneg(s.predicted_baseline_value_ns) ||
        !finite_nonneg(s.predicted_planned_value_ns) ||
        !finite_nonneg(s.predicted_migration_cost_ns) ||
        !finite_any(s.predicted_net_gain_ns)) {
        err = what + " planner value is non-finite or negative";
        return false;
    }
    const double expected_net = s.predicted_planned_value_ns -
                                s.predicted_baseline_value_ns -
                                s.predicted_migration_cost_ns;
    double scale = 1.0;
    scale = std::max(scale, std::fabs(s.predicted_planned_value_ns));
    scale = std::max(scale, std::fabs(s.predicted_baseline_value_ns));
    scale = std::max(scale, std::fabs(s.predicted_migration_cost_ns));
    scale = std::max(scale, std::fabs(s.predicted_net_gain_ns));
    if (!std::isfinite(expected_net) ||
        std::fabs(s.predicted_net_gain_ns - expected_net) >
            8.0 * std::numeric_limits<double>::epsilon() * scale) {
        err = what + " predicted net gain identity mismatch";
        return false;
    }
    return true;
}

bool validate_decoded_prediction(const Cbo07RegimePredictionReport& prediction,
                                 const Cbo07RegimeTable& table,
                                 const Cbo07RegimeEmittedReport& emitted,
                                 std::string& err) {
    if (prediction.schema_version != cbo07_regime_prediction_schema_version()) {
        err = "prediction report schema mismatch";
        return false;
    }
    if (!valid_objective(prediction.objective) ||
        prediction.objective != table.objective ||
        prediction.objective != emitted.objective) {
        err = "pareto report objective mismatch";
        return false;
    }
    if (table.rows.size() != 8 || emitted.rows.size() != 8 ||
        prediction.rows.size() != 8) {
        err = "pareto report requires canonical eight-row accepted reports";
        return false;
    }
    if (emitted.model_id != prediction.model_id ||
        emitted.topology_hash != prediction.topology_hash ||
        emitted.engine_commit != prediction.engine_commit ||
        emitted.seed != prediction.seed ||
        table.rows[0].selected.identity.pack_sha256 != prediction.pack_sha256) {
        err = "emitted/prediction report shared provenance mismatch";
        return false;
    }
    if (!valid_phase_code(prediction.phase) ||
        !valid_clock_code(prediction.clock_mode)) {
        err = "prediction report phase/clock mode invalid";
        return false;
    }
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimePredictionRow& prow = prediction.rows[r];
        const Cbo07RegimeRow& trow = table.rows[r];
        const unsigned raw = static_cast<unsigned>(prow.regime);
        if (raw != r || raw > 7u ||
            prow.concurrency_slots != static_cast<uint32_t>(r + 1) ||
            trow.concurrency_slots != prow.concurrency_slots ||
            prow.selected_candidate_id != trow.selected_candidate_id) {
            err = "prediction report rows are not canonical C1..C8";
            return false;
        }
        const std::string base = "prediction report c" + std::to_string(r + 1);
        if (!valid_prediction_segment(prow.train, base + " train", err) ||
            !valid_prediction_segment(prow.validation, base + " validation", err) ||
            !valid_prediction_segment(prow.holdout, base + " holdout", err) ||
            !valid_prediction_segment(prow.total, base + " total", err)) {
            return false;
        }
    }
    return true;
}

bool derive_cbo07_regime_pareto(const std::vector<Cbo07RegimeTableEntry>& table_entries,
                                const Cbo07RegimeTable& table,
                                const Cbo07RegimeEmittedReport& emitted,
                                const Cbo07RegimePredictionReport& prediction,
                                Cbo07RegimeParetoReport& out, std::string& err) {
    out = Cbo07RegimeParetoReport{};
    err.clear();
    if (table.rows.size() != 8 || emitted.rows.size() != 8 || prediction.rows.size() != 8) {
        err = "pareto report requires canonical eight-row accepted reports";
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    if (!valid_objective(table.objective) || emitted.objective != table.objective ||
        prediction.objective != table.objective) {
        err = "pareto report objective mismatch";
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    if (emitted.model_id != prediction.model_id ||
        emitted.topology_hash != prediction.topology_hash ||
        emitted.engine_commit != prediction.engine_commit ||
        emitted.seed != prediction.seed) {
        err = "emitted/prediction report shared provenance mismatch";
        out = Cbo07RegimeParetoReport{};
        return false;
    }

    std::array<const Cbo07RegimeTableEntry*, 8> entries_by_regime{};
    for (const Cbo07RegimeTableEntry& entry : table_entries) {
        const unsigned raw = static_cast<unsigned>(entry.regime);
        if (raw > 7u || entries_by_regime[raw] != nullptr) {
            err = "pareto report table entries not canonical C1..C8";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        entries_by_regime[raw] = &entry;
    }

    Cbo07RegimeParetoReport report;
    report.schema_version = kSchema;
    report.objective = table.objective;
    report.model_id = emitted.model_id;
    report.pack_sha256 = prediction.pack_sha256;
    report.engine_commit = emitted.engine_commit;
    report.topology_hash = emitted.topology_hash;
    report.build_id = emitted.build_id;
    report.flags_hash = emitted.flags_hash;
    report.workload_hash = emitted.workload_hash;
    report.phase = prediction.phase;
    report.clock_mode = prediction.clock_mode;
    report.seed = emitted.seed;
    report.rows.reserve(8);

    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeRow& trow = table.rows[r];
        const Cbo07RegimeEmittedRow& erow = emitted.rows[r];
        const Cbo07RegimePredictionRow& prow = prediction.rows[r];
        const unsigned raw = static_cast<unsigned>(trow.regime);
        if (raw != r || raw > 7u ||
            static_cast<unsigned>(erow.regime) != raw ||
            static_cast<unsigned>(prow.regime) != raw ||
            trow.concurrency_slots != static_cast<uint32_t>(r + 1) ||
            erow.concurrency_slots != trow.concurrency_slots ||
            prow.concurrency_slots != trow.concurrency_slots) {
            err = "pareto report rows are not canonical C1..C8";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        if (erow.selected_candidate_id != trow.selected_candidate_id ||
            prow.selected_candidate_id != trow.selected_candidate_id) {
            err = "pareto report selected candidate id mismatch across accepted reports";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        if (erow.byte_hit_ratio != trow.selected.total.metrics.byte_hit_ratio ||
            erow.source_load_bytes != trow.selected.total.metrics.source_load_bytes) {
            err = "emitted report axes do not match accepted table selected total";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        const Cbo07RegimeTableEntry* entry = entries_by_regime[r];
        if (entry == nullptr) {
            err = "missing accepted table entry for regime";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        const size_t candidate_count = entry->fit.candidates.size();
        const size_t frontier_size = trow.pareto_frontier_indices.size();
        if (candidate_count == 0 || frontier_size > candidate_count ||
            trow.pareto_frontier_candidate_ids.size() != frontier_size) {
            err = "accepted table frontier/candidate count invalid";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        const std::string baseline_policy = ablation_policy_code(trow.baseline.policy.policy);
        const std::string selected_policy = ablation_policy_code(trow.selected.policy.policy);
        if (baseline_policy.empty() || selected_policy.empty() ||
            erow.policy != selected_policy) {
            err = "accepted table/emitted policy code mismatch";
            out = Cbo07RegimeParetoReport{};
            return false;
        }

        Cbo07RegimeParetoRow row;
        row.regime = trow.regime;
        row.concurrency_slots = trow.concurrency_slots;
        row.baseline_candidate_id = trow.baseline_candidate_id;
        row.selected_candidate_id = trow.selected_candidate_id;
        row.baseline_policy = baseline_policy;
        row.selected_policy = selected_policy;
        row.candidate_count = candidate_count;
        row.pareto_frontier_size = frontier_size;
        row.dominated_candidate_count = candidate_count - frontier_size;
        row.pareto_frontier_candidate_ids = trow.pareto_frontier_candidate_ids;
        row.baseline_on_pareto_frontier = trow.baseline_on_pareto_frontier;
        row.selected_on_pareto_frontier = trow.selected_on_pareto_frontier;
        row.run_id = erow.run_id;
        row.emitted_tokens = erow.emitted_tokens;
        row.wall_ns = erow.wall_ns;
        row.output_tps = erow.output_tps;
        row.bytes_per_emitted_token = erow.bytes_per_emitted_token;
        row.failed_requests = erow.failed_requests;
        row.quality_gate_id = erow.quality_gate_id;
        if (!finite_any(row.output_tps) || !finite_any(row.bytes_per_emitted_token)) {
            err = "accepted emitted metrics are non-finite";
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        if (!fill_segment(trow.baseline.train, trow.selected.train, prow.train, row.train,
                          err) ||
            !fill_segment(trow.baseline.validation, trow.selected.validation,
                          prow.validation, row.validation, err) ||
            !fill_segment(trow.baseline.holdout, trow.selected.holdout, prow.holdout,
                          row.holdout, err) ||
            !fill_segment(trow.baseline.total, trow.selected.total, prow.total, row.total,
                          err)) {
            out = Cbo07RegimeParetoReport{};
            return false;
        }
        row.any_goal_conflict = false;
        for (const Cbo07RegimeParetoSegment* seg :
             {&row.train, &row.validation, &row.holdout, &row.total}) {
            row.any_goal_conflict = row.any_goal_conflict || seg->goal_conflict ||
                                    seg->transfer_vs_memory_conflict ||
                                    seg->predicted_net_gain_negative;
        }
        // Deterministic range of the baseline->selected delta across the three
        // chronological segments only (total is their sum and not a replicate).
        row.segment_range_source_load_bytes_delta_min =
            std::min({row.train.source_load_bytes_delta,
                      row.validation.source_load_bytes_delta,
                      row.holdout.source_load_bytes_delta});
        row.segment_range_source_load_bytes_delta_max =
            std::max({row.train.source_load_bytes_delta,
                      row.validation.source_load_bytes_delta,
                      row.holdout.source_load_bytes_delta});
        row.segment_range_byte_hit_ratio_delta_min =
            std::min({row.train.byte_hit_ratio_delta,
                      row.validation.byte_hit_ratio_delta,
                      row.holdout.byte_hit_ratio_delta});
        row.segment_range_byte_hit_ratio_delta_max =
            std::max({row.train.byte_hit_ratio_delta,
                      row.validation.byte_hit_ratio_delta,
                      row.holdout.byte_hit_ratio_delta});
        report.rows.push_back(std::move(row));
    }
    out = std::move(report);
    return true;
}


bool build_cbo07_regime_pareto(const std::vector<Cbo07RegimeTableEntry>& table_entries,
                               const std::vector<Cbo07RegimePredictionEntry>& prediction_entries,
                               const std::vector<RunSummary>& summaries,
                               Cbo07RegimeParetoReport& out, std::string& err) {
    out = Cbo07RegimeParetoReport{};
    err.clear();

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(table_entries, table, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    Cbo07RegimeEmittedReport emitted;
    if (!build_cbo07_regime_emitted_report(table_entries, summaries, emitted, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    Cbo07RegimePredictionReport prediction;
    if (!build_cbo07_regime_prediction(table, prediction_entries, prediction, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    return derive_cbo07_regime_pareto(table_entries, table, emitted, prediction, out, err);
}

bool build_cbo07_regime_pareto_from_prediction_report(
    const std::vector<Cbo07RegimeTableEntry>& table_entries,
    const Cbo07RegimePredictionReport& prediction, const std::vector<RunSummary>& summaries,
    Cbo07RegimeParetoReport& out, std::string& err) {
    out = Cbo07RegimeParetoReport{};
    err.clear();

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(table_entries, table, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    Cbo07RegimeEmittedReport emitted;
    if (!build_cbo07_regime_emitted_report(table_entries, summaries, emitted, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    if (!validate_decoded_prediction(prediction, table, emitted, err)) {
        out = Cbo07RegimeParetoReport{};
        return false;
    }
    return derive_cbo07_regime_pareto(table_entries, table, emitted, prediction, out, err);
}

std::string render_cbo07_regime_pareto_json(const Cbo07RegimeParetoReport& report) {
    std::string out;
    out.reserve(32768);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-pareto\",\"scope\":"
           "\"cpu-offline-dry-pareto-baseline-vs-selected-separate-units-no-weighing-"
           "chronological-segment-range-not-statistical-spread\",\"ordering\":"
           "\"canonical-c1-to-c8\",\"weighing\":"
           "\"none-goal-conflict-left-open-no-automatic-migration\","
           "\"selection_role\":\"report-only-no-runtime-decision-or-hardware-claim\","
           "\"unavailable_fields\":[\"statistical_spread_over_repeated_runs\","
           "\"p95_confidence_interval\",\"replicate_stability\","
           "\"baseline_emitted_tokens_and_output_tps\","
           "\"measured_hardware_latency_ns\",\"calibrated_prediction_error\","
           "\"combined_total_benefit_scalar\"],\"objective\":\"";
    out += ablation_selection_objective_code(report.objective);
    out += "\",\"model_id\":";
    append_json_string(out, report.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, report.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, report.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, report.topology_hash);
    out += ",\"build_id\":";
    append_json_string(out, report.build_id);
    out += ",\"flags_hash\":";
    append_json_string(out, report.flags_hash);
    out += ",\"workload_hash\":";
    append_json_string(out, report.workload_hash);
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
        const Cbo07RegimeParetoRow& row = report.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"baseline_candidate_id\":";
        append_json_string(out, row.baseline_candidate_id);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"baseline_policy\":";
        append_json_string(out, row.baseline_policy);
        out += ",\"selected_policy\":";
        append_json_string(out, row.selected_policy);
        out += ",\"candidate_count\":";
        out += std::to_string(row.candidate_count);
        out += ",\"pareto_frontier_size\":";
        out += std::to_string(row.pareto_frontier_size);
        out += ",\"dominated_candidate_count\":";
        out += std::to_string(row.dominated_candidate_count);
        out += ",\"pareto_frontier_candidate_ids\":[";
        for (size_t i = 0; i < row.pareto_frontier_candidate_ids.size(); ++i) {
            if (i != 0) out += ',';
            append_json_string(out, row.pareto_frontier_candidate_ids[i]);
        }
        out += "],\"baseline_on_pareto_frontier\":";
        append_bool(out, row.baseline_on_pareto_frontier);
        out += ",\"selected_on_pareto_frontier\":";
        append_bool(out, row.selected_on_pareto_frontier);
        out += ",\"any_goal_conflict\":";
        append_bool(out, row.any_goal_conflict);
        out += ",\"segment_range_source_load_bytes_delta_min\":";
        append_double(out, row.segment_range_source_load_bytes_delta_min);
        out += ",\"segment_range_source_load_bytes_delta_max\":";
        append_double(out, row.segment_range_source_load_bytes_delta_max);
        out += ",\"segment_range_byte_hit_ratio_delta_min\":";
        append_double(out, row.segment_range_byte_hit_ratio_delta_min);
        out += ",\"segment_range_byte_hit_ratio_delta_max\":";
        append_double(out, row.segment_range_byte_hit_ratio_delta_max);
        out += ",\"emitted\":{\"run_id\":";
        append_json_string(out, row.run_id);
        out += ",\"emitted_tokens\":";
        out += std::to_string(row.emitted_tokens);
        out += ",\"wall_ns\":";
        out += std::to_string(row.wall_ns);
        out += ",\"output_tps\":";
        append_double(out, row.output_tps);
        out += ",\"bytes_per_emitted_token\":";
        append_double(out, row.bytes_per_emitted_token);
        out += ",\"failed_requests\":";
        out += std::to_string(row.failed_requests);
        out += ",\"quality_gate_id\":";
        append_json_string(out, row.quality_gate_id);
        out += "},\"segments\":{\"train\":";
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
