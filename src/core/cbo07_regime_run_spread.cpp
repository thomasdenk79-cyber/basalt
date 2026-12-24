// src/core/cbo07_regime_run_spread.cpp - replicated run_summary throughput spread.
#include "basalt/core/cbo07_regime_run_spread.hpp"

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

constexpr const char* kSchema = "cbo07-regime-run-spread-v1";

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool finite_nonneg(const double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool same_shared_header(const Cbo07RegimeEmittedReport& a,
                        const Cbo07RegimeEmittedReport& b) {
    return a.objective == b.objective && a.model_id == b.model_id &&
           a.topology_hash == b.topology_hash && a.engine_commit == b.engine_commit &&
           a.build_id == b.build_id && a.flags_hash == b.flags_hash &&
           a.workload_hash == b.workload_hash && a.seed == b.seed;
}

bool compute_spread(std::vector<long double> values, Cbo07RunMetricSpread& out,
                    std::string& err) {
    out = Cbo07RunMetricSpread{};
    if (values.size() < 2) return fail(err, "metric spread requires at least two replicates");
    for (const long double value : values) {
        if (!std::isfinite(value) || value < 0.0L) {
            return fail(err, "metric replicate value must be finite and non-negative");
        }
    }
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    const long double min_value = values.front();
    const long double max_value = values.back();
    long double median_value = 0.0L;
    if (n % 2 == 1) {
        median_value = values[n / 2];
    } else {
        median_value = (values[n / 2 - 1] + values[n / 2]) / 2.0L;
    }
    // Nearest-rank p95: one-based rank = ceil(0.95 * n) = (95*n + 99) / 100.
    size_t rank = (95 * n + 99) / 100;
    if (rank < 1) rank = 1;
    if (rank > n) rank = n;
    const long double p95_value = values[rank - 1];
    long double sum = 0.0L;
    for (const long double value : values) sum += value;
    const long double mean = sum / static_cast<long double>(n);
    long double squared = 0.0L;
    for (const long double value : values) {
        const long double delta = value - mean;
        squared += delta * delta;
    }
    const long double stddev =
        std::sqrt(squared / static_cast<long double>(n - 1));

    out.min = static_cast<double>(min_value);
    out.max = static_cast<double>(max_value);
    out.median = static_cast<double>(median_value);
    out.p95 = static_cast<double>(p95_value);
    out.mean = static_cast<double>(mean);
    out.sample_stddev = static_cast<double>(stddev);
    if (!std::isfinite(out.min) || !std::isfinite(out.max) ||
        !std::isfinite(out.median) || !std::isfinite(out.p95) ||
        !std::isfinite(out.mean) || !std::isfinite(out.sample_stddev)) {
        return fail(err, "derived metric spread is non-finite");
    }
    out.coefficient_of_variation_known = mean > 0.0L;
    if (out.coefficient_of_variation_known) {
        const long double cv = stddev / mean;
        out.coefficient_of_variation = static_cast<double>(cv);
        if (!std::isfinite(out.coefficient_of_variation)) {
            return fail(err, "derived coefficient of variation is non-finite");
        }
    } else {
        out.coefficient_of_variation = 0.0;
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
    if (value == 0.0) value = 0.0;  // normalize negative zero
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "null";
    }
}

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

void append_spread(std::string& out, const Cbo07RunMetricSpread& spread) {
    out += "{\"min\":";
    append_double(out, spread.min);
    out += ",\"max\":";
    append_double(out, spread.max);
    out += ",\"median\":";
    append_double(out, spread.median);
    out += ",\"p95\":";
    append_double(out, spread.p95);
    out += ",\"mean\":";
    append_double(out, spread.mean);
    out += ",\"sample_stddev\":";
    append_double(out, spread.sample_stddev);
    out += ",\"coefficient_of_variation_known\":";
    append_bool(out, spread.coefficient_of_variation_known);
    out += ",\"coefficient_of_variation\":";
    if (spread.coefficient_of_variation_known) {
        append_double(out, spread.coefficient_of_variation);
    } else {
        out += "null";
    }
    out.push_back('}');
}

}  // namespace

const char* cbo07_regime_run_spread_schema_version() { return kSchema; }

bool build_cbo07_regime_run_spread(
    const std::vector<Cbo07RegimeTableEntry>& entries,
    const std::vector<std::vector<RunSummary>>& replicate_summaries,
    Cbo07RunSpreadReport& out, std::string& err) {
    out = Cbo07RunSpreadReport{};
    err.clear();

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(entries, table, err)) {
        out = Cbo07RunSpreadReport{};
        return false;
    }
    if (table.rows.size() != 8) {
        err = "run spread requires canonical eight-row accepted regime table";
        out = Cbo07RunSpreadReport{};
        return false;
    }
    if (replicate_summaries.size() < 2) {
        err = "run spread requires at least two replicate run_summary sets";
        out = Cbo07RunSpreadReport{};
        return false;
    }

    std::vector<Cbo07RegimeEmittedReport> emitted_sets;
    emitted_sets.reserve(replicate_summaries.size());
    for (size_t r = 0; r < replicate_summaries.size(); ++r) {
        Cbo07RegimeEmittedReport emitted;
        if (!build_cbo07_regime_emitted_report(entries, replicate_summaries[r], emitted,
                                               err)) {
            out = Cbo07RunSpreadReport{};
            return false;
        }
        if (emitted.rows.size() != 8) {
            err = "accepted emitted report has wrong row count";
            out = Cbo07RunSpreadReport{};
            return false;
        }
        if (r != 0 && !same_shared_header(emitted_sets[0], emitted)) {
            err = "replicate run summary sets do not share one build/model/topology/"
                  "flags/workload/seed/objective";
            out = Cbo07RunSpreadReport{};
            return false;
        }
        emitted_sets.push_back(std::move(emitted));
    }

    const Cbo07RegimeEmittedReport& first = emitted_sets[0];
    const std::string quality_gate_id = first.rows[0].quality_gate_id;
    for (size_t r = 0; r < emitted_sets.size(); ++r) {
        for (size_t i = 0; i < 8; ++i) {
            const Cbo07RegimeEmittedRow& row = emitted_sets[r].rows[i];
            if (row.quality_gate_id != quality_gate_id) {
                err = "replicate run summaries mix quality_gate_id values";
                out = Cbo07RunSpreadReport{};
                return false;
            }
            // Emitted rows rebuild from the same accepted table, so these must
            // also agree explicitly across every replicate/regime.
            const Cbo07RegimeEmittedRow& first_row = first.rows[i];
            if (row.selected_candidate_id != first_row.selected_candidate_id ||
                row.policy != first_row.policy ||
                row.source_load_bytes != first_row.source_load_bytes ||
                row.byte_hit_ratio != first_row.byte_hit_ratio ||
                row.run_id != first_row.run_id ||
                row.seed != first_row.seed ||
                row.concurrency_slots != first_row.concurrency_slots ||
                static_cast<unsigned>(row.regime) != i) {
                err = "replicate emitted rows disagree on accepted table identity";
                out = Cbo07RunSpreadReport{};
                return false;
            }
        }
    }

    Cbo07RunSpreadReport report;
    report.schema_version = kSchema;
    report.objective = table.objective;
    report.model_id = first.model_id;
    report.topology_hash = first.topology_hash;
    report.engine_commit = first.engine_commit;
    report.build_id = first.build_id;
    report.flags_hash = first.flags_hash;
    report.workload_hash = first.workload_hash;
    report.quality_gate_id = quality_gate_id;
    report.seed = first.seed;
    report.replicate_count = emitted_sets.size();
    report.rows.reserve(8);

    for (size_t i = 0; i < 8; ++i) {
        const Cbo07RegimeEmittedRow& first_row = first.rows[i];
        Cbo07RunSpreadRow row;
        row.regime = first_row.regime;
        row.concurrency_slots = first_row.concurrency_slots;
        row.selected_candidate_id = first_row.selected_candidate_id;
        row.policy = first_row.policy;
        row.source_load_bytes = first_row.source_load_bytes;
        row.byte_hit_ratio = first_row.byte_hit_ratio;
        row.replicate_count = emitted_sets.size();
        row.replicates.reserve(emitted_sets.size());

        std::vector<long double> emitted_values;
        std::vector<long double> wall_values;
        std::vector<long double> tps_values;
        std::vector<long double> bytes_values;
        emitted_values.reserve(emitted_sets.size());
        wall_values.reserve(emitted_sets.size());
        tps_values.reserve(emitted_sets.size());
        bytes_values.reserve(emitted_sets.size());

        for (size_t r = 0; r < emitted_sets.size(); ++r) {
            const Cbo07RegimeEmittedRow& erow = emitted_sets[r].rows[i];
            if (!finite_nonneg(erow.output_tps) ||
                !finite_nonneg(erow.bytes_per_emitted_token) ||
                erow.emitted_tokens == 0 || erow.wall_ns == 0) {
                err = "emitted row has invalid derived throughput metric";
                out = Cbo07RunSpreadReport{};
                return false;
            }
            if (std::numeric_limits<uint64_t>::max() - row.failed_requests_total <
                erow.failed_requests) {
                err = "failed_requests total overflow";
                out = Cbo07RunSpreadReport{};
                return false;
            }
            row.failed_requests_total += erow.failed_requests;

            Cbo07RunSpreadReplicate replicate;
            replicate.replicate_index = r + 1;
            replicate.run_id = erow.run_id;
            replicate.emitted_tokens = erow.emitted_tokens;
            replicate.wall_ns = erow.wall_ns;
            replicate.output_tps = erow.output_tps;
            replicate.source_load_bytes = erow.source_load_bytes;
            replicate.bytes_per_emitted_token = erow.bytes_per_emitted_token;
            replicate.failed_requests = erow.failed_requests;
            replicate.quality_gate_id = erow.quality_gate_id;
            row.replicates.push_back(std::move(replicate));

            emitted_values.push_back(static_cast<long double>(erow.emitted_tokens));
            wall_values.push_back(static_cast<long double>(erow.wall_ns));
            tps_values.push_back(static_cast<long double>(erow.output_tps));
            bytes_values.push_back(static_cast<long double>(erow.bytes_per_emitted_token));
        }

        if (!compute_spread(std::move(emitted_values), row.emitted_tokens, err) ||
            !compute_spread(std::move(wall_values), row.wall_ns, err) ||
            !compute_spread(std::move(tps_values), row.output_tps, err) ||
            !compute_spread(std::move(bytes_values), row.bytes_per_emitted_token, err)) {
            out = Cbo07RunSpreadReport{};
            return false;
        }
        report.rows.push_back(std::move(row));
    }
    out = std::move(report);
    return true;
}

std::string render_cbo07_regime_run_spread_json(const Cbo07RunSpreadReport& report) {
    std::string out;
    out.reserve(16384);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-run-spread\",\"scope\":"
           "\"cpu-offline-replicated-run-summary-throughput-spread-no-hardware-prediction\","
           "\"ordering\":\"canonical-c1-to-c8\",\"measurement_scope\":"
           "\"caller-supplied-replicated-run-summary-emitted-tokens-wall-ns-joined-with-replay-source-bytes\","
           "\"weighing\":\"none-report-only-no-threshold-or-verdict\","
           "\"median_method\":\"middle-or-average-two-middle-sorted\","
           "\"p95_method\":\"nearest-rank-ceil(0.95*n)\","
           "\"stddev_method\":\"sample-n-minus-1\","
           "\"unavailable_fields\":[\"confidence_interval_95\","
           "\"significance_test\",\"statistical_verdict\",\"calibrated_confidence\","
           "\"hardware_tps_prediction\",\"predicted_critical_path_ns\"],"
           "\"objective\":\"";
    out += ablation_selection_objective_code(report.objective);
    out += "\",\"model_id\":";
    append_json_string(out, report.model_id);
    out += ",\"topology_hash\":";
    append_json_string(out, report.topology_hash);
    out += ",\"engine_commit\":";
    append_json_string(out, report.engine_commit);
    out += ",\"build_id\":";
    append_json_string(out, report.build_id);
    out += ",\"flags_hash\":";
    append_json_string(out, report.flags_hash);
    out += ",\"workload_hash\":";
    append_json_string(out, report.workload_hash);
    out += ",\"quality_gate_id\":";
    append_json_string(out, report.quality_gate_id);
    out += ",\"seed\":";
    out += std::to_string(report.seed);
    out += ",\"replicate_count\":";
    out += std::to_string(report.replicate_count);
    out += ",\"regime_count\":";
    out += std::to_string(report.rows.size());
    out += ",\"rows\":[";
    for (size_t i = 0; i < report.rows.size(); ++i) {
        const Cbo07RunSpreadRow& row = report.rows[i];
        if (i != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"policy\":";
        append_json_string(out, row.policy);
        out += ",\"source_load_bytes\":";
        out += std::to_string(row.source_load_bytes);
        out += ",\"byte_hit_ratio\":";
        append_double(out, row.byte_hit_ratio);
        out += ",\"failed_requests_total\":";
        out += std::to_string(row.failed_requests_total);
        out += ",\"replicate_count\":";
        out += std::to_string(row.replicate_count);
        out += ",\"replicates\":[";
        for (size_t r = 0; r < row.replicates.size(); ++r) {
            const Cbo07RunSpreadReplicate& rep = row.replicates[r];
            if (r != 0) out += ',';
            out += "{\"replicate_index\":";
            out += std::to_string(rep.replicate_index);
            out += ",\"run_id\":";
            append_json_string(out, rep.run_id);
            out += ",\"emitted_tokens\":";
            out += std::to_string(rep.emitted_tokens);
            out += ",\"wall_ns\":";
            out += std::to_string(rep.wall_ns);
            out += ",\"output_tps\":";
            append_double(out, rep.output_tps);
            out += ",\"source_load_bytes\":";
            out += std::to_string(rep.source_load_bytes);
            out += ",\"bytes_per_emitted_token\":";
            append_double(out, rep.bytes_per_emitted_token);
            out += ",\"failed_requests\":";
            out += std::to_string(rep.failed_requests);
            out += ",\"quality_gate_id\":";
            append_json_string(out, rep.quality_gate_id);
            out.push_back('}');
        }
        out += "],\"metrics\":{\"emitted_tokens\":";
        append_spread(out, row.emitted_tokens);
        out += ",\"wall_ns\":";
        append_spread(out, row.wall_ns);
        out += ",\"output_tps\":";
        append_spread(out, row.output_tps);
        out += ",\"bytes_per_emitted_token\":";
        append_spread(out, row.bytes_per_emitted_token);
        out += "}}";
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
