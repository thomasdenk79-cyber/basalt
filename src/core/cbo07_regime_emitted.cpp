// src/core/cbo07_regime_emitted.cpp - CBO-07 C1-C8 emitted-token report join.
#include "basalt/core/cbo07_regime_emitted.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-regime-emitted-v1";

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

bool valid_summary_fields(const RunSummary& s, std::string& err) {
    if (!safe_token(s.run_id) || !safe_token(s.engine_commit) || !safe_token(s.build_id) ||
        !safe_token(s.model_id) || !safe_token(s.topology_hash) || !safe_token(s.flags_hash) ||
        !safe_token(s.policy) || !safe_token(s.workload_hash) ||
        !safe_token(s.quality_gate_id)) {
        err = "run summary has empty or unsafe identity token";
        return false;
    }
    if (s.emitted_tokens == 0) {
        err = "run summary emitted_tokens must be positive";
        return false;
    }
    if (s.wall_ns == 0) {
        err = "run summary wall_ns must be positive";
        return false;
    }
    if (s.prefill_tps.has_value() && !finite_nonneg(*s.prefill_tps)) {
        err = "run summary prefill_tps must be finite and non-negative";
        return false;
    }
    if (s.stats_overhead_ratio.has_value() && !finite_nonneg(*s.stats_overhead_ratio)) {
        err = "run summary stats_overhead_ratio must be finite and non-negative";
        return false;
    }
    if (s.proposed_tokens.has_value() && s.accepted_tokens.has_value() &&
        *s.accepted_tokens > *s.proposed_tokens) {
        err = "run summary accepted_tokens exceeds proposed_tokens";
        return false;
    }
    return true;
}

bool same_replay_config(const ReplayConfig& a, const ReplayConfig& b) {
    return a.split.train == b.split.train && a.split.validation == b.split.validation &&
           a.split.holdout == b.split.holdout && a.seed == b.seed &&
           a.max_rounds == b.max_rounds && a.max_events == b.max_events &&
           a.max_string_bytes == b.max_string_bytes;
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
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "null";
    }
}

}  // namespace

const char* cbo07_regime_emitted_schema_version() { return kSchema; }

bool build_cbo07_regime_emitted_report(const std::vector<Cbo07RegimeTableEntry>& entries,
                                       const std::vector<RunSummary>& summaries,
                                       Cbo07RegimeEmittedReport& out, std::string& err) {
    out = Cbo07RegimeEmittedReport{};
    err.clear();

    Cbo07RegimeTable table;
    if (!build_cbo07_regime_table(entries, table, err)) {
        out = Cbo07RegimeEmittedReport{};
        return false;
    }
    if (table.rows.size() != 8) {
        err = "regime table has wrong row count";
        out = Cbo07RegimeEmittedReport{};
        return false;
    }
    if (summaries.size() != 8) {
        err = "emitted-token report requires exactly eight run summaries";
        out = Cbo07RegimeEmittedReport{};
        return false;
    }

    std::array<const RunSummary*, 8> by_regime{};
    for (const RunSummary& summary : summaries) {
        if (!valid_summary_fields(summary, err)) {
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        if (summary.concurrency < 1 || summary.concurrency > 8) {
            err = "run summary concurrency out of C1..C8 range";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        const size_t index = static_cast<size_t>(summary.concurrency - 1);
        if (by_regime[index] != nullptr) {
            err = "duplicate run summary for concurrency regime";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        by_regime[index] = &summary;
    }

    Cbo07RegimeEmittedReport report;
    report.schema_version = kSchema;
    report.objective = table.objective;
    report.rows.reserve(8);

    bool have_shared = false;
    for (size_t r = 0; r < 8; ++r) {
        const Cbo07RegimeRow& row = table.rows[r];
        const unsigned raw = static_cast<unsigned>(row.regime);
        if (raw != r || row.concurrency_slots != cbo_concurrency_slots(row.regime) ||
            row.concurrency_slots != static_cast<uint32_t>(r + 1)) {
            err = "regime table rows are not canonical C1..C8";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        const RunSummary* summary = by_regime[r];
        if (summary == nullptr) {
            err = "missing run summary for concurrency regime";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        if (!same_replay_config(row.selected.replay_config, row.baseline.replay_config)) {
            err = "regime table selected/baseline replay config mismatch";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        if (summary->run_id != row.selected.identity.run_id ||
            summary->model_id != row.selected.identity.model_id ||
            summary->topology_hash != row.selected.identity.topology_hash ||
            summary->engine_commit != row.selected.identity.engine_commit) {
            err = "run summary identity does not match selected trace identity";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        if (summary->seed != row.selected.replay_config.seed) {
            err = "run summary seed does not match replay seed";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        const std::string expected_policy = ablation_policy_code(row.selected.policy.policy);
        if (expected_policy.empty() || summary->policy != expected_policy) {
            err = "run summary policy does not match selected candidate policy";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        if (!have_shared) {
            have_shared = true;
            report.model_id = summary->model_id;
            report.topology_hash = summary->topology_hash;
            report.engine_commit = summary->engine_commit;
            report.build_id = summary->build_id;
            report.flags_hash = summary->flags_hash;
            report.workload_hash = summary->workload_hash;
            report.seed = summary->seed;
        } else {
            if (summary->model_id != report.model_id ||
                summary->topology_hash != report.topology_hash ||
                summary->engine_commit != report.engine_commit ||
                summary->build_id != report.build_id ||
                summary->flags_hash != report.flags_hash ||
                summary->workload_hash != report.workload_hash ||
                summary->seed != report.seed) {
                err = "run summaries do not share one build/model/topology/workload/seed";
                out = Cbo07RegimeEmittedReport{};
                return false;
            }
            // C1..C8 are one benchmark configuration; mixing quality gates
            // would compare runs from different validation regimes.
            if (summary->quality_gate_id != report.rows[0].quality_gate_id) {
                err = "run summaries mix quality_gate_id values";
                out = Cbo07RegimeEmittedReport{};
                return false;
            }
        }

        double output_tps = 0.0;
        if (!derive_run_summary_output_tps(*summary, output_tps, err)) {
            out = Cbo07RegimeEmittedReport{};
            return false;
        }
        const long double bpt =
            static_cast<long double>(row.selected.total.metrics.source_load_bytes) /
            static_cast<long double>(summary->emitted_tokens);
        const double bytes_per_emitted_token = static_cast<double>(bpt);
        if (!std::isfinite(output_tps) || output_tps < 0.0 ||
            !std::isfinite(bytes_per_emitted_token) || bytes_per_emitted_token < 0.0 ||
            !finite_nonneg(row.selected.total.metrics.byte_hit_ratio)) {
            err = "derived emitted-token metric is non-finite or negative";
            out = Cbo07RegimeEmittedReport{};
            return false;
        }

        Cbo07RegimeEmittedRow emitted;
        emitted.regime = row.regime;
        emitted.concurrency_slots = row.concurrency_slots;
        emitted.selected_candidate_id = row.selected_candidate_id;
        emitted.policy = summary->policy;
        emitted.run_id = summary->run_id;
        emitted.seed = summary->seed;
        emitted.emitted_tokens = summary->emitted_tokens;
        emitted.wall_ns = summary->wall_ns;
        emitted.output_tps = output_tps;
        emitted.source_load_bytes = row.selected.total.metrics.source_load_bytes;
        emitted.bytes_per_emitted_token = bytes_per_emitted_token;
        emitted.byte_hit_ratio = row.selected.total.metrics.byte_hit_ratio;
        emitted.failed_requests = summary->failed_requests;
        emitted.quality_gate_id = summary->quality_gate_id;
        report.rows.push_back(emitted);
    }

    out = report;
    return true;
}

std::string render_cbo07_regime_emitted_json(const Cbo07RegimeEmittedReport& report) {
    std::string out;
    out.reserve(8192);
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"cbo07-regime-emitted\",\"scope\":"
           "\"cpu-offline-dry-replay-joined-with-benchmark-run-summary\","
           "\"ordering\":\"canonical-c1-to-c8\",\"measurement_scope\":"
           "\"caller-run-summary-emitted-tokens-and-wall-ns-joined-with-replay-source-bytes-no-hardware-prediction\","
           "\"unavailable_fields\":[\"host_bytes\",\"peer_bytes\","
           "\"predicted_critical_path_ns\",\"confidence\"],\"objective\":\"";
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
    out += ",\"seed\":";
    out += std::to_string(report.seed);
    out += ",\"regime_count\":";
    out += std::to_string(report.rows.size());
    out += ",\"rows\":[";
    for (size_t r = 0; r < report.rows.size(); ++r) {
        const Cbo07RegimeEmittedRow& row = report.rows[r];
        if (r != 0) out += ',';
        out += "{\"regime\":";
        append_json_string(out, cbo_concurrency_regime_name(row.regime));
        out += ",\"concurrency_slots\":";
        out += std::to_string(row.concurrency_slots);
        out += ",\"selected_candidate_id\":";
        append_json_string(out, row.selected_candidate_id);
        out += ",\"policy\":";
        append_json_string(out, row.policy);
        out += ",\"run_id\":";
        append_json_string(out, row.run_id);
        out += ",\"seed\":";
        out += std::to_string(row.seed);
        out += ",\"emitted_tokens\":";
        out += std::to_string(row.emitted_tokens);
        out += ",\"wall_ns\":";
        out += std::to_string(row.wall_ns);
        out += ",\"output_tps\":";
        append_double(out, row.output_tps);
        out += ",\"source_load_bytes\":";
        out += std::to_string(row.source_load_bytes);
        out += ",\"bytes_per_emitted_token\":";
        append_double(out, row.bytes_per_emitted_token);
        out += ",\"byte_hit_ratio\":";
        append_double(out, row.byte_hit_ratio);
        out += ",\"failed_requests\":";
        out += std::to_string(row.failed_requests);
        out += ",\"quality_gate_id\":";
        append_json_string(out, row.quality_gate_id);
        out += ",\"host_bytes\":null,\"peer_bytes\":null,"
               "\"predicted_critical_path_ns\":null,\"confidence\":null}";
    }
    out += "]}\n";
    return out;
}

}  // namespace basalt::core
