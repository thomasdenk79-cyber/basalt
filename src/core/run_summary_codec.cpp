// src/core/run_summary_codec.cpp - bounded deterministic CBO-04 run_summary CSV codec.
#include "basalt/core/run_summary_codec.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-run-summary-csv-v1";
constexpr const char* kKind = "run_summary";
constexpr size_t kFieldCount = 38;

bool valid_config(const RunSummaryCodecConfig& config, std::string& err) {
    if (config.max_bytes == 0 || config.max_string_bytes == 0) {
        err = "run summary codec config limits must be nonzero";
        return false;
    }
    return true;
}

bool safe_token(std::string_view value, size_t max_len) {
    if (value.empty() || value.size() > max_len) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool valid_token(const std::string& value, const RunSummaryCodecConfig& config) {
    return safe_token(value, config.max_string_bytes);
}

template <typename T>
bool parse_uint(std::string_view text, T& out) {
    if (text.empty()) return false;
    if (text.size() > 1 && text.front() == '0') return false;
    if (text.front() == '+' || text.front() == '-') return false;
    uint64_t value = 0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (value > static_cast<uint64_t>(std::numeric_limits<T>::max())) return false;
    out = static_cast<T>(value);
    return true;
}

bool parse_double(std::string_view text, double& out) {
    if (text.empty()) return false;
    for (const char ch : text) {
        const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' ||
                        ch == '+' || ch == '-';
        if (!ok) return false;
    }
    double value = 0.0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value, std::chars_format::general);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (!std::isfinite(value) || value < 0.0 || std::signbit(value)) return false;
    char canonical[64];
    const auto formatted = std::to_chars(canonical, canonical + sizeof canonical, value);
    if (formatted.ec != std::errc() ||
        std::string_view(canonical, static_cast<size_t>(formatted.ptr - canonical)) != text) {
        return false;
    }
    out = value;
    return true;
}

bool parse_opt_uint(std::string_view text, std::optional<uint64_t>& out) {
    if (text == "unknown") {
        out.reset();
        return true;
    }
    uint64_t value = 0;
    if (!parse_uint(text, value)) return false;
    out = value;
    return true;
}

bool parse_opt_double(std::string_view text, std::optional<double>& out) {
    if (text == "unknown") {
        out.reset();
        return true;
    }
    double value = 0.0;
    if (!parse_double(text, value)) return false;
    out = value;
    return true;
}

std::string fmt_uint(uint64_t value) { return std::to_string(value); }

std::string fmt_opt_uint(const std::optional<uint64_t>& value) {
    return value ? fmt_uint(*value) : std::string("unknown");
}

std::string fmt_double(double value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return {};
    return std::string(buffer, result.ptr);
}

std::string fmt_opt_double(const std::optional<double>& value) {
    return value ? fmt_double(*value) : std::string("unknown");
}

bool valid_summary(const RunSummary& s, const RunSummaryCodecConfig& config,
                   std::string& err) {
    if (!valid_token(s.run_id, config) || !valid_token(s.engine_commit, config) ||
        !valid_token(s.build_id, config) || !valid_token(s.model_id, config) ||
        !valid_token(s.topology_hash, config) || !valid_token(s.flags_hash, config) ||
        !valid_token(s.policy, config) || !valid_token(s.workload_hash, config) ||
        !valid_token(s.quality_gate_id, config)) {
        err = "run summary contains empty/unsafe/oversized token";
        return false;
    }
    if (s.concurrency == 0) {
        err = "run summary concurrency must be > 0";
        return false;
    }
    if (s.wall_ns == 0) {
        err = "run summary wall_ns must be > 0";
        return false;
    }
    if (s.proposed_tokens && s.accepted_tokens &&
        *s.accepted_tokens > *s.proposed_tokens) {
        err = "run summary accepted_tokens exceeds proposed_tokens";
        return false;
    }
    if (s.prefill_tps &&
        (!std::isfinite(*s.prefill_tps) || *s.prefill_tps < 0.0 || std::signbit(*s.prefill_tps))) {
        err = "run summary prefill_tps must be finite and >= 0";
        return false;
    }
    if (s.stats_overhead_ratio &&
        (!std::isfinite(*s.stats_overhead_ratio) || *s.stats_overhead_ratio < 0.0 ||
         std::signbit(*s.stats_overhead_ratio))) {
        err = "run summary stats_overhead_ratio must be finite and >= 0";
        return false;
    }
    return true;
}

bool valid_expectation(const RunSummaryExpectation& expected,
                       const RunSummaryCodecConfig& config, std::string& err) {
    if (!valid_token(expected.run_id, config) ||
        !valid_token(expected.engine_commit, config) ||
        !valid_token(expected.model_id, config) ||
        !valid_token(expected.topology_hash, config)) {
        err = "run summary expectation contains empty/unsafe/oversized token";
        return false;
    }
    return true;
}

void split_fields(std::string_view line, std::vector<std::string_view>& fields) {
    fields.clear();
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            fields.push_back(line.substr(start));
            return;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
}

}  // namespace

const char* run_summary_schema_version() { return kSchema; }

bool export_run_summary_csv(const RunSummary& summary, const RunSummaryCodecConfig& config,
                            std::string& out, std::string& err) {
    out.clear();
    if (!valid_config(config, err)) return false;
    if (!valid_summary(summary, config, err)) return false;

    const std::vector<std::string> fields = {
        kSchema,
        kKind,
        summary.run_id,
        summary.engine_commit,
        summary.build_id,
        summary.model_id,
        summary.topology_hash,
        summary.flags_hash,
        summary.policy,
        fmt_uint(summary.seed),
        fmt_uint(summary.concurrency),
        summary.workload_hash,
        fmt_uint(summary.emitted_tokens),
        fmt_opt_uint(summary.proposed_tokens),
        fmt_opt_uint(summary.accepted_tokens),
        fmt_uint(summary.wall_ns),
        fmt_opt_uint(summary.ttft_ns_p50),
        fmt_opt_uint(summary.ttft_ns_p95),
        fmt_opt_uint(summary.tpot_ns_p50),
        fmt_opt_uint(summary.tpot_ns_p95),
        fmt_opt_double(summary.prefill_tps),
        fmt_opt_uint(summary.expert_lookups),
        fmt_opt_uint(summary.distinct_expert_loads),
        fmt_opt_uint(summary.local_hits),
        fmt_opt_uint(summary.peer_hits),
        fmt_opt_uint(summary.host_hits),
        fmt_opt_uint(summary.miss_count),
        fmt_opt_uint(summary.host_to_gpu_bytes),
        fmt_opt_uint(summary.gpu_to_gpu_bytes),
        fmt_opt_uint(summary.host_staged_bytes),
        fmt_opt_uint(summary.coherence_wait_ns),
        fmt_opt_uint(summary.kernel_ns),
        fmt_opt_uint(summary.kv_peak_bytes),
        fmt_opt_uint(summary.expert_peak_bytes),
        fmt_opt_uint(summary.stats_peak_bytes),
        fmt_opt_double(summary.stats_overhead_ratio),
        fmt_uint(summary.failed_requests),
        summary.quality_gate_id,
    };

    std::string line;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) line.push_back(',');
        line += fields[i];
        if (line.size() > config.max_bytes) {
            err = "run summary export exceeds max_bytes";
            return false;
        }
    }
    line.push_back('\n');
    if (line.size() > config.max_bytes) {
        err = "run summary export exceeds max_bytes";
        return false;
    }
    out = std::move(line);
    return true;
}

bool import_run_summary_csv(std::string_view text, const RunSummaryExpectation& expected,
                            const RunSummaryCodecConfig& config, RunSummary& out,
                            std::string& err) {
    out = RunSummary{};
    if (!valid_config(config, err) || !valid_expectation(expected, config, err)) return false;
    if (text.empty()) {
        err = "empty run summary input";
        return false;
    }
    if (text.size() > config.max_bytes) {
        err = "run summary input exceeds max_bytes";
        return false;
    }
    if (text.back() != '\n') {
        err = "run summary input missing final newline";
        return false;
    }
    if (text.find('\r') != std::string_view::npos) {
        err = "run summary input contains CR (CRLF not canonical)";
        return false;
    }
    if (text.find('"') != std::string_view::npos) {
        err = "run summary input contains quote (CSV quoting unsupported)";
        return false;
    }
    const std::string_view line = text.substr(0, text.size() - 1);
    if (line.empty() || line.find('\n') != std::string_view::npos) {
        err = "run summary must be exactly one non-empty line";
        return false;
    }

    std::vector<std::string_view> f;
    split_fields(line, f);
    if (f.size() != kFieldCount) {
        err = "run summary has wrong field count";
        return false;
    }
    if (f[0] != kSchema) {
        err = "run summary schema mismatch";
        return false;
    }
    if (f[1] != kKind) {
        err = "run summary kind mismatch";
        return false;
    }

    RunSummary parsed;
    parsed.run_id = std::string(f[2]);
    parsed.engine_commit = std::string(f[3]);
    parsed.build_id = std::string(f[4]);
    parsed.model_id = std::string(f[5]);
    parsed.topology_hash = std::string(f[6]);
    parsed.flags_hash = std::string(f[7]);
    parsed.policy = std::string(f[8]);
    parsed.workload_hash = std::string(f[11]);
    parsed.quality_gate_id = std::string(f[37]);
    if (!parse_uint(f[9], parsed.seed) || !parse_uint(f[10], parsed.concurrency) ||
        !parse_uint(f[12], parsed.emitted_tokens) || !parse_opt_uint(f[13], parsed.proposed_tokens) ||
        !parse_opt_uint(f[14], parsed.accepted_tokens) || !parse_uint(f[15], parsed.wall_ns) ||
        !parse_opt_uint(f[16], parsed.ttft_ns_p50) ||
        !parse_opt_uint(f[17], parsed.ttft_ns_p95) ||
        !parse_opt_uint(f[18], parsed.tpot_ns_p50) ||
        !parse_opt_uint(f[19], parsed.tpot_ns_p95) ||
        !parse_opt_double(f[20], parsed.prefill_tps) ||
        !parse_opt_uint(f[21], parsed.expert_lookups) ||
        !parse_opt_uint(f[22], parsed.distinct_expert_loads) ||
        !parse_opt_uint(f[23], parsed.local_hits) || !parse_opt_uint(f[24], parsed.peer_hits) ||
        !parse_opt_uint(f[25], parsed.host_hits) || !parse_opt_uint(f[26], parsed.miss_count) ||
        !parse_opt_uint(f[27], parsed.host_to_gpu_bytes) ||
        !parse_opt_uint(f[28], parsed.gpu_to_gpu_bytes) ||
        !parse_opt_uint(f[29], parsed.host_staged_bytes) ||
        !parse_opt_uint(f[30], parsed.coherence_wait_ns) ||
        !parse_opt_uint(f[31], parsed.kernel_ns) || !parse_opt_uint(f[32], parsed.kv_peak_bytes) ||
        !parse_opt_uint(f[33], parsed.expert_peak_bytes) ||
        !parse_opt_uint(f[34], parsed.stats_peak_bytes) ||
        !parse_opt_double(f[35], parsed.stats_overhead_ratio) ||
        !parse_uint(f[36], parsed.failed_requests)) {
        err = "run summary has malformed numeric field";
        return false;
    }
    if (!valid_summary(parsed, config, err)) return false;
    if (parsed.run_id != expected.run_id || parsed.engine_commit != expected.engine_commit ||
        parsed.model_id != expected.model_id || parsed.topology_hash != expected.topology_hash) {
        err = "run summary expectation mismatch";
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool derive_run_summary_output_tps(const RunSummary& summary, double& out, std::string& err) {
    out = 0.0;
    if (summary.wall_ns == 0) {
        err = "run summary wall_ns must be > 0 for output_tps";
        return false;
    }
    const long double value =
        static_cast<long double>(summary.emitted_tokens) * 1e9L /
        static_cast<long double>(summary.wall_ns);
    const double result = static_cast<double>(value);
    if (!std::isfinite(result) || result < 0.0) {
        err = "run summary output_tps is not finite";
        return false;
    }
    out = result;
    return true;
}

}  // namespace basalt::core
