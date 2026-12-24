// src/core/stats_snapshot_codec.cpp - bounded deterministic CBO-04 snapshot CSV codec.
#include "basalt/core/stats_snapshot_codec.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-stats-snapshot-csv-v1";
constexpr size_t kHeaderFields = 12;

bool valid_config(const SnapshotCodecConfig& config, std::string& err) {
    if (config.max_bytes == 0 || config.max_rows == 0 || config.max_string_bytes == 0) {
        err = "snapshot codec config limits must be nonzero";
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

bool valid_identity(const SnapshotIdentity& identity, const SnapshotCodecConfig& config,
                    std::string& err) {
    if (!safe_token(identity.model_id, config.max_string_bytes) ||
        !safe_token(identity.pack_sha256, config.max_string_bytes) ||
        !safe_token(identity.engine_commit, config.max_string_bytes) ||
        !safe_token(identity.topology_hash, config.max_string_bytes) ||
        !safe_token(identity.run_id, config.max_string_bytes)) {
        err = "snapshot identity contains empty/unsafe/oversized token";
        return false;
    }
    return true;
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

bool parse_double(std::string_view text, double& out, bool ratio = false) {
    if (text.empty()) return false;
    for (const char ch : text) {
        const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' ||
                        ch == '+' || ch == '-';
        if (!ok) return false;
    }
    double value = 0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value, std::chars_format::general);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (!std::isfinite(value) || value < 0.0 || std::signbit(value)) return false;
    if (ratio && value > 1.0) return false;
    char canonical[64];
    const auto formatted = std::to_chars(canonical, canonical + sizeof canonical, value);
    if (formatted.ec != std::errc() ||
        std::string_view(canonical, static_cast<size_t>(formatted.ptr - canonical)) != text)
        return false;
    out = value;
    return true;
}

bool parse_bool(std::string_view text, bool& out) {
    if (text == "0") {
        out = false;
        return true;
    }
    if (text == "1") {
        out = true;
        return true;
    }
    return false;
}

std::string fmt_uint(uint64_t value) { return std::to_string(value); }

std::string fmt_double(double value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return {};
    return std::string(buffer, result.ptr);
}

bool valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

const char* phase_name(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return "";
}

bool phase_from(std::string_view text, ExpertPhase& out) {
    if (text == "prefill") out = ExpertPhase::prefill;
    else if (text == "decode") out = ExpertPhase::decode;
    else if (text == "verify") out = ExpertPhase::verify;
    else if (text == "draft") out = ExpertPhase::draft;
    else return false;
    return true;
}

const char* path_name(TransferPathKind kind) {
    switch (kind) {
        case TransferPathKind::pinned: return "pinned";
        case TransferPathKind::pageable: return "pageable";
        case TransferPathKind::p2p: return "p2p";
    }
    return "";
}

bool path_from(std::string_view text, TransferPathKind& out) {
    if (text == "pinned") out = TransferPathKind::pinned;
    else if (text == "pageable") out = TransferPathKind::pageable;
    else if (text == "p2p") out = TransferPathKind::p2p;
    else return false;
    return true;
}

const char* contention_name(ContentionRegime regime) {
    switch (regime) {
        case ContentionRegime::isolated: return "isolated";
        case ContentionRegime::concurrent_dma: return "concurrent_dma";
        case ContentionRegime::full_duplex: return "full_duplex";
        case ContentionRegime::cpu_compute: return "cpu_compute";
    }
    return "";
}

bool contention_from(std::string_view text, ContentionRegime& out) {
    if (text == "isolated") out = ContentionRegime::isolated;
    else if (text == "concurrent_dma") out = ContentionRegime::concurrent_dma;
    else if (text == "full_duplex") out = ContentionRegime::full_duplex;
    else if (text == "cpu_compute") out = ContentionRegime::cpu_compute;
    else return false;
    return true;
}

const char* quant_name(QuantFormat format) {
    switch (format) {
        case QuantFormat::mx_fp4: return "mx_fp4";
        case QuantFormat::nv_fp4: return "nv_fp4";
        case QuantFormat::mx_fp8: return "mx_fp8";
        case QuantFormat::bf16: return "bf16";
        case QuantFormat::fp16: return "fp16";
        case QuantFormat::fp32: return "fp32";
    }
    return "";
}

bool quant_from(std::string_view text, QuantFormat& out) {
    if (text == "mx_fp4") out = QuantFormat::mx_fp4;
    else if (text == "nv_fp4") out = QuantFormat::nv_fp4;
    else if (text == "mx_fp8") out = QuantFormat::mx_fp8;
    else if (text == "bf16") out = QuantFormat::bf16;
    else if (text == "fp16") out = QuantFormat::fp16;
    else if (text == "fp32") out = QuantFormat::fp32;
    else return false;
    return true;
}

std::string join_fields(const std::vector<std::string>& fields) {
    std::string line;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) line.push_back(',');
        line += fields[i];
    }
    line.push_back('\n');
    return line;
}

bool append_line(std::string& out, const std::vector<std::string>& fields,
                 const SnapshotCodecConfig& config, std::string& err) {
    std::string line = join_fields(fields);
    if (line.size() > config.max_bytes || out.size() > config.max_bytes - line.size()) {
        err = "snapshot export exceeds max_bytes";
        return false;
    }
    out += line;
    return true;
}

bool split_lines(std::string_view text, const SnapshotCodecConfig& config,
                 std::vector<std::string_view>& lines, std::string& err) {
    if (text.empty()) {
        err = "empty snapshot input";
        return false;
    }
    if (text.size() > config.max_bytes) {
        err = "snapshot input exceeds max_bytes";
        return false;
    }
    if (text.back() != '\n') {
        err = "snapshot input missing final newline";
        return false;
    }
    size_t start = 0;
    while (start < text.size()) {
        const size_t end = text.find('\n', start);
        if (end == std::string_view::npos) {
            err = "snapshot input missing final newline";
            return false;
        }
        const std::string_view line = text.substr(start, end - start);
        if (line.empty()) {
            err = "snapshot input contains empty line";
            return false;
        }
        if (line.find('\r') != std::string_view::npos) {
            err = "snapshot input contains CR (CRLF not canonical)";
            return false;
        }
        if (line.find('"') != std::string_view::npos) {
            err = "snapshot input contains quote (CSV quoting unsupported)";
            return false;
        }
        lines.push_back(line);
        start = end + 1;
    }
    return true;
}

bool split_fields(std::string_view line, std::vector<std::string_view>& fields) {
    fields.clear();
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            fields.push_back(line.substr(start));
            return true;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
}

struct Header {
    std::string kind;
    uint64_t generation = 0;
    uint64_t stats_epoch = 0;
    uint64_t placement_generation = 0;
    uint64_t overflow_count = 0;
    SnapshotIdentity identity;
    uint64_t row_count = 0;
};

bool parse_header(std::string_view line, const SnapshotCodecConfig& config,
                  const char* expected_kind, Header& header, std::string& err) {
    std::vector<std::string_view> fields;
    split_fields(line, fields);
    if (fields.size() != kHeaderFields) {
        err = "snapshot header has wrong field count";
        return false;
    }
    if (fields[0] != kSchema) {
        err = "snapshot schema mismatch";
        return false;
    }
    header.kind = std::string(fields[1]);
    if (header.kind != expected_kind) {
        err = "snapshot kind mismatch";
        return false;
    }
    if (!parse_uint(fields[2], header.generation) ||
        !parse_uint(fields[3], header.stats_epoch) ||
        !parse_uint(fields[4], header.placement_generation) ||
        !parse_uint(fields[5], header.overflow_count) ||
        !parse_uint(fields[11], header.row_count)) {
        err = "snapshot header has invalid integer";
        return false;
    }
    if (header.row_count > config.max_rows) {
        err = "snapshot header row_count exceeds max_rows";
        return false;
    }
    header.identity.model_id = std::string(fields[6]);
    header.identity.pack_sha256 = std::string(fields[7]);
    header.identity.engine_commit = std::string(fields[8]);
    header.identity.topology_hash = std::string(fields[9]);
    header.identity.run_id = std::string(fields[10]);
    return valid_identity(header.identity, config, err);
}

bool identity_matches(const SnapshotIdentity& a, const SnapshotIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.run_id == b.run_id;
}

bool valid_export_header(const Header& header, const SnapshotExpectation& expected,
                         const char* expected_kind) {
    return header.kind == expected_kind && header.stats_epoch == expected.stats_epoch &&
           header.placement_generation == expected.placement_generation &&
           identity_matches(header.identity, expected.identity);
}

bool stats_export_header(const SnapshotCodecConfig& config, const SnapshotIdentity& identity,
                         uint64_t placement_generation, uint64_t generation,
                         uint64_t stats_epoch, uint64_t overflow_count, uint64_t row_count,
                         const char* kind, std::string& out, std::string& err) {
    if (row_count > config.max_rows) {
        err = "snapshot export exceeds max_rows";
        return false;
    }
    if (!valid_identity(identity, config, err)) return false;
    return append_line(out,
                       {kSchema, kind, fmt_uint(generation), fmt_uint(stats_epoch),
                        fmt_uint(placement_generation), fmt_uint(overflow_count),
                        identity.model_id, identity.pack_sha256, identity.engine_commit,
                        identity.topology_hash, identity.run_id, fmt_uint(row_count)},
                       config, err);
}

bool valid_expert_values(const ExpertStats& row) {
    if (!valid_phase(row.phase)) return false;
    if (!std::isfinite(row.heat_time_fast) || row.heat_time_fast < 0.0 ||
        std::signbit(row.heat_time_fast))
        return false;
    if (!std::isfinite(row.heat_time_slow) || row.heat_time_slow < 0.0 ||
        std::signbit(row.heat_time_slow))
        return false;
    if (!std::isfinite(row.heat_rounds_fast) || row.heat_rounds_fast < 0.0 ||
        std::signbit(row.heat_rounds_fast))
        return false;
    if (!std::isfinite(row.heat_rounds_slow) || row.heat_rounds_slow < 0.0 ||
        std::signbit(row.heat_rounds_slow))
        return false;
    if (!std::isfinite(row.confidence) || row.confidence < 0.0 || row.confidence > 1.0 ||
        std::signbit(row.confidence))
        return false;
    return true;
}

bool same_expert_key(const ExpertStats& a, const ExpertStats& b) {
    return a.layer_id == b.layer_id && a.expert_id == b.expert_id && a.phase == b.phase;
}

int compare_expert_key(const ExpertStats& a, const ExpertStats& b) {
    if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id ? -1 : 1;
    if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id ? -1 : 1;
    if (a.phase != b.phase) return static_cast<int>(a.phase) < static_cast<int>(b.phase) ? -1 : 1;
    return 0;
}

int compare_round_key(const ExpertRoundStats& a, const ExpertRoundStats& b) {
    if (a.layer_id != b.layer_id) return a.layer_id < b.layer_id ? -1 : 1;
    if (a.phase != b.phase) return static_cast<int>(a.phase) < static_cast<int>(b.phase) ? -1 : 1;
    return 0;
}

bool same_round_key(const ExpertRoundStats& a, const ExpertRoundStats& b) {
    return a.layer_id == b.layer_id && a.phase == b.phase;
}

bool same_link_key(const LinkStats& a, const LinkStats& b) {
    return a.src_device_id == b.src_device_id && a.dst_device_id == b.dst_device_id &&
           a.path_kind == b.path_kind && a.size_bucket_bytes == b.size_bucket_bytes &&
           a.contention_regime == b.contention_regime;
}

int compare_link_key(const LinkStats& a, const LinkStats& b) {
    if (a.src_device_id != b.src_device_id) return a.src_device_id < b.src_device_id ? -1 : 1;
    if (a.dst_device_id != b.dst_device_id) return a.dst_device_id < b.dst_device_id ? -1 : 1;
    if (a.path_kind != b.path_kind)
        return static_cast<int>(a.path_kind) < static_cast<int>(b.path_kind) ? -1 : 1;
    if (a.size_bucket_bytes != b.size_bucket_bytes)
        return a.size_bucket_bytes < b.size_bucket_bytes ? -1 : 1;
    if (a.contention_regime != b.contention_regime)
        return static_cast<int>(a.contention_regime) < static_cast<int>(b.contention_regime) ? -1 : 1;
    return 0;
}

bool same_kernel_key(const KernelStats& a, const KernelStats& b) {
    return a.device_id == b.device_id && a.model_id == b.model_id &&
           a.kernel_id == b.kernel_id && a.operation == b.operation && a.phase == b.phase &&
           a.tensor_layout_id == b.tensor_layout_id && a.quant_format == b.quant_format &&
           a.rows_bucket == b.rows_bucket && a.shape_id == b.shape_id;
}

int compare_kernel_key(const KernelStats& a, const KernelStats& b) {
    if (a.device_id != b.device_id) return a.device_id < b.device_id ? -1 : 1;
    if (a.model_id != b.model_id) return a.model_id < b.model_id ? -1 : 1;
    if (a.kernel_id != b.kernel_id) return a.kernel_id < b.kernel_id ? -1 : 1;
    if (a.operation != b.operation) return a.operation < b.operation ? -1 : 1;
    if (a.phase != b.phase) return static_cast<int>(a.phase) < static_cast<int>(b.phase) ? -1 : 1;
    if (a.tensor_layout_id != b.tensor_layout_id)
        return a.tensor_layout_id < b.tensor_layout_id ? -1 : 1;
    if (a.quant_format != b.quant_format)
        return static_cast<int>(a.quant_format) < static_cast<int>(b.quant_format) ? -1 : 1;
    if (a.rows_bucket != b.rows_bucket) return a.rows_bucket < b.rows_bucket ? -1 : 1;
    if (a.shape_id != b.shape_id) return a.shape_id < b.shape_id ? -1 : 1;
    return 0;
}

bool valid_link_values(const LinkStats& row, const SnapshotIdentity& identity,
                       uint64_t stats_epoch, size_t max_string_bytes) {
    if (row.stats_epoch != stats_epoch) return false;
    if (!safe_token(row.topology_hash, max_string_bytes) ||
        row.topology_hash != identity.topology_hash ||
        !safe_token(row.src_device_id, max_string_bytes) ||
        !safe_token(row.dst_device_id, max_string_bytes))
        return false;
    if (!path_name(row.path_kind)[0] || !contention_name(row.contention_regime)[0]) return false;
    if (!std::isfinite(row.bandwidth_bytes_per_s_p50) || row.bandwidth_bytes_per_s_p50 < 0.0 ||
        std::signbit(row.bandwidth_bytes_per_s_p50))
        return false;
    if (!std::isfinite(row.bandwidth_bytes_per_s_p10) || row.bandwidth_bytes_per_s_p10 < 0.0 ||
        std::signbit(row.bandwidth_bytes_per_s_p10))
        return false;
    if (row.valid != (row.sample_count > 0)) return false;
    return true;
}

bool valid_kernel_values(const KernelStats& row, const SnapshotIdentity& identity,
                         uint64_t stats_epoch, size_t max_string_bytes) {
    if (row.stats_epoch != stats_epoch) return false;
    if (!safe_token(row.engine_commit, max_string_bytes) ||
        row.engine_commit != identity.engine_commit ||
        !safe_token(row.topology_hash, max_string_bytes) ||
        row.topology_hash != identity.topology_hash || !safe_token(row.device_id, max_string_bytes) ||
        !safe_token(row.model_id, max_string_bytes) || row.model_id != identity.model_id)
        return false;
    if (!phase_name(row.phase)[0] || !quant_name(row.quant_format)[0]) return false;
    if (!std::isfinite(row.bandwidth_bytes_per_s) || row.bandwidth_bytes_per_s < 0.0 ||
        std::signbit(row.bandwidth_bytes_per_s))
        return false;
    if (!std::isfinite(row.measured_flops_per_s) || row.measured_flops_per_s < 0.0 ||
        std::signbit(row.measured_flops_per_s))
        return false;
    if (!std::isfinite(row.occupancy_ratio_sampled) || row.occupancy_ratio_sampled < 0.0 ||
        row.occupancy_ratio_sampled > 1.0 || std::signbit(row.occupancy_ratio_sampled))
        return false;
    if (row.valid != (row.sample_count > 0)) return false;
    return true;
}

bool parse_expert_row(const std::vector<std::string_view>& f, ExpertStats& row,
                      std::string& err) {
    if (f.size() != 15) {
        err = "expert row has wrong field count";
        return false;
    }
    if (!parse_uint(f[1], row.layer_id) || !parse_uint(f[2], row.expert_id) ||
        !phase_from(f[3], row.phase) || !parse_uint(f[4], row.selected_rows_total) ||
        !parse_uint(f[5], row.selected_rounds_total) || !parse_uint(f[6], row.compute_rows_total) ||
        !parse_uint(f[7], row.last_used_round) || !parse_double(f[8], row.heat_time_fast) ||
        !parse_double(f[9], row.heat_time_slow) || !parse_double(f[10], row.heat_rounds_fast) ||
        !parse_double(f[11], row.heat_rounds_slow) || !parse_uint(f[12], row.alloc_bytes) ||
        !parse_uint(f[13], row.sample_count) || !parse_double(f[14], row.confidence, true)) {
        err = "expert row has invalid field";
        return false;
    }
    if (!valid_expert_values(row)) {
        err = "expert row value out of range";
        return false;
    }
    return true;
}

bool parse_round_row(const std::vector<std::string_view>& f, ExpertRoundStats& row,
                     std::string& err) {
    if (f.size() != 5) {
        err = "round row has wrong field count";
        return false;
    }
    if (!parse_uint(f[1], row.layer_id) || !phase_from(f[2], row.phase) ||
        !parse_uint(f[3], row.round_id)) {
        err = "round row has invalid field";
        return false;
    }
    if (f[4] == "unknown") {
        row.elapsed_ns.reset();
    } else {
        uint64_t elapsed = 0;
        if (!parse_uint(f[4], elapsed)) {
            err = "round row has invalid elapsed_ns";
            return false;
        }
        row.elapsed_ns = elapsed;
    }
    return true;
}

bool parse_link_row(const std::vector<std::string_view>& f, LinkStats& row,
                    const Header& header, const SnapshotCodecConfig& config, std::string& err) {
    if (f.size() != 24) {
        err = "link row has wrong field count";
        return false;
    }
    row.topology_hash = std::string(f[2]);
    row.src_device_id = std::string(f[3]);
    row.dst_device_id = std::string(f[4]);
    if (!parse_uint(f[1], row.stats_epoch) || !path_from(f[5], row.path_kind) ||
        !parse_uint(f[6], row.size_bucket_bytes) || !contention_from(f[7], row.contention_regime) ||
        !parse_bool(f[8], row.p2p_supported) || !parse_bool(f[9], row.pinned_supported) ||
        !parse_uint(f[10], row.negotiated_gen) || !parse_uint(f[11], row.negotiated_lanes) ||
        !parse_uint(f[12], row.measured_bytes) || !parse_uint(f[13], row.sample_count) ||
        !parse_uint(f[14], row.latency_ns_p50) || !parse_uint(f[15], row.latency_ns_p95) ||
        !parse_double(f[16], row.bandwidth_bytes_per_s_p50) ||
        !parse_double(f[17], row.bandwidth_bytes_per_s_p10) ||
        !parse_uint(f[18], row.queue_wait_ns_p95) || !parse_uint(f[19], row.host_stage_bytes) ||
        !parse_uint(f[20], row.in_flight_bytes) || !parse_uint(f[21], row.active_transfers) ||
        !parse_uint(f[22], row.last_sample_ns) || !parse_bool(f[23], row.valid)) {
        err = "link row has invalid field";
        return false;
    }
    if (!valid_link_values(row, header.identity, header.stats_epoch, config.max_string_bytes)) {
        err = "link row metadata/value mismatch";
        return false;
    }
    return true;
}

bool parse_kernel_row(const std::vector<std::string_view>& f, KernelStats& row,
                      const Header& header, const SnapshotCodecConfig& config, std::string& err) {
    if (f.size() != 27) {
        err = "kernel row has wrong field count";
        return false;
    }
    row.engine_commit = std::string(f[2]);
    row.topology_hash = std::string(f[3]);
    row.device_id = std::string(f[4]);
    row.model_id = std::string(f[5]);
    if (!parse_uint(f[1], row.stats_epoch) || !parse_uint(f[6], row.kernel_id) ||
        !parse_uint(f[7], row.operation) || !phase_from(f[8], row.phase) ||
        !parse_uint(f[9], row.tensor_layout_id) || !quant_from(f[10], row.quant_format) ||
        !parse_uint(f[11], row.rows_bucket) || !parse_uint(f[12], row.shape_id) ||
        !parse_uint(f[13], row.hidden_dim) || !parse_uint(f[14], row.intermediate_dim) ||
        !parse_uint(f[15], row.sample_count) || !parse_uint(f[16], row.time_ns_p50) ||
        !parse_uint(f[17], row.time_ns_p95) || !parse_double(f[18], row.bandwidth_bytes_per_s) ||
        !parse_double(f[19], row.measured_flops_per_s) || !parse_uint(f[20], row.workspace_bytes) ||
        !parse_uint(f[21], row.launch_ns) ||
        !parse_double(f[22], row.occupancy_ratio_sampled, true) ||
        !parse_uint(f[23], row.quality_gate_id) || !parse_bool(f[24], row.supported) ||
        !parse_uint(f[25], row.last_sample_ns) || !parse_bool(f[26], row.valid)) {
        err = "kernel row has invalid field";
        return false;
    }
    if (!valid_kernel_values(row, header.identity, header.stats_epoch, config.max_string_bytes)) {
        err = "kernel row metadata/value mismatch";
        return false;
    }
    return true;
}

std::string line_error(size_t line, const std::string& err) {
    return "snapshot line " + std::to_string(line) + ": " + err;
}

}  // namespace

const char* stats_snapshot_schema_version() { return kSchema; }

bool export_expert_snapshot_csv(const StatsSnapshot& snapshot, const SnapshotIdentity& identity,
                                uint64_t placement_generation, const SnapshotCodecConfig& config,
                                std::string& out, std::string& err) {
    out.clear();
    if (!valid_config(config, err) || !valid_identity(identity, config, err)) return false;
    if (snapshot.experts.size() > std::numeric_limits<uint64_t>::max() - snapshot.rounds.size()) {
        err = "snapshot row count overflow";
        return false;
    }
    const uint64_t row_count =
        static_cast<uint64_t>(snapshot.experts.size() + snapshot.rounds.size());
    if (row_count > config.max_rows) {
        err = "snapshot export exceeds max_rows";
        return false;
    }

    std::vector<ExpertStats> experts = snapshot.experts;
    for (const ExpertStats& row : experts) {
        if (!valid_expert_values(row)) {
            err = "snapshot contains invalid expert row";
            return false;
        }
    }
    std::sort(experts.begin(), experts.end(), [](const ExpertStats& a, const ExpertStats& b) {
        return compare_expert_key(a, b) < 0;
    });
    for (size_t i = 1; i < experts.size(); ++i) {
        if (same_expert_key(experts[i - 1], experts[i])) {
            err = "snapshot contains duplicate expert key";
            return false;
        }
    }

    std::vector<ExpertRoundStats> rounds = snapshot.rounds;
    for (const ExpertRoundStats& row : rounds) {
        if (!valid_phase(row.phase)) {
            err = "snapshot contains invalid round phase";
            return false;
        }
    }
    std::sort(rounds.begin(), rounds.end(), [](const ExpertRoundStats& a, const ExpertRoundStats& b) {
        return compare_round_key(a, b) < 0;
    });
    for (size_t i = 1; i < rounds.size(); ++i) {
        if (same_round_key(rounds[i - 1], rounds[i])) {
            err = "snapshot contains duplicate round key";
            return false;
        }
    }

    if (!stats_export_header(config, identity, placement_generation, snapshot.generation,
                             snapshot.epoch, snapshot.overflow_count, row_count, "expert", out,
                             err))
        return false;

    for (const ExpertStats& row : experts) {
        if (!append_line(out,
                         {"E", fmt_uint(row.layer_id), fmt_uint(row.expert_id),
                          phase_name(row.phase), fmt_uint(row.selected_rows_total),
                          fmt_uint(row.selected_rounds_total),
                          fmt_uint(row.compute_rows_total), fmt_uint(row.last_used_round),
                          fmt_double(row.heat_time_fast), fmt_double(row.heat_time_slow),
                          fmt_double(row.heat_rounds_fast), fmt_double(row.heat_rounds_slow),
                          fmt_uint(row.alloc_bytes), fmt_uint(row.sample_count),
                          fmt_double(row.confidence)},
                         config, err))
            return false;
    }
    for (const ExpertRoundStats& row : rounds) {
        if (!append_line(out,
                         {"R", fmt_uint(row.layer_id), phase_name(row.phase),
                          fmt_uint(row.round_id),
                          row.elapsed_ns.has_value() ? fmt_uint(*row.elapsed_ns) : "unknown"},
                         config, err))
            return false;
    }
    return true;
}

bool export_system_snapshot_csv(const SystemStatsSnapshot& snapshot,
                                const SnapshotIdentity& identity, uint64_t placement_generation,
                                const SnapshotCodecConfig& config, std::string& out,
                                std::string& err) {
    out.clear();
    if (!valid_config(config, err) || !valid_identity(identity, config, err)) return false;
    if (identity.engine_commit != snapshot.engine_commit ||
        identity.topology_hash != snapshot.topology_hash) {
        err = "system snapshot metadata does not match identity";
        return false;
    }
    if (!safe_token(snapshot.engine_commit, config.max_string_bytes) ||
        !safe_token(snapshot.topology_hash, config.max_string_bytes)) {
        err = "system snapshot metadata contains unsafe token";
        return false;
    }
    if (snapshot.links.size() > std::numeric_limits<uint64_t>::max() - snapshot.kernels.size()) {
        err = "system snapshot row count overflow";
        return false;
    }
    const uint64_t row_count =
        static_cast<uint64_t>(snapshot.links.size() + snapshot.kernels.size());
    if (row_count > config.max_rows) {
        err = "snapshot export exceeds max_rows";
        return false;
    }

    std::vector<LinkStats> links = snapshot.links;
    for (const LinkStats& row : links) {
        if (!valid_link_values(row, identity, snapshot.stats_epoch, config.max_string_bytes)) {
            err = "snapshot contains invalid link row";
            return false;
        }
    }
    std::sort(links.begin(), links.end(),
              [](const LinkStats& a, const LinkStats& b) { return compare_link_key(a, b) < 0; });
    for (size_t i = 1; i < links.size(); ++i) {
        if (same_link_key(links[i - 1], links[i])) {
            err = "snapshot contains duplicate link key";
            return false;
        }
    }

    std::vector<KernelStats> kernels = snapshot.kernels;
    for (const KernelStats& row : kernels) {
        if (!valid_kernel_values(row, identity, snapshot.stats_epoch, config.max_string_bytes)) {
            err = "snapshot contains invalid kernel row";
            return false;
        }
    }
    std::sort(kernels.begin(), kernels.end(), [](const KernelStats& a, const KernelStats& b) {
        return compare_kernel_key(a, b) < 0;
    });
    for (size_t i = 1; i < kernels.size(); ++i) {
        if (same_kernel_key(kernels[i - 1], kernels[i])) {
            err = "snapshot contains duplicate kernel key";
            return false;
        }
    }

    if (!stats_export_header(config, identity, placement_generation, snapshot.generation,
                             snapshot.stats_epoch, snapshot.overflow_count, row_count, "system",
                             out, err))
        return false;

    for (const LinkStats& row : links) {
        if (!append_line(
                out,
                {"L", fmt_uint(row.stats_epoch), row.topology_hash, row.src_device_id,
                 row.dst_device_id, path_name(row.path_kind), fmt_uint(row.size_bucket_bytes),
                 contention_name(row.contention_regime), row.p2p_supported ? "1" : "0",
                 row.pinned_supported ? "1" : "0", fmt_uint(row.negotiated_gen),
                 fmt_uint(row.negotiated_lanes), fmt_uint(row.measured_bytes),
                 fmt_uint(row.sample_count), fmt_uint(row.latency_ns_p50),
                 fmt_uint(row.latency_ns_p95), fmt_double(row.bandwidth_bytes_per_s_p50),
                 fmt_double(row.bandwidth_bytes_per_s_p10), fmt_uint(row.queue_wait_ns_p95),
                 fmt_uint(row.host_stage_bytes), fmt_uint(row.in_flight_bytes),
                 fmt_uint(row.active_transfers), fmt_uint(row.last_sample_ns),
                 row.valid ? "1" : "0"},
                config, err))
            return false;
    }
    for (const KernelStats& row : kernels) {
        if (!append_line(
                out,
                {"K", fmt_uint(row.stats_epoch), row.engine_commit, row.topology_hash,
                 row.device_id, row.model_id, fmt_uint(row.kernel_id), fmt_uint(row.operation),
                 phase_name(row.phase), fmt_uint(row.tensor_layout_id), quant_name(row.quant_format),
                 fmt_uint(row.rows_bucket), fmt_uint(row.shape_id), fmt_uint(row.hidden_dim),
                 fmt_uint(row.intermediate_dim), fmt_uint(row.sample_count),
                 fmt_uint(row.time_ns_p50), fmt_uint(row.time_ns_p95),
                 fmt_double(row.bandwidth_bytes_per_s), fmt_double(row.measured_flops_per_s),
                 fmt_uint(row.workspace_bytes), fmt_uint(row.launch_ns),
                 fmt_double(row.occupancy_ratio_sampled), fmt_uint(row.quality_gate_id),
                 row.supported ? "1" : "0", fmt_uint(row.last_sample_ns), row.valid ? "1" : "0"},
                config, err))
            return false;
    }
    return true;
}

bool import_expert_snapshot_csv(const std::string& text, const SnapshotExpectation& expected,
                                const SnapshotCodecConfig& config, ExpertSnapshotImport& out,
                                std::string& err) {
    out = ExpertSnapshotImport{};
    if (!valid_config(config, err)) return false;
    if (!valid_identity(expected.identity, config, err)) return false;

    std::vector<std::string_view> lines;
    if (!split_lines(text, config, lines, err)) return false;

    Header header;
    if (!parse_header(lines[0], config, "expert", header, err)) return false;
    if (!valid_export_header(header, expected, "expert")) {
        err = "snapshot identity/epoch/generation mismatch";
        return false;
    }
    if (lines.size() - 1 != header.row_count) {
        err = "snapshot row_count does not match lines";
        return false;
    }

    ExpertSnapshotImport result;
    result.generation = header.generation;
    result.stats_epoch = header.stats_epoch;
    result.placement_generation = header.placement_generation;
    result.overflow_count = header.overflow_count;
    result.identity = header.identity;
    result.experts.reserve(static_cast<size_t>(header.row_count));
    result.rounds.reserve(static_cast<size_t>(header.row_count));

    bool seen_round = false;
    ExpertStats last_expert;
    bool have_expert = false;
    ExpertRoundStats last_round;
    bool have_round = false;
    for (size_t i = 1; i < lines.size(); ++i) {
        std::vector<std::string_view> f;
        split_fields(lines[i], f);
        if (f.empty()) {
            err = line_error(i + 1, "missing record type");
            return false;
        }
        if (f[0] == "E") {
            if (seen_round) {
                err = line_error(i + 1, "expert row after round rows");
                return false;
            }
            ExpertStats row;
            std::string row_err;
            if (!parse_expert_row(f, row, row_err)) {
                err = line_error(i + 1, row_err);
                return false;
            }
            if (have_expert && compare_expert_key(last_expert, row) >= 0) {
                err = line_error(i + 1, "expert rows not strictly ordered or duplicate");
                return false;
            }
            last_expert = row;
            have_expert = true;
            result.experts.push_back(row);
        } else if (f[0] == "R") {
            seen_round = true;
            ExpertRoundStats row;
            std::string row_err;
            if (!parse_round_row(f, row, row_err)) {
                err = line_error(i + 1, row_err);
                return false;
            }
            if (have_round && compare_round_key(last_round, row) >= 0) {
                err = line_error(i + 1, "round rows not strictly ordered or duplicate");
                return false;
            }
            last_round = row;
            have_round = true;
            result.rounds.push_back(row);
        } else {
            err = line_error(i + 1, "unknown expert snapshot record");
            return false;
        }
    }
    if (result.experts.size() + result.rounds.size() != header.row_count) {
        err = "snapshot row count mismatch";
        return false;
    }
    out = std::move(result);
    return true;
}

bool import_system_snapshot_csv(const std::string& text, const SnapshotExpectation& expected,
                                const SnapshotCodecConfig& config, SystemSnapshotImport& out,
                                std::string& err) {
    out = SystemSnapshotImport{};
    if (!valid_config(config, err)) return false;
    if (!valid_identity(expected.identity, config, err)) return false;

    std::vector<std::string_view> lines;
    if (!split_lines(text, config, lines, err)) return false;

    Header header;
    if (!parse_header(lines[0], config, "system", header, err)) return false;
    if (!valid_export_header(header, expected, "system")) {
        err = "snapshot identity/epoch/generation mismatch";
        return false;
    }
    if (lines.size() - 1 != header.row_count) {
        err = "snapshot row_count does not match lines";
        return false;
    }

    SystemSnapshotImport result;
    result.generation = header.generation;
    result.stats_epoch = header.stats_epoch;
    result.placement_generation = header.placement_generation;
    result.overflow_count = header.overflow_count;
    result.identity = header.identity;
    result.topology_hash = header.identity.topology_hash;
    result.engine_commit = header.identity.engine_commit;
    result.links.reserve(static_cast<size_t>(header.row_count));
    result.kernels.reserve(static_cast<size_t>(header.row_count));

    bool seen_kernel = false;
    LinkStats last_link;
    bool have_link = false;
    KernelStats last_kernel;
    bool have_kernel = false;
    for (size_t i = 1; i < lines.size(); ++i) {
        std::vector<std::string_view> f;
        split_fields(lines[i], f);
        if (f.empty()) {
            err = line_error(i + 1, "missing record type");
            return false;
        }
        if (f[0] == "L") {
            if (seen_kernel) {
                err = line_error(i + 1, "link row after kernel rows");
                return false;
            }
            LinkStats row;
            std::string row_err;
            if (!parse_link_row(f, row, header, config, row_err)) {
                err = line_error(i + 1, row_err);
                return false;
            }
            if (have_link && compare_link_key(last_link, row) >= 0) {
                err = line_error(i + 1, "link rows not strictly ordered or duplicate");
                return false;
            }
            last_link = row;
            have_link = true;
            result.links.push_back(std::move(row));
        } else if (f[0] == "K") {
            seen_kernel = true;
            KernelStats row;
            std::string row_err;
            if (!parse_kernel_row(f, row, header, config, row_err)) {
                err = line_error(i + 1, row_err);
                return false;
            }
            if (have_kernel && compare_kernel_key(last_kernel, row) >= 0) {
                err = line_error(i + 1, "kernel rows not strictly ordered or duplicate");
                return false;
            }
            last_kernel = row;
            have_kernel = true;
            result.kernels.push_back(std::move(row));
        } else {
            err = line_error(i + 1, "unknown system snapshot record");
            return false;
        }
    }
    if (result.links.size() + result.kernels.size() != header.row_count) {
        err = "snapshot row count mismatch";
        return false;
    }
    out = std::move(result);
    return true;
}

}  // namespace basalt::core
