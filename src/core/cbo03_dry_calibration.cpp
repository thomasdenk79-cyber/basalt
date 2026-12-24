// src/core/cbo03_dry_calibration.cpp - host-only dry calibration CSV builder
// over the accepted SystemStatsCollector and stats_snapshot_codec (CBO-03 dry
// part). Offline CPU only; no runtime hook, CUDA event, profiler, thread,
// socket, filesystem write or placement change.
#include "basalt/core/cbo03_dry_calibration.hpp"

#include "basalt/core/stats_snapshot_codec.hpp"
#include "basalt/core/system_stats.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo03-calibration-samples-csv-v1";
constexpr size_t kHeaderFields = 11;
constexpr size_t kLinkFields = 17;
constexpr size_t kKernelFields = 21;
constexpr size_t kMaxFields = kKernelFields;

struct ParsedHeader {
    SnapshotIdentity identity;
    uint64_t placement_generation = 0;
    uint64_t sample_rows = 0;
    size_t link_capacity = 0;
    size_t kernel_capacity = 0;
    size_t samples_per_key = 0;
};

enum class RowKind : uint8_t { link, kernel };

struct ParsedRow {
    RowKind kind = RowKind::link;
    LinkKey link_key;
    LinkSample link_sample;
    KernelKey kernel_key;
    KernelSample kernel_sample;
};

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

bool parse_u64(std::string_view text, uint64_t& out) {
    if (text.empty()) return false;
    if (text.size() > 1 && text.front() == '0') return false;
    if (text.front() < '0' || text.front() > '9') return false;
    uint64_t value = 0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc() || result.ptr != last) return false;
    out = value;
    return true;
}

template <typename T>
bool parse_uint(std::string_view text, T& out) {
    static_assert(std::is_unsigned<T>::value, "unsigned integer field required");
    uint64_t value = 0;
    if (!parse_u64(text, value)) return false;
    if (value > static_cast<uint64_t>(std::numeric_limits<T>::max())) return false;
    out = static_cast<T>(value);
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

// Exact accepted codec canonical non-negative ratio grammar: finite,
// non-negative with sign bit clear, <= 1, and byte-identical to std::to_chars.
bool parse_occupancy_ratio(std::string_view text, double& out) {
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
    if (!std::isfinite(value) || value < 0.0 || value > 1.0 || std::signbit(value)) return false;
    char canonical[64];
    const auto formatted = std::to_chars(canonical, canonical + sizeof canonical, value);
    if (formatted.ec != std::errc()) return false;
    if (std::string_view(canonical, static_cast<size_t>(formatted.ptr - canonical)) != text)
        return false;
    out = value;
    return true;
}

bool parse_path_kind(std::string_view text, TransferPathKind& out) {
    if (text == "pinned") {
        out = TransferPathKind::pinned;
    } else if (text == "pageable") {
        out = TransferPathKind::pageable;
    } else if (text == "p2p") {
        out = TransferPathKind::p2p;
    } else {
        return false;
    }
    return true;
}

bool parse_contention(std::string_view text, ContentionRegime& out) {
    if (text == "isolated") {
        out = ContentionRegime::isolated;
    } else if (text == "concurrent_dma") {
        out = ContentionRegime::concurrent_dma;
    } else if (text == "full_duplex") {
        out = ContentionRegime::full_duplex;
    } else if (text == "cpu_compute") {
        out = ContentionRegime::cpu_compute;
    } else {
        return false;
    }
    return true;
}

bool parse_phase(std::string_view text, ExpertPhase& out) {
    if (text == "prefill") {
        out = ExpertPhase::prefill;
    } else if (text == "decode") {
        out = ExpertPhase::decode;
    } else if (text == "verify") {
        out = ExpertPhase::verify;
    } else if (text == "draft") {
        out = ExpertPhase::draft;
    } else {
        return false;
    }
    return true;
}

bool parse_quant(std::string_view text, QuantFormat& out) {
    if (text == "mx_fp4") {
        out = QuantFormat::mx_fp4;
    } else if (text == "nv_fp4") {
        out = QuantFormat::nv_fp4;
    } else if (text == "mx_fp8") {
        out = QuantFormat::mx_fp8;
    } else if (text == "bf16") {
        out = QuantFormat::bf16;
    } else if (text == "fp16") {
        out = QuantFormat::fp16;
    } else if (text == "fp32") {
        out = QuantFormat::fp32;
    } else {
        return false;
    }
    return true;
}

bool validate_input_framing(std::string_view input) {
    if (input.empty() || input.back() != '\n') return false;
    for (const char ch : input) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        if (ch == '\r' || ch == '"' || byte == 0x7f || (byte < 0x20 && ch != '\n')) return false;
    }
    return true;
}

bool split_fields(std::string_view line, std::array<std::string_view, kMaxFields + 1>& fields,
                  size_t& count) {
    count = 0;
    size_t start = 0;
    for (size_t i = 0; i <= line.size(); ++i) {
        if (i != line.size() && line[i] != ',') continue;
        if (count >= fields.size()) return false;
        fields[count++] = line.substr(start, i - start);
        if (i == line.size()) break;
        start = i + 1;
    }
    return true;
}

bool parse_header(std::string_view line, const Cbo03CalibrationLimits& limits,
                  ParsedHeader& header) {
    std::array<std::string_view, kMaxFields + 1> f;
    size_t n = 0;
    if (!split_fields(line, f, n) || n != kHeaderFields) return false;
    if (f[0] != kSchema) return false;
    if (!safe_token(f[1], limits.max_string_bytes) ||
        !safe_token(f[2], limits.max_string_bytes) ||
        !safe_token(f[3], limits.max_string_bytes) ||
        !safe_token(f[4], limits.max_string_bytes) ||
        !safe_token(f[5], limits.max_string_bytes))
        return false;
    uint64_t place = 0;
    uint64_t link_capacity = 0;
    uint64_t kernel_capacity = 0;
    uint64_t samples_per_key = 0;
    uint64_t sample_rows = 0;
    if (!parse_u64(f[6], place) || !parse_u64(f[7], link_capacity) ||
        !parse_u64(f[8], kernel_capacity) || !parse_u64(f[9], samples_per_key) ||
        !parse_u64(f[10], sample_rows))
        return false;
    if (link_capacity == 0 || kernel_capacity == 0 || samples_per_key == 0) return false;
    const uint64_t max_rows = static_cast<uint64_t>(limits.max_rows);
    if (sample_rows > max_rows) return false;
    if (link_capacity > max_rows || kernel_capacity > max_rows ||
        samples_per_key > max_rows)
        return false;
    const uint64_t row_cap = sample_rows == 0 ? 1 : sample_rows;
    if (link_capacity > row_cap || kernel_capacity > row_cap || samples_per_key > row_cap)
        return false;
    const uint64_t size_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (link_capacity > size_max || kernel_capacity > size_max || samples_per_key > size_max ||
        sample_rows > size_max)
        return false;

    header.identity.model_id = std::string(f[1]);
    header.identity.pack_sha256 = std::string(f[2]);
    header.identity.engine_commit = std::string(f[3]);
    header.identity.topology_hash = std::string(f[4]);
    header.identity.run_id = std::string(f[5]);
    header.placement_generation = place;
    header.sample_rows = sample_rows;
    header.link_capacity = static_cast<size_t>(link_capacity);
    header.kernel_capacity = static_cast<size_t>(kernel_capacity);
    header.samples_per_key = static_cast<size_t>(samples_per_key);
    return true;
}

bool parse_row(std::string_view line, const ParsedHeader& header, const Cbo03CalibrationLimits& limits,
               ParsedRow& row) {
    std::array<std::string_view, kMaxFields + 1> f;
    size_t n = 0;
    if (!split_fields(line, f, n) || n == 0) return false;
    if (f[0] == "L") {
        if (n != kLinkFields) return false;
        row.kind = RowKind::link;
        if (!safe_token(f[1], limits.max_string_bytes) ||
            !safe_token(f[2], limits.max_string_bytes))
            return false;
        row.link_key.src_device_id = std::string(f[1]);
        row.link_key.dst_device_id = std::string(f[2]);
        if (!parse_path_kind(f[3], row.link_key.path_kind) ||
            !parse_u64(f[4], row.link_key.size_bucket_bytes) ||
            !parse_contention(f[5], row.link_key.contention_regime) ||
            !parse_u64(f[6], row.link_sample.observed_ns) ||
            !parse_u64(f[7], row.link_sample.actual_bytes) ||
            !parse_u64(f[8], row.link_sample.duration_ns) ||
            !parse_u64(f[9], row.link_sample.queue_wait_ns) ||
            !parse_u64(f[10], row.link_sample.host_stage_bytes) ||
            !parse_u64(f[11], row.link_sample.in_flight_bytes) ||
            !parse_uint<uint32_t>(f[12], row.link_sample.active_transfers) ||
            !parse_bool(f[13], row.link_sample.capabilities.p2p_supported) ||
            !parse_bool(f[14], row.link_sample.capabilities.pinned_supported) ||
            !parse_uint<uint32_t>(f[15], row.link_sample.capabilities.negotiated_gen) ||
            !parse_uint<uint32_t>(f[16], row.link_sample.capabilities.negotiated_lanes))
            return false;
        return true;
    }
    if (f[0] == "K") {
        if (n != kKernelFields) return false;
        row.kind = RowKind::kernel;
        if (!safe_token(f[1], limits.max_string_bytes) ||
            !safe_token(f[2], limits.max_string_bytes))
            return false;
        if (f[2] != header.identity.model_id) return false;
        row.kernel_key.device_id = std::string(f[1]);
        row.kernel_key.model_id = std::string(f[2]);
        if (!parse_uint<uint32_t>(f[3], row.kernel_key.kernel_id) ||
            !parse_uint<uint32_t>(f[4], row.kernel_key.operation) ||
            !parse_phase(f[5], row.kernel_key.phase) ||
            !parse_uint<uint32_t>(f[6], row.kernel_key.tensor_layout_id) ||
            !parse_quant(f[7], row.kernel_key.quant_format) ||
            !parse_uint<uint32_t>(f[8], row.kernel_key.rows_bucket) ||
            !parse_uint<uint32_t>(f[9], row.kernel_key.shape_id) ||
            !parse_u64(f[10], row.kernel_sample.observed_ns) ||
            !parse_u64(f[11], row.kernel_sample.duration_ns) ||
            !parse_u64(f[12], row.kernel_sample.launch_ns) ||
            !parse_u64(f[13], row.kernel_sample.workspace_bytes) ||
            !parse_u64(f[14], row.kernel_sample.measured_bytes) ||
            !parse_u64(f[15], row.kernel_sample.measured_flops) ||
            !parse_occupancy_ratio(f[16], row.kernel_sample.occupancy_ratio_sampled) ||
            !parse_uint<uint32_t>(f[17], row.kernel_sample.quality_gate_id) ||
            !parse_bool(f[18], row.kernel_sample.supported) ||
            !parse_uint<uint32_t>(f[19], row.kernel_sample.hidden_dim) ||
            !parse_uint<uint32_t>(f[20], row.kernel_sample.intermediate_dim))
            return false;
        return true;
    }
    return false;
}

bool same_identity(const SnapshotIdentity& a, const SnapshotIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.run_id == b.run_id;
}

bool same_link_key(const LinkStats& a, const LinkStats& b) {
    return a.src_device_id == b.src_device_id && a.dst_device_id == b.dst_device_id &&
           a.path_kind == b.path_kind && a.size_bucket_bytes == b.size_bucket_bytes &&
           a.contention_regime == b.contention_regime;
}

bool same_link_row(const LinkStats& a, const LinkStats& b) {
    return same_link_key(a, b) && a.stats_epoch == b.stats_epoch &&
           a.topology_hash == b.topology_hash && a.p2p_supported == b.p2p_supported &&
           a.pinned_supported == b.pinned_supported && a.negotiated_gen == b.negotiated_gen &&
           a.negotiated_lanes == b.negotiated_lanes && a.measured_bytes == b.measured_bytes &&
           a.sample_count == b.sample_count && a.latency_ns_p50 == b.latency_ns_p50 &&
           a.latency_ns_p95 == b.latency_ns_p95 &&
           a.bandwidth_bytes_per_s_p50 == b.bandwidth_bytes_per_s_p50 &&
           a.bandwidth_bytes_per_s_p10 == b.bandwidth_bytes_per_s_p10 &&
           a.queue_wait_ns_p95 == b.queue_wait_ns_p95 &&
           a.host_stage_bytes == b.host_stage_bytes && a.in_flight_bytes == b.in_flight_bytes &&
           a.active_transfers == b.active_transfers && a.last_sample_ns == b.last_sample_ns &&
           a.valid == b.valid;
}

bool same_kernel_key(const KernelStats& a, const KernelStats& b) {
    return a.device_id == b.device_id && a.model_id == b.model_id &&
           a.kernel_id == b.kernel_id && a.operation == b.operation && a.phase == b.phase &&
           a.tensor_layout_id == b.tensor_layout_id && a.quant_format == b.quant_format &&
           a.rows_bucket == b.rows_bucket && a.shape_id == b.shape_id;
}

bool same_kernel_row(const KernelStats& a, const KernelStats& b) {
    return same_kernel_key(a, b) && a.stats_epoch == b.stats_epoch &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.hidden_dim == b.hidden_dim && a.intermediate_dim == b.intermediate_dim &&
           a.sample_count == b.sample_count && a.time_ns_p50 == b.time_ns_p50 &&
           a.time_ns_p95 == b.time_ns_p95 &&
           a.bandwidth_bytes_per_s == b.bandwidth_bytes_per_s &&
           a.measured_flops_per_s == b.measured_flops_per_s &&
           a.workspace_bytes == b.workspace_bytes && a.launch_ns == b.launch_ns &&
           a.occupancy_ratio_sampled == b.occupancy_ratio_sampled &&
           a.quality_gate_id == b.quality_gate_id && a.supported == b.supported &&
           a.last_sample_ns == b.last_sample_ns && a.valid == b.valid;
}

bool roundtrip_matches(const SnapshotIdentity& identity, uint64_t placement_generation,
                       const SystemStatsSnapshot& snapshot, const SystemSnapshotImport& imported) {
    if (!same_identity(identity, imported.identity)) return false;
    if (imported.topology_hash != snapshot.topology_hash ||
        imported.engine_commit != snapshot.engine_commit)
        return false;
    if (imported.generation != snapshot.generation ||
        imported.stats_epoch != snapshot.stats_epoch ||
        imported.overflow_count != snapshot.overflow_count ||
        imported.placement_generation != placement_generation)
        return false;
    if (imported.links.size() != snapshot.links.size()) return false;
    if (imported.kernels.size() != snapshot.kernels.size()) return false;
    for (const LinkStats& wanted : snapshot.links) {
        bool found = false;
        for (const LinkStats& got : imported.links) {
            if (!same_link_key(wanted, got)) continue;
            if (!same_link_row(wanted, got)) return false;
            found = true;
            break;
        }
        if (!found) return false;
    }
    for (const KernelStats& wanted : snapshot.kernels) {
        bool found = false;
        for (const KernelStats& got : imported.kernels) {
            if (!same_kernel_key(wanted, got)) continue;
            if (!same_kernel_row(wanted, got)) return false;
            found = true;
            break;
        }
        if (!found) return false;
    }
    return true;
}

}  // namespace

const char* cbo03_calibration_samples_schema_version() { return kSchema; }

bool build_cbo03_dry_calibration_csv(std::string_view input_csv,
                                     const Cbo03CalibrationLimits& limits,
                                     std::string& out_csv, std::string& err) {
    out_csv.clear();
    err.clear();
    if (limits.max_input_bytes == 0 || limits.max_output_bytes == 0 || limits.max_rows == 0 ||
        limits.max_string_bytes == 0) {
        err = "calibration limits must be positive";
        return false;
    }
    if (input_csv.size() > limits.max_input_bytes) {
        err = "calibration input exceeds max_input_bytes";
        return false;
    }
    try {
        auto fail = [&](const char* message) -> bool {
            out_csv.clear();
            err = message;
            return false;
        };
        if (!validate_input_framing(input_csv))
            return fail("invalid calibration input framing");
        const size_t first_newline = input_csv.find('\n');
        if (first_newline == std::string_view::npos)
            return fail("invalid calibration header");
        ParsedHeader header;
        if (!parse_header(input_csv.substr(0, first_newline), limits, header))
            return fail("invalid calibration header");
        uint64_t data_rows = 0;
        size_t pos = first_newline + 1;
        while (pos < input_csv.size()) {
            const size_t newline = input_csv.find('\n', pos);
            if (newline == std::string_view::npos) return fail("invalid calibration input framing");
            const std::string_view line = input_csv.substr(pos, newline - pos);
            if (line.empty()) return fail("invalid calibration row");
            if (data_rows >= header.sample_rows) return fail("calibration row count mismatch");
            ParsedRow row;
            if (!parse_row(line, header, limits, row)) return fail("invalid calibration row");
            ++data_rows;
            pos = newline + 1;
        }
        if (data_rows != header.sample_rows) return fail("calibration row count mismatch");

        SystemStatsConfig config;
        config.topology_hash = header.identity.topology_hash;
        config.engine_commit = header.identity.engine_commit;
        config.link_capacity = header.link_capacity;
        config.kernel_capacity = header.kernel_capacity;
        config.samples_per_key = header.samples_per_key;
        SystemStatsCollector collector(config);
        pos = first_newline + 1;
        while (pos < input_csv.size()) {
            const size_t newline = input_csv.find('\n', pos);
            if (newline == std::string_view::npos) return fail("invalid calibration input framing");
            const std::string_view line = input_csv.substr(pos, newline - pos);
            ParsedRow row;
            if (!parse_row(line, header, limits, row)) return fail("invalid calibration row");
            if (row.kind == RowKind::link) {
                if (!collector.record_link(row.link_key, row.link_sample))
                    return fail("calibration link sample rejected");
            } else {
                if (!collector.record_kernel(row.kernel_key, row.kernel_sample))
                    return fail("calibration kernel sample rejected");
            }
            pos = newline + 1;
        }
        const SystemStatsSnapshot snapshot = collector.snapshot();
        if (snapshot.generation != 1 || snapshot.stats_epoch != 0 ||
            snapshot.overflow_count != 0)
            return fail("calibration snapshot state invalid");
        if (snapshot.topology_hash != header.identity.topology_hash ||
            snapshot.engine_commit != header.identity.engine_commit)
            return fail("calibration snapshot metadata mismatch");

        const SnapshotCodecConfig codec{limits.max_output_bytes, limits.max_rows,
                                        limits.max_string_bytes};
        std::string result;
        std::string codec_err;
        if (!export_system_snapshot_csv(snapshot, header.identity,
                                        header.placement_generation, codec, result, codec_err))
            return fail("calibration snapshot export failed");
        if (result.empty() || result.size() > limits.max_output_bytes ||
            result.back() != '\n' ||
            (result.size() >= 2 && result[result.size() - 2] == '\n'))
            return fail("calibration snapshot output invalid");

        SnapshotExpectation expected;
        expected.identity = header.identity;
        expected.stats_epoch = 0;
        expected.placement_generation = header.placement_generation;
        SystemSnapshotImport imported;
        if (!import_system_snapshot_csv(result, expected, codec, imported, codec_err))
            return fail("calibration snapshot roundtrip failed");
        if (!roundtrip_matches(header.identity, header.placement_generation, snapshot, imported))
            return fail("calibration snapshot roundtrip mismatch");

        out_csv = std::move(result);
        err.clear();
        return true;
    } catch (const std::exception&) {
        out_csv.clear();
        err = "calibration processing failed";
        return false;
    } catch (...) {
        out_csv.clear();
        err = "calibration processing failed";
        return false;
    }
}

}  // namespace basalt::core
