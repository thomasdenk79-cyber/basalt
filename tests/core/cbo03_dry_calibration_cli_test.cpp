// tests/core/cbo03_dry_calibration_cli_test.cpp - offline host-only tests for
// the CBO-03 dry calibration sample builder library and CLI.
//
// Synthetic values only (never hardware measurements): builds one programmatic
// fixture covering the spec §3 link/kernel matrix, runs the library and real CLI
// binary, verifies complete output equality with the accepted collector/codec
// import, deterministic stdout including single final LF, explicit limits, and
// fail-closed grammar/semantics/limits negatives with token-free errors.
#include "basalt/core/cbo03_dry_calibration.hpp"
#include "basalt/core/stats_snapshot_codec.hpp"
#include "basalt/core/system_stats.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

using namespace basalt::core;
namespace fs = std::filesystem;

static int g_fail = 0;

#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                       \
        }                                                                   \
    } while (0)
#define REQUIRE(c)                                                          \
    do {                                                                    \
        const bool require_ok = static_cast<bool>(c);                       \
        if (!require_ok) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                       \
            return;                                                         \
        }                                                                   \
    } while (0)

static const std::string kSchema = "cbo03-calibration-samples-csv-v1";
static const std::string kModel = "model-dry-cbo03";
static const std::string kPack = "pack-0123456789abcdef";
static const std::string kEngine = "engine-dry-1";
static const std::string kTopo = "topo-dry-1";
static const std::string kRun = "run-dry-1";

struct LinkSpec {
    std::string src;
    std::string dst;
    std::string path;
    uint64_t size_bucket = 0;
    std::string contention;
    uint64_t observed_ns = 0;
    uint64_t actual_bytes = 0;
    uint64_t duration_ns = 0;
    uint64_t queue_wait_ns = 0;
    uint64_t host_stage_bytes = 0;
    uint64_t in_flight_bytes = 0;
    uint32_t active_transfers = 0;
    bool p2p_supported = false;
    bool pinned_supported = false;
    uint32_t negotiated_gen = 0;
    uint32_t negotiated_lanes = 0;
};

struct KernelSpec {
    std::string device;
    std::string model = kModel;
    uint32_t kernel_id = 0;
    uint32_t operation = 0;
    std::string phase;
    uint32_t tensor_layout_id = 0;
    std::string quant;
    uint32_t rows_bucket = 0;
    uint32_t shape_id = 0;
    uint64_t observed_ns = 0;
    uint64_t duration_ns = 0;
    uint64_t launch_ns = 0;
    uint64_t workspace_bytes = 0;
    uint64_t measured_bytes = 0;
    uint64_t measured_flops = 0;
    std::string occupancy_token = "0";
    uint32_t quality_gate_id = 0;
    bool supported = false;
    uint32_t hidden_dim = 0;
    uint32_t intermediate_dim = 0;
};

struct RowSpec {
    bool is_link = false;
    LinkSpec link;
    KernelSpec kernel;
};

static std::string double_token(double value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) return {};
    return std::string(buffer, result.ptr);
}

static double parse_double_token(const std::string& token) {
    double value = 0.0;
    const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
    if (result.ec != std::errc() || result.ptr != token.data() + token.size()) return -1.0;
    return value;
}

static std::string header_line(const std::string& schema, const std::string& model,
                               const std::string& pack, const std::string& engine,
                               const std::string& topo, const std::string& run,
                               uint64_t placement_generation, uint64_t link_capacity,
                               uint64_t kernel_capacity, uint64_t samples_per_key,
                               uint64_t sample_rows) {
    std::ostringstream os;
    os << schema << ',' << model << ',' << pack << ',' << engine << ',' << topo << ','
       << run << ',' << placement_generation << ',' << link_capacity << ','
       << kernel_capacity << ',' << samples_per_key << ',' << sample_rows;
    return os.str();
}

static std::string default_header(uint64_t link_capacity, uint64_t kernel_capacity,
                                  uint64_t samples_per_key, uint64_t sample_rows,
                                  uint64_t placement_generation = 42) {
    return header_line(kSchema, kModel, kPack, kEngine, kTopo, kRun, placement_generation,
                       link_capacity, kernel_capacity, samples_per_key, sample_rows);
}

static std::string link_line(const LinkSpec& s) {
    std::ostringstream os;
    os << "L," << s.src << ',' << s.dst << ',' << s.path << ',' << s.size_bucket << ','
       << s.contention << ',' << s.observed_ns << ',' << s.actual_bytes << ','
       << s.duration_ns << ',' << s.queue_wait_ns << ',' << s.host_stage_bytes << ','
       << s.in_flight_bytes << ',' << s.active_transfers << ','
       << (s.p2p_supported ? 1 : 0) << ',' << (s.pinned_supported ? 1 : 0) << ','
       << s.negotiated_gen << ',' << s.negotiated_lanes;
    return os.str();
}

static std::string kernel_line(const KernelSpec& k) {
    std::ostringstream os;
    os << "K," << k.device << ',' << k.model << ',' << k.kernel_id << ',' << k.operation << ','
       << k.phase << ',' << k.tensor_layout_id << ',' << k.quant << ',' << k.rows_bucket << ','
       << k.shape_id << ',' << k.observed_ns << ',' << k.duration_ns << ',' << k.launch_ns
       << ',' << k.workspace_bytes << ',' << k.measured_bytes << ',' << k.measured_flops << ','
       << k.occupancy_token << ',' << k.quality_gate_id << ',' << (k.supported ? 1 : 0) << ','
       << k.hidden_dim << ',' << k.intermediate_dim;
    return os.str();
}

static std::string make_input(const std::string& header,
                              const std::vector<std::string>& data_lines) {
    std::string out = header + "\n";
    for (const std::string& line : data_lines) out += line + "\n";
    return out;
}

static std::string base_link_line() {
    LinkSpec s;
    s.src = "CPU-NUMA0";
    s.dst = "GPU-aaaa-uuid";
    s.path = "pinned";
    s.size_bucket = 4096;
    s.contention = "isolated";
    s.observed_ns = 1000;
    s.actual_bytes = 4096;
    s.duration_ns = 1000;
    s.queue_wait_ns = 10;
    s.host_stage_bytes = 4096;
    s.in_flight_bytes = 4096;
    s.active_transfers = 1;
    s.p2p_supported = false;
    s.pinned_supported = true;
    s.negotiated_gen = 4;
    s.negotiated_lanes = 8;
    return link_line(s);
}

static std::string base_kernel_line() {
    KernelSpec k;
    k.device = "GPU-aaaa-uuid";
    k.kernel_id = 101;
    k.operation = 201;
    k.phase = "decode";
    k.tensor_layout_id = 11;
    k.quant = "mx_fp4";
    k.rows_bucket = 4;
    k.shape_id = 0;
    k.observed_ns = 1000;
    k.duration_ns = 10000;
    k.launch_ns = 500;
    k.workspace_bytes = 4194304;
    k.measured_bytes = 16777216;
    k.measured_flops = 1000000000;
    k.occupancy_token = "0.5";
    k.quality_gate_id = 7;
    k.supported = true;
    k.hidden_dim = 512;
    k.intermediate_dim = 1024;
    return kernel_line(k);
}

static std::string replace_field_in_line(const std::string& line, size_t field_index,
                                         const std::string& value) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
    if (field_index >= fields.size()) return line;
    fields[field_index] = value;
    std::string rebuilt;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) rebuilt.push_back(',');
        rebuilt += fields[i];
    }
    return rebuilt;
}

static std::string row_field(const std::string& line, size_t field_index,
                             const std::string& value) {
    return replace_field_in_line(line, field_index, value);
}

static std::string replace_field(const std::string& input, size_t line_index,
                                 size_t field_index, const std::string& value) {
    if (input.find('\n') == std::string::npos) {
        if (line_index != 0) return input;
        return replace_field_in_line(input, field_index, value);
    }
    size_t line_start = 0;
    size_t current = 0;
    while (current < line_index) {
        const size_t nl = input.find('\n', line_start);
        if (nl == std::string::npos) return input;
        line_start = nl + 1;
        ++current;
    }
    const size_t line_end = input.find('\n', line_start);
    if (line_end == std::string::npos) return input;
    const std::string line = input.substr(line_start, line_end - line_start);
    const std::string rebuilt = replace_field_in_line(line, field_index, value);
    return input.substr(0, line_start) + rebuilt + input.substr(line_end);
}

static LinkSpec make_link(const std::string& src, const std::string& dst, const std::string& path,
                          uint64_t size_bucket, const std::string& contention,
                          uint64_t observed_ns, uint64_t actual_bytes, uint64_t duration_ns,
                          uint64_t queue_ns, uint64_t host_stage, uint64_t in_flight,
                          uint32_t active, bool p2p, bool pinned, uint32_t gen,
                          uint32_t lanes) {
    LinkSpec s;
    s.src = src;
    s.dst = dst;
    s.path = path;
    s.size_bucket = size_bucket;
    s.contention = contention;
    s.observed_ns = observed_ns;
    s.actual_bytes = actual_bytes;
    s.duration_ns = duration_ns;
    s.queue_wait_ns = queue_ns;
    s.host_stage_bytes = host_stage;
    s.in_flight_bytes = in_flight;
    s.active_transfers = active;
    s.p2p_supported = p2p;
    s.pinned_supported = pinned;
    s.negotiated_gen = gen;
    s.negotiated_lanes = lanes;
    return s;
}

static KernelSpec make_kernel(const std::string& device, uint32_t kernel_id, uint32_t operation,
                              const std::string& phase, uint32_t layout, const std::string& quant,
                              uint32_t rows_bucket, uint32_t shape_id, uint64_t observed_ns,
                              uint64_t duration_ns, uint64_t launch_ns, uint64_t workspace_bytes,
                              uint64_t measured_bytes, uint64_t measured_flops,
                              const std::string& occupancy, uint32_t quality_gate_id,
                              bool supported, uint32_t hidden_dim, uint32_t intermediate_dim) {
    KernelSpec k;
    k.device = device;
    k.kernel_id = kernel_id;
    k.operation = operation;
    k.phase = phase;
    k.tensor_layout_id = layout;
    k.quant = quant;
    k.rows_bucket = rows_bucket;
    k.shape_id = shape_id;
    k.observed_ns = observed_ns;
    k.duration_ns = duration_ns;
    k.launch_ns = launch_ns;
    k.workspace_bytes = workspace_bytes;
    k.measured_bytes = measured_bytes;
    k.measured_flops = measured_flops;
    k.occupancy_token = occupancy;
    k.quality_gate_id = quality_gate_id;
    k.supported = supported;
    k.hidden_dim = hidden_dim;
    k.intermediate_dim = intermediate_dim;
    return k;
}

static RowSpec link_row(const LinkSpec& link) {
    RowSpec row;
    row.is_link = true;
    row.link = link;
    return row;
}

static RowSpec kernel_row(const KernelSpec& kernel) {
    RowSpec row;
    row.is_link = false;
    row.kernel = kernel;
    return row;
}

static std::vector<RowSpec> fixture_rows() {
    std::vector<RowSpec> rows;
    uint64_t obs = 1000;
    auto next_obs = [&obs]() {
        const uint64_t value = obs;
        obs += 1000;
        return value;
    };
    const std::string cpu = "CPU-NUMA0";
    const std::string gpu_a = "GPU-aaaa-uuid";
    const std::string gpu_b = "GPU-bbbb-uuid";

    // Link matrix: pinned/pageable/p2p, H2D/D2H/A->B/B->A, sizes
    // 4K/64K/256K/1M/4M/16M/64M + one actual-expert payload, all contention
    // regimes, capability contrasts and explicit host-staged two-leg cases.
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 4096, "isolated", next_obs(), 4096,
                                      1000, 10, 4096, 4096, 1, false, true, 4, 8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 4096, "isolated", next_obs(), 4096,
                                      2000, 30, 4096, 8192, 2, false, true, 4, 8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 65536, "isolated", next_obs(), 65536,
                                      4000, 20, 65536, 65536, 1, false, true, 4, 8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 262144, "concurrent_dma", next_obs(),
                                      262144, 8000, 50, 524288, 524288, 2, false, true, 4, 8)));
    rows.push_back(link_row(make_link(gpu_a, cpu, "pageable", 65536, "isolated", next_obs(), 65536,
                                      5000, 20, 65536, 65536, 1, false, true, 4, 8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pageable", 1048576, "cpu_compute", next_obs(),
                                      1048576, 15000, 200, 1048576, 1048576, 1, false, false, 4,
                                      8)));
    rows.push_back(link_row(make_link(gpu_a, gpu_b, "p2p", 16777216, "isolated", next_obs(),
                                      16777216, 190000, 300, 0, 16777216, 1, true, false, 5,
                                      16)));
    rows.push_back(link_row(make_link(gpu_b, gpu_a, "p2p", 65536, "full_duplex", next_obs(), 65536,
                                      15000, 400, 0, 131072, 2, true, true, 5, 16)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 4194304, "full_duplex", next_obs(),
                                      4194304, 20000, 80, 4194304, 4194304, 2, false, true, 4,
                                      8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 67108864, "concurrent_dma", next_obs(),
                                      67108864, 300000, 100, 67108864, 67108864, 2, false, true,
                                      4, 8)));
    rows.push_back(link_row(make_link(cpu, gpu_a, "pinned", 4194304, "isolated", next_obs(),
                                      1327104, 12000, 40, 1327104, 1327104, 1, false, true, 4,
                                      8)));
    rows.push_back(link_row(make_link(gpu_a, cpu, "pinned", 262144, "isolated", next_obs(),
                                      262144, 7000, 15, 262144, 262144, 1, false, true, 4, 8)));

    // Kernel matrix: phases prefill/decode/verify/draft, all six quant formats,
    // rows buckets 1/4/8/32, layout/shape/device separation, supported true/false,
    // quality_gate_id nonzero/zero, canonical occupancy tokens 0/0.5/1/0.001,
    // measured-zero and non-zero-duration rate rows, repeated key samples.
    const std::string occ_zero = double_token(0.0);
    const std::string occ_half = double_token(0.5);
    const std::string occ_one = double_token(1.0);
    const std::string occ_small = double_token(0.001);
    CHECK(occ_zero == "0");
    CHECK(occ_half == "0.5");
    CHECK(occ_one == "1");
    CHECK(occ_small == "0.001");
    rows.push_back(kernel_row(make_kernel(gpu_a, 101, 201, "decode", 11, "mx_fp4", 4, 0,
                                          next_obs(), 10000, 500, 4194304, 16777216,
                                          1000000000, occ_half, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 101, 201, "decode", 11, "mx_fp4", 4, 0,
                                          next_obs(), 12000, 600, 4194304, 16777216,
                                          1000000000, occ_small, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 101, 201, "decode", 11, "mx_fp4", 4, 0,
                                          next_obs(), 11000, 550, 4194304, 16777216,
                                          1000000000, occ_one, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 101, 201, "decode", 11, "mx_fp4", 8, 0,
                                          next_obs(), 18000, 520, 8388608, 33554432,
                                          2000000000, occ_zero, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 102, 202, "prefill", 12, "nv_fp4", 32, 0,
                                          next_obs(), 300000, 800, 8388608, 33554432,
                                          2000000000, occ_half, 7, true, 1024, 2048)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 102, 203, "verify", 12, "mx_fp8", 1, 0,
                                          next_obs(), 12000, 400, 1048576, 4194304, 500000000,
                                          occ_zero, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 102, 204, "draft", 12, "bf16", 4, 0, next_obs(),
                                          5000, 250, 524288, 2097152, 250000000, occ_small, 7,
                                          true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 103, 205, "decode", 13, "fp16", 4, 0, next_obs(),
                                          8000, 350, 2097152, 8388608, 600000000, occ_one, 7,
                                          true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 103, 206, "decode", 13, "fp32", 4, 0, next_obs(),
                                          9000, 360, 2097152, 8388608, 600000000, occ_half, 7,
                                          true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 101, 201, "decode", 11, "mx_fp4", 4, 7,
                                          next_obs(), 13000, 510, 4194304, 16777216,
                                          1000000000, occ_small, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 105, 207, "decode", 14, "mx_fp4", 4, 0,
                                          next_obs(), 7000, 300, 0, 1048576, 100000000, occ_half,
                                          0, true, 256, 512)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 106, 208, "decode", 14, "mx_fp4", 4, 0,
                                          next_obs(), 6000, 280, 0, 1048576, 100000000, occ_zero,
                                          7, false, 256, 512)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 107, 209, "decode", 15, "mx_fp4", 1, 0,
                                          next_obs(), 0, 0, 0, 0, 0, occ_zero, 7, true, 512,
                                          1024)));
    rows.push_back(kernel_row(make_kernel(gpu_a, 108, 210, "decode", 15, "mx_fp4", 4, 0,
                                          next_obs(), 5000, 200, 4194304, 16777216,
                                          1000000000, occ_small, 7, true, 512, 1024)));
    rows.push_back(kernel_row(make_kernel(gpu_b, 101, 201, "decode", 11, "mx_fp4", 4, 0,
                                          next_obs(), 15000, 510, 4194304, 16777216,
                                          1000000000, occ_half, 7, true, 512, 1024)));
    return rows;
}

static std::string build_input_from_rows(const std::vector<RowSpec>& rows,
                                         uint64_t placement_generation = 42) {
    std::vector<std::string> lines;
    lines.reserve(rows.size());
    for (const RowSpec& row : rows) {
        lines.push_back(row.is_link ? link_line(row.link) : kernel_line(row.kernel));
    }
    const uint64_t count = static_cast<uint64_t>(rows.size());
    const std::string header =
        default_header(count, count, 16, count, placement_generation);
    return make_input(header, lines);
}

static SystemStatsSnapshot reference_snapshot(const std::vector<RowSpec>& rows,
                                              const std::string& topology = kTopo,
                                              const std::string& engine = kEngine) {
    SystemStatsConfig config;
    config.topology_hash = topology;
    config.engine_commit = engine;
    config.link_capacity = rows.size();
    config.kernel_capacity = rows.size();
    config.samples_per_key = 16;
    SystemStatsCollector collector(config);
    for (const RowSpec& row : rows) {
        if (row.is_link) {
            LinkKey key;
            key.src_device_id = row.link.src;
            key.dst_device_id = row.link.dst;
            key.path_kind = row.link.path == "pinned"
                                ? TransferPathKind::pinned
                                : row.link.path == "pageable" ? TransferPathKind::pageable
                                                              : TransferPathKind::p2p;
            key.size_bucket_bytes = row.link.size_bucket;
            key.contention_regime =
                row.link.contention == "isolated"
                    ? ContentionRegime::isolated
                    : row.link.contention == "concurrent_dma"
                          ? ContentionRegime::concurrent_dma
                          : row.link.contention == "full_duplex"
                                ? ContentionRegime::full_duplex
                                : ContentionRegime::cpu_compute;
            LinkSample sample;
            sample.observed_ns = row.link.observed_ns;
            sample.actual_bytes = row.link.actual_bytes;
            sample.duration_ns = row.link.duration_ns;
            sample.queue_wait_ns = row.link.queue_wait_ns;
            sample.host_stage_bytes = row.link.host_stage_bytes;
            sample.in_flight_bytes = row.link.in_flight_bytes;
            sample.active_transfers = row.link.active_transfers;
            sample.capabilities.p2p_supported = row.link.p2p_supported;
            sample.capabilities.pinned_supported = row.link.pinned_supported;
            sample.capabilities.negotiated_gen = row.link.negotiated_gen;
            sample.capabilities.negotiated_lanes = row.link.negotiated_lanes;
            CHECK(collector.record_link(key, sample));
        } else {
            KernelKey key;
            key.device_id = row.kernel.device;
            key.model_id = row.kernel.model;
            key.kernel_id = row.kernel.kernel_id;
            key.operation = row.kernel.operation;
            key.phase = row.kernel.phase == "prefill"
                            ? ExpertPhase::prefill
                            : row.kernel.phase == "decode"
                                  ? ExpertPhase::decode
                                  : row.kernel.phase == "verify" ? ExpertPhase::verify
                                                                : ExpertPhase::draft;
            key.tensor_layout_id = row.kernel.tensor_layout_id;
            key.quant_format = row.kernel.quant == "mx_fp4"
                                   ? QuantFormat::mx_fp4
                                   : row.kernel.quant == "nv_fp4"
                                         ? QuantFormat::nv_fp4
                                         : row.kernel.quant == "mx_fp8"
                                               ? QuantFormat::mx_fp8
                                               : row.kernel.quant == "bf16"
                                                     ? QuantFormat::bf16
                                                     : row.kernel.quant == "fp16"
                                                           ? QuantFormat::fp16
                                                           : QuantFormat::fp32;
            key.rows_bucket = row.kernel.rows_bucket;
            key.shape_id = row.kernel.shape_id;
            KernelSample sample;
            sample.observed_ns = row.kernel.observed_ns;
            sample.duration_ns = row.kernel.duration_ns;
            sample.launch_ns = row.kernel.launch_ns;
            sample.workspace_bytes = row.kernel.workspace_bytes;
            sample.measured_bytes = row.kernel.measured_bytes;
            sample.measured_flops = row.kernel.measured_flops;
            sample.occupancy_ratio_sampled = parse_double_token(row.kernel.occupancy_token);
            sample.quality_gate_id = row.kernel.quality_gate_id;
            sample.supported = row.kernel.supported;
            sample.hidden_dim = row.kernel.hidden_dim;
            sample.intermediate_dim = row.kernel.intermediate_dim;
            CHECK(collector.record_kernel(key, sample));
        }
    }
    return collector.snapshot();
}

static bool same_identity(const SnapshotIdentity& a, const SnapshotIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.run_id == b.run_id;
}

static bool same_link_row(const LinkStats& a, const LinkStats& b) {
    return a.stats_epoch == b.stats_epoch && a.topology_hash == b.topology_hash &&
           a.src_device_id == b.src_device_id && a.dst_device_id == b.dst_device_id &&
           a.path_kind == b.path_kind && a.size_bucket_bytes == b.size_bucket_bytes &&
           a.contention_regime == b.contention_regime &&
           a.p2p_supported == b.p2p_supported &&
           a.pinned_supported == b.pinned_supported &&
           a.negotiated_gen == b.negotiated_gen &&
           a.negotiated_lanes == b.negotiated_lanes &&
           a.measured_bytes == b.measured_bytes && a.sample_count == b.sample_count &&
           a.latency_ns_p50 == b.latency_ns_p50 && a.latency_ns_p95 == b.latency_ns_p95 &&
           a.bandwidth_bytes_per_s_p50 == b.bandwidth_bytes_per_s_p50 &&
           a.bandwidth_bytes_per_s_p10 == b.bandwidth_bytes_per_s_p10 &&
           a.queue_wait_ns_p95 == b.queue_wait_ns_p95 &&
           a.host_stage_bytes == b.host_stage_bytes &&
           a.in_flight_bytes == b.in_flight_bytes &&
           a.active_transfers == b.active_transfers &&
           a.last_sample_ns == b.last_sample_ns && a.valid == b.valid;
}

static bool same_kernel_row(const KernelStats& a, const KernelStats& b) {
    return a.stats_epoch == b.stats_epoch && a.engine_commit == b.engine_commit &&
           a.topology_hash == b.topology_hash && a.device_id == b.device_id &&
           a.model_id == b.model_id && a.kernel_id == b.kernel_id &&
           a.operation == b.operation && a.phase == b.phase &&
           a.tensor_layout_id == b.tensor_layout_id && a.quant_format == b.quant_format &&
           a.rows_bucket == b.rows_bucket && a.shape_id == b.shape_id &&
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

static void compare_import_to_reference(const SystemStatsSnapshot& reference,
                                        const SystemSnapshotImport& imported,
                                        const SnapshotIdentity& identity,
                                        uint64_t placement_generation) {
    CHECK(imported.generation == reference.generation);
    CHECK(imported.generation == 1);
    CHECK(imported.stats_epoch == reference.stats_epoch);
    CHECK(imported.stats_epoch == 0);
    CHECK(imported.overflow_count == reference.overflow_count);
    CHECK(imported.overflow_count == 0);
    CHECK(imported.placement_generation == placement_generation);
    CHECK(same_identity(imported.identity, identity));
    CHECK(imported.topology_hash == reference.topology_hash);
    CHECK(imported.engine_commit == reference.engine_commit);
    CHECK(imported.links.size() == reference.links.size());
    CHECK(imported.kernels.size() == reference.kernels.size());
    for (const LinkStats& wanted : reference.links) {
        bool found = false;
        for (const LinkStats& got : imported.links) {
            if (got.src_device_id != wanted.src_device_id ||
                got.dst_device_id != wanted.dst_device_id ||
                got.path_kind != wanted.path_kind ||
                got.size_bucket_bytes != wanted.size_bucket_bytes ||
                got.contention_regime != wanted.contention_regime)
                continue;
            found = true;
            CHECK(same_link_row(wanted, got));
            break;
        }
        CHECK(found);
    }
    for (const KernelStats& wanted : reference.kernels) {
        bool found = false;
        for (const KernelStats& got : imported.kernels) {
            if (got.device_id != wanted.device_id || got.model_id != wanted.model_id ||
                got.kernel_id != wanted.kernel_id || got.operation != wanted.operation ||
                got.phase != wanted.phase ||
                got.tensor_layout_id != wanted.tensor_layout_id ||
                got.quant_format != wanted.quant_format ||
                got.rows_bucket != wanted.rows_bucket || got.shape_id != wanted.shape_id)
                continue;
            found = true;
            CHECK(same_kernel_row(wanted, got));
            break;
        }
        CHECK(found);
    }
}

static bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

static bool write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(out);
}

static std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static std::string shell_quote(const std::string& text) {
    std::string out = "'";
    for (const char c : text) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

struct RunResult {
    int rc = -1;
    std::string out;
    std::string err;
};

static RunResult run_cli(const std::string& cli, const std::vector<std::string>& args,
                         const fs::path& dir, int& seq) {
    const fs::path out_path = dir / ("stdout-" + std::to_string(seq) + ".txt");
    const fs::path err_path = dir / ("stderr-" + std::to_string(seq) + ".txt");
    ++seq;
    std::string cmd = shell_quote(cli);
    for (const std::string& arg : args) cmd += " " + shell_quote(arg);
    cmd += " >" + shell_quote(out_path.string()) + " 2>" + shell_quote(err_path.string());
    const int status = std::system(cmd.c_str());
    RunResult result;
#ifdef _WIN32
    result.rc = status;
#else
    result.rc = (status != -1 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
#endif
    result.out = read_text(out_path);
    result.err = read_text(err_path);
    std::error_code ec;
    fs::remove(out_path, ec);
    fs::remove(err_path, ec);
    return result;
}

static void expect_fail(const RunResult& r, int expected_rc, const char* label) {
    if (r.rc != expected_rc || !r.out.empty() || r.err.empty()) {
        std::fprintf(stderr, "FAIL %s: rc=%d expected=%d stdout=%zu stderr=%zu\n", label,
                     r.rc, expected_rc, r.out.size(), r.err.size());
        ++g_fail;
    }
}

static std::vector<std::string> cli_args(const fs::path& input_path, size_t max_input_bytes,
                                         size_t max_output_bytes, size_t max_rows,
                                         size_t max_string_bytes) {
    return {"--input", input_path.string(),
            "--max-input-bytes", std::to_string(max_input_bytes),
            "--max-output-bytes", std::to_string(max_output_bytes),
            "--max-rows", std::to_string(max_rows),
            "--max-string-bytes", std::to_string(max_string_bytes)};
}

static bool replace_option(std::vector<std::string>& args, const std::string& key,
                           const std::string& value) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key) {
            args[i + 1] = value;
            return true;
        }
    }
    return false;
}

static bool remove_option(std::vector<std::string>& args, const std::string& key) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key) {
            args.erase(args.begin() + static_cast<std::ptrdiff_t>(i),
                       args.begin() + static_cast<std::ptrdiff_t>(i + 2));
            return true;
        }
    }
    return false;
}

static Cbo03CalibrationLimits generous_limits(const std::string& input,
                                              size_t max_rows = 64,
                                              size_t max_string_bytes = 64) {
    return Cbo03CalibrationLimits{input.size(), size_t{1} << 20, max_rows, max_string_bytes};
}

static void expect_lib_fail(const std::string& input, const Cbo03CalibrationLimits& limits,
                            const char* label) {
    std::string out = "stale-output";
    std::string err;
    const bool ok = build_cbo03_dry_calibration_csv(input, limits, out, err);
    if (ok || !out.empty() || err.empty()) {
        std::fprintf(stderr, "FAIL lib expected failure %s: ok=%d out=%zu err=%zu\n", label,
                     static_cast<int>(ok), out.size(), err.size());
        ++g_fail;
        return;
    }
    if (contains(err, kModel) || contains(err, kPack) || contains(err, kEngine) ||
        contains(err, kTopo) || contains(err, kRun) || contains(err, "GPU-aaaa-uuid") ||
        contains(err, "SECRETTOKEN")) {
        std::fprintf(stderr, "FAIL lib token leaked in error %s: %s\n", label, err.c_str());
        ++g_fail;
    }
}

static void test_positive_fixture(const fs::path& dir, int& seq) {
    const std::vector<RowSpec> rows = fixture_rows();
    const std::string input = build_input_from_rows(rows);
    const SystemStatsSnapshot reference = reference_snapshot(rows);
    CHECK(reference.links.size() == 11);
    CHECK(reference.kernels.size() == 13);
    CHECK(reference.generation == 1);
    CHECK(reference.stats_epoch == 0);
    CHECK(reference.overflow_count == 0);

    const Cbo03CalibrationLimits limits{input.size(), size_t{1} << 20, rows.size(), 64};
    std::string out1;
    std::string err;
    REQUIRE(build_cbo03_dry_calibration_csv(input, limits, out1, err));
    CHECK(err.empty());
    CHECK(!out1.empty());
    CHECK(out1.size() <= limits.max_output_bytes);
    CHECK(out1.back() == '\n');
    CHECK(out1.size() >= 2 && out1[out1.size() - 2] != '\n');
    CHECK(out1.find("\n\n") == std::string::npos);
    CHECK(out1.rfind("cbo-stats-snapshot-csv-v1,system,1,0,42,0,", 0) == 0);

    const SnapshotIdentity identity{kModel, kPack, kEngine, kTopo, kRun};
    const SnapshotCodecConfig codec{limits.max_output_bytes, limits.max_rows,
                                    limits.max_string_bytes};
    SnapshotExpectation expected{identity, 0, 42};
    SystemSnapshotImport imported;
    std::string codec_err;
    REQUIRE(import_system_snapshot_csv(out1, expected, codec, imported, codec_err));
    compare_import_to_reference(reference, imported, identity, 42);
    CHECK(imported.links.size() == 11);
    CHECK(imported.kernels.size() == 13);

    // Determinism and exact output contract.
    std::string out2;
    REQUIRE(build_cbo03_dry_calibration_csv(input, limits, out2, err));
    CHECK(err.empty());
    CHECK(out2 == out1);

    // Unknown keys remain absent; zero-measured kernel row remains valid.
    SystemStatsSnapshot imported_snapshot(imported.generation, imported.stats_epoch,
                                          imported.overflow_count, imported.topology_hash,
                                          imported.engine_commit, std::move(imported.links),
                                          std::move(imported.kernels));
    LinkKey missing_link;
    missing_link.src_device_id = "CPU-NUMA0";
    missing_link.dst_device_id = "GPU-aaaa-uuid";
    missing_link.path_kind = TransferPathKind::pinned;
    missing_link.size_bucket_bytes = 12345;
    missing_link.contention_regime = ContentionRegime::isolated;
    CHECK(find_link(imported_snapshot, missing_link) == nullptr);
    KernelKey missing_kernel;
    missing_kernel.device_id = "GPU-aaaa-uuid";
    missing_kernel.model_id = kModel;
    missing_kernel.kernel_id = 999;
    missing_kernel.operation = 201;
    missing_kernel.phase = ExpertPhase::decode;
    missing_kernel.tensor_layout_id = 11;
    missing_kernel.quant_format = QuantFormat::mx_fp4;
    missing_kernel.rows_bucket = 4;
    CHECK(find_kernel(imported_snapshot, missing_kernel) == nullptr);
    KernelKey zero_kernel = missing_kernel;
    zero_kernel.kernel_id = 107;
    zero_kernel.operation = 209;
    zero_kernel.tensor_layout_id = 15;
    zero_kernel.rows_bucket = 1;
    const KernelStats* zero_row = find_kernel(imported_snapshot, zero_kernel);
    REQUIRE(zero_row != nullptr);
    CHECK(zero_row->valid);
    CHECK(zero_row->sample_count == 1);
    CHECK(zero_row->time_ns_p50 == 0);
    CHECK(zero_row->time_ns_p95 == 0);
    CHECK(zero_row->bandwidth_bytes_per_s == 0);
    CHECK(zero_row->measured_flops_per_s == 0);
    CHECK(zero_row->occupancy_ratio_sampled == 0);

    // Exact output/input limits pass; one-under output fails closed.
    Cbo03CalibrationLimits exact_input_limits = limits;
    exact_input_limits.max_input_bytes = input.size();
    std::string exact_out;
    REQUIRE(build_cbo03_dry_calibration_csv(input, exact_input_limits, exact_out, err));
    CHECK(exact_out == out1);
    Cbo03CalibrationLimits exact_output_limits = limits;
    exact_output_limits.max_output_bytes = out1.size();
    std::string exact_out2;
    REQUIRE(build_cbo03_dry_calibration_csv(input, exact_output_limits, exact_out2, err));
    CHECK(exact_out2 == out1);
    Cbo03CalibrationLimits one_under_output = limits;
    one_under_output.max_output_bytes = out1.size() - 1;
    expect_lib_fail(input, one_under_output, "output_one_under");
    Cbo03CalibrationLimits one_under_input = limits;
    one_under_input.max_input_bytes = input.size() - 1;
    expect_lib_fail(input, one_under_input, "input_one_under");
    Cbo03CalibrationLimits one_under_rows = limits;
    one_under_rows.max_rows = rows.size() - 1;
    expect_lib_fail(input, one_under_rows, "rows_one_under");
    Cbo03CalibrationLimits one_under_string = limits;
    one_under_string.max_string_bytes = 5;
    expect_lib_fail(input, one_under_string, "string_one_under");

    (void)dir;
    (void)seq;
}

static void test_cli_positive_and_limits(const std::string& cli, const fs::path& dir, int& seq,
                                         const std::string& input, const std::string& expected,
                                         size_t max_rows) {
    const fs::path input_path = dir / "positive.csv";
    REQUIRE(write_text(input_path, input));
    const std::vector<std::string> base =
        cli_args(input_path, input.size(), expected.size(), max_rows, 64);
    const RunResult ok1 = run_cli(cli, base, dir, seq);
    CHECK(ok1.rc == 0);
    CHECK(ok1.err.empty());
    CHECK(ok1.out == expected);
    CHECK(ok1.out.back() == '\n');
    CHECK(ok1.out.size() >= 2 && ok1.out[ok1.out.size() - 2] != '\n');
    const RunResult ok2 = run_cli(cli, base, dir, seq);
    CHECK(ok2.rc == 0 && ok2.err.empty() && ok2.out == ok1.out);

    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-output-bytes", std::to_string(expected.size() - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "cli_output_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(input.size() - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "cli_input_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-rows", std::to_string(max_rows - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "cli_rows_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-string-bytes", "5"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "cli_string_one_under");
    }
}

static void test_empty_snapshot(const std::string& cli, const fs::path& dir, int& seq) {
    const std::string header = default_header(1, 1, 1, 0, 7);
    const std::string input = header + "\n";
    const Cbo03CalibrationLimits limits = generous_limits(input, 5, 64);
    std::string out;
    std::string err;
    REQUIRE(build_cbo03_dry_calibration_csv(input, limits, out, err));
    CHECK(err.empty());
    CHECK(out.back() == '\n');
    CHECK(out.size() >= 2 && out[out.size() - 2] != '\n');
    CHECK(out.find("\n\n") == std::string::npos);
    const SnapshotIdentity identity{kModel, kPack, kEngine, kTopo, kRun};
    const SnapshotCodecConfig codec{limits.max_output_bytes, limits.max_rows,
                                    limits.max_string_bytes};
    SystemSnapshotImport imported;
    std::string codec_err;
    REQUIRE(import_system_snapshot_csv(out, SnapshotExpectation{identity, 0, 7}, codec, imported,
                                       codec_err));
    CHECK(imported.generation == 1);
    CHECK(imported.stats_epoch == 0);
    CHECK(imported.overflow_count == 0);
    CHECK(imported.placement_generation == 7);
    CHECK(imported.links.empty());
    CHECK(imported.kernels.empty());

    const fs::path input_path = dir / "empty.csv";
    REQUIRE(write_text(input_path, input));
    const RunResult r =
        run_cli(cli, cli_args(input_path, input.size(), out.size(), 5, 64), dir, seq);
    CHECK(r.rc == 0);
    CHECK(r.err.empty());
    CHECK(r.out == out);

    auto fail_empty = [](const std::string& bad_input, const char* label) {
        expect_lib_fail(bad_input, generous_limits(bad_input, 5, 64), label);
    };
    fail_empty(make_input(default_header(2, 1, 1, 0), {}), "empty_capacity_gt_one");
    fail_empty(make_input(default_header(0, 1, 1, 0), {}), "empty_zero_capacity");
    fail_empty(make_input(default_header(1, 1, 1, 0), {base_link_line()}),
               "empty_with_extra_row");
    fail_empty(make_input(default_header(1, 1, 1, 1), {}), "declared_one_actual_zero");
}

static void test_library_negatives() {
    const std::string header = default_header(1, 1, 1, 1);
    const std::string link = base_link_line();
    const std::string kernel = base_kernel_line();
    const std::string one_link = make_input(header, {link});
    const std::string one_kernel = make_input(header, {kernel});
    const Cbo03CalibrationLimits base_limits = generous_limits(one_link, 10, 64);
    const Cbo03CalibrationLimits kernel_limits = generous_limits(one_kernel, 10, 64);

    // Limits zero and direct input bound.
    for (int field = 0; field < 4; ++field) {
        Cbo03CalibrationLimits limits = base_limits;
        if (field == 0) limits.max_input_bytes = 0;
        if (field == 1) limits.max_output_bytes = 0;
        if (field == 2) limits.max_rows = 0;
        if (field == 3) limits.max_string_bytes = 0;
        expect_lib_fail(one_link, limits, "zero_limit");
    }
    {
        Cbo03CalibrationLimits limits = base_limits;
        limits.max_input_bytes = one_link.size() - 1;
        expect_lib_fail(one_link, limits, "input_too_large");
    }

    // Schema/header structure/token/privacy.
    expect_lib_fail(make_input(replace_field(header, 0, 0, "bad-schema"), {link}), base_limits,
                    "wrong_schema");
    expect_lib_fail(make_input(header + ",x", {link}), base_limits, "header_extra_field");
    expect_lib_fail(make_input(header.substr(0, header.size() - 2), {link}), base_limits,
                    "header_missing_field");
    expect_lib_fail(make_input(replace_field(header, 0, 1, "bad/token"), {link}), base_limits,
                    "header_unsafe_slash");
    expect_lib_fail(make_input(replace_field(header, 0, 1, "bad token"), {link}), base_limits,
                    "header_unsafe_space");
    expect_lib_fail(make_input(replace_field(header, 0, 1, "\"bad\""), {link}), base_limits,
                    "header_quote");
    expect_lib_fail(make_input(replace_field(header, 0, 2, "bad/token"), {link}), base_limits,
                    "header_pack_unsafe");
    expect_lib_fail(make_input(replace_field(header, 0, 3, "bad/token"), {link}), base_limits,
                    "header_engine_unsafe");
    expect_lib_fail(make_input(replace_field(header, 0, 4, "bad/token"), {link}), base_limits,
                    "header_topo_unsafe");
    expect_lib_fail(make_input(replace_field(header, 0, 5, "bad/token"), {link}), base_limits,
                    "header_run_unsafe");
    expect_lib_fail(make_input(header, {row_field(link, 1, "bad/token")}), base_limits,
                    "link_src_unsafe");
    expect_lib_fail(make_input(header, {row_field(link, 2, "bad/token")}), base_limits,
                    "link_dst_unsafe");
    expect_lib_fail(make_input(header, {row_field(kernel, 1, "bad/token")}),
                    kernel_limits, "kernel_device_unsafe");
    expect_lib_fail(make_input(header, {row_field(kernel, 2, "other-model")}),
                    kernel_limits, "kernel_model_mismatch");
    expect_lib_fail(make_input(header, {row_field(kernel, 2, "bad/token")}),
                    kernel_limits, "kernel_model_unsafe");
    {
        Cbo03CalibrationLimits limits = base_limits;
        limits.max_string_bytes = 5;
        expect_lib_fail(one_link, limits, "token_oversize");
    }

    // Framing/CSV grammar.
    expect_lib_fail("", base_limits, "empty_input");
    expect_lib_fail(one_link.substr(0, one_link.size() - 1), base_limits, "missing_final_lf");
    {
        std::string crlf;
        for (const char ch : one_link) {
            if (ch == '\n') crlf.push_back('\r');
            crlf.push_back(ch);
        }
        expect_lib_fail(crlf, base_limits, "crlf");
    }
    expect_lib_fail(one_link + "\n", base_limits, "extra_blank_line");
    expect_lib_fail(make_input(header, {"", link}), base_limits, "blank_middle_line");
    expect_lib_fail(make_input(header, {row_field(link, 1, "\"CPU-NUMA0\"")}),
                    base_limits, "quoted_field");
    {
        std::string control = one_link;
        control[header.size() + 3] = '\x01';
        expect_lib_fail(control, base_limits, "control_char");
    }
    expect_lib_fail(make_input(header, {link + ",x"}), base_limits, "link_extra_field");
    expect_lib_fail(make_input(header, {link.substr(0, link.rfind(','))}), base_limits,
                    "link_missing_field");
    expect_lib_fail(make_input(header, {kernel + ",x"}), kernel_limits, "kernel_extra_field");
    expect_lib_fail(make_input(header, {kernel.substr(0, kernel.rfind(','))}), kernel_limits,
                    "kernel_missing_field");
    expect_lib_fail(make_input(header, {"X," + link.substr(2)}), base_limits, "unknown_row_type");

    // Header canonical integers and capacities.
    for (const char* bad : {"+1", "-1", "01", "00", "", "18446744073709551616"}) {
        expect_lib_fail(make_input(replace_field(header, 0, 6, bad), {link}), base_limits,
                        "placement_bad_int");
        expect_lib_fail(make_input(replace_field(header, 0, 7, bad), {link}), base_limits,
                        "link_capacity_bad_int");
        expect_lib_fail(make_input(replace_field(header, 0, 8, bad), {link}), base_limits,
                        "kernel_capacity_bad_int");
        expect_lib_fail(make_input(replace_field(header, 0, 9, bad), {link}), base_limits,
                        "samples_per_key_bad_int");
        expect_lib_fail(make_input(replace_field(header, 0, 10, bad), {link}), base_limits,
                        "sample_rows_bad_int");
    }
    expect_lib_fail(make_input(replace_field(header, 0, 7, "0"), {link}), base_limits,
                    "link_capacity_zero");
    expect_lib_fail(make_input(replace_field(header, 0, 8, "0"), {link}), base_limits,
                    "kernel_capacity_zero");
    expect_lib_fail(make_input(replace_field(header, 0, 9, "0"), {link}), base_limits,
                    "samples_per_key_zero");
    expect_lib_fail(make_input(replace_field(header, 0, 7, "2"), {link}), base_limits,
                    "link_capacity_gt_sample_rows");
    expect_lib_fail(make_input(replace_field(header, 0, 0, kSchema), {link}),
                    Cbo03CalibrationLimits{one_link.size(), 1 << 20, 0, 64},
                    "max_rows_zero");
    {
        Cbo03CalibrationLimits limits = base_limits;
        limits.max_rows = 2;
        expect_lib_fail(make_input(replace_field(header, 0, 10, "3"), {link}), limits,
                        "sample_rows_gt_max_rows");
    }
    expect_lib_fail(make_input(replace_field(header, 0, 10, "2"), {link}), base_limits,
                    "row_count_mismatch_declared_two");

    // Link canonical grammar and collector validation.
    for (const char* bad : {"+1", "-1", "01", "00", "", "18446744073709551616"}) {
        expect_lib_fail(make_input(header, {row_field(link, 4, bad)}), base_limits,
                        "link_size_bucket_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 6, bad)}), base_limits,
                        "link_observed_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 7, bad)}), base_limits,
                        "link_actual_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 8, bad)}), base_limits,
                        "link_duration_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 9, bad)}), base_limits,
                        "link_queue_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 10, bad)}), base_limits,
                        "link_host_stage_bad_int");
        expect_lib_fail(make_input(header, {row_field(link, 11, bad)}), base_limits,
                        "link_in_flight_bad_int");
    }
    expect_lib_fail(make_input(header, {row_field(link, 4, "0")}), base_limits,
                    "link_size_bucket_zero");
    expect_lib_fail(make_input(header, {row_field(link, 7, "0")}), base_limits,
                    "link_actual_zero");
    expect_lib_fail(make_input(header, {row_field(link, 7, "4097")}), base_limits,
                    "link_actual_gt_bucket");
    expect_lib_fail(make_input(header, {row_field(link, 2, "CPU-NUMA0")}), base_limits,
                    "link_same_src_dst");
    expect_lib_fail(make_input(header, {row_field(link, 12, "4294967296")}), base_limits,
                    "link_active_u32_overflow");
    expect_lib_fail(make_input(header, {row_field(link, 15, "4294967296")}), base_limits,
                    "link_gen_u32_overflow");
    expect_lib_fail(make_input(header, {row_field(link, 16, "4294967296")}), base_limits,
                    "link_lanes_u32_overflow");
    expect_lib_fail(make_input(header, {row_field(link, 13, "2")}), base_limits,
                    "link_bool_invalid");
    expect_lib_fail(make_input(header, {row_field(link, 13, "true")}), base_limits,
                    "link_bool_true");
    expect_lib_fail(make_input(header, {row_field(link, 3, "badpath")}), base_limits,
                    "link_path_enum");
    expect_lib_fail(make_input(header, {row_field(link, 5, "badcont")}), base_limits,
                    "link_contention_enum");

    // Kernel canonical grammar, occupancy, and collector validation.
    for (const char* bad : {"+1", "-1", "01", "00", "", "18446744073709551616"}) {
        expect_lib_fail(make_input(header, {row_field(kernel, 10, bad)}), kernel_limits,
                        "kernel_observed_bad_int");
        expect_lib_fail(make_input(header, {row_field(kernel, 11, bad)}), kernel_limits,
                        "kernel_duration_bad_int");
        expect_lib_fail(make_input(header, {row_field(kernel, 13, bad)}), kernel_limits,
                        "kernel_workspace_bad_int");
        expect_lib_fail(make_input(header, {row_field(kernel, 14, bad)}), kernel_limits,
                        "kernel_bytes_bad_int");
    }
    for (const char* bad : {"+1", "-1", "01", "00", "", "4294967296"}) {
        expect_lib_fail(make_input(header, {row_field(kernel, 3, bad)}), kernel_limits,
                        "kernel_id_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 4, bad)}), kernel_limits,
                        "kernel_op_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 6, bad)}), kernel_limits,
                        "kernel_layout_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 8, bad)}), kernel_limits,
                        "kernel_rows_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 9, bad)}), kernel_limits,
                        "kernel_shape_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 17, bad)}), kernel_limits,
                        "kernel_quality_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 19, bad)}), kernel_limits,
                        "kernel_hidden_bad");
        expect_lib_fail(make_input(header, {row_field(kernel, 20, bad)}), kernel_limits,
                        "kernel_inter_bad");
    }
    expect_lib_fail(make_input(header, {row_field(kernel, 3, "0")}), kernel_limits,
                    "kernel_id_zero");
    expect_lib_fail(make_input(header, {row_field(kernel, 4, "0")}), kernel_limits,
                    "kernel_op_zero");
    expect_lib_fail(make_input(header, {row_field(kernel, 6, "0")}), kernel_limits,
                    "kernel_layout_zero");
    expect_lib_fail(make_input(header, {row_field(kernel, 8, "0")}), kernel_limits,
                    "kernel_rows_zero");
    expect_lib_fail(make_input(header, {row_field(kernel, 5, "badphase")}), kernel_limits,
                    "kernel_phase_enum");
    expect_lib_fail(make_input(header, {row_field(kernel, 7, "badquant")}), kernel_limits,
                    "kernel_quant_enum");
    expect_lib_fail(make_input(header, {row_field(kernel, 18, "2")}), kernel_limits,
                    "kernel_bool_invalid");
    for (const char* bad : {"-0.0", "+0.0", "0.50", "1e+01", "1e-3", "nan", "inf",
                                 "1.0001", "-1", "0.0", ".5", "1.0", "00"}) {
        expect_lib_fail(make_input(header, {row_field(kernel, 16, bad)}), kernel_limits,
                        "kernel_occupancy_invalid");
    }

    // Capability/fixed-attribute mismatches and capacity/sample overflow.
    {
        const std::string h2 = default_header(2, 2, 2, 2);
        const std::string l2 = row_field(link, 13, "1");
        expect_lib_fail(make_input(h2, {link, l2}), generous_limits(make_input(h2, {link}), 10, 64),
                        "link_caps_mismatch");
        const std::string k2 = row_field(kernel, 13, "8388608");
        expect_lib_fail(make_input(h2, {kernel, k2}),
                        generous_limits(make_input(h2, {kernel}), 10, 64),
                        "kernel_workspace_mismatch");
        expect_lib_fail(make_input(h2, {kernel, row_field(kernel, 17, "8")}),
                        generous_limits(make_input(h2, {kernel}), 10, 64),
                        "kernel_quality_mismatch");
        expect_lib_fail(make_input(h2, {kernel, row_field(kernel, 18, "0")}),
                        generous_limits(make_input(h2, {kernel}), 10, 64),
                        "kernel_supported_mismatch");
        expect_lib_fail(make_input(h2, {kernel, row_field(kernel, 19, "1024")}),
                        generous_limits(make_input(h2, {kernel}), 10, 64),
                        "kernel_hidden_mismatch");
        expect_lib_fail(make_input(h2, {kernel, row_field(kernel, 20, "2048")}),
                        generous_limits(make_input(h2, {kernel}), 10, 64),
                        "kernel_inter_mismatch");
    }
    {
        const std::string h2 = default_header(1, 2, 2, 2);
        const std::string link2 = row_field(link, 4, "8192");
        expect_lib_fail(make_input(h2, {link, link2}),
                        generous_limits(make_input(h2, {link}), 10, 64),
                        "link_capacity_overflow");
        const std::string h2k = default_header(2, 1, 2, 2);
        const std::string kernel2 = row_field(kernel, 3, "102");
        expect_lib_fail(make_input(h2k, {kernel, kernel2}),
                        generous_limits(make_input(h2k, {kernel}), 10, 64),
                        "kernel_capacity_overflow");
        const std::string h2s = default_header(2, 2, 1, 2);
        expect_lib_fail(make_input(h2s, {link, link}),
                        generous_limits(make_input(h2s, {link}), 10, 64),
                        "samples_per_key_overflow");
    }
    {
        const std::string max_text = std::to_string(std::numeric_limits<uint64_t>::max());
        const std::string h2 = default_header(2, 2, 2, 2);
        std::string input = make_input(h2, {link, link});
        input = replace_field(input, 1, 4, max_text);
        input = replace_field(input, 2, 4, max_text);
        input = replace_field(input, 1, 7, max_text);
        input = replace_field(input, 2, 7, max_text);
        expect_lib_fail(input, generous_limits(input, 10, 64), "accumulator_overflow");
    }

    // Backwards clock across link and kernel rows.
    {
        const std::string h2 = default_header(2, 2, 2, 2);
        const std::string late_link = row_field(link, 6, "2000");
        const std::string early_kernel = row_field(kernel, 10, "1000");
        expect_lib_fail(make_input(h2, {late_link, early_kernel}),
                        generous_limits(make_input(h2, {late_link}), 10, 64),
                        "backwards_clock_across_types");
        expect_lib_fail(make_input(h2, {late_link, row_field(link, 6, "1000")}),
                        generous_limits(make_input(h2, {late_link}), 10, 64),
                        "backwards_clock_links");
    }

    // Token-free failure with a distinctive model identity token.
    {
        const std::string secret_header = header_line(
            kSchema, "SECRETTOKEN", kPack, kEngine, kTopo, kRun, 42, 1, 1, 1, 1);
        std::string secret_kernel = row_field(kernel, 2, "SECRETTOKEN");
        secret_kernel = row_field(secret_kernel, 16, "bad");
        expect_lib_fail(make_input(secret_header, {secret_kernel}),
                        generous_limits(make_input(secret_header, {secret_kernel}), 10, 64),
                        "token_free_secret");
    }
}

static void test_cli_options(const std::string& cli, const fs::path& dir, int& seq) {
    const std::string input = make_input(default_header(1, 1, 1, 1), {base_link_line()});
    const fs::path input_path = dir / "cli-options.csv";
    REQUIRE(write_text(input_path, input));
    const std::vector<std::string> base = cli_args(input_path, input.size(), size_t{1} << 20, 10, 64);

    {
        const RunResult r = run_cli(cli, {"--help"}, dir, seq);
        CHECK(r.rc == 0);
        CHECK(r.err.empty());
        CHECK(contains(r.out, "cbo03-calibration-samples-csv-v1"));
    }
    {
        const RunResult r = run_cli(cli, {"-h"}, dir, seq);
        CHECK(r.rc == 0 && r.err.empty() && !r.out.empty());
    }
    expect_fail(run_cli(cli, {"--help", "--max-rows", "1"}, dir, seq), 2, "help_with_extra");
    expect_fail(run_cli(cli, {}, dir, seq), 2, "no_args");
    for (const char* key : {"--input", "--max-input-bytes", "--max-output-bytes",
                                 "--max-rows", "--max-string-bytes"}) {
        auto args = base;
        REQUIRE(remove_option(args, key));
        expect_fail(run_cli(cli, args, dir, seq), 2, "missing_option");
    }
    {
        auto args = base;
        args.push_back("--bogus");
        args.push_back("1");
        expect_fail(run_cli(cli, args, dir, seq), 2, "unknown_option");
    }
    {
        auto args = base;
        args.insert(args.begin(), input_path.string());
        expect_fail(run_cli(cli, args, dir, seq), 2, "positional_argument");
    }
    for (const char* key : {"--max-input-bytes", "--max-output-bytes", "--max-rows",
                                 "--max-string-bytes"}) {
        for (const char* bad : {"0", "abc", "+1", "-1", "01", "18446744073709551616"}) {
            auto args = base;
            REQUIRE(replace_option(args, key, bad));
            expect_fail(run_cli(cli, args, dir, seq), 2, "malformed_or_zero_limit");
        }
        auto args = base;
        args.push_back(key);
        args.push_back("1");
        expect_fail(run_cli(cli, args, dir, seq), 2, "duplicate_option");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--input", (dir / "does-not-exist.csv").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_input_file");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--input", dir.string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "directory_input");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(input.size() - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "file_exceeds_max_input");
    }
    {
        const fs::path bad_path = dir / "bad.csv";
        REQUIRE(write_text(bad_path, "bad\n"));
        auto args = base;
        REQUIRE(replace_option(args, "--input", bad_path.string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "invalid_content");
    }
    {
        const std::string secret_header = header_line(
            kSchema, "SECRETTOKEN", kPack, kEngine, kTopo, kRun, 42, 1, 1, 1, 1);
        std::string secret_kernel = row_field(base_kernel_line(), 2, "SECRETTOKEN");
        secret_kernel = row_field(secret_kernel, 16, "bad");
        const std::string secret_input = make_input(secret_header, {secret_kernel});
        const fs::path secret_path = dir / "secret.csv";
        REQUIRE(write_text(secret_path, secret_input));
        const RunResult r = run_cli(
            cli, cli_args(secret_path, secret_input.size(), size_t{1} << 20, 10, 64), dir, seq);
        expect_fail(r, 1, "cli_token_free_secret");
        CHECK(!contains(r.err, "SECRETTOKEN"));
    }
}

int main(int argc, char** argv) {
    std::string cli;
    if (argc >= 2) {
        cli = argv[1];
    } else {
        cli = (fs::path(argv[0]).parent_path() / "cbo03_dry_calibration_cli").string();
    }
    if (!fs::exists(cli)) {
        std::fprintf(stderr, "FAIL cli binary not found: %s\n", cli.c_str());
        return 1;
    }
    const fs::path dir =
        fs::path(BASALT_TEST_TMPDIR) /
        ("cbo03_dry_calibration_cli_test_" +
         std::to_string(static_cast<unsigned long long>(
             std::chrono::steady_clock::now().time_since_epoch().count())));
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "FAIL temp dir: %s\n", ec.message().c_str());
        return 1;
    }

    const std::vector<RowSpec> rows = fixture_rows();
    const std::string input = build_input_from_rows(rows);
    const Cbo03CalibrationLimits limits{input.size(), size_t{1} << 20, rows.size(), 64};
    std::string expected;
    std::string err;
    if (!build_cbo03_dry_calibration_csv(input, limits, expected, err)) {
        std::fprintf(stderr, "FAIL fixture build failed: %s\n", err.c_str());
        return 1;
    }

    int seq = 0;
    test_positive_fixture(dir, seq);
    test_cli_positive_and_limits(cli, dir, seq, input, expected, rows.size());
    test_empty_snapshot(cli, dir, seq);
    test_library_negatives();
    test_cli_options(cli, dir, seq);

    fs::remove_all(dir, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL cbo03 dry calibration tests: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("OK cbo03 dry calibration tests passed\n");
    return 0;
}
