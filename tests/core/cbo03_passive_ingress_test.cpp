// tests/core/cbo03_passive_ingress_test.cpp - exact host-only checks for the
// dry-only CBO-03 passive ingress ring/records (no CUDA/engine hook).
#include "basalt/core/cbo03_passive_ingress.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

using namespace basalt::core;

static_assert(std::is_trivially_copyable<Cbo03IngressToken>::value,
              "ingress token must be trivially copyable");
static_assert(std::is_trivially_copyable<Cbo03LinkRecord>::value,
              "link record must be trivially copyable");
static_assert(std::is_trivially_copyable<Cbo03KernelRecord>::value,
              "kernel record must be trivially copyable");

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)
#define REQUIRE(c)                                                              \
    do {                                                                        \
        const bool require_ok = static_cast<bool>(c);                           \
        if (!require_ok) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++g_fail;                                                           \
            return;                                                             \
        }                                                                       \
    } while (0)

static bool close_rel(double got, double want, double rel = 1e-9) {
    const double scale = std::abs(want) > 1.0 ? std::abs(want) : 1.0;
    return std::abs(got - want) <= rel * scale;
}

static Cbo03IngressToken make_token(const char* text) {
    Cbo03IngressToken token;
    const size_t length = std::strlen(text);
    const size_t copy = length < kCbo03IngressTokenBytes ? length : kCbo03IngressTokenBytes - 1;
    std::memcpy(token.bytes, text, copy);
    token.bytes[copy] = '\0';
    return token;
}

static SystemStatsConfig make_config(size_t link_capacity = 8, size_t kernel_capacity = 8,
                                     size_t samples_per_key = 16) {
    SystemStatsConfig config;
    config.topology_hash = "topo-synth-1";
    config.engine_commit = "engine-synth-1";
    config.link_capacity = link_capacity;
    config.kernel_capacity = kernel_capacity;
    config.samples_per_key = samples_per_key;
    return config;
}

static Cbo03PassiveIngress make_ingress(size_t link_capacity = 8, size_t kernel_capacity = 8) {
    Cbo03PassiveIngressConfig config;
    config.link_capacity = link_capacity;
    config.kernel_capacity = kernel_capacity;
    return Cbo03PassiveIngress(config);
}

static Cbo03LinkRecord base_link_record(uint64_t observed_ns = 1000) {
    Cbo03LinkRecord record;
    record.src_device_id = make_token("CPU-NUMA0");
    record.dst_device_id = make_token("GPU-aaaa-uuid");
    record.path_kind = TransferPathKind::pinned;
    record.size_bucket_bytes = 65536;
    record.contention_regime = ContentionRegime::isolated;
    record.observed_ns = observed_ns;
    record.actual_bytes = 49152;
    record.duration_ns = 5000;
    record.queue_wait_ns = 100;
    record.host_stage_bytes = 65536;
    record.in_flight_bytes = 65536;
    record.active_transfers = 1;
    record.duration_source = Cbo03DurationSource::same_device_event;
    record.capabilities.pinned_supported = true;
    return record;
}

static Cbo03LinkRecord raw_caps_link_record(uint64_t observed_ns = 1000) {
    Cbo03LinkRecord record = base_link_record(observed_ns);
    record.capabilities.p2p_supported = true;
    record.capabilities.pinned_supported = true;
    record.capabilities.negotiated_gen = 5;
    record.capabilities.negotiated_lanes = 16;
    return record;
}

static Cbo03KernelRecord base_kernel_record(uint64_t observed_ns = 1000) {
    Cbo03KernelRecord record;
    record.device_id = make_token("GPU-aaaa-uuid");
    record.model_id = make_token("model-hash-mistral5");
    record.kernel_id = 101;
    record.operation = 201;
    record.phase = ExpertPhase::decode;
    record.tensor_layout_id = 11;
    record.quant_format = QuantFormat::mx_fp4;
    record.rows_bucket = 4;
    record.shape_id = 0;
    record.observed_ns = observed_ns;
    record.duration_ns = 11000;
    record.launch_ns = 500;
    record.workspace_bytes = 4194304;
    record.measured_bytes = 16777216;
    record.measured_flops = 1000000000;
    record.occupancy_ratio_sampled = 0.6;
    record.quality_gate_id = 7;
    record.supported = true;
    record.hidden_dim = 512;
    record.intermediate_dim = 1024;
    record.duration_source = Cbo03DurationSource::same_device_event;
    return record;
}

static void schema_config_and_allocated_bytes() {
    CHECK(std::string(cbo03_passive_ingress_schema_version()) == "cbo03-passive-ingress-v1");
    CHECK(std::string(Cbo03PassiveIngress::schema_version()) == "cbo03-passive-ingress-v1");

    Cbo03PassiveIngressConfig zero;
    bool threw = false;
    try {
        Cbo03PassiveIngress bad(zero);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        Cbo03PassiveIngressConfig bad_config;
        bad_config.link_capacity = 4;
        Cbo03PassiveIngress bad(bad_config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        Cbo03PassiveIngressConfig bad_config;
        bad_config.kernel_capacity = 4;
        Cbo03PassiveIngress bad(bad_config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    Cbo03PassiveIngress small = make_ingress(1, 1);
    Cbo03PassiveIngress larger = make_ingress(4, 4);
    CHECK(small.pending_links() == 0 && small.pending_kernels() == 0);
    const Cbo03PassiveIngressStats stats = small.stats();
    CHECK(stats.links_dropped == 0 && stats.links_rejected == 0 &&
          stats.links_collector_rejected == 0 && stats.kernels_dropped == 0 &&
          stats.kernels_rejected == 0 && stats.kernels_collector_rejected == 0);
    const size_t minimum =
        sizeof(Cbo03PassiveIngress) + sizeof(Cbo03LinkRecord) + sizeof(Cbo03KernelRecord);
    CHECK(small.allocated_bytes() >= minimum);
    CHECK(larger.allocated_bytes() > small.allocated_bytes());
    SystemStatsCollector collector(make_config());
    CHECK(small.drain_links(collector, 0) == 0);
    CHECK(small.drain_kernels(collector, 0) == 0);
    CHECK(small.drain_links(collector, 10) == 0);
    CHECK(small.drain_kernels(collector, 10) == 0);
}

static void token_validation_and_record_rejection() {
    Cbo03PassiveIngress ingress = make_ingress(4, 4);
    const Cbo03LinkRecord valid = base_link_record();
    REQUIRE(ingress.push_link(valid) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_links() == 1);

    // Empty token, no NUL within 64 bytes, trailing bytes after NUL, unsafe chars.
    Cbo03LinkRecord bad = valid;
    bad.src_device_id = Cbo03IngressToken{};
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    for (size_t i = 0; i < kCbo03IngressTokenBytes; ++i) bad.src_device_id.bytes[i] = 'A';
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.dst_device_id = make_token("GPU/aaaa");
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.dst_device_id = make_token("GPU aaaa");
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.dst_device_id = make_token("GPU\taaaa");
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.src_device_id = make_token("GPU-a");
    bad.src_device_id.bytes[6] = 'X';  // byte after NUL must remain zero
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.dst_device_id = make_token("GPU-aaaa");
    bad.src_device_id = bad.dst_device_id;
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);

    char allowed[63 + 1];
    for (size_t i = 0; i < 63; ++i) allowed[i] = (i % 2 == 0) ? 'A' : '-';
    allowed[63] = '\0';
    Cbo03LinkRecord good_long = valid;
    good_long.observed_ns = 2000;
    good_long.dst_device_id = make_token(allowed);
    CHECK(ingress.push_link(good_long) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_links() == 2);
    CHECK(ingress.stats().links_rejected == 7 && ingress.stats().links_dropped == 0);

    Cbo03KernelRecord kernel = base_kernel_record();
    REQUIRE(ingress.push_kernel(kernel) == Cbo03PushResult::accepted);
    Cbo03KernelRecord bad_kernel = kernel;
    bad_kernel.device_id = Cbo03IngressToken{};
    CHECK(ingress.push_kernel(bad_kernel) == Cbo03PushResult::rejected_invalid);
    bad_kernel = kernel;
    bad_kernel.model_id = make_token("model/hash");
    CHECK(ingress.push_kernel(bad_kernel) == Cbo03PushResult::rejected_invalid);
    CHECK(ingress.pending_kernels() == 1);
    CHECK(ingress.stats().kernels_rejected == 2 && ingress.stats().kernels_dropped == 0);
}

static void link_record_validation() {
    Cbo03PassiveIngress ingress = make_ingress(4, 4);
    const Cbo03LinkRecord valid = base_link_record();
    REQUIRE(ingress.push_link(valid) == Cbo03PushResult::accepted);

    Cbo03LinkRecord bad = valid;
    bad.size_bucket_bytes = 0;
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.actual_bytes = 0;
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.actual_bytes = bad.size_bucket_bytes + 1;
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.path_kind = static_cast<TransferPathKind>(77);
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.contention_regime = static_cast<ContentionRegime>(88);
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.duration_source = Cbo03DurationSource::unknown;
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.duration_source = static_cast<Cbo03DurationSource>(99);
    CHECK(ingress.push_link(bad) == Cbo03PushResult::rejected_invalid);

    // Measured zero duration, zero optional pressure fields and clear capabilities
    // are valid; actual bytes may equal the bucket.
    Cbo03LinkRecord boundary = valid;
    boundary.observed_ns = 2000;
    boundary.duration_ns = 0;
    boundary.queue_wait_ns = 0;
    boundary.host_stage_bytes = 0;
    boundary.in_flight_bytes = 0;
    boundary.active_transfers = 0;
    boundary.actual_bytes = boundary.size_bucket_bytes;
    boundary.duration_source = Cbo03DurationSource::host_observed_completion;
    boundary.capabilities = LinkCapabilities{};
    CHECK(ingress.push_link(boundary) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_links() == 2);
    CHECK(ingress.stats().links_rejected == 7);
}

static void kernel_record_validation() {
    Cbo03PassiveIngress ingress = make_ingress(4, 4);
    const Cbo03KernelRecord valid = base_kernel_record();
    REQUIRE(ingress.push_kernel(valid) == Cbo03PushResult::accepted);

    Cbo03KernelRecord bad = valid;
    bad.kernel_id = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.operation = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.tensor_layout_id = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.rows_bucket = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.phase = static_cast<ExpertPhase>(77);
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.quant_format = static_cast<QuantFormat>(88);
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.quality_gate_id = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.hidden_dim = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.intermediate_dim = 0;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.occupancy_ratio_sampled = std::numeric_limits<double>::quiet_NaN();
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.occupancy_ratio_sampled = std::numeric_limits<double>::infinity();
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.occupancy_ratio_sampled = -0.01;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.occupancy_ratio_sampled = 1.01;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);
    bad = valid;
    bad.duration_source = Cbo03DurationSource::unknown;
    CHECK(ingress.push_kernel(bad) == Cbo03PushResult::rejected_invalid);

    Cbo03KernelRecord boundary = valid;
    boundary.observed_ns = 2000;
    boundary.shape_id = 0;
    boundary.duration_ns = 0;
    boundary.launch_ns = 0;
    boundary.workspace_bytes = 0;
    boundary.measured_bytes = 0;
    boundary.measured_flops = 0;
    boundary.occupancy_ratio_sampled = 0.0;
    boundary.quality_gate_id = 1;
    boundary.supported = false;
    boundary.duration_source = Cbo03DurationSource::host_observed_completion;
    CHECK(ingress.push_kernel(boundary) == Cbo03PushResult::accepted);
    boundary.observed_ns = 3000;
    boundary.occupancy_ratio_sampled = 1.0;
    CHECK(ingress.push_kernel(boundary) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_kernels() == 3);
    CHECK(ingress.stats().kernels_rejected == 14);
}

static void timing_source_contract() {
    Cbo03PassiveIngress ingress = make_ingress(4, 4);
    Cbo03LinkRecord link = base_link_record();
    link.duration_source = Cbo03DurationSource::same_device_event;
    CHECK(ingress.push_link(link) == Cbo03PushResult::accepted);
    link.observed_ns = 1001;
    link.duration_source = Cbo03DurationSource::host_observed_completion;
    CHECK(ingress.push_link(link) == Cbo03PushResult::accepted);
    for (const uint8_t value : {uint8_t{0}, uint8_t{3}, uint8_t{127}, uint8_t{255}}) {
        link.duration_source = static_cast<Cbo03DurationSource>(value);
        CHECK(ingress.push_link(link) == Cbo03PushResult::rejected_invalid);
    }
    Cbo03KernelRecord kernel = base_kernel_record();
    kernel.duration_source = Cbo03DurationSource::host_observed_completion;
    CHECK(ingress.push_kernel(kernel) == Cbo03PushResult::accepted);
    for (const uint8_t value : {uint8_t{0}, uint8_t{3}, uint8_t{127}, uint8_t{255}}) {
        kernel.duration_source = static_cast<Cbo03DurationSource>(value);
        CHECK(ingress.push_kernel(kernel) == Cbo03PushResult::rejected_invalid);
    }
    CHECK(ingress.stats().links_rejected == 4 && ingress.stats().kernels_rejected == 4);
}

static void ring_capacity_drop_and_reuse() {
    Cbo03PassiveIngress ingress = make_ingress(3, 2);
    SystemStatsCollector collector(make_config(8, 8, 16));

    Cbo03LinkRecord first = base_link_record(1000);
    Cbo03LinkRecord second = base_link_record(2000);
    second.actual_bytes = 50000;
    second.duration_ns = 6000;
    Cbo03LinkRecord third = base_link_record(3000);
    third.actual_bytes = 65536;
    third.duration_ns = 7000;
    CHECK(ingress.push_link(first) == Cbo03PushResult::accepted);
    CHECK(ingress.push_link(second) == Cbo03PushResult::accepted);
    CHECK(ingress.push_link(third) == Cbo03PushResult::accepted);
    CHECK(ingress.push_link(base_link_record(4000)) == Cbo03PushResult::dropped_full);
    CHECK(ingress.pending_links() == 3);
    CHECK(ingress.stats().links_dropped == 1 && ingress.stats().links_rejected == 0);

    // Invalid record is rejected before the full check but still leaves the ring intact.
    Cbo03LinkRecord invalid = first;
    invalid.actual_bytes = 0;
    CHECK(ingress.push_link(invalid) == Cbo03PushResult::rejected_invalid);
    CHECK(ingress.stats().links_dropped == 1 && ingress.stats().links_rejected == 1);

    CHECK(ingress.drain_links(collector, 2) == 2);
    CHECK(ingress.pending_links() == 1);
    CHECK(ingress.drain_kernels(collector, 0) == 0);

    // The accepted collector shares one nondecreasing observation clock across link
    // and kernel records, so keep synth drain order globally monotonic.
    Cbo03KernelRecord kernel_a = base_kernel_record(3000);
    Cbo03KernelRecord kernel_b = base_kernel_record(6000);
    kernel_b.measured_bytes = 8388608;
    CHECK(ingress.push_kernel(kernel_a) == Cbo03PushResult::accepted);
    CHECK(ingress.push_kernel(kernel_b) == Cbo03PushResult::accepted);
    CHECK(ingress.push_kernel(base_kernel_record(6500)) == Cbo03PushResult::dropped_full);
    CHECK(ingress.stats().kernels_dropped == 1);
    CHECK(ingress.drain_kernels(collector, 1) == 1);
    CHECK(ingress.pending_kernels() == 1);

    // Reuse slot 0 after tail advanced; a stale slot must not be returned again.
    Cbo03LinkRecord fourth = base_link_record(5000);
    fourth.actual_bytes = 12345;
    fourth.duration_ns = 8000;
    CHECK(ingress.push_link(fourth) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_links() == 2);
    CHECK(ingress.drain_links(collector, 10) == 2);
    CHECK(ingress.pending_links() == 0);
    CHECK(ingress.drain_links(collector, 10) == 0);
    CHECK(ingress.drain_kernels(collector, 10) == 1);
    CHECK(ingress.pending_kernels() == 0);

    Cbo03LinkRecord fifth = base_link_record(7000);
    CHECK(ingress.push_link(fifth) == Cbo03PushResult::accepted);
    CHECK(ingress.push_kernel(base_kernel_record(8000)) == Cbo03PushResult::accepted);
    CHECK(ingress.pending_links() == 1 && ingress.pending_kernels() == 1);
    CHECK(ingress.drain_links(collector, 1) == 1);
    CHECK(ingress.drain_kernels(collector, 2) == 1);

    const SystemStatsSnapshot snapshot = collector.snapshot();
    const LinkKey key = [&]() {
        LinkKey k;
        k.src_device_id = "CPU-NUMA0";
        k.dst_device_id = "GPU-aaaa-uuid";
        k.path_kind = TransferPathKind::pinned;
        k.size_bucket_bytes = 65536;
        k.contention_regime = ContentionRegime::isolated;
        return k;
    }();
    const LinkStats* link_row = find_link(snapshot, key);
    REQUIRE(link_row != nullptr);
    CHECK(link_row->sample_count == 5);
    CHECK(link_row->measured_bytes == 49152 + 50000 + 65536 + 12345 + 49152);
    CHECK(link_row->last_sample_ns == 7000);
    CHECK(ingress.stats().links_collector_rejected == 0 &&
          ingress.stats().kernels_collector_rejected == 0);
    const KernelKey kernel_key = [&]() {
        KernelKey k;
        k.device_id = "GPU-aaaa-uuid";
        k.model_id = "model-hash-mistral5";
        k.kernel_id = 101;
        k.operation = 201;
        k.phase = ExpertPhase::decode;
        k.tensor_layout_id = 11;
        k.quant_format = QuantFormat::mx_fp4;
        k.rows_bucket = 4;
        k.shape_id = 0;
        return k;
    }();
    const KernelStats* kernel_row = find_kernel(snapshot, kernel_key);
    REQUIRE(kernel_row != nullptr);
    CHECK(kernel_row->sample_count == 3);
    CHECK(kernel_row->last_sample_ns == 8000);
}

static void drain_maps_fields() {
    Cbo03PassiveIngress ingress = make_ingress(8, 8);
    SystemStatsCollector collector(make_config(8, 8, 16));

    Cbo03LinkRecord link = raw_caps_link_record(1000);
    Cbo03KernelRecord kernel = base_kernel_record(1000);
    REQUIRE(ingress.push_link(link) == Cbo03PushResult::accepted);
    REQUIRE(ingress.push_kernel(kernel) == Cbo03PushResult::accepted);
    CHECK(ingress.drain_links(collector, 8) == 1);
    CHECK(ingress.drain_kernels(collector, 8) == 1);
    CHECK(ingress.stats().links_collector_rejected == 0 &&
          ingress.stats().kernels_collector_rejected == 0);

    SystemStatsSnapshot snapshot = collector.snapshot();
    CHECK(snapshot.generation == 1);
    CHECK(snapshot.overflow_count == 0);
    REQUIRE(snapshot.links.size() == 1 && snapshot.kernels.size() == 1);
    {
        LinkKey key;
        key.src_device_id = "CPU-NUMA0";
        key.dst_device_id = "GPU-aaaa-uuid";
        key.path_kind = TransferPathKind::pinned;
        key.size_bucket_bytes = 65536;
        key.contention_regime = ContentionRegime::isolated;
        const LinkStats* row = find_link(snapshot, key);
        REQUIRE(row != nullptr);
        CHECK(row->valid && row->sample_count == 1 && row->stats_epoch == 0);
        CHECK(row->topology_hash == "topo-synth-1");
        CHECK(row->src_device_id == "CPU-NUMA0" && row->dst_device_id == "GPU-aaaa-uuid");
        CHECK(row->path_kind == TransferPathKind::pinned && row->size_bucket_bytes == 65536);
        CHECK(row->contention_regime == ContentionRegime::isolated);
        CHECK(row->p2p_supported && row->pinned_supported);
        CHECK(row->negotiated_gen == 5 && row->negotiated_lanes == 16);
        CHECK(row->measured_bytes == 49152);
        CHECK(row->latency_ns_p50 == 5000 && row->latency_ns_p95 == 5000);
        CHECK(close_rel(row->bandwidth_bytes_per_s_p50, 49152.0 * 1e9 / 5000.0));
        CHECK(close_rel(row->bandwidth_bytes_per_s_p10, 49152.0 * 1e9 / 5000.0));
        CHECK(row->queue_wait_ns_p95 == 100);
        CHECK(row->host_stage_bytes == 65536 && row->in_flight_bytes == 65536);
        CHECK(row->active_transfers == 1 && row->last_sample_ns == 1000);
    }
    {
        KernelKey key;
        key.device_id = "GPU-aaaa-uuid";
        key.model_id = "model-hash-mistral5";
        key.kernel_id = 101;
        key.operation = 201;
        key.phase = ExpertPhase::decode;
        key.tensor_layout_id = 11;
        key.quant_format = QuantFormat::mx_fp4;
        key.rows_bucket = 4;
        key.shape_id = 0;
        const KernelStats* row = find_kernel(snapshot, key);
        REQUIRE(row != nullptr);
        CHECK(row->valid && row->sample_count == 1 && row->stats_epoch == 0);
        CHECK(row->engine_commit == "engine-synth-1" && row->topology_hash == "topo-synth-1");
        CHECK(row->device_id == "GPU-aaaa-uuid" && row->model_id == "model-hash-mistral5");
        CHECK(row->kernel_id == 101 && row->operation == 201 &&
              row->phase == ExpertPhase::decode);
        CHECK(row->tensor_layout_id == 11 && row->quant_format == QuantFormat::mx_fp4 &&
              row->rows_bucket == 4 && row->shape_id == 0);
        CHECK(row->hidden_dim == 512 && row->intermediate_dim == 1024);
        CHECK(row->time_ns_p50 == 11000 && row->time_ns_p95 == 11000);
        CHECK(close_rel(row->bandwidth_bytes_per_s, 16777216.0 * 1e9 / 11000.0));
        CHECK(close_rel(row->measured_flops_per_s, 1000000000.0 * 1e9 / 11000.0));
        CHECK(row->workspace_bytes == 4194304 && row->launch_ns == 500);
        CHECK(close_rel(row->occupancy_ratio_sampled, 0.6));
        CHECK(row->quality_gate_id == 7 && row->supported);
        CHECK(row->last_sample_ns == 1000);
    }

    // Same link key with different actual bytes stays one link class; the separate
    // actual_bytes and measured_bytes accounting is preserved.
    Cbo03LinkRecord second = raw_caps_link_record(2000);
    second.actual_bytes = 65536;
    second.duration_ns = 7000;
    REQUIRE(ingress.push_link(second) == Cbo03PushResult::accepted);
    CHECK(ingress.drain_links(collector, 8) == 1);
    {
        const SystemStatsSnapshot second_snapshot = collector.snapshot();
        CHECK(second_snapshot.links.size() == 1);
        LinkKey key;
        key.src_device_id = "CPU-NUMA0";
        key.dst_device_id = "GPU-aaaa-uuid";
        key.path_kind = TransferPathKind::pinned;
        key.size_bucket_bytes = 65536;
        key.contention_regime = ContentionRegime::isolated;
        const LinkStats* row = find_link(second_snapshot, key);
        REQUIRE(row != nullptr);
        CHECK(row->sample_count == 2);
        CHECK(row->measured_bytes == 49152 + 65536);
        CHECK(row->size_bucket_bytes == 65536);
    }
}

static void key_split_bucket_direction_contention_path_and_kernel_quant() {
    Cbo03PassiveIngress ingress = make_ingress(16, 16);
    SystemStatsCollector collector(make_config(16, 16, 16));
    uint64_t t = 1000;

    // Same transfer size/path and different kernel formats: one link class, two
    // separate kernel classes (REV12 answer 2).
    REQUIRE(ingress.push_link(base_link_record(t += 1000)) == Cbo03PushResult::accepted);
    Cbo03KernelRecord mx = base_kernel_record(t);
    REQUIRE(ingress.push_kernel(mx) == Cbo03PushResult::accepted);
    Cbo03KernelRecord nv = base_kernel_record(t += 1000);
    nv.quant_format = QuantFormat::nv_fp4;
    REQUIRE(ingress.push_kernel(nv) == Cbo03PushResult::accepted);
    Cbo03KernelRecord mx_repeat = base_kernel_record(t += 1000);
    REQUIRE(ingress.push_kernel(mx_repeat) == Cbo03PushResult::accepted);
    CHECK(ingress.drain_links(collector, 16) == 1);
    CHECK(ingress.drain_kernels(collector, 16) == 3);

    // Different size bucket, reverse direction, contention and path each split links.
    Cbo03LinkRecord bigger = base_link_record(t += 1000);
    bigger.size_bucket_bytes = 131072;
    bigger.actual_bytes = 100000;
    REQUIRE(ingress.push_link(bigger) == Cbo03PushResult::accepted);
    Cbo03LinkRecord reverse = base_link_record(t += 1000);
    reverse.src_device_id = make_token("GPU-aaaa-uuid");
    reverse.dst_device_id = make_token("CPU-NUMA0");
    REQUIRE(ingress.push_link(reverse) == Cbo03PushResult::accepted);
    Cbo03LinkRecord contention = base_link_record(t += 1000);
    contention.contention_regime = ContentionRegime::full_duplex;
    REQUIRE(ingress.push_link(contention) == Cbo03PushResult::accepted);
    Cbo03LinkRecord path = base_link_record(t += 1000);
    path.path_kind = TransferPathKind::p2p;
    REQUIRE(ingress.push_link(path) == Cbo03PushResult::accepted);
    CHECK(ingress.drain_links(collector, 16) == 4);

    Cbo03KernelRecord rows = base_kernel_record(t += 1000);
    rows.rows_bucket = 8;
    REQUIRE(ingress.push_kernel(rows) == Cbo03PushResult::accepted);
    Cbo03KernelRecord shape = base_kernel_record(t += 1000);
    shape.shape_id = 9;
    REQUIRE(ingress.push_kernel(shape) == Cbo03PushResult::accepted);
    CHECK(ingress.drain_kernels(collector, 16) == 2);

    const SystemStatsSnapshot snapshot = collector.snapshot();
    CHECK(snapshot.links.size() == 5);
    CHECK(snapshot.kernels.size() == 4) ;
    LinkKey base;
    base.src_device_id = "CPU-NUMA0";
    base.dst_device_id = "GPU-aaaa-uuid";
    base.path_kind = TransferPathKind::pinned;
    base.size_bucket_bytes = 65536;
    base.contention_regime = ContentionRegime::isolated;
    const LinkStats* base_row = find_link(snapshot, base);
    REQUIRE(base_row != nullptr);
    CHECK(base_row->sample_count == 1 && base_row->measured_bytes == 49152);
    LinkKey bigger_key = base;
    bigger_key.size_bucket_bytes = 131072;
    REQUIRE(find_link(snapshot, bigger_key) != nullptr);
    LinkKey reverse_key = base;
    reverse_key.src_device_id = "GPU-aaaa-uuid";
    reverse_key.dst_device_id = "CPU-NUMA0";
    REQUIRE(find_link(snapshot, reverse_key) != nullptr);
    LinkKey contention_key = base;
    contention_key.contention_regime = ContentionRegime::full_duplex;
    REQUIRE(find_link(snapshot, contention_key) != nullptr);
    LinkKey path_key = base;
    path_key.path_kind = TransferPathKind::p2p;
    REQUIRE(find_link(snapshot, path_key) != nullptr);

    KernelKey mx_key;
    mx_key.device_id = "GPU-aaaa-uuid";
    mx_key.model_id = "model-hash-mistral5";
    mx_key.kernel_id = 101;
    mx_key.operation = 201;
    mx_key.phase = ExpertPhase::decode;
    mx_key.tensor_layout_id = 11;
    mx_key.quant_format = QuantFormat::mx_fp4;
    mx_key.rows_bucket = 4;
    mx_key.shape_id = 0;
    const KernelStats* mx_row = find_kernel(snapshot, mx_key);
    REQUIRE(mx_row != nullptr);
    CHECK(mx_row->sample_count == 2);
    KernelKey nv_key = mx_key;
    nv_key.quant_format = QuantFormat::nv_fp4;
    const KernelStats* nv_row = find_kernel(snapshot, nv_key);
    REQUIRE(nv_row != nullptr);
    CHECK(nv_row->sample_count == 1);
    KernelKey rows_key = mx_key;
    rows_key.rows_bucket = 8;
    REQUIRE(find_kernel(snapshot, rows_key) != nullptr);
    KernelKey shape_key = mx_key;
    shape_key.shape_id = 9;
    REQUIRE(find_kernel(snapshot, shape_key) != nullptr);
}

static void drain_collector_refusal_and_clock_mismatch() {
    uint64_t t = 5000;
    // Per-key sample cap: collector refuses the second record and records overflow.
    {
        Cbo03PassiveIngress ingress = make_ingress(4, 4);
        SystemStatsCollector collector(make_config(4, 4, 1));
        Cbo03LinkRecord first = base_link_record(t += 1000);
        Cbo03LinkRecord second = base_link_record(t += 1000);
        REQUIRE(ingress.push_link(first) == Cbo03PushResult::accepted);
        REQUIRE(ingress.push_link(second) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_links(collector, 10) == 2);
        CHECK(ingress.pending_links() == 0);
        CHECK(ingress.stats().links_collector_rejected == 1);
        const SystemStatsSnapshot snapshot = collector.snapshot();
        CHECK(snapshot.overflow_count == 1);
        REQUIRE(snapshot.links.size() == 1);
        CHECK(snapshot.links[0].sample_count == 1);
        CHECK(snapshot.links[0].last_sample_ns == first.observed_ns);
        // A later accepted record still drains; the ring never stalls.
        Cbo03LinkRecord third = base_link_record(t += 1000);
        REQUIRE(ingress.push_link(third) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_links(collector, 10) == 1);
        CHECK(ingress.stats().links_collector_rejected == 2);
        CHECK(ingress.pending_links() == 0);
    }

    // Link capability mismatch on the same key is refused without overflow.
    {
        Cbo03PassiveIngress ingress = make_ingress(4, 4);
        SystemStatsCollector collector(make_config(4, 4, 8));
        Cbo03LinkRecord first = base_link_record(t += 1000);
        first.capabilities.pinned_supported = true;
        first.capabilities.negotiated_gen = 5;
        Cbo03LinkRecord second = base_link_record(t += 1000);
        second.capabilities.pinned_supported = false;
        second.capabilities.negotiated_gen = 5;
        REQUIRE(ingress.push_link(first) == Cbo03PushResult::accepted);
        REQUIRE(ingress.push_link(second) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_links(collector, 10) == 2);
        CHECK(ingress.stats().links_collector_rejected == 1);
        const SystemStatsSnapshot snapshot = collector.snapshot();
        CHECK(snapshot.overflow_count == 0);
        REQUIRE(snapshot.links.size() == 1);
        CHECK(snapshot.links[0].sample_count == 1 && snapshot.links[0].pinned_supported);
    }

    // Backwards observed_ns is structurally valid at push and refused by collector.
    {
        Cbo03PassiveIngress ingress = make_ingress(4, 4);
        SystemStatsCollector collector(make_config(4, 4, 8));
        REQUIRE(ingress.push_link(base_link_record(500)) == Cbo03PushResult::accepted);
        REQUIRE(ingress.push_link(base_link_record(400)) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_links(collector, 10) == 2);
        CHECK(ingress.stats().links_collector_rejected == 1);
        const SystemStatsSnapshot snapshot = collector.snapshot();
        REQUIRE(snapshot.links.size() == 1);
        CHECK(snapshot.links[0].sample_count == 1 &&
              snapshot.links[0].last_sample_ns == 500);
    }
    {
        Cbo03PassiveIngress ingress = make_ingress(4, 4);
        SystemStatsCollector collector(make_config(4, 4, 8));
        REQUIRE(ingress.push_kernel(base_kernel_record(500)) == Cbo03PushResult::accepted);
        REQUIRE(ingress.push_kernel(base_kernel_record(400)) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_kernels(collector, 10) == 2);
        CHECK(ingress.stats().kernels_collector_rejected == 1);
        const SystemStatsSnapshot snapshot = collector.snapshot();
        REQUIRE(snapshot.kernels.size() == 1);
        CHECK(snapshot.kernels[0].sample_count == 1 &&
              snapshot.kernels[0].last_sample_ns == 500);
    }

    // Kernel fixed-attribute mismatch is refused without overflow.
    {
        Cbo03PassiveIngress ingress = make_ingress(4, 4);
        SystemStatsCollector collector(make_config(4, 4, 8));
        Cbo03KernelRecord first = base_kernel_record(t += 1000);
        first.workspace_bytes = 100;
        Cbo03KernelRecord second = base_kernel_record(t += 1000);
        second.workspace_bytes = 200;
        REQUIRE(ingress.push_kernel(first) == Cbo03PushResult::accepted);
        REQUIRE(ingress.push_kernel(second) == Cbo03PushResult::accepted);
        CHECK(ingress.drain_kernels(collector, 10) == 2);
        CHECK(ingress.stats().kernels_collector_rejected == 1);
        const SystemStatsSnapshot snapshot = collector.snapshot();
        CHECK(snapshot.overflow_count == 0);
        REQUIRE(snapshot.kernels.size() == 1);
        CHECK(snapshot.kernels[0].sample_count == 1 &&
              snapshot.kernels[0].workspace_bytes == 100);
    }
}

static void counter_increments_and_saturating_increment() {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    CHECK(cbo03_ingress_saturating_increment(0) == 1);
    CHECK(cbo03_ingress_saturating_increment(41) == 42);
    CHECK(cbo03_ingress_saturating_increment(max - 1) == max);
    CHECK(cbo03_ingress_saturating_increment(max) == max);

    Cbo03PassiveIngress ingress = make_ingress(1, 1);
    SystemStatsCollector collector(make_config(4, 4, 8));
    REQUIRE(ingress.push_link(base_link_record(1000)) == Cbo03PushResult::accepted);
    CHECK(ingress.push_link(base_link_record(2000)) == Cbo03PushResult::dropped_full);
    Cbo03LinkRecord invalid = base_link_record(3000);
    invalid.actual_bytes = 0;
    CHECK(ingress.push_link(invalid) == Cbo03PushResult::rejected_invalid);
    CHECK(ingress.drain_links(collector, 1) == 1);
    Cbo03PassiveIngressStats stats = ingress.stats();
    CHECK(stats.links_dropped == 1 && stats.links_rejected == 1 &&
          stats.links_collector_rejected == 0);
    CHECK(stats.kernels_dropped == 0 && stats.kernels_rejected == 0 &&
          stats.kernels_collector_rejected == 0);

    REQUIRE(ingress.push_kernel(base_kernel_record(1000)) == Cbo03PushResult::accepted);
    CHECK(ingress.push_kernel(base_kernel_record(2000)) == Cbo03PushResult::dropped_full);
    Cbo03KernelRecord bad_kernel = base_kernel_record(3000);
    bad_kernel.quality_gate_id = 0;
    CHECK(ingress.push_kernel(bad_kernel) == Cbo03PushResult::rejected_invalid);
    CHECK(ingress.drain_kernels(collector, 1) == 1);
    stats = ingress.stats();
    CHECK(stats.kernels_dropped == 1 && stats.kernels_rejected == 1 &&
          stats.kernels_collector_rejected == 0);
    CHECK(ingress.pending_links() == 0 && ingress.pending_kernels() == 0);
}

static void concurrent_spsc_smoke() {
    constexpr uint64_t kRecords = 3000;
    Cbo03PassiveIngress ingress = make_ingress(16, 16);
    SystemStatsCollector link_collector(make_config(8, 8, kRecords));
    SystemStatsCollector kernel_collector(make_config(8, 8, kRecords));
    std::atomic<bool> producer_done{false};

    std::thread consumer([&]() {
        for (;;) {
            ingress.drain_links(link_collector, 4);
            ingress.drain_kernels(kernel_collector, 4);
            if (producer_done.load(std::memory_order_acquire) &&
                ingress.pending_links() == 0 && ingress.pending_kernels() == 0) {
                break;
            }
            std::this_thread::yield();
        }
    });
    std::thread producer([&]() {
        for (uint64_t i = 1; i <= kRecords; ++i) {
            Cbo03LinkRecord link = base_link_record(i);
            link.actual_bytes = 1024;
            ingress.push_link(link);
            Cbo03KernelRecord kernel = base_kernel_record(i);
            kernel.measured_bytes = 2048;
            ingress.push_kernel(kernel);
            if ((i & 7U) == 0) std::this_thread::yield();
        }
        producer_done.store(true, std::memory_order_release);
    });
    producer.join();
    consumer.join();
    CHECK(ingress.pending_links() == 0 && ingress.pending_kernels() == 0);
    const Cbo03PassiveIngressStats stats = ingress.stats();
    CHECK(stats.links_rejected == 0 && stats.kernels_rejected == 0);
    CHECK(stats.links_collector_rejected == 0 && stats.kernels_collector_rejected == 0);
    const SystemStatsSnapshot link_snapshot = link_collector.snapshot();
    const SystemStatsSnapshot kernel_snapshot = kernel_collector.snapshot();
    CHECK(link_snapshot.overflow_count == 0 && kernel_snapshot.overflow_count == 0);
    REQUIRE(link_snapshot.links.size() == 1 && kernel_snapshot.kernels.size() == 1);
    CHECK(link_snapshot.links[0].sample_count + stats.links_dropped == kRecords);
    CHECK(kernel_snapshot.kernels[0].sample_count + stats.kernels_dropped == kRecords);
    CHECK(link_snapshot.links[0].sample_count > 0 &&
          kernel_snapshot.kernels[0].sample_count > 0);
    CHECK(link_snapshot.links[0].measured_bytes ==
          link_snapshot.links[0].sample_count * 1024);
    CHECK(close_rel(kernel_snapshot.kernels[0].bandwidth_bytes_per_s,
                    2048.0 * 1e9 / 11000.0));
}

static void run(const char* name, void (*test)()) {
    ++g_run;
    const int before = g_fail;
    test();
    if (g_fail == before) {
        ++g_passed;
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s\n", name);
    }
}

int main() {
    run("schema_config_and_allocated_bytes", schema_config_and_allocated_bytes);
    run("token_validation_and_record_rejection", token_validation_and_record_rejection);
    run("link_record_validation", link_record_validation);
    run("kernel_record_validation", kernel_record_validation);
    run("timing_source_contract", timing_source_contract);
    run("ring_capacity_drop_and_reuse", ring_capacity_drop_and_reuse);
    run("drain_maps_fields", drain_maps_fields);
    run("key_split_bucket_direction_contention_path_and_kernel_quant",
        key_split_bucket_direction_contention_path_and_kernel_quant);
    run("drain_collector_refusal_and_clock_mismatch",
        drain_collector_refusal_and_clock_mismatch);
    run("counter_increments_and_saturating_increment",
        counter_increments_and_saturating_increment);
    run("concurrent_spsc_smoke", concurrent_spsc_smoke);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
