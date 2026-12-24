// tests/core/system_stats_test.cpp - exact host-only checks for CBO-03 link/kernel stats.
#include "basalt/core/system_stats.hpp"
#include "system_stats_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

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

static SystemStatsConfig make_config(size_t link_capacity = 32, size_t kernel_capacity = 32,
                                     size_t samples_per_key = 16) {
    SystemStatsConfig config;
    config.topology_hash = "topo-synth-1";
    config.engine_commit = "engine-synth-1";
    config.link_capacity = link_capacity;
    config.kernel_capacity = kernel_capacity;
    config.samples_per_key = samples_per_key;
    return config;
}

static bool close_rel(double got, double want, double rel = 1e-9) {
    const double scale = std::abs(want) > 1.0 ? std::abs(want) : 1.0;
    return std::abs(got - want) <= rel * scale;
}

static void load_fixture(SystemStatsCollector& collector) {
    for (const auto& series : cbo03_fixture::link_series()) {
        for (const LinkSample& sample : series.samples) {
            CHECK(collector.record_link(series.key, sample));
        }
    }
    for (const auto& series : cbo03_fixture::kernel_series()) {
        for (const KernelSample& sample : series.samples) {
            CHECK(collector.record_kernel(series.key, sample));
        }
    }
}

static LinkKey base_link_key() {
    return cbo03_fixture::make_link_key("CPU-NUMA0", "GPU-aaaa-uuid", TransferPathKind::pinned,
                                        65536, ContentionRegime::isolated);
}

static LinkCapabilities base_link_caps() {
    LinkCapabilities caps;
    caps.pinned_supported = true;
    return caps;
}

static KernelKey base_kernel_key() {
    return cbo03_fixture::make_kernel_key("GPU-aaaa-uuid", "model-hash-mistral5", 101, 201,
                                          ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}

static KernelSample base_kernel_sample(uint64_t observed_ns) {
    return cbo03_fixture::make_kernel_sample(observed_ns, 10000, 500, 4194304, 16777216,
                                             1000000000, 0.60, 7, true, 512, 1024);
}

static void fixture_records_classes() {
    SystemStatsCollector collector(make_config());
    load_fixture(collector);
    const SystemStatsSnapshot snapshot = collector.snapshot();
    CHECK(std::string(SystemStatsCollector::schema_version()) == "cbo-system-stats-v1");
    CHECK(snapshot.generation == 1);
    CHECK(snapshot.stats_epoch == 0);
    CHECK(snapshot.overflow_count == 0);
    CHECK(snapshot.topology_hash == "topo-synth-1");
    CHECK(snapshot.engine_commit == "engine-synth-1");
    CHECK(snapshot.links.size() == 8);
    CHECK(snapshot.kernels.size() == 5);

    const auto links = cbo03_fixture::link_series();
    const LinkStats* pinned = find_link(snapshot, links[1].key);
    REQUIRE(pinned != nullptr);
    CHECK(pinned->valid);
    CHECK(pinned->sample_count == 2);
    CHECK(pinned->pinned_supported);
    CHECK(!pinned->p2p_supported);
    CHECK(pinned->measured_bytes == 134217728);
    CHECK(pinned->latency_ns_p50 == 8000000);
    CHECK(pinned->latency_ns_p95 == 8400000);

    const LinkStats* full_duplex = find_link(snapshot, links[2].key);
    REQUIRE(full_duplex != nullptr);
    CHECK(full_duplex->sample_count == 1);
    CHECK(full_duplex->latency_ns_p50 == 12000000);
    CHECK(full_duplex->latency_ns_p50 > pinned->latency_ns_p50);

    const LinkStats* p2p = find_link(snapshot, links[4].key);
    REQUIRE(p2p != nullptr);
    CHECK(p2p->p2p_supported);
    CHECK(p2p->negotiated_gen == 5);
    CHECK(p2p->negotiated_lanes == 16);
    CHECK(p2p->host_stage_bytes == 0);

    const KernelStats* mx = find_kernel(snapshot, cbo03_fixture::kernel_series()[0].key);
    const KernelStats* nv = find_kernel(snapshot, cbo03_fixture::kernel_series()[1].key);
    REQUIRE(mx != nullptr && nv != nullptr);
    CHECK(mx->sample_count == 3);
    CHECK(nv->sample_count == 2);
    CHECK(mx->time_ns_p50 == 11000);
    CHECK(mx->time_ns_p95 == 12000);
    CHECK(nv->time_ns_p50 == 9000);
    CHECK(mx->quant_format == QuantFormat::mx_fp4);
    CHECK(nv->quant_format == QuantFormat::nv_fp4);
    CHECK(mx->hidden_dim == 512 && mx->intermediate_dim == 1024);
}

static void directed_keys_and_size_classes() {
    SystemStatsCollector collector(make_config());
    const LinkCapabilities caps = base_link_caps();
    const LinkCapabilities p2p_caps = {true, false, 5, 16};
    uint64_t t = 1000;

    const LinkKey forward = cbo03_fixture::make_link_key("GPU-a", "GPU-b", TransferPathKind::p2p,
                                                         16777216, ContentionRegime::isolated);
    const LinkKey reverse = cbo03_fixture::make_link_key("GPU-b", "GPU-a", TransferPathKind::p2p,
                                                         16777216, ContentionRegime::isolated);
    const LinkKey small = cbo03_fixture::make_link_key("GPU-a", "GPU-b", TransferPathKind::p2p,
                                                       65536, ContentionRegime::isolated);
    const LinkKey contested = cbo03_fixture::make_link_key(
        "GPU-a", "GPU-b", TransferPathKind::p2p, 16777216, ContentionRegime::full_duplex);
    REQUIRE(collector.record_link(
        forward, cbo03_fixture::make_link_sample(t += 1000, 16777216, 1600000, 100, 0, 16777216,
                                                 1, p2p_caps)));
    REQUIRE(collector.record_link(
        reverse, cbo03_fixture::make_link_sample(t += 1000, 16777216, 1900000, 100, 0, 16777216,
                                                 1, p2p_caps)));
    REQUIRE(collector.record_link(
        small, cbo03_fixture::make_link_sample(t += 1000, 65536, 4000, 50, 0, 65536, 1,
                                               p2p_caps)));
    REQUIRE(collector.record_link(
        contested, cbo03_fixture::make_link_sample(t += 1000, 16777216, 2200000, 300, 0, 16777216,
                                                  2, p2p_caps)));

    // A different path kind or size bucket is a separate key, not a merge.
    const LinkKey pinned = cbo03_fixture::make_link_key("CPU-NUMA0", "GPU-a",
                                                        TransferPathKind::pinned, 65536,
                                                        ContentionRegime::isolated);
    const LinkKey pageable = cbo03_fixture::make_link_key("CPU-NUMA0", "GPU-a",
                                                          TransferPathKind::pageable, 65536,
                                                          ContentionRegime::isolated);
    REQUIRE(collector.record_link(
        pinned, cbo03_fixture::make_link_sample(t += 1000, 65536, 5000, 10, 65536, 65536, 1,
                                                caps)));
    const LinkCapabilities pageable_caps{};
    REQUIRE(collector.record_link(
        pageable, cbo03_fixture::make_link_sample(t += 1000, 65536, 15000, 20, 65536, 65536, 1,
                                                  pageable_caps)));

    const SystemStatsSnapshot snapshot = collector.snapshot();
    CHECK(snapshot.links.size() == 6);
    const LinkStats* f = find_link(snapshot, forward);
    const LinkStats* r = find_link(snapshot, reverse);
    const LinkStats* s = find_link(snapshot, small);
    const LinkStats* c = find_link(snapshot, contested);
    const LinkStats* p = find_link(snapshot, pinned);
    const LinkStats* pg = find_link(snapshot, pageable);
    REQUIRE(f != nullptr && r != nullptr && s != nullptr && c != nullptr && p != nullptr &&
            pg != nullptr);
    CHECK(f->src_device_id == "GPU-a" && f->dst_device_id == "GPU-b");
    CHECK(r->src_device_id == "GPU-b" && r->dst_device_id == "GPU-a");
    CHECK(f->latency_ns_p50 == 1600000 && r->latency_ns_p50 == 1900000);
    CHECK(s->size_bucket_bytes == 65536 && f->size_bucket_bytes == 16777216);
    CHECK(c->contention_regime == ContentionRegime::full_duplex);
    CHECK(p->path_kind == TransferPathKind::pinned && pg->path_kind == TransferPathKind::pageable);
}

static void missing_is_unknown_not_zero() {
    SystemStatsCollector collector(make_config());
    const SystemStatsSnapshot empty = collector.snapshot();
    CHECK(empty.links.empty() && empty.kernels.empty());
    const LinkKey link_key = base_link_key();
    const KernelKey kernel_key = base_kernel_key();
    CHECK(find_link(empty, link_key) == nullptr);
    CHECK(find_kernel(empty, kernel_key) == nullptr);

    // Measured zero is accepted and stays distinct from an absent key.
    LinkSample zero_link = cbo03_fixture::make_link_sample(1000, 4096, 0, 0, 0, 0, 0,
                                                         base_link_caps());
    LinkKey zero_key = base_link_key();
    zero_key.size_bucket_bytes = 4096;
    REQUIRE(collector.record_link(zero_key, zero_link));
    KernelSample zero_kernel = cbo03_fixture::make_kernel_sample(2000, 0, 0, 0, 0, 0, 0.0, 0,
                                                                 false, 0, 0);
    REQUIRE(collector.record_kernel(kernel_key, zero_kernel));

    const SystemStatsSnapshot snapshot = collector.snapshot();
    const LinkStats* l = find_link(snapshot, zero_key);
    const KernelStats* k = find_kernel(snapshot, kernel_key);
    REQUIRE(l != nullptr && k != nullptr);
    CHECK(l->valid && l->sample_count == 1);
    CHECK(l->latency_ns_p50 == 0 && l->latency_ns_p95 == 0);
    CHECK(l->bandwidth_bytes_per_s_p50 == 0 && l->bandwidth_bytes_per_s_p10 == 0);
    CHECK(k->valid && k->sample_count == 1);
    CHECK(k->time_ns_p50 == 0 && k->time_ns_p95 == 0);
    CHECK(k->bandwidth_bytes_per_s == 0 && k->measured_flops_per_s == 0);
    CHECK(!k->supported);
    LinkKey absent_link = base_link_key();
    absent_link.size_bucket_bytes = 8192;
    CHECK(find_link(snapshot, absent_link) == nullptr);
    KernelKey absent_kernel = base_kernel_key();
    absent_kernel.quant_format = QuantFormat::nv_fp4;
    CHECK(find_kernel(snapshot, absent_kernel) == nullptr);
}

static void link_percentiles_and_aggregates() {
    SystemStatsCollector collector(make_config(8, 8, 16));
    LinkKey key = base_link_key();
    key.size_bucket_bytes = 1000000;
    const LinkCapabilities caps = base_link_caps();
    for (uint64_t i = 1; i <= 10; ++i) {
        const LinkSample sample =
            cbo03_fixture::make_link_sample(1000 * i, 1000000, 1000 * i, 10 * i, 1000 * i,
                                            100 * i, static_cast<uint32_t>(i), caps);
        REQUIRE(collector.record_link(key, sample));
    }
    const SystemStatsSnapshot snapshot = collector.snapshot();
    const LinkStats* row = find_link(snapshot, key);
    REQUIRE(row != nullptr);
    CHECK(row->sample_count == 10);
    CHECK(row->measured_bytes == 10000000);
    CHECK(row->host_stage_bytes == 55000);
    CHECK(row->in_flight_bytes == 1000);
    CHECK(row->active_transfers == 10);
    CHECK(row->last_sample_ns == 10000);
    CHECK(row->latency_ns_p50 == 5000);
    CHECK(row->latency_ns_p95 == 10000);
    CHECK(row->queue_wait_ns_p95 == 100);
    CHECK(close_rel(row->bandwidth_bytes_per_s_p50, 1e12 / 6.0));
    CHECK(close_rel(row->bandwidth_bytes_per_s_p10, 1e12 / 10.0));
    CHECK(row->pinned_supported && !row->p2p_supported);
}

static void kernel_percentiles_and_rates() {
    SystemStatsCollector collector(make_config(8, 8, 16));
    const KernelKey key = base_kernel_key();
    const uint64_t durations[4] = {100, 200, 300, 400};
    const uint64_t launches[4] = {10, 20, 30, 40};
    const double occupancies[4] = {0.5, 0.6, 0.7, 0.8};
    for (size_t i = 0; i < 4; ++i) {
        const KernelSample sample = cbo03_fixture::make_kernel_sample(
            1000 * (i + 1), durations[i], launches[i], 8192, 4096, 1000000, occupancies[i], 3,
            true, 128, 256);
        REQUIRE(collector.record_kernel(key, sample));
    }
    const SystemStatsSnapshot snapshot = collector.snapshot();
    const KernelStats* row = find_kernel(snapshot, key);
    REQUIRE(row != nullptr);
    CHECK(row->sample_count == 4);
    CHECK(row->time_ns_p50 == 200);
    CHECK(row->time_ns_p95 == 400);
    CHECK(row->launch_ns == 20);
    CHECK(close_rel(row->occupancy_ratio_sampled, 0.6));
    CHECK(close_rel(row->bandwidth_bytes_per_s, 4096e9 / 300.0));
    CHECK(close_rel(row->measured_flops_per_s, 1e6 * 1e9 / 300.0));
    CHECK(row->workspace_bytes == 8192);
    CHECK(row->quality_gate_id == 3 && row->supported);
    CHECK(row->hidden_dim == 128 && row->intermediate_dim == 256);
    CHECK(row->last_sample_ns == 4000);
}

static void kernel_keys_and_consistency() {
    SystemStatsCollector collector(make_config(16, 16, 16));
    const KernelKey base = base_kernel_key();
    const KernelSample first = base_kernel_sample(1000);
    REQUIRE(collector.record_kernel(base, first));

    KernelKey quant = base;
    quant.quant_format = QuantFormat::nv_fp4;
    KernelKey rows = base;
    rows.rows_bucket = 8;
    KernelKey phase = base;
    phase.phase = ExpertPhase::prefill;
    KernelKey model = base;
    model.model_id = "model-hash-other";
    KernelKey device = base;
    device.device_id = "GPU-bbbb-uuid";
    KernelKey shape = base;
    shape.shape_id = 1;
    for (const KernelKey& key : {quant, rows, phase, model, device, shape}) {
        REQUIRE(collector.record_kernel(key, base_kernel_sample(2000)));
    }
    const SystemStatsSnapshot distinct = collector.snapshot();
    CHECK(distinct.kernels.size() == 7);
    CHECK(find_kernel(distinct, base) != nullptr);
    CHECK(find_kernel(distinct, quant) != nullptr);
    CHECK(find_kernel(distinct, rows) != nullptr);
    CHECK(find_kernel(distinct, phase) != nullptr);
    CHECK(find_kernel(distinct, model) != nullptr);
    CHECK(find_kernel(distinct, device) != nullptr);
    CHECK(find_kernel(distinct, shape) != nullptr);

    // Fixed attributes must not drift inside one key; mismatches fail without mutation.
    KernelSample bad_dims = base_kernel_sample(3000);
    bad_dims.hidden_dim = 513;
    KernelSample bad_inter = base_kernel_sample(3000);
    bad_inter.intermediate_dim = 1025;
    KernelSample bad_workspace = base_kernel_sample(3000);
    bad_workspace.workspace_bytes = 4194305;
    KernelSample bad_quality = base_kernel_sample(3000);
    bad_quality.quality_gate_id = 8;
    KernelSample bad_support = base_kernel_sample(3000);
    bad_support.supported = false;
    KernelSample backwards = base_kernel_sample(500);
    KernelSample nan_occ = base_kernel_sample(3000);
    nan_occ.occupancy_ratio_sampled = std::numeric_limits<double>::quiet_NaN();
    KernelSample inf_occ = base_kernel_sample(3000);
    inf_occ.occupancy_ratio_sampled = std::numeric_limits<double>::infinity();
    KernelSample gt_occ = base_kernel_sample(3000);
    gt_occ.occupancy_ratio_sampled = 1.1;
    KernelSample lt_occ = base_kernel_sample(3000);
    lt_occ.occupancy_ratio_sampled = -0.1;
    CHECK(!collector.record_kernel(base, bad_dims));
    CHECK(!collector.record_kernel(base, bad_inter));
    CHECK(!collector.record_kernel(base, bad_workspace));
    CHECK(!collector.record_kernel(base, bad_quality));
    CHECK(!collector.record_kernel(base, bad_support));
    CHECK(!collector.record_kernel(base, backwards));
    CHECK(!collector.record_kernel(base, nan_occ));
    CHECK(!collector.record_kernel(base, inf_occ));
    CHECK(!collector.record_kernel(base, gt_occ));
    CHECK(!collector.record_kernel(base, lt_occ));

    KernelKey bad_key = base;
    bad_key.kernel_id = 0;
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.operation = 0;
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.tensor_layout_id = 0;
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.rows_bucket = 0;
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.device_id.clear();
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.model_id.clear();
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.phase = static_cast<ExpertPhase>(9);
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));
    bad_key = base;
    bad_key.quant_format = static_cast<QuantFormat>(99);
    CHECK(!collector.record_kernel(bad_key, base_kernel_sample(3000)));

    const SystemStatsSnapshot after = collector.snapshot();
    const KernelStats* kept = find_kernel(after, base);
    REQUIRE(kept != nullptr);
    CHECK(kept->sample_count == 1);
    CHECK(after.kernels.size() == 7);
    CHECK(after.overflow_count == 0);
}

static void topology_reset_and_layout_invalidation() {
    SystemStatsCollector collector(make_config());
    const LinkKey link_key = base_link_key();
    REQUIRE(collector.record_link(
        link_key, cbo03_fixture::make_link_sample(1000, 4096, 2000, 10, 4096, 4096, 1,
                                                  base_link_caps())));
    KernelKey model_a = base_kernel_key();
    KernelKey model_b = base_kernel_key();
    model_b.model_id = "model-hash-other";
    REQUIRE(collector.record_kernel(model_a, base_kernel_sample(2000)));
    REQUIRE(collector.record_kernel(model_b, base_kernel_sample(3000)));

    {
        const SystemStatsSnapshot snap = collector.snapshot();
        CHECK(snap.stats_epoch == 0 && snap.generation == 1);
        CHECK(snap.links.size() == 1 && snap.kernels.size() == 2);
    }
    CHECK(!collector.update_topology("topo-synth-1", "engine-synth-1"));
    {
        const SystemStatsSnapshot snap = collector.snapshot();
        CHECK(snap.stats_epoch == 0 && snap.generation == 2);
        CHECK(snap.links.size() == 1 && snap.kernels.size() == 2);
    }

    // Layout/model switch invalidates only that model's kernel rows.
    CHECK(collector.invalidate_kernel_layout("model-hash-mistral5"));
    CHECK(!collector.invalidate_kernel_layout("model-hash-mistral5"));
    CHECK(!collector.invalidate_kernel_layout(""));
    {
        const SystemStatsSnapshot snap = collector.snapshot();
        CHECK(find_kernel(snap, model_a) == nullptr);
        CHECK(find_kernel(snap, model_b) != nullptr);
        CHECK(find_link(snap, link_key) != nullptr);
    }

    // Topology/engine change drops everything measured under the old topology.
    CHECK(collector.update_topology("topo-synth-2", "engine-synth-2"));
    {
        const SystemStatsSnapshot snap = collector.snapshot();
        CHECK(snap.stats_epoch == 1);
        CHECK(snap.topology_hash == "topo-synth-2");
        CHECK(snap.engine_commit == "engine-synth-2");
        CHECK(snap.links.empty() && snap.kernels.empty());
        CHECK(find_link(snap, link_key) == nullptr);
        CHECK(find_kernel(snap, model_b) == nullptr);
    }

    REQUIRE(collector.record_kernel(model_a, base_kernel_sample(4000)));
    {
        const SystemStatsSnapshot snap = collector.snapshot();
        const KernelStats* fresh = find_kernel(snap, model_a);
        REQUIRE(fresh != nullptr);
        CHECK(fresh->stats_epoch == 1);
        CHECK(fresh->topology_hash == "topo-synth-2");
        CHECK(fresh->engine_commit == "engine-synth-2");
    }

    collector.reset();
    {
        const SystemStatsSnapshot snap = collector.snapshot();
        CHECK(snap.stats_epoch == 2);
        CHECK(snap.overflow_count == 0);
        CHECK(snap.links.empty() && snap.kernels.empty());
        CHECK(snap.topology_hash == "topo-synth-2");
        CHECK(snap.engine_commit == "engine-synth-2");
    }
}

static void capacity_and_sample_limits() {
    SystemStatsCollector collector(make_config(1, 1, 2));
    const LinkKey key_a = base_link_key();
    const LinkKey key_b = cbo03_fixture::make_link_key("CPU-NUMA0", "GPU-bbbb-uuid",
                                                       TransferPathKind::pinned, 65536,
                                                       ContentionRegime::isolated);
    REQUIRE(collector.record_link(
        key_a, cbo03_fixture::make_link_sample(100, 4096, 1000, 1, 0, 0, 0, base_link_caps())));
    REQUIRE(collector.record_link(
        key_a, cbo03_fixture::make_link_sample(200, 8192, 2000, 2, 0, 0, 0, base_link_caps())));
    CHECK(!collector.record_link(
        key_a, cbo03_fixture::make_link_sample(300, 4096, 3000, 3, 0, 0, 0, base_link_caps())));
    CHECK(!collector.record_link(
        key_b, cbo03_fixture::make_link_sample(400, 4096, 4000, 4, 0, 0, 0, base_link_caps())));
    CHECK(!collector.record_link(
        key_a, cbo03_fixture::make_link_sample(500, 0, 1000, 1, 0, 0, 0, base_link_caps())));

    const KernelKey kernel_a = base_kernel_key();
    KernelKey kernel_b = base_kernel_key();
    kernel_b.kernel_id = 102;
    REQUIRE(collector.record_kernel(kernel_a, base_kernel_sample(600)));
    REQUIRE(collector.record_kernel(kernel_a, base_kernel_sample(700)));
    CHECK(!collector.record_kernel(kernel_a, base_kernel_sample(800)));
    CHECK(!collector.record_kernel(kernel_b, base_kernel_sample(900)));
    CHECK(!collector.record_kernel(kernel_a, base_kernel_sample(650)));

    const SystemStatsSnapshot snap = collector.snapshot();
    const LinkStats* link = find_link(snap, key_a);
    const KernelStats* kernel = find_kernel(snap, kernel_a);
    REQUIRE(link != nullptr && kernel != nullptr);
    CHECK(snap.links.size() == 1 && snap.kernels.size() == 1);
    CHECK(link->sample_count == 2 && link->measured_bytes == 12288);
    CHECK(link->last_sample_ns == 200);
    CHECK(kernel->sample_count == 2 && kernel->last_sample_ns == 700);
    CHECK(find_link(snap, key_b) == nullptr);
    CHECK(find_kernel(snap, kernel_b) == nullptr);
    CHECK(snap.overflow_count == 4);
}

static void fixture_dry_calibration_capabilities() {
    SystemStatsCollector collector(make_config());
    load_fixture(collector);
    const SystemStatsSnapshot snap = collector.snapshot();
    const auto series = cbo03_fixture::link_series();
    CHECK(series.size() == 8);
    CHECK(cbo03_fixture::kernel_series().size() == 5);

    const LinkStats* pinned = find_link(snap, series[0].key);
    const LinkStats* pageable = find_link(snap, series[3].key);
    const LinkStats* p2p = find_link(snap, series[4].key);
    REQUIRE(pinned != nullptr && pageable != nullptr && p2p != nullptr);
    CHECK(pinned->pinned_supported && !pinned->p2p_supported);
    CHECK(!pageable->pinned_supported && !pageable->p2p_supported);
    CHECK(p2p->p2p_supported && p2p->negotiated_gen == 5 && p2p->negotiated_lanes == 16);

    // Synthetic contention fixture: full-duplex sample is slower than isolated at equal bytes.
    const LinkStats* isolated64 = find_link(snap, series[1].key);
    const LinkStats* duplex64 = find_link(snap, series[2].key);
    REQUIRE(isolated64 != nullptr && duplex64 != nullptr);
    CHECK(duplex64->latency_ns_p50 == 12000000);
    CHECK(duplex64->latency_ns_p50 > isolated64->latency_ns_p50);
    CHECK(duplex64->bandwidth_bytes_per_s_p50 < isolated64->bandwidth_bytes_per_s_p50);
}

static void link_invalid_inputs_and_clock() {
    SystemStatsCollector collector(make_config(8, 8, 8));
    LinkKey key = base_link_key();
    LinkSample sample = cbo03_fixture::make_link_sample(1000, 4096, 2000, 1, 0, 0, 0,
                                                       base_link_caps());
    REQUIRE(collector.record_link(key, sample));
    REQUIRE(!collector.record_link(key, cbo03_fixture::make_link_sample(
                                               500, 4096, 2000, 1, 0, 0, 0, base_link_caps())));

    LinkKey bad = key;
    bad.src_device_id.clear();
    CHECK(!collector.record_link(bad, sample));
    bad = key;
    bad.dst_device_id.clear();
    CHECK(!collector.record_link(bad, sample));
    bad = key;
    bad.src_device_id = bad.dst_device_id;
    CHECK(!collector.record_link(bad, sample));
    bad = key;
    bad.size_bucket_bytes = 0;
    CHECK(!collector.record_link(bad, sample));
    bad = key;
    bad.path_kind = static_cast<TransferPathKind>(9);
    CHECK(!collector.record_link(bad, sample));
    bad = key;
    bad.contention_regime = static_cast<ContentionRegime>(9);
    CHECK(!collector.record_link(bad, sample));

    LinkSample bad_sample = cbo03_fixture::make_link_sample(2000, 0, 2000, 1, 0, 0, 0,
                                                           base_link_caps());
    CHECK(!collector.record_link(key, bad_sample));
    bad_sample = cbo03_fixture::make_link_sample(2000, 131072, 2000, 1, 0, 0, 0,
                                                 base_link_caps());
    CHECK(!collector.record_link(key, bad_sample));
    LinkCapabilities other_caps = base_link_caps();
    other_caps.p2p_supported = true;
    bad_sample = cbo03_fixture::make_link_sample(2000, 4096, 2000, 1, 0, 0, 0, other_caps);
    CHECK(!collector.record_link(key, bad_sample));

    // Global monotonic time spans links and kernels.
    REQUIRE(collector.record_kernel(base_kernel_key(), base_kernel_sample(3000)));
    CHECK(!collector.record_kernel(base_kernel_key(), base_kernel_sample(2500)));
    CHECK(!collector.record_link(
        key, cbo03_fixture::make_link_sample(2900, 4096, 2000, 1, 0, 0, 0, base_link_caps())));

    const SystemStatsSnapshot snap = collector.snapshot();
    const LinkStats* row = find_link(snap, key);
    REQUIRE(row != nullptr);
    CHECK(row->sample_count == 1);
    CHECK(snap.overflow_count == 0);
}

static void config_validation_and_snapshot_immutability() {
    const auto expect_invalid = [](SystemStatsConfig cfg) {
        bool threw = false;
        try {
            SystemStatsCollector collector(std::move(cfg));
            (void)collector;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        return threw;
    };
    SystemStatsConfig cfg = make_config();
    cfg.topology_hash.clear();
    CHECK(expect_invalid(cfg));
    cfg = make_config();
    cfg.engine_commit.clear();
    CHECK(expect_invalid(cfg));
    cfg = make_config();
    cfg.link_capacity = 0;
    CHECK(expect_invalid(cfg));
    cfg = make_config();
    cfg.kernel_capacity = 0;
    CHECK(expect_invalid(cfg));
    cfg = make_config();
    cfg.samples_per_key = 0;
    CHECK(expect_invalid(cfg));

    SystemStatsCollector collector(make_config());
    const LinkKey link_key = base_link_key();
    const KernelKey kernel_key = base_kernel_key();
    REQUIRE(collector.record_link(
        link_key, cbo03_fixture::make_link_sample(1000, 4096, 2000, 1, 0, 0, 0,
                                                  base_link_caps())));
    const size_t bytes_one = collector.allocated_bytes();
    CHECK(bytes_one >= sizeof(SystemStatsCollector));
    const SystemStatsSnapshot first = collector.snapshot();
    REQUIRE(collector.record_kernel(kernel_key, base_kernel_sample(2000)));
    const size_t bytes_two = collector.allocated_bytes();
    CHECK(bytes_two >= bytes_one);
    const SystemStatsSnapshot second = collector.snapshot();
    CHECK(first.links.size() == 1 && first.kernels.empty());
    CHECK(first.links[0].sample_count == 1);
    CHECK(second.links.size() == 1 && second.kernels.size() == 1);
    CHECK(second.generation == first.generation + 1);
}

static uint64_t median_ns(std::vector<uint64_t>& values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Synthetic host-only scaling evidence for the CBO-12 overhead follow-up O3: the
// snapshot recomputes nearest-rank percentiles (copy + sort per sample vector) for every
// row under the collector mutex, and the record path scans all keys linearly. No fixed
// threshold is asserted: absolute ns on a shared host are indicative, the capacity shape
// is the result. Not a hardware measurement and no runtime/150 tok/s claim.
static void record_snapshot_microbenchmark() {
    constexpr size_t kSamplesPerKey = 8;
    constexpr size_t kSnapshotRepeats = 7;
    constexpr size_t kRows[] = {16, 256, 1024};
    const LinkCapabilities link_caps = base_link_caps();
    for (const size_t rows : kRows) {
        SystemStatsCollector collector(make_config(rows, rows, kSamplesPerKey));
        uint64_t observed_ns = 1;
        const auto fill_begin = std::chrono::steady_clock::now();
        for (size_t row = 0; row < rows; ++row) {
            const LinkKey link = cbo03_fixture::make_link_key(
                "CPU-NUMA" + std::to_string(row), "GPU-aaaa-uuid", TransferPathKind::pinned,
                65536, ContentionRegime::isolated);
            const KernelKey kernel = cbo03_fixture::make_kernel_key(
                "GPU-aaaa-uuid", "model-hash-mistral5", static_cast<uint32_t>(row + 1), 201,
                ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
            for (size_t sample = 0; sample < kSamplesPerKey; ++sample) {
                LinkSample link_sample;
                link_sample.observed_ns = observed_ns;
                link_sample.actual_bytes = 4096;
                link_sample.duration_ns = 1000 + sample;
                link_sample.queue_wait_ns = sample;
                link_sample.capabilities = link_caps;
                REQUIRE(collector.record_link(link, link_sample));

                KernelSample kernel_sample;
                kernel_sample.observed_ns = observed_ns;
                kernel_sample.duration_ns = 1000 + sample;
                kernel_sample.launch_ns = 50 + sample;
                kernel_sample.workspace_bytes = 4096;
                kernel_sample.measured_bytes = 8192;
                kernel_sample.measured_flops = 1000;
                kernel_sample.occupancy_ratio_sampled = 0.5;
                kernel_sample.quality_gate_id = 7;
                kernel_sample.supported = true;
                kernel_sample.hidden_dim = 5120;
                kernel_sample.intermediate_dim = 2304;
                REQUIRE(collector.record_kernel(kernel, kernel_sample));
                ++observed_ns;
            }
        }
        const auto fill_end = std::chrono::steady_clock::now();
        const uint64_t fill_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(fill_end - fill_begin).count());

        std::vector<uint64_t> snapshot_ns;
        snapshot_ns.reserve(kSnapshotRepeats);
        for (size_t repeat = 0; repeat < kSnapshotRepeats; ++repeat) {
            const auto snapshot_begin = std::chrono::steady_clock::now();
            const SystemStatsSnapshot snapshot = collector.snapshot();
            const auto snapshot_end = std::chrono::steady_clock::now();
            REQUIRE(snapshot.links.size() == rows);
            REQUIRE(snapshot.kernels.size() == rows);
            snapshot_ns.push_back(static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(snapshot_end - snapshot_begin)
                    .count()));
        }
        const uint64_t median = median_ns(snapshot_ns);
        std::printf(
            "OVERHEAD system_stats rows=%zu samples_per_key=%zu fill_ns=%llu "
            "snapshot_median_ns=%llu snapshot_ns_per_row=%.3f repeats=%zu\n",
            rows, kSamplesPerKey, static_cast<unsigned long long>(fill_ns),
            static_cast<unsigned long long>(median),
            static_cast<double>(median) / static_cast<double>(rows), kSnapshotRepeats);
    }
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
    run("fixture_records_classes", fixture_records_classes);
    run("directed_keys_and_size_classes", directed_keys_and_size_classes);
    run("missing_is_unknown_not_zero", missing_is_unknown_not_zero);
    run("link_percentiles_and_aggregates", link_percentiles_and_aggregates);
    run("kernel_percentiles_and_rates", kernel_percentiles_and_rates);
    run("kernel_keys_and_consistency", kernel_keys_and_consistency);
    run("topology_reset_and_layout_invalidation", topology_reset_and_layout_invalidation);
    run("capacity_and_sample_limits", capacity_and_sample_limits);
    run("fixture_dry_calibration_capabilities", fixture_dry_calibration_capabilities);
    run("link_invalid_inputs_and_clock", link_invalid_inputs_and_clock);
    run("config_validation_and_snapshot_immutability", config_validation_and_snapshot_immutability);
    run("record_snapshot_microbenchmark", record_snapshot_microbenchmark);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
