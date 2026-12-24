// tests/core/trace_cost_plan_decode_test.cpp - host-only checks for the bounded
// strict cbo-trace-cost-plan-replay-v1 raw plan decoder.
#include "basalt/core/trace_cost_plan_decode.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define REQUIRE(c)                                                            \
    do {                                                                      \
        const bool require_ok = static_cast<bool>(c);                         \
        if (!require_ok) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
            return;                                                           \
        }                                                                     \
    } while (0)

// --- Accepted fixture helpers (same shape as cbo07_regime_prediction_test) ---

static ReplayConfig make_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{50, 33, 17};
    config.seed = 1214;
    config.max_rounds = 4096;
    config.max_events = 16384;
    config.max_string_bytes = 128;
    return config;
}

static TraceIdentity make_identity(unsigned regime) {
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1",
                         "topo-synth-1", "run-c" + std::to_string(regime + 1)};
}

static TraceExpectation make_expectation(const TraceIdentity& identity) {
    TraceExpectation expected;
    expected.identity = identity;
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static ExpertHeatConfig make_heat() { return ExpertHeatConfig{10, 30, 2, 4}; }

static TraceRound round_of(uint64_t request, uint32_t layer, ExpertPhase phase,
                           uint64_t round_id, std::optional<uint64_t> elapsed) {
    TraceRound round;
    round.request_seq = request;
    round.layer_id = layer;
    round.phase = phase;
    round.round_id = round_id;
    round.elapsed_ns = elapsed;
    return round;
}

static TraceEvent event_of(uint64_t request, uint32_t layer, ExpertPhase phase,
                           uint64_t round_id, uint32_t expert, uint64_t rows) {
    TraceEvent event;
    event.request_seq = request;
    event.layer_id = layer;
    event.phase = phase;
    event.round_id = round_id;
    event.expert_id = expert;
    event.rows = rows;
    event.tier = TraceTier::gpu_local;
    return event;
}

static TraceLog make_manual_trace(bool timed = false) {
    TraceLog log;
    for (uint64_t r = 1; r <= 6; ++r) {
        log.rounds.push_back(round_of(
            r, 0, ExpertPhase::decode, r,
            timed ? std::optional<uint64_t>(1000 + 500 * r) : std::nullopt));
    }
    log.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 2),
        event_of(1, 0, ExpertPhase::decode, 1, 1, 1),
        event_of(2, 0, ExpertPhase::decode, 2, 0, 3),
        event_of(4, 0, ExpertPhase::decode, 4, 1, 4),
        event_of(5, 0, ExpertPhase::decode, 5, 0, 1),
        event_of(6, 0, ExpertPhase::decode, 6, 1, 2),
    };
    return log;
}

static TraceStatsReplayRequest manual_stats_request() {
    TraceStatsReplayRequest request;
    request.replay = make_config();
    request.heat = make_heat();
    request.capacity = 16;
    request.clock_mode = TraceStatsClockMode::none;
    request.catalog = {
        TraceStatsExpertSpec{0, 0, 100},
        TraceStatsExpertSpec{0, 1, 200},
    };
    return request;
}

static KernelKey make_kernel_key(const std::string& device, uint32_t kernel_id,
                                 uint32_t operation, ExpertPhase phase, uint32_t layout,
                                 QuantFormat quant, uint32_t rows_bucket) {
    KernelKey key;
    key.device_id = device;
    key.model_id = "model-hash-synth";
    key.kernel_id = kernel_id;
    key.operation = operation;
    key.phase = phase;
    key.tensor_layout_id = layout;
    key.quant_format = quant;
    key.rows_bucket = rows_bucket;
    key.shape_id = 0;
    return key;
}

static KernelStats make_kernel(const KernelKey& key, bool supported, uint64_t p50,
                               uint64_t p95, uint64_t launch, uint64_t workspace) {
    KernelStats row;
    row.stats_epoch = 11;
    row.engine_commit = "engine-synth-1";
    row.topology_hash = "topo-synth-1";
    row.device_id = key.device_id;
    row.model_id = key.model_id;
    row.kernel_id = key.kernel_id;
    row.operation = key.operation;
    row.phase = key.phase;
    row.tensor_layout_id = key.tensor_layout_id;
    row.quant_format = key.quant_format;
    row.rows_bucket = key.rows_bucket;
    row.shape_id = key.shape_id;
    row.hidden_dim = 128;
    row.intermediate_dim = 256;
    row.sample_count = 4;
    row.time_ns_p50 = p50;
    row.time_ns_p95 = p95;
    row.bandwidth_bytes_per_s = 1.0e9;
    row.measured_flops_per_s = 1.0e12;
    row.workspace_bytes = workspace;
    row.launch_ns = launch;
    row.occupancy_ratio_sampled = 0.5;
    row.quality_gate_id = 1;
    row.supported = supported;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static LinkKey make_link_key(const std::string& src, const std::string& dst,
                             TransferPathKind path, uint64_t bucket) {
    LinkKey key;
    key.src_device_id = src;
    key.dst_device_id = dst;
    key.path_kind = path;
    key.size_bucket_bytes = bucket;
    key.contention_regime = ContentionRegime::isolated;
    return key;
}

static LinkStats make_link(const LinkKey& key, bool p2p, bool pinned, uint64_t lat50,
                           uint64_t lat95, double bw50, double bw10, uint64_t queue95) {
    LinkStats row;
    row.stats_epoch = 11;
    row.topology_hash = "topo-synth-1";
    row.src_device_id = key.src_device_id;
    row.dst_device_id = key.dst_device_id;
    row.path_kind = key.path_kind;
    row.size_bucket_bytes = key.size_bucket_bytes;
    row.contention_regime = key.contention_regime;
    row.p2p_supported = p2p;
    row.pinned_supported = pinned;
    row.negotiated_gen = p2p ? 5 : 4;
    row.negotiated_lanes = p2p ? 16 : 8;
    row.measured_bytes = key.size_bucket_bytes;
    row.sample_count = 2;
    row.latency_ns_p50 = lat50;
    row.latency_ns_p95 = lat95;
    row.bandwidth_bytes_per_s_p50 = bw50;
    row.bandwidth_bytes_per_s_p10 = bw10;
    row.queue_wait_ns_p95 = queue95;
    row.host_stage_bytes = 0;
    row.in_flight_bytes = 0;
    row.active_transfers = 1;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static LinkPathRequest make_path(const LinkKey& key, uint64_t bytes, uint64_t extra = 0) {
    LinkPathRequest path;
    path.enabled = true;
    path.key = key;
    path.bytes = bytes;
    path.extra_ns = extra;
    return path;
}

static KernelKey local_key() {
    return make_kernel_key("GPU-a", 101, 201, ExpertPhase::decode, 11, QuantFormat::mx_fp4,
                           4);
}
static LinkKey host_key() {
    return make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, 1024);
}

static SystemStatsSnapshot make_system_snapshot_for(const TraceIdentity& identity,
                                                    bool with_local = true) {
    std::vector<LinkStats> links;
    LinkStats link = make_link(host_key(), false, true, 100, 200, 2.0e9, 1.0e9, 10);
    link.topology_hash = identity.topology_hash;
    links.push_back(link);
    std::vector<KernelStats> kernels;
    if (with_local) {
        KernelKey key = local_key();
        key.model_id = identity.model_id;
        KernelStats row = make_kernel(key, true, 11000, 12000, 500, 4194304);
        row.engine_commit = identity.engine_commit;
        row.topology_hash = identity.topology_hash;
        kernels.push_back(row);
    }
    return SystemStatsSnapshot(3, 11, 0, identity.topology_hash, identity.engine_commit,
                               std::move(links), std::move(kernels));
}

static RouteCostRequest base_route() {
    RouteCostRequest route;
    route.model_id = "model-hash-synth";
    route.phase = ExpertPhase::decode;
    route.tensor_layout_id = 11;
    route.quant_format = QuantFormat::mx_fp4;
    route.rows_bucket = 4;
    route.shape_id = 0;
    route.local_device_id = "GPU-a";
    route.local_kernel_id = 101;
    route.local_operation = 201;
    route.host_copy_enabled = true;
    route.host_to_local = make_path(host_key(), 1000, 5);
    route.host_unpack_ns = 300;
    return route;
}

static DemandFitParams base_demand(double min_confidence = 0.1) {
    DemandFitParams params;
    params.fast_rounds_weight = 1.0;
    params.layer_prior_rows_per_round = 3.0;
    params.prior_strength = 2.0;
    params.forecast_horizon_rounds = 5;
    params.cold_per_request_probability = 0.25;
    params.cold_requests = 2;
    params.min_confidence = min_confidence;
    return params;
}

static ExpertPlanConfig base_plan() {
    ExpertPlanConfig config;
    config.policy = ExpertPlanPolicy::cost_per_byte;
    config.capacity_bytes = 250;
    config.shortlist_limit = 8;
    config.max_admissions = 4;
    config.max_migration_bytes = 1024;
    return config;
}

static ExpertPlanExpert base_plan_row(uint32_t expert, uint64_t alloc_bytes) {
    ExpertPlanExpert row;
    row.layer_id = 0;
    row.expert_id = expert;
    row.device_id = "GPU-a";
    row.alloc_bytes = alloc_bytes;
    row.resident = false;
    row.static_priority = 1.0;
    return row;
}

static TraceCostPlanReplayRequest base_request(double min_confidence = 0.1,
                                               bool host_copy = true) {
    TraceCostPlanReplayRequest request;
    request.stats = manual_stats_request();
    request.phase = ExpertPhase::decode;
    request.estimator.min_confidence = min_confidence;
    request.demand = base_demand(min_confidence);
    request.plan = base_plan();
    request.budget_generation = 9;
    request.expected_budget_generation = 9;
    TraceCostExpertSpec e0;
    e0.layer_id = 0;
    e0.expert_id = 0;
    e0.route = base_route();
    e0.route.host_copy_enabled = host_copy;
    e0.plan_row = base_plan_row(0, 100);
    TraceCostExpertSpec e1;
    e1.layer_id = 0;
    e1.expert_id = 1;
    e1.route = base_route();
    e1.route.host_copy_enabled = host_copy;
    e1.plan_row = base_plan_row(1, 200);
    request.experts = {e0, e1};
    return request;
}

static TraceCostPlanReplayReport make_report(bool timed = false, uint64_t dropped = 0) {
    TraceLog log = make_manual_trace(timed);
    log.dropped_events = dropped;
    TraceCostPlanReplayRequest request = base_request();
    if (timed) request.stats.clock_mode = TraceStatsClockMode::elapsed_ns;
    const TraceIdentity identity = make_identity(0);
    TraceCostPlanReplayReport report;
    std::string err;
    if (!replay_trace_cost_plan(log, make_expectation(identity), request,
                                make_system_snapshot_for(identity), "trace", false, report,
                                err)) {
        CHECK(false);
        return {};
    }
    CHECK(err.empty());
    return report;
}

static TraceCostPlanDecodeLimits limits_for(const std::string& text, size_t array_items = 256,
                                            size_t string_bytes = 128) {
    TraceCostPlanDecodeLimits limits;
    limits.max_bytes = text.size() + 256;
    limits.max_array_items = array_items;
    limits.max_string_bytes = string_bytes;
    return limits;
}

static std::string render_empty_report() {
    return render_trace_cost_plan_replay_json(TraceCostPlanReplayReport{});
}

// --- Positive tests ---------------------------------------------------------

static void test_positive_roundtrip_variants() {
    // Untimed (null elapsed_ns) accepted report.
    {
        const TraceCostPlanReplayReport report = make_report(false, 0);
        REQUIRE(!report.source_label.empty());
        const std::string text = render_trace_cost_plan_replay_json(report);
        CHECK(text.back() == '\n');
        TraceCostPlanReplayReport out;
        std::string err;
        REQUIRE(decode_trace_cost_plan_replay_report(text, limits_for(text), out, err));
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == text);
        CHECK(out.phase == ExpertPhase::decode);
        CHECK(out.clock_mode == TraceStatsClockMode::none);
        CHECK(out.source_label == "trace");
        CHECK(out.synthetic_fixture == false);
        CHECK(out.trace_complete == true);
        CHECK(out.trace_dropped_events == 0);
        CHECK(out.stats_epoch == 11);
        CHECK(out.placement_generation == 7);
        CHECK(out.replay_config.seed == 1214);
        CHECK(out.replay_config.max_string_bytes == 128);
        CHECK(out.catalog_size == 2);
        CHECK(out.budget_generation == 9);
        REQUIRE(out.total.experts.size() == 2);
        REQUIRE(out.total.experts[0].estimate.candidates.size() >= 2);
        bool saw_null = false;
        for (const ExpertRoundStats& row : out.stats.total.snapshot.rounds) {
            if (!row.elapsed_ns) saw_null = true;
        }
        CHECK(saw_null);
    }
    // Timed (elapsed_ns values present).
    {
        const TraceCostPlanReplayReport report = make_report(true, 0);
        const std::string text = render_trace_cost_plan_replay_json(report);
        CHECK(text.find("\"elapsed_ns\":null") == std::string::npos);
        TraceCostPlanReplayReport out;
        std::string err;
        REQUIRE(decode_trace_cost_plan_replay_report(text, limits_for(text), out, err));
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == text);
        CHECK(out.clock_mode == TraceStatsClockMode::elapsed_ns);
        REQUIRE(!out.stats.total.snapshot.rounds.empty());
        REQUIRE(out.stats.total.snapshot.rounds.size() == 1);
        CHECK(out.stats.total.snapshot.rounds[0].round_id == 6);
        CHECK(out.stats.total.snapshot.rounds[0].elapsed_ns.has_value());
        if (out.stats.total.snapshot.rounds[0].elapsed_ns) {
            CHECK(*out.stats.total.snapshot.rounds[0].elapsed_ns == 4000);
        }
        for (const TraceStatsSegment* seg :
             {&out.stats.train, &out.stats.validation, &out.stats.holdout, &out.stats.total}) {
            for (const ExpertRoundStats& row : seg->snapshot.rounds) {
                CHECK(row.elapsed_ns.has_value());
            }
        }
    }
    // Dropped events => incomplete trace flags round-trip.
    {
        const TraceCostPlanReplayReport report = make_report(false, 3);
        const std::string text = render_trace_cost_plan_replay_json(report);
        TraceCostPlanReplayReport out;
        std::string err;
        REQUIRE(decode_trace_cost_plan_replay_report(text, limits_for(text), out, err));
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == text);
        CHECK(out.trace_dropped_events == 3);
        CHECK(out.trace_complete == false);
    }
}

static void test_large_arrays_unicode_and_special_doubles() {
    TraceCostPlanReplayReport seed = make_report(false, 0);
    REQUIRE(!seed.total.experts.empty());
    REQUIRE(!seed.stats.total.snapshot.experts.empty());
    REQUIRE(!seed.stats.total.snapshot.rounds.empty());

    // >64 items in three arrays prove no shared 64-item truncation.
    TraceCostPlanReplayReport wide = seed;
    wide.source_label = "trace-\xCE\xB1\xCE\xB2\xE2\x9C\x93\n\"\\\t\x01";
    wide.stats.total.snapshot.experts.clear();
    for (uint32_t i = 0; i < 80; ++i) {
        ExpertStats row = seed.stats.total.snapshot.experts[0];
        row.layer_id = i % 3;
        row.expert_id = i;
        wide.stats.total.snapshot.experts.push_back(row);
    }
    wide.stats.total.snapshot.rounds.clear();
    for (uint64_t i = 0; i < 70; ++i) {
        ExpertRoundStats row = seed.stats.total.snapshot.rounds[0];
        row.round_id = i + 1;
        wide.stats.total.snapshot.rounds.push_back(row);
    }
    wide.total.experts.clear();
    for (uint32_t i = 0; i < 72; ++i) {
        TraceCostExpertResult row = seed.total.experts[i % seed.total.experts.size()];
        row.expert_id = i;
        wide.total.experts.push_back(row);
    }
    wide.total.plan.policy = ExpertPlanPolicy::cost_per_byte;
    wide.total.plan.reason = ExpertPlanReason::budget;
    wide.total.plan.net_gain_ns = -0.0;
    wide.total.experts[0].priced.device_id = "GPU-\xCE\xB1\xE2\x9C\x93";
    const std::string wide_text = render_trace_cost_plan_replay_json(wide);
    CHECK(wide_text.find("\"elapsed_ns\":null") != std::string::npos);
    CHECK(wide_text.find("\"net_gain_ns\":-0,") != std::string::npos ||
          wide_text.find("\"net_gain_ns\":-0}") != std::string::npos);
    TraceCostPlanReplayReport out;
    std::string err;
    const TraceCostPlanDecodeLimits wide_limits = limits_for(wide_text, 80, 256);
    REQUIRE(decode_trace_cost_plan_replay_report(wide_text, wide_limits, out, err));
    CHECK(err.empty());
    CHECK(render_trace_cost_plan_replay_json(out) == wide_text);
    CHECK(out.source_label == wide.source_label);
    REQUIRE(out.stats.total.snapshot.experts.size() == 80);
    CHECK(out.stats.total.snapshot.experts[79].expert_id == 79);
    REQUIRE(out.stats.total.snapshot.rounds.size() == 70);
    CHECK(out.stats.total.snapshot.rounds[69].round_id == 70);
    REQUIRE(out.total.experts.size() == 72);
    CHECK(out.total.experts[71].expert_id == 71);
    CHECK(out.total.experts[0].priced.device_id == "GPU-\xCE\xB1\xE2\x9C\x93");
    CHECK(out.total.plan.policy == ExpertPlanPolicy::cost_per_byte);
    CHECK(out.total.plan.reason == ExpertPlanReason::budget);
    CHECK(std::signbit(out.total.plan.net_gain_ns));
    // 79 item cap is below the 80-item array and must fail closed.
    TraceCostPlanDecodeLimits low_cap = wide_limits;
    low_cap.max_array_items = 79;
    TraceCostPlanReplayReport rejected = seed;
    err.clear();
    CHECK(!decode_trace_cost_plan_replay_report(wide_text, low_cap, rejected, err));
    CHECK(!err.empty());
    CHECK(render_trace_cost_plan_replay_json(rejected) == render_empty_report());

    // Special finite doubles: subnormal, max finite, exponent spelling.
    for (double value : {std::numeric_limits<double>::denorm_min(),
                         std::numeric_limits<double>::max(), 1.0e20, -1.5e-7}) {
        TraceCostPlanReplayReport report = seed;
        report.total.plan.net_gain_ns = value;
        const std::string text = render_trace_cost_plan_replay_json(report);
        TraceCostPlanReplayReport decoded;
        std::string decode_err;
        const bool ok = decode_trace_cost_plan_replay_report(text, limits_for(text), decoded,
                                                             decode_err);
        CHECK(ok);
        if (ok) {
            CHECK(decode_err.empty());
            CHECK(render_trace_cost_plan_replay_json(decoded) == text);
            CHECK(decoded.total.plan.net_gain_ns == value);
        }
    }
    // Non-finite manual report value renders null and is rejected by the decoder.
    {
        TraceCostPlanReplayReport report = seed;
        report.total.plan.net_gain_ns = std::numeric_limits<double>::infinity();
        const std::string text = render_trace_cost_plan_replay_json(report);
        CHECK(text.find("\"net_gain_ns\":null") != std::string::npos);
        TraceCostPlanReplayReport decoded = seed;
        std::string decode_err;
        CHECK(!decode_trace_cost_plan_replay_report(text, limits_for(text), decoded,
                                                    decode_err));
        CHECK(!decode_err.empty());
        CHECK(render_trace_cost_plan_replay_json(decoded) == render_empty_report());
    }
}

static void test_cap_and_structure_boundaries() {
    const TraceCostPlanReplayReport report = make_report(false, 0);
    const std::string text = render_trace_cost_plan_replay_json(report);
    // Longest JSON string is the 62-byte fixed scope literal.
    CHECK(std::string("cpu-offline-single-phase-trace-stats-cost-plan-no-hardware-tps").size() ==
          62);
    {
        TraceCostPlanDecodeLimits exact = limits_for(text, 256, 62);
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(decode_trace_cost_plan_replay_report(text, exact, out, err));
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == text);
    }
    {
        TraceCostPlanDecodeLimits tight = limits_for(text, 256, 61);
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(!decode_trace_cost_plan_replay_report(text, tight, out, err));
        CHECK(!err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == render_empty_report());
    }
    // Byte cap boundary.
    {
        TraceCostPlanDecodeLimits exact = limits_for(text);
        exact.max_bytes = text.size();
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(decode_trace_cost_plan_replay_report(text, exact, out, err));
        CHECK(err.empty());
        TraceCostPlanDecodeLimits tight = exact;
        tight.max_bytes = text.size() - 1;
        CHECK(!decode_trace_cost_plan_replay_report(text, tight, out, err));
        CHECK(!err.empty());
    }
    // Zero limits fail closed (no library default).
    for (int which = 0; which < 3; ++which) {
        TraceCostPlanDecodeLimits zero = limits_for(text);
        if (which == 0) zero.max_bytes = 0;
        if (which == 1) zero.max_array_items = 0;
        if (which == 2) zero.max_string_bytes = 0;
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(!decode_trace_cost_plan_replay_report(text, zero, out, err));
        CHECK(!err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == render_empty_report());
    }
    // Empty input, deep nesting beyond 16 and malformed truncated input.
    {
        TraceCostPlanReplayReport out;
        std::string err;
        const TraceCostPlanDecodeLimits lim = limits_for(text);
        CHECK(!decode_trace_cost_plan_replay_report("", lim, out, err));
        CHECK(!err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == render_empty_report());
    }
    {
        const std::string nested = std::string(17, '[') + std::string(17, ']');
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(!decode_trace_cost_plan_replay_report(nested, limits_for(nested), out, err));
        CHECK(!err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == render_empty_report());
    }
    {
        const std::string truncated = text.substr(0, text.size() - 2);
        TraceCostPlanReplayReport out;
        std::string err;
        CHECK(!decode_trace_cost_plan_replay_report(truncated, limits_for(truncated), out,
                                                    err));
        CHECK(!err.empty());
    }
}

// --- Negative tests ---------------------------------------------------------

static std::string mutate(const std::string& text, const std::string& from,
                          const std::string& to) {
    const size_t pos = text.find(from);
    CHECK(pos != std::string::npos);
    if (pos == std::string::npos) return text;
    std::string out = text;
    out.replace(pos, from.size(), to);
    return out;
}

static void expect_reject(const std::string& text, const TraceCostPlanDecodeLimits& limits,
                          const TraceCostPlanReplayReport& seed) {
    TraceCostPlanReplayReport out = seed;
    std::string err = "stale";
    CHECK(!decode_trace_cost_plan_replay_report(text, limits, out, err));
    CHECK(!err.empty());
    CHECK(render_trace_cost_plan_replay_json(out) == render_empty_report());
}

static void expect_reject_text(const std::string& text,
                               const TraceCostPlanReplayReport& seed) {
    expect_reject(text, limits_for(text), seed);
}

static void test_negative_matrix() {
    const TraceCostPlanReplayReport seed = make_report(false, 0);
    const std::string base = render_trace_cost_plan_replay_json(seed);
    const TraceCostPlanDecodeLimits lim = limits_for(base);

    // Literals and envelope bytes.
    expect_reject_text(mutate(base, "\"schema\":\"cbo-trace-cost-plan-replay-v1\"",
                              "\"schema\":\"cbo-trace-cost-plan-replay-v2\""),
                       seed);
    expect_reject_text(mutate(base, "\"kind\":\"trace-cost-plan-replay-report\"",
                              "\"kind\":\"trace-cost-plan-replay-reportx\""),
                       seed);
    expect_reject_text(mutate(base, "cpu-offline-single-phase-trace-stats-cost-plan-no-hardware-tps",
                              "cpu-offline-single-phase-trace-stats-cost-plan-no-hardware-tpz"),
                       seed);
    expect_reject_text(mutate(base, "canonical-segment-expert-order",
                              "canonical-segment-expert-ordr"),
                       seed);
    expect_reject_text(base + "x", seed);
    expect_reject_text(base + " ", seed);
    expect_reject_text(base + "\n", seed);
    expect_reject_text(" " + base, seed);
    expect_reject_text("\xEF\xBB\xBF" + base, seed);
    expect_reject_text(base.substr(0, base.size() / 2), seed);
    expect_reject_text(base.substr(0, base.size() - 1), seed);

    // Keys: missing, unknown, duplicate and swapped order.
    expect_reject_text(mutate(base, "\"source\":\"trace\",", ""), seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\",", "\"source\":\"trace\",\"extra\":0,"),
                       seed);
    expect_reject_text(
        mutate(base, "\"source\":\"trace\",", "\"source\":\"trace\",\"source\":\"trace\","),
        seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\",\"synthetic_fixture\":false",
                              "\"synthetic_fixture\":false,\"source\":\"trace\""),
                       seed);

    // Wrong JSON types.
    expect_reject_text(mutate(base, "\"trace_dropped_events\":0",
                              "\"trace_dropped_events\":\"0\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":1"), seed);
    expect_reject_text(mutate(base, "\"trace_complete\":true", "\"trace_complete\":1"),
                       seed);
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":true"), seed);
    expect_reject_text(mutate(base, "\"catalog_size\":2", "\"catalog_size\":{}"), seed);
    expect_reject_text(mutate(base, "\"experts\":[", "\"experts\":{"),
                       seed);

    // Canonical unsigned integer spellings and range.
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":011"), seed);
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":+11"), seed);
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":11.0"), seed);
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":1e1"), seed);
    expect_reject_text(mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":-11"), seed);
    expect_reject_text(
        mutate(base, "\"stats_epoch\":11", "\"stats_epoch\":18446744073709551616"), seed);
    expect_reject_text(mutate(base, "\"layer_id\":0", "\"layer_id\":4294967296"), seed);

    // Double spellings: non-finite, null, non-canonical and malformed.
    {
        TraceCostPlanReplayReport dbl = seed;
        dbl.total.plan.net_gain_ns = 1.5;
        const std::string text = render_trace_cost_plan_replay_json(dbl);
        REQUIRE(text.find("\"net_gain_ns\":1.5") != std::string::npos);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":1.5e999"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":null"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":1.50"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":+1.5"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":1."),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":.5"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":-0.0"),
                           seed);
        expect_reject_text(mutate(text, "\"net_gain_ns\":1.5", "\"net_gain_ns\":true"),
                           seed);
    }

    // Unknown enum tokens (no mapping to unknown/fallback).
    expect_reject_text(mutate(base, "\"phase\":\"decode\"", "\"phase\":\"bogus\""), seed);
    expect_reject_text(mutate(base, "\"phase\":\"decode\"", "\"phase\":\"unknown\""), seed);
    expect_reject_text(mutate(base, "\"clock_mode\":\"none\"", "\"clock_mode\":\"bogus\""),
                       seed);
    REQUIRE(base.find("\"kind\":\"local\"") != std::string::npos ||
            base.find("\"kind\":\"host_to_gpu\"") != std::string::npos);
    if (base.find("\"kind\":\"local\"") != std::string::npos) {
        expect_reject_text(mutate(base, "\"kind\":\"local\"", "\"kind\":\"bogus\""), seed);
    } else {
        expect_reject_text(mutate(base, "\"kind\":\"host_to_gpu\"", "\"kind\":\"bogus\""),
                           seed);
    }
    REQUIRE(base.find("\"reason\":\"ACCEPT\"") != std::string::npos);
    expect_reject_text(mutate(base, "\"reason\":\"ACCEPT\"", "\"reason\":\"BOGUS\""), seed);
    REQUIRE(base.find("\"policy\":\"COST_PER_BYTE\"") != std::string::npos);
    expect_reject_text(mutate(base, "\"policy\":\"COST_PER_BYTE\"", "\"policy\":\"BOGUS\""),
                       seed);
    {
        TraceCostPlanReplayReport plan_reason = seed;
        plan_reason.total.plan.reason = ExpertPlanReason::budget;
        const std::string text = render_trace_cost_plan_replay_json(plan_reason);
        REQUIRE(text.find("\"reason\":\"BUDGET\"") != std::string::npos);
        expect_reject_text(mutate(text, "\"reason\":\"BUDGET\"", "\"reason\":\"BOGUS\""),
                           seed);
    }

    // Strings: escapes, surrogates, raw controls, invalid UTF-8 and non-canonical escapes.
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\xace\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\u12G4\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\uD800\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\uDC00\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\uD800\\u0041\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\uD800\\uDC00\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\/ace\""),
                       seed);
    expect_reject_text(mutate(base, "\"source\":\"trace\"", "\"source\":\"tr\\u0074ace\""),
                       seed);
    const std::string q = "\"";
    const std::string src = "\"source\":\"trace\"";
    expect_reject_text(mutate(base, src, q + "source" + q + ":" + q + "tr\x01" + "ace" + q),
                       seed);
    expect_reject_text(mutate(base, src, q + "source" + q + ":" + q + "tr\xFF" + "ace" + q),
                       seed);
    expect_reject_text(
        mutate(base, src, q + "source" + q + ":" + q + "tr\xC0\x80" + "ace" + q), seed);
    expect_reject_text(mutate(base, src, q + "source" + q + ":" + q + "tr\xE2\x82" + q),
                       seed);
    expect_reject_text(
        mutate(base, src, q + "source" + q + ":" + q + "tr\xED\xA0\x80" + q), seed);

    // Malformed JSON: trailing comma, unescaped control, invalid literals.
    expect_reject_text(mutate(base, "\"admits\":[", "\"admits\":[,"), seed);
    expect_reject_text(mutate(base, "\"synthetic_fixture\":false",
                              "\"synthetic_fixture\":False"),
                       seed);
    expect_reject_text(mutate(base, "\"synthetic_fixture\":false",
                              "\"synthetic_fixture\":nul"),
                       seed);
    expect_reject_text(mutate(base, "\"synthetic_fixture\":false",
                              "\"synthetic_fixture\":NaN"),
                       seed);

    // Cap violations: string and array caps below the fixture's real sizes.
    {
        TraceCostPlanDecodeLimits small_items = lim;
        small_items.max_array_items = 1;
        expect_reject(base, small_items, seed);
    }
    {
        TraceCostPlanDecodeLimits small_strings = lim;
        small_strings.max_string_bytes = 61;
        expect_reject(base, small_strings, seed);
    }
    {
        // Every negative above left the decoder reusable: a fresh valid decode succeeds.
        TraceCostPlanReplayReport out;
        std::string err = "stale";
        CHECK(decode_trace_cost_plan_replay_report(base, lim, out, err));
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == base);
    }
}

static void test_enum_token_roundtrips() {
    const TraceCostPlanReplayReport seed = make_report(false, 0);
    REQUIRE(!seed.total.experts.empty());
    REQUIRE(!seed.total.experts[0].estimate.candidates.empty());
    auto roundtrip = [&](const TraceCostPlanReplayReport& report) {
        const std::string text = render_trace_cost_plan_replay_json(report);
        TraceCostPlanReplayReport out;
        std::string err;
        if (!decode_trace_cost_plan_replay_report(text, limits_for(text), out, err)) {
            CHECK(false);
            return TraceCostPlanReplayReport{};
        }
        CHECK(err.empty());
        CHECK(render_trace_cost_plan_replay_json(out) == text);
        return out;
    };
    for (ExpertPhase phase : {ExpertPhase::prefill, ExpertPhase::decode, ExpertPhase::verify,
                              ExpertPhase::draft}) {
        TraceCostPlanReplayReport report = seed;
        report.phase = phase;
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.phase == phase);
    }
    for (TraceStatsClockMode mode : {TraceStatsClockMode::none, TraceStatsClockMode::elapsed_ns}) {
        TraceCostPlanReplayReport report = seed;
        report.clock_mode = mode;
        report.stats.clock_mode = mode;
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.clock_mode == mode);
        CHECK(out.stats.clock_mode == mode);
    }
    for (CostCandidateKind kind :
         {CostCandidateKind::local, CostCandidateKind::host_to_gpu,
          CostCandidateKind::cpu_execution, CostCandidateKind::peer_execution,
          CostCandidateKind::peer_weight_copy}) {
        TraceCostPlanReplayReport report = seed;
        report.total.experts[0].estimate.candidates[0].kind = kind;
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.total.experts[0].estimate.candidates[0].kind == kind);
    }
    for (CostReason reason :
         {CostReason::accept, CostReason::insufficient_stats, CostReason::unsupported_layout,
          CostReason::peer_unavailable, CostReason::stale_generation,
          CostReason::not_requested}) {
        TraceCostPlanReplayReport report = seed;
        report.total.experts[0].estimate.reason = reason;
        report.total.experts[0].estimate.candidates[0].reason = reason;
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.total.experts[0].estimate.reason == reason);
        CHECK(out.total.experts[0].estimate.candidates[0].reason == reason);
    }
    for (ExpertPlanPolicy policy :
         {ExpertPlanPolicy::no_op, ExpertPlanPolicy::legacy_lru,
          ExpertPlanPolicy::static_profile, ExpertPlanPolicy::lfu,
          ExpertPlanPolicy::decayed_heat, ExpertPlanPolicy::cost_per_byte}) {
        TraceCostPlanReplayReport report = seed;
        report.total.plan.policy = policy;
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.total.plan.policy == policy);
    }
    for (ExpertPlanReason reason :
         {ExpertPlanReason::legacy, ExpertPlanReason::accept, ExpertPlanReason::no_gain,
          ExpertPlanReason::insufficient_stats, ExpertPlanReason::kv_pressure,
          ExpertPlanReason::link_pressure, ExpertPlanReason::cooldown,
          ExpertPlanReason::protected_expert, ExpertPlanReason::stale_generation,
          ExpertPlanReason::budget}) {
        TraceCostPlanReplayReport report = seed;
        report.total.plan.reason = reason;
        if (!report.total.plan.shortlist.empty()) {
            report.total.plan.shortlist[0].reason = reason;
        }
        const TraceCostPlanReplayReport out = roundtrip(report);
        CHECK(out.total.plan.reason == reason);
        if (!out.total.plan.shortlist.empty()) {
            CHECK(out.total.plan.shortlist[0].reason == reason);
        }
    }
}

int main() {
    ++g_run;
    test_positive_roundtrip_variants();
    ++g_run;
    test_large_arrays_unicode_and_special_doubles();
    ++g_run;
    test_cap_and_structure_boundaries();
    ++g_run;
    test_negative_matrix();
    ++g_run;
    test_enum_token_roundtrips();
    if (g_fail == 0) {
        std::printf("trace_cost_plan_decode_test: %d/%d PASS\n", g_run, g_run);
        return 0;
    }
    std::printf("trace_cost_plan_decode_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
