// tests/core/qwen4_measured_cost_input_test.cpp - host-only checks for the
// bounded CBO-06 Qwen4 measured-cost canonical input codec.
#include "basalt/core/qwen4_measured_cost_input.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
            return;                                                           \
        }                                                                     \
    } while (0)

static Qwen4TierViewInput base_view() {
    Qwen4TierViewInput v;
    v.layers = 2;
    v.experts = 3;
    v.adapt_decay = 0.85;
    v.peer_adapt_decay_given = false;
    v.peer_adapt_decay = -1.0;
    v.model_id = "model-hash-test";
    v.layout_id = "layout-test-1";
    v.stats_epoch = 7;
    v.placement_generation = 11;
    v.usage_generation = 13;
    v.stats_generation = 17;
    v.budget_generation = 19;
    v.usage = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    v.main.device_id = "GPU-aaaa-uuid";
    v.main.residency = {0, kQwen4NotResident, 2, kQwen4NotResident, 4, kQwen4NotResident};
    v.main.alloc_bytes = {100, 200, 300, 400, 500, 600};
    v.peers.resize(1);
    v.peers[0].device_id = "GPU-bbbb-uuid";
    v.peers[0].residency.assign(6, kQwen4NotResident);
    v.peers[0].alloc_bytes = {100, 200, 300, 400, 500, 600};
    return v;
}

static Qwen4MeasuredCostConfig config_for(const Qwen4TierViewInput& v) {
    ExpertPlanConfig plan;
    plan.policy = ExpertPlanPolicy::legacy_lru;
    plan.capacity_bytes = 1200;
    plan.shortlist_limit = 8;
    plan.max_admissions = 4;
    plan.max_migration_bytes = 2048;
    plan.admit_hysteresis_ns = 5.0;
    plan.evict_hysteresis_ns = 2.0;
    plan.link_pressure = false;
    Qwen4MeasuredCostConfig c;
    c.adapter.plan = plan;
    c.adapter.device_id = "GPU-aaaa-uuid";
    c.adapter.replay_fitted_policy = true;
    c.adapter.expected_stats_generation = v.stats_generation;
    c.adapter.expected_budget_generation = v.budget_generation;
    c.estimator.min_confidence = 0.5;
    c.demand.fast_rounds_weight = 1.0;
    c.demand.layer_prior_rows_per_round = 1.0;
    c.demand.prior_strength = 1.0;
    c.demand.forecast_horizon_rounds = 10;
    c.demand.cold_per_request_probability = 0.0;
    c.demand.cold_requests = 0;
    c.demand.min_confidence = 0.5;
    c.phase = ExpertPhase::decode;
    c.route_template.model_id = "model-hash-test";
    c.route_template.phase = ExpertPhase::decode;
    c.route_template.tensor_layout_id = 1;
    c.route_template.quant_format = QuantFormat::bf16;
    c.route_template.rows_bucket = 1;
    c.route_template.local_device_id = "GPU-aaaa-uuid";
    c.route_template.local_kernel_id = 11;
    c.route_template.local_operation = 3;
    c.route_template.host_copy_enabled = true;
    c.route_template.host_to_local.enabled = true;
    c.route_template.host_to_local.key.src_device_id = "CPU-NUMA0";
    c.route_template.host_to_local.key.dst_device_id = "GPU-aaaa-uuid";
    c.route_template.host_to_local.key.path_kind = TransferPathKind::pinned;
    c.route_template.host_to_local.key.size_bucket_bytes = 1024;
    c.route_template.host_to_local.key.contention_regime = ContentionRegime::isolated;
    c.route_template.host_to_local.bytes = 128;
    c.route_template.host_to_local.extra_ns = 5;
    c.route_template.host_unpack_ns = 300;
    c.expected_stats_generation = 4;
    c.expected_stats_epoch = 2;
    c.expected_system_generation = 6;
    c.expected_system_stats_epoch = 3;
    return c;
}

static Qwen4MeasuredCostInputBundle make_bundle() {
    Qwen4MeasuredCostInputBundle bundle;
    bundle.owner = base_view();
    bundle.config = config_for(bundle.owner);
    bundle.snapshot_identity.model_id = "model-hash-test";
    bundle.snapshot_identity.pack_sha256 = "pack-dry-1";
    bundle.snapshot_identity.engine_commit = "engine-dry";
    bundle.snapshot_identity.topology_hash = "topo-dry";
    bundle.snapshot_identity.run_id = "run-dry-1";
    bundle.stats_expected_epoch = 2;
    bundle.stats_expected_placement_generation = 11;
    bundle.system_expected_epoch = 3;
    bundle.system_expected_placement_generation = 13;
    return bundle;
}

static Qwen4MeasuredCostInputLimits base_limits() {
    return Qwen4MeasuredCostInputLimits{size_t{1} << 20, 64, 128};
}

static bool replace_first(std::string& text, const std::string& from, const std::string& to) {
    const size_t pos = text.find(from);
    if (pos == std::string::npos) return false;
    text.replace(pos, from.size(), to);
    return true;
}

static bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

static StatsSnapshot make_stats() {
    std::vector<ExpertStats> experts;
    for (uint32_t layer = 0; layer < 2; ++layer) {
        for (uint32_t expert = 0; expert < 3; ++expert) {
            ExpertStats row;
            row.layer_id = layer;
            row.expert_id = expert;
            row.phase = ExpertPhase::decode;
            row.selected_rows_total = 10;
            row.selected_rounds_total = layer == 0 ? 5 : 2;
            row.compute_rows_total = 10;
            row.last_used_round = layer == 0 ? 10 : 5;
            row.heat_rounds_fast = 4.0;
            row.alloc_bytes = 100 + 100 * (layer * 3 + expert);
            row.sample_count = 3;
            row.confidence = 0.8;
            experts.push_back(row);
        }
    }
    std::vector<ExpertRoundStats> rounds;
    rounds.push_back(ExpertRoundStats{0, ExpertPhase::decode, 10, std::nullopt});
    rounds.push_back(ExpertRoundStats{1, ExpertPhase::decode, 5, std::nullopt});
    return StatsSnapshot(4, 2, 0, std::move(experts), std::move(rounds));
}

static LinkStats host_link_stats() {
    LinkStats row;
    row.stats_epoch = 3;
    row.topology_hash = "topo-dry";
    row.src_device_id = "CPU-NUMA0";
    row.dst_device_id = "GPU-aaaa-uuid";
    row.path_kind = TransferPathKind::pinned;
    row.size_bucket_bytes = 1024;
    row.contention_regime = ContentionRegime::isolated;
    row.p2p_supported = false;
    row.pinned_supported = true;
    row.negotiated_gen = 4;
    row.negotiated_lanes = 8;
    row.measured_bytes = 256;
    row.sample_count = 2;
    row.latency_ns_p50 = 100;
    row.latency_ns_p95 = 200;
    row.bandwidth_bytes_per_s_p50 = 2.0e9;
    row.bandwidth_bytes_per_s_p10 = 1.0e9;
    row.queue_wait_ns_p95 = 10;
    row.host_stage_bytes = 256;
    row.in_flight_bytes = 256;
    row.active_transfers = 1;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static KernelStats local_kernel_stats() {
    KernelStats row;
    row.stats_epoch = 3;
    row.engine_commit = "engine-dry";
    row.topology_hash = "topo-dry";
    row.device_id = "GPU-aaaa-uuid";
    row.model_id = "model-hash-test";
    row.kernel_id = 11;
    row.operation = 3;
    row.phase = ExpertPhase::decode;
    row.tensor_layout_id = 1;
    row.quant_format = QuantFormat::bf16;
    row.rows_bucket = 1;
    row.shape_id = 0;
    row.hidden_dim = 512;
    row.intermediate_dim = 1024;
    row.sample_count = 2;
    row.time_ns_p50 = 11000;
    row.time_ns_p95 = 12000;
    row.bandwidth_bytes_per_s = 1.0e9;
    row.measured_flops_per_s = 2.0e12;
    row.workspace_bytes = 0;
    row.launch_ns = 500;
    row.occupancy_ratio_sampled = 0.6;
    row.quality_gate_id = 7;
    row.supported = true;
    row.last_sample_ns = 1000;
    row.valid = true;
    return row;
}

static SystemStatsSnapshot make_system() {
    std::vector<LinkStats> links;
    std::vector<KernelStats> kernels;
    links.push_back(host_link_stats());
    kernels.push_back(local_kernel_stats());
    return SystemStatsSnapshot(6, 3, 0, "topo-dry", "engine-dry", std::move(links),
                               std::move(kernels));
}

static void canonical_roundtrip_and_schema() {
    ++g_run;
    const Qwen4MeasuredCostInputBundle bundle = make_bundle();
    const Qwen4MeasuredCostInputLimits limits = base_limits();
    std::string out1;
    std::string out2;
    std::string err;

    REQUIRE(render_qwen4_measured_cost_input_json(bundle, limits, out1, err));
    CHECK(err.empty());
    CHECK(std::string(qwen4_measured_cost_input_schema_version()) ==
          "cbo06-qwen4-measured-cost-input-v1");
    CHECK(kQwen4MeasuredCostInputMaxDepth == 8);
    CHECK(out1.size() > 1);
    CHECK(out1.back() == '\n');
    CHECK(out1.find('\n') == out1.size() - 1);
    CHECK(out1.find('\r') == std::string::npos);
    const std::string root_prefix =
        "{\"schema\":\"cbo06-qwen4-measured-cost-input-v1\","
        "\"kind\":\"qwen4-measured-cost-input\","
        "\"scope\":\"offline-cpu-dry-no-hardware-tps\",\"owner\":{\"layers\":2,"
        "\"experts\":3,\"adapt_decay\":0.85,\"peer_adapt_decay_given\":false,"
        "\"peer_adapt_decay\":-1,\"model_id\":\"model-hash-test\","
        "\"layout_id\":\"layout-test-1\",\"stats_epoch\":7,"
        "\"placement_generation\":11,\"usage_generation\":13,"
        "\"stats_generation\":17,\"budget_generation\":19,"
        "\"usage\":[1,2,3,4,5,6],\"peer_usage\":[],\"main\":{\"device_id\":"
        "\"GPU-aaaa-uuid\",\"residency\":[0,-1,2,-1,4,-1],";
    CHECK(out1.compare(0, root_prefix.size(), root_prefix) == 0);
    CHECK(contains(out1, "\"pinned_mask\":[],\"protected_mask\":[],\"in_use_mask\":[],"
                          "\"pending_mask\":[],\"inflight_mask\":[],\"evicting_mask\":[],"
                          "\"xq_mask\":[],\"cooldown_mask\":[],\"alloc_bytes\":"
                          "[100,200,300,400,500,600],\"profile_rank\":[]}"));
    CHECK(contains(out1, "\"main\":{\"device_id\":\"GPU-aaaa-uuid\""));
    CHECK(contains(out1, "\"peers\":[{\"device_id\":\"GPU-bbbb-uuid\",\"residency\":"
                          "[-1,-1,-1,-1,-1,-1]"));
    CHECK(contains(out1, "\"config\":{\"adapter\":{\"plan\":{\"policy\":\"LEGACY_LRU\","
                          "\"capacity_bytes\":1200,\"shortlist_limit\":8,"
                          "\"max_admissions\":4,\"max_migration_bytes\":2048,"
                          "\"admit_hysteresis_ns\":5,\"evict_hysteresis_ns\":2,"
                          "\"time_fast_weight\":0,\"time_slow_weight\":0,"
                          "\"rounds_fast_weight\":0,\"rounds_slow_weight\":0,"
                          "\"link_pressure\":false},\"device_id\":\"GPU-aaaa-uuid\","
                          "\"replay_fitted_policy\":true,"
                          "\"expected_stats_generation\":17,"
                          "\"expected_budget_generation\":19},\"estimator\":"
                          "{\"min_confidence\":0.5},\"demand\":{\"fast_time_weight\":0,"
                          "\"slow_time_weight\":0,\"fast_rounds_weight\":1,"
                          "\"slow_rounds_weight\":0,\"layer_prior_rows_per_round\":1,"
                          "\"prior_strength\":1,\"forecast_horizon_rounds\":10,"
                          "\"cold_per_request_probability\":0,\"cold_requests\":0,"
                          "\"min_confidence\":0.5},\"phase\":\"decode\","
                          "\"route_template\":{\"model_id\":\"model-hash-test\","
                          "\"phase\":\"decode\",\"tensor_layout_id\":1,"
                          "\"quant_format\":\"bf16\",\"rows_bucket\":1,\"shape_id\":0,"
                          "\"local_device_id\":\"GPU-aaaa-uuid\",\"local_kernel_id\":11,"
                          "\"local_operation\":3,\"peer_device_id\":\"\","
                          "\"peer_kernel_id\":0,\"peer_operation\":0,"
                          "\"cpu_device_id\":\"\",\"cpu_kernel_id\":0,"
                          "\"cpu_operation\":0,\"host_copy_enabled\":true,"
                          "\"peer_execution_enabled\":false,"
                          "\"peer_weight_copy_enabled\":false,"
                          "\"cpu_execution_enabled\":false,\"cpu_supported\":false,"
                          "\"host_to_local\":{\"enabled\":true,\"key\":{"
                          "\"src_device_id\":\"CPU-NUMA0\",\"dst_device_id\":"
                          "\"GPU-aaaa-uuid\",\"path_kind\":\"pinned\","
                          "\"size_bucket_bytes\":1024,\"contention_regime\":\"isolated\"},"
                          "\"bytes\":128,\"extra_ns\":5},"));
    CHECK(contains(out1, "\"snapshots\":{\"identity\":{\"model_id\":\"model-hash-test\","
                          "\"pack_sha256\":\"pack-dry-1\",\"engine_commit\":\"engine-dry\","
                          "\"topology_hash\":\"topo-dry\",\"run_id\":\"run-dry-1\"},"
                          "\"expert\":{\"stats_epoch\":2,\"placement_generation\":11},"
                          "\"system\":{\"stats_epoch\":3,\"placement_generation\":13}}}"));

    std::string out_again;
    REQUIRE(render_qwen4_measured_cost_input_json(bundle, limits, out_again, err));
    CHECK(out_again == out1);
    CHECK(err.empty());

    Qwen4MeasuredCostInputBundle decoded;
    err = "old";
    REQUIRE(decode_qwen4_measured_cost_input_json(out1, limits, decoded, err));
    CHECK(err.empty());
    CHECK(decoded.owner.layers == 2);
    CHECK(decoded.owner.experts == 3);
    CHECK(decoded.owner.adapt_decay == 0.85);
    CHECK(decoded.owner.peer_adapt_decay_given == false);
    CHECK(decoded.owner.peer_adapt_decay == -1.0);
    CHECK(decoded.owner.model_id == "model-hash-test");
    CHECK(decoded.owner.layout_id == "layout-test-1");
    CHECK(decoded.owner.stats_epoch == 7);
    CHECK(decoded.owner.placement_generation == 11);
    CHECK(decoded.owner.usage_generation == 13);
    CHECK(decoded.owner.stats_generation == 17);
    CHECK(decoded.owner.budget_generation == 19);
    CHECK(decoded.owner.usage.size() == 6);
    CHECK(decoded.owner.usage[5] == 6.0f);
    CHECK(decoded.owner.peer_usage.empty());
    CHECK(decoded.owner.main.residency[1] == kQwen4NotResident);
    CHECK(decoded.owner.main.alloc_bytes[3] == 400);
    CHECK(decoded.owner.peers.size() == 1);
    CHECK(decoded.owner.peers[0].device_id == "GPU-bbbb-uuid");
    CHECK(decoded.owner.alloc_bytes == nullptr);
    CHECK(decoded.config.adapter.plan.policy == ExpertPlanPolicy::legacy_lru);
    CHECK(decoded.config.adapter.plan.shortlist_limit == 8);
    CHECK(decoded.config.adapter.replay_fitted_policy == true);
    CHECK(decoded.config.estimator.min_confidence == 0.5);
    CHECK(decoded.config.demand.forecast_horizon_rounds == 10);
    CHECK(decoded.config.phase == ExpertPhase::decode);
    CHECK(decoded.config.route_template.quant_format == QuantFormat::bf16);
    CHECK(decoded.config.route_template.host_to_local.enabled == true);
    CHECK(decoded.config.route_template.host_to_local.key.path_kind ==
          TransferPathKind::pinned);
    CHECK(decoded.config.route_template.host_to_local.key.contention_regime ==
          ContentionRegime::isolated);
    CHECK(decoded.config.route_template.host_unpack_ns == 300);
    CHECK(decoded.config.expected_stats_generation == 4);
    CHECK(decoded.config.expected_stats_epoch == 2);
    CHECK(decoded.config.expected_system_generation == 6);
    CHECK(decoded.config.expected_system_stats_epoch == 3);
    CHECK(decoded.snapshot_identity.model_id == "model-hash-test");
    CHECK(decoded.snapshot_identity.pack_sha256 == "pack-dry-1");
    CHECK(decoded.snapshot_identity.engine_commit == "engine-dry");
    CHECK(decoded.snapshot_identity.topology_hash == "topo-dry");
    CHECK(decoded.snapshot_identity.run_id == "run-dry-1");
    CHECK(decoded.stats_expected_epoch == 2);
    CHECK(decoded.stats_expected_placement_generation == 11);
    CHECK(decoded.system_expected_epoch == 3);
    CHECK(decoded.system_expected_placement_generation == 13);

    std::string rerendered;
    std::string decode2_canonical;
    REQUIRE(render_qwen4_measured_cost_input_json(decoded, limits, rerendered, err));
    CHECK(rerendered == out1);
    Qwen4MeasuredCostInputBundle decoded2;
    REQUIRE(decode_qwen4_measured_cost_input_json(out1, limits, decoded2, err));
    REQUIRE(render_qwen4_measured_cost_input_json(decoded2, limits, decode2_canonical, err));
    CHECK(decode2_canonical == out1);
}

static void negative_tamper_cases() {
    ++g_run;
    const Qwen4MeasuredCostInputBundle bundle = make_bundle();
    const Qwen4MeasuredCostInputLimits limits = base_limits();
    std::string canonical;
    std::string err;
    REQUIRE(render_qwen4_measured_cost_input_json(bundle, limits, canonical, err));

    auto fails = [&](const std::string& bad) -> bool {
        Qwen4MeasuredCostInputBundle out;
        out.owner.layers = 99;
        out.snapshot_identity.run_id = "stale";
        std::string fail_err = "stale";
        const bool ok = decode_qwen4_measured_cost_input_json(bad, limits, out, fail_err);
        CHECK(!ok);
        CHECK(!fail_err.empty());
        CHECK(out.owner.layers == 0);
        CHECK(out.snapshot_identity.run_id.empty());
        return !ok;
    };

    REQUIRE(fails(canonical.substr(0, canonical.size() - 1)));
    REQUIRE(fails(canonical + "\n"));
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\n", "\r\n"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\n", " \n"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\": 2"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2,", ""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"owner\":{", "\"owner\":{\"extra\":0,"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2,", "\"layers\":2,\"layers\":2,"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2,\"experts\":3",
                              "\"experts\":3,\"layers\":2"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "cbo06-qwen4-measured-cost-input-v1",
                              "cbo06-qwen4-measured-cost-input-v2"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"kind\":\"qwen4-measured-cost-input\"",
                              "\"kind\":\"qwen4-measured-cost-input-x\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"scope\":\"offline-cpu-dry-no-hardware-tps\"",
                              "\"scope\":\"offline-cpu-dry-no-hardware-tp\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"phase\":\"decode\"", "\"phase\":\"bogus\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"quant_format\":\"bf16\"",
                              "\"quant_format\":\"bogus\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"path_kind\":\"pinned\"",
                              "\"path_kind\":\"bogus\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"contention_regime\":\"isolated\"",
                              "\"contention_regime\":\"bogus\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"policy\":\"LEGACY_LRU\"",
                              "\"policy\":\"UNKNOWN\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\":null"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\":02"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\":+2"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\":2.0"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"adapt_decay\":0.85", "\"adapt_decay\":8.5e-1"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"adapt_decay\":0.85", "\"adapt_decay\":0.850"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"peer_adapt_decay\":-1",
                              "\"peer_adapt_decay\":-1.0"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"usage\":[1,2,3,4,5,6]",
                              "\"usage\":[1.0,2,3,4,5,6]"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"usage\":[1,2,3,4,5,6]",
                              "\"usage\":[\"1\",2,3,4,5,6]"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"model-hash-test\"",
                              "\"model\\u002dhash-test\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"model-hash-test\"", "\"model\\/hash-test\""));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "model-hash-test", "model\nhash-test"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "model-hash-test", std::string("model\xffhash-test")));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "model-hash-test",
                              std::string("model\xc0\xafhash-test")));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"peers\":[", "\"peers\":{"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"residency\":[0,-1,2,-1,4,-1]",
                              "\"residency\":[0,-2,2,-1,4,-1]"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"pinned_mask\":[]", "\"pinned_mask\":[2]"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2", "\"layers\":4294967296"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"layers\":2",
                              "\"layers\":[[[[[[[[[2]]]]]]]]]"));
        CHECK(fails(bad));
    }
    {
        std::string bad = canonical;
        REQUIRE(replace_first(bad, "\"schema\":", "\"schema_extra\":"));
        CHECK(fails(bad));
    }

    // Negative zero is canonical for a double field but remains rejected by the
    // accepted adapter validator later (signbit check).
    Qwen4MeasuredCostInputBundle zero_bundle = bundle;
    zero_bundle.owner.peer_adapt_decay = -0.0;
    std::string zero_json;
    REQUIRE(render_qwen4_measured_cost_input_json(zero_bundle, limits, zero_json, err));
    CHECK(contains(zero_json, "\"peer_adapt_decay\":-0"));
    Qwen4MeasuredCostInputBundle zero_decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(zero_json, limits, zero_decoded, err));
    CHECK(zero_decoded.owner.peer_adapt_decay == 0.0);
    CHECK(std::signbit(zero_decoded.owner.peer_adapt_decay));

    // Escaped control bytes emitted by the canonical renderer round-trip.
    Qwen4MeasuredCostInputBundle escaped = bundle;
    escaped.snapshot_identity.run_id = std::string("run\x01\t-dry", 9);
    std::string escaped_json;
    REQUIRE(render_qwen4_measured_cost_input_json(escaped, limits, escaped_json, err));
    CHECK(contains(escaped_json, "run\\u0001\\t-dry"));
    Qwen4MeasuredCostInputBundle escaped_decoded;
    REQUIRE(
        decode_qwen4_measured_cost_input_json(escaped_json, limits, escaped_decoded, err));
    CHECK(escaped_decoded.snapshot_identity.run_id == escaped.snapshot_identity.run_id);

    // Recovery after failure clears error and succeeds.
    Qwen4MeasuredCostInputBundle recovered;
    err = "old";
    REQUIRE(decode_qwen4_measured_cost_input_json(canonical, limits, recovered, err));
    CHECK(err.empty());
    CHECK(recovered.owner.layers == 2);
}

static void limits_and_caps() {
    ++g_run;
    const Qwen4MeasuredCostInputBundle bundle = make_bundle();
    const Qwen4MeasuredCostInputLimits base = base_limits();
    std::string canonical;
    std::string err;
    REQUIRE(render_qwen4_measured_cost_input_json(bundle, base, canonical, err));
    const size_t canonical_size = canonical.size();
    // Base fixture maximum array length is 6 (usage/residency/alloc_bytes) and
    // maximum data string length is 15 ("model-hash-test").
    const size_t max_array_len = 6;
    const size_t max_string_len = 15;

    Qwen4MeasuredCostInputLimits exact{canonical_size, max_array_len, max_string_len};
    std::string rendered;
    REQUIRE(render_qwen4_measured_cost_input_json(bundle, exact, rendered, err));
    CHECK(rendered == canonical);
    Qwen4MeasuredCostInputBundle decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(canonical, exact, decoded, err));
    CHECK(decoded.owner.layers == 2);

    {
        Qwen4MeasuredCostInputLimits low{canonical_size - 1, max_array_len, max_string_len};
        std::string out = "stale";
        std::string fail_err = "old";
        CHECK(!render_qwen4_measured_cost_input_json(bundle, low, out, fail_err));
        CHECK(out.empty());
        CHECK(!fail_err.empty());
        Qwen4MeasuredCostInputBundle out_bundle;
        out_bundle.owner.layers = 99;
        fail_err = "old";
        CHECK(!decode_qwen4_measured_cost_input_json(canonical, low, out_bundle, fail_err));
        CHECK(out_bundle.owner.layers == 0);
        CHECK(!fail_err.empty());
    }
    {
        Qwen4MeasuredCostInputLimits low{canonical_size, max_array_len - 1, max_string_len};
        std::string out = "stale";
        std::string fail_err;
        CHECK(!render_qwen4_measured_cost_input_json(bundle, low, out, fail_err));
        CHECK(out.empty() && !fail_err.empty());
        Qwen4MeasuredCostInputBundle out_bundle;
        fail_err.clear();
        CHECK(!decode_qwen4_measured_cost_input_json(canonical, low, out_bundle, fail_err));
        CHECK(out_bundle.owner.layers == 0 && !fail_err.empty());
    }
    {
        Qwen4MeasuredCostInputLimits low{canonical_size, max_array_len, max_string_len - 1};
        std::string out = "stale";
        std::string fail_err;
        CHECK(!render_qwen4_measured_cost_input_json(bundle, low, out, fail_err));
        CHECK(out.empty() && !fail_err.empty());
        Qwen4MeasuredCostInputBundle out_bundle;
        fail_err.clear();
        CHECK(!decode_qwen4_measured_cost_input_json(canonical, low, out_bundle, fail_err));
        CHECK(out_bundle.owner.layers == 0 && !fail_err.empty());
    }
    {
        const std::vector<Qwen4MeasuredCostInputLimits> zero_limits{
            Qwen4MeasuredCostInputLimits{0, 64, 128},
            Qwen4MeasuredCostInputLimits{size_t{1} << 20, 0, 128},
            Qwen4MeasuredCostInputLimits{size_t{1} << 20, 64, 0}};
        for (const Qwen4MeasuredCostInputLimits& zero : zero_limits) {
            std::string out = "stale";
            std::string fail_err;
            CHECK(!render_qwen4_measured_cost_input_json(bundle, zero, out, fail_err));
            CHECK(out.empty() && !fail_err.empty());
            Qwen4MeasuredCostInputBundle out_bundle;
            out_bundle.owner.layers = 99;
            fail_err.clear();
            CHECK(!decode_qwen4_measured_cost_input_json(canonical, zero, out_bundle,
                                                         fail_err));
            CHECK(out_bundle.owner.layers == 0 && !fail_err.empty());
        }
    }
    {
        Qwen4MeasuredCostInputBundle out_bundle;
        out_bundle.owner.layers = 99;
        std::string fail_err = "old";
        CHECK(!decode_qwen4_measured_cost_input_json("", base, out_bundle, fail_err));
        CHECK(out_bundle.owner.layers == 0);
        CHECK(!fail_err.empty());
    }
}

static void array_shapes_and_over64() {
    ++g_run;
    const Qwen4MeasuredCostInputLimits limits = base_limits();
    std::string err;

    // Optional masks/peer_usage/profile_rank and empty peers.
    Qwen4MeasuredCostInputBundle optional = make_bundle();
    optional.owner.peers.clear();
    optional.owner.peer_usage = {1.5f, 0.25f, 3.0f, 4.0f, 5.0f, 6.0f};
    optional.owner.main.pinned_mask = {1, 0, 1, 0, 1, 0};
    optional.owner.main.protected_mask = {0, 0, 1, 0, 1, 1};
    optional.owner.main.in_use_mask = {0, 1, 0, 0, 0, 0};
    optional.owner.main.pending_mask = {0, 0, 1, 0, 0, 0};
    optional.owner.main.inflight_mask = {0, 0, 0, 1, 0, 0};
    optional.owner.main.evicting_mask = {0, 0, 0, 0, 1, 0};
    optional.owner.main.xq_mask = {0, 0, 0, 0, 0, 1};
    optional.owner.main.cooldown_mask = {1, 1, 0, 0, 0, 0};
    optional.owner.main.profile_rank = {0.5, 1.25, 2.5, 3.75, 4.5, 5.0};
    optional.config.adapter.plan.policy = ExpertPlanPolicy::decayed_heat;
    optional.config.route_template.peer_device_id = "GPU-bbbb-uuid";
    optional.config.route_template.peer_execution_enabled = true;
    optional.config.route_template.local_to_peer.enabled = true;
    optional.config.route_template.local_to_peer.key.src_device_id = "GPU-aaaa-uuid";
    optional.config.route_template.local_to_peer.key.dst_device_id = "GPU-bbbb-uuid";
    optional.config.route_template.local_to_peer.key.path_kind = TransferPathKind::p2p;
    optional.config.route_template.local_to_peer.key.size_bucket_bytes = 2048;
    optional.config.route_template.local_to_peer.key.contention_regime =
        ContentionRegime::full_duplex;
    optional.config.route_template.local_to_peer.bytes = 256;
    optional.config.route_template.local_to_peer.extra_ns = 7;
    std::string json;
    REQUIRE(render_qwen4_measured_cost_input_json(optional, limits, json, err));
    CHECK(contains(json, "\"peers\":[]"));
    CHECK(contains(json, "\"pinned_mask\":[true,false,true,false,true,false]"));
    CHECK(contains(json, "\"profile_rank\":[0.5,1.25,2.5,3.75,4.5,5]"));
    CHECK(contains(json, "\"path_kind\":\"p2p\""));
    CHECK(contains(json, "\"contention_regime\":\"full_duplex\""));
    CHECK(contains(json, "\"policy\":\"DECAYED_HEAT\""));
    Qwen4MeasuredCostInputBundle optional_decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(json, limits, optional_decoded, err));
    CHECK(optional_decoded.owner.main.pinned_mask.size() == 6);
    CHECK(optional_decoded.owner.main.pinned_mask[2] == 1);
    CHECK(optional_decoded.owner.main.profile_rank[1] == 1.25);
    CHECK(optional_decoded.owner.peer_usage.size() == 6);
    CHECK(optional_decoded.owner.peers.empty());
    CHECK(optional_decoded.config.route_template.local_to_peer.key.contention_regime ==
          ContentionRegime::full_duplex);

    // Partial masks (some present, some empty) and exponent spellings round-trip.
    Qwen4MeasuredCostInputBundle partial = make_bundle();
    partial.owner.main.pinned_mask = {1, 0, 1, 0, 1, 0};
    partial.owner.main.profile_rank = {1e20, 0.0, 0.5, 1.0, 2.0, 3.0};
    std::string partial_json;
    REQUIRE(render_qwen4_measured_cost_input_json(partial, limits, partial_json, err));
    CHECK(contains(partial_json, "\"pinned_mask\":[true,false,true,false,true,false],"
                                 "\"protected_mask\":[]"));
    Qwen4MeasuredCostInputBundle partial_decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(partial_json, limits, partial_decoded, err));
    CHECK(partial_decoded.owner.main.pinned_mask.size() == 6);
    CHECK(partial_decoded.owner.main.protected_mask.empty());
    CHECK(partial_decoded.owner.main.profile_rank[0] == 1e20);

    // 70 rows per layer proves the shared 64-item JSON array cap is not used.
    Qwen4MeasuredCostInputBundle big = make_bundle();
    big.owner.layers = 1;
    big.owner.experts = 70;
    big.owner.usage.assign(70, 0.0f);
    for (size_t i = 0; i < 70; ++i) big.owner.usage[i] = static_cast<float>(i) + 0.5f;
    big.owner.peer_usage.clear();
    big.owner.main.residency.assign(70, kQwen4NotResident);
    for (size_t i = 0; i < 70; i += 2) big.owner.main.residency[i] = static_cast<int32_t>(i);
    big.owner.main.alloc_bytes.assign(70, 10);
    big.owner.main.profile_rank.clear();
    big.owner.peers.clear();
    big.owner.main.pinned_mask.clear();
    big.owner.main.protected_mask.clear();
    big.owner.main.in_use_mask.clear();
    big.owner.main.pending_mask.clear();
    big.owner.main.inflight_mask.clear();
    big.owner.main.evicting_mask.clear();
    big.owner.main.xq_mask.clear();
    big.owner.main.cooldown_mask.clear();
    Qwen4MeasuredCostInputLimits big_limits{size_t{1} << 20, 128, 128};
    std::string big_json;
    REQUIRE(render_qwen4_measured_cost_input_json(big, big_limits, big_json, err));
    Qwen4MeasuredCostInputBundle big_decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(big_json, big_limits, big_decoded, err));
    CHECK(big_decoded.owner.usage.size() == 70);
    CHECK(big_decoded.owner.usage[69] == 69.5f);
    CHECK(big_decoded.owner.main.residency.size() == 70);
    CHECK(big_decoded.owner.main.residency[68] == 68);
    CHECK(big_decoded.owner.main.alloc_bytes.size() == 70);

    {
        Qwen4MeasuredCostInputLimits cap69{size_t{1} << 20, 69, 128};
        std::string out = "stale";
        std::string fail_err;
        CHECK(!render_qwen4_measured_cost_input_json(big, cap69, out, fail_err));
        CHECK(out.empty() && !fail_err.empty());
        Qwen4MeasuredCostInputBundle out_bundle;
        fail_err.clear();
        CHECK(!decode_qwen4_measured_cost_input_json(big_json, cap69, out_bundle, fail_err));
        CHECK(out_bundle.owner.layers == 0 && !fail_err.empty());
    }
    {
        Qwen4MeasuredCostInputBundle huge = big;
        huge.owner.layers = 0xffffffffU;
        huge.owner.experts = 2;
        std::string out = "stale";
        std::string fail_err;
        CHECK(!render_qwen4_measured_cost_input_json(huge, big_limits, out, fail_err));
        CHECK(out.empty() && !fail_err.empty());
        std::string bad_json = big_json;
        REQUIRE(replace_first(bad_json, "\"layers\":1,\"experts\":70",
                              "\"layers\":4294967295,\"experts\":2"));
        Qwen4MeasuredCostInputBundle out_bundle;
        fail_err.clear();
        CHECK(!decode_qwen4_measured_cost_input_json(bad_json, big_limits, out_bundle,
                                                     fail_err));
        CHECK(out_bundle.owner.layers == 0 && !fail_err.empty());
    }
}

static void builder_acceptance_and_empty_alloc() {
    ++g_run;
    const Qwen4MeasuredCostInputBundle bundle = make_bundle();
    const Qwen4MeasuredCostInputLimits limits = base_limits();
    std::string json;
    std::string err;
    REQUIRE(render_qwen4_measured_cost_input_json(bundle, limits, json, err));
    Qwen4MeasuredCostInputBundle decoded;
    REQUIRE(decode_qwen4_measured_cost_input_json(json, limits, decoded, err));
    CHECK(decoded.owner.alloc_bytes == nullptr);

    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system();
    Qwen4MeasuredCostResult result;
    err = "old";
    REQUIRE(build_qwen4_measured_cost_plan(decoded.owner, stats, system, decoded.config,
                                           result, err));
    CHECK(err.empty());
    CHECK(result.valid);

    // Empty per-device alloc tables are structurally decodable but fail closed
    // through the accepted builder because the codec never synthesizes a callback.
    Qwen4MeasuredCostInputBundle no_alloc = bundle;
    no_alloc.owner.main.alloc_bytes.clear();
    no_alloc.owner.peers[0].alloc_bytes.clear();
    std::string no_alloc_json;
    REQUIRE(render_qwen4_measured_cost_input_json(no_alloc, limits, no_alloc_json, err));
    Qwen4MeasuredCostInputBundle no_alloc_decoded;
    REQUIRE(
        decode_qwen4_measured_cost_input_json(no_alloc_json, limits, no_alloc_decoded, err));
    CHECK(no_alloc_decoded.owner.main.alloc_bytes.empty());
    CHECK(no_alloc_decoded.owner.alloc_bytes == nullptr);
    Qwen4MeasuredCostResult failed_result;
    err.clear();
    CHECK(!build_qwen4_measured_cost_plan(no_alloc_decoded.owner, stats, system,
                                          no_alloc_decoded.config, failed_result, err));
    CHECK(err == "missing alloc_bytes table and allocator callback");
    CHECK(!failed_result.valid);
}

int main() {
    canonical_roundtrip_and_schema();
    negative_tamper_cases();
    limits_and_caps();
    array_shapes_and_over64();
    builder_acceptance_and_empty_alloc();
    std::printf("qwen4_measured_cost_input_test: %d groups, %d failed\n", g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
