// tests/core/cbo07_regime_prediction_cli_test.cpp - offline host-only tests for
// the CBO-07 Stage C2 reproducible raw-plan prediction CLI.
//
// The test generates eight canonical fit reports and eight canonical raw plan
// replay reports through the accepted in-memory builders (no trace/plan fixture
// files are checked in), writes them to a temporary directory and runs the real
// CLI binary: deterministic canonical stdout, exit-code contract, explicit
// file-size bounds before allocation, explicit plan array/string bounds,
// non-canonical/tampered input rejection and provenance fail-closed behavior.
#include "basalt/core/cbo07_regime_prediction.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_cost_plan_replay.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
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
            return 1;                                                         \
        }                                                                     \
    } while (0)

constexpr std::array<const char*, 8> kRegimeNames{"c1", "c2", "c3", "c4",
                                                  "c5", "c6", "c7", "c8"};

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
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1", "topo-synth-1",
                         "run-c" + std::to_string(regime + 1)};
}

static TraceExpectation make_expectation(const TraceIdentity& identity) {
    TraceExpectation expected;
    expected.identity = identity;
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static ExpertHeatConfig make_heat() { return ExpertHeatConfig{10, 30, 2, 4}; }

static TraceRound round_of(uint64_t request, uint32_t layer, ExpertPhase phase, uint64_t round_id,
                           std::optional<uint64_t> elapsed) {
    TraceRound round;
    round.request_seq = request;
    round.layer_id = layer;
    round.phase = phase;
    round.round_id = round_id;
    round.elapsed_ns = elapsed;
    return round;
}

static TraceEvent event_of(uint64_t request, uint32_t layer, ExpertPhase phase, uint64_t round_id,
                           uint32_t expert, uint64_t rows) {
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

// Six requests (split 50/33/17 -> 3/1/2) on one decode stream: req1 routes experts
// 0(2 rows) and 1(1 row), req2 expert 0(3), req3 empty, req4 expert 1(4), req5 expert
// 0(1), req6 expert 1(2).
static TraceLog make_manual_trace() {
    TraceLog log;
    for (uint64_t r = 1; r <= 6; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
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

static KernelStats make_kernel(const KernelKey& key, bool supported, uint64_t p50, uint64_t p95,
                               uint64_t launch, uint64_t workspace) {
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

static LinkKey make_link_key(const std::string& src, const std::string& dst, TransferPathKind path,
                             uint64_t bucket) {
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
    return make_kernel_key("GPU-a", 101, 201, ExpertPhase::decode, 11, QuantFormat::mx_fp4, 4);
}
static LinkKey host_key() { return make_link_key("CPU-NUMA0", "GPU-a", TransferPathKind::pinned, 1024); }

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

static Cbo07RegimeTable make_regime_table(const TraceLog& log) {
    AblationFitRequest req;
    req.replay = make_config();
    req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    req.catalog = {
        AblationExpertSpec{0, 0, 100, 1.0},
        AblationExpertSpec{0, 1, 200, 1.0},
    };
    AblationCandidateSpec nocache;
    nocache.candidate_id = "nocache";
    nocache.policy.policy = AblationPolicy::no_cache;
    nocache.policy.capacity_bytes = 250;
    AblationCandidateSpec lru;
    lru.candidate_id = "lru";
    lru.policy.policy = AblationPolicy::lru;
    lru.policy.capacity_bytes = 250;
    req.candidates = {nocache, lru};
    std::vector<Cbo07RegimeTableEntry> entries;
    for (unsigned r = 0; r < 8; ++r) {
        Cbo07RegimeTableEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(r);
        entry.baseline_candidate_index = 0;
        std::string err;
        if (!fit_placement_ablation(log, make_expectation(make_identity(r)), req, "trace",
                                    false, entry.fit, err)) {
            CHECK(false);
            return {};
        }
        CHECK(err.empty());
        entries.push_back(std::move(entry));
    }
    Cbo07RegimeTable table;
    std::string err;
    if (!build_cbo07_regime_table(entries, table, err)) {
        CHECK(false);
        return {};
    }
    CHECK(err.empty());
    return table;
}

static TraceCostPlanReplayReport make_plan_report(const TraceLog& log,
                                                  const TraceIdentity& identity,
                                                  double min_confidence = 0.1,
                                                  bool host_copy = true,
                                                  bool with_local = true) {
    TraceCostPlanReplayReport report;
    std::string err;
    if (!replay_trace_cost_plan(log, make_expectation(identity),
                               base_request(min_confidence, host_copy),
                               make_system_snapshot_for(identity, with_local), "trace", false,
                               report, err)) {
        CHECK(false);
        return {};
    }
    CHECK(err.empty());
    return report;
}

static std::vector<Cbo07RegimePredictionEntry> make_entries(const TraceLog& log,
                                                            double min_confidence = 0.1,
                                                            bool host_copy = true,
                                                            bool with_local = true) {
    std::vector<Cbo07RegimePredictionEntry> entries;
    for (unsigned r = 0; r < 8; ++r) {
        Cbo07RegimePredictionEntry entry;
        entry.regime = static_cast<CboConcurrencyRegime>(r);
        entry.plan = make_plan_report(log, make_identity(r), min_confidence, host_copy,
                                      with_local);
        entries.push_back(std::move(entry));
    }
    return entries;
}


struct CliFixture {
    std::array<std::string, 8> fit_json;
    std::array<std::string, 8> plan_json;
    std::string expected;
};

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
    for (char c : text) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

static bool build_fixture(CliFixture& fx) {
    const TraceLog log = make_manual_trace();
    AblationFitRequest req;
    req.replay = make_config();
    req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    req.catalog = {
        AblationExpertSpec{0, 0, 100, 1.0},
        AblationExpertSpec{0, 1, 200, 1.0},
    };
    AblationCandidateSpec nocache;
    nocache.candidate_id = "nocache";
    nocache.policy.policy = AblationPolicy::no_cache;
    nocache.policy.capacity_bytes = 250;
    AblationCandidateSpec lru;
    lru.candidate_id = "lru";
    lru.policy.policy = AblationPolicy::lru;
    lru.policy.capacity_bytes = 250;
    req.candidates = {nocache, lru};
    for (unsigned r = 0; r < 8; ++r) {
        AblationFitReport fit;
        std::string err;
        if (!fit_placement_ablation(log, make_expectation(make_identity(r)), req,
                                    "trace", false, fit, err)) {
            return false;
        }
        fx.fit_json[r] = render_placement_ablation_fit_json(fit);
        const TraceCostPlanReplayReport plan = make_plan_report(log, make_identity(r));
        if (plan.identity.run_id.empty()) return false;
        fx.plan_json[r] = render_trace_cost_plan_replay_json(plan);
    }
    const Cbo07RegimeTable table = make_regime_table(log);
    if (table.rows.size() != 8) return false;
    Cbo07RegimePredictionReport report;
    std::string err;
    if (!build_cbo07_regime_prediction(table, make_entries(log), report, err)) {
        return false;
    }
    fx.expected = render_cbo07_regime_prediction_json(report);
    return !fx.expected.empty();
}

struct RunResult {
    int rc = -1;
    std::string out;
    std::string err;
};

static RunResult run_cli(const std::string& cli, const std::vector<std::string>& args,
                         const fs::path& dir, int& seq) {
    const fs::path out_path =
        dir / ("stdout-" + std::to_string(seq) + ".txt");
    const fs::path err_path =
        dir / ("stderr-" + std::to_string(seq) + ".txt");
    ++seq;
    std::string cmd = shell_quote(cli);
    for (const std::string& arg : args) cmd += " " + shell_quote(arg);
    cmd += " >" + shell_quote(out_path.string()) + " 2>" +
           shell_quote(err_path.string());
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

static std::vector<std::string> valid_args(
    const std::array<fs::path, 8>& fit_paths,
    const std::array<fs::path, 8>& plan_paths, size_t max_report_bytes,
    size_t max_plan_bytes, size_t max_plan_array_items,
    size_t max_plan_string_bytes) {
    std::vector<std::string> args = {
        "--max-report-bytes", std::to_string(max_report_bytes),
        "--max-plan-bytes", std::to_string(max_plan_bytes),
        "--max-plan-array-items", std::to_string(max_plan_array_items),
        "--max-plan-string-bytes", std::to_string(max_plan_string_bytes)};
    for (size_t i = 0; i < 8; ++i) {
        args.push_back(std::string("--fit-") + kRegimeNames[i]);
        args.push_back(fit_paths[i].string());
        args.push_back(std::string("--baseline-") + kRegimeNames[i]);
        args.push_back("0");
    }
    for (size_t i = 0; i < 8; ++i) {
        args.push_back(std::string("--plan-") + kRegimeNames[i]);
        args.push_back(plan_paths[i].string());
    }
    return args;
}

static bool replace_option(std::vector<std::string>& args,
                           const std::string& key, const std::string& value) {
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

static bool get_option(const std::vector<std::string>& args, const std::string& key,
                       std::string& value) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key) {
            value = args[i + 1];
            return true;
        }
    }
    return false;
}

static bool swap_option_values(std::vector<std::string>& args, const std::string& key_a,
                               const std::string& key_b) {
    size_t ia = args.size(), ib = args.size();
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key_a) ia = i + 1;
        if (args[i] == key_b) ib = i + 1;
    }
    if (ia == args.size() || ib == args.size()) return false;
    std::swap(args[ia], args[ib]);
    return true;
}

static void expect_fail(const RunResult& r, int expected_rc, const char* label) {
    if (r.rc != expected_rc || !r.out.empty() || r.err.empty()) {
        std::fprintf(stderr,
                     "FAIL %s: rc=%d expected=%d stdout=%zu stderr=%zu\n", label,
                     r.rc, expected_rc, r.out.size(), r.err.size());
        ++g_fail;
    }
}

int main(int argc, char** argv) {
    std::string cli;
    if (argc >= 2) {
        cli = argv[1];
    } else {
        cli = (fs::path(argv[0]).parent_path() / "cbo07_regime_prediction_cli")
                  .string();
    }
    if (!fs::exists(cli)) {
        std::fprintf(stderr, "FAIL cli binary not found: %s\n", cli.c_str());
        return 1;
    }

    CliFixture fx;
    if (!build_fixture(fx)) {
        std::fprintf(stderr, "FAIL fixture setup\n");
        return 1;
    }

    const fs::path dir =
        fs::path(BASALT_TEST_TMPDIR) /
        ("cbo07_prediction_cli_test_" +
         std::to_string(static_cast<unsigned long long>(
             std::chrono::steady_clock::now().time_since_epoch().count())));
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "FAIL temp dir: %s\n", ec.message().c_str());
        return 1;
    }

    std::array<fs::path, 8> fit_paths;
    std::array<fs::path, 8> plan_paths;
    size_t max_fit_size = 0;
    size_t max_plan_size = 0;
    for (size_t i = 0; i < 8; ++i) {
        fit_paths[i] = dir / (std::string("fit-") + kRegimeNames[i] + ".json");
        plan_paths[i] = dir / (std::string("plan-") + kRegimeNames[i] + ".json");
        if (!write_text(fit_paths[i], fx.fit_json[i]) ||
            !write_text(plan_paths[i], fx.plan_json[i])) {
            std::fprintf(stderr, "FAIL cannot write fixture files\n");
            return 1;
        }
        max_fit_size = std::max(max_fit_size, fx.fit_json[i].size());
        max_plan_size = std::max(max_plan_size, fx.plan_json[i].size());
    }
    const size_t fit_c1_size = fx.fit_json[0].size();
    const size_t plan_c1_size = fx.plan_json[0].size();

    int seq = 0;
    const std::vector<std::string> base =
        valid_args(fit_paths, plan_paths, max_fit_size, max_plan_size, 1024, 62);

    // Valid deterministic output matches the accepted in-memory builder.
    const RunResult ok1 = run_cli(cli, base, dir, seq);
    CHECK(ok1.rc == 0);
    CHECK(ok1.err.empty());
    CHECK(ok1.out == fx.expected);
    CHECK(ok1.out.find("\"schema\":\"cbo07-regime-prediction-v1\"") !=
          std::string::npos);
    CHECK(ok1.out.find("\"regime_count\":8") != std::string::npos);
    CHECK(ok1.out.back() == '\n');
    const RunResult ok2 = run_cli(cli, base, dir, seq);
    CHECK(ok2.rc == 0);
    CHECK(ok2.err.empty());
    CHECK(ok2.out == ok1.out);

    // Exact explicit plan string cap (fixed 62-byte scope literal) passes.
    {
        auto args = base;
        CHECK(replace_option(args, "--max-plan-string-bytes", "62"));
        const RunResult r = run_cli(cli, args, dir, seq);
        CHECK(r.rc == 0 && r.err.empty() && r.out == fx.expected);
    }

    // --help / -h alone exit 0 with usage on stdout and empty stderr.
    for (const char* flag : {"--help", "-h"}) {
        const RunResult r = run_cli(cli, {flag}, dir, seq);
        CHECK(r.rc == 0);
        CHECK(r.err.empty());
        CHECK(r.out.find("usage: cbo07_regime_prediction_cli") != std::string::npos);
    }

    // Argument grammar / missing / duplicate / unknown / positional failures.
    {
        auto args = base;
        args.push_back("--help");
        expect_fail(run_cli(cli, args, dir, seq), 2, "help_with_options");
    }
    {
        auto args = base;
        args.push_back("--unknown");
        args.push_back("x");
        expect_fail(run_cli(cli, args, dir, seq), 2, "unknown_option");
    }
    {
        auto args = base;
        args.push_back("extra");
        expect_fail(run_cli(cli, args, dir, seq), 2, "positional_option");
    }
    {
        auto args = base;
        args.push_back("--max-plan-bytes");
        args.push_back("10");
        expect_fail(run_cli(cli, args, dir, seq), 2, "duplicate_option");
    }
    for (const char* key : {"--fit-c8", "--baseline-c8", "--plan-c8",
                            "--max-report-bytes", "--max-plan-bytes",
                            "--max-plan-array-items", "--max-plan-string-bytes"}) {
        auto args = base;
        REQUIRE(remove_option(args, key));
        expect_fail(run_cli(cli, args, dir, seq), 2, key);
    }

    // Malformed/zero numeric limits and baseline indices exit 2.
    for (const char* key : {"--max-report-bytes", "--max-plan-bytes",
                            "--max-plan-array-items", "--max-plan-string-bytes"}) {
        for (const char* bad : {"0", "abc", "-1", "+5", "01", "1.0"}) {
            auto args = base;
            REQUIRE(replace_option(args, key, bad));
            expect_fail(run_cli(cli, args, dir, seq), 2, key);
        }
    }
    for (const char* bad : {"abc", "-1", "+1", "01", "1.0"}) {
        auto args = base;
        REQUIRE(replace_option(args, "--baseline-c1", bad));
        expect_fail(run_cli(cli, args, dir, seq), 2, "malformed_baseline");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--baseline-c1", "99"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "baseline_out_of_range");
    }

    // Missing files and explicit size bounds fail rc1 with empty stdout.
    {
        auto args = base;
        REQUIRE(replace_option(args, "--fit-c1", (dir / "missing-fit.json").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_fit");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--plan-c1", (dir / "missing-plan.json").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_plan");
    }
    {
        auto args = base;
        REQUIRE(fit_c1_size > 1);
        REQUIRE(replace_option(args, "--max-report-bytes",
                               std::to_string(fit_c1_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "fit_over_max_report_bytes");
    }
    {
        auto args = base;
        REQUIRE(plan_c1_size > 1);
        REQUIRE(replace_option(args, "--max-plan-bytes",
                               std::to_string(plan_c1_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "plan_over_max_plan_bytes");
    }
    // Exact plan byte size for c1 still passes (all plans fit max_plan_size).
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-plan-bytes", std::to_string(max_plan_size)));
        const RunResult r = run_cli(cli, args, dir, seq);
        CHECK(r.rc == 0 && r.err.empty() && r.out == fx.expected);
    }

    // Explicit plan array/string limits are wired to the bounded decoder.
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-plan-array-items", "1"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "plan_array_cap");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-plan-string-bytes", "61"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "plan_string_cap");
    }

    // Non-canonical tampered fit/plan files fail closed.
    {
        std::string tampered = fx.fit_json[0];
        const size_t pos = tampered.find("\"schema\":");
        REQUIRE(pos != std::string::npos);
        tampered.insert(pos + 9, " ");
        const fs::path bad_fit = dir / "tampered-fit-c1.json";
        REQUIRE(write_text(bad_fit, tampered));
        auto args = base;
        REQUIRE(replace_option(args, "--fit-c1", bad_fit.string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "noncanonical_fit");
    }
    {
        std::string tampered = fx.plan_json[0];
        const size_t pos = tampered.find("\"schema\":");
        REQUIRE(pos != std::string::npos);
        tampered.insert(pos + 9, " ");
        const fs::path bad_plan = dir / "tampered-plan-c1.json";
        REQUIRE(write_text(bad_plan, tampered));
        auto args = base;
        REQUIRE(replace_option(args, "--plan-c1", bad_plan.string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "noncanonical_plan");
    }
    // Canonical plans swapped across regimes decode but fail provenance join.
    {
        auto args = base;
        REQUIRE(swap_option_values(args, "--plan-c1", "--plan-c2"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "swapped_plan_provenance");
    }

    fs::remove_all(dir, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("cbo07_regime_prediction_cli_test: all checks passed\n");
    return 0;
}
