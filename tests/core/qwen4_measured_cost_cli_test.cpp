// tests/core/qwen4_measured_cost_cli_test.cpp - offline host-only tests for the
// CBO-06 Stage I2 bounded Qwen4 measured-cost CLI.
//
// The test generates one canonical input bundle through render_qwen4_measured_
// cost_input_json, exports the accepted expert/system snapshot CSVs through the
// accepted CBO-02/CBO-03 snapshot exporters, writes them to a temporary
// directory and runs the real CLI binary: deterministic canonical stdout equal
// to the accepted report renderer plus one LF, exit-code contract rc0/rc1/rc2,
// explicit file-size/array/string/row/report bounds before allocation,
// snapshot/owner model binding, unknown-cost/low-confidence cases,
// non-canonical/tampered input rejection, missing alloc table and owner scope
// fail-closed behavior.
#include "basalt/core/qwen4_measured_cost_input.hpp"
#include "basalt/core/qwen4_measured_cost_report.hpp"
#include "basalt/core/stats_snapshot_codec.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
            return 1;                                                         \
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

static StatsSnapshot make_low_confidence_stats() {
    std::vector<ExpertStats> experts;
    for (uint32_t layer = 0; layer < 2; ++layer) {
        for (uint32_t expert = 0; expert < 3; ++expert) {
            ExpertStats row;
            row.layer_id = layer;
            row.expert_id = expert;
            row.phase = ExpertPhase::decode;
            row.selected_rounds_total = 5;
            row.heat_rounds_fast = 4.0;
            row.alloc_bytes = 100 + 100 * (layer * 3 + expert);
            row.sample_count = 1;
            row.confidence = 0.25;
            experts.push_back(row);
        }
    }
    std::vector<ExpertRoundStats> rounds;
    rounds.push_back(ExpertRoundStats{0, ExpertPhase::decode, 10, std::nullopt});
    rounds.push_back(ExpertRoundStats{1, ExpertPhase::decode, 10, std::nullopt});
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

static SystemStatsSnapshot make_system(bool with_measurements = true) {
    std::vector<LinkStats> links;
    std::vector<KernelStats> kernels;
    if (with_measurements) {
        links.push_back(host_link_stats());
        kernels.push_back(local_kernel_stats());
    }
    return SystemStatsSnapshot(6, 3, 0, "topo-dry", "engine-dry", std::move(links),
                               std::move(kernels));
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
    for (char c : text) {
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

static std::vector<std::string> valid_args(const fs::path& input_path,
                                           const fs::path& stats_path,
                                           const fs::path& system_path,
                                           size_t max_input_bytes, size_t max_array_items,
                                           size_t max_string_bytes, size_t max_stats_bytes,
                                           size_t max_stats_rows, size_t max_system_bytes,
                                           size_t max_system_rows,
                                           size_t max_snapshot_string_bytes,
                                           size_t max_report_bytes) {
    return {"--input", input_path.string(), "--stats-csv", stats_path.string(),
            "--system-csv", system_path.string(),
            "--max-input-bytes", std::to_string(max_input_bytes),
            "--max-array-items", std::to_string(max_array_items),
            "--max-string-bytes", std::to_string(max_string_bytes),
            "--max-stats-bytes", std::to_string(max_stats_bytes),
            "--max-stats-rows", std::to_string(max_stats_rows),
            "--max-system-bytes", std::to_string(max_system_bytes),
            "--max-system-rows", std::to_string(max_system_rows),
            "--max-snapshot-string-bytes", std::to_string(max_snapshot_string_bytes),
            "--max-report-bytes", std::to_string(max_report_bytes)};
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

struct Fixture {
    std::string input_json;
    std::string stats_csv;
    std::string system_csv;
    std::string expected_report;
};

static bool build_fixture(const Qwen4MeasuredCostInputBundle& bundle,
                          const StatsSnapshot& stats, const SystemStatsSnapshot& system,
                          Fixture& fx) {
    const Qwen4MeasuredCostInputLimits input_limits{size_t{1} << 20, 64, 128};
    std::string err;
    if (!render_qwen4_measured_cost_input_json(bundle, input_limits, fx.input_json, err)) {
        std::fprintf(stderr, "fixture input render failed: %s\n", err.c_str());
        return false;
    }
    const SnapshotCodecConfig codec{size_t{1} << 20, 64, 128};
    if (!export_expert_snapshot_csv(stats, bundle.snapshot_identity,
                                    bundle.stats_expected_placement_generation, codec,
                                    fx.stats_csv, err)) {
        std::fprintf(stderr, "fixture expert export failed: %s\n", err.c_str());
        return false;
    }
    if (!export_system_snapshot_csv(system, bundle.snapshot_identity,
                                    bundle.system_expected_placement_generation, codec,
                                    fx.system_csv, err)) {
        std::fprintf(stderr, "fixture system export failed: %s\n", err.c_str());
        return false;
    }
    if (!render_qwen4_measured_cost_report_json(bundle.owner, stats, system, bundle.config,
                                                size_t{1} << 20, fx.expected_report, err)) {
        std::fprintf(stderr, "fixture report render failed: %s\n", err.c_str());
        return false;
    }
    return true;
}

static const std::string kBadToken = "bad token/unsafe";

int main(int argc, char** argv) {
    std::string cli;
    if (argc >= 2) {
        cli = argv[1];
    } else {
        cli = (fs::path(argv[0]).parent_path() / "qwen4_measured_cost_cli").string();
    }
    if (!fs::exists(cli)) {
        std::fprintf(stderr, "FAIL cli binary not found: %s\n", cli.c_str());
        return 1;
    }

    const Qwen4MeasuredCostInputBundle bundle = make_bundle();
    const StatsSnapshot stats = make_stats();
    const SystemStatsSnapshot system = make_system(true);
    Fixture fx;
    if (!build_fixture(bundle, stats, system, fx)) {
        std::fprintf(stderr, "FAIL fixture setup\n");
        return 1;
    }

    const fs::path dir =
        fs::path(BASALT_TEST_TMPDIR) /
        ("qwen4_measured_cost_cli_test_" +
         std::to_string(static_cast<unsigned long long>(
             std::chrono::steady_clock::now().time_since_epoch().count())));
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "FAIL temp dir: %s\n", ec.message().c_str());
        return 1;
    }

    const fs::path input_path = dir / "input.json";
    const fs::path stats_path = dir / "stats.csv";
    const fs::path system_path = dir / "system.csv";
    if (!write_text(input_path, fx.input_json) || !write_text(stats_path, fx.stats_csv) ||
        !write_text(system_path, fx.system_csv)) {
        std::fprintf(stderr, "FAIL cannot write fixture files\n");
        return 1;
    }

    const size_t input_size = fx.input_json.size();
    const size_t stats_size = fx.stats_csv.size();
    const size_t system_size = fx.system_csv.size();
    const size_t report_size = fx.expected_report.size();
    int seq = 0;
    const std::vector<std::string> base =
        valid_args(input_path, stats_path, system_path, input_size, 6, 15, stats_size, 8,
                   system_size, 2, 128, report_size);

    // Positive deterministic output equals accepted report renderer plus one LF.
    const RunResult ok1 = run_cli(cli, base, dir, seq);
    CHECK(ok1.rc == 0);
    CHECK(ok1.err.empty());
    CHECK(ok1.out == fx.expected_report + "\n");
    CHECK(contains(ok1.out, "\"schema\":\"cbo06-qwen4-measured-cost-report-v1\""));
    CHECK(ok1.out.back() == '\n');
    CHECK(ok1.out.size() == report_size + 1);
    const RunResult ok2 = run_cli(cli, base, dir, seq);
    CHECK(ok2.rc == 0 && ok2.err.empty() && ok2.out == ok1.out);

    // Exact explicit limits pass; one under each bound fails rc1 empty stdout.
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-report-bytes", std::to_string(report_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "report_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(input_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "input_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-array-items", "5"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "array_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-string-bytes", "14"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "string_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-stats-bytes", std::to_string(stats_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "stats_bytes_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-stats-rows", "7"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "stats_rows_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-system-bytes", std::to_string(system_size - 1)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "system_bytes_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-system-rows", "1"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "system_rows_one_under");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--max-snapshot-string-bytes", "8"));
        expect_fail(run_cli(cli, args, dir, seq), 1, "snapshot_string_one_under");
    }

    // --help / -h alone exit 0 with usage on stdout and empty stderr.
    for (const char* flag : {"--help", "-h"}) {
        const RunResult r = run_cli(cli, {flag}, dir, seq);
        CHECK(r.rc == 0);
        CHECK(r.err.empty());
        CHECK(r.out.find("usage: qwen4_measured_cost_cli") != std::string::npos);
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
        args.push_back("--max-input-bytes");
        args.push_back("10");
        expect_fail(run_cli(cli, args, dir, seq), 2, "duplicate_option");
    }
    const char* all_options[] = {
        "--input", "--stats-csv", "--system-csv", "--max-input-bytes", "--max-array-items",
        "--max-string-bytes", "--max-stats-bytes", "--max-stats-rows", "--max-system-bytes",
        "--max-system-rows", "--max-snapshot-string-bytes", "--max-report-bytes"};
    for (const char* key : all_options) {
        auto args = base;
        REQUIRE(remove_option(args, key));
        expect_fail(run_cli(cli, args, dir, seq), 2, key);
    }
    for (const char* key : all_options) {
        const std::string name(key);
        if (name.rfind("--max-", 0) != 0) continue;
        for (const char* bad : {"0", "abc", "-1", "+5", "01", "1.0"}) {
            auto args = base;
            REQUIRE(replace_option(args, key, bad));
            expect_fail(run_cli(cli, args, dir, seq), 2, key);
        }
    }

    // Missing files fail rc1 with empty stdout.
    {
        auto args = base;
        REQUIRE(replace_option(args, "--input", (dir / "missing-input.json").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_input");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--stats-csv", (dir / "missing-stats.csv").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_stats");
    }
    {
        auto args = base;
        REQUIRE(replace_option(args, "--system-csv", (dir / "missing-system.csv").string()));
        expect_fail(run_cli(cli, args, dir, seq), 1, "missing_system");
    }

    // Unknown-cost paths stay unknown and still succeed deterministically.
    {
        Fixture unknown_fx;
        REQUIRE(build_fixture(bundle, stats, make_system(false), unknown_fx));
        const fs::path u_stats = dir / "unknown-stats.csv";
        const fs::path u_system = dir / "unknown-system.csv";
        REQUIRE(write_text(u_stats, unknown_fx.stats_csv));
        REQUIRE(write_text(u_system, unknown_fx.system_csv));
        const auto args = valid_args(input_path, u_stats, u_system, input_size, 6, 15,
                                     unknown_fx.stats_csv.size(), 8,
                                     unknown_fx.system_csv.size(), 2, 128,
                                     unknown_fx.expected_report.size());
        const RunResult r = run_cli(cli, args, dir, seq);
        CHECK(r.rc == 0 && r.err.empty());
        CHECK(r.out == unknown_fx.expected_report + "\n");
        CHECK(contains(r.out, "\"cost_known\":false"));
        CHECK(contains(r.out, "\"admitted_bytes\":0,\"evicted_bytes\":0"));
    }

    // Low-confidence fallback succeeds deterministically.
    {
        const StatsSnapshot low = make_low_confidence_stats();
        Fixture low_fx;
        REQUIRE(build_fixture(bundle, low, system, low_fx));
        const fs::path l_stats = dir / "low-stats.csv";
        REQUIRE(write_text(l_stats, low_fx.stats_csv));
        const auto args = valid_args(input_path, l_stats, system_path, input_size, 6, 15,
                                     low_fx.stats_csv.size(), 8, system_size, 2, 128,
                                     low_fx.expected_report.size());
        const RunResult r = run_cli(cli, args, dir, seq);
        CHECK(r.rc == 0 && r.err.empty());
        CHECK(r.out == low_fx.expected_report + "\n");
        CHECK(contains(r.out, "\"low_confidence_fallback\":true"));
        CHECK(contains(r.out, "\"low_confidence\":true"));
    }

    // Snapshot/owner model-id binding failure happens before CSV import.
    {
        Qwen4MeasuredCostInputBundle mismatch = bundle;
        mismatch.snapshot_identity.model_id = "model-hash-other";
        const Qwen4MeasuredCostInputLimits limits{size_t{1} << 20, 64, 128};
        std::string mismatch_json;
        std::string err;
        REQUIRE(render_qwen4_measured_cost_input_json(mismatch, limits, mismatch_json, err));
        const fs::path m_input = dir / "mismatch-input.json";
        REQUIRE(write_text(m_input, mismatch_json));
        auto args = base;
        REQUIRE(replace_option(args, "--input", m_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(mismatch_json.size())));
        REQUIRE(replace_option(args, "--max-string-bytes", "128"));
        const RunResult r = run_cli(cli, args, dir, seq);
        expect_fail(r, 1, "model_binding_mismatch");
        CHECK(contains(r.err, "snapshot model_id does not match owner model_id"));
    }

    // Invalid identity token fails closed with a token-free error.
    {
        Qwen4MeasuredCostInputBundle bad = bundle;
        bad.owner.model_id = kBadToken;
        bad.config.route_template.model_id = kBadToken;
        bad.snapshot_identity.model_id = kBadToken;
        const Qwen4MeasuredCostInputLimits limits{size_t{1} << 20, 64, 128};
        std::string bad_json;
        std::string err;
        REQUIRE(render_qwen4_measured_cost_input_json(bad, limits, bad_json, err));
        const fs::path b_input = dir / "bad-token-input.json";
        REQUIRE(write_text(b_input, bad_json));
        auto args = base;
        REQUIRE(replace_option(args, "--input", b_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(bad_json.size())));
        REQUIRE(replace_option(args, "--max-string-bytes", "128"));
        const RunResult r = run_cli(cli, args, dir, seq);
        expect_fail(r, 1, "invalid_identity_token");
        CHECK(!contains(r.err, kBadToken));
        CHECK(contains(r.err, "snapshot identity contains empty/unsafe/oversized token"));
    }

    // Missing per-device alloc_bytes table fails in the accepted builder.
    {
        Qwen4MeasuredCostInputBundle no_alloc = bundle;
        no_alloc.owner.main.alloc_bytes.clear();
        no_alloc.owner.peers[0].alloc_bytes.clear();
        const Qwen4MeasuredCostInputLimits limits{size_t{1} << 20, 64, 128};
        std::string no_alloc_json;
        std::string err;
        REQUIRE(render_qwen4_measured_cost_input_json(no_alloc, limits, no_alloc_json, err));
        const fs::path a_input = dir / "no-alloc-input.json";
        REQUIRE(write_text(a_input, no_alloc_json));
        auto args = base;
        REQUIRE(replace_option(args, "--input", a_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(no_alloc_json.size())));
        const RunResult r = run_cli(cli, args, dir, seq);
        expect_fail(r, 1, "missing_alloc_table");
        CHECK(contains(r.err, "missing alloc_bytes table and allocator callback"));
    }

    // Prefill phase and owner-scope mismatch fail closed in the accepted builder.
    {
        Qwen4MeasuredCostInputBundle prefill = bundle;
        prefill.config.phase = ExpertPhase::prefill;
        prefill.config.route_template.phase = ExpertPhase::prefill;
        const Qwen4MeasuredCostInputLimits limits{size_t{1} << 20, 64, 128};
        std::string prefill_json;
        std::string err;
        REQUIRE(render_qwen4_measured_cost_input_json(prefill, limits, prefill_json, err));
        const fs::path p_input = dir / "prefill-input.json";
        REQUIRE(write_text(p_input, prefill_json));
        auto args = base;
        REQUIRE(replace_option(args, "--input", p_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(prefill_json.size())));
        expect_fail(run_cli(cli, args, dir, seq), 1, "prefill_fail_closed");
    }
    {
        Qwen4MeasuredCostInputBundle scope = bundle;
        scope.config.adapter.device_id = "GPU-bbbb-uuid";
        const Qwen4MeasuredCostInputLimits limits{size_t{1} << 20, 64, 128};
        std::string scope_json;
        std::string err;
        REQUIRE(render_qwen4_measured_cost_input_json(scope, limits, scope_json, err));
        const fs::path s_input = dir / "scope-input.json";
        REQUIRE(write_text(s_input, scope_json));
        auto args = base;
        REQUIRE(replace_option(args, "--input", s_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(scope_json.size())));
        const RunResult r = run_cli(cli, args, dir, seq);
        expect_fail(r, 1, "owner_scope_mismatch");
        CHECK(contains(r.err, "route template local_device_id must match adapter device_id"));
    }

    // Tampered/non-canonical JSON and CSV inputs fail rc1 with empty stdout.
    {
        std::string tampered = fx.input_json;
        tampered[tampered.size() - 1] = ' ';
        const fs::path t_input = dir / "tampered-input.json";
        REQUIRE(write_text(t_input, tampered));
        auto args = base;
        REQUIRE(replace_option(args, "--input", t_input.string()));
        REQUIRE(replace_option(args, "--max-input-bytes", std::to_string(tampered.size())));
        expect_fail(run_cli(cli, args, dir, seq), 1, "tampered_input_whitespace");
    }
    {
        const fs::path t_stats = dir / "tampered-stats.csv";
        REQUIRE(write_text(t_stats, fx.stats_csv + "\r\n"));
        auto args = base;
        REQUIRE(replace_option(args, "--stats-csv", t_stats.string()));
        REQUIRE(replace_option(args, "--max-stats-bytes",
                               std::to_string(fx.stats_csv.size() + 2)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "tampered_stats_csv");
    }
    {
        const fs::path t_system = dir / "tampered-system.csv";
        REQUIRE(write_text(t_system, fx.system_csv.substr(0, fx.system_csv.size() - 1)));
        auto args = base;
        REQUIRE(replace_option(args, "--system-csv", t_system.string()));
        REQUIRE(replace_option(args, "--max-system-bytes", std::to_string(system_size)));
        expect_fail(run_cli(cli, args, dir, seq), 1, "tampered_system_csv");
    }

    fs::remove_all(dir, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("qwen4_measured_cost_cli_test: all checks passed\n");
    return 0;
}
