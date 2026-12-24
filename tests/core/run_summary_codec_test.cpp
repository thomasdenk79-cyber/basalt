// tests/core/run_summary_codec_test.cpp - exact host-only checks for CBO-04 run summary codec.
#include "basalt/core/run_summary_codec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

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

static RunSummaryCodecConfig make_config() {
    RunSummaryCodecConfig config;
    config.max_bytes = 1 << 16;
    config.max_string_bytes = 64;
    return config;
}

static RunSummaryExpectation make_expectation() {
    RunSummaryExpectation expected;
    expected.run_id = "run-20261223-001";
    expected.engine_commit = "engine-commitsha-1234";
    expected.model_id = "model-hash-mistral5";
    expected.topology_hash = "topo-hash-abc";
    return expected;
}

static RunSummary make_full() {
    RunSummary s;
    s.run_id = "run-20261223-001";
    s.engine_commit = "engine-commitsha-1234";
    s.build_id = "build-20261223-0700";
    s.model_id = "model-hash-mistral5";
    s.topology_hash = "topo-hash-abc";
    s.flags_hash = "flags-hash-deadbeef";
    s.policy = "cost_per_byte";
    s.seed = 1214;
    s.concurrency = 8;
    s.workload_hash = "workload-hash-cafe";
    s.emitted_tokens = 4096;
    s.proposed_tokens = 8192;
    s.accepted_tokens = 6144;
    s.wall_ns = 1234567890;
    s.ttft_ns_p50 = 25000000;
    s.ttft_ns_p95 = 30000000;
    s.tpot_ns_p50 = 12000000;
    s.tpot_ns_p95 = 15000000;
    s.prefill_tps = 15000.5;
    s.expert_lookups = 100000;
    s.distinct_expert_loads = 512;
    s.local_hits = 80000;
    s.peer_hits = 5000;
    s.host_hits = 10000;
    s.miss_count = 5000;
    s.host_to_gpu_bytes = 1073741824;
    s.gpu_to_gpu_bytes = 536870912;
    s.host_staged_bytes = 268435456;
    s.coherence_wait_ns = 2000000;
    s.kernel_ns = 900000000;
    s.kv_peak_bytes = 17179869184;
    s.expert_peak_bytes = 4294967296;
    s.stats_peak_bytes = 1048576;
    s.stats_overhead_ratio = 0.015625;
    s.failed_requests = 0;
    s.quality_gate_id = "qg-parity-1";
    return s;
}

static RunSummary make_minimal() {
    RunSummary s;
    s.run_id = "run-20261223-002";
    s.engine_commit = "engine-commitsha-1234";
    s.build_id = "build-20261223-0700";
    s.model_id = "model-hash-mistral5";
    s.topology_hash = "topo-hash-abc";
    s.flags_hash = "flags-hash-deadbeef";
    s.policy = "legacy";
    s.seed = 0;
    s.concurrency = 1;
    s.workload_hash = "workload-hash-cafe";
    s.emitted_tokens = 0;
    s.wall_ns = 1000000000;
    s.failed_requests = 0;
    s.quality_gate_id = "qg-none";
    return s;
}

static RunSummaryExpectation expectation_for(const RunSummary& s) {
    RunSummaryExpectation e;
    e.run_id = s.run_id;
    e.engine_commit = s.engine_commit;
    e.model_id = s.model_id;
    e.topology_hash = s.topology_hash;
    return e;
}

static bool same_opt_u64(const std::optional<uint64_t>& a, const std::optional<uint64_t>& b) {
    return a.has_value() == b.has_value() && (!a || *a == *b);
}

static bool same_opt_double(const std::optional<double>& a, const std::optional<double>& b) {
    return a.has_value() == b.has_value() && (!a || *a == *b);
}

static bool same_summary(const RunSummary& a, const RunSummary& b) {
    return a.run_id == b.run_id && a.engine_commit == b.engine_commit &&
           a.build_id == b.build_id && a.model_id == b.model_id &&
           a.topology_hash == b.topology_hash && a.flags_hash == b.flags_hash &&
           a.policy == b.policy && a.seed == b.seed && a.concurrency == b.concurrency &&
           a.workload_hash == b.workload_hash && a.emitted_tokens == b.emitted_tokens &&
           same_opt_u64(a.proposed_tokens, b.proposed_tokens) &&
           same_opt_u64(a.accepted_tokens, b.accepted_tokens) && a.wall_ns == b.wall_ns &&
           same_opt_u64(a.ttft_ns_p50, b.ttft_ns_p50) &&
           same_opt_u64(a.ttft_ns_p95, b.ttft_ns_p95) &&
           same_opt_u64(a.tpot_ns_p50, b.tpot_ns_p50) &&
           same_opt_u64(a.tpot_ns_p95, b.tpot_ns_p95) &&
           same_opt_double(a.prefill_tps, b.prefill_tps) &&
           same_opt_u64(a.expert_lookups, b.expert_lookups) &&
           same_opt_u64(a.distinct_expert_loads, b.distinct_expert_loads) &&
           same_opt_u64(a.local_hits, b.local_hits) && same_opt_u64(a.peer_hits, b.peer_hits) &&
           same_opt_u64(a.host_hits, b.host_hits) && same_opt_u64(a.miss_count, b.miss_count) &&
           same_opt_u64(a.host_to_gpu_bytes, b.host_to_gpu_bytes) &&
           same_opt_u64(a.gpu_to_gpu_bytes, b.gpu_to_gpu_bytes) &&
           same_opt_u64(a.host_staged_bytes, b.host_staged_bytes) &&
           same_opt_u64(a.coherence_wait_ns, b.coherence_wait_ns) &&
           same_opt_u64(a.kernel_ns, b.kernel_ns) &&
           same_opt_u64(a.kv_peak_bytes, b.kv_peak_bytes) &&
           same_opt_u64(a.expert_peak_bytes, b.expert_peak_bytes) &&
           same_opt_u64(a.stats_peak_bytes, b.stats_peak_bytes) &&
           same_opt_double(a.stats_overhead_ratio, b.stats_overhead_ratio) &&
           a.failed_requests == b.failed_requests && a.quality_gate_id == b.quality_gate_id;
}

static bool is_default_summary(const RunSummary& s) {
    RunSummary d;
    return same_summary(s, d);
}

static std::string replace_field(const std::string& line_with_nl, size_t index,
                                 const std::string& value) {
    std::string line = line_with_nl;
    if (!line.empty() && line.back() == '\n') line.pop_back();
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
    if (index >= fields.size()) return line_with_nl;
    fields[index] = value;
    std::string rebuilt;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) rebuilt.push_back(',');
        rebuilt += fields[i];
    }
    rebuilt.push_back('\n');
    return rebuilt;
}

static void roundtrip_full_and_deterministic() {
    const RunSummaryCodecConfig config = make_config();
    const RunSummaryExpectation expected = make_expectation();
    const RunSummary original = make_full();
    std::string text1;
    std::string text2;
    std::string err;
    REQUIRE(export_run_summary_csv(original, config, text1, err));
    REQUIRE(export_run_summary_csv(original, config, text2, err));
    CHECK(text1 == text2);
    CHECK(text1.size() > 0 && text1.back() == '\n');
    CHECK(text1.find("\ncbo-") == std::string::npos);
    CHECK(text1.find("cbo-run-summary-csv-v1,run_summary,run-20261223-001,") == 0);
    RunSummary imported;
    REQUIRE(import_run_summary_csv(text1, expected, config, imported, err));
    CHECK(same_summary(original, imported));
    std::string reexport;
    REQUIRE(export_run_summary_csv(imported, config, reexport, err));
    CHECK(reexport == text1);
}

static void minimal_unknown_roundtrip() {
    const RunSummaryCodecConfig config = make_config();
    const RunSummary original = make_minimal();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(original, config, text, err));
    CHECK(text.find(",0,1,workload-hash-cafe,0,unknown,unknown,") != std::string::npos);
    CHECK(text.find(",unknown,unknown,unknown,unknown,unknown,") != std::string::npos);
    RunSummary imported;
    REQUIRE(import_run_summary_csv(text, expectation_for(original), config, imported, err));
    CHECK(same_summary(original, imported));
    CHECK(!imported.proposed_tokens && !imported.accepted_tokens);
    CHECK(!imported.ttft_ns_p50 && !imported.ttft_ns_p95);
    CHECK(!imported.tpot_ns_p50 && !imported.tpot_ns_p95);
    CHECK(!imported.prefill_tps && !imported.stats_overhead_ratio);
    CHECK(!imported.expert_lookups && !imported.miss_count);
    CHECK(!imported.kv_peak_bytes && !imported.stats_peak_bytes);
}

static void zero_vs_unknown_and_derive() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary original = make_minimal();
    original.proposed_tokens = 0;
    original.accepted_tokens = 0;
    original.ttft_ns_p50 = 0;
    original.tpot_ns_p95 = 0;
    original.prefill_tps = 0.0;
    original.stats_overhead_ratio = 0.0;
    original.miss_count = 0;
    original.kernel_ns = 0;
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(original, config, text, err));
    CHECK(text.find(",0,0,1000000000,0,unknown,unknown,0,0,unknown,") != std::string::npos);
    RunSummary imported;
    REQUIRE(import_run_summary_csv(text, expectation_for(original), config, imported, err));
    CHECK(imported.proposed_tokens && *imported.proposed_tokens == 0);
    CHECK(imported.accepted_tokens && *imported.accepted_tokens == 0);
    CHECK(imported.ttft_ns_p50 && *imported.ttft_ns_p50 == 0);
    CHECK(!imported.ttft_ns_p95);
    CHECK(imported.prefill_tps && *imported.prefill_tps == 0.0);
    CHECK(imported.stats_overhead_ratio && *imported.stats_overhead_ratio == 0.0);
    CHECK(imported.miss_count && *imported.miss_count == 0);
    CHECK(imported.kernel_ns && *imported.kernel_ns == 0);

    double tps = -1.0;
    RunSummary derived = make_minimal();
    derived.emitted_tokens = 500;
    derived.wall_ns = 2500000000ULL;
    REQUIRE(derive_run_summary_output_tps(derived, tps, err));
    CHECK(std::fabs(tps - 200.0) < 1e-9);
    derived.emitted_tokens = 0;
    REQUIRE(derive_run_summary_output_tps(derived, tps, err));
    CHECK(tps == 0.0);
    derived.wall_ns = 0;
    CHECK(!derive_run_summary_output_tps(derived, tps, err));
    CHECK(tps == 0.0);
}

static void canonical_numbers_and_ranges() {
    const RunSummaryCodecConfig config = make_config();
    const RunSummary s = make_full();
    const RunSummaryExpectation expected = expectation_for(s);
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    RunSummary out;

    // Required integer fields reject sign, leading zero, hex, overflow and unknown.
    for (const char* bad : {"01", "+1", "-1", "0x10", "1.0", "unknown", "",
                            "18446744073709551616"}) {
        CHECK(!import_run_summary_csv(replace_field(text, 9, bad), expected, config, out, err));
        CHECK(is_default_summary(out));
    }
    // u64 maximum is a valid seed / optional counter value when canonical.
    RunSummary maxed = make_full();
    maxed.seed = std::numeric_limits<uint64_t>::max();
    maxed.host_to_gpu_bytes = std::numeric_limits<uint64_t>::max();
    std::string max_text;
    REQUIRE(export_run_summary_csv(maxed, config, max_text, err));
    CHECK(max_text.find(",18446744073709551615,") != std::string::npos);
    RunSummary max_imported;
    REQUIRE(import_run_summary_csv(max_text, expectation_for(maxed), config, max_imported, err));
    CHECK(max_imported.seed == std::numeric_limits<uint64_t>::max());
    CHECK(max_imported.host_to_gpu_bytes == std::numeric_limits<uint64_t>::max());

    // Concurrency and wall time must be positive; emitted/failed/seed may be 0.
    CHECK(!import_run_summary_csv(replace_field(text, 10, "0"), expected, config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 10, "4294967296"), expected, config, out,
                                  err));
    CHECK(!import_run_summary_csv(replace_field(text, 15, "0"), expected, config, out, err));
    CHECK(import_run_summary_csv(replace_field(text, 12, "0"), expected, config, out, err));
    CHECK(out.emitted_tokens == 0);
    CHECK(import_run_summary_csv(replace_field(text, 36, "0"), expected, config, out, err));
    CHECK(out.failed_requests == 0);
    // Optional unknown on a required field fails.
    CHECK(!import_run_summary_csv(replace_field(text, 15, "unknown"), expected, config, out,
                                  err));
}

static void speculation_consistency() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    s.proposed_tokens = 100;
    s.accepted_tokens = 101;
    std::string text;
    std::string err;
    CHECK(!export_run_summary_csv(s, config, text, err));
    CHECK(text.empty());
    s.accepted_tokens = 100;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    const RunSummaryExpectation expected = expectation_for(s);
    RunSummary out;
    CHECK(!import_run_summary_csv(replace_field(text, 14, "101"), expected, config, out, err));
    CHECK(is_default_summary(out));
    CHECK(import_run_summary_csv(replace_field(text, 14, "100"), expected, config, out, err));
    CHECK(out.accepted_tokens && *out.accepted_tokens == 100);
    // Accepted without known proposed is allowed; consistency only applies when both
    // are known.
    CHECK(import_run_summary_csv(replace_field(text, 13, "unknown"), expected, config, out, err));
    CHECK(!out.proposed_tokens && out.accepted_tokens && *out.accepted_tokens == 100);
}

static void double_validation() {
    const RunSummaryCodecConfig config = make_config();
    const RunSummary s = make_minimal();
    const RunSummaryExpectation expected = expectation_for(s);
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    RunSummary out;

    // Canonical shortest finite non-negative doubles accepted.
    for (const char* good : {"0", "0.5", "1", "1.5", "123.25"}) {
        CHECK(import_run_summary_csv(replace_field(text, 20, good), expected, config, out, err));
        CHECK(out.prefill_tps.has_value());
        CHECK(import_run_summary_csv(replace_field(text, 35, good), expected, config, out, err));
        CHECK(out.stats_overhead_ratio.has_value());
    }
    // Non-canonical, signed, negative, non-finite and overflowing spellings rejected.
    for (const char* bad : {"1.0", "0.50", ".5", "1.", "+1", "01.5", "-0", "-1.5",
                            "nan", "NaN", "inf", "-inf", "1e999", "0x1p2", " 1", "1 "}) {
        CHECK(!import_run_summary_csv(replace_field(text, 20, bad), expected, config, out, err));
        CHECK(is_default_summary(out));
        CHECK(!import_run_summary_csv(replace_field(text, 35, bad), expected, config, out, err));
    }
    // Export-side validation rejects non-finite/negative doubles and clears output.
    RunSummary bad = make_minimal();
    bad.prefill_tps = -1.0;
    CHECK(!export_run_summary_csv(bad, config, text, err));
    CHECK(text.empty());
    bad.prefill_tps = std::numeric_limits<double>::infinity();
    CHECK(!export_run_summary_csv(bad, config, text, err));
    bad.prefill_tps = 0.0;
    bad.stats_overhead_ratio = -0.1;
    CHECK(!export_run_summary_csv(bad, config, text, err));
}

static void privacy_and_unsafe_tokens() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));

    std::string oversized(config.max_string_bytes + 1, 'a');
    for (const std::string& bad : {std::string(), std::string("a/b"), std::string("a\\b"),
                                   std::string("a@b"), std::string("a b"), std::string("a\tb"),
                                   std::string("a\nb"), std::string("a;b"), std::string("a+b"),
                                   oversized}) {
        s = make_full();
        s.run_id = bad;
        CHECK(!export_run_summary_csv(s, config, text, err));
        CHECK(text.empty());
        s = make_full();
        s.model_id = bad;
        CHECK(!export_run_summary_csv(s, config, text, err));
        s = make_full();
        s.quality_gate_id = bad;
        CHECK(!export_run_summary_csv(s, config, text, err));
    }
    // Direct tamper on import for representative token columns.
    REQUIRE(export_run_summary_csv(make_full(), config, text, err));
    RunSummary out;
    CHECK(!import_run_summary_csv(replace_field(text, 2, "run/bad"),
                                  expectation_for(make_full()), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 5, "model@bad"),
                                  expectation_for(make_full()), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 37, "qg bad"),
                                  expectation_for(make_full()), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 37, ""),
                                  expectation_for(make_full()), config, out, err));
    // Expectation tokens must themselves be non-empty safe tokens.
    RunSummaryExpectation bad_expected = make_expectation();
    bad_expected.model_id = "bad/model";
    CHECK(!import_run_summary_csv(text, bad_expected, config, out, err));
    bad_expected = make_expectation();
    bad_expected.run_id.clear();
    CHECK(!import_run_summary_csv(text, bad_expected, config, out, err));
}

static void structure_and_schema_validation() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    RunSummary out;
    out = make_full();

    CHECK(!import_run_summary_csv("", make_expectation(), config, out, err));
    CHECK(is_default_summary(out));
    CHECK(!import_run_summary_csv(text.substr(0, text.size() - 1), make_expectation(), config,
                                  out, err));
    CHECK(is_default_summary(out));
    std::string crlf = text;
    crlf[20] = '\r';
    CHECK(!import_run_summary_csv(crlf, make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(text + "extra\n", make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(text + "\n", make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(text + text, make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 0, "cbo-run-summary-csv-v2"),
                                  make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 1, "snapshot"),
                                  make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 9, "s1214"), make_expectation(), config,
                                  out, err));
    // Missing, extra and quoted fields.
    std::string short_line = text;
    short_line.pop_back();
    const size_t last_comma = short_line.rfind(',');
    short_line = short_line.substr(0, last_comma) + "\n";
    CHECK(!import_run_summary_csv(short_line, make_expectation(), config, out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 37, "\"qg\""), make_expectation(), config,
                                  out, err));
    CHECK(!import_run_summary_csv(replace_field(text, 37, "qg,extra"),
                                  make_expectation(), config, out, err));
}

static void expectation_mismatch_and_reset() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    RunSummary out = make_full();
    for (int which = 0; which < 4; ++which) {
        RunSummaryExpectation expected = make_expectation();
        if (which == 0) expected.run_id = "run-other";
        if (which == 1) expected.engine_commit = "engine-other";
        if (which == 2) expected.model_id = "model-other";
        if (which == 3) expected.topology_hash = "topo-other";
        out = make_full();
        CHECK(!import_run_summary_csv(text, expected, config, out, err));
        CHECK(is_default_summary(out));
        CHECK(!err.empty());
    }
    REQUIRE(import_run_summary_csv(text, make_expectation(), config, out, err));
    CHECK(same_summary(out, make_full()));
}

static void caps_and_invalid_export() {
    RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    const size_t line_size = text.size();

    config.max_bytes = line_size - 1;
    text = "stale";
    CHECK(!export_run_summary_csv(s, config, text, err));
    CHECK(text.empty());
    RunSummary out = make_full();
    CHECK(!import_run_summary_csv(std::string(line_size, 'a'), make_expectation(), config, out,
                                  err));
    CHECK(is_default_summary(out));
    config = make_config();
    config.max_string_bytes = 4;
    CHECK(!export_run_summary_csv(s, config, text, err));
    CHECK(text.empty());
    CHECK(!import_run_summary_csv(text, make_expectation(), config, out, err));

    config = make_config();
    RunSummary bad = make_full();
    bad.run_id.clear();
    CHECK(!export_run_summary_csv(bad, config, text, err));
    CHECK(text.empty());
    bad = make_full();
    bad.concurrency = 0;
    CHECK(!export_run_summary_csv(bad, config, text, err));
    bad = make_full();
    bad.wall_ns = 0;
    CHECK(!export_run_summary_csv(bad, config, text, err));
    bad = make_full();
    bad.accepted_tokens = 9000;
    CHECK(!export_run_summary_csv(bad, config, text, err));
    RunSummaryCodecConfig invalid_config = make_config();
    invalid_config.max_bytes = 0;
    CHECK(!export_run_summary_csv(make_full(), invalid_config, text, err));
    CHECK(text.empty());
    invalid_config = make_config();
    invalid_config.max_string_bytes = 0;
    CHECK(!import_run_summary_csv(text, make_expectation(), invalid_config, out, err));
    CHECK(is_default_summary(out));
}

static void saturation_and_maximum_optionals() {
    const RunSummaryCodecConfig config = make_config();
    RunSummary s = make_full();
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    s.proposed_tokens = max_u64;
    s.accepted_tokens = max_u64;
    s.ttft_ns_p50 = max_u64;
    s.ttft_ns_p95 = max_u64;
    s.tpot_ns_p50 = max_u64;
    s.tpot_ns_p95 = max_u64;
    s.expert_lookups = max_u64;
    s.distinct_expert_loads = max_u64;
    s.local_hits = max_u64;
    s.peer_hits = max_u64;
    s.host_hits = max_u64;
    s.miss_count = max_u64;
    s.host_to_gpu_bytes = max_u64;
    s.gpu_to_gpu_bytes = max_u64;
    s.host_staged_bytes = max_u64;
    s.coherence_wait_ns = max_u64;
    s.kernel_ns = max_u64;
    s.kv_peak_bytes = max_u64;
    s.expert_peak_bytes = max_u64;
    s.stats_peak_bytes = max_u64;
    s.emitted_tokens = max_u64;
    s.wall_ns = max_u64;
    s.failed_requests = max_u64;
    s.concurrency = std::numeric_limits<uint32_t>::max();
    s.seed = max_u64;
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    RunSummary imported;
    REQUIRE(import_run_summary_csv(text, expectation_for(s), config, imported, err));
    CHECK(same_summary(s, imported));
    double tps = 0.0;
    REQUIRE(derive_run_summary_output_tps(imported, tps, err));
    CHECK(std::isfinite(tps) && tps >= 0.0);
}

static void token_column_tamper_matrix() {
    const RunSummaryCodecConfig config = make_config();
    const RunSummary s = make_full();
    std::string text;
    std::string err;
    REQUIRE(export_run_summary_csv(s, config, text, err));
    // Every token column rejects unsafe/empty tokens on import.
    for (const size_t idx : {size_t{2}, size_t{3}, size_t{4}, size_t{5}, size_t{6}, size_t{7},
                             size_t{8}, size_t{11}, size_t{37}}) {
        RunSummary out;
        const std::string bad = replace_field(text, idx, "bad/value");
        CHECK(!import_run_summary_csv(bad, expectation_for(s), config, out, err));
        CHECK(is_default_summary(out));
        const std::string empty = replace_field(text, idx, "");
        CHECK(!import_run_summary_csv(empty, expectation_for(s), config, out, err));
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
    run("roundtrip_full_and_deterministic", roundtrip_full_and_deterministic);
    run("minimal_unknown_roundtrip", minimal_unknown_roundtrip);
    run("zero_vs_unknown_and_derive", zero_vs_unknown_and_derive);
    run("canonical_numbers_and_ranges", canonical_numbers_and_ranges);
    run("speculation_consistency", speculation_consistency);
    run("double_validation", double_validation);
    run("privacy_and_unsafe_tokens", privacy_and_unsafe_tokens);
    run("structure_and_schema_validation", structure_and_schema_validation);
    run("expectation_mismatch_and_reset", expectation_mismatch_and_reset);
    run("caps_and_invalid_export", caps_and_invalid_export);
    run("saturation_and_maximum_optionals", saturation_and_maximum_optionals);
    run("token_column_tamper_matrix", token_column_tamper_matrix);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
