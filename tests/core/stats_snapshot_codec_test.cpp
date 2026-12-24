// tests/core/stats_snapshot_codec_test.cpp - exact host-only checks for CBO-04 snapshot codec.
#include "basalt/core/stats_snapshot_codec.hpp"
#include "system_stats_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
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

static SnapshotIdentity make_identity() {
    return SnapshotIdentity{"model-hash-mistral5", "pack-sha-synth", "engine-synth-1",
                            "topo-synth-1", "run-synth-1"};
}

static SnapshotCodecConfig make_config() {
    SnapshotCodecConfig config;
    config.max_bytes = 1 << 20;
    config.max_rows = 1024;
    config.max_string_bytes = 64;
    return config;
}

static SnapshotExpectation make_expectation() {
    SnapshotExpectation expected;
    expected.identity = make_identity();
    expected.stats_epoch = 0;
    expected.placement_generation = 7;
    return expected;
}


static std::string replace_line_field(const std::string& base, size_t line_start, size_t index,
                                      const std::string& value) {
    const size_t line_end = base.find('\n', line_start);
    if (line_end == std::string::npos) return base;
    std::vector<std::string> fields;
    size_t start = line_start;
    while (true) {
        const size_t comma = base.find(',', start);
        if (comma == std::string::npos || comma >= line_end) {
            fields.push_back(base.substr(start, line_end - start));
            break;
        }
        fields.push_back(base.substr(start, comma - start));
        start = comma + 1;
    }
    if (index >= fields.size()) return base;
    fields[index] = value;
    std::string line;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) line.push_back(',');
        line += fields[i];
    }
    return base.substr(0, line_start) + line + base.substr(line_end);
}

static std::string replace_all_kernel_models(const std::string& base, const std::string& value) {
    std::string out = base;
    size_t search = 0;
    while (true) {
        const size_t marker = out.find("\nK,", search);
        if (marker == std::string::npos) break;
        const size_t line_start = marker + 1;
        const std::string replaced = replace_line_field(out, line_start, 5, value);
        if (replaced == out) break;
        out = replaced;
        search = line_start;
    }
    return out;
}

static StatsSnapshot make_expert_snapshot() {
    uint64_t now = 1000;
    ExpertHeatConfig heat{1000, 2000, 1, 2};
    ExpertStatsCollector collector(
        heat, [](uint32_t layer, uint32_t expert) { return 4096ULL + layer * 10 + expert; },
        [&now]() { return now; }, 16);
    CHECK(collector.observe_round(1, ExpertPhase::decode));
    CHECK(collector.record_route(1, 2, 4, ExpertPhase::decode));
    CHECK(collector.observe_round(1, ExpertPhase::decode));
    now += 250;
    CHECK(collector.record_feedback(1, 2, 3, ExpertPhase::decode));
    CHECK(collector.observe_round(2, ExpertPhase::prefill));
    return collector.snapshot();
}

static SystemStatsSnapshot make_system_snapshot() {
    SystemStatsConfig config;
    config.topology_hash = "topo-synth-1";
    config.engine_commit = "engine-synth-1";
    config.link_capacity = 32;
    config.kernel_capacity = 32;
    config.samples_per_key = 16;
    SystemStatsCollector collector(config);
    for (const auto& series : cbo03_fixture::link_series()) {
        for (const LinkSample& sample : series.samples)
            CHECK(collector.record_link(series.key, sample));
    }
    for (const auto& series : cbo03_fixture::kernel_series()) {
        for (const KernelSample& sample : series.samples)
            CHECK(collector.record_kernel(series.key, sample));
    }
    return collector.snapshot();
}

static bool close_rel(double a, double b) {
    const double scale = std::abs(b) > 1.0 ? std::abs(b) : 1.0;
    return std::abs(a - b) <= 1e-12 * scale;
}

static void expert_roundtrip_zero_vs_unknown() {
    const StatsSnapshot snapshot = make_expert_snapshot();
    REQUIRE(!snapshot.experts.empty());
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    std::string text;
    std::string err;
    REQUIRE(export_expert_snapshot_csv(snapshot, identity, 7, config, text, err));
    CHECK(text.rfind("cbo-stats-snapshot-csv-v1,expert,", 0) == 0);
    CHECK(err.empty());

    ExpertSnapshotImport imported;
    const SnapshotExpectation expected = make_expectation();
    REQUIRE(import_expert_snapshot_csv(text, expected, config, imported, err));
    CHECK(imported.generation == snapshot.generation);
    CHECK(imported.stats_epoch == snapshot.epoch);
    CHECK(imported.placement_generation == 7);
    CHECK(imported.overflow_count == snapshot.overflow_count);
    CHECK(imported.experts.size() == snapshot.experts.size());
    CHECK(imported.rounds.size() == snapshot.rounds.size());
    REQUIRE(imported.experts.size() == 1 && imported.rounds.size() == 2);
    const ExpertStats& a = snapshot.experts[0];
    const ExpertStats& b = imported.experts[0];
    CHECK(a.layer_id == b.layer_id && a.expert_id == b.expert_id && a.phase == b.phase);
    CHECK(a.selected_rows_total == b.selected_rows_total);
    CHECK(a.selected_rounds_total == b.selected_rounds_total);
    CHECK(a.compute_rows_total == b.compute_rows_total);
    CHECK(a.last_used_round == b.last_used_round);
    CHECK(close_rel(a.heat_time_fast, b.heat_time_fast));
    CHECK(close_rel(a.heat_time_slow, b.heat_time_slow));
    CHECK(close_rel(a.heat_rounds_fast, b.heat_rounds_fast));
    CHECK(close_rel(a.heat_rounds_slow, b.heat_rounds_slow));
    CHECK(a.alloc_bytes == b.alloc_bytes);
    CHECK(a.sample_count == b.sample_count);
    CHECK(close_rel(a.confidence, b.confidence));

    StatsSnapshot rebuilt(imported.generation, imported.stats_epoch, imported.overflow_count,
                          imported.experts, imported.rounds);
    std::string again;
    REQUIRE(export_expert_snapshot_csv(rebuilt, imported.identity, imported.placement_generation,
                                       config, again, err));
    CHECK(again == text);

    ExpertRoundStats zero_round{3, ExpertPhase::verify, 5, 0};
    ExpertRoundStats unknown_round{4, ExpertPhase::draft, 9, std::nullopt};
    StatsSnapshot explicit_snapshot(2, 1, 0, std::vector<ExpertStats>{},
                                    std::vector<ExpertRoundStats>{unknown_round, zero_round});
    SnapshotIdentity id2 = identity;
    SnapshotExpectation exp2 = expected;
    exp2.stats_epoch = 1;
    std::string explicit_text;
    REQUIRE(export_expert_snapshot_csv(explicit_snapshot, id2, 7, config, explicit_text, err));
    CHECK(explicit_text.find(",unknown\n") != std::string::npos);
    CHECK(explicit_text.find(",0\n") != std::string::npos);
    ExpertSnapshotImport explicit_import;
    REQUIRE(import_expert_snapshot_csv(explicit_text, exp2, config, explicit_import, err));
    REQUIRE(explicit_import.rounds.size() == 2);
    CHECK(explicit_import.rounds[0].elapsed_ns.has_value() &&
          *explicit_import.rounds[0].elapsed_ns == 0);
    CHECK(!explicit_import.rounds[1].elapsed_ns.has_value());
}

static void system_roundtrip_and_unknown() {
    const SystemStatsSnapshot snapshot = make_system_snapshot();
    REQUIRE(snapshot.links.size() == 8 && snapshot.kernels.size() == 5);
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    std::string text;
    std::string err;
    REQUIRE(export_system_snapshot_csv(snapshot, identity, 7, config, text, err));
    CHECK(text.rfind("cbo-stats-snapshot-csv-v1,system,", 0) == 0);

    SystemSnapshotImport imported;
    const SnapshotExpectation expected = make_expectation();
    REQUIRE(import_system_snapshot_csv(text, expected, config, imported, err));
    CHECK(imported.generation == snapshot.generation);
    CHECK(imported.stats_epoch == snapshot.stats_epoch);
    CHECK(imported.placement_generation == 7);
    CHECK(imported.topology_hash == snapshot.topology_hash);
    CHECK(imported.engine_commit == snapshot.engine_commit);
    REQUIRE(imported.links.size() == snapshot.links.size());
    REQUIRE(imported.kernels.size() == snapshot.kernels.size());
    SystemStatsSnapshot rebuilt(imported.generation, imported.stats_epoch, imported.overflow_count,
                                imported.topology_hash, imported.engine_commit, imported.links,
                                imported.kernels);
    for (const LinkStats& row : snapshot.links) {
        LinkKey key;
        key.src_device_id = row.src_device_id;
        key.dst_device_id = row.dst_device_id;
        key.path_kind = row.path_kind;
        key.size_bucket_bytes = row.size_bucket_bytes;
        key.contention_regime = row.contention_regime;
        const LinkStats* found = find_link(rebuilt, key);
        REQUIRE(found != nullptr);
        CHECK(found->sample_count == row.sample_count);
        CHECK(found->measured_bytes == row.measured_bytes);
    }
    for (const KernelStats& row : snapshot.kernels) {
        KernelKey key;
        key.device_id = row.device_id;
        key.model_id = row.model_id;
        key.kernel_id = row.kernel_id;
        key.operation = row.operation;
        key.phase = row.phase;
        key.tensor_layout_id = row.tensor_layout_id;
        key.quant_format = row.quant_format;
        key.rows_bucket = row.rows_bucket;
        key.shape_id = row.shape_id;
        const KernelStats* found = find_kernel(rebuilt, key);
        REQUIRE(found != nullptr);
        CHECK(found->sample_count == row.sample_count);
        CHECK(found->time_ns_p50 == row.time_ns_p50);
    }
    std::string again;
    REQUIRE(export_system_snapshot_csv(rebuilt, imported.identity, imported.placement_generation,
                                       config, again, err));
    CHECK(again == text);

    const LinkKey missing = cbo03_fixture::make_link_key("GPU-missing", "GPU-other",
                                                         TransferPathKind::p2p, 4096,
                                                         ContentionRegime::isolated);
    CHECK(find_link(rebuilt, missing) == nullptr);
    const auto links = cbo03_fixture::link_series();
    REQUIRE(!links.empty());
    CHECK(find_link(rebuilt, links[0].key) != nullptr);
}

static void canonical_order_independent() {
    const SystemStatsSnapshot snapshot = make_system_snapshot();
    std::vector<LinkStats> reversed_links(snapshot.links.rbegin(), snapshot.links.rend());
    std::vector<KernelStats> reversed_kernels(snapshot.kernels.rbegin(), snapshot.kernels.rend());
    SystemStatsSnapshot other(snapshot.generation, snapshot.stats_epoch, snapshot.overflow_count,
                              snapshot.topology_hash, snapshot.engine_commit, reversed_links,
                              reversed_kernels);
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    std::string a;
    std::string b;
    std::string err;
    REQUIRE(export_system_snapshot_csv(snapshot, identity, 7, config, a, err));
    REQUIRE(export_system_snapshot_csv(other, identity, 7, config, b, err));
    CHECK(a == b);

    const StatsSnapshot experts = make_expert_snapshot();
    std::vector<ExpertStats> reversed_experts(experts.experts.rbegin(), experts.experts.rend());
    std::vector<ExpertRoundStats> reversed_rounds(experts.rounds.rbegin(), experts.rounds.rend());
    StatsSnapshot other_experts(experts.generation, experts.epoch, experts.overflow_count,
                                reversed_experts, reversed_rounds);
    std::string ea;
    std::string eb;
    REQUIRE(export_expert_snapshot_csv(experts, identity, 7, config, ea, err));
    REQUIRE(export_expert_snapshot_csv(other_experts, identity, 7, config, eb, err));
    CHECK(ea == eb);
}

static void empty_snapshot_roundtrip() {
    StatsSnapshot empty_expert(0, 0, 0, {}, {});
    SystemStatsSnapshot empty_system(0, 0, 0, "topo-synth-1", "engine-synth-1", {}, {});
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    const SnapshotExpectation expected = make_expectation();
    std::string text;
    std::string err;
    REQUIRE(export_expert_snapshot_csv(empty_expert, identity, 7, config, text, err));
    CHECK(text.find(",0\n") != std::string::npos);
    ExpertSnapshotImport imported_expert;
    REQUIRE(import_expert_snapshot_csv(text, expected, config, imported_expert, err));
    CHECK(imported_expert.experts.empty() && imported_expert.rounds.empty());

    REQUIRE(export_system_snapshot_csv(empty_system, identity, 7, config, text, err));
    SystemSnapshotImport imported_system;
    REQUIRE(import_system_snapshot_csv(text, expected, config, imported_system, err));
    CHECK(imported_system.links.empty() && imported_system.kernels.empty());
}

static void schema_and_structure_validation() {
    const SystemStatsSnapshot snapshot = make_system_snapshot();
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    const SnapshotExpectation expected = make_expectation();
    std::string text;
    std::string err;
    REQUIRE(export_system_snapshot_csv(snapshot, identity, 7, config, text, err));

    auto expect_system_fail = [&](const std::string& bad) {
        SystemSnapshotImport out;
        std::string local_err;
        CHECK(!import_system_snapshot_csv(bad, expected, config, out, local_err));
        CHECK(!local_err.empty());
    };
    expect_system_fail("");
    expect_system_fail("not csv\n");
    expect_system_fail(text + "\n");
    std::string crlf = text;
    for (size_t i = 0; i < crlf.size(); ++i)
        if (crlf[i] == '\n') crlf[i] = '\r';
    expect_system_fail(crlf);
    std::string bad_schema = text;
    bad_schema.replace(0, std::string("cbo-stats-snapshot-csv-v1").size(), "cbo-stats-snapshot-csv-v2");
    expect_system_fail(bad_schema);
    std::string bad_kind = text;
    const size_t kind_start = bad_kind.find(',') + 1;
    bad_kind.replace(kind_start, 6, "expert");
    expect_system_fail(bad_kind);
    std::string no_final_newline = text.substr(0, text.size() - 1);
    expect_system_fail(no_final_newline);
    std::string header_extra = text;
    header_extra.insert(header_extra.find('\n'), ",extra");
    expect_system_fail(header_extra);
    std::string bad_row_count = text;
    const size_t first_newline = bad_row_count.find('\n');
    const size_t last_comma = bad_row_count.rfind(',', first_newline);
    bad_row_count.replace(last_comma + 1, first_newline - last_comma - 1, "99");
    expect_system_fail(bad_row_count);
    std::string extra_row = text;
    extra_row += "X,1\n";
    expect_system_fail(extra_row);
    std::string missing_row = text;
    const size_t last_line_start = missing_row.rfind('\n', missing_row.size() - 2) + 1;
    missing_row.erase(last_line_start);
    expect_system_fail(missing_row);

    // Reorder two link rows (unsorted) and duplicate the first link row.
    const size_t l1 = text.find("\nL,") + 1;
    const size_t l1_end = text.find('\n', l1) + 1;
    const size_t l2 = l1_end;
    const size_t l2_end = text.find('\n', l2) + 1;
    std::string reordered = text;
    reordered.replace(l1, l2_end - l1, text.substr(l2, l2_end - l2) + text.substr(l1, l1_end - l1));
    expect_system_fail(reordered);
    std::string duplicate = text;
    duplicate.insert(l1_end, text.substr(l1, l1_end - l1));
    expect_system_fail(duplicate);

    // Wrong field counts and unknown record types.
    std::string bad_field_count = text;
    bad_field_count.insert(bad_field_count.find('\n', bad_field_count.find("\nL,")) , ",extra");
    expect_system_fail(bad_field_count);
    std::string unknown_record = text;
    unknown_record.replace(l1, 1, "Q");
    expect_system_fail(unknown_record);
}

static void strict_numbers_enums_and_consistency() {
    const SystemStatsSnapshot snapshot = make_system_snapshot();
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    const SnapshotExpectation expected = make_expectation();
    std::string text;
    std::string err;
    REQUIRE(export_system_snapshot_csv(snapshot, identity, 7, config, text, err));
    const size_t l1 = text.find("\nL,") + 1;
    const size_t k1 = text.find("\nK,") + 1;
    REQUIRE(l1 < text.size() && k1 < text.size());

    auto expect_row_fail = [&](size_t line_start, size_t field, const std::string& value) {
        const std::string bad = replace_line_field(text, line_start, field, value);
        REQUIRE(bad != text);
        SystemSnapshotImport out;
        std::string local_err;
        CHECK(!import_system_snapshot_csv(bad, expected, config, out, local_err));
        CHECK(!local_err.empty());
    };

    // Link row fields: 6=size_bucket, 7=contention, 8=p2p bool, 16=bw50, 17=bw10, 5=path.
    expect_row_fail(l1, 6, "065536");
    expect_row_fail(l1, 6, "-1");
    expect_row_fail(l1, 8, "2");
    expect_row_fail(l1, 5, "network");
    expect_row_fail(l1, 7, "other");
    expect_row_fail(l1, 16, "nan");
    expect_row_fail(l1, 16, "inf");
    expect_row_fail(l1, 16, "-1");
    expect_row_fail(l1, 16, "01.5");
    expect_row_fail(l1, 16, "1.500");
    expect_row_fail(l1, 16, "0.0");
    expect_row_fail(l1, 16, "1e0");
    expect_row_fail(l1, 16, ".5");
    // Kernel row fields: 8=phase, 10=quant, 22=occupancy, 26=valid.
    expect_row_fail(k1, 8, "bogus");
    expect_row_fail(k1, 10, "int4");
    expect_row_fail(k1, 22, "1.5");
    expect_row_fail(k1, 22, "nan");
    expect_row_fail(k1, 26, "0");
    // Row metadata must match the envelope identity/epoch.
    expect_row_fail(l1, 1, "3");
    expect_row_fail(l1, 2, "topo-other");
    expect_row_fail(k1, 1, "3");
    expect_row_fail(k1, 2, "engine-other");
    expect_row_fail(k1, 3, "topo-other");
    // Kernel rows must also bind model_id to the envelope identity, even if every row agrees.
    expect_row_fail(k1, 5, "model-other");
    const std::string all_models = replace_all_kernel_models(text, "model-other");
    REQUIRE(all_models != text);
    SystemSnapshotImport model_out;
    std::string model_err;
    CHECK(!import_system_snapshot_csv(all_models, expected, config, model_out, model_err));
    CHECK(!model_err.empty());
}

static void mismatch_and_stale_validation() {
    const StatsSnapshot expert = make_expert_snapshot();
    const SystemStatsSnapshot system = make_system_snapshot();
    const SnapshotCodecConfig config = make_config();
    const SnapshotIdentity identity = make_identity();
    std::string expert_text;
    std::string system_text;
    std::string err;
    REQUIRE(export_expert_snapshot_csv(expert, identity, 7, config, expert_text, err));
    REQUIRE(export_system_snapshot_csv(system, identity, 7, config, system_text, err));

    auto expect_expert_fail = [&](const SnapshotExpectation& expected) {
        ExpertSnapshotImport out;
        std::string local_err;
        CHECK(!import_expert_snapshot_csv(expert_text, expected, config, out, local_err));
        CHECK(!local_err.empty());
    };
    auto expect_system_fail = [&](const SnapshotExpectation& expected) {
        SystemSnapshotImport out;
        std::string local_err;
        CHECK(!import_system_snapshot_csv(system_text, expected, config, out, local_err));
        CHECK(!local_err.empty());
    };

    SnapshotExpectation expected = make_expectation();
    expected.identity.model_id = "model-other";
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.identity.pack_sha256 = "pack-other";
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.identity.engine_commit = "engine-other";
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.identity.topology_hash = "topo-other";
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.identity.run_id = "run-other";
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.stats_epoch = 1;
    expect_expert_fail(expected);
    expect_system_fail(expected);
    expected = make_expectation();
    expected.placement_generation = 8;
    expect_expert_fail(expected);
    expect_system_fail(expected);

    // Corrupt a row's metadata in the text (not the header).
    const size_t l1 = system_text.find("\nL,") + 1;
    REQUIRE(l1 < system_text.size());
    const std::string bad_row = replace_line_field(system_text, l1, 2, "topo-other");
    REQUIRE(bad_row != system_text);
    SystemSnapshotImport out;
    CHECK(!import_system_snapshot_csv(bad_row, make_expectation(), config, out, err));
    CHECK(!err.empty());
}

static void privacy_and_unsafe_tokens() {
    const StatsSnapshot snapshot = make_expert_snapshot();
    const SnapshotCodecConfig config = make_config();
    SnapshotIdentity identity = make_identity();
    std::string out;
    std::string err;

    const std::vector<std::string> bad = {"/home/z000g9hu", "user@host", "has space",
                                          "line\nbreak", "semi;colon", "quote\"x"};
    for (const std::string& token : bad) {
        identity = make_identity();
        identity.run_id = token;
        CHECK(!export_expert_snapshot_csv(snapshot, identity, 7, config, out, err));
        CHECK(!err.empty());
    }
    identity = make_identity();
    identity.run_id = std::string(65, 'a');
    CHECK(!export_expert_snapshot_csv(snapshot, identity, 7, config, out, err));
    SnapshotCodecConfig tiny_strings = config;
    tiny_strings.max_string_bytes = 4;
    CHECK(!export_expert_snapshot_csv(snapshot, make_identity(), 7, tiny_strings, out, err));

    identity = make_identity();
    REQUIRE(export_expert_snapshot_csv(snapshot, identity, 7, config, out, err));
    ExpertSnapshotImport imported;
    std::string bad_row = out;
    const size_t pos = bad_row.find("decode");
    REQUIRE(pos != std::string::npos);
    bad_row.replace(pos, 6, "dec/ode");
    err.clear();
    CHECK(!import_expert_snapshot_csv(bad_row, make_expectation(), config, imported, err));
    CHECK(err.find("line 2") != std::string::npos);
}

static void caps_and_invalid_export() {
    const StatsSnapshot experts = make_expert_snapshot();
    const SystemStatsSnapshot system = make_system_snapshot();
    const SnapshotIdentity identity = make_identity();
    const SnapshotCodecConfig config = make_config();
    std::string text;
    std::string err;
    REQUIRE(export_expert_snapshot_csv(experts, identity, 7, config, text, err));

    SnapshotCodecConfig zero = config;
    zero.max_bytes = 0;
    CHECK(!export_expert_snapshot_csv(experts, identity, 7, zero, text, err));
    zero = config;
    zero.max_rows = 0;
    CHECK(!export_expert_snapshot_csv(experts, identity, 7, zero, text, err));
    zero = config;
    zero.max_string_bytes = 0;
    CHECK(!export_expert_snapshot_csv(experts, identity, 7, zero, text, err));

    SnapshotCodecConfig small_rows = config;
    small_rows.max_rows = 2;
    CHECK(!export_system_snapshot_csv(system, identity, 7, small_rows, text, err));
    CHECK(!export_expert_snapshot_csv(experts, identity, 7, small_rows, text, err));
    SnapshotCodecConfig small_bytes = config;
    small_bytes.max_bytes = 32;
    CHECK(!export_system_snapshot_csv(system, identity, 7, small_bytes, text, err));
    CHECK(!export_expert_snapshot_csv(experts, identity, 7, small_bytes, text, err));

    REQUIRE(export_expert_snapshot_csv(experts, identity, 7, config, text, err));
    ExpertSnapshotImport imported;
    SnapshotCodecConfig import_small_bytes = config;
    import_small_bytes.max_bytes = 10;
    CHECK(!import_expert_snapshot_csv(text, make_expectation(), import_small_bytes, imported, err));
    SnapshotCodecConfig import_small_rows = config;
    import_small_rows.max_rows = 1;
    CHECK(!import_expert_snapshot_csv(text, make_expectation(), import_small_rows, imported, err));

    // Invalid snapshot rows on export: NaN/out-of-range values and invalid enums.
    SnapshotIdentity mismatched = identity;
    mismatched.engine_commit = "engine-other";
    CHECK(!export_system_snapshot_csv(system, mismatched, 7, config, text, err));

    std::vector<ExpertStats> bad_experts = experts.experts;
    bad_experts[0].heat_time_fast = std::numeric_limits<double>::quiet_NaN();
    StatsSnapshot bad_heat(experts.generation, experts.epoch, experts.overflow_count, bad_experts,
                           experts.rounds);
    CHECK(!export_expert_snapshot_csv(bad_heat, identity, 7, config, text, err));

    bad_experts = experts.experts;
    bad_experts[0].confidence = 1.5;
    StatsSnapshot bad_conf(experts.generation, experts.epoch, experts.overflow_count, bad_experts,
                           experts.rounds);
    CHECK(!export_expert_snapshot_csv(bad_conf, identity, 7, config, text, err));

    bad_experts = experts.experts;
    bad_experts[0].phase = static_cast<ExpertPhase>(9);
    StatsSnapshot bad_enum(experts.generation, experts.epoch, experts.overflow_count, bad_experts,
                           experts.rounds);
    CHECK(!export_expert_snapshot_csv(bad_enum, identity, 7, config, text, err));

    bad_experts = experts.experts;
    bad_experts.push_back(bad_experts[0]);
    StatsSnapshot duplicate(experts.generation, experts.epoch, experts.overflow_count, bad_experts,
                            experts.rounds);
    CHECK(!export_expert_snapshot_csv(duplicate, identity, 7, config, text, err));

    std::vector<KernelStats> bad_kernels = system.kernels;
    bad_kernels[0].occupancy_ratio_sampled = 1.5;
    SystemStatsSnapshot bad_system(system.generation, system.stats_epoch, system.overflow_count,
                                   system.topology_hash, system.engine_commit, system.links,
                                   bad_kernels);
    CHECK(!export_system_snapshot_csv(bad_system, identity, 7, config, text, err));

    bad_kernels = system.kernels;
    bad_kernels[0].model_id = "model-other";
    SystemStatsSnapshot bad_model(system.generation, system.stats_epoch, system.overflow_count,
                                  system.topology_hash, system.engine_commit, system.links,
                                  bad_kernels);
    CHECK(!export_system_snapshot_csv(bad_model, identity, 7, config, text, err));
    CHECK(!err.empty());
}

static void privacy_identity_is_checked_on_import() {
    const StatsSnapshot experts = make_expert_snapshot();
    const SnapshotCodecConfig config = make_config();
    std::string text;
    std::string err;
    REQUIRE(export_expert_snapshot_csv(experts, make_identity(), 7, config, text, err));
    SnapshotExpectation expected = make_expectation();
    expected.identity.run_id = "bad/token";
    ExpertSnapshotImport imported;
    CHECK(!import_expert_snapshot_csv(text, expected, config, imported, err));
    CHECK(!err.empty());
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
    run("expert_roundtrip_zero_vs_unknown", expert_roundtrip_zero_vs_unknown);
    run("system_roundtrip_and_unknown", system_roundtrip_and_unknown);
    run("canonical_order_independent", canonical_order_independent);
    run("empty_snapshot_roundtrip", empty_snapshot_roundtrip);
    run("schema_and_structure_validation", schema_and_structure_validation);
    run("strict_numbers_enums_and_consistency", strict_numbers_enums_and_consistency);
    run("mismatch_and_stale_validation", mismatch_and_stale_validation);
    run("privacy_and_unsafe_tokens", privacy_and_unsafe_tokens);
    run("caps_and_invalid_export", caps_and_invalid_export);
    run("privacy_identity_is_checked_on_import", privacy_identity_is_checked_on_import);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
