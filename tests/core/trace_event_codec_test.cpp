// tests/core/trace_event_codec_test.cpp - exact host-only checks for CBO-04 trace codec.
#include "basalt/core/trace_event_codec.hpp"

#include <algorithm>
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

static TraceIdentity make_identity() {
    return TraceIdentity{"model-hash-mistral5", "pack-sha-synth", "engine-synth-1",
                         "topo-synth-1", "run-synth-1"};
}

static TraceCodecConfig make_config() {
    TraceCodecConfig config;
    config.max_bytes = 1 << 20;
    config.max_rows = 1024;
    config.max_string_bytes = 64;
    return config;
}

static TraceExpectation make_expectation() {
    TraceExpectation expected;
    expected.identity = make_identity();
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static TraceLog make_trace() {
    TraceLog log;
    log.dropped_events = 3;
    log.rounds = {
        TraceRound{2, 0, ExpertPhase::decode, 3, uint64_t{2500}},
        TraceRound{1, 1, ExpertPhase::prefill, 1, std::nullopt},
        TraceRound{1, 0, ExpertPhase::decode, 2, uint64_t{1400}},
        TraceRound{1, 0, ExpertPhase::decode, 1, uint64_t{1000}},
    };
    log.events = {
        TraceEvent{2, 0, ExpertPhase::decode, 3, 2, 2, TraceTier::cpu, 0, 0, 900},
        TraceEvent{1, 0, ExpertPhase::decode, 1, 3, 8, TraceTier::peer, 2048, 300, 700},
        TraceEvent{1, 1, ExpertPhase::prefill, 1, 1, 16, TraceTier::host_pinned, 4096, 800, 0},
        TraceEvent{1, 0, ExpertPhase::decode, 1, 0, 4, TraceTier::gpu_local, 0, 0, 500},
    };
    return log;
}

static std::vector<std::string> split_lines_copy(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        const size_t end = text.find('\n', start);
        if (end == std::string::npos) break;
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

static std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const std::string& line : lines) out += line + "\n";
    return out;
}

static std::string replace_line_field(const std::string& base, size_t line_no, size_t index,
                                      const std::string& value) {
    std::vector<std::string> lines = split_lines_copy(base);
    if (line_no >= lines.size()) return base;
    const std::string line = lines[line_no];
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
    if (index >= fields.size()) return base;
    fields[index] = value;
    std::string rebuilt;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) rebuilt.push_back(',');
        rebuilt += fields[i];
    }
    lines[line_no] = rebuilt;
    return join_lines(lines);
}

static std::string base_export() {
    std::string text;
    std::string err;
    const bool ok = export_trace_events_csv(make_trace(), make_identity(), 11, 7, make_config(),
                                            text, err);
    if (!ok) {
        std::fprintf(stderr, "base_export failed: %s\n", err.c_str());
        ++g_fail;
    }
    return text;
}

static void trace_roundtrip_canonical_and_empty_round() {
    const TraceCodecConfig config = make_config();
    const TraceLog log = make_trace();
    std::string text;
    std::string err;
    REQUIRE(export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    CHECK(std::string(trace_event_schema_version()) == "cbo-trace-events-csv-v1");
    const std::string expected =
        "cbo-trace-events-csv-v1,trace,4,4,11,7,3,model-hash-mistral5,pack-sha-synth,"
        "engine-synth-1,topo-synth-1,run-synth-1\n"
        "R,1,1,0,decode,1,1000\n"
        "E,2,0,decode,1,0,4,gpu_local,0,0,500\n"
        "E,3,0,decode,1,3,8,peer,2048,300,700\n"
        "R,4,1,0,decode,2,1400\n"
        "R,5,1,1,prefill,1,unknown\n"
        "E,6,1,prefill,1,1,16,host_pinned,4096,800,0\n"
        "R,7,2,0,decode,3,2500\n"
        "E,8,0,decode,3,2,2,cpu,0,0,900\n";
    CHECK(text == expected);

    TraceLog imported;
    REQUIRE(import_trace_events_csv(text, make_expectation(), config, imported, err));
    CHECK(imported.dropped_events == 3);
    REQUIRE(imported.rounds.size() == 4);
    REQUIRE(imported.events.size() == 4);
    CHECK(imported.rounds[0].request_seq == 1 && imported.rounds[0].layer_id == 0 &&
          imported.rounds[0].phase == ExpertPhase::decode && imported.rounds[0].round_id == 1);
    CHECK(imported.rounds[0].elapsed_ns && *imported.rounds[0].elapsed_ns == 1000);
    CHECK(imported.rounds[1].round_id == 2 && imported.rounds[1].elapsed_ns &&
          *imported.rounds[1].elapsed_ns == 1400);
    CHECK(imported.rounds[2].layer_id == 1 && imported.rounds[2].phase == ExpertPhase::prefill &&
          !imported.rounds[2].elapsed_ns);
    CHECK(imported.rounds[3].request_seq == 2 && imported.rounds[3].round_id == 3);
    CHECK(imported.events[0].expert_id == 0 && imported.events[0].tier == TraceTier::gpu_local &&
          imported.events[0].transfer_bytes == 0 && imported.events[0].transfer_ns == 0 &&
          imported.events[0].compute_ns == 500);
    CHECK(imported.events[1].expert_id == 3 && imported.events[1].tier == TraceTier::peer);
    CHECK(imported.events[2].expert_id == 1 && imported.events[2].request_seq == 1 &&
          imported.events[2].transfer_bytes == 4096 && imported.events[2].compute_ns == 0);
    CHECK(imported.events[3].expert_id == 2 && imported.events[3].request_seq == 2 &&
          imported.events[3].tier == TraceTier::cpu);

    std::string reexported;
    REQUIRE(export_trace_events_csv(imported, make_identity(), 11, 7, config, reexported, err));
    CHECK(reexported == text);
}

static void canonical_order_independent() {
    TraceLog reversed = make_trace();
    std::reverse(reversed.rounds.begin(), reversed.rounds.end());
    std::reverse(reversed.events.begin(), reversed.events.end());
    std::string text;
    std::string err;
    REQUIRE(export_trace_events_csv(reversed, make_identity(), 11, 7, make_config(), text, err));
    CHECK(text == base_export());

    TraceLog mixed = make_trace();
    std::swap(mixed.rounds[0], mixed.rounds[2]);
    std::swap(mixed.events[0], mixed.events[2]);
    std::string text2;
    REQUIRE(export_trace_events_csv(mixed, make_identity(), 11, 7, make_config(), text2, err));
    CHECK(text2 == text);
}

static void empty_trace_roundtrip_and_dropped_count() {
    TraceLog empty;
    empty.dropped_events = 5;
    std::string text;
    std::string err;
    REQUIRE(export_trace_events_csv(empty, make_identity(), 11, 7, make_config(), text, err));
    CHECK(text ==
          "cbo-trace-events-csv-v1,trace,0,0,11,7,5,model-hash-mistral5,pack-sha-synth,"
          "engine-synth-1,topo-synth-1,run-synth-1\n");
    TraceLog imported;
    REQUIRE(import_trace_events_csv(text, make_expectation(), make_config(), imported, err));
    CHECK(imported.rounds.empty() && imported.events.empty() && imported.dropped_events == 5);

    TraceLog max_dropped;
    max_dropped.dropped_events = std::numeric_limits<uint64_t>::max();
    REQUIRE(export_trace_events_csv(max_dropped, make_identity(), 0, 0, make_config(), text, err));
    TraceExpectation zero_expected = make_expectation();
    zero_expected.stats_epoch = 0;
    zero_expected.placement_generation = 0;
    REQUIRE(import_trace_events_csv(text, zero_expected, make_config(), imported, err));
    CHECK(imported.dropped_events == std::numeric_limits<uint64_t>::max());
    std::string reexported;
    REQUIRE(export_trace_events_csv(imported, make_identity(), 0, 0, make_config(), reexported, err));
    CHECK(reexported == text);
}

static void header_schema_and_structure_validation() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    CHECK(!import_trace_events_csv("", make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv("not a trace", make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv(base.substr(0, base.size() - 1), make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv(base + "\n", make_expectation(), config, out, err));
    std::string crlf = base;
    const size_t nl = crlf.find('\n');
    crlf.insert(nl, "\r");
    CHECK(!import_trace_events_csv(crlf, make_expectation(), config, out, err));

    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 0, "cbo-trace-events-csv-v2"),
                                   make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 1, "snapshot"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 2, "5"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 3, "5"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 2, "3"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 4, "011"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 6, "-3"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 11, ""), make_expectation(),
                                   config, out, err));
    std::string extra_header = base;
    extra_header.insert(extra_header.find('\n'), ",extra");
    CHECK(!import_trace_events_csv(extra_header, make_expectation(), config, out, err));

    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 0, "X"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 1, "4"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 3, 1, "2"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 1, "02"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 1, "0"), make_expectation(),
                                   config, out, err));
    std::string extra_round = base;
    const size_t r_end = extra_round.find('\n', extra_round.find('\n') + 1);
    extra_round.insert(r_end, ",0");
    CHECK(!import_trace_events_csv(extra_round, make_expectation(), config, out, err));
    std::string dropped_field = base;
    const size_t e_line_end = dropped_field.find('\n', dropped_field.find("\nE,2,") + 1);
    const size_t last_comma = dropped_field.rfind(',', e_line_end);
    dropped_field.erase(last_comma, e_line_end - last_comma);
    CHECK(!import_trace_events_csv(dropped_field, make_expectation(), config, out, err));
}

static void strict_record_order_and_binding() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    // Event must match its preceding round key.
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 4, "2"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 2, "1"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 3, "prefill"), make_expectation(),
                                   config, out, err));
    // Event before any round.
    std::string ev_first =
        "cbo-trace-events-csv-v1,trace,1,1,11,7,3,model-hash-mistral5,pack-sha-synth,"
        "engine-synth-1,topo-synth-1,run-synth-1\n"
        "E,1,0,decode,1,0,4,gpu_local,0,0,0\n"
        "R,2,1,0,decode,1,1000\n";
    CHECK(!import_trace_events_csv(ev_first, make_expectation(), config, out, err));
    // Expert order and duplicate keys within a round.
    std::string descending = replace_line_field(base, 2, 5, "5");
    descending = replace_line_field(descending, 3, 5, "1");
    CHECK(!import_trace_events_csv(descending, make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 3, 5, "0"), make_expectation(),
                                   config, out, err));
    // Request sequence monotonic and round id strict per layer/phase.
    CHECK(!import_trace_events_csv(replace_line_field(base, 5, 2, "3"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 7, 5, "2"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 7, 5, "1"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 4, 5, "1"), make_expectation(),
                                   config, out, err));

    // Exporter-side binding checks.
    TraceLog log = make_trace();
    log.events[0].request_seq = 3;
    std::string text;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.events[1].round_id = 99;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.events.push_back(log.events[0]);
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.rounds.push_back(log.rounds[0]);
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.rounds[0].request_seq = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.rounds[0].round_id = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
}

static void strict_numbers_enums_and_rows() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 3, "00"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 3, "+0"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 3, "-1"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 3, "0x1"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 3, "4294967296"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 4, "Decode"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 4, "unknown"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 6, "01000"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 6, "1e3"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 6, "+1000"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 1, 6, "unknown "), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 6, "0"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 6, "04"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 6, "-4"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 7, "GPU_LOCAL"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 7, "local"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 5, "01"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 8, "01"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 9, "+0"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 2, 10, "1.0"), make_expectation(),
                                   config, out, err));

    std::string text;
    TraceLog log = make_trace();
    log.rounds[0].phase = static_cast<ExpertPhase>(9);
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.events[0].tier = static_cast<TraceTier>(9);
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.events[0].rows = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.events[0].phase = static_cast<ExpertPhase>(9);
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
}

static void mismatch_and_stale_validation() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    for (int field = 0; field < 5; ++field) {
        TraceExpectation expected = make_expectation();
        if (field == 0) expected.identity.model_id = "model-other";
        if (field == 1) expected.identity.pack_sha256 = "pack-other";
        if (field == 2) expected.identity.engine_commit = "engine-other";
        if (field == 3) expected.identity.topology_hash = "topo-other";
        if (field == 4) expected.identity.run_id = "run-other";
        CHECK(!import_trace_events_csv(base, expected, config, out, err));
    }
    TraceExpectation expected = make_expectation();
    expected.stats_epoch = 12;
    CHECK(!import_trace_events_csv(base, expected, config, out, err));
    expected = make_expectation();
    expected.placement_generation = 8;
    CHECK(!import_trace_events_csv(base, expected, config, out, err));
    expected = make_expectation();
    expected.identity.run_id = "bad/token";
    CHECK(!import_trace_events_csv(base, expected, config, out, err));

    const TraceLog log = make_trace();
    std::string text;
    TraceIdentity identity = make_identity();
    identity.model_id = "bad/token";
    CHECK(!export_trace_events_csv(log, identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.pack_sha256 = "pack@host";
    CHECK(!export_trace_events_csv(log, identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.engine_commit.clear();
    CHECK(!export_trace_events_csv(log, identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.topology_hash = "topo synth";
    CHECK(!export_trace_events_csv(log, identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.run_id = "run\nother";
    CHECK(!export_trace_events_csv(log, identity, 11, 7, config, text, err));
}

static void privacy_and_unsafe_tokens() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    // Trace rows carry only numeric/enum fields and identity tokens have safe charset.
    CHECK(base.find('@') == std::string::npos);
    CHECK(base.find('"') == std::string::npos);
    CHECK(base.find("prompt") == std::string::npos);
    TraceLog out;
    std::string err;
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 7, "bad/token"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 8, "pack@host"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 9, "bad engine"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 10, "topo\ttab"), make_expectation(),
                                   config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 11, std::string(65, 'a')),
                                   make_expectation(), config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 0, 7, ""), make_expectation(),
                                   config, out, err));

    TraceIdentity identity = make_identity();
    identity.run_id = "a/b";
    std::string text;
    CHECK(!export_trace_events_csv(make_trace(), identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.pack_sha256 = "user@host";
    CHECK(!export_trace_events_csv(make_trace(), identity, 11, 7, config, text, err));
    identity = make_identity();
    identity.model_id = std::string(65, 'a');
    CHECK(!export_trace_events_csv(make_trace(), identity, 11, 7, config, text, err));
}

static void caps_and_invalid_export() {
    const TraceLog log = make_trace();
    std::string text;
    std::string err;
    TraceCodecConfig config = make_config();
    config.max_bytes = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    config = make_config();
    config.max_rows = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    config = make_config();
    config.max_string_bytes = 0;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));

    config = make_config();
    config.max_rows = 7;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    const std::string base = base_export();
    TraceLog out;
    CHECK(!import_trace_events_csv(base, make_expectation(), config, out, err));
    config = make_config();
    config.max_rows = 8;
    REQUIRE(export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    REQUIRE(import_trace_events_csv(text, make_expectation(), config, out, err));

    config = make_config();
    config.max_bytes = 64;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    config = make_config();
    config.max_bytes = 10;
    CHECK(!import_trace_events_csv(base, make_expectation(), config, out, err));
    config = make_config();
    config.max_string_bytes = 5;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    CHECK(!import_trace_events_csv(base, make_expectation(), config, out, err));

    TraceLog single;
    single.rounds.push_back(TraceRound{1, 0, ExpertPhase::decode, 1, uint64_t{0}});
    config = make_config();
    config.max_rows = 1;
    REQUIRE(export_trace_events_csv(single, make_identity(), 11, 7, config, text, err));
    REQUIRE(import_trace_events_csv(text, make_expectation(), config, out, err));
    CHECK(out.rounds.size() == 1 && out.rounds[0].elapsed_ns && *out.rounds[0].elapsed_ns == 0);
}

static void elapsed_unknown_and_monotonic_validation() {
    const std::string base = base_export();
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    // Monotonic per layer/phase: increasing/equal accepted, regression rejected.
    CHECK(import_trace_events_csv(replace_line_field(base, 7, 6, "1400"), make_expectation(),
                                  config, out, err));
    CHECK(!import_trace_events_csv(replace_line_field(base, 7, 6, "1399"), make_expectation(),
                                   config, out, err));
    // Separate (layer, phase) keys are independent.
    CHECK(import_trace_events_csv(replace_line_field(base, 5, 6, "100"), make_expectation(),
                                  config, out, err));
    // Unknown between known rounds keeps the last known comparison value.
    std::string unknown_mid = replace_line_field(base, 4, 6, "unknown");
    REQUIRE(import_trace_events_csv(unknown_mid, make_expectation(), config, out, err));
    CHECK(!out.rounds[1].elapsed_ns);
    CHECK(!import_trace_events_csv(replace_line_field(unknown_mid, 7, 6, "999"),
                                   make_expectation(), config, out, err));
    CHECK(import_trace_events_csv(replace_line_field(unknown_mid, 7, 6, "1000"),
                                  make_expectation(), config, out, err));

    // Exporter-side elapsed regression and zero/unknown distinction.
    TraceLog log = make_trace();
    log.rounds[0].elapsed_ns = 1399;   // request 2 round 3 follows 1400 on layer 0 decode
    std::string text;
    CHECK(!export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    log = make_trace();
    log.rounds[2].elapsed_ns.reset();
    REQUIRE(export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    CHECK(text.find("R,4,1,0,decode,2,unknown\n") != std::string::npos);
    log.rounds[0].elapsed_ns = std::nullopt;
    REQUIRE(export_trace_events_csv(log, make_identity(), 11, 7, config, text, err));
    TraceLog imported;
    REQUIRE(import_trace_events_csv(text, make_expectation(), config, imported, err));
    CHECK(!imported.rounds[2].elapsed_ns && !imported.rounds[3].elapsed_ns);
}

static void canonical_round_block_order_validation() {
    const TraceCodecConfig config = make_config();
    TraceLog out;
    std::string err;
    const std::string prefix =
        "cbo-trace-events-csv-v1,trace,2,0,11,7,0,model-hash-mistral5,pack-sha-synth,"
        "engine-synth-1,topo-synth-1,run-synth-1\n";
    // Canonical block order inside one request: layer 0 prefill before layer 0 decode,
    // then layer 1 prefill; swapped cross-phase/cross-layer blocks must fail closed.
    const std::string canonical = prefix +
        "R,1,1,0,prefill,1,1000\n"
        "R,2,1,0,decode,1,1000\n";
    REQUIRE(import_trace_events_csv(canonical, make_expectation(), config, out, err));
    const std::string swapped_phase = prefix +
        "R,1,1,0,decode,1,1000\n"
        "R,2,1,0,prefill,1,1000\n";
    CHECK(!import_trace_events_csv(swapped_phase, make_expectation(), config, out, err));
    const std::string swapped_layer = prefix +
        "R,1,1,1,prefill,1,1000\n"
        "R,2,1,0,decode,1,1000\n";
    CHECK(!import_trace_events_csv(swapped_layer, make_expectation(), config, out, err));
    const std::string swapped_layer_phase = prefix +
        "R,1,1,1,prefill,1,1000\n"
        "R,2,1,0,prefill,1,1000\n";
    CHECK(!import_trace_events_csv(swapped_layer_phase, make_expectation(), config, out, err));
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
    run("trace_roundtrip_canonical_and_empty_round", trace_roundtrip_canonical_and_empty_round);
    run("canonical_order_independent", canonical_order_independent);
    run("empty_trace_roundtrip_and_dropped_count", empty_trace_roundtrip_and_dropped_count);
    run("header_schema_and_structure_validation", header_schema_and_structure_validation);
    run("strict_record_order_and_binding", strict_record_order_and_binding);
    run("canonical_round_block_order_validation", canonical_round_block_order_validation);
    run("strict_numbers_enums_and_rows", strict_numbers_enums_and_rows);
    run("mismatch_and_stale_validation", mismatch_and_stale_validation);
    run("privacy_and_unsafe_tokens", privacy_and_unsafe_tokens);
    run("caps_and_invalid_export", caps_and_invalid_export);
    run("elapsed_unknown_and_monotonic_validation", elapsed_unknown_and_monotonic_validation);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
