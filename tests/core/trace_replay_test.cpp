// tests/core/trace_replay_test.cpp - exact host-only checks for CBO-04 replay core.
#include "basalt/core/trace_replay.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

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

static bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

static TraceIdentity make_identity() {
    return TraceIdentity{"model-hash-synth", "pack-sha-synth", "engine-synth-1", "topo-synth-1",
                         "run-synth-1"};
}

static TraceExpectation make_expectation() {
    TraceExpectation expected;
    expected.identity = make_identity();
    expected.stats_epoch = 11;
    expected.placement_generation = 7;
    return expected;
}

static ReplayConfig make_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 1024;
    config.max_events = 4096;
    config.max_string_bytes = 64;
    return config;
}

static TraceLog make_hand_trace() {
    TraceLog log;
    log.dropped_events = 4;
    log.rounds = {
        TraceRound{1, 0, ExpertPhase::decode, 1, uint64_t{0}},
        TraceRound{1, 1, ExpertPhase::prefill, 1, uint64_t{100}},
        TraceRound{2, 0, ExpertPhase::decode, 2, uint64_t{200}},
        TraceRound{2, 1, ExpertPhase::prefill, 2, uint64_t{300}},
        TraceRound{3, 0, ExpertPhase::decode, 3, uint64_t{400}},
        TraceRound{4, 0, ExpertPhase::decode, 4, uint64_t{500}},
        TraceRound{4, 1, ExpertPhase::prefill, 3, std::nullopt},
        TraceRound{5, 0, ExpertPhase::decode, 5, uint64_t{600}},
        TraceRound{5, 1, ExpertPhase::prefill, 4, uint64_t{700}},
    };
    log.events = {
        TraceEvent{1, 0, ExpertPhase::decode, 1, 0, 4, TraceTier::gpu_local, 0, 0, 500},
        TraceEvent{1, 0, ExpertPhase::decode, 1, 3, 8, TraceTier::peer, 2048, 300, 700},
        TraceEvent{1, 1, ExpertPhase::prefill, 1, 1, 16, TraceTier::host_pinned, 4096, 800, 0},
        TraceEvent{2, 1, ExpertPhase::prefill, 2, 1, 2, TraceTier::cpu, 0, 0, 900},
        TraceEvent{3, 0, ExpertPhase::decode, 3, 0, 1, TraceTier::gpu_local, 0, 0, 100},
        TraceEvent{4, 0, ExpertPhase::decode, 4, 2, 3, TraceTier::peer, 3000, 100, 200},
        TraceEvent{4, 1, ExpertPhase::prefill, 3, 1, 5, TraceTier::host_pinned, 500, 50, 60},
        TraceEvent{5, 0, ExpertPhase::decode, 5, 0, 2, TraceTier::gpu_local, 0, 0, 250},
        TraceEvent{5, 1, ExpertPhase::prefill, 4, 4, 6, TraceTier::host_pageable, 600, 70, 80},
    };
    return log;
}

static void exact_metrics_and_split() {
    const TraceLog log = make_hand_trace();
    const ReplayConfig config = make_config();
    ReplayReport report;
    std::string err;
    REQUIRE(replay_trace(log, make_expectation(), config, "trace", false, report, err));
    CHECK(std::string(trace_replay_schema_version()) == "cbo-trace-replay-report-v1");
    CHECK(report.source_label == "trace");
    CHECK(!report.synthetic_fixture);
    CHECK(report.stats_epoch == 11 && report.placement_generation == 7);

    // 5 requests at 60/20/20 -> 3/1/1 chronological request segments.
    CHECK(report.train.counters.request_count == 3);
    CHECK(report.validation.counters.request_count == 1);
    CHECK(report.holdout.counters.request_count == 1);
    CHECK(report.total.counters.request_count == 5);

    const ReplayCounters& t = report.train.counters;
    CHECK(t.round_count == 5);
    CHECK(t.route_event_count == 5);
    CHECK(t.empty_round_count == 1);
    CHECK(t.routed_rows_total == 31);
    CHECK(t.distinct_expert_phase_keys == 3);
    CHECK(t.repeat_route_event_count == 2);
    CHECK(t.distinct_expert_ids == 3);
    CHECK(t.distinct_layers == 2);
    CHECK(t.unknown_elapsed_round_count == 0);
    CHECK(t.known_elapsed_round_count == 5);
    CHECK(t.elapsed_span_ns == 400);
    CHECK(t.transfer_event_count == 2);
    CHECK(t.transfer_bytes_total == 6144);
    CHECK(t.transfer_ns_total == 1100);
    CHECK(t.compute_ns_total == 2200);
    CHECK(t.recorded_event_ns_total == 3300);
    CHECK(t.max_events_per_round == 2);
    CHECK(t.max_rounds_per_request == 2);
    CHECK(t.dropped_events == 0);
    CHECK(near(report.train.local_route_ratio, 0.4));
    CHECK(near(report.train.repeat_route_ratio, 0.4));
    CHECK(near(report.train.transfer_bytes_per_routed_row, 6144.0 / 31.0));
    CHECK(near(report.train.recorded_event_ns_per_route, 660.0));
    const auto& tr_pre = report.train.phases[static_cast<size_t>(ExpertPhase::prefill)];
    const auto& tr_dec = report.train.phases[static_cast<size_t>(ExpertPhase::decode)];
    CHECK(tr_pre.round_count == 2 && tr_pre.route_event_count == 2 && tr_pre.routed_rows_total == 18);
    CHECK(tr_pre.transfer_bytes_total == 4096 && tr_pre.transfer_ns_total == 800 &&
          tr_pre.compute_ns_total == 900);
    CHECK(tr_dec.round_count == 3 && tr_dec.route_event_count == 3 && tr_dec.routed_rows_total == 13);
    CHECK(tr_dec.transfer_bytes_total == 2048 && tr_dec.transfer_ns_total == 300 &&
          tr_dec.compute_ns_total == 1300);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::gpu_local)].route_event_count == 2);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::gpu_local)].routed_rows_total == 5);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::gpu_local)].compute_ns_total == 600);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::peer)].transfer_bytes_total == 2048);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::host_pinned)].transfer_bytes_total == 4096);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::cpu)].route_event_count == 1);
    CHECK(report.train.tiers[static_cast<size_t>(TraceTier::host_pageable)].route_event_count == 0);

    const ReplayCounters& v = report.validation.counters;
    CHECK(v.round_count == 2 && v.route_event_count == 2 && v.routed_rows_total == 8);
    CHECK(v.empty_round_count == 0 && v.distinct_expert_phase_keys == 2 &&
          v.repeat_route_event_count == 0);
    CHECK(v.known_elapsed_round_count == 1 && v.unknown_elapsed_round_count == 1 &&
          v.elapsed_span_ns == 0);
    CHECK(v.transfer_event_count == 2 && v.transfer_bytes_total == 3500 &&
          v.transfer_ns_total == 150 && v.compute_ns_total == 260 &&
          v.recorded_event_ns_total == 410);
    CHECK(near(report.validation.local_route_ratio, 0.0));
    CHECK(near(report.validation.transfer_bytes_per_routed_row, 437.5));
    CHECK(near(report.validation.recorded_event_ns_per_route, 205.0));

    const ReplayCounters& h = report.holdout.counters;
    CHECK(h.round_count == 2 && h.route_event_count == 2 && h.routed_rows_total == 8);
    CHECK(h.distinct_expert_phase_keys == 2 && h.repeat_route_event_count == 0);
    CHECK(h.known_elapsed_round_count == 2 && h.unknown_elapsed_round_count == 0 &&
          h.elapsed_span_ns == 100);
    CHECK(h.transfer_event_count == 1 && h.transfer_bytes_total == 600 &&
          h.transfer_ns_total == 70 && h.compute_ns_total == 330 &&
          h.recorded_event_ns_total == 400);
    CHECK(near(report.holdout.local_route_ratio, 0.5));
    CHECK(near(report.holdout.transfer_bytes_per_routed_row, 75.0));
    CHECK(near(report.holdout.recorded_event_ns_per_route, 200.0));

    const ReplayCounters& all = report.total.counters;
    CHECK(all.request_count == 5 && all.round_count == 9 && all.route_event_count == 9);
    CHECK(all.empty_round_count == 1 && all.routed_rows_total == 47);
    CHECK(all.distinct_expert_phase_keys == 5 && all.repeat_route_event_count == 4);
    CHECK(all.distinct_expert_ids == 5 && all.distinct_layers == 2);
    CHECK(all.known_elapsed_round_count == 8 && all.unknown_elapsed_round_count == 1);
    CHECK(all.elapsed_span_ns == 700);
    CHECK(all.transfer_event_count == 5 && all.transfer_bytes_total == 10244);
    CHECK(all.transfer_ns_total == 1320 && all.compute_ns_total == 2790);
    CHECK(all.recorded_event_ns_total == 4110);
    CHECK(all.max_events_per_round == 2 && all.max_rounds_per_request == 2);
    CHECK(all.dropped_events == 4);
    CHECK(near(report.total.local_route_ratio, 3.0 / 9.0));
    CHECK(near(report.total.repeat_route_ratio, 4.0 / 9.0));
    CHECK(near(report.total.transfer_bytes_per_routed_row, 10244.0 / 47.0));
    CHECK(near(report.total.recorded_event_ns_per_route, 4110.0 / 9.0));
    const auto& all_pre = report.total.phases[static_cast<size_t>(ExpertPhase::prefill)];
    const auto& all_dec = report.total.phases[static_cast<size_t>(ExpertPhase::decode)];
    CHECK(all_pre.round_count == 4 && all_pre.route_event_count == 4 &&
          all_pre.routed_rows_total == 29 && all_pre.transfer_bytes_total == 5196 &&
          all_pre.transfer_ns_total == 920 && all_pre.compute_ns_total == 1040);
    CHECK(all_dec.round_count == 5 && all_dec.route_event_count == 5 &&
          all_dec.routed_rows_total == 18 && all_dec.transfer_bytes_total == 5048 &&
          all_dec.transfer_ns_total == 400 && all_dec.compute_ns_total == 1750);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::gpu_local)].route_event_count == 3);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::gpu_local)].routed_rows_total == 7);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::peer)].routed_rows_total == 11);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::host_pinned)].routed_rows_total == 21);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::host_pageable)].routed_rows_total == 6);
    CHECK(report.total.tiers[static_cast<size_t>(TraceTier::cpu)].routed_rows_total == 2);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::verify)].route_event_count == 0);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::draft)].route_event_count == 0);
}

static void split_rules_and_rejections() {
    // 8 requests at 50/25/25 -> 4/2/2; 3 requests at 60/20/20 -> 1/1/1.
    TraceLog eight;
    for (uint32_t r = 1; r <= 8; ++r) {
        eight.rounds.push_back(TraceRound{r, 0, ExpertPhase::decode, r, uint64_t{r * 10}});
        eight.events.push_back(TraceEvent{r, 0, ExpertPhase::decode, r, 0, 1, TraceTier::gpu_local,
                                          0, 0, 10});
    }
    ReplayConfig config = make_config();
    config.split = ReplaySplitPercent{50, 25, 25};
    ReplayReport report;
    std::string err;
    REQUIRE(replay_trace(eight, make_expectation(), config, "trace", false, report, err));
    CHECK(report.train.counters.request_count == 4);
    CHECK(report.validation.counters.request_count == 2);
    CHECK(report.holdout.counters.request_count == 2);
    CHECK(report.train.counters.round_count == 4);
    CHECK(report.validation.counters.round_count == 2);
    CHECK(report.holdout.counters.round_count == 2);
    CHECK(report.train.counters.elapsed_span_ns == 30);
    CHECK(report.validation.counters.elapsed_span_ns == 10);
    CHECK(report.holdout.counters.elapsed_span_ns == 10);

    TraceLog three;
    for (uint32_t r = 1; r <= 3; ++r) {
        three.rounds.push_back(TraceRound{r, 0, ExpertPhase::decode, r, uint64_t{r}});
    }
    config = make_config();
    REQUIRE(replay_trace(three, make_expectation(), config, "trace", false, report, err));
    CHECK(report.train.counters.request_count == 1);
    CHECK(report.validation.counters.request_count == 1);
    CHECK(report.holdout.counters.request_count == 1);

    config.split = ReplaySplitPercent{60, 20, 19};
    CHECK(!replay_trace(three, make_expectation(), config, "trace", false, report, err));
    config.split = ReplaySplitPercent{60, 40, 0};
    CHECK(!replay_trace(three, make_expectation(), config, "trace", false, report, err));
    config = make_config();
    TraceLog two;
    for (uint32_t r = 1; r <= 2; ++r) {
        two.rounds.push_back(TraceRound{r, 0, ExpertPhase::decode, r, uint64_t{r}});
    }
    CHECK(!replay_trace(two, make_expectation(), config, "trace", false, report, err));
    CHECK(!replay_trace(TraceLog{}, make_expectation(), config, "trace", false, report, err));
}

static void unknown_vs_zero_elapsed() {
    TraceLog log;
    for (uint32_t r = 1; r <= 3; ++r) {
        TraceRound round{r, 0, ExpertPhase::decode, r, std::nullopt};
        if (r == 1) round.elapsed_ns = uint64_t{0};
        if (r == 3) round.elapsed_ns = uint64_t{5};
        log.rounds.push_back(round);
    }
    ReplayReport report;
    std::string err;
    REQUIRE(replay_trace(log, make_expectation(), make_config(), "trace", false, report, err));
    CHECK(report.total.counters.known_elapsed_round_count == 2);
    CHECK(report.total.counters.unknown_elapsed_round_count == 1);
    CHECK(report.total.counters.elapsed_span_ns == 5);
    CHECK(report.train.counters.known_elapsed_round_count == 1);
    CHECK(report.train.counters.elapsed_span_ns == 0);
}

static void deterministic_seed_and_report() {
    const TraceLog log = make_hand_trace();
    ReplayConfig config = make_config();
    ReplayReport a;
    ReplayReport b;
    std::string err;
    REQUIRE(replay_trace(log, make_expectation(), config, "trace", false, a, err));
    REQUIRE(replay_trace(log, make_expectation(), config, "trace", false, b, err));
    const std::string ja = render_trace_replay_report_json(a);
    const std::string jb = render_trace_replay_report_json(b);
    CHECK(ja == jb);
    CHECK(!ja.empty() && ja.back() == '\n');
    CHECK(ja.find("\"schema\":\"cbo-trace-replay-report-v1\"") != std::string::npos);
    CHECK(ja.find("\"ordering\":\"canonical-trace-order\"") != std::string::npos);
    CHECK(ja.find("\"output_tps\"") == std::string::npos);
    CHECK(ja.find("\"throughput_tps\"") == std::string::npos);
    CHECK(ja.find("\"seed\":1214") != std::string::npos);
    CHECK(ja.find("\"dropped_events\":4") != std::string::npos);

    ReplayConfig other_seed = config;
    other_seed.seed = 99;
    ReplayReport c;
    REQUIRE(replay_trace(log, make_expectation(), other_seed, "trace", false, c, err));
    const std::string jc = render_trace_replay_report_json(c);
    CHECK(jc.find("\"seed\":99") != std::string::npos);
    CHECK(c.total.counters.route_event_count == a.total.counters.route_event_count);
    CHECK(c.total.counters.transfer_bytes_total == a.total.counters.transfer_bytes_total);
    CHECK(c.total.counters.recorded_event_ns_total == a.total.counters.recorded_event_ns_total);
    CHECK(render_trace_replay_report_json(c) == jc);
}

static bool export_import_roundtrip(const TraceLog& log, const TraceIdentity& identity,
                                    const TraceExpectation& expected, TraceLog& out,
                                    std::string& csv) {
    TraceCodecConfig codec;
    codec.max_bytes = 1 << 20;
    codec.max_rows = 4096;
    codec.max_string_bytes = 64;
    std::string err;
    if (!export_trace_events_csv(log, identity, expected.stats_epoch,
                                 expected.placement_generation, codec, csv, err)) {
        return false;
    }
    return import_trace_events_csv(csv, expected, codec, out, err);
}

static void fixtures_roundtrip_and_locality() {
    const SyntheticTraceScenario scenarios[] = {
        SyntheticTraceScenario::high_locality, SyntheticTraceScenario::low_locality,
        SyntheticTraceScenario::burst_idle, SyntheticTraceScenario::all_phases_tiers};
    double high_repeat = 0;
    double low_repeat = 0;
    for (const auto scenario : scenarios) {
        const std::string name = synthetic_trace_scenario_name(scenario);
        CHECK(!name.empty());
        SyntheticTraceScenario parsed = SyntheticTraceScenario::high_locality;
        CHECK(synthetic_trace_scenario_from_name(name, parsed));
        CHECK(parsed == scenario);

        TraceLog log_a;
        TraceLog log_b;
        std::string err;
        REQUIRE(make_synthetic_trace(scenario, 1214, log_a, err));
        REQUIRE(make_synthetic_trace(scenario, 1214, log_b, err));
        const TraceIdentity identity = synthetic_trace_identity(scenario, 1214);
        TraceExpectation expected;
        expected.identity = identity;
        expected.stats_epoch = 1;
        expected.placement_generation = 1;
        std::string csv_a;
        std::string csv_b;
        TraceLog imported_a;
        TraceLog imported_b;
        REQUIRE(export_import_roundtrip(log_a, identity, expected, imported_a, csv_a));
        REQUIRE(export_import_roundtrip(log_b, identity, expected, imported_b, csv_b));
        CHECK(csv_a == csv_b);
        CHECK(imported_a.rounds.size() == log_a.rounds.size());
        CHECK(imported_a.events.size() == log_a.events.size());

        ReplayConfig config = make_config();
        config.seed = 1214;
        ReplayReport report_a;
        ReplayReport report_b;
        REQUIRE(replay_trace(imported_a, expected, config, "synthetic-" + name, true, report_a, err));
        REQUIRE(replay_trace(imported_b, expected, config, "synthetic-" + name, true, report_b, err));
        CHECK(render_trace_replay_report_json(report_a) ==
              render_trace_replay_report_json(report_b));
        CHECK(report_a.synthetic_fixture);
        CHECK(report_a.source_label == "synthetic-" + name);
        CHECK(report_a.train.counters.request_count > 0);
        CHECK(report_a.validation.counters.request_count > 0);
        CHECK(report_a.holdout.counters.request_count > 0);
        CHECK(report_a.total.counters.round_count > 0);
        CHECK(report_a.total.counters.route_event_count > 0);
        CHECK(report_a.total.counters.route_event_count == imported_a.events.size());
        uint64_t phase_events = 0;
        uint64_t tier_events = 0;
        for (const auto& p : report_a.total.phases) phase_events += p.route_event_count;
        for (const auto& t : report_a.total.tiers) tier_events += t.route_event_count;
        CHECK(phase_events == report_a.total.counters.route_event_count);
        CHECK(tier_events == report_a.total.counters.route_event_count);
        if (scenario == SyntheticTraceScenario::all_phases_tiers) {
            for (const auto& p : report_a.total.phases) CHECK(p.route_event_count > 0);
            for (const auto& t : report_a.total.tiers) CHECK(t.route_event_count > 0);
        }
        if (scenario == SyntheticTraceScenario::burst_idle) {
            CHECK(report_a.total.counters.unknown_elapsed_round_count > 0);
            CHECK(report_a.total.counters.elapsed_span_ns > 1000000000ULL);
        }
        if (scenario == SyntheticTraceScenario::high_locality) {
            high_repeat = report_a.total.repeat_route_ratio;
        }
        if (scenario == SyntheticTraceScenario::low_locality) {
            low_repeat = report_a.total.repeat_route_ratio;
        }

        TraceLog log_other;
        REQUIRE(make_synthetic_trace(scenario, 999, log_other, err));
        const TraceIdentity identity_other = synthetic_trace_identity(scenario, 999);
        TraceExpectation expected_other;
        expected_other.identity = identity_other;
        expected_other.stats_epoch = 1;
        expected_other.placement_generation = 1;
        std::string csv_other;
        TraceLog imported_other;
        REQUIRE(export_import_roundtrip(log_other, identity_other, expected_other, imported_other,
                                        csv_other));
        CHECK(csv_other != csv_a);
    }
    CHECK(high_repeat > low_repeat);
    SyntheticTraceScenario bad;
    CHECK(!synthetic_trace_scenario_from_name("nope", bad));
    CHECK(!synthetic_trace_scenario_from_name("", bad));
}

static void rejects_noncanonical_and_invalid() {
    const TraceExpectation expected = make_expectation();
    const ReplayConfig config = make_config();
    ReplayReport report;
    std::string err;

    TraceLog base = make_hand_trace();
    REQUIRE(replay_trace(base, expected, config, "trace", false, report, err));

    TraceLog swapped = base;
    std::swap(swapped.rounds[0], swapped.rounds[1]);
    CHECK(!replay_trace(swapped, expected, config, "trace", false, report, err));

    TraceLog duplicate = base;
    duplicate.rounds.push_back(duplicate.rounds[0]);
    CHECK(!replay_trace(duplicate, expected, config, "trace", false, report, err));

    TraceLog missing_round = base;
    missing_round.events[0].round_id = 999;
    CHECK(!replay_trace(missing_round, expected, config, "trace", false, report, err));

    TraceLog request_mismatch = base;
    request_mismatch.events[0].request_seq = 2;
    CHECK(!replay_trace(request_mismatch, expected, config, "trace", false, report, err));

    TraceLog event_order = base;
    std::swap(event_order.events[0], event_order.events[1]);
    CHECK(!replay_trace(event_order, expected, config, "trace", false, report, err));

    TraceLog zero_rows = base;
    zero_rows.events[0].rows = 0;
    CHECK(!replay_trace(zero_rows, expected, config, "trace", false, report, err));

    TraceLog bad_tier = base;
    bad_tier.events[0].tier = static_cast<TraceTier>(99);
    CHECK(!replay_trace(bad_tier, expected, config, "trace", false, report, err));

    TraceLog bad_phase = base;
    bad_phase.rounds[0].phase = static_cast<ExpertPhase>(99);
    CHECK(!replay_trace(bad_phase, expected, config, "trace", false, report, err));

    TraceLog elapsed_regress = base;
    elapsed_regress.rounds[4].elapsed_ns = uint64_t{150};
    CHECK(!replay_trace(elapsed_regress, expected, config, "trace", false, report, err));

    TraceLog round_regress = base;
    round_regress.rounds[2].round_id = 1;
    CHECK(!replay_trace(round_regress, expected, config, "trace", false, report, err));

    ReplayConfig small_rounds = config;
    small_rounds.max_rounds = 8;
    CHECK(!replay_trace(base, expected, small_rounds, "trace", false, report, err));
    ReplayConfig small_events = config;
    small_events.max_events = 8;
    CHECK(!replay_trace(base, expected, small_events, "trace", false, report, err));
    ReplayConfig zero_limit = config;
    zero_limit.max_string_bytes = 0;
    CHECK(!replay_trace(base, expected, zero_limit, "trace", false, report, err));
    CHECK(!replay_trace(base, expected, config, "bad label", false, report, err));
    CHECK(!replay_trace(base, expected, config, "", false, report, err));

    TraceExpectation bad_identity = expected;
    bad_identity.identity.run_id = "bad/id";
    CHECK(!replay_trace(base, bad_identity, config, "trace", false, report, err));
}

static void saturation_bounds() {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    TraceLog log;
    for (uint32_t r = 1; r <= 3; ++r) {
        log.rounds.push_back(TraceRound{r, 0, ExpertPhase::decode, r, uint64_t{r}});
        log.events.push_back(
            TraceEvent{r, 0, ExpertPhase::decode, r, 0, max, TraceTier::peer, max, max, max});
    }
    ReplayReport report;
    std::string err;
    REQUIRE(replay_trace(log, make_expectation(), make_config(), "trace", false, report, err));
    CHECK(report.total.counters.routed_rows_total == max);
    CHECK(report.total.counters.transfer_bytes_total == max);
    CHECK(report.total.counters.transfer_ns_total == max);
    CHECK(report.total.counters.compute_ns_total == max);
    CHECK(report.total.counters.recorded_event_ns_total == max);
    CHECK(std::isfinite(report.total.transfer_bytes_per_routed_row));
    CHECK(std::isfinite(report.total.recorded_event_ns_per_route));
    CHECK(near(report.total.transfer_bytes_per_routed_row, 1.0));
}

int main() {
    struct Case {
        const char* name;
        void (*fn)();
    };
    const Case cases[] = {
        {"exact_metrics_and_split", exact_metrics_and_split},
        {"split_rules_and_rejections", split_rules_and_rejections},
        {"unknown_vs_zero_elapsed", unknown_vs_zero_elapsed},
        {"deterministic_seed_and_report", deterministic_seed_and_report},
        {"fixtures_roundtrip_and_locality", fixtures_roundtrip_and_locality},
        {"rejects_noncanonical_and_invalid", rejects_noncanonical_and_invalid},
        {"saturation_bounds", saturation_bounds},
    };
    for (const Case& c : cases) {
        const int before = g_fail;
        ++g_run;
        c.fn();
        if (g_fail == before) {
            ++g_passed;
            std::printf("PASS %s\n", c.name);
        } else {
            std::printf("FAIL %s\n", c.name);
        }
    }
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
