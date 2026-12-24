// tests/core/trace_stats_replay_test.cpp - host-only checks for CBO-07 trace->stats replay.
#include "basalt/core/trace_stats_replay.hpp"

#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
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

static bool near(double a, double b, double eps = 1e-9) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
}

static ReplayConfig make_config(uint32_t train = 50, uint32_t validation = 33,
                                uint32_t holdout = 17) {
    ReplayConfig config;
    config.split = ReplaySplitPercent{train, validation, holdout};
    config.seed = 1214;
    config.max_rounds = 4096;
    config.max_events = 16384;
    config.max_string_bytes = 128;
    return config;
}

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

static ExpertHeatConfig make_heat() {
    return ExpertHeatConfig{10, 30, 2, 4};
}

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
// 0(2 rows) and 1(1 row), req2 expert 0(3), req3 empty, req4 expert 1(4), req5
// expert 0(1), req6 expert 1(2).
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

static std::vector<TraceStatsExpertSpec> make_catalog(const TraceLog& log) {
    std::map<std::pair<uint32_t, uint32_t>, bool> seen;
    std::vector<TraceStatsExpertSpec> catalog;
    for (const TraceEvent& event : log.events) {
        const auto key = std::make_pair(event.layer_id, event.expert_id);
        if (seen.emplace(key, true).second) {
            TraceStatsExpertSpec spec;
            spec.layer_id = event.layer_id;
            spec.expert_id = event.expert_id;
            spec.alloc_bytes = 1024u + 64u * event.expert_id;
            catalog.push_back(spec);
        }
    }
    return catalog;
}

static TraceStatsReplayRequest manual_request() {
    TraceStatsReplayRequest request;
    request.replay = make_config(50, 33, 17);
    request.heat = make_heat();
    request.capacity = 16;
    request.clock_mode = TraceStatsClockMode::none;
    request.catalog = {
        TraceStatsExpertSpec{0, 0, 100},
        TraceStatsExpertSpec{0, 1, 200},
    };
    return request;
}

static const ExpertStats* find_expert(const TraceStatsSnapshot& snapshot, uint32_t layer,
                                      uint32_t expert, ExpertPhase phase) {
    for (const ExpertStats& row : snapshot.experts) {
        if (row.layer_id == layer && row.expert_id == expert && row.phase == phase) return &row;
    }
    return nullptr;
}

static bool is_reset_report(const TraceStatsReplayReport& report) {
    return report.identity.model_id.empty() && report.source_label.empty() &&
           report.catalog_size == 0 && report.train.snapshot.experts.empty() &&
           report.validation.snapshot.rounds.empty() && report.holdout.snapshot.experts.empty() &&
           report.total.snapshot.experts.empty() && report.total.round_count == 0;
}

static void test_schema_and_codes() {
    CHECK(std::string(trace_stats_replay_schema_version()) == "cbo-trace-stats-replay-v1");
    CHECK(std::string(trace_stats_clock_mode_code(TraceStatsClockMode::none)) == "none");
    CHECK(std::string(trace_stats_clock_mode_code(TraceStatsClockMode::elapsed_ns)) ==
          "elapsed_ns");
}

static void test_exact_segment_and_decay() {
    const TraceLog log = make_manual_trace();
    TraceStatsReplayReport report;
    std::string err = "stale";
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), manual_request(), "trace", false,
                                      report, err));
    CHECK(err.empty());
    CHECK(report.identity.model_id == "model-hash-synth");
    CHECK(report.stats_epoch == 11);
    CHECK(report.placement_generation == 7);
    CHECK(report.source_label == "trace");
    CHECK(!report.synthetic_fixture);
    CHECK(report.trace_dropped_events == 0);
    CHECK(report.trace_complete);
    CHECK(report.catalog_size == 2);
    CHECK(report.clock_mode == TraceStatsClockMode::none);

    // Train: requests 1-3, 3 rounds (one empty), 3 events, 6 routed rows.
    const TraceStatsSegment& train = report.train;
    REQUIRE(train.round_count == 3);
    REQUIRE(train.empty_round_count == 1);
    REQUIRE(train.route_event_count == 3);
    REQUIRE(train.routed_rows_total == 6);
    REQUIRE(train.snapshot.generation == 1);
    REQUIRE(train.snapshot.epoch == 0);
    REQUIRE(train.snapshot.overflow_count == 0);
    REQUIRE(train.snapshot.rounds.size() == 1);
    CHECK(train.snapshot.rounds[0].layer_id == 0);
    CHECK(train.snapshot.rounds[0].phase == ExpertPhase::decode);
    CHECK(train.snapshot.rounds[0].round_id == 3);
    CHECK(!train.snapshot.rounds[0].elapsed_ns.has_value());
    REQUIRE(train.snapshot.experts.size() == 2);

    const ExpertStats* e0 = find_expert(train.snapshot, 0, 0, ExpertPhase::decode);
    REQUIRE(e0 != nullptr);
    CHECK(e0->selected_rows_total == 5);
    CHECK(e0->selected_rounds_total == 2);
    CHECK(e0->compute_rows_total == 0);
    CHECK(e0->last_used_round == 2);
    CHECK(e0->sample_count == 2);
    CHECK(e0->alloc_bytes == 100);
    CHECK(near(e0->heat_time_fast, 5.0));
    CHECK(near(e0->heat_time_slow, 5.0));
    const double fast_one = std::exp2(-1.0 / 2.0);
    const double slow_one = std::exp2(-1.0 / 4.0);
    CHECK(near(e0->heat_rounds_fast, (2.0 * fast_one + 3.0) * fast_one));
    CHECK(near(e0->heat_rounds_slow, (2.0 * slow_one + 3.0) * slow_one));
    CHECK(near(e0->confidence, (2.0 / 3.0) * slow_one));

    const ExpertStats* e1 = find_expert(train.snapshot, 0, 1, ExpertPhase::decode);
    REQUIRE(e1 != nullptr);
    CHECK(e1->selected_rows_total == 1);
    CHECK(e1->selected_rounds_total == 1);
    CHECK(e1->last_used_round == 1);
    CHECK(e1->sample_count == 1);
    CHECK(e1->alloc_bytes == 200);
    CHECK(near(e1->heat_time_fast, 1.0));
    CHECK(near(e1->heat_time_slow, 1.0));
    CHECK(near(e1->heat_rounds_fast, fast_one * fast_one));
    CHECK(near(e1->heat_rounds_slow, slow_one * slow_one));
    CHECK(near(e1->confidence, 0.5 * std::exp2(-2.0 / 4.0)));

    // Validation: request 4 only; fresh collector round ordinal restarts at 1.
    const TraceStatsSegment& val = report.validation;
    REQUIRE(val.round_count == 1);
    REQUIRE(val.empty_round_count == 0);
    REQUIRE(val.route_event_count == 1);
    REQUIRE(val.routed_rows_total == 4);
    REQUIRE(val.snapshot.rounds.size() == 1);
    CHECK(val.snapshot.rounds[0].round_id == 1);
    REQUIRE(val.snapshot.experts.size() == 1);
    CHECK(val.snapshot.experts[0].expert_id == 1);
    CHECK(val.snapshot.experts[0].selected_rows_total == 4);
    CHECK(val.snapshot.experts[0].last_used_round == 1);
    CHECK(val.snapshot.experts[0].alloc_bytes == 200);
    CHECK(near(val.snapshot.experts[0].heat_time_fast, 4.0));
    CHECK(near(val.snapshot.experts[0].heat_rounds_fast, 4.0));
    CHECK(near(val.snapshot.experts[0].confidence, 0.5));

    // Holdout: requests 5-6, fresh collector ordinals 1-2.
    const TraceStatsSegment& hold = report.holdout;
    REQUIRE(hold.round_count == 2);
    REQUIRE(hold.route_event_count == 2);
    REQUIRE(hold.routed_rows_total == 3);
    REQUIRE(hold.snapshot.rounds.size() == 1);
    CHECK(hold.snapshot.rounds[0].round_id == 2);
    const ExpertStats* h0 = find_expert(hold.snapshot, 0, 0, ExpertPhase::decode);
    const ExpertStats* h1 = find_expert(hold.snapshot, 0, 1, ExpertPhase::decode);
    REQUIRE(h0 != nullptr && h1 != nullptr);
    CHECK(h0->selected_rows_total == 1);
    CHECK(h0->last_used_round == 1);
    CHECK(near(h0->heat_rounds_fast, fast_one));
    CHECK(near(h0->heat_rounds_slow, slow_one));
    CHECK(near(h0->confidence, 0.5 * slow_one));
    CHECK(h1->selected_rows_total == 2);
    CHECK(h1->last_used_round == 2);
    CHECK(near(h1->heat_rounds_fast, 2.0));
    CHECK(near(h1->heat_rounds_slow, 2.0));
    CHECK(near(h1->confidence, 0.5));

    // Total: separate fresh collector over all six rounds/events.
    const TraceStatsSegment& total = report.total;
    REQUIRE(total.round_count == 6);
    REQUIRE(total.empty_round_count == 1);
    REQUIRE(total.route_event_count == 6);
    REQUIRE(total.routed_rows_total == 13);
    REQUIRE(total.snapshot.rounds.size() == 1);
    CHECK(total.snapshot.rounds[0].round_id == 6);
    // Additive counters over the three isolated segments equal the total snapshot.
    for (uint32_t expert = 0; expert < 2; ++expert) {
        const ExpertStats* t = find_expert(total.snapshot, 0, expert, ExpertPhase::decode);
        const ExpertStats* s0 = find_expert(train.snapshot, 0, expert, ExpertPhase::decode);
        const ExpertStats* s1 = find_expert(val.snapshot, 0, expert, ExpertPhase::decode);
        const ExpertStats* s2 = find_expert(hold.snapshot, 0, expert, ExpertPhase::decode);
        REQUIRE(t != nullptr && s0 != nullptr && s2 != nullptr);
        const uint64_t s1_rows = s1 ? s1->selected_rows_total : 0;
        const uint64_t s1_rounds = s1 ? s1->selected_rounds_total : 0;
        const uint64_t s1_samples = s1 ? s1->sample_count : 0;
        CHECK(t->selected_rows_total ==
              s0->selected_rows_total + s1_rows + s2->selected_rows_total);
        CHECK(t->selected_rounds_total ==
              s0->selected_rounds_total + s1_rounds + s2->selected_rounds_total);
        CHECK(t->sample_count == s0->sample_count + s1_samples + s2->sample_count);
    }

    // StatsSnapshot conversion copies metadata and rows without sharing storage.
    const StatsSnapshot snapshot = make_stats_snapshot(train.snapshot);
    CHECK(snapshot.generation == 1);
    CHECK(snapshot.epoch == 0);
    CHECK(snapshot.overflow_count == 0);
    REQUIRE(snapshot.experts.size() == 2);
    REQUIRE(snapshot.rounds.size() == 1);
    CHECK(snapshot.experts[0].expert_id == train.snapshot.experts[0].expert_id);
    CHECK(snapshot.rounds[0].round_id == 3);
}

static void test_elapsed_clock_and_disabled_clock() {
    TraceLog log;
    for (uint64_t r = 1; r <= 3; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, uint64_t{1000} * r));
    }
    log.rounds[2].elapsed_ns = uint64_t{4000};
    log.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 2),
        event_of(2, 0, ExpertPhase::decode, 2, 0, 4),
        event_of(3, 0, ExpertPhase::decode, 3, 0, 6),
    };
    TraceStatsReplayRequest request;
    request.replay = make_config(34, 33, 33);
    request.heat = ExpertHeatConfig{1000, 3000, 1000000, 1000000};
    request.capacity = 8;
    request.clock_mode = TraceStatsClockMode::elapsed_ns;
    request.catalog = {TraceStatsExpertSpec{0, 0, 100}};

    TraceStatsReplayReport report;
    std::string err;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), request, "trace", false, report,
                                      err));
    const TraceStatsSegment& total = report.total;
    REQUIRE(total.snapshot.experts.size() == 1);
    REQUIRE(total.snapshot.rounds.size() == 1);
    CHECK(total.snapshot.rounds[0].round_id == 3);
    REQUIRE(total.snapshot.rounds[0].elapsed_ns.has_value());
    CHECK(*total.snapshot.rounds[0].elapsed_ns == 4000);
    const ExpertStats& e = total.snapshot.experts[0];
    CHECK(e.selected_rows_total == 12);
    CHECK(e.selected_rounds_total == 3);
    CHECK(e.last_used_round == 3);
    CHECK(e.sample_count == 3);
    const double time_fast = (2.0 * std::exp2(-1.0) + 4.0) * std::exp2(-2.0) + 6.0;
    const double time_slow =
        (2.0 * std::exp2(-1.0 / 3.0) + 4.0) * std::exp2(-2.0 / 3.0) + 6.0;
    const double round_step = std::exp2(-1.0 / 1000000.0);
    const double rounds = (2.0 * round_step + 4.0) * round_step + 6.0;
    CHECK(near(e.heat_time_fast, time_fast));
    CHECK(near(e.heat_time_slow, time_slow));
    CHECK(near(e.heat_rounds_fast, rounds, 1e-12));
    CHECK(near(e.heat_rounds_slow, rounds, 1e-12));
    // Segments are isolated single-request collectors: each has one round/event.
    CHECK(report.train.round_count == 1 && report.train.routed_rows_total == 2);
    CHECK(report.validation.round_count == 1 && report.validation.routed_rows_total == 4);
    CHECK(report.holdout.round_count == 1 && report.holdout.routed_rows_total == 6);
    CHECK(report.train.snapshot.experts[0].heat_time_fast == 2.0);
    CHECK(report.validation.snapshot.experts[0].heat_time_fast == 4.0);
    CHECK(report.holdout.snapshot.experts[0].heat_time_fast == 6.0);
    CHECK(*report.train.snapshot.rounds[0].elapsed_ns == 1000);
    CHECK(*report.validation.snapshot.rounds[0].elapsed_ns == 2000);
    CHECK(*report.holdout.snapshot.rounds[0].elapsed_ns == 4000);

    // Clock mode none: same trace succeeds without storing elapsed_ns and time heat
    // accumulates without decay (callers must zero time weights in that mode).
    TraceStatsReplayRequest no_clock = request;
    no_clock.clock_mode = TraceStatsClockMode::none;
    TraceStatsReplayReport plain;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), no_clock, "trace", false, plain,
                                      err));
    const ExpertStats& ne = plain.total.snapshot.experts[0];
    CHECK(near(ne.heat_time_fast, 12.0));
    CHECK(near(ne.heat_time_slow, 12.0));
    CHECK(!plain.total.snapshot.rounds[0].elapsed_ns.has_value());

    // Missing elapsed_ns on one round fails closed only for clock mode elapsed_ns.
    TraceLog unknown = log;
    unknown.rounds[1].elapsed_ns = std::nullopt;
    TraceStatsReplayReport out;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), no_clock, "trace", false, out,
                                      err));
    CHECK(!replay_trace_expert_stats(unknown, make_expectation(), request, "trace", false, out,
                                     err));
    CHECK(!err.empty());
    CHECK(is_reset_report(out));
    std::string err2;
    REQUIRE(replay_trace_expert_stats(unknown, make_expectation(), no_clock, "trace", false, out,
                                      err2));
    CHECK(out.total.round_count == 3);
}

static void test_multilayer_phase_elapsed_independence() {
    TraceLog log;
    for (uint64_t r = 1; r <= 4; ++r) {
        log.rounds.push_back(
            round_of(r, 0, ExpertPhase::decode, r, uint64_t{1000} * r));
        const uint64_t layer1_elapsed = r < 3 ? 5000 : 9000;
        log.rounds.push_back(round_of(r, 1, ExpertPhase::prefill, r, layer1_elapsed));
        log.events.push_back(event_of(r, 0, ExpertPhase::decode, r, 0, 1));
        log.events.push_back(event_of(r, 1, ExpertPhase::prefill, r, 1, 1));
    }
    TraceStatsReplayRequest request;
    request.replay = make_config(50, 25, 25);
    request.heat = ExpertHeatConfig{1000, 1000000, 1000000, 1000000};
    request.capacity = 8;
    request.clock_mode = TraceStatsClockMode::elapsed_ns;
    request.catalog = {TraceStatsExpertSpec{0, 0, 100}, TraceStatsExpertSpec{1, 1, 100}};
    TraceStatsReplayReport report;
    std::string err;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), request, "trace", false, report,
                                      err));
    REQUIRE(report.total.round_count == 8);
    REQUIRE(report.total.snapshot.rounds.size() == 2);
    const ExpertRoundStats* r0 = nullptr;
    const ExpertRoundStats* r1 = nullptr;
    for (const ExpertRoundStats& row : report.total.snapshot.rounds) {
        if (row.layer_id == 0 && row.phase == ExpertPhase::decode) r0 = &row;
        if (row.layer_id == 1 && row.phase == ExpertPhase::prefill) r1 = &row;
    }
    REQUIRE(r0 != nullptr && r1 != nullptr);
    CHECK(r0->round_id == 4 && r1->round_id == 4);
    REQUIRE(r0->elapsed_ns.has_value() && r1->elapsed_ns.has_value());
    CHECK(*r0->elapsed_ns == 4000 && *r1->elapsed_ns == 9000);
    // Layer 0 has 1000 ns deltas; layer 1 has 0, 4000, 0 deltas (state-local clock).
    const ExpertStats* e0 = find_expert(report.total.snapshot, 0, 0, ExpertPhase::decode);
    const ExpertStats* e1 = find_expert(report.total.snapshot, 1, 1, ExpertPhase::prefill);
    REQUIRE(e0 != nullptr && e1 != nullptr);
    const double expected0 = (0.875 + 1.0);
    const double expected1 = (2.0 * std::exp2(-4.0) + 1.0) + 1.0;
    CHECK(near(e0->heat_time_fast, expected0));
    CHECK(near(e1->heat_time_fast, expected1));
}

static void test_fixture_segments_match_replay() {
    for (SyntheticTraceScenario scenario :
         {SyntheticTraceScenario::all_phases_tiers, SyntheticTraceScenario::high_locality}) {
        TraceLog log;
        std::string err;
        REQUIRE(make_synthetic_trace(scenario, 1214, log, err));
        const TraceIdentity identity = synthetic_trace_identity(scenario, 1214);
        TraceStatsReplayRequest request;
        request.replay = make_config(60, 20, 20);
        request.heat = make_heat();
        request.capacity = 4096;
        request.clock_mode = TraceStatsClockMode::elapsed_ns;
        request.catalog = make_catalog(log);
        TraceExpectation expected;
        expected.identity = identity;
        expected.stats_epoch = 3;
        expected.placement_generation = 5;

        ReplayReport base;
        REQUIRE(replay_trace(log, expected, request.replay, "fixture", true, base, err));
        TraceStatsReplayReport report;
        REQUIRE(replay_trace_expert_stats(log, expected, request, "fixture", true, report, err));
        CHECK(report.identity.model_id == identity.model_id);
        CHECK(report.trace_dropped_events == log.dropped_events);
        CHECK(report.trace_complete == (log.dropped_events == 0));
        CHECK(report.synthetic_fixture);
        CHECK(report.catalog_size == request.catalog.size());

        const std::tuple<const TraceStatsSegment*, const ReplaySegmentMetrics*> pairs[] = {
            {&report.train, &base.train},
            {&report.validation, &base.validation},
            {&report.holdout, &base.holdout},
            {&report.total, &base.total},
        };
        for (const auto& pair : pairs) {
            const TraceStatsSegment& seg = *std::get<0>(pair);
            const ReplaySegmentMetrics& metrics = *std::get<1>(pair);
            CHECK(seg.round_count == metrics.counters.round_count);
            CHECK(seg.empty_round_count == metrics.counters.empty_round_count);
            CHECK(seg.route_event_count == metrics.counters.route_event_count);
            CHECK(seg.routed_rows_total == metrics.counters.routed_rows_total);
            uint64_t round_sum = 0;
            for (const ExpertRoundStats& round : seg.snapshot.rounds) round_sum += round.round_id;
            CHECK(round_sum == seg.round_count);
            CHECK(seg.snapshot.overflow_count == 0);
        }
        CHECK(report.train.round_count + report.validation.round_count +
                  report.holdout.round_count ==
              report.total.round_count);
        CHECK(report.train.route_event_count + report.validation.route_event_count +
                  report.holdout.route_event_count ==
              report.total.route_event_count);
        CHECK(report.train.routed_rows_total + report.validation.routed_rows_total +
                  report.holdout.routed_rows_total ==
              report.total.routed_rows_total);
        CHECK(report.train.empty_round_count + report.validation.empty_round_count +
                  report.holdout.empty_round_count ==
              report.total.empty_round_count);

        // Additive collector counters across isolated segments equal the total snapshot.
        std::map<std::tuple<uint32_t, uint32_t, uint8_t>, std::tuple<uint64_t, uint64_t, uint64_t>>
            sums;
        for (const TraceStatsSegment* seg : {&report.train, &report.validation, &report.holdout}) {
            for (const ExpertStats& row : seg->snapshot.experts) {
                auto& acc = sums[std::make_tuple(row.layer_id, row.expert_id,
                                                 static_cast<uint8_t>(row.phase))];
                std::get<0>(acc) += row.selected_rows_total;
                std::get<1>(acc) += row.selected_rounds_total;
                std::get<2>(acc) += row.sample_count;
            }
        }
        CHECK(sums.size() == report.total.snapshot.experts.size());
        for (const ExpertStats& row : report.total.snapshot.experts) {
            const auto found = sums.find(std::make_tuple(row.layer_id, row.expert_id,
                                                         static_cast<uint8_t>(row.phase)));
            REQUIRE(found != sums.end());
            CHECK(std::get<0>(found->second) == row.selected_rows_total);
            CHECK(std::get<1>(found->second) == row.selected_rounds_total);
            CHECK(std::get<2>(found->second) == row.sample_count);
        }

        // Deterministic: a second identical run copies every field and vector exactly.
        TraceStatsReplayReport again;
        REQUIRE(replay_trace_expert_stats(log, expected, request, "fixture", true, again, err));
        CHECK(again.total.snapshot.experts.size() == report.total.snapshot.experts.size());
        for (size_t i = 0; i < report.total.snapshot.experts.size(); ++i) {
            const ExpertStats& a = report.total.snapshot.experts[i];
            const ExpertStats& b = again.total.snapshot.experts[i];
            CHECK(a.layer_id == b.layer_id && a.expert_id == b.expert_id &&
                  a.phase == b.phase);
            CHECK(a.selected_rows_total == b.selected_rows_total);
            CHECK(a.selected_rounds_total == b.selected_rounds_total);
            CHECK(a.last_used_round == b.last_used_round);
            CHECK(a.heat_time_fast == b.heat_time_fast);
            CHECK(a.heat_rounds_fast == b.heat_rounds_fast);
            CHECK(a.confidence == b.confidence);
            CHECK(a.sample_count == b.sample_count);
        }

        // Canonical CSV export/import roundtrip preserves adapter results exactly.
        TraceCodecConfig codec_config{2000000, 100000, 128};
        std::string csv;
        REQUIRE(export_trace_events_csv(log, identity, expected.stats_epoch,
                                        expected.placement_generation, codec_config, csv, err));
        TraceLog imported;
        REQUIRE(import_trace_events_csv(csv, expected, codec_config, imported, err));
        TraceStatsReplayReport imported_report;
        REQUIRE(replay_trace_expert_stats(imported, expected, request, "fixture", true,
                                          imported_report, err));
        CHECK(imported_report.total.round_count == report.total.round_count);
        CHECK(imported_report.total.empty_round_count == report.total.empty_round_count);
        CHECK(imported_report.total.route_event_count == report.total.route_event_count);
        CHECK(imported_report.total.routed_rows_total == report.total.routed_rows_total);
        REQUIRE(imported_report.total.snapshot.experts.size() ==
                report.total.snapshot.experts.size());
        for (size_t i = 0; i < report.total.snapshot.experts.size(); ++i) {
            const ExpertStats& a = report.total.snapshot.experts[i];
            const ExpertStats& b = imported_report.total.snapshot.experts[i];
            CHECK(a.layer_id == b.layer_id && a.expert_id == b.expert_id &&
                  a.phase == b.phase);
            CHECK(a.selected_rows_total == b.selected_rows_total);
            CHECK(a.selected_rounds_total == b.selected_rounds_total);
            CHECK(a.last_used_round == b.last_used_round);
            CHECK(a.heat_time_fast == b.heat_time_fast);
            CHECK(a.heat_time_slow == b.heat_time_slow);
            CHECK(a.heat_rounds_fast == b.heat_rounds_fast);
            CHECK(a.heat_rounds_slow == b.heat_rounds_slow);
            CHECK(a.confidence == b.confidence);
            CHECK(a.alloc_bytes == b.alloc_bytes);
        }
    }
}

static void test_forecast_integration() {
    const TraceLog log = make_manual_trace();
    TraceStatsReplayReport report;
    std::string err;
    REQUIRE(replay_trace_expert_stats(log, make_expectation(), manual_request(), "trace", false,
                                      report, err));
    const ExpertStats* row = find_expert(report.train.snapshot, 0, 0, ExpertPhase::decode);
    REQUIRE(row != nullptr);
    uint64_t observed_rounds = 0;
    for (const ExpertRoundStats& round : report.train.snapshot.rounds) {
        if (round.layer_id == 0 && round.phase == ExpertPhase::decode) {
            observed_rounds = round.round_id;
        }
    }
    REQUIRE(observed_rounds == 3);
    DemandFitParams params;
    params.fast_time_weight = 0.0;
    params.slow_time_weight = 0.0;
    params.fast_rounds_weight = 1.0;
    params.slow_rounds_weight = 0.0;
    params.layer_prior_rows_per_round = 3.0;
    params.prior_strength = 2.0;
    params.forecast_horizon_rounds = 5;
    params.cold_per_request_probability = 0.25;
    params.cold_requests = 2;
    params.min_confidence = 0.1;
    DemandForecast forecast;
    REQUIRE(forecast_demand_from_stats(*row, observed_rounds, params, forecast, err));
    const double rate = (row->heat_rounds_fast + 2.0 * 3.0) / 3.0;
    CHECK(near(forecast.weighted_heat_rows, row->heat_rounds_fast));
    CHECK(near(forecast.rate_rows_per_round, rate));
    CHECK(near(forecast.presence_per_round, 2.0 / 3.0));
    CHECK(near(forecast.expected_routed_rows, 5.0 * rate));
    CHECK(near(forecast.expected_distinct_loads, 5.0 * (2.0 / 3.0)));
    CHECK(near(forecast.cold_presence_probability, 0.4375));
    CHECK(forecast.confidence == row->confidence);
    CHECK(!forecast.low_confidence);
    CHECK(forecast.sample_count == 2);
}

static void test_validation_and_failure_reset() {
    const TraceLog base_log = make_manual_trace();
    const TraceStatsReplayRequest good = manual_request();
    TraceStatsReplayReport out;
    std::string err;
    REQUIRE(replay_trace_expert_stats(base_log, make_expectation(), good, "trace", false, out,
                                      err));

    const auto expect_fail = [&](const TraceLog& log, const TraceExpectation& expected,
                                 const TraceStatsReplayRequest& request,
                                 const std::string& label, bool synthetic = false) {
        err = "stale";
        const bool ok = replay_trace_expert_stats(log, expected, request, label, synthetic, out,
                                                  err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(is_reset_report(out));
    };

    TraceStatsReplayRequest bad = good;
    bad.clock_mode = static_cast<TraceStatsClockMode>(7);
    expect_fail(base_log, make_expectation(), bad, "trace");

    bad = good;
    bad.heat.time_fast_half_life_ns = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");
    bad = good;
    bad.heat.time_slow_half_life_ns = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");
    bad = good;
    bad.heat.round_fast_half_life = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");
    bad = good;
    bad.heat.round_slow_half_life = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");

    bad = good;
    bad.capacity = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");

    bad = good;
    bad.replay.split = ReplaySplitPercent{0, 50, 50};
    expect_fail(base_log, make_expectation(), bad, "trace");

    expect_fail(base_log, make_expectation(), good, "");

    TraceExpectation bad_expected = make_expectation();
    bad_expected.identity.model_id.clear();
    expect_fail(base_log, bad_expected, good, "trace");

    bad = good;
    bad.catalog.push_back(bad.catalog[0]);
    expect_fail(base_log, make_expectation(), bad, "trace");

    bad = good;
    bad.catalog[1].alloc_bytes = 0;
    expect_fail(base_log, make_expectation(), bad, "trace");

    bad = good;
    bad.catalog.pop_back();
    expect_fail(base_log, make_expectation(), bad, "trace");

    TraceLog bad_log = base_log;
    bad_log.rounds.erase(bad_log.rounds.begin() + 2);
    expect_fail(bad_log, make_expectation(), good, "trace");

    TraceLog gap;
    gap.rounds = {
        round_of(1, 0, ExpertPhase::decode, 1, std::nullopt),
        round_of(2, 0, ExpertPhase::decode, 3, std::nullopt),
        round_of(3, 0, ExpertPhase::decode, 4, std::nullopt),
    };
    gap.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 1),
        event_of(2, 0, ExpertPhase::decode, 3, 0, 1),
        event_of(3, 0, ExpertPhase::decode, 4, 0, 1),
    };
    TraceStatsReplayRequest gap_request;
    gap_request.replay = make_config(34, 33, 33);
    gap_request.heat = make_heat();
    gap_request.capacity = 8;
    gap_request.catalog = {TraceStatsExpertSpec{0, 0, 100}};
    expect_fail(gap, make_expectation(), gap_request, "trace");

    bad = good;
    bad.clock_mode = TraceStatsClockMode::elapsed_ns;
    expect_fail(base_log, make_expectation(), bad, "trace");

    // Event linkage already rejected by replay_trace; verify reset still holds.
    bad_log = base_log;
    bad_log.events[1].round_id = 99;
    expect_fail(bad_log, make_expectation(), good, "trace");

    // Capacity guards: one expert row slot rejects the second traced expert.
    bad = good;
    bad.capacity = 1;
    expect_fail(base_log, make_expectation(), bad, "trace");

    // One round-state slot rejects the second distinct (layer, phase) stream.
    TraceLog two_streams;
    two_streams.rounds = {
        round_of(1, 0, ExpertPhase::decode, 1, std::nullopt),
        round_of(1, 1, ExpertPhase::prefill, 1, std::nullopt),
        round_of(2, 0, ExpertPhase::decode, 2, std::nullopt),
        round_of(2, 1, ExpertPhase::prefill, 2, std::nullopt),
        round_of(3, 0, ExpertPhase::decode, 3, std::nullopt),
        round_of(3, 1, ExpertPhase::prefill, 3, std::nullopt),
    };
    two_streams.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, 1),
        event_of(1, 1, ExpertPhase::prefill, 1, 0, 1),
        event_of(2, 0, ExpertPhase::decode, 2, 0, 1),
        event_of(2, 1, ExpertPhase::prefill, 2, 0, 1),
        event_of(3, 0, ExpertPhase::decode, 3, 0, 1),
        event_of(3, 1, ExpertPhase::prefill, 3, 0, 1),
    };
    TraceStatsReplayRequest two_request = gap_request;
    two_request.capacity = 1;
    two_request.catalog = {TraceStatsExpertSpec{0, 0, 100}, TraceStatsExpertSpec{1, 0, 100}};
    expect_fail(two_streams, make_expectation(), two_request, "trace");

    // An all-empty-round trace needs no catalog rows and observes every round.
    TraceLog empty_trace;
    for (uint64_t r = 1; r <= 3; ++r) {
        empty_trace.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
    }
    TraceStatsReplayRequest empty_request;
    empty_request.replay = make_config(34, 33, 33);
    empty_request.heat = make_heat();
    empty_request.capacity = 4;
    REQUIRE(replay_trace_expert_stats(empty_trace, make_expectation(), empty_request, "trace",
                                      false, out, err));
    CHECK(out.catalog_size == 0);
    CHECK(out.total.round_count == 3);
    CHECK(out.total.empty_round_count == 3);
    CHECK(out.total.route_event_count == 0);
    CHECK(out.total.routed_rows_total == 0);
    CHECK(out.total.snapshot.experts.empty());
    REQUIRE(out.total.snapshot.rounds.size() == 1);
    CHECK(out.total.snapshot.rounds[0].round_id == 3);
    CHECK(out.train.round_count == 1 && out.validation.round_count == 1 &&
          out.holdout.round_count == 1);

    // Dropped-event caveat is preserved rather than hidden; rows still validate.
    TraceLog dropped = base_log;
    dropped.dropped_events = 5;
    REQUIRE(replay_trace_expert_stats(dropped, make_expectation(), good, "trace", false, out,
                                      err));
    CHECK(out.trace_dropped_events == 5);
    CHECK(!out.trace_complete);
    CHECK(out.total.route_event_count == 6);
}

static void test_overflow_fails_closed() {
    TraceLog log;
    for (uint64_t r = 1; r <= 3; ++r) {
        log.rounds.push_back(round_of(r, 0, ExpertPhase::decode, r, std::nullopt));
    }
    log.events = {
        event_of(1, 0, ExpertPhase::decode, 1, 0, std::numeric_limits<uint64_t>::max()),
        event_of(2, 0, ExpertPhase::decode, 2, 0, 1),
    };
    TraceStatsReplayRequest request;
    request.replay = make_config(34, 33, 33);
    request.heat = make_heat();
    request.capacity = 16;
    request.catalog = {TraceStatsExpertSpec{0, 0, 100}};
    TraceStatsReplayReport out;
    std::string err;
    CHECK(!replay_trace_expert_stats(log, make_expectation(), request, "trace", false, out,
                                     err));
    CHECK(!err.empty());
    CHECK(is_reset_report(out));
}

int main() {
    test_schema_and_codes();
    test_exact_segment_and_decay();
    test_elapsed_clock_and_disabled_clock();
    test_multilayer_phase_elapsed_independence();
    test_fixture_segments_match_replay();
    test_forecast_integration();
    test_validation_and_failure_reset();
    test_overflow_fails_closed();
    ++g_run;
    if (g_fail == 0) {
        std::printf("trace_stats_replay_test: 8/8 PASS\n");
        return 0;
    }
    std::printf("trace_stats_replay_test: FAIL (%d failures)\n", g_fail);
    return 1;
}
