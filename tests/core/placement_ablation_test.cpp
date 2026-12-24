// tests/core/placement_ablation_test.cpp - CBO-07 offline ablation replay CPU tests.
#include "basalt/core/placement_ablation.hpp"
#include "basalt/core/trace_replay_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace basalt::core;

int g_failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::cerr << "FAIL line " << line << ": " << expression << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

TraceIdentity test_identity() {
    return synthetic_trace_identity(SyntheticTraceScenario::all_phases_tiers, 1214);
}

TraceExpectation test_expectation() {
    TraceExpectation expected;
    expected.identity = test_identity();
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    return expected;
}

ReplayConfig test_replay_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 2000;
    config.max_events = 2000;
    config.max_string_bytes = 128;
    return config;
}

AblationReplayRequest base_request(AblationPolicy policy, uint64_t capacity,
                                   std::vector<AblationExpertSpec> catalog) {
    AblationReplayRequest request;
    request.replay = test_replay_config();
    request.policy.policy = policy;
    request.policy.capacity_bytes = capacity;
    request.catalog = std::move(catalog);
    return request;
}

AblationExpertSpec expert(uint32_t expert_id, uint64_t bytes, double priority = 0.0,
                          uint32_t layer = 0) {
    AblationExpertSpec spec;
    spec.layer_id = layer;
    spec.expert_id = expert_id;
    spec.alloc_bytes = bytes;
    spec.static_priority = priority;
    return spec;
}

struct TraceBuilder {
    TraceLog log;
    std::map<std::pair<uint32_t, uint8_t>, uint64_t> next_round;
    uint64_t auto_time = 0;

    void round(uint64_t request, uint32_t layer, ExpertPhase phase,
               std::optional<uint64_t> elapsed,
               std::vector<std::pair<uint32_t, uint64_t>> events) {
        const auto key = std::make_pair(layer, static_cast<uint8_t>(phase));
        const uint64_t round_id = ++next_round[key];
        TraceRound r;
        r.request_seq = request;
        r.layer_id = layer;
        r.phase = phase;
        r.round_id = round_id;
        r.elapsed_ns = elapsed;
        log.rounds.push_back(r);
        std::sort(events.begin(), events.end());
        for (const auto& item : events) {
            TraceEvent e;
            e.request_seq = request;
            e.layer_id = layer;
            e.phase = phase;
            e.round_id = round_id;
            e.expert_id = item.first;
            e.rows = item.second;
            e.tier = TraceTier::gpu_local;
            e.transfer_bytes = 0;
            e.transfer_ns = 0;
            e.compute_ns = 0;
            log.events.push_back(e);
        }
    }

    void seq(uint64_t request, uint32_t expert_id, uint64_t rows = 1) {
        auto_time += 1000;
        round(request, 0, ExpertPhase::decode, auto_time, {{expert_id, rows}});
    }

    void seq_unknown(uint64_t request, uint32_t expert_id, uint64_t rows = 1) {
        round(request, 0, ExpertPhase::decode, std::nullopt, {{expert_id, rows}});
    }

    void seq_time(uint64_t request, uint32_t expert_id, uint64_t elapsed, uint64_t rows = 1) {
        round(request, 0, ExpertPhase::decode, elapsed, {{expert_id, rows}});
    }
};

void decayed_rounds_config(AblationReplayRequest& request, uint64_t round_fast_half_life,
                          uint64_t round_slow_half_life, double fast_weight,
                          double slow_weight) {
    request.policy.policy = AblationPolicy::decayed_heat;
    request.policy.ageing = AblationAgeingMode::rounds;
    request.policy.round_fast_half_life = round_fast_half_life;
    request.policy.round_slow_half_life = round_slow_half_life;
    request.policy.rounds_fast_weight = fast_weight;
    request.policy.rounds_slow_weight = slow_weight;
}

bool metrics_equal(const AblationMetrics& a, const AblationMetrics& b) {
    return std::tie(a.round_count, a.route_event_count, a.lookup_hits, a.lookup_misses,
                    a.unique_load_hit_count, a.distinct_experts_accessed,
                    a.total_access_bytes, a.hit_access_bytes, a.source_load_bytes,
                    a.admission_count, a.admission_bytes, a.eviction_count,
                    a.eviction_bytes, a.bypass_count, a.peak_resident_bytes,
                    a.final_resident_bytes) ==
               std::tie(b.round_count, b.route_event_count, b.lookup_hits, b.lookup_misses,
                        b.unique_load_hit_count, b.distinct_experts_accessed,
                        b.total_access_bytes, b.hit_access_bytes, b.source_load_bytes,
                        b.admission_count, b.admission_bytes, b.eviction_count,
                        b.eviction_bytes, b.bypass_count, b.peak_resident_bytes,
                        b.final_resident_bytes) &&
           a.lookup_hit_ratio == b.lookup_hit_ratio &&
           a.unique_load_hit_ratio == b.unique_load_hit_ratio &&
           a.byte_hit_ratio == b.byte_hit_ratio;
}

bool segments_equal(const AblationSegmentMetrics& a, const AblationSegmentMetrics& b) {
    if (!metrics_equal(a.metrics, b.metrics)) return false;
    for (size_t i = 0; i < a.phases.size(); ++i) {
        if (std::tie(a.phases[i].round_count, a.phases[i].lookup_hits,
                     a.phases[i].lookup_misses, a.phases[i].source_load_bytes,
                     a.phases[i].hit_access_bytes, a.phases[i].admission_count,
                     a.phases[i].eviction_count) !=
            std::tie(b.phases[i].round_count, b.phases[i].lookup_hits,
                     b.phases[i].lookup_misses, b.phases[i].source_load_bytes,
                     b.phases[i].hit_access_bytes, b.phases[i].admission_count,
                     b.phases[i].eviction_count)) {
            return false;
        }
    }
    return true;
}

void test_validation_errors() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(2, 0);
    b.seq(3, 0);
    const TraceExpectation expected = test_expectation();
    const std::vector<AblationExpertSpec> catalog{expert(0, 100)};

    AblationReplayReport out;
    std::string err;

    {
        AblationReplayRequest req = base_request(static_cast<AblationPolicy>(99), 100, catalog);
        out.catalog_size = 55;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
        CHECK(out.catalog_size == 0 && out.policy.capacity_bytes == 0);
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 0, catalog);
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(
            AblationPolicy::lru, 100, {expert(0, 100), expert(0, 200)});
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 100, {expert(0, 0)});
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 100,
                                                 {expert(0, 100, -1.0)});
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(
            AblationPolicy::lru, 100,
            {expert(0, 100, std::numeric_limits<double>::quiet_NaN())});
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 100, {expert(1, 100)});
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 100, catalog);
        req.replay.split = ReplaySplitPercent{60, 20, 19};
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        decayed_rounds_config(req, 2, 10, 1.0, 0.0);
        req.policy.time_fast_weight = 0.5;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        decayed_rounds_config(req, 2, 10, 0.0, 0.0);
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        decayed_rounds_config(req, 0, 10, 1.0, 0.0);
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        req.policy.ageing = AblationAgeingMode::active_time;
        req.policy.rounds_fast_weight = 1.0;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        req.policy.ageing = AblationAgeingMode::active_time;
        req.policy.time_fast_weight = 1.0;
        req.policy.time_slow_weight = 0.0;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        req.policy.ageing = AblationAgeingMode::combined;
        req.policy.time_fast_weight = 1.0;
        req.policy.rounds_fast_weight = 0.0;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        req.policy.ageing = AblationAgeingMode::combined;
        req.policy.time_fast_weight = 1.0;
        req.policy.rounds_fast_weight = 1.0;
        req.policy.time_fast_half_life_ns = 1000;
        req.policy.time_slow_half_life_ns = 0;
        req.policy.round_fast_half_life = 2;
        req.policy.round_slow_half_life = 10;
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::lru, 100, catalog);
        req.policy.rounds_fast_weight = std::numeric_limits<double>::quiet_NaN();
        CHECK(!replay_placement_ablation(b.log, expected, req, "test", true, out, err));
    }

    TraceBuilder no_time;
    no_time.seq_unknown(1, 0);
    no_time.seq(2, 0);
    no_time.seq(3, 0);
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100, catalog);
        req.policy.ageing = AblationAgeingMode::active_time;
        req.policy.time_fast_weight = 1.0;
        req.policy.time_fast_half_life_ns = 1000;
        req.policy.time_slow_half_life_ns = 2000;
        CHECK(!replay_placement_ablation(no_time.log, expected, req, "test", true, out, err));
    }

    TraceBuilder regressed;
    regressed.round(1, 0, ExpertPhase::decode, 1000, {{0, 1}});
    regressed.round(1, 1, ExpertPhase::decode, 500, {{0, 1}});
    regressed.round(2, 0, ExpertPhase::decode, 2000, {{0, 1}});
    regressed.round(3, 0, ExpertPhase::decode, 3000, {{0, 1}});
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 100,
                                                 {expert(0, 100, 0.0, 0),
                                                  expert(0, 100, 0.0, 1)});
        req.policy.ageing = AblationAgeingMode::active_time;
        req.policy.time_fast_weight = 1.0;
        req.policy.time_fast_half_life_ns = 1000;
        req.policy.time_slow_half_life_ns = 2000;
        CHECK(!replay_placement_ablation(regressed.log, expected, req, "test", true, out, err));
    }
}

void test_no_cache_baseline() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(3, 2);
    AblationReplayRequest req = base_request(
        AblationPolicy::no_cache, 1000, {expert(0, 100), expert(1, 200), expert(2, 300)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    CHECK(report.policy.policy == AblationPolicy::no_cache);
    CHECK(report.catalog_size == 3);
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.round_count == 4);
    CHECK(m.route_event_count == 4);
    CHECK(m.lookup_hits == 0);
    CHECK(m.lookup_misses == 4);
    CHECK(m.unique_load_hit_count == 0);
    CHECK(m.distinct_experts_accessed == 3);
    CHECK(m.total_access_bytes == 700);
    CHECK(m.hit_access_bytes == 0);
    CHECK(m.source_load_bytes == 700);
    CHECK(m.admission_count == 0);
    CHECK(m.admission_bytes == 0);
    CHECK(m.eviction_count == 0);
    CHECK(m.eviction_bytes == 0);
    CHECK(m.bypass_count == 4);
    CHECK(m.peak_resident_bytes == 0);
    CHECK(m.final_resident_bytes == 0);
    CHECK(m.lookup_hit_ratio == 0.0);
    CHECK(m.unique_load_hit_ratio == 0.0);
    CHECK(m.byte_hit_ratio == 0.0);
    CHECK(report.train.metrics.round_count == 2);
    CHECK(report.train.metrics.source_load_bytes == 300);
    CHECK(report.validation.metrics.round_count == 1);
    CHECK(report.validation.metrics.source_load_bytes == 100);
    CHECK(report.holdout.metrics.round_count == 1);
    CHECK(report.holdout.metrics.source_load_bytes == 300);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::decode)].round_count == 4);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::decode)].lookup_misses == 4);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::decode)].source_load_bytes ==
          700);
}

void test_lru_exact() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(2, 2);
    b.seq(2, 0);
    b.seq(3, 1);
    AblationReplayRequest req = base_request(
        AblationPolicy::lru, 200, {expert(0, 100), expert(1, 100), expert(2, 100)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.route_event_count == 6);
    CHECK(m.lookup_hits == 2);
    CHECK(m.lookup_misses == 4);
    CHECK(m.total_access_bytes == 600);
    CHECK(m.hit_access_bytes == 200);
    CHECK(m.source_load_bytes == 400);
    CHECK(m.admission_count == 4);
    CHECK(m.admission_bytes == 400);
    CHECK(m.eviction_count == 2);
    CHECK(m.eviction_bytes == 200);
    CHECK(m.bypass_count == 0);
    CHECK(m.peak_resident_bytes == 200);
    CHECK(m.final_resident_bytes == 200);
    CHECK(std::fabs(m.lookup_hit_ratio - (1.0 / 3.0)) < 1e-12);
    CHECK(std::fabs(m.byte_hit_ratio - (1.0 / 3.0)) < 1e-12);
    CHECK(report.train.metrics.lookup_misses == 2);
    CHECK(report.train.metrics.lookup_hits == 0);
    CHECK(report.train.metrics.final_resident_bytes == 200);
    CHECK(report.validation.metrics.route_event_count == 3);
    CHECK(report.validation.metrics.lookup_hits == 2);
    CHECK(report.validation.metrics.lookup_misses == 1);
    CHECK(report.validation.metrics.admission_count == 1);
    CHECK(report.validation.metrics.eviction_count == 1);
    CHECK(report.validation.metrics.distinct_experts_accessed == 2);
    CHECK(report.validation.metrics.unique_load_hit_count == 1);
    CHECK(report.validation.metrics.unique_load_hit_ratio == 0.5);
    CHECK(report.holdout.metrics.lookup_hits == 0);
    CHECK(report.holdout.metrics.lookup_misses == 1);
    CHECK(report.holdout.metrics.admission_count == 1);
    CHECK(report.holdout.metrics.eviction_count == 1);
    CHECK(report.holdout.metrics.final_resident_bytes == 200);
}

void test_lfu_exact_and_lru_difference() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 0);
    b.seq(2, 1);
    b.seq(2, 2);
    b.seq(3, 0);
    const std::vector<AblationExpertSpec> catalog{expert(0, 100), expert(1, 100),
                                                  expert(2, 100)};
    AblationReplayRequest req_lfu = base_request(AblationPolicy::lfu, 200, catalog);
    AblationReplayReport lfu;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req_lfu, "test", true, lfu, err));
    const AblationMetrics& m = lfu.total.metrics;
    CHECK(m.route_event_count == 5);
    CHECK(m.lookup_hits == 2);
    CHECK(m.lookup_misses == 3);
    CHECK(m.total_access_bytes == 500);
    CHECK(m.hit_access_bytes == 200);
    CHECK(m.source_load_bytes == 300);
    CHECK(std::fabs(m.byte_hit_ratio - 0.4) < 1e-12);
    CHECK(m.admission_count == 3);
    CHECK(m.eviction_count == 1);
    CHECK(m.eviction_bytes == 100);
    CHECK(m.final_resident_bytes == 200);
    CHECK(lfu.validation.metrics.admission_count == 2);
    CHECK(lfu.validation.metrics.eviction_count == 1);
    CHECK(lfu.holdout.metrics.lookup_hits == 1);
    CHECK(lfu.holdout.metrics.unique_load_hit_count == 1);
    CHECK(lfu.holdout.metrics.unique_load_hit_ratio == 1.0);

    AblationReplayRequest req_lru = base_request(AblationPolicy::lru, 200, catalog);
    AblationReplayReport lru;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req_lru, "test", true, lru, err));
    CHECK(lru.total.metrics.lookup_hits == 1);
    CHECK(lru.total.metrics.lookup_misses == 4);
    CHECK(lru.total.metrics.eviction_count == 2);
    CHECK(lru.holdout.metrics.lookup_hits == 0);
}

void test_static_profile_exact() {
    TraceBuilder b;
    b.seq(1, 1);
    b.seq(1, 3);
    b.seq(2, 1);
    b.seq(2, 0);
    b.seq(3, 3);
    b.seq(3, 2);
    AblationReplayRequest req = base_request(
        AblationPolicy::static_profile, 220,
        {expert(0, 100, 5.0), expert(1, 100, 10.0), expert(2, 150, 1.0),
         expert(3, 100, 9.0)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.route_event_count == 6);
    CHECK(m.lookup_hits == 2);
    CHECK(m.lookup_misses == 4);
    CHECK(m.admission_count == 2);
    CHECK(m.admission_bytes == 200);
    CHECK(m.eviction_count == 0);
    CHECK(m.bypass_count == 2);
    CHECK(m.source_load_bytes == 450);
    CHECK(m.hit_access_bytes == 200);
    CHECK(m.total_access_bytes == 650);
    CHECK(std::fabs(m.byte_hit_ratio - (200.0 / 650.0)) < 1e-12);
    CHECK(m.peak_resident_bytes == 200);
    CHECK(m.final_resident_bytes == 200);
    CHECK(m.unique_load_hit_count == 0);
    CHECK(report.validation.metrics.lookup_hits == 1);
    CHECK(report.validation.metrics.lookup_misses == 1);
    CHECK(report.validation.metrics.unique_load_hit_count == 1);
    CHECK(report.validation.metrics.distinct_experts_accessed == 2);
    CHECK(report.validation.metrics.unique_load_hit_ratio == 0.5);
    CHECK(report.holdout.metrics.lookup_hits == 1);
    CHECK(report.holdout.metrics.lookup_misses == 1);
    CHECK(report.holdout.metrics.bypass_count == 1);
    CHECK(report.holdout.metrics.unique_load_hit_count == 1);
    CHECK(report.holdout.metrics.unique_load_hit_ratio == 0.5);
}

void test_decayed_heat_modes() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 0);
    b.seq(2, 1);
    b.seq(2, 2);
    b.seq(3, 0);
    const std::vector<AblationExpertSpec> catalog{expert(0, 100), expert(1, 100),
                                                  expert(2, 100)};
    AblationReplayReport report;
    std::string err;

    // Round fast half-life 2 keeps A hotter than B at C admission (A survives);
    // half-life 1 decays A below B (A evicted).
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 200, catalog);
        decayed_rounds_config(req, 2, 100, 1.0, 0.0);
        CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report,
                                        err));
        CHECK(report.total.metrics.lookup_hits == 2);
        CHECK(report.total.metrics.lookup_misses == 3);
        CHECK(report.total.metrics.eviction_count == 1);
        CHECK(report.holdout.metrics.lookup_hits == 1);
        CHECK(report.total.metrics.final_resident_bytes == 200);
    }
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 200, catalog);
        decayed_rounds_config(req, 1, 100, 1.0, 0.0);
        CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report,
                                        err));
        CHECK(report.total.metrics.lookup_hits == 1);
        CHECK(report.total.metrics.lookup_misses == 4);
        CHECK(report.total.metrics.eviction_count == 2);
        CHECK(report.holdout.metrics.lookup_hits == 0);
    }
    // active_time: same 1000 ns elapsed steps with 1000 ns fast half-life -> A decays
    // below B at C admission (only the first A hit).
    {
        TraceBuilder tb;
        tb.seq_time(1, 0, 0);
        tb.seq_time(1, 0, 1000);
        tb.seq_time(2, 1, 2000);
        tb.seq_time(2, 2, 3000);
        tb.seq_time(3, 0, 4000);
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 200, catalog);
        req.policy.ageing = AblationAgeingMode::active_time;
        req.policy.time_fast_half_life_ns = 1000;
        req.policy.time_slow_half_life_ns = 100000;
        req.policy.time_fast_weight = 1.0;
        req.policy.time_slow_weight = 0.0;
        CHECK(replay_placement_ablation(tb.log, test_expectation(), req, "test", true, report,
                                        err));
        CHECK(report.total.metrics.lookup_hits == 1);
        CHECK(report.total.metrics.lookup_misses == 4);
        CHECK(report.total.metrics.eviction_count == 2);
        CHECK(report.holdout.metrics.lookup_hits == 0);
    }
    // combined mode with long half-lives: both clocks barely decay, A survives -> 2 hits.
    {
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 200, catalog);
        req.policy.ageing = AblationAgeingMode::combined;
        req.policy.time_fast_half_life_ns = 1000000000ULL;
        req.policy.time_slow_half_life_ns = 2000000000ULL;
        req.policy.round_fast_half_life = 1000000;
        req.policy.round_slow_half_life = 2000000;
        req.policy.time_fast_weight = 0.5;
        req.policy.time_slow_weight = 0.0;
        req.policy.rounds_fast_weight = 0.5;
        req.policy.rounds_slow_weight = 0.0;
        CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report,
                                        err));
        CHECK(report.total.metrics.lookup_hits == 2);
        CHECK(report.total.metrics.eviction_count == 1);
    }
    // rounds mode accepts unknown elapsed_ns; active_time does not.
    {
        TraceBuilder unknown;
        unknown.seq_unknown(1, 0);
        unknown.seq_unknown(1, 0);
        unknown.seq_unknown(2, 1);
        unknown.seq_unknown(2, 2);
        unknown.seq_unknown(3, 0);
        AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 200, catalog);
        decayed_rounds_config(req, 2, 100, 1.0, 0.0);
        CHECK(replay_placement_ablation(unknown.log, test_expectation(), req, "test", true,
                                        report, err));
        CHECK(report.total.metrics.lookup_hits == 2);
        AblationReplayRequest time_req =
            base_request(AblationPolicy::decayed_heat, 200, catalog);
        time_req.policy.ageing = AblationAgeingMode::active_time;
        time_req.policy.time_fast_half_life_ns = 1000;
        time_req.policy.time_slow_half_life_ns = 100000;
        time_req.policy.time_fast_weight = 1.0;
        time_req.policy.time_slow_weight = 0.0;
        CHECK(!replay_placement_ablation(unknown.log, test_expectation(), time_req, "test",
                                         true, report, err));
    }
}

void test_chronological_segments_no_future_leakage() {
    TraceBuilder a;
    a.seq(1, 0);
    a.seq(1, 1);
    a.seq(2, 0);
    a.seq(3, 2);
    a.seq(4, 0);
    a.seq(5, 1);

    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(3, 2);
    b.seq(4, 0);
    b.seq(5, 2);

    const std::vector<AblationExpertSpec> catalog{expert(0, 100), expert(1, 100),
                                                  expert(2, 100)};
    AblationReplayRequest req = base_request(AblationPolicy::lru, 200, catalog);
    AblationReplayReport ra;
    AblationReplayReport rb;
    std::string err;
    CHECK(replay_placement_ablation(a.log, test_expectation(), req, "test", true, ra, err));
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, rb, err));

    // Split 60/20/20 of 5 requests = 3 train, 1 validation, 1 holdout.
    CHECK(ra.train.metrics.round_count == 4);
    CHECK(ra.validation.metrics.round_count == 1);
    CHECK(ra.holdout.metrics.round_count == 1);
    CHECK(ra.train.metrics.lookup_hits == 1);
    CHECK(ra.train.metrics.lookup_misses == 3);
    CHECK(ra.train.metrics.admission_count == 3);
    CHECK(ra.train.metrics.eviction_count == 1);
    CHECK(ra.train.metrics.source_load_bytes == 300);
    CHECK(ra.train.metrics.hit_access_bytes == 100);
    CHECK(ra.train.metrics.peak_resident_bytes == 200);
    CHECK(ra.train.metrics.final_resident_bytes == 200);
    CHECK(ra.train.metrics.distinct_experts_accessed == 3);
    CHECK(ra.validation.metrics.lookup_hits == 1);
    CHECK(ra.validation.metrics.lookup_misses == 0);
    CHECK(ra.validation.metrics.distinct_experts_accessed == 1);
    CHECK(ra.validation.metrics.unique_load_hit_count == 1);
    CHECK(ra.validation.metrics.unique_load_hit_ratio == 1.0);
    CHECK(ra.validation.metrics.final_resident_bytes == 200);
    CHECK(ra.holdout.metrics.lookup_hits == 0);
    CHECK(ra.holdout.metrics.lookup_misses == 1);
    CHECK(ra.holdout.metrics.admission_count == 1);
    CHECK(ra.holdout.metrics.eviction_count == 1);
    CHECK(ra.holdout.metrics.final_resident_bytes == 200);
    CHECK(ra.total.metrics.lookup_hits == 2);
    CHECK(ra.total.metrics.lookup_misses == 4);
    CHECK(ra.total.metrics.admission_count == 4);
    CHECK(ra.total.metrics.eviction_count == 2);
    CHECK(ra.total.metrics.source_load_bytes == 400);
    CHECK(ra.total.metrics.hit_access_bytes == 200);
    CHECK(ra.total.metrics.distinct_experts_accessed == 3);
    CHECK(ra.stats_epoch == 7);
    CHECK(ra.placement_generation == 3);

    // Changing only the holdout request leaves train and validation identical.
    CHECK(segments_equal(ra.train, rb.train));
    CHECK(segments_equal(ra.validation, rb.validation));
    CHECK(rb.holdout.metrics.lookup_hits == 1);
    CHECK(rb.holdout.metrics.lookup_misses == 0);
    CHECK(rb.holdout.metrics.admission_count == 0);
    CHECK(rb.holdout.metrics.eviction_count == 0);
    CHECK(rb.total.metrics.lookup_hits == 3);
    CHECK(rb.total.metrics.lookup_misses == 3);
    CHECK(rb.total.metrics.source_load_bytes == 300);
}

void test_byte_and_unique_hit_metrics() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 1);
    b.seq(2, 0);
    b.seq(3, 2);
    b.seq(3, 1);
    AblationReplayRequest req = base_request(
        AblationPolicy::lru, 400, {expert(0, 100), expert(1, 300), expert(2, 200)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.route_event_count == 6);
    CHECK(m.lookup_hits == 2);
    CHECK(m.lookup_misses == 4);
    CHECK(m.distinct_experts_accessed == 3);
    CHECK(m.total_access_bytes == 1300);
    CHECK(m.hit_access_bytes == 400);
    CHECK(m.source_load_bytes == 900);
    CHECK(std::fabs(m.byte_hit_ratio - (400.0 / 1300.0)) < 1e-12);
    CHECK(std::fabs(m.lookup_hit_ratio - (2.0 / 6.0)) < 1e-12);
    CHECK(std::fabs(m.byte_hit_ratio - m.lookup_hit_ratio) > 0.01);
    CHECK(m.admission_count == 4);
    CHECK(m.admission_bytes == 900);
    CHECK(m.eviction_count == 3);
    CHECK(m.eviction_bytes == 600);
    CHECK(m.peak_resident_bytes == 400);
    CHECK(m.final_resident_bytes == 300);
    CHECK(report.train.metrics.lookup_hits == 0);
    CHECK(report.train.metrics.source_load_bytes == 400);
    CHECK(report.validation.metrics.route_event_count == 2);
    CHECK(report.validation.metrics.lookup_hits == 2);
    CHECK(report.validation.metrics.unique_load_hit_count == 2);
    CHECK(report.validation.metrics.distinct_experts_accessed == 2);
    CHECK(report.validation.metrics.unique_load_hit_ratio == 1.0);
    CHECK(report.validation.metrics.hit_access_bytes == 400);
    CHECK(report.validation.metrics.byte_hit_ratio == 1.0);
    CHECK(report.holdout.metrics.lookup_hits == 0);
    CHECK(report.holdout.metrics.lookup_misses == 2);
    CHECK(report.holdout.metrics.admission_count == 2);
    CHECK(report.holdout.metrics.eviction_count == 3);
    CHECK(report.holdout.metrics.final_resident_bytes == 300);
}

void test_oversize_and_bypass() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 9);
    b.seq(2, 1);
    b.seq(2, 9);
    b.seq(3, 0);
    b.seq(3, 1);
    AblationReplayRequest req = base_request(
        AblationPolicy::lru, 200, {expert(0, 100), expert(1, 100), expert(9, 1000)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.route_event_count == 6);
    CHECK(m.lookup_hits == 2);
    CHECK(m.lookup_misses == 4);
    CHECK(m.bypass_count == 2);
    CHECK(m.admission_count == 2);
    CHECK(m.admission_bytes == 200);
    CHECK(m.eviction_count == 0);
    CHECK(m.eviction_bytes == 0);
    CHECK(m.source_load_bytes == 2200);
    CHECK(m.hit_access_bytes == 200);
    CHECK(m.total_access_bytes == 2400);
    CHECK(std::fabs(m.byte_hit_ratio - (200.0 / 2400.0)) < 1e-12);
    CHECK(m.peak_resident_bytes == 200);
    CHECK(m.final_resident_bytes == 200);
    CHECK(report.train.metrics.bypass_count == 1);
    CHECK(report.validation.metrics.bypass_count == 1);
    CHECK(report.holdout.metrics.lookup_hits == 2);
    CHECK(report.holdout.metrics.bypass_count == 0);
}

void test_empty_rounds_and_zero_events() {
    TraceBuilder b;
    b.round(1, 0, ExpertPhase::decode, 1000, {});
    b.round(2, 0, ExpertPhase::decode, 2000, {});
    b.round(3, 0, ExpertPhase::decode, 3000, {});
    AblationReplayRequest req = base_request(AblationPolicy::lru, 100, {});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "test", true, report, err));
    const AblationMetrics& m = report.total.metrics;
    CHECK(m.round_count == 3);
    CHECK(m.route_event_count == 0);
    CHECK(m.lookup_hits == 0);
    CHECK(m.lookup_misses == 0);
    CHECK(m.distinct_experts_accessed == 0);
    CHECK(m.total_access_bytes == 0);
    CHECK(m.source_load_bytes == 0);
    CHECK(m.peak_resident_bytes == 0);
    CHECK(m.final_resident_bytes == 0);
    CHECK(m.lookup_hit_ratio == 0.0);
    CHECK(m.unique_load_hit_ratio == 0.0);
    CHECK(m.byte_hit_ratio == 0.0);
    CHECK(report.train.metrics.round_count == 1);
    CHECK(report.validation.metrics.round_count == 1);
    CHECK(report.holdout.metrics.round_count == 1);
    CHECK(report.total.phases[static_cast<size_t>(ExpertPhase::decode)].round_count == 3);
}

std::vector<AblationExpertSpec> catalog_from_log(const TraceLog& log) {
    std::map<std::pair<uint32_t, uint32_t>, bool> keys;
    for (const TraceEvent& event : log.events) {
        keys.emplace(std::make_pair(event.layer_id, event.expert_id), true);
    }
    std::vector<AblationExpertSpec> catalog;
    for (const auto& entry : keys) {
        AblationExpertSpec spec;
        spec.layer_id = entry.first.first;
        spec.expert_id = entry.first.second;
        spec.alloc_bytes = 1024 + (static_cast<uint64_t>(entry.first.second) % 4) * 1024;
        spec.static_priority = static_cast<double>(entry.first.second) + 1.0;
        catalog.push_back(spec);
    }
    return catalog;
}

void test_synthetic_fixtures_and_determinism() {
    TraceLog high;
    TraceLog burst;
    std::string err;
    CHECK(make_synthetic_trace(SyntheticTraceScenario::high_locality, 1214, high, err));
    CHECK(make_synthetic_trace(SyntheticTraceScenario::burst_idle, 1214, burst, err));

    TraceExpectation expected;
    expected.identity = synthetic_trace_identity(SyntheticTraceScenario::high_locality, 1214);
    expected.stats_epoch = 11;
    expected.placement_generation = 5;
    AblationReplayRequest req = base_request(AblationPolicy::decayed_heat, 8192,
                                             catalog_from_log(high));
    decayed_rounds_config(req, 2, 8, 1.0, 0.5);
    AblationReplayReport r1;
    AblationReplayReport r2;
    CHECK(replay_placement_ablation(high, expected, req, "high_locality", true, r1, err));
    CHECK(replay_placement_ablation(high, expected, req, "high_locality", true, r2, err));
    CHECK(r1.total.metrics.route_event_count > 0);
    CHECK(r1.train.metrics.round_count > 0);
    CHECK(r1.validation.metrics.round_count > 0);
    CHECK(r1.holdout.metrics.round_count > 0);
    CHECK(r1.train.metrics.round_count + r1.validation.metrics.round_count +
              r1.holdout.metrics.round_count ==
          r1.total.metrics.round_count);
    CHECK(r1.train.metrics.route_event_count + r1.validation.metrics.route_event_count +
              r1.holdout.metrics.route_event_count ==
          r1.total.metrics.route_event_count);
    CHECK(r1.total.metrics.final_resident_bytes <= 8192);
    CHECK(r1.total.metrics.peak_resident_bytes <= 8192);
    const std::string j1 = render_placement_ablation_json(r1);
    const std::string j2 = render_placement_ablation_json(r2);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cbo-placement-ablation-report-v1\"") != std::string::npos);
    CHECK(j1.find("\"policy\":\"decayed_heat\"") != std::string::npos);
    CHECK(j1.find("\"ageing\":\"rounds\"") != std::string::npos);
    CHECK(j1.find("\"synthetic_fixture\":true") != std::string::npos);
    CHECK(j1.find("\"segments\":{") != std::string::npos);
    CHECK(j1.find("\"lookup_hit_ratio\":") != std::string::npos);

    TraceExpectation burst_expected;
    burst_expected.identity =
        synthetic_trace_identity(SyntheticTraceScenario::burst_idle, 1214);
    burst_expected.stats_epoch = 11;
    burst_expected.placement_generation = 5;
    AblationReplayRequest burst_rounds = base_request(AblationPolicy::decayed_heat, 8192,
                                                      catalog_from_log(burst));
    decayed_rounds_config(burst_rounds, 2, 8, 1.0, 0.5);
    AblationReplayReport burst_report;
    CHECK(replay_placement_ablation(burst, burst_expected, burst_rounds, "burst_idle", true,
                                    burst_report, err));
    CHECK(burst_report.total.metrics.route_event_count > 0);
    const std::string bj1 = render_placement_ablation_json(burst_report);
    CHECK(bj1 == render_placement_ablation_json(burst_report));

    AblationReplayRequest burst_time = base_request(AblationPolicy::decayed_heat, 8192,
                                                    catalog_from_log(burst));
    burst_time.policy.ageing = AblationAgeingMode::active_time;
    burst_time.policy.time_fast_half_life_ns = 1000;
    burst_time.policy.time_slow_half_life_ns = 4000;
    burst_time.policy.time_fast_weight = 1.0;
    burst_time.policy.time_slow_weight = 0.0;
    AblationReplayReport rejected;
    rejected.catalog_size = 77;
    CHECK(!replay_placement_ablation(burst, burst_expected, burst_time, "burst_idle", true,
                                     rejected, err));
    CHECK(rejected.catalog_size == 0);
    CHECK(rejected.policy.capacity_bytes == 0);

    TraceLog phases;
    CHECK(make_synthetic_trace(SyntheticTraceScenario::all_phases_tiers, 1214, phases, err));
    TraceExpectation phases_expected;
    phases_expected.identity =
        synthetic_trace_identity(SyntheticTraceScenario::all_phases_tiers, 1214);
    AblationReplayRequest lru_req =
        base_request(AblationPolicy::lru, 4096, catalog_from_log(phases));
    AblationReplayReport p1;
    AblationReplayReport p2;
    CHECK(replay_placement_ablation(phases, phases_expected, lru_req, "all_phases_tiers", true,
                                    p1, err));
    CHECK(replay_placement_ablation(phases, phases_expected, lru_req, "all_phases_tiers", true,
                                    p2, err));
    CHECK(render_placement_ablation_json(p1) == render_placement_ablation_json(p2));
    CHECK(p1.total.metrics.round_count ==
          p1.total.phases[0].round_count + p1.total.phases[1].round_count +
              p1.total.phases[2].round_count + p1.total.phases[3].round_count);
}

void test_canonical_json_stability() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(2, 2);
    b.seq(2, 0);
    b.seq(3, 1);
    AblationReplayRequest req = base_request(
        AblationPolicy::lru, 200, {expert(0, 100), expert(1, 100), expert(2, 100)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "stable-source", true,
                                    report, err));
    CHECK(std::string(placement_ablation_schema_version()) ==
          "cbo-placement-ablation-report-v1");
    CHECK(std::string(ablation_policy_code(AblationPolicy::no_cache)) == "no_cache");
    CHECK(std::string(ablation_policy_code(AblationPolicy::static_profile)) ==
          "static_profile");
    CHECK(std::string(ablation_policy_code(AblationPolicy::lru)) == "lru");
    CHECK(std::string(ablation_policy_code(AblationPolicy::lfu)) == "lfu");
    CHECK(std::string(ablation_policy_code(AblationPolicy::decayed_heat)) == "decayed_heat");
    CHECK(std::string(ablation_ageing_mode_code(AblationAgeingMode::rounds)) == "rounds");
    CHECK(std::string(ablation_ageing_mode_code(AblationAgeingMode::active_time)) ==
          "active_time");
    CHECK(std::string(ablation_ageing_mode_code(AblationAgeingMode::combined)) == "combined");
    const std::string j1 = render_placement_ablation_json(report);
    const std::string j2 = render_placement_ablation_json(report);
    CHECK(j1 == j2);
    CHECK(j1.find("\"schema\":\"cbo-placement-ablation-report-v1\"") != std::string::npos);
    CHECK(j1.find("\"source\":\"stable-source\"") != std::string::npos);
    CHECK(j1.find("\"stats_epoch\":7") != std::string::npos);
    CHECK(j1.find("\"placement_generation\":3") != std::string::npos);
    CHECK(j1.find("\"policy\":\"lru\"") != std::string::npos);
    CHECK(j1.find("\"capacity_bytes\":200") != std::string::npos);
    CHECK(j1.find("\"catalog_size\":3") != std::string::npos);
    CHECK(j1.find("\"unique_load_hit_ratio\":") != std::string::npos);
    CHECK(j1.find("\"byte_hit_ratio\":") != std::string::npos);
    CHECK(j1.back() == '\n');
}

void test_completeness_and_json_escaping() {
    TraceBuilder b;
    b.seq(1, 0);
    b.seq(1, 1);
    b.seq(2, 0);
    b.seq(3, 1);
    b.log.dropped_events = 5;
    AblationReplayRequest req = base_request(
        AblationPolicy::lru, 100, {expert(0, 100), expert(1, 100)});
    AblationReplayReport report;
    std::string err;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "dropped-source", true,
                                    report, err));
    CHECK(report.trace_dropped_events == 5);
    CHECK(!report.trace_complete);
    const std::string j1 = render_placement_ablation_json(report);
    CHECK(j1.find("\"trace_dropped_events\":5") != std::string::npos);
    CHECK(j1.find("\"trace_complete\":false") != std::string::npos);

    b.log.dropped_events = 0;
    AblationReplayReport complete;
    CHECK(replay_placement_ablation(b.log, test_expectation(), req, "complete-source", true,
                                    complete, err));
    CHECK(complete.trace_dropped_events == 0);
    CHECK(complete.trace_complete);
    const std::string j2 = render_placement_ablation_json(complete);
    CHECK(j2.find("\"trace_dropped_events\":0") != std::string::npos);
    CHECK(j2.find("\"trace_complete\":true") != std::string::npos);

    // Manual unvalidated report strings still render valid JSON (escaped, not raw).
    AblationReplayReport escaped = report;
    escaped.source_label = "a\"b\\c\n\x01";
    escaped.identity.run_id = "r\"\\\t\x1f";
    const std::string j3 = render_placement_ablation_json(escaped);
    CHECK(j3.find("\"source\":\"a\\\"b\\\\c\\n\\u0001\"") != std::string::npos);
    CHECK(j3.find("\"run_id\":\"r\\\"\\\\\\t\\u001f\"") != std::string::npos);
    CHECK(j3.find("\"source\":\"a\"b") == std::string::npos);
    CHECK(j3.back() == '\n');
    for (size_t i = 0; i + 1 < j3.size(); ++i) {
        CHECK(static_cast<unsigned char>(j3[i]) >= 0x20);
    }
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };
    const TestCase tests[] = {
        {"validation_errors", test_validation_errors},
        {"no_cache_baseline", test_no_cache_baseline},
        {"lru_exact", test_lru_exact},
        {"lfu_exact_and_lru_difference", test_lfu_exact_and_lru_difference},
        {"static_profile_exact", test_static_profile_exact},
        {"decayed_heat_modes", test_decayed_heat_modes},
        {"chronological_segments_no_future_leakage",
         test_chronological_segments_no_future_leakage},
        {"byte_and_unique_hit_metrics", test_byte_and_unique_hit_metrics},
        {"oversize_and_bypass", test_oversize_and_bypass},
        {"empty_rounds_and_zero_events", test_empty_rounds_and_zero_events},
        {"synthetic_fixtures_and_determinism", test_synthetic_fixtures_and_determinism},
        {"canonical_json_stability", test_canonical_json_stability},
        {"completeness_and_json_escaping", test_completeness_and_json_escaping},
    };
    int failed_groups = 0;
    for (const TestCase& test : tests) {
        const int before = g_failures;
        test.fn();
        if (g_failures == before) {
            std::cout << "PASS " << test.name << "\n";
        } else {
            std::cout << "FAIL " << test.name << "\n";
            ++failed_groups;
        }
    }
    if (failed_groups == 0) {
        std::cout << "ALL " << (sizeof(tests) / sizeof(tests[0])) << " PASS\n";
    }
    return failed_groups == 0 ? 0 : 1;
}
