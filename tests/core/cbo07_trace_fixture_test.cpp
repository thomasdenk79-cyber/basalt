// tests/core/cbo07_trace_fixture_test.cpp - CBO-07 synthetic C1-C8/agent trace fixture CPU tests.
#include "basalt/core/cbo07_trace_fixture.hpp"
#include "basalt/core/placement_ablation.hpp"
#include "basalt/core/placement_ablation_fit.hpp"
#include "basalt/core/trace_replay.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace basalt::core;

int g_failures = 0;

bool check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::cerr << "FAIL line " << line << ": " << expression << "\n";
        ++g_failures;
    }
    return condition;
}

#define CHECK(expr) check((expr), #expr, __LINE__)
#define REQUIRE(expr)                   \
    do {                                \
        if (!check((expr), #expr, __LINE__)) return; \
    } while (0)

bool same_identity(const TraceIdentity& a, const TraceIdentity& b) {
    return a.model_id == b.model_id && a.pack_sha256 == b.pack_sha256 &&
           a.engine_commit == b.engine_commit && a.topology_hash == b.topology_hash &&
           a.run_id == b.run_id;
}

bool same_log(const TraceLog& a, const TraceLog& b) {
    if (a.rounds.size() != b.rounds.size() || a.events.size() != b.events.size() ||
        a.dropped_events != b.dropped_events) {
        return false;
    }
    for (size_t i = 0; i < a.rounds.size(); ++i) {
        const TraceRound& x = a.rounds[i];
        const TraceRound& y = b.rounds[i];
        if (x.request_seq != y.request_seq || x.layer_id != y.layer_id ||
            x.phase != y.phase || x.round_id != y.round_id ||
            x.elapsed_ns != y.elapsed_ns) {
            return false;
        }
    }
    for (size_t i = 0; i < a.events.size(); ++i) {
        const TraceEvent& x = a.events[i];
        const TraceEvent& y = b.events[i];
        if (x.request_seq != y.request_seq || x.layer_id != y.layer_id ||
            x.phase != y.phase || x.round_id != y.round_id ||
            x.expert_id != y.expert_id || x.rows != y.rows || x.tier != y.tier ||
            x.transfer_bytes != y.transfer_bytes || x.transfer_ns != y.transfer_ns ||
            x.compute_ns != y.compute_ns) {
            return false;
        }
    }
    return true;
}

bool safe_token(const std::string& value, size_t max_len) {
    if (value.empty() || value.size() > max_len) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

Cbo07TraceFixtureSpec base_spec() {
    Cbo07TraceFixtureSpec spec;
    spec.regime = CboConcurrencyRegime::c4;
    spec.locality = CboExpertLocality::correlated;
    spec.shape = CboWorkloadShape::steady;
    spec.timing = CboTimingMode::equalized_speed;
    spec.phase_mix = CboPhaseMix::decode_only;
    spec.requests = 9;
    spec.layers = 2;
    spec.experts_per_layer = 16;
    spec.seed = 1214;
    return spec;
}

ReplayConfig replay_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 10000;
    config.max_events = 10000;
    config.max_string_bytes = 256;
    return config;
}

TraceExpectation expectation_for(const Cbo07TraceFixtureInfo& info) {
    TraceExpectation expected;
    expected.identity = info.identity;
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    return expected;
}

std::vector<TraceEvent> events_for_request(const TraceLog& log, uint32_t request) {
    std::vector<TraceEvent> out;
    for (const TraceEvent& event : log.events) {
        if (event.request_seq == request) out.push_back(event);
    }
    return out;
}

bool cyclic_contains(uint32_t start, uint32_t size, uint32_t experts, uint32_t value) {
    if (experts == 0) return false;
    if (size >= experts) return true;
    const uint64_t offset =
        (static_cast<uint64_t>(value) + experts - (start % experts)) % experts;
    return offset < size;
}

bool disjoint_spec_supported(const Cbo07TraceFixtureSpec& spec) {
    const uint32_t slots = cbo_concurrency_slots(spec.regime);
    if (slots == 0 || spec.experts_per_layer < slots) return false;
    if (spec.shape == CboWorkloadShape::write_switches &&
        spec.experts_per_layer / slots < 2) {
        return false;
    }
    return true;
}

void expected_disjoint_pool(const Cbo07TraceFixtureSpec& spec, uint32_t request,
                            uint32_t layer, ExpertPhase phase, uint32_t& start,
                            uint32_t& size) {
    const uint32_t experts = spec.experts_per_layer;
    const uint32_t slots = cbo_concurrency_slots(spec.regime);
    const uint32_t agent = (request - 1) % slots;
    const uint32_t block_size = std::max<uint32_t>(1, experts / slots);
    const uint32_t agent_start = static_cast<uint32_t>(
        (static_cast<uint64_t>(agent) * block_size) % experts);
    if (spec.shape == CboWorkloadShape::write_switches) {
        const uint32_t read_requests = (spec.requests + 1) / 2;
        const bool write_phase = request > read_requests ||
                                 phase == ExpertPhase::verify ||
                                 phase == ExpertPhase::draft;
        const uint32_t half_block = std::max<uint32_t>(1, block_size / 2);
        if (write_phase) {
            start = static_cast<uint32_t>(
                (static_cast<uint64_t>(agent_start) + half_block) % experts);
            size = block_size > half_block ? block_size - half_block : 1;
        } else {
            start = agent_start;
            size = half_block;
        }
        return;
    }
    if (spec.shape == CboWorkloadShape::short_agent_phases) {
        const uint32_t phase_group = (request - 1) / 2;
        const uint32_t offset = static_cast<uint32_t>(
            (static_cast<uint64_t>(phase_group) * block_size) % experts);
        start = static_cast<uint32_t>(
            (static_cast<uint64_t>(agent_start) + offset) % experts);
        size = block_size;
        return;
    }
    if (spec.shape == CboWorkloadShape::interleaved_agents) {
        const uint32_t rotated_agent =
            (agent + layer + static_cast<uint32_t>(phase)) % slots;
        start = static_cast<uint32_t>(
            (static_cast<uint64_t>(rotated_agent) * block_size) % experts);
        size = block_size;
        return;
    }
    start = agent_start;
    size = block_size;
}

void test_names_and_regimes() {
    CHECK(std::string(cbo07_trace_fixture_schema_version()) == "cbo07-trace-fixtures-v1");
    const CboConcurrencyRegime regimes[] = {
        CboConcurrencyRegime::c1, CboConcurrencyRegime::c2, CboConcurrencyRegime::c3,
        CboConcurrencyRegime::c4, CboConcurrencyRegime::c5, CboConcurrencyRegime::c6,
        CboConcurrencyRegime::c7, CboConcurrencyRegime::c8};
    for (size_t i = 0; i < 8; ++i) {
        const std::string name = cbo_concurrency_regime_name(regimes[i]);
        CHECK(!name.empty());
        CHECK(cbo_concurrency_slots(regimes[i]) == static_cast<uint32_t>(i + 1));
        CboConcurrencyRegime parsed = CboConcurrencyRegime::c1;
        CHECK(cbo_concurrency_regime_from_name(name, parsed));
        CHECK(parsed == regimes[i]);
    }
    CboConcurrencyRegime bad_regime = CboConcurrencyRegime::c8;
    CHECK(!cbo_concurrency_regime_from_name("c9", bad_regime));
    CHECK(!cbo_concurrency_regime_from_name("", bad_regime));
    CHECK(bad_regime == CboConcurrencyRegime::c8);
    CHECK(std::string(cbo_concurrency_regime_name(static_cast<CboConcurrencyRegime>(9))).empty());
    CHECK(cbo_concurrency_slots(static_cast<CboConcurrencyRegime>(9)) == 0);

    const CboExpertLocality localities[] = {CboExpertLocality::correlated,
                                            CboExpertLocality::disjoint};
    for (const CboExpertLocality value : localities) {
        const std::string name = cbo_expert_locality_name(value);
        CboExpertLocality parsed = CboExpertLocality::disjoint;
        CHECK(cbo_expert_locality_from_name(name, parsed));
        CHECK(parsed == value);
    }
    CboExpertLocality bad_locality = CboExpertLocality::disjoint;
    CHECK(!cbo_expert_locality_from_name("nope", bad_locality));

    const CboWorkloadShape shapes[] = {CboWorkloadShape::steady,
                                       CboWorkloadShape::short_agent_phases,
                                       CboWorkloadShape::write_switches,
                                       CboWorkloadShape::interleaved_agents};
    for (const CboWorkloadShape value : shapes) {
        const std::string name = cbo_workload_shape_name(value);
        CboWorkloadShape parsed = CboWorkloadShape::steady;
        CHECK(cbo_workload_shape_from_name(name, parsed));
        CHECK(parsed == value);
    }
    CboWorkloadShape bad_shape = CboWorkloadShape::steady;
    CHECK(!cbo_workload_shape_from_name("nope", bad_shape));

    const CboTimingMode timings[] = {CboTimingMode::equalized_speed,
                                     CboTimingMode::active_time_pauses};
    for (const CboTimingMode value : timings) {
        const std::string name = cbo_timing_mode_name(value);
        CboTimingMode parsed = CboTimingMode::equalized_speed;
        CHECK(cbo_timing_mode_from_name(name, parsed));
        CHECK(parsed == value);
    }
    CboTimingMode bad_timing = CboTimingMode::equalized_speed;
    CHECK(!cbo_timing_mode_from_name("nope", bad_timing));

    const CboPhaseMix mixes[] = {CboPhaseMix::decode_only, CboPhaseMix::context_verify};
    for (const CboPhaseMix value : mixes) {
        const std::string name = cbo_phase_mix_name(value);
        CboPhaseMix parsed = CboPhaseMix::decode_only;
        CHECK(cbo_phase_mix_from_name(name, parsed));
        CHECK(parsed == value);
    }
    CboPhaseMix bad_mix = CboPhaseMix::decode_only;
    CHECK(!cbo_phase_mix_from_name("nope", bad_mix));

    const Cbo07TraceFixtureSpec spec = base_spec();
    CHECK(cbo07_trace_fixture_label(spec) ==
          "cbo07-c4-correlated-steady-equalized-decode");
    const TraceIdentity identity = cbo07_trace_fixture_identity(spec);
    CHECK(safe_token(identity.model_id, 128));
    CHECK(safe_token(identity.pack_sha256, 128));
    CHECK(safe_token(identity.engine_commit, 128));
    CHECK(safe_token(identity.topology_hash, 128));
    CHECK(safe_token(identity.run_id, 128));

    TraceLog log;
    Cbo07TraceFixtureInfo info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));
    CHECK(info.synthetic_fixture);
    CHECK(info.label == cbo07_trace_fixture_label(spec));
    CHECK(safe_token(info.label, 256));
    CHECK(info.concurrency_slots == 4);
    CHECK(info.request_count == spec.requests);
    CHECK(info.layer_count == spec.layers);
    CHECK(info.experts_per_layer == spec.experts_per_layer);
    CHECK(same_identity(info.identity, identity));
}

void test_determinism_and_seed_sensitivity() {
    Cbo07TraceFixtureSpec spec = base_spec();
    spec.shape = CboWorkloadShape::short_agent_phases;
    spec.timing = CboTimingMode::active_time_pauses;
    spec.phase_mix = CboPhaseMix::context_verify;
    spec.requests = 9;
    spec.layers = 2;

    TraceLog log_a;
    TraceLog log_b;
    Cbo07TraceFixtureInfo info_a;
    Cbo07TraceFixtureInfo info_b;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log_a, info_a, err));
    REQUIRE(make_cbo07_trace_fixture(spec, log_b, info_b, err));
    CHECK(same_log(log_a, log_b));
    CHECK(info_a.label == info_b.label);
    CHECK(same_identity(info_a.identity, info_b.identity));
    CHECK(log_a.rounds.size() == 9u * 2u * 4u);
    CHECK(log_a.events.size() >= log_a.rounds.size());
    CHECK(log_a.events.size() <= log_a.rounds.size() * 3u);
    CHECK(log_a.dropped_events == 0);

    Cbo07TraceFixtureSpec other = spec;
    other.seed = 999;
    TraceLog log_other;
    Cbo07TraceFixtureInfo info_other;
    REQUIRE(make_cbo07_trace_fixture(other, log_other, info_other, err));
    CHECK(!same_log(log_a, log_other));
    CHECK(info_a.label == info_other.label);
    CHECK(!same_identity(info_a.identity, info_other.identity));
}

void test_all_regimes_roundtrip_and_slots() {
    const CboConcurrencyRegime regimes[] = {
        CboConcurrencyRegime::c1, CboConcurrencyRegime::c2, CboConcurrencyRegime::c3,
        CboConcurrencyRegime::c4, CboConcurrencyRegime::c5, CboConcurrencyRegime::c6,
        CboConcurrencyRegime::c7, CboConcurrencyRegime::c8};
    for (const CboConcurrencyRegime regime : regimes) {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.regime = regime;
        spec.requests = 12;
        spec.layers = 2;
        TraceLog log;
        Cbo07TraceFixtureInfo info;
        std::string err;
        REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));
        CHECK(info.concurrency_slots == cbo_concurrency_slots(regime));
        const TraceExpectation expected = expectation_for(info);
        ReplayReport report;
        REQUIRE(replay_trace(log, expected, replay_config(), info.label, true, report, err));
        CHECK(report.synthetic_fixture);
        CHECK(report.source_label == info.label);
        CHECK(same_identity(report.identity, info.identity));
        CHECK(report.total.counters.request_count == 12);
        CHECK(report.total.counters.round_count == 24);
        CHECK(report.total.counters.unknown_elapsed_round_count == 0);
        CHECK(report.total.counters.known_elapsed_round_count == 24);
        CHECK(report.total.counters.elapsed_span_ns == 23u * 1000u);
        CHECK(report.train.counters.request_count > 0);
        CHECK(report.validation.counters.request_count > 0);
        CHECK(report.holdout.counters.request_count > 0);
        CHECK(report.train.counters.request_count + report.validation.counters.request_count +
                  report.holdout.counters.request_count ==
              report.total.counters.request_count);
        CHECK(report.train.counters.round_count + report.validation.counters.round_count +
                  report.holdout.counters.round_count ==
              report.total.counters.round_count);
        CHECK(report.train.counters.route_event_count > 0);
        CHECK(report.validation.counters.route_event_count > 0);
        CHECK(report.holdout.counters.route_event_count > 0);
        for (const TraceRound& round : log.rounds) {
            CHECK(round.request_seq >= 1 && round.request_seq <= spec.requests);
            CHECK(round.layer_id < spec.layers);
        }
        for (const TraceEvent& event : log.events) {
            CHECK(event.expert_id < spec.experts_per_layer);
            CHECK(event.rows >= 1 && event.rows <= 4);
        }
    }

    Cbo07TraceFixtureSpec spec = base_spec();
    spec.requests = 8;
    spec.layers = 2;
    spec.experts_per_layer = 8;
    spec.shape = CboWorkloadShape::write_switches;
    spec.timing = CboTimingMode::active_time_pauses;
    spec.phase_mix = CboPhaseMix::context_verify;
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));
    TraceCodecConfig codec;
    codec.max_bytes = 1u << 20;
    codec.max_rows = 100000;
    codec.max_string_bytes = 256;
    std::string csv;
    REQUIRE(export_trace_events_csv(log, info.identity, 7, 3, codec, csv, err));
    CHECK(!csv.empty());
    TraceLog imported;
    REQUIRE(import_trace_events_csv(csv, expectation_for(info), codec, imported, err));
    CHECK(same_log(log, imported));
}

void test_phase_mix() {
    Cbo07TraceFixtureSpec decode_spec = base_spec();
    decode_spec.requests = 9;
    decode_spec.layers = 2;
    decode_spec.phase_mix = CboPhaseMix::decode_only;
    TraceLog decode_log;
    Cbo07TraceFixtureInfo decode_info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(decode_spec, decode_log, decode_info, err));
    ReplayReport decode_report;
    REQUIRE(replay_trace(decode_log, expectation_for(decode_info), replay_config(),
                         decode_info.label, true, decode_report, err));
    CHECK(decode_report.total.phases[static_cast<size_t>(ExpertPhase::prefill)].round_count == 0);
    CHECK(decode_report.total.phases[static_cast<size_t>(ExpertPhase::decode)].round_count == 18);
    CHECK(decode_report.total.phases[static_cast<size_t>(ExpertPhase::verify)].round_count == 0);
    CHECK(decode_report.total.phases[static_cast<size_t>(ExpertPhase::draft)].round_count == 0);
    for (const TraceEvent& event : decode_log.events) {
        CHECK(event.phase == ExpertPhase::decode);
    }

    Cbo07TraceFixtureSpec ctx_spec = base_spec();
    ctx_spec.requests = 9;
    ctx_spec.layers = 2;
    ctx_spec.phase_mix = CboPhaseMix::context_verify;
    TraceLog ctx_log;
    Cbo07TraceFixtureInfo ctx_info;
    REQUIRE(make_cbo07_trace_fixture(ctx_spec, ctx_log, ctx_info, err));
    ReplayReport ctx_report;
    REQUIRE(replay_trace(ctx_log, expectation_for(ctx_info), replay_config(), ctx_info.label,
                         true, ctx_report, err));
    for (size_t i = 0; i < 4; ++i) {
        CHECK(ctx_report.total.phases[i].round_count == 18);
        CHECK(ctx_report.total.phases[i].route_event_count > 0);
    }
    CHECK(ctx_report.total.counters.round_count == 72);
}

void test_correlated_vs_disjoint() {
    Cbo07TraceFixtureSpec correlated = base_spec();
    correlated.locality = CboExpertLocality::correlated;
    correlated.requests = 12;
    correlated.layers = 1;
    correlated.experts_per_layer = 16;
    TraceLog corr_log;
    Cbo07TraceFixtureInfo corr_info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(correlated, corr_log, corr_info, err));
    size_t hot_events = 0;
    for (const TraceEvent& event : corr_log.events) {
        if (event.expert_id < 4) ++hot_events;
    }
    CHECK(corr_log.events.size() >= 12);
    CHECK(hot_events * 10 >= corr_log.events.size() * 6);

    Cbo07TraceFixtureSpec disjoint = correlated;
    disjoint.locality = CboExpertLocality::disjoint;
    TraceLog disj_log;
    Cbo07TraceFixtureInfo disj_info;
    REQUIRE(make_cbo07_trace_fixture(disjoint, disj_log, disj_info, err));
    CHECK(!same_log(corr_log, disj_log));
    std::set<uint32_t> blocks_seen;
    for (const TraceEvent& event : disj_log.events) {
        const uint32_t agent = (event.request_seq - 1) % 4u;
        CHECK(event.expert_id / 4u == agent);
        blocks_seen.insert(event.expert_id / 4u);
    }
    CHECK(blocks_seen.size() == 4);
}

void test_short_phases_and_write_switches() {
    Cbo07TraceFixtureSpec short_spec = base_spec();
    short_spec.regime = CboConcurrencyRegime::c2;
    short_spec.locality = CboExpertLocality::disjoint;
    short_spec.shape = CboWorkloadShape::short_agent_phases;
    short_spec.requests = 8;
    short_spec.layers = 1;
    short_spec.experts_per_layer = 16;
    TraceLog short_log;
    Cbo07TraceFixtureInfo short_info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(short_spec, short_log, short_info, err));
    for (uint32_t request = 1; request <= 8; ++request) {
        const uint32_t agent = (request - 1) % 2u;
        const uint32_t phase_group = (request - 1) / 2u;
        const uint32_t start = (agent * 8u + (phase_group % 2u) * 8u) % 16u;
        const std::vector<TraceEvent> events = events_for_request(short_log, request);
        REQUIRE(!events.empty());
        for (const TraceEvent& event : events) {
            CHECK(event.expert_id >= start && event.expert_id < start + 8u);
        }
    }
    const std::vector<TraceEvent> phase0 = events_for_request(short_log, 1);
    const std::vector<TraceEvent> phase1 = events_for_request(short_log, 3);
    REQUIRE(!phase0.empty() && !phase1.empty());
    for (const TraceEvent& event : phase0) CHECK(event.expert_id < 8u);
    for (const TraceEvent& event : phase1) CHECK(event.expert_id >= 8u);

    Cbo07TraceFixtureSpec write_spec = base_spec();
    write_spec.regime = CboConcurrencyRegime::c1;
    write_spec.locality = CboExpertLocality::disjoint;
    write_spec.shape = CboWorkloadShape::write_switches;
    write_spec.requests = 4;
    write_spec.layers = 1;
    write_spec.experts_per_layer = 16;
    TraceLog write_log;
    Cbo07TraceFixtureInfo write_info;
    REQUIRE(make_cbo07_trace_fixture(write_spec, write_log, write_info, err));
    for (const TraceEvent& event : write_log.events) {
        if (event.request_seq <= 2) {
            CHECK(event.expert_id < 8u);
        } else {
            CHECK(event.expert_id >= 8u);
        }
    }

    Cbo07TraceFixtureSpec ctx_spec = write_spec;
    ctx_spec.regime = CboConcurrencyRegime::c2;
    ctx_spec.phase_mix = CboPhaseMix::context_verify;
    TraceLog ctx_log;
    Cbo07TraceFixtureInfo ctx_info;
    REQUIRE(make_cbo07_trace_fixture(ctx_spec, ctx_log, ctx_info, err));
    for (const TraceEvent& event : ctx_log.events) {
        const uint32_t agent = (event.request_seq - 1) % 2u;
        const bool write_phase = event.request_seq > 2 ||
                                 event.phase == ExpertPhase::verify ||
                                 event.phase == ExpertPhase::draft;
        const uint32_t start = agent * 8u + (write_phase ? 4u : 0u);
        CHECK(event.expert_id >= start && event.expert_id < start + 4u);
    }
}

void test_interleaved_agents() {
    Cbo07TraceFixtureSpec spec = base_spec();
    spec.regime = CboConcurrencyRegime::c2;
    spec.locality = CboExpertLocality::disjoint;
    spec.shape = CboWorkloadShape::interleaved_agents;
    spec.requests = 8;
    spec.layers = 1;
    spec.experts_per_layer = 16;
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));
    for (const TraceEvent& event : log.events) {
        const uint32_t agent = (event.request_seq - 1) % 2u;
        const uint32_t rotated = (agent + 1u) % 2u;  // layer 0 + decode(1)
        const uint32_t start = rotated * 8u;
        CHECK(event.expert_id >= start && event.expert_id < start + 8u);
    }
    Cbo07TraceFixtureSpec steady = spec;
    steady.shape = CboWorkloadShape::steady;
    TraceLog steady_log;
    Cbo07TraceFixtureInfo steady_info;
    REQUIRE(make_cbo07_trace_fixture(steady, steady_log, steady_info, err));
    CHECK(!same_log(log, steady_log));
}

void test_disjoint_pool_containment_and_capability() {
    const CboConcurrencyRegime regimes[] = {
        CboConcurrencyRegime::c1, CboConcurrencyRegime::c2, CboConcurrencyRegime::c3,
        CboConcurrencyRegime::c4, CboConcurrencyRegime::c5, CboConcurrencyRegime::c6,
        CboConcurrencyRegime::c7, CboConcurrencyRegime::c8};
    const CboWorkloadShape shapes[] = {
        CboWorkloadShape::steady, CboWorkloadShape::short_agent_phases,
        CboWorkloadShape::write_switches, CboWorkloadShape::interleaved_agents};
    const CboPhaseMix mixes[] = {CboPhaseMix::decode_only, CboPhaseMix::context_verify};
    const uint32_t experts_set[] = {1, 2, 3, 4, 5, 8, 15, 16, 17, 32};
    const uint64_t seeds[] = {0, 1214};

    for (const CboConcurrencyRegime regime : regimes) {
        for (const CboWorkloadShape shape : shapes) {
            for (const CboPhaseMix mix : mixes) {
                for (const uint32_t experts : experts_set) {
                    for (const uint64_t seed : seeds) {
                        Cbo07TraceFixtureSpec spec = base_spec();
                        spec.regime = regime;
                        spec.locality = CboExpertLocality::disjoint;
                        spec.shape = shape;
                        spec.timing = seed == 0 ? CboTimingMode::equalized_speed
                                                : CboTimingMode::active_time_pauses;
                        spec.phase_mix = mix;
                        spec.requests = 12;
                        spec.layers = 2;
                        spec.experts_per_layer = experts;
                        spec.seed = seed;
                        TraceLog log;
                        Cbo07TraceFixtureInfo info;
                        std::string err;
                        const bool expected_ok = disjoint_spec_supported(spec);
                        const bool ok = make_cbo07_trace_fixture(spec, log, info, err);
                        CHECK(ok == expected_ok);
                        if (!expected_ok) {
                            CHECK(!err.empty());
                            CHECK(log.rounds.empty());
                            CHECK(log.events.empty());
                            CHECK(log.dropped_events == 0);
                            CHECK(info.label.empty());
                            CHECK(info.concurrency_slots == 0);
                            CHECK(info.request_count == 0);
                            CHECK(info.layer_count == 0);
                            CHECK(info.experts_per_layer == 0);
                            CHECK(info.identity.run_id.empty());
                            CHECK(cbo07_trace_fixture_label(spec).empty());
                            continue;
                        }
                        if (!ok) continue;
                        CHECK(err.empty());
                        CHECK(info.synthetic_fixture);
                        CHECK(info.label == cbo07_trace_fixture_label(spec));

                        TraceLog second;
                        Cbo07TraceFixtureInfo second_info;
                        CHECK(make_cbo07_trace_fixture(spec, second, second_info, err));
                        CHECK(same_log(log, second));
                        CHECK(same_identity(info.identity, second_info.identity));

                        bool containment_ok = true;
                        std::map<std::tuple<uint64_t, uint32_t, int, uint64_t>,
                                 std::set<uint32_t>>
                            round_experts;
                        for (const TraceEvent& event : log.events) {
                            uint32_t start = 0;
                            uint32_t size = 0;
                            expected_disjoint_pool(spec, event.request_seq, event.layer_id,
                                                   event.phase, start, size);
                            if (!cyclic_contains(start, size, experts, event.expert_id)) {
                                containment_ok = false;
                            }
                            const auto key = std::make_tuple(
                                event.request_seq, event.layer_id,
                                static_cast<int>(event.phase), event.round_id);
                            if (round_experts[key].count(event.expert_id)) {
                                containment_ok = false;
                            }
                            round_experts[key].insert(event.expert_id);
                        }
                        CHECK(containment_ok);
                        CHECK(log.events.size() >= log.rounds.size());
                        for (const auto& entry : round_experts) {
                            const uint32_t request = static_cast<uint32_t>(
                                std::get<0>(entry.first));
                            const uint32_t layer = std::get<1>(entry.first);
                            const ExpertPhase phase = static_cast<ExpertPhase>(
                                std::get<2>(entry.first));
                            uint32_t start = 0;
                            uint32_t size = 0;
                            expected_disjoint_pool(spec, request, layer, phase, start, size);
                            CHECK(entry.second.size() >= 1);
                            CHECK(entry.second.size() <= std::min<uint32_t>(3, size));
                            CHECK(entry.second.size() <= experts);
                        }

                        if (shape == CboWorkloadShape::write_switches) {
                            std::set<uint32_t> read_pool;
                            std::set<uint32_t> write_pool;
                            const ExpertPhase phase_list[] = {ExpertPhase::prefill,
                                                              ExpertPhase::decode,
                                                              ExpertPhase::verify,
                                                              ExpertPhase::draft};
                            for (uint32_t request = 1; request <= spec.requests; ++request) {
                                for (const ExpertPhase phase : phase_list) {
                                    if (mix == CboPhaseMix::decode_only &&
                                        phase != ExpertPhase::decode) {
                                        continue;
                                    }
                                    uint32_t start = 0;
                                    uint32_t size = 0;
                                    expected_disjoint_pool(spec, request, 0, phase, start,
                                                           size);
                                    const uint32_t read_requests =
                                        (spec.requests + 1) / 2;
                                    const bool write_phase =
                                        request > read_requests ||
                                        phase == ExpertPhase::verify ||
                                        phase == ExpertPhase::draft;
                                    for (uint32_t k = 0; k < size; ++k) {
                                        const uint32_t expert = static_cast<uint32_t>(
                                            (static_cast<uint64_t>(start) + k) % experts);
                                        if (write_phase) {
                                            write_pool.insert(expert);
                                        } else {
                                            read_pool.insert(expert);
                                        }
                                    }
                                }
                            }
                            uint64_t overlap = 0;
                            for (const uint32_t expert : read_pool) {
                                if (write_pool.count(expert)) ++overlap;
                            }
                            CHECK(overlap == 0);
                            CHECK(!read_pool.empty());
                            CHECK(!write_pool.empty());
                        }
                    }
                }
            }
        }
    }

    // Correlated specs keep the unrestricted heat/global pools for every size.
    for (const CboConcurrencyRegime regime : regimes) {
        for (const CboWorkloadShape shape : shapes) {
            for (const CboPhaseMix mix : mixes) {
                for (const uint32_t experts : experts_set) {
                    Cbo07TraceFixtureSpec spec = base_spec();
                    spec.regime = regime;
                    spec.locality = CboExpertLocality::correlated;
                    spec.shape = shape;
                    spec.phase_mix = mix;
                    spec.requests = 6;
                    spec.layers = 1;
                    spec.experts_per_layer = experts;
                    TraceLog log;
                    Cbo07TraceFixtureInfo info;
                    std::string err;
                    const bool ok = make_cbo07_trace_fixture(spec, log, info, err);
                    CHECK(ok);
                    if (ok) {
                        CHECK(info.label == cbo07_trace_fixture_label(spec));
                        CHECK(info.experts_per_layer == experts);
                    }
                }
            }
        }
    }

    struct CapabilityCase {
        const char* name;
        CboConcurrencyRegime regime;
        CboWorkloadShape shape;
        uint32_t experts;
        bool supported;
    };
    const CapabilityCase cases[] = {
        {"c8_disjoint_steady_e4_reject", CboConcurrencyRegime::c8,
         CboWorkloadShape::steady, 4, false},
        {"c4_disjoint_steady_e3_reject", CboConcurrencyRegime::c4,
         CboWorkloadShape::steady, 3, false},
        {"c4_disjoint_steady_e4_accept", CboConcurrencyRegime::c4,
         CboWorkloadShape::steady, 4, true},
        {"c8_disjoint_short_e7_reject", CboConcurrencyRegime::c8,
         CboWorkloadShape::short_agent_phases, 7, false},
        {"c8_disjoint_short_e8_accept", CboConcurrencyRegime::c8,
         CboWorkloadShape::short_agent_phases, 8, true},
        {"c8_disjoint_interleaved_e8_accept", CboConcurrencyRegime::c8,
         CboWorkloadShape::interleaved_agents, 8, true},
        {"c8_disjoint_write_e4_reject", CboConcurrencyRegime::c8,
         CboWorkloadShape::write_switches, 4, false},
        {"c8_disjoint_write_e8_reject", CboConcurrencyRegime::c8,
         CboWorkloadShape::write_switches, 8, false},
        {"c8_disjoint_write_e16_accept", CboConcurrencyRegime::c8,
         CboWorkloadShape::write_switches, 16, true},
        {"c4_disjoint_write_e4_reject", CboConcurrencyRegime::c4,
         CboWorkloadShape::write_switches, 4, false},
        {"c4_disjoint_write_e7_reject", CboConcurrencyRegime::c4,
         CboWorkloadShape::write_switches, 7, false},
        {"c4_disjoint_write_e8_accept", CboConcurrencyRegime::c4,
         CboWorkloadShape::write_switches, 8, true},
        {"c1_disjoint_write_e1_reject", CboConcurrencyRegime::c1,
         CboWorkloadShape::write_switches, 1, false},
        {"c1_disjoint_write_e2_accept", CboConcurrencyRegime::c1,
         CboWorkloadShape::write_switches, 2, true},
        {"c1_disjoint_steady_e1_accept", CboConcurrencyRegime::c1,
         CboWorkloadShape::steady, 1, true},
    };
    for (const CapabilityCase& cap : cases) {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.regime = cap.regime;
        spec.locality = CboExpertLocality::disjoint;
        spec.shape = cap.shape;
        spec.timing = CboTimingMode::equalized_speed;
        spec.phase_mix = CboPhaseMix::context_verify;
        spec.requests = 8;
        spec.layers = 1;
        spec.experts_per_layer = cap.experts;
        spec.seed = 1214;

        TraceLog log;
        TraceRound dirty_round;
        dirty_round.request_seq = 42;
        dirty_round.round_id = 1;
        dirty_round.elapsed_ns = 5;
        log.rounds.push_back(dirty_round);
        TraceEvent dirty_event;
        dirty_event.request_seq = 42;
        dirty_event.round_id = 1;
        dirty_event.expert_id = 3;
        dirty_event.rows = 1;
        log.events.push_back(dirty_event);
        Cbo07TraceFixtureInfo info;
        info.label = "dirty";
        info.synthetic_fixture = false;
        info.concurrency_slots = 7;
        info.request_count = 99;
        info.identity.run_id = "dirty";
        std::string err = "stale";

        const bool ok = make_cbo07_trace_fixture(spec, log, info, err);
        CHECK(ok == cap.supported);
        if (!cap.supported) {
            CHECK(!err.empty());
            CHECK(err != "stale");
            CHECK(log.rounds.empty());
            CHECK(log.events.empty());
            CHECK(log.dropped_events == 0);
            CHECK(info.label.empty());
            CHECK(info.synthetic_fixture);
            CHECK(info.concurrency_slots == 0);
            CHECK(info.request_count == 0);
            CHECK(info.layer_count == 0);
            CHECK(info.experts_per_layer == 0);
            CHECK(info.identity.run_id.empty());
            CHECK(cbo07_trace_fixture_label(spec).empty());
            CHECK(cbo07_trace_fixture_identity(spec).run_id.find("invalid") !=
                  std::string::npos);
            continue;
        }
        CHECK(err.empty());
        CHECK(info.label == cbo07_trace_fixture_label(spec));
        CHECK(info.concurrency_slots == cbo_concurrency_slots(spec.regime));

        const uint32_t slots = cbo_concurrency_slots(spec.regime);
        const uint32_t block_size = std::max<uint32_t>(1, spec.experts_per_layer / slots);
        for (uint32_t agent = 0; agent < slots; ++agent) {
            const uint32_t agent_start = static_cast<uint32_t>(
                (static_cast<uint64_t>(agent) * block_size) % spec.experts_per_layer);
            for (uint32_t other = agent + 1; other < slots; ++other) {
                const uint32_t other_start = static_cast<uint32_t>(
                    (static_cast<uint64_t>(other) * block_size) % spec.experts_per_layer);
                for (uint32_t k = 0; k < block_size; ++k) {
                    const uint32_t expert = static_cast<uint32_t>(
                        (static_cast<uint64_t>(agent_start) + k) % spec.experts_per_layer);
                    CHECK(!cyclic_contains(other_start, block_size, spec.experts_per_layer,
                                           expert));
                }
            }
        }
        std::set<uint32_t> read_pool;
        std::set<uint32_t> write_pool;
        for (const TraceEvent& event : log.events) {
            uint32_t start = 0;
            uint32_t size = 0;
            expected_disjoint_pool(spec, event.request_seq, event.layer_id, event.phase,
                                   start, size);
            CHECK(cyclic_contains(start, size, spec.experts_per_layer, event.expert_id));
            if (spec.shape == CboWorkloadShape::write_switches) {
                const uint32_t read_requests = (spec.requests + 1) / 2;
                const bool write_phase = event.request_seq > read_requests ||
                                         event.phase == ExpertPhase::verify ||
                                         event.phase == ExpertPhase::draft;
                if (write_phase) {
                    write_pool.insert(event.expert_id);
                } else {
                    read_pool.insert(event.expert_id);
                }
            }
        }
        if (spec.shape == CboWorkloadShape::write_switches) {
            for (const uint32_t expert : read_pool) CHECK(!write_pool.count(expert));
        }
    }
}

void test_timing_pauses_vs_equalized() {
    Cbo07TraceFixtureSpec eq_spec = base_spec();
    eq_spec.requests = 9;
    eq_spec.layers = 1;
    eq_spec.timing = CboTimingMode::equalized_speed;
    TraceLog eq_log;
    Cbo07TraceFixtureInfo eq_info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(eq_spec, eq_log, eq_info, err));
    REQUIRE(eq_log.rounds.size() == 9);
    for (size_t i = 0; i < eq_log.rounds.size(); ++i) {
        CHECK(eq_log.rounds[i].elapsed_ns.has_value());
        CHECK(*eq_log.rounds[i].elapsed_ns == i * 1000u);
    }
    ReplayReport eq_report;
    REQUIRE(replay_trace(eq_log, expectation_for(eq_info), replay_config(), eq_info.label, true,
                         eq_report, err));
    CHECK(eq_report.total.counters.elapsed_span_ns == 8000u);

    Cbo07TraceFixtureSpec pause_spec = eq_spec;
    pause_spec.timing = CboTimingMode::active_time_pauses;
    TraceLog pause_log;
    Cbo07TraceFixtureInfo pause_info;
    REQUIRE(make_cbo07_trace_fixture(pause_spec, pause_log, pause_info, err));
    CHECK(pause_log.rounds.size() == eq_log.rounds.size());
    size_t long_gaps = 0;
    REQUIRE(!pause_log.rounds.empty());
    REQUIRE(pause_log.rounds[0].elapsed_ns.has_value());
    CHECK(*pause_log.rounds[0].elapsed_ns == 0);
    for (size_t i = 0; i < pause_log.rounds.size(); ++i) {
        REQUIRE(pause_log.rounds[i].elapsed_ns.has_value());
        if (i > 0) {
            REQUIRE(pause_log.rounds[i - 1].elapsed_ns.has_value());
            CHECK(*pause_log.rounds[i].elapsed_ns > *pause_log.rounds[i - 1].elapsed_ns);
            const uint64_t delta =
                *pause_log.rounds[i].elapsed_ns - *pause_log.rounds[i - 1].elapsed_ns;
            if (delta >= 1000000000ULL) ++long_gaps;
        }
    }
    CHECK(long_gaps >= 2);
    ReplayReport pause_report;
    REQUIRE(replay_trace(pause_log, expectation_for(pause_info), replay_config(),
                         pause_info.label, true, pause_report, err));
    CHECK(pause_report.total.counters.unknown_elapsed_round_count == 0);
    CHECK(pause_report.total.counters.known_elapsed_round_count == pause_log.rounds.size());
    CHECK(pause_report.total.counters.elapsed_span_ns > eq_report.total.counters.elapsed_span_ns +
                                                         2000000000ULL);
}

void test_integration_ablation_fit() {
    Cbo07TraceFixtureSpec spec = base_spec();
    spec.shape = CboWorkloadShape::short_agent_phases;
    spec.timing = CboTimingMode::active_time_pauses;
    spec.phase_mix = CboPhaseMix::context_verify;
    spec.requests = 10;
    spec.layers = 2;
    spec.experts_per_layer = 16;
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    std::string err;
    REQUIRE(make_cbo07_trace_fixture(spec, log, info, err));
    const TraceExpectation expected = expectation_for(info);
    const ReplayConfig config = replay_config();

    std::vector<AblationExpertSpec> catalog;
    for (uint32_t layer = 0; layer < spec.layers; ++layer) {
        for (uint32_t expert = 0; expert < spec.experts_per_layer; ++expert) {
            AblationExpertSpec entry;
            entry.layer_id = layer;
            entry.expert_id = expert;
            entry.alloc_bytes = 512u + expert * 64u;
            entry.static_priority = static_cast<double>(100u - expert * 2u - layer);
            catalog.push_back(entry);
        }
    }

    AblationReplayRequest req;
    req.replay = config;
    req.policy.policy = AblationPolicy::lru;
    req.policy.capacity_bytes = 4096;
    req.catalog = catalog;
    AblationReplayReport ablation;
    REQUIRE(replay_placement_ablation(log, expected, req, info.label, true, ablation, err));
    CHECK(ablation.synthetic_fixture);
    CHECK(ablation.source_label == info.label);
    CHECK(ablation.trace_complete);
    CHECK(ablation.trace_dropped_events == 0);
    CHECK(ablation.catalog_size == catalog.size());
    CHECK(same_identity(ablation.identity, info.identity));
    const uint64_t seg_events = ablation.train.metrics.route_event_count +
                                ablation.validation.metrics.route_event_count +
                                ablation.holdout.metrics.route_event_count;
    CHECK(seg_events == ablation.total.metrics.route_event_count);
    CHECK(seg_events > 0);
    const uint64_t seg_rounds = ablation.train.metrics.round_count +
                                ablation.validation.metrics.round_count +
                                ablation.holdout.metrics.round_count;
    CHECK(seg_rounds == ablation.total.metrics.round_count);
    CHECK(ablation.train.metrics.route_event_count > 0);
    CHECK(ablation.validation.metrics.route_event_count > 0);
    CHECK(ablation.holdout.metrics.route_event_count > 0);
    CHECK(ablation.total.metrics.lookup_hits + ablation.total.metrics.lookup_misses ==
          ablation.total.metrics.route_event_count);
    uint64_t phase_rounds = 0;
    uint64_t phase_lookups = 0;
    for (const AblationPhaseMetrics& phase : ablation.total.phases) {
        phase_rounds += phase.round_count;
        phase_lookups += phase.lookup_hits + phase.lookup_misses;
    }
    CHECK(phase_rounds == ablation.total.metrics.round_count);
    CHECK(phase_lookups == ablation.total.metrics.route_event_count);

    AblationFitRequest fit_req;
    fit_req.replay = config;
    fit_req.objective = AblationSelectionObjective::minimize_source_load_bytes;
    fit_req.catalog = catalog;
    auto add_candidate = [&](const std::string& id, AblationPolicy policy) {
        AblationCandidateSpec candidate;
        candidate.candidate_id = id;
        candidate.policy.policy = policy;
        candidate.policy.capacity_bytes = 4096;
        fit_req.candidates.push_back(candidate);
    };
    add_candidate("no_cache", AblationPolicy::no_cache);
    add_candidate("lru", AblationPolicy::lru);
    add_candidate("lfu", AblationPolicy::lfu);
    add_candidate("heat_rounds", AblationPolicy::decayed_heat);
    fit_req.candidates.back().policy.ageing = AblationAgeingMode::rounds;
    fit_req.candidates.back().policy.round_fast_half_life = 4;
    fit_req.candidates.back().policy.round_slow_half_life = 16;
    fit_req.candidates.back().policy.rounds_fast_weight = 1.0;
    fit_req.candidates.back().policy.rounds_slow_weight = 0.5;

    AblationFitReport fit_a;
    AblationFitReport fit_b;
    REQUIRE(fit_placement_ablation(log, expected, fit_req, info.label, true, fit_a, err));
    REQUIRE(fit_placement_ablation(log, expected, fit_req, info.label, true, fit_b, err));
    CHECK(fit_a.synthetic_fixture);
    CHECK(fit_a.source_label == info.label);
    CHECK(fit_a.trace_complete);
    REQUIRE(fit_a.candidates.size() == 4);
    REQUIRE(fit_a.selected_candidate_index < fit_a.candidates.size());
    CHECK(fit_a.selected_candidate_id ==
          fit_a.candidates[fit_a.selected_candidate_index].candidate_id);
    const uint64_t selected_bytes =
        fit_a.candidates[fit_a.selected_candidate_index].report.train.metrics.source_load_bytes;
    for (const AblationFitCandidate& candidate : fit_a.candidates) {
        CHECK(candidate.report.synthetic_fixture);
        CHECK(candidate.report.source_label == info.label);
        CHECK(candidate.report.train.metrics.source_load_bytes >= selected_bytes);
    }
    const std::string json_a = render_placement_ablation_fit_json(fit_a);
    const std::string json_b = render_placement_ablation_fit_json(fit_b);
    CHECK(!json_a.empty());
    CHECK(json_a == json_b);
    CHECK(json_a.back() == '\n');
}

void test_validation_errors_reset_outputs() {
    struct InvalidCase {
        const char* name;
        Cbo07TraceFixtureSpec spec;
    };
    std::vector<InvalidCase> cases;
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.requests = 0;
        cases.push_back({"zero_requests", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.layers = 0;
        cases.push_back({"zero_layers", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.experts_per_layer = 0;
        cases.push_back({"zero_experts", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.regime = static_cast<CboConcurrencyRegime>(9);
        cases.push_back({"bad_regime", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.locality = static_cast<CboExpertLocality>(7);
        cases.push_back({"bad_locality", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.shape = static_cast<CboWorkloadShape>(7);
        cases.push_back({"bad_shape", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.timing = static_cast<CboTimingMode>(7);
        cases.push_back({"bad_timing", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.phase_mix = static_cast<CboPhaseMix>(7);
        cases.push_back({"bad_phase_mix", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.requests = std::numeric_limits<uint32_t>::max();
        spec.layers = std::numeric_limits<uint32_t>::max();
        cases.push_back({"size_overflow", spec});
    }
    {
        Cbo07TraceFixtureSpec spec = base_spec();
        spec.requests = std::numeric_limits<uint32_t>::max();
        spec.layers = 8;
        spec.experts_per_layer = 16;
        cases.push_back({"elapsed_overflow", spec});
    }
    for (const InvalidCase& invalid : cases) {
        TraceLog log;
        TraceRound dirty_round;
        dirty_round.request_seq = 42;
        dirty_round.round_id = 1;
        dirty_round.elapsed_ns = 5;
        log.rounds.push_back(dirty_round);
        TraceEvent dirty_event;
        dirty_event.request_seq = 42;
        dirty_event.round_id = 1;
        dirty_event.expert_id = 3;
        dirty_event.rows = 1;
        log.events.push_back(dirty_event);
        Cbo07TraceFixtureInfo info;
        info.label = "dirty";
        info.synthetic_fixture = false;
        info.concurrency_slots = 7;
        info.request_count = 99;
        info.identity.run_id = "dirty";
        std::string err = "stale";
        CHECK(!make_cbo07_trace_fixture(invalid.spec, log, info, err));
        CHECK(!err.empty());
        CHECK(log.rounds.empty());
        CHECK(log.events.empty());
        CHECK(log.dropped_events == 0);
        CHECK(info.label.empty());
        CHECK(info.synthetic_fixture);
        CHECK(info.concurrency_slots == 0);
        CHECK(info.request_count == 0);
        CHECK(info.layer_count == 0);
        CHECK(info.experts_per_layer == 0);
        CHECK(info.identity.run_id.empty());
        CHECK(cbo07_trace_fixture_label(invalid.spec).empty());
    }
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };
    const TestCase tests[] = {
        {"names_and_regimes", test_names_and_regimes},
        {"determinism_and_seed_sensitivity", test_determinism_and_seed_sensitivity},
        {"all_regimes_roundtrip_and_slots", test_all_regimes_roundtrip_and_slots},
        {"phase_mix", test_phase_mix},
        {"correlated_vs_disjoint", test_correlated_vs_disjoint},
        {"short_phases_and_write_switches", test_short_phases_and_write_switches},
        {"interleaved_agents", test_interleaved_agents},
        {"disjoint_pool_containment_and_capability",
         test_disjoint_pool_containment_and_capability},
        {"timing_pauses_vs_equalized", test_timing_pauses_vs_equalized},
        {"integration_ablation_fit", test_integration_ablation_fit},
        {"validation_errors_reset_outputs", test_validation_errors_reset_outputs},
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
        std::cout << "cbo07_trace_fixture_test: " << (sizeof(tests) / sizeof(tests[0]))
                  << "/" << (sizeof(tests) / sizeof(tests[0])) << " PASS\n";
    } else {
        std::cout << "cbo07_trace_fixture_test: FAIL (" << failed_groups << " groups)\n";
    }
    return failed_groups == 0 ? 0 : 1;
}
