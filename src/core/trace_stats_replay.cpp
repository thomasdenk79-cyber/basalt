// src/core/trace_stats_replay.cpp - chronological CBO-04 trace to CBO-02 stats snapshots.
#include "basalt/core/trace_stats_replay.hpp"

#include <map>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-trace-stats-replay-v1";

struct ExpertKey {
    uint32_t layer = 0;
    uint32_t expert = 0;
    bool operator<(const ExpertKey& other) const {
        return layer < other.layer || (layer == other.layer && expert < other.expert);
    }
};

struct PhaseKey {
    uint32_t layer = 0;
    uint8_t phase = 0;
    bool operator<(const PhaseKey& other) const {
        return layer < other.layer || (layer == other.layer && phase < other.phase);
    }
};

bool valid_clock_mode(TraceStatsClockMode mode) {
    return mode == TraceStatsClockMode::none || mode == TraceStatsClockMode::elapsed_ns;
}

bool valid_heat(const ExpertHeatConfig& heat) {
    return heat.time_fast_half_life_ns != 0 && heat.time_slow_half_life_ns != 0 &&
           heat.round_fast_half_life != 0 && heat.round_slow_half_life != 0;
}

bool same_round(const TraceEvent& event, const TraceRound& round) {
    return event.request_seq == round.request_seq && event.layer_id == round.layer_id &&
           event.phase == round.phase && event.round_id == round.round_id;
}

bool build_catalog(const std::vector<TraceStatsExpertSpec>& input,
                   std::map<ExpertKey, uint64_t>& alloc_by_key, std::string& err) {
    alloc_by_key.clear();
    for (const TraceStatsExpertSpec& spec : input) {
        if (spec.alloc_bytes == 0) {
            err = "trace stats catalog alloc_bytes must be > 0";
            return false;
        }
        const ExpertKey key{spec.layer_id, spec.expert_id};
        if (!alloc_by_key.emplace(key, spec.alloc_bytes).second) {
            err = "trace stats catalog has duplicate (layer_id, expert_id)";
            return false;
        }
    }
    return true;
}

bool build_request_segments(const TraceLog& log, const ReplayReport& base,
                            std::map<uint64_t, uint8_t>& segment_of, std::string& err) {
    std::vector<uint64_t> order;
    for (const TraceRound& round : log.rounds) {
        if (order.empty() || order.back() != round.request_seq) {
            if (!order.empty() && round.request_seq < order.back()) {
                err = "trace stats requests are not chronologically ordered";
                return false;
            }
            order.push_back(round.request_seq);
        }
    }
    if (order.size() != base.total.counters.request_count) {
        err = "trace stats request order count mismatch";
        return false;
    }
    const size_t train_n = static_cast<size_t>(base.train.counters.request_count);
    const size_t val_n = static_cast<size_t>(base.validation.counters.request_count);
    const size_t holdout_n = static_cast<size_t>(base.holdout.counters.request_count);
    if (train_n == 0 || val_n == 0 || holdout_n == 0 ||
        train_n + val_n + holdout_n != order.size()) {
        err = "trace stats segment split counts are inconsistent";
        return false;
    }
    segment_of.clear();
    for (size_t i = 0; i < order.size(); ++i) {
        const uint8_t segment = i < train_n ? 0 : (i < train_n + val_n ? 1 : 2);
        segment_of.emplace(order[i], segment);
    }
    return true;
}

void sat_add(uint64_t& target, uint64_t value) {
    if (target > UINT64_MAX - value) {
        target = UINT64_MAX;
    } else {
        target += value;
    }
}

bool check_round_ids_and_clock(const TraceLog& log, TraceStatsClockMode clock_mode,
                               std::string& err) {
    std::map<PhaseKey, uint64_t> next_round_id;
    for (const TraceRound& round : log.rounds) {
        if (clock_mode == TraceStatsClockMode::elapsed_ns && !round.elapsed_ns) {
            err = "trace stats elapsed clock requires elapsed_ns on every round";
            return false;
        }
        const PhaseKey key{round.layer_id, static_cast<uint8_t>(round.phase)};
        auto found = next_round_id.find(key);
        const uint64_t expected = found == next_round_id.end() ? 1 : found->second;
        if (round.round_id != expected) {
            err = "trace stats requires contiguous per-layer/phase round_id starting at 1";
            return false;
        }
        if (expected == UINT64_MAX) {
            err = "trace stats round id overflow";
            return false;
        }
        next_round_id[key] = expected + 1;
    }
    return true;
}

// Collect one pass (segment_filter 0/1/2 for one split segment, -1 for total) with a
// fresh collector. Events are consumed in canonical round order; the cursor must
// cover every E record exactly once across the trace pass.
bool collect_pass(const TraceLog& log, const std::map<ExpertKey, uint64_t>& alloc_by_key,
                  const std::map<uint64_t, uint8_t>& segment_of,
                  const TraceStatsReplayRequest& request, int segment_filter,
                  TraceStatsSegment& out, std::string& err) {
    out = TraceStatsSegment{};
    uint64_t current_elapsed = 0;
    ExpertAllocBytes alloc = [&alloc_by_key](uint32_t layer, uint32_t expert) {
        const auto found = alloc_by_key.find(ExpertKey{layer, expert});
        return found == alloc_by_key.end() ? uint64_t{0} : found->second;
    };
    MonotonicClock clock;
    if (request.clock_mode == TraceStatsClockMode::elapsed_ns) {
        clock = [&current_elapsed]() { return current_elapsed; };
    }
    ExpertStatsCollector collector(request.heat, alloc, std::move(clock), request.capacity);

    size_t event_cursor = 0;
    for (const TraceRound& round : log.rounds) {
        const size_t begin = event_cursor;
        while (event_cursor < log.events.size() &&
               same_round(log.events[event_cursor], round)) {
            ++event_cursor;
        }
        if (segment_filter >= 0) {
            const auto found = segment_of.find(round.request_seq);
            if (found == segment_of.end()) {
                err = "trace stats round request has no segment assignment";
                return false;
            }
            if (static_cast<int>(found->second) != segment_filter) continue;
        }
        if (request.clock_mode == TraceStatsClockMode::elapsed_ns) {
            current_elapsed = *round.elapsed_ns;
        }
        if (!collector.observe_round(round.layer_id, round.phase)) {
            err = "trace stats observe_round rejected (capacity or overflow)";
            return false;
        }
        if (out.round_count == UINT64_MAX) {
            err = "trace stats round counter overflow";
            return false;
        }
        ++out.round_count;
        if (begin == event_cursor) {
            if (out.empty_round_count == UINT64_MAX) {
                err = "trace stats empty round counter overflow";
                return false;
            }
            ++out.empty_round_count;
        }
        for (size_t i = begin; i < event_cursor; ++i) {
            const TraceEvent& event = log.events[i];
            if (!collector.record_route(round.layer_id, event.expert_id, event.rows,
                                        round.phase)) {
                err = "trace stats record_route rejected (capacity or overflow)";
                return false;
            }
            if (out.route_event_count == UINT64_MAX) {
                err = "trace stats route event counter overflow";
                return false;
            }
            ++out.route_event_count;
            sat_add(out.routed_rows_total, event.rows);
        }
    }
    if (event_cursor != log.events.size()) {
        err = "trace stats event order/round linkage mismatch";
        return false;
    }
    StatsSnapshot snapshot = collector.snapshot();
    if (snapshot.overflow_count != 0) {
        err = "trace stats collector reported overflow";
        return false;
    }
    out.snapshot.generation = snapshot.generation;
    out.snapshot.epoch = snapshot.epoch;
    out.snapshot.overflow_count = snapshot.overflow_count;
    out.snapshot.experts = snapshot.experts;
    out.snapshot.rounds = snapshot.rounds;
    return true;
}

}  // namespace

const char* trace_stats_replay_schema_version() { return kSchema; }

const char* trace_stats_clock_mode_code(TraceStatsClockMode mode) {
    switch (mode) {
        case TraceStatsClockMode::none: return "none";
        case TraceStatsClockMode::elapsed_ns: return "elapsed_ns";
    }
    return "";
}

bool replay_trace_expert_stats(const TraceLog& log, const TraceExpectation& expected,
                               const TraceStatsReplayRequest& request,
                               const std::string& source_label, bool synthetic_fixture,
                               TraceStatsReplayReport& out, std::string& err) {
    out = TraceStatsReplayReport{};
    err.clear();
    if (!valid_clock_mode(request.clock_mode)) {
        err = "trace stats clock mode invalid";
        return false;
    }
    if (!valid_heat(request.heat)) {
        err = "trace stats heat half-lives must be nonzero";
        return false;
    }
    if (request.capacity == 0) {
        err = "trace stats capacity must be > 0";
        return false;
    }

    ReplayReport base;
    if (!replay_trace(log, expected, request.replay, source_label, synthetic_fixture, base,
                      err)) {
        return false;
    }

    std::map<ExpertKey, uint64_t> alloc_by_key;
    if (!build_catalog(request.catalog, alloc_by_key, err)) return false;
    for (const TraceEvent& event : log.events) {
        if (alloc_by_key.find(ExpertKey{event.layer_id, event.expert_id}) ==
            alloc_by_key.end()) {
            err = "trace stats event expert is missing from the catalog";
            return false;
        }
    }
    if (!check_round_ids_and_clock(log, request.clock_mode, err)) return false;

    std::map<uint64_t, uint8_t> segment_of;
    if (!build_request_segments(log, base, segment_of, err)) return false;

    TraceStatsSegment train;
    TraceStatsSegment validation;
    TraceStatsSegment holdout;
    TraceStatsSegment total;
    if (!collect_pass(log, alloc_by_key, segment_of, request, 0, train, err) ||
        !collect_pass(log, alloc_by_key, segment_of, request, 1, validation, err) ||
        !collect_pass(log, alloc_by_key, segment_of, request, 2, holdout, err) ||
        !collect_pass(log, alloc_by_key, segment_of, request, -1, total, err)) {
        out = TraceStatsReplayReport{};
        return false;
    }

    TraceStatsReplayReport report;
    report.identity = expected.identity;
    report.stats_epoch = expected.stats_epoch;
    report.placement_generation = expected.placement_generation;
    report.source_label = source_label;
    report.synthetic_fixture = synthetic_fixture;
    report.trace_dropped_events = log.dropped_events;
    report.trace_complete = log.dropped_events == 0;
    report.replay_config = request.replay;
    report.clock_mode = request.clock_mode;
    report.catalog_size = alloc_by_key.size();
    report.train = std::move(train);
    report.validation = std::move(validation);
    report.holdout = std::move(holdout);
    report.total = std::move(total);
    out = std::move(report);
    return true;
}

StatsSnapshot make_stats_snapshot(const TraceStatsSnapshot& snapshot) {
    return StatsSnapshot(snapshot.generation, snapshot.epoch, snapshot.overflow_count,
                         snapshot.experts, snapshot.rounds);
}

}  // namespace basalt::core
