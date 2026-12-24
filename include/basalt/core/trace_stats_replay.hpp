// include/basalt/core/trace_stats_replay.hpp - chronological CBO-04 trace -> CBO-02 ExpertStats snapshots.
//
// Partial CBO-07 offline replay-wiring step (CPU-only): feeds canonical
// cbo-trace-events-csv-v1 rounds and route events in trace order through the existing
// CBO-02 ExpertStatsCollector once per chronological split segment (train, validation,
// holdout and total) and exposes the resulting immutable stats snapshots plus the
// observed round/event counters. CBO-05 forecast_demand_from_stats/estimate_route_cost
// can then consume these observed segment statistics for estimator/planner replay.
//
// This adapter adds no placement policy, estimator/planner decision, runtime hook,
// residency map, hardware model or throughput/TPS claim. Every heat half-life,
// collector capacity, trace clock mode, catalog alloc_bytes and replay split/bound
// value is explicit caller input; no threshold, weight, half-life or capacity default
// is hidden here. Synthetic fixtures stay dry-only.
//
// Chronology and isolation: each of the four segment snapshots comes from its own
// fresh collector, so validation/holdout statistics never include train rows and no
// later segment can influence an earlier one. Within a segment the collector's
// per-(layer,phase) round ordinals count only that segment's observed rounds (a fresh
// collector starts at 1). Trace round_id values are required to be contiguous from 1
// per (layer,phase), so the trace round sequence is complete (no skipped/dropped
// rounds) and a segment's observed ordinals are deterministic; they may be lower than
// the raw trace round ids after a split boundary. Heat decay restarts at each segment
// boundary because the stats are segment statistics, not one cumulative run history.
// Additive collector counters (selected_rows_total, selected_rounds_total,
// compute_rows_total, sample_count) of the three segments therefore equal total;
// heat_* values do not add across segments when a decay clock advances.
#pragma once

#include "basalt/core/expert_stats.hpp"
#include "basalt/core/trace_replay.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this trace-to-stats replay adapter.
const char* trace_stats_replay_schema_version();

/// Clock source injected into the CBO-02 collector.
enum class TraceStatsClockMode : uint8_t {
    /// Empty clock: no elapsed_ns is read or stored in collector round rows; the four
    /// heat_* values accumulate on route and only the round-based fields decay, so
    /// callers must not weight time heat in this mode.
    none,
    /// Per-round trace elapsed_ns is injected; every trace round must carry a known
    /// elapsed_ns value (monotonic per layer/phase, validated by replay_trace).
    elapsed_ns,
};

/// Stable lowercase code for report/CLI output ("none", "elapsed_ns").
const char* trace_stats_clock_mode_code(TraceStatsClockMode mode);

/// One read-only catalog/allocator row for the collector snapshot callback. Unit:
/// layer/expert IDs and bytes; source: caller catalog/existing allocator; trigger:
/// request build; consumer: ExpertStats.alloc_bytes via the collector callback;
/// test exact_catalog_bytes. alloc_bytes must be > 0.
struct TraceStatsExpertSpec {
    /// §8.4 caller catalog layer id key; unit layer ID; source: caller TraceStatsExpertSpec layer_id; trigger catalog build and traced expert lookup; consumer: catalog key uniqueness and alloc byte callback lookup; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    uint32_t layer_id = 0;
    /// §8.4 caller catalog expert id key; unit expert ID; source: caller TraceStatsExpertSpec expert_id; trigger catalog build and traced expert lookup; consumer: catalog key uniqueness and alloc byte callback lookup; test test_exact_segment_and_decay, test_validation_and_failure_reset.
    uint32_t expert_id = 0;
    /// §8.4 caller catalog allocator bytes for one layer/expert key; unit bytes; source: caller TraceStatsExpertSpec alloc_bytes; trigger catalog build and ExpertAllocBytes callback; consumer: non-zero validation and ExpertStats alloc_bytes assignment; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    uint64_t alloc_bytes = 0;
};

/// Complete caller-supplied request. Every field is mandatory explicit input.
struct TraceStatsReplayRequest {
    /// §8.4 chronological split percentages, bounds, seed and token cap reused for trace validation and segment assignment; unit ReplayConfig provenance struct; source: caller TraceStatsReplayRequest replay; trigger replay_trace and request segment split; consumer: replay_trace validation and per-request segment assignment; test test_exact_segment_and_decay, test_validation_and_failure_reset.
    ReplayConfig replay;
    /// §8.4 four nonzero heat half-lives forwarded to the CBO-02 collector; unit ns/rounds; source: caller TraceStatsReplayRequest heat; trigger valid_heat and ExpertStatsCollector construction; consumer: collector lazy heat decay; test test_exact_segment_and_decay, test_elapsed_clock_and_disabled_clock, test_validation_and_failure_reset.
    ExpertHeatConfig heat{};
    /// §8.4 caller collector row capacity bound; unit rows; source: caller TraceStatsReplayRequest capacity; trigger capacity != 0 validation and ExpertStatsCollector construction; consumer: collector expert and round slot capacity guard; test test_validation_and_failure_reset, test_elapsed_clock_and_disabled_clock.
    size_t capacity = 0;
    /// §8.4 caller collector clock injection mode; unit enum; source: caller TraceStatsReplayRequest clock_mode; trigger valid_clock_mode and collect_pass clock setup; consumer: elapsed_ns round injection or disabled clock and round validation; test test_exact_segment_and_decay, test_elapsed_clock_and_disabled_clock, test_validation_and_failure_reset.
    TraceStatsClockMode clock_mode = TraceStatsClockMode::none;
    /// §8.4 caller catalog rows covering every traced layer/expert key; unit TraceStatsExpertSpec rows; source: caller TraceStatsReplayRequest catalog; trigger build_catalog and event catalog membership check; consumer: alloc byte callback and missing-expert validation; test test_exact_segment_and_decay, test_validation_and_failure_reset.
    std::vector<TraceStatsExpertSpec> catalog;
};

/// Plain immutable copy of the CBO-02 collector snapshot fields for one segment.
/// Unit/provenance of every row field is documented in expert_stats.hpp; this struct
/// only copies the collector snapshot without adding derived policy values.
struct TraceStatsSnapshot {
    /// §8.4 copied CBO-02 collector snapshot generation; unit generation counter; source: Collector StatsSnapshot generation; trigger collect_pass snapshot copy; consumer: snapshot provenance and make_stats_snapshot; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    uint64_t generation = 0;
    /// §8.4 copied CBO-02 collector snapshot reset epoch; unit epoch counter; source: Collector StatsSnapshot epoch; trigger collect_pass snapshot copy; consumer: snapshot provenance and make_stats_snapshot; test test_exact_segment_and_decay.
    uint64_t epoch = 0;
    /// §8.4 copied collector overflow warning count; unit events; source: Collector StatsSnapshot overflow_count; trigger collect_pass overflow rejection and snapshot copy; consumer: fail-closed overflow guard and snapshot provenance; test test_exact_segment_and_decay, test_overflow_fails_closed.
    uint64_t overflow_count = 0;
    /// §8.4 copied immutable expert stats rows keyed layer/expert/phase; unit ExpertStats rows; source: Collector StatsSnapshot experts; trigger collect_pass snapshot copy; consumer: CBO-05 forecast and estimator input plus make_stats_snapshot; test test_exact_segment_and_decay, test_forecast_integration, test_fixture_segments_match_replay.
    std::vector<ExpertStats> experts;
    /// §8.4 copied immutable shared round stats rows keyed layer/phase; unit ExpertRoundStats rows; source: Collector StatsSnapshot rounds; trigger collect_pass snapshot copy; consumer: observed-round denominator for CBO-05 and make_stats_snapshot; test test_exact_segment_and_decay, test_forecast_integration, test_fixture_segments_match_replay.
    std::vector<ExpertRoundStats> rounds;
};

/// Observed segment counters plus its collector snapshot. Counters mirror the
/// trace-derived definitions in trace_replay.hpp for the same segment (isolated).
struct TraceStatsSegment {
    /// §8.4 immutable segment collector snapshot copy; unit TraceStatsSnapshot struct; source: collect_pass fresh collector snapshot; trigger replay_trace_expert_stats segment pass; consumer: estimator and forecast input plus make_stats_snapshot; test test_exact_segment_and_decay, test_forecast_integration, test_fixture_segments_match_replay.
    TraceStatsSnapshot snapshot;
    /// §8.4 observed executed rounds in this segment including empty rounds; unit rounds; source: trace R records observed by collect_pass; trigger collect_pass observe_round counter increment; consumer: round denominator and additive segment cross-check; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    uint64_t round_count = 0;
    /// §8.4 observed rounds with no selected expert event; unit rounds; source: trace R records without paired E events; trigger collect_pass empty-round counter increment; consumer: empty-round caveat and additive segment cross-check; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    uint64_t empty_round_count = 0;
    /// §8.4 selected expert route events in this segment; unit events; source: trace E records observed by collect_pass; trigger collect_pass record_route counter increment; consumer: event-count cross-check and additive segment check; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    uint64_t route_event_count = 0;
    /// §8.4 saturating sum of assigned routed rows over segment events; unit rows; source: trace E rows summed by collect_pass; trigger collect_pass sat_add on routed rows; consumer: row-volume cross-check and additive segment check; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_overflow_fails_closed.
    uint64_t routed_rows_total = 0;
};

/// Complete deterministic adapter report. `total` is collected from a separate
/// fresh collector over every segment's rounds/events; `train`/`validation`/`holdout`
/// each use their own fresh collector over that segment only.
struct TraceStatsReplayReport {
    /// §8.4 validated trace identity echoed from expectation; unit TraceIdentity tokens; source: caller TraceExpectation identity echoed by replay_trace_expert_stats; trigger successful replay report build; consumer: report provenance and trace stats snapshot join; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    TraceIdentity identity;
    /// §8.4 expected stats epoch echoed from TraceExpectation; unit epoch counter; source: caller TraceExpectation stats_epoch; trigger successful replay report build; consumer: report provenance and stats snapshot join; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    uint64_t stats_epoch = 0;
    /// §8.4 expected placement generation echoed from TraceExpectation; unit generation counter; source: caller TraceExpectation placement_generation; trigger successful replay report build; consumer: report provenance and placement snapshot join; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    uint64_t placement_generation = 0;
    /// §8.4 safe caller label echoed from replay argument; unit token; source: caller source_label argument; trigger successful replay report build; consumer: report provenance; test test_exact_segment_and_decay.
    std::string source_label;
    /// §8.4 caller synthetic-fixture flag echoed from replay argument; unit bool; source: caller synthetic_fixture argument; trigger successful replay report build; consumer: report provenance and dry-only caveat; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    bool synthetic_fixture = false;
    /// §8.4 trace header dropped event count echoed from log; unit events; source: TraceLog dropped_events; trigger successful replay report build; consumer: completeness caveat in report; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    uint64_t trace_dropped_events = 0;
    /// §8.4 derived trace completeness flag (trace_dropped_events equals zero); unit bool; source: TraceLog dropped_events equality zero; trigger successful replay report build; consumer: report completeness caveat; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    bool trace_complete = true;
    /// §8.4 caller replay configuration echoed in report; unit ReplayConfig provenance struct; source: caller TraceStatsReplayRequest replay; trigger successful replay report build; consumer: result reproduction and provenance; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    ReplayConfig replay_config;
    /// §8.4 replay clock mode echoed from request; unit enum; source: caller TraceStatsReplayRequest clock_mode; trigger successful replay report build; consumer: result interpretation and elapsed clock caveat; test test_exact_segment_and_decay, test_elapsed_clock_and_disabled_clock.
    TraceStatsClockMode clock_mode = TraceStatsClockMode::none;
    /// §8.4 number of unique catalog keys supplied; unit rows; source: deduplicated caller request catalog map size; trigger successful replay report build; consumer: catalog provenance; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    size_t catalog_size = 0;
    /// §8.4 isolated chronological train segment snapshot and counters; unit TraceStatsSegment struct; source: collect_pass fresh collector over train requests; trigger replay_trace_expert_stats train pass; consumer: CBO-05 forecast and estimator input plus split accounting; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_forecast_integration.
    TraceStatsSegment train;
    /// §8.4 isolated chronological validation segment snapshot and counters; unit TraceStatsSegment struct; source: collect_pass fresh collector over validation requests; trigger replay_trace_expert_stats validation pass; consumer: CBO-05 forecast and estimator input plus split accounting; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    TraceStatsSegment validation;
    /// §8.4 isolated chronological holdout segment snapshot and counters; unit TraceStatsSegment struct; source: collect_pass fresh collector over holdout requests; trigger replay_trace_expert_stats holdout pass; consumer: CBO-05 forecast and estimator input plus split accounting; test test_exact_segment_and_decay, test_fixture_segments_match_replay.
    TraceStatsSegment holdout;
    /// §8.4 separate fresh-collector snapshot over all trace rounds and events; unit TraceStatsSegment struct; source: collect_pass fresh collector over full trace; trigger replay_trace_expert_stats total pass; consumer: full-trace forecast and estimator input plus additive segment cross-check; test test_exact_segment_and_decay, test_fixture_segments_match_replay, test_validation_and_failure_reset.
    TraceStatsSegment total;
};

/// Replay a canonical TraceLog through the CBO-02 ExpertStatsCollector per segment.
/// Calls replay_trace for canonical order/identity/split/bound/source-label validation
/// first, then requires a valid catalog (unique keys, alloc_bytes > 0, every traced
/// expert present), nonzero heat half-lives/capacity, contiguous per-(layer,phase)
/// round ids starting at 1 and known elapsed_ns on every round when clock_mode is
/// elapsed_ns. Fails closed (false with non-empty err and out reset to default) on any
/// invalid input, rejected observe_round/record_route (capacity/overflow) or collector
/// overflow_count != 0. Never mutates log/request; clears err on success.
bool replay_trace_expert_stats(const TraceLog& log, const TraceExpectation& expected,
                               const TraceStatsReplayRequest& request,
                               const std::string& source_label, bool synthetic_fixture,
                               TraceStatsReplayReport& out, std::string& err);

/// Copy an adapter snapshot back to the existing CBO-02 StatsSnapshot value type
/// (for stats_snapshot_codec export). Copies the immutable vectors; no state shared.
StatsSnapshot make_stats_snapshot(const TraceStatsSnapshot& snapshot);

}  // namespace basalt::core
