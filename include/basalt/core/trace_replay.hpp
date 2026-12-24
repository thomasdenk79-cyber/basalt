// include/basalt/core/trace_replay.hpp - deterministic CBO-04 offline trace replay core.
//
// Partial CBO-04 CPU-only step: replays a validated cbo-trace-events-csv-v1 TraceLog in
// canonical chronological order, splits it into chronological train/validation/holdout
// segments at request boundaries (no future leakage), and computes deterministic
// trace-derived counters and ratios per segment. It is not a placement policy, cost
// estimator or hardware model: no throughput/TPS/critical-path prediction is claimed,
// and synthetic fixtures are dry-only, not recorded hardware.
//
// Scope gaps kept explicit: the v1 trace schema carries no emitted_tokens, wall_ns,
// active_slots/concurrency or per-request payload, so bytes-per-emitted-token and
// C1-C8 concurrency labels stay with the benchmark run_summary / a later schema
// revision; replay reports transfer_bytes_per_routed_row only.
#pragma once

#include "basalt/core/trace_event_codec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// Schema identifier for the deterministic JSON replay report.
const char* trace_replay_schema_version();

/// Caller-supplied chronological split percentages. All three must be > 0 and sum
/// to 100; the library supplies no defaults (spec §6.2 uses 60/20/20 as a study
/// configuration, not a frozen runtime threshold).
struct ReplaySplitPercent {
    /// §8.4 caller chronological train split percentage; unit percent; source: caller ReplaySplitPercent.train; trigger valid_config positivity and sum-100 check plus compute_split_counts; consumer: chronological train request count assignment; test exact_metrics_and_split, split_rules_and_rejections.
    uint32_t train = 0;
    /// §8.4 caller chronological validation split percentage; unit percent; source: caller ReplaySplitPercent.validation; trigger valid_config positivity and sum-100 check plus compute_split_counts; consumer: chronological validation request count assignment; test exact_metrics_and_split, split_rules_and_rejections.
    uint32_t validation = 0;
    /// §8.4 caller chronological holdout split percentage; unit percent; source: caller ReplaySplitPercent.holdout; trigger valid_config positivity and sum-100 check plus compute_split_counts; consumer: remaining holdout request count assignment; test exact_metrics_and_split, split_rules_and_rejections.
    uint32_t holdout = 0;
};

/// Explicit replay configuration; every bound is caller supplied and nonzero.
struct ReplayConfig {
    /// §8.4 caller chronological split percentages; unit ReplaySplitPercent struct; source: caller ReplayConfig.split; trigger valid_config and compute_split_counts; consumer: train/validation/holdout segment assignment; test exact_metrics_and_split, split_rules_and_rejections.
    ReplaySplitPercent split;
    /// §8.4 caller reproducibility seed echoed in report and used for generated fixtures; unit seed; source: caller ReplayConfig.seed; trigger replay_trace report echo and CLI fixture generation; consumer: report config rendering and synthetic fixture selection; test deterministic_seed_and_report, fixtures_roundtrip_and_locality.
    uint64_t seed = 0;
    /// §8.4 caller maximum trace rounds bound; unit rounds; source: caller ReplayConfig.max_rounds; trigger valid_config nonzero check and validate_trace size bound; consumer: fail-closed replay limit and report config echo; test rejects_noncanonical_and_invalid, exact_metrics_and_split.
    size_t max_rounds = 0;
    /// §8.4 caller maximum trace events bound; unit events; source: caller ReplayConfig.max_events; trigger valid_config nonzero check and validate_trace size bound; consumer: fail-closed replay limit and report config echo; test rejects_noncanonical_and_invalid, exact_metrics_and_split.
    size_t max_events = 0;
    /// §8.4 caller maximum syntactic token length; unit bytes; source: caller ReplayConfig.max_string_bytes; trigger valid_config nonzero check and safe_token validation of identity and source_label; consumer: replay identity and label length guard plus report config echo; test rejects_noncanonical_and_invalid, exact_metrics_and_split.
    size_t max_string_bytes = 0;
};

/// Deterministic trace-derived counters for one segment or the whole trace.
/// Every field is a pure count/sum over the segment's records; no hardware claim.
struct ReplayCounters {
    /// §8.4 distinct chronological request ordinals in segment; unit requests; source: request_order segment assignment and finish requests argument; trigger request boundary split and SegmentAccumulator.finish; consumer: split/no-future proof and report counters render; test exact_metrics_and_split, split_rules_and_rejections.
    uint64_t request_count = 0;
    /// §8.4 executed rounds in segment including empty rounds; unit rounds; source: log rounds iteration; trigger SegmentAccumulator.add_round; consumer: round presence denominators and report counters render; test exact_metrics_and_split.
    uint64_t round_count = 0;
    /// §8.4 selected expert route events in segment; unit events; source: log events iteration; trigger SegmentAccumulator.add_event; consumer: route and ratio denominators plus report counters render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t route_event_count = 0;
    /// §8.4 rounds with zero attached events; unit rounds; source: validated events_per_round; trigger SegmentAccumulator.add_round; consumer: round-presence diagnostics and report counters render; test exact_metrics_and_split.
    uint64_t empty_round_count = 0;
    /// §8.4 saturating sum of routed event rows; unit rows; source: TraceEvent.rows aggregate; trigger SegmentAccumulator.add_event sat_add; consumer: transfer_bytes_per_routed_row denominator and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t routed_rows_total = 0;
    /// §8.4 distinct layer/phase/expert keys in segment; unit keys; source: ExpertKey set in SegmentAccumulator; trigger SegmentAccumulator.add_event key insert and finish; consumer: repeat_route_event_count derivation and report counters render; test exact_metrics_and_split.
    uint64_t distinct_expert_phase_keys = 0;
    /// §8.4 route events beyond first sighting per expert phase key; unit events; source: route_event_count minus distinct_expert_phase_keys in finish; trigger SegmentAccumulator.finish; consumer: repeat_route_ratio numerator and report counters render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t repeat_route_event_count = 0;
    /// §8.4 distinct expert_id values in segment; unit experts; source: experts set in SegmentAccumulator; trigger SegmentAccumulator.add_event insert and finish; consumer: catalog coverage diagnostic and report counters render; test exact_metrics_and_split.
    uint64_t distinct_expert_ids = 0;
    /// §8.4 distinct layer_id values in segment; unit layers; source: layers set in SegmentAccumulator; trigger SegmentAccumulator.add_event insert and finish; consumer: layer coverage diagnostic and report counters render; test exact_metrics_and_split.
    uint64_t distinct_layers = 0;
    /// §8.4 rounds with absent elapsed_ns; unit rounds; source: TraceRound.elapsed_ns absence; trigger SegmentAccumulator.add_round; consumer: time completeness diagnostic and report counters render; test exact_metrics_and_split, unknown_vs_zero_elapsed.
    uint64_t unknown_elapsed_round_count = 0;
    /// §8.4 rounds with present elapsed_ns including zero; unit rounds; source: TraceRound.elapsed_ns presence; trigger SegmentAccumulator.add_round; consumer: elapsed span presence and report counters render; test exact_metrics_and_split, unknown_vs_zero_elapsed.
    uint64_t known_elapsed_round_count = 0;
    /// §8.4 max minus min known elapsed_ns in segment; unit ns; source: known TraceRound.elapsed_ns min/max in accumulator; trigger SegmentAccumulator.finish; consumer: time span context only not throughput and report counters render; test exact_metrics_and_split, unknown_vs_zero_elapsed, split_rules_and_rejections.
    uint64_t elapsed_span_ns = 0;
    /// §8.4 events with positive transfer_bytes; unit events; source: TraceEvent.transfer_bytes comparison; trigger SegmentAccumulator.add_event; consumer: transfer activity diagnostic and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t transfer_event_count = 0;
    /// §8.4 saturating sum of event transfer_bytes; unit bytes; source: TraceEvent.transfer_bytes aggregate; trigger SegmentAccumulator.add_event sat_add; consumer: transfer_bytes_per_routed_row numerator and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t transfer_bytes_total = 0;
    /// §8.4 saturating sum of event transfer_ns; unit ns; source: TraceEvent.transfer_ns aggregate; trigger SegmentAccumulator.add_event sat_add; consumer: recorded_event_ns_total aggregation and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t transfer_ns_total = 0;
    /// §8.4 saturating sum of event compute_ns; unit ns; source: TraceEvent.compute_ns aggregate; trigger SegmentAccumulator.add_event sat_add; consumer: recorded_event_ns_total aggregation and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t compute_ns_total = 0;
    /// §8.4 saturating sum of transfer and compute ns totals; unit ns; source: transfer_ns_total plus compute_ns_total in finish; trigger SegmentAccumulator.finish sat_add; consumer: recorded_event_ns_per_route numerator and report counters render; test exact_metrics_and_split, saturation_bounds.
    uint64_t recorded_event_ns_total = 0;
    /// §8.4 maximum attached events in one round; unit events; source: validated events_per_round; trigger SegmentAccumulator.add_round max update; consumer: boundedness diagnostic and report counters render; test exact_metrics_and_split.
    uint64_t max_events_per_round = 0;
    /// §8.4 maximum rounds observed in one request; unit rounds; source: rounds_per_request map in replay_trace; trigger replay_trace add_round max update; consumer: per-request shape diagnostic and report counters render; test exact_metrics_and_split.
    uint64_t max_rounds_per_request = 0;
    /// §8.4 trace header dropped_events assigned to total segment only; unit events; source: log.dropped_events; trigger replay_trace after segment finish; consumer: completeness caveat and report counters render; test exact_metrics_and_split, deterministic_seed_and_report.
    uint64_t dropped_events = 0;
};

/// Per-phase breakdown, indexed by ExpertPhase enum value (prefill, decode, verify, draft).
struct ReplayPhaseCounters {
    /// §8.4 rounds for this phase slice; unit rounds; source: SegmentAccumulator.add_round phase index; trigger SegmentAccumulator.add_round; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t round_count = 0;
    /// §8.4 route events for this phase slice; unit events; source: SegmentAccumulator.add_event phase index; trigger SegmentAccumulator.add_event; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t route_event_count = 0;
    /// §8.4 saturating phase routed rows sum; unit rows; source: TraceEvent.rows per phase; trigger SegmentAccumulator.add_event sat_add; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split.
    uint64_t routed_rows_total = 0;
    /// §8.4 saturating phase transfer bytes sum; unit bytes; source: TraceEvent.transfer_bytes per phase; trigger SegmentAccumulator.add_event sat_add; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split.
    uint64_t transfer_bytes_total = 0;
    /// §8.4 saturating phase transfer_ns sum; unit ns; source: TraceEvent.transfer_ns per phase; trigger SegmentAccumulator.add_event sat_add; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split.
    uint64_t transfer_ns_total = 0;
    /// §8.4 saturating phase compute_ns sum; unit ns; source: TraceEvent.compute_ns per phase; trigger SegmentAccumulator.add_event sat_add; consumer: per-phase rollup and append_phase render; test exact_metrics_and_split.
    uint64_t compute_ns_total = 0;
};

/// Per-tier breakdown, indexed by TraceTier enum value (gpu_local, peer, host_pinned,
/// host_pageable, cpu).
struct ReplayTierCounters {
    /// §8.4 route events for this tier slice; unit events; source: SegmentAccumulator.add_event tier index; trigger SegmentAccumulator.add_event; consumer: per-tier rollup and append_tier render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t route_event_count = 0;
    /// §8.4 saturating tier routed rows sum; unit rows; source: TraceEvent.rows per tier; trigger SegmentAccumulator.add_event sat_add; consumer: per-tier rollup and append_tier render; test exact_metrics_and_split.
    uint64_t routed_rows_total = 0;
    /// §8.4 saturating tier transfer bytes sum; unit bytes; source: TraceEvent.transfer_bytes per tier; trigger SegmentAccumulator.add_event sat_add; consumer: per-tier rollup and append_tier render; test exact_metrics_and_split.
    uint64_t transfer_bytes_total = 0;
    /// §8.4 saturating tier transfer_ns sum; unit ns; source: TraceEvent.transfer_ns per tier; trigger SegmentAccumulator.add_event sat_add; consumer: per-tier rollup and append_tier render; test exact_metrics_and_split.
    uint64_t transfer_ns_total = 0;
    /// §8.4 saturating tier compute_ns sum; unit ns; source: TraceEvent.compute_ns per tier; trigger SegmentAccumulator.add_event sat_add; consumer: per-tier rollup and append_tier render; test exact_metrics_and_split.
    uint64_t compute_ns_total = 0;
};

/// Trace-derived counters and ratios for one chronological segment or the total.
struct ReplaySegmentMetrics {
    /// §8.4 aggregate scalar counters for this segment; unit ReplayCounters struct; source: SegmentAccumulator.metrics.counters; trigger add_round add_event and finish; consumer: segment report counters and append_segment render; test exact_metrics_and_split, split_rules_and_rejections.
    ReplayCounters counters;
    /// §8.4 per-phase counters indexed by ExpertPhase value; unit array of four ReplayPhaseCounters; source: SegmentAccumulator.add_round and add_event phase index; trigger add_round and add_event phase accumulation; consumer: phase breakdown render in append_segment; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    std::array<ReplayPhaseCounters, 4> phases{};
    /// §8.4 per-tier counters indexed by TraceTier value; unit array of five ReplayTierCounters; source: SegmentAccumulator.add_event tier index; trigger add_event tier accumulation; consumer: tier breakdown render in append_segment; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    std::array<ReplayTierCounters, 5> tiers{};
    /// §8.4 gpu_local route events divided by route events or zero; unit ratio; source: gpu_local tier route_event_count and route_event_count; trigger SegmentAccumulator.finish; consumer: observed residency ratio report and append_segment render; test exact_metrics_and_split, saturation_bounds.
    double local_route_ratio = 0;
    /// §8.4 repeat route events divided by route events or zero; unit ratio; source: repeat_route_event_count and route_event_count; trigger SegmentAccumulator.finish; consumer: locality signal report and append_segment render; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    double repeat_route_ratio = 0;
    /// §8.4 transfer bytes divided by routed rows or zero; unit bytes/row; source: transfer_bytes_total and routed_rows_total; trigger SegmentAccumulator.finish; consumer: byte cost per routed row report and append_segment render; test exact_metrics_and_split, saturation_bounds.
    double transfer_bytes_per_routed_row = 0;
    /// §8.4 recorded event ns divided by route events or zero; unit ns/event; source: recorded_event_ns_total and route_event_count; trigger SegmentAccumulator.finish; consumer: recorded sample average report and append_segment render; test exact_metrics_and_split, saturation_bounds.
    double recorded_event_ns_per_route = 0;
};

/// Complete deterministic replay report.
struct ReplayReport {
    /// §8.4 trace identity copied from expected TraceExpectation; unit TraceIdentity struct; source: expected.identity; trigger successful replay_trace assignment after validation; consumer: canonical JSON identity render and report identity output; test exact_metrics_and_split, rejects_noncanonical_and_invalid.
    TraceIdentity identity;
    /// §8.4 expected stats epoch copied into report; unit epoch counter; source: expected.stats_epoch; trigger successful replay_trace assignment after validation; consumer: canonical JSON stats_epoch render and report epoch output; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t stats_epoch = 0;
    /// §8.4 expected placement generation copied into report; unit generation counter; source: expected.placement_generation; trigger successful replay_trace assignment after validation; consumer: canonical JSON placement_generation render and report generation output; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    uint64_t placement_generation = 0;
    /// §8.4 validated caller source label echoed into report; unit safe token string; source: caller replay_trace source_label; trigger safe_token validation and successful assignment; consumer: canonical JSON source render and report source_label output; test exact_metrics_and_split, rejects_noncanonical_and_invalid, fixtures_roundtrip_and_locality.
    std::string source_label;
    /// §8.4 caller flag marking synthetic dry fixture; unit boolean flag; source: caller replay_trace synthetic_fixture; trigger successful replay_trace assignment; consumer: canonical JSON synthetic_fixture render and report provenance output; test exact_metrics_and_split, fixtures_roundtrip_and_locality.
    bool synthetic_fixture = false;
    /// §8.4 replay configuration copied into report; unit ReplayConfig struct; source: caller ReplayConfig config; trigger successful replay_trace assignment; consumer: canonical JSON config echo render; test exact_metrics_and_split, deterministic_seed_and_report.
    ReplayConfig config;
    /// §8.4 chronological train segment metrics result; unit ReplaySegmentMetrics struct; source: train_acc.metrics finished over train requests; trigger replay_trace per-round segment dispatch and finish; consumer: canonical JSON segments.train render and report train metrics output; test exact_metrics_and_split, split_rules_and_rejections.
    ReplaySegmentMetrics train;
    /// §8.4 chronological validation segment metrics result; unit ReplaySegmentMetrics struct; source: validation_acc.metrics finished over validation requests; trigger replay_trace per-round segment dispatch and finish; consumer: canonical JSON segments.validation render and report validation metrics output; test exact_metrics_and_split, split_rules_and_rejections.
    ReplaySegmentMetrics validation;
    /// §8.4 chronological holdout segment metrics result; unit ReplaySegmentMetrics struct; source: holdout_acc.metrics finished over holdout requests; trigger replay_trace per-round segment dispatch and finish; consumer: canonical JSON segments.holdout render and report holdout metrics output; test exact_metrics_and_split, split_rules_and_rejections.
    ReplaySegmentMetrics holdout;
    /// §8.4 whole-trace segment metrics result; unit ReplaySegmentMetrics struct; source: total_acc.metrics finished over all requests; trigger replay_trace total accumulation and finish; consumer: canonical JSON segments.total render and report total metrics output; test exact_metrics_and_split, saturation_bounds.
    ReplaySegmentMetrics total;
};

/// Replay a canonical TraceLog (as returned by import_trace_events_csv or the
/// synthetic fixture generator). Validates canonical order/bounds/consistency
/// fail-closed, splits chronologically at request boundaries with a deterministic
/// largest-remainder-free integer rule, and fills `out`.
bool replay_trace(const TraceLog& log, const TraceExpectation& expected, const ReplayConfig& config,
                  const std::string& source_label, bool synthetic_fixture, ReplayReport& out,
                  std::string& err);

/// Render the report as deterministic canonical JSON (fixed key order, canonical
/// numeric formatting, trailing newline). Same report always yields the same bytes.
std::string render_trace_replay_report_json(const ReplayReport& report);

}  // namespace basalt::core
