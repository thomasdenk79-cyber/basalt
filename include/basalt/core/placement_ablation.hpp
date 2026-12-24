// include/basalt/core/placement_ablation.hpp - deterministic CBO-07 offline trace replay ablations.
//
// Partial CBO-07 CPU-only step: causal online residency-cache replay over a validated
// CBO-04 TraceLog for the basic placement ablations (no cache, static profile, LRU,
// LFU and caller-parameterised decayed heat). It reuses the CBO-04 chronological
// request-boundary split and reports per-segment/per-phase lookup, unique-load,
// byte-hit, source-byte and migration counters.
//
// This is an offline synthetic/dry replay engine only: it is not the runtime planner
// (CBO-06), estimator (CBO-05), executor (CBO-09), a hardware model or a throughput/
// TPS claim. No residency state is shared with ExpertTier/PeerExperts/ExpertCache,
// no runtime hook or allocation is added, and every policy parameter is supplied by
// the caller (no hidden defaults, thresholds, windows or half-lives). Parameters are
// fitted/selected by the caller on the train segment and validated untouched on the
// chronological validation/holdout segments.
//
// Decision causality: each route event is classified against resident state before
// that event may be admitted; heat/recency/frequency updates only use rounds already
// observed (including the current request), never future requests. Cache residency
// carries chronologically across train/validation/holdout like an online deployment,
// while split metrics stay separated by request.
#pragma once

#include "basalt/core/trace_event_codec.hpp"
#include "basalt/core/trace_replay.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic ablation report renderer.
const char* placement_ablation_schema_version();

/// Basic causal cache ablation policies from spec §6.2/§8.1. This partial step
/// implements only the simple residency ablations; link-cost/overlap/migration
/// planner gates and Belady offline diagnostics remain later work.
enum class AblationPolicy : uint8_t {
    /// Baseline with no residency: every route event is a miss and sources its bytes.
    no_cache,
    /// Fixed caller profile: top static_priority catalog rows that fit capacity are
    /// lazily admitted on first use and never evicted; other rows bypass the cache.
    static_profile,
    /// Least-recently-used eviction by monotonic route-event access sequence.
    lru,
    /// Least-frequently-used eviction by observed route-event count, LRU tie-break.
    lfu,
    /// Caller-parameterised fast/slow time- and/or round-decayed row heat score.
    decayed_heat,
};

/// Stable lowercase code for report/CLI output.
const char* ablation_policy_code(AblationPolicy policy);

/// Ageing clock mode for decayed_heat; no mode has a hidden half-life or window.
enum class AblationAgeingMode : uint8_t {
    /// Decay only by observed canonical rounds (works with unknown elapsed_ns).
    rounds,
    /// Decay only by monotonic round elapsed_ns (requires elapsed_ns every round).
    active_time,
    /// Decay by both round count and elapsed_ns (requires elapsed_ns every round).
    combined,
};

/// Stable lowercase code for report/CLI output.
const char* ablation_ageing_mode_code(AblationAgeingMode mode);

/// One expert catalog row. Keyed by (layer_id, expert_id); all fields are read-only
/// replay inputs. Unit/source/trigger/consumer notes:
/// - layer_id, expert_id: catalog key; unit IDs; trigger caller catalog; consumer:
///   event join and deterministic tie-break; test validation_errors/static_profile_exact.
/// - alloc_bytes: physical/cache bytes charged per resident expert; unit bytes;
///   trigger caller catalog/allocator; consumer: capacity, byte-hit/source bytes and
///   eviction accounting; test byte_and_unique_hit_metrics/oversize_and_bypass.
/// - static_priority: static_profile ranking input; unit caller-defined priority;
///   trigger caller profile; consumer: static eligibility set; test static_profile_exact.
///   Must be finite and >= 0; no meaning is inferred for other policies.
struct AblationExpertSpec {
    /// §6.2 catalog layer key; unit layer ID; source: caller catalog row; trigger build_catalog duplicate-key check and event key join; consumer: ExpertKey catalog lookup and deterministic tie-break; test validation_errors, static_profile_exact, lru_exact.
    uint32_t layer_id = 0;
    /// §6.2 catalog expert key; unit expert ID; source: caller catalog row; trigger build_catalog duplicate-key check and event key join; consumer: ExpertKey catalog lookup and deterministic tie-break; test validation_errors, static_profile_exact, lru_exact.
    uint32_t expert_id = 0;
    /// §6.2 resident expert bytes charged to capacity; unit bytes; source: caller catalog row; trigger build_catalog positive check and resident accounting; consumer: capacity guard and admission eviction and byte-hit accounting; test validation_errors, byte_and_unique_hit_metrics, oversize_and_bypass, lru_exact.
    uint64_t alloc_bytes = 0;
    /// §6.2 static profile ranking priority; unit caller-defined priority; source: caller catalog profile; trigger build_catalog finite nonnegative check and choose_static_eligible sort; consumer: static_profile eligibility selection; test validation_errors, static_profile_exact.
    double static_priority = 0.0;
};

/// Caller-supplied ablation parameters. Every value is mandatory; no defaults,
/// half-lives, weights or thresholds are hidden in the implementation.
struct AblationPolicyConfig {
    /// §6.2 selected ablation policy; unit enum; source: caller and replay fit config; trigger validate_policy_config valid_policy check and replay branch; consumer: cache policy branch; test validation_errors, no_cache_baseline, lru_exact, lfu_exact_and_lru_difference, static_profile_exact, decayed_heat_modes.
    AblationPolicy policy = AblationPolicy::no_cache;
    /// §6.2 total resident capacity pool; unit bytes; source: caller and replay fit config; trigger validate_policy_config positive check and resident accounting; consumer: admission and eviction guard and static eligibility; test validation_errors, lru_exact, static_profile_exact, oversize_and_bypass.
    uint64_t capacity_bytes = 0;

    /// §6.2 decayed heat ageing clock mode; unit enum; source: caller and replay fit config; trigger validate_policy_config valid_ageing check and heat clock selection; consumer: which heat clocks advance; test validation_errors, decayed_heat_modes.
    AblationAgeingMode ageing = AblationAgeingMode::rounds;
    /// §6.2 fast time heat half-life; unit ns; source: caller and replay fit config; trigger validate_policy_config active_time and combined positive check and time decay; consumer: heat_time_fast decay factor; test validation_errors, decayed_heat_modes.
    uint64_t time_fast_half_life_ns = 0;
    /// §6.2 slow time heat half-life; unit ns; source: caller and replay fit config; trigger validate_policy_config active_time and combined positive check and time decay; consumer: heat_time_slow decay factor; test validation_errors, decayed_heat_modes.
    uint64_t time_slow_half_life_ns = 0;
    /// §6.2 fast round heat half-life; unit rounds; source: caller and replay fit config; trigger validate_policy_config rounds and combined positive check and round decay; consumer: heat_rounds_fast decay factor; test validation_errors, decayed_heat_modes.
    uint64_t round_fast_half_life = 0;
    /// §6.2 slow round heat half-life; unit rounds; source: caller and replay fit config; trigger validate_policy_config rounds and combined positive check and round decay; consumer: heat_rounds_slow decay factor; test validation_errors, decayed_heat_modes.
    uint64_t round_slow_half_life = 0;
    /// §6.2 fast time heat weight; unit unitless; source: caller and replay fit config; trigger validate_policy_config finite nonnegative and zero-for-rounds check and decayed_heat_score sum; consumer: decayed heat score time-fast term; test validation_errors, decayed_heat_modes.
    double time_fast_weight = 0.0;
    /// §6.2 slow time heat weight; unit unitless; source: caller and replay fit config; trigger validate_policy_config finite nonnegative and zero-for-rounds check and decayed_heat_score sum; consumer: decayed heat score time-slow term; test validation_errors, decayed_heat_modes.
    double time_slow_weight = 0.0;
    /// §6.2 fast round heat weight; unit unitless; source: caller and replay fit config; trigger validate_policy_config finite nonnegative and zero-for-active-time check and decayed_heat_score sum; consumer: decayed heat score round-fast term; test validation_errors, decayed_heat_modes.
    double rounds_fast_weight = 0.0;
    /// §6.2 slow round heat weight; unit unitless; source: caller and replay fit config; trigger validate_policy_config finite nonnegative and zero-for-active-time check and decayed_heat_score sum; consumer: decayed heat score round-slow term; test validation_errors, decayed_heat_modes.
    double rounds_slow_weight = 0.0;
};

/// Complete ablation replay request. The ReplayConfig reuses the CBO-04 chronological
/// split/bounds/seed rules (including max_string_bytes validation of identity).
struct AblationReplayRequest {
    /// §6.2 CBO-04 replay split seed and bounds config; unit config struct; source: caller request; trigger replay_trace validation and report replay_config copy; consumer: chronological segment split and identity bounds; test validation_errors, chronological_segments_no_future_leakage, synthetic_fixtures_and_determinism.
    ReplayConfig replay;
    /// §6.2 ablation policy and heat configuration; unit config struct; source: caller request config; trigger validate_policy_config and report policy copy; consumer: ablation policy branch and eviction config; test validation_errors, no_cache_baseline, decayed_heat_modes.
    AblationPolicyConfig policy;
    /// §6.2 expert catalog rows; unit structs; source: caller request catalog; trigger build_catalog validation and indexing and event membership check; consumer: runtime expert specs and static eligibility; test validation_errors, static_profile_exact, lru_exact.
    std::vector<AblationExpertSpec> catalog;
};

/// Deterministic per-segment/per-phase ablation counters. All values are pure replay
/// measurements over synthetic or offline trace inputs; none is a hardware claim.
struct AblationPhaseMetrics {
    /// §6.2 rounds observed in phase; unit rounds; source: Accumulator add_round; trigger replay round loop per phase index; consumer: per-phase round breakdown; test no_cache_baseline, empty_rounds_and_zero_events, synthetic_fixtures_and_determinism.
    uint64_t round_count = 0;
    /// §6.2 resident hit events in phase; unit events; source: Accumulator add_event hit; trigger replay event loop per phase index; consumer: per-phase lookup hit breakdown; test lru_exact, byte_and_unique_hit_metrics.
    uint64_t lookup_hits = 0;
    /// §6.2 non-resident miss events in phase; unit events; source: Accumulator add_event miss; trigger replay event loop per phase index; consumer: per-phase source load breakdown; test no_cache_baseline, lru_exact.
    uint64_t lookup_misses = 0;
    /// §6.2 miss alloc bytes sourced in phase; unit bytes; source: Accumulator add_event miss saturating add; trigger replay event loop per phase index; consumer: per-phase source traffic breakdown; test no_cache_baseline, byte_and_unique_hit_metrics.
    uint64_t source_load_bytes = 0;
    /// §6.2 hit alloc bytes accessed in phase; unit bytes; source: Accumulator add_event hit saturating add; trigger replay event loop per phase index; consumer: per-phase byte-hit breakdown; test lru_exact, byte_and_unique_hit_metrics.
    uint64_t hit_access_bytes = 0;
    /// §6.2 cache admissions in phase; unit admissions; source: Accumulator add_event admitted; trigger replay event loop per phase index; consumer: per-phase migration count breakdown; test lru_exact, lfu_exact_and_lru_difference.
    uint64_t admission_count = 0;
    /// §6.2 resident evictions in phase; unit evictions; source: Accumulator add_event evictions; trigger replay event loop per phase index; consumer: per-phase churn breakdown; test lru_exact, lfu_exact_and_lru_difference.
    uint64_t eviction_count = 0;
};

/// Deterministic per-segment ablation metrics. Fields and exact definitions:
/// - round_count: canonical rounds in segment; unit rounds; consumer: completeness;
///   test empty_rounds_and_zero_events.
/// - route_event_count: selected-expert route events in segment; unit events;
///   consumer: lookup-hit denominator; test no_cache_baseline/exact tests.
/// - lookup_hits/lookup_misses: event classified resident/non-resident before any
///   admission of that event; unit events; consumer: lookup-hit ratio/migration
///   ablation; test lru_exact/lfu_exact.
/// - unique_load_hit_count: distinct (layer,expert) keys whose first access in this
///   segment already hit; unit experts; consumer: unique-load-hit ratio (cold/warm);
///   test byte_and_unique_hit_metrics.
/// - distinct_experts_accessed: distinct (layer,expert) keys accessed in segment;
///   unit experts; consumer: unique-load-hit denominator and working-set size;
///   test byte_and_unique_hit_metrics.
/// - total_access_bytes: saturating sum of catalog alloc_bytes over events; unit
///   bytes; consumer: byte-hit denominator; test byte_and_unique_hit_metrics.
/// - hit_access_bytes: saturating sum of alloc_bytes over hit events; unit bytes;
///   consumer: byte-hit ratio; test byte_and_unique_hit_metrics.
/// - source_load_bytes: saturating sum of alloc_bytes over miss events (bytes that
///   would be sourced/fetched for this access); unit bytes; consumer: source traffic
///   comparison; test no_cache_baseline/oversize_and_bypass.
/// - admission_count/admission_bytes: misses admitted into the cache and their
///   alloc bytes; unit admissions/bytes; consumer: migration count/bytes; test
///   lru_exact/lfu_exact.
/// - eviction_count/eviction_bytes: resident victims removed to make room; unit
///   evictions/bytes; consumer: churn/migration reporting; test lru_exact/lfu_exact.
/// - bypass_count: misses not admitted (no_cache, static ineligible, oversized);
///   unit misses; consumer: bypass accounting; test no_cache_baseline/static_profile_exact.
/// - peak_resident_bytes: peak resident bytes during segment (starts from carried
///   resident state); unit bytes; consumer: capacity/memory report; test lru_exact.
/// - final_resident_bytes: resident bytes after the segment; unit bytes; consumer:
///   carried-state evidence; test chronological_segments_no_future_leakage.
/// - lookup_hit_ratio = lookup_hits / route_event_count (0 when no events).
/// - unique_load_hit_ratio = unique_load_hit_count / distinct_experts_accessed.
/// - byte_hit_ratio = hit_access_bytes / total_access_bytes (0 when no bytes).
struct AblationMetrics {
    /// §8.1 canonical rounds in segment; unit rounds; source: Accumulator add_round; trigger replay round loop per segment; consumer: segment completeness and per-phase sum; test empty_rounds_and_zero_events, synthetic_fixtures_and_determinism.
    uint64_t round_count = 0;
    /// §8.1 selected-expert route events in segment; unit events; source: Accumulator add_event; trigger replay event loop per segment; consumer: lookup hit ratio denominator; test no_cache_baseline, lru_exact, byte_and_unique_hit_metrics.
    uint64_t route_event_count = 0;
    /// §8.1 resident hit events before admission; unit events; source: Accumulator add_event hit; trigger replay event loop per segment; consumer: lookup_hit_ratio numerator; test lru_exact, lfu_exact_and_lru_difference, static_profile_exact.
    uint64_t lookup_hits = 0;
    /// §8.1 non-resident miss events before admission; unit events; source: Accumulator add_event miss; trigger replay event loop per segment; consumer: migration and source traffic accounting; test no_cache_baseline, lru_exact.
    uint64_t lookup_misses = 0;
    /// §8.1 first-segment-access keys already resident; unit experts; source: Accumulator add_event first hit; trigger replay event loop with seen key set; consumer: unique_load_hit_ratio numerator; test byte_and_unique_hit_metrics, lfu_exact_and_lru_difference.
    uint64_t unique_load_hit_count = 0;
    /// §8.1 distinct keys accessed in segment; unit experts; source: Accumulator add_event seen insert; trigger replay event loop per segment; consumer: unique_load_hit_ratio denominator and working set size; test no_cache_baseline, byte_and_unique_hit_metrics.
    uint64_t distinct_experts_accessed = 0;
    /// §8.1 saturating sum of access alloc bytes; unit bytes; source: Accumulator add_event saturating add; trigger replay event loop per segment; consumer: byte_hit_ratio denominator; test no_cache_baseline, byte_and_unique_hit_metrics.
    uint64_t total_access_bytes = 0;
    /// §8.1 saturating sum of hit alloc bytes; unit bytes; source: Accumulator add_event hit saturating add; trigger replay event loop per segment; consumer: byte_hit_ratio numerator; test lru_exact, byte_and_unique_hit_metrics.
    uint64_t hit_access_bytes = 0;
    /// §8.1 saturating sum of miss alloc bytes sourced; unit bytes; source: Accumulator add_event miss saturating add; trigger replay event loop per segment; consumer: source traffic comparison; test no_cache_baseline, oversize_and_bypass, byte_and_unique_hit_metrics.
    uint64_t source_load_bytes = 0;
    /// §8.1 cache admissions in segment; unit admissions; source: Accumulator add_event admitted; trigger replay event loop per segment; consumer: migration count accounting; test lru_exact, lfu_exact_and_lru_difference, static_profile_exact.
    uint64_t admission_count = 0;
    /// §8.1 alloc bytes admitted into cache in segment; unit bytes; source: Accumulator add_event admitted saturating add; trigger replay event loop per segment; consumer: migration byte accounting; test lru_exact, byte_and_unique_hit_metrics.
    uint64_t admission_bytes = 0;
    /// §8.1 resident victim evictions in segment; unit evictions; source: Accumulator add_event evictions; trigger replay event loop per segment; consumer: churn and migration reporting; test lru_exact, lfu_exact_and_lru_difference.
    uint64_t eviction_count = 0;
    /// §8.1 alloc bytes of evicted victims in segment; unit bytes; source: Accumulator add_event evict bytes saturating add; trigger replay event loop per segment; consumer: churn and migration byte reporting; test lru_exact, lfu_exact_and_lru_difference.
    uint64_t eviction_bytes = 0;
    /// §8.1 misses not admitted in segment; unit misses; source: Accumulator add_event bypass; trigger replay event loop per segment; consumer: bypass accounting for no_cache and static and oversize; test no_cache_baseline, static_profile_exact, oversize_and_bypass.
    uint64_t bypass_count = 0;
    /// §8.1 peak resident bytes observed in segment; unit bytes; source: Accumulator update_peak; trigger replay round and event resident accounting; consumer: capacity and memory report; test lru_exact, empty_rounds_and_zero_events.
    uint64_t peak_resident_bytes = 0;
    /// §8.1 resident bytes at segment end before next segment; unit bytes; source: replay segment close resident_bytes; trigger replay segment transition and final close; consumer: carried-state evidence; test lru_exact, chronological_segments_no_future_leakage.
    uint64_t final_resident_bytes = 0;
    /// §8.1 lookup hits over route events; unit ratio; source: Accumulator finish_ratios; trigger replay segment finalization; consumer: hit-rate report; test lru_exact, lfu_exact_and_lru_difference, empty_rounds_and_zero_events.
    double lookup_hit_ratio = 0.0;
    /// §8.1 unique load hits over distinct experts accessed; unit ratio; source: Accumulator finish_ratios; trigger replay segment finalization; consumer: cold and warm unique-load report; test byte_and_unique_hit_metrics, lfu_exact_and_lru_difference.
    double unique_load_hit_ratio = 0.0;
    /// §8.1 hit access bytes over total access bytes; unit ratio; source: Accumulator finish_ratios; trigger replay segment finalization; consumer: byte-hit report; test byte_and_unique_hit_metrics, no_cache_baseline.
    double byte_hit_ratio = 0.0;
};

/// Segment metrics plus per-phase breakdown indexed by ExpertPhase enum value
/// (prefill, decode, verify, draft). Phase rows are event counters only; ratios are
/// derived from the enclosing segment/total metrics.
struct AblationSegmentMetrics {
    /// §8.1 segment metric counters; unit struct; source: Accumulator metrics; trigger replay segment close; consumer: per-segment report row; test no_cache_baseline, lru_exact, chronological_segments_no_future_leakage.
    AblationMetrics metrics;
    /// §8.1 per-phase counters indexed by ExpertPhase; unit struct array; source: Accumulator phase rows; trigger replay round and event phase accumulation; consumer: per-phase breakdown report; test no_cache_baseline, synthetic_fixtures_and_determinism.
    std::array<AblationPhaseMetrics, 4> phases{};
};

/// Complete deterministic chronological ablation report.
struct AblationReplayReport {
    /// §8.1 copied trace identity; unit struct; source: TraceExpectation identity; trigger replay completion copy; consumer: report identity JSON and provenance; test validation_errors, canonical_json_stability, completeness_and_json_escaping.
    TraceIdentity identity;
    /// §8.1 copied stats epoch; unit epoch; source: TraceExpectation stats_epoch; trigger replay completion copy; consumer: report provenance JSON; test validation_errors, canonical_json_stability.
    uint64_t stats_epoch = 0;
    /// §8.1 copied placement generation; unit generation; source: TraceExpectation placement_generation; trigger replay completion copy; consumer: report provenance JSON; test validation_errors, canonical_json_stability.
    uint64_t placement_generation = 0;
    /// §8.1 caller source label; unit string; source: replay_placement_ablation source_label argument; trigger replay completion copy; consumer: report source JSON field; test synthetic_fixtures_and_determinism, canonical_json_stability, completeness_and_json_escaping.
    std::string source_label;
    /// §8.1 synthetic fixture flag; unit bool; source: replay_placement_ablation synthetic_fixture argument; trigger replay completion copy; consumer: report synthetic fixture JSON field; test synthetic_fixtures_and_determinism, canonical_json_stability, completeness_and_json_escaping.
    bool synthetic_fixture = false;
    /// §8.1 trace header dropped event count; unit events; source: TraceLog dropped_events; trigger replay completion copy; consumer: report completeness caveat JSON field; test completeness_and_json_escaping.
    uint64_t trace_dropped_events = 0;
    /// §8.1 derived completeness flag; unit bool; source: TraceLog dropped_events equals zero; trigger replay completion computation; consumer: report and CLI completeness caveat; test completeness_and_json_escaping.
    bool trace_complete = true;
    /// §8.1 copied CBO-04 replay config; unit config struct; source: AblationReplayRequest replay; trigger replay completion copy; consumer: report replay config JSON; test validation_errors, chronological_segments_no_future_leakage, canonical_json_stability.
    ReplayConfig replay_config;
    /// §8.1 copied ablation policy config; unit config struct; source: AblationReplayRequest policy; trigger replay completion copy; consumer: report policy JSON; test validation_errors, canonical_json_stability, decayed_heat_modes.
    AblationPolicyConfig policy;
    /// §8.1 deduplicated catalog row count; unit rows; source: build_catalog ordered catalog size; trigger replay completion assignment; consumer: report catalog size JSON; test validation_errors, canonical_json_stability.
    size_t catalog_size = 0;
    /// §8.1 train segment metrics; unit segment struct; source: Accumulator segment zero; trigger replay chronological train split accumulation; consumer: report train segment JSON; test no_cache_baseline, lru_exact, chronological_segments_no_future_leakage.
    AblationSegmentMetrics train;
    /// §8.1 validation segment metrics; unit segment struct; source: Accumulator segment one; trigger replay chronological validation split accumulation; consumer: report validation segment JSON; test lru_exact, lfu_exact_and_lru_difference, chronological_segments_no_future_leakage.
    AblationSegmentMetrics validation;
    /// §8.1 holdout segment metrics; unit segment struct; source: Accumulator segment two; trigger replay chronological holdout split accumulation; consumer: report holdout segment JSON; test lru_exact, lfu_exact_and_lru_difference, chronological_segments_no_future_leakage.
    AblationSegmentMetrics holdout;
    /// §8.1 all-segment total metrics; unit segment struct; source: Accumulator total; trigger replay accumulation over all rounds; consumer: report total segment JSON; test no_cache_baseline, canonical_json_stability, synthetic_fixtures_and_determinism.
    AblationSegmentMetrics total;
};

/// Validate config/catalog/trace and replay all policy events causally. Reuses
/// replay_trace for canonical trace/identity/split validation; additionally requires
/// every traced (layer, expert) to exist in the catalog, valid capacity/heat config
/// and, for active_time/combined decayed_heat, monotonic known elapsed_ns on every
/// round. Fails closed (false with err) and resets `out` to default on any error.
bool replay_placement_ablation(const TraceLog& log, const TraceExpectation& expected,
                               const AblationReplayRequest& request,
                               const std::string& source_label, bool synthetic_fixture,
                               AblationReplayReport& out, std::string& err);

/// Render the report as deterministic canonical JSON (fixed key order, canonical
/// numeric formatting, trailing newline). Same report always yields same bytes.
std::string render_placement_ablation_json(const AblationReplayReport& report);

}  // namespace basalt::core
