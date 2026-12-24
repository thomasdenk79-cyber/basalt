// include/basalt/core/trace_event_codec.hpp - bounded CBO-04 trace event stream import/export.
//
// Partial CBO-04 CPU-only step: strict, deterministic CSV trace import/export for anonymized
// expert routing rounds and events (spec §2/§6). No replay tool, runtime hook or placement
// decision is implemented here.
//
// Wire format cbo-trace-events-csv-v1: 12-field header
// schema,kind,round_count,event_count,stats_epoch,placement_generation,dropped_events,
// model_id,pack_sha256,engine_commit,topology_hash,run_id followed by canonical records:
//   R,seq,request_seq,layer_id,phase,round_id,elapsed_ns
//   E,seq,layer_id,phase,round_id,expert_id,rows,tier,transfer_bytes,transfer_ns,compute_ns
// Rows are ordered deterministically per request, then layer/phase/round, with R before
// its E rows and E sorted by expert_id. Only numeric/enum identifiers are stored; no
// prompt, token text or per-request payload exists in this schema. Identity token checks
// are syntactic like stats_snapshot_codec.hpp: callers must supply hashes, UUIDs or run
// ids, never host, user or path data. Missing elapsed_ns stays unknown ("unknown");
// measured zero remains an explicit 0. Import fails closed on stale/mismatched identity,
// epoch or generation, invalid ordering or round references, duplicate keys, non-canonical
// numbers, invalid enums and caller-supplied byte/row/string caps.
#pragma once

#include "basalt/core/expert_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {

/// Actual tier that serviced one traced expert route. No placement decision is derived here.
enum class TraceTier : uint8_t { gpu_local, peer, host_pinned, host_pageable, cpu };

/// Caller-supplied identity for every exported trace (spec §2). All fields are non-empty
/// safe tokens; no host/user/path data is accepted.
struct TraceIdentity {
    /// §8.4 caller model token bound to trace header; unit token ID; source: caller TraceIdentity model_id; trigger export header render and import header parse plus expected identity compare; consumer: safe_token validation, CSV header model_id and exact identity equality; test trace_roundtrip_canonical_and_empty_round, mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    std::string model_id;
    /// §8.4 caller pack hash token bound to trace header; unit hash token; source: caller TraceIdentity pack_sha256; trigger export header render and import header parse plus expected identity compare; consumer: safe_token validation, CSV header pack_sha256 and exact identity equality; test trace_roundtrip_canonical_and_empty_round, mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    std::string pack_sha256;
    /// §8.4 caller engine commit token bound to trace header; unit commit token; source: caller TraceIdentity engine_commit; trigger export header render and import header parse plus expected identity compare; consumer: safe_token validation, CSV header engine_commit and exact identity equality; test trace_roundtrip_canonical_and_empty_round, mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    std::string engine_commit;
    /// §8.4 caller topology hash token bound to trace header; unit hash token; source: caller TraceIdentity topology_hash; trigger export header render and import header parse plus expected identity compare; consumer: safe_token validation, CSV header topology_hash and exact identity equality; test trace_roundtrip_canonical_and_empty_round, mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    std::string topology_hash;
    /// §8.4 caller run id token bound to trace header; unit token ID; source: caller TraceIdentity run_id; trigger export header render and import header parse plus expected identity compare; consumer: safe_token validation, CSV header run_id and exact identity equality; test trace_roundtrip_canonical_and_empty_round, mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    std::string run_id;
};

/// Explicit bounds; no hidden retention defaults before measurement (spec §5/Pareto).
/// Every field must be > 0.
struct TraceCodecConfig {
    /// §8.4 caller byte cap for one trace CSV input or output; unit bytes; source: caller TraceCodecConfig max_bytes; trigger valid_config and export append_line and import split_lines byte cap checks; consumer: bounded export line and input byte guard; test caps_and_invalid_export, header_schema_and_structure_validation.
    size_t max_bytes = 0;
    /// §8.4 caller round plus event row cap; unit rows; source: caller TraceCodecConfig max_rows; trigger valid_config and export/import row cap checks; consumer: export rounds plus events cap and import record_lines cap; test caps_and_invalid_export.
    size_t max_rows = 0;
    /// §8.4 caller byte cap for identity tokens; unit bytes; source: caller TraceCodecConfig max_string_bytes; trigger valid_config and safe_token length check; consumer: identity token length bound on export and import; test caps_and_invalid_export, privacy_and_unsafe_tokens.
    size_t max_string_bytes = 0;
};

/// Import validation against the expected current run/model/topology/stats generation.
/// All fields are exact checks; no wildcard/empty bypass is accepted.
struct TraceExpectation {
    /// §8.4 caller expected identity for import validation; unit identity record; source: caller TraceExpectation identity; trigger import validation; consumer: valid_identity and exact five-token identity comparison against header; test mismatch_and_stale_validation, privacy_and_unsafe_tokens.
    TraceIdentity identity;
    /// §8.4 caller expected statistics epoch for import validation; unit epoch counter; source: caller TraceExpectation stats_epoch; trigger import header validation; consumer: header stats_epoch exact equality check; test mismatch_and_stale_validation, empty_trace_roundtrip_and_dropped_count.
    uint64_t stats_epoch = 0;
    /// §8.4 caller expected placement generation for import validation; unit generation counter; source: caller TraceExpectation placement_generation; trigger import header validation; consumer: header placement_generation exact equality check; test mismatch_and_stale_validation, empty_trace_roundtrip_and_dropped_count.
    uint64_t placement_generation = 0;
};

/// One observed executed round for a layer/phase (also recorded when it selected no expert).
struct TraceRound {
    /// §8.4 anonymized request ordinal rendered in R records and bound to events; unit request ordinal, >= 1; source: caller TraceRound request_seq; trigger export round validation/sort and import R positive parse plus monotonic check; consumer: canonical round sort key and TraceEvent request_seq binding; test trace_roundtrip_canonical_and_empty_round, strict_record_order_and_binding.
    uint64_t request_seq = 0;
    /// §8.4 traced layer ID rendered in R records and bound to events; unit layer ID; source: caller TraceRound layer_id; trigger export sort and import R canonical block-order check; consumer: per-layer and per-phase round ordering plus event round binding; test strict_record_order_and_binding, canonical_round_block_order_validation, trace_roundtrip_canonical_and_empty_round.
    uint32_t layer_id = 0;
    /// §8.4 expert phase rendered in R records and bound to events; unit enum; source: caller TraceRound phase; trigger export round validation and import phase_from check; consumer: canonical sort/block order and per-layer-phase monotonic timing plus event binding; test strict_numbers_enums_and_rows, strict_record_order_and_binding.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 per layer and phase round ordinal rendered in R records; unit round ordinal, >= 1; source: caller TraceRound round_id; trigger export strict-increase check and import positive parse plus strict-increase check; consumer: per-layer and per-phase round ordering plus event round binding; test strict_record_order_and_binding, trace_roundtrip_canonical_and_empty_round.
    uint64_t round_id = 0;
    /// §8.4 observed monotonic round time rendered in R records with unknown preserved; unit ns; source: caller TraceRound elapsed_ns observed monotonic run time; trigger export fmt_elapsed and import parse_elapsed; consumer: unknown-vs-zero preservation and per-layer-phase monotonic non-regression check; test elapsed_unknown_and_monotonic_validation, trace_roundtrip_canonical_and_empty_round.
    std::optional<uint64_t> elapsed_ns;
};

/// One selected expert route inside a traced round.
struct TraceEvent {
    /// §8.4 request ordinal bound to the matching round; unit request ordinal, >= 1; source: matching TraceRound request_seq; trigger export binding check and import populated from preceding R record; consumer: round/event request provenance binding; test strict_record_order_and_binding, trace_roundtrip_canonical_and_empty_round.
    uint64_t request_seq = 0;
    /// §8.4 traced layer ID rendered in E records and matched to round; unit layer ID; source: caller TraceEvent layer_id; trigger export round lookup and import E binding plus round match; consumer: round ownership check and E CSV record; test strict_record_order_and_binding, trace_roundtrip_canonical_and_empty_round.
    uint32_t layer_id = 0;
    /// §8.4 expert phase rendered in E records and matched to round; unit enum; source: caller TraceEvent phase; trigger export event validation and import phase_from plus round match; consumer: round ownership check and E CSV record; test strict_record_order_and_binding, strict_numbers_enums_and_rows.
    ExpertPhase phase = ExpertPhase::decode;
    /// §8.4 round ordinal rendered in E records and matched to round; unit round ordinal, >= 1; source: caller TraceEvent round_id; trigger export round lookup and import positive parse plus round match; consumer: round ownership check and E CSV record; test strict_record_order_and_binding, trace_roundtrip_canonical_and_empty_round.
    uint64_t round_id = 0;
    /// §8.4 routed expert ID rendered in E records and ordered per round; unit expert ID; source: caller TraceEvent expert_id; trigger export per-round sort and duplicate rejection plus import strict increase check; consumer: per-round expert ordering and duplicate guard; test strict_record_order_and_binding, trace_roundtrip_canonical_and_empty_round.
    uint32_t expert_id = 0;
    /// §8.4 assigned routed token rows rendered in E records with zero rejected; unit rows; source: caller TraceEvent rows assigned routed token rows; trigger export positive validation and import positive parse; consumer: E CSV record and zero-row rejection; test strict_numbers_enums_and_rows, trace_roundtrip_canonical_and_empty_round.
    uint64_t rows = 0;
    /// §8.4 actual servicing tier rendered in E records; unit enum; source: caller TraceEvent tier actual servicing tier; trigger export tier_name validation and import tier_from check; consumer: E CSV record tier and enum validity; test strict_numbers_enums_and_rows, trace_roundtrip_canonical_and_empty_round.
    TraceTier tier = TraceTier::gpu_local;
    /// §8.4 actual transfer payload bytes rendered in E records with zero valid; unit bytes; source: caller TraceEvent transfer_bytes actual transfer payload; trigger export fmt_uint and import parse_uint; consumer: E CSV record measured byte count including zero; test trace_roundtrip_canonical_and_empty_round, strict_numbers_enums_and_rows.
    uint64_t transfer_bytes = 0;
    /// §8.4 completed transfer duration rendered in E records with zero valid; unit ns; source: caller TraceEvent transfer_ns completed transfer duration; trigger export fmt_uint and import parse_uint; consumer: E CSV record transfer latency including zero; test trace_roundtrip_canonical_and_empty_round, strict_numbers_enums_and_rows.
    uint64_t transfer_ns = 0;
    /// §8.4 completed compute duration rendered in E records with zero valid; unit ns; source: caller TraceEvent compute_ns completed compute duration; trigger export fmt_uint and import parse_uint; consumer: E CSV record compute latency including zero; test trace_roundtrip_canonical_and_empty_round, strict_numbers_enums_and_rows.
    uint64_t compute_ns = 0;
};

/// Complete trace payload. Vectors need not be sorted on export: the exporter sorts
/// canonically and rejects duplicates/inconsistencies; import returns canonical order.
struct TraceLog {
    /// §8.4 executed round records exported as canonical R records; unit TraceRound records; source: caller TraceLog rounds; trigger export canonical sort/validation and import R row parse; consumer: exported R records and imported round list; test trace_roundtrip_canonical_and_empty_round, canonical_order_independent, empty_trace_roundtrip_and_dropped_count.
    std::vector<TraceRound> rounds;
    /// §8.4 selected expert route records exported as canonical E records; unit TraceEvent records; source: caller TraceLog events; trigger export per-round sort/binding and import E row parse; consumer: exported E records and imported event list; test trace_roundtrip_canonical_and_empty_round, canonical_order_independent, empty_trace_roundtrip_and_dropped_count.
    std::vector<TraceEvent> events;
    /// §8.4 events or rounds dropped by a caller cap before export; unit events; source: caller TraceLog dropped_events caller cap counter; trigger export header render and import header parse; consumer: CSV header dropped_events echo and roundtrip preservation; test empty_trace_roundtrip_and_dropped_count, trace_roundtrip_canonical_and_empty_round.
    uint64_t dropped_events = 0;
};

/// Schema identifier for the CSV trace envelope.
const char* trace_event_schema_version();

/// Export deterministic canonical rows with explicit byte/row/string limits.
bool export_trace_events_csv(const TraceLog& log, const TraceIdentity& identity,
                             uint64_t stats_epoch, uint64_t placement_generation,
                             const TraceCodecConfig& config, std::string& out, std::string& err);

/// Import and validate a trace against the expected identity/epoch/generation.
bool import_trace_events_csv(const std::string& text, const TraceExpectation& expected,
                             const TraceCodecConfig& config, TraceLog& out, std::string& err);

}  // namespace basalt::core
