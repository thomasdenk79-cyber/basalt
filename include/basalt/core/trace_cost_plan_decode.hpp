// include/basalt/core/trace_cost_plan_decode.hpp - bounded strict canonical
// decoder for the CBO-07 raw plan input `cbo-trace-cost-plan-replay-v1` JSON.
//
// Partial CBO-07 CPU-only reporting support: decodes exactly the bytes emitted by
// render_trace_cost_plan_replay_json back into a TraceCostPlanReplayReport. The
// codec is a pure offline I/O boundary for the reproducible raw-plan prediction
// CLI: it never re-runs semantic replay validation (the accepted prediction
// builder re-validates consumed fields), never adds report fields, thresholds or
// defaults and claims no hardware timing, throughput or runtime hook.
//
// Every limit is an explicit caller input (zero fails closed). Arrays keep every
// item up to max_array_items instead of the shared 64-item parser truncation, and
// strings are bounded in decoded bytes by max_string_bytes. On success the
// decoded report re-renders byte-for-byte to the exact input; any size cap,
// malformed JSON, wrong type, unknown/missing/duplicate key, non-canonical number
// or enum token, invalid string escape/UTF-8, depth overflow or re-render mismatch
// returns false with non-empty err and resets out to default.
#pragma once

#include "basalt/core/trace_cost_plan_replay.hpp"

#include <cstddef>
#include <string>

namespace basalt::core {

/// Explicit fail-closed decode bounds. All three fields are required (> 0).
struct TraceCostPlanDecodeLimits {
    /// §8.4 decode input byte bound; unit: bytes; source: caller explicit decode bound; trigger: BoundedJsonReader::parse rejects empty input or input size above max_bytes; consumer: input byte cap before JSON parsing; decision: fail-closed rejection with non-empty error and default-reset output; test: test_cap_and_structure_boundaries.
    size_t max_bytes = 0;
    /// §8.4 per-array JSON item cap; unit: JSON items; source: caller explicit decode bound; trigger: BoundedJsonReader::parse_array rejects an array with more than max_array_items items; consumer: item cap applied to every JSON array; decision: fail-closed rejection with non-empty error and default-reset output; test: test_cap_and_structure_boundaries, test_large_arrays_unicode_and_special_doubles.
    size_t max_array_items = 0;
    /// §8.4 decoded JSON string cap; unit: decoded UTF-8 bytes; source: caller explicit decode bound; trigger: BoundedJsonReader::parse_string rejects a decoded string larger than max_string_bytes; consumer: decoded byte cap for every JSON string value and object key; decision: fail-closed rejection with non-empty error and default-reset output; test: test_cap_and_structure_boundaries, test_large_arrays_unicode_and_special_doubles.
    size_t max_string_bytes = 0;
};

/// Decode one canonical `cbo-trace-cost-plan-replay-v1` JSON document. Returns
/// false with non-empty err and resets out to default on any failure. On success
/// out re-renders via render_trace_cost_plan_replay_json to the exact input bytes
/// and err is empty.
bool decode_trace_cost_plan_replay_report(const std::string& text,
                                          const TraceCostPlanDecodeLimits& limits,
                                          TraceCostPlanReplayReport& out,
                                          std::string& err);

}  // namespace basalt::core
