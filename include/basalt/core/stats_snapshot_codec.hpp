// include/basalt/core/stats_snapshot_codec.hpp - bounded CBO-04 snapshot import/export.
//
// Partial CBO-04 CPU-only step: strict, deterministic CSV snapshot import/export for the
// CBO-02 expert statistics and CBO-03 link/kernel statistics. No trace event stream, replay
// tool, runtime hook or placement decision is implemented here.
//
// Snapshot envelopes carry schema_version, model_id, pack_sha256, engine_commit,
// topology_hash, run_id, stats_epoch and placement_generation (spec §2). Import fails
// closed on stale/mismatched identity or epoch, unknown/changed schema, malformed or
// non-canonical numbers, unordered/duplicate keys, non-finite values, unsafe strings
// (path separators, user/host '@', whitespace/control characters, oversized tokens) and
// caller-supplied byte/row limits. Token checks are syntactic; callers must supply hashes,
// UUIDs or run ids, never host, user or path data. Missing measurements stay absent
// (unknown); measured zero remains an explicit 0; optional round elapsed_ns is exported as
// "unknown" or 0.
#pragma once

#include "basalt/core/expert_stats.hpp"
#include "basalt/core/system_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Caller-supplied identity for every exported snapshot/run (spec §2). All fields are
/// non-empty safe tokens; no host/user/path data is accepted.
struct SnapshotIdentity {
    /// §8.4 caller model token bound to snapshot headers and system kernel rows; unit token; source: caller SnapshotIdentity model_id; trigger export/import identity validation; consumer: safe-token validation, CSV header serialization, identity equality and kernel row model binding; test expert_roundtrip_zero_vs_unknown, system_roundtrip_and_unknown, mismatch_and_stale_validation.
    std::string model_id;
    /// §8.4 caller pack hash token bound to snapshot headers; unit token; source: caller SnapshotIdentity pack_sha256; trigger export/import identity validation; consumer: safe-token validation, CSV header serialization and identity equality; test expert_roundtrip_zero_vs_unknown, mismatch_and_stale_validation.
    std::string pack_sha256;
    /// §8.4 caller engine commit token bound to snapshot headers and system metadata; unit token; source: caller SnapshotIdentity engine_commit; trigger export/import identity validation; consumer: safe-token validation, CSV header serialization, identity equality, system snapshot metadata match and kernel row engine binding; test system_roundtrip_and_unknown, mismatch_and_stale_validation, caps_and_invalid_export.
    std::string engine_commit;
    /// §8.4 caller topology hash token bound to snapshot headers and system metadata; unit token; source: caller SnapshotIdentity topology_hash; trigger export/import identity validation; consumer: safe-token validation, CSV header serialization, identity equality, system snapshot metadata match, link and kernel row topology binding; test system_roundtrip_and_unknown, mismatch_and_stale_validation, strict_numbers_enums_and_consistency.
    std::string topology_hash;
    /// §8.4 caller run id token bound to snapshot headers; unit token; source: caller SnapshotIdentity run_id; trigger export/import identity validation; consumer: safe-token validation, CSV header serialization and identity equality; test privacy_identity_is_checked_on_import, mismatch_and_stale_validation.
    std::string run_id;
};

/// Explicit bounds; no hidden retention defaults before measurement (spec §5/Pareto).
/// Every field must be > 0.
struct SnapshotCodecConfig {
    /// §8.4 caller byte cap for one snapshot CSV input or output; unit bytes; source: caller SnapshotCodecConfig max_bytes; trigger export/import config validation; consumer: split_lines input cap and append_line total/line output cap; test caps_and_invalid_export, schema_and_structure_validation.
    size_t max_bytes = 0;
    /// §8.4 caller row cap for one snapshot CSV export/import; unit rows; source: caller SnapshotCodecConfig max_rows; trigger export/import config and header validation; consumer: header row_count bound and export row count cap; test caps_and_invalid_export.
    size_t max_rows = 0;
    /// §8.4 caller byte cap for identity and metadata tokens; unit bytes; source: caller SnapshotCodecConfig max_string_bytes; trigger export/import token validation; consumer: safe_token length bound for identity and row metadata; test privacy_and_unsafe_tokens, caps_and_invalid_export.
    size_t max_string_bytes = 0;
};

/// Import validation against the expected current run/model/topology/stats generation.
/// All fields are exact checks; no wildcard/empty bypass is accepted.
struct SnapshotExpectation {
    /// §8.4 caller expected identity for import validation; unit identity record; source: caller SnapshotExpectation identity; trigger import validation; consumer: valid_identity and exact identity_matches comparison plus row metadata validation; test mismatch_and_stale_validation, privacy_identity_is_checked_on_import.
    SnapshotIdentity identity;
    /// §8.4 caller expected statistics epoch for import validation; unit epoch counter; source: caller SnapshotExpectation stats_epoch; trigger import header validation; consumer: header stats_epoch equality and row stats_epoch binding; test mismatch_and_stale_validation, strict_numbers_enums_and_consistency.
    uint64_t stats_epoch = 0;
    /// §8.4 caller expected placement generation for import validation; unit generation counter; source: caller SnapshotExpectation placement_generation; trigger import header validation; consumer: header placement_generation equality check; test mismatch_and_stale_validation.
    uint64_t placement_generation = 0;
};

struct ExpertSnapshotImport {
    /// §8.4 imported expert snapshot generation copied from CSV header; unit generation counter; source: exported StatsSnapshot generation via CSV header; trigger export header build and import parse; consumer: returned import provenance generation; test expert_roundtrip_zero_vs_unknown, empty_snapshot_roundtrip.
    uint64_t generation = 0;
    /// §8.4 imported expert snapshot statistics epoch from CSV header; unit epoch counter; source: exported StatsSnapshot epoch via CSV header; trigger export header build and import parse; consumer: returned import provenance epoch and expectation equality check; test expert_roundtrip_zero_vs_unknown, mismatch_and_stale_validation.
    uint64_t stats_epoch = 0;
    /// §8.4 imported expert snapshot placement generation from CSV header; unit generation counter; source: export caller placement_generation argument via CSV header; trigger export header build and import parse; consumer: returned import provenance generation and expectation equality check; test expert_roundtrip_zero_vs_unknown, mismatch_and_stale_validation.
    uint64_t placement_generation = 0;
    /// §8.4 imported expert snapshot overflow count from CSV header; unit events; source: exported StatsSnapshot overflow_count via CSV header; trigger export header build and import parse; consumer: returned import provenance overflow count; test expert_roundtrip_zero_vs_unknown, empty_snapshot_roundtrip.
    uint64_t overflow_count = 0;
    /// §8.4 imported expert snapshot identity from CSV header; unit identity record; source: exported SnapshotIdentity via CSV header; trigger export header build and import parse; consumer: returned import provenance identity and header identity equality check; test expert_roundtrip_zero_vs_unknown, mismatch_and_stale_validation.
    SnapshotIdentity identity;
    /// §8.4 decoded expert statistics rows from sorted E CSV records; unit ExpertStats rows; source: imported sorted E CSV rows; trigger import row parse and ordering validation; consumer: decoded expert snapshot rows; test expert_roundtrip_zero_vs_unknown, canonical_order_independent.
    std::vector<ExpertStats> experts;
    /// §8.4 decoded per-round expert rows from sorted R CSV records; unit ExpertRoundStats rows; source: imported sorted R CSV rows; trigger import row parse and ordering validation; consumer: decoded round snapshot rows with explicit unknown versus zero elapsed_ns; test expert_roundtrip_zero_vs_unknown, canonical_order_independent.
    std::vector<ExpertRoundStats> rounds;
};

struct SystemSnapshotImport {
    /// §8.4 imported system snapshot generation copied from CSV header; unit generation counter; source: exported SystemStatsSnapshot generation via CSV header; trigger export header build and import parse; consumer: returned import provenance generation; test system_roundtrip_and_unknown, empty_snapshot_roundtrip.
    uint64_t generation = 0;
    /// §8.4 imported system snapshot statistics epoch from CSV header; unit epoch counter; source: exported SystemStatsSnapshot stats_epoch via CSV header; trigger export header build and import parse; consumer: returned import provenance epoch and expectation equality check; test system_roundtrip_and_unknown, mismatch_and_stale_validation.
    uint64_t stats_epoch = 0;
    /// §8.4 imported system snapshot placement generation from CSV header; unit generation counter; source: export caller placement_generation argument via CSV header; trigger export header build and import parse; consumer: returned import provenance generation and expectation equality check; test system_roundtrip_and_unknown, mismatch_and_stale_validation.
    uint64_t placement_generation = 0;
    /// §8.4 imported system snapshot overflow count from CSV header; unit events; source: exported SystemStatsSnapshot overflow_count via CSV header; trigger export header build and import parse; consumer: returned import provenance overflow count; test system_roundtrip_and_unknown, empty_snapshot_roundtrip.
    uint64_t overflow_count = 0;
    /// §8.4 imported system snapshot identity from CSV header; unit identity record; source: exported and caller SnapshotIdentity via CSV header; trigger export metadata validation and import parse; consumer: returned import provenance identity and header identity equality check; test system_roundtrip_and_unknown, mismatch_and_stale_validation.
    SnapshotIdentity identity;
    /// §8.4 imported system topology hash echoed from header identity; unit token; source: exported SystemStatsSnapshot topology_hash and identity via CSV header; trigger export metadata validation and import parse; consumer: returned import topology echo and link/kernel topology binding; test system_roundtrip_and_unknown, mismatch_and_stale_validation.
    std::string topology_hash;
    /// §8.4 imported system engine commit echoed from header identity; unit token; source: exported SystemStatsSnapshot engine_commit and identity via CSV header; trigger export metadata validation and import parse; consumer: returned import engine echo and kernel engine binding; test system_roundtrip_and_unknown, mismatch_and_stale_validation.
    std::string engine_commit;
    /// §8.4 decoded link statistics rows from sorted L CSV records; unit LinkStats rows; source: imported sorted L CSV rows; trigger export link validation and import row parse/order check; consumer: decoded link snapshot rows; test system_roundtrip_and_unknown, canonical_order_independent, strict_numbers_enums_and_consistency.
    std::vector<LinkStats> links;
    /// §8.4 decoded kernel statistics rows from sorted K CSV records; unit KernelStats rows; source: imported sorted K CSV rows; trigger export kernel validation and import row parse/order check; consumer: decoded kernel snapshot rows; test system_roundtrip_and_unknown, canonical_order_independent, caps_and_invalid_export.
    std::vector<KernelStats> kernels;
};

/// Schema identifier for the CSV snapshot envelope.
const char* stats_snapshot_schema_version();

/// Export deterministic canonical rows (key-sorted) with explicit byte/row limits.
bool export_expert_snapshot_csv(const StatsSnapshot& snapshot, const SnapshotIdentity& identity,
                                uint64_t placement_generation, const SnapshotCodecConfig& config,
                                std::string& out, std::string& err);

bool export_system_snapshot_csv(const SystemStatsSnapshot& snapshot,
                                const SnapshotIdentity& identity, uint64_t placement_generation,
                                const SnapshotCodecConfig& config, std::string& out,
                                std::string& err);

/// Import and validate a snapshot against the expected identity/epoch/generation.
bool import_expert_snapshot_csv(const std::string& text, const SnapshotExpectation& expected,
                                const SnapshotCodecConfig& config, ExpertSnapshotImport& out,
                                std::string& err);

bool import_system_snapshot_csv(const std::string& text, const SnapshotExpectation& expected,
                                const SnapshotCodecConfig& config, SystemSnapshotImport& out,
                                std::string& err);

}  // namespace basalt::core
