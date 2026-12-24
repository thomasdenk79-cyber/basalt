// include/basalt/core/cbo03_dry_calibration.hpp - host-only dry calibration CSV builder.
//
// CBO-03 dry-only calibration input/snapshot executable contract (spec §3/§8.2).
// This host-only, offline-CPU-only producer consumes a bounded canonical
// `cbo03-calibration-samples-csv-v1` raw completed-sample stream and returns the
// exact accepted `cbo-stats-snapshot-csv-v1` snapshot CSV built through the
// accepted SystemStatsCollector and stats_snapshot_codec. It is not wired into a
// serving path: no CUDA event, profiler, thread, socket, filesystem write or
// placement decision is added here. Synthetic/dry inputs only until a separate
// authorized hardware calibration step; every limit is explicit and no hidden
// default exists.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace basalt::core {

/// Schema identifier for the dry calibration raw sample CSV input.
const char* cbo03_calibration_samples_schema_version();

/// Explicit caller bounds; all fields must be positive in
/// build_cbo03_dry_calibration_csv. Zero defaults force callers to supply
/// explicit limits (no hidden MiB/percentage/row defaults).
struct Cbo03CalibrationLimits {
    /// §8.4 input byte cap enforced before and during parsing; unit bytes;
    /// source: caller CLI/option; trigger: library input-size check and field
    /// scanning; consumer: bounded calibration parser; decision: reject
    /// oversized input fail-closed; test test_library_negatives,
    /// test_cli_options.
    size_t max_input_bytes = 0;
    /// §8.4 accepted snapshot output byte cap including the single final LF;
    /// unit bytes; source: caller CLI/option; trigger: accepted
    /// SnapshotCodecConfig max_bytes and output size check; consumer:
    /// export_system_snapshot_csv/import_system_snapshot_csv; decision: reject
    /// output exceeding cap with empty result; test test_positive_fixture,
    /// test_cli_positive_and_limits.
    size_t max_output_bytes = 0;
    /// §8.4 declared row cap for input data rows, collector capacities and
    /// accepted snapshot export/import rows; unit rows; source: caller
    /// CLI/option; trigger: header capacity/sample_rows validation and
    /// SnapshotCodecConfig max_rows; consumer: parser, collector, codec;
    /// decision: reject any over-bound count/capacity; test
    /// test_library_negatives, test_cli_positive_and_limits.
    size_t max_rows = 0;
    /// §8.4 safe-token and metadata string byte cap; unit bytes; source:
    /// caller CLI/option; trigger: header/row token validation and accepted
    /// SnapshotCodecConfig max_string_bytes; consumer: parser and codec;
    /// decision: reject unsafe/oversized tokens; test
    /// test_library_negatives, test_cli_options.
    size_t max_string_bytes = 0;
};

/// Build the canonical accepted system snapshot CSV from one bounded raw
/// `cbo03-calibration-samples-csv-v1` input stream. All four limits must be
/// positive. Parses and validates the entire input (schema, exact field counts,
/// canonical numeric/enum/token grammar, exact declared sample_rows count and
/// capacity bounds) before constructing the accepted collector. Records every
/// row in input order, rejects any collector failure/non-zero overflow, takes
/// one snapshot, exports through export_system_snapshot_csv, and verifies a
/// complete re-import roundtrip against the same identity/epoch/placement and
/// snapshot rows. On success out_csv is the exact accepted export text
/// including its single final LF (no stripping or extra LF) and err is empty.
/// On any failure out_csv is cleared and err is a token-free fixed message.
bool build_cbo03_dry_calibration_csv(std::string_view input_csv,
                                     const Cbo03CalibrationLimits& limits,
                                     std::string& out_csv, std::string& err);

}  // namespace basalt::core
