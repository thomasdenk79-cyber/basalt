// include/basalt/core/cbo07_regime_run_spread.hpp - CBO-07 C1-C8 replicated
// run_summary throughput spread report over the accepted regime table.
//
// Partial CBO-04/§8.5 CPU-only reporting step: joins the accepted deterministic
// C1-C8 regime table (train-only ablation selection/frontier) with N>=2
// caller-supplied replicate sets of benchmark `run_summary` rows, one complete
// C1..C8 set per replicate. Each replicate set is validated by the accepted
// emitted-token report builder (identity/seed/policy/concurrency provenance and
// shared build/model/topology/flags/workload across C1..C8). Across all replicate
// sets the build/model/topology/flags/workload/seed/quality-gate identity must
// match so the measured sample describes one repeated configuration; mixed
// quality gates or builds fail closed.
// For each regime the report exposes the raw replicate rows in caller order and
// deterministic non-parametric statistics (min, max, median, nearest-rank p95,
// mean, sample standard deviation, coefficient of variation when the mean is
// positive) over emitted_tokens, wall_ns, output_tps and bytes_per_emitted_token.
// No significance test, confidence interval, calibrated hardware confidence,
// threshold, verdict, weighting across units or automatic decision is added;
// those fields stay explicit JSON null/unavailable. The caller supplies the
// measured run_summary values externally; no fake hardware is recorded and no
// throughput/TPS claim is derived beyond the accepted formulas.
#pragma once

#include "basalt/core/cbo07_regime_emitted.hpp"
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/run_summary_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic replicated-run spread renderer.
const char* cbo07_regime_run_spread_schema_version();

/// Deterministic statistics for one non-negative metric across replicate runs.
/// All fields are derived from caller run_summary values or accepted emitted
/// report values; units follow the metric (tokens, ns, tokens/s, bytes/token).
struct Cbo07RunMetricSpread {
    /// decision descriptive only (no threshold or verdict);
    /// Minimum of the sorted replicate values; unit metric; source: raw replicate
    /// rows; trigger report build; consumer: spread report; test test_valid_statistics.
    double min = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Maximum of the sorted replicate values; unit metric; source: raw replicate
    /// rows; trigger report build; consumer: spread report; test test_valid_statistics.
    double max = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Median: middle sorted value for odd N or long-double average of the two
    /// middle values for even N; unit metric; source: raw replicate rows; trigger
    /// report build; consumer: central tendency report; test test_even_median_and_p95.
    double median = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Nearest-rank 95th percentile: sorted ascending index ceil(0.95*N)-1; unit
    /// metric; source: raw replicate rows; trigger report build; consumer: tail
    /// spread report (not an interpolated percentile); test test_valid_statistics.
    double p95 = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Arithmetic mean over N replicate values computed in long double; unit
    /// metric; source: raw replicate rows; trigger report build; consumer: spread
    /// report; test test_valid_statistics.
    double mean = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Sample standard deviation with N-1 denominator computed in long double; unit
    /// metric; source: raw replicate rows; trigger report build; consumer:
    /// spread/stability report (zero when all values equal); test test_valid_statistics.
    double sample_stddev = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// True when mean > 0, so coefficient_of_variation is defined; unit bool;
    /// source: derived; trigger report build; consumer: nullable JSON field; test
    /// test_even_median_and_p95, test_renderer_manual_escape_and_nulls.
    bool coefficient_of_variation_known = false;
    /// decision descriptive only (no threshold or verdict);
    /// sample_stddev / mean when coefficient_of_variation_known, else 0.0
    /// internally and JSON null in the renderer; unit ratio; source: derived;
    /// trigger report build; consumer: descriptive stability report (no threshold
    /// or verdict); test test_valid_statistics, test_even_median_and_p95, test_renderer_manual_escape_and_nulls.
    double coefficient_of_variation = 0.0;
};

/// One caller replicate row (canonical caller order) inside one regime row.
struct Cbo07RunSpreadReplicate {
    /// decision descriptive only (no threshold or verdict);
    /// One-based replicate set ordinal (1..N) in caller option order; unit
    /// ordinal; source: replicate set index; trigger report build; consumer:
    /// deterministic raw-row ordering; test test_valid_statistics.
    size_t replicate_index = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Echoed benchmark run id (matches accepted trace identity); unit ID; source:
    /// accepted emitted row; trigger run_summary join; consumer: provenance; test
    /// test_valid_statistics.
    std::string run_id;
    /// decision descriptive only (no threshold or verdict);
    /// Valid emitted output tokens of this replicate; unit tokens; source: caller
    /// run_summary; trigger report build; consumer: emitted_tokens spread and
    /// output_tps/bytes_per_emitted_token derivation; test test_valid_statistics.
    uint64_t emitted_tokens = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Measured full-run wall time of this replicate; unit ns; source: caller
    /// run_summary; trigger report build; consumer: wall_ns spread; test
    /// test_valid_statistics.
    uint64_t wall_ns = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Derived valid output throughput; unit tokens/s; source: accepted emitted
    /// row; trigger run_summary join; consumer: output_tps spread; test
    /// test_valid_statistics.
    double output_tps = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Selected total-segment replay source bytes; unit bytes; source: accepted
    /// regime table selected total; trigger report build; consumer:
    /// bytes_per_emitted_token numerator; test test_valid_statistics.
    uint64_t source_load_bytes = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Derived selected source_load_bytes / emitted_tokens; unit bytes/token;
    /// source: accepted emitted row; trigger report build; consumer:
    /// bytes_per_emitted_token spread (offline replay bytes over benchmark tokens,
    /// not a hardware-byte claim); test test_valid_statistics.
    double bytes_per_emitted_token = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Benchmark failed request count of this replicate; unit requests; source:
    /// caller run_summary; trigger report build; consumer: raw replicate report
    /// and checked failed_requests_total sum; test test_valid_statistics.
    uint64_t failed_requests = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Quality gate token of this replicate (required equal across all replicate
    /// sets/regimes); unit ID; source: caller run_summary; trigger report build;
    /// consumer: comparability provenance; test test_valid_statistics, test_validation_failures.
    std::string quality_gate_id;
};

/// One canonical C1..C8 regime row of the replicated-run spread report.
struct Cbo07RunSpreadRow {
    /// decision descriptive only (no threshold or verdict);
    /// Canonical C1..C8 regime; unit enum; source: accepted table; trigger report
    /// build; consumer: canonical ordering; test test_valid_statistics.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// decision descriptive only (no threshold or verdict);
    /// Concurrency slots 1..8; unit slots; source: accepted table; trigger report
    /// build; consumer: regime identity; test test_valid_statistics.
    uint32_t concurrency_slots = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Selected ablation candidate id; unit ID; source: accepted emitted row;
    /// trigger report build; consumer: provenance; test test_valid_statistics.
    std::string selected_candidate_id;
    /// decision descriptive only (no threshold or verdict);
    /// Selected ablation policy code; unit policy token; source: accepted emitted
    /// row; trigger report build; consumer: provenance; test test_valid_statistics.
    std::string policy;
    /// decision descriptive only (no threshold or verdict);
    /// Selected total-segment replay source bytes (constant across replicates);
    /// unit bytes; source: accepted emitted row; trigger report build; consumer:
    /// context for bytes_per_emitted_token; test test_valid_statistics.
    uint64_t source_load_bytes = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Selected total-segment replay byte hit ratio (constant across replicates);
    /// unit ratio [0,1]; source: accepted emitted row; trigger report build;
    /// consumer: replay context only; test test_valid_statistics.
    double byte_hit_ratio = 0.0;
    /// decision descriptive only (no threshold or verdict);
    /// Sum of failed_requests over all N replicates with overflow check; unit
    /// requests; source: derived; trigger report build; consumer: failed-run
    /// report; test test_valid_statistics.
    uint64_t failed_requests_total = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Replicate count; unit replicates; source: derived; trigger report build;
    /// consumer: spread denominator; test test_valid_statistics.
    size_t replicate_count = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Raw replicate rows in caller order; unit rows; source: caller
    /// run_summary; trigger report build; consumer: raw evidence/reproducibility;
    /// test test_valid_statistics.
    std::vector<Cbo07RunSpreadReplicate> replicates;
    /// decision descriptive only (no threshold or verdict);
    /// Spread over emitted_tokens; unit tokens; source: raw replicates; trigger
    /// report build; consumer: §8.5 spread report; test test_valid_statistics.
    Cbo07RunMetricSpread emitted_tokens;
    /// decision descriptive only (no threshold or verdict);
    /// Spread over wall_ns; unit ns; source: raw replicates; trigger report
    /// build; consumer: §8.5 spread report; test test_valid_statistics.
    Cbo07RunMetricSpread wall_ns;
    /// decision descriptive only (no threshold or verdict);
    /// Spread over derived output_tps; unit tokens/s; source: accepted emitted
    /// rows; trigger report build; consumer: §8.5 valid-output throughput spread;
    /// test test_valid_statistics.
    Cbo07RunMetricSpread output_tps;
    /// decision descriptive only (no threshold or verdict);
    /// Spread over derived bytes_per_emitted_token; unit bytes/token; source:
    /// accepted emitted rows; trigger report build; consumer: §8.5 bytes-per-
    /// valid-output-token spread; test test_valid_statistics.
    Cbo07RunMetricSpread bytes_per_emitted_token;
};

/// Complete deterministic report in canonical C1..C8 order. On validation failure
/// `out` is reset to default and `err` is non-empty.
struct Cbo07RunSpreadReport {
    /// decision descriptive only (no threshold or verdict);
    /// Schema identifier `cbo07-regime-run-spread-v1`; unit token; source:
    /// builder; trigger report build; consumer: renderer; test test_valid_statistics.
    std::string schema_version;
    /// decision descriptive only (no threshold or verdict);
    /// Selection objective echoed from the accepted table; unit enum; source:
    /// accepted table; trigger report build; consumer: provenance; test
    /// test_validation_failures, test_renderer_manual_escape_and_nulls.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// decision descriptive only (no threshold or verdict);
    /// Model id shared by all replicate sets/regimes; unit ID; source: accepted
    /// emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics.
    std::string model_id;
    /// decision descriptive only (no threshold or verdict);
    /// Topology hash shared by all replicate sets/regimes; unit ID; source:
    /// accepted emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics.
    std::string topology_hash;
    /// decision descriptive only (no threshold or verdict);
    /// Engine commit shared by all replicate sets/regimes; unit ID; source:
    /// accepted emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics.
    std::string engine_commit;
    /// decision descriptive only (no threshold or verdict);
    /// Benchmark build id shared by all replicates; unit ID; source: accepted
    /// emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics, test_validation_failures.
    std::string build_id;
    /// decision descriptive only (no threshold or verdict);
    /// Benchmark flags hash shared by all replicates; unit ID; source: accepted
    /// emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics, test_validation_failures.
    std::string flags_hash;
    /// decision descriptive only (no threshold or verdict);
    /// Workload hash shared by all replicates; unit ID; source: accepted emitted
    /// report; trigger report build; consumer: provenance; test
    /// test_valid_statistics, test_validation_failures.
    std::string workload_hash;
    /// decision descriptive only (no threshold or verdict);
    /// Quality gate id shared by all replicate sets/regimes; unit ID; source:
    /// accepted emitted row; trigger report build; consumer: comparability
    /// provenance; test test_valid_statistics, test_validation_failures.
    std::string quality_gate_id;
    /// decision descriptive only (no threshold or verdict);
    /// Replay/benchmark seed shared by all replicates; unit seed; source:
    /// accepted emitted report; trigger report build; consumer: provenance; test
    /// test_valid_statistics, test_validation_failures.
    uint64_t seed = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Number of replicate sets N>=2; unit replicate sets; source: derived;
    /// trigger report build; consumer: report header/spread denominator; test
    /// test_valid_statistics, test_requires_two_replicates.
    size_t replicate_count = 0;
    /// decision descriptive only (no threshold or verdict);
    /// Canonical C1..C8 rows; unit rows; source: derived; trigger report build;
    /// consumer: renderer; test test_valid_statistics.
    std::vector<Cbo07RunSpreadRow> rows;
};

/// Build the replicated-run spread report fail-closed. Rebuilds and validates
/// the accepted regime table from `entries`; `replicate_summaries` must contain
/// N>=2 sets of exactly eight RunSummary rows, one per C1..C8 concurrency, each
/// set validated by build_cbo07_regime_emitted_report; all sets must share
/// objective/model/topology/engine/build/flags/workload/seed/quality-gate
/// identity. Any invalid input, inconsistent identity, overflow, missing value or
/// non-finite derived statistic returns false with `err` and resets `out`. Never
/// mutates inputs.
bool build_cbo07_regime_run_spread(
    const std::vector<Cbo07RegimeTableEntry>& entries,
    const std::vector<std::vector<RunSummary>>& replicate_summaries,
    Cbo07RunSpreadReport& out, std::string& err);

/// Render the report as deterministic canonical JSON with fixed key order, JSON-
/// safe string escaping, shortest finite doubles, explicit null for unavailable
/// confidence interval/significance/verdict fields and for unknown CV, non-finite
/// manual values as null, and a trailing newline. Same report always yields
/// identical bytes.
std::string render_cbo07_regime_run_spread_json(const Cbo07RunSpreadReport& report);

}  // namespace basalt::core
