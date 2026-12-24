// include/basalt/core/cbo07_regime_emitted.hpp - CBO-07 C1-C8 emitted-token report.
//
// Partial CBO-07 CPU-only reporting step: joins the accepted deterministic C1-C8
// regime table (train-only ablation fit/table over synthetic or offline traces) with
// one caller-supplied benchmark `RunSummary` per C1..C8 concurrency regime. The
// join fills the previously explicit-null emitted-token fields:
//   - emitted_tokens / wall_ns: caller benchmark run_summary values (unit tokens/ns);
//   - output_tps: derived on read via derive_run_summary_output_tps (valid output
//     tokens per second, unit tokens/s);
//   - source_load_bytes: selected total-segment replay source bytes (unit bytes);
//   - bytes_per_emitted_token: source_load_bytes / emitted_tokens (unit bytes/token),
//     only when emitted_tokens > 0 (fail-closed, never synthesized).
// Provenance is fail-closed: the caller summaries must match the fit trace identity
// (run/model/topology/engine), replay seed, regime concurrency and selected policy
// code, and share one workload/flags/build identity across C1..C8. No hardware,
// runtime hook, residency action, hidden default or fixed threshold is added and no
// claim is made that replay bytes predict hardware bytes or latency. Fields with no
// input here (host/peer transfer split, predicted critical path ns, confidence) stay
// explicit JSON null, never zero. Synthetic fixtures remain dry-only.
#pragma once

#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/run_summary_codec.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for the deterministic emitted-token report renderer.
const char* cbo07_regime_emitted_schema_version();

/// One canonical C1..C8 measured join row. All fields are explicit caller inputs or
/// exact derived values; no hidden measurement is implied.
struct Cbo07RegimeEmittedRow {
    /// §8.4 concurrency regime input-copy; unit: enum regime C1 to C8; source:
    /// validated Cbo07RegimeRow regime of matching accepted regime table row;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// canonical JSON regime label and emitted report row ordering; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 active slot count copy; unit: active agent slots count 1 to 8; source:
    /// validated Cbo07RegimeRow concurrency_slots of matching regime table row;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// canonical JSON concurrency_slots field and Pareto and prediction joins; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    uint32_t concurrency_slots = 0;
    /// §8.4 selected candidate id copy; unit: safe ASCII candidate id token; source:
    /// validated Cbo07RegimeRow selected_candidate_id; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: canonical JSON
    /// selected_candidate_id field and Pareto and prediction report joins; test
    /// test_valid_join_and_render.
    std::string selected_candidate_id;
    /// §8.4 matched benchmark policy code; unit: ablation policy code token; source:
    /// matched RunSummary policy after selected policy code equality check; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON policy field and cross-report policy provenance; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string policy;
    /// §8.4 matched benchmark run key; unit: run identity token; source: matched
    /// RunSummary run_id after trace identity equality check; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: canonical JSON run_id
    /// field and trace identity provenance check; test test_valid_join_and_render,
    /// test_validation_failures_and_reset.
    std::string run_id;
    /// §8.4 matched replay seed; unit: replay seed integer; source: matched
    /// RunSummary seed equal to selected replay config seed; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: canonical JSON seed
    /// field and cross-regime shared provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    uint64_t seed = 0;
    /// §8.4 valid output tokens counted by the benchmark; unit: tokens; source:
    /// matched RunSummary emitted_tokens validated positive; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: output_tps and
    /// bytes_per_emitted_token derivation and canonical JSON emitted_tokens field;
    /// test test_valid_join_and_render, test_validation_failures_and_reset.
    uint64_t emitted_tokens = 0;
    /// §8.4 measured full run wall time; unit: ns; source: matched RunSummary
    /// wall_ns validated positive; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer:
    /// derive_run_summary_output_tps input and canonical JSON wall_ns field; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    uint64_t wall_ns = 0;
    /// §8.4 derived valid output throughput; unit: tokens/s; source: derived by
    /// derive_run_summary_output_tps from matched emitted_tokens and wall_ns;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// CBO-07 valid-output throughput reporting and canonical JSON output_tps field;
    /// test test_valid_join_and_render, test_numeric_edges_and_escaping.
    double output_tps = 0.0;
    /// §8.4 selected total-segment replay source bytes; unit: bytes; source:
    /// selected AblationReplayReport total metrics source_load_bytes of matching
    /// regime table row; trigger: successful build_cbo07_regime_emitted_report
    /// invocation; consumer: bytes_per_emitted_token numerator and canonical JSON
    /// source_load_bytes field; test test_valid_join_and_render.
    uint64_t source_load_bytes = 0;
    /// §8.4 derived source bytes per valid output token; unit: bytes/token; source:
    /// derived long double quotient of source_load_bytes and matched emitted_tokens;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// CBO-07 valid-output bytes-per-token reporting and canonical JSON
    /// bytes_per_emitted_token field; test test_valid_join_and_render,
    /// test_numeric_edges_and_escaping. Offline replay bytes only, not a hardware
    /// claim.
    double bytes_per_emitted_token = 0.0;
    /// §8.4 selected total-segment replay byte hit ratio; unit: ratio in [0,1];
    /// source: selected AblationReplayReport total metrics byte_hit_ratio; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: report
    /// context and Pareto and prediction report joins; test test_valid_join_and_render,
    /// test_validation_failures_and_reset.
    double byte_hit_ratio = 0.0;
    /// §8.4 matched benchmark failed request count; unit: requests; source: matched
    /// RunSummary failed_requests; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: comparability
    /// reporting and canonical JSON failed_requests field; test
    /// test_valid_join_and_render.
    uint64_t failed_requests = 0;
    /// §8.4 matched benchmark quality gate identifier; unit: quality gate identifier
    /// token; source: matched RunSummary quality_gate_id validated safe token;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// comparability reporting and canonical JSON quality_gate_id field; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string quality_gate_id;
};

/// Complete deterministic report in canonical C1..C8 order. On validation failure
/// `out` is reset to default and `err` is non-empty.
struct Cbo07RegimeEmittedReport {
    /// §8.4 report schema identifier; unit: schema token cbo07-regime-emitted-v1;
    /// source: internal kSchema constant on successful build; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: schema reporting
    /// checks and renderer kSchema constant header; test test_valid_join_and_render,
    /// test_validation_failures_and_reset.
    std::string schema_version;
    /// §8.4 shared ablation selection objective; unit: enum AblationSelectionObjective;
    /// source: validated shared objective from accepted regime table; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON objective field and train-only selection provenance; test
    /// test_valid_join_and_render.
    AblationSelectionObjective objective =
        AblationSelectionObjective::minimize_source_load_bytes;
    /// §8.4 shared model identity token; unit: model identity token; source: first
    /// matched RunSummary model_id validated shared across C1 to C8; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON model_id field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset,
    /// test_numeric_edges_and_escaping.
    std::string model_id;
    /// §8.4 shared topology identity token; unit: topology identity token; source:
    /// first matched RunSummary topology_hash validated shared across C1 to C8;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// canonical JSON topology_hash field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string topology_hash;
    /// §8.4 shared engine commit token; unit: engine commit token; source: first
    /// matched RunSummary engine_commit validated shared across C1 to C8; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON engine_commit field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string engine_commit;
    /// §8.4 shared build identity token; unit: build identity token; source: first
    /// matched RunSummary build_id validated shared across C1 to C8; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON build_id field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string build_id;
    /// §8.4 shared flags hash token; unit: flags hash token; source: first matched
    /// RunSummary flags_hash validated shared across C1 to C8; trigger: successful
    /// build_cbo07_regime_emitted_report invocation; consumer: canonical JSON
    /// flags_hash field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string flags_hash;
    /// §8.4 shared workload hash token; unit: workload hash token; source: first
    /// matched RunSummary workload_hash validated shared across C1 to C8; trigger:
    /// successful build_cbo07_regime_emitted_report invocation; consumer: canonical
    /// JSON workload_hash field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    std::string workload_hash;
    /// §8.4 shared replay seed; unit: replay seed integer; source: first matched
    /// RunSummary seed validated equal to replay seed and shared across C1 to C8;
    /// trigger: successful build_cbo07_regime_emitted_report invocation; consumer:
    /// canonical JSON seed field and cross-regime provenance check; test
    /// test_valid_join_and_render, test_validation_failures_and_reset.
    uint64_t seed = 0;
    /// §8.4 canonical per-regime emitted rows; unit: canonical C1 to C8 emitted rows;
    /// source: per-regime joins built from validated regime table rows and matched
    /// RunSummaries; trigger: successful build_cbo07_regime_emitted_report
    /// invocation; consumer: canonical JSON rows and regime_count rendering and
    /// Pareto and prediction report joins; test test_valid_join_and_render,
    /// test_validation_failures_and_reset, test_numeric_edges_and_escaping.
    std::vector<Cbo07RegimeEmittedRow> rows;
};

/// Build the complete C1..C8 emitted-token report fail-closed. Rebuilds/validates
/// the accepted regime table from `entries` (exact eight C1..C8 entries, fit/table
/// invariants unchanged), requires exactly one valid RunSummary per C1..C8 regime
/// with matching identity/seed/policy/concurrency and shared cross-regime
/// workload/flags/build provenance, derives output_tps and bytes_per_emitted_token,
/// and resets `out` on any violation.
bool build_cbo07_regime_emitted_report(const std::vector<Cbo07RegimeTableEntry>& entries,
                                       const std::vector<RunSummary>& summaries,
                                       Cbo07RegimeEmittedReport& out, std::string& err);

/// Render the report as deterministic canonical JSON with fixed key order, safe
/// string escaping, explicit null placeholders for unavailable fields and trailing
/// newline. Pure offline CPU-only rendering; same report yields identical bytes.
std::string render_cbo07_regime_emitted_json(const Cbo07RegimeEmittedReport& report);

}  // namespace basalt::core
