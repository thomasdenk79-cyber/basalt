// include/basalt/core/run_summary_codec.hpp - bounded CBO-04 benchmark run summary import/export.
//
// Partial CBO-04 CPU-only step: strict deterministic CSV roundtrip for one benchmark
// produced run_summary row (spec §2). It carries valid output tokens, wall time and
// concurrency labels (C1-C8 etc.) needed for §6 valid-output throughput accounting.
// No runtime hook, collector change, benchmark harness or hardware claim is added
// here; the benchmark produces these values externally. No fake recorded hardware.
//
// Wire format cbo-run-summary-csv-v1: exactly one canonical line plus newline with
// 38 comma separated fields (no CSV quoting):
//   schema,kind,run_id,engine_commit,build_id,model_id,topology_hash,flags_hash,policy,
//   seed,concurrency,workload_hash,emitted_tokens,proposed_tokens,accepted_tokens,
//   wall_ns,ttft_ns_p50,ttft_ns_p95,tpot_ns_p50,tpot_ns_p95,prefill_tps,expert_lookups,
//   distinct_expert_loads,local_hits,peer_hits,host_hits,miss_count,host_to_gpu_bytes,
//   gpu_to_gpu_bytes,host_staged_bytes,coherence_wait_ns,kernel_ns,kv_peak_bytes,
//   expert_peak_bytes,stats_peak_bytes,stats_overhead_ratio,failed_requests,
//   quality_gate_id
// Conventions (spec §2/ANSWERS §4): opaque identity/policy tokens are safe tokens
// [A-Za-z0-9._:-] (no path, host, user, prompt, token text, whitespace or control);
// optional numeric fields are canonical non-negative integers/doubles or literal
// "unknown" (unknown is not measured zero; zero stays an explicit 0); canonical
// doubles are the shortest roundtrip spelling (no sign, hex, leading zeros or
// repeated/trimmed forms). Required values must be present and exact. `output_tps` is
// derivable from emitted_tokens and wall_ns and is therefore computed on read by
// derive_run_summary_output_tps instead of stored (REV12 answer 4); `prefill_tps`
// has no corresponding prefill time/token columns in §2 and stays an optional
// benchmark-recorded value. Import fails closed on schema/kind/field-count/order,
// malformed or non-canonical numbers, stale/mismatched expectation tokens, privacy
// tokens, accepted > proposed and caller-supplied byte/string caps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace basalt::core {

/// Schema identifier for the single-line CSV record.
const char* run_summary_schema_version();

/// Explicit bounds; no hidden retention defaults (spec §5/Pareto). Both must be > 0.
/// max_bytes caps the complete export line / import input; max_string_bytes caps every
/// opaque token field.
struct RunSummaryCodecConfig {
    /// §8.4 caller export/import byte cap for one run_summary CSV line; unit bytes; source: caller RunSummaryCodecConfig max_bytes; trigger valid_config and export/import length checks; consumer: bounded encoded-line and input size guard; test caps_and_invalid_export, structure_and_schema_validation.
    size_t max_bytes = 0;
    /// §8.4 caller opaque-token length cap for every run_summary token field; unit bytes; source: caller RunSummaryCodecConfig max_string_bytes; trigger valid_config, valid_token and valid_expectation token checks; consumer: safe-token validation on export and import; test caps_and_invalid_export, privacy_and_unsafe_tokens, token_column_tamper_matrix.
    size_t max_string_bytes = 0;
};

/// Benchmark-produced run_summary row (spec §2). Every field names unit, source/trigger
/// and consumer (REV12 answer 4); absent optional values mean unknown, never zero.
struct RunSummary {
    /// §8.4 benchmark run key rendered as CSV field 2; unit token ID; source: caller RunSummary run_id from benchmark run; trigger export render and import token plus expected run_id compare; consumer: run selection and stats/trace snapshot join; test minimal_unknown_roundtrip, expectation_mismatch_and_reset, token_column_tamper_matrix.
    std::string run_id;
    /// §8.4 engine commit identifier token rendered as CSV field 3; unit token ID; source: caller RunSummary engine_commit from benchmark build; trigger export render and import token plus expected engine_commit compare; consumer: stale build and provenance guard; test minimal_unknown_roundtrip, expectation_mismatch_and_reset, token_column_tamper_matrix.
    std::string engine_commit;
    /// §8.4 benchmark build identifier token rendered as CSV field 4; unit token ID; source: caller RunSummary build_id from benchmark build; trigger export render and import token validation; consumer: provenance report; test minimal_unknown_roundtrip, token_column_tamper_matrix.
    std::string build_id;
    /// §8.4 model manifest hash token rendered as CSV field 5; unit hash ID; source: caller RunSummary model_id from pack manifest; trigger export render and import token plus expected model_id compare; consumer: model match and stale guard; test minimal_unknown_roundtrip, expectation_mismatch_and_reset, token_column_tamper_matrix.
    std::string model_id;
    /// §8.4 topology hash token rendered as CSV field 6; unit hash ID; source: caller RunSummary topology_hash from topology probe; trigger export render and import token plus expected topology_hash compare; consumer: topology match and mismatch guard; test expectation_mismatch_and_reset, token_column_tamper_matrix.
    std::string topology_hash;
    /// §8.4 benchmark launch flag hash token rendered as CSV field 7; unit hash ID; source: caller RunSummary flags_hash from benchmark flags; trigger export render and import token validation; consumer: run comparability and Pareto provenance; test roundtrip_full_and_deterministic, token_column_tamper_matrix.
    std::string flags_hash;
    /// §8.4 resolved placement policy token rendered as CSV field 8; unit token ID; source: caller RunSummary policy from benchmark run; trigger export render and import token validation; consumer: policy comparison in the Pareto report; test roundtrip_full_and_deterministic, token_column_tamper_matrix.
    std::string policy;
    /// §8.4 reproducibility seed rendered as CSV field 9; unit seed; source: caller RunSummary seed from benchmark invocation; trigger export canonical uint render and import canonical parse; consumer: replay and run attribution; test canonical_numbers_and_ranges, saturation_and_maximum_optionals.
    uint64_t seed = 0;
    /// §8.4 active request concurrency rendered as CSV field 10 and required positive; unit concurrent streams; source: caller RunSummary concurrency from benchmark batch; trigger valid_summary positive check and import canonical parse; consumer: C1-C8 comparison and valid-output throughput per user; test canonical_numbers_and_ranges, caps_and_invalid_export, saturation_and_maximum_optionals.
    uint32_t concurrency = 0;
    /// §8.4 dataset corpus hash token rendered as CSV field 11; unit hash ID; source: caller RunSummary workload_hash from workload manifest; trigger export render and import token validation; consumer: workload comparability and Pareto report; test roundtrip_full_and_deterministic, token_column_tamper_matrix.
    std::string workload_hash;
    /// §8.4 valid output tokens rendered as CSV field 12; unit tokens; source: caller RunSummary emitted_tokens counted by benchmark; trigger export/import canonical uint and derive_run_summary_output_tps numerator; consumer: throughput numerator in derive_run_summary_output_tps; test zero_vs_unknown_and_derive, canonical_numbers_and_ranges, saturation_and_maximum_optionals.
    uint64_t emitted_tokens = 0;
    /// §8.4 proposed draft/target tokens rendered as CSV field 13 with unknown allowed; unit tokens; source: caller RunSummary proposed_tokens from benchmark speculation; trigger import parse_opt_uint and accepted<=proposed validation; consumer: speculation accounting; test zero_vs_unknown_and_derive, speculation_consistency, roundtrip_full_and_deterministic.
    std::optional<uint64_t> proposed_tokens;
    /// §8.4 accepted draft tokens rendered as CSV field 14 with unknown allowed; unit tokens; source: caller RunSummary accepted_tokens from benchmark speculation; trigger import parse_opt_uint and accepted<=proposed validation; consumer: speculation acceptance accounting; test zero_vs_unknown_and_derive, speculation_consistency, roundtrip_full_and_deterministic.
    std::optional<uint64_t> accepted_tokens;
    /// §8.4 measured full request block wall time rendered as CSV field 15 and required positive; unit ns; source: caller RunSummary wall_ns from benchmark stop; trigger valid_summary positive check, import canonical parse and derive_run_summary_output_tps denominator; consumer: throughput derivation in derive_run_summary_output_tps; test canonical_numbers_and_ranges, zero_vs_unknown_and_derive, caps_and_invalid_export, saturation_and_maximum_optionals.
    uint64_t wall_ns = 0;
    /// §8.4 time to first token p50 rendered as CSV field 16 with unknown allowed; unit ns; source: caller RunSummary ttft_ns_p50 from benchmark timing; trigger import parse_opt_uint; consumer: TTFT report; test zero_vs_unknown_and_derive, saturation_and_maximum_optionals.
    std::optional<uint64_t> ttft_ns_p50;
    /// §8.4 time to first token p95 rendered as CSV field 17 with unknown allowed; unit ns; source: caller RunSummary ttft_ns_p95 from benchmark timing; trigger import parse_opt_uint; consumer: TTFT tail latency report; test zero_vs_unknown_and_derive, saturation_and_maximum_optionals.
    std::optional<uint64_t> ttft_ns_p95;
    /// §8.4 time per output token p50 rendered as CSV field 18 with unknown allowed; unit ns; source: caller RunSummary tpot_ns_p50 from benchmark timing; trigger import parse_opt_uint; consumer: TPOT report; test zero_vs_unknown_and_derive, saturation_and_maximum_optionals.
    std::optional<uint64_t> tpot_ns_p50;
    /// §8.4 time per output token p95 rendered as CSV field 19 with unknown allowed; unit ns; source: caller RunSummary tpot_ns_p95 from benchmark timing; trigger import parse_opt_uint; consumer: TPOT tail latency report; test zero_vs_unknown_and_derive, saturation_and_maximum_optionals.
    std::optional<uint64_t> tpot_ns_p95;
    /// §8.4 recorded benchmark prefill throughput rendered as CSV field 20 with unknown allowed; unit tokens/s; source: caller RunSummary prefill_tps from benchmark profiler; trigger valid_summary finite nonnegative double check and import canonical parse; consumer: prefill report; test double_validation, zero_vs_unknown_and_derive, roundtrip_full_and_deterministic.
    std::optional<double> prefill_tps;
    /// §8.4 summed expert lookup counter rendered as CSV field 21 with unknown allowed; unit accesses; source: caller RunSummary expert_lookups from existing measurement counter; trigger import parse_opt_uint; consumer: hit-rate denominator only with identical counting; test zero_vs_unknown_and_derive, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> expert_lookups;
    /// §8.4 distinct expert load counter rendered as CSV field 22 with unknown allowed; unit loads; source: caller RunSummary distinct_expert_loads from existing measurement counter; trigger import parse_opt_uint; consumer: load and reuse report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> distinct_expert_loads;
    /// §8.4 local tier hit counter rendered as CSV field 23 with unknown allowed; unit accesses; source: caller RunSummary local_hits from existing measurement counter; trigger import parse_opt_uint; consumer: tier hit split report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> local_hits;
    /// §8.4 peer tier hit counter rendered as CSV field 24 with unknown allowed; unit accesses; source: caller RunSummary peer_hits from existing measurement counter; trigger import parse_opt_uint; consumer: tier hit split report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> peer_hits;
    /// §8.4 host tier hit counter rendered as CSV field 25 with unknown allowed; unit accesses; source: caller RunSummary host_hits from existing measurement counter; trigger import parse_opt_uint; consumer: tier hit split report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> host_hits;
    /// §8.4 miss and sourced-load counter rendered as CSV field 26 with unknown allowed; unit accesses; source: caller RunSummary miss_count from existing measurement counter; trigger import parse_opt_uint; consumer: miss and transfer report; test zero_vs_unknown_and_derive, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> miss_count;
    /// §8.4 host-to-GPU transferred bytes rendered as CSV field 27 with unknown allowed; unit bytes; source: caller RunSummary host_to_gpu_bytes from existing measurement counter; trigger import parse_opt_uint; consumer: host-to-GPU link byte report; test canonical_numbers_and_ranges, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> host_to_gpu_bytes;
    /// §8.4 GPU-to-GPU transferred bytes rendered as CSV field 28 with unknown allowed; unit bytes; source: caller RunSummary gpu_to_gpu_bytes from existing measurement counter; trigger import parse_opt_uint; consumer: peer link byte report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> gpu_to_gpu_bytes;
    /// §8.4 host staged bytes rendered as CSV field 29 with unknown allowed; unit bytes; source: caller RunSummary host_staged_bytes from existing measurement counter; trigger import parse_opt_uint; consumer: host staging byte report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> host_staged_bytes;
    /// §8.4 coherence and event wait time rendered as CSV field 30 with unknown allowed; unit ns; source: caller RunSummary coherence_wait_ns from existing measurement counter; trigger import parse_opt_uint; consumer: stability and wait report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> coherence_wait_ns;
    /// §8.4 kernel time sum rendered as CSV field 31 with unknown allowed; unit ns; source: caller RunSummary kernel_ns from existing measurement counter; trigger import parse_opt_uint; consumer: kernel share report; test zero_vs_unknown_and_derive, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> kernel_ns;
    /// §8.4 peak KV bytes rendered as CSV field 32 with unknown allowed; unit bytes; source: caller RunSummary kv_peak_bytes from allocation and budget instrumentation; trigger import parse_opt_uint; consumer: memory and Pareto report; test zero_vs_unknown_and_derive, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> kv_peak_bytes;
    /// §8.4 peak expert residency bytes rendered as CSV field 33 with unknown allowed; unit bytes; source: caller RunSummary expert_peak_bytes from existing allocator instrumentation; trigger import parse_opt_uint; consumer: memory and Pareto report; test roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> expert_peak_bytes;
    /// §8.4 peak stats instrumentation bytes rendered as CSV field 34 with unknown allowed; unit bytes; source: caller RunSummary stats_peak_bytes from existing stats budget instrumentation; trigger import parse_opt_uint; consumer: stats overhead memory report; test zero_vs_unknown_and_derive, roundtrip_full_and_deterministic, saturation_and_maximum_optionals.
    std::optional<uint64_t> stats_peak_bytes;
    /// §8.4 recorded stats overhead ratio rendered as CSV field 35 with unknown allowed; unit ratio; source: caller RunSummary stats_overhead_ratio from paired protocol measurement; trigger valid_summary finite nonnegative double check and import canonical parse; consumer: stats overhead weighting and Pareto report; test double_validation, zero_vs_unknown_and_derive, roundtrip_full_and_deterministic.
    std::optional<double> stats_overhead_ratio;
    /// §8.4 failed request count rendered as CSV field 36 with measured zero explicit; unit requests; source: caller RunSummary failed_requests from benchmark; trigger export/import canonical uint; consumer: valid-run gate; test zero_vs_unknown_and_derive, canonical_numbers_and_ranges, saturation_and_maximum_optionals.
    uint64_t failed_requests = 0;
    /// §8.4 quality gate identifier token rendered as CSV field 37; unit token ID; source: caller RunSummary quality_gate_id from quality gate; trigger export render and import token validation; consumer: throughput validity and provenance; test roundtrip_full_and_deterministic, token_column_tamper_matrix.
    std::string quality_gate_id;
};

/// Exact identity expectation for import; no wildcard or empty bypass is accepted.
/// All four tokens must be non-empty safe tokens and match the parsed summary.
struct RunSummaryExpectation {
    /// §8.4 caller expected run key for import; unit token ID; source: caller RunSummaryExpectation run_id; trigger valid_expectation and import expected run_id compare; consumer: run selection mismatch guard; test expectation_mismatch_and_reset, privacy_and_unsafe_tokens.
    std::string run_id;
    /// §8.4 caller expected engine commit for import; unit token ID; source: caller RunSummaryExpectation engine_commit; trigger valid_expectation and import expected engine_commit compare; consumer: stale build mismatch guard; test expectation_mismatch_and_reset.
    std::string engine_commit;
    /// §8.4 caller expected model hash for import; unit hash ID; source: caller RunSummaryExpectation model_id; trigger valid_expectation and import expected model_id compare; consumer: model mismatch guard; test expectation_mismatch_and_reset, privacy_and_unsafe_tokens.
    std::string model_id;
    /// §8.4 caller expected topology hash for import; unit hash ID; source: caller RunSummaryExpectation topology_hash; trigger valid_expectation and import expected topology_hash compare; consumer: topology mismatch guard; test expectation_mismatch_and_reset.
    std::string topology_hash;
};

/// Export one canonical run_summary line with trailing newline. On any validation or
/// cap failure clears `out`, sets `err` and returns false.
bool export_run_summary_csv(const RunSummary& summary, const RunSummaryCodecConfig& config,
                            std::string& out, std::string& err);

/// Import and validate a single canonical run_summary line. On failure clears `out`
/// to default, sets `err` and returns false. Validates schema, kind, field count,
/// canonical numbers, optional unknown tokens, privacy-safe tokens, caps, semantic
/// ranges and exact expectation tokens.
bool import_run_summary_csv(std::string_view text, const RunSummaryExpectation& expected,
                            const RunSummaryCodecConfig& config, RunSummary& out,
                            std::string& err);

/// Derive valid output token throughput on read (spec §2/§6; REV12 answer 4) as
/// emitted_tokens * 1e9 / wall_ns. Fails closed with false/err for wall_ns == 0 or a
/// non-finite derived result; no rounding or TPS claim is added.
bool derive_run_summary_output_tps(const RunSummary& summary, double& out, std::string& err);

}  // namespace basalt::core
