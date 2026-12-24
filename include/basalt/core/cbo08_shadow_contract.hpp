// include/basalt/core/cbo08_shadow_contract.hpp - host-only pure CBO-08 shadow
// capability/config validator and canonical cbo08-shadow-explain-v1 record
// builder/renderer.
//
// Partial CBO-08 CPU-only contract step over already-accepted pure types:
// ExpertStats/ExpertPhase, ExpertHeatConfig/DemandFitParams/CostEstimatorConfig,
// ExpertPlanConfig/ExpertPlan, RouteCostEstimate/RoundCostEstimate and
// report_prediction_error. It is opt-in default-off, proposal-only, pure and
// disconnected from Engine/Session/serve/CLI/flags/runtime hooks: it performs no
// file I/O, CUDA/allocator/event/lock/thread work and never mutates an owner.
// Every caller-supplied parameter is mandatory and validated fail closed; there
// are no hidden thresholds, weights, capacities or byte defaults. Unknown values
// stay absent and are never synthesized as measured zero. This step adds no
// flag/config-file parser or file writer; durable atomic/checksummed explain
// output remains a later wiring contract (N5).
//
// Public reason tokens are lower-case forms of the accepted CostReason and
// ExpertPlanReason helpers; the closed reachable union omits executor-only spec
// codes (COPY_FAILURE/QUALITY_GATE/ROLLBACK) and adds no invented codes.
// `protected` corresponds to ExpertPlanReason::protected_expert (helper
// PROTECTED) and `not_requested` exists only in CostReason.
//
// Modes: off is the disabled switch; minimal, summary and trace are the three
// enabled B-mode variants for the §8.6 A/B/B/A overhead plan. This v1 record
// schema is one closed field set rendered in all enabled modes with the selected
// mode token echoed; trace-only per-event payloads are not part of v1 and stay
// explicitly open for a separate owner-gated decision. No thresholds, weights or
// pair counts are defined here.
#pragma once

#include "basalt/core/expert_cost_estimator.hpp"
#include "basalt/core/expert_placement_planner.hpp"
#include "basalt/core/expert_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {

/// Hard safe-token bound mirroring the accepted residency/Qwen4 adapter rule.
inline constexpr size_t kCbo08MaxTokenBytes = 128;

/// Versioned schema identifiers. Config requires the exact config token; the
/// renderer always emits the exact explain schema token.
const char* cbo08_shadow_config_schema_version();
const char* cbo08_shadow_explain_schema_version();

/// Shadow mode. off disables the shadow path; minimal/summary/trace are the
/// enabled mode tokens. Unit: enum; source: caller config; trigger:
/// validate_expert_cbo_shadow_config; consumer: config gate, record mode echo
/// and §8.6 mode labeling; decision: off means no record, other values enable
/// the closed v1 record; test: config_valid_modes_and_budget,
/// record_modes_and_optional_fields, schema_and_tokens.
enum class ExpertCboShadowMode : uint8_t { off = 0, minimal, summary, trace };

/// Explicit owner capability selection; never inferred from model name or
/// pointer. unknown/none are unsupported (no fake router). Unit: enum; source:
/// caller owning execution path; trigger: capability validation; consumer:
/// capability support gate and owner_kind record echo; decision: only actual
/// existing owners with safe-point observation/read hooks are supported;
/// test: capability_valid_and_unsupported, schema_and_tokens.
enum class ExpertCboShadowOwnerKind : uint8_t {
    unknown = 0,
    expert_tier,
    peer_experts,
    expert_cache,
    qwen4_tier_adapter,
    none,
};

/// Record availability. Unit: enum; source: evaluate_expert_cbo_shadow_record;
/// trigger: fail-closed capability/budget/generation/input gates; consumer:
/// consumer availability gate and renderer; decision: ok requires a coherent
/// proposal record, unavailable carries decisive reason only; test:
/// unavailable_matrix, record_tamper_validation, schema_and_tokens.
enum class ExpertCboShadowStatus : uint8_t { ok = 0, unavailable };

/// Closed proposal reason union over accepted CostReason and ExpertPlanReason
/// codes (lower-case helper form). Unit: enum; source: accepted reasons;
/// trigger: evaluation/reason mapping; consumer: reason_code/estimate_reason/
/// plan_reason rendering and explain decisions; decision: decisive code only,
/// never executor-only codes; test: reason_and_policy_tokens,
/// unavailable_matrix, schema_and_tokens.
enum class ExpertCboShadowReason : uint8_t {
    accept = 0,
    insufficient_stats,
    unsupported_layout,
    peer_unavailable,
    stale_generation,
    not_requested,
    legacy,
    no_gain,
    kv_pressure,
    link_pressure,
    cooldown,
    protected_expert,
    budget,
};

/// Stable lower-case mode token ("off", "minimal", "summary", "trace") or
/// "invalid" for out-of-domain enum values.
const char* cbo08_shadow_mode_token(ExpertCboShadowMode mode);
/// Stable owner token ("unknown", "expert_tier", ..., "qwen4_tier_adapter",
/// "none") or "invalid".
const char* cbo08_shadow_owner_token(ExpertCboShadowOwnerKind owner);
/// Stable status token ("ok"/"unavailable") or "invalid".
const char* cbo08_shadow_status_token(ExpertCboShadowStatus status);
/// Stable lower-case reason token (accepted helper lower-case form) or
/// "invalid"; ExpertCboShadowReason::protected_expert -> "protected".
const char* cbo08_shadow_reason_token(ExpertCboShadowReason reason);
/// Lower-case accepted CostReason helper token ("accept", ..., "not_requested")
/// or "invalid".
const char* cbo08_shadow_cost_reason_token(CostReason reason);
/// Lower-case accepted ExpertPlanReason helper token ("legacy", "accept",
/// "no_gain", ..., "protected", "budget") or "invalid".
const char* cbo08_shadow_plan_reason_token(ExpertPlanReason reason);
/// Lower-case accepted ExpertPlanPolicy helper token ("no_op", "legacy_lru",
/// "static_profile", "lfu", "decayed_heat", "cost_per_byte") or "invalid".
const char* cbo08_shadow_plan_policy_token(ExpertPlanPolicy policy);

/// Caller-filled capability facts at startup after model/adapter/memory-plan
/// resolution. Every field is mandatory and validated; no owner is guessed.
struct ExpertCboShadowCapabilityInput {
    /// Explicit owner kind; unit: enum; source: actual existing owner path;
    /// trigger: capability validation; consumer: support gate and record
    /// owner_kind; decision: unknown/none unsupported; test:
    /// capability_valid_and_unsupported, capability_malformed_failures.
    ExpertCboShadowOwnerKind owner_kind = ExpertCboShadowOwnerKind::unknown;
    /// Model identity safe token (<=128 chars of [A-Za-z0-9._:-]); unit:
    /// token ID; source: caller pinned model identity; trigger: capability
    /// token validation and record echo; consumer: provenance join; decision:
    /// malformed token fails closed; test: capability_malformed_failures,
    /// minimal_record_and_canonical_json.
    std::string model_id;
    /// Pack hash safe token; unit: token ID; source: caller pinned pack
    /// identity; trigger: capability token validation and record echo;
    /// consumer: provenance join; decision: malformed token fails closed;
    /// test: capability_malformed_failures, minimal_record_and_canonical_json.
    std::string pack_sha256;
    /// Engine commit safe token; unit: token ID; source: caller pinned engine
    /// identity; trigger: capability token validation and record echo;
    /// consumer: provenance join; decision: malformed token fails closed;
    /// test: capability_malformed_failures, minimal_record_and_canonical_json.
    std::string engine_commit;
    /// Topology hash safe token; unit: token ID; source: caller pinned
    /// topology identity; trigger: capability token validation and record
    /// echo; consumer: provenance join and stale guard; decision: malformed
    /// token fails closed; test: capability_malformed_failures,
    /// minimal_record_and_canonical_json.
    std::string topology_hash;
    /// Safe-point observation hook availability; unit: bool; source: caller
    /// actual owner path; trigger: capability support gate; consumer:
    /// supported flag/reason; decision: false -> insufficient_stats when owner
    /// itself is supported; test: capability_valid_and_unsupported.
    bool safe_point_observation = false;
    /// Read-only residency access availability; unit: bool; source: caller
    /// owner adapter path; trigger: capability support gate; consumer:
    /// supported flag/reason; decision: false -> insufficient_stats when owner
    /// itself is supported; test: capability_valid_and_unsupported.
    bool residency_read_access = false;
    /// Explicit supported phases (non-empty, unique, valid enum values);
    /// unit: list of phases; source: caller actual hook coverage; trigger:
    /// capability validation canonicalizes ascending phase order; consumer:
    /// support gate and phase-coverage decision; decision: empty/duplicate/
    /// invalid fails closed, uncovered phase makes record unavailable; test:
    /// capability_valid_and_unsupported, capability_malformed_failures,
    /// unavailable_matrix.
    std::vector<ExpertPhase> supported_phases;
};

/// Validated capability report. No failure path exposes partial output.
struct ExpertCboShadowCapability {
    /// Support decision; unit: bool; source: validated owner/hooks/phases;
    /// trigger: capability validation; consumer: evaluation gate; decision:
    /// true only for a real owner with both hooks and non-empty phases; test:
    /// capability_valid_and_unsupported.
    bool supported = false;
    /// Echoed owner kind; unit: enum; source: input owner_kind; trigger:
    /// capability validation; consumer: record owner_kind and report; decision:
    /// never inferred; test: capability_valid_and_unsupported.
    ExpertCboShadowOwnerKind owner_kind = ExpertCboShadowOwnerKind::unknown;
    /// Validated provenance tokens; unit: token IDs; source: input tokens;
    /// trigger: capability token validation; consumer: record provenance
    /// fields; decision: echoed only when safe; test:
    /// capability_malformed_failures, minimal_record_and_canonical_json.
    std::string model_id;
    /// Echoed pack hash token; unit: token ID; source: validated input
    /// pack_sha256; trigger: capability validation; consumer: record
    /// provenance join; decision: copied on accepted input, output reset on
    /// rejection; test: capability_malformed_failures,
    /// minimal_record_and_canonical_json.
    std::string pack_sha256;
    /// Echoed engine commit token; unit: token ID; source: validated input
    /// engine_commit; trigger: capability validation; consumer: record
    /// provenance join; decision: copied on accepted input, output reset on
    /// rejection; test: capability_malformed_failures,
    /// minimal_record_and_canonical_json.
    std::string engine_commit;
    /// Echoed topology hash token; unit: token ID; source: validated input
    /// topology_hash; trigger: capability validation; consumer: record
    /// provenance join and stale guard; decision: copied on accepted input,
    /// output reset on rejection; test: capability_malformed_failures,
    /// minimal_record_and_canonical_json.
    std::string topology_hash;
    /// Echoed hook flags; unit: bool; source: input flags; trigger:
    /// capability validation; consumer: diagnostics/report; decision: false
    /// makes supported false; test: capability_valid_and_unsupported.
    bool safe_point_observation = false;
    /// Read-only residency access flag; unit: bool; source: input
    /// residency_read_access; trigger: capability support gate; consumer:
    /// supported flag/reason; decision: false -> insufficient_stats for a real
    /// owner; test: capability_valid_and_unsupported.
    bool residency_read_access = false;
    /// Canonicalized supported phases (ascending ExpertPhase order); unit:
    /// phases; source: input phases; trigger: validation/dedup/sort; consumer:
    /// phase-coverage gate; decision: deterministic output; test:
    /// capability_valid_and_unsupported, capability_malformed_failures.
    std::vector<ExpertPhase> supported_phases;
    /// Capability decision reason; unit: enum; source: capability gates;
    /// trigger: capability validation; consumer: unavailable record reason on
    /// unsupported capability; decision: accept when supported, unsupported
    /// otherwise; test: capability_valid_and_unsupported.
    ExpertCboShadowReason reason = ExpertCboShadowReason::insufficient_stats;
};

/// All explicit caller shadow tunables/capacities/budget inputs. No field has a
/// policy default: zero/empty values fail closed when the mode is enabled.
struct ExpertCboShadowConfig {
    /// Exact config schema token required; unit: token; source: caller
    /// versioned config; trigger: version equality check; consumer: startup
    /// contract gate; decision: mismatch fails closed; test:
    /// config_malformed_failures, config_valid_modes_and_budget.
    std::string config_version;
    /// Selected mode; unit: enum; source: caller opt-in; trigger: config
    /// validation; consumer: enabled gate and record mode echo; decision: off
    /// disables without consuming tunables, minimal/summary/trace validate all
    /// fields; test: config_valid_modes_and_budget.
    ExpertCboShadowMode mode = ExpertCboShadowMode::off;
    /// Measured available bytes from the resolved engine memory plan; unit:
    /// bytes; source: caller memory-plan available budget at startup; trigger:
    /// positive check and effective budget derivation; consumer: effective
    /// stats budget and minimum-budget check; decision: zero/unknown fails
    /// closed when enabled; test: config_valid_modes_and_budget,
    /// config_malformed_failures.
    uint64_t available_stats_bytes = 0;
    /// Optional lower stats byte cap (0 = no lower cap); unit: bytes; source:
    /// caller optional config cap; trigger: cap <= available check and
    /// effective budget min; consumer: effective stats budget; decision: cap
    /// above measured availability fails closed; test:
    /// config_valid_modes_and_budget, config_malformed_failures.
    uint64_t max_stats_bytes = 0;
    /// Collector expert-row capacity; unit: rows; source: caller explicit
    /// config; trigger: positive check and row-storage budget accounting;
    /// consumer: minimum budget derivation and caller collector setup; decision:
    /// zero fails closed; test: config_valid_modes_and_budget,
    /// config_malformed_failures.
    uint64_t stats_capacity_rows = 0;
    /// Collector round-row capacity; unit: rows; source: caller explicit
    /// config; trigger: positive check and round-storage accounting; consumer:
    /// minimum budget derivation and caller collector setup; decision: zero
    /// fails closed; test: config_valid_modes_and_budget,
    /// config_malformed_failures.
    uint64_t stats_capacity_rounds = 0;
    /// Bounded pending/emitted record queue capacity; unit: records; source:
    /// caller explicit config; trigger: positive check and queue-budget
    /// accounting; consumer: minimum budget derivation; decision: zero fails
    /// closed; test: config_valid_modes_and_budget, config_malformed_failures.
    uint64_t max_records = 0;
    /// Maximum rendered record bytes for caller output budgeting; unit: bytes;
    /// source: caller explicit config; trigger: positive check and queue
    /// accounting; consumer: future durable writer bound and caller render
    /// max_bytes; decision: zero fails closed; test:
    /// config_valid_modes_and_budget, max_bytes_and_output_reset.
    uint64_t max_record_bytes = 0;
    /// Mandatory collector half-lives; unit: ns/rounds; source: caller
    /// explicit config; trigger: all four nonzero check; consumer: caller
    /// ExpertStatsCollector construction; decision: any zero fails closed;
    /// test: config_valid_modes_and_budget, config_malformed_failures.
    ExpertHeatConfig heat{};
    /// Mandatory demand-fit parameters; unit: mixed (documented per field in
    /// expert_cost_estimator.hpp); source: caller/replay-fitted values;
    /// trigger: forecast-equivalent finite/range/weight/horizon/cold checks;
    /// consumer: caller forecast_demand_from_stats; decision: invalid fails
    /// closed; test: config_valid_modes_and_budget, config_malformed_failures.
    DemandFitParams demand{};
    /// Mandatory cost estimator config; unit: ratio; source: caller explicit
    /// value; trigger: min_confidence (0,1] check; consumer: caller
    /// estimate_route_cost/estimate_round_cost; decision: invalid fails closed;
    /// test: config_valid_modes_and_budget, config_malformed_failures.
    CostEstimatorConfig estimator{};
    /// Mandatory planner config; unit: mixed (documented per field in
    /// expert_placement_planner.hpp); source: caller/replay-fitted values;
    /// trigger: planner-equivalent policy/capacity/shortlist/hysteresis/weights
    /// checks; consumer: caller plan_expert_residency; decision: invalid fails
    /// closed; test: config_valid_modes_and_budget, config_malformed_failures.
    ExpertPlanConfig plan{};
};

/// Validated config plus derived bounded budget values.
struct ExpertCboShadowValidatedConfig {
    /// Whether shadow is enabled (mode != off); unit: bool; source: validated
    /// config; trigger: config validation; consumer: config gate; decision:
    /// false means no shadow record; test: config_valid_modes_and_budget.
    bool enabled = false;
    /// Validated mode; unit: enum; source: config.mode; trigger: config
    /// validation; consumer: record mode echo; decision: off disables; test:
    /// config_valid_modes_and_budget.
    ExpertCboShadowMode mode = ExpertCboShadowMode::off;
    /// Effective stats budget min(available, nonzero cap); unit: bytes; source:
    /// validated config; trigger: validation derivation; consumer: record
    /// stats_budget_bytes and allocation check; decision: zero when disabled;
    /// test: config_valid_modes_and_budget.
    uint64_t effective_stats_budget_bytes = 0;
    /// Minimum required budget: two table copies (collector + one immutable
    /// snapshot over rows/rounds element sizes) plus max_records *
    /// max_record_bytes; unit: bytes; source: validated capacities/sizes;
    /// trigger: validation accounting; consumer: budget sufficiency gate;
    /// decision: effective budget below this fails closed; test:
    /// config_valid_modes_and_budget, config_malformed_failures.
    uint64_t minimum_stats_budget_bytes = 0;
    /// Validated copy of config; unit: struct; source: input config; trigger:
    /// config validation; consumer: callers reading validated tunables;
    /// decision: only returned after full validation; test:
    /// config_valid_modes_and_budget.
    ExpertCboShadowConfig config{};
};

/// Pure evaluation inputs built by a caller at a safe point from existing
/// owners and accepted pure estimator/planner outputs. No pointers or owner
/// state are stored; optional fields distinguish unknown from measured zero.
struct ExpertCboShadowEvaluationInput {
    /// Raw config validated inside evaluation; unit: struct; source: caller
    /// config; trigger: config validation; consumer: budget/mode gates;
    /// decision: invalid/off fails closed; test: minimal_record_and_canonical_json,
    /// config_malformed_failures.
    ExpertCboShadowConfig config{};
    /// Raw capability facts validated inside evaluation; unit: struct; source:
    /// caller owner facts; trigger: capability validation; consumer: capability
    /// gate and provenance echo; decision: unsupported yields unavailable
    /// record, malformed fails closed; test: unavailable_matrix,
    /// capability_malformed_failures.
    ExpertCboShadowCapabilityInput capability{};
    /// Run identity safe token; unit: token ID; source: caller benchmark run;
    /// trigger: safe-token validation; consumer: record run_id join (by run_id
    /// plus compatible model/engine/topology tokens; RunSummary has no
    /// generation column); decision: malformed fails closed; test:
    /// record_tamper_validation, minimal_record_and_canonical_json.
    std::string run_id;
    /// Monotonic record counter; unit: records; source: caller safe-point
    /// sequence; trigger: >0 check; consumer: record record_seq deterministic
    /// order; decision: zero fails closed; test: record_tamper_validation,
    /// minimal_record_and_canonical_json.
    uint64_t record_seq = 0;
    /// Evaluated phase; unit: enum; source: caller safe-point context; trigger:
    /// valid enum and supported-phase check; consumer: record phase and phase
    /// gate; decision: unsupported phase yields unavailable unsupported_layout;
    /// test: unavailable_matrix, record_tamper_validation.
    ExpertPhase phase = ExpertPhase::decode;
    /// Observed stats snapshot generation; unit: generation; source:
    /// StatsSnapshot.generation; trigger: positive/equality gate; consumer:
    /// record stats_generation and stale gate; decision: zero/mismatch ->
    /// unavailable stale_generation; test: unavailable_matrix.
    uint64_t stats_generation = 0;
    /// Observed stats reset epoch; unit: epoch; source: StatsSnapshot.epoch;
    /// trigger: equality gate; consumer: record stats_epoch and stale gate;
    /// decision: mismatch -> unavailable stale_generation; test:
    /// unavailable_matrix.
    uint64_t stats_epoch = 0;
    /// Expected stats generation; unit: generation; source: caller safe-point
    /// request; trigger: equality gate; consumer: stale gate; decision:
    /// zero/mismatch -> unavailable stale_generation; test: unavailable_matrix,
    /// record_tamper_validation.
    uint64_t expected_stats_generation = 0;
    /// Expected stats epoch; unit: epoch; source: caller safe-point request;
    /// trigger: equality gate; consumer: stale gate; decision: mismatch ->
    /// unavailable stale_generation; test: unavailable_matrix.
    uint64_t expected_stats_epoch = 0;
    /// Observed budget generation; unit: generation; source: caller budget
    /// snapshot; trigger: positive/equality gate; consumer: record
    /// budget_generation and stale gate; decision: zero/mismatch -> unavailable
    /// stale_generation; test: unavailable_matrix.
    uint64_t budget_generation = 0;
    /// Expected budget generation; unit: generation; source: caller budget
    /// request; trigger: equality gate; consumer: stale gate; decision:
    /// zero/mismatch -> unavailable stale_generation; test: unavailable_matrix,
    /// record_tamper_validation.
    uint64_t expected_budget_generation = 0;
    /// Observed placement generation; unit: generation; source: caller owner
    /// projection/read adapter; trigger: positive/equality gate; consumer:
    /// record placement_generation and stale gate; decision: zero/mismatch ->
    /// unavailable stale_generation; test: unavailable_matrix.
    uint64_t placement_generation = 0;
    /// Expected placement generation; unit: generation; source: caller safe
    /// point expectation; trigger: equality gate; consumer: stale gate;
    /// decision: zero/mismatch -> unavailable stale_generation; test:
    /// unavailable_matrix, record_tamper_validation.
    uint64_t expected_placement_generation = 0;
    /// Current allocated stats bytes; unit: bytes; source: caller collector
    /// allocated_bytes/snapshot budget accounting; trigger: <= effective
    /// budget check; consumer: record stats_allocated_bytes and budget gate;
    /// decision: over budget -> unavailable budget with stats_degraded true;
    /// test: unavailable_matrix.
    uint64_t stats_allocated_bytes = 0;
    /// Current collector overflow count; unit: events; source: StatsSnapshot/
    /// collector overflow metadata; trigger: zero check; consumer: record
    /// stats_overflow_count and degraded gate; decision: nonzero -> unavailable
    /// insufficient_stats with stats_degraded true; test: unavailable_matrix.
    uint64_t stats_overflow_count = 0;
    /// Estimate reason echo; unit: accepted enum; source: caller/round
    /// estimate; trigger: valid enum and round reason consistency; consumer:
    /// record estimate_reason and unavailable mapping; decision: accept
    /// requires supplied estimate outputs; test: unavailable_matrix,
    /// reason_and_policy_tokens.
    CostReason estimate_reason = CostReason::not_requested;
    /// Plan reason echo; unit: accepted enum; source: caller/plan; trigger:
    /// valid enum and plan reason consistency; consumer: record plan_reason and
    /// reason mapping; decision: absent plan requires an unavailable plan
    /// reason when estimates exist; test: unavailable_matrix,
    /// reason_and_policy_tokens.
    ExpertPlanReason plan_reason = ExpertPlanReason::legacy;
    /// Accepted route estimate for confidence/fallback; unit: struct; source:
    /// accepted estimate_route_cost; trigger: must be present and valid with
    /// round estimate; consumer: confidence/low_confidence_fallback mapping;
    /// decision: unknown confidence is never defaulted to zero; test:
    /// minimal_record_and_canonical_json, unavailable_matrix.
    std::optional<RouteCostEstimate> route_estimate;
    /// Accepted round estimate for critical path/transfer bytes; unit:
    /// struct; source: accepted estimate_round_cost; trigger: must be present
    /// and valid with route estimate; consumer: predicted_critical_path_ns and
    /// predicted_transfer_bytes; decision: absent -> unavailable; test:
    /// minimal_record_and_canonical_json, unavailable_matrix.
    std::optional<RoundCostEstimate> round_estimate;
    /// Accepted proposal plan; unit: struct; source: accepted
    /// plan_expert_residency; trigger: valid and generation-echo consistency;
    /// consumer: predicted net gain/admitted/evicted/changed/policy; decision:
    /// proposal only, never applied; test: minimal_record_and_canonical_json,
    /// unavailable_matrix.
    std::optional<ExpertPlan> plan;
    /// Measured emitted tokens from external benchmark RunSummary; unit:
    /// tokens; source: caller measured counter; trigger: optional presence only;
    /// consumer: record emitted_tokens and throughput join; decision: absent
    /// when unmeasured, explicit 0 when measured zero; test:
    /// record_modes_and_optional_fields.
    std::optional<uint64_t> emitted_tokens;
    /// External observed critical-path ns; unit: ns; source: caller measured
    /// benchmark value; trigger: requires ok record and finite nonnegative;
    /// consumer: accepted report_prediction_error; decision: absent when
    /// unmeasured, 0 valid measured zero; test: analyze_prediction_error.
    std::optional<double> observed_critical_path_ns;
};

/// Validated proposal-only record. No predicted field is emitted unless status
/// is ok. Stats budget fields and provenance are always present.
struct ExpertCboShadowRecord {
    /// Selected enabled mode; unit: enum; source: validated config; trigger:
    /// evaluation; consumer: renderer; decision: off rejected; test:
    /// record_modes_and_optional_fields.
    ExpertCboShadowMode mode = ExpertCboShadowMode::off;
    /// Explicit owner kind; unit: enum; source: validated capability; trigger:
    /// evaluation; consumer: renderer; decision: never inferred; test:
    /// unavailable_matrix, minimal_record_and_canonical_json.
    ExpertCboShadowOwnerKind owner_kind = ExpertCboShadowOwnerKind::unknown;
    /// Availability status; unit: enum; source: evaluation gates; trigger:
    /// evaluation; consumer: renderer and consumers; decision: fail closed;
    /// test: unavailable_matrix, record_tamper_validation.
    ExpertCboShadowStatus status = ExpertCboShadowStatus::unavailable;
    /// Decisive reason code; unit: enum; source: accepted reason mapping;
    /// trigger: evaluation; consumer: renderer and decision log; decision:
    /// closed union without executor-only codes; test: reason_and_policy_tokens,
    /// unavailable_matrix.
    ExpertCboShadowReason reason = ExpertCboShadowReason::insufficient_stats;
    /// Estimate reason; unit: enum; source: accepted CostReason; trigger:
    /// evaluation; consumer: renderer; decision: always present; test:
    /// reason_and_policy_tokens.
    CostReason estimate_reason = CostReason::not_requested;
    /// Plan reason; unit: enum; source: accepted ExpertPlanReason; trigger:
    /// evaluation; consumer: renderer; decision: always present; test:
    /// reason_and_policy_tokens.
    ExpertPlanReason plan_reason = ExpertPlanReason::legacy;
    /// Provenance tokens; unit: safe token IDs; source: capability/evaluation;
    /// trigger: validation; consumer: renderer/join; decision: safe tokens
    /// only; test: minimal_record_and_canonical_json, record_tamper_validation.
    std::string run_id;
    /// Model identity provenance token; unit: token ID; source: validated
    /// capability; trigger: record build and render validation; consumer:
    /// renderer provenance join; decision: safe token required; test:
    /// minimal_record_and_canonical_json, record_tamper_validation,
    /// record_modes_and_optional_fields.
    std::string model_id;
    /// Pack hash provenance token; unit: token ID; source: validated
    /// capability; trigger: record build and render validation; consumer:
    /// renderer provenance join; decision: safe token required; test:
    /// minimal_record_and_canonical_json, record_tamper_validation.
    std::string pack_sha256;
    /// Engine commit provenance token; unit: token ID; source: validated
    /// capability; trigger: record build and render validation; consumer:
    /// renderer provenance join; decision: safe token required; test:
    /// minimal_record_and_canonical_json, record_tamper_validation.
    std::string engine_commit;
    /// Topology hash provenance token; unit: token ID; source: validated
    /// capability; trigger: record build and render validation; consumer:
    /// renderer provenance join and stale guard; decision: safe token
    /// required; test: minimal_record_and_canonical_json,
    /// record_tamper_validation.
    std::string topology_hash;
    /// Monotonic record counter; unit: records; source: input; trigger: >0
    /// validation; consumer: renderer deterministic order; decision:
    /// nondecreasing caller sequence; test: record_tamper_validation.
    uint64_t record_seq = 0;
    /// Observed/coherent generations and epoch; unit: counters; source:
    /// evaluation inputs; trigger: consistency gates; consumer: renderer/stale
    /// join; decision: ok requires positive generations and matched epoch; test:
    /// unavailable_matrix, record_tamper_validation.
    uint64_t stats_generation = 0;
    /// Observed stats epoch; unit: epoch number; source: evaluation input;
    /// trigger: epoch equality gate; consumer: stale guard and renderer;
    /// decision: mismatch -> unavailable, zero allowed as collector initial
    /// epoch; test: unavailable_matrix, minimal_record_and_canonical_json,
    /// record_tamper_validation.
    uint64_t stats_epoch = 0;
    /// Observed budget generation; unit: counter; source: evaluation input;
    /// trigger: positive and equality gates; consumer: stale guard and
    /// renderer; decision: zero/mismatch -> unavailable; test:
    /// unavailable_matrix, minimal_record_and_canonical_json,
    /// record_tamper_validation.
    uint64_t budget_generation = 0;
    /// Observed placement generation; unit: counter; source: evaluation
    /// input; trigger: positive and equality gates; consumer: stale guard and
    /// renderer; decision: zero/mismatch -> unavailable; test:
    /// unavailable_matrix, minimal_record_and_canonical_json,
    /// record_tamper_validation.
    uint64_t placement_generation = 0;
    /// Evaluation phase; unit: enum; source: input; trigger: valid enum;
    /// consumer: renderer/grouping; decision: phase separation; test:
    /// unavailable_matrix.
    ExpertPhase phase = ExpertPhase::decode;
    /// Effective stats budget; unit: bytes; source: validated config; trigger:
    /// evaluation; consumer: renderer/budget proof; decision: >0; test:
    /// minimal_record_and_canonical_json.
    uint64_t stats_budget_bytes = 0;
    /// Allocated stats bytes; unit: bytes; source: capsule collector budget
    /// accounting; trigger: evaluation; consumer: renderer/budget gate;
    /// decision: >budget => unavailable/degraded; test: unavailable_matrix.
    uint64_t stats_allocated_bytes = 0;
    /// Overflow events; unit: events; source: accepted collector metadata;
    /// trigger: evaluation; consumer: renderer/degraded gate; decision:
    /// nonzero => unavailable/degraded; test: unavailable_matrix.
    uint64_t stats_overflow_count = 0;
    /// Degraded flag; unit: bool; source: derived overflow or budget breach;
    /// trigger: evaluation/validation; consumer: renderer/budget decision;
    /// decision: exactly (overflow>0 || allocated>budget); test:
    /// unavailable_matrix, record_tamper_validation.
    bool stats_degraded = false;
    /// Presence marker for predicted/plan fields; unit: bool; source: status;
    /// trigger: evaluation/validation; consumer: renderer; decision: true iff
    /// status ok; test: record_tamper_validation.
    bool has_estimate_fields = false;
    /// Accepted plan policy proposal; unit: enum; source: ExpertPlan.policy;
    /// trigger: evaluation/validation; consumer: renderer plan_policy; decision:
    /// proposal only; test: minimal_record_and_canonical_json.
    ExpertPlanPolicy plan_policy = ExpertPlanPolicy::no_op;
    /// Proposed change flag; unit: bool; source: ExpertPlan.changed; trigger:
    /// evaluation; consumer: renderer; decision: never applied; test:
    /// minimal_record_and_canonical_json.
    bool plan_changed = false;
    /// Predicted critical-path ns; unit: ns; source:
    /// RoundCostEstimate.critical_path_ns; trigger: evaluation; consumer:
    /// renderer/Pareto; decision: finite >=0, absent on unavailable; test:
    /// minimal_record_and_canonical_json, analyze_prediction_error.
    double predicted_critical_path_ns = 0.0;
    /// Predicted net gain ns; unit: ns; source: ExpertPlan.net_gain_ns;
    /// trigger: evaluation; consumer: renderer/Pareto; decision: finite only;
    /// test: minimal_record_and_canonical_json.
    double predicted_net_gain_ns = 0.0;
    /// Predicted transfer bytes; unit: bytes; source:
    /// RoundCostEstimate.total_transfer_bytes; trigger: evaluation; consumer:
    /// renderer/capacity report; decision: finite >=0; test:
    /// minimal_record_and_canonical_json.
    double predicted_transfer_bytes = 0.0;
    /// Predicted admitted bytes; unit: bytes; source: ExpertPlan.admitted_bytes;
    /// trigger: evaluation; consumer: renderer; decision: proposal only; test:
    /// minimal_record_and_canonical_json.
    uint64_t predicted_admitted_bytes = 0;
    /// Predicted evicted bytes; unit: bytes; source: ExpertPlan.evicted_bytes;
    /// trigger: evaluation; consumer: renderer; decision: proposal only; test:
    /// minimal_record_and_canonical_json.
    uint64_t predicted_evicted_bytes = 0;
    /// Route confidence; unit: ratio [0,1]; source: RouteCostEstimate.confidence;
    /// trigger: evaluation; consumer: renderer/fallback accounting; decision:
    /// explicit input, never invented; test: minimal_record_and_canonical_json.
    double confidence = 0.0;
    /// Conservative fallback used flag; unit: bool; source:
    /// RouteCostEstimate.low_confidence_fallback OR round reason
    /// insufficient_stats; trigger: evaluation; consumer: renderer; decision:
    /// diagnostics only; test: minimal_record_and_canonical_json,
    /// analyze_prediction_error.
    bool low_confidence_fallback = false;
    /// External measured emitted tokens; unit: tokens; source: RunSummary join;
    /// trigger: optional presence; consumer: renderer/throughput join; decision:
    /// absent when unmeasured; test: record_modes_and_optional_fields.
    std::optional<uint64_t> emitted_tokens;
    /// External observed critical-path ns; unit: ns; source: caller measurement;
    /// trigger: optional; consumer: renderer/ANALYZE; decision: absent when
    /// unmeasured; test: analyze_prediction_error.
    std::optional<double> observed_critical_path_ns;
    /// Prediction signed error ns; unit: ns; source: accepted
    /// report_prediction_error.signed_error_ns; trigger: observed present;
    /// consumer: renderer/ANALYZE bias; decision: present iff observed present;
    /// test: analyze_prediction_error, record_tamper_validation.
    std::optional<double> prediction_error_ns;
    /// Whether relative error is defined; unit: bool; source: accepted
    /// report_prediction_error.relative_defined; trigger: observed present;
    /// consumer: renderer; decision: presence matches observed; test:
    /// analyze_prediction_error, record_tamper_validation.
    std::optional<bool> relative_defined;
    /// Relative absolute error; unit: ratio; source: accepted
    /// report_prediction_error.relative_error; trigger: observed>0 finite;
    /// consumer: renderer/ANALYZE; decision: present iff relative_defined true;
    /// test: analyze_prediction_error, record_tamper_validation.
    std::optional<double> relative_error;
};

/// Validate capability facts without guessing an owner. Returns false with
/// token-free err and cleared out on malformed token/phase/owner enum; returns
/// true with supported=false for well-formed unsupported owners/hooks.
bool validate_expert_cbo_shadow_capability(const ExpertCboShadowCapabilityInput& input,
                                           ExpertCboShadowCapability& out, std::string& err);

/// Validate explicit shadow config and derive bounded budget. mode=off is a
/// valid disabled config (only the schema token is checked); enabled modes
/// require every tunable/capacity and sufficient measured available budget.
/// Returns false with token-free err and cleared out on any malformed input.
bool validate_expert_cbo_shadow_config(const ExpertCboShadowConfig& config,
                                       ExpertCboShadowValidatedConfig& out, std::string& err);

/// Build one proposal-only shadow record from validated config/capability and
/// accepted pure outputs at a safe point. Absent optional measurements remain
/// absent; runtime inconsistencies degrade/fail closed; malformed inputs return
/// false with token-free err and cleared out. Never mutates inputs or owners.
bool evaluate_expert_cbo_shadow_record(const ExpertCboShadowEvaluationInput& input,
                                       ExpertCboShadowRecord& out, std::string& err);

/// Validate record invariants for canonical rendering. Returns false with
/// token-free err on malformed/tampered/inconsistent records.
bool validate_expert_cbo_shadow_record(const ExpertCboShadowRecord& record, std::string& err);

/// Render one canonical cbo08-shadow-explain-v1 JSON object (single line, no
/// trailing newline) with fixed key order, escaped strings and finite-only
/// numbers. max_bytes must be positive and bounds the complete output. On any
/// failure clears out and sets token-free err. Pure in-memory, no file I/O.
bool render_expert_cbo_shadow_record_json(const ExpertCboShadowRecord& record, size_t max_bytes,
                                          std::string& out, std::string& err);

/// Convenience pure evaluation + canonical rendering into one bounded string.
bool render_expert_cbo_shadow_json(const ExpertCboShadowEvaluationInput& input, size_t max_bytes,
                                   std::string& out, std::string& err);

}  // namespace basalt::core
