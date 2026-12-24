// include/basalt/core/cbo07_trace_fixture.hpp - deterministic synthetic CBO-07 C1-C8 and agent-workload trace fixtures.
//
// Partial CBO-07 CPU-only fixture/schema step: builds canonical cbo-trace-events-csv-v1
// synthetic TraceLogs covering the C1-C8 concurrency regimes and the workload patterns
// named in spec §6.2/§8.1: correlated vs disjoint expert sets, short agent phases,
// read->write switches, tool pauses/active-time gaps, interleaved agents, equalized vs
// variable timing and decode-only vs context/verify phase mixes.
//
// Every value is synthetic and dry-only: these are NOT recorded hardware traces and no
// throughput/TPS, latency, critical-path or calibration claim is made. No placement
// decision, runtime hook, residency state or hidden policy parameter is added here.
// Callers pass the produced log to the existing CBO-04 replay and CBO-07 ablation/fit
// helpers with their own split, bounds, catalog and policy candidate parameters.
#pragma once

#include "basalt/core/trace_event_codec.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::core {

/// Schema identifier for the synthetic trace fixture contract.
const char* cbo07_trace_fixture_schema_version();

/// Concurrency regime label C1..C8 (1..8 active agent slots in the synthetic stream).
/// Unit: enum; source: caller spec; trigger: fixture invocation; consumer: active-slot
/// count and per-agent expert-block assignment; test: all_regimes_roundtrip_and_slots.
enum class CboConcurrencyRegime : uint8_t { c1, c2, c3, c4, c5, c6, c7, c8 };

const char* cbo_concurrency_regime_name(CboConcurrencyRegime regime);
bool cbo_concurrency_regime_from_name(std::string_view name, CboConcurrencyRegime& out);
/// Active agent slot count 1..8 for a valid regime; returns 0 for an invalid value.
uint32_t cbo_concurrency_slots(CboConcurrencyRegime regime);

/// Expert-set locality across requests/agents. Unit: enum; source: caller spec; trigger:
/// fixture invocation; consumer: expert-pool selection (correlated shared hot pool vs
/// disjoint per-agent blocks); test: correlated_vs_disjoint_experts.
/// - correlated: 80% hot-pool draws plus non-hot draws from the secondary/global pool.
/// - disjoint: each agent slot owns a non-overlapping per-agent block (see shape);
///   requires enough experts per slot and fails closed in validation otherwise.
enum class CboExpertLocality : uint8_t { correlated, disjoint };

const char* cbo_expert_locality_name(CboExpertLocality locality);
bool cbo_expert_locality_from_name(std::string_view name, CboExpertLocality& out);

/// Request/round workload shape. Unit: enum; source: caller spec; trigger: fixture
/// invocation; consumer: expert-pool grouping and agent interleaving rule; test:
/// shape_patterns_are_distinct and write_switch_and_short_phase_blocks.
/// - steady: same locality pool (or agent block) for every request.
/// - short_agent_phases: topic window switches every two requests (block rotated by
///   phase group for disjoint).
/// - write_switches: first half of requests is read pool, second half write pool;
///   verify/draft phases of context/verify mixes always use the write pool. For
///   disjoint locality both pools are non-overlapping halves of each agent block, so
///   disjoint write_switches requires block_size >= 2 (experts_per_layer >= 2*slots).
/// - interleaved_agents: consecutive requests/rounds rotate across agent slots; with
///   correlated locality alternating requests use primary vs secondary expert pools.
/// Disjoint blocks are non-overlapping for all slots (experts_per_layer >= slots) and
/// each round picks 1..min(3, available pool size) distinct experts inside the pool.
enum class CboWorkloadShape : uint8_t {
    steady,
    short_agent_phases,
    write_switches,
    interleaved_agents,
};

const char* cbo_workload_shape_name(CboWorkloadShape shape);
bool cbo_workload_shape_from_name(std::string_view name, CboWorkloadShape& out);

/// Synthetic elapsed-time timing profile. Unit: enum; source: caller spec; trigger:
/// fixture invocation; consumer: elapsed_ns increments and tool-pause gaps; test:
/// timing_pauses_vs_equalized.
/// - equalized_speed: constant 1000 ns per round, no idle/tool pause gaps.
/// - active_time_pauses: variable 500..999 ns per round plus a 1 s tool pause at every
///   third request boundary with no rounds emitted during the pause.
enum class CboTimingMode : uint8_t { equalized_speed, active_time_pauses };

const char* cbo_timing_mode_name(CboTimingMode timing);
bool cbo_timing_mode_from_name(std::string_view name, CboTimingMode& out);

/// Request phase mix. Unit: enum; source: caller spec; trigger: fixture invocation;
/// consumer: emitted round phases per request/layer; test: phase_mix.
/// - decode_only: ExpertPhase::decode rounds only.
/// - context_verify: prefill, decode, verify and draft rounds per request/layer.
enum class CboPhaseMix : uint8_t { decode_only, context_verify };

const char* cbo_phase_mix_name(CboPhaseMix mix);
bool cbo_phase_mix_from_name(std::string_view name, CboPhaseMix& out);

/// Caller-supplied fixture specification. Every field is caller-controlled; the member
/// initializers below are explicit deterministic library defaults (zero counts still
/// fail validation). No hidden split, capacity or policy parameter lives in the generator.
/// Capability rule: disjoint locality requires experts_per_layer >= slots, and disjoint
/// write_switches requires experts_per_layer / slots >= 2; impossible specs fail closed.
/// - regime: unit enum C1..C8; source caller; trigger fixture; consumer active-slot
///   width 1..8 and per-agent disjoint blocks; test all_regimes_roundtrip_and_slots.
/// - locality: unit enum; source caller; trigger fixture; consumer expert selection
///   pool; test correlated_vs_disjoint_experts.
/// - shape: unit enum; source caller; trigger fixture; consumer request/round expert
///   pooling; test shape_patterns_are_distinct.
/// - timing: unit enum; source caller; trigger fixture; consumer elapsed_ns increments
///   and tool-pause gaps; test timing_pauses_vs_equalized.
/// - phase_mix: unit enum; source caller; trigger fixture; consumer emitted phases;
///   test phase_mix.
/// - requests: unit requests, > 0; source caller; trigger fixture; consumer request_seq
///   range 1..requests and trace size; test validation_errors_reset_outputs.
/// - layers: unit layers, > 0; source caller; trigger fixture; consumer layer_id range
///   0..layers-1; test validation_errors_reset_outputs.
/// - experts_per_layer: unit experts per layer, > 0; source caller; trigger fixture;
///   consumer expert_id range 0..experts_per_layer-1 and pool sizes; test
///   review_limits_and_bounds.
/// - seed: unit caller seed; source caller; trigger SplitMix64 initialization; consumer
///   deterministic synthetic choices (rows/expert draws/timing jitter); test
///   determinism_and_seed_sensitivity.
struct Cbo07TraceFixtureSpec {
    /// §8.4 synthetic concurrency regime input; unit enum regime C1 to C8; source: caller
    /// Cbo07TraceFixtureSpec field; trigger: validate_spec and make_cbo07_trace_fixture
    /// invocation; consumer: cbo_concurrency_slots active-slot width and disjoint_pool
    /// per-agent expert block assignment; test names_and_regimes,
    /// all_regimes_roundtrip_and_slots, disjoint_pool_containment_and_capability.
    CboConcurrencyRegime regime = CboConcurrencyRegime::c1;
    /// §8.4 expert-set locality input; unit enum locality correlated or disjoint; source:
    /// caller Cbo07TraceFixtureSpec field; trigger: validate_spec and
    /// make_cbo07_trace_fixture invocation; consumer: pick_expert correlated hot and
    /// global pools or disjoint_pool per-agent block selection; test
    /// correlated_vs_disjoint, disjoint_pool_containment_and_capability.
    CboExpertLocality locality = CboExpertLocality::correlated;
    /// §8.4 workload shape input; unit enum workload shape steady, short_agent_phases,
    /// write_switches or interleaved_agents; source: caller Cbo07TraceFixtureSpec field;
    /// trigger: validate_spec and make_cbo07_trace_fixture invocation; consumer:
    /// pick_expert and disjoint_pool request, layer and phase expert-pool grouping; test
    /// short_phases_and_write_switches, interleaved_agents, correlated_vs_disjoint.
    CboWorkloadShape shape = CboWorkloadShape::steady;
    /// §8.4 timing profile input; unit enum timing mode equalized_speed or
    /// active_time_pauses; source: caller Cbo07TraceFixtureSpec field; trigger:
    /// validate_spec and make_cbo07_trace_fixture invocation; consumer: elapsed_ns
    /// per-round increment and tool-pause gap insertion; test
    /// timing_pauses_vs_equalized.
    CboTimingMode timing = CboTimingMode::equalized_speed;
    /// §8.4 phase mix input; unit enum phase mix decode_only or context_verify; source:
    /// caller Cbo07TraceFixtureSpec field; trigger: validate_spec and
    /// make_cbo07_trace_fixture invocation; consumer: phases_for emitted round phases
    /// per request and layer; test phase_mix.
    CboPhaseMix phase_mix = CboPhaseMix::decode_only;
    /// §8.4 synthetic request count; unit request count greater than zero; source:
    /// caller Cbo07TraceFixtureSpec field; trigger: validate_spec and
    /// make_cbo07_trace_fixture invocation; consumer: request loop request_seq range 1
    /// to requests and write_switches read-half split; test
    /// validation_errors_reset_outputs, short_phases_and_write_switches.
    uint32_t requests = 0;
    /// §8.4 synthetic layer count; unit layer count greater than zero; source: caller
    /// Cbo07TraceFixtureSpec field; trigger: validate_spec and
    /// make_cbo07_trace_fixture invocation; consumer: layer_id range 0 to layers minus
    /// one and interleaved_agents layer rotation; test
    /// validation_errors_reset_outputs, interleaved_agents.
    uint32_t layers = 0;
    /// §8.4 synthetic experts per layer; unit experts per layer greater than zero;
    /// source: caller Cbo07TraceFixtureSpec field; trigger: validate_spec and
    /// make_cbo07_trace_fixture invocation; consumer: expert_id range 0 to
    /// experts_per_layer minus one, pool sizes and disjoint capability limits; test
    /// disjoint_pool_containment_and_capability, validation_errors_reset_outputs.
    uint32_t experts_per_layer = 0;
    /// §8.4 deterministic seed input; unit uint64 caller seed; source: caller
    /// Cbo07TraceFixtureSpec field; trigger: SplitMix64 state mix in
    /// make_cbo07_trace_fixture and identity run_id suffix; consumer: deterministic
    /// row, expert and timing jitter choices with expert-derived tier assignment and
    /// fixture identity; test determinism_and_seed_sensitivity.
    uint64_t seed = 0;
};

/// Generated fixture metadata. Every field is synthetic provenance, never a hardware
/// measurement.
/// - identity: TraceIdentity; source deterministic from spec; trigger fixture; consumer
///   trace codec/replay expectation; test determinism_and_seed_sensitivity.
/// - label: safe ASCII token `cbo07-<regime>-<locality>-<shape>-<timing>-<phasemix>`;
///   source fixture; trigger fixture; consumer run_id/source_label; test
///   labels_and_identity_tokens. Empty only for an invalid spec.
/// - synthetic_fixture: unit bool, always true for a valid generation; source fixture;
///   trigger fixture; consumer report/CLI synthetic caveat; test labels_and_identity_tokens.
/// - concurrency_slots/request_count/layer_count/experts_per_layer: unit slots/requests/
///   layers/experts; source fixture echo of spec; trigger fixture; consumer caller
///   catalog construction and test bounds; test all_regimes_roundtrip_and_slots.
struct Cbo07TraceFixtureInfo {
    /// §8.4 synthetic trace identity metadata; unit TraceIdentity struct of safe
    /// synthetic tokens; source: cbo07_trace_fixture_identity from spec label and seed;
    /// trigger: successful make_cbo07_trace_fixture invocation; consumer: trace codec
    /// and replay expectation identity binding; test determinism_and_seed_sensitivity,
    /// all_regimes_roundtrip_and_slots.
    TraceIdentity identity;
    /// §8.4 canonical fixture label; unit safe ASCII fixture label token; source:
    /// cbo07_trace_fixture_label from spec; trigger: successful
    /// make_cbo07_trace_fixture invocation; consumer: replay and ablation source_label
    /// input; test names_and_regimes, all_regimes_roundtrip_and_slots.
    std::string label;
    /// §8.4 synthetic provenance marker; unit bool always true for a valid generation;
    /// source: fixture generator; trigger: successful make_cbo07_trace_fixture
    /// invocation; consumer: caller metadata and synthetic fixture test checks; test
    /// all_regimes_roundtrip_and_slots, validation_errors_reset_outputs.
    bool synthetic_fixture = true;
    /// §8.4 active concurrency slot count; unit active agent slots count 1 to 8;
    /// source: cbo_concurrency_slots of spec regime; trigger: successful
    /// make_cbo07_trace_fixture invocation; consumer: caller metadata and slot bound
    /// checks in tests; test all_regimes_roundtrip_and_slots,
    /// disjoint_pool_containment_and_capability.
    uint32_t concurrency_slots = 0;
    /// §8.4 echoed request count; unit requests count; source: spec requests echo;
    /// trigger: successful make_cbo07_trace_fixture invocation; consumer: caller
    /// metadata and request_count echo checks; test determinism_and_seed_sensitivity,
    /// all_regimes_roundtrip_and_slots.
    uint32_t request_count = 0;
    /// §8.4 echoed layer count; unit layers count; source: spec layers echo; trigger:
    /// successful make_cbo07_trace_fixture invocation; consumer: caller metadata and
    /// layer_count echo checks; test validation_errors_reset_outputs,
    /// all_regimes_roundtrip_and_slots.
    uint32_t layer_count = 0;
    /// §8.4 echoed experts per layer; unit experts per layer count; source: spec
    /// experts_per_layer echo; trigger: successful make_cbo07_trace_fixture invocation;
    /// consumer: caller metadata and experts_per_layer echo checks; test
    /// disjoint_pool_containment_and_capability, all_regimes_roundtrip_and_slots.
    uint32_t experts_per_layer = 0;
};

/// Safe canonical fixture label for a valid spec; returns an empty string when the spec
/// has an invalid enum value or a zero requests/layers/experts_per_layer field.
std::string cbo07_trace_fixture_label(const Cbo07TraceFixtureSpec& spec);

/// Deterministic synthetic identity for the spec label and seed (always safe tokens).
TraceIdentity cbo07_trace_fixture_identity(const Cbo07TraceFixtureSpec& spec);

/// Build a canonical synthetic TraceLog (rounds sorted by request/layer/phase/round_id,
/// per-(layer,phase) round_id strictly increasing, events sorted by expert_id and
/// matched to rounds, elapsed_ns known monotonic). Fails closed, resets `out_log`,
/// `out_info` and sets `err` on invalid/unsupported spec (including disjoint pool
/// capability violations) or trace-size overflow.
bool make_cbo07_trace_fixture(const Cbo07TraceFixtureSpec& spec, TraceLog& out_log,
                              Cbo07TraceFixtureInfo& out_info, std::string& err);

}  // namespace basalt::core
