// include/basalt/core/qwen4_tier_adapter.hpp - host-only CBO-06 Qwen4 tier adapter.
//
// Partial CBO-06 CPU-only compatibility contract over caller-supplied Qwen4 owner
// views. The adapter is pure, read-only, default-off and disconnected from
// Engine/Session/serve/CLI. It never mutates or copies the existing Qwen4 residency,
// usage, peer_usage, pending/in-flight, protection or allocator state, and adds no
// flag or policy default.
//
// Compatibility rules (accepted CBO-06 design/REV12 answer 4):
// - usage/peer_usage are decayed legacy policy counters, not ExpertStats rows,
//   rounds, presence or calibrated heat. They are validated and discarded; only
//   their shape/finite values and the #4045 default-equality invariant are read.
// - #4045 peer_usage is the same routed-event stream with a peer-local decay.
//   When --peer-adapt-decay is unset the two tables must be bit-equal; when set,
//   only the primary peer (peers[0]) exposes the traffic-fresh marker. Main and
//   deeper xpeer rows never use peer_usage. Empty peer_usage is a valid fallback
//   to usage (standalone generate or no adaptive counts), never synthesized zeros.
// - Every plan request is one device scope built from one owner device view.
//   Adapter v1 always emits cost_known=false because no keyed measured costs are
//   accepted here; missing cost stays unknown, never zero cost.
// - Non-no_op policy is accepted only with an explicit caller replay_fitted_policy
//   assertion and caller-supplied mandatory ExpertPlanConfig parameters. Decay
//   factors are never converted to calibrated half-lives or heat weights.
// - No runtime hooked observation is implemented in v1; a future routed hook needs
//   a separate review with explicit existing phase, one source per event and
//   CBO-03 passive ingress/safe-point integration.
//
// Every public field documents unit, source, update trigger, consumer, decision
// and test (REV12 answer 4). Hard bounds kQwen4MaxCatalogRows/kQwen4MaxTokenBytes
// are safety guards, not fitted policy defaults or measurement thresholds.
#pragma once

#include "basalt/core/expert_placement_planner.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this pure host-only adapter contract.
const char* qwen4_tier_adapter_schema_version();

/// Hard safety bounds for deterministic bounded views; not fitted defaults.
inline constexpr size_t kQwen4MaxCatalogRows = size_t{1} << 24;
inline constexpr size_t kQwen4MaxTokenBytes = 128;

/// Existing owner slot marker for a not-resident expert row.
inline constexpr int32_t kQwen4NotResident = -1;

/// Qwen4 tier role in the derived read-only view. Main, primary peer and deeper
/// xpeers stay separate device scopes; no row merges tiers or uses peer_usage
/// outside the primary peer role.
enum class Qwen4TierRole : uint8_t { main, primary_peer, deeper_xpeer };

/// Stable uppercase code for a tier role (MAIN, PRIMARY_PEER, DEEPER_XPEER).
const char* qwen4_tier_role_code(Qwen4TierRole role);

/// Optional read-only allocator callback (same call shape as ExpertAllocBytes);
/// invoked at plan/snapshot build time only when a device row table is absent.
using Qwen4AllocBytes = std::function<uint64_t(uint32_t layer, uint32_t expert_id)>;

/// One caller-owned existing-owner device view. Masks are optional: empty means
/// the corresponding owner state is unavailable/false, never synthesized true.
/// Residency bytes size the owner catalog, not a second CBO residency copy.
struct Qwen4DeviceView {
    /// Owner device identity token (GPU UUID or CPU NUMA node, never a bare ordinal/host path); unit: token ID; source: caller existing topology/owner view; trigger: validate_qwen4_tier_view safe-token/unique-device check and plan/snapshot selection; consumer: validate_qwen4_tier_view, build_qwen4_plan_request, build_qwen4_owner_snapshot; decision: selects one device scope and binds catalog rows; test: validation_and_schema, residency_snapshot_and_tier_separation.
    std::string device_id;
    /// Existing owner residency table per (layer,expert): slot >= 0 resident, kQwen4NotResident (-1) absent; unit: slot index; source: caller existing owner residency snapshot at a safe point; trigger: validate_qwen4_tier_view shape/duplicate-slot check and builder mapping; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: resident flag and per-device slot separation; test: validation_and_schema, residency_snapshot_and_tier_separation.
    std::vector<int32_t> residency;
    /// Durable pinned/held specialist occupancy; unit: bool flag per row; source: caller existing owner hold/pinned state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and resident check plus builder mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner pinned flag (non-evictable, requires resident); test: validation_and_schema, protection_flag_mapping.
    std::vector<uint8_t> pinned_mask;
    /// Existing owner hot protection; unit: bool flag per row; source: caller owner protected_experts/hold snapshot or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner protected_hot flag (non-evictable); test: protection_flag_mapping, validation_and_schema.
    std::vector<uint8_t> protected_mask;
    /// Existing owner active-reference/graph-captured state; unit: bool flag per row; source: caller owner active refs/graph state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner in_use flag (blocks eviction and admission); test: protection_flag_mapping.
    std::vector<uint8_t> in_use_mask;
    /// Existing owner pending copy/swap/loan state; unit: bool flag per row; source: caller owner pending state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder in_use mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: mapped into planner in_use so pending rows are not free; test: protection_flag_mapping.
    std::vector<uint8_t> pending_mask;
    /// Existing owner in-flight transfer/reference state; unit: bool flag per row; source: caller owner in-flight state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder in_use mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: mapped into planner in_use so in-flight rows are not free; test: protection_flag_mapping.
    std::vector<uint8_t> inflight_mask;
    /// Existing owner eviction-copy progress state; unit: bool flag per row; source: caller owner eviction state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder in_use mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: mapped into planner in_use while eviction is incomplete; test: protection_flag_mapping.
    std::vector<uint8_t> evicting_mask;
    /// Existing owner xq queued/active operation state; unit: bool flag per row; source: caller owner xq state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder in_use mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: mapped into planner in_use while xq work is active; test: protection_flag_mapping.
    std::vector<uint8_t> xq_mask;
    /// Existing owner cooldown window; unit: bool flag per row; source: caller owner cooldown state or empty when unavailable; trigger: validate_qwen4_tier_view mask shape/value and builder mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner cooldown flag blocks admission and eviction; test: protection_flag_mapping.
    std::vector<uint8_t> cooldown_mask;
    /// Optional per-row allocation bytes override; unit: bytes > 0 per row or empty to use the view callback; source: caller existing owner layout/allocator table; trigger: validate_qwen4_tier_view shape/value and builder resolution; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner alloc_bytes capacity accounting; test: validation_and_schema, allocation_callback_and_determinism.
    std::vector<uint64_t> alloc_bytes;
    /// Optional existing static profile ranking priority per row; unit: unitless rank >= 0 or empty for unknown; source: caller existing owner profile/static view; trigger: validate_qwen4_tier_view finite check and builder mapping; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner static_priority when supplied, zero/unknown otherwise (never derived from usage); test: validation_and_schema, planner_handoff_and_unknown_cost.
    std::vector<double> profile_rank;
};

/// Complete caller-owned Qwen4 owner view passed to the pure adapter. No pointers,
/// references or copied tables are retained after a call.
struct Qwen4TierViewInput {
    /// Number of model layers; unit: layers (> 0); source: caller existing Qwen4 model catalog; trigger: validate_qwen4_tier_view dimension/row-bound check; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: expected flattened rows layers*experts; test: validation_and_schema, residency_snapshot_and_tier_separation.
    uint32_t layers = 0;
    /// Number of experts per layer; unit: experts (> 0); source: caller existing Qwen4 model catalog; trigger: validate_qwen4_tier_view dimension/row-bound check; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: expected flattened rows layers*experts; test: validation_and_schema, residency_snapshot_and_tier_separation.
    uint32_t experts = 0;
    /// Legacy per-round float routing-count decay factor; unit: factor in [0,1]; source: caller existing Qwen4 options.adapt_decay snapshot; trigger: validate_qwen4_tier_view finite/range check and peer compatibility check; consumer: validate_qwen4_tier_view, qwen4_peer_decay_compatibility_check; decision: echoed only, never converted to heat half-life/weights; test: validation_and_schema, peer_decay_invariant.
    double adapt_decay = 0.0;
    /// Existing --peer-adapt-decay given marker (#4045); unit: bool; source: caller existing Qwen4 options marker; trigger: qwen4_peer_decay_compatibility_check selects equality invariant vs peer-local decay; consumer: validate_qwen4_tier_view, qwen4_peer_decay_compatibility_check; decision: flag unset requires exact usage/peer_usage equality; test: validation_and_schema, peer_decay_invariant.
    bool peer_adapt_decay_given = false;
    /// Existing raw peer decay value when peer_adapt_decay_given is true, ignored otherwise; unit: factor in [0,1] when given; source: caller existing Qwen4 option value; trigger: validate_qwen4_tier_view range check only when given; consumer: qwen4_peer_decay_compatibility_check; decision: effective primary-peer decay factor when given, adapt_decay otherwise; test: validation_and_schema, peer_decay_invariant.
    double peer_adapt_decay = 0.0;
    /// Model/pack identity token; unit: token ID; source: caller stable model/pack hash identity; trigger: validate_qwen4_tier_view safe-token check; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot; decision: snapshot provenance only, no hostname/path/prompt/token text; test: validation_and_schema.
    std::string model_id;
    /// Model layout identity token; unit: token ID; source: caller stable layout identity; trigger: validate_qwen4_tier_view safe-token check; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot; decision: snapshot provenance/layout binding only; test: validation_and_schema.
    std::string layout_id;
    /// Existing owner statistics reset epoch; unit: epoch counter; source: caller owner stats snapshot; trigger: validate_qwen4_tier_view/echo; consumer: build_qwen4_owner_snapshot; decision: provenance echo to separate owner epochs; test: generation_binding_and_stale_fail_closed.
    uint64_t stats_epoch = 0;
    /// Existing owner placement generation; unit: generation counter; source: caller owner placement snapshot; trigger: validate_qwen4_tier_view/echo; consumer: build_qwen4_owner_snapshot; decision: provenance echo for placement view; test: generation_binding_and_stale_fail_closed.
    uint64_t placement_generation = 0;
    /// Existing owner usage/peer_usage table generation; unit: generation counter; source: caller owner usage view; trigger: validate_qwen4_tier_view/echo; consumer: build_qwen4_owner_snapshot; decision: provenance echo identifying the usage view generation; test: generation_binding_and_stale_fail_closed.
    uint64_t usage_generation = 0;
    /// Current owner stats/catalog view generation; unit: generation counter; source: caller current view snapshot; trigger: build_qwen4_plan_request exact equality with config.expected_stats_generation; consumer: build_qwen4_plan_request, build_qwen4_owner_snapshot; decision: stale mismatch fails closed and resets output; test: generation_binding_and_stale_fail_closed.
    uint64_t stats_generation = 0;
    /// Current budget snapshot generation; unit: generation counter; source: caller budget snapshot; trigger: build_qwen4_plan_request exact equality with config.expected_budget_generation; consumer: build_qwen4_plan_request, build_qwen4_owner_snapshot; decision: stale mismatch fails closed and resets output; test: generation_binding_and_stale_fail_closed.
    uint64_t budget_generation = 0;
    /// Caller existing Qwen4 ExpertDispatch.usage flattened per (layer*experts+expert); unit: decayed routed rows (float, finite >= 0); source: caller existing owner usage table; trigger: validate_qwen4_tier_view shape/finite check and #4045 equality check; consumer: validate_qwen4_tier_view, qwen4_peer_decay_compatibility_check; decision: validated then discarded, never copied into ExpertStats/heat/planner; test: validation_and_schema, peer_decay_invariant, no_mutation_and_failure_reset, phase_observation_out_of_scope.
    std::vector<float> usage;
    /// Optional caller existing #4045 ExpertDispatch.peer_usage same flattened shape or empty; unit: decayed routed rows (float, finite >= 0); source: caller existing primary-peer policy view; trigger: validate_qwen4_tier_view shape/finite and flag-unset exact equality; consumer: validate_qwen4_tier_view, qwen4_peer_decay_compatibility_check, build_qwen4_owner_snapshot; decision: marks primary peer traffic_fresh when present, empty falls back to usage without synthesis; test: validation_and_schema, peer_decay_invariant.
    std::vector<float> peer_usage;
    /// Main tier caller-owned owner device view; unit: Qwen4DeviceView; source: caller existing Qwen4 main residency/protection state; trigger: validate_qwen4_tier_view device validation and builder mapping; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: main device catalog/residency rows only; test: validation_and_schema, residency_snapshot_and_tier_separation, protection_flag_mapping.
    Qwen4DeviceView main;
    /// Ordered peer tier owner device views: index 0 is primary peer, index >= 1 deeper xpeers; unit: vector of Qwen4DeviceView; source: caller existing Qwen4 peer/xpeer state; trigger: validate_qwen4_tier_view unique-device/device validation and peer_usage presence rule; consumer: validate_qwen4_tier_view, build_qwen4_owner_snapshot, build_qwen4_plan_request, qwen4_peer_decay_compatibility_check; decision: separate per-device catalog rows; peer_usage/traffic_fresh only on peers[0]; test: validation_and_schema, residency_snapshot_and_tier_separation, peer_decay_invariant.
    std::vector<Qwen4DeviceView> peers;
    /// Optional allocator callback fallback by (layer,expert) when a device row table is empty; unit: bytes > 0 per catalog row; source: caller existing owner layout/allocator at snapshot time; trigger: build_qwen4_owner_snapshot/build_qwen4_plan_request resolve_alloc check; consumer: build_qwen4_owner_snapshot, build_qwen4_plan_request; decision: planner alloc_bytes/capacity accounting, never stored; test: validation_and_schema, allocation_callback_and_determinism.
    Qwen4AllocBytes alloc_bytes;
};

/// Caller-supplied mandatory adapter/plan configuration. Every policy parameter is
/// explicit in plan (ExpertPlanConfig has no defaults); no fixed thresholds,
/// weights, half-lives, capacity or shortlist values are added here.
struct Qwen4AdapterConfig {
    /// Caller-supplied mandatory planner configuration; unit: ExpertPlanConfig; source: caller legacy or replay-fitted explicit parameters; trigger: validate_plan_request config validation and policy gate; consumer: build_qwen4_plan_request, validate_plan_request, plan_expert_residency; decision: all planner policy/capacity/budget/hysteresis values, no hidden defaults; test: policy_gate_and_config_validation, planner_handoff_and_unknown_cost.
    ExpertPlanConfig plan;
    /// Selected owner device scope to plan; unit: token ID; source: caller chooses one input device; trigger: build_qwen4_plan_request non-empty safe-token and exact device match; consumer: build_qwen4_plan_request; decision: single-device ExpertPlanRequest scope, mixed-device plans rejected; test: validation_and_schema, planner_handoff_and_unknown_cost.
    std::string device_id;
    /// Explicit caller assertion that a non-no_op policy/parameters come from a replay fit; unit: bool; source: caller replay calibration approval; trigger: build_qwen4_plan_request policy gate; consumer: build_qwen4_plan_request; decision: non-no_op policy allowed only when true; test: policy_gate_and_config_validation.
    bool replay_fitted_policy = false;
    /// Expected stats/usage view generation; unit: generation counter; source: caller snapshot expectation; trigger: build_qwen4_plan_request exact equality with input.stats_generation; consumer: build_qwen4_plan_request; decision: stale mismatch fails closed and resets output; test: validation_and_schema, generation_binding_and_stale_fail_closed.
    uint64_t expected_stats_generation = 0;
    /// Expected budget snapshot generation; unit: generation counter; source: caller budget expectation; trigger: build_qwen4_plan_request exact equality with input.budget_generation; consumer: build_qwen4_plan_request; decision: stale mismatch fails closed and resets output; test: validation_and_schema, generation_binding_and_stale_fail_closed.
    uint64_t expected_budget_generation = 0;
};

/// Read-only #4045 peer decay/equality diagnostic result. No placement action and
/// no write to usage/peer_usage are performed.
struct Qwen4PeerDecayCheck {
    /// Check success flag; unit: bool; source: set true only on committed diagnostic; trigger: qwen4_peer_decay_compatibility_check commit after validation; consumer: qwen4_peer_decay_compatibility_check caller; decision: false means fail-closed no result; test: peer_decay_invariant, no_mutation_and_failure_reset.
    bool valid = false;
    /// Whether the optional peer_usage table is present; unit: bool; source: input.peer_usage shape; trigger: validate_qwen4_tier_view/qwen4_peer_decay_compatibility_check; consumer: qwen4_peer_decay_compatibility_check, build_qwen4_owner_snapshot; decision: selects peer-local fresh view vs usage fallback; test: peer_decay_invariant.
    bool peer_usage_present = false;
    /// Whether the primary peer may read the traffic-fresh peer_usage view; unit: bool; source: peer_usage_present and peers[0] presence; trigger: qwen4_peer_decay_compatibility_check; consumer: build_qwen4_owner_snapshot; decision: primary-peer traffic_fresh row marker only; test: peer_decay_invariant, residency_snapshot_and_tier_separation.
    bool peer_traffic_fresh_available = false;
    /// Whether peers fall back to legacy usage because peer_usage is empty; unit: bool; source: !peer_usage_present; trigger: qwen4_peer_decay_compatibility_check; consumer: build_qwen4_owner_snapshot; decision: no fresh marker and no synthesized zero traffic; test: peer_decay_invariant.
    bool fallback_to_usage = false;
    /// Whether exact usage/peer_usage equality is required; unit: bool; source: peer_usage_present && !peer_adapt_decay_given; trigger: qwen4_peer_decay_compatibility_check; consumer: validate_qwen4_tier_view; decision: unequal values fail closed when true; test: peer_decay_invariant.
    bool equality_required = false;
    /// Bit-exact equality comparison result for usage/peer_usage when present; unit: bool; source: element bit_cast<uint32_t> comparison; trigger: qwen4_peer_decay_compatibility_check; consumer: qwen4_peer_decay_compatibility_check, validate_qwen4_tier_view; decision: equality_required with false equality fails closed; test: peer_decay_invariant, no_mutation_and_failure_reset.
    bool equality_holds = false;
    /// Contract marker that only primary peer consumes peer_usage; unit: bool; source: successful #4045 diagnostic constant; trigger: qwen4_peer_decay_compatibility_check; consumer: build_qwen4_owner_snapshot; decision: main/deeper xpeer rows never mark traffic_fresh; test: peer_decay_invariant, residency_snapshot_and_tier_separation.
    bool primary_peer_only = false;
    /// Echoed --peer-adapt-decay given marker; unit: bool; source: input.peer_adapt_decay_given; trigger: qwen4_peer_decay_compatibility_check; consumer: qwen4_peer_decay_compatibility_check caller; decision: identifies equality-vs-peer-decay mode; test: peer_decay_invariant.
    bool peer_adapt_decay_given = false;
    /// Echoed legacy adapt_decay factor; unit: factor in [0,1]; source: input.adapt_decay; trigger: qwen4_peer_decay_compatibility_check; consumer: qwen4_peer_decay_compatibility_check caller; decision: diagnostic echo only, never converted to heat; test: peer_decay_invariant.
    double adapt_decay = 0.0;
    /// Effective peer decay factor (given value or adapt_decay when unset); unit: factor in [0,1]; source: input.peer_adapt_decay_given/value or input.adapt_decay; trigger: qwen4_peer_decay_compatibility_check; consumer: qwen4_peer_decay_compatibility_check caller; decision: diagnostic echo only, never converted to half-life/weight; test: peer_decay_invariant.
    double peer_adapt_decay = 0.0;
};

/// One derived read-only catalog row in a Qwen4OwnerSnapshot. Ephemeral for one
/// call; retains no pointers or owner mutation methods and contains no usage table
/// values.
struct Qwen4OwnerRow {
    /// Catalog layer key; unit: layer ID; source: input layer grid; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: deterministic catalog ordering/tie-break; test: residency_snapshot_and_tier_separation.
    uint32_t layer_id = 0;
    /// Catalog expert key; unit: expert ID; source: input expert grid; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: deterministic catalog ordering/tie-break; test: residency_snapshot_and_tier_separation.
    uint32_t expert_id = 0;
    /// Owner device scope; unit: token ID; source: input device view device_id; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: per-device catalog separation; test: residency_snapshot_and_tier_separation.
    std::string device_id;
    /// Tier role of this row's device scope; unit: enum; source: main vs peers index mapping; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: primary peer only traffic_fresh and tier separation; test: residency_snapshot_and_tier_separation, peer_decay_invariant.
    Qwen4TierRole tier = Qwen4TierRole::main;
    /// Echoed existing owner slot; unit: slot index >= 0 or kQwen4NotResident (-1); source: input device residency table; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: distinguishes resident slot from absent row; test: residency_snapshot_and_tier_separation.
    int32_t residency_slot = kQwen4NotResident;
    /// Derived residency flag; unit: bool; source: residency_slot >= 0; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: read-only planner resident marker; test: residency_snapshot_and_tier_separation.
    bool resident = false;
    /// Mapped pinned flag; unit: bool; source: input pinned_mask; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: read-only planner pinned protection; test: protection_flag_mapping.
    bool pinned = false;
    /// Mapped protected_hot flag; unit: bool; source: input protected_mask; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: read-only planner hot protection; test: protection_flag_mapping.
    bool protected_hot = false;
    /// Mapped in_use flag; unit: bool; source: input in_use_mask or pending/inflight/evicting/xq masks; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: read-only planner active/protected state; test: protection_flag_mapping.
    bool in_use = false;
    /// Mapped cooldown flag; unit: bool; source: input cooldown_mask; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: read-only planner cooldown state; test: protection_flag_mapping.
    bool cooldown = false;
    /// Resolved allocation bytes for capacity context; unit: bytes > 0; source: per-device alloc_bytes table or input allocator callback; trigger: build_qwen4_owner_snapshot allocation resolution; consumer: build_qwen4_owner_snapshot output; decision: read-only capacity accounting input; test: allocation_callback_and_determinism.
    uint64_t alloc_bytes = 0;
    /// Read-only measured-cost availability marker; unit: bool; source: adapter v1 always false (no keyed measured costs accepted); trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: missing cost stays unknown, never zero cost; test: residency_snapshot_and_tier_separation, planner_handoff_and_unknown_cost.
    bool cost_known = false;
    /// Whether row's tier may read primary-peer traffic-fresh peer_usage; unit: bool; source: tier == primary_peer && peer_traffic_fresh_available; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: only primary-peer rows are fresh; main/deeper xpeer false; test: residency_snapshot_and_tier_separation, peer_decay_invariant.
    bool traffic_fresh = false;
};

/// Ephemeral derived read-only owner snapshot for one call. Validated provenance
/// plus bounded catalog rows; no usage tables or residency mutations are retained.
struct Qwen4OwnerSnapshot {
    /// Snapshot success flag; unit: bool; source: set true only on committed derived snapshot; trigger: build_qwen4_owner_snapshot commit; consumer: build_qwen4_owner_snapshot caller; decision: false means fail-closed no result; test: residency_snapshot_and_tier_separation, no_mutation_and_failure_reset.
    bool valid = false;
    /// Model/pack token provenance; unit: token ID; source: input.model_id; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: report provenance only; test: validation_and_schema.
    std::string model_id;
    /// Layout token provenance; unit: token ID; source: input.layout_id; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: report provenance only; test: validation_and_schema.
    std::string layout_id;
    /// Owner stats reset epoch provenance; unit: epoch counter; source: input.stats_epoch; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: epoch separation provenance; test: generation_binding_and_stale_fail_closed.
    uint64_t stats_epoch = 0;
    /// Owner placement generation provenance; unit: generation counter; source: input.placement_generation; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: placement provenance; test: generation_binding_and_stale_fail_closed.
    uint64_t placement_generation = 0;
    /// Owner usage generation provenance; unit: generation counter; source: input.usage_generation; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: usage view provenance; test: generation_binding_and_stale_fail_closed.
    uint64_t usage_generation = 0;
    /// Owner stats/catalog generation echo; unit: generation counter; source: input.stats_generation; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: stats provenance; test: generation_binding_and_stale_fail_closed.
    uint64_t stats_generation = 0;
    /// Budget generation echo; unit: generation counter; source: input.budget_generation; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: budget provenance; test: generation_binding_and_stale_fail_closed.
    uint64_t budget_generation = 0;
    /// Whether peer_usage was present; unit: bool; source: Qwen4PeerDecayCheck.peer_usage_present; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: peer fresh-vs-fallback provenance; test: peer_decay_invariant.
    bool peer_usage_present = false;
    /// Whether primary-peer traffic-fresh view was available; unit: bool; source: Qwen4PeerDecayCheck.peer_traffic_fresh_available; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: availability marker for primary peer rows; test: peer_decay_invariant.
    bool peer_traffic_fresh_available = false;
    /// Whether peer view fell back to usage; unit: bool; source: Qwen4PeerDecayCheck.fallback_to_usage; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: fallback provenance/no synthesized zeros; test: peer_decay_invariant.
    bool peer_fallback_to_usage = false;
    /// Echoed peer-adapt-decay given marker; unit: bool; source: Qwen4PeerDecayCheck.peer_adapt_decay_given; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: policy diagnostic provenance; test: peer_decay_invariant.
    bool peer_adapt_decay_given = false;
    /// Echoed legacy adapt_decay factor; unit: factor in [0,1]; source: Qwen4PeerDecayCheck.adapt_decay; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: diagnostic echo only; test: peer_decay_invariant.
    double adapt_decay = 0.0;
    /// Effective peer decay factor echo; unit: factor in [0,1]; source: Qwen4PeerDecayCheck.peer_adapt_decay; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot output; decision: diagnostic echo only; test: peer_decay_invariant.
    double peer_adapt_decay = 0.0;
    /// Derived catalog rows in deterministic order main then peers, layer/expert ascending; unit: Qwen4OwnerRow vector; source: input device views; trigger: build_qwen4_owner_snapshot; consumer: build_qwen4_owner_snapshot caller read-only view; decision: per-device read-only planner/residency handoff input; test: residency_snapshot_and_tier_separation, protection_flag_mapping, allocation_callback_and_determinism.
    std::vector<Qwen4OwnerRow> rows;
};

/// Validate a caller-owned Qwen4 view without planning or mutating inputs. Checks
/// dimensions/row bounds, finite nonnegative usage/peer_usage, decay factors
/// (including #4045 exact equality when the flag is unset), unique safe device/token
/// values, residency/mask/allocation/profile shapes and pinned-requires-resident.
/// Returns false with err on malformed input; never retains input data.
bool validate_qwen4_tier_view(const Qwen4TierViewInput& input, std::string& err);

/// Check the #4045 peer-decay invariant and primary-peer-only traffic view rule.
/// Returns false/reset out on malformed shapes/finite values/unequal default tables;
/// on success out is a pure diagnostic and inputs are never modified.
bool qwen4_peer_decay_compatibility_check(const Qwen4TierViewInput& input,
                                         Qwen4PeerDecayCheck& out, std::string& err);

/// Derive an ephemeral read-only owner snapshot from one validated view. Resolves
/// allocation bytes via per-device tables or input callback, maps owner flags to
/// planner protection meanings and marks only primary-peer rows traffic_fresh when
/// #4045 peer_usage is present. Fails closed/resets out on any malformed input.
bool build_qwen4_owner_snapshot(const Qwen4TierViewInput& input,
                                Qwen4OwnerSnapshot& out, std::string& err);

/// Build one single-device ExpertPlanRequest for config.device_id from validated
/// owner data. Always sets cost_known=false (v1 accepts no measured keyed costs),
/// copies caller-supplied ExpertPlanConfig without defaults, binds stats/budget
/// generations after exact equality checks, and allows non-no_op policy only with
/// explicit config.replay_fitted_policy. Fails closed/resets out on any error.
bool build_qwen4_plan_request(const Qwen4TierViewInput& input,
                              const Qwen4AdapterConfig& config,
                              ExpertPlanRequest& out, std::string& err);

}  // namespace basalt::core
