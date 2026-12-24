// include/basalt/core/residency_read_adapter.hpp - host-only CBO-09 common
// residency read adapter.
//
// Partial CBO-09 (§8.3/§8.4) host-only derived read-only view over the existing
// resident-expert owners (ExpertTier, PeerExperts, ExpertCache). This adapter is
// a pure value transformation over one caller-filled owner projection taken at a
// safe point on the owning thread. It is default-off and disconnected from
// Engine/Session/serve/CLI/runtime hooks: it performs no CUDA/allocator/event/
// locking/I/O work, keeps no pointers, references or permanent copy of owner
// state, and never mutates an owner or invents a placement policy default.
//
// Only the existing owner mutates allocation, events, refcounts and releases.
// Callers build ResidencyOwnerProjection from public owner getters while the
// owner is not concurrently mutating. A view is consumed at that safe point and
// discarded. When placement_generation or expected_placement_generation is 0
// the output sets generation_known=false and consumers must re-read on demand.
//
// Emitted view fields (spec §8.4, one field-use row each in the accepted design):
//   header: model_id, layout_id, device_id, owner_kind, placement_generation,
//           generation_known (derived, never an input), row_count, truncated
//   rows:   layer_id, expert_id, tier, resident, owner_slot, state
// `logical_weight_bytes` and unsupported owner values are not emitted; see the
// accepted design §4.3 for the OPEN list (host_pageable/local tiers, absent/
// reserved/copying/in_use/evict_pending states, replica/allocation/refcount/
// event/timing/source fields without a public owner getter).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Hard safe-token bound mirroring the accepted Qwen4 adapter token rule
/// (qwen4_tier_adapter.hpp:48,69-70,108-111); a safety guard, not a policy value.
inline constexpr size_t kResidencyMaxTokenBytes = 128;

/// Stable owner-kind tokens. `unknown` and any other value are rejected
/// fail-closed; owner kind is never inferred from a pointer address.
enum class ResidencyOwnerKind : uint8_t { unknown = 0, expert_tier, peer_experts, expert_cache };

/// Explicit standalone ExpertCache owner role. Current ExpertCache instances are
/// VRAM/device arenas owned by ExpertTier::cache_/ext_, PeerExperts::cache_,
/// Qwen4 Engine-owned ExpertCache and Mistral5 TpExpertStore; host-pinned RAM is
/// ExpertTier::ram_idx_/ram_table(), not ExpertCache. For owner_kind
/// expert_cache only gpu/peer are accepted; host_pinned/unknown/invalid are
/// rejected fail-closed. Ignored for the other owner kinds.
enum class ResidencyCacheRole : uint8_t { unknown = 0, gpu, peer, host_pinned };

/// Derived placement tier. host_pageable and local are OPEN and not emitted.
enum class ResidencyTier : uint8_t { unknown = 0, gpu, peer, host_pinned, disk };

/// Derived residency lifecycle. Only ready (proven resident) and unknown are
/// emitted; absent/reserved/copying/in_use/evict_pending are OPEN and never
/// synthesized from private or aggregate owner state.
enum class ResidencyState : uint8_t { unknown = 0, ready };

/// Stable lowercase token codes; out-of-domain enum values return "invalid".
const char* residency_owner_kind_token(ResidencyOwnerKind kind);
const char* residency_cache_role_token(ResidencyCacheRole role);
const char* residency_tier_token(ResidencyTier tier);
const char* residency_state_token(ResidencyState state);

/// One caller-filled owner projection row, keyed by (layer, expert).
///
/// `owner_slot`: place handle matching the derived tier, from public owner
/// getters at the same safe point: ExpertTier main-card residency_table() slot
/// (gpu), layer-peer PeerExperts::residency() slot (peer), ram_table() slot
/// (host_pinned, equal to `ram_slot`), ExpertCache::slot_of() slot (expert_cache)
/// or -1 for disk/unknown. A non-negative handle from another tier or ram_slot
/// alone never proves residency.
/// `ram_slot`: ExpertTier::ram_table() slot (>= 0) or -1; must be -1 for
/// non-ExpertTier projections (ram_table() is not read there).
/// `source_dev/source_peer/source_pinned`: ExpertTier::locate() Source presence
/// booleans (only pointer presence is captured, no pointer is retained). They
/// are valid only for owner_kind expert_tier and must be mutually exclusive.
struct ResidencyRowProjection {
    /// Join key layer index; unit: layer ID; source: caller owner grid; trigger:
    /// safe-point projection; consumer: ResidencyRow.layer_id / deterministic
    /// ascending order; decision: row identity and parity; test: row_order,
    /// out_of_range_and_duplicates.
    uint32_t layer = 0;
    /// Join key expert index; unit: expert ID; source: caller owner grid;
    /// trigger: safe-point projection; consumer: ResidencyRow.expert_id;
    /// decision: row identity and parity; test: row_order,
    /// out_of_range_and_duplicates.
    uint32_t expert = 0;
    /// Matching owner place handle or -1; unit: slot index; source: public owner
    /// table getter named above; trigger: safe-point projection; consumer:
    /// tier/resident derivation and ResidencyRow.owner_slot; decision: parity and
    /// capacity/context check only, never a CBO policy threshold; test:
    /// tier_resident_parity, host_pinned_owner_slot_rule.
    int32_t owner_slot = -1;
    /// ExpertTier::ram_table() slot or -1; unit: slot index; source: public
    /// ExpertTier::ram_table() getter (else -1); trigger: safe-point projection;
    /// consumer: host_pinned proof/resident rule; decision: host_pinned
    /// residency proof only; test: tier_resident_parity,
    /// host_pinned_owner_slot_rule, non_expert_tier_ram_slot_rejected.
    int32_t ram_slot = -1;
    /// ExpertTier::locate() Source.dev presence; unit: bool; source: public
    /// ExpertTier::locate() safe-point Source; trigger: safe-point projection;
    /// consumer: ExpertTier tier priority; decision: gpu tier derivation;
    /// test: tier_resident_parity, source_flags_rejected_for_other_owners.
    bool source_dev = false;
    /// ExpertTier::locate() Source.peer presence; unit: bool; source: public
    /// ExpertTier::locate() safe-point Source; trigger: safe-point projection;
    /// consumer: ExpertTier tier priority; decision: peer tier derivation;
    /// test: tier_resident_parity.
    bool source_peer = false;
    /// ExpertTier::locate() Source.pinned presence; unit: bool; source: public
    /// ExpertTier::locate() safe-point Source; trigger: safe-point projection;
    /// consumer: ExpertTier tier priority; decision: host_pinned tier
    /// derivation; test: tier_resident_parity, source_flags_rejected_for_other_owners.
    bool source_pinned = false;
};

/// Complete caller-filled owner projection at one safe point. No pointers,
/// references or owner methods are stored; caller attests tokens and catalog
/// completeness. The adapter validates every input fail-closed before emitting
/// any output.
struct ResidencyOwnerProjection {
    /// Explicit owner selection; unit: enum; source: owning execution path;
    /// trigger: safe-point projection; consumer: per-owner derivation; decision:
    /// selects ExpertTier/PeerExperts/ExpertCache mapping, unknown/invalid
    /// rejected; test: validation_and_owner_tokens.
    ResidencyOwnerKind owner_kind = ResidencyOwnerKind::unknown;
    /// Device identity token (GPU UUID or NUMA token, never a bare ordinal or
    /// host path); unit: token ID; source: caller existing owner/topology view;
    /// trigger: safe-point projection; consumer: ResidencyView.device_id;
    /// decision: binds view to device provenance; test: validation_and_schema,
    /// view_echo_and_determinism.
    std::string device_id;
    /// Model identity token; unit: token ID; source: caller pinned model/pack
    /// identity; trigger: safe-point projection; consumer:
    /// ResidencyView.model_id and expected-identity check; decision: provenance
    /// binding/mismatch reject; test: validation_and_schema, disk_catalog_guard.
    std::string model_id;
    /// Tensor layout identity token; unit: token ID; source: caller pinned
    /// layout identity; trigger: safe-point projection; consumer:
    /// ResidencyView.layout_id and expected-identity check; decision: provenance
    /// binding/mismatch reject; test: validation_and_schema, disk_catalog_guard.
    std::string layout_id;
    /// Caller-observed existing owner placement generation (0 = unknown); unit:
    /// generation counter; source: caller observed owner generation, no owner
    /// native counter exists today; trigger: safe-point projection; consumer:
    /// ResidencyView.placement_generation/generation_known; decision: known
    /// mismatch rejects, unknown generation not cacheable; test:
    /// generation_binding_and_staleness.
    uint64_t placement_generation = 0;
    /// Model layers in the owner grid; unit: layers (> 0); source: caller
    /// owner/catalog dimensions; trigger: safe-point projection; consumer:
    /// validation and full-grid check; decision: full-grid coverage gate for
    /// disk; test: validation_and_schema, disk_catalog_guard.
    uint32_t layers = 0;
    /// Experts per layer in the owner grid; unit: experts (> 0); source: caller
    /// owner/catalog dimensions; trigger: safe-point projection; consumer:
    /// validation and full-grid check; decision: full-grid coverage gate for
    /// disk; test: validation_and_schema, disk_catalog_guard.
    uint32_t experts = 0;
    /// Explicit caller row cap (> 0); unit: rows; source: caller projection
    /// bound; trigger: validation before output; consumer: overflow check;
    /// decision: over-cap projection fails closed with no partial view; test:
    /// row_cap_overflow, validation_and_schema.
    size_t max_rows = 0;
    /// Pinned catalog expected model token; empty or "unknown" means not
    /// asserted (disk withheld); unit: token; source: caller pinned catalog;
    /// trigger: validation before rows; consumer: identity mismatch reject and
    /// disk valid-catalog gate; decision: supplied mismatch rejects, unasserted
    /// withholds disk; test: disk_catalog_guard.
    std::string expected_model_id;
    /// Pinned catalog expected layout token; empty or "unknown" means not
    /// asserted (disk withheld); unit: token; source: caller pinned catalog;
    /// trigger: validation before rows; consumer: identity mismatch reject and
    /// disk valid-catalog gate; decision: supplied mismatch rejects, unasserted
    /// withholds disk; test: disk_catalog_guard.
    std::string expected_layout_id;
    /// Caller-supplied expected placement generation (0 = not asserted); unit:
    /// generation counter; source: caller previous observation/expectation;
    /// trigger: validation before rows; consumer: generation_known derivation
    /// and mismatch rejection; decision: both known and unequal fails closed,
    /// otherwise generation_known false unless both known and equal; test:
    /// generation_binding_and_staleness.
    uint64_t expected_placement_generation = 0;
    /// Explicit standalone ExpertCache role (expert_cache only; gpu/peer);
    /// unit: enum; source: owning path; trigger: validation; consumer:
    /// ExpertCache tier derivation; decision: gpu/peer only, all others reject;
    /// test: expert_cache_cache_role.
    ResidencyCacheRole cache_role = ResidencyCacheRole::unknown;
    /// ExpertTier::tier_failed() owner flag at the safe point (false for other
    /// owners); unit: bool; source: public ExpertTier::tier_failed() getter;
    /// trigger: safe-point projection; consumer: ExpertTier tier derivation;
    /// decision: failed tier without pinned copy emits unknown (pinned copy
    /// may prove host_pinned); test: tier_resident_parity,
    /// tier_failed_fallback.
    bool tier_failed = false;
    /// Caller-filled projection rows; one entry per (layer, expert); duplicate
    /// or out-of-range entries fail closed; incomplete/sparse grids are accepted
    /// but withhold disk; input order is canonicalized to ascending
    /// (layer, expert); unit: rows; source: public owner getters; trigger:
    /// safe-point projection; consumer: row derivation; decision: bounded,
    /// deterministic output; test: row_order, row_cap_overflow,
    /// disk_catalog_guard.
    std::vector<ResidencyRowProjection> rows;
};

/// One derived read-only view row. Ephemeral for one call; no pointers/references.
struct ResidencyRow {
    /// Join key layer ID; unit: layer ID; source: projection row; trigger:
    /// build_residency_view; consumer: CBO readers/replay join; decision: row
    /// identity; test: row_order.
    uint32_t layer_id = 0;
    /// Join key expert ID; unit: expert ID; source: projection row; trigger:
    /// build_residency_view; consumer: CBO readers/replay join; decision: row
    /// identity; test: row_order.
    uint32_t expert_id = 0;
    /// Derived placement tier; unit: enum; source: owner projection getters;
    /// trigger: build_residency_view; consumer: planner/estimator residency
    /// gate and capacity/protection checks; decision: unknown is never treated
    /// as disk or zero cost; test: tier_resident_parity, disk_catalog_guard.
    ResidencyTier tier = ResidencyTier::unknown;
    /// Derived residency proof; unit: bool; source: tier plus matching owner
    /// place handle; trigger: build_residency_view; consumer: candidate
    /// eligibility/capacity checks; decision: true only with matching handle
    /// >= 0; test: tier_resident_parity, host_pinned_owner_slot_rule.
    bool resident = false;
    /// Echoed matching owner place handle or -1; unit: slot index; source:
    /// matching owner table getter; trigger: build_residency_view; consumer:
    /// owner parity/diagnostics only, never a CBO policy threshold; decision:
    /// parity oracle; test: tier_resident_parity, host_pinned_owner_slot_rule.
    int32_t owner_slot = -1;
    /// Derived lifecycle state; unit: enum; source: resident proof; trigger:
    /// build_residency_view; consumer: residency consumers; decision: only
    /// ready proves resident, unknown is not cached/treated as absent; test:
    /// tier_resident_parity, no_synthesized_absent_state.
    ResidencyState state = ResidencyState::unknown;
};

/// Derived read-only residency view. Header echoes claimed provenance and
/// carries derived counts/flags; rows are sorted (layer, expert) ascending.
struct ResidencyView {
    /// Echoed owner kind; unit: enum; source: projection.owner_kind; trigger:
    /// build_residency_view; consumer: replay/explain diagnostics; decision:
    /// identifies owner path; test: view_echo_and_determinism.
    ResidencyOwnerKind owner_kind = ResidencyOwnerKind::unknown;
    /// Echoed model identity token; unit: token ID; source:
    /// projection.model_id; trigger: build_residency_view; consumer: join/
    /// provenance binding; decision: binds view to model; test:
    /// view_echo_and_determinism, disk_catalog_guard.
    std::string model_id;
    /// Echoed layout identity token; unit: token ID; source:
    /// projection.layout_id; trigger: build_residency_view; consumer: join/
    /// provenance binding; decision: binds view to tensor layout; test:
    /// view_echo_and_determinism, disk_catalog_guard.
    std::string layout_id;
    /// Echoed device identity token; unit: token ID; source:
    /// projection.device_id; trigger: build_residency_view; consumer: join/
    /// provenance binding; decision: binds view to device; test:
    /// view_echo_and_determinism.
    std::string device_id;
    /// Echoed owner placement generation (0 = unknown); unit: generation
    /// counter; source: projection.placement_generation; trigger:
    /// build_residency_view; consumer: staleness diagnostics; decision:
    /// combined with generation_known; test: generation_binding_and_staleness.
    uint64_t placement_generation = 0;
    /// Derived generation proof; unit: bool; source: derived in
    /// build_residency_view from projection placement/expected generation
    /// (never an input); trigger: build_residency_view; consumer: consumers
    /// must not retain/cache views with false; decision: true only when both
    /// known (> 0) and equal; test: generation_binding_and_staleness.
    bool generation_known = false;
    /// Accepted row count; unit: rows; source: derived from accepted rows;
    /// trigger: build_residency_view; consumer: bounds sanity; decision: zero
    /// on failure; test: row_cap_overflow, validation_and_schema.
    size_t row_count = 0;
    /// Partial-output flag; unit: bool; source: derived by validator; always
    /// false on accepted views (overflow fails closed with no partial rows);
    /// trigger: build_residency_view; consumer: callers must never accept a
    /// partial view; decision: no partial output; test: row_cap_overflow.
    bool truncated = false;
    /// Ephemeral sorted view rows; unit: rows; source: derived from validated
    /// projection rows; trigger: build_residency_view; consumer: CBO residency
    /// consumers at the safe point; decision: consume and discard, never retain
    /// as a permanent copy; test: row_order, mutation_isolation.
    std::vector<ResidencyRow> rows;
};

/// Build the derived read-only view from one caller projection and the caller's
/// expected placement generation. Returns true and fills `out` (with empty
/// `err`) only when the whole projection validates; any failure clears `out`
/// to an empty default view and sets `err` to a fixed token-free diagnostic.
/// No owner, CUDA, allocator, event, lock, thread or I/O operation is performed.
bool build_residency_view(const ResidencyOwnerProjection& projection,
                          ResidencyView& out, std::string& err);

}  // namespace basalt::core
