// src/core/residency_read_adapter.cpp - host-only CBO-09 common residency read
// adapter. Pure value transformation over a caller-filled owner projection at a
// safe point; no CUDA, allocator, event, locking, thread, I/O or owner mutation.
#include "basalt/core/residency_read_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

bool safe_token(const std::string& value) {
    if (value.empty() || value.size() > kResidencyMaxTokenBytes) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' ||
                        ch == '-' || ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool valid_owner_kind(ResidencyOwnerKind kind) {
    switch (kind) {
        case ResidencyOwnerKind::expert_tier:
        case ResidencyOwnerKind::peer_experts:
        case ResidencyOwnerKind::expert_cache:
            return true;
        case ResidencyOwnerKind::unknown:
        default:
            return false;
    }
}

bool valid_cache_role(ResidencyCacheRole role) {
    return role == ResidencyCacheRole::gpu || role == ResidencyCacheRole::peer;
}

bool fail(ResidencyView& out, std::string& err, const char* message) {
    out = ResidencyView{};
    err = message;
    return false;
}

// Validate an optional pinned-catalog identity token. Empty/"unknown" means not
// asserted; a supplied token must be safe and match the projection identity.
bool expected_identity(const std::string& expected, const std::string& actual,
                       const char* unsafe_message, const char* mismatch_message,
                       bool& asserted, const char*& failure) {
    asserted = false;
    failure = nullptr;
    if (expected.empty() || expected == "unknown") return true;
    if (!safe_token(expected)) {
        failure = unsafe_message;
        return false;
    }
    if (expected != actual) {
        failure = mismatch_message;
        return false;
    }
    asserted = true;
    return true;
}

}  // namespace

const char* residency_owner_kind_token(ResidencyOwnerKind kind) {
    switch (kind) {
        case ResidencyOwnerKind::expert_tier: return "expert_tier";
        case ResidencyOwnerKind::peer_experts: return "peer_experts";
        case ResidencyOwnerKind::expert_cache: return "expert_cache";
        case ResidencyOwnerKind::unknown: return "unknown";
        default: return "invalid";
    }
}

const char* residency_cache_role_token(ResidencyCacheRole role) {
    switch (role) {
        case ResidencyCacheRole::gpu: return "gpu";
        case ResidencyCacheRole::peer: return "peer";
        case ResidencyCacheRole::host_pinned: return "host_pinned";
        case ResidencyCacheRole::unknown: return "unknown";
        default: return "invalid";
    }
}

const char* residency_tier_token(ResidencyTier tier) {
    switch (tier) {
        case ResidencyTier::gpu: return "gpu";
        case ResidencyTier::peer: return "peer";
        case ResidencyTier::host_pinned: return "host_pinned";
        case ResidencyTier::disk: return "disk";
        case ResidencyTier::unknown: return "unknown";
        default: return "invalid";
    }
}

const char* residency_state_token(ResidencyState state) {
    switch (state) {
        case ResidencyState::ready: return "ready";
        case ResidencyState::unknown: return "unknown";
        default: return "invalid";
    }
}

bool build_residency_view(const ResidencyOwnerProjection& projection,
                          ResidencyView& out, std::string& err) {
    if (!valid_owner_kind(projection.owner_kind))
        return fail(out, err, "residency: owner_kind must be expert_tier, peer_experts or expert_cache");
    if (!safe_token(projection.device_id))
        return fail(out, err, "residency: device_id must be a safe non-empty token");
    if (!safe_token(projection.model_id))
        return fail(out, err, "residency: model_id must be a safe non-empty token");
    if (!safe_token(projection.layout_id))
        return fail(out, err, "residency: layout_id must be a safe non-empty token");
    if (projection.layers == 0 || projection.experts == 0)
        return fail(out, err, "residency: layers and experts must be > 0");
    if (projection.max_rows == 0)
        return fail(out, err, "residency: max_rows must be > 0");
    if (projection.rows.empty())
        return fail(out, err, "residency: projection rows must not be empty");
    if (projection.rows.size() > projection.max_rows)
        return fail(out, err, "residency: row count exceeds max_rows");

    bool expected_model_asserted = false;
    const char* identity_failure = nullptr;
    if (!expected_identity(projection.expected_model_id, projection.model_id,
                           "residency: expected_model_id must be a safe token or unasserted",
                           "residency: expected_model_id does not match projection model_id",
                           expected_model_asserted, identity_failure))
        return fail(out, err, identity_failure);
    bool expected_layout_asserted = false;
    if (!expected_identity(projection.expected_layout_id, projection.layout_id,
                           "residency: expected_layout_id must be a safe token or unasserted",
                           "residency: expected_layout_id does not match projection layout_id",
                           expected_layout_asserted, identity_failure))
        return fail(out, err, identity_failure);

    if (projection.placement_generation != 0 &&
        projection.expected_placement_generation != 0 &&
        projection.placement_generation != projection.expected_placement_generation)
        return fail(out, err, "residency: placement generation mismatch");

    if (projection.owner_kind == ResidencyOwnerKind::expert_cache &&
        !valid_cache_role(projection.cache_role))
        return fail(out, err, "residency: cache_role must be gpu or peer for expert_cache");

    const bool is_tier = projection.owner_kind == ResidencyOwnerKind::expert_tier;
    for (const ResidencyRowProjection& row : projection.rows) {
        if (row.layer >= projection.layers || row.expert >= projection.experts)
            return fail(out, err, "residency: row layer or expert out of range");
        if (row.owner_slot < -1)
            return fail(out, err, "residency: owner_slot must be >= -1");
        if (row.ram_slot < -1)
            return fail(out, err, "residency: ram_slot must be >= -1");
        if (!is_tier) {
            if (row.ram_slot != -1)
                return fail(out, err, "residency: ram_slot must be -1 unless owner_kind is expert_tier");
            if (row.source_dev || row.source_peer || row.source_pinned)
                return fail(out, err, "residency: source presence flags are only valid for expert_tier projections");
        } else {
            const int sources = (row.source_dev ? 1 : 0) + (row.source_peer ? 1 : 0) +
                                (row.source_pinned ? 1 : 0);
            if (sources > 1)
                return fail(out, err, "residency: source presence flags must be mutually exclusive");
        }
    }

    std::vector<ResidencyRowProjection> sorted = projection.rows;
    std::sort(sorted.begin(), sorted.end(),
              [](const ResidencyRowProjection& a, const ResidencyRowProjection& b) {
                  if (a.layer != b.layer) return a.layer < b.layer;
                  return a.expert < b.expert;
              });
    for (size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i - 1].layer == sorted[i].layer &&
            sorted[i - 1].expert == sorted[i].expert)
            return fail(out, err, "residency: duplicate row key");
    }

    const uint64_t full_grid =
        static_cast<uint64_t>(projection.layers) * static_cast<uint64_t>(projection.experts);
    const bool valid_catalog =
        (expected_model_asserted && expected_layout_asserted &&
         static_cast<uint64_t>(sorted.size()) == full_grid);

    ResidencyView view;
    view.owner_kind = projection.owner_kind;
    view.model_id = projection.model_id;
    view.layout_id = projection.layout_id;
    view.device_id = projection.device_id;
    view.placement_generation = projection.placement_generation;
    view.generation_known = projection.placement_generation > 0 &&
                            projection.expected_placement_generation > 0 &&
                            projection.placement_generation ==
                                projection.expected_placement_generation;
    view.row_count = sorted.size();
    view.truncated = false;
    view.rows.reserve(sorted.size());

    for (const ResidencyRowProjection& row : sorted) {
        ResidencyTier tier = ResidencyTier::unknown;
        int32_t owner_slot = -1;
        bool resident = false;

        switch (projection.owner_kind) {
            case ResidencyOwnerKind::expert_tier:
                if (projection.tier_failed) {
                    if (row.ram_slot >= 0 || row.source_pinned)
                        tier = ResidencyTier::host_pinned;
                } else if (row.source_dev) {
                    tier = ResidencyTier::gpu;
                } else if (row.source_peer) {
                    tier = ResidencyTier::peer;
                } else if (row.ram_slot >= 0 || row.source_pinned) {
                    tier = ResidencyTier::host_pinned;
                } else if (valid_catalog) {
                    tier = ResidencyTier::disk;
                }
                if ((tier == ResidencyTier::gpu || tier == ResidencyTier::peer) &&
                    row.owner_slot >= 0) {
                    resident = true;
                    owner_slot = row.owner_slot;
                } else if (tier == ResidencyTier::host_pinned) {
                    if (row.ram_slot >= 0 && row.owner_slot == row.ram_slot) {
                        resident = true;
                        owner_slot = row.ram_slot;
                    }
                }
                break;
            case ResidencyOwnerKind::peer_experts:
                if (row.owner_slot >= 0) {
                    tier = ResidencyTier::peer;
                    resident = true;
                    owner_slot = row.owner_slot;
                }
                break;
            case ResidencyOwnerKind::expert_cache:
                if (row.owner_slot >= 0) {
                    tier = projection.cache_role == ResidencyCacheRole::gpu
                               ? ResidencyTier::gpu
                               : ResidencyTier::peer;
                    resident = true;
                    owner_slot = row.owner_slot;
                }
                break;
            case ResidencyOwnerKind::unknown:
            default:
                return fail(out, err, "residency: owner_kind must be expert_tier, peer_experts or expert_cache");
        }

        ResidencyRow derived;
        derived.layer_id = row.layer;
        derived.expert_id = row.expert;
        derived.tier = tier;
        derived.resident = resident;
        derived.owner_slot = owner_slot;
        derived.state = resident ? ResidencyState::ready : ResidencyState::unknown;
        view.rows.push_back(std::move(derived));
    }

    out = std::move(view);
    err.clear();
    return true;
}

}  // namespace basalt::core
