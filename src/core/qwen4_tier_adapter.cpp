// src/core/qwen4_tier_adapter.cpp - pure host-only CBO-06 Qwen4 tier adapter.
#include "basalt/core/qwen4_tier_adapter.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-qwen4-tier-adapter-v1";

bool finite_nonneg_double(double value) {
    return std::isfinite(value) && value >= 0.0 && !std::signbit(value);
}

bool finite_nonneg_float(float value) {
    return std::isfinite(value) && value >= 0.0f && !std::signbit(value);
}

bool valid_decay(double value) {
    return finite_nonneg_double(value) && value <= 1.0;
}

bool safe_token(const std::string& value) {
    if (value.empty() || value.size() > kQwen4MaxTokenBytes) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool mask_at(const std::vector<uint8_t>& mask, size_t index) {
    return !mask.empty() && mask[index] != 0;
}

bool compute_rows(const Qwen4TierViewInput& input, size_t& rows, std::string& err) {
    if (input.layers == 0 || input.experts == 0) {
        err = "layers and experts must be > 0";
        return false;
    }
    const uint64_t product =
        static_cast<uint64_t>(input.layers) * static_cast<uint64_t>(input.experts);
    if (product > static_cast<uint64_t>(kQwen4MaxCatalogRows)) {
        err = "layers*experts exceeds catalog row bound";
        return false;
    }
    rows = static_cast<size_t>(product);
    return true;
}

bool validate_mask(const std::vector<uint8_t>& mask, size_t rows, const char* name,
                   std::string& err) {
    if (mask.empty()) return true;
    if (mask.size() != rows) {
        err = std::string(name) + " size must be 0 or layers*experts";
        return false;
    }
    for (const uint8_t value : mask) {
        if (value > 1) {
            err = std::string(name) + " values must be 0 or 1";
            return false;
        }
    }
    return true;
}

bool usage_and_peer_check(const Qwen4TierViewInput& input, size_t rows,
                          Qwen4PeerDecayCheck& out, std::string& err) {
    if (!valid_decay(input.adapt_decay)) {
        err = "adapt_decay must be finite and in [0,1]";
        return false;
    }
    if (input.peer_adapt_decay_given && !valid_decay(input.peer_adapt_decay)) {
        err = "peer_adapt_decay must be finite and in [0,1] when given";
        return false;
    }
    if (input.usage.size() != rows) {
        err = "usage size must equal layers*experts";
        return false;
    }
    for (const float value : input.usage) {
        if (!finite_nonneg_float(value)) {
            err = "usage values must be finite and >= 0";
            return false;
        }
    }
    if (!input.peer_usage.empty() && input.peer_usage.size() != rows) {
        err = "peer_usage size must be 0 or layers*experts";
        return false;
    }
    for (const float value : input.peer_usage) {
        if (!finite_nonneg_float(value)) {
            err = "peer_usage values must be finite and >= 0";
            return false;
        }
    }
    const bool peer_present = !input.peer_usage.empty();
    if (peer_present && input.peers.empty()) {
        err = "peer_usage requires a primary peer device view";
        return false;
    }
    bool equality = true;
    if (peer_present) {
        for (size_t i = 0; i < rows; ++i) {
            if (std::bit_cast<uint32_t>(input.usage[i]) !=
                std::bit_cast<uint32_t>(input.peer_usage[i])) {
                equality = false;
                break;
            }
        }
    }
    if (peer_present && !input.peer_adapt_decay_given && !equality) {
        err = "peer_usage must exactly equal usage when peer_adapt_decay is not given";
        return false;
    }
    Qwen4PeerDecayCheck check;
    check.valid = true;
    check.peer_usage_present = peer_present;
    check.peer_traffic_fresh_available = peer_present;
    check.fallback_to_usage = !peer_present;
    check.equality_required = peer_present && !input.peer_adapt_decay_given;
    check.equality_holds = peer_present && equality;
    check.primary_peer_only = true;
    check.peer_adapt_decay_given = input.peer_adapt_decay_given;
    check.adapt_decay = input.adapt_decay;
    check.peer_adapt_decay =
        input.peer_adapt_decay_given ? input.peer_adapt_decay : input.adapt_decay;
    out = check;
    return true;
}

bool validate_device(const Qwen4DeviceView& device, size_t rows, const char* label,
                     std::string& err) {
    if (!safe_token(device.device_id)) {
        err = std::string(label) + " device_id must be a safe non-empty token";
        return false;
    }
    if (device.residency.size() != rows) {
        err = std::string(label) + " residency size must equal layers*experts";
        return false;
    }
    std::unordered_set<int32_t> slots;
    for (const int32_t slot : device.residency) {
        if (slot < kQwen4NotResident) {
            err = std::string(label) + " residency slot must be >= -1";
            return false;
        }
        if (slot >= 0 && !slots.insert(slot).second) {
            err = std::string(label) + " duplicate resident slot";
            return false;
        }
    }
    if (!validate_mask(device.pinned_mask, rows, "pinned_mask", err) ||
        !validate_mask(device.protected_mask, rows, "protected_mask", err) ||
        !validate_mask(device.in_use_mask, rows, "in_use_mask", err) ||
        !validate_mask(device.pending_mask, rows, "pending_mask", err) ||
        !validate_mask(device.inflight_mask, rows, "inflight_mask", err) ||
        !validate_mask(device.evicting_mask, rows, "evicting_mask", err) ||
        !validate_mask(device.xq_mask, rows, "xq_mask", err) ||
        !validate_mask(device.cooldown_mask, rows, "cooldown_mask", err)) {
        return false;
    }
    if (!device.alloc_bytes.empty()) {
        if (device.alloc_bytes.size() != rows) {
            err = std::string(label) + " alloc_bytes size must be 0 or layers*experts";
            return false;
        }
        for (const uint64_t bytes : device.alloc_bytes) {
            if (bytes == 0) {
                err = "alloc_bytes values must be > 0";
                return false;
            }
        }
    }
    if (!device.profile_rank.empty()) {
        if (device.profile_rank.size() != rows) {
            err = std::string(label) + " profile_rank size must be 0 or layers*experts";
            return false;
        }
        for (const double value : device.profile_rank) {
            if (!finite_nonneg_double(value)) {
                err = "profile_rank values must be finite and >= 0";
                return false;
            }
        }
    }
    if (!device.pinned_mask.empty()) {
        for (size_t i = 0; i < rows; ++i) {
            if (device.pinned_mask[i] != 0 && device.residency[i] < 0) {
                err = "pinned expert must be resident";
                return false;
            }
        }
    }
    return true;
}

bool validate_view(const Qwen4TierViewInput& input, size_t& rows, Qwen4PeerDecayCheck& check,
                   std::string& err) {
    if (!compute_rows(input, rows, err)) return false;
    if (!usage_and_peer_check(input, rows, check, err)) return false;
    if (!safe_token(input.model_id) || !safe_token(input.layout_id)) {
        err = "model_id/layout_id must be safe non-empty tokens";
        return false;
    }
    if (!validate_device(input.main, rows, "main", err)) return false;
    std::unordered_set<std::string> devices;
    devices.insert(input.main.device_id);
    for (size_t i = 0; i < input.peers.size(); ++i) {
        const Qwen4DeviceView& peer = input.peers[i];
        if (!validate_device(peer, rows, "peer", err)) return false;
        if (!devices.insert(peer.device_id).second) {
            err = "device_id must be unique across main and peers";
            return false;
        }
    }
    return true;
}

bool resolve_alloc(const Qwen4TierViewInput& input, const Qwen4DeviceView& device,
                   size_t index, uint32_t layer, uint32_t expert, uint64_t& bytes,
                   std::string& err) {
    if (!device.alloc_bytes.empty()) {
        bytes = device.alloc_bytes[index];
    } else if (input.alloc_bytes) {
        bytes = input.alloc_bytes(layer, expert);
    } else {
        err = "missing alloc_bytes table and allocator callback";
        return false;
    }
    if (bytes == 0) {
        err = "resolved alloc_bytes must be > 0";
        return false;
    }
    return true;
}

bool mapped_in_use(const Qwen4DeviceView& device, size_t index) {
    return mask_at(device.in_use_mask, index) || mask_at(device.pending_mask, index) ||
           mask_at(device.inflight_mask, index) || mask_at(device.evicting_mask, index) ||
           mask_at(device.xq_mask, index);
}

const Qwen4DeviceView* find_device(const Qwen4TierViewInput& input, const std::string& id) {
    if (input.main.device_id == id) return &input.main;
    for (const Qwen4DeviceView& peer : input.peers) {
        if (peer.device_id == id) return &peer;
    }
    return nullptr;
}

}  // namespace

const char* qwen4_tier_adapter_schema_version() { return kSchema; }

const char* qwen4_tier_role_code(Qwen4TierRole role) {
    switch (role) {
        case Qwen4TierRole::main:
            return "MAIN";
        case Qwen4TierRole::primary_peer:
            return "PRIMARY_PEER";
        case Qwen4TierRole::deeper_xpeer:
            return "DEEPER_XPEER";
    }
    return "UNKNOWN";
}

bool validate_qwen4_tier_view(const Qwen4TierViewInput& input, std::string& err) {
    err.clear();
    size_t rows = 0;
    Qwen4PeerDecayCheck check;
    return validate_view(input, rows, check, err);
}

bool qwen4_peer_decay_compatibility_check(const Qwen4TierViewInput& input,
                                         Qwen4PeerDecayCheck& out, std::string& err) {
    err.clear();
    out = Qwen4PeerDecayCheck{};
    size_t rows = 0;
    if (!compute_rows(input, rows, err)) return false;
    Qwen4PeerDecayCheck check;
    if (!usage_and_peer_check(input, rows, check, err)) return false;
    out = check;
    return true;
}

bool build_qwen4_owner_snapshot(const Qwen4TierViewInput& input,
                                Qwen4OwnerSnapshot& out, std::string& err) {
    err.clear();
    out = Qwen4OwnerSnapshot{};
    size_t rows = 0;
    Qwen4PeerDecayCheck check;
    if (!validate_view(input, rows, check, err)) return false;
    Qwen4OwnerSnapshot snap;
    snap.valid = true;
    snap.model_id = input.model_id;
    snap.layout_id = input.layout_id;
    snap.stats_epoch = input.stats_epoch;
    snap.placement_generation = input.placement_generation;
    snap.usage_generation = input.usage_generation;
    snap.stats_generation = input.stats_generation;
    snap.budget_generation = input.budget_generation;
    snap.peer_usage_present = check.peer_usage_present;
    snap.peer_traffic_fresh_available = check.peer_traffic_fresh_available;
    snap.peer_fallback_to_usage = check.fallback_to_usage;
    snap.peer_adapt_decay_given = check.peer_adapt_decay_given;
    snap.adapt_decay = check.adapt_decay;
    snap.peer_adapt_decay = check.peer_adapt_decay;
    snap.rows.reserve(rows * (1 + input.peers.size()));
    const auto append = [&](const Qwen4DeviceView& device, Qwen4TierRole role) -> bool {
        for (uint32_t layer = 0; layer < input.layers; ++layer) {
            for (uint32_t expert = 0; expert < input.experts; ++expert) {
                const size_t index =
                    static_cast<size_t>(layer) * input.experts + static_cast<size_t>(expert);
                uint64_t alloc = 0;
                if (!resolve_alloc(input, device, index, layer, expert, alloc, err)) {
                    return false;
                }
                Qwen4OwnerRow row;
                row.layer_id = layer;
                row.expert_id = expert;
                row.device_id = device.device_id;
                row.tier = role;
                row.residency_slot = device.residency[index];
                row.resident = row.residency_slot >= 0;
                row.pinned = mask_at(device.pinned_mask, index);
                row.protected_hot = mask_at(device.protected_mask, index);
                row.in_use = mapped_in_use(device, index);
                row.cooldown = mask_at(device.cooldown_mask, index);
                row.alloc_bytes = alloc;
                row.cost_known = false;
                row.traffic_fresh = role == Qwen4TierRole::primary_peer &&
                                    check.peer_traffic_fresh_available;
                snap.rows.push_back(std::move(row));
            }
        }
        return true;
    };
    if (!append(input.main, Qwen4TierRole::main)) return false;
    for (size_t i = 0; i < input.peers.size(); ++i) {
        const Qwen4TierRole role =
            i == 0 ? Qwen4TierRole::primary_peer : Qwen4TierRole::deeper_xpeer;
        if (!append(input.peers[i], role)) return false;
    }
    out = std::move(snap);
    return true;
}

bool build_qwen4_plan_request(const Qwen4TierViewInput& input,
                              const Qwen4AdapterConfig& config,
                              ExpertPlanRequest& out, std::string& err) {
    err.clear();
    out = ExpertPlanRequest{};
    size_t rows = 0;
    Qwen4PeerDecayCheck check;
    if (!validate_view(input, rows, check, err)) return false;
    if (!safe_token(config.device_id)) {
        err = "adapter device_id must be a safe non-empty token";
        return false;
    }
    const Qwen4DeviceView* device = find_device(input, config.device_id);
    if (device == nullptr) {
        err = "adapter device_id does not match an input device";
        return false;
    }
    if (!config.replay_fitted_policy && config.plan.policy != ExpertPlanPolicy::no_op) {
        err = "non-no_op policy requires explicit replay_fitted_policy";
        return false;
    }
    if (input.stats_generation != config.expected_stats_generation) {
        err = "stale stats_generation";
        return false;
    }
    if (input.budget_generation != config.expected_budget_generation) {
        err = "stale budget_generation";
        return false;
    }
    ExpertPlanRequest request;
    request.config = config.plan;
    request.stats_generation = input.stats_generation;
    request.expected_stats_generation = config.expected_stats_generation;
    request.budget_generation = input.budget_generation;
    request.expected_budget_generation = config.expected_budget_generation;
    request.experts.reserve(rows);
    for (uint32_t layer = 0; layer < input.layers; ++layer) {
        for (uint32_t expert = 0; expert < input.experts; ++expert) {
            const size_t index =
                static_cast<size_t>(layer) * input.experts + static_cast<size_t>(expert);
            uint64_t alloc = 0;
            if (!resolve_alloc(input, *device, index, layer, expert, alloc, err)) return false;
            ExpertPlanExpert row;
            row.layer_id = layer;
            row.expert_id = expert;
            row.device_id = device->device_id;
            row.alloc_bytes = alloc;
            row.resident = device->residency[index] >= 0;
            row.pinned = mask_at(device->pinned_mask, index);
            row.protected_hot = mask_at(device->protected_mask, index);
            row.in_use = mapped_in_use(*device, index);
            row.cooldown = mask_at(device->cooldown_mask, index);
            if (!device->profile_rank.empty()) row.static_priority = device->profile_rank[index];
            // Adapter v1 has no keyed measured cost inputs: unknown stays unknown.
            row.benefit_ns = 0.0;
            row.migration_cost_ns = 0.0;
            row.uncertainty_ns = 0.0;
            row.cost_known = false;
            request.experts.push_back(std::move(row));
        }
    }
    if (!validate_plan_request(request, err)) return false;
    out = std::move(request);
    return true;
}

}  // namespace basalt::core
