// src/core/qwen4_measured_cost_input.cpp - bounded canonical JSON input codec
// for the CBO-06 Qwen4 measured-cost adapter/CLI.
#include "basalt/core/qwen4_measured_cost_input.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo06-qwen4-measured-cost-input-v1";
constexpr const char* kKind = "qwen4-measured-cost-input";
constexpr const char* kScope = "offline-cpu-dry-no-hardware-tps";

bool fail(std::string& out, std::string& err, const std::string& message) {
    out.clear();
    err = message;
    return false;
}

bool valid_limits(const Qwen4MeasuredCostInputLimits& limits, std::string& err) {
    if (limits.max_bytes == 0) {
        err = "max_bytes must be positive";
        return false;
    }
    if (limits.max_array_items == 0) {
        err = "max_array_items must be positive";
        return false;
    }
    if (limits.max_string_bytes == 0) {
        err = "max_string_bytes must be positive";
        return false;
    }
    return true;
}

bool valid_utf8(const std::string& text) {
    size_t index = 0;
    while (index < text.size()) {
        const unsigned char lead = static_cast<unsigned char>(text[index++]);
        if (lead < 0x80) continue;
        size_t need = 0;
        uint32_t code_point = 0;
        if ((lead & 0xE0) == 0xC0) {
            need = 1;
            code_point = lead & 0x1F;
            if (code_point < 2) return false;
        } else if ((lead & 0xF0) == 0xE0) {
            need = 2;
            code_point = lead & 0x0F;
        } else if ((lead & 0xF8) == 0xF0) {
            need = 3;
            code_point = lead & 0x07;
            if (code_point > 4) return false;
        } else {
            return false;
        }
        if (index + need > text.size()) return false;
        for (size_t i = 0; i < need; ++i) {
            const unsigned char next = static_cast<unsigned char>(text[index++]);
            if ((next & 0xC0) != 0x80) return false;
            code_point = (code_point << 6) | (next & 0x3F);
        }
        if (need == 2 && code_point < 0x800) return false;
        if (need == 3 && code_point < 0x10000) return false;
        if (code_point > 0x10FFFF) return false;
        if (code_point >= 0xD800 && code_point <= 0xDFFF) return false;
    }
    return true;
}

void append_escaped(std::string& out, const std::string& value) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4) & 0x0f]);
                    out.push_back(kHex[ch & 0x0f]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
}

bool check_data_string(const std::string& value, const Qwen4MeasuredCostInputLimits& limits,
                       const char* what, std::string& err) {
    if (!valid_utf8(value)) {
        err = std::string(what) + " is not valid UTF-8";
        return false;
    }
    if (value.size() > limits.max_string_bytes) {
        err = std::string(what) + " exceeds max_string_bytes";
        return false;
    }
    return true;
}

bool append_data_string(std::string& out, const std::string& value,
                        const Qwen4MeasuredCostInputLimits& limits, const char* what,
                        std::string& err) {
    if (!check_data_string(value, limits, what, err)) return false;
    append_escaped(out, value);
    return true;
}

void append_bool(std::string& out, bool value) { out += value ? "true" : "false"; }

void append_u64(std::string& out, uint64_t value) { out += std::to_string(value); }

bool append_double(std::string& out, double value, const char* what, std::string& err) {
    if (!std::isfinite(value)) {
        err = std::string(what) + " must be finite";
        return false;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) {
        err = std::string(what) + " could not be formatted";
        return false;
    }
    out.append(buffer, result.ptr);
    return true;
}

bool append_float(std::string& out, float value, const char* what, std::string& err) {
    if (!std::isfinite(value)) {
        err = std::string(what) + " must be finite";
        return false;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc()) {
        err = std::string(what) + " could not be formatted";
        return false;
    }
    out.append(buffer, result.ptr);
    return true;
}

const char* phase_code(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return nullptr;
}

const char* quant_format_code(QuantFormat format) {
    switch (format) {
        case QuantFormat::mx_fp4: return "mx_fp4";
        case QuantFormat::nv_fp4: return "nv_fp4";
        case QuantFormat::mx_fp8: return "mx_fp8";
        case QuantFormat::bf16: return "bf16";
        case QuantFormat::fp16: return "fp16";
        case QuantFormat::fp32: return "fp32";
    }
    return nullptr;
}

const char* path_kind_code(TransferPathKind kind) {
    switch (kind) {
        case TransferPathKind::pinned: return "pinned";
        case TransferPathKind::pageable: return "pageable";
        case TransferPathKind::p2p: return "p2p";
    }
    return nullptr;
}

const char* contention_code(ContentionRegime regime) {
    switch (regime) {
        case ContentionRegime::isolated: return "isolated";
        case ContentionRegime::concurrent_dma: return "concurrent_dma";
        case ContentionRegime::full_duplex: return "full_duplex";
        case ContentionRegime::cpu_compute: return "cpu_compute";
    }
    return nullptr;
}

const char* policy_code(ExpertPlanPolicy policy) {
    switch (policy) {
        case ExpertPlanPolicy::no_op: return "NO_OP";
        case ExpertPlanPolicy::legacy_lru: return "LEGACY_LRU";
        case ExpertPlanPolicy::static_profile: return "STATIC_PROFILE";
        case ExpertPlanPolicy::lfu: return "LFU";
        case ExpertPlanPolicy::decayed_heat: return "DECAYED_HEAT";
        case ExpertPlanPolicy::cost_per_byte: return "COST_PER_BYTE";
    }
    return nullptr;
}

bool append_enum_token(std::string& out, const char* code, const char* what,
                       std::string& err) {
    if (code == nullptr) {
        err = std::string(what) + " has an invalid enum value";
        return false;
    }
    out.push_back('"');
    out += code;
    out.push_back('"');
    return true;
}

bool check_array_size(size_t size, const Qwen4MeasuredCostInputLimits& limits,
                      const char* what, std::string& err) {
    if (size > limits.max_array_items) {
        err = std::string(what) + " exceeds max_array_items";
        return false;
    }
    return true;
}

bool append_float_array(std::string& out, const std::vector<float>& values,
                        const Qwen4MeasuredCostInputLimits& limits, const char* what,
                        std::string& err) {
    if (!check_array_size(values.size(), limits, what, err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        if (!append_float(out, values[i], what, err)) return false;
    }
    out.push_back(']');
    return true;
}

bool append_mask_array(std::string& out, const std::vector<uint8_t>& values,
                       const Qwen4MeasuredCostInputLimits& limits, const char* what,
                       std::string& err) {
    if (!check_array_size(values.size(), limits, what, err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] > 1) {
            err = std::string(what) + " values must be 0 or 1";
            return false;
        }
        if (i != 0) out.push_back(',');
        append_bool(out, values[i] != 0);
    }
    out.push_back(']');
    return true;
}

bool append_residency_array(std::string& out, const std::vector<int32_t>& values,
                            const Qwen4MeasuredCostInputLimits& limits, const char* what,
                            std::string& err) {
    if (!check_array_size(values.size(), limits, what, err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] < -1) {
            err = std::string(what) + " values must be -1 or nonnegative";
            return false;
        }
        if (i != 0) out.push_back(',');
        out += std::to_string(values[i]);
    }
    out.push_back(']');
    return true;
}

bool append_u64_array(std::string& out, const std::vector<uint64_t>& values,
                      const Qwen4MeasuredCostInputLimits& limits, const char* what,
                      std::string& err) {
    if (!check_array_size(values.size(), limits, what, err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_u64(out, values[i]);
    }
    out.push_back(']');
    return true;
}

bool append_double_array(std::string& out, const std::vector<double>& values,
                         const Qwen4MeasuredCostInputLimits& limits, const char* what,
                         std::string& err) {
    if (!check_array_size(values.size(), limits, what, err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out.push_back(',');
        if (!append_double(out, values[i], what, err)) return false;
    }
    out.push_back(']');
    return true;
}

bool render_device(std::string& out, const Qwen4DeviceView& device,
                   const Qwen4MeasuredCostInputLimits& limits, const char* what,
                   std::string& err) {
    out += "{\"device_id\":";
    if (!append_data_string(out, device.device_id, limits, what, err)) return false;
    out += ",\"residency\":";
    if (!append_residency_array(out, device.residency, limits, what, err)) return false;
    out += ",\"pinned_mask\":";
    if (!append_mask_array(out, device.pinned_mask, limits, what, err)) return false;
    out += ",\"protected_mask\":";
    if (!append_mask_array(out, device.protected_mask, limits, what, err)) return false;
    out += ",\"in_use_mask\":";
    if (!append_mask_array(out, device.in_use_mask, limits, what, err)) return false;
    out += ",\"pending_mask\":";
    if (!append_mask_array(out, device.pending_mask, limits, what, err)) return false;
    out += ",\"inflight_mask\":";
    if (!append_mask_array(out, device.inflight_mask, limits, what, err)) return false;
    out += ",\"evicting_mask\":";
    if (!append_mask_array(out, device.evicting_mask, limits, what, err)) return false;
    out += ",\"xq_mask\":";
    if (!append_mask_array(out, device.xq_mask, limits, what, err)) return false;
    out += ",\"cooldown_mask\":";
    if (!append_mask_array(out, device.cooldown_mask, limits, what, err)) return false;
    out += ",\"alloc_bytes\":";
    if (!append_u64_array(out, device.alloc_bytes, limits, what, err)) return false;
    out += ",\"profile_rank\":";
    if (!append_double_array(out, device.profile_rank, limits, what, err)) return false;
    out.push_back('}');
    return true;
}

bool render_owner(std::string& out, const Qwen4TierViewInput& owner,
                  const Qwen4MeasuredCostInputLimits& limits, std::string& err) {
    const uint64_t rows =
        static_cast<uint64_t>(owner.layers) * static_cast<uint64_t>(owner.experts);
    if (rows > static_cast<uint64_t>(kQwen4MaxCatalogRows)) {
        err = "owner layers*experts exceeds catalog row bound";
        return false;
    }
    if (rows > static_cast<uint64_t>(limits.max_array_items)) {
        err = "owner layers*experts exceeds max_array_items";
        return false;
    }
    out += "{\"layers\":";
    append_u64(out, owner.layers);
    out += ",\"experts\":";
    append_u64(out, owner.experts);
    out += ",\"adapt_decay\":";
    if (!append_double(out, owner.adapt_decay, "adapt_decay", err)) return false;
    out += ",\"peer_adapt_decay_given\":";
    append_bool(out, owner.peer_adapt_decay_given);
    out += ",\"peer_adapt_decay\":";
    if (!append_double(out, owner.peer_adapt_decay, "peer_adapt_decay", err)) return false;
    out += ",\"model_id\":";
    if (!append_data_string(out, owner.model_id, limits, "model_id", err)) return false;
    out += ",\"layout_id\":";
    if (!append_data_string(out, owner.layout_id, limits, "layout_id", err)) return false;
    out += ",\"stats_epoch\":";
    append_u64(out, owner.stats_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, owner.placement_generation);
    out += ",\"usage_generation\":";
    append_u64(out, owner.usage_generation);
    out += ",\"stats_generation\":";
    append_u64(out, owner.stats_generation);
    out += ",\"budget_generation\":";
    append_u64(out, owner.budget_generation);
    out += ",\"usage\":";
    if (!append_float_array(out, owner.usage, limits, "usage", err)) return false;
    out += ",\"peer_usage\":";
    if (!append_float_array(out, owner.peer_usage, limits, "peer_usage", err)) return false;
    out += ",\"main\":";
    if (!render_device(out, owner.main, limits, "main", err)) return false;
    out += ",\"peers\":";
    if (!check_array_size(owner.peers.size(), limits, "peers", err)) return false;
    out.push_back('[');
    for (size_t i = 0; i < owner.peers.size(); ++i) {
        if (i != 0) out.push_back(',');
        if (!render_device(out, owner.peers[i], limits, "peer", err)) return false;
    }
    out += "]}";
    return true;
}

bool render_link_path(std::string& out, const LinkPathRequest& path,
                      const Qwen4MeasuredCostInputLimits& limits, const char* what,
                      std::string& err) {
    out += "{\"enabled\":";
    append_bool(out, path.enabled);
    out += ",\"key\":{\"src_device_id\":";
    if (!append_data_string(out, path.key.src_device_id, limits, what, err)) return false;
    out += ",\"dst_device_id\":";
    if (!append_data_string(out, path.key.dst_device_id, limits, what, err)) return false;
    out += ",\"path_kind\":";
    if (!append_enum_token(out, path_kind_code(path.key.path_kind), what, err)) return false;
    out += ",\"size_bucket_bytes\":";
    append_u64(out, path.key.size_bucket_bytes);
    out += ",\"contention_regime\":";
    if (!append_enum_token(out, contention_code(path.key.contention_regime), what, err)) {
        return false;
    }
    out += "},\"bytes\":";
    append_u64(out, path.bytes);
    out += ",\"extra_ns\":";
    append_u64(out, path.extra_ns);
    out.push_back('}');
    return true;
}

bool render_route_template(std::string& out, const RouteCostRequest& route,
                           const Qwen4MeasuredCostInputLimits& limits, std::string& err) {
    out += "{\"model_id\":";
    if (!append_data_string(out, route.model_id, limits, "route_template", err)) return false;
    out += ",\"phase\":";
    if (!append_enum_token(out, phase_code(route.phase), "route_template.phase", err)) {
        return false;
    }
    out += ",\"tensor_layout_id\":";
    append_u64(out, route.tensor_layout_id);
    out += ",\"quant_format\":";
    if (!append_enum_token(out, quant_format_code(route.quant_format), "quant_format", err)) {
        return false;
    }
    out += ",\"rows_bucket\":";
    append_u64(out, route.rows_bucket);
    out += ",\"shape_id\":";
    append_u64(out, route.shape_id);
    out += ",\"local_device_id\":";
    if (!append_data_string(out, route.local_device_id, limits, "local_device_id", err)) {
        return false;
    }
    out += ",\"local_kernel_id\":";
    append_u64(out, route.local_kernel_id);
    out += ",\"local_operation\":";
    append_u64(out, route.local_operation);
    out += ",\"peer_device_id\":";
    if (!append_data_string(out, route.peer_device_id, limits, "peer_device_id", err)) {
        return false;
    }
    out += ",\"peer_kernel_id\":";
    append_u64(out, route.peer_kernel_id);
    out += ",\"peer_operation\":";
    append_u64(out, route.peer_operation);
    out += ",\"cpu_device_id\":";
    if (!append_data_string(out, route.cpu_device_id, limits, "cpu_device_id", err)) {
        return false;
    }
    out += ",\"cpu_kernel_id\":";
    append_u64(out, route.cpu_kernel_id);
    out += ",\"cpu_operation\":";
    append_u64(out, route.cpu_operation);
    out += ",\"host_copy_enabled\":";
    append_bool(out, route.host_copy_enabled);
    out += ",\"peer_execution_enabled\":";
    append_bool(out, route.peer_execution_enabled);
    out += ",\"peer_weight_copy_enabled\":";
    append_bool(out, route.peer_weight_copy_enabled);
    out += ",\"cpu_execution_enabled\":";
    append_bool(out, route.cpu_execution_enabled);
    out += ",\"cpu_supported\":";
    append_bool(out, route.cpu_supported);
    out += ",\"host_to_local\":";
    if (!render_link_path(out, route.host_to_local, limits, "host_to_local", err)) return false;
    out += ",\"local_to_peer\":";
    if (!render_link_path(out, route.local_to_peer, limits, "local_to_peer", err)) return false;
    out += ",\"peer_to_local\":";
    if (!render_link_path(out, route.peer_to_local, limits, "peer_to_local", err)) return false;
    out += ",\"local_to_cpu\":";
    if (!render_link_path(out, route.local_to_cpu, limits, "local_to_cpu", err)) return false;
    out += ",\"cpu_to_local\":";
    if (!render_link_path(out, route.cpu_to_local, limits, "cpu_to_local", err)) return false;
    out += ",\"peer_to_local_weights\":";
    if (!render_link_path(out, route.peer_to_local_weights, limits, "peer_to_local_weights",
                          err)) {
        return false;
    }
    out += ",\"host_unpack_ns\":";
    append_u64(out, route.host_unpack_ns);
    out += ",\"peer_sync_ns\":";
    append_u64(out, route.peer_sync_ns);
    out += ",\"cpu_sync_ns\":";
    append_u64(out, route.cpu_sync_ns);
    out += ",\"expected_distinct_loads\":";
    if (!append_double(out, route.expected_distinct_loads, "expected_distinct_loads", err)) {
        return false;
    }
    out += ",\"expected_routed_rows\":";
    if (!append_double(out, route.expected_routed_rows, "expected_routed_rows", err)) {
        return false;
    }
    out += ",\"confidence\":";
    if (!append_double(out, route.confidence, "confidence", err)) return false;
    out.push_back('}');
    return true;
}

bool render_plan_config(std::string& out, const ExpertPlanConfig& plan, std::string& err) {
    out += "{\"policy\":";
    if (!append_enum_token(out, policy_code(plan.policy), "plan.policy", err)) return false;
    out += ",\"capacity_bytes\":";
    append_u64(out, plan.capacity_bytes);
    out += ",\"shortlist_limit\":";
    append_u64(out, static_cast<uint64_t>(plan.shortlist_limit));
    out += ",\"max_admissions\":";
    append_u64(out, plan.max_admissions);
    out += ",\"max_migration_bytes\":";
    append_u64(out, plan.max_migration_bytes);
    out += ",\"admit_hysteresis_ns\":";
    if (!append_double(out, plan.admit_hysteresis_ns, "admit_hysteresis_ns", err)) return false;
    out += ",\"evict_hysteresis_ns\":";
    if (!append_double(out, plan.evict_hysteresis_ns, "evict_hysteresis_ns", err)) return false;
    out += ",\"time_fast_weight\":";
    if (!append_double(out, plan.time_fast_weight, "time_fast_weight", err)) return false;
    out += ",\"time_slow_weight\":";
    if (!append_double(out, plan.time_slow_weight, "time_slow_weight", err)) return false;
    out += ",\"rounds_fast_weight\":";
    if (!append_double(out, plan.rounds_fast_weight, "rounds_fast_weight", err)) return false;
    out += ",\"rounds_slow_weight\":";
    if (!append_double(out, plan.rounds_slow_weight, "rounds_slow_weight", err)) return false;
    out += ",\"link_pressure\":";
    append_bool(out, plan.link_pressure);
    out.push_back('}');
    return true;
}

bool render_config(std::string& out, const Qwen4MeasuredCostConfig& config,
                   const Qwen4MeasuredCostInputLimits& limits, std::string& err) {
    out += "{\"adapter\":{\"plan\":";
    if (!render_plan_config(out, config.adapter.plan, err)) return false;
    out += ",\"device_id\":";
    if (!append_data_string(out, config.adapter.device_id, limits, "adapter.device_id", err)) {
        return false;
    }
    out += ",\"replay_fitted_policy\":";
    append_bool(out, config.adapter.replay_fitted_policy);
    out += ",\"expected_stats_generation\":";
    append_u64(out, config.adapter.expected_stats_generation);
    out += ",\"expected_budget_generation\":";
    append_u64(out, config.adapter.expected_budget_generation);
    out += "},\"estimator\":{\"min_confidence\":";
    if (!append_double(out, config.estimator.min_confidence, "estimator.min_confidence", err)) {
        return false;
    }
    out += "},\"demand\":{\"fast_time_weight\":";
    if (!append_double(out, config.demand.fast_time_weight, "demand.fast_time_weight", err)) {
        return false;
    }
    out += ",\"slow_time_weight\":";
    if (!append_double(out, config.demand.slow_time_weight, "demand.slow_time_weight", err)) {
        return false;
    }
    out += ",\"fast_rounds_weight\":";
    if (!append_double(out, config.demand.fast_rounds_weight, "demand.fast_rounds_weight", err)) {
        return false;
    }
    out += ",\"slow_rounds_weight\":";
    if (!append_double(out, config.demand.slow_rounds_weight, "demand.slow_rounds_weight", err)) {
        return false;
    }
    out += ",\"layer_prior_rows_per_round\":";
    if (!append_double(out, config.demand.layer_prior_rows_per_round,
                       "demand.layer_prior_rows_per_round", err)) {
        return false;
    }
    out += ",\"prior_strength\":";
    if (!append_double(out, config.demand.prior_strength, "demand.prior_strength", err)) {
        return false;
    }
    out += ",\"forecast_horizon_rounds\":";
    append_u64(out, config.demand.forecast_horizon_rounds);
    out += ",\"cold_per_request_probability\":";
    if (!append_double(out, config.demand.cold_per_request_probability,
                       "demand.cold_per_request_probability", err)) {
        return false;
    }
    out += ",\"cold_requests\":";
    append_u64(out, config.demand.cold_requests);
    out += ",\"min_confidence\":";
    if (!append_double(out, config.demand.min_confidence, "demand.min_confidence", err)) {
        return false;
    }
    out += "},\"phase\":";
    if (!append_enum_token(out, phase_code(config.phase), "config.phase", err)) return false;
    out += ",\"route_template\":";
    if (!render_route_template(out, config.route_template, limits, err)) return false;
    out += ",\"expected_stats_generation\":";
    append_u64(out, config.expected_stats_generation);
    out += ",\"expected_stats_epoch\":";
    append_u64(out, config.expected_stats_epoch);
    out += ",\"expected_system_generation\":";
    append_u64(out, config.expected_system_generation);
    out += ",\"expected_system_stats_epoch\":";
    append_u64(out, config.expected_system_stats_epoch);
    out.push_back('}');
    return true;
}

bool render_snapshots(std::string& out, const Qwen4MeasuredCostInputBundle& input,
                      const Qwen4MeasuredCostInputLimits& limits, std::string& err) {
    const SnapshotIdentity& id = input.snapshot_identity;
    out += "{\"identity\":{\"model_id\":";
    if (!append_data_string(out, id.model_id, limits, "snapshot.model_id", err)) return false;
    out += ",\"pack_sha256\":";
    if (!append_data_string(out, id.pack_sha256, limits, "snapshot.pack_sha256", err)) {
        return false;
    }
    out += ",\"engine_commit\":";
    if (!append_data_string(out, id.engine_commit, limits, "snapshot.engine_commit", err)) {
        return false;
    }
    out += ",\"topology_hash\":";
    if (!append_data_string(out, id.topology_hash, limits, "snapshot.topology_hash", err)) {
        return false;
    }
    out += ",\"run_id\":";
    if (!append_data_string(out, id.run_id, limits, "snapshot.run_id", err)) return false;
    out += "},\"expert\":{\"stats_epoch\":";
    append_u64(out, input.stats_expected_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, input.stats_expected_placement_generation);
    out += "},\"system\":{\"stats_epoch\":";
    append_u64(out, input.system_expected_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, input.system_expected_placement_generation);
    out += "}}";
    return true;
}

bool render_impl(const Qwen4MeasuredCostInputBundle& input,
                 const Qwen4MeasuredCostInputLimits& limits, std::string& out,
                 std::string& err) {
    out.clear();
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"";
    out += kKind;
    out += "\",\"scope\":\"";
    out += kScope;
    out += "\",\"owner\":";
    if (!render_owner(out, input.owner, limits, err)) return false;
    out += ",\"config\":";
    if (!render_config(out, input.config, limits, err)) return false;
    out += ",\"snapshots\":";
    if (!render_snapshots(out, input, limits, err)) return false;
    out.push_back('}');
    return true;
}

class StrictReader {
public:
    StrictReader(const std::string& text, const Qwen4MeasuredCostInputLimits& limits)
        : text_(text), limits_(limits) {}

    bool fail(std::string message) {
        if (error_.empty()) error_ = std::move(message);
        return false;
    }

    const std::string& error() const { return error_; }
    const Qwen4MeasuredCostInputLimits& limits() const { return limits_; }
    bool at_end() const { return pos_ == text_.size(); }
    bool peek_is(char value) const {
        return pos_ < text_.size() && text_[pos_] == value;
    }
    void advance() { ++pos_; }

    bool expect(char value, const char* what) {
        if (pos_ >= text_.size() || text_[pos_] != value) {
            return fail(std::string("expected '") + value + "' for " + what);
        }
        ++pos_;
        return true;
    }

    bool expect_literal(std::string_view literal, const char* what) {
        if (text_.size() - pos_ < literal.size() ||
            std::string_view(text_).substr(pos_, literal.size()) != literal) {
            return fail(std::string("invalid literal for ") + what);
        }
        pos_ += literal.size();
        return true;
    }

    bool expect_fixed_quoted(std::string_view literal, const char* what) {
        if (!expect('"', what)) return false;
        if (!expect_literal(literal, what)) return false;
        return expect('"', what);
    }

    bool field_key(bool first, const char* key, const char* what) {
        if (first) {
            if (!expect('{', what)) return false;
        } else {
            if (!expect(',', what)) return false;
        }
        if (!expect('"', key)) return false;
        if (!expect_literal(key, what)) return false;
        if (!expect('"', key)) return false;
        return expect(':', what);
    }

    bool end_object(const char* what) { return expect('}', what); }

    bool enter_depth() {
        if (depth_ >= kQwen4MeasuredCostInputMaxDepth) {
            return fail("depth limit exceeded");
        }
        ++depth_;
        return true;
    }
    void leave_depth() { --depth_; }

    bool parse_bool(bool& out, const char* what) {
        if (peek_is('t')) {
            if (!expect_literal("true", what)) return false;
            out = true;
            return true;
        }
        if (peek_is('f')) {
            if (!expect_literal("false", what)) return false;
            out = false;
            return true;
        }
        return fail(std::string("expected boolean for ") + what);
    }

    bool parse_string_token(std::string& out, bool enforce_limit, const char* what) {
        out.clear();
        if (!expect('"', what)) return false;
        while (pos_ < text_.size()) {
            const unsigned char ch = static_cast<unsigned char>(text_[pos_++]);
            if (ch == '"') {
                if (!valid_utf8(out)) return fail(std::string("invalid UTF-8 in ") + what);
                return true;
            }
            if (ch < 0x20) return fail(std::string("raw control byte in ") + what);
            if (ch == '\\') {
                if (pos_ >= text_.size()) return fail("unterminated string escape");
                const char escape = text_[pos_++];
                switch (escape) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (text_.size() - pos_ < 4) return fail("short unicode escape");
                        if (text_[pos_] != '0' || text_[pos_ + 1] != '0') {
                            return fail("unsupported unicode escape");
                        }
                        auto hex = [](char c) -> int {
                            if (c >= '0' && c <= '9') return c - '0';
                            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                            return -1;
                        };
                        const int hi = hex(text_[pos_ + 2]);
                        const int lo = hex(text_[pos_ + 3]);
                        if (hi < 0 || lo < 0) return fail("invalid unicode escape");
                        const int value = (hi << 4) | lo;
                        if (value > 0x1f) return fail("unsupported unicode escape");
                        out.push_back(static_cast<char>(value));
                        pos_ += 4;
                        break;
                    }
                    default: return fail("invalid string escape");
                }
            } else {
                out.push_back(static_cast<char>(ch));
            }
            if (enforce_limit && out.size() > limits_.max_string_bytes) {
                return fail(std::string(what) + " exceeds max_string_bytes");
            }
        }
        return fail(std::string("unterminated string for ") + what);
    }

    bool parse_string(std::string& out, const char* what) {
        return parse_string_token(out, true, what);
    }

    bool take_number_token(std::string_view& token, const char* what) {
        const size_t start = pos_;
        while (pos_ < text_.size()) {
            const char ch = text_[pos_];
            if (ch == ',' || ch == ']' || ch == '}' || ch == '\n' || ch == '\r' ||
                ch == ' ' || ch == '\t') {
                break;
            }
            ++pos_;
        }
        if (pos_ == start) return fail(std::string("expected number for ") + what);
        token = std::string_view(text_).substr(start, pos_ - start);
        return true;
    }

    bool parse_u64(uint64_t& out, const char* what) {
        std::string_view token;
        if (!take_number_token(token, what)) return false;
        if (token.front() == '+' || token.front() == '-') {
            return fail(std::string("expected unsigned integer for ") + what);
        }
        uint64_t value = 0;
        const auto result =
            std::from_chars(token.data(), token.data() + token.size(), value, 10);
        if (result.ec != std::errc() || result.ptr != token.data() + token.size()) {
            return fail(std::string("invalid unsigned integer for ") + what);
        }
        char buffer[32];
        const auto formatted = std::to_chars(buffer, buffer + sizeof buffer, value);
        if (formatted.ec != std::errc() ||
            std::string_view(buffer, static_cast<size_t>(formatted.ptr - buffer)) != token) {
            return fail(std::string("non-canonical unsigned integer for ") + what);
        }
        out = value;
        return true;
    }

    bool parse_u32(uint32_t& out, const char* what) {
        uint64_t value = 0;
        if (!parse_u64(value, what)) return false;
        if (value > std::numeric_limits<uint32_t>::max()) {
            return fail(std::string("value exceeds uint32 for ") + what);
        }
        out = static_cast<uint32_t>(value);
        return true;
    }

    bool parse_size(size_t& out, const char* what) {
        uint64_t value = 0;
        if (!parse_u64(value, what)) return false;
        if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return fail(std::string("value exceeds size_t for ") + what);
        }
        out = static_cast<size_t>(value);
        return true;
    }

    bool parse_residency(int32_t& out, const char* what) {
        std::string_view token;
        if (!take_number_token(token, what)) return false;
        if (token.front() == '+') {
            return fail(std::string("invalid signed integer for ") + what);
        }
        int32_t value = 0;
        const auto result =
            std::from_chars(token.data(), token.data() + token.size(), value, 10);
        if (result.ec != std::errc() || result.ptr != token.data() + token.size()) {
            return fail(std::string("invalid signed integer for ") + what);
        }
        if (value < -1) {
            return fail(std::string("residency must be -1 or nonnegative for ") + what);
        }
        char buffer[16];
        const auto formatted = std::to_chars(buffer, buffer + sizeof buffer, value);
        if (formatted.ec != std::errc() ||
            std::string_view(buffer, static_cast<size_t>(formatted.ptr - buffer)) != token) {
            return fail(std::string("non-canonical signed integer for ") + what);
        }
        out = value;
        return true;
    }

    bool parse_double(double& out, const char* what) {
        std::string_view token;
        if (!take_number_token(token, what)) return false;
        if (token.front() == '+') return fail(std::string("invalid number for ") + what);
        for (const char ch : token) {
            const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' ||
                            ch == 'E' || ch == '+' || ch == '-';
            if (!ok) return fail(std::string("invalid number for ") + what);
        }
        double value = 0.0;
        const auto result = std::from_chars(token.data(), token.data() + token.size(), value,
                                            std::chars_format::general);
        if (result.ec != std::errc() || result.ptr != token.data() + token.size()) {
            return fail(std::string("invalid number for ") + what);
        }
        if (!std::isfinite(value)) {
            return fail(std::string("non-finite number for ") + what);
        }
        char buffer[64];
        const auto formatted = std::to_chars(buffer, buffer + sizeof buffer, value);
        if (formatted.ec != std::errc() ||
            std::string_view(buffer, static_cast<size_t>(formatted.ptr - buffer)) != token) {
            return fail(std::string("non-canonical number for ") + what);
        }
        out = value;
        return true;
    }

    bool parse_float(float& out, const char* what) {
        std::string_view token;
        if (!take_number_token(token, what)) return false;
        if (token.front() == '+') return fail(std::string("invalid number for ") + what);
        for (const char ch : token) {
            const bool ok = (ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' ||
                            ch == 'E' || ch == '+' || ch == '-';
            if (!ok) return fail(std::string("invalid number for ") + what);
        }
        float value = 0.0f;
        const auto result = std::from_chars(token.data(), token.data() + token.size(), value,
                                            std::chars_format::general);
        if (result.ec != std::errc() || result.ptr != token.data() + token.size()) {
            return fail(std::string("invalid number for ") + what);
        }
        if (!std::isfinite(value)) {
            return fail(std::string("non-finite number for ") + what);
        }
        char buffer[64];
        const auto formatted = std::to_chars(buffer, buffer + sizeof buffer, value);
        if (formatted.ec != std::errc() ||
            std::string_view(buffer, static_cast<size_t>(formatted.ptr - buffer)) != token) {
            return fail(std::string("non-canonical number for ") + what);
        }
        out = value;
        return true;
    }

    bool parse_expert_phase(ExpertPhase& out, const char* what) {
        std::string token;
        if (!parse_string_token(token, false, what)) return false;
        if (token == "prefill") out = ExpertPhase::prefill;
        else if (token == "decode") out = ExpertPhase::decode;
        else if (token == "verify") out = ExpertPhase::verify;
        else if (token == "draft") out = ExpertPhase::draft;
        else return fail(std::string("invalid phase for ") + what);
        return true;
    }

    bool parse_quant_format(QuantFormat& out, const char* what) {
        std::string token;
        if (!parse_string_token(token, false, what)) return false;
        if (token == "mx_fp4") out = QuantFormat::mx_fp4;
        else if (token == "nv_fp4") out = QuantFormat::nv_fp4;
        else if (token == "mx_fp8") out = QuantFormat::mx_fp8;
        else if (token == "bf16") out = QuantFormat::bf16;
        else if (token == "fp16") out = QuantFormat::fp16;
        else if (token == "fp32") out = QuantFormat::fp32;
        else return fail(std::string("invalid quant format for ") + what);
        return true;
    }

    bool parse_path_kind(TransferPathKind& out, const char* what) {
        std::string token;
        if (!parse_string_token(token, false, what)) return false;
        if (token == "pinned") out = TransferPathKind::pinned;
        else if (token == "pageable") out = TransferPathKind::pageable;
        else if (token == "p2p") out = TransferPathKind::p2p;
        else return fail(std::string("invalid path kind for ") + what);
        return true;
    }

    bool parse_contention(ContentionRegime& out, const char* what) {
        std::string token;
        if (!parse_string_token(token, false, what)) return false;
        if (token == "isolated") out = ContentionRegime::isolated;
        else if (token == "concurrent_dma") out = ContentionRegime::concurrent_dma;
        else if (token == "full_duplex") out = ContentionRegime::full_duplex;
        else if (token == "cpu_compute") out = ContentionRegime::cpu_compute;
        else return fail(std::string("invalid contention regime for ") + what);
        return true;
    }

    bool parse_policy(ExpertPlanPolicy& out, const char* what) {
        std::string token;
        if (!parse_string_token(token, false, what)) return false;
        if (token == "NO_OP") out = ExpertPlanPolicy::no_op;
        else if (token == "LEGACY_LRU") out = ExpertPlanPolicy::legacy_lru;
        else if (token == "STATIC_PROFILE") out = ExpertPlanPolicy::static_profile;
        else if (token == "LFU") out = ExpertPlanPolicy::lfu;
        else if (token == "DECAYED_HEAT") out = ExpertPlanPolicy::decayed_heat;
        else if (token == "COST_PER_BYTE") out = ExpertPlanPolicy::cost_per_byte;
        else return fail(std::string("invalid policy for ") + what);
        return true;
    }

private:
    const std::string& text_;
    const Qwen4MeasuredCostInputLimits& limits_;
    size_t pos_ = 0;
    size_t depth_ = 0;
    std::string error_;
};

template <typename ItemFn>
bool read_json_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                     const char* what, ItemFn&& item) {
    if (!reader.enter_depth()) return false;
    if (!reader.expect('[', what)) return false;
    if (reader.peek_is(']')) {
        reader.advance();
        reader.leave_depth();
        return true;
    }
    size_t count = 0;
    while (true) {
        if (count >= limits.max_array_items) {
            return reader.fail(std::string(what) + " exceeds max_array_items");
        }
        if (!item()) return false;
        ++count;
        if (reader.peek_is(',')) {
            reader.advance();
            continue;
        }
        if (reader.peek_is(']')) {
            reader.advance();
            break;
        }
        return reader.fail(std::string("expected ',' or ']' for ") + what);
    }
    reader.leave_depth();
    return true;
}

bool read_float_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                      std::vector<float>& out, const char* what) {
    out.clear();
    return read_json_array(reader, limits, what, [&]() {
        float value = 0.0f;
        if (!reader.parse_float(value, what)) return false;
        out.push_back(value);
        return true;
    });
}

bool read_mask_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                     std::vector<uint8_t>& out, const char* what) {
    out.clear();
    return read_json_array(reader, limits, what, [&]() {
        bool value = false;
        if (!reader.parse_bool(value, what)) return false;
        out.push_back(value ? uint8_t{1} : uint8_t{0});
        return true;
    });
}

bool read_residency_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                          std::vector<int32_t>& out, const char* what) {
    out.clear();
    return read_json_array(reader, limits, what, [&]() {
        int32_t value = 0;
        if (!reader.parse_residency(value, what)) return false;
        out.push_back(value);
        return true;
    });
}

bool read_u64_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                    std::vector<uint64_t>& out, const char* what) {
    out.clear();
    return read_json_array(reader, limits, what, [&]() {
        uint64_t value = 0;
        if (!reader.parse_u64(value, what)) return false;
        out.push_back(value);
        return true;
    });
}

bool read_double_array(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                       std::vector<double>& out, const char* what) {
    out.clear();
    return read_json_array(reader, limits, what, [&]() {
        double value = 0.0;
        if (!reader.parse_double(value, what)) return false;
        out.push_back(value);
        return true;
    });
}

bool read_device(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                 Qwen4DeviceView& device, const char* what) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "device_id", what)) return false;
    if (!reader.parse_string(device.device_id, "device_id")) return false;
    if (!reader.field_key(false, "residency", what)) return false;
    if (!read_residency_array(reader, limits, device.residency, "residency")) return false;
    if (!reader.field_key(false, "pinned_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.pinned_mask, "pinned_mask")) return false;
    if (!reader.field_key(false, "protected_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.protected_mask, "protected_mask")) {
        return false;
    }
    if (!reader.field_key(false, "in_use_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.in_use_mask, "in_use_mask")) return false;
    if (!reader.field_key(false, "pending_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.pending_mask, "pending_mask")) return false;
    if (!reader.field_key(false, "inflight_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.inflight_mask, "inflight_mask")) return false;
    if (!reader.field_key(false, "evicting_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.evicting_mask, "evicting_mask")) return false;
    if (!reader.field_key(false, "xq_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.xq_mask, "xq_mask")) return false;
    if (!reader.field_key(false, "cooldown_mask", what)) return false;
    if (!read_mask_array(reader, limits, device.cooldown_mask, "cooldown_mask")) return false;
    if (!reader.field_key(false, "alloc_bytes", what)) return false;
    if (!read_u64_array(reader, limits, device.alloc_bytes, "alloc_bytes")) return false;
    if (!reader.field_key(false, "profile_rank", what)) return false;
    if (!read_double_array(reader, limits, device.profile_rank, "profile_rank")) return false;
    if (!reader.end_object(what)) return false;
    reader.leave_depth();
    return true;
}

bool read_owner(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                Qwen4TierViewInput& owner) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "layers", "owner")) return false;
    if (!reader.parse_u32(owner.layers, "owner.layers")) return false;
    if (!reader.field_key(false, "experts", "owner")) return false;
    if (!reader.parse_u32(owner.experts, "owner.experts")) return false;
    const uint64_t rows =
        static_cast<uint64_t>(owner.layers) * static_cast<uint64_t>(owner.experts);
    if (rows > static_cast<uint64_t>(kQwen4MaxCatalogRows)) {
        return reader.fail("owner layers*experts exceeds catalog row bound");
    }
    if (rows > static_cast<uint64_t>(limits.max_array_items)) {
        return reader.fail("owner layers*experts exceeds max_array_items");
    }
    if (!reader.field_key(false, "adapt_decay", "owner")) return false;
    if (!reader.parse_double(owner.adapt_decay, "owner.adapt_decay")) return false;
    if (!reader.field_key(false, "peer_adapt_decay_given", "owner")) return false;
    if (!reader.parse_bool(owner.peer_adapt_decay_given, "owner.peer_adapt_decay_given")) {
        return false;
    }
    if (!reader.field_key(false, "peer_adapt_decay", "owner")) return false;
    if (!reader.parse_double(owner.peer_adapt_decay, "owner.peer_adapt_decay")) return false;
    if (!reader.field_key(false, "model_id", "owner")) return false;
    if (!reader.parse_string(owner.model_id, "owner.model_id")) return false;
    if (!reader.field_key(false, "layout_id", "owner")) return false;
    if (!reader.parse_string(owner.layout_id, "owner.layout_id")) return false;
    if (!reader.field_key(false, "stats_epoch", "owner")) return false;
    if (!reader.parse_u64(owner.stats_epoch, "owner.stats_epoch")) return false;
    if (!reader.field_key(false, "placement_generation", "owner")) return false;
    if (!reader.parse_u64(owner.placement_generation, "owner.placement_generation")) return false;
    if (!reader.field_key(false, "usage_generation", "owner")) return false;
    if (!reader.parse_u64(owner.usage_generation, "owner.usage_generation")) return false;
    if (!reader.field_key(false, "stats_generation", "owner")) return false;
    if (!reader.parse_u64(owner.stats_generation, "owner.stats_generation")) return false;
    if (!reader.field_key(false, "budget_generation", "owner")) return false;
    if (!reader.parse_u64(owner.budget_generation, "owner.budget_generation")) return false;
    if (!reader.field_key(false, "usage", "owner")) return false;
    if (!read_float_array(reader, limits, owner.usage, "usage")) return false;
    if (!reader.field_key(false, "peer_usage", "owner")) return false;
    if (!read_float_array(reader, limits, owner.peer_usage, "peer_usage")) return false;
    if (!reader.field_key(false, "main", "owner")) return false;
    if (!read_device(reader, limits, owner.main, "main")) return false;
    if (!reader.field_key(false, "peers", "owner")) return false;
    owner.peers.clear();
    if (!reader.enter_depth()) return false;
    if (!reader.expect('[', "peers")) return false;
    if (reader.peek_is(']')) {
        reader.advance();
        reader.leave_depth();
    } else {
        size_t count = 0;
        while (true) {
            if (count >= limits.max_array_items) {
                return reader.fail("peers exceeds max_array_items");
            }
            owner.peers.emplace_back();
            if (!read_device(reader, limits, owner.peers.back(), "peer")) return false;
            ++count;
            if (reader.peek_is(',')) {
                reader.advance();
                continue;
            }
            if (reader.peek_is(']')) {
                reader.advance();
                break;
            }
            return reader.fail("expected ',' or ']' for peers");
        }
        reader.leave_depth();
    }
    if (!reader.end_object("owner")) return false;
    reader.leave_depth();
    return true;
}

bool read_link_path(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                    LinkPathRequest& path, const char* what) {
    (void)limits;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "enabled", what)) return false;
    if (!reader.parse_bool(path.enabled, what)) return false;
    if (!reader.field_key(false, "key", what)) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "src_device_id", what)) return false;
    if (!reader.parse_string(path.key.src_device_id, "src_device_id")) return false;
    if (!reader.field_key(false, "dst_device_id", what)) return false;
    if (!reader.parse_string(path.key.dst_device_id, "dst_device_id")) return false;
    if (!reader.field_key(false, "path_kind", what)) return false;
    if (!reader.parse_path_kind(path.key.path_kind, what)) return false;
    if (!reader.field_key(false, "size_bucket_bytes", what)) return false;
    if (!reader.parse_u64(path.key.size_bucket_bytes, "size_bucket_bytes")) return false;
    if (!reader.field_key(false, "contention_regime", what)) return false;
    if (!reader.parse_contention(path.key.contention_regime, what)) return false;
    if (!reader.end_object(what)) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "bytes", what)) return false;
    if (!reader.parse_u64(path.bytes, "bytes")) return false;
    if (!reader.field_key(false, "extra_ns", what)) return false;
    if (!reader.parse_u64(path.extra_ns, "extra_ns")) return false;
    if (!reader.end_object(what)) return false;
    reader.leave_depth();
    return true;
}

bool read_route_template(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                         RouteCostRequest& route) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "model_id", "route_template")) return false;
    if (!reader.parse_string(route.model_id, "route_template.model_id")) return false;
    if (!reader.field_key(false, "phase", "route_template")) return false;
    if (!reader.parse_expert_phase(route.phase, "route_template.phase")) return false;
    if (!reader.field_key(false, "tensor_layout_id", "route_template")) return false;
    if (!reader.parse_u32(route.tensor_layout_id, "route_template.tensor_layout_id")) {
        return false;
    }
    if (!reader.field_key(false, "quant_format", "route_template")) return false;
    if (!reader.parse_quant_format(route.quant_format, "route_template.quant_format")) {
        return false;
    }
    if (!reader.field_key(false, "rows_bucket", "route_template")) return false;
    if (!reader.parse_u32(route.rows_bucket, "route_template.rows_bucket")) return false;
    if (!reader.field_key(false, "shape_id", "route_template")) return false;
    if (!reader.parse_u32(route.shape_id, "route_template.shape_id")) return false;
    if (!reader.field_key(false, "local_device_id", "route_template")) return false;
    if (!reader.parse_string(route.local_device_id, "route_template.local_device_id")) {
        return false;
    }
    if (!reader.field_key(false, "local_kernel_id", "route_template")) return false;
    if (!reader.parse_u32(route.local_kernel_id, "route_template.local_kernel_id")) return false;
    if (!reader.field_key(false, "local_operation", "route_template")) return false;
    if (!reader.parse_u32(route.local_operation, "route_template.local_operation")) return false;
    if (!reader.field_key(false, "peer_device_id", "route_template")) return false;
    if (!reader.parse_string(route.peer_device_id, "route_template.peer_device_id")) {
        return false;
    }
    if (!reader.field_key(false, "peer_kernel_id", "route_template")) return false;
    if (!reader.parse_u32(route.peer_kernel_id, "route_template.peer_kernel_id")) return false;
    if (!reader.field_key(false, "peer_operation", "route_template")) return false;
    if (!reader.parse_u32(route.peer_operation, "route_template.peer_operation")) return false;
    if (!reader.field_key(false, "cpu_device_id", "route_template")) return false;
    if (!reader.parse_string(route.cpu_device_id, "route_template.cpu_device_id")) return false;
    if (!reader.field_key(false, "cpu_kernel_id", "route_template")) return false;
    if (!reader.parse_u32(route.cpu_kernel_id, "route_template.cpu_kernel_id")) return false;
    if (!reader.field_key(false, "cpu_operation", "route_template")) return false;
    if (!reader.parse_u32(route.cpu_operation, "route_template.cpu_operation")) return false;
    if (!reader.field_key(false, "host_copy_enabled", "route_template")) return false;
    if (!reader.parse_bool(route.host_copy_enabled, "route_template.host_copy_enabled")) {
        return false;
    }
    if (!reader.field_key(false, "peer_execution_enabled", "route_template")) return false;
    if (!reader.parse_bool(route.peer_execution_enabled,
                           "route_template.peer_execution_enabled")) {
        return false;
    }
    if (!reader.field_key(false, "peer_weight_copy_enabled", "route_template")) return false;
    if (!reader.parse_bool(route.peer_weight_copy_enabled,
                           "route_template.peer_weight_copy_enabled")) {
        return false;
    }
    if (!reader.field_key(false, "cpu_execution_enabled", "route_template")) return false;
    if (!reader.parse_bool(route.cpu_execution_enabled,
                           "route_template.cpu_execution_enabled")) {
        return false;
    }
    if (!reader.field_key(false, "cpu_supported", "route_template")) return false;
    if (!reader.parse_bool(route.cpu_supported, "route_template.cpu_supported")) return false;
    if (!reader.field_key(false, "host_to_local", "route_template")) return false;
    if (!read_link_path(reader, limits, route.host_to_local, "host_to_local")) return false;
    if (!reader.field_key(false, "local_to_peer", "route_template")) return false;
    if (!read_link_path(reader, limits, route.local_to_peer, "local_to_peer")) return false;
    if (!reader.field_key(false, "peer_to_local", "route_template")) return false;
    if (!read_link_path(reader, limits, route.peer_to_local, "peer_to_local")) return false;
    if (!reader.field_key(false, "local_to_cpu", "route_template")) return false;
    if (!read_link_path(reader, limits, route.local_to_cpu, "local_to_cpu")) return false;
    if (!reader.field_key(false, "cpu_to_local", "route_template")) return false;
    if (!read_link_path(reader, limits, route.cpu_to_local, "cpu_to_local")) return false;
    if (!reader.field_key(false, "peer_to_local_weights", "route_template")) return false;
    if (!read_link_path(reader, limits, route.peer_to_local_weights, "peer_to_local_weights")) {
        return false;
    }
    if (!reader.field_key(false, "host_unpack_ns", "route_template")) return false;
    if (!reader.parse_u64(route.host_unpack_ns, "route_template.host_unpack_ns")) return false;
    if (!reader.field_key(false, "peer_sync_ns", "route_template")) return false;
    if (!reader.parse_u64(route.peer_sync_ns, "route_template.peer_sync_ns")) return false;
    if (!reader.field_key(false, "cpu_sync_ns", "route_template")) return false;
    if (!reader.parse_u64(route.cpu_sync_ns, "route_template.cpu_sync_ns")) return false;
    if (!reader.field_key(false, "expected_distinct_loads", "route_template")) return false;
    if (!reader.parse_double(route.expected_distinct_loads,
                             "route_template.expected_distinct_loads")) {
        return false;
    }
    if (!reader.field_key(false, "expected_routed_rows", "route_template")) return false;
    if (!reader.parse_double(route.expected_routed_rows,
                             "route_template.expected_routed_rows")) {
        return false;
    }
    if (!reader.field_key(false, "confidence", "route_template")) return false;
    if (!reader.parse_double(route.confidence, "route_template.confidence")) return false;
    if (!reader.end_object("route_template")) return false;
    reader.leave_depth();
    return true;
}

bool read_plan_config(StrictReader& reader, ExpertPlanConfig& plan) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "policy", "plan")) return false;
    if (!reader.parse_policy(plan.policy, "plan.policy")) return false;
    if (!reader.field_key(false, "capacity_bytes", "plan")) return false;
    if (!reader.parse_u64(plan.capacity_bytes, "plan.capacity_bytes")) return false;
    if (!reader.field_key(false, "shortlist_limit", "plan")) return false;
    if (!reader.parse_size(plan.shortlist_limit, "plan.shortlist_limit")) return false;
    if (!reader.field_key(false, "max_admissions", "plan")) return false;
    if (!reader.parse_u64(plan.max_admissions, "plan.max_admissions")) return false;
    if (!reader.field_key(false, "max_migration_bytes", "plan")) return false;
    if (!reader.parse_u64(plan.max_migration_bytes, "plan.max_migration_bytes")) return false;
    if (!reader.field_key(false, "admit_hysteresis_ns", "plan")) return false;
    if (!reader.parse_double(plan.admit_hysteresis_ns, "plan.admit_hysteresis_ns")) return false;
    if (!reader.field_key(false, "evict_hysteresis_ns", "plan")) return false;
    if (!reader.parse_double(plan.evict_hysteresis_ns, "plan.evict_hysteresis_ns")) return false;
    if (!reader.field_key(false, "time_fast_weight", "plan")) return false;
    if (!reader.parse_double(plan.time_fast_weight, "plan.time_fast_weight")) return false;
    if (!reader.field_key(false, "time_slow_weight", "plan")) return false;
    if (!reader.parse_double(plan.time_slow_weight, "plan.time_slow_weight")) return false;
    if (!reader.field_key(false, "rounds_fast_weight", "plan")) return false;
    if (!reader.parse_double(plan.rounds_fast_weight, "plan.rounds_fast_weight")) return false;
    if (!reader.field_key(false, "rounds_slow_weight", "plan")) return false;
    if (!reader.parse_double(plan.rounds_slow_weight, "plan.rounds_slow_weight")) return false;
    if (!reader.field_key(false, "link_pressure", "plan")) return false;
    if (!reader.parse_bool(plan.link_pressure, "plan.link_pressure")) return false;
    if (!reader.end_object("plan")) return false;
    reader.leave_depth();
    return true;
}

bool read_config(StrictReader& reader, const Qwen4MeasuredCostInputLimits& limits,
                 Qwen4MeasuredCostConfig& config) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "adapter", "config")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "plan", "adapter")) return false;
    if (!read_plan_config(reader, config.adapter.plan)) return false;
    if (!reader.field_key(false, "device_id", "adapter")) return false;
    if (!reader.parse_string(config.adapter.device_id, "adapter.device_id")) return false;
    if (!reader.field_key(false, "replay_fitted_policy", "adapter")) return false;
    if (!reader.parse_bool(config.adapter.replay_fitted_policy,
                           "adapter.replay_fitted_policy")) {
        return false;
    }
    if (!reader.field_key(false, "expected_stats_generation", "adapter")) return false;
    if (!reader.parse_u64(config.adapter.expected_stats_generation,
                          "adapter.expected_stats_generation")) {
        return false;
    }
    if (!reader.field_key(false, "expected_budget_generation", "adapter")) return false;
    if (!reader.parse_u64(config.adapter.expected_budget_generation,
                          "adapter.expected_budget_generation")) {
        return false;
    }
    if (!reader.end_object("adapter")) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "estimator", "config")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "min_confidence", "estimator")) return false;
    if (!reader.parse_double(config.estimator.min_confidence, "estimator.min_confidence")) {
        return false;
    }
    if (!reader.end_object("estimator")) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "demand", "config")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "fast_time_weight", "demand")) return false;
    if (!reader.parse_double(config.demand.fast_time_weight, "demand.fast_time_weight")) {
        return false;
    }
    if (!reader.field_key(false, "slow_time_weight", "demand")) return false;
    if (!reader.parse_double(config.demand.slow_time_weight, "demand.slow_time_weight")) {
        return false;
    }
    if (!reader.field_key(false, "fast_rounds_weight", "demand")) return false;
    if (!reader.parse_double(config.demand.fast_rounds_weight, "demand.fast_rounds_weight")) {
        return false;
    }
    if (!reader.field_key(false, "slow_rounds_weight", "demand")) return false;
    if (!reader.parse_double(config.demand.slow_rounds_weight, "demand.slow_rounds_weight")) {
        return false;
    }
    if (!reader.field_key(false, "layer_prior_rows_per_round", "demand")) return false;
    if (!reader.parse_double(config.demand.layer_prior_rows_per_round,
                             "demand.layer_prior_rows_per_round")) {
        return false;
    }
    if (!reader.field_key(false, "prior_strength", "demand")) return false;
    if (!reader.parse_double(config.demand.prior_strength, "demand.prior_strength")) return false;
    if (!reader.field_key(false, "forecast_horizon_rounds", "demand")) return false;
    if (!reader.parse_u64(config.demand.forecast_horizon_rounds,
                          "demand.forecast_horizon_rounds")) {
        return false;
    }
    if (!reader.field_key(false, "cold_per_request_probability", "demand")) return false;
    if (!reader.parse_double(config.demand.cold_per_request_probability,
                             "demand.cold_per_request_probability")) {
        return false;
    }
    if (!reader.field_key(false, "cold_requests", "demand")) return false;
    if (!reader.parse_u64(config.demand.cold_requests, "demand.cold_requests")) return false;
    if (!reader.field_key(false, "min_confidence", "demand")) return false;
    if (!reader.parse_double(config.demand.min_confidence, "demand.min_confidence")) return false;
    if (!reader.end_object("demand")) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "phase", "config")) return false;
    if (!reader.parse_expert_phase(config.phase, "config.phase")) return false;
    if (!reader.field_key(false, "route_template", "config")) return false;
    if (!read_route_template(reader, limits, config.route_template)) return false;
    if (!reader.field_key(false, "expected_stats_generation", "config")) return false;
    if (!reader.parse_u64(config.expected_stats_generation,
                          "config.expected_stats_generation")) {
        return false;
    }
    if (!reader.field_key(false, "expected_stats_epoch", "config")) return false;
    if (!reader.parse_u64(config.expected_stats_epoch, "config.expected_stats_epoch")) return false;
    if (!reader.field_key(false, "expected_system_generation", "config")) return false;
    if (!reader.parse_u64(config.expected_system_generation,
                          "config.expected_system_generation")) {
        return false;
    }
    if (!reader.field_key(false, "expected_system_stats_epoch", "config")) return false;
    if (!reader.parse_u64(config.expected_system_stats_epoch,
                          "config.expected_system_stats_epoch")) {
        return false;
    }
    if (!reader.end_object("config")) return false;
    reader.leave_depth();
    return true;
}

bool read_snapshots(StrictReader& reader, Qwen4MeasuredCostInputBundle& bundle) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "identity", "snapshots")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "model_id", "identity")) return false;
    if (!reader.parse_string(bundle.snapshot_identity.model_id, "identity.model_id")) return false;
    if (!reader.field_key(false, "pack_sha256", "identity")) return false;
    if (!reader.parse_string(bundle.snapshot_identity.pack_sha256, "identity.pack_sha256")) {
        return false;
    }
    if (!reader.field_key(false, "engine_commit", "identity")) return false;
    if (!reader.parse_string(bundle.snapshot_identity.engine_commit, "identity.engine_commit")) {
        return false;
    }
    if (!reader.field_key(false, "topology_hash", "identity")) return false;
    if (!reader.parse_string(bundle.snapshot_identity.topology_hash, "identity.topology_hash")) {
        return false;
    }
    if (!reader.field_key(false, "run_id", "identity")) return false;
    if (!reader.parse_string(bundle.snapshot_identity.run_id, "identity.run_id")) return false;
    if (!reader.end_object("identity")) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "expert", "snapshots")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "stats_epoch", "expert")) return false;
    if (!reader.parse_u64(bundle.stats_expected_epoch, "expert.stats_epoch")) return false;
    if (!reader.field_key(false, "placement_generation", "expert")) return false;
    if (!reader.parse_u64(bundle.stats_expected_placement_generation,
                          "expert.placement_generation")) {
        return false;
    }
    if (!reader.end_object("expert")) return false;
    reader.leave_depth();
    if (!reader.field_key(false, "system", "snapshots")) return false;
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "stats_epoch", "system")) return false;
    if (!reader.parse_u64(bundle.system_expected_epoch, "system.stats_epoch")) return false;
    if (!reader.field_key(false, "placement_generation", "system")) return false;
    if (!reader.parse_u64(bundle.system_expected_placement_generation,
                          "system.placement_generation")) {
        return false;
    }
    if (!reader.end_object("system")) return false;
    reader.leave_depth();
    if (!reader.end_object("snapshots")) return false;
    reader.leave_depth();
    return true;
}

bool read_bundle(StrictReader& reader, Qwen4MeasuredCostInputBundle& bundle) {
    if (!reader.enter_depth()) return false;
    if (!reader.field_key(true, "schema", "root")) return false;
    if (!reader.expect_fixed_quoted(kSchema, "schema")) return false;
    if (!reader.field_key(false, "kind", "root")) return false;
    if (!reader.expect_fixed_quoted(kKind, "kind")) return false;
    if (!reader.field_key(false, "scope", "root")) return false;
    if (!reader.expect_fixed_quoted(kScope, "scope")) return false;
    if (!reader.field_key(false, "owner", "root")) return false;
    if (!read_owner(reader, reader.limits(), bundle.owner)) return false;
    if (!reader.field_key(false, "config", "root")) return false;
    if (!read_config(reader, reader.limits(), bundle.config)) return false;
    if (!reader.field_key(false, "snapshots", "root")) return false;
    if (!read_snapshots(reader, bundle)) return false;
    if (!reader.end_object("root")) return false;
    reader.leave_depth();
    return true;
}

}  // namespace

const char* qwen4_measured_cost_input_schema_version() { return kSchema; }

bool render_qwen4_measured_cost_input_json(const Qwen4MeasuredCostInputBundle& input,
                                           const Qwen4MeasuredCostInputLimits& limits,
                                           std::string& out, std::string& err) {
    out.clear();
    err.clear();
    std::string limit_err;
    if (!valid_limits(limits, limit_err)) return fail(out, err, limit_err);
    std::string text;
    std::string render_err;
    if (!render_impl(input, limits, text, render_err)) {
        return fail(out, err, render_err.empty() ? "render failed" : render_err);
    }
    text.push_back('\n');
    if (text.size() > limits.max_bytes) {
        return fail(out, err, "rendered input exceeds max_bytes");
    }
    out = std::move(text);
    return true;
}

bool decode_qwen4_measured_cost_input_json(const std::string& text,
                                           const Qwen4MeasuredCostInputLimits& limits,
                                           Qwen4MeasuredCostInputBundle& out,
                                           std::string& err) {
    out = Qwen4MeasuredCostInputBundle{};
    err.clear();
    std::string limit_err;
    if (!valid_limits(limits, limit_err)) {
        err = limit_err;
        return false;
    }
    if (text.empty()) {
        err = "input is empty";
        return false;
    }
    if (text.size() > limits.max_bytes) {
        err = "input exceeds max_bytes";
        return false;
    }
    StrictReader reader(text, limits);
    Qwen4MeasuredCostInputBundle decoded;
    if (!read_bundle(reader, decoded)) {
        std::string message = reader.error();
        out = Qwen4MeasuredCostInputBundle{};
        err = message.empty() ? "decode failed" : std::move(message);
        return false;
    }
    if (!reader.expect('\n', "document end")) {
        err = reader.error();
        out = Qwen4MeasuredCostInputBundle{};
        return false;
    }
    if (!reader.at_end()) {
        out = Qwen4MeasuredCostInputBundle{};
        err = "trailing bytes after canonical input";
        return false;
    }
    std::string canonical;
    std::string render_err;
    if (!render_qwen4_measured_cost_input_json(decoded, limits, canonical, render_err)) {
        out = Qwen4MeasuredCostInputBundle{};
        err = "canonical render failed: " + render_err;
        return false;
    }
    if (canonical != text) {
        out = Qwen4MeasuredCostInputBundle{};
        err = "input is not canonical";
        return false;
    }
    out = std::move(decoded);
    err.clear();
    return true;
}

}  // namespace basalt::core
