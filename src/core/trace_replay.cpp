// src/core/trace_replay.cpp - deterministic CBO-04 offline trace replay core.
#include "basalt/core/trace_replay.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-trace-replay-report-v1";

bool valid_config(const ReplayConfig& config, std::string& err) {
    const uint64_t pct_sum = static_cast<uint64_t>(config.split.train) + config.split.validation +
                             config.split.holdout;
    if (config.split.train == 0 || config.split.validation == 0 || config.split.holdout == 0 ||
        pct_sum != 100) {
        err = "replay split percentages must all be > 0 and sum to 100";
        return false;
    }
    if (config.max_rounds == 0 || config.max_events == 0 || config.max_string_bytes == 0) {
        err = "replay config limits must be nonzero";
        return false;
    }
    return true;
}

bool safe_token(std::string_view value, size_t max_len) {
    if (value.empty() || value.size() > max_len) return false;
    for (const char ch : value) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-' ||
                        ch == ':';
        if (!ok) return false;
    }
    return true;
}

bool valid_identity(const TraceIdentity& identity, const ReplayConfig& config, std::string& err) {
    if (!safe_token(identity.model_id, config.max_string_bytes) ||
        !safe_token(identity.pack_sha256, config.max_string_bytes) ||
        !safe_token(identity.engine_commit, config.max_string_bytes) ||
        !safe_token(identity.topology_hash, config.max_string_bytes) ||
        !safe_token(identity.run_id, config.max_string_bytes)) {
        err = "replay identity contains empty/unsafe/oversized token";
        return false;
    }
    return true;
}

bool valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
    }
    return false;
}

bool valid_tier(TraceTier tier) {
    switch (tier) {
        case TraceTier::gpu_local:
        case TraceTier::peer:
        case TraceTier::host_pinned:
        case TraceTier::host_pageable:
        case TraceTier::cpu:
            return true;
    }
    return false;
}

void sat_add(uint64_t& target, uint64_t value) {
    if (std::numeric_limits<uint64_t>::max() - target < value) {
        target = std::numeric_limits<uint64_t>::max();
    } else {
        target += value;
    }
}

using RoundKey4 = std::tuple<uint64_t, uint32_t, uint8_t, uint64_t>;
using PhaseKey = std::pair<uint32_t, uint8_t>;
using EventKey5 = std::tuple<uint64_t, uint32_t, uint8_t, uint64_t, uint32_t>;
using ExpertKey = std::tuple<uint32_t, uint8_t, uint32_t>;

RoundKey4 round_key4(const TraceRound& round) {
    return RoundKey4{round.request_seq, round.layer_id, static_cast<uint8_t>(round.phase),
                     round.round_id};
}

EventKey5 event_key5(const TraceEvent& event) {
    return EventKey5{event.request_seq, event.layer_id, static_cast<uint8_t>(event.phase),
                     event.round_id, event.expert_id};
}

struct ValidatedTrace {
    std::vector<RoundKey4> round_keys;
    std::vector<size_t> events_per_round;
};

bool validate_trace(const TraceLog& log, const ReplayConfig& config, ValidatedTrace& validated,
                    std::string& err) {
    validated = ValidatedTrace{};
    if (log.rounds.size() > config.max_rounds) {
        err = "replay trace exceeds max_rounds";
        return false;
    }
    if (log.events.size() > config.max_events) {
        err = "replay trace exceeds max_events";
        return false;
    }

    std::map<RoundKey4, size_t> round_index;
    std::map<PhaseKey, TraceRound> last_round_by_phase;
    bool have_last_round = false;
    RoundKey4 last_round{};
    for (size_t i = 0; i < log.rounds.size(); ++i) {
        const TraceRound& round = log.rounds[i];
        if (round.request_seq == 0 || round.round_id == 0 || !valid_phase(round.phase)) {
            err = "replay round has invalid request_seq/round_id/phase";
            return false;
        }
        const RoundKey4 key = round_key4(round);
        if (have_last_round && !(key > last_round)) {
            err = "replay rounds are not in strictly increasing canonical order";
            return false;
        }
        have_last_round = true;
        last_round = key;
        if (!round_index.emplace(key, i).second) {
            err = "replay duplicate round key";
            return false;
        }
        const PhaseKey pkey{round.layer_id, static_cast<uint8_t>(round.phase)};
        auto prev = last_round_by_phase.find(pkey);
        if (prev != last_round_by_phase.end()) {
            if (round.round_id <= prev->second.round_id) {
                err = "replay round_id not strictly increasing per layer/phase";
                return false;
            }
            if (round.elapsed_ns && prev->second.elapsed_ns &&
                *round.elapsed_ns < *prev->second.elapsed_ns) {
                err = "replay elapsed_ns regressed per layer/phase";
                return false;
            }
            if (round.elapsed_ns) prev->second.elapsed_ns = round.elapsed_ns;
            prev->second.round_id = round.round_id;
        } else {
            last_round_by_phase.emplace(pkey, round);
        }
    }

    validated.round_keys.reserve(log.rounds.size());
    for (const TraceRound& round : log.rounds) validated.round_keys.push_back(round_key4(round));
    validated.events_per_round.assign(log.rounds.size(), 0);

    bool have_last_event = false;
    EventKey5 last_event{};
    for (const TraceEvent& event : log.events) {
        if (event.request_seq == 0 || event.round_id == 0 || event.rows == 0 ||
            !valid_phase(event.phase) || !valid_tier(event.tier)) {
            err = "replay event has invalid request/round/rows/phase/tier";
            return false;
        }
        const RoundKey4 rkey{event.request_seq, event.layer_id, static_cast<uint8_t>(event.phase),
                             event.round_id};
        const auto found = round_index.find(rkey);
        if (found == round_index.end()) {
            err = "replay event has no matching round";
            return false;
        }
        const EventKey5 ekey = event_key5(event);
        if (have_last_event && !(ekey > last_event)) {
            err = "replay events are not in strictly increasing canonical order";
            return false;
        }
        have_last_event = true;
        last_event = ekey;
        ++validated.events_per_round[found->second];
    }
    return true;
}

struct SegmentAccumulator {
    ReplaySegmentMetrics metrics;
    std::set<ExpertKey> keys;
    std::set<uint32_t> experts;
    std::set<uint32_t> layers;
    bool have_elapsed = false;
    uint64_t min_elapsed = 0;
    uint64_t max_elapsed = 0;
    uint64_t request_count = 0;

    void add_round(const TraceRound& round, uint64_t events_in_round) {
        ReplayCounters& c = metrics.counters;
        ++c.round_count;
        const size_t phase_idx = static_cast<size_t>(round.phase);
        ++metrics.phases[phase_idx].round_count;
        if (round.elapsed_ns) {
            ++c.known_elapsed_round_count;
            const uint64_t value = *round.elapsed_ns;
            if (!have_elapsed) {
                have_elapsed = true;
                min_elapsed = value;
                max_elapsed = value;
            } else {
                min_elapsed = std::min(min_elapsed, value);
                max_elapsed = std::max(max_elapsed, value);
            }
        } else {
            ++c.unknown_elapsed_round_count;
        }
        if (events_in_round == 0) ++c.empty_round_count;
        c.max_events_per_round = std::max(c.max_events_per_round, events_in_round);
    }

    void add_event(const TraceEvent& event) {
        ReplayCounters& c = metrics.counters;
        ++c.route_event_count;
        sat_add(c.routed_rows_total, event.rows);
        if (event.transfer_bytes > 0) ++c.transfer_event_count;
        sat_add(c.transfer_bytes_total, event.transfer_bytes);
        sat_add(c.transfer_ns_total, event.transfer_ns);
        sat_add(c.compute_ns_total, event.compute_ns);
        const ExpertKey key{event.layer_id, static_cast<uint8_t>(event.phase), event.expert_id};
        keys.insert(key);
        experts.insert(event.expert_id);
        layers.insert(event.layer_id);
        const size_t phase_idx = static_cast<size_t>(event.phase);
        ReplayPhaseCounters& p = metrics.phases[phase_idx];
        ++p.route_event_count;
        sat_add(p.routed_rows_total, event.rows);
        sat_add(p.transfer_bytes_total, event.transfer_bytes);
        sat_add(p.transfer_ns_total, event.transfer_ns);
        sat_add(p.compute_ns_total, event.compute_ns);
        const size_t tier_idx = static_cast<size_t>(event.tier);
        ReplayTierCounters& t = metrics.tiers[tier_idx];
        ++t.route_event_count;
        sat_add(t.routed_rows_total, event.rows);
        sat_add(t.transfer_bytes_total, event.transfer_bytes);
        sat_add(t.transfer_ns_total, event.transfer_ns);
        sat_add(t.compute_ns_total, event.compute_ns);
    }

    void finish(uint64_t requests) {
        ReplayCounters& c = metrics.counters;
        request_count = requests;
        c.request_count = requests;
        c.distinct_expert_phase_keys = keys.size();
        c.repeat_route_event_count =
            c.route_event_count >= c.distinct_expert_phase_keys
                ? c.route_event_count - c.distinct_expert_phase_keys
                : 0;
        c.distinct_expert_ids = experts.size();
        c.distinct_layers = layers.size();
        if (have_elapsed) c.elapsed_span_ns = max_elapsed - min_elapsed;
        sat_add(c.recorded_event_ns_total, c.transfer_ns_total);
        sat_add(c.recorded_event_ns_total, c.compute_ns_total);
        metrics.local_route_ratio =
            c.route_event_count == 0
                ? 0.0
                : static_cast<double>(metrics.tiers[static_cast<size_t>(TraceTier::gpu_local)]
                                          .route_event_count) /
                      static_cast<double>(c.route_event_count);
        metrics.repeat_route_ratio =
            c.route_event_count == 0
                ? 0.0
                : static_cast<double>(c.repeat_route_event_count) /
                      static_cast<double>(c.route_event_count);
        metrics.transfer_bytes_per_routed_row =
            c.routed_rows_total == 0
                ? 0.0
                : static_cast<double>(c.transfer_bytes_total) /
                      static_cast<double>(c.routed_rows_total);
        metrics.recorded_event_ns_per_route =
            c.route_event_count == 0
                ? 0.0
                : static_cast<double>(c.recorded_event_ns_total) /
                      static_cast<double>(c.route_event_count);
    }
};

bool compute_split_counts(size_t request_count, const ReplaySplitPercent& split, size_t& train,
                          size_t& validation, size_t& holdout, std::string& err) {
    if (request_count < 3) {
        err = "replay chronological split requires at least 3 requests";
        return false;
    }
    train = request_count * static_cast<size_t>(split.train) / 100;
    validation = request_count * static_cast<size_t>(split.validation) / 100;
    if (train == 0) train = 1;
    if (validation == 0) validation = 1;
    while (train + validation >= request_count) {
        if (train >= validation && train > 1) {
            --train;
        } else if (validation > 1) {
            --validation;
        } else {
            err = "replay split cannot assign non-empty segments";
            return false;
        }
    }
    holdout = request_count - train - validation;
    return true;
}

void append_u64(std::string& out, uint64_t value) { out += std::to_string(value); }

void append_double(std::string& out, double value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec == std::errc()) {
        out.append(buffer, result.ptr);
    } else {
        out += "0";
    }
}

void append_key(std::string& out, const char* key, bool first = false) {
    if (!first) out.push_back(',');
    out.push_back('"');
    out += key;
    out += "\":";
}

void append_u64_field(std::string& out, const char* key, uint64_t value, bool& first) {
    append_key(out, key, first);
    first = false;
    append_u64(out, value);
}

void append_double_field(std::string& out, const char* key, double value, bool& first) {
    append_key(out, key, first);
    first = false;
    append_double(out, value);
}

void append_counters(std::string& out, const ReplayCounters& c) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "request_count", c.request_count, first);
    append_u64_field(out, "round_count", c.round_count, first);
    append_u64_field(out, "route_event_count", c.route_event_count, first);
    append_u64_field(out, "empty_round_count", c.empty_round_count, first);
    append_u64_field(out, "routed_rows_total", c.routed_rows_total, first);
    append_u64_field(out, "distinct_expert_phase_keys", c.distinct_expert_phase_keys, first);
    append_u64_field(out, "repeat_route_event_count", c.repeat_route_event_count, first);
    append_u64_field(out, "distinct_expert_ids", c.distinct_expert_ids, first);
    append_u64_field(out, "distinct_layers", c.distinct_layers, first);
    append_u64_field(out, "unknown_elapsed_round_count", c.unknown_elapsed_round_count, first);
    append_u64_field(out, "known_elapsed_round_count", c.known_elapsed_round_count, first);
    append_u64_field(out, "elapsed_span_ns", c.elapsed_span_ns, first);
    append_u64_field(out, "transfer_event_count", c.transfer_event_count, first);
    append_u64_field(out, "transfer_bytes_total", c.transfer_bytes_total, first);
    append_u64_field(out, "transfer_ns_total", c.transfer_ns_total, first);
    append_u64_field(out, "compute_ns_total", c.compute_ns_total, first);
    append_u64_field(out, "recorded_event_ns_total", c.recorded_event_ns_total, first);
    append_u64_field(out, "max_events_per_round", c.max_events_per_round, first);
    append_u64_field(out, "max_rounds_per_request", c.max_rounds_per_request, first);
    append_u64_field(out, "dropped_events", c.dropped_events, first);
    out.push_back('}');
}

void append_phase(std::string& out, const ReplayPhaseCounters& p) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "round_count", p.round_count, first);
    append_u64_field(out, "route_event_count", p.route_event_count, first);
    append_u64_field(out, "routed_rows_total", p.routed_rows_total, first);
    append_u64_field(out, "transfer_bytes_total", p.transfer_bytes_total, first);
    append_u64_field(out, "transfer_ns_total", p.transfer_ns_total, first);
    append_u64_field(out, "compute_ns_total", p.compute_ns_total, first);
    out.push_back('}');
}

void append_tier(std::string& out, const ReplayTierCounters& t) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "route_event_count", t.route_event_count, first);
    append_u64_field(out, "routed_rows_total", t.routed_rows_total, first);
    append_u64_field(out, "transfer_bytes_total", t.transfer_bytes_total, first);
    append_u64_field(out, "transfer_ns_total", t.transfer_ns_total, first);
    append_u64_field(out, "compute_ns_total", t.compute_ns_total, first);
    out.push_back('}');
}

void append_segment(std::string& out, const ReplaySegmentMetrics& s) {
    out += "{\"counters\":";
    append_counters(out, s.counters);
    out += ",\"phases\":{\"prefill\":";
    append_phase(out, s.phases[static_cast<size_t>(ExpertPhase::prefill)]);
    out += ",\"decode\":";
    append_phase(out, s.phases[static_cast<size_t>(ExpertPhase::decode)]);
    out += ",\"verify\":";
    append_phase(out, s.phases[static_cast<size_t>(ExpertPhase::verify)]);
    out += ",\"draft\":";
    append_phase(out, s.phases[static_cast<size_t>(ExpertPhase::draft)]);
    out += "},\"tiers\":{\"gpu_local\":";
    append_tier(out, s.tiers[static_cast<size_t>(TraceTier::gpu_local)]);
    out += ",\"peer\":";
    append_tier(out, s.tiers[static_cast<size_t>(TraceTier::peer)]);
    out += ",\"host_pinned\":";
    append_tier(out, s.tiers[static_cast<size_t>(TraceTier::host_pinned)]);
    out += ",\"host_pageable\":";
    append_tier(out, s.tiers[static_cast<size_t>(TraceTier::host_pageable)]);
    out += ",\"cpu\":";
    append_tier(out, s.tiers[static_cast<size_t>(TraceTier::cpu)]);
    out += "},\"ratios\":{";
    bool first = true;
    append_double_field(out, "local_route_ratio", s.local_route_ratio, first);
    append_double_field(out, "repeat_route_ratio", s.repeat_route_ratio, first);
    append_double_field(out, "transfer_bytes_per_routed_row", s.transfer_bytes_per_routed_row,
                        first);
    append_double_field(out, "recorded_event_ns_per_route", s.recorded_event_ns_per_route, first);
    out += "}}";
}

}  // namespace

const char* trace_replay_schema_version() { return kSchema; }

bool replay_trace(const TraceLog& log, const TraceExpectation& expected, const ReplayConfig& config,
                  const std::string& source_label, bool synthetic_fixture, ReplayReport& out,
                  std::string& err) {
    out = ReplayReport{};
    if (!valid_config(config, err)) return false;
    if (!valid_identity(expected.identity, config, err)) return false;
    if (!safe_token(source_label, config.max_string_bytes)) {
        err = "replay source label is empty/unsafe/oversized";
        return false;
    }
    ValidatedTrace validated;
    if (!validate_trace(log, config, validated, err)) return false;

    std::vector<uint64_t> request_order;
    request_order.reserve(log.rounds.size());
    for (const TraceRound& round : log.rounds) {
        if (request_order.empty() || request_order.back() != round.request_seq) {
            request_order.push_back(round.request_seq);
        }
    }
    size_t train_requests = 0;
    size_t validation_requests = 0;
    size_t holdout_requests = 0;
    if (!compute_split_counts(request_order.size(), config.split, train_requests,
                              validation_requests, holdout_requests, err)) {
        return false;
    }

    std::map<uint64_t, uint8_t> segment_by_request;
    for (size_t i = 0; i < request_order.size(); ++i) {
        uint8_t segment = 2;
        if (i < train_requests) segment = 0;
        else if (i < train_requests + validation_requests) segment = 1;
        segment_by_request.emplace(request_order[i], segment);
    }

    SegmentAccumulator train_acc;
    SegmentAccumulator validation_acc;
    SegmentAccumulator holdout_acc;
    SegmentAccumulator total_acc;
    std::map<uint64_t, uint64_t> rounds_per_request;

    size_t event_cursor = 0;
    for (size_t round_idx = 0; round_idx < log.rounds.size(); ++round_idx) {
        const TraceRound& round = log.rounds[round_idx];
        const uint8_t segment = segment_by_request.at(round.request_seq);
        const uint64_t event_count = validated.events_per_round[round_idx];
        ++rounds_per_request[round.request_seq];
        auto add_round = [&](SegmentAccumulator& acc) {
            acc.add_round(round, event_count);
            acc.metrics.counters.max_rounds_per_request =
                std::max(acc.metrics.counters.max_rounds_per_request,
                         rounds_per_request[round.request_seq]);
        };
        add_round(total_acc);
        if (segment == 0) add_round(train_acc);
        else if (segment == 1) add_round(validation_acc);
        else add_round(holdout_acc);
        for (uint64_t i = 0; i < event_count; ++i) {
            const TraceEvent& event = log.events[event_cursor++];
            total_acc.add_event(event);
            if (segment == 0) train_acc.add_event(event);
            else if (segment == 1) validation_acc.add_event(event);
            else holdout_acc.add_event(event);
        }
    }
    if (event_cursor != log.events.size()) {
        err = "replay events were not consumed in canonical round order";
        return false;
    }

    train_acc.finish(train_requests);
    validation_acc.finish(validation_requests);
    holdout_acc.finish(holdout_requests);
    total_acc.finish(request_order.size());
    total_acc.metrics.counters.dropped_events = log.dropped_events;

    out.identity = expected.identity;
    out.stats_epoch = expected.stats_epoch;
    out.placement_generation = expected.placement_generation;
    out.source_label = source_label;
    out.synthetic_fixture = synthetic_fixture;
    out.config = config;
    out.train = train_acc.metrics;
    out.validation = validation_acc.metrics;
    out.holdout = holdout_acc.metrics;
    out.total = total_acc.metrics;
    return true;
}

std::string render_trace_replay_report_json(const ReplayReport& report) {
    std::string out;
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"replay-report\",\"scope\":"
           "\"cpu-offline-trace-replay-counters-only-no-hardware-tps\","
           "\"ordering\":\"canonical-trace-order\",\"source\":\"";
    out += report.source_label;
    out += "\",\"synthetic_fixture\":";
    out += report.synthetic_fixture ? "true" : "false";
    out += ",\"identity\":{\"model_id\":\"";
    out += report.identity.model_id;
    out += "\",\"pack_sha256\":\"";
    out += report.identity.pack_sha256;
    out += "\",\"engine_commit\":\"";
    out += report.identity.engine_commit;
    out += "\",\"topology_hash\":\"";
    out += report.identity.topology_hash;
    out += "\",\"run_id\":\"";
    out += report.identity.run_id;
    out += "\"},\"stats_epoch\":";
    append_u64(out, report.stats_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, report.placement_generation);
    out += ",\"config\":{\"split_train_pct\":";
    append_u64(out, report.config.split.train);
    out += ",\"split_validation_pct\":";
    append_u64(out, report.config.split.validation);
    out += ",\"split_holdout_pct\":";
    append_u64(out, report.config.split.holdout);
    out += ",\"seed\":";
    append_u64(out, report.config.seed);
    out += ",\"max_rounds\":";
    append_u64(out, report.config.max_rounds);
    out += ",\"max_events\":";
    append_u64(out, report.config.max_events);
    out += ",\"max_string_bytes\":";
    append_u64(out, report.config.max_string_bytes);
    out += "},\"segments\":{\"train\":";
    append_segment(out, report.train);
    out += ",\"validation\":";
    append_segment(out, report.validation);
    out += ",\"holdout\":";
    append_segment(out, report.holdout);
    out += ",\"total\":";
    append_segment(out, report.total);
    out += "}}\n";
    return out;
}

}  // namespace basalt::core
