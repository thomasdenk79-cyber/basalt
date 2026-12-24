// src/core/trace_event_codec.cpp - bounded deterministic CBO-04 trace CSV codec.
#include "basalt/core/trace_event_codec.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <map>
#include <string_view>
#include <tuple>
#include <utility>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-trace-events-csv-v1";
constexpr size_t kHeaderFields = 12;
constexpr size_t kRoundFields = 7;
constexpr size_t kEventFields = 11;

bool valid_config(const TraceCodecConfig& config, std::string& err) {
    if (config.max_bytes == 0 || config.max_rows == 0 || config.max_string_bytes == 0) {
        err = "trace codec config limits must be nonzero";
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

bool valid_identity(const TraceIdentity& identity, const TraceCodecConfig& config,
                    std::string& err) {
    if (!safe_token(identity.model_id, config.max_string_bytes) ||
        !safe_token(identity.pack_sha256, config.max_string_bytes) ||
        !safe_token(identity.engine_commit, config.max_string_bytes) ||
        !safe_token(identity.topology_hash, config.max_string_bytes) ||
        !safe_token(identity.run_id, config.max_string_bytes)) {
        err = "trace identity contains empty/unsafe/oversized token";
        return false;
    }
    return true;
}

template <typename T>
bool parse_uint(std::string_view text, T& out) {
    if (text.empty()) return false;
    if (text.size() > 1 && text.front() == '0') return false;
    if (text.front() == '+' || text.front() == '-') return false;
    uint64_t value = 0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc() || result.ptr != last) return false;
    if (value > static_cast<uint64_t>(std::numeric_limits<T>::max())) return false;
    out = static_cast<T>(value);
    return true;
}

std::string fmt_uint(uint64_t value) { return std::to_string(value); }

const char* phase_name(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill: return "prefill";
        case ExpertPhase::decode: return "decode";
        case ExpertPhase::verify: return "verify";
        case ExpertPhase::draft: return "draft";
    }
    return "";
}

bool phase_from(std::string_view text, ExpertPhase& out) {
    if (text == "prefill") out = ExpertPhase::prefill;
    else if (text == "decode") out = ExpertPhase::decode;
    else if (text == "verify") out = ExpertPhase::verify;
    else if (text == "draft") out = ExpertPhase::draft;
    else return false;
    return true;
}

const char* tier_name(TraceTier tier) {
    switch (tier) {
        case TraceTier::gpu_local: return "gpu_local";
        case TraceTier::peer: return "peer";
        case TraceTier::host_pinned: return "host_pinned";
        case TraceTier::host_pageable: return "host_pageable";
        case TraceTier::cpu: return "cpu";
    }
    return "";
}

bool tier_from(std::string_view text, TraceTier& out) {
    if (text == "gpu_local") out = TraceTier::gpu_local;
    else if (text == "peer") out = TraceTier::peer;
    else if (text == "host_pinned") out = TraceTier::host_pinned;
    else if (text == "host_pageable") out = TraceTier::host_pageable;
    else if (text == "cpu") out = TraceTier::cpu;
    else return false;
    return true;
}

std::string fmt_elapsed(const std::optional<uint64_t>& elapsed) {
    return elapsed ? fmt_uint(*elapsed) : std::string("unknown");
}

bool parse_elapsed(std::string_view text, std::optional<uint64_t>& out) {
    if (text == "unknown") {
        out.reset();
        return true;
    }
    uint64_t value = 0;
    if (!parse_uint(text, value)) return false;
    out = value;
    return true;
}

std::string join_fields(const std::vector<std::string>& fields) {
    std::string line;
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i != 0) line.push_back(',');
        line += fields[i];
    }
    line.push_back('\n');
    return line;
}

bool append_line(std::string& out, const std::vector<std::string>& fields,
                 const TraceCodecConfig& config, std::string& err) {
    std::string line = join_fields(fields);
    if (line.size() > config.max_bytes || out.size() > config.max_bytes - line.size()) {
        err = "trace export exceeds max_bytes";
        return false;
    }
    out += line;
    return true;
}

bool split_lines(std::string_view text, const TraceCodecConfig& config,
                 std::vector<std::string_view>& lines, std::string& err) {
    if (text.empty()) {
        err = "empty trace input";
        return false;
    }
    if (text.size() > config.max_bytes) {
        err = "trace input exceeds max_bytes";
        return false;
    }
    if (text.back() != '\n') {
        err = "trace input missing final newline";
        return false;
    }
    size_t start = 0;
    while (start < text.size()) {
        const size_t end = text.find('\n', start);
        if (end == std::string_view::npos) {
            err = "trace input missing final newline";
            return false;
        }
        const std::string_view line = text.substr(start, end - start);
        if (line.empty()) {
            err = "trace input contains empty line";
            return false;
        }
        if (line.find('\r') != std::string_view::npos) {
            err = "trace input contains CR (CRLF not canonical)";
            return false;
        }
        if (line.find('"') != std::string_view::npos) {
            err = "trace input contains quote (CSV quoting unsupported)";
            return false;
        }
        lines.push_back(line);
        start = end + 1;
    }
    return true;
}

bool split_fields(std::string_view line, std::vector<std::string_view>& fields) {
    fields.clear();
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string_view::npos) {
            fields.push_back(line.substr(start));
            return true;
        }
        fields.push_back(line.substr(start, comma - start));
        start = comma + 1;
    }
}

std::string line_error(size_t line_no, const char* what) {
    return "trace line " + std::to_string(line_no) + ": " + what;
}

using RoundKey = std::tuple<uint32_t, uint8_t, uint64_t>;

RoundKey round_key(const TraceRound& round) {
    return RoundKey{round.layer_id, static_cast<uint8_t>(round.phase), round.round_id};
}

using PhaseKey = std::pair<uint32_t, uint8_t>;

PhaseKey phase_key(uint32_t layer_id, ExpertPhase phase) {
    return PhaseKey{layer_id, static_cast<uint8_t>(phase)};
}

struct Header {
    uint64_t round_count = 0;
    uint64_t event_count = 0;
    uint64_t stats_epoch = 0;
    uint64_t placement_generation = 0;
    uint64_t dropped_events = 0;
    TraceIdentity identity;
};

bool parse_header(std::string_view line, const TraceCodecConfig& config, Header& header,
                  std::string& err) {
    std::vector<std::string_view> fields;
    split_fields(line, fields);
    if (fields.size() != kHeaderFields) {
        err = "trace header has wrong field count";
        return false;
    }
    if (fields[0] != kSchema) {
        err = "trace schema mismatch";
        return false;
    }
    if (fields[1] != "trace") {
        err = "trace header kind mismatch";
        return false;
    }
    if (!parse_uint(fields[2], header.round_count) ||
        !parse_uint(fields[3], header.event_count) ||
        !parse_uint(fields[4], header.stats_epoch) ||
        !parse_uint(fields[5], header.placement_generation) ||
        !parse_uint(fields[6], header.dropped_events)) {
        err = "trace header has malformed numeric field";
        return false;
    }
    header.identity.model_id = std::string(fields[7]);
    header.identity.pack_sha256 = std::string(fields[8]);
    header.identity.engine_commit = std::string(fields[9]);
    header.identity.topology_hash = std::string(fields[10]);
    header.identity.run_id = std::string(fields[11]);
    if (!valid_identity(header.identity, config, err)) return false;
    return true;
}

bool valid_export_round(const TraceRound& round) {
    return round.request_seq > 0 && round.round_id > 0 && phase_name(round.phase)[0] != '\0';
}

bool valid_export_event(const TraceEvent& event) {
    return event.request_seq > 0 && event.round_id > 0 && event.rows > 0 &&
           phase_name(event.phase)[0] != '\0' && tier_name(event.tier)[0] != '\0';
}

}  // namespace

const char* trace_event_schema_version() { return kSchema; }

bool export_trace_events_csv(const TraceLog& log, const TraceIdentity& identity,
                             uint64_t stats_epoch, uint64_t placement_generation,
                             const TraceCodecConfig& config, std::string& out, std::string& err) {
    out.clear();
    if (!valid_config(config, err)) return false;
    if (!valid_identity(identity, config, err)) return false;
    if (log.rounds.size() > config.max_rows ||
        log.events.size() > config.max_rows - log.rounds.size()) {
        err = "trace export exceeds max_rows";
        return false;
    }

    std::vector<TraceRound> rounds = log.rounds;
    for (const TraceRound& round : rounds) {
        if (!valid_export_round(round)) {
            err = "trace export round has invalid request/round/phase";
            return false;
        }
    }
    std::sort(rounds.begin(), rounds.end(), [](const TraceRound& a, const TraceRound& b) {
        return std::tie(a.request_seq, a.layer_id, a.phase, a.round_id) <
               std::tie(b.request_seq, b.layer_id, b.phase, b.round_id);
    });

    std::map<RoundKey, size_t> round_index;
    std::map<PhaseKey, TraceRound> last_round_by_phase;
    for (size_t i = 0; i < rounds.size(); ++i) {
        const TraceRound& round = rounds[i];
        if (!round_index.emplace(round_key(round), i).second) {
            err = "trace export duplicate round key";
            return false;
        }
        const PhaseKey pkey = phase_key(round.layer_id, round.phase);
        auto prev = last_round_by_phase.find(pkey);
        if (prev != last_round_by_phase.end()) {
            if (round.round_id <= prev->second.round_id) {
                err = "trace export round_id not strictly increasing per layer/phase";
                return false;
            }
            if (round.elapsed_ns && prev->second.elapsed_ns &&
                *round.elapsed_ns < *prev->second.elapsed_ns) {
                err = "trace export elapsed_ns regressed per layer/phase";
                return false;
            }
            if (round.elapsed_ns) prev->second.elapsed_ns = round.elapsed_ns;
            prev->second.round_id = round.round_id;
        } else {
            last_round_by_phase.emplace(pkey, round);
        }
    }

    std::vector<std::vector<TraceEvent>> events_by_round(rounds.size());
    for (const TraceEvent& event : log.events) {
        if (!valid_export_event(event)) {
            err = "trace export event has invalid request/round/rows/phase/tier";
            return false;
        }
        const auto found = round_index.find(
            RoundKey{event.layer_id, static_cast<uint8_t>(event.phase), event.round_id});
        if (found == round_index.end()) {
            err = "trace export event has no matching round";
            return false;
        }
        const TraceRound& round = rounds[found->second];
        if (event.request_seq != round.request_seq) {
            err = "trace export event request_seq differs from its round";
            return false;
        }
        events_by_round[found->second].push_back(event);
    }
    for (auto& group : events_by_round) {
        std::sort(group.begin(), group.end(), [](const TraceEvent& a, const TraceEvent& b) {
            return a.expert_id < b.expert_id;
        });
        for (size_t i = 1; i < group.size(); ++i) {
            if (group[i].expert_id == group[i - 1].expert_id) {
                err = "trace export duplicate event expert in round";
                return false;
            }
        }
    }

    std::string result;
    if (!append_line(result,
                     {kSchema, "trace", fmt_uint(rounds.size()), fmt_uint(log.events.size()),
                      fmt_uint(stats_epoch), fmt_uint(placement_generation),
                      fmt_uint(log.dropped_events), identity.model_id, identity.pack_sha256,
                      identity.engine_commit, identity.topology_hash, identity.run_id},
                     config, err)) {
        return false;
    }
    uint64_t seq = 1;
    for (size_t i = 0; i < rounds.size(); ++i) {
        const TraceRound& round = rounds[i];
        if (!append_line(result,
                         {"R", fmt_uint(seq++), fmt_uint(round.request_seq),
                          fmt_uint(round.layer_id), phase_name(round.phase),
                          fmt_uint(round.round_id), fmt_elapsed(round.elapsed_ns)},
                         config, err)) {
            return false;
        }
        for (const TraceEvent& event : events_by_round[i]) {
            if (!append_line(result,
                             {"E", fmt_uint(seq++), fmt_uint(event.layer_id),
                              phase_name(event.phase), fmt_uint(event.round_id),
                              fmt_uint(event.expert_id), fmt_uint(event.rows),
                              tier_name(event.tier), fmt_uint(event.transfer_bytes),
                              fmt_uint(event.transfer_ns), fmt_uint(event.compute_ns)},
                             config, err)) {
                return false;
            }
        }
    }
    out = std::move(result);
    return true;
}

bool import_trace_events_csv(const std::string& text, const TraceExpectation& expected,
                             const TraceCodecConfig& config, TraceLog& out, std::string& err) {
    out = TraceLog{};
    if (!valid_config(config, err)) return false;
    if (!valid_identity(expected.identity, config, err)) return false;

    std::vector<std::string_view> lines;
    if (!split_lines(text, config, lines, err)) return false;

    Header header;
    if (!parse_header(lines[0], config, header, err)) return false;
    if (header.identity.model_id != expected.identity.model_id ||
        header.identity.pack_sha256 != expected.identity.pack_sha256 ||
        header.identity.engine_commit != expected.identity.engine_commit ||
        header.identity.topology_hash != expected.identity.topology_hash ||
        header.identity.run_id != expected.identity.run_id ||
        header.stats_epoch != expected.stats_epoch ||
        header.placement_generation != expected.placement_generation) {
        err = "trace identity/epoch/generation mismatch";
        return false;
    }
    const uint64_t record_lines = static_cast<uint64_t>(lines.size() - 1);
    if (record_lines > config.max_rows) {
        err = "trace input exceeds max_rows";
        return false;
    }
    if (header.round_count > record_lines ||
        header.event_count != record_lines - header.round_count) {
        err = "trace header counts do not match lines";
        return false;
    }

    TraceLog result;
    result.dropped_events = header.dropped_events;
    result.rounds.reserve(static_cast<size_t>(header.round_count));
    result.events.reserve(static_cast<size_t>(header.event_count));

    uint64_t expected_seq = 1;
    bool have_last_request = false;
    uint64_t last_request_seq = 0;
    std::map<PhaseKey, TraceRound> last_round_by_phase;
    bool have_current_round = false;
    TraceRound current_round;
    bool have_last_expert = false;
    uint32_t last_expert_id = 0;
    using CanonicalRoundKey = std::tuple<uint64_t, uint32_t, uint8_t, uint64_t>;
    bool have_last_round_block = false;
    CanonicalRoundKey last_round_block{};

    for (size_t i = 1; i < lines.size(); ++i) {
        const size_t line_no = i + 1;
        std::vector<std::string_view> f;
        split_fields(lines[i], f);
        if (f.empty()) {
            err = line_error(line_no, "missing record type");
            return false;
        }
        if (f[0] == "R") {
            if (f.size() != kRoundFields) {
                err = line_error(line_no, "round record has wrong field count");
                return false;
            }
            uint64_t seq = 0;
            TraceRound round;
            if (!parse_uint(f[1], seq) || seq != expected_seq) {
                err = line_error(line_no, "round seq is not canonical contiguous");
                return false;
            }
            ++expected_seq;
            if (!parse_uint(f[2], round.request_seq) || round.request_seq == 0) {
                err = line_error(line_no, "round request_seq invalid");
                return false;
            }
            if (!parse_uint(f[3], round.layer_id)) {
                err = line_error(line_no, "round layer_id invalid");
                return false;
            }
            if (!phase_from(f[4], round.phase)) {
                err = line_error(line_no, "round phase invalid");
                return false;
            }
            if (!parse_uint(f[5], round.round_id) || round.round_id == 0) {
                err = line_error(line_no, "round round_id invalid");
                return false;
            }
            if (!parse_elapsed(f[6], round.elapsed_ns)) {
                err = line_error(line_no, "round elapsed_ns invalid");
                return false;
            }
            if (have_last_request && round.request_seq < last_request_seq) {
                err = line_error(line_no, "request_seq regressed");
                return false;
            }
            have_last_request = true;
            last_request_seq = round.request_seq;
            const CanonicalRoundKey round_block{round.request_seq, round.layer_id,
                                                static_cast<uint8_t>(round.phase),
                                                round.round_id};
            if (have_last_round_block && !(round_block > last_round_block)) {
                err = line_error(line_no, "round blocks are not in canonical order");
                return false;
            }
            have_last_round_block = true;
            last_round_block = round_block;
            const PhaseKey pkey = phase_key(round.layer_id, round.phase);
            auto prev = last_round_by_phase.find(pkey);
            if (prev != last_round_by_phase.end()) {
                if (round.round_id <= prev->second.round_id) {
                    err = line_error(line_no, "round_id not strictly increasing per layer/phase");
                    return false;
                }
                if (round.elapsed_ns && prev->second.elapsed_ns &&
                    *round.elapsed_ns < *prev->second.elapsed_ns) {
                    err = line_error(line_no, "elapsed_ns regressed per layer/phase");
                    return false;
                }
                if (round.elapsed_ns) prev->second.elapsed_ns = round.elapsed_ns;
                prev->second.round_id = round.round_id;
            } else {
                last_round_by_phase.emplace(pkey, round);
            }
            if (result.rounds.size() >= header.round_count) {
                err = line_error(line_no, "more rounds than header round_count");
                return false;
            }
            result.rounds.push_back(round);
            current_round = round;
            have_current_round = true;
            have_last_expert = false;
            last_expert_id = 0;
        } else if (f[0] == "E") {
            if (f.size() != kEventFields) {
                err = line_error(line_no, "event record has wrong field count");
                return false;
            }
            uint64_t seq = 0;
            if (!parse_uint(f[1], seq) || seq != expected_seq) {
                err = line_error(line_no, "event seq is not canonical contiguous");
                return false;
            }
            ++expected_seq;
            if (!have_current_round) {
                err = line_error(line_no, "event without preceding round");
                return false;
            }
            TraceEvent event;
            event.request_seq = current_round.request_seq;
            if (!parse_uint(f[2], event.layer_id)) {
                err = line_error(line_no, "event layer_id invalid");
                return false;
            }
            if (!phase_from(f[3], event.phase)) {
                err = line_error(line_no, "event phase invalid");
                return false;
            }
            if (!parse_uint(f[4], event.round_id) || event.round_id == 0) {
                err = line_error(line_no, "event round_id invalid");
                return false;
            }
            if (event.layer_id != current_round.layer_id ||
                event.phase != current_round.phase ||
                event.round_id != current_round.round_id) {
                err = line_error(line_no, "event does not belong to preceding round");
                return false;
            }
            if (!parse_uint(f[5], event.expert_id)) {
                err = line_error(line_no, "event expert_id invalid");
                return false;
            }
            if (have_last_expert && event.expert_id <= last_expert_id) {
                err = line_error(line_no, "event expert_id not strictly increasing in round");
                return false;
            }
            have_last_expert = true;
            last_expert_id = event.expert_id;
            if (!parse_uint(f[6], event.rows) || event.rows == 0) {
                err = line_error(line_no, "event rows invalid");
                return false;
            }
            if (!tier_from(f[7], event.tier)) {
                err = line_error(line_no, "event tier invalid");
                return false;
            }
            if (!parse_uint(f[8], event.transfer_bytes) ||
                !parse_uint(f[9], event.transfer_ns) ||
                !parse_uint(f[10], event.compute_ns)) {
                err = line_error(line_no, "event timing/byte field invalid");
                return false;
            }
            if (result.events.size() >= header.event_count) {
                err = line_error(line_no, "more events than header event_count");
                return false;
            }
            result.events.push_back(event);
        } else {
            err = line_error(line_no, "unknown trace record type");
            return false;
        }
    }

    if (result.rounds.size() != header.round_count ||
        result.events.size() != header.event_count) {
        err = "trace record counts do not match header";
        return false;
    }
    out = std::move(result);
    return true;
}

}  // namespace basalt::core
