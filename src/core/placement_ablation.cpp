// src/core/placement_ablation.cpp - deterministic CBO-07 offline trace replay ablations.
#include "basalt/core/placement_ablation.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo-placement-ablation-report-v1";

using ExpertKey = std::pair<uint32_t, uint32_t>;

bool valid_policy(AblationPolicy policy) {
    switch (policy) {
        case AblationPolicy::no_cache:
        case AblationPolicy::static_profile:
        case AblationPolicy::lru:
        case AblationPolicy::lfu:
        case AblationPolicy::decayed_heat:
            return true;
    }
    return false;
}

bool valid_ageing(AblationAgeingMode mode) {
    switch (mode) {
        case AblationAgeingMode::rounds:
        case AblationAgeingMode::active_time:
        case AblationAgeingMode::combined:
            return true;
    }
    return false;
}

bool uses_rounds(AblationAgeingMode mode) {
    return mode == AblationAgeingMode::rounds || mode == AblationAgeingMode::combined;
}

bool uses_time(AblationAgeingMode mode) {
    return mode == AblationAgeingMode::active_time || mode == AblationAgeingMode::combined;
}

bool finite_nonneg(double value) {
    return std::isfinite(value) && value >= 0.0;
}

bool weight_sum_positive(double a, double b, std::string& err, const char* what) {
    const long double sum = static_cast<long double>(a) + static_cast<long double>(b);
    if (!std::isfinite(sum)) {
        err = std::string("non-finite ") + what + " weight sum";
        return false;
    }
    if (sum <= 0.0L) {
        err = std::string(what) + " weights must have a positive sum";
        return false;
    }
    return true;
}

bool validate_policy_config(const AblationPolicyConfig& c, std::string& err) {
    if (!valid_policy(c.policy)) {
        err = "unknown ablation policy";
        return false;
    }
    if (c.capacity_bytes == 0) {
        err = "ablation capacity_bytes must be > 0";
        return false;
    }
    if (!valid_ageing(c.ageing)) {
        err = "unknown ablation ageing mode";
        return false;
    }
    if (!finite_nonneg(c.time_fast_weight) || !finite_nonneg(c.time_slow_weight) ||
        !finite_nonneg(c.rounds_fast_weight) || !finite_nonneg(c.rounds_slow_weight)) {
        err = "ablation heat weights must be finite and >= 0";
        return false;
    }
    if (c.policy != AblationPolicy::decayed_heat) return true;

    switch (c.ageing) {
        case AblationAgeingMode::rounds:
            if (c.time_fast_weight != 0.0 || c.time_slow_weight != 0.0) {
                err = "rounds ageing requires zero time weights";
                return false;
            }
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight, err,
                                     "rounds")) {
                return false;
            }
            if (c.round_fast_half_life == 0 || c.round_slow_half_life == 0) {
                err = "rounds ageing requires positive round half-lives";
                return false;
            }
            break;
        case AblationAgeingMode::active_time:
            if (c.rounds_fast_weight != 0.0 || c.rounds_slow_weight != 0.0) {
                err = "active_time ageing requires zero rounds weights";
                return false;
            }
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight, err, "time")) {
                return false;
            }
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0) {
                err = "active_time ageing requires positive time half-lives";
                return false;
            }
            break;
        case AblationAgeingMode::combined:
            if (!weight_sum_positive(c.time_fast_weight, c.time_slow_weight, err, "time")) {
                return false;
            }
            if (!weight_sum_positive(c.rounds_fast_weight, c.rounds_slow_weight, err,
                                     "rounds")) {
                return false;
            }
            if (c.time_fast_half_life_ns == 0 || c.time_slow_half_life_ns == 0 ||
                c.round_fast_half_life == 0 || c.round_slow_half_life == 0) {
                err = "combined ageing requires positive time and round half-lives";
                return false;
            }
            break;
    }
    return true;
}

bool build_catalog(const std::vector<AblationExpertSpec>& input,
                   std::map<ExpertKey, size_t>& index,
                   std::vector<AblationExpertSpec>& ordered, std::string& err) {
    std::map<ExpertKey, AblationExpertSpec> by_key;
    for (const AblationExpertSpec& spec : input) {
        if (spec.alloc_bytes == 0) {
            err = "catalog alloc_bytes must be > 0";
            return false;
        }
        if (!finite_nonneg(spec.static_priority)) {
            err = "catalog static_priority must be finite and >= 0";
            return false;
        }
        const ExpertKey key{spec.layer_id, spec.expert_id};
        if (!by_key.emplace(key, spec).second) {
            err = "catalog has duplicate (layer_id, expert_id)";
            return false;
        }
    }
    ordered.clear();
    ordered.reserve(by_key.size());
    index.clear();
    for (const auto& entry : by_key) {
        index.emplace(entry.first, ordered.size());
        ordered.push_back(entry.second);
    }
    return true;
}

long double decay_factor(uint64_t delta, uint64_t half_life) {
    if (delta == 0) return 1.0L;
    return std::pow(0.5L, static_cast<long double>(delta) /
                                static_cast<long double>(half_life));
}

void sat_add(uint64_t& target, uint64_t value) {
    if (std::numeric_limits<uint64_t>::max() - target < value) {
        target = std::numeric_limits<uint64_t>::max();
    } else {
        target += value;
    }
}

void sat_inc(uint64_t& target) {
    if (target != std::numeric_limits<uint64_t>::max()) ++target;
}

struct ExpertRuntime {
    AblationExpertSpec spec;
    bool resident = false;
    uint64_t freq = 0;
    uint64_t last_used_seq = 0;
    bool heat_initialized = false;
    uint64_t heat_last_round = 0;
    uint64_t heat_last_time_ns = 0;
    long double heat_time_fast = 0.0L;
    long double heat_time_slow = 0.0L;
    long double heat_rounds_fast = 0.0L;
    long double heat_rounds_slow = 0.0L;
};

bool update_heat_access(ExpertRuntime& e, uint64_t rows, uint64_t round, uint64_t time_ns,
                        const AblationPolicyConfig& cfg, AblationAgeingMode mode,
                        std::string& err) {
    if (!e.heat_initialized) {
        e.heat_initialized = true;
        e.heat_last_round = round;
        e.heat_last_time_ns = time_ns;
    } else {
        if (uses_rounds(mode)) {
            const uint64_t delta = round - e.heat_last_round;
            e.heat_rounds_fast *= decay_factor(delta, cfg.round_fast_half_life);
            e.heat_rounds_slow *= decay_factor(delta, cfg.round_slow_half_life);
            e.heat_last_round = round;
        }
        if (uses_time(mode)) {
            const uint64_t delta = time_ns - e.heat_last_time_ns;
            e.heat_time_fast *= decay_factor(delta, cfg.time_fast_half_life_ns);
            e.heat_time_slow *= decay_factor(delta, cfg.time_slow_half_life_ns);
            e.heat_last_time_ns = time_ns;
        }
    }
    const long double add = static_cast<long double>(rows);
    e.heat_time_fast += add;
    e.heat_time_slow += add;
    e.heat_rounds_fast += add;
    e.heat_rounds_slow += add;
    if (!std::isfinite(e.heat_time_fast) || !std::isfinite(e.heat_time_slow) ||
        !std::isfinite(e.heat_rounds_fast) || !std::isfinite(e.heat_rounds_slow)) {
        err = "non-finite decayed heat state";
        return false;
    }
    return true;
}

bool decayed_heat_score(const ExpertRuntime& e, uint64_t round, uint64_t time_ns,
                        const AblationPolicyConfig& cfg, AblationAgeingMode mode,
                        long double& score, std::string& err) {
    if (!e.heat_initialized) {
        score = 0.0L;
        return true;
    }
    long double tf = e.heat_time_fast;
    long double ts = e.heat_time_slow;
    long double rf = e.heat_rounds_fast;
    long double rs = e.heat_rounds_slow;
    if (uses_rounds(mode)) {
        const uint64_t delta = round - e.heat_last_round;
        rf *= decay_factor(delta, cfg.round_fast_half_life);
        rs *= decay_factor(delta, cfg.round_slow_half_life);
    }
    if (uses_time(mode)) {
        const uint64_t delta = time_ns - e.heat_last_time_ns;
        tf *= decay_factor(delta, cfg.time_fast_half_life_ns);
        ts *= decay_factor(delta, cfg.time_slow_half_life_ns);
    }
    const long double value =
        static_cast<long double>(cfg.time_fast_weight) * tf +
        static_cast<long double>(cfg.time_slow_weight) * ts +
        static_cast<long double>(cfg.rounds_fast_weight) * rf +
        static_cast<long double>(cfg.rounds_slow_weight) * rs;
    if (!std::isfinite(value)) {
        err = "non-finite decayed heat score";
        return false;
    }
    score = value;
    return true;
}

struct Accumulator {
    AblationSegmentMetrics m;
    std::set<ExpertKey> seen;

    void add_round(size_t phase_idx) {
        sat_inc(m.metrics.round_count);
        sat_inc(m.phases[phase_idx].round_count);
    }

    void add_event(const ExpertKey& key, uint64_t alloc_bytes, size_t phase_idx, bool hit,
                   bool admitted, bool bypass, uint64_t evictions, uint64_t evict_bytes) {
        AblationMetrics& mm = m.metrics;
        AblationPhaseMetrics& p = m.phases[phase_idx];
        sat_inc(mm.route_event_count);
        sat_add(mm.total_access_bytes, alloc_bytes);
        const bool first = seen.insert(key).second;
        if (first) sat_inc(mm.distinct_experts_accessed);
        if (hit) {
            sat_inc(mm.lookup_hits);
            sat_inc(p.lookup_hits);
            sat_add(mm.hit_access_bytes, alloc_bytes);
            sat_add(p.hit_access_bytes, alloc_bytes);
            if (first) sat_inc(mm.unique_load_hit_count);
        } else {
            sat_inc(mm.lookup_misses);
            sat_inc(p.lookup_misses);
            sat_add(mm.source_load_bytes, alloc_bytes);
            sat_add(p.source_load_bytes, alloc_bytes);
        }
        if (admitted) {
            sat_inc(mm.admission_count);
            sat_add(mm.admission_bytes, alloc_bytes);
            sat_inc(p.admission_count);
        }
        if (bypass) sat_inc(mm.bypass_count);
        if (evictions > 0) {
            sat_add(mm.eviction_count, evictions);
            sat_add(mm.eviction_bytes, evict_bytes);
            sat_add(p.eviction_count, evictions);
        }
    }

    void update_peak(uint64_t resident_bytes) {
        if (resident_bytes > m.metrics.peak_resident_bytes) {
            m.metrics.peak_resident_bytes = resident_bytes;
        }
    }

    void finish_ratios() {
        AblationMetrics& mm = m.metrics;
        mm.lookup_hit_ratio =
            mm.route_event_count == 0
                ? 0.0
                : static_cast<double>(mm.lookup_hits) /
                      static_cast<double>(mm.route_event_count);
        mm.unique_load_hit_ratio =
            mm.distinct_experts_accessed == 0
                ? 0.0
                : static_cast<double>(mm.unique_load_hit_count) /
                      static_cast<double>(mm.distinct_experts_accessed);
        mm.byte_hit_ratio =
            mm.total_access_bytes == 0
                ? 0.0
                : static_cast<double>(mm.hit_access_bytes) /
                      static_cast<double>(mm.total_access_bytes);
    }
};

bool choose_static_eligible(const std::vector<ExpertRuntime>& experts, uint64_t capacity,
                            std::vector<bool>& eligible) {
    eligible.assign(experts.size(), false);
    std::vector<size_t> order(experts.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (experts[a].spec.static_priority != experts[b].spec.static_priority) {
            return experts[a].spec.static_priority > experts[b].spec.static_priority;
        }
        return a < b;
    });
    uint64_t remaining = capacity;
    for (const size_t idx : order) {
        const uint64_t bytes = experts[idx].spec.alloc_bytes;
        if (bytes <= remaining) {
            eligible[idx] = true;
            remaining -= bytes;
        }
    }
    return true;
}

bool select_victim(const std::vector<ExpertRuntime>& experts, AblationPolicy policy,
                   uint64_t round, uint64_t time_ns, const AblationPolicyConfig& cfg,
                   AblationAgeingMode mode, size_t& victim, std::string& err) {
    bool found = false;
    size_t best = 0;
    long double best_score = 0.0L;
    for (size_t idx = 0; idx < experts.size(); ++idx) {
        const ExpertRuntime& e = experts[idx];
        if (!e.resident) continue;
        long double score = 0.0L;
        if (policy == AblationPolicy::decayed_heat) {
            if (!decayed_heat_score(e, round, time_ns, cfg, mode, score, err)) {
                return false;
            }
        }
        bool better = !found;
        if (found) {
            switch (policy) {
                case AblationPolicy::lru:
                    better = e.last_used_seq < experts[best].last_used_seq ||
                             (e.last_used_seq == experts[best].last_used_seq && idx < best);
                    break;
                case AblationPolicy::lfu:
                    better = e.freq < experts[best].freq ||
                             (e.freq == experts[best].freq &&
                              (e.last_used_seq < experts[best].last_used_seq ||
                               (e.last_used_seq == experts[best].last_used_seq && idx < best)));
                    break;
                case AblationPolicy::decayed_heat:
                    better = score < best_score ||
                             (score == best_score &&
                              (e.last_used_seq < experts[best].last_used_seq ||
                               (e.last_used_seq == experts[best].last_used_seq && idx < best)));
                    break;
                case AblationPolicy::no_cache:
                case AblationPolicy::static_profile:
                    break;
            }
        }
        if (better) {
            found = true;
            best = idx;
            best_score = score;
        }
    }
    if (!found) {
        err = "ablation eviction requested without a resident victim";
        return false;
    }
    victim = best;
    return true;
}

bool build_request_segments(const TraceLog& log, const ReplayReport& base,
                            std::map<uint64_t, uint8_t>& segment_of, std::string& err) {
    std::vector<uint64_t> order;
    for (const TraceRound& round : log.rounds) {
        if (order.empty() || order.back() != round.request_seq) {
            if (!order.empty() && round.request_seq < order.back()) {
                err = "trace requests are not chronologically ordered";
                return false;
            }
            order.push_back(round.request_seq);
        }
    }
    if (order.size() != base.total.counters.request_count) {
        err = "trace request order count mismatch";
        return false;
    }
    const size_t train_n = static_cast<size_t>(base.train.counters.request_count);
    const size_t val_n = static_cast<size_t>(base.validation.counters.request_count);
    const size_t holdout_n = static_cast<size_t>(base.holdout.counters.request_count);
    if (train_n == 0 || val_n == 0 || holdout_n == 0 ||
        train_n + val_n + holdout_n != order.size()) {
        err = "trace segment split counts are inconsistent";
        return false;
    }
    segment_of.clear();
    for (size_t i = 0; i < order.size(); ++i) {
        const uint8_t seg = i < train_n ? 0 : (i < train_n + val_n ? 1 : 2);
        segment_of.emplace(order[i], seg);
    }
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

void append_json_string(std::string& out, const std::string& value) {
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

void append_key(std::string& out, const char* key, bool& first) {
    if (!first) out.push_back(',');
    first = false;
    out += '"';
    out += key;
    out += "\":";
}

void append_u64_field(std::string& out, const char* key, uint64_t value, bool& first) {
    append_key(out, key, first);
    append_u64(out, value);
}

void append_double_field(std::string& out, const char* key, double value, bool& first) {
    append_key(out, key, first);
    append_double(out, value);
}

void append_metrics(std::string& out, const AblationMetrics& m) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "round_count", m.round_count, first);
    append_u64_field(out, "route_event_count", m.route_event_count, first);
    append_u64_field(out, "lookup_hits", m.lookup_hits, first);
    append_u64_field(out, "lookup_misses", m.lookup_misses, first);
    append_u64_field(out, "unique_load_hit_count", m.unique_load_hit_count, first);
    append_u64_field(out, "distinct_experts_accessed", m.distinct_experts_accessed, first);
    append_u64_field(out, "total_access_bytes", m.total_access_bytes, first);
    append_u64_field(out, "hit_access_bytes", m.hit_access_bytes, first);
    append_u64_field(out, "source_load_bytes", m.source_load_bytes, first);
    append_u64_field(out, "admission_count", m.admission_count, first);
    append_u64_field(out, "admission_bytes", m.admission_bytes, first);
    append_u64_field(out, "eviction_count", m.eviction_count, first);
    append_u64_field(out, "eviction_bytes", m.eviction_bytes, first);
    append_u64_field(out, "bypass_count", m.bypass_count, first);
    append_u64_field(out, "peak_resident_bytes", m.peak_resident_bytes, first);
    append_u64_field(out, "final_resident_bytes", m.final_resident_bytes, first);
    append_double_field(out, "lookup_hit_ratio", m.lookup_hit_ratio, first);
    append_double_field(out, "unique_load_hit_ratio", m.unique_load_hit_ratio, first);
    append_double_field(out, "byte_hit_ratio", m.byte_hit_ratio, first);
    out.push_back('}');
}

void append_phase(std::string& out, const AblationPhaseMetrics& p) {
    out.push_back('{');
    bool first = true;
    append_u64_field(out, "round_count", p.round_count, first);
    append_u64_field(out, "lookup_hits", p.lookup_hits, first);
    append_u64_field(out, "lookup_misses", p.lookup_misses, first);
    append_u64_field(out, "source_load_bytes", p.source_load_bytes, first);
    append_u64_field(out, "hit_access_bytes", p.hit_access_bytes, first);
    append_u64_field(out, "admission_count", p.admission_count, first);
    append_u64_field(out, "eviction_count", p.eviction_count, first);
    out.push_back('}');
}

void append_segment(std::string& out, const AblationSegmentMetrics& s) {
    out.push_back('{');
    bool first = true;
    append_key(out, "metrics", first);
    append_metrics(out, s.metrics);
    append_key(out, "phases", first);
    out.push_back('[');
    for (size_t i = 0; i < s.phases.size(); ++i) {
        if (i != 0) out.push_back(',');
        append_phase(out, s.phases[i]);
    }
    out.push_back(']');
    out.push_back('}');
}

}  // namespace

const char* placement_ablation_schema_version() { return kSchema; }

const char* ablation_policy_code(AblationPolicy policy) {
    switch (policy) {
        case AblationPolicy::no_cache: return "no_cache";
        case AblationPolicy::static_profile: return "static_profile";
        case AblationPolicy::lru: return "lru";
        case AblationPolicy::lfu: return "lfu";
        case AblationPolicy::decayed_heat: return "decayed_heat";
    }
    return "";
}

const char* ablation_ageing_mode_code(AblationAgeingMode mode) {
    switch (mode) {
        case AblationAgeingMode::rounds: return "rounds";
        case AblationAgeingMode::active_time: return "active_time";
        case AblationAgeingMode::combined: return "combined";
    }
    return "";
}

bool replay_placement_ablation(const TraceLog& log, const TraceExpectation& expected,
                               const AblationReplayRequest& request,
                               const std::string& source_label, bool synthetic_fixture,
                               AblationReplayReport& out, std::string& err) {
    out = AblationReplayReport{};
    if (!validate_policy_config(request.policy, err)) return false;

    ReplayReport base;
    if (!replay_trace(log, expected, request.replay, source_label, synthetic_fixture, base,
                      err)) {
        return false;
    }

    std::map<ExpertKey, size_t> catalog_index;
    std::vector<AblationExpertSpec> catalog;
    if (!build_catalog(request.catalog, catalog_index, catalog, err)) return false;

    for (const TraceEvent& event : log.events) {
        const ExpertKey key{event.layer_id, event.expert_id};
        if (catalog_index.find(key) == catalog_index.end()) {
            err = "trace event expert is missing from the ablation catalog";
            return false;
        }
    }

    const AblationPolicyConfig& cfg = request.policy;
    const AblationAgeingMode mode = cfg.ageing;
    const bool time_mode =
        cfg.policy == AblationPolicy::decayed_heat && uses_time(mode);
    if (time_mode) {
        bool have_elapsed = false;
        uint64_t previous = 0;
        for (const TraceRound& round : log.rounds) {
            if (!round.elapsed_ns) {
                err = "decayed_heat time ageing requires elapsed_ns on every round";
                return false;
            }
            if (have_elapsed && *round.elapsed_ns < previous) {
                err = "decayed_heat time ageing requires nondecreasing elapsed_ns";
                return false;
            }
            have_elapsed = true;
            previous = *round.elapsed_ns;
        }
    }

    std::map<uint64_t, uint8_t> segment_of;
    if (!build_request_segments(log, base, segment_of, err)) return false;

    std::vector<ExpertRuntime> experts;
    experts.reserve(catalog.size());
    for (const AblationExpertSpec& spec : catalog) {
        ExpertRuntime runtime;
        runtime.spec = spec;
        experts.push_back(runtime);
    }
    std::vector<bool> eligible;
    choose_static_eligible(experts, cfg.capacity_bytes, eligible);

    std::array<Accumulator, 3> seg_acc;
    Accumulator total_acc;
    uint64_t resident_bytes = 0;
    uint64_t access_seq = 0;
    uint64_t round_seq = 0;
    int current_segment = -1;
    std::array<bool, 3> segment_closed{false, false, false};
    size_t event_cursor = 0;
    const AblationPolicy policy = cfg.policy;

    for (const TraceRound& round : log.rounds) {
        const auto seg_found = segment_of.find(round.request_seq);
        if (seg_found == segment_of.end()) {
            err = "trace round request has no segment assignment";
            return false;
        }
        const uint8_t seg = seg_found->second;
        if (current_segment != static_cast<int>(seg)) {
            if (current_segment >= 0) {
                seg_acc[static_cast<size_t>(current_segment)]
                    .m.metrics.final_resident_bytes = resident_bytes;
                segment_closed[static_cast<size_t>(current_segment)] = true;
            }
            current_segment = static_cast<int>(seg);
            seg_acc[seg].update_peak(resident_bytes);
        }
        ++round_seq;
        const uint64_t time_ns = round.elapsed_ns ? *round.elapsed_ns : 0;
        const size_t phase_idx = static_cast<size_t>(round.phase);
        seg_acc[seg].add_round(phase_idx);
        total_acc.add_round(phase_idx);

        while (event_cursor < log.events.size() &&
               log.events[event_cursor].request_seq == round.request_seq &&
               log.events[event_cursor].layer_id == round.layer_id &&
               log.events[event_cursor].phase == round.phase &&
               log.events[event_cursor].round_id == round.round_id) {
            const TraceEvent& event = log.events[event_cursor++];
            const ExpertKey key{event.layer_id, event.expert_id};
            const size_t idx = catalog_index.at(key);
            ExpertRuntime& e = experts[idx];
            const uint64_t alloc = e.spec.alloc_bytes;

            if (access_seq == std::numeric_limits<uint64_t>::max()) {
                err = "ablation access sequence overflow";
                return false;
            }
            ++access_seq;
            sat_inc(e.freq);
            e.last_used_seq = access_seq;
            if (policy == AblationPolicy::decayed_heat) {
                if (!update_heat_access(e, event.rows, round_seq, time_ns, cfg, mode, err)) {
                    return false;
                }
            }

            const bool hit = e.resident;
            bool admitted = false;
            bool bypass = false;
            uint64_t evictions = 0;
            uint64_t evict_bytes = 0;

            if (!hit) {
                if (policy == AblationPolicy::no_cache) {
                    bypass = true;
                } else if (policy == AblationPolicy::static_profile) {
                    if (eligible[idx] && alloc <= cfg.capacity_bytes - resident_bytes) {
                        e.resident = true;
                        resident_bytes += alloc;
                        admitted = true;
                    } else {
                        bypass = true;
                    }
                } else if (alloc > cfg.capacity_bytes) {
                    bypass = true;
                } else {
                    while (resident_bytes > cfg.capacity_bytes - alloc) {
                        size_t victim = 0;
                        if (!select_victim(experts, policy, round_seq, time_ns, cfg, mode,
                                           victim, err)) {
                            return false;
                        }
                        ExpertRuntime& v = experts[victim];
                        v.resident = false;
                        resident_bytes -= v.spec.alloc_bytes;
                        ++evictions;
                        sat_add(evict_bytes, v.spec.alloc_bytes);
                    }
                    e.resident = true;
                    resident_bytes += alloc;
                    admitted = true;
                }
            }

            seg_acc[seg].add_event(key, alloc, phase_idx, hit, admitted, bypass, evictions,
                                   evict_bytes);
            total_acc.add_event(key, alloc, phase_idx, hit, admitted, bypass, evictions,
                                evict_bytes);
            seg_acc[seg].update_peak(resident_bytes);
            total_acc.update_peak(resident_bytes);
        }
    }

    if (event_cursor != log.events.size()) {
        err = "trace events were not consumed in canonical round order";
        return false;
    }
    if (current_segment < 0) {
        err = "trace has no replayable rounds";
        return false;
    }
    seg_acc[static_cast<size_t>(current_segment)].m.metrics.final_resident_bytes =
        resident_bytes;
    segment_closed[static_cast<size_t>(current_segment)] = true;
    if (!segment_closed[0] || !segment_closed[1] || !segment_closed[2]) {
        err = "trace replay did not cover all chronological segments";
        return false;
    }
    total_acc.m.metrics.final_resident_bytes = resident_bytes;

    for (Accumulator& acc : seg_acc) acc.finish_ratios();
    total_acc.finish_ratios();

    AblationReplayReport report;
    report.identity = expected.identity;
    report.stats_epoch = expected.stats_epoch;
    report.placement_generation = expected.placement_generation;
    report.source_label = source_label;
    report.synthetic_fixture = synthetic_fixture;
    report.trace_dropped_events = log.dropped_events;
    report.trace_complete = log.dropped_events == 0;
    report.replay_config = request.replay;
    report.policy = cfg;
    report.catalog_size = catalog.size();
    report.train = seg_acc[0].m;
    report.validation = seg_acc[1].m;
    report.holdout = seg_acc[2].m;
    report.total = total_acc.m;
    out = std::move(report);
    return true;
}

std::string render_placement_ablation_json(const AblationReplayReport& report) {
    std::string out;
    out += "{\"schema\":\"";
    out += kSchema;
    out += "\",\"kind\":\"placement-ablation-report\",\"scope\":"
           "\"cpu-offline-causal-trace-replay-ablations-no-hardware-tps\","
           "\"ordering\":\"canonical-trace-order\",\"source\":";
    append_json_string(out, report.source_label);
    out += ",\"synthetic_fixture\":";
    out += report.synthetic_fixture ? "true" : "false";
    out += ",\"trace_dropped_events\":";
    append_u64(out, report.trace_dropped_events);
    out += ",\"trace_complete\":";
    out += report.trace_complete ? "true" : "false";
    out += ",\"identity\":{\"model_id\":";
    append_json_string(out, report.identity.model_id);
    out += ",\"pack_sha256\":";
    append_json_string(out, report.identity.pack_sha256);
    out += ",\"engine_commit\":";
    append_json_string(out, report.identity.engine_commit);
    out += ",\"topology_hash\":";
    append_json_string(out, report.identity.topology_hash);
    out += ",\"run_id\":";
    append_json_string(out, report.identity.run_id);
    out += "},\"stats_epoch\":";
    append_u64(out, report.stats_epoch);
    out += ",\"placement_generation\":";
    append_u64(out, report.placement_generation);
    out += ",\"replay_config\":{\"split_train_pct\":";
    append_u64(out, report.replay_config.split.train);
    out += ",\"split_validation_pct\":";
    append_u64(out, report.replay_config.split.validation);
    out += ",\"split_holdout_pct\":";
    append_u64(out, report.replay_config.split.holdout);
    out += ",\"seed\":";
    append_u64(out, report.replay_config.seed);
    out += ",\"max_rounds\":";
    append_u64(out, report.replay_config.max_rounds);
    out += ",\"max_events\":";
    append_u64(out, report.replay_config.max_events);
    out += ",\"max_string_bytes\":";
    append_u64(out, report.replay_config.max_string_bytes);
    out += "},\"policy\":{\"policy\":\"";
    out += ablation_policy_code(report.policy.policy);
    out += "\",\"capacity_bytes\":";
    append_u64(out, report.policy.capacity_bytes);
    out += ",\"ageing\":\"";
    out += ablation_ageing_mode_code(report.policy.ageing);
    out += "\",\"time_fast_half_life_ns\":";
    append_u64(out, report.policy.time_fast_half_life_ns);
    out += ",\"time_slow_half_life_ns\":";
    append_u64(out, report.policy.time_slow_half_life_ns);
    out += ",\"round_fast_half_life\":";
    append_u64(out, report.policy.round_fast_half_life);
    out += ",\"round_slow_half_life\":";
    append_u64(out, report.policy.round_slow_half_life);
    out += ",\"time_fast_weight\":";
    append_double(out, report.policy.time_fast_weight);
    out += ",\"time_slow_weight\":";
    append_double(out, report.policy.time_slow_weight);
    out += ",\"rounds_fast_weight\":";
    append_double(out, report.policy.rounds_fast_weight);
    out += ",\"rounds_slow_weight\":";
    append_double(out, report.policy.rounds_slow_weight);
    out += "},\"catalog_size\":";
    append_u64(out, report.catalog_size);
    out += ",\"segments\":{\"train\":";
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
