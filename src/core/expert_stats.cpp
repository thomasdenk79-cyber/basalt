// src/core/expert_stats.cpp - minimal lazy-decaying expert demand collector.
#include "basalt/core/expert_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace basalt::core {
namespace {

constexpr double kMaxHeat = std::numeric_limits<double>::max();

}  // namespace

StatsSnapshot::StatsSnapshot(uint64_t generation_, uint64_t epoch_, uint64_t overflow_count_,
                             std::vector<ExpertStats> experts_, std::vector<ExpertRoundStats> rounds_)
    : generation(generation_),
      epoch(epoch_),
      overflow_count(overflow_count_),
      experts(std::move(experts_)),
      rounds(std::move(rounds_)) {}

ExpertStatsCollector::ExpertStatsCollector(ExpertHeatConfig heat, ExpertAllocBytes alloc_bytes,
                                           MonotonicClock clock, size_t capacity)
    : heat_config_(heat),
      alloc_bytes_(std::move(alloc_bytes)),
      clock_(std::move(clock)),
      capacity_(std::max<size_t>(1, capacity)) {
    if (!alloc_bytes_) throw std::invalid_argument("expert stats allocator callback required");
    if (heat_config_.time_fast_half_life_ns == 0 || heat_config_.time_slow_half_life_ns == 0 ||
        heat_config_.round_fast_half_life == 0 || heat_config_.round_slow_half_life == 0)
        throw std::invalid_argument("expert stats half-lives must be nonzero");
    round_states_.reserve(capacity_);
    entries_.reserve(capacity_);
}

bool ExpertStatsCollector::valid_phase(ExpertPhase phase) {
    switch (phase) {
        case ExpertPhase::prefill:
        case ExpertPhase::decode:
        case ExpertPhase::verify:
        case ExpertPhase::draft:
            return true;
        default:
            return false;
    }
}

void ExpertStatsCollector::note_overflow() {
    if (overflow_ != std::numeric_limits<uint64_t>::max()) ++overflow_;
}

void ExpertStatsCollector::add_saturated(uint64_t& value, uint64_t increment, uint64_t& overflow) {
    if (std::numeric_limits<uint64_t>::max() - value < increment) {
        value = std::numeric_limits<uint64_t>::max();
        if (overflow != std::numeric_limits<uint64_t>::max()) ++overflow;
    } else {
        value += increment;
    }
}

void ExpertStatsCollector::increment_saturated(uint64_t& value, uint64_t& overflow) {
    if (value == std::numeric_limits<uint64_t>::max()) {
        if (overflow != std::numeric_limits<uint64_t>::max()) ++overflow;
    } else {
        ++value;
    }
}

double ExpertStatsCollector::decay(double value, uint64_t elapsed, uint64_t half_life) {
    if (!std::isfinite(value) || value <= 0) return 0;
    if (elapsed == 0) return value;
    if (half_life == 0) return 0;
    const double exponent = -static_cast<double>(elapsed) / static_cast<double>(half_life);
    const double result = value * std::exp2(exponent);
    return std::isfinite(result) && result > 0 ? result : 0;
}

void ExpertStatsCollector::add_heat(double& value, uint64_t increment, uint64_t& overflow) {
    if (!std::isfinite(value) || value < 0) value = 0;
    if (increment == 0) return;
    const double add = static_cast<double>(increment);
    if (!std::isfinite(add) || value >= kMaxHeat || value > kMaxHeat - add) {
        value = kMaxHeat;
        if (overflow != std::numeric_limits<uint64_t>::max()) ++overflow;
    } else {
        value += add;
    }
}

ExpertStatsCollector::RoundState* ExpertStatsCollector::find_round(uint32_t layer, ExpertPhase phase) {
    for (RoundState& round : round_states_) {
        if (round.layer == layer && round.phase == phase) return &round;
    }
    return nullptr;
}

const ExpertStatsCollector::RoundState* ExpertStatsCollector::find_round(uint32_t layer, ExpertPhase phase) const {
    for (const RoundState& round : round_states_) {
        if (round.layer == layer && round.phase == phase) return &round;
    }
    return nullptr;
}

ExpertStatsCollector::Entry* ExpertStatsCollector::find_entry(uint32_t layer, uint32_t expert,
                                                               ExpertPhase phase) {
    for (Entry& entry : entries_) {
        if (entry.layer == layer && entry.expert == expert && entry.phase == phase) return &entry;
    }
    return nullptr;
}

ExpertStatsCollector::RoundState* ExpertStatsCollector::find_or_add_round(uint32_t layer, ExpertPhase phase) {
    if (RoundState* existing = find_round(layer, phase)) return existing;
    if (round_states_.size() >= capacity_) {
        note_overflow();
        return nullptr;
    }
    round_states_.emplace_back();
    RoundState& round = round_states_.back();
    round.layer = layer;
    round.phase = phase;
    return &round;
}

ExpertStatsCollector::Entry* ExpertStatsCollector::find_or_add_entry(uint32_t layer, uint32_t expert,
                                                                      ExpertPhase phase) {
    if (Entry* existing = find_entry(layer, expert, phase)) return existing;
    if (entries_.size() >= capacity_) {
        note_overflow();
        return nullptr;
    }
    entries_.emplace_back();
    Entry& entry = entries_.back();
    entry.layer = layer;
    entry.expert = expert;
    entry.phase = phase;
    return &entry;
}

bool ExpertStatsCollector::observe_round_locked(RoundState& round) {
    if (round.round_exhausted) return false;
    if (round.round_id == 0) {
        round.round_id = 1;
    } else {
        if (round.round_id == std::numeric_limits<uint64_t>::max()) {
            round.round_exhausted = true;
            note_overflow();
            return false;
        }
        ++round.round_id;
    }
    if (clock_) {
        const uint64_t sample = clock_();
        // A broken/non-monotonic test clock must not move time backwards.
        if (!round.elapsed_ns || sample >= *round.elapsed_ns) round.elapsed_ns = sample;
    }
    return true;
}

bool ExpertStatsCollector::observe_round(uint32_t layer, ExpertPhase phase) {
    if (!valid_phase(phase)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    RoundState* round = find_or_add_round(layer, phase);
    return round != nullptr && observe_round_locked(*round);
}

void ExpertStatsCollector::decay_round(RoundState& round) {
    if (round.round_id == 0) return;
    if (!round.have_decay) {
        round.decay_round = round.round_id;
        round.decay_elapsed_ns = round.elapsed_ns.value_or(0);
        round.have_decay = true;
        return;
    }

    const uint64_t round_delta =
        round.round_id >= round.decay_round ? round.round_id - round.decay_round : 0;
    uint64_t time_delta = 0;
    if (round.elapsed_ns && *round.elapsed_ns >= round.decay_elapsed_ns)
        time_delta = *round.elapsed_ns - round.decay_elapsed_ns;

    for (Entry& entry : entries_) {
        if (entry.layer != round.layer || entry.phase != round.phase) continue;
        entry.heat_time_fast = decay(entry.heat_time_fast, time_delta, heat_config_.time_fast_half_life_ns);
        entry.heat_time_slow = decay(entry.heat_time_slow, time_delta, heat_config_.time_slow_half_life_ns);
        entry.heat_rounds_fast = decay(entry.heat_rounds_fast, round_delta, heat_config_.round_fast_half_life);
        entry.heat_rounds_slow = decay(entry.heat_rounds_slow, round_delta, heat_config_.round_slow_half_life);
    }
    round.decay_round = round.round_id;
    round.decay_elapsed_ns = round.elapsed_ns.value_or(0);
}

bool ExpertStatsCollector::record_route(uint32_t layer, uint32_t expert, uint64_t rows, ExpertPhase phase) {
    if (rows == 0 || !valid_phase(phase)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    RoundState* round = find_round(layer, phase);
    if (round == nullptr) round = find_or_add_round(layer, phase);
    if (round == nullptr) return false;
    if (round->round_id == 0 && !observe_round_locked(*round)) return false;
    if (round->round_exhausted) return false;

    // Decay existing rows before adding a new row at the current observed round.
    decay_round(*round);
    Entry* entry = find_or_add_entry(layer, expert, phase);
    if (entry == nullptr) return false;
    if (!entry->has_route || entry->last_route_round != round->round_id) {
        increment_saturated(entry->selected_rounds_total, overflow_);
        entry->last_route_round = round->round_id;
        entry->has_route = true;
    }
    add_saturated(entry->selected_rows_total, rows, overflow_);
    add_heat(entry->heat_time_fast, rows, overflow_);
    add_heat(entry->heat_time_slow, rows, overflow_);
    add_heat(entry->heat_rounds_fast, rows, overflow_);
    add_heat(entry->heat_rounds_slow, rows, overflow_);
    increment_saturated(entry->sample_count, overflow_);
    entry->last_used_round = round->round_id;
    entry->last_sample_round = round->round_id;
    return true;
}

bool ExpertStatsCollector::record_feedback(uint32_t layer, uint32_t expert, uint64_t compute_rows,
                                            ExpertPhase phase) {
    if (!valid_phase(phase)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    RoundState* round = find_round(layer, phase);
    if (round == nullptr) round = find_or_add_round(layer, phase);
    if (round == nullptr) return false;
    if (round->round_id == 0 && !observe_round_locked(*round)) return false;
    if (round->round_exhausted) return false;

    decay_round(*round);
    Entry* entry = find_or_add_entry(layer, expert, phase);
    if (entry == nullptr) return false;
    add_saturated(entry->compute_rows_total, compute_rows, overflow_);
    increment_saturated(entry->sample_count, overflow_);
    entry->last_sample_round = round->round_id;
    return true;
}

ExpertStats ExpertStatsCollector::make_stats(const Entry& entry, const RoundState& round) const {
    ExpertStats result;
    result.layer_id = entry.layer;
    result.expert_id = entry.expert;
    result.phase = entry.phase;
    result.selected_rows_total = entry.selected_rows_total;
    result.selected_rounds_total = entry.selected_rounds_total;
    result.compute_rows_total = entry.compute_rows_total;
    result.last_used_round = entry.last_used_round;
    result.heat_time_fast = entry.heat_time_fast;
    result.heat_time_slow = entry.heat_time_slow;
    result.heat_rounds_fast = entry.heat_rounds_fast;
    result.heat_rounds_slow = entry.heat_rounds_slow;
    result.alloc_bytes = alloc_bytes_(entry.layer, entry.expert);
    result.sample_count = entry.sample_count;
    if (entry.sample_count != 0) {
        // No fixed sample threshold: this is only a transparent sample/round-age
        // heuristic. Residual error and calibrated confidence remain CBO-07 work.
        const double count = static_cast<double>(entry.sample_count);
        const double count_factor = count / (count + 1.0);
        const uint64_t age_rounds =
            round.round_id > entry.last_sample_round ? round.round_id - entry.last_sample_round : 0;
        const double age_factor = decay(1.0, age_rounds, heat_config_.round_slow_half_life);
        const double value = count_factor * age_factor;
        result.confidence = std::isfinite(value) ? std::clamp(value, 0.0, 1.0) : 0.0;
    }
    return result;
}

StatsSnapshot ExpertStatsCollector::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (RoundState& round : round_states_) decay_round(round);

    std::vector<ExpertRoundStats> rounds;
    rounds.reserve(round_states_.size());
    for (const RoundState& round : round_states_) {
        rounds.push_back(ExpertRoundStats{round.layer, round.phase, round.round_id, round.elapsed_ns});
    }

    std::vector<ExpertStats> experts;
    experts.reserve(entries_.size());
    for (const Entry& entry : entries_) {
        const RoundState* round = find_round(entry.layer, entry.phase);
        if (round != nullptr) experts.push_back(make_stats(entry, *round));
    }
    if (generation_ == std::numeric_limits<uint64_t>::max()) {
        note_overflow();
    } else {
        ++generation_;
    }
    return StatsSnapshot(generation_, epoch_, overflow_, std::move(experts), std::move(rounds));
}

void ExpertStatsCollector::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
    round_states_.clear();
    if (epoch_ != std::numeric_limits<uint64_t>::max()) ++epoch_;
    generation_ = 0;
    overflow_ = 0;
}

size_t ExpertStatsCollector::allocated_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t bytes = sizeof(ExpertStatsCollector);
    const auto add_bytes = [&bytes](size_t count, size_t item_size) {
        if (item_size != 0 && count > (std::numeric_limits<size_t>::max() - bytes) / item_size) {
            bytes = std::numeric_limits<size_t>::max();
        } else {
            bytes += count * item_size;
        }
    };
    add_bytes(round_states_.capacity(), sizeof(RoundState));
    add_bytes(entries_.capacity(), sizeof(Entry));
    return bytes;
}

}  // namespace basalt::core
