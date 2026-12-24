// src/core/cbo07_trace_fixture.cpp - deterministic synthetic CBO-07 C1-C8/agent trace fixtures.
#include "basalt/core/cbo07_trace_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

constexpr const char* kSchema = "cbo07-trace-fixtures-v1";

struct SplitMix64 {
    uint64_t state = 0;

    uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    uint32_t below(uint32_t bound) {
        if (bound == 0) return 0;
        return static_cast<uint32_t>(next() % bound);
    }
};

bool valid_regime(CboConcurrencyRegime regime) {
    switch (regime) {
        case CboConcurrencyRegime::c1:
        case CboConcurrencyRegime::c2:
        case CboConcurrencyRegime::c3:
        case CboConcurrencyRegime::c4:
        case CboConcurrencyRegime::c5:
        case CboConcurrencyRegime::c6:
        case CboConcurrencyRegime::c7:
        case CboConcurrencyRegime::c8:
            return true;
    }
    return false;
}

bool valid_locality(CboExpertLocality locality) {
    switch (locality) {
        case CboExpertLocality::correlated:
        case CboExpertLocality::disjoint:
            return true;
    }
    return false;
}

bool valid_shape(CboWorkloadShape shape) {
    switch (shape) {
        case CboWorkloadShape::steady:
        case CboWorkloadShape::short_agent_phases:
        case CboWorkloadShape::write_switches:
        case CboWorkloadShape::interleaved_agents:
            return true;
    }
    return false;
}

bool valid_timing(CboTimingMode timing) {
    switch (timing) {
        case CboTimingMode::equalized_speed:
        case CboTimingMode::active_time_pauses:
            return true;
    }
    return false;
}

bool valid_phase_mix(CboPhaseMix mix) {
    switch (mix) {
        case CboPhaseMix::decode_only:
        case CboPhaseMix::context_verify:
            return true;
    }
    return false;
}

bool safe_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool validate_spec(const Cbo07TraceFixtureSpec& spec, std::string& err) {
    if (!valid_regime(spec.regime)) {
        err = "cbo07 fixture spec has invalid concurrency regime";
        return false;
    }
    if (!valid_locality(spec.locality)) {
        err = "cbo07 fixture spec has invalid expert locality";
        return false;
    }
    if (!valid_shape(spec.shape)) {
        err = "cbo07 fixture spec has invalid workload shape";
        return false;
    }
    if (!valid_timing(spec.timing)) {
        err = "cbo07 fixture spec has invalid timing mode";
        return false;
    }
    if (!valid_phase_mix(spec.phase_mix)) {
        err = "cbo07 fixture spec has invalid phase mix";
        return false;
    }
    if (spec.requests == 0 || spec.layers == 0 || spec.experts_per_layer == 0) {
        err = "cbo07 fixture spec requests/layers/experts_per_layer must be nonzero";
        return false;
    }
    if (spec.locality == CboExpertLocality::disjoint) {
        const uint32_t slots = cbo_concurrency_slots(spec.regime);
        if (spec.experts_per_layer < slots) {
            err = "cbo07 fixture disjoint locality requires experts_per_layer >= concurrency "
                  "slots";
            return false;
        }
        if (spec.shape == CboWorkloadShape::write_switches &&
            spec.experts_per_layer / slots < 2) {
            err = "cbo07 fixture disjoint write_switches requires at least two experts per "
                  "slot (experts_per_layer / slots >= 2)";
            return false;
        }
    }
    const uint64_t phases = spec.phase_mix == CboPhaseMix::decode_only ? 1 : 4;
    uint64_t rounds = 0;
    if (!safe_mul(spec.requests, spec.layers, rounds) || !safe_mul(rounds, phases, rounds)) {
        err = "cbo07 fixture round count overflows";
        return false;
    }
    const uint64_t max_events_per_round =
        std::min<uint64_t>(3, spec.experts_per_layer);
    uint64_t max_events = 0;
    if (!safe_mul(rounds, max_events_per_round, max_events)) {
        err = "cbo07 fixture event count overflows";
        return false;
    }
    if (rounds > std::numeric_limits<size_t>::max() / 2 ||
        max_events > std::numeric_limits<size_t>::max()) {
        err = "cbo07 fixture trace size exceeds addressable bounds";
        return false;
    }
    if (rounds > std::numeric_limits<uint64_t>::max() / 1000000001ULL) {
        err = "cbo07 fixture elapsed time would overflow";
        return false;
    }
    return true;
}

uint32_t pick_range(uint32_t start, uint32_t size, uint32_t experts, SplitMix64& rng) {
    if (size == 0) size = 1;
    const uint64_t offset = rng.below(size);
    return static_cast<uint32_t>((static_cast<uint64_t>(start) + offset) % experts);
}

uint32_t pick_global(uint32_t experts, SplitMix64& rng) {
    return static_cast<uint32_t>(static_cast<uint64_t>(rng.next()) % experts);
}

// Disjoint per-agent pool for one round. Pools are derived from the caller spec only;
// validation guarantees non-overlapping agent blocks and disjoint read/write halves.
struct ExpertPool {
    uint32_t start = 0;
    uint32_t size = 0;
};

ExpertPool disjoint_pool(const Cbo07TraceFixtureSpec& spec, uint32_t request, uint32_t layer,
                         ExpertPhase phase) {
    const uint32_t experts = spec.experts_per_layer;
    const uint32_t slots = cbo_concurrency_slots(spec.regime);
    const uint32_t agent = (request - 1) % slots;
    const uint32_t block_size = std::max<uint32_t>(1, experts / slots);
    const uint32_t agent_start = static_cast<uint32_t>(
        (static_cast<uint64_t>(agent) * block_size) % experts);
    if (spec.shape == CboWorkloadShape::write_switches) {
        const uint32_t read_requests = (spec.requests + 1) / 2;
        const bool write_phase = request > read_requests || phase == ExpertPhase::verify ||
                                 phase == ExpertPhase::draft;
        const uint32_t half_block = std::max<uint32_t>(1, block_size / 2);
        if (write_phase) {
            return {static_cast<uint32_t>(
                        (static_cast<uint64_t>(agent_start) + half_block) % experts),
                    block_size > half_block ? block_size - half_block : 1};
        }
        return {agent_start, half_block};
    }
    if (spec.shape == CboWorkloadShape::short_agent_phases) {
        const uint32_t phase_group = (request - 1) / 2;
        const uint32_t offset = static_cast<uint32_t>(
            (static_cast<uint64_t>(phase_group) * block_size) % experts);
        return {static_cast<uint32_t>(
                    (static_cast<uint64_t>(agent_start) + offset) % experts),
                block_size};
    }
    if (spec.shape == CboWorkloadShape::interleaved_agents) {
        const uint32_t rotated_agent =
            (agent + layer + static_cast<uint32_t>(phase)) % slots;
        return {static_cast<uint32_t>(
                    (static_cast<uint64_t>(rotated_agent) * block_size) % experts),
                block_size};
    }
    return {agent_start, block_size};
}

// Deterministic expert selection for one synthetic round. All pools are derived from
// the caller spec only; no hidden placement decision is made here.
uint32_t pick_expert(const Cbo07TraceFixtureSpec& spec, uint32_t request, uint32_t layer,
                     ExpertPhase phase, SplitMix64& rng) {
    const uint32_t experts = spec.experts_per_layer;
    if (spec.locality == CboExpertLocality::disjoint) {
        const ExpertPool pool = disjoint_pool(spec, request, layer, phase);
        return pick_range(pool.start, pool.size, experts, rng);
    }
    const uint32_t hot_size = std::max<uint32_t>(1, experts / 4);
    const bool hot_roll = rng.below(10) < 8;

    auto correlated_pick = [&](uint32_t start, uint32_t size) {
        if (hot_roll) return pick_range(start, size, experts, rng);
        if (experts > size) return pick_range(size, experts - size, experts, rng);
        return pick_range(0, experts, experts, rng);
    };
    switch (spec.shape) {
        case CboWorkloadShape::steady:
            return correlated_pick(0, hot_size);
        case CboWorkloadShape::short_agent_phases: {
            const uint32_t window = std::max<uint32_t>(1, experts / 4);
            const uint32_t phase_group = (request - 1) / 2;
            const uint32_t start =
                static_cast<uint32_t>((static_cast<uint64_t>(phase_group) * window) % experts);
            if (hot_roll) return pick_range(start, window, experts, rng);
            return pick_range(0, hot_size, experts, rng);
        }
        case CboWorkloadShape::write_switches: {
            const uint32_t read_requests = (spec.requests + 1) / 2;
            const bool write_phase =
                request > read_requests || phase == ExpertPhase::verify ||
                phase == ExpertPhase::draft;
            const uint32_t offset = std::max<uint32_t>(1, experts / 2);
            const uint32_t start = write_phase ? offset % experts : 0;
            const uint32_t size =
                write_phase ? experts - offset : std::min<uint32_t>(offset, experts);
            if (hot_roll) return pick_range(start, size, experts, rng);
            return pick_global(experts, rng);
        }
        case CboWorkloadShape::interleaved_agents: {
            const uint32_t pool_index = (request - 1) % 2;
            const uint32_t start =
                static_cast<uint32_t>((static_cast<uint64_t>(pool_index) * hot_size) % experts);
            const uint32_t size = std::min<uint32_t>(hot_size, experts);
            if (hot_roll) return pick_range(start, size, experts, rng);
            return pick_global(experts, rng);
        }
    }
    return 0;
}

std::vector<ExpertPhase> phases_for(CboPhaseMix mix) {
    if (mix == CboPhaseMix::decode_only) return {ExpertPhase::decode};
    return {ExpertPhase::prefill, ExpertPhase::decode, ExpertPhase::verify, ExpertPhase::draft};
}

std::string build_label(const Cbo07TraceFixtureSpec& spec) {
    std::string label = "cbo07-";
    label += cbo_concurrency_regime_name(spec.regime);
    label += "-";
    label += cbo_expert_locality_name(spec.locality);
    label += "-";
    label += cbo_workload_shape_name(spec.shape);
    label += "-";
    label += cbo_timing_mode_name(spec.timing);
    label += "-";
    label += cbo_phase_mix_name(spec.phase_mix);
    return label;
}

}  // namespace

const char* cbo07_trace_fixture_schema_version() { return kSchema; }

const char* cbo_concurrency_regime_name(CboConcurrencyRegime regime) {
    switch (regime) {
        case CboConcurrencyRegime::c1: return "c1";
        case CboConcurrencyRegime::c2: return "c2";
        case CboConcurrencyRegime::c3: return "c3";
        case CboConcurrencyRegime::c4: return "c4";
        case CboConcurrencyRegime::c5: return "c5";
        case CboConcurrencyRegime::c6: return "c6";
        case CboConcurrencyRegime::c7: return "c7";
        case CboConcurrencyRegime::c8: return "c8";
    }
    return "";
}

bool cbo_concurrency_regime_from_name(std::string_view name, CboConcurrencyRegime& out) {
    if (name == "c1") out = CboConcurrencyRegime::c1;
    else if (name == "c2") out = CboConcurrencyRegime::c2;
    else if (name == "c3") out = CboConcurrencyRegime::c3;
    else if (name == "c4") out = CboConcurrencyRegime::c4;
    else if (name == "c5") out = CboConcurrencyRegime::c5;
    else if (name == "c6") out = CboConcurrencyRegime::c6;
    else if (name == "c7") out = CboConcurrencyRegime::c7;
    else if (name == "c8") out = CboConcurrencyRegime::c8;
    else return false;
    return true;
}

uint32_t cbo_concurrency_slots(CboConcurrencyRegime regime) {
    if (!valid_regime(regime)) return 0;
    return static_cast<uint32_t>(regime) + 1;
}

const char* cbo_expert_locality_name(CboExpertLocality locality) {
    switch (locality) {
        case CboExpertLocality::correlated: return "correlated";
        case CboExpertLocality::disjoint: return "disjoint";
    }
    return "";
}

bool cbo_expert_locality_from_name(std::string_view name, CboExpertLocality& out) {
    if (name == "correlated") out = CboExpertLocality::correlated;
    else if (name == "disjoint") out = CboExpertLocality::disjoint;
    else return false;
    return true;
}

const char* cbo_workload_shape_name(CboWorkloadShape shape) {
    switch (shape) {
        case CboWorkloadShape::steady: return "steady";
        case CboWorkloadShape::short_agent_phases: return "short_phases";
        case CboWorkloadShape::write_switches: return "write_switches";
        case CboWorkloadShape::interleaved_agents: return "interleaved";
    }
    return "";
}

bool cbo_workload_shape_from_name(std::string_view name, CboWorkloadShape& out) {
    if (name == "steady") out = CboWorkloadShape::steady;
    else if (name == "short_phases") out = CboWorkloadShape::short_agent_phases;
    else if (name == "write_switches") out = CboWorkloadShape::write_switches;
    else if (name == "interleaved") out = CboWorkloadShape::interleaved_agents;
    else return false;
    return true;
}

const char* cbo_timing_mode_name(CboTimingMode timing) {
    switch (timing) {
        case CboTimingMode::equalized_speed: return "equalized";
        case CboTimingMode::active_time_pauses: return "pauses";
    }
    return "";
}

bool cbo_timing_mode_from_name(std::string_view name, CboTimingMode& out) {
    if (name == "equalized") out = CboTimingMode::equalized_speed;
    else if (name == "pauses") out = CboTimingMode::active_time_pauses;
    else return false;
    return true;
}

const char* cbo_phase_mix_name(CboPhaseMix mix) {
    switch (mix) {
        case CboPhaseMix::decode_only: return "decode";
        case CboPhaseMix::context_verify: return "ctx_verify";
    }
    return "";
}

bool cbo_phase_mix_from_name(std::string_view name, CboPhaseMix& out) {
    if (name == "decode") out = CboPhaseMix::decode_only;
    else if (name == "ctx_verify") out = CboPhaseMix::context_verify;
    else return false;
    return true;
}

std::string cbo07_trace_fixture_label(const Cbo07TraceFixtureSpec& spec) {
    std::string err;
    if (!validate_spec(spec, err)) return "";
    return build_label(spec);
}

TraceIdentity cbo07_trace_fixture_identity(const Cbo07TraceFixtureSpec& spec) {
    TraceIdentity identity;
    identity.model_id = "model-hash-synthetic";
    identity.pack_sha256 = "pack-sha-synthetic";
    identity.engine_commit = "engine-synthetic-1";
    identity.topology_hash = "topo-synthetic-1";
    const std::string label = cbo07_trace_fixture_label(spec);
    identity.run_id =
        "run-" + (label.empty() ? std::string("cbo07-invalid") : label) + "-" +
        std::to_string(spec.seed);
    return identity;
}

bool make_cbo07_trace_fixture(const Cbo07TraceFixtureSpec& spec, TraceLog& out_log,
                              Cbo07TraceFixtureInfo& out_info, std::string& err) {
    out_log = TraceLog{};
    out_info = Cbo07TraceFixtureInfo{};
    err.clear();
    if (!validate_spec(spec, err)) return false;

    SplitMix64 rng;
    uint64_t mix = spec.seed ^ 0xc2b2ae3d27d4eb4fULL;
    mix ^= (static_cast<uint64_t>(spec.regime) + 1) * 0x9e3779b97f4a7c15ULL;
    mix ^= (static_cast<uint64_t>(spec.locality) + 1) * 0xbf58476d1ce4e5b9ULL;
    mix ^= (static_cast<uint64_t>(spec.shape) + 1) * 0x94d049bb133111ebULL;
    mix ^= (static_cast<uint64_t>(spec.timing) + 1) * 0xd6e8feb86659fd93ULL;
    mix ^= (static_cast<uint64_t>(spec.phase_mix) + 1) * 0xa0761d6478bd642fULL;
    rng.state = mix;

    const std::vector<ExpertPhase> phases = phases_for(spec.phase_mix);
    std::map<std::pair<uint32_t, uint8_t>, uint64_t> round_counter;
    uint64_t elapsed = 0;
    bool first_round = true;

    out_log.rounds.reserve(static_cast<size_t>(spec.requests) *
                           static_cast<size_t>(spec.layers) * phases.size());
    for (uint32_t request = 1; request <= spec.requests; ++request) {
        for (uint32_t layer = 0; layer < spec.layers; ++layer) {
            for (const ExpertPhase phase : phases) {
                if (!first_round) {
                    const uint64_t step =
                        spec.timing == CboTimingMode::equalized_speed
                            ? 1000ULL
                            : 500ULL + static_cast<uint64_t>(rng.below(500));
                    elapsed += step;
                    if (spec.timing == CboTimingMode::active_time_pauses &&
                        request > 1 && request % 3 == 0 && layer == 0 &&
                        phase == phases.front()) {
                        elapsed += 1000000000ULL;
                    }
                }
                first_round = false;

                const auto key =
                    std::make_pair(layer, static_cast<uint8_t>(phase));
                const uint64_t round_id = ++round_counter[key];
                TraceRound round;
                round.request_seq = request;
                round.layer_id = layer;
                round.phase = phase;
                round.round_id = round_id;
                round.elapsed_ns = elapsed;
                out_log.rounds.push_back(round);

                std::set<uint32_t> chosen;
                ExpertPool disjoint_pool_for_round;
                const uint32_t requested_picks =
                    std::min<uint32_t>(3, spec.experts_per_layer);
                if (spec.locality == CboExpertLocality::disjoint) {
                    disjoint_pool_for_round = disjoint_pool(spec, request, layer, phase);
                }
                const uint32_t pick_bound =
                    spec.locality == CboExpertLocality::disjoint
                        ? std::min<uint32_t>(requested_picks, disjoint_pool_for_round.size)
                        : requested_picks;
                const uint32_t want = 1 + rng.below(pick_bound);
                uint32_t attempts = 0;
                while (chosen.size() < want && attempts < 64) {
                    chosen.insert(pick_expert(spec, request, layer, phase, rng));
                    ++attempts;
                }
                if (chosen.size() < want) {
                    if (spec.locality == CboExpertLocality::disjoint) {
                        const uint32_t offset = rng.below(disjoint_pool_for_round.size);
                        for (uint32_t k = 0;
                             k < disjoint_pool_for_round.size && chosen.size() < want; ++k) {
                            chosen.insert(static_cast<uint32_t>(
                                (static_cast<uint64_t>(disjoint_pool_for_round.start) + offset + k) %
                                spec.experts_per_layer));
                        }
                    } else {
                        for (uint64_t k = 0;
                             k < spec.experts_per_layer && chosen.size() < want; ++k) {
                            chosen.insert(static_cast<uint32_t>(
                                (static_cast<uint64_t>(request) + k) % spec.experts_per_layer));
                        }
                    }
                }
                for (const uint32_t expert_id : chosen) {
                    TraceEvent event;
                    event.request_seq = request;
                    event.layer_id = layer;
                    event.phase = phase;
                    event.round_id = round_id;
                    event.expert_id = expert_id;
                    event.rows = 1 + rng.below(4);
                    const uint64_t tier_index =
                        (static_cast<uint64_t>(request) + layer +
                         static_cast<uint64_t>(phase) + expert_id) %
                        5;
                    event.tier = static_cast<TraceTier>(tier_index);
                    const bool local =
                        event.tier == TraceTier::gpu_local || event.tier == TraceTier::cpu;
                    event.transfer_bytes =
                        local ? 0 : static_cast<uint64_t>(event.rows) * 2048ULL;
                    event.transfer_ns =
                        event.transfer_bytes == 0 ? 0 : event.transfer_bytes / 8ULL + 11ULL;
                    event.compute_ns =
                        static_cast<uint64_t>(event.rows) * 100ULL +
                        static_cast<uint64_t>(expert_id) * 3ULL;
                    out_log.events.push_back(event);
                }
            }
        }
    }
    out_log.dropped_events = 0;

    out_info.identity = cbo07_trace_fixture_identity(spec);
    out_info.label = build_label(spec);
    out_info.synthetic_fixture = true;
    out_info.concurrency_slots = cbo_concurrency_slots(spec.regime);
    out_info.request_count = spec.requests;
    out_info.layer_count = spec.layers;
    out_info.experts_per_layer = spec.experts_per_layer;
    return true;
}

}  // namespace basalt::core
