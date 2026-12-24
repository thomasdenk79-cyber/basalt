// src/core/trace_replay_fixture.cpp - deterministic synthetic CBO-04 replay fixtures.
#include "basalt/core/trace_replay_fixture.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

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

struct ScenarioShape {
    uint32_t requests = 0;
    std::vector<uint32_t> layers;
    std::vector<ExpertPhase> phases;
};

ScenarioShape shape_for(SyntheticTraceScenario scenario) {
    ScenarioShape shape;
    switch (scenario) {
        case SyntheticTraceScenario::high_locality:
            shape.requests = 10;
            shape.layers = {0, 1};
            shape.phases = {ExpertPhase::prefill, ExpertPhase::decode};
            break;
        case SyntheticTraceScenario::low_locality:
            shape.requests = 10;
            shape.layers = {0, 1};
            shape.phases = {ExpertPhase::prefill, ExpertPhase::decode};
            break;
        case SyntheticTraceScenario::burst_idle:
            shape.requests = 9;
            shape.layers = {0, 1};
            shape.phases = {ExpertPhase::decode, ExpertPhase::verify, ExpertPhase::draft};
            break;
        case SyntheticTraceScenario::all_phases_tiers:
            shape.requests = 6;
            shape.layers = {0, 1, 2};
            shape.phases = {ExpertPhase::prefill, ExpertPhase::decode, ExpertPhase::verify,
                            ExpertPhase::draft};
            break;
    }
    return shape;
}

}  // namespace

const char* synthetic_trace_scenario_name(SyntheticTraceScenario scenario) {
    switch (scenario) {
        case SyntheticTraceScenario::high_locality: return "high_locality";
        case SyntheticTraceScenario::low_locality: return "low_locality";
        case SyntheticTraceScenario::burst_idle: return "burst_idle";
        case SyntheticTraceScenario::all_phases_tiers: return "all_phases_tiers";
    }
    return "";
}

bool synthetic_trace_scenario_from_name(std::string_view name, SyntheticTraceScenario& out) {
    if (name == "high_locality") {
        out = SyntheticTraceScenario::high_locality;
    } else if (name == "low_locality") {
        out = SyntheticTraceScenario::low_locality;
    } else if (name == "burst_idle") {
        out = SyntheticTraceScenario::burst_idle;
    } else if (name == "all_phases_tiers") {
        out = SyntheticTraceScenario::all_phases_tiers;
    } else {
        return false;
    }
    return true;
}

TraceIdentity synthetic_trace_identity(SyntheticTraceScenario scenario, uint64_t seed) {
    (void)scenario;
    TraceIdentity identity;
    identity.model_id = "model-hash-synthetic";
    identity.pack_sha256 = "pack-sha-synthetic";
    identity.engine_commit = "engine-synthetic-1";
    identity.topology_hash = "topo-synthetic-1";
    identity.run_id = "run-synthetic-" + std::to_string(seed);
    return identity;
}

bool make_synthetic_trace(SyntheticTraceScenario scenario, uint64_t seed, TraceLog& out,
                          std::string& err) {
    out = TraceLog{};
    const ScenarioShape shape = shape_for(scenario);
    if (shape.requests == 0 || shape.layers.empty() || shape.phases.empty()) {
        err = "synthetic trace scenario shape is empty";
        return false;
    }
    SplitMix64 rng;
    rng.state = seed ^ (0xd1b54a32d192ed03ULL *
                        (static_cast<uint64_t>(scenario) + 1));
    std::map<std::pair<uint32_t, uint8_t>, uint64_t> round_counter;
    uint64_t elapsed = 0;

    for (uint32_t request = 1; request <= shape.requests; ++request) {
        for (const uint32_t layer : shape.layers) {
            for (const ExpertPhase phase : shape.phases) {
                const uint8_t phase_u8 = static_cast<uint8_t>(phase);
                const uint64_t round_id = ++round_counter[{layer, phase_u8}];
                TraceRound round;
                round.request_seq = request;
                round.layer_id = layer;
                round.phase = phase;
                round.round_id = round_id;
                if (scenario == SyntheticTraceScenario::burst_idle &&
                    ((request + layer + phase_u8) % 4 == 0)) {
                    round.elapsed_ns = std::nullopt;
                } else {
                    round.elapsed_ns = elapsed;
                }
                out.rounds.push_back(round);

                const bool empty_round =
                    (scenario == SyntheticTraceScenario::high_locality && request == 4 &&
                     layer == 0 && phase == ExpertPhase::decode) ||
                    (scenario == SyntheticTraceScenario::low_locality && request == 6 &&
                     layer == 1 && phase == ExpertPhase::prefill) ||
                    (scenario == SyntheticTraceScenario::all_phases_tiers && request == 2 &&
                     layer == 1 && phase == ExpertPhase::decode);
                if (!empty_round) {
                    std::set<uint32_t> chosen;
                    const uint32_t count = 1 + rng.below(3);
                    while (chosen.size() < count) {
                        uint32_t expert = 0;
                        if (scenario == SyntheticTraceScenario::high_locality) {
                            expert = rng.below(10) < 8 ? rng.below(4) : 4 + rng.below(4);
                        } else if (scenario == SyntheticTraceScenario::low_locality) {
                            expert = rng.below(32);
                        } else if (scenario == SyntheticTraceScenario::burst_idle) {
                            const uint32_t burst = (request - 1) / 3;
                            expert = (burst * 5 + rng.below(6)) % 16;
                        } else {
                            expert = rng.below(12);
                        }
                        chosen.insert(expert);
                    }
                    for (const uint32_t expert : chosen) {
                        TraceEvent event;
                        event.request_seq = request;
                        event.layer_id = layer;
                        event.phase = phase;
                        event.round_id = round_id;
                        event.expert_id = expert;
                        event.rows = 1 + rng.below(4);
                        if (scenario == SyntheticTraceScenario::high_locality ||
                            scenario == SyntheticTraceScenario::low_locality) {
                            const bool hot = expert < 4;
                            if (hot) {
                                event.tier = TraceTier::gpu_local;
                            } else if (expert % 2 == 0) {
                                event.tier = TraceTier::peer;
                            } else {
                                event.tier = TraceTier::host_pinned;
                            }
                            if (event.tier == TraceTier::gpu_local) {
                                event.transfer_bytes = 0;
                                event.transfer_ns = 0;
                            } else {
                                event.transfer_bytes = event.rows * 2048;
                                event.transfer_ns = event.transfer_bytes / 8 + 11;
                            }
                            event.compute_ns = event.rows * 100 + expert * 3;
                        } else if (scenario == SyntheticTraceScenario::burst_idle) {
                            event.tier = (expert % 2 == 0) ? TraceTier::gpu_local : TraceTier::peer;
                            event.transfer_bytes =
                                event.tier == TraceTier::peer ? event.rows * 1024 : 0;
                            event.transfer_ns =
                                event.transfer_bytes == 0 ? 0 : event.transfer_bytes / 4 + 7;
                            event.compute_ns = event.rows * 80 + expert;
                        } else {
                            event.tier = static_cast<TraceTier>(
                                (request + layer + phase_u8 + expert) % 5);
                            const bool local =
                                event.tier == TraceTier::gpu_local || event.tier == TraceTier::cpu;
                            event.transfer_bytes = local ? 0 : event.rows * 4096;
                            event.transfer_ns =
                                event.transfer_bytes == 0 ? 0 : event.transfer_bytes / 16 + 50;
                            event.compute_ns = event.rows * 111 + expert * 7;
                        }
                        out.events.push_back(event);
                    }
                }

                elapsed += 500 + rng.below(500);
                if (scenario == SyntheticTraceScenario::burst_idle && request % 3 == 0) {
                    elapsed += 1000000000ULL;
                }
            }
        }
    }
    out.dropped_events = 0;
    return true;
}

}  // namespace basalt::core
