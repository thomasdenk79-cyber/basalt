// include/basalt/core/trace_replay_fixture.hpp - deterministic synthetic CBO-04 replay fixtures.
//
// These traces are deterministic offline fixtures for CPU-only replay/codec tests and
// tool smoke runs. They are NOT recorded hardware traces; every timing/byte value is
// synthetic and no number here may be quoted as a measured device result.
#pragma once

#include "basalt/core/trace_event_codec.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::core {

enum class SyntheticTraceScenario : uint8_t {
    high_locality,
    low_locality,
    burst_idle,
    all_phases_tiers,
};

const char* synthetic_trace_scenario_name(SyntheticTraceScenario scenario);
bool synthetic_trace_scenario_from_name(std::string_view name, SyntheticTraceScenario& out);

/// Deterministic fixture identity for one scenario+seed. Tokens are synthetic-safe.
TraceIdentity synthetic_trace_identity(SyntheticTraceScenario scenario, uint64_t seed);

/// Build a canonical synthetic TraceLog. The same (scenario, seed) always produces
/// byte-identical records; different seeds change the deterministic choices.
bool make_synthetic_trace(SyntheticTraceScenario scenario, uint64_t seed, TraceLog& out,
                          std::string& err);

}  // namespace basalt::core
