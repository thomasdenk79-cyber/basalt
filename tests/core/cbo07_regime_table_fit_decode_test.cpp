// tests/core/cbo07_regime_table_fit_decode_test.cpp - canonical fit-report decoder
// and reproducible regime-table CLI integration checks (CPU only, offline).
#include "basalt/core/cbo07_regime_table.hpp"
#include "basalt/core/cbo07_regime_table_fit_decode.hpp"
#include "basalt/core/cbo07_trace_fixture.hpp"
#include "basalt/core/placement_ablation_fit.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::core;

static int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

static ReplayConfig replay_config() {
    ReplayConfig config;
    config.split = ReplaySplitPercent{60, 20, 20};
    config.seed = 1214;
    config.max_rounds = 10000;
    config.max_events = 10000;
    config.max_string_bytes = 256;
    return config;
}

static std::vector<AblationExpertSpec> catalog() {
    std::vector<AblationExpertSpec> out;
    for (uint32_t e = 0; e < 16; ++e) {
        AblationExpertSpec spec;
        spec.layer_id = 0;
        spec.expert_id = e;
        spec.alloc_bytes = 1000 + static_cast<uint64_t>(e) * 100;
        spec.static_priority = static_cast<double>(16 - e);
        out.push_back(spec);
    }
    return out;
}

static AblationPolicyConfig policy_config(AblationPolicy policy, uint64_t capacity) {
    AblationPolicyConfig config;
    config.policy = policy;
    config.capacity_bytes = capacity;
    return config;
}

static std::vector<AblationCandidateSpec> candidates() {
    AblationPolicyConfig heat = policy_config(AblationPolicy::decayed_heat, 3200);
    heat.ageing = AblationAgeingMode::rounds;
    heat.round_fast_half_life = 2;
    heat.round_slow_half_life = 4;
    heat.rounds_fast_weight = 1.0;
    heat.rounds_slow_weight = 0.5;
    return {
        AblationCandidateSpec{"nocache", policy_config(AblationPolicy::no_cache, 4096)},
        AblationCandidateSpec{"static", policy_config(AblationPolicy::static_profile, 3200)},
        AblationCandidateSpec{"lru", policy_config(AblationPolicy::lru, 3200)},
        AblationCandidateSpec{"lfu", policy_config(AblationPolicy::lfu, 3200)},
        AblationCandidateSpec{"heat", heat},
    };
}

static Cbo07TraceFixtureSpec base_spec(CboConcurrencyRegime regime) {
    Cbo07TraceFixtureSpec spec;
    spec.regime = regime;
    spec.locality = CboExpertLocality::correlated;
    spec.shape = CboWorkloadShape::steady;
    spec.timing = CboTimingMode::equalized_speed;
    spec.phase_mix = CboPhaseMix::decode_only;
    spec.requests = 12;
    spec.layers = 1;
    spec.experts_per_layer = 16;
    spec.seed = 1214;
    return spec;
}

static bool make_fit(CboConcurrencyRegime regime, AblationFitReport& report,
                     std::string& err) {
    TraceLog log;
    Cbo07TraceFixtureInfo info;
    if (!make_cbo07_trace_fixture(base_spec(regime), log, info, err)) return false;
    TraceExpectation expected;
    expected.identity = info.identity;
    expected.stats_epoch = 7;
    expected.placement_generation = 3;
    AblationFitRequest request;
    request.replay = replay_config();
    request.objective = AblationSelectionObjective::minimize_source_load_bytes;
    request.catalog = catalog();
    request.candidates = candidates();
    return fit_placement_ablation(log, expected, request, info.label, true, report, err);
}

static bool mutate(std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    if (at == std::string::npos) return false;
    text.replace(at, from.size(), to);
    return true;
}

static void test_decode_roundtrip_and_table() {
    std::vector<Cbo07RegimeTableEntry> entries;
    for (uint32_t r = 0; r < 8; ++r) {
        AblationFitReport fit;
        std::string err;
        CHECK(make_fit(static_cast<CboConcurrencyRegime>(r), fit, err));
        const std::string rendered = render_placement_ablation_fit_json(fit);
        AblationFitReport decoded;
        CHECK(decode_cbo07_placement_ablation_fit_report(rendered, decoded, err));
        CHECK(render_placement_ablation_fit_json(decoded) == rendered);
        CHECK(decoded.candidates.size() == fit.candidates.size());
        CHECK(decoded.selected_candidate_index == fit.selected_candidate_index);
        CHECK(decoded.identity.model_id == fit.identity.model_id);
        entries.push_back(Cbo07RegimeTableEntry{static_cast<CboConcurrencyRegime>(r),
                                                decoded, 0});
    }
    Cbo07RegimeTable direct;
    Cbo07RegimeTable decoded_table;
    std::string err;
    CHECK(build_cbo07_regime_table(entries, decoded_table, err));
    std::vector<Cbo07RegimeTableEntry> original;
    for (uint32_t r = 0; r < 8; ++r) {
        AblationFitReport fit;
        CHECK(make_fit(static_cast<CboConcurrencyRegime>(r), fit, err));
        original.push_back(Cbo07RegimeTableEntry{static_cast<CboConcurrencyRegime>(r),
                                                 fit, 0});
    }
    CHECK(build_cbo07_regime_table(original, direct, err));
    CHECK(render_cbo07_regime_table_json(decoded_table) ==
          render_cbo07_regime_table_json(direct));
}

static void test_noncanonical_and_tampered_rejected() {
    AblationFitReport fit;
    std::string err;
    CHECK(make_fit(CboConcurrencyRegime::c1, fit, err));
    const std::string canonical = render_placement_ablation_fit_json(fit);
    AblationFitReport decoded;
    CHECK(!decode_cbo07_placement_ablation_fit_report("", decoded, err));
    CHECK(!err.empty());
    CHECK(decoded.candidates.empty());

    std::string text = canonical;
    CHECK(mutate(text, "\"kind\":\"placement-ablation-fit-report\"",
                 "\"kind\": \"placement-ablation-fit-report\""));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"objective\":\"minimize_source_load_bytes\"",
                 "\"objective\":\"bogus_objective\""));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"synthetic_fixture\":true", "\"synthetic_fixture\":1"));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"stats_epoch\":7", "\"stats_epoch\":-7"));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"catalog_size\":16", "\"catalog_size\":16,\"unknown\":0"));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"objective\":\"minimize_source_load_bytes\"",
                 "\"objective\":\"minimize_source_load_bytes\","
                 "\"objective\":\"minimize_source_load_bytes\""));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "{\"schema\":\"cbo-placement-ablation-fit-report-v1\"",
                 "{\"schema\":\"cbo-placement-ablation-fit-report-v2\""));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));

    text = canonical;
    CHECK(mutate(text, "\"candidates\":[", "\"candidates\":\"x\",\"old_candidates\":["));
    CHECK(!decode_cbo07_placement_ablation_fit_report(text, decoded, err));
}

int main() {
    test_decode_roundtrip_and_table();
    test_noncanonical_and_tampered_rejected();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("cbo07_regime_table_fit_decode_test: all checks passed\n");
    return 0;
}
