// tests/core/cbo07_regime_calibrated_pareto_test.cpp - host-only tests for the
// CBO-07 dry calibrated-confidence Pareto consumer over the accepted strict
// calibrated prediction caveat decoder.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_calibrated_pareto.hpp"
#include "basalt/core/cbo07_regime_prediction.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
#define REQUIRE(c)                                                            \
    do {                                                                      \
        const bool require_ok = static_cast<bool>(c);                         \
        if (!require_ok) {                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            return;                                                           \
        }                                                                     \
    } while (0)

static bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps * (1.0 + std::fabs(a) + std::fabs(b));
}

static Cbo07PredictionCalibrationSample sample(ExpertPhase phase,
                                               CboConcurrencyRegime regime,
                                               double predicted, double observed) {
    Cbo07PredictionCalibrationSample s;
    s.phase = phase;
    s.regime = regime;
    s.predicted_ns = predicted;
    s.observed_ns = observed;
    return s;
}

static Cbo07RegimePredictionSegment segment(uint64_t observed, double confidence,
                                            bool cp_known, double cp,
                                            uint64_t low_confidence = 0,
                                            uint64_t cost_unknown = 0) {
    Cbo07RegimePredictionSegment s;
    s.observed_experts = observed;
    if (observed == 0) return s;
    s.low_confidence_experts = low_confidence;
    s.cost_unknown_experts = cost_unknown;
    s.confidence_known = true;
    s.confidence_min = confidence;
    s.predicted_critical_path_known = cp_known;
    s.predicted_critical_path_ns = cp_known ? cp : 0.0;
    s.predicted_baseline_value_ns = 1000.0;
    s.predicted_planned_value_ns = 900.0;
    s.predicted_migration_cost_ns = 50.0;
    s.predicted_net_gain_ns = -150.0;
    s.admitted_bytes = 128;
    s.evicted_bytes = 64;
    s.admitted_count = 1;
    s.evicted_count = 1;
    return s;
}

static Cbo07RegimePredictionReport make_prediction() {
    Cbo07RegimePredictionReport report;
    report.schema_version = cbo07_regime_prediction_schema_version();
    report.objective = AblationSelectionObjective::minimize_source_load_bytes;
    report.model_id = "model-synth";
    report.pack_sha256 = "pack-sha";
    report.engine_commit = "engine-sha";
    report.topology_hash = "topology-sha";
    report.phase = "decode";
    report.clock_mode = "none";
    report.seed = 1214;
    report.rows.reserve(8);
    for (size_t r = 0; r < 8; ++r) {
        Cbo07RegimePredictionRow row;
        row.regime = static_cast<CboConcurrencyRegime>(r);
        row.concurrency_slots = static_cast<uint32_t>(r + 1);
        row.selected_candidate_id = "cand-c" + std::to_string(r + 1);
        report.rows.push_back(std::move(row));
    }
    report.rows[0].train = segment(4, 0.75, true, 1000.0, 1, 0);
    report.rows[0].validation = segment(3, 0.5, true, 500.0);
    report.rows[0].holdout = Cbo07RegimePredictionSegment{};
    report.rows[0].total = segment(7, 0.5, true, 1500.0);
    report.rows[1].train = segment(2, 0.8, true, 2000.0);
    report.rows[1].validation = Cbo07RegimePredictionSegment{};
    report.rows[1].holdout = Cbo07RegimePredictionSegment{};
    report.rows[1].total = segment(2, 0.8, true, 2000.0);
    report.rows[3].train = segment(5, 0.9, false, 0.0);
    report.rows[3].validation = Cbo07RegimePredictionSegment{};
    report.rows[3].holdout = Cbo07RegimePredictionSegment{};
    report.rows[3].total = segment(5, 0.9, false, 0.0);
    return report;
}

static Cbo07PredictionCalibrationReport make_calibration() {
    std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c1, 10.0, 20.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 100.0, 80.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 90.0, 100.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 100.0, 100.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c4, 50.0, 0.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c4, 20.0, 0.0),
    };
    Cbo07PredictionCalibrationReport report;
    std::string err;
    if (!build_cbo07_prediction_calibration(samples, report, err)) {
        std::fprintf(stderr, "fixture calibration build failed: %s\n", err.c_str());
        ++g_fail;
    }
    return report;
}

static Cbo07RegimeParetoSegment pareto_segment(
    const Cbo07RegimePredictionSegment& s) {
    Cbo07RegimeParetoSegment out;
    if (s.observed_experts != 0) {
        out.baseline_source_load_bytes = 1000;
        out.selected_source_load_bytes = 800;
        out.source_load_bytes_delta = -200.0;
        out.baseline_byte_hit_ratio = 0.5;
        out.selected_byte_hit_ratio = 0.6;
        out.byte_hit_ratio_delta = 0.1;
        out.baseline_peak_resident_bytes = 500;
        out.selected_peak_resident_bytes = 600;
        out.peak_resident_bytes_delta = 100.0;
        out.outcome = Cbo07ParetoOutcome::selected_dominates;
        out.goal_conflict = false;
        out.transfer_vs_memory_conflict = true;
    } else {
        out.outcome = Cbo07ParetoOutcome::equal_on_axes;
    }
    out.predicted_net_gain_negative = s.predicted_net_gain_ns < 0.0;
    out.observed_experts = s.observed_experts;
    out.low_confidence_experts = s.low_confidence_experts;
    out.cost_unknown_experts = s.cost_unknown_experts;
    out.confidence_known = s.confidence_known;
    out.confidence_min = s.confidence_known ? s.confidence_min : 0.0;
    out.predicted_critical_path_known = s.predicted_critical_path_known;
    out.predicted_critical_path_ns =
        s.predicted_critical_path_known ? s.predicted_critical_path_ns : 0.0;
    out.predicted_baseline_value_ns = s.predicted_baseline_value_ns;
    out.predicted_planned_value_ns = s.predicted_planned_value_ns;
    out.predicted_migration_cost_ns = s.predicted_migration_cost_ns;
    out.predicted_net_gain_ns = s.predicted_net_gain_ns;
    out.admitted_bytes = s.admitted_bytes;
    out.evicted_bytes = s.evicted_bytes;
    out.admitted_count = s.admitted_count;
    out.evicted_count = s.evicted_count;
    return out;
}

static Cbo07RegimeParetoReport make_pareto(
    const Cbo07RegimePredictionReport& prediction) {
    Cbo07RegimeParetoReport report;
    report.schema_version = cbo07_regime_pareto_schema_version();
    report.objective = prediction.objective;
    report.model_id = prediction.model_id;
    report.pack_sha256 = prediction.pack_sha256;
    report.engine_commit = prediction.engine_commit;
    report.topology_hash = prediction.topology_hash;
    report.build_id = "build-synth";
    report.flags_hash = "flags-synth";
    report.workload_hash = "workload-synth";
    report.phase = prediction.phase;
    report.clock_mode = prediction.clock_mode;
    report.seed = prediction.seed;
    report.rows.reserve(8);
    for (size_t r = 0; r < 8; ++r) {
        Cbo07RegimeParetoRow row;
        row.regime = prediction.rows[r].regime;
        row.concurrency_slots = prediction.rows[r].concurrency_slots;
        row.baseline_candidate_id = "base";
        row.selected_candidate_id = prediction.rows[r].selected_candidate_id;
        row.baseline_policy = "no_cache";
        row.selected_policy = "lfu";
        row.train = pareto_segment(prediction.rows[r].train);
        row.validation = pareto_segment(prediction.rows[r].validation);
        row.holdout = pareto_segment(prediction.rows[r].holdout);
        row.total = pareto_segment(prediction.rows[r].total);
        report.rows.push_back(std::move(row));
    }
    return report;
}

struct Fixture {
    Cbo07RegimeParetoReport pareto;
    Cbo07RegimePredictionCalibrationReport caveat;
    std::string caveat_json;
};

static Fixture make_fixture() {
    Fixture f;
    const Cbo07RegimePredictionReport prediction = make_prediction();
    const Cbo07PredictionCalibrationReport calibration = make_calibration();
    std::string err;
    if (!build_cbo07_regime_prediction_calibration(prediction, calibration, f.caveat,
                                                   err)) {
        std::fprintf(stderr, "fixture caveat build failed: %s\n", err.c_str());
        ++g_fail;
    }
    f.caveat_json = render_cbo07_regime_prediction_calibration_json(f.caveat);
    f.pareto = make_pareto(prediction);
    return f;
}

static void test_valid_consumer_exact_values() {
    ++g_run;
    const Fixture f = make_fixture();
    Cbo07RegimeCalibratedParetoReport report;
    std::string err = "stale";
    REQUIRE(build_cbo07_regime_calibrated_pareto(f.caveat_json, f.pareto, report,
                                                 err));
    CHECK(err.empty());
    CHECK(report.schema_version == "cbo07-regime-calibrated-pareto-v1");
    CHECK(report.schema_version == cbo07_regime_calibrated_pareto_schema_version());
    CHECK(report.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(report.model_id == "model-synth");
    CHECK(report.pack_sha256 == "pack-sha");
    CHECK(report.engine_commit == "engine-sha");
    CHECK(report.topology_hash == "topology-sha");
    CHECK(report.phase == "decode");
    CHECK(report.clock_mode == "none");
    CHECK(report.seed == 1214);
    CHECK(report.calibration_sample_count == f.caveat.calibration_sample_count);
    CHECK(report.matched_regime_count == f.caveat.matched_regime_count);
    CHECK(report.matched_segment_count == f.caveat.matched_segment_count);
    REQUIRE(report.rows.size() == 8);
    for (size_t r = 0; r < 8; ++r) {
        CHECK(static_cast<unsigned>(report.rows[r].regime) == r);
        CHECK(report.rows[r].concurrency_slots == static_cast<uint32_t>(r + 1));
        CHECK(report.rows[r].baseline_candidate_id == "base");
        CHECK(report.rows[r].selected_candidate_id ==
              f.caveat.rows[r].selected_candidate_id);
        CHECK(report.rows[r].baseline_policy == "no_cache");
        CHECK(report.rows[r].selected_policy == "lfu");
    }

    const Cbo07RegimeCalibratedParetoRow& c1 = report.rows[0];
    const Cbo07RegimeCalibratedParetoSegment& t = c1.train;
    CHECK(t.baseline_source_load_bytes == 1000);
    CHECK(t.selected_source_load_bytes == 800);
    CHECK(near(t.source_load_bytes_delta, -200.0));
    CHECK(near(t.baseline_byte_hit_ratio, 0.5));
    CHECK(near(t.selected_byte_hit_ratio, 0.6));
    CHECK(near(t.byte_hit_ratio_delta, 0.1));
    CHECK(t.baseline_peak_resident_bytes == 500);
    CHECK(t.selected_peak_resident_bytes == 600);
    CHECK(near(t.peak_resident_bytes_delta, 100.0));
    CHECK(t.outcome == Cbo07ParetoOutcome::selected_dominates);
    CHECK(!t.goal_conflict);
    CHECK(t.transfer_vs_memory_conflict);
    CHECK(t.predicted_net_gain_negative);
    CHECK(t.observed_experts == 4);
    CHECK(t.low_confidence_experts == 1);
    CHECK(t.cost_unknown_experts == 0);
    CHECK(t.confidence_known);
    CHECK(near(t.confidence_min, 0.75));
    CHECK(t.predicted_critical_path_known);
    CHECK(near(t.predicted_critical_path_ns, 1000.0));
    CHECK(t.calibration_group_found);
    CHECK(t.calibration_sample_count == 3);
    CHECK(t.calibration_relative_error_count == 3);
    CHECK(t.calibration_relative_error_known);
    CHECK(t.calibration_underprediction_count == 1);
    CHECK(near(t.calibration_underprediction_ratio, 1.0 / 3.0));
    CHECK(near(t.calibration_abs_error_ns_p50, 10.0));
    CHECK(near(t.calibration_abs_error_ns_p95, 20.0));
    CHECK(t.residual_adjusted_upper_ns_known);
    CHECK(near(t.residual_adjusted_upper_ns, 1020.0));

    const Cbo07RegimeCalibratedParetoSegment& empty = c1.holdout;
    CHECK(empty.outcome == Cbo07ParetoOutcome::equal_on_axes);
    CHECK(!empty.goal_conflict);
    CHECK(!empty.transfer_vs_memory_conflict);
    CHECK(!empty.predicted_net_gain_negative);
    CHECK(empty.observed_experts == 0);
    CHECK(!empty.confidence_known);
    CHECK(!empty.predicted_critical_path_known);
    CHECK(empty.calibration_group_found);

    const Cbo07RegimeCalibratedParetoSegment& c2 = report.rows[1].train;
    CHECK(c2.calibration_group_found == false);
    CHECK(c2.calibration_sample_count == 0);
    CHECK(c2.calibration_relative_error_count == 0);
    CHECK(!c2.calibration_relative_error_known);
    CHECK(!c2.residual_adjusted_upper_ns_known);
    CHECK(near(c2.calibration_underprediction_ratio, 0.0));

    const Cbo07RegimeCalibratedParetoSegment& c4 = report.rows[3].train;
    CHECK(c4.calibration_group_found);
    CHECK(c4.calibration_relative_error_count == 0);
    CHECK(!c4.calibration_relative_error_known);
    CHECK(near(c4.calibration_relative_error_p50, 0.0));
    CHECK(near(c4.calibration_relative_error_p95, 0.0));
    CHECK(!c4.predicted_critical_path_known);
    CHECK(!c4.residual_adjusted_upper_ns_known);
}

static void test_renderer_determinism_and_nulls() {
    ++g_run;
    const Fixture f = make_fixture();
    Cbo07RegimeCalibratedParetoReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_calibrated_pareto(f.caveat_json, f.pareto, report, err));
    const std::string a = render_cbo07_regime_calibrated_pareto_json(report);
    const std::string b = render_cbo07_regime_calibrated_pareto_json(report);
    CHECK(a == b);
    CHECK(!a.empty() && a.back() == '\n');
    CHECK(a.find("\"schema\":\"cbo07-regime-calibrated-pareto-v1\"") != std::string::npos);
    CHECK(a.find("\"weighing\":\"none\"") != std::string::npos);
    CHECK(a.find("\"calibrated_confidence_status\":\"unavailable_one_sided_"
                 "residual_upper_diagnostic_only\"") != std::string::npos);
    CHECK(a.find("\"scalar_calibrated_confidence\"") != std::string::npos);
    CHECK(a.find("\"calibrated_confidence\":") == std::string::npos);
    CHECK(a.find("\"confidence_min\":null") != std::string::npos);
    CHECK(a.find("\"predicted_critical_path_ns\":null") != std::string::npos);
    CHECK(a.find("\"residual_adjusted_upper_ns\":null") != std::string::npos);
    CHECK(a.find("\"calibration_group_found\":false") != std::string::npos);
    CHECK(a.find("\"source_load_bytes_delta\":-200") != std::string::npos);
    CHECK(a.find("\"outcome\":\"selected_dominates\"") != std::string::npos);
    CHECK(a.find("\"outcome\":\"equal_on_axes\"") != std::string::npos);
    CHECK(a.find("\\u") == std::string::npos);

    Cbo07RegimeCalibratedParetoReport escaped = report;
    escaped.model_id = "model\"\\\n";
    const std::string e = render_cbo07_regime_calibrated_pareto_json(escaped);
    CHECK(e.find("\"model_id\":\"model\\\"\\\\\\n\"") != std::string::npos);
}

static void set_segment_axes(Cbo07RegimeParetoSegment& s, uint64_t baseline_bytes,
                             uint64_t selected_bytes, double baseline_ratio,
                             double selected_ratio, uint64_t baseline_peak,
                             uint64_t selected_peak, Cbo07ParetoOutcome outcome,
                             bool transfer_conflict) {
    s.baseline_source_load_bytes = baseline_bytes;
    s.selected_source_load_bytes = selected_bytes;
    s.source_load_bytes_delta =
        static_cast<double>(selected_bytes) - static_cast<double>(baseline_bytes);
    s.baseline_byte_hit_ratio = baseline_ratio;
    s.selected_byte_hit_ratio = selected_ratio;
    s.byte_hit_ratio_delta = selected_ratio - baseline_ratio;
    s.baseline_peak_resident_bytes = baseline_peak;
    s.selected_peak_resident_bytes = selected_peak;
    s.peak_resident_bytes_delta =
        static_cast<double>(selected_peak) - static_cast<double>(baseline_peak);
    s.outcome = outcome;
    s.goal_conflict = outcome == Cbo07ParetoOutcome::tradeoff_open;
    s.transfer_vs_memory_conflict = transfer_conflict;
}

static void test_axis_consistency_classification() {
    ++g_run;
    struct Case {
        uint64_t baseline_bytes;
        uint64_t selected_bytes;
        double baseline_ratio;
        double selected_ratio;
        uint64_t baseline_peak;
        uint64_t selected_peak;
        Cbo07ParetoOutcome outcome;
        bool transfer_conflict;
    };
    const Case cases[] = {
        {1000, 800, 0.5, 0.6, 500, 600, Cbo07ParetoOutcome::selected_dominates, true},
        {1000, 800, 0.5, 0.5, 500, 400, Cbo07ParetoOutcome::selected_dominates, false},
        {1000, 1000, 0.5, 0.6, 500, 600, Cbo07ParetoOutcome::selected_dominates, false},
        {800, 1000, 0.6, 0.6, 500, 400, Cbo07ParetoOutcome::baseline_dominates, true},
        {800, 1000, 0.6, 0.5, 500, 600, Cbo07ParetoOutcome::baseline_dominates, false},
        {1000, 1000, 0.6, 0.5, 500, 400, Cbo07ParetoOutcome::baseline_dominates, false},
        {1000, 800, 0.6, 0.5, 500, 400, Cbo07ParetoOutcome::tradeoff_open, false},
        {1000, 800, 0.6, 0.5, 400, 500, Cbo07ParetoOutcome::tradeoff_open, true},
        {800, 1000, 0.5, 0.6, 600, 500, Cbo07ParetoOutcome::tradeoff_open, true},
        {1000, 1000, 0.5, 0.5, 500, 400, Cbo07ParetoOutcome::equal_on_axes, false},
        {1000, 1000, 0.5, 0.5, 500, 500, Cbo07ParetoOutcome::equal_on_axes, false},
    };
    const Cbo07ParetoOutcome outcomes[] = {
        Cbo07ParetoOutcome::selected_dominates,
        Cbo07ParetoOutcome::baseline_dominates,
        Cbo07ParetoOutcome::tradeoff_open,
        Cbo07ParetoOutcome::equal_on_axes,
    };
    auto expect_fail = [](const Fixture& f, const Cbo07RegimeParetoReport& pareto) {
        Cbo07RegimeCalibratedParetoReport local;
        local.model_id = "stale";
        std::string local_err;
        const bool ok =
            build_cbo07_regime_calibrated_pareto(f.caveat_json, pareto, local, local_err);
        CHECK(!ok);
        CHECK(!local_err.empty());
        CHECK(local.model_id.empty());
        CHECK(local.rows.empty());
        CHECK(local.schema_version.empty());
    };
    for (const Case& c : cases) {
        const Fixture f = make_fixture();
        Cbo07RegimeParetoReport pareto = f.pareto;
        set_segment_axes(pareto.rows[0].train, c.baseline_bytes, c.selected_bytes,
                         c.baseline_ratio, c.selected_ratio, c.baseline_peak,
                         c.selected_peak, c.outcome, c.transfer_conflict);
        Cbo07RegimeCalibratedParetoReport report;
        std::string err;
        REQUIRE(build_cbo07_regime_calibrated_pareto(f.caveat_json, pareto, report, err));
        CHECK(err.empty());
        const Cbo07RegimeCalibratedParetoSegment& seg = report.rows[0].train;
        CHECK(seg.outcome == c.outcome);
        CHECK(seg.goal_conflict == (c.outcome == Cbo07ParetoOutcome::tradeoff_open));
        CHECK(seg.transfer_vs_memory_conflict == c.transfer_conflict);
        for (const Cbo07ParetoOutcome other : outcomes) {
            if (other == c.outcome) continue;
            Cbo07RegimeParetoReport bad = pareto;
            bad.rows[0].train.outcome = other;
            bad.rows[0].train.goal_conflict =
                other == Cbo07ParetoOutcome::tradeoff_open;
            expect_fail(f, bad);
        }
        Cbo07RegimeParetoReport bad = pareto;
        bad.rows[0].train.transfer_vs_memory_conflict = !c.transfer_conflict;
        expect_fail(f, bad);
    }
}

static void test_invalid_inputs_and_reset() {
    ++g_run;
    const Fixture f = make_fixture();
    Cbo07RegimeCalibratedParetoReport out;
    out.model_id = "stale";
    std::string err;

    // Strict canonical caveat decoder rejects non-canonical JSON.
    REQUIRE(!build_cbo07_regime_calibrated_pareto(f.caveat_json + "\n", f.pareto,
                                                  out, err));
    CHECK(!err.empty());
    CHECK(out.model_id.empty());
    CHECK(out.rows.empty());
    CHECK(out.schema_version.empty());

    auto expect_pareto_fail = [&](const Cbo07RegimeParetoReport& pareto) {
        Cbo07RegimeCalibratedParetoReport local;
        local.model_id = "stale";
        std::string local_err;
        const bool ok =
            build_cbo07_regime_calibrated_pareto(f.caveat_json, pareto, local, local_err);
        CHECK(!ok);
        CHECK(!local_err.empty());
        CHECK(local.model_id.empty());
        CHECK(local.rows.empty());
        CHECK(local.schema_version.empty());
    };

    Cbo07RegimeParetoReport bad = f.pareto;
    bad.schema_version = "cbo07-regime-pareto-v0";
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.model_id = "other-model";
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.seed += 1;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows.pop_back();
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].selected_candidate_id = "other-candidate";
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].concurrency_slots = 2;
    expect_pareto_fail(bad);
    bad = f.pareto;
    std::swap(bad.rows[0].regime, bad.rows[1].regime);
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].baseline_candidate_id.clear();
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].selected_policy.clear();
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.observed_experts += 1;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.low_confidence_experts += 1;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.cost_unknown_experts += 1;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.confidence_min += 0.01;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.confidence_known = false;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_critical_path_ns += 1.0;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_critical_path_known = false;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.source_load_bytes_delta = 5.0;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.peak_resident_bytes_delta = 5.0;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.baseline_byte_hit_ratio = 1.5;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.byte_hit_ratio_delta = 0.5;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.outcome = static_cast<Cbo07ParetoOutcome>(99);
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.goal_conflict = true;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_baseline_value_ns = -1.0;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_net_gain_ns = 0.0;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_net_gain_negative = false;
    expect_pareto_fail(bad);
    bad = f.pareto;
    bad.rows[0].train.predicted_net_gain_ns =
        NAN;
    expect_pareto_fail(bad);
}

int main() {
    test_valid_consumer_exact_values();
    test_renderer_determinism_and_nulls();
    test_axis_consistency_classification();
    test_invalid_inputs_and_reset();
    if (g_fail != 0) {
        std::fprintf(stderr, "%d/%d checks failed\n", g_fail, g_run);
        return 1;
    }
    std::printf("%d groups, 0 failed checks\n", g_run);
    return 0;
}
