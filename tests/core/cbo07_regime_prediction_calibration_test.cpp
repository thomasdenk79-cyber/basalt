// tests/core/cbo07_regime_prediction_calibration_test.cpp - host-only tests for
// the CBO-07 residual-error calibrated prediction caveat join and strict
// calibration-report decoder.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_prediction_calibration_decode.hpp"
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

static Cbo07RegimePredictionSegment empty_segment() {
    return Cbo07RegimePredictionSegment{};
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
    // c1: matched group with relative-error samples.
    report.rows[0].train = segment(4, 0.75, true, 1000.0, 1, 0);
    report.rows[0].validation = segment(3, 0.5, true, 500.0);
    report.rows[0].holdout = empty_segment();
    report.rows[0].total = segment(7, 0.5, true, 1500.0);
    // c2: no matching calibration group.
    report.rows[1].train = segment(2, 0.8, true, 2000.0);
    report.rows[1].validation = empty_segment();
    report.rows[1].holdout = empty_segment();
    report.rows[1].total = segment(2, 0.8, true, 2000.0);
    // c4: matched group with unknown relative error and unknown critical path.
    report.rows[3].train = segment(5, 0.9, false, 0.0);
    report.rows[3].validation = empty_segment();
    report.rows[3].holdout = empty_segment();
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
    const bool ok = build_cbo07_prediction_calibration(samples, report, err);
    if (!ok) {
        std::fprintf(stderr, "fixture calibration build failed: %s\n", err.c_str());
        ++g_fail;
    }
    return report;
}

static void test_valid_join_exact_values() {
    ++g_run;
    const Cbo07RegimePredictionReport prediction = make_prediction();
    const Cbo07PredictionCalibrationReport calibration = make_calibration();
    Cbo07RegimePredictionCalibrationReport report;
    std::string err = "stale";
    REQUIRE(build_cbo07_regime_prediction_calibration(prediction, calibration, report,
                                                      err));
    CHECK(err.empty());
    CHECK(report.schema_version ==
          "cbo07-regime-prediction-calibration-v1");
    CHECK(report.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(report.model_id == "model-synth");
    CHECK(report.model_id == prediction.model_id);
    CHECK(report.pack_sha256 == prediction.pack_sha256);
    CHECK(report.engine_commit == prediction.engine_commit);
    CHECK(report.topology_hash == prediction.topology_hash);
    CHECK(report.phase == "decode");
    CHECK(report.clock_mode == "none");
    CHECK(report.seed == 1214);
    CHECK(report.calibration_sample_count == 6);
    CHECK(report.matched_regime_count == 2);
    CHECK(report.matched_segment_count == 8);
    REQUIRE(report.rows.size() == 8);
    for (size_t r = 0; r < 8; ++r) {
        CHECK(static_cast<unsigned>(report.rows[r].regime) == r);
        CHECK(report.rows[r].concurrency_slots == static_cast<uint32_t>(r + 1));
        CHECK(report.rows[r].selected_candidate_id == prediction.rows[r].selected_candidate_id);
    }

    const Cbo07RegimePredictionCalibrationRow& c1 = report.rows[0];
    const Cbo07RegimePredictionCalibrationSegment& t = c1.train;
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
    CHECK(near(t.calibration_signed_error_ns_mean, 10.0 / 3.0));
    CHECK(near(t.calibration_abs_error_ns_p50, 10.0));
    CHECK(near(t.calibration_abs_error_ns_p95, 20.0));
    CHECK(near(t.calibration_relative_error_p50, 0.1));
    CHECK(near(t.calibration_relative_error_p95, 0.25));
    CHECK(t.residual_adjusted_upper_ns_known);
    CHECK(near(t.residual_adjusted_upper_ns, 1020.0));
    CHECK(near(c1.validation.residual_adjusted_upper_ns, 520.0));
    CHECK(c1.holdout.calibration_group_found);
    CHECK(c1.holdout.calibration_sample_count == 3);
    CHECK(!c1.holdout.predicted_critical_path_known);
    CHECK(!c1.holdout.residual_adjusted_upper_ns_known);
    CHECK(c1.total.calibration_group_found);
    CHECK(near(c1.total.residual_adjusted_upper_ns, 1520.0));

    const Cbo07RegimePredictionCalibrationRow& c2 = report.rows[1];
    CHECK(!c2.train.calibration_group_found);
    CHECK(!c2.train.residual_adjusted_upper_ns_known);
    CHECK(c2.train.predicted_critical_path_known);
    CHECK(near(c2.train.predicted_critical_path_ns, 2000.0));

    const Cbo07RegimePredictionCalibrationRow& c4 = report.rows[3];
    CHECK(c4.train.calibration_group_found);
    CHECK(c4.train.calibration_sample_count == 2);
    CHECK(c4.train.calibration_relative_error_count == 0);
    CHECK(!c4.train.calibration_relative_error_known);
    CHECK(c4.train.calibration_underprediction_count == 0);
    CHECK(near(c4.train.calibration_underprediction_ratio, 0.0));
    CHECK(near(c4.train.calibration_signed_error_ns_mean, 35.0));
    CHECK(near(c4.train.calibration_abs_error_ns_p50, 35.0));
    CHECK(near(c4.train.calibration_abs_error_ns_p95, 50.0));
    CHECK(!c4.train.predicted_critical_path_known);
    CHECK(!c4.train.residual_adjusted_upper_ns_known);

    for (size_t r = 0; r < 8; ++r) {
        if (r == 0 || r == 3) continue;
        CHECK(!report.rows[r].train.calibration_group_found);
        CHECK(!report.rows[r].total.calibration_group_found);
    }

    const std::string rendered = render_cbo07_regime_prediction_calibration_json(report);
    CHECK(rendered.find("\"schema\":\"cbo07-regime-prediction-calibration-v1\"") !=
          std::string::npos);
    CHECK(rendered.find("\"matched_regime_count\":2") != std::string::npos);
    CHECK(rendered.find("\"matched_segment_count\":8") != std::string::npos);
    CHECK(rendered.find("\"calibration_sample_count\":6") != std::string::npos);
    CHECK(rendered.find("\"residual_adjusted_upper_ns\":1020") != std::string::npos);
    CHECK(rendered.find("\"calibration_relative_error_p50\":null") != std::string::npos);
    CHECK(rendered.find("\"calibrated_confidence\"") != std::string::npos);
    CHECK(rendered.find("\"unavailable_fields\":[\"calibrated_confidence\"") !=
          std::string::npos);
    CHECK(!rendered.empty() && rendered.back() == '\n');
    CHECK(render_cbo07_regime_prediction_calibration_json(report) == rendered);
}

static void test_missing_group_and_cross_phase_not_used() {
    ++g_run;
    Cbo07RegimePredictionReport prediction = make_prediction();
    prediction.phase = "prefill";
    const Cbo07PredictionCalibrationReport calibration = make_calibration();
    Cbo07RegimePredictionCalibrationReport report;
    std::string err;
    REQUIRE(build_cbo07_regime_prediction_calibration(prediction, calibration, report,
                                                      err));
    // Calibration has a prefill c1 group, but prediction rows c1/c4 were built
    // with values meant for decode; the join must match phase/regime only and
    // therefore match prefill c1 (one regime) while still not matching decode-only
    // assumptions from other rows.
    CHECK(report.matched_regime_count == 1);
    CHECK(report.matched_segment_count == 4);
    CHECK(report.rows[0].train.calibration_group_found);
    CHECK(report.rows[0].train.calibration_sample_count == 1);
    CHECK(report.rows[0].train.calibration_relative_error_known);
    CHECK(near(report.rows[0].train.calibration_relative_error_p50, 0.5));
    CHECK(near(report.rows[0].train.calibration_relative_error_p95, 0.5));
    CHECK(!report.rows[3].train.calibration_group_found);
    // The decode c4 calibration group must not leak into the prefill phase join.
    CHECK(report.rows[3].train.calibration_sample_count == 0);

    Cbo07RegimePredictionReport verify = make_prediction();
    verify.phase = "verify";
    REQUIRE(build_cbo07_regime_prediction_calibration(verify, calibration, report, err));
    CHECK(report.matched_regime_count == 0);
    CHECK(report.matched_segment_count == 0);
    for (const Cbo07RegimePredictionCalibrationRow& row : report.rows) {
        CHECK(!row.train.calibration_group_found);
        CHECK(!row.validation.calibration_group_found);
        CHECK(!row.holdout.calibration_group_found);
        CHECK(!row.total.calibration_group_found);
    }
    const std::string rendered = render_cbo07_regime_prediction_calibration_json(report);
    CHECK(rendered.find("\"calibration_underprediction_ratio\":null") !=
          std::string::npos);
    CHECK(rendered.find("\"calibration_signed_error_ns_mean\":null") !=
          std::string::npos);
    CHECK(rendered.find("\"calibration_abs_error_ns_p50\":null") !=
          std::string::npos);
    CHECK(rendered.find("\"residual_adjusted_upper_ns\":null") != std::string::npos);
}

static bool build_rejects(const Cbo07RegimePredictionReport& prediction,
                          const Cbo07PredictionCalibrationReport& calibration) {
    Cbo07RegimePredictionCalibrationReport out;
    out.rows.resize(3);
    out.model_id = "stale";
    std::string err;
    const bool ok = build_cbo07_regime_prediction_calibration(prediction, calibration,
                                                             out, err);
    if (ok) return false;
    return out.rows.empty() && out.model_id.empty() && !err.empty();
}

static void test_validation_failures_reset_output() {
    ++g_run;
    const Cbo07RegimePredictionReport good_prediction = make_prediction();
    const Cbo07PredictionCalibrationReport good_calibration = make_calibration();
    CHECK(!build_rejects(good_prediction, good_calibration));

    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.schema_version = "bad";
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.phase = "bogus";
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.clock_mode = "bogus";
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows.pop_back();
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        std::swap(p.rows[0], p.rows[1]);
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].concurrency_slots = 7;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.predicted_net_gain_ns = -151.0;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.low_confidence_experts = 5;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.cost_unknown_experts = 5;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].holdout.admitted_bytes = 1;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.confidence_min = 1.5;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.predicted_critical_path_ns = -1.0;
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07RegimePredictionReport p = good_prediction;
        p.rows[0].train.predicted_critical_path_known = false;  // cp still 1000
        CHECK(build_rejects(p, good_calibration));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups.clear();
        c.group_count = 0;
        c.sample_count = 0;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.group_count += 1;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.sample_count += 1;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        std::swap(c.groups[1], c.groups[2]);
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[0].relative_error_count = 0;
        c.groups[0].relative_error_known = true;  // count 0
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[0].underprediction_ratio = 0.9;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[0].abs_error_ns_p50 = c.groups[0].abs_error_ns_p95 + 1.0;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[0].relative_error_p50 = -1.0;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[1].relative_error_p50 = 1.0;  // relative unknown
        c.groups[1].relative_error_known = false;
        CHECK(build_rejects(good_prediction, c));
    }
    {
        Cbo07PredictionCalibrationReport c = good_calibration;
        c.groups[2].relative_error_p50 = 1.0;  // relative unknown nonzero internal
        CHECK(build_rejects(good_prediction, c));
    }
}

static void test_calibration_decode_roundtrip_and_tamper() {
    ++g_run;
    const Cbo07PredictionCalibrationReport calibration = make_calibration();
    const std::string text =
        render_cbo07_prediction_calibration_json(calibration);
    Cbo07PredictionCalibrationReport decoded;
    std::string err = "stale";
    REQUIRE(decode_cbo07_prediction_calibration_report(text, decoded, err));
    CHECK(err.empty());
    CHECK(decoded.sample_count == calibration.sample_count);
    CHECK(decoded.group_count == calibration.group_count);
    REQUIRE(decoded.groups.size() == calibration.groups.size());
    for (size_t i = 0; i < decoded.groups.size(); ++i) {
        const Cbo07PredictionCalibrationGroup& a = calibration.groups[i];
        const Cbo07PredictionCalibrationGroup& b = decoded.groups[i];
        CHECK(a.phase == b.phase);
        CHECK(a.regime == b.regime);
        CHECK(a.sample_count == b.sample_count);
        CHECK(a.relative_error_count == b.relative_error_count);
        CHECK(a.relative_error_known == b.relative_error_known);
        CHECK(a.underprediction_count == b.underprediction_count);
        CHECK(near(a.underprediction_ratio, b.underprediction_ratio));
        CHECK(near(a.signed_error_ns_mean, b.signed_error_ns_mean));
        CHECK(near(a.abs_error_ns_p50, b.abs_error_ns_p50));
        CHECK(near(a.abs_error_ns_p95, b.abs_error_ns_p95));
        CHECK(near(a.relative_error_p50, b.relative_error_p50));
        CHECK(near(a.relative_error_p95, b.relative_error_p95));
    }
    CHECK(render_cbo07_prediction_calibration_json(decoded) == text);

    auto rejects = [](const std::string& bad) {
        Cbo07PredictionCalibrationReport out;
        out.sample_count = 7;
        std::string e;
        const bool ok = decode_cbo07_prediction_calibration_report(bad, out, e);
        if (ok) return false;
        return out.sample_count == 0 && out.groups.empty() && !e.empty();
    };
    CHECK(!rejects(text));
    CHECK(rejects(text.substr(0, text.size() - 1)));
    CHECK(rejects(text + "\n"));
    CHECK(rejects(" " + text));
    {
        std::string bad = text;
        const std::string from = "\"group_count\":3";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"group_count\":4");
        CHECK(rejects(bad));
    }
    {
        std::string bad = text;
        const std::string from = "\"sample_count\":6";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"sample_count\":7");
        CHECK(rejects(bad));
    }
    {
        std::string bad = text;
        const std::string from = "\"phase\":\"decode\"";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"phase\":\"bogus\"");
        CHECK(rejects(bad));
    }
    {
        // Reversed group order must fail even though the bytes remain syntactically
        // valid; the decoder enforces canonical phase/regime order.
        Cbo07PredictionCalibrationReport reversed = calibration;
        std::swap(reversed.groups[1], reversed.groups[2]);
        CHECK(rejects(render_cbo07_prediction_calibration_json(reversed)));
    }
    {
        // A forged relative flag/count mismatch must fail closed.
        std::string bad = text;
        const std::string from = "\"relative_error_known\":false";
        const size_t pos = bad.find(from);
        REQUIRE(pos != std::string::npos);
        bad.replace(pos, from.size(), "\"relative_error_known\":true");
        CHECK(rejects(bad));
    }
}

int main() {
    test_valid_join_exact_values();
    test_missing_group_and_cross_phase_not_used();
    test_validation_failures_reset_output();
    test_calibration_decode_roundtrip_and_tamper();
    if (g_fail != 0) {
        std::fprintf(stderr, "%d/%d checks failed\n", g_fail, g_run);
        return 1;
    }
    std::printf("%d groups, 0 failed checks\n", g_run);
    return 0;
}
