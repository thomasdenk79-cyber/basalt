// tests/core/cbo07_regime_prediction_calibration_decode_test.cpp - host-only
// tests for strict canonical CBO-07 calibrated prediction caveat decoding.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_prediction.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration.hpp"
#include "basalt/core/cbo07_regime_prediction_calibration_decode.hpp"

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

static Cbo07RegimePredictionCalibrationReport make_join(
    const Cbo07RegimePredictionReport& prediction,
    const Cbo07PredictionCalibrationReport& calibration) {
    Cbo07RegimePredictionCalibrationReport report;
    std::string err;
    if (!build_cbo07_regime_prediction_calibration(prediction, calibration, report,
                                                   err)) {
        std::fprintf(stderr, "fixture join build failed: %s\n", err.c_str());
        ++g_fail;
    }
    return report;
}

static Cbo07RegimePredictionCalibrationReport default_valid_join() {
    return make_join(make_prediction(), make_calibration());
}

static bool decode_rejects(const std::string& bad) {
    Cbo07RegimePredictionCalibrationReport out;
    out.model_id = "stale";
    out.rows.resize(3);
    out.matched_regime_count = 9;
    std::string err = "stale";
    const bool ok = decode_cbo07_regime_prediction_calibration_report(bad, out, err);
    if (ok) return false;
    return out.rows.empty() && out.model_id.empty() &&
           out.matched_regime_count == 0 && out.schema_version.empty() && !err.empty();
}

static std::string replace_once(const std::string& text, const std::string& from,
                                const std::string& to) {
    std::string out = text;
    const size_t pos = out.find(from);
    if (pos == std::string::npos) {
        std::fprintf(stderr, "fixture replace target not found: %s\n", from.c_str());
        ++g_fail;
        return out;
    }
    out.replace(pos, from.size(), to);
    return out;
}

static void test_roundtrip_exact_values_and_nulls() {
    ++g_run;
    const Cbo07RegimePredictionCalibrationReport expected = default_valid_join();
    const std::string text =
        render_cbo07_regime_prediction_calibration_json(expected);
    Cbo07RegimePredictionCalibrationReport decoded;
    std::string err = "stale";
    REQUIRE(decode_cbo07_regime_prediction_calibration_report(text, decoded, err));
    CHECK(err.empty());
    CHECK(decoded.schema_version == "cbo07-regime-prediction-calibration-v1");
    CHECK(decoded.objective == AblationSelectionObjective::minimize_source_load_bytes);
    CHECK(decoded.model_id == "model-synth");
    CHECK(decoded.pack_sha256 == "pack-sha");
    CHECK(decoded.engine_commit == "engine-sha");
    CHECK(decoded.topology_hash == "topology-sha");
    CHECK(decoded.phase == "decode");
    CHECK(decoded.clock_mode == "none");
    CHECK(decoded.seed == 1214);
    CHECK(decoded.calibration_sample_count == 6);
    CHECK(decoded.matched_regime_count == 2);
    CHECK(decoded.matched_segment_count == 8);
    REQUIRE(decoded.rows.size() == 8);
    for (size_t r = 0; r < 8; ++r) {
        CHECK(static_cast<unsigned>(decoded.rows[r].regime) == r);
        CHECK(decoded.rows[r].concurrency_slots == r + 1);
        CHECK(decoded.rows[r].selected_candidate_id ==
              "cand-c" + std::to_string(r + 1));
    }
    const Cbo07RegimePredictionCalibrationSegment& t = decoded.rows[0].train;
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

    const Cbo07RegimePredictionCalibrationSegment& h = decoded.rows[0].holdout;
    CHECK(h.observed_experts == 0);
    CHECK(!h.confidence_known);
    CHECK(!h.predicted_critical_path_known);
    CHECK(h.calibration_group_found);
    CHECK(h.calibration_sample_count == 3);
    CHECK(h.calibration_relative_error_known);
    CHECK(near(h.calibration_relative_error_p50, 0.1));
    CHECK(near(h.calibration_relative_error_p95, 0.25));
    CHECK(!h.residual_adjusted_upper_ns_known);
    CHECK(h.residual_adjusted_upper_ns == 0.0);

    const Cbo07RegimePredictionCalibrationSegment& missing = decoded.rows[1].train;
    CHECK(!missing.calibration_group_found);
    CHECK(missing.calibration_sample_count == 0);
    CHECK(missing.calibration_relative_error_count == 0);
    CHECK(!missing.calibration_relative_error_known);
    CHECK(missing.calibration_underprediction_count == 0);
    CHECK(missing.calibration_underprediction_ratio == 0.0);
    CHECK(missing.calibration_signed_error_ns_mean == 0.0);
    CHECK(missing.calibration_abs_error_ns_p50 == 0.0);
    CHECK(missing.calibration_abs_error_ns_p95 == 0.0);
    CHECK(!missing.residual_adjusted_upper_ns_known);
    CHECK(text.find("\"calibration_underprediction_ratio\":null") != std::string::npos);
    CHECK(render_cbo07_regime_prediction_calibration_json(decoded) == text);
}

static void test_roundtrip_no_matched_groups() {
    ++g_run;
    Cbo07RegimePredictionReport prediction = make_prediction();
    prediction.phase = "verify";
    const Cbo07RegimePredictionCalibrationReport expected =
        make_join(prediction, make_calibration());
    REQUIRE(expected.matched_regime_count == 0);
    const std::string text =
        render_cbo07_regime_prediction_calibration_json(expected);
    Cbo07RegimePredictionCalibrationReport decoded;
    std::string err;
    REQUIRE(decode_cbo07_regime_prediction_calibration_report(text, decoded, err));
    CHECK(decoded.matched_regime_count == 0);
    CHECK(decoded.matched_segment_count == 0);
    CHECK(decoded.calibration_sample_count == 6);
    REQUIRE(decoded.rows.size() == 8);
    for (const auto& row : decoded.rows) {
        CHECK(!row.train.calibration_group_found);
        CHECK(!row.validation.calibration_group_found);
        CHECK(!row.holdout.calibration_group_found);
        CHECK(!row.total.calibration_group_found);
        CHECK(!row.train.residual_adjusted_upper_ns_known);
    }
    CHECK(render_cbo07_regime_prediction_calibration_json(decoded) == text);
}

static void test_canonical_tamper_rejections() {
    ++g_run;
    const Cbo07RegimePredictionCalibrationReport valid = default_valid_join();
    const std::string text =
        render_cbo07_regime_prediction_calibration_json(valid);
    CHECK(!decode_rejects(text));
    CHECK(decode_rejects(text.substr(0, text.size() - 1)));
    CHECK(decode_rejects(text + "\n"));
    CHECK(decode_rejects(" " + text));
    CHECK(decode_rejects(""));
    CHECK(decode_rejects("not json"));
    CHECK(decode_rejects(replace_once(text,
                                      "\"schema\":\"cbo07-regime-prediction-calibration-v1\"",
                                      "\"schema\":\"cbo07-regime-prediction-calibration-v2\"")));
    CHECK(decode_rejects(replace_once(text, "\"kind\":\"cbo07-regime-prediction-calibration\"",
                                      "\"kind\":\"other\"")));
    CHECK(decode_rejects(replace_once(text, "\"objective\":\"minimize_source_load_bytes\"",
                                      "\"objective\":\"maximize_speed\"")));
    CHECK(decode_rejects(replace_once(text, "\"phase\":\"decode\"",
                                      "\"phase\":\"bogus\"")));
    CHECK(decode_rejects(replace_once(text, "\"clock_mode\":\"none\"",
                                      "\"clock_mode\":\"wall_clock\"")));
    CHECK(decode_rejects(replace_once(text, "\"seed\":1214", "\"seed\":1214.0")));
    CHECK(decode_rejects(replace_once(text, "\"matched_regime_count\":2",
                                      "\"matched_regime_count\": 2")));
    CHECK(decode_rejects(replace_once(text, "\"matched_regime_count\":2",
                                      "\"matched_regime_count\":3")));
    CHECK(decode_rejects(replace_once(text, "\"matched_segment_count\":8",
                                      "\"matched_segment_count\":4")));
    CHECK(decode_rejects(replace_once(text, "\"regime_count\":8",
                                      "\"regime_count\":7")));
    CHECK(decode_rejects(replace_once(text, "\"calibration_sample_count\":6",
                                      "\"calibration_sample_count\":4")));
    CHECK(decode_rejects(replace_once(text, "\"calibration_sample_count\":6",
                                      "\"calibration_sample_count\":6.0")));
    CHECK(decode_rejects(replace_once(text, "\"concurrency_slots\":1",
                                      "\"concurrency_slots\":2")));
    CHECK(decode_rejects(replace_once(text, "\"regime\":\"c1\"",
                                      "\"regime\":\"c9\"")));
    CHECK(decode_rejects(replace_once(text, "\"unavailable_fields\":[\"calibrated_confidence\"",
                                      "\"unavailable_fields\":[\"confidence\"")));
    CHECK(decode_rejects(replace_once(text, "\"seed\":1214,",
                                      "\"seed\":1214,\"extra\":1,")));
    CHECK(decode_rejects(replace_once(text, "\"seed\":1214,", "")));
    CHECK(decode_rejects(replace_once(text, "\"confidence_min\":0.75",
                                      "\"confidence_min\":null")));
    CHECK(decode_rejects(replace_once(text, "\"predicted_critical_path_ns\":1000",
                                      "\"predicted_critical_path_ns\":null")));
    CHECK(decode_rejects(replace_once(text, "\"calibration_underprediction_ratio\":0.3333333333333333",
                                      "\"calibration_underprediction_ratio\":0.5")));
    CHECK(decode_rejects(replace_once(text, "\"residual_adjusted_upper_ns\":1020",
                                      "\"residual_adjusted_upper_ns\":1021")));
    CHECK(decode_rejects(replace_once(text, "\"confidence_min\":0.75",
                                      "\"confidence_min\":1.5")));

    // Re-render mutated report structs to prove semantic checks beyond bytes.
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.confidence_min = 1.5;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.confidence_known = false;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.low_confidence_experts = 5;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.observed_experts = 0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.calibration_sample_count = 0;
        bad.rows[0].train.calibration_relative_error_count = 0;
        bad.rows[0].train.calibration_relative_error_known = false;
        bad.rows[0].train.calibration_relative_error_p50 = 0.0;
        bad.rows[0].train.calibration_relative_error_p95 = 0.0;
        bad.rows[0].train.calibration_underprediction_count = 0;
        bad.rows[0].train.calibration_underprediction_ratio = 0.0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.calibration_underprediction_ratio = 0.5;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.calibration_abs_error_ns_p50 = 30.0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.calibration_relative_error_p50 = 0.3;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.residual_adjusted_upper_ns = 1021.0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.residual_adjusted_upper_ns_known = false;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[1].train.residual_adjusted_upper_ns_known = true;
        bad.rows[1].train.residual_adjusted_upper_ns = 5.0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].validation.calibration_sample_count = 4;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        std::swap(bad.rows[0], bad.rows[1]);
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].concurrency_slots = 7;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.calibration_group_found = false;
        bad.rows[0].validation.calibration_group_found = false;
        bad.rows[0].holdout.calibration_group_found = false;
        bad.rows[0].total.calibration_group_found = false;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.residual_adjusted_upper_ns_known = false;
        bad.rows[0].validation.residual_adjusted_upper_ns_known = false;
        bad.rows[0].holdout.residual_adjusted_upper_ns_known = false;
        bad.rows[0].total.residual_adjusted_upper_ns_known = false;
        bad.rows[0].train.residual_adjusted_upper_ns = 0.0;
        bad.rows[0].validation.residual_adjusted_upper_ns = 0.0;
        bad.rows[0].holdout.residual_adjusted_upper_ns = 0.0;
        bad.rows[0].total.residual_adjusted_upper_ns = 0.0;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
    {
        Cbo07RegimePredictionCalibrationReport bad = valid;
        bad.rows[0].train.observed_experts = 0;
        bad.rows[0].validation.observed_experts = 0;
        bad.rows[0].holdout.observed_experts = 0;
        bad.rows[0].total.observed_experts = 0;
        bad.rows[0].train.confidence_known = false;
        bad.rows[0].train.confidence_min = 0.0;
        bad.rows[0].validation.confidence_known = false;
        bad.rows[0].validation.confidence_min = 0.0;
        bad.rows[0].holdout.confidence_known = false;
        bad.rows[0].holdout.confidence_min = 0.0;
        bad.rows[0].total.confidence_known = false;
        bad.rows[0].total.confidence_min = 0.0;
        bad.rows[0].train.low_confidence_experts = 0;
        bad.rows[0].validation.low_confidence_experts = 0;
        bad.rows[0].holdout.low_confidence_experts = 0;
        bad.rows[0].total.low_confidence_experts = 0;
        bad.rows[0].train.calibration_sample_count = 3;
        CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    }
}

static void test_row_and_group_order_rejections() {
    ++g_run;
    const Cbo07RegimePredictionCalibrationReport valid = default_valid_join();
    const std::string text =
        render_cbo07_regime_prediction_calibration_json(valid);
    // Decode double-check: rows are validated in C1..C8 order.
    Cbo07RegimePredictionCalibrationReport bad = valid;
    std::swap(bad.rows[2], bad.rows[3]);
    CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(bad)));
    // Swap train/validation prediction blocks in row 0 is structurally valid
    // canonical caveat data (labels are part of output); reject only if a
    // calibration block differs across segments.
    Cbo07RegimePredictionCalibrationReport split = valid;
    split.rows[0].validation.calibration_signed_error_ns_mean += 1.0;
    CHECK(decode_rejects(render_cbo07_regime_prediction_calibration_json(split)));
    CHECK(text.find("\"phase\":\"decode\"") != std::string::npos);
}

int main() {
    test_roundtrip_exact_values_and_nulls();
    test_roundtrip_no_matched_groups();
    test_canonical_tamper_rejections();
    test_row_and_group_order_rejections();
    if (g_fail != 0) {
        std::fprintf(stderr, "%d/%d checks failed\n", g_fail, g_run);
        return 1;
    }
    std::printf("%d groups, 0 failed checks\n", g_run);
    return 0;
}
