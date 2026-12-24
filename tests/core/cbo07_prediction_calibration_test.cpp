// tests/core/cbo07_prediction_calibration_test.cpp - host-only tests for CBO-07
// residual-error calibration grouped by phase and C1..C8 concurrency regime.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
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

static bool near(double a, double b, double eps = 1e-12) {
    const double scale = std::fabs(b) > 1.0 ? std::fabs(b) : 1.0;
    return std::fabs(a - b) <= eps * scale;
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

static void test_exact_grouped_statistics_and_order() {
    ++g_run;
    std::vector<Cbo07PredictionCalibrationSample> samples;
    // Intentionally out of canonical order: decode c1 appears before prefill c1,
    // decode c2 spans 20 samples, verify c3 is observed-zero.
    samples.push_back(sample(ExpertPhase::verify, CboConcurrencyRegime::c3, 0.0, 0.0));
    samples.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 130.0, 100.0));
    samples.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 50.0, 0.0));
    samples.push_back(sample(ExpertPhase::prefill, CboConcurrencyRegime::c1, 50.0, 100.0));
    samples.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 110.0, 100.0));
    samples.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 70.0, 100.0));
    for (int i = 0; i < 20; ++i) {
        samples.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c2,
                                 100.0 + static_cast<double>(i), 100.0));
    }

    Cbo07PredictionCalibrationReport report;
    std::string err;
    REQUIRE(build_cbo07_prediction_calibration(samples, report, err));
    CHECK(err.empty());
    REQUIRE(report.sample_count == 26);
    REQUIRE(report.group_count == 4);
    REQUIRE(report.groups.size() == 4);

    const Cbo07PredictionCalibrationGroup& prefill = report.groups[0];
    CHECK(prefill.phase == ExpertPhase::prefill);
    CHECK(prefill.regime == CboConcurrencyRegime::c1);
    CHECK(prefill.sample_count == 1);
    CHECK(prefill.relative_error_count == 1);
    CHECK(prefill.relative_error_known);
    CHECK(prefill.underprediction_count == 1);
    CHECK(near(prefill.underprediction_ratio, 1.0));
    CHECK(near(prefill.signed_error_ns_mean, -50.0));
    CHECK(near(prefill.abs_error_ns_p50, 50.0));
    CHECK(near(prefill.abs_error_ns_p95, 50.0));
    CHECK(near(prefill.relative_error_p50, 0.5));
    CHECK(near(prefill.relative_error_p95, 0.5));

    const Cbo07PredictionCalibrationGroup& d1 = report.groups[1];
    CHECK(d1.phase == ExpertPhase::decode);
    CHECK(d1.regime == CboConcurrencyRegime::c1);
    CHECK(d1.sample_count == 4);
    CHECK(d1.relative_error_count == 3);
    CHECK(d1.relative_error_known);
    CHECK(d1.underprediction_count == 1);
    CHECK(near(d1.underprediction_ratio, 0.25));
    CHECK(near(d1.signed_error_ns_mean, 15.0));
    CHECK(near(d1.abs_error_ns_p50, 30.0));
    CHECK(near(d1.abs_error_ns_p95, 50.0));
    CHECK(near(d1.relative_error_p50, 0.3));
    CHECK(near(d1.relative_error_p95, 0.3));

    const Cbo07PredictionCalibrationGroup& d2 = report.groups[2];
    CHECK(d2.phase == ExpertPhase::decode);
    CHECK(d2.regime == CboConcurrencyRegime::c2);
    CHECK(d2.sample_count == 20);
    CHECK(d2.relative_error_count == 20);
    CHECK(d2.relative_error_known);
    CHECK(d2.underprediction_count == 0);
    CHECK(near(d2.underprediction_ratio, 0.0));
    CHECK(near(d2.signed_error_ns_mean, 9.5));
    CHECK(near(d2.abs_error_ns_p50, 9.5));
    CHECK(near(d2.abs_error_ns_p95, 18.0));
    CHECK(near(d2.relative_error_p50, 0.095));
    CHECK(near(d2.relative_error_p95, 0.18));

    const Cbo07PredictionCalibrationGroup& v3 = report.groups[3];
    CHECK(v3.phase == ExpertPhase::verify);
    CHECK(v3.regime == CboConcurrencyRegime::c3);
    CHECK(v3.sample_count == 1);
    CHECK(v3.relative_error_count == 0);
    CHECK(!v3.relative_error_known);
    CHECK(v3.underprediction_count == 0);
    CHECK(near(v3.underprediction_ratio, 0.0));
    CHECK(near(v3.signed_error_ns_mean, 0.0));
    CHECK(near(v3.abs_error_ns_p50, 0.0));
    CHECK(near(v3.abs_error_ns_p95, 0.0));
    CHECK(near(v3.relative_error_p50, 0.0));
    CHECK(near(v3.relative_error_p95, 0.0));
}

static void test_even_odd_median_and_nearest_rank_p95() {
    ++g_run;
    Cbo07PredictionCalibrationReport report;
    std::string err;

    // Odd N=3, exact sorted absolute errors 1,2,3 -> median 2, p95 index 2 -> 3.
    std::vector<Cbo07PredictionCalibrationSample> odd = {
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c2, 103.0, 100.0),
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c2, 101.0, 100.0),
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c2, 102.0, 100.0),
    };
    REQUIRE(build_cbo07_prediction_calibration(odd, report, err));
    REQUIRE(report.groups.size() == 1);
    CHECK(near(report.groups[0].abs_error_ns_p50, 2.0));
    CHECK(near(report.groups[0].abs_error_ns_p95, 3.0));
    CHECK(near(report.groups[0].signed_error_ns_mean, 2.0));

    // N=100: exact nearest-rank p95 rank 95 -> sorted index 94, median 49.5.
    std::vector<Cbo07PredictionCalibrationSample> hundred;
    for (int i = 0; i < 100; ++i) {
        hundred.push_back(sample(ExpertPhase::decode, CboConcurrencyRegime::c4,
                                 1000.0 + static_cast<double>(i), 1000.0));
    }
    REQUIRE(build_cbo07_prediction_calibration(hundred, report, err));
    REQUIRE(report.groups.size() == 1);
    CHECK(report.groups[0].sample_count == 100);
    CHECK(near(report.groups[0].abs_error_ns_p50, 49.5));
    CHECK(near(report.groups[0].abs_error_ns_p95, 94.0));
    CHECK(near(report.groups[0].relative_error_p95, 0.094));
}

static void test_zero_observed_relative_unknown() {
    ++g_run;
    std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::decode, CboConcurrencyRegime::c5, 0.0, 0.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c5, 5.0, 0.0),
    };
    Cbo07PredictionCalibrationReport report;
    std::string err;
    REQUIRE(build_cbo07_prediction_calibration(samples, report, err));
    REQUIRE(report.groups.size() == 1);
    const Cbo07PredictionCalibrationGroup& group = report.groups[0];
    CHECK(group.sample_count == 2);
    CHECK(group.relative_error_count == 0);
    CHECK(!group.relative_error_known);
    CHECK(group.underprediction_count == 0);
    CHECK(near(group.signed_error_ns_mean, 2.5));
    CHECK(near(group.abs_error_ns_p50, 2.5));
    CHECK(near(group.abs_error_ns_p95, 5.0));
    CHECK(near(group.relative_error_p50, 0.0));
    CHECK(near(group.relative_error_p95, 0.0));

    const std::string json = render_cbo07_prediction_calibration_json(report);
    REQUIRE(!json.empty());
    CHECK(json.back() == '\n');
    CHECK(json.find("\"relative_error_known\":false") != std::string::npos);
    CHECK(json.find("\"relative_error_p50\":null") != std::string::npos);
    CHECK(json.find("\"relative_error_p95\":null") != std::string::npos);

    Json parsed;
    std::string jerr;
    REQUIRE(parse_json(json.data(), json.size(), parsed, jerr));
    REQUIRE(parsed.is_object());
    const Json* schema = parsed.get("schema");
    REQUIRE(schema != nullptr && schema->is_string());
    CHECK(schema->s == "cbo07-prediction-calibration-v1");
    const Json* root_count = parsed.get("sample_count");
    REQUIRE(root_count != nullptr && root_count->type == Json::Type::Int);
    CHECK(root_count->u == 2);
    const Json* groups = parsed.get("groups");
    REQUIRE(groups != nullptr && groups->is_array());
    REQUIRE(groups->count == 1);
    REQUIRE(!groups->items.empty());
    const Json* g = &groups->items[0];
    const Json* known = g->get("relative_error_known");
    REQUIRE(known != nullptr && known->type == Json::Type::Bool);
    CHECK(!known->b);
    const Json* rel = g->get("relative_error_p50");
    REQUIRE(rel != nullptr);
    CHECK(rel->type == Json::Type::Null);
}

static void test_validation_failures_reset_output() {
    ++g_run;
    Cbo07PredictionCalibrationReport report;
    std::string err;
    const std::vector<Cbo07PredictionCalibrationSample> valid = {
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 10.0, 8.0)};
    REQUIRE(build_cbo07_prediction_calibration(valid, report, err));
    REQUIRE(report.sample_count == 1);

    auto expect_fail = [&](const std::vector<Cbo07PredictionCalibrationSample>& bad) {
        err.clear();
        const bool ok = build_cbo07_prediction_calibration(bad, report, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(report.sample_count == 0);
        CHECK(report.group_count == 0);
        CHECK(report.groups.empty());
    };

    expect_fail({});
    expect_fail({sample(static_cast<ExpertPhase>(99), CboConcurrencyRegime::c1, 1.0, 1.0)});
    expect_fail({sample(ExpertPhase::decode, static_cast<CboConcurrencyRegime>(99), 1.0,
                        1.0)});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1, -1.0, 1.0)});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 1.0, -0.5)});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1,
                        std::numeric_limits<double>::quiet_NaN(), 1.0)});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1,
                        std::numeric_limits<double>::infinity(), 1.0)});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 1.0,
                        std::numeric_limits<double>::quiet_NaN())});
    expect_fail({sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 1e308, 1e-300)});

    // A valid call after failures recovers exactly.
    REQUIRE(build_cbo07_prediction_calibration(valid, report, err));
    CHECK(err.empty());
    CHECK(report.sample_count == 1);
}

static void test_determinism_and_order_independence() {
    ++g_run;
    std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::draft, CboConcurrencyRegime::c8, 40.0, 30.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c6, 100.0, 90.0),
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c7, 12.0, 10.0),
        sample(ExpertPhase::draft, CboConcurrencyRegime::c8, 20.0, 30.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c6, 95.0, 90.0),
    };
    Cbo07PredictionCalibrationReport first;
    Cbo07PredictionCalibrationReport second;
    std::string err;
    REQUIRE(build_cbo07_prediction_calibration(samples, first, err));
    std::reverse(samples.begin(), samples.end());
    REQUIRE(build_cbo07_prediction_calibration(samples, second, err));
    CHECK(render_cbo07_prediction_calibration_json(first) ==
          render_cbo07_prediction_calibration_json(second));
    REQUIRE(first.groups.size() == 3);
    CHECK(first.groups[0].phase == ExpertPhase::prefill);
    CHECK(first.groups[1].phase == ExpertPhase::decode);
    CHECK(first.groups[2].phase == ExpertPhase::draft);
    CHECK(first.groups[2].regime == CboConcurrencyRegime::c8);
    CHECK(render_cbo07_prediction_calibration_json(first) ==
          render_cbo07_prediction_calibration_json(first));
    CHECK(std::string(cbo07_prediction_calibration_schema_version()) ==
          "cbo07-prediction-calibration-v1");
}

int main() {
    test_exact_grouped_statistics_and_order();
    test_even_odd_median_and_nearest_rank_p95();
    test_zero_observed_relative_unknown();
    test_validation_failures_reset_output();
    test_determinism_and_order_independence();
    std::printf("%d groups run, %d failed checks\n", g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
