// tests/core/cbo07_prediction_calibration_codec_test.cpp - host-only tests for
// the CBO-07 paired predicted/observed sample CSV codec feeding the residual-
// error calibration report.
#include "basalt/core/cbo07_prediction_calibration.hpp"
#include "basalt/core/cbo07_prediction_calibration_codec.hpp"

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

static Cbo07CalibrationSamplesCodecConfig config(size_t max_bytes, size_t max_rows) {
    Cbo07CalibrationSamplesCodecConfig c;
    c.max_bytes = max_bytes;
    c.max_rows = max_rows;
    return c;
}

static std::string valid_row(const std::string& phase, const std::string& regime,
                             const std::string& predicted, const std::string& observed) {
    return std::string(cbo07_prediction_calibration_samples_schema_version()) + "," + phase +
           "," + regime + "," + predicted + "," + observed + "\n";
}

static std::string header() { return "schema,phase,regime,predicted_ns,observed_ns\n"; }

static void test_canonical_roundtrip_and_order() {
    ++g_run;
    std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::draft, CboConcurrencyRegime::c8, 40.0, 30.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c6, 100.0, 90.0),
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c7, 12.0, 10.0),
        sample(ExpertPhase::draft, CboConcurrencyRegime::c8, 20.0, 30.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c6, 95.0, 90.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c6, 95.0, 90.0),
        sample(ExpertPhase::verify, CboConcurrencyRegime::c1, 0.0, 0.0),
        sample(ExpertPhase::verify, CboConcurrencyRegime::c1, 1e-3, 0.5),
        sample(ExpertPhase::verify, CboConcurrencyRegime::c1, 1e300, 1e300),
    };
    const Cbo07CalibrationSamplesCodecConfig caps = config(4096, 64);
    std::string csv;
    std::string err = "stale";
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(samples, caps, csv, err));
    CHECK(err.empty());
    REQUIRE(std::string(cbo07_prediction_calibration_samples_schema_version()) ==
            "cbo07-prediction-calibration-samples-csv-v1");
    // Canonical order: prefill, decode, verify, draft; c1..c8; predicted; observed.
    const std::string expected =
        header() +
        valid_row("prefill", "c7", "12", "10") +
        valid_row("decode", "c6", "95", "90") +
        valid_row("decode", "c6", "95", "90") +
        valid_row("decode", "c6", "100", "90") +
        valid_row("verify", "c1", "0", "0") +
        valid_row("verify", "c1", "0.001", "0.5") +
        valid_row("verify", "c1", "1e+300", "1e+300") +
        valid_row("draft", "c8", "20", "30") +
        valid_row("draft", "c8", "40", "30");
    CHECK(csv == expected);
    std::string csv_again;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(samples, caps, csv_again, err));
    CHECK(csv_again == csv);

    std::vector<Cbo07PredictionCalibrationSample> imported;
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(csv, caps, imported, err));
    CHECK(err.empty());
    REQUIRE(imported.size() == samples.size());
    std::string reexported;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(imported, caps, reexported, err));
    CHECK(reexported == csv);

    // Empty samples roundtrip header-only; import->export is byte identical.
    std::vector<Cbo07PredictionCalibrationSample> empty;
    std::string header_only;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(empty, caps, header_only, err));
    CHECK(header_only == header());
    std::vector<Cbo07PredictionCalibrationSample> imported_empty;
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(header_only, caps, imported_empty,
                                                           err));
    CHECK(imported_empty.empty());
    std::string reexported_empty;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(imported_empty, caps,
                                                            reexported_empty, err));
    CHECK(reexported_empty == header_only);
}

static bool import_rejects(const std::string& text,
                           const Cbo07CalibrationSamplesCodecConfig& caps) {
    std::vector<Cbo07PredictionCalibrationSample> out = {sample(ExpertPhase::decode,
                                                               CboConcurrencyRegime::c1, 1.0,
                                                               1.0)};
    std::string err = "stale";
    const bool ok = import_cbo07_prediction_calibration_samples_csv(text, caps, out, err);
    if (ok) return false;
    return out.empty() && !err.empty();
}

static bool export_rejects(const Cbo07PredictionCalibrationSample& bad) {
    std::vector<Cbo07PredictionCalibrationSample> samples = {bad};
    std::string out = "stale";
    std::string err;
    const bool ok = export_cbo07_prediction_calibration_samples_csv(
        samples, config(1024, 8), out, err);
    if (ok) return false;
    return out.empty() && !err.empty();
}

static void test_structure_schema_and_validation() {
    ++g_run;
    const Cbo07CalibrationSamplesCodecConfig caps = config(4096, 64);
    const std::string row = valid_row("decode", "c1", "10", "20");

    // Valid minimal document sanity for the mutation baseline.
    std::vector<Cbo07PredictionCalibrationSample> ok_out;
    std::string err;
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(header() + row, caps, ok_out, err));
    REQUIRE(ok_out.size() == 1);

    CHECK(import_rejects("", caps));
    // Header-only document is valid and yields zero samples.
    std::vector<Cbo07PredictionCalibrationSample> header_only_out;
    CHECK(import_cbo07_prediction_calibration_samples_csv(header(), caps, header_only_out, err));
    CHECK(header_only_out.empty());
    CHECK(import_rejects(header() + row.substr(0, row.size() - 1), caps));  // no final newline
    CHECK(import_rejects(header() + std::string(row).replace(row.size() - 1, 1, "\r\n"), caps));
    std::string with_nul = header() + row;
    with_nul[with_nul.size() - 1] = '\0';
    CHECK(import_rejects(with_nul, caps));
    CHECK(import_rejects(header() + "\n" + row, caps));  // blank line
    CHECK(import_rejects("bad-header\n" + row, caps));
    CHECK(import_rejects("schema,phase,regime,predicted_ns\n" + row, caps));
    CHECK(import_rejects("schema,phase,regime,predicted_ns,observed_ns,extra\n" + row, caps));
    CHECK(import_rejects(header() + "s,decode,c1,10,20\n", caps));  // bad schema token
    CHECK(import_rejects(header() + std::string(cbo07_prediction_calibration_samples_schema_version()) +
                             ",decode,,10,20\n",
                         caps));  // empty field
    CHECK(import_rejects(header() + std::string(cbo07_prediction_calibration_samples_schema_version()) +
                             ",bogus,c1,10,20\n",
                         caps));
    CHECK(import_rejects(header() + std::string(cbo07_prediction_calibration_samples_schema_version()) +
                             ",decode,c9,10,20\n",
                         caps));
    const char* bad_doubles[] = {"-0", "+1", "01", "1.0", "1.00", ".5", "1e0",
                                 "nan", "inf", "-1", "1e400", "0x10"};
    for (const char* bad : bad_doubles) {
        CHECK(import_rejects(header() + "cbo07-prediction-calibration-samples-csv-v1,"
                                        "decode,c1," +
                                    std::string(bad) + ",20\n",
                              caps));
        CHECK(import_rejects(header() + "cbo07-prediction-calibration-samples-csv-v1,"
                                        "decode,c1,10," +
                                    std::string(bad) + "\n",
                              caps));
    }
    // Out-of-canonical-order rows are rejected on import.
    const std::string ordered = header() + valid_row("decode", "c1", "10", "20") +
                                valid_row("prefill", "c1", "5", "5");
    CHECK(import_rejects(ordered, caps));  // prefill after decode
    const std::string ordered2 = header() + valid_row("decode", "c1", "20", "20") +
                                 valid_row("decode", "c1", "10", "20");
    CHECK(import_rejects(ordered2, caps));  // predicted decreasing
    const std::string ordered3 = header() + valid_row("decode", "c2", "10", "20") +
                                 valid_row("decode", "c1", "10", "20");
    CHECK(import_rejects(ordered3, caps));  // c1 after c2
    const std::string ordered4 = header() + valid_row("decode", "c1", "10", "21") +
                                 valid_row("decode", "c1", "10", "20");
    CHECK(import_rejects(ordered4, caps));  // observed decreasing

    // Export validation failures.
    CHECK(export_rejects(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, -1.0, 1.0)));
    CHECK(export_rejects(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 1.0,
                                std::numeric_limits<double>::quiet_NaN())));
    CHECK(export_rejects(sample(ExpertPhase::decode, CboConcurrencyRegime::c1,
                                std::numeric_limits<double>::infinity(), 1.0)));
    CHECK(export_rejects(sample(ExpertPhase::decode, CboConcurrencyRegime::c1, -0.0, 1.0)));
    CHECK(export_rejects(sample(static_cast<ExpertPhase>(9), CboConcurrencyRegime::c1, 1.0,
                                1.0)));
    CHECK(export_rejects(sample(ExpertPhase::decode, static_cast<CboConcurrencyRegime>(9), 1.0,
                                1.0)));

    // Success clears a previously set err.
    std::string stale_err = "stale";
    std::string out;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(
        {sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 1.0, 2.0)}, caps, out, stale_err));
    CHECK(stale_err.empty());
}

static void test_caps_and_failure_reset() {
    ++g_run;
    const std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 10.0, 20.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c2, 30.0, 40.0),
    };
    std::string out;
    std::string err;

    // Invalid config values fail closed.
    CHECK(!export_cbo07_prediction_calibration_samples_csv(samples, config(0, 4), out, err));
    CHECK(out.empty() && !err.empty());
    CHECK(!export_cbo07_prediction_calibration_samples_csv(samples, config(1024, 0), out, err));
    std::vector<Cbo07PredictionCalibrationSample> imported;
    CHECK(!import_cbo07_prediction_calibration_samples_csv(header(), config(1024, 0), imported,
                                                           err));

    // Row cap boundary on export and import.
    std::string exact_rows;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(samples, config(4096, 2),
                                                            exact_rows, err));
    CHECK(!export_cbo07_prediction_calibration_samples_csv(samples, config(4096, 1), out, err));
    CHECK(out.empty() && !err.empty());
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(exact_rows, config(4096, 2),
                                                            imported, err));
    CHECK(imported.size() == 2);
    CHECK(!import_cbo07_prediction_calibration_samples_csv(exact_rows, config(4096, 1),
                                                           imported, err));
    CHECK(imported.empty() && !err.empty());

    // Byte cap boundary on export and import (exact size accepted, one less fails).
    const size_t exact_bytes = exact_rows.size();
    std::string at_limit;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(samples, config(exact_bytes, 2),
                                                            at_limit, err));
    CHECK(at_limit == exact_rows);
    CHECK(!export_cbo07_prediction_calibration_samples_csv(samples, config(exact_bytes - 1, 2),
                                                           out, err));
    CHECK(out.empty() && !err.empty());
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(exact_rows, config(exact_bytes, 2),
                                                            imported, err));
    CHECK(!import_cbo07_prediction_calibration_samples_csv(exact_rows,
                                                           config(exact_bytes - 1, 2), imported,
                                                           err));
    CHECK(imported.empty() && !err.empty());
}

static void test_report_join_determinism() {
    ++g_run;
    std::vector<Cbo07PredictionCalibrationSample> samples = {
        sample(ExpertPhase::verify, CboConcurrencyRegime::c3, 0.0, 0.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 130.0, 100.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 50.0, 0.0),
        sample(ExpertPhase::prefill, CboConcurrencyRegime::c1, 50.0, 100.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 110.0, 100.0),
        sample(ExpertPhase::decode, CboConcurrencyRegime::c1, 70.0, 100.0),
    };
    const Cbo07CalibrationSamplesCodecConfig caps = config(4096, 64);
    std::string csv;
    std::string err;
    REQUIRE(export_cbo07_prediction_calibration_samples_csv(samples, caps, csv, err));
    std::vector<Cbo07PredictionCalibrationSample> imported;
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(csv, caps, imported, err));

    Cbo07PredictionCalibrationReport direct_report;
    Cbo07PredictionCalibrationReport imported_report;
    REQUIRE(build_cbo07_prediction_calibration(samples, direct_report, err));
    REQUIRE(build_cbo07_prediction_calibration(imported, imported_report, err));
    const std::string direct_json = render_cbo07_prediction_calibration_json(direct_report);
    const std::string imported_json = render_cbo07_prediction_calibration_json(imported_report);
    CHECK(direct_json == imported_json);
    CHECK(imported_json == render_cbo07_prediction_calibration_json(imported_report));
    REQUIRE(direct_report.sample_count == 6);

    // Header-only CSV yields zero samples and the calibration builder fails closed.
    std::vector<Cbo07PredictionCalibrationSample> empty;
    REQUIRE(import_cbo07_prediction_calibration_samples_csv(header(), caps, empty, err));
    Cbo07PredictionCalibrationReport empty_report;
    std::string build_err;
    CHECK(!build_cbo07_prediction_calibration(empty, empty_report, build_err));
    CHECK(!build_err.empty());
}

int main() {
    test_canonical_roundtrip_and_order();
    test_structure_schema_and_validation();
    test_caps_and_failure_reset();
    test_report_join_determinism();
    std::printf("%d groups run, %d failed checks\n", g_run, g_fail);
    return g_fail == 0 ? 0 : 1;
}
