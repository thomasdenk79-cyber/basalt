// tests/core/cbo03_ewma_test.cpp - exact host-only checks for CBO-03 passive EWMA.
#include "basalt/core/cbo03_ewma.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                       \
        }                                                                   \
    } while (0)
#define REQUIRE(c)                                                          \
    do {                                                                    \
        const bool require_ok = static_cast<bool>(c);                       \
        if (!require_ok) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                       \
            return;                                                         \
        }                                                                   \
    } while (0)

static bool close_rel(double got, double want, double rel = 1e-9) {
    const double scale = std::abs(want) > 1.0 ? std::abs(want) : 1.0;
    return std::abs(got - want) <= rel * scale;
}

static Cbo03EwmaAccumulator make_acc(uint64_t half_life_ns) {
    Cbo03EwmaAccumulator acc;
    Cbo03EwmaConfig cfg;
    cfg.half_life_ns = half_life_ns;
    std::string err;
    CHECK(acc.configure(cfg, err));
    CHECK(err.empty());
    return acc;
}

static void config_and_input_validation() {
    Cbo03EwmaAccumulator acc;
    std::string err = "sentinel";
    Cbo03EwmaSnapshot snap;
    snap.valid = true;
    snap.sample_count = 99;
    CHECK(!acc.configure(Cbo03EwmaConfig{}, err));
    CHECK(!err.empty());
    CHECK(!acc.configured());
    CHECK(!acc.observe(10, 5.0, 1.0, err));
    CHECK(!err.empty());
    CHECK(!acc.snapshot(10, snap, err));
    CHECK(!err.empty());
    CHECK(!snap.valid && snap.sample_count == 0 && snap.effective_weight == 0.0 &&
          snap.mean_duration_ns == 0.0 && snap.last_observed_ns == 0);

    Cbo03EwmaAccumulator good = make_acc(100);
    REQUIRE(good.observe(100, 20.0, 2.0, err));
    CHECK(err.empty());
    // Invalid reconfigure fails closed without touching previous state.
    CHECK(!good.configure(Cbo03EwmaConfig{}, err));
    CHECK(!err.empty());
    REQUIRE(good.snapshot(100, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.mean_duration_ns, 20.0));
    CHECK(close_rel(snap.effective_weight, 2.0));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double before_mean = snap.mean_duration_ns;
    const double before_weight = snap.effective_weight;
    CHECK(!good.observe(101, -1.0, 1.0, err));
    CHECK(!err.empty());
    CHECK(!good.observe(101, nan, 1.0, err));
    CHECK(!good.observe(101, inf, 1.0, err));
    CHECK(!good.observe(101, 1.0, 0.0, err));
    CHECK(!good.observe(101, 1.0, -2.0, err));
    CHECK(!good.observe(101, 1.0, nan, err));
    CHECK(!good.observe(101, 1.0, inf, err));
    REQUIRE(good.snapshot(101, snap, err));
    CHECK(snap.sample_count == 1);
    CHECK(close_rel(snap.mean_duration_ns, before_mean));
    CHECK(close_rel(snap.effective_weight, before_weight * std::exp2(-1.0 / 100.0)));
}

static void first_sample_and_snapshot() {
    Cbo03EwmaAccumulator acc = make_acc(1000);
    std::string err;
    Cbo03EwmaSnapshot snap;
    // No samples: valid=false, zero values even at arbitrary time.
    REQUIRE(acc.snapshot(5000, snap, err));
    CHECK(err.empty());
    CHECK(!snap.valid);
    CHECK(snap.sample_count == 0);
    CHECK(snap.effective_weight == 0.0);
    CHECK(snap.mean_duration_ns == 0.0);
    CHECK(snap.last_observed_ns == 0);
    CHECK(!acc.have_monotonic_floor());

    REQUIRE(acc.observe(250, 12.5, 4.0, err));
    CHECK(err.empty());
    CHECK(acc.have_monotonic_floor() && acc.last_seen_ns() == 250);
    REQUIRE(acc.snapshot(250, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(snap.last_observed_ns == 250);
    CHECK(close_rel(snap.mean_duration_ns, 12.5));
    CHECK(close_rel(snap.effective_weight, 4.0));
    // Snapshot is read-only and never advances the stored floor.
    REQUIRE(acc.snapshot(900, snap, err));
    CHECK(close_rel(snap.effective_weight, 4.0 * std::exp2(-650.0 / 1000.0)));
    CHECK(acc.last_seen_ns() == 250);
    // Zero duration is a valid measured sample, not unknown.
    Cbo03EwmaAccumulator zero = make_acc(100);
    REQUIRE(zero.observe(0, 0.0, 1.0, err));
    REQUIRE(zero.snapshot(0, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(snap.mean_duration_ns == 0.0 && snap.effective_weight == 1.0);
}

static void half_life_halves_weight() {
    Cbo03EwmaAccumulator acc = make_acc(1000);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(acc.observe(100, 100.0, 8.0, err));
    // Exact half-life: weight 8 -> 4, mean unchanged.
    REQUIRE(acc.snapshot(1100, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.effective_weight, 4.0));
    CHECK(close_rel(snap.mean_duration_ns, 100.0));
    // Two half-lives: weight 8 -> 2.
    REQUIRE(acc.snapshot(2100, snap, err));
    CHECK(close_rel(snap.effective_weight, 2.0));
    // New sample of 200 ns with weight 4 at t=1100: decayed old weight 4,
    // total weight 8, mean (4*100 + 4*200)/8 = 150 exactly.
    REQUIRE(acc.observe(1100, 200.0, 4.0, err));
    REQUIRE(acc.snapshot(1100, snap, err));
    CHECK(snap.sample_count == 2);
    CHECK(close_rel(snap.effective_weight, 8.0));
    CHECK(close_rel(snap.mean_duration_ns, 150.0));
    // One more half-life after the second sample: weight 8 -> 4, mean same.
    REQUIRE(acc.snapshot(2100, snap, err));
    CHECK(close_rel(snap.effective_weight, 4.0));
    CHECK(close_rel(snap.mean_duration_ns, 150.0));
}

static void lazy_decay_matches_uninterrupted_observe() {
    // Snapshot reads must not change later observe results.
    Cbo03EwmaAccumulator with_reads = make_acc(100);
    Cbo03EwmaAccumulator without_reads = make_acc(100);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(with_reads.observe(0, 10.0, 4.0, err));
    REQUIRE(without_reads.observe(0, 10.0, 4.0, err));
    REQUIRE(with_reads.snapshot(50, snap, err));
    CHECK(close_rel(snap.effective_weight, 4.0 * std::exp2(-0.5)));
    REQUIRE(with_reads.snapshot(70, snap, err));
    REQUIRE(with_reads.observe(80, 20.0, 2.0, err));
    REQUIRE(without_reads.observe(80, 20.0, 2.0, err));
    Cbo03EwmaSnapshot a;
    Cbo03EwmaSnapshot b;
    REQUIRE(with_reads.snapshot(80, a, err));
    REQUIRE(without_reads.snapshot(80, b, err));
    CHECK(a.sample_count == b.sample_count);
    CHECK(close_rel(a.effective_weight, b.effective_weight));
    CHECK(close_rel(a.mean_duration_ns, b.mean_duration_ns));
    // Equal timestamp zero elapsed does not decay: (4*10 + 4*10)/8 = 10.
    Cbo03EwmaAccumulator same = make_acc(100);
    REQUIRE(same.observe(5, 10.0, 4.0, err));
    REQUIRE(same.observe(5, 10.0, 4.0, err));
    REQUIRE(same.snapshot(5, snap, err));
    CHECK(snap.sample_count == 2);
    CHECK(close_rel(snap.effective_weight, 8.0));
    CHECK(close_rel(snap.mean_duration_ns, 10.0));
}

static void backwards_clock_rejected_without_mutation() {
    Cbo03EwmaAccumulator acc = make_acc(100);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(acc.observe(100, 10.0, 2.0, err));
    REQUIRE(acc.observe(150, 20.0, 2.0, err));
    REQUIRE(acc.snapshot(150, snap, err));
    const double w = snap.effective_weight;
    const double m = snap.mean_duration_ns;
    CHECK(!acc.observe(149, 99.0, 5.0, err));
    CHECK(!err.empty());
    CHECK(acc.last_seen_ns() == 150);
    REQUIRE(acc.snapshot(150, snap, err));
    CHECK(snap.sample_count == 2);
    CHECK(close_rel(snap.effective_weight, w));
    CHECK(close_rel(snap.mean_duration_ns, m));
    CHECK(!acc.snapshot(149, snap, err));
    CHECK(!err.empty());
    CHECK(!snap.valid && snap.sample_count == 0 && snap.effective_weight == 0.0);
    // Snapshot failure does not advance floor, and valid later snapshot works.
    REQUIRE(acc.snapshot(150, snap, err));
    CHECK(snap.valid);
    // A snapshot between accepted samples does not lower/raise the floor.
    REQUIRE(acc.snapshot(1000, snap, err));
    CHECK(acc.last_seen_ns() == 150);
    REQUIRE(acc.observe(151, 1.0, 1.0, err));
    REQUIRE(acc.snapshot(151, snap, err));
    CHECK(snap.sample_count == 3);
}

static void huge_elapsed_decays_to_unknown() {
    Cbo03EwmaAccumulator acc = make_acc(10);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(acc.observe(0, 25.0, 8.0, err));
    REQUIRE(acc.snapshot(std::numeric_limits<uint64_t>::max(), snap, err));
    CHECK(!snap.valid);
    CHECK(snap.sample_count == 1);
    CHECK(snap.last_observed_ns == 0);
    CHECK(snap.effective_weight == 0.0);
    CHECK(snap.mean_duration_ns == 0.0);
    // Next observe after the huge gap sees decayed old weight 0 -> new sample only.
    REQUIRE(acc.observe(1000000, 7.0, 1.0, err));
    REQUIRE(acc.snapshot(1000000, snap, err));
    CHECK(snap.valid && snap.sample_count == 2);
    CHECK(close_rel(snap.effective_weight, 1.0));
    CHECK(close_rel(snap.mean_duration_ns, 7.0));
}

static void nonfinite_derived_value_fails_closed() {
    const double max = std::numeric_limits<double>::max();
    Cbo03EwmaAccumulator acc = make_acc(1000);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(acc.observe(0, 1.0, max, err));
    // Adding a second large weight overflows weight -> reject without mutation.
    CHECK(!acc.observe(0, 2.0, max, err));
    CHECK(!err.empty());
    REQUIRE(acc.snapshot(0, snap, err));
    CHECK(snap.sample_count == 1);
    CHECK(snap.valid);
    CHECK(close_rel(snap.effective_weight, max));
    CHECK(close_rel(snap.mean_duration_ns, 1.0));
    // Weighted sum overflow while total weight stays finite -> reject and keep
    // the previous sample state.
    Cbo03EwmaAccumulator big = make_acc(1000);
    REQUIRE(big.observe(0, max, max, err));
    CHECK(!big.observe(0, 1.0, 1e-300, err));
    CHECK(!err.empty());
    REQUIRE(big.snapshot(0, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.mean_duration_ns, max));
}

static void invalidate_resets_series_keeps_clock_floor() {
    Cbo03EwmaAccumulator acc = make_acc(100);
    std::string err;
    Cbo03EwmaSnapshot snap;
    REQUIRE(acc.observe(50, 10.0, 2.0, err));
    acc.invalidate();
    CHECK(acc.configured());
    CHECK(acc.have_monotonic_floor());
    CHECK(acc.last_seen_ns() == 50);
    REQUIRE(acc.snapshot(50, snap, err));
    CHECK(!snap.valid && snap.sample_count == 0 && snap.effective_weight == 0.0);
    REQUIRE(acc.snapshot(500, snap, err));
    CHECK(!snap.valid);
    // Same run monotonic floor still rejects backwards samples.
    CHECK(!acc.observe(49, 1.0, 1.0, err));
    REQUIRE(acc.observe(50, 30.0, 4.0, err));
    REQUIRE(acc.snapshot(50, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.mean_duration_ns, 30.0));
    CHECK(close_rel(snap.effective_weight, 4.0));
    // Valid configure starts a new series and clears the monotonic floor.
    REQUIRE(acc.configure(Cbo03EwmaConfig{100}, err));
    CHECK(!acc.have_monotonic_floor());
    REQUIRE(acc.observe(1, 5.0, 1.0, err));
    REQUIRE(acc.snapshot(1, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.mean_duration_ns, 5.0));
}

static void schema_version_and_contract() {
    CHECK(std::string(cbo03_ewma_schema_version()) == "cbo03-passive-ewma-v1");
    // The public configuration has only the caller half-life; no hidden windows
    // or defaults exist. Verify field access and const snapshot behavior.
    const Cbo03EwmaConfig cfg{250};
    CHECK(cfg.half_life_ns == 250);
    Cbo03EwmaAccumulator acc;
    std::string err;
    REQUIRE(acc.configure(cfg, err));
    REQUIRE(acc.observe(10, 100.0, 1.0, err));
    const Cbo03EwmaAccumulator& view = acc;
    Cbo03EwmaSnapshot snap;
    REQUIRE(view.snapshot(10, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.effective_weight, 1.0));
    REQUIRE(view.snapshot(260, snap, err));
    CHECK(snap.valid && snap.sample_count == 1);
    CHECK(close_rel(snap.effective_weight, 0.5));
}

static void run(const char* name, void (*test)()) {
    ++g_run;
    const int before = g_fail;
    test();
    if (g_fail == before) {
        ++g_passed;
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s\n", name);
    }
}

int main() {
    run("config_and_input_validation", config_and_input_validation);
    run("first_sample_and_snapshot", first_sample_and_snapshot);
    run("half_life_halves_weight", half_life_halves_weight);
    run("lazy_decay_matches_uninterrupted_observe",
        lazy_decay_matches_uninterrupted_observe);
    run("backwards_clock_rejected_without_mutation",
        backwards_clock_rejected_without_mutation);
    run("huge_elapsed_decays_to_unknown", huge_elapsed_decays_to_unknown);
    run("nonfinite_derived_value_fails_closed", nonfinite_derived_value_fails_closed);
    run("invalidate_resets_series_keeps_clock_floor",
        invalidate_resets_series_keeps_clock_floor);
    run("schema_version_and_contract", schema_version_and_contract);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
