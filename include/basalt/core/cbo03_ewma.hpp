// include/basalt/core/cbo03_ewma.hpp - pure host-only CBO-03 passive completed-event
// EWMA accumulator with caller-supplied half-life and lazy monotonic-time decay.
//
// Partial CBO-03 CPU-only step (REV12 answer 1: no fixed windows, half-lives,
// thresholds or weights): the caller supplies the mandatory positive half-life in
// nanoseconds and every completed-event observation carries its own monotonic
// timestamp, finite nonnegative duration and explicit positive sample weight. The
// accumulator maintains the decayed effective weight of past samples lazily on
// read/observe and the corresponding weighted mean duration. Reading a snapshot
// never mutates the state and never reads a wall clock; callers inject the monotonic
// uint64_ns time as in the accepted CBO-02/CBO-03 collectors.
//
// Key separation, topology invalidation and sampled CUDA-event hooks stay caller or
// collector responsibilities (CBO-03 SystemStatsCollector / later CBO-08); this
// helper stores one series, never mutates residency, adds no synchronization in a
// hot path, has no hidden defaults and makes no hardware, calibration or TPS claim.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

/// Schema identifier for this passive EWMA accumulator contract.
const char* cbo03_ewma_schema_version();

/// Caller-supplied EWMA decay parameter. No default half-life is stored here.
struct Cbo03EwmaConfig {
    /// §3 time half-life of sample confidence weight; unit ns; source: mandatory
    /// caller replay-fitted/runtime half-life; trigger configure positivity check
    /// and decay factor 2^(-elapsed_ns/half_life_ns); consumer: effective_weight and
    /// effective_weight-weighted mean; test half_life_halves_weight,
    /// config_and_input_validation. Must be > 0; zero is rejected fail-closed.
    uint64_t half_life_ns = 0;
};

/// Immutable read-only snapshot of one passive EWMA series at a monotonic time.
/// All numeric fields are meaningful only when valid is true.
struct Cbo03EwmaSnapshot {
    /// §3 usable-estimate flag; unit bool; source: sample_count > 0 and decayed
    /// effective_weight > 0; trigger snapshot; consumer: CBO-05 confidence/fallback
    /// input with CBO-07 calibration open; test first_sample_and_snapshot,
    /// huge_elapsed_decays_to_unknown.
    bool valid = false;
    /// §3 decayed effective confidence weight of accepted samples; unit unitless
    /// weight sum (pure decay factor, not a probability); source: accumulated
    /// sample_weight lazily decayed by 2^(-elapsed_ns/half_life_ns) to snapshot
    /// time; trigger snapshot; consumer: CBO-05 confidence/fallback input and
    /// weighted mean denominator history; test half_life_halves_weight,
    /// lazy_decay_matches_uninterrupted_observe.
    double effective_weight = 0.0;
    /// §3 effective_weight-weighted mean completed-event duration; unit ns; source:
    /// accepted observe duration_ns and decayed weights; trigger snapshot; consumer:
    /// passive link/kernel cost input (CBO-05 wiring open); test
    /// half_life_halves_weight, lazy_decay_matches_uninterrupted_observe.
    double mean_duration_ns = 0.0;
    /// §3 accepted completed-sample count; unit samples; source: +1 per accepted
    /// observe (survives time decay); trigger observe; consumer: provenance and
    /// thin-data caveat with CBO-07 calibration open; test
    /// first_sample_and_snapshot, huge_elapsed_decays_to_unknown.
    uint64_t sample_count = 0;
    /// §3 monotonic timestamp of the last accepted sample; unit ns since run epoch;
    /// source: accepted observe observed_ns; trigger observe; consumer: staleness
    /// provenance (age policy open); test first_sample_and_snapshot,
    /// first_sample_and_snapshot.
    uint64_t last_observed_ns = 0;
};

/// One series passive EWMA accumulator. Not thread-safe; callers serialize access
/// exactly like the existing SystemStatsCollector.
class Cbo03EwmaAccumulator final {
public:
    Cbo03EwmaAccumulator() = default;

    /// Configure a fresh accumulator with a mandatory positive half-life. An
    /// invalid config fails closed, resets out-only state and leaves any previously
    /// configured state unchanged. Valid configure clears any accumulated samples
    /// and the monotonic clock floor (new series/run) and sets configured=true.
    bool configure(const Cbo03EwmaConfig& config, std::string& err);

    /// Record one completed-event observation at observed_ns. Fails closed without
    /// mutating state on unconfigured accumulator, non-finite/negative duration,
    /// non-finite/non-positive sample_weight, backwards observed_ns (less than the
    /// monotonic floor) or non-finite derived mean/weight. `err` is cleared on
    /// success. Equal timestamps are allowed (zero elapsed).
    bool observe(uint64_t observed_ns, double duration_ns, double sample_weight,
                 std::string& err);

    /// Compute the read-only snapshot at now_ns without mutating the accumulator.
    /// Fails closed with `out` reset to default and non-empty `err` on unconfigured
    /// accumulator, backwards now_ns (less than the monotonic floor) or non-finite
    /// derived weight. With no samples the snapshot is valid=false and zero except
    /// zero counts. If the decayed effective weight underflows to zero the snapshot
    /// is valid=false (unknown, never zero cost) while sample_count and
    /// last_observed_ns stay recorded.
    bool snapshot(uint64_t now_ns, Cbo03EwmaSnapshot& out, std::string& err) const;

    /// Invalidate all accumulated series state on topology/layout/engine change:
    /// clears samples, mean, weight and last sample timestamp while preserving the
    /// configured half-life and the global monotonic clock floor (same run clock).
    void invalidate();

    /// True after a successful configure.
    bool configured() const { return configured_; }

    /// Monotonic clock floor in ns; zero plus have_floor() false before any
    /// accepted observe since configure.
    uint64_t last_seen_ns() const { return last_seen_ns_; }
    bool have_monotonic_floor() const { return have_floor_; }

private:
    bool configured_ = false;
    uint64_t half_life_ns_ = 0;
    bool have_floor_ = false;
    uint64_t last_seen_ns_ = 0;
    bool have_sample_ = false;
    uint64_t last_sample_ns_ = 0;
    uint64_t sample_count_ = 0;
    double weight_ = 0.0;
    double mean_ns_ = 0.0;
};

}  // namespace basalt::core
