// include/basalt/core/expert_stats.hpp - host-only, minimal expert demand statistics.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <vector>

namespace basalt::core {

/// Routing phases are independent keys; no phase is merged into another.
enum class ExpertPhase : uint8_t { prefill, decode, verify, draft };

/// Replay-fitted half-lives. There are deliberately no defaults: every value is
/// supplied by the caller. Without replay calibration the existing placement
/// strategy remains active; this collector does not change placement.
struct ExpertHeatConfig {
    /// §4 fast time-decayed demand input; unit ns; source: mandatory caller constructor heat value; trigger: observed-round clock delta; benefit: open until replay CBO-07. test time_decay_is_lazy, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap.
    uint64_t time_fast_half_life_ns;
    /// §4 slow time-decayed demand input; unit ns; source: mandatory caller constructor heat value; trigger: observed-round clock delta; benefit: open until replay CBO-07. test time_decay_is_lazy, pause_idle_gap_decays_time_not_round_gap.
    uint64_t time_slow_half_life_ns;
    /// §4 fast round-decayed demand input; unit observed rounds; source: mandatory caller constructor heat value; trigger: shared round delta; benefit: open until replay CBO-07. test round_decay_without_clock, pause_idle_gap_decays_time_not_round_gap.
    uint64_t round_fast_half_life;
    /// §4 slow round-decayed demand input; unit observed rounds; source: mandatory caller constructor heat value; trigger: shared round delta; benefit: open until replay CBO-07. test round_decay_without_clock, pause_idle_gap_decays_time_not_round_gap.
    uint64_t round_slow_half_life;
};

/// Monotonic nanoseconds since the run epoch. An empty callback disables the
/// optional elapsed_ns and time decay; round decay remains available.
using MonotonicClock = std::function<uint64_t()>;

/// Read-only reference to the existing expert catalog/allocator. It is called
/// at snapshot time; no allocation or residency state is copied into the collector.
/// The callback must not re-enter this collector.
using ExpertAllocBytes = std::function<uint64_t(uint32_t layer, uint32_t expert)>;

/// One expert row, keyed only by (layer_id, expert_id, phase).
/// No router scores/weights/rank histograms/moments, fixed windows, per-expert
/// transfer/kernel times or residency copies are part of this schema.
struct ExpertStats {
    /// §4 join key to the existing catalog/execution context; unit layer ID; source: caller route/observe layer argument; trigger: first accepted observation; benefit: keying, replay benefit open CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys.
    uint32_t layer_id = 0;
    /// §4 join key to the existing expert catalog; unit expert ID; source: caller route/feedback expert argument; trigger: first accepted observation; benefit: keying, replay benefit open CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys.
    uint32_t expert_id = 0;
    /// §4 separate prefill/decode/verify/draft cost context; unit phase ID; source: caller route/feedback/observe phase argument; trigger: first accepted observation; benefit: phase separation, replay open CBO-07. test feedback_and_phase_keys.
    ExpertPhase phase = ExpertPhase::decode;

    /// §4 kernel-work estimate from differences and expected routed demand; unit rows; source: accepted record_route rows argument; trigger: +rows on every accepted record_route call; benefit: open until replay CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys, time_decay_is_lazy, counter_saturation, snapshot_is_immutable, empty_history_has_zero_confidence, overhead_microbenchmark.
    uint64_t selected_rows_total = 0;
    /// §4 reuse/transfer need and distinct-demand estimate; unit rounds; source: derived first-route presence per observed round; trigger: +1 only on the first route of this expert in an observed round; benefit: open until replay CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys, counter_saturation, overhead_microbenchmark.
    uint64_t selected_rounds_total = 0;
    /// §4 compute-lane cost and emitted-token denominator; unit rows; source: accepted record_feedback compute_rows argument; trigger: +compute_rows on every accepted record_feedback call (zero is a sample); benefit: open until replay CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys, counter_saturation, overhead_microbenchmark.
    uint64_t compute_rows_total = 0;
    /// §4 recency and replay distance; unit round number (0 = never routed); source: current observed round on accepted route; trigger: actual route with rows > 0, not feedback alone; benefit: open until replay CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys.
    uint64_t last_used_round = 0;

    /// §4 fast time-decayed demand input to r_e; unit decayed rows; source: rows added on accepted route and time-decayed in place; trigger: +rows on route, lazy decay on record/snapshot using observed-round time; benefit: open until replay CBO-07 (no calibrated benefit claimed). test time_decay_is_lazy, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap, counter_saturation.
    double heat_time_fast = 0;
    /// §4 slow time-decayed demand input to r_e; unit decayed rows; source: rows added on accepted route and time-decayed in place; trigger: +rows on route, lazy decay on record/snapshot using observed-round time; benefit: open until replay CBO-07 (no calibrated benefit claimed). test time_decay_is_lazy, pause_idle_gap_decays_time_not_round_gap, counter_saturation.
    double heat_time_slow = 0;
    /// §4 fast round-decayed demand input to r_e; unit decayed rows; source: rows added on accepted route and round-decayed in place; trigger: +rows on route, lazy decay by shared observed-round delta; benefit: open until replay CBO-07 (no calibrated benefit claimed). test time_decay_is_lazy, round_decay_without_clock, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap, counter_saturation.
    double heat_rounds_fast = 0;
    /// §4 slow round-decayed demand input to r_e; unit decayed rows; source: rows added on accepted route and round-decayed in place; trigger: +rows on route, lazy decay by shared observed-round delta; benefit: open until replay CBO-07 (no calibrated benefit claimed). test time_decay_is_lazy, round_decay_without_clock, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap, counter_saturation.
    double heat_rounds_slow = 0;

    /// §4 bytes/BW, migration, eviction and capacity check; unit bytes; source: existing ExpertAllocBytes catalog callback; trigger: callback once per snapshot row; benefit: open until replay CBO-07; this is a reference, not a second residency map. test alloc_bytes_are_catalog_reference, snapshot_is_immutable.
    uint64_t alloc_bytes = 0;
    /// §4 confidence input; unit observations; source: +1 per accepted route/feedback call; trigger: +1 per accepted route/feedback call; benefit: open until replay CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys, counter_saturation, empty_history_has_zero_confidence.
    uint64_t sample_count = 0;
    /// §4 conservative fallback input; unit ratio in [0,1]; source: derived at snapshot from sample_count and round age; trigger: derived at snapshot from sample_count and round age; benefit: open until replay CBO-07, not used for placement. test counter_saturation, empty_history_has_zero_confidence.
    double confidence = 0;
};

/// Shared layer/phase round state. It exists even when no expert was selected.
struct ExpertRoundStats {
    /// §4 key for the shared round denominator; unit layer ID; source: caller observe_round/route layer argument; trigger: observe_round; benefit: keying, replay benefit open CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys.
    uint32_t layer_id = 0;
    /// §4 phase-specific round denominator; unit phase ID; source: caller observe_round/route phase argument; trigger: observe_round; benefit: phase separation, replay benefit open CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys.
    ExpertPhase phase = ExpertPhase::decode;
    /// §4 presence denominator and round-ageing input; unit observed rounds; source: shared per-layer/phase observed round counter; trigger: +1 once per observe_round, including rounds without an expert; benefit: open until replay CBO-07. The value is also the current round number. test route_presence_and_shared_rounds, feedback_and_phase_keys, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap.
    uint64_t round_id = 0;
    /// §4 active-time/adaptation-lag input; unit monotonic ns since run epoch; source: injected monotonic clock sampled once per observed round; trigger: clock read once per accepted observe_round, only when a clock is injected; benefit: open until replay CBO-07. nullopt means unknown, not measured zero. test time_decay_is_lazy, round_decay_without_clock, monotonic_clock_is_sampled_once, pause_idle_gap_decays_time_not_round_gap.
    std::optional<uint64_t> elapsed_ns;
};

/// Immutable copy of all collector state. The const vectors prevent mutation
/// through a snapshot; copies own their vectors and remain valid after later updates/reset.
struct StatsSnapshot {
    /// Snapshot metadata, not a §4 cost input; unit generation; source: collector snapshot generation counter; trigger: every snapshot; benefit: identifies the immutable read generation. test snapshot_is_immutable.
    const uint64_t generation;
    /// Snapshot metadata, not a §4 cost input; unit reset epoch; source: collector reset epoch counter; trigger: reset; benefit: separates runs/epochs and prevents mixing incompatible history. test snapshot_is_immutable.
    const uint64_t epoch;
    /// Diagnostic warning count, not an expert statistic; unit saturated/dropped events; source: collector saturation/capacity overflow counter; trigger: counter overflow or capacity rejection; benefit: overflow visibility, not cost input. test counter_saturation, capacity_is_bounded.
    const uint64_t overflow_count;
    /// Immutable expert rows; unit ExpertStats rows; source: immutable copy of collector entries at snapshot; trigger: every snapshot; consumer: §4 readers join them to existing catalog/execution state; benefit remains open until CBO-07. test route_presence_and_shared_rounds, snapshot_is_immutable, empty_history_has_zero_confidence, alloc_bytes_are_catalog_reference, capacity_is_bounded, overhead_microbenchmark.
    const std::vector<ExpertStats> experts;
    /// Immutable shared round rows; unit ExpertRoundStats rows; source: immutable copy of collector round states at snapshot; trigger: every snapshot; consumer: §4 denominator/time context readers; benefit remains open until CBO-07. test route_presence_and_shared_rounds, feedback_and_phase_keys, snapshot_is_immutable, empty_history_has_zero_confidence, capacity_is_bounded, overhead_microbenchmark.
    const std::vector<ExpertRoundStats> rounds;

    StatsSnapshot(uint64_t generation_, uint64_t epoch_, uint64_t overflow_count_,
                  std::vector<ExpertStats> experts_, std::vector<ExpertRoundStats> rounds_);
};

/// Single-owner collector with a mutex for synthetic/multi-thread tests.
///
/// Call observe_round exactly once for every executed routing round of a
/// (layer, phase), including rounds without a selected expert. record_route and
/// record_feedback use the current round and implicitly observe a first round if
/// none exists. They never infer a new round from a second route call.
///
/// Heat decay is lazy: record/snapshot applies the delta from the last decay to
/// the latest observed round. The clock is read only in observe_round, once per
/// round; there is no per-expert clock or per-expert elapsed_ns field. Round-only
/// users may pass an empty MonotonicClock. All half-lives are mandatory caller
/// parameters; no calibration means no placement change and legacy stays active.
///
/// Residency is not duplicated. A future read-only adapter may join these rows
/// by (layer, expert, phase) to the existing ExpertTier/PeerExperts/ExpertCache
/// owner; only that owner may mutate allocation, events or refcounts. No such
/// adapter or runtime hook is implemented here.
class ExpertStatsCollector final {
public:
    /// All half-lives must be nonzero; capacity bounds expert rows and round rows
    /// separately. The clock may be empty; the allocator callback is required.
    ExpertStatsCollector(ExpertHeatConfig heat, ExpertAllocBytes alloc_bytes,
                         MonotonicClock clock, size_t capacity);

    /// Observe one executed round. Returns false if the round-row capacity is
    /// exhausted or the round counter saturates; no expert is required.
    bool observe_round(uint32_t layer, ExpertPhase phase);
    /// Add assigned rows and at most one presence for the current round.
    /// rows == 0 is ignored. Returns false for invalid input/capacity exhaustion.
    bool record_route(uint32_t layer, uint32_t expert, uint64_t rows = 1,
                      ExpertPhase phase = ExpertPhase::decode);
    /// Add computed rows and one sample; zero compute_rows is a valid measurement.
    bool record_feedback(uint32_t layer, uint32_t expert, uint64_t compute_rows = 1,
                         ExpertPhase phase = ExpertPhase::decode);

    /// Decay lazily to the latest observed round and return an immutable copy.
    StatsSnapshot snapshot();
    /// Start a new stats epoch and discard all collected rows.
    void reset();
    /// Object plus reserved vector storage; excludes snapshots, catalog and
    /// possible std::function internal allocations. Used by the host microbenchmark.
    size_t allocated_bytes() const;

private:
    struct RoundState {
        uint32_t layer = 0;
        ExpertPhase phase = ExpertPhase::decode;
        uint64_t round_id = 0;
        std::optional<uint64_t> elapsed_ns;
        uint64_t decay_round = 0;
        uint64_t decay_elapsed_ns = 0;
        bool have_decay = false;
        bool round_exhausted = false;
    };

    struct Entry {
        uint32_t layer = 0;
        uint32_t expert = 0;
        ExpertPhase phase = ExpertPhase::decode;
        uint64_t selected_rows_total = 0;
        uint64_t selected_rounds_total = 0;
        uint64_t compute_rows_total = 0;
        uint64_t last_used_round = 0;
        double heat_time_fast = 0;
        double heat_time_slow = 0;
        double heat_rounds_fast = 0;
        double heat_rounds_slow = 0;
        uint64_t sample_count = 0;
        uint64_t last_route_round = 0;
        uint64_t last_sample_round = 0;
        bool has_route = false;
    };

    RoundState* find_round(uint32_t layer, ExpertPhase phase);
    const RoundState* find_round(uint32_t layer, ExpertPhase phase) const;
    Entry* find_entry(uint32_t layer, uint32_t expert, ExpertPhase phase);
    RoundState* find_or_add_round(uint32_t layer, ExpertPhase phase);
    Entry* find_or_add_entry(uint32_t layer, uint32_t expert, ExpertPhase phase);
    bool observe_round_locked(RoundState& round);
    void decay_round(RoundState& round);
    ExpertStats make_stats(const Entry& entry, const RoundState& round) const;
    void note_overflow();

    static bool valid_phase(ExpertPhase phase);
    static void add_saturated(uint64_t& value, uint64_t increment, uint64_t& overflow);
    static void increment_saturated(uint64_t& value, uint64_t& overflow);
    static void add_heat(double& value, uint64_t increment, uint64_t& overflow);
    static double decay(double value, uint64_t elapsed, uint64_t half_life);

    ExpertHeatConfig heat_config_;
    ExpertAllocBytes alloc_bytes_;
    MonotonicClock clock_;
    size_t capacity_;
    std::vector<RoundState> round_states_;
    std::vector<Entry> entries_;
    mutable std::mutex mutex_;
    uint64_t epoch_ = 0;
    uint64_t generation_ = 0;
    uint64_t overflow_ = 0;
};

}  // namespace basalt::core
