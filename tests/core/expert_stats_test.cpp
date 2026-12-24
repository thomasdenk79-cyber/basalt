// tests/core/expert_stats_test.cpp - exact host-only checks for the minimal collector.
#include "basalt/core/expert_stats.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

using namespace basalt::core;

static int g_fail = 0;
static int g_run = 0;
static int g_passed = 0;

#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)
#define REQUIRE(c)                                                       \
    do {                                                                 \
        const bool require_ok = static_cast<bool>(c);                    \
        if (!require_ok) {                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                    \
            return;                                                      \
        }                                                                \
    } while (0)

struct Fixture {
    uint64_t now = 0;
    uint64_t catalog_bytes = 4096;
    size_t clock_reads = 0;
    ExpertStatsCollector collector;

    explicit Fixture(ExpertHeatConfig config, size_t capacity = 16, bool with_clock = true)
        : collector(config,
                    [this](uint32_t, uint32_t) { return catalog_bytes; },
                    with_clock ? MonotonicClock([this] {
                                     ++clock_reads;
                                     return now;
                                 })
                               : MonotonicClock{},
                    capacity) {}
};

static const ExpertStats* find(const StatsSnapshot& snapshot, uint32_t layer, uint32_t expert,
                               ExpertPhase phase = ExpertPhase::decode) {
    for (const ExpertStats& entry : snapshot.experts) {
        if (entry.layer_id == layer && entry.expert_id == expert && entry.phase == phase) return &entry;
    }
    return nullptr;
}

static const ExpertRoundStats* find_round(const StatsSnapshot& snapshot, uint32_t layer,
                                          ExpertPhase phase = ExpertPhase::decode) {
    for (const ExpertRoundStats& round : snapshot.rounds) {
        if (round.layer_id == layer && round.phase == phase) return &round;
    }
    return nullptr;
}

static void route_presence_and_shared_rounds() {
    Fixture f({1'000, 2'000, 1, 2});
    REQUIRE(f.collector.observe_round(1, ExpertPhase::decode));
    for (int row = 0; row < 4; ++row)
        REQUIRE(f.collector.record_route(1, 2, 1, ExpertPhase::decode));
    REQUIRE(f.collector.observe_round(1, ExpertPhase::decode));  // round without this expert

    const StatsSnapshot snapshot = f.collector.snapshot();
    const ExpertStats* entry = find(snapshot, 1, 2);
    const ExpertRoundStats* round = find_round(snapshot, 1);
    REQUIRE(entry != nullptr && round != nullptr);
    CHECK(entry->selected_rows_total == 4);
    CHECK(entry->selected_rounds_total == 1);
    CHECK(round->round_id == 2);
    CHECK(static_cast<double>(entry->selected_rounds_total) /
              static_cast<double>(round->round_id) ==
          0.5);
    CHECK(entry->last_used_round == 1);
    CHECK(entry->sample_count == 4);
    CHECK(entry->compute_rows_total == 0);
}

static void feedback_and_phase_keys() {
    Fixture f({1'000, 2'000, 1, 2});
    CHECK(!f.collector.record_route(1, 1, 0, ExpertPhase::decode));
    REQUIRE(f.collector.record_feedback(1, 1, 0, ExpertPhase::decode));  // measured zero is a sample
    REQUIRE(f.collector.record_feedback(1, 1, 3, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(1, 1, 2, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(1, 1, 5, ExpertPhase::prefill));
    REQUIRE(f.collector.record_feedback(2, 2, 4, ExpertPhase::verify));

    const StatsSnapshot snapshot = f.collector.snapshot();
    const ExpertStats* decode = find(snapshot, 1, 1, ExpertPhase::decode);
    const ExpertStats* prefill = find(snapshot, 1, 1, ExpertPhase::prefill);
    const ExpertStats* verify = find(snapshot, 2, 2, ExpertPhase::verify);
    REQUIRE(decode != nullptr && prefill != nullptr && verify != nullptr);
    CHECK(decode->selected_rows_total == 2 && decode->selected_rounds_total == 1);
    CHECK(decode->compute_rows_total == 3 && decode->sample_count == 3);
    CHECK(decode->last_used_round == 1);
    CHECK(prefill->selected_rows_total == 5 && prefill->compute_rows_total == 0);
    CHECK(verify->selected_rows_total == 0 && verify->selected_rounds_total == 0);
    CHECK(verify->compute_rows_total == 4 && verify->last_used_round == 0);
    CHECK(snapshot.rounds.size() == 3);
}

static void time_decay_is_lazy() {
    Fixture f({100, 200, 1, 1});
    REQUIRE(f.collector.observe_round(3, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(3, 4, 1, ExpertPhase::decode));
    f.now = 200;
    REQUIRE(f.collector.observe_round(3, ExpertPhase::decode));

    const StatsSnapshot first = f.collector.snapshot();
    const ExpertStats* entry = find(first, 3, 4);
    REQUIRE(entry != nullptr);
    CHECK(entry->heat_time_fast == 0.25);
    CHECK(entry->heat_time_slow == 0.5);
    CHECK(entry->heat_rounds_fast == 0.5 && entry->heat_rounds_slow == 0.5);
    CHECK(f.clock_reads == 2);

    const StatsSnapshot second = f.collector.snapshot();
    entry = find(second, 3, 4);
    REQUIRE(entry != nullptr);
    CHECK(entry->heat_time_fast == 0.25 && entry->heat_time_slow == 0.5);
    CHECK(entry->heat_rounds_fast == 0.5 && entry->heat_rounds_slow == 0.5);
    CHECK(f.clock_reads == 2);  // snapshot does not sample the clock
}

static void round_decay_without_clock() {
    Fixture f({100, 200, 1, 2}, 16, false);
    REQUIRE(f.collector.observe_round(3, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(3, 5, 1, ExpertPhase::decode));
    REQUIRE(f.collector.observe_round(3, ExpertPhase::decode));
    REQUIRE(f.collector.observe_round(3, ExpertPhase::decode));

    const StatsSnapshot snapshot = f.collector.snapshot();
    const ExpertStats* entry = find(snapshot, 3, 5);
    const ExpertRoundStats* round = find_round(snapshot, 3);
    REQUIRE(entry != nullptr && round != nullptr);
    CHECK(entry->heat_time_fast == 1 && entry->heat_time_slow == 1);
    CHECK(entry->heat_rounds_fast == 0.25);
    CHECK(entry->heat_rounds_slow == 0.5);
    CHECK(!round->elapsed_ns.has_value());
}

static void monotonic_clock_is_sampled_once() {
    Fixture f({100, 100, 1, 1});
    f.now = 1'000;
    REQUIRE(f.collector.observe_round(4, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(4, 6, 1, ExpertPhase::decode));
    f.now = 500;  // a broken clock must not move the round timestamp backwards
    REQUIRE(f.collector.observe_round(4, ExpertPhase::decode));

    const StatsSnapshot clamped = f.collector.snapshot();
    const ExpertStats* entry = find(clamped, 4, 6);
    const ExpertRoundStats* round = find_round(clamped, 4);
    REQUIRE(entry != nullptr && round != nullptr);
    CHECK(round->elapsed_ns.has_value() && *round->elapsed_ns == 1'000);
    CHECK(entry->heat_time_fast == 1 && entry->heat_rounds_fast == 0.5);
    CHECK(f.clock_reads == 2);

    f.now = 1'100;
    REQUIRE(f.collector.observe_round(4, ExpertPhase::decode));
    const StatsSnapshot later = f.collector.snapshot();
    entry = find(later, 4, 6);
    round = find_round(later, 4);
    REQUIRE(entry != nullptr && round != nullptr);
    CHECK(*round->elapsed_ns == 1'100);
    CHECK(entry->heat_time_fast == 0.5);
    CHECK(entry->heat_rounds_fast == 0.25);
    CHECK(f.clock_reads == 3);
}

static void pause_idle_gap_decays_time_not_round_gap() {
    // A pause has no routing rounds; lazy decay is applied when the next round is
    // observed. Time heat decays by the elapsed gap, while round heat only sees
    // the resumed round (identical to a no-pause control), and snapshot never
    // samples the clock during the pause.
    const ExpertHeatConfig config{1'000, 2'000, 1, 2};
    Fixture paused(config);
    paused.now = 1'000;
    REQUIRE(paused.collector.observe_round(8, ExpertPhase::decode));
    REQUIRE(paused.collector.record_route(8, 9, 2, ExpertPhase::decode));
    CHECK(paused.clock_reads == 1);

    paused.now = 3'000;  // idle gap of 2,000 ns with no rounds observed
    const StatsSnapshot during_pause = paused.collector.snapshot();
    const ExpertStats* paused_entry = find(during_pause, 8, 9);
    const ExpertRoundStats* paused_round = find_round(during_pause, 8);
    REQUIRE(paused_entry != nullptr && paused_round != nullptr);
    CHECK(*paused_round->elapsed_ns == 1'000 && paused_round->round_id == 1);
    CHECK(paused_entry->heat_time_fast == 2 && paused_entry->heat_time_slow == 2);
    CHECK(paused_entry->heat_rounds_fast == 2 && paused_entry->heat_rounds_slow == 2);
    CHECK(paused.clock_reads == 1);  // snapshot does not sample the clock

    REQUIRE(paused.collector.observe_round(8, ExpertPhase::decode));  // resume
    CHECK(paused.clock_reads == 2);
    const StatsSnapshot after_resume = paused.collector.snapshot();
    paused_entry = find(after_resume, 8, 9);
    paused_round = find_round(after_resume, 8);
    REQUIRE(paused_entry != nullptr && paused_round != nullptr);
    CHECK(*paused_round->elapsed_ns == 3'000 && paused_round->round_id == 2);
    CHECK(paused_entry->heat_time_fast == 0.5);  // 2 * 2^(-2000/1000)
    CHECK(paused_entry->heat_time_slow == 1.0);  // 2 * 2^(-2000/2000)

    Fixture control(config);  // same rounds/routes without the wall-clock gap
    control.now = 1'000;
    REQUIRE(control.collector.observe_round(8, ExpertPhase::decode));
    REQUIRE(control.collector.record_route(8, 9, 2, ExpertPhase::decode));
    REQUIRE(control.collector.observe_round(8, ExpertPhase::decode));
    CHECK(control.clock_reads == 2);
    const StatsSnapshot no_pause = control.collector.snapshot();
    const ExpertStats* control_entry = find(no_pause, 8, 9);
    REQUIRE(control_entry != nullptr);
    CHECK(control_entry->heat_time_fast == 2 && control_entry->heat_time_slow == 2);
    CHECK(paused_entry->heat_rounds_fast == control_entry->heat_rounds_fast);
    CHECK(paused_entry->heat_rounds_slow == control_entry->heat_rounds_slow);
    CHECK(paused_entry->heat_rounds_fast == 1.0);
}

static void counter_saturation() {
    Fixture f({1'000'000, 2'000'000, 1'000, 2'000});
    constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
    REQUIRE(f.collector.observe_round(5, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(5, 7, max, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(5, 7, 1, ExpertPhase::decode));
    REQUIRE(f.collector.record_feedback(5, 7, max, ExpertPhase::decode));
    REQUIRE(f.collector.record_feedback(5, 7, 1, ExpertPhase::decode));

    const StatsSnapshot snapshot = f.collector.snapshot();
    const ExpertStats* entry = find(snapshot, 5, 7);
    REQUIRE(entry != nullptr);
    CHECK(entry->selected_rows_total == max);
    CHECK(entry->compute_rows_total == max);
    CHECK(entry->selected_rounds_total == 1 && entry->sample_count == 4);
    CHECK(snapshot.overflow_count == 2);
    CHECK(std::isfinite(entry->heat_time_fast) && std::isfinite(entry->heat_rounds_slow));
    CHECK(std::isfinite(entry->confidence));
}

static void snapshot_is_immutable() {
    static_assert(std::is_copy_constructible_v<StatsSnapshot>);
    static_assert(!std::is_copy_assignable_v<StatsSnapshot>);
    Fixture f({1'000'000, 2'000'000, 1'000, 2'000});
    REQUIRE(f.collector.observe_round(6, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(6, 8, 1, ExpertPhase::decode));
    const StatsSnapshot first = f.collector.snapshot();
    const StatsSnapshot copy = first;
    REQUIRE(first.experts.size() == 1);

    REQUIRE(f.collector.observe_round(6, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(6, 8, 2, ExpertPhase::decode));
    const StatsSnapshot second = f.collector.snapshot();
    CHECK(first.generation == 1 && second.generation == 2);
    CHECK(first.epoch == 0 && second.epoch == 0);
    CHECK(find(first, 6, 8)->selected_rows_total == 1);
    CHECK(copy.experts[0].selected_rows_total == 1);
    CHECK(find(second, 6, 8)->selected_rows_total == 3);

    f.collector.reset();
    const StatsSnapshot reset = f.collector.snapshot();
    CHECK(reset.generation == 1 && reset.epoch == 1);
    CHECK(reset.experts.empty() && reset.rounds.empty());
    CHECK(find(second, 6, 8)->selected_rows_total == 3);
}

static void empty_history_has_zero_confidence() {
    Fixture f({100, 200, 2, 4});
    const StatsSnapshot snapshot = f.collector.snapshot();
    CHECK(snapshot.experts.empty() && snapshot.rounds.empty());
    const ExpertStats empty;
    CHECK(empty.confidence == 0.0);
    CHECK(empty.sample_count == 0 && empty.selected_rows_total == 0);
}

static void alloc_bytes_are_catalog_reference() {
    Fixture f({1'000'000, 2'000'000, 1'000, 2'000});
    f.catalog_bytes = 111;
    REQUIRE(f.collector.observe_round(7, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(7, 0, 1, ExpertPhase::decode));
    const StatsSnapshot first = f.collector.snapshot();
    f.catalog_bytes = 222;
    const StatsSnapshot second = f.collector.snapshot();
    REQUIRE(first.experts.size() == 1 && second.experts.size() == 1);
    CHECK(first.experts[0].alloc_bytes == 111);
    CHECK(second.experts[0].alloc_bytes == 222);
    CHECK(first.experts[0].alloc_bytes == 111);  // old snapshot remains immutable
}

static void capacity_is_bounded() {
    Fixture f({1'000'000, 2'000'000, 1'000, 2'000}, 1);
    REQUIRE(f.collector.observe_round(1, ExpertPhase::decode));
    REQUIRE(f.collector.record_route(1, 0, 1, ExpertPhase::decode));
    CHECK(!f.collector.record_route(1, 1, 1, ExpertPhase::decode));
    CHECK(!f.collector.observe_round(2, ExpertPhase::decode));

    const StatsSnapshot snapshot = f.collector.snapshot();
    CHECK(snapshot.experts.size() == 1 && snapshot.rounds.size() == 1);
    CHECK(snapshot.overflow_count == 2);
    const size_t bytes = f.collector.allocated_bytes();
    CHECK(bytes >= sizeof(ExpertStatsCollector));
    CHECK(f.collector.allocated_bytes() == bytes);
}

static void overhead_microbenchmark() {
    constexpr size_t rounds = 2'000;
    constexpr uint32_t expert_count = 4;
    Fixture f({1'000'000'000'000ull, 2'000'000'000'000ull, 1'000'000, 2'000'000}, 16);
    uint64_t route_ns = 0;
    uint64_t feedback_ns = 0;
    for (size_t round = 0; round < rounds; ++round) {
        f.now = round * 1'000;
        REQUIRE(f.collector.observe_round(0, ExpertPhase::decode));
        for (uint32_t expert = 0; expert < expert_count; ++expert) {
            const auto route_begin = std::chrono::steady_clock::now();
            const bool route_ok = f.collector.record_route(0, expert, 1, ExpertPhase::decode);
            const auto route_end = std::chrono::steady_clock::now();
            REQUIRE(route_ok);
            route_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(route_end - route_begin).count());

            const auto feedback_begin = std::chrono::steady_clock::now();
            const bool feedback_ok = f.collector.record_feedback(0, expert, 1, ExpertPhase::decode);
            const auto feedback_end = std::chrono::steady_clock::now();
            REQUIRE(feedback_ok);
            feedback_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(feedback_end - feedback_begin).count());
        }
    }

    const size_t calls = rounds * expert_count;
    const size_t collector_bytes = f.collector.allocated_bytes();
    const StatsSnapshot snapshot = f.collector.snapshot();
    for (uint32_t expert = 0; expert < expert_count; ++expert) {
        const ExpertStats* entry = find(snapshot, 0, expert);
        REQUIRE(entry != nullptr);
        CHECK(entry->selected_rows_total == rounds);
        CHECK(entry->selected_rounds_total == rounds);
        CHECK(entry->compute_rows_total == rounds);
        CHECK(entry->sample_count == 2 * rounds);
    }
    const double route_per_call = static_cast<double>(route_ns) / static_cast<double>(calls);
    const double feedback_per_call = static_cast<double>(feedback_ns) / static_cast<double>(calls);
    const double combined_per_call = (route_per_call + feedback_per_call) / 2.0;
    std::printf(
        "OVERHEAD route_calls=%zu feedback_calls=%zu route_ns_per_call=%.3f feedback_ns_per_call=%.3f "
        "combined_ns_per_call=%.3f collector_bytes=%zu\n",
        calls, calls, route_per_call, feedback_per_call, combined_per_call, collector_bytes);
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
    run("route_presence_and_shared_rounds", route_presence_and_shared_rounds);
    run("feedback_and_phase_keys", feedback_and_phase_keys);
    run("time_decay_is_lazy", time_decay_is_lazy);
    run("round_decay_without_clock", round_decay_without_clock);
    run("monotonic_clock_is_sampled_once", monotonic_clock_is_sampled_once);
    run("pause_idle_gap_decays_time_not_round_gap", pause_idle_gap_decays_time_not_round_gap);
    run("counter_saturation", counter_saturation);
    run("snapshot_is_immutable", snapshot_is_immutable);
    run("empty_history_has_zero_confidence", empty_history_has_zero_confidence);
    run("alloc_bytes_are_catalog_reference", alloc_bytes_are_catalog_reference);
    run("capacity_is_bounded", capacity_is_bounded);
    run("overhead_microbenchmark", overhead_microbenchmark);
    std::printf("%d/%d tests passed\n", g_passed, g_run);
    return g_fail == 0 ? 0 : 1;
}
