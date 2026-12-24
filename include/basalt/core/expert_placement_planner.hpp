// include/basalt/core/expert_placement_planner.hpp - pure host-only CBO-06 residency plan step.
//
// Partial CBO-06 CPU-only step implementing the spec §5 placement policies and §4
// acceptance gates as a pure decision over caller-supplied inputs:
//   no-op/legacy, legacy LRU, static profile, segmented LFU, decayed heat (#3676) and
//   cost per byte (GreedyDual-Size-like) with one-for-many victims.
// Admission decisions are gated only by caller/replay-fitted conservative ns gains,
// explicit admit/evict hysteresis, capacity, link pressure and per-epoch migration
// budgets. There are no fixed thresholds, weights or horizons in this contract.
//
// The planner owns no residency state: it does not allocate, copy, emit events, keep
// pointers or mutate ExpertTier/PeerExperts/ExpertCache. Existing owners remain the
// only mutators; this is a read-only decision input for a later executor (CBO-09).
// Every field below documents unit, source/update trigger and consumer (REV12 4).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this pure planner contract.
const char* expert_planner_schema_version();

/// Absolute hard bound on shortlist_limit to keep allocation deterministic and bounded.
/// This is a safety bound, not a fitted performance default; callers supply the actual
/// replay-fitted limit and there is no default value.
inline constexpr size_t kExpertPlanMaxShortlist = 4096;

/// Placement policy candidates from spec §5. Selected explicitly by the caller;
/// legacy/no-op is the mandatory comparison baseline.
enum class ExpertPlanPolicy : uint8_t {
    no_op,
    legacy_lru,
    static_profile,
    lfu,
    decayed_heat,
    cost_per_byte,
};

/// Stable policy code for explain/report output.
const char* expert_plan_policy_code(ExpertPlanPolicy policy);

/// Explain reason codes compatible with spec §5; only codes reachable by this step
/// are listed here (legacy, accept, no_gain, insufficient_stats, kv_pressure,
/// link_pressure, cooldown, protected, stale_generation, budget).
enum class ExpertPlanReason : uint8_t {
    legacy,
    accept,
    no_gain,
    insufficient_stats,
    kv_pressure,
    link_pressure,
    cooldown,
    protected_expert,
    stale_generation,
    budget,
};

/// Uppercase reason code for explain/report output (LEGACY, ACCEPT, NO_GAIN, ...).
const char* expert_plan_reason_code(ExpertPlanReason reason);

/// One expert row offered to the planner. Read-only input; the planner never writes
/// through or stores this state.
struct ExpertPlanExpert {
    /// §5 catalog key and deterministic tie-break; unit layer ID; source: caller expert catalog; trigger validate_plan_request key sort and duplicate check; consumer: keying, shortlist order and move/decision copy; test validation_errors, deterministic_ties_and_shuffle.
    uint32_t layer_id = 0;
    /// §5 catalog key and deterministic tie-break; unit expert ID; source: caller expert catalog; trigger validate_plan_request key sort and duplicate check; consumer: keying, shortlist order and move/decision copy; test validation_errors, deterministic_ties_and_shuffle.
    uint32_t expert_id = 0;
    /// §5 target tier/device scope; unit device ID; source: caller topology catalog; trigger validate_plan_request non-empty and single-device check; consumer: catalog keying, tie-break and move/decision copy; test validation_errors, deterministic_ties_and_shuffle, fail_closed_planning_output.
    std::string device_id;

    /// §4 capacity accounting; unit bytes; source: caller expert catalog allocation size; trigger validate_plan_request positive check and resident byte sum; consumer: capacity, pressure, migration budget and admitted/evicted byte totals; test capacity_and_hysteresis, bounded_shortlist_and_budget, validation_errors.
    uint64_t alloc_bytes = 0;

    /// §5 current residency view; unit bool; source: caller read-only existing owner residency view; trigger validate_plan_request pinned and resident accounting; consumer: baseline set, eviction pool and resident byte accounting; test no_op_legacy_plan, protection_gates, stale_and_unknown_fail_closed.
    bool resident = false;
    /// §5 mandatory shared pinned specialist residency; unit bool; source: caller existing owner residency view; trigger validate_plan_request requires resident; consumer: non-evictable capacity occupancy; test protection_gates, validation_errors.
    bool pinned = false;
    /// §5 hot protected residency; unit bool; source: caller existing owner residency view; trigger validation accepts finite inputs; consumer: non-evictable capacity occupancy; test protection_gates.
    bool protected_hot = false;
    /// §5 active reference or graph-captured residency; unit bool; source: caller existing owner residency view; trigger validation accepts inputs; consumer: blocks eviction and admission; test protection_gates.
    bool in_use = false;
    /// §5 cooldown window; unit bool; source: caller existing owner residency view; trigger validation accepts inputs; consumer: neither admitted nor evicted this epoch; test protection_gates.
    bool cooldown = false;

    /// §5 legacy LRU policy input; unit round number; source: caller ExpertStats last_used_round; trigger policy_score legacy_lru switch; consumer: legacy_lru ranking score; test policy_scores_and_ordering.
    uint64_t last_used_round = 0;
    /// §5 LFU policy input; unit selected rounds; source: caller ExpertStats selected_rounds_total; trigger policy_score lfu switch; consumer: lfu ranking score; test policy_scores_and_ordering.
    uint64_t selected_rounds_total = 0;
    /// §5 static profile ranking priority; unit caller profile rank; source: caller static profile fixture; trigger validation and policy_score static_profile switch; consumer: static_profile ranking score; test policy_scores_and_ordering, validation_errors.
    double static_priority = 0.0;
    /// §5 decayed heat fast time-decayed input; unit decayed rows; source: caller ExpertStats heat_time_fast; trigger policy_score decayed_heat switch; consumer: decayed_heat weighted score; test policy_scores_and_ordering, fail_closed_planning_output.
    double heat_time_fast = 0.0;
    /// §5 decayed heat slow time-decayed input; unit decayed rows; source: caller ExpertStats heat_time_slow; trigger policy_score decayed_heat switch; consumer: decayed_heat weighted score; test policy_scores_and_ordering.
    double heat_time_slow = 0.0;
    /// §5 decayed heat fast round-decayed input; unit decayed rows; source: caller ExpertStats heat_rounds_fast; trigger policy_score decayed_heat switch; consumer: decayed_heat weighted score; test policy_scores_and_ordering.
    double heat_rounds_fast = 0.0;
    /// §5 decayed heat slow round-decayed input; unit decayed rows; source: caller ExpertStats heat_rounds_slow; trigger policy_score decayed_heat switch; consumer: decayed_heat weighted score; test policy_scores_and_ordering.
    double heat_rounds_slow = 0.0;

    /// §4 conservative horizon benefit of residency; unit ns; source: caller CBO-05 estimator forecast; trigger validation finite nonnegative check; consumer: conservative_value admission net gain baseline and planned value; test capacity_and_hysteresis, exact_small_optimum, validation_errors.
    double benefit_ns = 0.0;
    /// §4 one-time admission migration transfer cost; unit ns; source: caller CBO-05 migration estimate; trigger validation requires resident zero and finite nonnegative; consumer: admission net gain and plan migration cost; test exact_small_optimum, capacity_and_hysteresis, validation_errors.
    double migration_cost_ns = 0.0;
    /// §4 conservative uncertainty deduction; unit ns; source: caller CBO-05 uncertainty report; trigger validation finite nonnegative check; consumer: conservative_value and admission net gain; test capacity_and_hysteresis, validation_errors.
    double uncertainty_ns = 0.0;

    /// §5 missing-cost availability guard; unit bool; source: caller estimator or measurement availability; trigger planning unpriced row checks; consumer: blocks unpriced admission and protects unpriced resident from eviction; test protection_gates, scenario_cold_phase_churn.
    bool cost_known = true;
};

/// Caller/replay-fitted planner parameters. Every value is mandatory input; no
/// threshold, weight, horizon or shortlist size has a fixed default here.
struct ExpertPlanConfig {
    /// §5 placement policy selection; unit enumeration; source: caller plan configuration; trigger validate_plan_request valid_policy and planning gate switch; consumer: policy_score switch and plan echo; test policy_scores_and_ordering, validation_errors, no_op_legacy_plan.
    ExpertPlanPolicy policy = ExpertPlanPolicy::no_op;
    /// §4 available tier device capacity pool; unit bytes; source: caller MemoryPlan or cap budget; trigger validate_plan_request positive check and resident byte bound; consumer: capacity and pressure guard in admission and eviction; test capacity_and_hysteresis, validation_errors.
    uint64_t capacity_bytes = 0;
    /// §5 bounded absent candidate shortlist limit; unit candidates; source: caller replay calibration; trigger validate_plan_request range check; consumer: absent shortlist truncation and shortlist_count; test bounded_shortlist_and_budget, validation_errors.
    size_t shortlist_limit = 0;
    /// §4 per-epoch admission count budget; unit migrations; source: caller replay calibration; trigger planning admission budget check; consumer: budget guard freezing admissions at zero; test bounded_shortlist_and_budget.
    uint64_t max_admissions = 0;
    /// §4 per-epoch admitted bytes budget; unit bytes; source: caller replay calibration; trigger planning admitted byte budget check; consumer: budget guard limiting admitted_bytes; test bounded_shortlist_and_budget.
    uint64_t max_migration_bytes = 0;
    /// §4 admission hysteresis margin; unit ns; source: caller replay calibration; trigger validate_plan_request finite nonnegative check and strict admit comparison; consumer: admission margin gate; test capacity_and_hysteresis, validation_errors.
    double admit_hysteresis_ns = 0.0;
    /// §4 separate eviction hysteresis margin; unit ns; source: caller replay calibration; trigger validate_plan_request finite nonnegative check and strict victim gate; consumer: extra margin when victims are evicted; test capacity_and_hysteresis, validation_errors.
    double evict_hysteresis_ns = 0.0;
    /// §5 decayed heat fitted weight for fast time heat; unit unitless; source: caller replay fit; trigger validate_plan_request finite nonnegative and decayed_heat positive sum; consumer: decayed_heat weighted score; test policy_scores_and_ordering, validation_errors, fail_closed_planning_output.
    double time_fast_weight = 0.0;
    /// §5 decayed heat fitted weight for slow time heat; unit unitless; source: caller replay fit; trigger validate_plan_request finite nonnegative and decayed_heat positive sum; consumer: decayed_heat weighted score; test policy_scores_and_ordering, validation_errors.
    double time_slow_weight = 0.0;
    /// §5 decayed heat fitted weight for fast round heat; unit unitless; source: caller replay fit; trigger validate_plan_request finite nonnegative and decayed_heat positive sum; consumer: decayed_heat weighted score; test policy_scores_and_ordering, validation_errors.
    double rounds_fast_weight = 0.0;
    /// §5 decayed heat fitted weight for slow round heat; unit unitless; source: caller replay fit; trigger validate_plan_request finite nonnegative and decayed_heat positive sum; consumer: decayed_heat weighted score; test policy_scores_and_ordering, validation_errors.
    double rounds_slow_weight = 0.0;
    /// §4 measured foreground link pressure gate; unit bool; source: caller link measurement; trigger planning link pressure gate; consumer: freezes every migration; test protection_gates.
    bool link_pressure = false;
};

/// Complete stateless planning request.
struct ExpertPlanRequest {
    /// Caller replay parameters; unit ExpertPlanConfig struct; source: caller request configuration; trigger validate_plan_request config validation; consumer: policy scoring and all planning gates; test validation_errors.
    ExpertPlanConfig config;
    /// §5 stats snapshot generation binding; unit generation; source: caller ExpertStats snapshot; trigger planning stale generation equality check; consumer: stale_generation gate and plan echo; test stale_and_unknown_fail_closed.
    uint64_t stats_generation = 0;
    /// §5 expected stats generation binding; unit generation; source: caller request expectation; trigger planning stale generation equality check; consumer: stale_generation gate; test stale_and_unknown_fail_closed.
    uint64_t expected_stats_generation = 0;
    /// §5 budget generation binding; unit generation; source: caller budget snapshot; trigger planning stale generation equality check; consumer: stale_generation gate and plan echo; test stale_and_unknown_fail_closed.
    uint64_t budget_generation = 0;
    /// §5 expected budget generation binding; unit generation; source: caller request expectation; trigger planning stale generation equality check; consumer: stale_generation gate; test stale_and_unknown_fail_closed.
    uint64_t expected_budget_generation = 0;
    /// Expert rows in any input order; unit ExpertPlanExpert structs; source: caller expert catalog; trigger validate_plan_request uniqueness device and numeric validation; consumer: whole planning decision; test deterministic_ties_and_shuffle, validation_errors.
    std::vector<ExpertPlanExpert> experts;
};

/// One accepted move. The executor (later CBO-09) is responsible for reserving both
/// source/destination/scratch bytes, ordered copy/event waits and failure rollback.
struct ExpertPlanMove {
    /// Catalog key of accepted move; unit layer ID; source: copied from admitted or evicted ExpertPlanExpert; trigger accepted plan move construction; consumer: executor action and explain report; test capacity_and_hysteresis, exact_small_optimum, deterministic_ties_and_shuffle.
    uint32_t layer_id = 0;
    /// Catalog key of accepted move; unit expert ID; source: copied from admitted or evicted ExpertPlanExpert; trigger accepted plan move construction; consumer: executor action and explain report; test capacity_and_hysteresis, exact_small_optimum, deterministic_ties_and_shuffle.
    uint32_t expert_id = 0;
    /// Catalog key of accepted move; unit device ID; source: copied from admitted or evicted ExpertPlanExpert; trigger accepted plan move construction; consumer: executor action and explain report; test deterministic_ties_and_shuffle.
    std::string device_id;
    /// Capacity bytes moved or freed; unit bytes; source: copied from accepted ExpertPlanExpert alloc_bytes; trigger accepted admission or eviction move construction; consumer: executor capacity accounting and report; test capacity_and_hysteresis, exact_small_optimum, protection_gates.
    uint64_t alloc_bytes = 0;
    /// Policy ranking score at decision time; unit policy-specific score; source: computed by policy_score for the move row; trigger accepted move construction; consumer: explain report; test policy_scores_and_ordering.
    double score = 0.0;
    /// Admission conservative net gain net of migration and victim loss; unit ns; source: computed total_gain for admitted row; trigger accepted admission move construction; consumer: explain report while evictions stay zero; test capacity_and_hysteresis, exact_small_optimum.
    double net_gain_ns = 0.0;
};

/// Per-candidate explain row for the bounded shortlist, in evaluation order.
struct ExpertPlanDecision {
    /// Catalog key of shortlisted candidate; unit layer ID; source: copied from candidate ExpertPlanExpert; trigger shortlist decision construction; consumer: explain report; test bounded_shortlist_and_budget, deterministic_ties_and_shuffle.
    uint32_t layer_id = 0;
    /// Catalog key of shortlisted candidate; unit expert ID; source: copied from candidate ExpertPlanExpert; trigger shortlist decision construction; consumer: explain report; test bounded_shortlist_and_budget, deterministic_ties_and_shuffle.
    uint32_t expert_id = 0;
    /// Catalog key of shortlisted candidate; unit device ID; source: copied from candidate ExpertPlanExpert; trigger shortlist decision construction; consumer: explain report; test deterministic_ties_and_shuffle.
    std::string device_id;
    /// Policy ranking score of shortlisted candidate; unit policy-specific score; source: computed by policy_score for absent candidate; trigger absent candidate ranking; consumer: explain report; test policy_scores_and_ordering.
    double score = 0.0;
    /// Per-candidate decision reason; unit enumeration; source: planner gate result for candidate; trigger shortlist evaluation branches; consumer: explain report and summary reason precedence; test protection_gates, bounded_shortlist_and_budget, capacity_and_hysteresis.
    ExpertPlanReason reason = ExpertPlanReason::no_gain;
};

/// Pure plan result. `admits`/`evicts` are the only proposed changes; nothing was
/// mutated by this call. Net gain is reported in ns separately from bytes.
struct ExpertPlan {
    /// Planning success flag; unit bool; source: set true only on committed plan result; trigger plan_expert_residency commit after validation and finite output; consumer: executor gate while failed calls reset output; test fail_closed_planning_output, no_op_legacy_plan.
    bool valid = false;
    /// Evaluated placement policy; unit enumeration; source: copied from request config policy; trigger plan initialization; consumer: explain report; test no_op_legacy_plan.
    ExpertPlanPolicy policy = ExpertPlanPolicy::no_op;
    /// Overall plan reason; unit enumeration; source: planner finish and no-change summary precedence; trigger stale link pressure no-op accept or summary fallbacks; consumer: explain report; test no_op_legacy_plan, protection_gates, bounded_shortlist_and_budget, stale_and_unknown_fail_closed.
    ExpertPlanReason reason = ExpertPlanReason::legacy;
    /// Plan change indicator; unit bool; source: admitted moves non-empty after shortlist loop; trigger plan finalization; consumer: executor no-change gate and explain; test no_op_legacy_plan, capacity_and_hysteresis, fail_closed_planning_output.
    bool changed = false;
    /// Stats generation echoed from request; unit generation; source: request stats_generation; trigger plan initialization; consumer: provenance report and stale gate; test stale_and_unknown_fail_closed.
    uint64_t stats_generation = 0;
    /// Budget generation echoed from request; unit generation; source: request budget_generation; trigger plan initialization; consumer: provenance report and stale gate; test stale_and_unknown_fail_closed.
    uint64_t budget_generation = 0;
    /// Resident bytes before planned changes; unit bytes; source: validated sum of resident expert alloc_bytes; trigger plan initialization; consumer: capacity guard and report; test no_op_legacy_plan, capacity_and_hysteresis.
    uint64_t current_resident_bytes = 0;
    /// Resident bytes after planned changes; unit bytes; source: resident_bytes minus evicted_bytes plus admitted_bytes; trigger plan finalization; consumer: capacity guard and report; test capacity_and_hysteresis, bounded_shortlist_and_budget.
    uint64_t resulting_resident_bytes = 0;
    /// Total admitted move bytes; unit bytes; source: checked sum of admitted expert alloc_bytes; trigger accepted admission accumulation; consumer: budget report; test capacity_and_hysteresis, exact_small_optimum, bounded_shortlist_and_budget.
    uint64_t admitted_bytes = 0;
    /// Total evicted move bytes; unit bytes; source: checked sum of evicted expert alloc_bytes; trigger accepted eviction accumulation; consumer: report and resulting byte accounting; test capacity_and_hysteresis, exact_small_optimum.
    uint64_t evicted_bytes = 0;
    /// Conservative resident value before plan; unit ns; source: sum of conservative_value over priced resident rows; trigger plan initialization and finish; consumer: Pareto report and net_gain calculation; test no_op_legacy_plan, capacity_and_hysteresis, exact_small_optimum.
    double baseline_value_ns = 0.0;
    /// Conservative resident value after plan; unit ns; source: baseline value adjusted by admitted and evicted row values; trigger accepted move accumulation and finish; consumer: Pareto report and net_gain calculation; test capacity_and_hysteresis, exact_small_optimum, protection_gates.
    double planned_value_ns = 0.0;
    /// Total admitted migration cost; unit ns; source: sum of admitted row migration_cost_ns; trigger accepted admission accumulation and finish; consumer: Pareto report and net_gain calculation; test exact_small_optimum, capacity_and_hysteresis.
    double migration_cost_ns = 0.0;
    /// Conservative net gain over priced rows; unit ns; source: planned_value minus baseline_value minus migration_cost; trigger plan finish; consumer: Pareto and replay report; test no_op_legacy_plan, capacity_and_hysteresis, exact_small_optimum.
    double net_gain_ns = 0.0;
    /// Number of admitted moves; unit rows; source: accepted admission counter; trigger accepted admission accumulation; consumer: explain report; test capacity_and_hysteresis, bounded_shortlist_and_budget, exact_small_optimum.
    size_t admitted_count = 0;
    /// Number of evicted moves; unit rows; source: accepted eviction counter; trigger accepted eviction accumulation; consumer: explain report; test capacity_and_hysteresis, exact_small_optimum.
    size_t evicted_count = 0;
    /// Absent rows accepted into bounded shortlist; unit rows; source: minimum of ranked absent count and shortlist_limit; trigger shortlist ranking; consumer: explain report and truncation accounting; test bounded_shortlist_and_budget, policy_scores_and_ordering, stale_and_unknown_fail_closed.
    size_t shortlist_count = 0;
    /// Absent rows truncated by shortlist limit; unit rows; source: ranked absent count minus shortlist_count; trigger shortlist ranking; consumer: explain report; test bounded_shortlist_and_budget, policy_scores_and_ordering.
    size_t truncated_absent_count = 0;
    /// Proposed admission moves sorted by catalog key; unit ExpertPlanMove structs; source: accepted shortlist admission moves; trigger shortlist loop and final key sort; consumer: executor action and report; test capacity_and_hysteresis, bounded_shortlist_and_budget, deterministic_ties_and_shuffle.
    std::vector<ExpertPlanMove> admits;
    /// Proposed eviction moves sorted by catalog key; unit ExpertPlanMove structs; source: accepted victim eviction moves; trigger shortlist loop and final key sort; consumer: executor action and report; test capacity_and_hysteresis, exact_small_optimum, deterministic_ties_and_shuffle.
    std::vector<ExpertPlanMove> evicts;
    /// Per-candidate decisions in shortlist evaluation order; unit ExpertPlanDecision structs; source: shortlisted absent candidate evaluations; trigger shortlist loop push; consumer: explain report; test bounded_shortlist_and_budget, policy_scores_and_ordering, protection_gates.
    std::vector<ExpertPlanDecision> shortlist;
};

/// Validate the request without planning. Returns false with err on malformed input:
/// bad config bounds/weights, duplicate keys, empty device, zero bytes, pinned absent
/// row, resident migration cost, non-finite fields or resident bytes over capacity.
bool validate_plan_request(const ExpertPlanRequest& request, std::string& err);

/// Pure planning decision. Fails closed (false with err) on malformed input or a
/// non-finite derived output; returns valid=true with an unchanged legacy/gate plan
/// for stale generations and link pressure. Never mutates inputs.
bool plan_expert_residency(const ExpertPlanRequest& request, ExpertPlan& out, std::string& err);

}  // namespace basalt::core
