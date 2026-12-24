// include/basalt/core/expert_cost_estimator.hpp - pure host-only CBO-05 cost estimator.
//
// Partial CBO-05 CPU-only step implementing spec §4 (cost estimator / cost DAG):
// forecast demand from the minimal routed/demand collector fields, look up measured
// link/kernel statistics from the CBO-03 SystemStatsSnapshot, and return explicit
// expected ns/bytes per candidate plus a conservative round critical-path estimate.
//
// This is a pure function over immutable snapshots. It makes no placement decision,
// has no runtime hook, does not allocate or mutate residency state and does not claim
// hardware TPS. Missing measurements stay unknown (never zero-cost); low confidence
// falls back to conservative p95 cost / p10 bandwidth. Every field below names unit,
// source/update trigger and consumer (REV12 answer 4).
#pragma once

#include "basalt/core/expert_stats.hpp"
#include "basalt/core/system_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Schema identifier for this pure estimator contract.
const char* expert_cost_schema_version();

/// Stable explain reason subset used by CBO-05; compatible with spec §5 reason codes.
enum class CostReason : uint8_t {
    accept,
    insufficient_stats,
    unsupported_layout,
    peer_unavailable,
    stale_generation,
    not_requested,
};

/// Uppercase reason code for explain/report output (ACCEPT, INSUFFICIENT_STATS, ...).
const char* cost_reason_code(CostReason reason);

/// Candidate classes from spec §4. The estimator reports each separately; it never
/// selects one and never changes placement.
enum class CostCandidateKind : uint8_t {
    local,
    host_to_gpu,
    cpu_execution,
    peer_execution,
    peer_weight_copy,
};

/// Replay-fitted demand-fit parameters. Every weight, prior, horizon and threshold is
/// mandatory caller input; there are no fixed defaults before replay calibration.
struct DemandFitParams {
    /// §4 fast time-decayed heat weight; unit unitless; source: caller/replay fit parameters; trigger forecast_demand_from_stats weight validation and weighted heat; consumer: weighted_heat_rows; test forecast_demand_exact.
    double fast_time_weight = 0.0;
    /// §4 slow time-decayed heat weight; unit unitless; source: caller/replay fit parameters; trigger forecast_demand_from_stats weight validation and weighted heat; consumer: weighted_heat_rows; test forecast_demand_exact.
    double slow_time_weight = 0.0;
    /// §4 fast round-decayed heat weight; unit unitless; source: caller/replay fit parameters; trigger forecast_demand_from_stats weight validation and weighted heat; consumer: weighted_heat_rows; test forecast_demand_exact.
    double fast_rounds_weight = 0.0;
    /// §4 slow round-decayed heat weight; unit unitless; source: caller/replay fit parameters; trigger forecast_demand_from_stats weight validation and weighted heat; consumer: weighted_heat_rows; test forecast_demand_exact.
    double slow_rounds_weight = 0.0;
    /// §4 layer prior rows per round; unit rows/round; source: caller/replay fit parameters; trigger forecast_demand_from_stats finite nonnegative check and shrinkage; consumer: rate_rows_per_round shrinkage toward prior; test forecast_demand_exact.
    double layer_prior_rows_per_round = 0.0;
    /// §4 prior pseudo-observation strength; unit weight; source: caller/replay fit parameters; trigger forecast_demand_from_stats positive finite check and shrinkage denominator; consumer: rate_rows_per_round shrinkage denominator; test forecast_demand_exact.
    double prior_strength = 0.0;
    /// §4 forecast horizon H; unit rounds; source: caller/replay fit parameters; trigger forecast_demand_from_stats nonzero check and horizon scaling; consumer: expected_routed_rows and expected_distinct_loads; test forecast_demand_exact.
    uint64_t forecast_horizon_rounds = 0;
    /// §4 cold fallback per-request presence probability p_e; unit ratio [0,1]; source: caller/replay fit parameters; trigger forecast_demand_from_stats range check and cold fallback; consumer: cold_presence_probability and cold presence_per_round; test cold_formula_and_errors, forecast_demand_exact.
    double cold_per_request_probability = 0.0;
    /// §4 cold fallback request count B; unit requests; source: caller/replay fit parameters; trigger forecast_demand_from_stats cold fallback call; consumer: cold_presence_probability P_e(B); test forecast_demand_exact.
    uint64_t cold_requests = 0;
    /// §4 low-confidence threshold; unit ratio (0,1]; source: caller/replay fit parameters; trigger forecast_demand_from_stats range check and low_confidence flag; consumer: DemandForecast low_confidence; test forecast_demand_exact, fail_closed_validation_gaps.
    double min_confidence = 0.0;
};

/// Routed-demand forecast derived only from routed/demand collector fields. No router
/// scores, weights, rank histograms or moments are read or representable here.
struct DemandForecast {
    /// §4 weighted fast/slow heat sum before shrinkage; unit decayed rows; source: forecast_demand_from_stats weighted heat; trigger forecast_demand_from_stats computation; consumer: rate_rows_per_round derivation; test forecast_demand_exact.
    double weighted_heat_rows = 0.0;
    /// §4 shrunk forecast demand rate; unit rows/round; source: forecast_demand_from_stats shrinkage; trigger forecast_demand_from_stats computation; consumer: expected_routed_rows; test forecast_demand_exact.
    double rate_rows_per_round = 0.0;
    /// §4 observed presence or cold per-request probability; unit ratio [0,1]; source: forecast_demand_from_stats selected rounds or cold parameter; trigger forecast_demand_from_stats computation; consumer: expected_distinct_loads; test forecast_demand_exact, fail_closed_validation_gaps.
    double presence_per_round = 0.0;
    /// §4 forecast routed token rows over horizon; unit rows; source: forecast_demand_from_stats horizon times rate; trigger forecast_demand_from_stats computation; consumer: estimator demand input and bytes per routed row report; test forecast_demand_exact.
    double expected_routed_rows = 0.0;
    /// §4 forecast distinct loads over horizon; unit loads; source: forecast_demand_from_stats horizon times presence or cold fallback; trigger forecast_demand_from_stats computation; consumer: transfer and invocation demand input; test forecast_demand_exact.
    double expected_distinct_loads = 0.0;
    /// §4 cold independent fallback P_e(B)=1-(1-p_e)^B; unit ratio [0,1]; source: cold_presence_probability call; trigger forecast_demand_from_stats computation; consumer: cold fallback diagnostics; test cold_formula_and_errors, forecast_demand_exact.
    double cold_presence_probability = 0.0;
    /// §4 copied collector confidence; unit ratio [0,1]; source: ExpertStats confidence; trigger forecast_demand_from_stats copy; consumer: low_confidence flag and estimator fallback; test forecast_demand_exact.
    double confidence = 0.0;
    /// §4 confidence below min_confidence flag; unit bool; source: forecast_demand_from_stats comparison; trigger forecast_demand_from_stats computation; consumer: low-confidence diagnostics; test forecast_demand_exact.
    bool low_confidence = false;
    /// §4 copied collector sample count; unit observations; source: ExpertStats sample_count; trigger forecast_demand_from_stats copy; consumer: provenance diagnostics; test forecast_demand_exact.
    uint64_t sample_count = 0;
};

/// §4 cold independent fallback P_e(B)=1-(1-p_e)^B. Validates p_e in [0,1] and finite.
/// Never treats B requests as B loads. Returns false with err on invalid input.
bool cold_presence_probability(double per_request_probability, uint64_t requests, double& out,
                               std::string& err);

/// §4 forecast: weighted heat shrunk toward layer prior plus presence-based distinct
/// loads. Uses only routed demand statistics; observed_rounds is the matching shared
/// layer/phase round denominator. No fixed weights/priors/horizon are supplied.
bool forecast_demand_from_stats(const ExpertStats& stats, uint64_t observed_rounds,
                                const DemandFitParams& params, DemandForecast& out,
                                std::string& err);

/// One directed transfer path request for this call. The LinkKey deliberately carries
/// no layout/quant/rows (REV12 answer 2); bytes are the actual payload incl. scales and
/// padding from the same call. extra_ns is caller-measured pack/convert/staging cost
/// outside the link row (0 when not applicable).
struct LinkPathRequest {
    /// §4 path supplied switch; unit bool; source: caller path request; trigger validate_route_request path validation and candidate evaluation; consumer: candidate eligibility and path validation; test exact_candidate_costs, validation_errors.
    bool enabled = false;
    /// §2/§3 directed link class key; unit IDs/enums/bytes; source: caller path request; trigger validate_route_request link key shape and endpoint checks; consumer: find_link lookup and shared resource keying; test exact_candidate_costs, fail_closed_validation_gaps, round_shared_links, stale_unsupported_and_capabilities.
    LinkKey key;
    /// §4 actual bytes transferred in this call; unit bytes; source: caller path request; trigger validate_route_request positive and bucket bound check; consumer: latency and bandwidth cost and byte totals; test exact_candidate_costs, validation_errors, round_shared_links.
    uint64_t bytes = 0;
    /// §4 caller-measured extra pack/convert/staging cost; unit ns; source: caller path request; trigger make_link_use cost addition; consumer: nominal and conservative transfer cost; test exact_candidate_costs.
    uint64_t extra_ns = 0;
};

/// Same-call context for one expert route (REV12 answer 2: layout, quant format,
/// rows bucket and actual bytes from the same call). Demand counts are explicit and
/// separate: expected_distinct_loads drives invocations/transfers, expected_routed_rows
/// is the token-row denominator. No placement or residency state is included.
struct RouteCostRequest {
    /// §2 model identity matching kernel keys; unit ID; source: caller route context; trigger validate_route_request non-empty check and make_kernel_key; consumer: kernel lookup; test exact_candidate_costs, validation_errors.
    std::string model_id;
    /// §4 execution phase separating cost contexts; unit phase; source: caller route context; trigger validate_route_request valid_phase check and make_kernel_key; consumer: kernel lookup; test exact_candidate_costs, validation_errors.
    ExpertPhase phase = ExpertPhase::decode;
    /// §2 layout dimension selector; unit ID; source: caller route context; trigger validate_route_request nonzero check and make_kernel_key; consumer: kernel lookup; test exact_candidate_costs, validation_errors.
    uint32_t tensor_layout_id = 0;
    /// §2 numeric format context; unit enum; source: caller route context; trigger validate_route_request valid_quant_format check and make_kernel_key; consumer: kernel lookup; test exact_candidate_costs, validation_errors.
    QuantFormat quant_format = QuantFormat::bf16;
    /// §2 row-count bucket; unit rows bucket; source: caller route context; trigger validate_route_request nonzero check and make_kernel_key; consumer: kernel lookup; test exact_candidate_costs, validation_errors.
    uint32_t rows_bucket = 0;
    /// §2 optional shape disambiguator; unit ID; source: caller route context; trigger make_kernel_key copy; consumer: kernel lookup; test exact_candidate_costs.
    uint32_t shape_id = 0;

    /// §4 local execution device for kernels and endpoint binding; unit device ID; source: caller route context; trigger validate_route_request non-empty check and endpoint binding; consumer: local and host and weight kernel lookup and link validation; test exact_candidate_costs, fail_closed_validation_gaps, validation_errors.
    std::string local_device_id;
    /// §2 local kernel selector; unit ID; source: caller route context; trigger validate_route_request nonzero check and make_kernel_key; consumer: local and host and weight kernel lookup; test exact_candidate_costs, validation_errors.
    uint32_t local_kernel_id = 0;
    /// §2 local operation selector; unit ID; source: caller route context; trigger validate_route_request nonzero check and make_kernel_key; consumer: local and host and weight kernel lookup; test exact_candidate_costs, validation_errors.
    uint32_t local_operation = 0;

    /// §4 peer device for peer kernels and directed link endpoints; unit device ID; source: caller route context; trigger validate_route_request peer checks and endpoint binding; consumer: peer and weight candidate validation and lookup; test exact_candidate_costs, fail_closed_validation_gaps.
    std::string peer_device_id;
    /// §2 peer kernel selector; unit ID; source: caller route context; trigger validate_route_request peer execution nonzero check and make_kernel_key; consumer: peer kernel lookup; test exact_candidate_costs.
    uint32_t peer_kernel_id = 0;
    /// §2 peer operation selector; unit ID; source: caller route context; trigger validate_route_request peer execution nonzero check and make_kernel_key; consumer: peer kernel lookup; test exact_candidate_costs.
    uint32_t peer_operation = 0;

    /// §4 CPU device for CPU kernels and directed link endpoints; unit device ID; source: caller route context; trigger validate_route_request CPU checks and endpoint binding; consumer: CPU candidate validation and lookup; test exact_candidate_costs, fail_closed_validation_gaps.
    std::string cpu_device_id;
    /// §2 CPU kernel selector; unit ID; source: caller route context; trigger validate_route_request CPU execution nonzero check and make_kernel_key; consumer: CPU kernel lookup; test exact_candidate_costs.
    uint32_t cpu_kernel_id = 0;
    /// §2 CPU operation selector; unit ID; source: caller route context; trigger validate_route_request CPU execution nonzero check and make_kernel_key; consumer: CPU kernel lookup; test exact_candidate_costs.
    uint32_t cpu_operation = 0;

    /// §4 host copy candidate switch; unit bool; source: caller route context; trigger validate_route_request host path requirement and candidate evaluation; consumer: host_to_gpu eligibility; test exact_candidate_costs, validation_errors.
    bool host_copy_enabled = false;
    /// §4 peer execution candidate switch; unit bool; source: caller route context; trigger validate_route_request peer context and path requirements and candidate evaluation; consumer: peer_execution eligibility; test exact_candidate_costs, fail_closed_validation_gaps, round_shared_links.
    bool peer_execution_enabled = false;
    /// §4 peer weight copy candidate switch; unit bool; source: caller route context; trigger validate_route_request peer device and path requirement and candidate evaluation; consumer: peer_weight_copy eligibility; test exact_candidate_costs, fail_closed_validation_gaps, round_shared_links.
    bool peer_weight_copy_enabled = false;
    /// §4 CPU execution candidate switch; unit bool; source: caller route context; trigger validate_route_request CPU context and path requirements and candidate evaluation; consumer: cpu_execution eligibility; test exact_candidate_costs, round_shared_links.
    bool cpu_execution_enabled = false;
    /// §4 existing catalog capability for CPU execution; unit bool; source: caller capability input; trigger evaluate_candidate CPU support check; consumer: CPU eligibility; test exact_candidate_costs, stale_unsupported_and_capabilities.
    bool cpu_supported = false;

    /// §4 directed host to local link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and host candidate evaluation; consumer: host_to_gpu transfer cost; test exact_candidate_costs, fail_closed_validation_gaps, validation_errors, round_shared_links.
    LinkPathRequest host_to_local;
    /// §4 directed local to peer link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and peer candidate evaluation; consumer: peer_execution activation transfer cost; test exact_candidate_costs, round_shared_links.
    LinkPathRequest local_to_peer;
    /// §4 directed peer to local link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and peer candidate evaluation; consumer: peer_execution result transfer cost; test exact_candidate_costs, fail_closed_validation_gaps.
    LinkPathRequest peer_to_local;
    /// §4 directed local to CPU link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and CPU candidate evaluation; consumer: cpu_execution input transfer cost; test exact_candidate_costs, fail_closed_validation_gaps.
    LinkPathRequest local_to_cpu;
    /// §4 directed CPU to local link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and CPU candidate evaluation; consumer: cpu_execution output transfer cost; test exact_candidate_costs.
    LinkPathRequest cpu_to_local;
    /// §4 directed peer to local weight link request; unit key+bytes; source: caller route context; trigger validate_route_request path and endpoint checks and weight candidate evaluation; consumer: peer_weight_copy transfer cost; test exact_candidate_costs, fail_closed_validation_gaps.
    LinkPathRequest peer_to_local_weights;

    /// §4 caller-measured host unpack and staging compute; unit ns; source: caller route context; trigger host candidate evaluation; consumer: host_to_gpu fixed_overhead_ns and CPU lane; test exact_candidate_costs, round_shared_links.
    uint64_t host_unpack_ns = 0;
    /// §4 caller-measured peer combine barrier and queue cost; unit ns; source: caller route context; trigger peer candidate evaluation; consumer: peer_execution fixed_overhead_ns and peer lane; test exact_candidate_costs, round_shared_links.
    uint64_t peer_sync_ns = 0;
    /// §4 caller-measured CPU synchronization cost; unit ns; source: caller route context; trigger CPU candidate evaluation; consumer: cpu_execution fixed_overhead_ns and CPU lane; test exact_candidate_costs.
    uint64_t cpu_sync_ns = 0;

    /// §4 forecast loads over horizon; unit loads; source: caller forecast or demand input; trigger validate_route_request positive finite check and candidate horizon scaling; consumer: horizon_selected_ns and total_transfer_bytes and round loads; test exact_candidate_costs, validation_errors, fail_closed_validation_gaps, round_shared_links.
    double expected_distinct_loads = 0.0;
    /// §4 forecast routed token rows over horizon; unit rows; source: caller forecast or demand input; trigger validate_route_request finite and not below distinct loads check; consumer: route report denominator; test exact_candidate_costs, validation_errors, fail_closed_validation_gaps.
    double expected_routed_rows = 0.0;
    /// §4 caller-computed confidence; unit ratio [0,1]; source: caller route context; trigger validate_route_request range check and candidate fallback selection; consumer: low_confidence_fallback selection; test exact_candidate_costs, low_confidence_fallback, validation_errors.
    double confidence = 0.0;
};

/// Explicit estimator policy; no hidden threshold. min_confidence must be in (0,1].
struct CostEstimatorConfig {
    /// §4 low-confidence threshold; unit ratio (0,1]; source: caller estimator config; trigger validate_route_request range check and candidate fallback comparison; consumer: low_confidence_fallback selection; test exact_candidate_costs, low_confidence_fallback, validation_errors, overflow_and_quality_gate_fail_closed.
    double min_confidence = 0.0;
};

/// Per-candidate estimate over one route call. All ns are expected critical-path
/// contributions (dependencies serialized inside a route); bytes are actual payload.
struct CandidateCost {
    /// §4 candidate class; unit enum; source: estimator candidate evaluation; trigger estimate_route_cost candidate loop; consumer: route and round candidate selection and reports; test exact_candidate_costs, round_shared_links.
    CostCandidateKind kind = CostCandidateKind::local;
    /// §4 candidate eligibility flag; unit bool; source: estimator candidate evaluation; trigger evaluate_candidate success and finite checks; consumer: route and round candidate selection; test exact_candidate_costs, unknown_measurement_never_zero, low_confidence_fallback, overflow_and_quality_gate_fail_closed.
    bool eligible = false;
    /// §4 explain reason code; unit enum; source: estimator candidate evaluation; trigger fail_candidate and candidate completion; consumer: explain and report filtering and overall reason; test exact_candidate_costs, unknown_measurement_never_zero, stale_unsupported_and_capabilities, low_confidence_fallback, overflow_and_quality_gate_fail_closed.
    CostReason reason = CostReason::not_requested;
    /// §4 conservative fallback selected flag; unit bool; source: request confidence below config min_confidence; trigger evaluate_candidate fallback selection; consumer: selected_ns selection and uncertainty and explain; test low_confidence_fallback.
    bool low_confidence_fallback = false;
    /// §4 kernel plus launch cost per load; unit ns; source: KernelStats p50 time and launch_ns; trigger add_kernel_cost; consumer: nominal_ns and selected_ns; test exact_candidate_costs.
    double nominal_compute_ns = 0.0;
    /// §4 conservative kernel plus launch cost per load; unit ns; source: KernelStats p95 time and launch_ns; trigger add_kernel_cost; consumer: conservative_ns and selected_ns; test exact_candidate_costs, low_confidence_fallback.
    double conservative_compute_ns = 0.0;
    /// §4 nominal link transfer cost per load; unit ns; source: LinkStats p50 latency and p50 bandwidth and queue p95 and extra_ns; trigger make_link_use and add_link_cost; consumer: nominal_ns and selected_ns; test exact_candidate_costs.
    double nominal_transfer_ns = 0.0;
    /// §4 conservative link transfer cost per load; unit ns; source: LinkStats p95 latency and p10 bandwidth and queue p95 and extra_ns; trigger make_link_use and add_link_cost; consumer: conservative_ns and selected_ns; test exact_candidate_costs, low_confidence_fallback.
    double conservative_transfer_ns = 0.0;
    /// §4 caller-measured fixed candidate overhead; unit ns; source: host_unpack_ns or peer_sync_ns or cpu_sync_ns; trigger evaluate_candidate candidate switch; consumer: nominal_ns and conservative_ns and selected_ns; test exact_candidate_costs.
    uint64_t fixed_overhead_ns = 0;
    /// §4 full per-load nominal serial candidate cost; unit ns; source: nominal compute plus transfer plus fixed overhead; trigger evaluate_candidate sum; consumer: uncertainty_ns and selected_ns; test exact_candidate_costs, unknown_measurement_never_zero.
    double nominal_ns = 0.0;
    /// §4 full per-load conservative serial candidate cost; unit ns; source: conservative compute plus transfer plus fixed overhead; trigger evaluate_candidate sum; consumer: uncertainty_ns and selected_ns; test exact_candidate_costs, unknown_measurement_never_zero, low_confidence_fallback.
    double conservative_ns = 0.0;
    /// §4 per-load selected candidate cost; unit ns; source: nominal or conservative components by fallback flag; trigger evaluate_candidate selection; consumer: horizon_selected_ns and round serial sum; test exact_candidate_costs, unknown_measurement_never_zero, low_confidence_fallback, round_shared_links.
    double selected_ns = 0.0;
    /// §4 conservative minus nominal cost spread; unit ns; source: conservative_ns and nominal_ns; trigger evaluate_candidate max zero difference; consumer: uncertainty report; test exact_candidate_costs.
    double uncertainty_ns = 0.0;
    /// §4 selected cost over horizon loads; unit ns; source: selected_ns times expected_distinct_loads; trigger evaluate_candidate horizon scaling; consumer: CBO-06 planner cost input; test exact_candidate_costs, low_confidence_fallback, fail_closed_validation_gaps.
    double horizon_selected_ns = 0.0;
    /// §4 actual transfer bytes per load; unit bytes; source: enabled link path bytes summed; trigger add_link_cost; consumer: total_transfer_bytes; test exact_candidate_costs.
    double transfer_bytes_per_load = 0.0;
    /// §4 transfer bytes over horizon loads; unit bytes; source: transfer_bytes_per_load times expected_distinct_loads; trigger evaluate_candidate horizon scaling; consumer: round transfer byte sum; test exact_candidate_costs, fail_closed_validation_gaps, round_shared_links.
    double total_transfer_bytes = 0.0;
    /// §4 existing kernel-plan workspace bytes counted once; unit bytes; source: KernelStats workspace_bytes; trigger add_kernel_cost; consumer: workspace report; test exact_candidate_costs.
    uint64_t workspace_bytes = 0;
};

/// Complete route estimate. valid=false only for malformed request/snapshot/config.
struct RouteCostEstimate {
    /// §4 route estimate success flag; unit bool; source: estimate_route_cost validation and evaluation; trigger estimate_route_cost completion; consumer: planner input gate; test exact_candidate_costs, unknown_measurement_never_zero, validation_errors, overflow_and_quality_gate_fail_closed.
    bool valid = false;
    /// §4 overall route reason code; unit enum; source: combine_overall_reason over candidates; trigger estimate_route_cost completion; consumer: explain and planner choice; test exact_candidate_costs, unknown_measurement_never_zero, low_confidence_fallback.
    CostReason reason = CostReason::accept;
    /// §4 copied forecast distinct loads over horizon; unit loads; source: request expected_distinct_loads; trigger estimate_route_cost copy; consumer: per-candidate horizon scaling report; test exact_candidate_costs.
    double expected_distinct_loads = 0.0;
    /// §4 copied forecast routed token rows over horizon; unit rows; source: request expected_routed_rows; trigger estimate_route_cost copy; consumer: report denominator; test exact_candidate_costs.
    double expected_routed_rows = 0.0;
    /// §4 copied caller confidence; unit ratio [0,1]; source: request confidence; trigger estimate_route_cost copy; consumer: fallback flag report; test exact_candidate_costs, low_confidence_fallback.
    double confidence = 0.0;
    /// §4 any candidate used conservative fallback; unit bool; source: combine_overall_reason candidate scan; trigger estimate_route_cost completion; consumer: planner warning and explain; test exact_candidate_costs, low_confidence_fallback.
    bool low_confidence_fallback = false;
    /// §4 five candidate estimates in fixed kind order; unit structs; source: estimate_route_cost candidate loop; trigger estimate_route_cost completion; consumer: planner comparison and round selection; test exact_candidate_costs, unknown_measurement_never_zero, round_shared_links.
    std::vector<CandidateCost> candidates;
};

/// Validate request/snapshot/config without estimating. Returns false with err on
/// malformed input (missing ids, invalid caps, mismatched demand counts, bad paths or
/// link endpoints not bound to the route device context, including peer==local, or a
/// non-zero SystemStatsSnapshot overflow_count). Kernel rows with quality_gate_id==0
/// are treated as unknown/unsupported at lookup, never as a passed quality gate.
bool validate_route_request(const RouteCostRequest& request, const SystemStatsSnapshot& snapshot,
                            const CostEstimatorConfig& config, std::string& err);

/// Pure route cost estimate over all five candidates. Never derates unknown rows to
/// zero and never mutates inputs. Returns false only for malformed request/config/snapshot.
bool estimate_route_cost(const RouteCostRequest& request, const SystemStatsSnapshot& snapshot,
                         const CostEstimatorConfig& config, RouteCostEstimate& out,
                         std::string& err);

/// One route with the caller/planner-chosen candidate for round DAG aggregation.
struct RoundRouteRequest {
    /// §4 one route call to price; unit struct; source: caller or planner round request; trigger estimate_round_cost route evaluation; consumer: round serial and shared-resource sums; test round_shared_links.
    RouteCostRequest route;
    /// §4 caller or planner chosen candidate for this route; unit enum; source: caller or planner round request; trigger estimate_round_cost chosen candidate lookup; consumer: round aggregation; test round_shared_links.
    CostCandidateKind candidate = CostCandidateKind::local;
};

/// One round/chunk of routes. expected_distinct_loads inside each route is interpreted
/// per round by the caller. unoverlapped_sync_ns is one explicitly measured dependency
/// barrier not overlap-able with any lane.
struct RoundCostRequest {
    /// §4 non-empty round route list; unit structs; source: caller or planner round request; trigger estimate_round_cost empty check and route loop; consumer: serial and shared-resource sums; test round_shared_links.
    std::vector<RoundRouteRequest> routes;
    /// §4 explicit measured dependency barrier; unit ns; source: caller measurement; trigger estimate_round_cost sync addition; consumer: critical_path_ns and lane_bound_ns sync term; test round_shared_links.
    uint64_t unoverlapped_sync_ns = 0;
};

/// Conservative round estimate. critical_path_ns is the dependency-respecting serial
/// sum (no impossible overlap) plus sync; lane_bound_ns is max(local compute, peer
/// compute, CPU compute, max shared-link-resource DMA sum)+sync and is a lower-bound
/// diagnostic only. Shared link capacity sums per (src,dst,path,contention) resource
/// (size bucket excluded). total_transfer_bytes sums chosen candidates' horizon bytes.
/// This API is a diagnostic/unit-level result; trace replay renders per-route candidate
/// estimates and plan outputs, not RoundCostEstimate lane breakdowns.
struct RoundCostEstimate {
    /// §4 round estimate success flag; unit bool; source: estimate_round_cost validation and route loop; trigger estimate_round_cost completion; consumer: planner gate; test round_shared_links, overflow_and_quality_gate_fail_closed.
    bool valid = false;
    /// §4 round overall reason code; unit enum; source: chosen candidate fallback flags; trigger estimate_round_cost completion; consumer: explain; test round_shared_links.
    CostReason reason = CostReason::accept;
    /// §4 dependency-respecting serial sum plus sync; unit ns; source: serial_sum_ns plus unoverlapped_sync_ns; trigger estimate_round_cost completion; consumer: CBO-06 planner cost; test round_shared_links.
    double critical_path_ns = 0.0;
    /// §4 sum of chosen per-route horizon cost; unit ns; source: chosen selected_ns times route loads; trigger estimate_round_cost route loop; consumer: critical_path_ns and diagnostic breakdown; test round_shared_links.
    double serial_sum_ns = 0.0;
    /// §4 max compute lanes and shared-resource DMA plus sync lower bound; unit ns; source: lane sums and dma_max_shared_resource_ns and sync; trigger estimate_round_cost completion; consumer: diagnostic lower bound; test round_shared_links.
    double lane_bound_ns = 0.0;
    /// §4 local compute lane sum; unit ns; source: local and host and weight candidate selected compute times loads; trigger estimate_round_cost route loop; consumer: lane_bound_ns diagnostic; test round_shared_links.
    double local_compute_lane_ns = 0.0;
    /// §4 peer compute lane sum; unit ns; source: peer candidate selected compute plus sync times loads; trigger estimate_round_cost route loop; consumer: lane_bound_ns diagnostic API only; test round_shared_links.
    double peer_compute_lane_ns = 0.0;
    /// §4 CPU compute lane sum; unit ns; source: host unpack and CPU candidate selected compute plus sync times loads; trigger estimate_round_cost route loop; consumer: lane_bound_ns diagnostic; test round_shared_links.
    double cpu_compute_lane_ns = 0.0;
    /// §4 max selected DMA sum across shared link resources; unit ns; source: per-resource selected transfer times loads; trigger estimate_round_cost resource map max; consumer: lane_bound_ns diagnostic; test round_shared_links.
    double dma_max_shared_resource_ns = 0.0;
    /// §4 sum of chosen candidates horizon transfer bytes; unit bytes; source: chosen total_transfer_bytes; trigger estimate_round_cost route loop; consumer: transfer and PCIe report; test round_shared_links.
    double total_transfer_bytes = 0.0;
    /// §4 number of priced routes; unit routes; source: request routes size; trigger estimate_round_cost completion; consumer: report; test round_shared_links.
    size_t route_count = 0;
};

/// Estimate a route sequence's shared-resource/compute-lane cost. Fails closed (false
/// with err) if empty or any chosen candidate is ineligible. No placement action.
bool estimate_round_cost(const RoundCostRequest& request, const SystemStatsSnapshot& snapshot,
                         const CostEstimatorConfig& config, RoundCostEstimate& out,
                         std::string& err);

/// Estimate error versus observed ns (spec §4/CBO-05 "report error"). Both inputs must
/// be finite >=0 and every derived output must stay finite. relative_error is defined
/// only when observed_ns > 0 and finite.
struct PredictionError {
    /// §4 predicted minus observed cost; unit ns; source: report_prediction_error inputs; trigger report_prediction_error computation; consumer: bias report; test prediction_error_and_codes, fail_closed_validation_gaps.
    double signed_error_ns = 0.0;
    /// §4 absolute signed error; unit ns; source: signed_error_ns magnitude; trigger report_prediction_error computation; consumer: error report; test prediction_error_and_codes, fail_closed_validation_gaps.
    double abs_error_ns = 0.0;
    /// §4 absolute error over observed cost when defined; unit ratio; source: abs_error_ns divided by observed_ns; trigger report_prediction_error computation; consumer: error report; test prediction_error_and_codes, fail_closed_validation_gaps.
    double relative_error = 0.0;
    /// §4 whether observed cost is positive and relative error defined; unit bool; source: report_prediction_error observed_ns check; trigger report_prediction_error computation; consumer: report interpretation; test prediction_error_and_codes, fail_closed_validation_gaps.
    bool relative_defined = false;
};

bool report_prediction_error(double predicted_ns, double observed_ns, PredictionError& out,
                             std::string& err);

}  // namespace basalt::core
