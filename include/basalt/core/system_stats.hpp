// include/basalt/core/system_stats.hpp - host-only, bounded link and kernel calibration stats.
//
// CBO-03 CPU/dry implementation of the REV12 system-statistics keys (spec §2/§3/§8.2).
// This collector is not wired into a serving path: no runtime hook, CUDA event, profiler,
// dependency or placement decision is added here. Until CBO-08 wires sampled completions,
// callers feed synthetic/dry calibration samples only.
//
// Field-use contract (REV12 answer 4): every field below names its unit, source/update
// trigger and consumer. Missing measurements are absent entries (unknown), never zero;
// measured zero is stored explicitly and remains distinguishable from unknown. No NaN/Inf
// is accepted or produced. Counter overflow saturates and increments overflow_count;
// non-zero overflow_count is rejected fail-closed by CBO-05 estimator/replay validation.
#pragma once

#include "basalt/core/expert_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// Link path kind; distinguishes pinned host staging, pageable host staging and direct P2P.
/// Key only (not a cost); consumer: CBO-05 link-cost estimator/§4 transfer cost; test: keys.
enum class TransferPathKind : uint8_t { pinned, pageable, p2p };

/// Concurrency context during a DMA measurement (§2/§3 keys). Key only.
enum class ContentionRegime : uint8_t { isolated, concurrent_dma, full_duplex, cpu_compute };

/// Tensor quant format ID for kernel_stats keys. Key only; never part of link_stats.
enum class QuantFormat : uint8_t { mx_fp4, nv_fp4, mx_fp8, bf16, fp16, fp32 };

/// Directed link key from REV12 answer 2: layout, quant format and rows are deliberately
/// absent. src/dst direction is explicit; size_bucket_bytes is the measured payload class
/// (including scales/padding); contention_regime separates isolated/concurrent/full-duplex.
struct LinkKey {
    /// unit ID; source: caller LinkKey GPU UUID or CPU NUMA node not a CUDA ordinal; trigger: record_link valid_link_key nonempty check and same_link_key match; consumer: directed link class separation and find_link lookup; test directed_keys_and_size_classes, link_invalid_inputs_and_clock, missing_is_unknown_not_zero.
    std::string src_device_id;
    /// unit ID; source: caller LinkKey destination GPU UUID or CPU NUMA node; trigger: record_link valid_link_key nonempty and distinct-from-src check and same_link_key match; consumer: directed link class separation and find_link lookup; test directed_keys_and_size_classes, link_invalid_inputs_and_clock, missing_is_unknown_not_zero.
    std::string dst_device_id;
    /// unit enum; source: caller LinkKey pinned or pageable or p2p staging context; trigger: record_link valid_path_kind check and same_link_key match; consumer: per-path link class and CBO-05 transfer path cost; test directed_keys_and_size_classes, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    TransferPathKind path_kind = TransferPathKind::pinned;
    /// unit bytes; source: caller measured payload class incl scales/padding; trigger: record_link positive check and same_link_key match and sample actual_bytes upper bound; consumer: per-size link class and bandwidth comparison; test directed_keys_and_size_classes, capacity_and_sample_limits, link_invalid_inputs_and_clock.
    uint64_t size_bucket_bytes = 0;
    /// unit enum; source: caller LinkKey concurrent transfer context; trigger: record_link valid_contention check and same_link_key match; consumer: contention-separated link class and CBO-05 transfer cost; test directed_keys_and_size_classes, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    ContentionRegime contention_regime = ContentionRegime::isolated;
};

/// Negotiated link facts measured/tested once per topology (§3). Stored with the link key;
/// mismatching values on later samples fail closed rather than silently reclassifying.
struct LinkCapabilities {
    /// unit bool; source: calibration probe via caller LinkCapabilities; trigger: record_link first-sample store and same_link_caps mismatch reject; consumer: LinkStats p2p_supported and CBO-05 peer path eligibility; test fixture_records_classes, directed_keys_and_size_classes, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    bool p2p_supported = false;
    /// unit bool; source: calibration probe via caller LinkCapabilities; trigger: record_link first-sample store and same_link_caps mismatch reject; consumer: LinkStats pinned_supported and CBO-05 pinned host staging eligibility; test fixture_records_classes, link_percentiles_and_aggregates, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    bool pinned_supported = false;
    /// unit generation number with 0 unknown; source: topology probe via caller LinkCapabilities; trigger: record_link first-sample store and same_link_caps mismatch reject; consumer: LinkStats export calibration context with CBO-05 confidence consumption open; test fixture_records_classes, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    uint32_t negotiated_gen = 0;
    /// unit lanes with 0 unknown; source: topology probe via caller LinkCapabilities; trigger: record_link first-sample store and same_link_caps mismatch reject; consumer: LinkStats export calibration context with CBO-05 confidence consumption open; test fixture_records_classes, fixture_dry_calibration_capabilities, link_invalid_inputs_and_clock.
    uint32_t negotiated_lanes = 0;
};

/// One completed transfer sample (after completion, never a submit-only timestamp).
struct LinkSample {
    /// unit ns since run epoch; source: caller completed transfer sample monotonic time; trigger: record_link global nondecreasing check and last_sample_ns update; consumer: last_sample_ns provenance with CBO-05 staleness policy open; test link_percentiles_and_aggregates, link_invalid_inputs_and_clock.
    uint64_t observed_ns = 0;
    /// unit bytes; source: caller completed transfer payload incl scales/padding; trigger: record_link positive and <= size_bucket_bytes check and measured_bytes and bandwidth accumulation; consumer: measured_bytes sum and per-sample bandwidth denominator; test link_percentiles_and_aggregates, missing_is_unknown_not_zero, capacity_and_sample_limits.
    uint64_t actual_bytes = 0;
    /// unit ns with zero measured valid; source: caller completed transfer duration sample; trigger: record_link latency and bandwidth sample append; consumer: latency percentiles and bandwidth denominator; test link_percentiles_and_aggregates, missing_is_unknown_not_zero, link_invalid_inputs_and_clock.
    uint64_t duration_ns = 0;
    /// unit ns; source: caller queue wait before transfer sample; trigger: record_link queue_waits sample append; consumer: queue_wait_ns_p95 and CBO-05 queue cost term; test link_percentiles_and_aggregates.
    uint64_t queue_wait_ns = 0;
    /// unit bytes; source: caller host-staged bytes per completed transfer sample; trigger: record_link saturating sum into LinkEntry; consumer: LinkStats host_stage_bytes export calibration context with CBO-05 staging cost open; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint64_t host_stage_bytes = 0;
    /// unit bytes; source: caller observed in-flight bytes at sample; trigger: record_link peak update into LinkEntry; consumer: LinkStats in_flight_bytes export calibration context with CBO-05 pressure consumption open; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint64_t in_flight_bytes = 0;
    /// unit transfers; source: caller observed active transfers at sample; trigger: record_link peak update into LinkEntry; consumer: LinkStats active_transfers export calibration context with CBO-05 contention consumption open; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint32_t active_transfers = 0;
    /// unit struct; source: caller LinkCapabilities for the link key; trigger: record_link first-sample store and same_link_caps mismatch reject; consumer: LinkStats capability fields and CBO-05 path eligibility; test fixture_records_classes, directed_keys_and_size_classes, link_invalid_inputs_and_clock.
    LinkCapabilities capabilities;
};

/// Snapshot row for one directed link class. Fields are READ-ONLY derived views consumed by
/// the CBO-05 estimator (and CBO-06/07 replay); none changes placement yet.
struct LinkStats {
    /// unit epoch; source: LinkEntry stats_epoch set from collector epoch at first insert; trigger: snapshot make_link_stats copy; consumer: find_link row validity and CBO-05 epoch validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    uint64_t stats_epoch = 0;
    /// unit hash ID; source: collector topology_hash_ set by construction or update_topology; trigger: snapshot make_link_stats copy; consumer: snapshot provenance and CBO-05 topology binding; test fixture_records_classes, topology_reset_and_layout_invalidation.
    std::string topology_hash;
    /// unit ID; source: LinkEntry key src_device_id; trigger: snapshot make_link_stats copy; consumer: find_link directed key matching and CBO-05 link lookup; test directed_keys_and_size_classes, fixture_records_classes, missing_is_unknown_not_zero.
    std::string src_device_id;
    /// unit ID; source: LinkEntry key dst_device_id; trigger: snapshot make_link_stats copy; consumer: find_link directed key matching and CBO-05 link lookup; test directed_keys_and_size_classes, fixture_records_classes, missing_is_unknown_not_zero.
    std::string dst_device_id;
    /// unit enum; source: LinkEntry key path_kind; trigger: snapshot make_link_stats copy; consumer: find_link key matching and CBO-05 transfer path cost; test directed_keys_and_size_classes, fixture_dry_calibration_capabilities.
    TransferPathKind path_kind = TransferPathKind::pinned;
    /// unit bytes; source: LinkEntry key size_bucket_bytes; trigger: snapshot make_link_stats copy; consumer: find_link key matching and bandwidth size class; test directed_keys_and_size_classes, missing_is_unknown_not_zero.
    uint64_t size_bucket_bytes = 0;
    /// unit enum; source: LinkEntry key contention_regime; trigger: snapshot make_link_stats copy; consumer: find_link key matching and contention cost separation; test directed_keys_and_size_classes, fixture_dry_calibration_capabilities.
    ContentionRegime contention_regime = ContentionRegime::isolated;
    /// unit bool; source: LinkEntry capabilities p2p_supported; trigger: snapshot make_link_stats copy; consumer: CBO-05 peer path eligibility; test fixture_records_classes, fixture_dry_calibration_capabilities, directed_keys_and_size_classes.
    bool p2p_supported = false;
    /// unit bool; source: LinkEntry capabilities pinned_supported; trigger: snapshot make_link_stats copy; consumer: CBO-05 pinned host staging eligibility; test fixture_records_classes, link_percentiles_and_aggregates, fixture_dry_calibration_capabilities.
    bool pinned_supported = false;
    /// unit generation number with 0 unknown; source: LinkEntry capabilities negotiated_gen; trigger: snapshot make_link_stats copy; consumer: export calibration context with CBO-05 confidence consumption open; test fixture_records_classes, fixture_dry_calibration_capabilities.
    uint32_t negotiated_gen = 0;
    /// unit lanes with 0 unknown; source: LinkEntry capabilities negotiated_lanes; trigger: snapshot make_link_stats copy; consumer: export calibration context with CBO-05 confidence consumption open; test fixture_records_classes, fixture_dry_calibration_capabilities.
    uint32_t negotiated_lanes = 0;
    /// unit bytes; source: LinkEntry measured_bytes saturating sum of accepted actual_bytes; trigger: record_link add_saturated and snapshot make_link_stats copy; consumer: CBO-05 bandwidth cross-check and export provenance; test link_percentiles_and_aggregates, capacity_and_sample_limits.
    uint64_t measured_bytes = 0;
    /// unit samples; source: LinkEntry latencies vector size; trigger: snapshot make_link_stats copy; consumer: valid flag and CBO-05 confidence input; test fixture_records_classes, link_percentiles_and_aggregates, missing_is_unknown_not_zero, capacity_and_sample_limits.
    uint64_t sample_count = 0;
    /// unit ns; source: nearest-rank p50 of LinkEntry latencies; trigger: snapshot make_link_stats computation; consumer: CBO-05 median latency cost; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint64_t latency_ns_p50 = 0;
    /// unit ns; source: nearest-rank p95 of LinkEntry latencies; trigger: snapshot make_link_stats computation; consumer: CBO-05 tail latency cost; test link_percentiles_and_aggregates.
    uint64_t latency_ns_p95 = 0;
    /// unit bytes/s; source: nearest-rank p50 of per-sample actual_bytes over duration_ns; trigger: snapshot make_link_stats computation; consumer: CBO-05 bandwidth cost; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    double bandwidth_bytes_per_s_p50 = 0;
    /// unit bytes/s; source: nearest-rank p10 of per-sample actual_bytes over duration_ns; trigger: snapshot make_link_stats computation; consumer: CBO-05 conservative bandwidth lower bound; test link_percentiles_and_aggregates, missing_is_unknown_not_zero, fixture_dry_calibration_capabilities.
    double bandwidth_bytes_per_s_p10 = 0;
    /// unit ns; source: nearest-rank p95 of LinkEntry queue_waits; trigger: snapshot make_link_stats computation; consumer: CBO-05 queue cost term; test link_percentiles_and_aggregates.
    uint64_t queue_wait_ns_p95 = 0;
    /// unit bytes; source: LinkEntry host_stage_bytes saturating sum; trigger: record_link add_saturated and snapshot make_link_stats copy; consumer: export calibration context with CBO-05 staging cost open; test link_percentiles_and_aggregates, fixture_records_classes.
    uint64_t host_stage_bytes = 0;
    /// unit bytes; source: LinkEntry in_flight_bytes peak; trigger: record_link max update and snapshot make_link_stats copy; consumer: export calibration context with CBO-05 pressure consumption open; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint64_t in_flight_bytes = 0;
    /// unit transfers; source: LinkEntry active_transfers peak; trigger: record_link max update and snapshot make_link_stats copy; consumer: export calibration context with CBO-05 contention consumption open; test link_percentiles_and_aggregates, missing_is_unknown_not_zero.
    uint32_t active_transfers = 0;
    /// unit ns; source: LinkEntry last_sample_ns last accepted sample observed_ns; trigger: record_link update and snapshot make_link_stats copy; consumer: snapshot provenance with CBO-05 staleness policy open; test link_percentiles_and_aggregates, link_invalid_inputs_and_clock, capacity_and_sample_limits.
    uint64_t last_sample_ns = 0;
    /// unit bool; source: derived from nonempty LinkEntry latencies; trigger: snapshot make_link_stats computation; consumer: distinguishes stored measured row from absent unknown in find_link and CBO-05; test fixture_records_classes, missing_is_unknown_not_zero.
    bool valid = false;
};

/// Kernel key from REV12 answer 2. Layout/quant/rows are explicit kernel dimensions; shape_id
/// is 0 when tensor_layout_id uniquely determines matrix dimensions, otherwise it separates
/// shapes. No per-expert timing is stored here.
struct KernelKey {
    /// unit ID; source: caller KernelKey GPU UUID or CPU NUMA node not a CUDA ordinal; trigger: record_kernel valid_kernel_key nonempty check and same_kernel_key match; consumer: per-device kernel class and find_kernel lookup; test kernel_keys_and_consistency, fixture_records_classes, missing_is_unknown_not_zero.
    std::string device_id;
    /// unit hash ID; source: caller KernelKey model hash from manifest/pack/quant/layout; trigger: record_kernel valid_kernel_key nonempty check and same_kernel_key match and invalidate_kernel_layout filter; consumer: kernel row matching and model layout switch invalidation; test kernel_keys_and_consistency, topology_reset_and_layout_invalidation, missing_is_unknown_not_zero.
    std::string model_id;
    /// unit ID; source: caller stable kernel catalog ID; trigger: record_kernel valid_kernel_key nonzero check and same_kernel_key match; consumer: kernel class separation and find_kernel lookup; test kernel_keys_and_consistency, fixture_records_classes, missing_is_unknown_not_zero.
    uint32_t kernel_id = 0;
    /// unit ID; source: caller operation catalog ID such as gemv or gemm or gather; trigger: record_kernel valid_kernel_key nonzero check and same_kernel_key match; consumer: operation class separation and kernel lookup; test kernel_keys_and_consistency, kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint32_t operation = 0;
    /// unit enum; source: caller ExpertPhase prefill or decode or verify or draft; trigger: record_kernel valid_phase check and same_kernel_key match; consumer: phase cost separation and find_kernel lookup; test kernel_keys_and_consistency, kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    ExpertPhase phase = ExpertPhase::decode;
    /// unit ID; source: caller tensor layout ID; trigger: record_kernel valid_kernel_key nonzero check and same_kernel_key match; consumer: layout class separation and find_kernel lookup; test kernel_keys_and_consistency, kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint32_t tensor_layout_id = 0;
    /// unit enum; source: caller QuantFormat quantization format; trigger: record_kernel valid_quant_format check and same_kernel_key match; consumer: quant kernel class separation and find_kernel lookup; test kernel_keys_and_consistency, fixture_records_classes, kernel_percentiles_and_rates.
    QuantFormat quant_format = QuantFormat::bf16;
    /// unit bucket ID; source: caller calibration rows bucket; trigger: record_kernel valid_kernel_key nonzero check and same_kernel_key match; consumer: rows class separation and kernel curve lookup; test kernel_keys_and_consistency, kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint32_t rows_bucket = 0;
    /// unit ID; source: caller optional shape discriminator with 0 meaning layout determines dimensions; trigger: record_kernel same_kernel_key match; consumer: shape separation in find_kernel and kernel class; test kernel_keys_and_consistency.
    uint32_t shape_id = 0;
};

/// One completed same-device kernel sample (query after completion; no synchronize is added
/// by this collector because it has no runtime hook).
struct KernelSample {
    /// unit ns; source: caller completed kernel sample monotonic time; trigger: record_kernel global nondecreasing check and last_sample_ns update; consumer: last_sample_ns provenance with CBO-05 staleness policy open; test kernel_percentiles_and_rates, kernel_keys_and_consistency, link_invalid_inputs_and_clock, capacity_and_sample_limits.
    uint64_t observed_ns = 0;
    /// unit ns with zero measured valid; source: caller completed same-device kernel duration event or device clock; trigger: record_kernel time and bandwidth and flops sample append; consumer: time percentiles and rate denominators; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint64_t duration_ns = 0;
    /// unit ns; source: caller kernel launch overhead sample; trigger: record_kernel launches sample append; consumer: KernelStats launch_ns p50 and CBO-05 launch cost term; test kernel_percentiles_and_rates.
    uint64_t launch_ns = 0;
    /// unit bytes; source: caller planned kernel workspace bytes; trigger: record_kernel first-sample store and same_kernel_fixed mismatch reject; consumer: KernelStats workspace_bytes memory accounting and CBO-05 lookup; test kernel_percentiles_and_rates, kernel_keys_and_consistency.
    uint64_t workspace_bytes = 0;
    /// unit bytes with zero measured valid; source: caller kernel payload bytes per sample; trigger: record_kernel per-sample bandwidth derivation; consumer: KernelStats bandwidth_bytes_per_s p50; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint64_t measured_bytes = 0;
    /// unit flops with zero measured valid; source: caller kernel operations count per sample; trigger: record_kernel per-sample flops rate derivation; consumer: KernelStats measured_flops_per_s p50; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint64_t measured_flops = 0;
    /// unit ratio in [0,1]; source: caller sampled occupancy ratio; trigger: record_kernel finite range check and occupancies sample append; consumer: KernelStats occupancy_ratio_sampled p50 with CBO-05 confidence consumption open; test kernel_percentiles_and_rates, kernel_keys_and_consistency, missing_is_unknown_not_zero.
    double occupancy_ratio_sampled = 0;
    /// unit ID with 0 unknown unrecorded; source: caller stable quality gate ID; trigger: record_kernel first-sample store and same_kernel_fixed mismatch reject; consumer: KernelStats quality_gate_id provenance and CBO-05 lookup_kernel rejects 0 fail-closed; test kernel_percentiles_and_rates, kernel_keys_and_consistency, missing_is_unknown_not_zero.
    uint32_t quality_gate_id = 0;
    /// unit bool; source: caller explicit kernel path support flag; trigger: record_kernel first-sample store and same_kernel_fixed mismatch reject; consumer: CBO-05 lookup_kernel rejects false and CBO-07 eligibility; test kernel_percentiles_and_rates, kernel_keys_and_consistency, missing_is_unknown_not_zero.
    bool supported = false;
    /// unit elements; source: caller matrix dimension for layout or shape disambiguation; trigger: record_kernel first-sample store and same_kernel_fixed mismatch reject; consumer: KernelStats shape identity and CBO-05 lookup; test kernel_percentiles_and_rates, kernel_keys_and_consistency, fixture_records_classes.
    uint32_t hidden_dim = 0;
    /// unit elements; source: caller matrix dimension for layout or shape disambiguation; trigger: record_kernel first-sample store and same_kernel_fixed mismatch reject; consumer: KernelStats shape identity and CBO-05 lookup; test kernel_percentiles_and_rates, kernel_keys_and_consistency, fixture_records_classes.
    uint32_t intermediate_dim = 0;
};

/// Snapshot row for one kernel measurement class; read-only view for CBO-05 estimator.
struct KernelStats {
    /// unit epoch; source: KernelEntry stats_epoch set from collector epoch at first insert; trigger: snapshot make_kernel_stats copy; consumer: find_kernel row validity and CBO-05 epoch validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    uint64_t stats_epoch = 0;
    /// unit commit ID; source: collector engine_commit_ set by construction or update_topology; trigger: snapshot make_kernel_stats copy; consumer: row binding and CBO-05 validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    std::string engine_commit;
    /// unit hash ID; source: collector topology_hash_ set by construction or update_topology; trigger: snapshot make_kernel_stats copy; consumer: row binding and CBO-05 validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    std::string topology_hash;
    /// unit ID; source: KernelEntry key device_id; trigger: snapshot make_kernel_stats copy; consumer: find_kernel key matching and per-device kernel class; test kernel_keys_and_consistency, fixture_records_classes.
    std::string device_id;
    /// unit hash ID; source: KernelEntry key model_id; trigger: snapshot make_kernel_stats copy; consumer: find_kernel key matching and layout invalidation; test kernel_keys_and_consistency, topology_reset_and_layout_invalidation.
    std::string model_id;
    /// unit ID; source: KernelEntry key kernel_id; trigger: snapshot make_kernel_stats copy; consumer: find_kernel kernel lookup; test kernel_keys_and_consistency, fixture_records_classes.
    uint32_t kernel_id = 0;
    /// unit ID; source: KernelEntry key operation; trigger: snapshot make_kernel_stats copy; consumer: find_kernel operation lookup and class separation; test kernel_keys_and_consistency, kernel_percentiles_and_rates.
    uint32_t operation = 0;
    /// unit enum; source: KernelEntry key phase; trigger: snapshot make_kernel_stats copy; consumer: find_kernel key matching and phase cost separation; test kernel_keys_and_consistency, kernel_percentiles_and_rates.
    ExpertPhase phase = ExpertPhase::decode;
    /// unit ID; source: KernelEntry key tensor_layout_id; trigger: snapshot make_kernel_stats copy; consumer: find_kernel layout matching and layout class; test kernel_keys_and_consistency, kernel_percentiles_and_rates.
    uint32_t tensor_layout_id = 0;
    /// unit enum; source: KernelEntry key quant_format; trigger: snapshot make_kernel_stats copy; consumer: find_kernel key matching and quant class separation; test kernel_keys_and_consistency, fixture_records_classes, kernel_percentiles_and_rates.
    QuantFormat quant_format = QuantFormat::bf16;
    /// unit bucket ID; source: KernelEntry key rows_bucket; trigger: snapshot make_kernel_stats copy; consumer: find_kernel matching and rows class; test kernel_keys_and_consistency, kernel_percentiles_and_rates.
    uint32_t rows_bucket = 0;
    /// unit ID; source: KernelEntry key shape_id; trigger: snapshot make_kernel_stats copy; consumer: find_kernel shape separation; test kernel_keys_and_consistency.
    uint32_t shape_id = 0;
    /// unit elements; source: KernelEntry hidden_dim fixed per key; trigger: record_kernel same_kernel_fixed store and snapshot make_kernel_stats copy; consumer: shape identity and CBO-05 lookup; test fixture_records_classes, kernel_percentiles_and_rates, kernel_keys_and_consistency.
    uint32_t hidden_dim = 0;
    /// unit elements; source: KernelEntry intermediate_dim fixed per key; trigger: record_kernel same_kernel_fixed store and snapshot make_kernel_stats copy; consumer: shape identity and CBO-05 lookup; test fixture_records_classes, kernel_percentiles_and_rates, kernel_keys_and_consistency.
    uint32_t intermediate_dim = 0;
    /// unit samples; source: KernelEntry times vector size; trigger: snapshot make_kernel_stats copy; consumer: valid flag and CBO-05 confidence input; test fixture_records_classes, kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint64_t sample_count = 0;
    /// unit ns; source: nearest-rank p50 of KernelEntry times; trigger: snapshot make_kernel_stats computation; consumer: CBO-05 median kernel cost; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    uint64_t time_ns_p50 = 0;
    /// unit ns; source: nearest-rank p95 of KernelEntry times; trigger: snapshot make_kernel_stats computation; consumer: CBO-05 tail kernel cost and guard; test kernel_percentiles_and_rates.
    uint64_t time_ns_p95 = 0;
    /// unit bytes/s; source: nearest-rank p50 of per-sample measured_bytes over duration_ns; trigger: snapshot make_kernel_stats computation; consumer: export calibration context with CBO-05 kernel cost consumption open; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    double bandwidth_bytes_per_s = 0;
    /// unit flops/s; source: nearest-rank p50 of per-sample measured_flops over duration_ns; trigger: snapshot make_kernel_stats computation; consumer: export calibration context with CBO-05 kernel cost consumption open; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    double measured_flops_per_s = 0;
    /// unit bytes; source: KernelEntry workspace_bytes fixed per key; trigger: record_kernel same_kernel_fixed store and snapshot make_kernel_stats copy; consumer: memory accounting and CBO-05 kernel lookup; test kernel_percentiles_and_rates, kernel_keys_and_consistency.
    uint64_t workspace_bytes = 0;
    /// unit ns; source: nearest-rank p50 of KernelEntry launches; trigger: snapshot make_kernel_stats computation; consumer: CBO-05 launch cost term; test kernel_percentiles_and_rates.
    uint64_t launch_ns = 0;
    /// unit ratio in [0,1]; source: nearest-rank p50 of KernelEntry occupancies; trigger: snapshot make_kernel_stats computation; consumer: export calibration context with CBO-05 confidence consumption open; test kernel_percentiles_and_rates, missing_is_unknown_not_zero.
    double occupancy_ratio_sampled = 0;
    /// unit ID with 0 unknown unrecorded; source: KernelEntry quality_gate_id fixed per key; trigger: record_kernel same_kernel_fixed store and snapshot make_kernel_stats copy; consumer: CBO-05 lookup_kernel rejects 0 fail-closed; test kernel_percentiles_and_rates, kernel_keys_and_consistency, missing_is_unknown_not_zero.
    uint32_t quality_gate_id = 0;
    /// unit bool; source: KernelEntry supported fixed per key; trigger: record_kernel same_kernel_fixed store and snapshot make_kernel_stats copy; consumer: CBO-05 lookup_kernel rejects false and CBO-07 eligibility; test kernel_percentiles_and_rates, kernel_keys_and_consistency, missing_is_unknown_not_zero.
    bool supported = false;
    /// unit ns; source: KernelEntry last_sample_ns last accepted sample observed_ns; trigger: record_kernel update and snapshot make_kernel_stats copy; consumer: snapshot export provenance with CBO-05 staleness policy open; test kernel_percentiles_and_rates, kernel_keys_and_consistency, capacity_and_sample_limits.
    uint64_t last_sample_ns = 0;
    /// unit bool; source: derived from nonempty KernelEntry times; trigger: snapshot make_kernel_stats computation; consumer: distinguishes stored measured row from absent unknown in find_kernel and CBO-05; test fixture_records_classes, missing_is_unknown_not_zero.
    bool valid = false;
};

/// Collector construction metadata and explicit bounded capacities. Capacity is set from
/// actually available host resources by the caller; no hidden MiB/percentage default exists.
struct SystemStatsConfig {
    /// unit hash ID; source: caller config topology hash; trigger: constructor nonempty validation and update_topology comparison; consumer: collector topology_hash_ snapshot metadata and row invalidation; test config_validation_and_snapshot_immutability, fixture_records_classes, topology_reset_and_layout_invalidation.
    std::string topology_hash;
    /// unit commit ID; source: caller config engine commit; trigger: constructor nonempty validation and update_topology comparison; consumer: collector engine_commit_ snapshot metadata and row invalidation; test config_validation_and_snapshot_immutability, fixture_records_classes, topology_reset_and_layout_invalidation.
    std::string engine_commit;
    /// unit rows; source: caller config bound from available host resources; trigger: constructor positive check and links_.reserve and record_link row limit; consumer: fail-closed link row cap with overflow increment; test config_validation_and_snapshot_immutability, capacity_and_sample_limits.
    size_t link_capacity = 0;
    /// unit rows; source: caller config bound from available host resources; trigger: constructor positive check and kernels_.reserve and record_kernel row limit; consumer: fail-closed kernel row cap with overflow increment; test config_validation_and_snapshot_immutability, capacity_and_sample_limits.
    size_t kernel_capacity = 0;
    /// unit samples; source: caller config bound per key; trigger: constructor positive check and record_link and record_kernel per-key size limit; consumer: fail-closed per-key sample cap with overflow increment; test config_validation_and_snapshot_immutability, capacity_and_sample_limits.
    size_t samples_per_key = 0;
};

/// Immutable snapshot copy; const members prevent mutation through the snapshot.
struct SystemStatsSnapshot {
    /// unit count; source: collector generation_ incremented by snapshot; trigger: collector snapshot call and SystemStatsSnapshot construction; consumer: snapshot provenance and monotonic generation check; test fixture_records_classes, topology_reset_and_layout_invalidation, config_validation_and_snapshot_immutability.
    const uint64_t generation;
    /// unit epoch; source: collector epoch_ copied by snapshot; trigger: reset or update_topology increment and snapshot construction; consumer: row matching and CBO-05 validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    const uint64_t stats_epoch;
    /// unit count; source: collector overflow_ saturated counter copied by snapshot; trigger: capacity or sample limit or counter overflow and snapshot construction; consumer: CBO-05 estimator and replay reject non-zero fail-closed; test fixture_records_classes, capacity_and_sample_limits, topology_reset_and_layout_invalidation, link_invalid_inputs_and_clock.
    const uint64_t overflow_count;
    /// unit hash ID; source: collector topology_hash_ copied at snapshot; trigger: snapshot construction; consumer: row binding and CBO-05 validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    const std::string topology_hash;
    /// unit commit ID; source: collector engine_commit_ copied at snapshot; trigger: snapshot construction; consumer: row binding and CBO-05 validation; test fixture_records_classes, topology_reset_and_layout_invalidation.
    const std::string engine_commit;
    /// unit rows; source: make_link_stats copies of LinkEntry rows; trigger: collector snapshot call; consumer: find_link lookup and CBO-05 link estimator; test fixture_records_classes, missing_is_unknown_not_zero.
    const std::vector<LinkStats> links;
    /// unit rows; source: make_kernel_stats copies of KernelEntry rows; trigger: collector snapshot call; consumer: find_kernel lookup and CBO-05 kernel estimator; test fixture_records_classes, missing_is_unknown_not_zero.
    const std::vector<KernelStats> kernels;

    SystemStatsSnapshot(uint64_t generation_, uint64_t stats_epoch_, uint64_t overflow_count_,
                        std::string topology_hash_, std::string engine_commit_,
                        std::vector<LinkStats> links_, std::vector<KernelStats> kernels_);
};

/// Look up a stored row by exact key. nullptr means unknown/unmeasured (not zero cost).
const LinkStats* find_link(const SystemStatsSnapshot& snapshot, const LinkKey& key);
const KernelStats* find_kernel(const SystemStatsSnapshot& snapshot, const KernelKey& key);

/// Bounded single-owner collector (mutex for safe snapshots/tests). No runtime hook, no CUDA,
/// no placement effect. Record methods validate before mutating and fail closed on invalid
/// input, capacity exhaustion, per-key sample exhaustion or inconsistent fixed attributes.
class SystemStatsCollector final {
public:
    /// Throws std::invalid_argument for empty topology/engine ids or zero capacities.
    explicit SystemStatsCollector(SystemStatsConfig config);

    /// Record one completed directed transfer sample. Link key contains no layout/quant/rows.
    bool record_link(const LinkKey& key, const LinkSample& sample);
    /// Record one completed same-device kernel sample.
    bool record_kernel(const KernelKey& key, const KernelSample& sample);

    /// Immutable snapshot; increments generation (saturates with overflow warning).
    SystemStatsSnapshot snapshot();
    /// Discard all rows, increment stats_epoch, clear generation/overflow. Keeps metadata.
    void reset();
    /// Change topology/engine metadata. If either differs, clears all rows, increments
    /// stats_epoch and returns true (old measurements become unknown). Same values are a
    /// no-op returning false.
    bool update_topology(const std::string& topology_hash, const std::string& engine_commit);
    /// Drop kernel rows for one model_id (layout/model switch); links and other models stay.
    /// Returns true if any row was removed. Epoch stays; lookup already keys model/layout.
    bool invalidate_kernel_layout(const std::string& model_id);

    /// Object plus reserved row/sample storage; excludes snapshots. Test/host accounting.
    size_t allocated_bytes() const;
    /// Schema identifier for report/export headers.
    static const char* schema_version();

private:
    struct LinkEntry {
        LinkKey key;
        uint64_t stats_epoch = 0;
        LinkCapabilities capabilities;
        uint64_t measured_bytes = 0;
        uint64_t host_stage_bytes = 0;
        uint64_t in_flight_bytes = 0;
        uint32_t active_transfers = 0;
        uint64_t last_sample_ns = 0;
        std::vector<uint64_t> latencies;
        std::vector<uint64_t> queue_waits;
        std::vector<double> bandwidths;
    };

    struct KernelEntry {
        KernelKey key;
        uint64_t stats_epoch = 0;
        uint64_t workspace_bytes = 0;
        uint32_t quality_gate_id = 0;
        bool supported = false;
        uint32_t hidden_dim = 0;
        uint32_t intermediate_dim = 0;
        uint64_t last_sample_ns = 0;
        std::vector<uint64_t> times;
        std::vector<uint64_t> launches;
        std::vector<double> bandwidths;
        std::vector<double> flops_rates;
        std::vector<double> occupancies;
    };

    static bool valid_link_key(const LinkKey& key);
    static bool valid_link_sample(const LinkKey& key, const LinkSample& sample);
    static bool valid_kernel_key(const KernelKey& key);
    static bool valid_kernel_sample(const KernelSample& sample);
    static bool valid_phase(ExpertPhase phase);
    static bool valid_path_kind(TransferPathKind kind);
    static bool valid_contention(ContentionRegime regime);
    static bool valid_quant_format(QuantFormat format);
    static bool same_link_key(const LinkEntry& entry, const LinkKey& key);
    static bool same_kernel_key(const KernelEntry& entry, const KernelKey& key);
    static bool same_link_caps(const LinkCapabilities& a, const LinkCapabilities& b);
    static bool same_kernel_fixed(const KernelEntry& entry, const KernelSample& sample);

    LinkEntry* find_link_entry(const LinkKey& key);
    KernelEntry* find_kernel_entry(const KernelKey& key);
    void note_overflow();
    LinkStats make_link_stats(const LinkEntry& entry) const;
    KernelStats make_kernel_stats(const KernelEntry& entry) const;

    std::string topology_hash_;
    std::string engine_commit_;
    size_t link_capacity_;
    size_t kernel_capacity_;
    size_t samples_per_key_;
    std::vector<LinkEntry> links_;
    std::vector<KernelEntry> kernels_;
    mutable std::mutex mutex_;
    uint64_t epoch_ = 0;
    uint64_t generation_ = 0;
    uint64_t overflow_ = 0;
    uint64_t last_sample_ns_ = 0;
    bool have_sample_time_ = false;
};

}  // namespace basalt::core
