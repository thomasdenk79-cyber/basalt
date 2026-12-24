// include/basalt/core/cbo03_passive_ingress.hpp - bounded, dry-only CBO-03 passive
// ingress ring and completed-transfer/kernel records for the accepted host
// SystemStatsCollector.
//
// Partial CBO-03 offline CPU-only step (REV12 answers 1/2/4/6). This module is NOT
// wired into any engine/serving path: it makes no CUDA call, adds no profiler or
// dependency, performs no hot-path mutex/lock, blocking synchronization, heap
// allocation, logging or I/O inside the recording path, changes no
// placement/residency behavior and makes no hardware, calibration or TPS claim. The
// deferred Cbo03EwmaAccumulator stays unwired; the safe-point drain feeds only the
// accepted SystemStatsCollector and one accepted completion produces exactly one
// record.
//
// Lock-free ingress contract (single producer / single consumer, SPSC):
// - The caller constructs one Cbo03PassiveIngress at a safe point with bounded link
//   and kernel capacities derived from actually available host memory. Storage is
//   preallocated in the constructor (vectors reserved and sized once); there is no
//   fixed MiB/percentage default and a zero capacity is rejected.
// - One producer thread/stream-local call site calls push_link() / push_kernel();
//   one control owner calls drain_links() / drain_kernels() at safe points. Multiple
//   producers, multiple concurrent drains or mutation of a record buffer returned
//   from a ring slot are outside the contract. stats()/pending_*() are read-only and
//   may be called from either side.
// - Producer writes the POD record into slot head % capacity, then publishes with a
//   release store of link_head_/kernel_head_. Consumer loads head with acquire, copies
//   the slot, then frees the slot with a release store of tail. Producer loads tail
//   with acquire before reusing a slot. A slot is never overwritten before the
//   consumer advanced tail past it; copying the slot copies the full POD value.
// - head/tail are monotonic uint64 counters and never wrap. At UINT64_MAX further
//   pushes fail closed as dropped_full (slot index arithmetic cannot wrap). Full
//   means head - tail >= capacity: push increments the matching dropped counter and
//   returns immediately. Invalid records are rejected before the full check and
//   increment the matching rejected counter. Drop/rejection counters saturate at
//   UINT64_MAX (never wrap) through cbo03_ingress_saturating_increment().
// - drain_* processes at most max_records oldest records in FIFO order (max_records
//   == 0 is a no-op) and always advances tail after copying a slot, even when the
//   accepted collector refuses the record (counted in collector_rejected), so one
//   refused record cannot stall the ring. Validation/normalization/caps/clock and
//   fixed-attribute checks remain authoritative in SystemStatsCollector; ingress
//   performs only fail-closed structural checks so unknown/invalid samples never
//   enter the ring.
//
// Timing contract (spec §3):
// - A record carries only an already-completed observation: observed_ns is the
//   monotonic completion observation time and duration_ns is a completed same-device
//   sampled CUDA event elapsed duration or a host-observed completion duration
//   obtained at an existing completion/safe point. duration_source must be
//   explicitly same_device_event or host_observed_completion; unknown, out-of-range,
//   timing-disabled event values and cross-device elapsed subtraction are not
//   representable and are rejected fail-closed.
// - Queue submit and completion are kept separate: queue_wait_ns is reported in its
//   own sample field and is never derived by subtracting timestamps across devices;
//   queue-submit timestamps have no accepted collector reader and are deliberately not
//   stored (REV12 answer 4). A record never claims a timing-disabled event as zero
//   duration and no cudaDeviceSynchronize is added. Any cudaEventElapsedTime/query
//   call may only occur at the existing observation point or an approved safe-point
//   drain, never inside the ring write path; the ring code here contains no CUDA
//   calls at all.
//
// Size classes (REV12 answer 2): no hard-coded bucket thresholds or constants exist
// in this module; callers supply the measured/calibration size_bucket_bytes key class
// and the separate actual_bytes sample value, and ingress rejects actual_bytes == 0
// or actual_bytes > size_bucket_bytes fail-closed.
//
// Field-use contract (REV12 answer 4): every public field below documents its class,
// source/update trigger, unit, reader/consumer, resulting decision and test. Fields
// without a concrete reader/consumer are not stored. Age-based staleness rejection is
// NOT implemented here (sample-age policy remains an open flagged decision); the
// accepted estimator already rejects nonzero collector overflow_count and
// stale_generation, and drain classifies collector refusal explicitly.
#pragma once

#include "basalt/core/system_stats.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// Schema identifier for this passive ingress ring/record contract.
const char* cbo03_passive_ingress_schema_version();

/// Saturating uint64 counter increment shared by ingress drop/reject/refusal counters.
/// Returns value < UINT64_MAX ? value + 1 : UINT64_MAX; never wraps. Exposed for
/// direct boundary tests of the saturation contract.

uint64_t cbo03_ingress_saturating_increment(uint64_t value);

/// Maximum canonical byte storage for one fixed ingress token including NUL.
constexpr size_t kCbo03IngressTokenBytes = 64;

/// Fixed canonical token for a stable device/model identity carried in a POD ingress
/// record without heap allocation. Not a hostname or prompt/path.
struct Cbo03IngressToken {
    /// unit ASCII token; source: caller stable device/model identity (GPU UUID, CPU
    /// NUMA node or pack model hash, not a CUDA ordinal/hostname); trigger: push_*
    /// valid_ingress_token requires nonempty NUL-terminated canonical bytes from
    /// [A-Za-z0-9._:-] with zero tail; consumer: drain converts to LinkKey/KernelKey
    /// string key; test: token_validation_and_record_rejection,
    /// drain_maps_fields.
    char bytes[kCbo03IngressTokenBytes] = {};
};

/// Explicit provenance of a completed duration sample. Unknown (0), timing-disabled
/// events and cross-device elapsed subtraction are not valid values.
enum class Cbo03DurationSource : uint8_t {
    /// Invalid/unset; push_* rejects the record fail-closed.
    unknown = 0,
    /// Same-device sampled CUDA event duration obtained after completion at an
    /// existing observation point (no added device synchronize).
    same_device_event = 1,
    /// Host-observed completion duration at an existing completion/safe point.
    host_observed_completion = 2,
};

/// Result of one ingress push. accepted: record validated and published; dropped_full:
/// ring full or monotonic head exhausted, dropped counter incremented; rejected_invalid:
/// structural validation failed, rejected counter incremented and ring untouched.
enum class Cbo03PushResult : uint8_t {
    accepted = 0,
    dropped_full = 1,
    rejected_invalid = 2,
};

/// Bounded ingress record for one completed directed link transfer. The fields map
/// one-to-one onto accepted LinkKey/LinkSample fields; layout/quant/rows stay out of
/// the link key (they belong to the call context/kernel key). POD and trivially
/// copyable so it can live in the preallocated lock-free ring.
struct Cbo03LinkRecord {
    /// unit ID; class key; source: caller directed link source device (stable UUID or
    /// CPU NUMA node, not CUDA ordinal); trigger: push_link valid token/non-equal
    /// check; consumer: drain LinkKey.src_device_id / directed link class; test:
    /// token_validation_and_record_rejection, drain_maps_fields.
    Cbo03IngressToken src_device_id;
    /// unit ID; class key; source: caller directed link destination device; trigger:
    /// push_link valid token/distinct-from-src check; consumer: drain
    /// LinkKey.dst_device_id / directed link class; test:
    /// token_validation_and_record_rejection, drain_maps_fields.
    Cbo03IngressToken dst_device_id;
    /// unit enum; class key; source: caller observed staging path kind; trigger:
    /// push_link valid_ingress_path_kind; consumer: drain LinkKey.path_kind / per-path
    /// transfer class; test: link_record_validation, drain_maps_fields.
    TransferPathKind path_kind = TransferPathKind::pinned;
    /// unit bytes; class key (payload size class including scales/padding); source:
    /// caller measured payload class; trigger: push_link positive check and
    /// actual_bytes <= size_bucket_bytes bound; consumer: drain LinkKey.size_bucket_bytes
    /// / size class separation (distinct from actual_bytes); test:
    /// link_record_validation, key_split_bucket_direction_contention_path_and_kernel_quant.
    uint64_t size_bucket_bytes = 0;
    /// unit enum; class key; source: caller observed concurrent transfer context;
    /// trigger: push_link valid_ingress_contention; consumer: drain
    /// LinkKey.contention_regime / contention-separated link class; test:
    /// link_record_validation, drain_maps_fields.
    ContentionRegime contention_regime = ContentionRegime::isolated;
    /// unit ns since run epoch; class sample; source: caller monotonic completion
    /// observation time at existing completion/safe point; trigger: push_link
    /// structural check then collector record_link global nondecreasing clock check;
    /// consumer: drain LinkSample.observed_ns -> LinkStats.last_sample_ns provenance
    /// (sample-age staleness policy open); test: drain_maps_fields,
    /// drain_collector_refusal_and_clock_mismatch.
    uint64_t observed_ns = 0;
    /// unit bytes; class sample; source: caller actual transferred payload bytes
    /// including scales/padding for this completion; trigger: push_link positive and
    /// <= size_bucket_bytes check; consumer: drain LinkSample.actual_bytes ->
    /// LinkStats.measured_bytes sum and per-sample bandwidth denominator; test:
    /// link_record_validation, key_split_bucket_direction_contention_path_and_kernel_quant.
    uint64_t actual_bytes = 0;
    /// unit ns with zero measured valid; class sample; source: caller completed
    /// same-device sampled event or host-observed completion duration selected by
    /// duration_source; trigger: push_link valid duration_source; consumer: drain
    /// LinkSample.duration_ns -> LinkStats.latency_ns_p50/p95 and bandwidth; test:
    /// link_record_validation, timing_source_contract, drain_maps_fields.
    uint64_t duration_ns = 0;
    /// unit ns; class sample; source: caller queue wait before the transfer, kept
    /// separate from completion/duration timestamps and never cross-device elapsed
    /// subtraction; trigger: push_link structural accept; consumer: drain
    /// LinkSample.queue_wait_ns -> LinkStats.queue_wait_ns_p95 -> CBO-05 queue cost
    /// term; test: link_record_validation, drain_maps_fields.
    uint64_t queue_wait_ns = 0;
    /// unit bytes; class sample; source: caller host-staged bytes for this completed
    /// transfer; trigger: push_link structural accept; consumer: drain
    /// LinkSample.host_stage_bytes -> LinkStats.host_stage_bytes saturating sum
    /// (staging cost context); test: drain_maps_fields.
    uint64_t host_stage_bytes = 0;
    /// unit bytes; class sample; source: caller observed in-flight bytes at sample;
    /// trigger: push_link structural accept; consumer: drain LinkSample.in_flight_bytes
    /// -> LinkStats.in_flight_bytes peak (pressure context); test:
    /// drain_maps_fields.
    uint64_t in_flight_bytes = 0;
    /// unit transfers; class sample; source: caller observed active transfers at
    /// sample; trigger: push_link structural accept; consumer: drain
    /// LinkSample.active_transfers -> LinkStats.active_transfers peak (contention
    /// context); test: drain_maps_fields.
    uint32_t active_transfers = 0;
    /// unit enum; class provenance gate; source: caller explicit observation source
    /// for duration_ns; trigger: push_link requires same_device_event or
    /// host_observed_completion, rejects unknown/out-of-range; consumer: drain gate
    /// before LinkSample.duration_ns reaches collector (no CUDA call in ring); test:
    /// timing_source_contract, link_record_validation.
    Cbo03DurationSource duration_source = Cbo03DurationSource::unknown;
    /// unit struct; class fixed per link key; source: caller topology/calibration
    /// probe LinkCapabilities; trigger: push_link structural accept then collector
    /// first-sample store and same-link-caps mismatch fail-closed; consumer: drain
    /// LinkSample.capabilities -> LinkStats p2p/pinned/negotiated path eligibility; test:
    /// drain_collector_refusal_and_clock_mismatch, drain_maps_fields.
    LinkCapabilities capabilities;
};

/// Bounded ingress record for one completed same-device kernel sample. Fields map
/// one-to-one onto accepted KernelKey/KernelSample fields.
struct Cbo03KernelRecord {
    /// unit ID; class key; source: caller kernel device (stable UUID/NUMA, not CUDA
    /// ordinal); trigger: push_kernel valid token; consumer: drain
    /// KernelKey.device_id / per-device kernel class; test:
    /// token_validation_and_record_rejection, drain_maps_fields.
    Cbo03IngressToken device_id;
    /// unit pack/model hash ID; class key; source: caller model_id hash from
    /// pack/manifest/quant/layout (not bare model name); trigger: push_kernel valid
    /// token; consumer: drain KernelKey.model_id / model-layout separation and
    /// invalidation; test: token_validation_and_record_rejection,
    /// drain_maps_fields.
    Cbo03IngressToken model_id;
    /// unit ID; class key; source: caller stable kernel catalog ID; trigger:
    /// push_kernel nonzero check; consumer: drain KernelKey.kernel_id / kernel class;
    /// test: kernel_record_validation, drain_maps_fields.
    uint32_t kernel_id = 0;
    /// unit ID; class key; source: caller operation catalog ID (e.g. gemv/gemm/gather
    /// encoded by caller); trigger: push_kernel nonzero check; consumer: drain
    /// KernelKey.operation / operation class; test: kernel_record_validation,
    /// drain_maps_fields.
    uint32_t operation = 0;
    /// unit enum; class key; source: caller execution phase; trigger: push_kernel
    /// valid_ingress_phase; consumer: drain KernelKey.phase / phase cost separation;
    /// test: kernel_record_validation, drain_maps_fields.
    ExpertPhase phase = ExpertPhase::decode;
    /// unit ID; class key; source: caller tensor layout ID; trigger: push_kernel
    /// nonzero check; consumer: drain KernelKey.tensor_layout_id / layout class; test:
    /// kernel_record_validation, drain_maps_fields.
    uint32_t tensor_layout_id = 0;
    /// unit enum; class key; source: caller quant format; trigger: push_kernel
    /// valid_ingress_quant_format; consumer: drain KernelKey.quant_format / quant
    /// class; test: kernel_record_validation, drain_maps_fields.
    QuantFormat quant_format = QuantFormat::bf16;
    /// unit bucket ID; class key; source: caller rows bucket; trigger: push_kernel
    /// nonzero check; consumer: drain KernelKey.rows_bucket / rows class; test:
    /// kernel_record_validation, drain_maps_fields.
    uint32_t rows_bucket = 0;
    /// unit ID; class key (0 means layout determines matrix dimensions); source:
    /// caller optional shape discriminator; trigger: push_kernel structural accept;
    /// consumer: drain KernelKey.shape_id / shape class separation; test:
    /// kernel_record_validation, drain_maps_fields.
    uint32_t shape_id = 0;
    /// unit ns since run epoch; class sample; source: caller monotonic completion
    /// observation time; trigger: push_kernel structural check then collector
    /// record_kernel global nondecreasing clock check; consumer: drain
    /// KernelSample.observed_ns -> KernelStats.last_sample_ns provenance (sample-age
    /// policy open); test: drain_maps_fields,
    /// drain_collector_refusal_and_clock_mismatch.
    uint64_t observed_ns = 0;
    /// unit ns with zero measured valid; class sample; source: caller completed
    /// same-device sampled event or host-observed completion duration selected by
    /// duration_source; trigger: push_kernel valid duration_source; consumer: drain
    /// KernelSample.duration_ns -> KernelStats.time_ns_p50/p95 and rate denominators;
    /// test: timing_source_contract, drain_maps_fields.
    uint64_t duration_ns = 0;
    /// unit ns; class sample; source: caller kernel launch overhead sample; trigger:
    /// push_kernel structural accept; consumer: drain KernelSample.launch_ns ->
    /// KernelStats.launch_ns p50 -> CBO-05 launch cost term; test:
    /// drain_maps_fields.
    uint64_t launch_ns = 0;
    /// unit bytes; class fixed per key/sample; source: caller planned kernel
    /// workspace bytes; trigger: push_kernel structural accept then collector
    /// same-kernel-fixed mismatch rejection; consumer: drain
    /// KernelSample.workspace_bytes -> KernelStats.workspace_bytes memory accounting;
    /// test: drain_maps_fields, drain_collector_refusal_and_clock_mismatch.
    uint64_t workspace_bytes = 0;
    /// unit bytes with zero measured valid; class sample; source: caller kernel
    /// payload bytes per sample; trigger: push_kernel structural accept; consumer:
    /// drain KernelSample.measured_bytes -> KernelStats.bandwidth_bytes_per_s p50;
    /// test: drain_maps_fields.
    uint64_t measured_bytes = 0;
    /// unit flops with zero measured valid; class sample; source: caller kernel
    /// operations count per sample; trigger: push_kernel structural accept; consumer:
    /// drain KernelSample.measured_flops -> KernelStats.measured_flops_per_s p50;
    /// test: drain_maps_fields.
    uint64_t measured_flops = 0;
    /// unit ratio in [0,1]; class sample; source: caller sampled occupancy ratio;
    /// trigger: push_kernel finite range check then collector check; consumer: drain
    /// KernelSample.occupancy_ratio_sampled -> KernelStats.occupancy_ratio_sampled
    /// p50 calibration context; test: kernel_record_validation,
    /// drain_maps_fields.
    double occupancy_ratio_sampled = 0.0;
    /// unit ID (0 unknown/unverified); class fixed per key; source: caller stable
    /// quality gate ID; trigger: push_kernel requires nonzero verified quality gate
    /// (no quality threshold/acceptance policy is decided in ingress); consumer: drain
    /// KernelSample.quality_gate_id -> KernelStats.quality_gate_id provenance; test:
    /// kernel_record_validation, drain_maps_fields.
    uint32_t quality_gate_id = 0;
    /// unit bool; class fixed per key; source: caller explicit kernel path support
    /// flag; trigger: push_kernel structural accept then collector fixed-attribute
    /// tracking; consumer: drain KernelSample.supported -> KernelStats.supported
    /// eligibility (estimator rejects false); test: kernel_record_validation,
    /// drain_maps_fields.
    bool supported = false;
    /// unit elements; class fixed per key; source: caller matrix hidden dimension;
    /// trigger: push_kernel positive check; consumer: drain KernelSample.hidden_dim ->
    /// KernelStats.hidden_dim shape identity; test: kernel_record_validation,
    /// drain_maps_fields.
    uint32_t hidden_dim = 0;
    /// unit elements; class fixed per key; source: caller matrix intermediate
    /// dimension; trigger: push_kernel positive check; consumer: drain
    /// KernelSample.intermediate_dim -> KernelStats.intermediate_dim shape identity;
    /// test: kernel_record_validation, drain_maps_fields.
    uint32_t intermediate_dim = 0;
    /// unit enum; class provenance gate; source: caller explicit observation source
    /// for duration_ns; trigger: push_kernel requires same_device_event or
    /// host_observed_completion, rejects unknown/out-of-range; consumer: drain gate
    /// before KernelSample.duration_ns reaches collector (no CUDA call in ring); test:
    /// timing_source_contract, kernel_record_validation.
    Cbo03DurationSource duration_source = Cbo03DurationSource::unknown;
};

/// Caller-owned bounded capacities. Zero means invalid (no hidden default); callers
/// derive capacities from actually available host resources at run start.
struct Cbo03PassiveIngressConfig {
    /// unit slots; class capacity; source: caller bounded host-memory budget; trigger:
    /// constructor nonzero check and preallocation; consumer: ring full/drop
    /// decision; test: schema_config_and_allocated_bytes,
    /// ring_capacity_drop_and_reuse.
    size_t link_capacity = 0;
    /// unit slots; class capacity; source: caller bounded host-memory budget; trigger:
    /// constructor nonzero check and preallocation; consumer: ring full/drop
    /// decision; test: schema_config_and_allocated_bytes,
    /// ring_capacity_drop_and_reuse.
    size_t kernel_capacity = 0;
};

/// Saturating diagnostic counters for one ingress instance. All counters are
/// monotonic, saturate at UINT64_MAX and never change engine behavior; they exist for
/// owner budget/drop diagnostics and tests.
struct Cbo03PassiveIngressStats {
    /// unit events; source: push_link full/head-exhausted path; trigger: matching
    /// push dropped_full; consumer: budget/drop diagnostic reporting (never engine
    /// policy); test: ring_capacity_drop_and_reuse,
    /// counter_increments_and_saturating_increment.
    uint64_t links_dropped = 0;
    /// unit events; source: push_link structural validation failure; trigger:
    /// matching push rejected_invalid; consumer: budget/producer-bug diagnostic; test:
    /// link_record_validation, token_validation_and_record_rejection.
    uint64_t links_rejected = 0;
    /// unit events; source: drain_links collector refusal; trigger: collector
    /// record_link returns false; consumer: calibration-input quality diagnostic; test:
    /// drain_collector_refusal_and_clock_mismatch.
    uint64_t links_collector_rejected = 0;
    /// unit events; source: push_kernel full/head-exhausted path; trigger: matching
    /// push dropped_full; consumer: budget/drop diagnostic reporting (never engine
    /// policy); test: ring_capacity_drop_and_reuse,
    /// counter_increments_and_saturating_increment.
    uint64_t kernels_dropped = 0;
    /// unit events; source: push_kernel structural validation failure; trigger:
    /// matching push rejected_invalid; consumer: budget/producer-bug diagnostic; test:
    /// kernel_record_validation, token_validation_and_record_rejection.
    uint64_t kernels_rejected = 0;
    /// unit events; source: drain_kernels collector refusal; trigger: collector
    /// record_kernel returns false; consumer: calibration-input quality diagnostic;
    /// test: drain_collector_refusal_and_clock_mismatch.
    uint64_t kernels_collector_rejected = 0;
};

/// Bounded single-producer/single-consumer passive ingress for completed link and
/// kernel samples. No CUDA, mutex, allocation, logging or I/O in push paths; storage
/// is preallocated in the constructor and drained only at safe points.
class Cbo03PassiveIngress final {
public:
    /// Allocate bounded ring storage. Throws std::invalid_argument for a zero
    /// link_capacity or kernel_capacity; no hidden default or percentage exists.
    explicit Cbo03PassiveIngress(const Cbo03PassiveIngressConfig& config);

    /// Producer-only: validate and enqueue one completed link record. Invalid records
    /// are rejected fail-closed before the full check and never touch the ring; full
    /// rings drop without blocking. Returns accepted/dropped_full/rejected_invalid.
    Cbo03PushResult push_link(const Cbo03LinkRecord& record);

    /// Producer-only: validate and enqueue one completed kernel record.
    Cbo03PushResult push_kernel(const Cbo03KernelRecord& record);

    /// Consumer-only safe-point drain: map up to max_records oldest valid link
    /// records into the accepted collector. Each copied slot is popped even if the
    /// collector refuses it (counted in links_collector_rejected). Returns number of
    /// slots processed. The collector owns all semantic validation and rows.
    size_t drain_links(SystemStatsCollector& collector, size_t max_records);

    /// Consumer-only safe-point drain for kernel records.
    size_t drain_kernels(SystemStatsCollector& collector, size_t max_records);

    /// Read-only pending slot count for the link ring (diagnostic, bounded by
    /// capacity; concurrent snapshot may lag producer/consumer).
    uint64_t pending_links() const;
    /// Read-only pending slot count for the kernel ring.
    uint64_t pending_kernels() const;

    /// Read-only saturating drop/rejection/refusal counters. Each counter is
    /// individually monotonic; a concurrent stats() read may observe different
    /// counters at slightly different instants (diagnostic only).
    Cbo03PassiveIngressStats stats() const;

    /// Preallocated slot storage plus object state (bytes; no snapshot/allocation
    /// bookkeeping). Saturates on size overflow.
    size_t allocated_bytes() const;

    /// Schema identifier for this ingress contract.
    static const char* schema_version();

private:
    size_t link_capacity_ = 0;
    size_t kernel_capacity_ = 0;
    std::vector<Cbo03LinkRecord> link_slots_;
    std::vector<Cbo03KernelRecord> kernel_slots_;
    std::atomic<uint64_t> link_head_{0};
    std::atomic<uint64_t> link_tail_{0};
    std::atomic<uint64_t> kernel_head_{0};
    std::atomic<uint64_t> kernel_tail_{0};
    std::atomic<uint64_t> links_dropped_{0};
    std::atomic<uint64_t> links_rejected_{0};
    std::atomic<uint64_t> links_collector_rejected_{0};
    std::atomic<uint64_t> kernels_dropped_{0};
    std::atomic<uint64_t> kernels_rejected_{0};
    std::atomic<uint64_t> kernels_collector_rejected_{0};
};

}  // namespace basalt::core
