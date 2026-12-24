// include/basalt/core/qwen4_measured_cost_input.hpp - bounded canonical JSON
// input codec for the CBO-06 Qwen4 measured-cost adapter/CLI.
//
// Host-only, offline, CPU-only codec over the accepted Qwen4TierViewInput,
// Qwen4MeasuredCostConfig and SnapshotExpectation fields. The accepted adapter,
// measured-cost builder, report renderer and snapshot CSV codecs remain the
// only trust path; this file only carries schema/type/canonical JSON shape and
// explicit byte/array/string bounds. No policy default, threshold, runtime hook,
// allocator callback, hardware or throughput claim is added.
#pragma once

#include "basalt/core/qwen4_measured_cost.hpp"
#include "basalt/core/stats_snapshot_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// Schema identifier for the canonical measured-cost input bundle.
const char* qwen4_measured_cost_input_schema_version();

/// Fixed maximum JSON nesting depth accepted by the codec-local reader.
inline constexpr size_t kQwen4MeasuredCostInputMaxDepth = 8;

/// One canonical input bundle: owner view (without the runtime allocator
/// callback), mandatory measured-cost config and the snapshot identity/
/// expectation fields consumed by the accepted CSV importers and report builder.
struct Qwen4MeasuredCostInputBundle {
    /// §8.4 owner input view without runtime allocator callback; unit: Qwen4TierViewInput struct; source: caller-provided owner placement/generation/usage view; trigger: render/decode of root owner object; consumer: qwen4_measured_cost_cli bundle decode and build_qwen4_measured_cost_plan owner input; decision: canonical JSON input bundle field; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    Qwen4TierViewInput owner;
    /// §8.4 measured-cost configuration; unit: Qwen4MeasuredCostConfig struct; source: caller-provided estimator/demand/plan/route-template configuration; trigger: render/decode of root config object; consumer: build_qwen4_measured_cost_plan config input and qwen4_measured_cost_cli report renderer; decision: canonical JSON input bundle field; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    Qwen4MeasuredCostConfig config;
    /// §8.4 snapshot identity expectation; unit: SnapshotIdentity struct; source: caller-provided snapshot identity fields; trigger: render/decode of snapshots.identity object; consumer: qwen4_measured_cost_cli snapshot model_id cross-check and SnapshotExpectation identity for expert/system CSV import; decision: canonical JSON input bundle field; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    SnapshotIdentity snapshot_identity;
    /// §8.4 expected expert snapshot stats epoch; unit: epoch counter; source: caller explicit expected expert snapshot epoch; trigger: render/decode of snapshots.expert.stats_epoch; consumer: SnapshotExpectation.stats_epoch for expert CSV import in qwen4_measured_cost_cli; decision: fail-closed snapshot epoch match; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    uint64_t stats_expected_epoch = 0;
    /// §8.4 expected expert snapshot placement generation; unit: generation counter; source: caller explicit expected expert placement generation; trigger: render/decode of snapshots.expert.placement_generation; consumer: SnapshotExpectation.placement_generation for expert CSV import in qwen4_measured_cost_cli; decision: fail-closed snapshot generation match; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    uint64_t stats_expected_placement_generation = 0;
    /// §8.4 expected system snapshot stats epoch; unit: epoch counter; source: caller explicit expected system snapshot epoch; trigger: render/decode of snapshots.system.stats_epoch; consumer: SnapshotExpectation.stats_epoch for system CSV import in qwen4_measured_cost_cli; decision: fail-closed snapshot epoch match; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    uint64_t system_expected_epoch = 0;
    /// §8.4 expected system snapshot placement generation; unit: generation counter; source: caller explicit expected system placement generation; trigger: render/decode of snapshots.system.placement_generation; consumer: SnapshotExpectation.placement_generation for system CSV import in qwen4_measured_cost_cli; decision: fail-closed snapshot generation match; test: canonical_roundtrip_and_schema, builder_acceptance_and_empty_alloc.
    uint64_t system_expected_placement_generation = 0;
};

/// Explicit positive limits for rendering/decoding one input bundle. No default
/// limit is supplied by the codec.
struct Qwen4MeasuredCostInputLimits {
    /// §8.4 input byte cap including final LF; unit: bytes; source: caller explicit positive input limit; trigger: valid_limits rejects zero and decode/render reject input or rendered output above max_bytes; consumer: input byte cap before JSON parsing and rendered output cap; decision: fail-closed rejection with empty out/non-empty err and default-reset bundle; test: limits_and_caps.
    size_t max_bytes = 0;
    /// §8.4 per-array JSON item cap; unit: JSON items; source: caller explicit positive array limit; trigger: check_array_size and StrictReader array parsing reject counts above max_array_items; consumer: array item cap for every JSON array and owner layers*experts row bound; decision: fail-closed rejection with empty out/non-empty err and default-reset bundle; test: limits_and_caps, array_shapes_and_over64.
    size_t max_array_items = 0;
    /// §8.4 decoded data string cap; unit: decoded UTF-8 bytes; source: caller explicit positive string limit; trigger: append_data_string and StrictReader string parsing reject values above max_string_bytes; consumer: decoded byte cap for every data string value; decision: fail-closed rejection with empty out/non-empty err and default-reset bundle; test: limits_and_caps, canonical_roundtrip_and_schema.
    size_t max_string_bytes = 0;
};

/// Render one canonical `cbo06-qwen4-measured-cost-input-v1` JSON document plus
/// exactly one trailing LF. Clears out/err on entry; on failure out is empty and
/// err is non-empty. Output bytes above limits.max_bytes fail closed.
bool render_qwen4_measured_cost_input_json(const Qwen4MeasuredCostInputBundle& input,
                                           const Qwen4MeasuredCostInputLimits& limits,
                                           std::string& out, std::string& err);

/// Decode one canonical input document with a codec-local strict ordered JSON
/// reader (never the shared 64-item Json parser), explicit limits and re-render
/// byte equality. Clears out/err on entry; on failure out is empty and err is
/// non-empty. Semantic/policy validation remains with the accepted builder and
/// snapshot CSV importers.
bool decode_qwen4_measured_cost_input_json(const std::string& text,
                                           const Qwen4MeasuredCostInputLimits& limits,
                                           Qwen4MeasuredCostInputBundle& out,
                                           std::string& err);

}  // namespace basalt::core
