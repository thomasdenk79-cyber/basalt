// tests/core/system_stats_fixture.hpp - synthetic CBO-03 dry calibration series.
//
// These rows are deterministic fixtures for CPU-only collector/math tests. They are NOT
// hardware measurements and no value here may be quoted as a measured device result.
#pragma once

#include "basalt/core/system_stats.hpp"

#include <string>
#include <utility>
#include <vector>

namespace cbo03_fixture {

using basalt::core::ContentionRegime;
using basalt::core::ExpertPhase;
using basalt::core::KernelKey;
using basalt::core::KernelSample;
using basalt::core::LinkCapabilities;
using basalt::core::LinkKey;
using basalt::core::LinkSample;
using basalt::core::QuantFormat;
using basalt::core::TransferPathKind;

struct LinkFixtureSeries {
    std::string name;
    LinkKey key;
    LinkCapabilities caps;
    std::vector<LinkSample> samples;
};

struct KernelFixtureSeries {
    std::string name;
    KernelKey key;
    std::vector<KernelSample> samples;
};

inline LinkKey make_link_key(std::string src, std::string dst, TransferPathKind path,
                             uint64_t size_bucket_bytes, ContentionRegime contention) {
    LinkKey key;
    key.src_device_id = std::move(src);
    key.dst_device_id = std::move(dst);
    key.path_kind = path;
    key.size_bucket_bytes = size_bucket_bytes;
    key.contention_regime = contention;
    return key;
}

inline KernelKey make_kernel_key(std::string device, std::string model, uint32_t kernel_id,
                                 uint32_t operation, ExpertPhase phase, uint32_t layout,
                                 QuantFormat quant, uint32_t rows_bucket) {
    KernelKey key;
    key.device_id = std::move(device);
    key.model_id = std::move(model);
    key.kernel_id = kernel_id;
    key.operation = operation;
    key.phase = phase;
    key.tensor_layout_id = layout;
    key.quant_format = quant;
    key.rows_bucket = rows_bucket;
    key.shape_id = 0;
    return key;
}

inline LinkSample make_link_sample(uint64_t observed_ns, uint64_t bytes, uint64_t duration_ns,
                                   uint64_t queue_ns, uint64_t host_stage_bytes,
                                   uint64_t in_flight_bytes, uint32_t active_transfers,
                                   LinkCapabilities caps) {
    LinkSample sample;
    sample.observed_ns = observed_ns;
    sample.actual_bytes = bytes;
    sample.duration_ns = duration_ns;
    sample.queue_wait_ns = queue_ns;
    sample.host_stage_bytes = host_stage_bytes;
    sample.in_flight_bytes = in_flight_bytes;
    sample.active_transfers = active_transfers;
    sample.capabilities = caps;
    return sample;
}

inline KernelSample make_kernel_sample(uint64_t observed_ns, uint64_t duration_ns,
                                       uint64_t launch_ns, uint64_t workspace_bytes,
                                       uint64_t measured_bytes, uint64_t measured_flops,
                                       double occupancy, uint32_t quality_gate_id, bool supported,
                                       uint32_t hidden_dim, uint32_t intermediate_dim) {
    KernelSample sample;
    sample.observed_ns = observed_ns;
    sample.duration_ns = duration_ns;
    sample.launch_ns = launch_ns;
    sample.workspace_bytes = workspace_bytes;
    sample.measured_bytes = measured_bytes;
    sample.measured_flops = measured_flops;
    sample.occupancy_ratio_sampled = occupancy;
    sample.quality_gate_id = quality_gate_id;
    sample.supported = supported;
    sample.hidden_dim = hidden_dim;
    sample.intermediate_dim = intermediate_dim;
    return sample;
}

inline std::vector<LinkFixtureSeries> link_series() {
    const LinkCapabilities host_pinned = {false, true, 0, 0};
    const LinkCapabilities host_pageable = {false, false, 0, 0};
    const LinkCapabilities p2p_direct = {true, false, 5, 16};
    const std::string cpu = "CPU-NUMA0";
    const std::string gpu_a = "GPU-aaaa-uuid";
    const std::string gpu_b = "GPU-bbbb-uuid";

    std::vector<LinkFixtureSeries> out;
    {
        LinkFixtureSeries s;
        s.name = "pinned_h2d_4k_isolated";
        s.caps = host_pinned;
        s.key = make_link_key(cpu, gpu_a, TransferPathKind::pinned, 4096, ContentionRegime::isolated);
        s.samples.push_back(make_link_sample(10000, 4096, 2000, 100, 4096, 4096, 1, host_pinned));
        s.samples.push_back(make_link_sample(11000, 4096, 2500, 120, 4096, 8192, 2, host_pinned));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "pinned_h2d_64m_isolated";
        s.caps = host_pinned;
        s.key = make_link_key(cpu, gpu_a, TransferPathKind::pinned, 67108864,
                              ContentionRegime::isolated);
        s.samples.push_back(
            make_link_sample(20000, 67108864, 8000000, 1000, 67108864, 67108864, 1, host_pinned));
        s.samples.push_back(
            make_link_sample(21000, 67108864, 8400000, 1200, 67108864, 134217728, 1, host_pinned));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "pinned_h2d_64m_full_duplex";
        s.caps = host_pinned;
        s.key = make_link_key(cpu, gpu_a, TransferPathKind::pinned, 67108864,
                              ContentionRegime::full_duplex);
        s.samples.push_back(
            make_link_sample(30000, 67108864, 12000000, 2000, 67108864, 67108864, 2, host_pinned));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "pageable_h2d_1m_isolated";
        s.caps = host_pageable;
        s.key = make_link_key(cpu, gpu_a, TransferPathKind::pageable, 1048576,
                              ContentionRegime::isolated);
        s.samples.push_back(
            make_link_sample(40000, 1048576, 50000, 500, 1048576, 1048576, 1, host_pageable));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "p2p_a_to_b_16m_isolated";
        s.caps = p2p_direct;
        s.key = make_link_key(gpu_a, gpu_b, TransferPathKind::p2p, 16777216,
                              ContentionRegime::isolated);
        s.samples.push_back(
            make_link_sample(50000, 16777216, 1600000, 300, 0, 16777216, 1, p2p_direct));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "p2p_b_to_a_16m_isolated";
        s.caps = p2p_direct;
        s.key = make_link_key(gpu_b, gpu_a, TransferPathKind::p2p, 16777216,
                              ContentionRegime::isolated);
        s.samples.push_back(
            make_link_sample(60000, 16777216, 1900000, 350, 0, 16777216, 1, p2p_direct));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "p2p_a_to_b_16m_concurrent";
        s.caps = p2p_direct;
        s.key = make_link_key(gpu_a, gpu_b, TransferPathKind::p2p, 16777216,
                              ContentionRegime::concurrent_dma);
        s.samples.push_back(
            make_link_sample(70000, 16777216, 2200000, 900, 0, 33554432, 2, p2p_direct));
        out.push_back(std::move(s));
    }
    {
        LinkFixtureSeries s;
        s.name = "p2p_a_to_b_64k_isolated";
        s.caps = p2p_direct;
        s.key = make_link_key(gpu_a, gpu_b, TransferPathKind::p2p, 65536,
                              ContentionRegime::isolated);
        s.samples.push_back(make_link_sample(80000, 65536, 4000, 200, 0, 65536, 1, p2p_direct));
        out.push_back(std::move(s));
    }
    return out;
}

inline std::vector<KernelFixtureSeries> kernel_series() {
    const std::string gpu_a = "GPU-aaaa-uuid";
    const std::string gpu_b = "GPU-bbbb-uuid";
    const std::string model = "model-hash-mistral5";
    std::vector<KernelFixtureSeries> out;
    {
        KernelFixtureSeries s;
        s.name = "decode_mxfp4_r4";
        s.key = make_kernel_key(gpu_a, model, 101, 201, ExpertPhase::decode, 11,
                                QuantFormat::mx_fp4, 4);
        s.samples.push_back(make_kernel_sample(100000, 10000, 500, 4194304, 16777216, 1000000000,
                                               0.60, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(101000, 12000, 600, 4194304, 16777216, 1000000000,
                                               0.70, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(102000, 11000, 550, 4194304, 16777216, 1000000000,
                                               0.65, 7, true, 512, 1024));
        out.push_back(std::move(s));
    }
    {
        KernelFixtureSeries s;
        s.name = "decode_nvfp4_r4";
        s.key = make_kernel_key(gpu_a, model, 101, 201, ExpertPhase::decode, 11,
                                QuantFormat::nv_fp4, 4);
        s.samples.push_back(make_kernel_sample(110000, 9000, 450, 4194304, 16777216, 1000000000,
                                               0.62, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(111000, 9500, 470, 4194304, 16777216, 1000000000,
                                               0.64, 7, true, 512, 1024));
        out.push_back(std::move(s));
    }
    {
        KernelFixtureSeries s;
        s.name = "decode_mxfp4_r8";
        s.key = make_kernel_key(gpu_a, model, 101, 201, ExpertPhase::decode, 11,
                                QuantFormat::mx_fp4, 8);
        s.samples.push_back(make_kernel_sample(120000, 18000, 520, 8388608, 33554432, 2000000000,
                                               0.68, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(121000, 20000, 540, 8388608, 33554432, 2000000000,
                                               0.72, 7, true, 512, 1024));
        out.push_back(std::move(s));
    }
    {
        KernelFixtureSeries s;
        s.name = "prefill_mxfp4_r8";
        s.key = make_kernel_key(gpu_a, model, 101, 201, ExpertPhase::prefill, 11,
                                QuantFormat::mx_fp4, 8);
        s.samples.push_back(make_kernel_sample(130000, 300000, 800, 8388608, 33554432, 2000000000,
                                               0.75, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(131000, 310000, 820, 8388608, 33554432, 2000000000,
                                               0.77, 7, true, 512, 1024));
        out.push_back(std::move(s));
    }
    {
        KernelFixtureSeries s;
        s.name = "decode_gpu_b_mxfp4_r4";
        s.key = make_kernel_key(gpu_b, model, 101, 201, ExpertPhase::decode, 11,
                                QuantFormat::mx_fp4, 4);
        s.samples.push_back(make_kernel_sample(140000, 15000, 510, 4194304, 16777216, 1000000000,
                                               0.58, 7, true, 512, 1024));
        s.samples.push_back(make_kernel_sample(141000, 16000, 530, 4194304, 16777216, 1000000000,
                                               0.61, 7, true, 512, 1024));
        out.push_back(std::move(s));
    }
    return out;
}

}  // namespace cbo03_fixture
