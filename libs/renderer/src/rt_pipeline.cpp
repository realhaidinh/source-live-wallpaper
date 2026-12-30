#include "rt_pipeline.hpp"

#include "slw/core/log.hpp"

#include <cstring>
#include <vector>

namespace slw::renderer {

namespace {

constexpr uint32_t k_raygen_count = 4u;
constexpr uint32_t k_miss_count = 3u;
constexpr uint32_t k_hit_count = 9u; // 0..2 reflect, 3..5 shadow, 6..8 DDGI (World/Rigid/Skinned)
constexpr uint32_t k_total_groups = k_raygen_count + k_miss_count + k_hit_count;

} // namespace

RtPipeline::~RtPipeline() {
    shutdown();
}

VoidResult RtPipeline::initialize(rhi::IDevice& rhi, const std::filesystem::path& shader_dir) {
    shutdown();
    m_rhi = &rhi;
    if (!rhi.supports_ray_tracing()) {
        return {};
    }

    auto spv = rhi::load_shader_binary(rhi, shader_dir, "rt_pipeline_lib");
    if (!spv) {
        return std::unexpected(spv.error());
    }

    rhi::RayTracingPipelineDesc desc{};
    desc.library_spirv = *spv;
    desc.max_pipeline_ray_recursion_depth = 1u;
    desc.debug_name = "rt_pipeline";

    // Stages:
    //  0: RayGenContactShadow
    //  1: RayGenOpaqueReflect
    //  2: RayGenWaterReflect
    //  3: RayGenDdgi
    //  4: MissReflect
    //  5: MissShadow
    //  6: MissDdgi
    //  7: ClosestHitWorld
    //  8: AnyHitWorld
    //  9: ClosestHitRigidProp
    // 10: AnyHitRigidProp
    // 11: ClosestHitSkinnedProp
    // 12: AnyHitSkinnedProp
    // 13: ClosestHitShadow
    // 14: AnyHitShadowWorld
    // 15: AnyHitShadowRigidProp
    // 16: AnyHitShadowSkinnedProp
    // 17: ClosestHitDdgiWorld
    // 18: AnyHitDdgiWorld
    // 19: ClosestHitDdgiRigidProp
    // 20: AnyHitDdgiRigidProp
    // 21: ClosestHitDdgiSkinnedProp
    // 22: AnyHitDdgiSkinnedProp
    desc.stages = {
        { rhi::RtShaderStageKind::RayGen, "RayGenContactShadow" },
        { rhi::RtShaderStageKind::RayGen, "RayGenOpaqueReflect" },
        { rhi::RtShaderStageKind::RayGen, "RayGenWaterReflect" },
        { rhi::RtShaderStageKind::RayGen, "RayGenDdgi" },
        { rhi::RtShaderStageKind::Miss, "MissReflect" },
        { rhi::RtShaderStageKind::Miss, "MissShadow" },
        { rhi::RtShaderStageKind::Miss, "MissDdgi" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitWorld" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitWorld" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitRigidProp" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitRigidProp" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitSkinnedProp" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitSkinnedProp" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitShadow" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitShadowWorld" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitShadowRigidProp" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitShadowSkinnedProp" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitDdgiWorld" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitDdgiWorld" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitDdgiRigidProp" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitDdgiRigidProp" },
        { rhi::RtShaderStageKind::ClosestHit, "ClosestHitDdgiSkinnedProp" },
        { rhi::RtShaderStageKind::AnyHit, "AnyHitDdgiSkinnedProp" },
    };

    // Groups (order matches SBT layout: RayGen[0..3], Miss[4..6], Hit[7..15]):
    desc.groups = {
        // RayGen (0..3)
        { rhi::RtShaderGroupKind::General, 0u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 1u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 2u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 3u, UINT32_MAX, UINT32_MAX },
        // Miss (4..6)
        { rhi::RtShaderGroupKind::General, 4u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 5u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 6u, UINT32_MAX, UINT32_MAX },
        // Reflection Hit Groups (7..9 -> hit indices 0..2: World, RigidProp, SkinnedProp)
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 7u, 8u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 9u, 10u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 11u, 12u },
        // Shadow Hit Groups (10..12 -> hit indices 3..5: World, RigidProp, SkinnedProp)
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 13u, 14u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 13u, 15u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 13u, 16u },
        // DDGI Hit Groups (13..15 -> hit indices 6..8: World, RigidProp, SkinnedProp)
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 17u, 18u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 19u, 20u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 21u, 22u },
    };

    auto pipe_res = rhi.create_ray_tracing_pipeline(desc);
    if (!pipe_res) {
        return std::unexpected(pipe_res.error());
    }
    m_pipeline = *pipe_res;

    const rhi::RtPipelineProperties props = rhi.rt_pipeline_properties();
    const rhi::SbtLayout layout = rhi::compute_sbt_layout(props, k_raygen_count, k_miss_count, k_hit_count);

    std::vector<std::byte> raw_handles(static_cast<size_t>(k_total_groups) * layout.handle_size);
    if (auto hres = rhi.get_ray_tracing_shader_group_handles(m_pipeline, 0u, k_total_groups, raw_handles); !hres) {
        shutdown();
        return std::unexpected(hres.error());
    }

    std::vector<std::byte> sbt_bytes(layout.total_size, std::byte{ 0 });
    auto copy_handle = [&](uint32_t group_idx, uint32_t dst_offset) {
        std::memcpy(sbt_bytes.data() + dst_offset,
                    raw_handles.data() + static_cast<size_t>(group_idx) * layout.handle_size, layout.handle_size);
    };

    for (uint32_t i = 0; i < k_raygen_count; ++i) {
        copy_handle(i, layout.raygen_region_offset + i * layout.raygen_entry_stride);
    }
    for (uint32_t i = 0; i < k_miss_count; ++i) {
        copy_handle(k_raygen_count + i, layout.miss_region_offset + i * layout.handle_stride);
    }
    for (uint32_t i = 0; i < k_hit_count; ++i) {
        copy_handle(k_raygen_count + k_miss_count + i, layout.hit_region_offset + i * layout.handle_stride);
    }

    const uint32_t base_align = std::max(props.shader_group_base_alignment, 1u);
    rhi::BufferDesc sbt_desc{};
    sbt_desc.size_bytes = static_cast<uint64_t>(layout.total_size) + static_cast<uint64_t>(base_align);
    sbt_desc.usage = rhi::k_buffer_usage_shader_binding_table | rhi::k_buffer_usage_transfer_dst;
    sbt_desc.host_visible = true;
    sbt_desc.debug_name = "rt_pipeline_sbt";
    auto sbt_res = rhi.create_buffer(sbt_desc);
    if (!sbt_res) {
        shutdown();
        return std::unexpected(sbt_res.error());
    }
    m_sbt_buffer = *sbt_res;

    const rhi::DeviceAddress raw_sbt_base = rhi.get_buffer_device_address(m_sbt_buffer);
    const uint32_t base_pad = rhi::compute_sbt_base_padding(raw_sbt_base, base_align);
    void* mapped = rhi.get_buffer_mapped_ptr(m_sbt_buffer);
    if (!mapped) {
        shutdown();
        return make_error(ErrorCode::RhiError, "Failed to map SBT buffer");
    }
    std::memset(mapped, 0, sbt_desc.size_bytes);
    std::memcpy(static_cast<std::byte*>(mapped) + base_pad, sbt_bytes.data(), sbt_bytes.size());

    const rhi::DeviceAddress sbt_base = raw_sbt_base + base_pad;
    for (uint32_t i = 0; i < k_raygen_count; ++i) {
        m_raygen_regions[i].device_address = sbt_base + layout.raygen_region_offset + i * layout.raygen_entry_stride;
        m_raygen_regions[i].stride = layout.raygen_entry_stride;
        m_raygen_regions[i].size = layout.raygen_entry_stride;
    }
    m_miss_region.device_address = sbt_base + layout.miss_region_offset;
    m_miss_region.stride = layout.handle_stride;
    m_miss_region.size = layout.miss_region_size;

    m_hit_region.device_address = sbt_base + layout.hit_region_offset;
    m_hit_region.stride = layout.handle_stride;
    m_hit_region.size = layout.hit_region_size;

    m_callable_region = {};
    log::info("RtPipeline initialized (SBT {} bytes, handle {} B, stride {} B)", layout.total_size, layout.handle_size,
              layout.handle_stride);
    return {};
}

void RtPipeline::shutdown() {
    if (m_rhi) {
        if (m_sbt_buffer.is_valid()) {
            m_rhi->destroy_buffer(m_sbt_buffer);
            m_sbt_buffer = {};
        }
        if (m_pipeline.is_valid()) {
            m_rhi->destroy_pipeline(m_pipeline);
            m_pipeline = {};
        }
    }
    m_rhi = nullptr;
}

void RtPipeline::cmd_trace_with_raygen(rhi::ICommandList& cmd, uint32_t raygen_index, uint32_t width, uint32_t height,
                                       const RtTracePushConstantsGpu& pc) const {
    if (!m_rhi || !m_pipeline.is_valid() || width == 0u || height == 0u || raygen_index >= k_raygen_count) {
        return;
    }
    cmd.bind_pipeline(rhi::PipelineBindPoint::RayTracing, m_pipeline);
    cmd.bind_global_descriptors(rhi::PipelineBindPoint::RayTracing);
    alignas(16) std::byte pc_bytes[sizeof(DdgiTracePushConstantsGpu)]{};
    std::memcpy(pc_bytes, &pc, sizeof(pc));
    cmd.push_constants(rhi::PipelineBindPoint::RayTracing, rhi::k_shader_stage_all_ray_tracing, 0u, sizeof(pc_bytes),
                       pc_bytes);
    cmd.trace_rays(m_raygen_regions[raygen_index], m_miss_region, m_hit_region, m_callable_region, width, height, 1u);
}

void RtPipeline::cmd_trace_contact_shadow(rhi::ICommandList& cmd, uint32_t width, uint32_t height,
                                          const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 0u, width, height, pc);
}

void RtPipeline::cmd_trace_opaque_reflect(rhi::ICommandList& cmd, uint32_t width, uint32_t height,
                                          const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 1u, width, height, pc);
}

void RtPipeline::cmd_trace_water_reflect(rhi::ICommandList& cmd, uint32_t width, uint32_t height,
                                         const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 2u, width, height, pc);
}

void RtPipeline::cmd_trace_ddgi(rhi::ICommandList& cmd, uint32_t rays_per_probe, uint32_t total_probes,
                                const DdgiTracePushConstantsGpu& pc) const {
    if (!m_rhi || !m_pipeline.is_valid() || rays_per_probe == 0u || total_probes == 0u) {
        return;
    }
    cmd.bind_pipeline(rhi::PipelineBindPoint::RayTracing, m_pipeline);
    cmd.bind_global_descriptors(rhi::PipelineBindPoint::RayTracing);
    cmd.push_constants(rhi::PipelineBindPoint::RayTracing, rhi::k_shader_stage_all_ray_tracing, 0u, sizeof(pc), &pc);
    cmd.trace_rays(m_raygen_regions[3], m_miss_region, m_hit_region, m_callable_region, rays_per_probe, total_probes,
                   1u);
}

} // namespace slw::renderer
