#include "rt_pipeline.hpp"

#include "slw/core/log.hpp"

#include <cstring>
#include <vector>

namespace slw::renderer {

namespace {

constexpr uint32_t k_raygen_count = 3u;
constexpr uint32_t k_miss_count = 2u;
constexpr uint32_t k_hit_count = 6u; // 0..2 reflect (World/Rigid/Skinned), 3..5 shadow (World/Rigid/Skinned)
constexpr uint32_t k_total_groups = k_raygen_count + k_miss_count + k_hit_count;

} // namespace

RtPipeline::~RtPipeline() {
    shutdown();
}

VoidResult RtPipeline::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir) {
    shutdown();
    m_rhi = &rhi;
    if (!rhi.supports_ray_tracing()) {
        return {};
    }

    auto spv = rhi::vk::load_spirv_file(shader_dir / "rt_pipeline_lib.spv");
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
    //  3: MissReflect
    //  4: MissShadow
    //  5: ClosestHitWorld
    //  6: AnyHitWorld
    //  7: ClosestHitRigidProp
    //  8: AnyHitRigidProp
    //  9: ClosestHitSkinnedProp
    // 10: AnyHitSkinnedProp
    // 11: ClosestHitShadow
    desc.stages = {
        { rhi::RtShaderStageKind::RayGen, "RayGenContactShadow" },
        { rhi::RtShaderStageKind::RayGen, "RayGenOpaqueReflect" },
        { rhi::RtShaderStageKind::RayGen, "RayGenWaterReflect" },
        { rhi::RtShaderStageKind::Miss, "MissReflect" },
        { rhi::RtShaderStageKind::Miss, "MissShadow" },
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
    };

    // Groups (order matches SBT layout: RayGen[0..2], Miss[3..4], Hit[5..10]):
    desc.groups = {
        // RayGen (0..2)
        { rhi::RtShaderGroupKind::General, 0u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 1u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 2u, UINT32_MAX, UINT32_MAX },
        // Miss (3..4)
        { rhi::RtShaderGroupKind::General, 3u, UINT32_MAX, UINT32_MAX },
        { rhi::RtShaderGroupKind::General, 4u, UINT32_MAX, UINT32_MAX },
        // Reflection Hit Groups (5..7 -> hit indices 0..2: World, RigidProp, SkinnedProp)
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 5u, 6u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 7u, 8u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 9u, 10u },
        // Shadow Hit Groups (8..10 -> hit indices 3..5: World, RigidProp, SkinnedProp)
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 11u, 12u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 11u, 13u },
        { rhi::RtShaderGroupKind::TrianglesHitGroup, UINT32_MAX, 11u, 14u },
    };

    auto pipe_res = rhi.create_ray_tracing_pipeline(desc);
    if (!pipe_res) {
        return std::unexpected(pipe_res.error());
    }
    m_pipeline = *pipe_res;
    m_vk_pipeline = rhi.get_vk_pipeline(m_pipeline);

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

    const VkDeviceAddress raw_sbt_base = rhi.get_buffer_device_address(m_sbt_buffer);
    const uint32_t base_pad = rhi::compute_sbt_base_padding(raw_sbt_base, base_align);
    void* mapped = rhi.get_buffer_mapped_ptr(m_sbt_buffer);
    if (!mapped) {
        shutdown();
        return make_error(ErrorCode::RhiError, "Failed to map SBT buffer");
    }
    std::memset(mapped, 0, sbt_desc.size_bytes);
    std::memcpy(static_cast<std::byte*>(mapped) + base_pad, sbt_bytes.data(), sbt_bytes.size());

    const VkDeviceAddress sbt_base = raw_sbt_base + base_pad;
    for (uint32_t i = 0; i < k_raygen_count; ++i) {
        m_raygen_regions[i].deviceAddress = sbt_base + layout.raygen_region_offset + i * layout.raygen_entry_stride;
        m_raygen_regions[i].stride = layout.raygen_entry_stride;
        m_raygen_regions[i].size = layout.raygen_entry_stride;
    }
    m_miss_region.deviceAddress = sbt_base + layout.miss_region_offset;
    m_miss_region.stride = layout.handle_stride;
    m_miss_region.size = layout.miss_region_size;

    m_hit_region.deviceAddress = sbt_base + layout.hit_region_offset;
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
    m_vk_pipeline = VK_NULL_HANDLE;
    m_rhi = nullptr;
}

void RtPipeline::cmd_trace_with_raygen(VkCommandBuffer cmd, uint32_t raygen_index, uint32_t width, uint32_t height,
                                       const RtTracePushConstantsGpu& pc) const {
    if (!m_rhi || m_vk_pipeline == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE || width == 0u || height == 0u ||
        raygen_index >= k_raygen_count) {
        return;
    }
    const VkPipelineLayout layout = m_rhi->rt_pipeline_layout();
    const VkDescriptorSet set0 = m_rhi->bindless_descriptor_set();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_vk_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout, 0u, 1u, &set0, 0u, nullptr);
    vkCmdPushConstants(cmd, layout,
                       VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                           VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR,
                       0u, sizeof(pc), &pc);
    vkCmdTraceRaysKHR(cmd, &m_raygen_regions[raygen_index], &m_miss_region, &m_hit_region, &m_callable_region, width,
                      height, 1u);
}

void RtPipeline::cmd_trace_contact_shadow(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                          const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 0u, width, height, pc);
}

void RtPipeline::cmd_trace_opaque_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                          const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 1u, width, height, pc);
}

void RtPipeline::cmd_trace_water_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                         const RtTracePushConstantsGpu& pc) const {
    cmd_trace_with_raygen(cmd, 2u, width, height, pc);
}

} // namespace slw::renderer
