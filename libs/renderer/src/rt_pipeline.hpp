#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <volk.h>

#include <cstdint>
#include <filesystem>

namespace slw::renderer {

// 48 bytes exact (matches RtTracePushConstants in shaders/common/types.hlsli)
struct RtTracePushConstantsGpu {
    uint32_t trace_width = 1u;
    uint32_t trace_height = 1u;
    uint32_t full_width = 1u;
    uint32_t full_height = 1u;
    uint32_t depth_tex_idx = 0u;
    uint32_t normal_mask_tex_idx = 0u;
    uint32_t out_rw_slot = 0u;
    uint32_t tlas_slot = 0u;
    uint32_t flags = 0u; // bit 0 = hasSky3D, bit 1 = halfRes
    float max_reflect_dist = 8192.0f;
    float z_near = 4.0f;
    float z_far = 32768.0f;
};
static_assert(sizeof(RtTracePushConstantsGpu) == 48);

inline constexpr uint32_t k_rt_trace_flag_has_sky3d = 1u << 0u;
inline constexpr uint32_t k_rt_trace_flag_half_res = 1u << 1u;

// Lazily manages the unified VK_KHR_ray_tracing_pipeline and its aligned Shader Binding Table (SBT)
// for contact shadows, opaque material reflections, and water reflections.
class RtPipeline {
public:
    RtPipeline() = default;
    ~RtPipeline();

    RtPipeline(const RtPipeline&) = delete;
    RtPipeline& operator=(const RtPipeline&) = delete;

    [[nodiscard]] VoidResult initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir);
    void shutdown();

    [[nodiscard]] bool is_initialized() const noexcept { return m_vk_pipeline != VK_NULL_HANDLE; }

    void cmd_trace_contact_shadow(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                  const RtTracePushConstantsGpu& pc) const;
    void cmd_trace_opaque_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                  const RtTracePushConstantsGpu& pc) const;
    void cmd_trace_water_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                 const RtTracePushConstantsGpu& pc) const;

private:
    void cmd_trace_with_raygen(VkCommandBuffer cmd, uint32_t raygen_index, uint32_t width, uint32_t height,
                               const RtTracePushConstantsGpu& pc) const;

    rhi::vk::VkDeviceContext* m_rhi = nullptr;
    rhi::PipelineHandle m_pipeline{};
    VkPipeline m_vk_pipeline = VK_NULL_HANDLE;
    rhi::BufferHandle m_sbt_buffer{};

    VkStridedDeviceAddressRegionKHR m_raygen_regions[3]{};
    VkStridedDeviceAddressRegionKHR m_miss_region{};
    VkStridedDeviceAddressRegionKHR m_hit_region{};
    VkStridedDeviceAddressRegionKHR m_callable_region{};
};

} // namespace slw::renderer
