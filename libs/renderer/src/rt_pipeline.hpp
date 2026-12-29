#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <glm/vec4.hpp>
#include <volk.h>

#include <cstdint>
#include <filesystem>

namespace slw::renderer {

// 64 bytes exact (matches RtTracePushConstants in shaders/common/types.hlsli)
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
    uint32_t frame_index = 0u;
    uint32_t hit_dist_rw_slot = 4u;
    uint32_t _pad0 = 0u;
    uint32_t _pad1 = 0u;
};
static_assert(sizeof(RtTracePushConstantsGpu) == 64);

inline constexpr uint32_t k_rt_trace_flag_has_sky3d = 1u << 0u;
inline constexpr uint32_t k_rt_trace_flag_half_res = 1u << 1u;

// 96 bytes exact (matches DdgiTracePushConstants in shaders/common/types.hlsli)
struct DdgiTracePushConstantsGpu {
    glm::vec4 rot_row0{ 1.0f, 0.0f, 0.0f, 2048.0f }; // xyz = random rotation row 0, w = max_ray_dist
    glm::vec4 rot_row1{ 0.0f, 1.0f, 0.0f, 0.0f };    // xyz = random rotation row 1, w = unused/0
    glm::vec4 rot_row2{ 0.0f, 0.0f, 1.0f, 0.0f };    // xyz = random rotation row 2, w = unused/0
    glm::uvec4 rw_slots_and_flags{
        8u, 9u, 0u, 0u
    }; // x = ray_hit_a RW slot, y = ray_hit_b RW slot, z = probe_data bindless tex idx, w = flags
    glm::uvec4 tlas_and_frame{ 0u, 0u, 64u,
                               2048u }; // x = tlas_slot, y = frame_index, z = rays_per_probe, w = total_probes
    glm::ivec4 reset_delta_and_pad{ 0, 0, 0, 0 };    // xyz = reset_delta, w = unused
};
static_assert(sizeof(DdgiTracePushConstantsGpu) == 96);

inline constexpr uint32_t k_ddgi_trace_flag_has_sky3d = 1u << 0u;
inline constexpr uint32_t k_ddgi_trace_flag_has_prev_dyn_atlas = 1u << 1u;
inline constexpr uint32_t k_ddgi_trace_flag_full_reset = 1u << 2u;

// Lazily manages the unified VK_KHR_ray_tracing_pipeline and its aligned Shader Binding Table (SBT)
// for contact shadows, opaque material reflections, water reflections, and DDGI probe tracing.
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
    void cmd_trace_ddgi(VkCommandBuffer cmd, uint32_t rays_per_probe, uint32_t total_probes,
                        const DdgiTracePushConstantsGpu& pc) const;

private:
    void cmd_trace_with_raygen(VkCommandBuffer cmd, uint32_t raygen_index, uint32_t width, uint32_t height,
                               const RtTracePushConstantsGpu& pc) const;

    rhi::vk::VkDeviceContext* m_rhi = nullptr;
    rhi::PipelineHandle m_pipeline{};
    VkPipeline m_vk_pipeline = VK_NULL_HANDLE;
    rhi::BufferHandle m_sbt_buffer{};

    VkStridedDeviceAddressRegionKHR m_raygen_regions[4]{};
    VkStridedDeviceAddressRegionKHR m_miss_region{};
    VkStridedDeviceAddressRegionKHR m_hit_region{};
    VkStridedDeviceAddressRegionKHR m_callable_region{};
};

} // namespace slw::renderer
