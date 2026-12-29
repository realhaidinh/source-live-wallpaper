#pragma once

#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <volk.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>

namespace slw::renderer {

class RtPipeline;

namespace ddgi_detail {

inline constexpr uint32_t k_ddgi_rw_slot_ray_hit_a = 8u;
inline constexpr uint32_t k_ddgi_rw_slot_ray_hit_b = 9u;
inline constexpr uint32_t k_ddgi_rw_slot_full_irr = 10u;
inline constexpr uint32_t k_ddgi_rw_slot_dyn_irr = 11u;
inline constexpr uint32_t k_ddgi_rw_slot_visibility = 12u;
inline constexpr uint32_t k_ddgi_rw_slot_probe_data = 13u;

static_assert(k_ddgi_rw_slot_probe_data < rhi::vk::k_rw_tex2d_slots);

inline constexpr uint32_t k_ddgi_irr_tile_size = 10u; // 8x8 interior + 1px octahedral border
inline constexpr uint32_t k_ddgi_vis_tile_size = 18u; // 16x16 interior + 1px octahedral border

struct DdgiTierSpec {
    glm::ivec3 dims{ 16, 16, 8 };
    float spacing = 144.0f;
    uint32_t rays_per_probe = 64u;
};

[[nodiscard]] constexpr DdgiTierSpec get_tier_spec(DdgiQuality q) noexcept {
    if (q == DdgiQuality::High) {
        return DdgiTierSpec{ glm::ivec3{ 20, 20, 10 }, 128.0f, 128u };
    }
    return DdgiTierSpec{ glm::ivec3{ 16, 16, 8 }, 144.0f, 64u };
}

[[nodiscard]] constexpr int32_t euclid_mod(int32_t value, int32_t modulus) noexcept {
    if (modulus <= 0) return 0;
    const int32_t r = value % modulus;
    return r < 0 ? (r + modulus) : r;
}

[[nodiscard]] inline glm::ivec3 compute_snapped_origin(const glm::vec3& cam_pos, const glm::vec3& cam_forward,
                                                       const glm::ivec3& dims, float spacing) noexcept {
    if (spacing <= 0.0f) {
        return glm::ivec3{ 0, 0, 0 };
    }
    glm::vec2 fwd_xy(cam_forward.x, cam_forward.y);
    const float fwd_len_sq = glm::dot(fwd_xy, fwd_xy);
    if (fwd_len_sq > 1e-8f) {
        fwd_xy /= std::sqrt(fwd_len_sq);
    } else {
        fwd_xy = glm::vec2(0.0f, 0.0f);
    }

    const glm::vec3 extent = glm::vec3(dims) * spacing;
    glm::vec3 center = cam_pos;
    center.x += fwd_xy.x * (0.25f * extent.x);
    center.y += fwd_xy.y * (0.25f * extent.y);

    const glm::vec3 origin_world = center - 0.5f * extent;
    return glm::ivec3{
        static_cast<int32_t>(std::floor(origin_world.x / spacing)),
        static_cast<int32_t>(std::floor(origin_world.y / spacing)),
        static_cast<int32_t>(std::floor(origin_world.z / spacing)),
    };
}

struct DdgiScrollResult {
    glm::ivec3 new_scroll_offset{ 0, 0, 0 };
    glm::ivec3 reset_delta{ 0, 0, 0 };
    bool full_reset = false;
};

[[nodiscard]] inline DdgiScrollResult compute_scroll_update(const glm::ivec3& prev_grid_origin,
                                                            const glm::ivec3& prev_scroll_offset,
                                                            const glm::ivec3& new_grid_origin,
                                                            const glm::ivec3& dims) noexcept {
    const glm::ivec3 delta = new_grid_origin - prev_grid_origin;
    const bool teleport =
        (std::abs(delta.x) >= dims.x / 2) || (std::abs(delta.y) >= dims.y / 2) || (std::abs(delta.z) >= dims.z / 2);
    if (teleport) {
        return DdgiScrollResult{ glm::ivec3{ 0, 0, 0 }, glm::ivec3{ 0, 0, 0 }, true };
    }
    const glm::ivec3 next_scroll{
        euclid_mod(prev_scroll_offset.x + delta.x, dims.x),
        euclid_mod(prev_scroll_offset.y + delta.y, dims.y),
        euclid_mod(prev_scroll_offset.z + delta.z, dims.z),
    };
    return DdgiScrollResult{ next_scroll, delta, false };
}

[[nodiscard]] inline float compute_warmup_hysteresis(uint32_t frames_since_reset) noexcept {
    if (frames_since_reset == 0u) {
        return 0.0f;
    }
    if (frames_since_reset >= 16u) {
        return 0.96f;
    }
    const float t = static_cast<float>(frames_since_reset - 1u) / 15.0f;
    const float smooth = t * t * (3.0f - 2.0f * t);
    return 0.25f + (0.96f - 0.25f) * smooth;
}

[[nodiscard]] inline glm::mat3 build_probe_random_rotation(uint32_t frame_index) noexcept {
    // 3D plastic-constant (R3) low-discrepancy sequence mapped via Shoemake's uniform SO(3) quaternion.
    constexpr double k_a1 = 0.8191725133961645;
    constexpr double k_a2 = 0.6710436067037893;
    constexpr double k_a3 = 0.5497004779019703;
    constexpr float k_two_pi = 6.28318530717958647692f;

    auto frac01 = [](double v) noexcept -> float {
        const double f = v - std::floor(v);
        return static_cast<float>(f);
    };

    const double idx = static_cast<double>(frame_index) + 1.0;
    const float u1 = frac01(0.5 + idx * k_a1);
    const float u2 = frac01(0.5 + idx * k_a2);
    const float u3 = frac01(0.5 + idx * k_a3);

    const float s1 = std::sqrt(std::max(0.0f, 1.0f - u1));
    const float s2 = std::sqrt(std::max(0.0f, u1));
    const float t1 = k_two_pi * u2;
    const float t2 = k_two_pi * u3;

    const glm::quat q(s2 * std::cos(t2), s1 * std::sin(t1), s1 * std::cos(t1), s2 * std::sin(t2));
    return glm::mat3_cast(glm::normalize(q));
}

[[nodiscard]] inline glm::vec2 oct_sign_not_zero(const glm::vec2& v) noexcept {
    return glm::vec2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
}

[[nodiscard]] inline glm::vec2 oct_encode(const glm::vec3& dir) noexcept {
    const float l1 = std::abs(dir.x) + std::abs(dir.y) + std::abs(dir.z);
    if (l1 <= 1e-8f) {
        return glm::vec2(0.0f, 0.0f);
    }
    glm::vec2 p(dir.x / l1, dir.y / l1);
    if (dir.z < 0.0f) {
        const glm::vec2 folded(1.0f - std::abs(p.y), 1.0f - std::abs(p.x));
        p = folded * oct_sign_not_zero(p);
    }
    return p;
}

[[nodiscard]] inline glm::vec3 oct_decode(const glm::vec2& oct) noexcept {
    glm::vec3 v(oct.x, oct.y, 1.0f - std::abs(oct.x) - std::abs(oct.y));
    if (v.z < 0.0f) {
        const glm::vec2 folded(1.0f - std::abs(v.y), 1.0f - std::abs(v.x));
        const glm::vec2 s = oct_sign_not_zero(glm::vec2(v.x, v.y));
        v.x = folded.x * s.x;
        v.y = folded.y * s.y;
    }
    const float len = glm::length(v);
    return len > 1e-8f ? (v / len) : glm::vec3(0.0f, 0.0f, 1.0f);
}

} // namespace ddgi_detail

// 96 bytes exact (mirrored verbatim in HLSL DDGI update shaders).
struct DdgiUpdatePushConstantsGpu {
    glm::ivec4 reset_delta_and_full{ 0 };          // xyz = reset_delta, w = full_reset ? 1 : 0
    glm::uvec4 rw_slots_a{ 0u };                   // ray_hit_a, ray_hit_b, full_irr, dyn_irr
    glm::uvec4 rw_slots_b{ 0u };                   // visibility, probe_data, frame_index, flags
    glm::vec4 rot_row0{ 1.0f, 0.0f, 0.0f, 0.96f }; // xyz = row 0 of random rotation, w = hysteresis
    glm::vec4 rot_row1{ 0.0f, 1.0f, 0.0f, 0.0f };  // xyz = row 1, w = max_ray_dist
    glm::vec4 rot_row2{ 0.0f, 0.0f, 1.0f, 144.0f }; // xyz = row 2, w = probe_spacing
};
static_assert(sizeof(DdgiUpdatePushConstantsGpu) == 96);
static_assert(sizeof(DdgiUpdatePushConstantsGpu) <= rhi::vk::k_max_push_constant_bytes);

struct DdgiGpuParams {
    glm::vec3 world_origin{ 0.0f };
    float spacing = 144.0f;
    glm::ivec3 dims{ 16, 16, 8 };
    uint32_t rays_per_probe = 64u;
    glm::ivec3 scroll_offset{ 0 };
    uint32_t full_irr_tex_idx = 0u;
    uint32_t dyn_irr_tex_idx = 0u;
    uint32_t vis_tex_idx = 0u;
    uint32_t probe_data_tex_idx = 0u;
    float hysteresis = 0.96f;
    bool active = false;
};

// Owns DDGI probe-volume CPU state (toroidal scrolling, warmup hysteresis) and
// lazily allocated GPU atlases bound to g_rwTex2D slots 8..13.
class DdgiVolume {
public:
    DdgiVolume() = default;
    ~DdgiVolume();

    DdgiVolume(const DdgiVolume&) = delete;
    DdgiVolume& operator=(const DdgiVolume&) = delete;

    [[nodiscard]] VoidResult initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir);
    [[nodiscard]] VoidResult ensure_resources(DdgiQuality quality);
    void release_resources();
    void shutdown();

    void reset_volume() noexcept;
    void begin_frame(const glm::vec3& cam_pos, const glm::vec3& cam_forward) noexcept;
    void record_update(VkCommandBuffer cmd, const RtPipeline& rt_pipeline, uint32_t tlas_slot, bool has_sky3d,
                       uint32_t warmup_iterations = 1u);

    [[nodiscard]] bool is_ready() const noexcept { return m_resources_allocated && m_quality != DdgiQuality::Off; }
    [[nodiscard]] DdgiQuality quality() const noexcept { return m_quality; }
    [[nodiscard]] DdgiGpuParams gpu_params() const noexcept;

private:
    rhi::vk::VkDeviceContext* m_rhi = nullptr;
    std::filesystem::path m_shader_dir;

    DdgiQuality m_quality = DdgiQuality::Off;
    ddgi_detail::DdgiTierSpec m_spec{};
    bool m_resources_allocated = false;
    bool m_textures_initialized_layout = false;

    // CPU toroidal scrolling & warmup state
    bool m_has_origin = false;
    bool m_force_full_reset = true;
    bool m_current_frame_full_reset = true;
    glm::ivec3 m_grid_origin{ 0, 0, 0 };
    glm::ivec3 m_scroll_offset{ 0, 0, 0 };
    glm::ivec3 m_last_reset_delta{ 0, 0, 0 };
    uint32_t m_frames_since_reset = 0u;
    uint32_t m_frame_index = 0u;
    float m_hysteresis = 0.0f;

    // GPU textures (bound to g_rwTex2D slots 8..13)
    rhi::TextureHandle m_ray_hit_a_tex{};
    rhi::TextureHandle m_ray_hit_b_tex{};
    rhi::TextureHandle m_full_irr_tex{};
    rhi::TextureHandle m_dyn_irr_tex{};
    rhi::TextureHandle m_vis_tex{};
    rhi::TextureHandle m_probe_data_tex{};

    uint32_t m_full_irr_bindless_idx = 0u;
    uint32_t m_dyn_irr_bindless_idx = 0u;
    uint32_t m_vis_bindless_idx = 0u;
    uint32_t m_probe_data_bindless_idx = 0u;

    // Compute pipelines (loaded lazily when rhi.supports_ray_tracing())
    rhi::PipelineHandle m_irr_pipe{};
    rhi::PipelineHandle m_vis_pipe{};
    rhi::PipelineHandle m_reloc_pipe{};
    VkPipeline m_vk_irr_pipe = VK_NULL_HANDLE;
    VkPipeline m_vk_vis_pipe = VK_NULL_HANDLE;
    VkPipeline m_vk_reloc_pipe = VK_NULL_HANDLE;
};

} // namespace slw::renderer
