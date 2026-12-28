#pragma once

#include "slw/core/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace slw::renderer::detail {

// Only opaque world casters share the same transform and need no per-draw shader data.
// Keep triangle lists separate if a trailing partial primitive would join the next draw.
inline bool can_merge_shadow_ranges(uint32_t first, uint32_t count, uint32_t next_first, uint32_t next_count) noexcept {
    return count % 3u == 0u && static_cast<uint64_t>(first) + count == next_first &&
           next_count <= std::numeric_limits<uint32_t>::max() - count;
}

inline glm::mat4 build_ortho_csm_matrix(const glm::vec3& cam_origin, const math::BasisVectors& basis, float aspect,
                                        float fov43_deg, float z_near, float z_far, const glm::vec3& dir_to_sun,
                                        uint32_t tile_res) noexcept {
    // The far corners are furthest from the slice midpoint. Compute the radius in camera space
    // so camera translation and rotation cannot perturb its quantization.
    const float half_depth = 0.5f * (z_far - z_near);
    const glm::vec3 center = cam_origin + basis.forward * (z_near + half_depth);
    const float h_fov_rad = glm::radians(math::source_fov43_to_horizontal_deg(fov43_deg, aspect));
    const float half_width = z_far * std::tan(h_fov_rad * 0.5f);
    const float half_height = half_width / std::max(aspect, 1e-3f);
    const float extent = glm::length(glm::vec3(half_width, half_height, half_depth));
    // Leave half a texel on each side for rounding the center.
    const float resolution = static_cast<float>(std::max(tile_res, 2u));
    const float radius = std::ceil(extent * resolution / (resolution - 1.0f) * 16.0f) / 16.0f;
    const float texel_world = 2.0f * radius / resolution;

    const glm::vec3 sun_n =
        (glm::length(dir_to_sun) > 1e-4f) ? glm::normalize(dir_to_sun) : glm::vec3(0.0f, 0.0f, 1.0f);
    const glm::vec3 up_ref = (std::abs(sun_n.z) > 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    // Snap in a world-anchored light basis before translating the view to the cascade.
    glm::mat4 light_view = glm::lookAtRH(glm::vec3(0.0f), -sun_n, up_ref);
    glm::vec3 center_ls = glm::mat3(light_view) * center;
    center_ls.x = std::round(center_ls.x / texel_world) * texel_world;
    center_ls.y = std::round(center_ls.y / texel_world) * texel_world;
    const float z_pad = std::max(radius * 2.0f, 2048.0f);
    light_view[3] = glm::vec4(-center_ls.x, -center_ls.y, -center_ls.z - z_pad, 1.0f);
    const glm::mat4 light_proj = glm::orthoRH_ZO(-radius, radius, -radius, radius, 16.0f, z_pad * 2.0f + radius);
    return light_proj * light_view;
}

} // namespace slw::renderer::detail
