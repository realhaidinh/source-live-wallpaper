#pragma once

#include "slw/core/string_util.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string_view>

namespace slw::math {

// Source Engine World Space conventions (Spec v3.1 Section 6.5):
// - Right-handed Z-up: +X forward, +Y left, +Z up (Hammer units).
// - QAngle = (pitch, yaw, roll) in degrees, applied as Rz(yaw) * Ry(pitch) * Rx(roll).
// - Positive pitch rotates nose DOWN (around +Y axis in right-handed Z-up).
struct BasisVectors {
    glm::vec3 forward;
    glm::vec3 left;
    glm::vec3 up;
};

[[nodiscard]] inline BasisVectors qangle_to_basis(const glm::vec3& qangle_deg) noexcept {
    const float p = glm::radians(qangle_deg.x); // pitch around Y
    const float y = glm::radians(qangle_deg.y); // yaw around Z
    const float r = glm::radians(qangle_deg.z); // roll around X

    const float sp = std::sin(p), cp = std::cos(p);
    const float sy = std::sin(y), cy = std::cos(y);
    const float sr = std::sin(r), cr = std::cos(r);

    BasisVectors b{};
    // Rz(y) * Ry(p) * Rx(r) applied to (+X, +Y, +Z)
    b.forward = glm::vec3(cp * cy, cp * sy, -sp);
    b.left = glm::vec3(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp);
    b.up = glm::vec3(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);
    return b;
}

[[nodiscard]] inline float wrap_angle_deg(float deg) noexcept {
    float r = std::fmod(deg + 180.0f, 360.0f);
    if (r < 0.0f) r += 360.0f;
    return r - 180.0f;
}

[[nodiscard]] inline float move_yaw_toward(float current_deg, float target_deg, float max_delta_deg) noexcept {
    const float diff = wrap_angle_deg(target_deg - current_deg);
    if (std::fabs(diff) <= max_delta_deg) return wrap_angle_deg(target_deg);
    return wrap_angle_deg(current_deg + std::copysign(max_delta_deg, diff));
}

[[nodiscard]] inline glm::vec3 direction_to_qangle(const glm::vec3& dir) noexcept {
    const float len = glm::length(dir);
    if (len < 1e-6f) return glm::vec3(0.0f);
    const glm::vec3 d = dir / len;
    const float yaw = glm::degrees(std::atan2(d.y, d.x));
    const float pitch = glm::degrees(std::asin(std::clamp(-d.z, -1.0f, 1.0f)));
    return glm::vec3(pitch, yaw, 0.0f);
}

[[nodiscard]] inline glm::quat qangle_to_quat(const glm::vec3& qangle_deg) noexcept {
    const BasisVectors b = qangle_to_basis(qangle_deg);
    const glm::mat3 rot(b.forward, b.left, b.up);
    return glm::normalize(glm::quat_cast(rot));
}

[[nodiscard]] inline glm::vec3 quat_to_qangle(const glm::quat& q) noexcept {
    const glm::vec3 fwd = q * glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 left = q * glm::vec3(0.0f, 1.0f, 0.0f);
    const float pitch = glm::degrees(std::asin(std::clamp(-fwd.z, -1.0f, 1.0f)));
    const float cos_p = std::sqrt(std::max(0.0f, 1.0f - fwd.z * fwd.z));
    if (cos_p > 1e-5f) {
        const float yaw = glm::degrees(std::atan2(fwd.y, fwd.x));
        const glm::vec3 up = q * glm::vec3(0.0f, 0.0f, 1.0f);
        const float roll = glm::degrees(std::atan2(left.z, up.z));
        return glm::vec3(pitch, yaw, roll);
    }
    const float yaw = glm::degrees(std::atan2(-left.x, left.y));
    return glm::vec3(pitch, yaw, 0.0f);
}

[[nodiscard]] inline glm::vec3 lerp_qangle(const glm::vec3& a_deg, const glm::vec3& b_deg, float alpha) noexcept {
    return glm::vec3(a_deg.x + wrap_angle_deg(b_deg.x - a_deg.x) * alpha,
                     a_deg.y + wrap_angle_deg(b_deg.y - a_deg.y) * alpha,
                     a_deg.z + wrap_angle_deg(b_deg.z - a_deg.z) * alpha);
}

// Source Engine specifies FOV as horizontal degrees at a 4:3 reference aspect ratio.
// Preserves vertical FOV and expands horizontal FOV for widescreen displays (Hor+).
[[nodiscard]] inline float source_fov43_to_vertical_rad(float fov43_deg) noexcept {
    const float half_horiz43_rad = 0.5f * glm::radians(fov43_deg);
    const float tan_half_vert = std::tan(half_horiz43_rad) * (3.0f / 4.0f);
    return 2.0f * std::atan(tan_half_vert);
}

[[nodiscard]] inline float source_fov43_to_horizontal_deg(float fov43_deg, float aspect) noexcept {
    const float v_fov_rad = source_fov43_to_vertical_rad(fov43_deg);
    const float h_fov_rad = 2.0f * std::atan(std::tan(0.5f * v_fov_rad) * aspect);
    return glm::degrees(h_fov_rad);
}

// Builds a standard Vulkan clip-space perspective matrix [0, 1] depth (Y-flip handled via negative viewport height).
[[nodiscard]] inline glm::mat4 make_perspective_vulkan_zo(float fov43_deg, float aspect, float z_near,
                                                          float z_far) noexcept {
    const float v_fov_rad = source_fov43_to_vertical_rad(fov43_deg);
    return glm::perspectiveRH_ZO(v_fov_rad, aspect, z_near, z_far);
}

[[nodiscard]] inline float gamma22_byte_to_linear(uint8_t c) noexcept {
    return std::pow(static_cast<float>(c) / 255.0f, 2.2f);
}

[[nodiscard]] inline glm::vec3 srgb_to_linear(const glm::vec3& c) noexcept {
    return glm::pow(glm::clamp(c, glm::vec3(0.0f), glm::vec3(1.0f)), glm::vec3(2.2f));
}

inline void transform_aabb(const glm::mat4& m, const glm::vec3& local_min, const glm::vec3& local_max,
                           glm::vec3& out_min, glm::vec3& out_max) noexcept {
    const glm::vec3 center = 0.5f * (local_min + local_max);
    const glm::vec3 extents = 0.5f * (local_max - local_min);
    const glm::vec3 world_center = glm::vec3(m * glm::vec4(center, 1.0f));
    const glm::vec3 world_extents(
        std::fabs(m[0][0]) * extents.x + std::fabs(m[1][0]) * extents.y + std::fabs(m[2][0]) * extents.z,
        std::fabs(m[0][1]) * extents.x + std::fabs(m[1][1]) * extents.y + std::fabs(m[2][1]) * extents.z,
        std::fabs(m[0][2]) * extents.x + std::fabs(m[1][2]) * extents.y + std::fabs(m[2][2]) * extents.z);
    out_min = world_center - world_extents;
    out_max = world_center + world_extents;
}

// Parses 3 whitespace-separated floats (e.g. Source entity origin/angles strings).
[[nodiscard]] inline std::optional<glm::vec3> parse_vec3_ascii(std::string_view s) noexcept {
    s = util::trim_ascii(s);
    float vals[3] = { 0.0f, 0.0f, 0.0f };
    size_t pos = 0;
    for (int i = 0; i < 3; ++i) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t'))
            ++pos;
        if (pos >= s.size()) return std::nullopt;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t')
            ++pos;
        auto v = util::parse_float(s.substr(start, pos - start));
        if (!v.has_value()) return std::nullopt;
        vals[i] = *v;
    }
    return glm::vec3(vals[0], vals[1], vals[2]);
}

} // namespace slw::math
