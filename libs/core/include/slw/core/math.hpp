#pragma once

#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cmath>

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

[[nodiscard]] inline BasisVectors QAngleToBasis(const glm::vec3& qangleDeg) noexcept {
    const float p = glm::radians(qangleDeg.x); // pitch around Y
    const float y = glm::radians(qangleDeg.y); // yaw around Z
    const float r = glm::radians(qangleDeg.z); // roll around X

    const float sp = std::sin(p), cp = std::cos(p);
    const float sy = std::sin(y), cy = std::cos(y);
    const float sr = std::sin(r), cr = std::cos(r);

    BasisVectors b{};
    // Rz(y) * Ry(p) * Rx(r) applied to (+X, +Y, +Z)
    b.forward = glm::vec3(cp * cy, cp * sy, -sp);
    b.left    = glm::vec3(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp);
    b.up      = glm::vec3(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);
    return b;
}

// Source Engine specifies FOV as horizontal degrees at a 4:3 reference aspect ratio.
// Preserves vertical FOV and expands horizontal FOV for widescreen displays (Hor+).
[[nodiscard]] inline float SourceFov43ToVerticalRad(float fov43Deg) noexcept {
    const float halfHoriz43Rad = 0.5f * glm::radians(fov43Deg);
    const float tanHalfVert = std::tan(halfHoriz43Rad) * (3.0f / 4.0f);
    return 2.0f * std::atan(tanHalfVert);
}

[[nodiscard]] inline float SourceFov43ToHorizontalDeg(float fov43Deg, float aspect) noexcept {
    const float vFovRad = SourceFov43ToVerticalRad(fov43Deg);
    const float hFovRad = 2.0f * std::atan(std::tan(0.5f * vFovRad) * aspect);
    return glm::degrees(hFovRad);
}

// Builds a standard Vulkan clip-space perspective matrix [0, 1] depth (Y-flip handled via negative viewport height).
[[nodiscard]] inline glm::mat4 MakePerspectiveVulkanZO(
    float fov43Deg,
    float aspect,
    float zNear,
    float zFar) noexcept {
    const float vFovRad = SourceFov43ToVerticalRad(fov43Deg);
    return glm::perspectiveRH_ZO(vFovRad, aspect, zNear, zFar);
}

} // namespace slw::math
