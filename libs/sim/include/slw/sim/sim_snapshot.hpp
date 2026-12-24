#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <vector>

namespace slw::sim {

// Per-entity rigid transform interpolated between previous and current 20 Hz sim ticks.
struct EntityRenderTransform {
    uint32_t entityId = 0;
    glm::vec3 prevPos{ 0.0f };
    glm::vec3 currPos{ 0.0f };
    glm::quat prevRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat currRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool visible = true;
    uint32_t bodyGroup = 0;
};

struct CameraSnapshot {
    glm::vec3 prevOrigin{ 0.0f };
    glm::vec3 currOrigin{ 0.0f };
    glm::vec3 prevAngles{ 0.0f }; // Source QAngle (pitch, yaw, roll) in degrees
    glm::vec3 currAngles{ 0.0f };
    float prevFov43 = 75.0f;
    float currFov43 = 75.0f;
    bool active = false;
};

// Published from Sim thread -> Render thread via TripleBuffer<SimSnapshot>.
struct SimSnapshot {
    double prevSimTime = 0.0;
    double simTime = 0.0;
    double publishTime = 0.0; // Monotonic steady-clock seconds when Sim published this snapshot
    uint64_t tickIndex = 0;
    CameraSnapshot camera{};
    std::vector<EntityRenderTransform> transforms;
};

// Converts Source QAngle (pitch, yaw, roll degrees, Rz(yaw) * Ry(pitch) * Rx(roll)) to unit quaternion.
[[nodiscard]] glm::quat QAngleToQuat(const glm::vec3& qangleDeg) noexcept;

// Shortest-arc angle interpolation (degrees) for smooth camera yaw/pitch/roll blending.
[[nodiscard]] glm::vec3 LerpQAngle(const glm::vec3& aDeg, const glm::vec3& bDeg, float alpha) noexcept;

// Computes interpolated model matrix (T * R) for a dynamic entity.
[[nodiscard]] glm::mat4 InterpolateTransformMatrix(const EntityRenderTransform& t, float alpha) noexcept;

} // namespace slw::sim
