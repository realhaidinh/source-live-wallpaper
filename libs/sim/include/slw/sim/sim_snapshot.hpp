#pragma once

#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace slw::sim {

inline constexpr uint32_t kMaxAnimPoseParams = 8u;

// Per-entity rigid transform interpolated between previous and current 20 Hz sim ticks.
struct EntityRenderTransform {
    uint32_t entityId = 0;
    uint32_t templateEntityId = UINT32_MAX; // Non-invalid for runtime-cloned NPCs (M10)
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

struct FogSnapshot {
    bool active = false;
    bool enabled = false;
    bool blend = false;
    bool radial = false;
    glm::vec3 color{ 0.7f, 0.75f, 0.8f };  // sRGB 0..1 from Hammer
    glm::vec3 color2{ 1.0f, 1.0f, 1.0f };  // sRGB 0..1 secondary directional color
    glm::vec3 dir{ 1.0f, 0.0f, 0.0f };
    float start = 512.0f;
    float end = 20000.0f;
    float maxDensity = 1.0f;
    float farZ = -1.0f;
};

struct TonemapSnapshot {
    bool active = false;
    float autoExposureMin = 0.5f;
    float autoExposureMax = 2.0f;
    float tonemapRate = 1.0f;
    float bloomScale = 1.0f;
};

struct SpriteSnapshot {
    uint32_t entityId = 0;
    glm::vec3 prevPos{ 0.0f };
    glm::vec3 currPos{ 0.0f };
    glm::vec3 color{ 1.0f }; // sRGB 0..1
    float alpha = 1.0f;
    float scale = 1.0f;
    bool visible = true;
    int32_t renderMode = 5;
};

struct LightSnapshot {
    uint32_t entityId = 0;
    uint8_t kind = 0; // 0=Point, 1=Spot, 2=Directional
    uint32_t flags = 0;
    glm::vec3 prevPos{ 0.0f };
    glm::vec3 currPos{ 0.0f };
    glm::vec3 prevDir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 currDir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 linearColor{ 1.0f };
    float prevIntensity = 0.0f;
    float currIntensity = 0.0f;
    float radius = 256.0f;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    float stopDot = 0.0f;
    float stopDot2 = 0.0f;
    float spotExponent = 1.0f;
};

// Per-entity skeletal animation state interpolated between prev and curr 20 Hz sim ticks
// (Spec v3.1 Section 8.2: snapshots carry AnimState, never bone matrices).
struct AnimSnapshot {
    uint32_t entityId = 0;
    uint32_t skeletonIndex = UINT32_MAX;
    int32_t seq = 0;
    int32_t prevSeq = -1;
    float prevCycle = 0.0f;
    float currCycle = 0.0f;
    float prevSeqPrevCycle = 0.0f;
    float prevSeqCurrCycle = 0.0f;
    float prevBlendWeight = 1.0f;
    float currBlendWeight = 1.0f;
    std::array<float, kMaxAnimPoseParams> prevPoseParams{};
    std::array<float, kMaxAnimPoseParams> currPoseParams{};
    uint8_t poseParamCount = 0;
    bool looping = true;
    bool prevSeqLooping = true;
};

// Published from Sim thread -> Render thread via TripleBuffer<SimSnapshot>.
struct SimSnapshot {
    double prevSimTime = 0.0;
    double simTime = 0.0;
    double publishTime = 0.0; // Monotonic steady-clock seconds when Sim published this snapshot
    uint64_t tickIndex = 0;
    CameraSnapshot camera{};
    FogSnapshot fog{};
    TonemapSnapshot tonemap{};
    std::vector<EntityRenderTransform> transforms;
    std::vector<SpriteSnapshot> sprites;
    std::vector<LightSnapshot> lights;
    std::vector<AnimSnapshot> anims;
};

// Converts Source QAngle (pitch, yaw, roll degrees, Rz(yaw) * Ry(pitch) * Rx(roll)) to unit quaternion.
[[nodiscard]] glm::quat QAngleToQuat(const glm::vec3& qangleDeg) noexcept;

// Shortest-arc angle interpolation (degrees) for smooth camera yaw/pitch/roll blending.
[[nodiscard]] glm::vec3 LerpQAngle(const glm::vec3& aDeg, const glm::vec3& bDeg, float alpha) noexcept;

// Computes interpolated model matrix (T * R) for a dynamic entity.
[[nodiscard]] glm::mat4 InterpolateTransformMatrix(const EntityRenderTransform& t, float alpha) noexcept;

} // namespace slw::sim
