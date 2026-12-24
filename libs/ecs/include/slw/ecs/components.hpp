#pragma once

#include <entt/entt.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <string>

namespace slw::ecs {

inline constexpr uint32_t kInvalidExternalId = UINT32_MAX;

// Light flags shared between CPU ECS, Scene IR, and HLSL shaders (types.hlsli).
inline constexpr uint32_t kLightFlagEnabled         = 1u << 0u;
inline constexpr uint32_t kLightFlagBakedInLightmap = 1u << 1u; // Skip in world.hlsl (baked into BSP lightmap)
inline constexpr uint32_t kLightFlagDynamic         = 1u << 2u; // Eligible for dynamic specular glints in water.hlsl

enum class LightKind : uint8_t {
    Point       = 0,
    Spot        = 1,
    Directional = 2,
};

// Stable external entity ID matching BSP EntityList::entities index / SimSnapshot keys.
struct EntityId {
    uint32_t value = kInvalidExternalId;
};

struct NameTag {
    std::string className;
    std::string targetName;
    std::string parentName;
};

struct LocalTransform {
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle: (pitch, yaw, roll) degrees
    glm::quat localQuat{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool useLocalQuat = false;
};

struct WorldTransform {
    glm::vec3 pos{ 0.0f };
    glm::vec3 angles{ 0.0f };
    glm::vec3 prevPos{ 0.0f };
    glm::quat rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat prevRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::mat4 matrix{ 1.0f };
};

struct ParentLink {
    entt::entity parent = entt::null;
    uint32_t parentExternalId = kInvalidExternalId;
    glm::vec3 localPosOffset{ 0.0f };
    glm::quat localRotOffset{ 1.0f, 0.0f, 0.0f, 0.0f };
};

struct Visibility {
    bool alive = true;
    bool enabled = true;
    bool visible = true;
    bool renderTracked = false;
    uint32_t bodyGroup = 0;
};

struct LocalBounds {
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
};

struct LightComponent {
    LightKind kind = LightKind::Point;
    glm::vec3 linearColor{ 1.0f }; // Normalized or pre-scaled linear HDR RGB
    float intensity = 1.0f;        // Linear HDR brightness scalar
    float radius = 256.0f;         // Finite culling sphere radius (0 for directional)
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    float stopDot = 0.0f;          // Inner cone cosine (Spot)
    float stopDot2 = 0.0f;         // Outer cone cosine (Spot)
    float spotExponent = 1.0f;
    uint32_t flags = kLightFlagEnabled;
    bool on = true;
};

struct LightStyle {
    int32_t styleIndex = 0;
    std::string customPattern;
    float currentMultiplier = 1.0f;
    float prevEffectiveIntensity = 0.0f;
};

// Optional motion/flicker component for --stress-lights / --stress-entities benchmarking.
struct StressOrbitComponent {
    glm::vec3 center{ 0.0f };
    float orbitRadius = 128.0f;
    float angularSpeed = 0.8f; // rad/sec
    float verticalAmp = 24.0f;
    float phase = 0.0f;
    float baseIntensity = 1.0f;
    bool flicker = false;
};

} // namespace slw::ecs
