#pragma once

#include "slw/formats/entity.hpp"

#include <entt/entt.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace slw::sim {

enum class SimEntityKind : uint8_t {
    Generic = 0,
    LogicAuto,
    LogicTimer,
    LogicRelay,
    LogicCase,
    MathCounter,
    PointTemplate,
    PointViewcontrol,
    InfoTarget,
    EnvZoom,
    EnvFogController,
    EnvTonemapController,
    EnvSprite,
    Light,
    PathTrack,
    FuncBrush,
    FuncIllusionary,
    FuncDoor,
    FuncDoorRotating,
    FuncRotating,
    FuncTracktrain,
    PropDynamic,
};

struct EntityKindTag {
    SimEntityKind kind = SimEntityKind::Generic;
};

struct EntityIoComponent {
    std::vector<formats::EntityProperty> properties;
    std::vector<formats::EntityOutput> outputs;
};

// Zero-size EnTT tag components for packed view iteration in WriteSnapshot().
struct RenderTrackedTag {};

// Per-entity memoization stamp for allocation-free ResolveHierarchy().
struct HierarchyVisit {
    uint32_t stamp = 0;
};

struct DoorComponent {
    glm::vec3 closedPos{ 0.0f };
    glm::vec3 openPos{ 0.0f };
    glm::quat closedRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 rotAxisLocal{ 0.0f, 0.0f, 1.0f };
    float rotDistanceDeg = 90.0f;
    float progress = 0.0f; // 0 = closed, 1 = open
    float target = 0.0f;   // 0 or 1
    float speed = 100.0f;  // units/sec or deg/sec
    float wait = -1.0f;    // seconds before auto-close (<0 = never)
    double autoCloseAt = -1.0;
    bool locked = false;
    bool isRotating = false;
};

struct RotatingComponent {
    bool active = false;
    float speed = 0.0f; // signed deg/sec
    float maxSpeed = 100.0f;
    float initialSign = 1.0f;
    glm::vec3 axisLocal{ 0.0f, 0.0f, 1.0f };
};

struct PathTrackComponent {
    entt::entity prevTrack = entt::null;
};

struct TrackTrainComponent {
    std::string targetName;
    float speed = 0.0f;
    float maxSpeed = 100.0f;
    float height = 0.0f;
    int32_t orientationType = 1; // 0=none, 1=near path, 2=linear blend
    entt::entity currentTrack = entt::null;
    entt::entity nextTrack = entt::null;
};

struct LogicTimerComponent {
    bool useRandom = false;
    float refire = 1.0f;
    float lower = 1.0f;
    float upper = 2.0f;
    double nextFireAt = 0.0;
};

struct LogicCaseComponent {
    std::array<std::string, 16> values{};
    uint32_t shuffleMask = 0;
};

struct MathCounterComponent {
    float value = 0.0f;
    float minVal = 0.0f;
    float maxVal = 0.0f;
};

struct PointTemplateComponent {
    std::vector<std::string> templateNames;
};

struct CameraControlComponent {
    std::string targetName;
    float fov43 = 75.0f;
    bool active = false;
};

struct ZoomControlComponent {
    float fov43 = 75.0f;
};

struct FogControllerComponent {
    bool enabled = false;
    bool blend = false;
    bool radial = false;
    glm::vec3 color{ 0.7f, 0.75f, 0.8f };
    glm::vec3 color2{ 1.0f, 1.0f, 1.0f };
    glm::vec3 dir{ 1.0f, 0.0f, 0.0f };
    float start = 512.0f;
    float end = 20000.0f;
    float maxDensity = 1.0f;
    float farZ = -1.0f;
    float lerpStartDist = 512.0f;
    float lerpEndDist = 20000.0f;
    float lerpMaxDensity = 1.0f;
    glm::vec3 lerpColor{ 0.7f, 0.75f, 0.8f };
    glm::vec3 lerpColor2{ 1.0f, 1.0f, 1.0f };
    float fromStartDist = 512.0f;
    float fromEndDist = 20000.0f;
    float fromMaxDensity = 1.0f;
    glm::vec3 fromColor{ 0.7f, 0.75f, 0.8f };
    glm::vec3 fromColor2{ 1.0f, 1.0f, 1.0f };
    float lerpDuration = 0.0f;
    double lerpStartTime = -1.0;
};

struct TonemapControllerComponent {
    float autoExposureMin = 0.5f;
    float autoExposureMax = 2.0f;
    float tonemapRate = 1.0f;
    float bloomScale = 1.0f;
};

struct SpriteComponent {
    glm::vec3 color{ 1.0f };
    float alpha = 1.0f;
    float scale = 1.0f;
    int32_t renderMode = 5;
};

struct AnimComponent {
    uint32_t skeletonIndex = UINT32_MAX;
    int32_t defaultSeq = 0;
    int32_t seq = 0;
    int32_t prevSeq = -1;
    float prevCycle = 0.0f;
    float cycle = 0.0f;
    float prevSeqPrevCycle = 0.0f;
    float prevSeqCycle = 0.0f;
    float prevBlendWeight = 1.0f;
    float blendWeight = 1.0f;
    float blendRate = 5.0f; // 1.0 / fadeInTime
    float playbackRate = 1.0f;
    bool holdAnimation = false;
    bool randomAnimation = false;
    bool finished = false;
    float minAnimTime = 5.0f;
    float maxAnimTime = 10.0f;
    double nextRandomTime = 0.0;
    std::array<float, 8> prevPoseParams{};
    std::array<float, 8> poseParams{};
    uint8_t poseParamCount = 0;
};

} // namespace slw::sim
