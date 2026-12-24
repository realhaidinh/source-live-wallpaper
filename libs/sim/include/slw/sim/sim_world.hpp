#pragma once

#include "slw/ecs/components.hpp"
#include "slw/formats/entity.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/sim_snapshot.hpp"

#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::sim {

inline constexpr double kSimTickRateHz = 20.0;
inline constexpr double kSimDt         = 1.0 / kSimTickRateHz; // 0.05 s (50 ms)

struct EntityBounds {
    uint32_t entityId = 0; // Matches index in SimWorld::Entities()
    glm::vec3 localMins{ 0.0f };
    glm::vec3 localMaxs{ 0.0f };
};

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

struct SimEntityState {
    uint32_t id = 0;
    std::string className;
    std::string targetName;
    std::string parentName;
    SimEntityKind kind = SimEntityKind::Generic;

    // Raw properties & mutable I/O outputs (timesToFire decrements on fire)
    std::vector<formats::EntityProperty> properties;
    std::vector<formats::EntityOutput> outputs;

    // Spatial state (local relative to parent when parentId != kInvalidEntityId)
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    glm::vec3 worldOrigin{ 0.0f };
    glm::vec3 worldAngles{ 0.0f };
    glm::vec3 prevWorldOrigin{ 0.0f };
    glm::quat prevWorldRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat currWorldRot{ 1.0f, 0.0f, 0.0f, 0.0f };

    uint32_t parentId = kInvalidEntityId;
    glm::vec3 localPosOffset{ 0.0f };
    glm::quat localRotOffset{ 1.0f, 0.0f, 0.0f, 0.0f };

    // Visibility / lifecycle
    bool alive = true;
    bool enabled = true;
    bool visible = true;
    bool renderTracked = false; // Emitted into SimSnapshot::transforms
    uint32_t bodyGroup = 0;

    // Brush/model local bounding box (for func_door travel distance)
    glm::vec3 localMins{ 0.0f };
    glm::vec3 localMaxs{ 0.0f };

    // func_door / func_door_rotating
    glm::vec3 doorClosedPos{ 0.0f };
    glm::vec3 doorOpenPos{ 0.0f };
    glm::quat doorClosedRot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 doorRotAxisLocal{ 0.0f, 0.0f, 1.0f };
    float doorRotDistanceDeg = 90.0f;
    float doorProgress = 0.0f; // 0 = closed, 1 = open
    float doorTarget = 0.0f;   // 0 or 1
    float doorSpeed = 100.0f;  // units/sec or deg/sec
    float doorWait = -1.0f;    // seconds before auto-close (<0 = never)
    double doorAutoCloseAt = -1.0;
    bool doorLocked = false;

    // func_rotating
    bool rotActive = false;
    float rotSpeed = 0.0f;     // current signed deg/sec
    float rotMaxSpeed = 100.0f;
    float rotInitialSign = 1.0f;
    glm::vec3 rotAxisLocal{ 0.0f, 0.0f, 1.0f };
    glm::quat localQuat{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool useLocalQuat = false;

    // func_tracktrain / path_track
    std::string trainTargetName;
    float trainSpeed = 0.0f;
    float trainMaxSpeed = 100.0f;
    float trainHeight = 0.0f;
    int32_t trainOrientationType = 1; // 0=none, 1=near path, 2=linear blend
    uint32_t trainCurrentTrackId = kInvalidEntityId;
    uint32_t trainNextTrackId = kInvalidEntityId;
    uint32_t prevTrackId = kInvalidEntityId; // Reverse link for path_track nodes

    // logic_timer
    bool timerUseRandom = false;
    float timerRefire = 1.0f;
    float timerLower = 1.0f;
    float timerUpper = 2.0f;
    double timerNextFireAt = 0.0;

    // logic_case
    std::array<std::string, 16> caseValues{};
    uint32_t caseShuffleMask = 0;

    // math_counter
    float counterValue = 0.0f;
    float counterMin = 0.0f;
    float counterMax = 0.0f;

    // point_template
    std::vector<std::string> templateNames;

    // point_viewcontrol / env_zoom
    std::string camTargetName;
    float camFov43 = 75.0f;
    bool camActive = false;
    float zoomFov43 = 75.0f;

    // env_fog_controller (M7)
    bool fogEnabled = false;
    bool fogBlend = false;
    bool fogRadial = false;
    glm::vec3 fogColor{ 0.7f, 0.75f, 0.8f };
    glm::vec3 fogColor2{ 1.0f, 1.0f, 1.0f };
    glm::vec3 fogDir{ 1.0f, 0.0f, 0.0f };
    float fogStart = 512.0f;
    float fogEnd = 20000.0f;
    float fogMaxDensity = 1.0f;
    float fogFarZ = -1.0f;
    float fogLerpStartDist = 512.0f;
    float fogLerpEndDist = 20000.0f;
    float fogLerpMaxDensity = 1.0f;
    glm::vec3 fogLerpColor{ 0.7f, 0.75f, 0.8f };
    glm::vec3 fogLerpColor2{ 1.0f, 1.0f, 1.0f };
    float fogFromStartDist = 512.0f;
    float fogFromEndDist = 20000.0f;
    float fogFromMaxDensity = 1.0f;
    glm::vec3 fogFromColor{ 0.7f, 0.75f, 0.8f };
    glm::vec3 fogFromColor2{ 1.0f, 1.0f, 1.0f };
    float fogLerpDuration = 0.0f;
    double fogLerpStartTime = -1.0;

    // env_tonemap_controller (M7)
    float autoExposureMin = 0.5f;
    float autoExposureMax = 2.0f;
    float tonemapRate = 1.0f;
    float bloomScale = 1.0f;

    // env_sprite (M7)
    glm::vec3 spriteColor{ 1.0f };
    float spriteAlpha = 1.0f;
    float spriteScale = 1.0f;
    int32_t spriteRenderMode = 5;
};

// Fixed 20 Hz deterministic Source Entity I/O & rigid-motion simulation world (M6).
class SimWorld {
public:
    void Clear();

    // Loads BSP entities, attaches optional brush bounds (keyed by entity index in list.entities),
    // builds parent hierarchy, and schedules logic_auto OnMapSpawn events at t = 0.
    void Load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds = {});

    // Advances simulation by exactly one fixed tick (dt defaults to kSimDt = 0.05 s).
    void Step(double dt = kSimDt);

    // Manually triggers an Entity I/O input (used by tests & scripted events).
    void DispatchInput(
        std::string_view target,
        std::string_view input,
        std::string_view parameter = {},
        double delay = 0.0,
        uint32_t activatorId = kInvalidEntityId,
        uint32_t callerId = kInvalidEntityId);

    // Writes the current interpolated-pair state into outSnapshot (reusing vector capacity).
    void WriteSnapshot(SimSnapshot& outSnapshot) const;

    // Stress / benchmark spawners into the EnTT SimRegistry.
    void SpawnStressLights(uint32_t count, const glm::vec3& center);
    void SpawnStressEntities(uint32_t count, const glm::vec3& center);

    [[nodiscard]] double SimTime() const noexcept { return m_simTime; }
    [[nodiscard]] uint64_t TickIndex() const noexcept { return m_tickIndex; }
    [[nodiscard]] const std::vector<SimEntityState>& Entities() const noexcept { return m_entities; }
    [[nodiscard]] entt::registry& Registry() noexcept { return m_registry; }
    [[nodiscard]] const entt::registry& Registry() const noexcept { return m_registry; }
    [[nodiscard]] uint32_t FindFirstEntityByTarget(std::string_view targetName) const noexcept;
    [[nodiscard]] size_t PendingEventCount() const noexcept { return m_ioQueue.Size(); }

private:
    void DrainReadyEvents(uint32_t& ioProcessed);
    void ApplyInput(SimEntityState& ent, const SimIoEvent& ev);
    void ResolveHierarchy();
    void UpdateEntityWorldTransform(uint32_t idx, std::vector<uint8_t>& visitState);
    void AttachParent(SimEntityState& child, uint32_t parentId);
    void UpdateCameraSnapshot();
    void RunStressMotionSystem(double dt);
    void RunLightStyleSystem();
    void SyncEcsTransforms();
    void SeedRandom(uint64_t seed) noexcept { m_rngState = seed; }
    uint32_t NextRandom() noexcept;

    entt::registry m_registry;
    std::unordered_map<uint32_t, entt::entity> m_entityHandles;
    std::vector<SimEntityState> m_entities;
    std::vector<uint32_t> m_renderTrackedIds;
    std::vector<uint32_t> m_spriteIds;
    std::unordered_map<std::string, std::vector<uint32_t>> m_targetIndex;
    EntityIoQueue m_ioQueue;
    uint32_t m_nextStressEntityId = 1000000u;

    double m_prevSimTime = 0.0;
    double m_simTime = 0.0;
    uint64_t m_tickIndex = 0;

    CameraSnapshot m_camera{};
    FogSnapshot m_fog{};
    TonemapSnapshot m_tonemap{};
    uint32_t m_activeCamId = kInvalidEntityId;
    uint32_t m_activeZoomId = kInvalidEntityId;
    uint32_t m_activeFogId = kInvalidEntityId;
    uint32_t m_activeTonemapId = kInvalidEntityId;
    float m_defaultFov43 = 75.0f;

    uint64_t m_rngState = 0x9E3779B97F4A7C15ull;
    static constexpr uint32_t kMaxEventsPerTick = 512u;
};

} // namespace slw::sim
