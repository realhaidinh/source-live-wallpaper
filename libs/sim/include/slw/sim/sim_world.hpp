#pragma once

#include "slw/ecs/components.hpp"
#include "slw/formats/ain.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/entity.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/nav_graph.hpp"
#include "slw/sim/sim_components.hpp"
#include "slw/sim/sim_snapshot.hpp"

#include <entt/entt.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::sim {

inline constexpr double kSimTickRateHz = 20.0;
inline constexpr double kSimDt         = 1.0 / kSimTickRateHz; // 0.05 s (50 ms)
inline constexpr uint32_t kMaxEventsPerTick = 256u;

struct EntityBounds {
    uint32_t entityId = 0; // Matches external EntityList index
    glm::vec3 localMins{ 0.0f };
    glm::vec3 localMaxs{ 0.0f };
};

struct EntitySkeletonBinding {
    uint32_t entityId = 0;
    uint32_t skeletonIndex = UINT32_MAX;
    int32_t initialSequence = 0;
    bool holdAnimation = false;
    bool randomAnimation = false;
    float playbackRate = 1.0f;
};

// Fixed 20 Hz deterministic Source Entity I/O & rigid-motion simulation world (pure EnTT SimRegistry).
class SimWorld {
public:
    void Clear();

    // Loads BSP entities into SimRegistry, attaches optional brush bounds (keyed by entity index in list.entities),
    // builds parent hierarchy, and schedules logic_auto OnMapSpawn events at t = 0.
    void Load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds = {});

    // Attaches lightweight skeleton sequence/pose-parameter metadata for animated prop_dynamic / NPC entities.
    void SetSkeletonData(
        std::span<const formats::ParsedSkeleton> skeletons,
        std::span<const EntitySkeletonBinding> bindings);

    // Attaches M10 navigation nodegraph (.ain) and brush/displacement grounding BVH.
    void SetNavigationData(const formats::AinGraph& ain, NavCollisionBvh collisionBvh);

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
    [[nodiscard]] entt::registry& Registry() noexcept { return m_registry; }
    [[nodiscard]] const entt::registry& Registry() const noexcept { return m_registry; }
    [[nodiscard]] entt::entity FindEntity(uint32_t externalId) const noexcept;
    [[nodiscard]] entt::entity FindFirstHandleByTarget(std::string_view targetName) const noexcept;
    [[nodiscard]] uint32_t FindFirstEntityByTarget(std::string_view targetName) const noexcept;
    [[nodiscard]] size_t PendingEventCount() const noexcept { return m_ioQueue.Size(); }
    [[nodiscard]] const NavGraph& NavigationGraph() const noexcept { return m_navGraph; }
    [[nodiscard]] const NavCollisionBvh& CollisionBvh() const noexcept { return m_collisionBvh; }
    [[nodiscard]] uint32_t ActiveNpcCount() const noexcept;

private:
    void DrainReadyEvents(uint32_t& ioProcessed);
    void ApplyInput(entt::entity handle, const SimIoEvent& ev);
    void AttachParent(entt::entity childHandle, entt::entity parentHandle);
    void UpdateEntityWorldTransform(entt::entity handle, uint32_t visitingStamp, uint32_t doneStamp);
    void ResolveHierarchy();
    void RunTimerSystem();
    void RunDoorSystem(float fdt);
    void RunRotatingSystem(float fdt);
    void RunTrackTrainSystem(float fdt);
    void RunFogLerpSystem();
    void RunAnimSystem(float fdt);
    void RunStressMotionSystem(double dt);
    void RunLightStyleSystem();
    void RunNpcMakerSystem();
    void RunActBusySystem();
    void RunScriptedSequenceSystem();
    void RunNpcNavigationSystem(float fdt);
    void ResolveNpcSequences(entt::entity handle, NpcComponent& npc, const AnimComponent& ac);
    int32_t FindSequenceForActivityOrName(uint32_t skeletonIndex, std::string_view nameOrActivity, int32_t fallbackSeq) const;
    entt::entity SpawnNpcFromMaker(entt::entity makerHandle, bool forced, uint32_t activatorId);
    void DespawnNpc(entt::entity npcHandle);
    void ReleaseNpcHint(entt::entity npcHandle);
    bool AssignNpcMoveGoal(entt::entity npcHandle, const glm::vec3& goalPos, bool run, bool alignYaw, float yawDeg);
    bool StartActBusyForNpc(entt::entity goalHandle, entt::entity npcHandle, std::string_view forcedHintName = {});
    bool StartActBusyLeaveForNpc(entt::entity goalHandle, entt::entity npcHandle);
    bool StartScriptedSequence(entt::entity seqHandle, bool moveOnly, uint32_t activatorId);
    void CancelScriptedSequence(entt::entity seqHandle);
    bool StartScriptedSchedule(entt::entity schedHandle, uint32_t activatorId);
    void StartSequenceOnEntity(entt::entity handle, AnimComponent& ac, int32_t newSeq, bool resetCycle, uint32_t activatorId);
    void UpdateCameraSnapshot();
    void UpdateFogSnapshot();
    void UpdateTonemapSnapshot();
    void SeedRandom(uint64_t seed) noexcept { m_rngState = seed; }
    uint32_t NextRandom() noexcept;

    struct SimSequenceMeta {
        std::string name;
        float duration = 0.0f;
        float fadeInTime = 0.2f;
        bool looping = false;
    };
    struct SimPoseParamMeta {
        std::string name;
        float start = 0.0f;
        float end = 1.0f;
    };
    struct SimSkeletonMeta {
        std::vector<SimSequenceMeta> sequences;
        std::vector<SimPoseParamMeta> poseParams;
    };

    std::vector<SimSkeletonMeta> m_skeletons;
    entt::registry m_registry;
    std::unordered_map<uint32_t, entt::entity> m_entityHandles;
    std::unordered_map<std::string, std::vector<entt::entity>> m_targetIndex;
    EntityIoQueue m_ioQueue;

    double m_prevSimTime = 0.0;
    double m_simTime = 0.0;
    uint64_t m_tickIndex = 0;
    uint32_t m_hierarchyStamp = 0;

    CameraSnapshot m_camera{};
    FogSnapshot m_fog{};
    TonemapSnapshot m_tonemap{};
    entt::entity m_activeCam = entt::null;
    entt::entity m_activeZoom = entt::null;
    entt::entity m_activeFog = entt::null;
    entt::entity m_activeTonemap = entt::null;
    float m_defaultFov43 = 75.0f;
    uint32_t m_nextStressEntityId = 0x80000000u;
    uint32_t m_nextDynamicNpcId = 500000u;

    NavGraph m_navGraph;
    NavCollisionBvh m_collisionBvh;

    uint64_t m_rngState = 0x9E3779B97F4A7C15ull; // Deterministic xorshift64* seed
};

} // namespace slw::sim
