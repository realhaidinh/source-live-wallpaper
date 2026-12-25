#include "slw/sim/sim_world.hpp"
#include "slw/core/math.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>

namespace slw::sim {

namespace {

bool EqualsCI(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string ToLowerAscii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

float WrapAngleDeg(float deg) noexcept {
    float r = std::fmod(deg + 180.0f, 360.0f);
    if (r < 0.0f) r += 360.0f;
    return r - 180.0f;
}

float MoveYawToward(float currentDeg, float targetDeg, float maxDeltaDeg) noexcept {
    const float diff = WrapAngleDeg(targetDeg - currentDeg);
    if (std::abs(diff) <= maxDeltaDeg) return targetDeg;
    return WrapAngleDeg(currentDeg + std::copysign(maxDeltaDeg, diff));
}

} // namespace

void SimWorld::SetNavigationData(const formats::AinGraph& ain, NavCollisionBvh collisionBvh) {
    m_navGraph.Load(ain);
    m_collisionBvh = std::move(collisionBvh);

    // Immediately ground all alive non-template ground NPCs so frame 0 has no floor clipping.
    if (!m_collisionBvh.Empty()) {
        auto view = m_registry.view<NpcComponent, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility>();
        for (auto [h, npc, lt, wt, vis] : view.each()) {
            if (!vis.alive || npc.isTemplate || npc.hull != NpcHullKind::Ground) continue;
            if (auto hit = m_collisionBvh.TraceGround(lt.origin, 32.0f, 128.0f)) {
                lt.origin.z = hit->z;
                wt.pos.z = hit->z;
                wt.prevPos.z = hit->z;
                npc.groundedOnce = true;
            }
        }
    }
}

uint32_t SimWorld::ActiveNpcCount() const noexcept {
    uint32_t count = 0;
    auto view = m_registry.view<const NpcComponent, const ecs::Visibility>();
    for (auto [h, npc, vis] : view.each()) {
        if (vis.alive && !npc.isTemplate) {
            count += 1u;
        }
    }
    return count;
}

int32_t SimWorld::FindSequenceForActivityOrName(
    uint32_t skeletonIndex,
    std::string_view nameOrActivity,
    int32_t fallbackSeq) const {
    if (skeletonIndex >= m_skeletons.size() || nameOrActivity.empty()) {
        return fallbackSeq;
    }
    const auto& seqs = m_skeletons[skeletonIndex].sequences;
    auto findExact = [&](std::string_view name) -> int32_t {
        for (size_t i = 0; i < seqs.size(); ++i) {
            if (EqualsCI(seqs[i].name, name)) return static_cast<int32_t>(i);
        }
        return -1;
    };

    if (const int32_t direct = findExact(nameOrActivity); direct >= 0) {
        return direct;
    }

    // Map common HL2 ACT_BUSY_* and scripted activity names to sequence names
    auto tryCandidates = [&](std::initializer_list<std::string_view> names) -> int32_t {
        for (std::string_view n : names) {
            if (const int32_t idx = findExact(n); idx >= 0) return idx;
        }
        return -1;
    };

    if (EqualsCI(nameOrActivity, "ACT_BUSY_SIT_GROUND")) {
        if (int32_t s = tryCandidates({ "sit_ground", "Sit_Ground", "d1_t02_Plaza_Sit01_Idle", "idle_subtle" }); s >= 0) return s;
    } else if (EqualsCI(nameOrActivity, "ACT_BUSY_SIT_CHAIR") || EqualsCI(nameOrActivity, "d1_t02_Plaza_Sit02")) {
        if (int32_t s = tryCandidates({ "d1_t02_Plaza_Sit02", "d1_t02_Plaza_Sit01_Idle", "sit_chair", "sit_ground", "idle_subtle" }); s >= 0) return s;
    } else if (EqualsCI(nameOrActivity, "ACT_BUSY_LEAN_LEFT")) {
        if (int32_t s = tryCandidates({ "Lean_Left", "lean_left", "idle_subtle", "Idle01" }); s >= 0) return s;
    } else if (EqualsCI(nameOrActivity, "ACT_BUSY_LEAN_BACK")) {
        if (int32_t s = tryCandidates({ "Lean_Back", "lean_back", "idle_subtle", "Idle01" }); s >= 0) return s;
    } else if (EqualsCI(nameOrActivity, "ACT_BUSY_STAND") || EqualsCI(nameOrActivity, "ACT_BUSY_QUEUE")) {
        if (int32_t s = tryCandidates({ "batonidle1", "batonidle2", "idle_subtle", "Idle01", "idle01", "idle1" }); s >= 0) return s;
    }

    // Substring fallback (e.g. "sit" or "lean" or "idle")
    const std::string lower = ToLowerAscii(nameOrActivity);
    for (size_t i = 0; i < seqs.size(); ++i) {
        const std::string seqLower = ToLowerAscii(seqs[i].name);
        if (seqLower.find(lower) != std::string::npos) {
            return static_cast<int32_t>(i);
        }
    }

    return fallbackSeq;
}

void SimWorld::ResolveNpcSequences(entt::entity handle, NpcComponent& npc, const AnimComponent& ac) {
    (void)handle;
    if (ac.skeletonIndex >= m_skeletons.size()) return;
    const auto& seqs = m_skeletons[ac.skeletonIndex].sequences;
    if (seqs.empty()) return;

    auto pickFirst = [&](std::initializer_list<std::string_view> names) -> int32_t {
        for (std::string_view name : names) {
            for (size_t i = 0; i < seqs.size(); ++i) {
                if (EqualsCI(seqs[i].name, name)) return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    if (npc.hull == NpcHullKind::Air) {
        npc.idleSeq = pickFirst({ "idle", "Idle01", "Fly01", "fly", "hover", "idle01" });
        npc.walkSeq = pickFirst({ "Fly01", "fly", "idle", "Idle01", "hover" });
        npc.runSeq  = pickFirst({ "Fly01", "fly", "idle", "Idle01", "hover" });
    } else {
        npc.idleSeq = pickFirst({ "idle_subtle", "batonidle1", "Idle01", "idle01", "idle1", "Idle1", "idle" });
        npc.walkSeq = pickFirst({ "walk_all_Moderate", "walk_all", "Walk_all", "walk_all_holdbaton", "WalkN", "walk", "Walk" });
        npc.runSeq  = pickFirst({ "run_all", "Run_all", "run_all_holdbaton", "RunN", "run", "Run" });
    }

    if (npc.idleSeq < 0) npc.idleSeq = ac.defaultSeq;
    if (npc.walkSeq < 0) npc.walkSeq = npc.idleSeq;
    if (npc.runSeq < 0)  npc.runSeq  = npc.walkSeq;
}

void SimWorld::ReleaseNpcHint(entt::entity npcHandle) {
    auto* npc = m_registry.try_get<NpcComponent>(npcHandle);
    if (!npc || npc->reservedHint == entt::null) return;
    if (m_registry.valid(npc->reservedHint)) {
        if (auto* hint = m_registry.try_get<HintNodeComponent>(npc->reservedHint)) {
            if (hint->reservedBy == npcHandle) {
                hint->reservedBy = entt::null;
            }
        }
    }
    npc->reservedHint = entt::null;
    npc->busyActive = false;
}

void SimWorld::DespawnNpc(entt::entity npcHandle) {
    if (npcHandle == entt::null || !m_registry.valid(npcHandle)) return;
    ReleaseNpcHint(npcHandle);

    auto* vis = m_registry.try_get<ecs::Visibility>(npcHandle);
    if (vis) {
        vis->alive = false;
        vis->enabled = false;
        vis->visible = false;
    }

    bool isRuntimeClone = false;
    if (auto* npc = m_registry.try_get<NpcComponent>(npcHandle)) {
        isRuntimeClone = (npc->templateEntityId != UINT32_MAX);
        if (npc->ownerMaker != entt::null && m_registry.valid(npc->ownerMaker)) {
            if (auto* maker = m_registry.try_get<NpcMakerComponent>(npc->ownerMaker)) {
                maker->liveChildren = std::max(0, maker->liveChildren - 1);
                if (maker->allSpawnedFired && maker->liveChildren == 0) {
                    if (auto* makerIo = m_registry.try_get<EntityIoComponent>(npc->ownerMaker)) {
                        const uint32_t makerId = m_registry.get<ecs::EntityId>(npc->ownerMaker).value;
                        const uint32_t npcId = m_registry.get<ecs::EntityId>(npcHandle).value;
                        m_ioQueue.FireOutputList(m_simTime, npcId, makerId, makerIo->outputs, "OnAllSpawnedDead");
                    }
                }
            }
        }
        npc->goalKind = NpcGoalKind::None;
        npc->goalEntity = entt::null;
        npc->hasMoveGoal = false;
        npc->waypoints.clear();
    }

    // Reclaim runtime-cloned NPC entities to keep memory flat across multi-hour / 24h soaks.
    if (isRuntimeClone) {
        if (const auto* id = m_registry.try_get<ecs::EntityId>(npcHandle)) {
            m_entityHandles.erase(id->value);
        }
        if (const auto* tag = m_registry.try_get<ecs::NameTag>(npcHandle); tag && !tag->targetName.empty()) {
            const auto it = m_targetIndex.find(ToLowerAscii(tag->targetName));
            if (it != m_targetIndex.end()) {
                auto& vec = it->second;
                vec.erase(std::remove(vec.begin(), vec.end(), npcHandle), vec.end());
            }
        }
        m_registry.destroy(npcHandle);
    }
}

bool SimWorld::AssignNpcMoveGoal(
    entt::entity npcHandle,
    const glm::vec3& goalPos,
    bool run,
    bool alignYaw,
    float yawDeg) {
    auto* npc = m_registry.try_get<NpcComponent>(npcHandle);
    const auto* wt = m_registry.try_get<ecs::WorldTransform>(npcHandle);
    if (!npc || !wt) return false;

    const formats::AinHull hull = (npc->hull == NpcHullKind::Air)
        ? formats::AinHull::TinyCentered
        : formats::AinHull::Human;
    const uint8_t moveMask = (npc->hull == NpcHullKind::Air)
        ? formats::kAinMoveFly
        : formats::kAinMoveGround;

    npc->waypoints.clear();
    if (!m_navGraph.FindPath(wt->pos, goalPos, hull, moveMask, npc->waypoints, true)) {
        return false;
    }
    npc->waypointIdx = 0u;
    npc->hasMoveGoal = !npc->waypoints.empty();
    npc->moveGoal = goalPos;
    npc->running = run;
    npc->alignGoalYaw = alignYaw;
    npc->goalYaw = yawDeg;
    npc->stuckTimer = 0.0f;
    npc->lastProgressPos = wt->pos;
    return true;
}

entt::entity SimWorld::SpawnNpcFromMaker(entt::entity makerHandle, bool forced, uint32_t activatorId) {
    (void)activatorId;
    if (makerHandle == entt::null || !m_registry.valid(makerHandle)) return entt::null;
    auto* maker = m_registry.try_get<NpcMakerComponent>(makerHandle);
    const auto* makerVis = m_registry.try_get<ecs::Visibility>(makerHandle);
    if (!maker || !makerVis || !makerVis->alive) return entt::null;

    if (maker->maxLiveChildren > 0 && maker->liveChildren >= maker->maxLiveChildren) {
        return entt::null;
    }
    if (!forced && !maker->infiniteChildren && maker->maxNpcCount > 0 && maker->totalSpawned >= maker->maxNpcCount) {
        return entt::null;
    }

    // Locate template NPC entity (explicitly prefer NpcComponent::isTemplate == true)
    entt::entity tplHandle = entt::null;
    if (!maker->templateName.empty()) {
        const auto it = m_targetIndex.find(ToLowerAscii(maker->templateName));
        if (it != m_targetIndex.end()) {
            for (entt::entity cand : it->second) {
                if (!m_registry.valid(cand)) continue;
                const auto* cNpc = m_registry.try_get<NpcComponent>(cand);
                if (!cNpc) continue;
                if (cNpc->isTemplate) {
                    tplHandle = cand;
                    break;
                }
                if (tplHandle == entt::null) {
                    tplHandle = cand;
                }
            }
        }
    }
    if (tplHandle == entt::null || !m_registry.valid(tplHandle)) return entt::null;
    const auto* tplNpc = m_registry.try_get<NpcComponent>(tplHandle);
    if (!tplNpc) return entt::null;

    // Choose spawn origin & angles (prefer info_npc_spawn_destination if DestinationGroup is set)
    const auto& makerWt = m_registry.get<ecs::WorldTransform>(makerHandle);
    glm::vec3 spawnPos = makerWt.pos;
    glm::vec3 spawnAngles = makerWt.angles;

    if (!maker->destinationGroup.empty()) {
        std::vector<entt::entity> candidates;
        entt::entity earliestDest = entt::null;
        double earliestAvail = std::numeric_limits<double>::infinity();
        const auto it = m_targetIndex.find(ToLowerAscii(maker->destinationGroup));
        if (it != m_targetIndex.end()) {
            for (entt::entity dh : it->second) {
                if (!m_registry.valid(dh)) continue;
                const auto* dVis = m_registry.try_get<ecs::Visibility>(dh);
                const auto* dest = m_registry.try_get<SpawnDestinationComponent>(dh);
                if (!dVis || !dVis->alive || !dVis->enabled || !dest) continue;
                if (dest->nextAvailableTime < earliestAvail) {
                    earliestAvail = dest->nextAvailableTime;
                    earliestDest = dh;
                }
                if (m_simTime >= dest->nextAvailableTime) {
                    candidates.push_back(dh);
                }
            }
        }
        if (!candidates.empty()) {
            const entt::entity chosen = candidates[NextRandom() % candidates.size()];
            const auto& dWt = m_registry.get<ecs::WorldTransform>(chosen);
            auto& dest = m_registry.get<SpawnDestinationComponent>(chosen);
            spawnPos = dWt.pos;
            spawnAngles = dWt.angles;
            dest.nextAvailableTime = m_simTime + std::max(0.0f, dest.reuseDelay);
        } else if (earliestDest != entt::null) {
            if (!forced) {
                // Defer periodic spawn until a destination comes off cooldown rather than spawning at logic origin.
                maker->nextSpawnTime = std::max(m_simTime + 0.5, earliestAvail);
                return entt::null;
            }
            const auto& dWt = m_registry.get<ecs::WorldTransform>(earliestDest);
            auto& dest = m_registry.get<SpawnDestinationComponent>(earliestDest);
            spawnPos = dWt.pos;
            spawnAngles = dWt.angles;
            dest.nextAvailableTime = m_simTime + std::max(0.0f, dest.reuseDelay);
        }
    } else if (maker->radius > 1.0f) {
        const float angle = (static_cast<float>(NextRandom()) / 4294967296.0f) * 6.2831853f;
        const float dist = std::sqrt(static_cast<float>(NextRandom()) / 4294967296.0f) * maker->radius;
        spawnPos.x += std::cos(angle) * dist;
        spawnPos.y += std::sin(angle) * dist;
    }

    // Ground the spawn point on solid world geometry
    if (tplNpc->hull == NpcHullKind::Ground && !m_collisionBvh.Empty()) {
        if (auto hit = m_collisionBvh.TraceGround(spawnPos, 48.0f, 192.0f)) {
            spawnPos.z = hit->z;
        }
    }

    // Allocate unique dynamic NPC ID in [500000u, 0x7FFFFFFFu), wrapping safely over multi-day soaks
    uint32_t newExtId = m_nextDynamicNpcId;
    for (uint32_t probe = 0; probe < 1024u; ++probe) {
        if (m_nextDynamicNpcId < 500000u || m_nextDynamicNpcId >= 0x7FFFFFFFu) {
            m_nextDynamicNpcId = 500000u;
        }
        newExtId = m_nextDynamicNpcId++;
        if (m_entityHandles.find(newExtId) == m_entityHandles.end()) break;
    }
    const uint32_t tplExtId = m_registry.get<ecs::EntityId>(tplHandle).value;
    const auto tplTag = m_registry.get<ecs::NameTag>(tplHandle);
    const auto tplVis = m_registry.get<ecs::Visibility>(tplHandle);
    const auto tplNpcCopy = *tplNpc;
    EntityIoComponent tplIoCopy{};
    if (const auto* tplIo = m_registry.try_get<EntityIoComponent>(tplHandle)) {
        tplIoCopy = *tplIo;
    }

    const glm::quat spawnRot = QAngleToQuat(spawnAngles);
    const entt::entity h = m_registry.create();
    m_registry.emplace<ecs::EntityId>(h, newExtId);
    m_registry.emplace<ecs::NameTag>(h, ecs::NameTag{ tplTag.className, tplTag.targetName, {} });
    m_registry.emplace<EntityKindTag>(h, SimEntityKind::Npc);
    m_registry.emplace<EntityIoComponent>(h, std::move(tplIoCopy));
    m_registry.emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ spawnPos, spawnAngles, spawnRot, false });
    m_registry.emplace<ecs::WorldTransform>(h, ecs::WorldTransform{ spawnPos, spawnAngles, spawnPos, spawnRot, spawnRot, glm::mat4(1.0f) });
    m_registry.emplace<ecs::Visibility>(h, ecs::Visibility{ true, true, true, true, tplVis.bodyGroup });
    m_registry.emplace<RenderTrackedTag>(h);
    m_registry.emplace<HierarchyVisit>(h);

    NpcComponent npc = tplNpcCopy;
    npc.isTemplate = false;
    npc.templateEntityId = tplExtId;
    npc.ownerMaker = makerHandle;
    npc.goalKind = NpcGoalKind::None;
    npc.goalEntity = entt::null;
    npc.reservedHint = entt::null;
    npc.hasMoveGoal = false;
    npc.waypoints.clear();
    npc.busyActive = false;
    npc.groundedOnce = true;
    npc.lastProgressPos = spawnPos;
    m_registry.emplace<NpcComponent>(h, std::move(npc));

    if (const auto* tplAnim = m_registry.try_get<AnimComponent>(tplHandle)) {
        AnimComponent ac = *tplAnim;
        ac.cycle = static_cast<float>(NextRandom() % 1000u) / 1000.0f;
        ac.prevCycle = ac.cycle;
        ac.prevSeq = -1;
        ac.blendWeight = 1.0f;
        ac.prevBlendWeight = 1.0f;
        m_registry.emplace<AnimComponent>(h, ac);
    }

    m_entityHandles[newExtId] = h;
    if (!tplTag.targetName.empty()) {
        m_targetIndex[ToLowerAscii(tplTag.targetName)].push_back(h);
    }

    maker->totalSpawned += 1;
    maker->liveChildren += 1;
    if (maker->spawnFrequency > 0.0f) {
        maker->nextSpawnTime = m_simTime + maker->spawnFrequency;
    }

    // Fire OnSpawnNPC with !activator = newly spawned NPC
    if (auto* makerIo = m_registry.try_get<EntityIoComponent>(makerHandle)) {
        const uint32_t makerId = m_registry.get<ecs::EntityId>(makerHandle).value;
        m_ioQueue.FireOutputList(m_simTime, newExtId, makerId, makerIo->outputs, "OnSpawnNPC");
        if (!maker->infiniteChildren && maker->maxNpcCount > 0 &&
            maker->totalSpawned >= maker->maxNpcCount && !maker->allSpawnedFired) {
            maker->allSpawnedFired = true;
            m_ioQueue.FireOutputList(m_simTime, newExtId, makerId, makerIo->outputs, "OnAllSpawned");
        }
    }

    return h;
}

void SimWorld::RunNpcMakerSystem() {
    std::vector<entt::entity> readyMakers;
    auto view = m_registry.view<const ecs::Visibility, const NpcMakerComponent>();
    for (auto [h, vis, maker] : view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        if (maker.spawnFrequency <= 0.0f) continue;
        if (m_simTime < maker.nextSpawnTime) continue;
        if (maker.maxLiveChildren > 0 && maker.liveChildren >= maker.maxLiveChildren) continue;
        if (!maker.infiniteChildren && maker.maxNpcCount > 0 && maker.totalSpawned >= maker.maxNpcCount) continue;
        readyMakers.push_back(h);
    }

    for (entt::entity makerH : readyMakers) {
        const uint32_t makerId = m_registry.get<ecs::EntityId>(makerH).value;
        SpawnNpcFromMaker(makerH, false, makerId);
    }
}

bool SimWorld::StartActBusyForNpc(entt::entity goalHandle, entt::entity npcHandle, std::string_view forcedHintName) {
    if (goalHandle == entt::null || npcHandle == entt::null ||
        !m_registry.valid(goalHandle) || !m_registry.valid(npcHandle)) {
        return false;
    }
    const auto* goal = m_registry.try_get<AiGoalActBusyComponent>(goalHandle);
    auto* npc = m_registry.try_get<NpcComponent>(npcHandle);
    const auto* npcWt = m_registry.try_get<ecs::WorldTransform>(npcHandle);
    if (!goal || !npc || !npcWt || npc->isTemplate) return false;

    ReleaseNpcHint(npcHandle);

    const float rangeSq = goal->searchRange * goal->searchRange;
    std::vector<entt::entity> matchingHints;
    auto hintView = m_registry.view<const ecs::NameTag, const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
    for (auto [hh, hTag, hWt, hVis, hint] : hintView.each()) {
        if (!hVis.alive || hint.disabled || hint.reservedBy != entt::null) continue;
        if (hint.isAir != (npc->hull == NpcHullKind::Air)) continue;

        if (!forcedHintName.empty()) {
            if (!EqualsCI(hTag.targetName, forcedHintName)) continue;
        } else {
            // Standard ActBusy work position hint (HINT_WORLD_WORK_POSITION = 12)
            if (hint.hintType != 12) continue;
            if (!npc->hintGroup.empty()) {
                if (!EqualsCI(hint.group, npc->hintGroup)) continue;
            } else if (!hint.group.empty()) {
                continue;
            }
        }

        const glm::vec3 d = hWt.pos - npcWt->pos;
        if (glm::dot(d, d) > rangeSq) continue;
        matchingHints.push_back(hh);
    }

    if (matchingHints.empty()) return false;

    // Pick a varied available hint so multiple citizens spread naturally across benches/spots
    const entt::entity chosenHint = matchingHints[NextRandom() % matchingHints.size()];
    auto& hint = m_registry.get<HintNodeComponent>(chosenHint);
    const auto& hintWt = m_registry.get<ecs::WorldTransform>(chosenHint);

    hint.reservedBy = npcHandle;
    npc->reservedHint = chosenHint;
    npc->goalKind = NpcGoalKind::ActBusy;
    npc->goalEntity = goalHandle;
    npc->busyActive = false;

    glm::vec3 targetPos = hintWt.pos;
    if (npc->hull == NpcHullKind::Ground && !m_collisionBvh.Empty()) {
        if (auto hit = m_collisionBvh.TraceGround(targetPos, 32.0f, 128.0f)) {
            targetPos.z = hit->z;
        }
    }

    return AssignNpcMoveGoal(npcHandle, targetPos, false, true, hintWt.angles.y);
}

bool SimWorld::StartActBusyLeaveForNpc(entt::entity goalHandle, entt::entity npcHandle) {
    if (goalHandle == entt::null || npcHandle == entt::null ||
        !m_registry.valid(goalHandle) || !m_registry.valid(npcHandle)) {
        return false;
    }
    auto* npc = m_registry.try_get<NpcComponent>(npcHandle);
    const auto* npcWt = m_registry.try_get<ecs::WorldTransform>(npcHandle);
    if (!npc || !npcWt || npc->isTemplate) return false;

    ReleaseNpcHint(npcHandle);

    // Search for HINT_NPC_EXIT_POINT (903) nodes first
    std::vector<glm::vec3> exits;
    auto hintView = m_registry.view<const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
    for (auto [hh, hWt, hVis, hint] : hintView.each()) {
        if (!hVis.alive || hint.disabled) continue;
        if (hint.hintType == 903) {
            exits.push_back(hWt.pos);
        }
    }
    // Fallback to info_npc_spawn_destination points
    if (exits.empty()) {
        auto destView = m_registry.view<const ecs::WorldTransform, const ecs::Visibility, const SpawnDestinationComponent>();
        for (auto [dh, dWt, dVis, dest] : destView.each()) {
            if (dVis.alive) exits.push_back(dWt.pos);
        }
    }
    if (exits.empty()) {
        // No exit node in map: finish leave immediately
        if (auto* goalIo = m_registry.try_get<EntityIoComponent>(goalHandle)) {
            const uint32_t npcId = m_registry.get<ecs::EntityId>(npcHandle).value;
            const uint32_t goalId = m_registry.get<ecs::EntityId>(goalHandle).value;
            m_ioQueue.FireOutputList(m_simTime, npcId, goalId, goalIo->outputs, "OnNPCLeft");
        }
        if (npc->ownerMaker != entt::null) {
            DespawnNpc(npcHandle);
        } else {
            npc->goalKind = NpcGoalKind::None;
        }
        return true;
    }

    // Prefer an exit that is at least 128 units away so the NPC visibly walks out
    glm::vec3 chosenExit = exits[NextRandom() % exits.size()];
    float bestDistSq = -1.0f;
    for (const glm::vec3& e : exits) {
        const glm::vec3 d = e - npcWt->pos;
        const float d2 = glm::dot(d, d);
        if (d2 > 128.0f * 128.0f && (bestDistSq < 0.0f || d2 < bestDistSq)) {
            bestDistSq = d2;
            chosenExit = e;
        }
    }

    npc->goalKind = NpcGoalKind::ActBusyLeave;
    npc->goalEntity = goalHandle;
    npc->busyActive = false;
    return AssignNpcMoveGoal(npcHandle, chosenExit, false, false, 0.0f);
}

void SimWorld::RunActBusySystem() {
    // 1. Assign idle actors for active ai_goal_actbusy controllers
    auto goalView = m_registry.view<const ecs::Visibility, const AiGoalActBusyComponent>();
    std::vector<std::pair<entt::entity, entt::entity>> toAssign;
    for (auto [gh, gVis, goal] : goalView.each()) {
        if (!gVis.alive || !goal.active || goal.actorName.empty()) continue;
        auto npcView = m_registry.view<const ecs::NameTag, const ecs::Visibility, const NpcComponent>();
        for (auto [nh, nTag, nVis, npc] : npcView.each()) {
            if (!nVis.alive || npc.isTemplate) continue;
            if (npc.goalKind != NpcGoalKind::None) continue;
            if (m_simTime < npc.waitUntil) continue;
            if (TargetNameMatches(goal.actorName, nTag.targetName)) {
                toAssign.emplace_back(gh, nh);
            }
        }
    }
    for (const auto& [gh, nh] : toAssign) {
        StartActBusyForNpc(gh, nh);
    }

    // 2. Progress NPCs executing ActBusy or ActBusyLeave
    std::vector<entt::entity> toDespawn;
    auto npcView = m_registry.view<const ecs::EntityId, const ecs::Visibility, NpcComponent>();
    for (auto [nh, id, vis, npc] : npcView.each()) {
        if (!vis.alive || npc.isTemplate) continue;

        if (npc.goalKind == NpcGoalKind::ActBusy) {
            if (!npc.hasMoveGoal && !npc.busyActive) {
                // Arrived at hint node: start busy animation & timer
                npc.busyActive = true;
                const float duration = 6.0f + 6.0f * (static_cast<float>(NextRandom()) / 4294967296.0f);
                npc.busyFinishTime = m_simTime + duration;

                if (npc.reservedHint != entt::null && m_registry.valid(npc.reservedHint)) {
                    const auto& hint = m_registry.get<HintNodeComponent>(npc.reservedHint);
                    if (auto* ac = m_registry.try_get<AnimComponent>(nh)) {
                        const int32_t busySeq = FindSequenceForActivityOrName(ac->skeletonIndex, hint.hintActivity, npc.idleSeq);
                        if (busySeq >= 0) {
                            StartSequenceOnEntity(nh, *ac, busySeq, true, id.value);
                            ac->playbackRate = 1.0f;
                        }
                    }
                    if (auto* hintIo = m_registry.try_get<EntityIoComponent>(npc.reservedHint)) {
                        const uint32_t hintId = m_registry.get<ecs::EntityId>(npc.reservedHint).value;
                        m_ioQueue.FireOutputList(m_simTime, id.value, hintId, hintIo->outputs, "OnNPCStartedUsing");
                    }
                }
                if (npc.goalEntity != entt::null && m_registry.valid(npc.goalEntity)) {
                    if (auto* goalIo = m_registry.try_get<EntityIoComponent>(npc.goalEntity)) {
                        const uint32_t goalId = m_registry.get<ecs::EntityId>(npc.goalEntity).value;
                        m_ioQueue.FireOutputList(m_simTime, id.value, goalId, goalIo->outputs, "OnNPCStartedBusy");
                    }
                }
            } else if (npc.busyActive && m_simTime >= npc.busyFinishTime) {
                // Finished busy period
                const entt::entity hintH = npc.reservedHint;
                const entt::entity goalH = npc.goalEntity;
                if (hintH != entt::null && m_registry.valid(hintH)) {
                    if (auto* hintIo = m_registry.try_get<EntityIoComponent>(hintH)) {
                        const uint32_t hintId = m_registry.get<ecs::EntityId>(hintH).value;
                        m_ioQueue.FireOutputList(m_simTime, id.value, hintId, hintIo->outputs, "OnNPCStoppedUsing");
                    }
                }
                ReleaseNpcHint(nh);
                npc.goalKind = NpcGoalKind::None;
                npc.goalEntity = entt::null;
                npc.waitUntil = m_simTime + 2.0;

                if (goalH != entt::null && m_registry.valid(goalH)) {
                    if (auto* goalIo = m_registry.try_get<EntityIoComponent>(goalH)) {
                        const uint32_t goalId = m_registry.get<ecs::EntityId>(goalH).value;
                        m_ioQueue.FireOutputList(m_simTime, id.value, goalId, goalIo->outputs, "OnNPCFinishedBusy");
                    }
                }
            }
        } else if (npc.goalKind == NpcGoalKind::ActBusyLeave) {
            if (!npc.hasMoveGoal) {
                const entt::entity goalH = npc.goalEntity;
                npc.goalKind = NpcGoalKind::None;
                npc.goalEntity = entt::null;
                if (goalH != entt::null && m_registry.valid(goalH)) {
                    if (auto* goalIo = m_registry.try_get<EntityIoComponent>(goalH)) {
                        const uint32_t goalId = m_registry.get<ecs::EntityId>(goalH).value;
                        m_ioQueue.FireOutputList(m_simTime, id.value, goalId, goalIo->outputs, "OnNPCLeft");
                    }
                }
                if (npc.ownerMaker != entt::null) {
                    toDespawn.push_back(nh);
                }
            }
        }
    }

    for (entt::entity dh : toDespawn) {
        DespawnNpc(dh);
    }
}

bool SimWorld::StartScriptedSequence(entt::entity seqHandle, bool moveOnly, uint32_t activatorId) {
    if (seqHandle == entt::null || !m_registry.valid(seqHandle)) return false;
    auto* ss = m_registry.try_get<ScriptedSequenceComponent>(seqHandle);
    const auto* ssWt = m_registry.try_get<ecs::WorldTransform>(seqHandle);
    if (!ss || !ssWt) return false;
    if (ss->started && !ss->repeatable) return false;

    // Locate target NPC (matching m_iszEntity, skipping templates)
    entt::entity npcH = entt::null;
    if (!ss->targetNpcName.empty()) {
        const auto it = m_targetIndex.find(ToLowerAscii(ss->targetNpcName));
        if (it != m_targetIndex.end()) {
            for (entt::entity cand : it->second) {
                if (!m_registry.valid(cand)) continue;
                const auto* cVis = m_registry.try_get<ecs::Visibility>(cand);
                const auto* cNpc = m_registry.try_get<NpcComponent>(cand);
                if (cVis && cVis->alive && cNpc && !cNpc->isTemplate) {
                    npcH = cand;
                    break;
                }
            }
        }
    }
    if (npcH == entt::null) return false;

    ReleaseNpcHint(npcH);
    auto& npc = m_registry.get<NpcComponent>(npcH);
    auto& npcLt = m_registry.get<ecs::LocalTransform>(npcH);
    auto& npcWt = m_registry.get<ecs::WorldTransform>(npcH);

    if (!moveOnly) {
        ss->started = true;
    }
    ss->moveOnly = moveOnly;
    ss->phaseEndTime = 0.0;
    ss->activeNpc = npcH;
    npc.goalKind = NpcGoalKind::ScriptedSequence;
    npc.goalEntity = seqHandle;

    if (ss->moveTo == 4) {
        // Instantaneous teleport to sequence origin/angles
        npcLt.origin = ssWt->pos;
        npcLt.angles = ssWt->angles;
        npcLt.localQuat = ssWt->rot;
        npcWt.pos = ssWt->pos;
        npcWt.prevPos = ssWt->pos;
        npcWt.angles = ssWt->angles;
        npcWt.rot = ssWt->rot;
        npcWt.prevRot = ssWt->rot;
        npc.hasMoveGoal = false;
        npc.scriptPhase = moveOnly ? 0u : 2u;
        if (moveOnly) {
            npc.goalKind = NpcGoalKind::None;
            npc.goalEntity = entt::null;
            ss->activeNpc = entt::null;
        }
    } else if (ss->moveTo == 1 || ss->moveTo == 2 || moveOnly) {
        const bool run = (ss->moveTo == 2);
        AssignNpcMoveGoal(npcH, ssWt->pos, run, ss->moveTo != 5, ssWt->angles.y);
        npc.scriptPhase = 1u;
    } else {
        // moveTo == 0 (No) or 5 (No-turn): start immediately in place
        npc.hasMoveGoal = false;
        npc.alignGoalYaw = (ss->moveTo != 5);
        npc.goalYaw = ssWt->angles.y;
        npc.scriptPhase = 2u;
    }

    if (npc.scriptPhase == 2u) {
        // Immediately fire OnBeginSequence when no movement is required
        if (auto* ssIo = m_registry.try_get<EntityIoComponent>(seqHandle)) {
            const uint32_t ssId = m_registry.get<ecs::EntityId>(seqHandle).value;
            m_ioQueue.FireOutputList(m_simTime, activatorId, ssId, ssIo->outputs, "OnBeginSequence");
        }
    }
    return true;
}

void SimWorld::CancelScriptedSequence(entt::entity seqHandle) {
    if (seqHandle == entt::null || !m_registry.valid(seqHandle)) return;
    auto* ss = m_registry.try_get<ScriptedSequenceComponent>(seqHandle);
    if (!ss) return;

    if (ss->activeNpc != entt::null && m_registry.valid(ss->activeNpc)) {
        if (auto* ac = m_registry.try_get<AnimComponent>(ss->activeNpc)) {
            ac->holdAnimation = false;
        }
        if (auto* npc = m_registry.try_get<NpcComponent>(ss->activeNpc)) {
            if (npc->goalKind == NpcGoalKind::ScriptedSequence && npc->goalEntity == seqHandle) {
                npc->goalKind = NpcGoalKind::None;
                npc->goalEntity = entt::null;
                npc->hasMoveGoal = false;
                npc->scriptPhase = 0u;
            }
        }
    }
    ss->activeNpc = entt::null;
    ss->phaseEndTime = 0.0;
    if (auto* ssIo = m_registry.try_get<EntityIoComponent>(seqHandle)) {
        const uint32_t ssId = m_registry.get<ecs::EntityId>(seqHandle).value;
        m_ioQueue.FireOutputList(m_simTime, ssId, ssId, ssIo->outputs, "OnCancelSequence");
    }
}

void SimWorld::RunScriptedSequenceSystem() {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, ScriptedSequenceComponent>();
    for (auto [sh, sId, sVis, ss] : view.each()) {
        if (!sVis.alive || ss.activeNpc == entt::null || !m_registry.valid(ss.activeNpc)) continue;

        const entt::entity nh = ss.activeNpc;
        const auto* nVis = m_registry.try_get<ecs::Visibility>(nh);
        auto* npc = m_registry.try_get<NpcComponent>(nh);
        if (!nVis || !nVis->alive || !npc || npc->goalKind != NpcGoalKind::ScriptedSequence || npc->goalEntity != sh) {
            ss.activeNpc = entt::null;
            continue;
        }

        auto* ac = m_registry.try_get<AnimComponent>(nh);
        const uint32_t npcId = m_registry.get<ecs::EntityId>(nh).value;
        auto* ssIo = m_registry.try_get<EntityIoComponent>(sh);

        if (npc->scriptPhase == 1u) {
            // Waiting for MoveTo arrival
            if (!npc->hasMoveGoal) {
                if (ss.moveOnly) {
                    npc->goalKind = NpcGoalKind::None;
                    npc->goalEntity = entt::null;
                    npc->scriptPhase = 0u;
                    ss.activeNpc = entt::null;
                    continue;
                }
                npc->scriptPhase = 2u;
                if (ssIo) {
                    m_ioQueue.FireOutputList(m_simTime, npcId, sId.value, ssIo->outputs, "OnBeginSequence");
                }
            }
        }

        auto stepAnimPhase = [&](std::string_view animName, bool holdAfter) -> bool {
            if (animName.empty() || !ac) return true;
            const int32_t seqIdx = FindSequenceForActivityOrName(ac->skeletonIndex, animName, -1);
            if (seqIdx < 0) return true;

            bool isLooping = false;
            float dur = 0.0f;
            if (ac->skeletonIndex < m_skeletons.size() &&
                static_cast<size_t>(seqIdx) < m_skeletons[ac->skeletonIndex].sequences.size()) {
                const auto& meta = m_skeletons[ac->skeletonIndex].sequences[static_cast<size_t>(seqIdx)];
                isLooping = meta.looping;
                dur = meta.duration;
            }
            if (ac->seq != seqIdx) {
                StartSequenceOnEntity(nh, *ac, seqIdx, true, sId.value);
                ac->playbackRate = 1.0f;
                ac->holdAnimation = holdAfter;
                ss.phaseEndTime = 0.0;
            }
            if (isLooping || dur <= 1e-4f) {
                if (ss.phaseEndTime <= 0.0) {
                    ss.phaseEndTime = m_simTime + std::max(dur, 2.0f);
                }
                return m_simTime >= ss.phaseEndTime;
            }
            return ac->finished;
        };

        if (npc->scriptPhase == 2u) {
            // Entry animation (optional)
            if (stepAnimPhase(ss.entryAnim, true)) {
                ss.phaseEndTime = 0.0;
                npc->scriptPhase = 3u;
            }
        }

        if (npc->scriptPhase == 3u) {
            // Play animation (optional)
            if (stepAnimPhase(ss.playAnim, true)) {
                if (ssIo) {
                    m_ioQueue.FireOutputList(m_simTime, npcId, sId.value, ssIo->outputs, "OnEndSequence");
                }
                ss.phaseEndTime = 0.0;
                npc->scriptPhase = 4u;
            }
        }

        if (npc->scriptPhase == 4u) {
            // PostIdle animation (optional)
            if (!ss.postIdleAnim.empty() && ac) {
                if (ss.loopInPostIdle) {
                    const int32_t seqIdx = FindSequenceForActivityOrName(ac->skeletonIndex, ss.postIdleAnim, -1);
                    if (seqIdx >= 0 && ac->seq != seqIdx) {
                        StartSequenceOnEntity(nh, *ac, seqIdx, true, sId.value);
                        ac->playbackRate = 1.0f;
                        ac->holdAnimation = true;
                    }
                } else if (stepAnimPhase(ss.postIdleAnim, false)) {
                    if (ssIo) {
                        m_ioQueue.FireOutputList(m_simTime, npcId, sId.value, ssIo->outputs, "OnPostIdleEndSequence");
                    }
                    ac->holdAnimation = false;
                    npc->goalKind = NpcGoalKind::None;
                    npc->goalEntity = entt::null;
                    npc->scriptPhase = 0u;
                    ss.phaseEndTime = 0.0;
                    ss.activeNpc = entt::null;
                }
            } else {
                if (ssIo) {
                    m_ioQueue.FireOutputList(m_simTime, npcId, sId.value, ssIo->outputs, "OnPostIdleEndSequence");
                }
                if (ac) ac->holdAnimation = false;
                npc->goalKind = NpcGoalKind::None;
                npc->goalEntity = entt::null;
                npc->scriptPhase = 0u;
                ss.phaseEndTime = 0.0;
                ss.activeNpc = entt::null;
            }
        }
    }
}

bool SimWorld::StartScriptedSchedule(entt::entity schedHandle, uint32_t activatorId) {
    (void)activatorId;
    if (schedHandle == entt::null || !m_registry.valid(schedHandle)) return false;
    const auto* sc = m_registry.try_get<AiScriptedScheduleComponent>(schedHandle);
    if (!sc || sc->targetNpcName.empty()) return false;

    const entt::entity goalEnt = !sc->goalEntName.empty()
        ? FindFirstHandleByTarget(sc->goalEntName)
        : entt::null;

    bool anyStarted = false;
    auto npcView = m_registry.view<const ecs::NameTag, const ecs::Visibility, NpcComponent>();
    for (auto [nh, tag, vis, npc] : npcView.each()) {
        if (!vis.alive || npc.isTemplate) continue;
        if (!TargetNameMatches(sc->targetNpcName, tag.targetName)) continue;

        ReleaseNpcHint(nh);
        if (sc->schedule == 1) {
            // Forced Idle
            npc.goalKind = NpcGoalKind::None;
            npc.goalEntity = entt::null;
            npc.hasMoveGoal = false;
            npc.waypoints.clear();
            anyStarted = true;
        } else if (goalEnt != entt::null && m_registry.valid(goalEnt)) {
            const auto& gWt = m_registry.get<ecs::WorldTransform>(goalEnt);
            const bool run = (sc->schedule == 3);
            if (m_registry.try_get<PathCornerComponent>(goalEnt) != nullptr) {
                npc.goalKind = NpcGoalKind::PathCorner;
                npc.goalEntity = goalEnt;
                AssignNpcMoveGoal(nh, gWt.pos, run, false, 0.0f);
            } else {
                npc.goalKind = NpcGoalKind::ScriptedSchedule;
                npc.goalEntity = schedHandle;
                AssignNpcMoveGoal(nh, gWt.pos, run, false, 0.0f);
            }
            anyStarted = true;
        }
    }
    return anyStarted;
}

void SimWorld::RunNpcNavigationSystem(float fdt) {
    if (fdt <= 0.0f) return;

    // Gather active ground NPC positions for fast local separation steering.
    struct ActiveNpcPos {
        entt::entity handle;
        glm::vec3 pos;
        float radius;
    };
    std::vector<ActiveNpcPos> groundNpcs;
    groundNpcs.reserve(32u);

    auto collectView = m_registry.view<const ecs::LocalTransform, const ecs::Visibility, const NpcComponent>();
    for (auto [h, lt, vis, npc] : collectView.each()) {
        if (vis.alive && !npc.isTemplate && npc.hull == NpcHullKind::Ground) {
            groundNpcs.push_back(ActiveNpcPos{ h, lt.origin, npc.separationRadius });
        }
    }

    auto view = m_registry.view<const ecs::EntityId, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility, NpcComponent>();
    for (auto [h, id, lt, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.isTemplate) continue;

        // Kick off initial path_corner patrol if configured via entity "target" keyvalue
        if (npc.goalKind == NpcGoalKind::None && !npc.initialPathTarget.empty()) {
            const entt::entity pcH = FindFirstHandleByTarget(npc.initialPathTarget);
            if (pcH != entt::null && m_registry.valid(pcH) && m_registry.try_get<PathCornerComponent>(pcH)) {
                const auto& pcWt = m_registry.get<ecs::WorldTransform>(pcH);
                npc.goalKind = NpcGoalKind::PathCorner;
                npc.goalEntity = pcH;
                AssignNpcMoveGoal(h, pcWt.pos, false, false, 0.0f);
            }
            npc.initialPathTarget.clear();
        }

        // Advance path_corner chain upon arrival
        if (npc.goalKind == NpcGoalKind::PathCorner && !npc.hasMoveGoal && m_simTime >= npc.waitUntil) {
            if (npc.goalEntity != entt::null && m_registry.valid(npc.goalEntity)) {
                const auto* pc = m_registry.try_get<PathCornerComponent>(npc.goalEntity);
                if (auto* pcIo = m_registry.try_get<EntityIoComponent>(npc.goalEntity)) {
                    const uint32_t pcId = m_registry.get<ecs::EntityId>(npc.goalEntity).value;
                    m_ioQueue.FireOutputList(m_simTime, id.value, pcId, pcIo->outputs, "OnPass");
                }
                if (pc && !pc->nextTarget.empty()) {
                    const entt::entity nextPc = FindFirstHandleByTarget(pc->nextTarget);
                    if (nextPc != entt::null && m_registry.valid(nextPc)) {
                        npc.goalEntity = nextPc;
                        if (pc->speed > 1.0f) npc.walkSpeed = pc->speed;
                        const auto& nextWt = m_registry.get<ecs::WorldTransform>(nextPc);
                        AssignNpcMoveGoal(h, nextWt.pos, npc.running, false, 0.0f);
                    } else {
                        npc.goalKind = NpcGoalKind::None;
                        npc.goalEntity = entt::null;
                    }
                } else {
                    npc.goalKind = NpcGoalKind::None;
                    npc.goalEntity = entt::null;
                }
            }
        }

        auto* ac = m_registry.try_get<AnimComponent>(h);

        auto finishMoveGoal = [&](NpcComponent& n) {
            n.hasMoveGoal = false;
            n.velocity = glm::vec3(0.0f);
            if (n.goalKind == NpcGoalKind::PathCorner &&
                n.goalEntity != entt::null && m_registry.valid(n.goalEntity)) {
                if (const auto* pc = m_registry.try_get<PathCornerComponent>(n.goalEntity); pc && pc->wait > 0.0f) {
                    n.waitUntil = m_simTime + pc->wait;
                }
            } else if (n.goalKind == NpcGoalKind::ScriptedSchedule) {
                n.goalKind = NpcGoalKind::None;
                n.goalEntity = entt::null;
            }
        };

        if (npc.hasMoveGoal && npc.waypointIdx < npc.waypoints.size()) {
            const glm::vec3 target = npc.waypoints[npc.waypointIdx];
            glm::vec3 delta = target - lt.origin;
            const float dist = (npc.hull == NpcHullKind::Air)
                ? glm::length(delta)
                : std::hypot(delta.x, delta.y);
            const float arriveRadius = (npc.hull == NpcHullKind::Air) ? 28.0f : 18.0f;

            if (dist <= arriveRadius) {
                npc.waypointIdx += 1u;
                npc.stuckTimer = 0.0f;
                npc.lastProgressPos = lt.origin;
                if (npc.waypointIdx >= npc.waypoints.size()) {
                    finishMoveGoal(npc);
                }
            } else {
                const float desiredSpeed = npc.running ? npc.runSpeed : npc.walkSpeed;
                glm::vec3 dir = (npc.hull == NpcHullKind::Air)
                    ? (delta / dist)
                    : glm::vec3(delta.x / dist, delta.y / dist, 0.0f);

                glm::vec3 desiredVel = dir * desiredSpeed;

                // Local separation steering for ground NPCs
                if (npc.hull == NpcHullKind::Ground) {
                    glm::vec3 sep(0.0f);
                    for (const ActiveNpcPos& other : groundNpcs) {
                        if (other.handle == h) continue;
                        const glm::vec3 diff = lt.origin - other.pos;
                        if (std::abs(diff.z) > 64.0f) continue;
                        const float d2 = diff.x * diff.x + diff.y * diff.y;
                        const float minSep = npc.separationRadius + other.radius;
                        if (d2 > 1e-4f && d2 < minSep * minSep) {
                            const float d = std::sqrt(d2);
                            const float strength = (minSep - d) / minSep;
                            sep.x += (diff.x / d) * strength * desiredSpeed * 1.25f;
                            sep.y += (diff.y / d) * strength * desiredSpeed * 1.25f;
                        }
                    }
                    const float sepLen = std::hypot(sep.x, sep.y);
                    const float maxSep = desiredSpeed * 0.85f;
                    if (sepLen > maxSep && sepLen > 1e-4f) {
                        sep.x *= (maxSep / sepLen);
                        sep.y *= (maxSep / sepLen);
                    }
                    desiredVel.x += sep.x;
                    desiredVel.y += sep.y;
                    const float totalLen = std::hypot(desiredVel.x, desiredVel.y);
                    if (totalLen > desiredSpeed * 1.15f) {
                        desiredVel.x *= (desiredSpeed * 1.15f / totalLen);
                        desiredVel.y *= (desiredSpeed * 1.15f / totalLen);
                    }
                }

                // Smooth velocity blend to avoid sudden direction snaps
                npc.velocity = glm::mix(npc.velocity, desiredVel, std::clamp(fdt * 8.0f, 0.0f, 1.0f));
                const glm::vec3 prevOrigin = lt.origin;
                lt.origin += npc.velocity * fdt;

                // Grounding raycast against world brush/displacement BVH
                if (npc.hull == NpcHullKind::Ground && !m_collisionBvh.Empty()) {
                    if (auto hit = m_collisionBvh.TraceGround(lt.origin, 28.0f, 128.0f)) {
                        lt.origin.z = hit->z;
                        npc.groundedOnce = true;
                    }
                }

                // Smooth yaw rotation toward velocity
                const float horizSpeed = std::hypot(npc.velocity.x, npc.velocity.y);
                if (horizSpeed > 4.0f) {
                    const float targetYaw = glm::degrees(std::atan2(npc.velocity.y, npc.velocity.x));
                    lt.angles.y = MoveYawToward(lt.angles.y, targetYaw, 240.0f * fdt);
                    lt.localQuat = QAngleToQuat(lt.angles);
                }

                // Drive walk/run sequence with speed-matched playbackRate (prevents foot sliding)
                if (ac) {
                    const int32_t moveSeq = npc.running ? npc.runSeq : npc.walkSeq;
                    if (moveSeq >= 0 && ac->seq != moveSeq) {
                        StartSequenceOnEntity(h, *ac, moveSeq, false, id.value);
                    }
                    const float actualStepDist = (npc.hull == NpcHullKind::Air)
                        ? glm::distance(lt.origin, prevOrigin)
                        : std::hypot(lt.origin.x - prevOrigin.x, lt.origin.y - prevOrigin.y);
                    const float actualSpeed = actualStepDist / fdt;
                    const float refSpeed = std::max(1.0f, npc.running ? npc.runRefSpeed : npc.walkRefSpeed);
                    ac->playbackRate = std::clamp(actualSpeed / refSpeed, 0.45f, 1.75f);
                }

                // Stuck detection: guarantee no NPC stays stuck > 10 s (3D distance for Air NPCs)
                const float progDist = (npc.hull == NpcHullKind::Air)
                    ? glm::distance(lt.origin, npc.lastProgressPos)
                    : std::hypot(lt.origin.x - npc.lastProgressPos.x, lt.origin.y - npc.lastProgressPos.y);
                if (progDist >= 10.0f) {
                    npc.lastProgressPos = lt.origin;
                    npc.stuckTimer = 0.0f;
                } else {
                    npc.stuckTimer += fdt;
                    if (npc.stuckTimer >= 4.0f) {
                        // Advance past blocked waypoint or finish move goal
                        npc.stuckTimer = 0.0f;
                        npc.lastProgressPos = lt.origin;
                        npc.waypointIdx += 1u;
                        if (npc.waypointIdx >= npc.waypoints.size()) {
                            finishMoveGoal(npc);
                        }
                    }
                }
            }
        } else {
            npc.velocity = glm::vec3(0.0f);
            if (!npc.groundedOnce && npc.hull == NpcHullKind::Ground && !m_collisionBvh.Empty()) {
                if (auto hit = m_collisionBvh.TraceGround(lt.origin, 28.0f, 128.0f)) {
                    lt.origin.z = hit->z;
                    npc.groundedOnce = true;
                }
            }
            if (npc.alignGoalYaw) {
                lt.angles.y = MoveYawToward(lt.angles.y, npc.goalYaw, 240.0f * fdt);
                lt.localQuat = QAngleToQuat(lt.angles);
                if (std::abs(WrapAngleDeg(npc.goalYaw - lt.angles.y)) < 1.0f) {
                    npc.alignGoalYaw = false;
                }
            }
            if (ac && !npc.busyActive && npc.goalKind != NpcGoalKind::ScriptedSequence) {
                if (npc.idleSeq >= 0 && ac->seq != npc.idleSeq) {
                    StartSequenceOnEntity(h, *ac, npc.idleSeq, false, id.value);
                }
                ac->playbackRate = 1.0f;
            }
        }

        // Sync world transform directly (NPCs are root entities unless parented)
        if (!m_registry.any_of<ecs::ParentLink>(h)) {
            wt.pos = lt.origin;
            wt.angles = lt.angles;
            wt.rot = QAngleToQuat(lt.angles);
        }
    }
}

} // namespace slw::sim
