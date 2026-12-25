#include "slw/sim/sim_world.hpp"
#include "slw/core/math.hpp"
#include "slw/ecs/light_style.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>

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

std::optional<std::string_view> FindProp(const EntityIoComponent* io, std::string_view key) noexcept {
    if (!io) return std::nullopt;
    for (const auto& p : io->properties) {
        if (EqualsCI(p.key, key)) return std::string_view(p.value);
    }
    return std::nullopt;
}

std::optional<float> ParseFloat(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    if (s.empty() || s.size() >= 64) return std::nullopt;
    char buf[64]{};
    std::copy(s.begin(), s.end(), buf);
    char* end = nullptr;
    const float v = std::strtof(buf, &end);
    if (end == buf || *end != '\0' || !std::isfinite(v)) return std::nullopt;
    return v;
}

std::optional<int32_t> ParseInt(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    if (s.empty()) return std::nullopt;
    int32_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

std::optional<glm::vec3> ParseVec3(std::string_view s) noexcept {
    glm::vec3 out(0.0f);
    size_t pos = 0;
    for (int i = 0; i < 3; ++i) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
        if (pos >= s.size()) return std::nullopt;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t') ++pos;
        auto f = ParseFloat(s.substr(start, pos - start));
        if (!f) return std::nullopt;
        out[i] = *f;
    }
    return out;
}

float WrapAngleDeg(float deg) noexcept {
    float r = std::fmod(deg + 180.0f, 360.0f);
    if (r < 0.0f) r += 360.0f;
    return r - 180.0f;
}

glm::vec3 DirectionToQAngle(const glm::vec3& dir) noexcept {
    const float h = std::hypot(dir.x, dir.y);
    if (h < 1e-6f && std::abs(dir.z) < 1e-6f) return glm::vec3(0.0f);
    return glm::vec3(glm::degrees(std::atan2(-dir.z, h)), glm::degrees(std::atan2(dir.y, dir.x)), 0.0f);
}

glm::vec3 QuatToQAngle(const glm::quat& q) noexcept {
    const glm::mat3 m = glm::mat3_cast(glm::normalize(q));
    const float sinP = std::clamp(-m[0][2], -1.0f, 1.0f);
    const float pitchRad = std::asin(sinP);
    const float cosP = std::cos(pitchRad);
    float yawRad = 0.0f;
    float rollRad = 0.0f;
    if (std::abs(cosP) > 1e-5f) {
        yawRad = std::atan2(m[0][1], m[0][0]);
        rollRad = std::atan2(m[1][2], m[2][2]);
    } else {
        yawRad = std::atan2(-m[1][0], m[1][1]);
        rollRad = 0.0f;
    }
    return glm::vec3(glm::degrees(pitchRad), glm::degrees(yawRad), glm::degrees(rollRad));
}

SimEntityKind ClassifyEntity(std::string_view cls) noexcept {
    if (EqualsCI(cls, "logic_auto")) return SimEntityKind::LogicAuto;
    if (EqualsCI(cls, "logic_timer")) return SimEntityKind::LogicTimer;
    if (EqualsCI(cls, "logic_relay")) return SimEntityKind::LogicRelay;
    if (EqualsCI(cls, "logic_case")) return SimEntityKind::LogicCase;
    if (EqualsCI(cls, "math_counter")) return SimEntityKind::MathCounter;
    if (EqualsCI(cls, "point_template")) return SimEntityKind::PointTemplate;
    if (EqualsCI(cls, "point_viewcontrol")) return SimEntityKind::PointViewcontrol;
    if (EqualsCI(cls, "info_target")) return SimEntityKind::InfoTarget;
    if (EqualsCI(cls, "env_zoom")) return SimEntityKind::EnvZoom;
    if (EqualsCI(cls, "env_fog_controller")) return SimEntityKind::EnvFogController;
    if (EqualsCI(cls, "env_tonemap_controller")) return SimEntityKind::EnvTonemapController;
    if (EqualsCI(cls, "env_sprite")) return SimEntityKind::EnvSprite;
    if (EqualsCI(cls, "light") || EqualsCI(cls, "light_spot") ||
        EqualsCI(cls, "light_dynamic") || EqualsCI(cls, "point_spotlight")) {
        return SimEntityKind::Light;
    }
    if (EqualsCI(cls, "path_track")) return SimEntityKind::PathTrack;
    if (EqualsCI(cls, "path_corner")) return SimEntityKind::PathCorner;
    if (EqualsCI(cls, "func_brush")) return SimEntityKind::FuncBrush;
    if (EqualsCI(cls, "func_illusionary")) return SimEntityKind::FuncIllusionary;
    if (EqualsCI(cls, "func_door")) return SimEntityKind::FuncDoor;
    if (EqualsCI(cls, "func_door_rotating")) return SimEntityKind::FuncDoorRotating;
    if (EqualsCI(cls, "func_rotating")) return SimEntityKind::FuncRotating;
    if (EqualsCI(cls, "func_tracktrain")) return SimEntityKind::FuncTracktrain;
    if (EqualsCI(cls, "prop_dynamic") || EqualsCI(cls, "prop_dynamic_override")) return SimEntityKind::PropDynamic;
    if (EqualsCI(cls, "npc_template_maker") || EqualsCI(cls, "npc_maker")) return SimEntityKind::NpcTemplateMaker;
    if (EqualsCI(cls, "info_npc_spawn_destination")) return SimEntityKind::InfoNpcSpawnDestination;
    if (EqualsCI(cls, "info_node_hint") || EqualsCI(cls, "info_node_air_hint")) return SimEntityKind::InfoNodeHint;
    if (EqualsCI(cls, "scripted_sequence")) return SimEntityKind::ScriptedSequence;
    if (EqualsCI(cls, "aiscripted_schedule")) return SimEntityKind::AiScriptedSchedule;
    if (EqualsCI(cls, "ai_goal_actbusy")) return SimEntityKind::AiGoalActBusy;
    if (cls.size() > 4u &&
        (cls[0] == 'n' || cls[0] == 'N') &&
        (cls[1] == 'p' || cls[1] == 'P') &&
        (cls[2] == 'c' || cls[2] == 'C') &&
        cls[3] == '_' &&
        !EqualsCI(cls, "npc_heli_avoidsphere")) {
        return SimEntityKind::Npc;
    }
    return SimEntityKind::Generic;
}

bool IsRenderTrackedKind(SimEntityKind k) noexcept {
    switch (k) {
    case SimEntityKind::FuncBrush:
    case SimEntityKind::FuncIllusionary:
    case SimEntityKind::FuncDoor:
    case SimEntityKind::FuncDoorRotating:
    case SimEntityKind::FuncRotating:
    case SimEntityKind::FuncTracktrain:
    case SimEntityKind::PropDynamic:
    case SimEntityKind::Npc:
        return true;
    default:
        return false;
    }
}

std::string MakeCaseOutputName(uint32_t idx1Based) {
    if (idx1Based < 10u) return "OnCase0" + std::to_string(idx1Based);
    return "OnCase" + std::to_string(idx1Based);
}

std::string MakeCaseKeyName(uint32_t idx1Based) {
    if (idx1Based < 10u) return "Case0" + std::to_string(idx1Based);
    return "Case" + std::to_string(idx1Based);
}

std::string MakeTemplateKeyName(uint32_t idx1Based) {
    if (idx1Based < 10u) return "Template0" + std::to_string(idx1Based);
    return "Template" + std::to_string(idx1Based);
}

float ComputeBoxExtentAlongDir(const glm::vec3& size, const glm::vec3& dir) noexcept {
    const glm::vec3 ad = glm::abs(dir);
    return ad.x * size.x + ad.y * size.y + ad.z * size.z;
}

} // namespace

glm::quat QAngleToQuat(const glm::vec3& qangleDeg) noexcept {
    const math::BasisVectors b = math::QAngleToBasis(qangleDeg);
    const glm::mat3 rot(b.forward, b.left, b.up);
    return glm::normalize(glm::quat_cast(rot));
}

glm::vec3 LerpQAngle(const glm::vec3& aDeg, const glm::vec3& bDeg, float alpha) noexcept {
    return glm::vec3(
        aDeg.x + WrapAngleDeg(bDeg.x - aDeg.x) * alpha,
        aDeg.y + WrapAngleDeg(bDeg.y - aDeg.y) * alpha,
        aDeg.z + WrapAngleDeg(bDeg.z - aDeg.z) * alpha);
}

glm::mat4 InterpolateTransformMatrix(const EntityRenderTransform& t, float alpha) noexcept {
    const float a = std::clamp(alpha, 0.0f, 1.0f);
    const glm::vec3 pos = glm::mix(t.prevPos, t.currPos, a);
    const glm::quat rot = glm::normalize(glm::slerp(t.prevRot, t.currRot, a));
    glm::mat4 m = glm::mat4_cast(rot);
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

void SimWorld::Clear() {
    m_skeletons.clear();
    m_registry.clear();
    m_entityHandles.clear();
    m_targetIndex.clear();
    m_ioQueue.Clear();
    m_prevSimTime = 0.0;
    m_simTime = 0.0;
    m_tickIndex = 0;
    m_hierarchyStamp = 0;
    m_camera = {};
    m_fog = {};
    m_tonemap = {};
    m_activeCam = entt::null;
    m_activeZoom = entt::null;
    m_activeFog = entt::null;
    m_activeTonemap = entt::null;
    m_defaultFov43 = 75.0f;
    m_nextStressEntityId = 0x80000000u;
    m_nextDynamicNpcId = 500000u;
    m_navGraph.Clear();
    m_collisionBvh.Clear();
}

uint32_t SimWorld::NextRandom() noexcept {
    uint64_t x = m_rngState;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    m_rngState = x;
    return static_cast<uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32u);
}

entt::entity SimWorld::FindEntity(uint32_t externalId) const noexcept {
    const auto it = m_entityHandles.find(externalId);
    return (it != m_entityHandles.end()) ? it->second : entt::null;
}

entt::entity SimWorld::FindFirstHandleByTarget(std::string_view targetName) const noexcept {
    if (targetName.empty()) return entt::null;
    const auto it = m_targetIndex.find(ToLowerAscii(targetName));
    if (it != m_targetIndex.end() && !it->second.empty()) {
        return it->second.front();
    }
    return entt::null;
}

uint32_t SimWorld::FindFirstEntityByTarget(std::string_view targetName) const noexcept {
    const entt::entity h = FindFirstHandleByTarget(targetName);
    if (h == entt::null || !m_registry.valid(h)) return kInvalidEntityId;
    const auto* id = m_registry.try_get<ecs::EntityId>(h);
    return id ? id->value : kInvalidEntityId;
}

void SimWorld::Load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds) {
    Clear();

    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& src = list.entities[i];
        const uint32_t extId = static_cast<uint32_t>(i);
        const std::string className(src.ClassName());
        const std::string targetName(src.TargetName());
        const std::string parentName(src.FindString("parentname").value_or(""));
        const SimEntityKind kind = ClassifyEntity(className);
        const glm::vec3 origin = src.Origin();
        const glm::vec3 angles = src.Angles();
        const glm::quat initRot = QAngleToQuat(angles);

        const bool startDisabled = src.FindInt("StartDisabled").value_or(0) != 0;
        const int32_t renderMode = src.FindInt("rendermode").value_or(0);
        const int32_t renderAmt = src.FindInt("renderamt").value_or(255);
        const bool enabled = !startDisabled;
        bool visible = !startDisabled && renderMode != 10 && renderAmt > 0;
        const bool renderTracked = IsRenderTrackedKind(kind);
        const uint32_t bodyGroup = static_cast<uint32_t>(std::max<int32_t>(0, src.FindInt("SetBodyGroup").value_or(
            src.FindInt("body").value_or(0))));
        const int32_t spawnFlags = src.FindInt("spawnflags").value_or(0);

        const entt::entity h = m_registry.create();
        m_registry.emplace<ecs::EntityId>(h, extId);
        m_registry.emplace<ecs::NameTag>(h, ecs::NameTag{ className, targetName, parentName });
        m_registry.emplace<EntityKindTag>(h, kind);
        m_registry.emplace<EntityIoComponent>(h, EntityIoComponent{ src.properties, src.outputs });
        m_registry.emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ origin, angles, initRot, false });
        m_registry.emplace<ecs::WorldTransform>(h, ecs::WorldTransform{ origin, angles, origin, initRot, initRot, glm::mat4(1.0f) });
        m_registry.emplace<ecs::Visibility>(h, ecs::Visibility{ true, enabled, visible, renderTracked, bodyGroup });
        m_registry.emplace<HierarchyVisit>(h);
        if (renderTracked) {
            m_registry.emplace<RenderTrackedTag>(h);
        }

        auto& lt = m_registry.get<ecs::LocalTransform>(h);
        auto& wt = m_registry.get<ecs::WorldTransform>(h);
        auto& vis = m_registry.get<ecs::Visibility>(h);

        switch (kind) {
        case SimEntityKind::FuncDoor: {
            DoorComponent dc{};
            dc.closedPos = origin;
            dc.speed = std::max(1.0f, src.FindFloat("speed").value_or(100.0f));
            dc.wait = src.FindFloat("wait").value_or(-1.0f);
            const float lip = src.FindFloat("lip").value_or(0.0f);
            glm::vec3 moveDir = math::QAngleToBasis(src.FindVec3("movedir").value_or(glm::vec3(0.0f))).forward;
            const float moveLen = glm::length(moveDir);
            if (moveLen > 1e-4f) moveDir /= moveLen;
            dc.openPos = dc.closedPos + moveDir * (100.0f - lip); // refined once bounds attached
            if ((spawnFlags & 1) != 0) {
                dc.progress = 1.0f;
                dc.target = 1.0f;
            }
            m_registry.emplace<DoorComponent>(h, dc);
            break;
        }
        case SimEntityKind::FuncDoorRotating: {
            DoorComponent dc{};
            dc.isRotating = true;
            dc.closedRot = initRot;
            lt.localQuat = initRot;
            lt.useLocalQuat = true;
            dc.rotDistanceDeg = src.FindFloat("distance").value_or(90.0f);
            dc.speed = std::max(1.0f, src.FindFloat("speed").value_or(100.0f));
            dc.wait = src.FindFloat("wait").value_or(-1.0f);
            glm::vec3 axis(0.0f, 0.0f, 1.0f);
            if ((spawnFlags & 64) != 0) axis = glm::vec3(1.0f, 0.0f, 0.0f);
            else if ((spawnFlags & 128) != 0) axis = glm::vec3(0.0f, 1.0f, 0.0f);
            if ((spawnFlags & 2) != 0) axis = -axis;
            dc.rotAxisLocal = axis;
            if ((spawnFlags & 1) != 0) {
                dc.progress = 1.0f;
                dc.target = 1.0f;
                const glm::quat deltaQ = glm::angleAxis(glm::radians(dc.rotDistanceDeg), dc.rotAxisLocal);
                lt.localQuat = glm::normalize(dc.closedRot * deltaQ);
                lt.angles = QuatToQAngle(lt.localQuat);
                wt.angles = lt.angles;
                wt.rot = lt.localQuat;
            }
            m_registry.emplace<DoorComponent>(h, dc);
            break;
        }
        case SimEntityKind::FuncRotating: {
            RotatingComponent rc{};
            rc.maxSpeed = std::max(0.0f, src.FindFloat("maxspeed").value_or(100.0f));
            rc.axisLocal = glm::vec3(0.0f, 0.0f, 1.0f);
            if ((spawnFlags & 4) != 0) rc.axisLocal = glm::vec3(1.0f, 0.0f, 0.0f);
            else if ((spawnFlags & 8) != 0) rc.axisLocal = glm::vec3(0.0f, 1.0f, 0.0f);
            rc.initialSign = ((spawnFlags & 2) != 0) ? -1.0f : 1.0f;
            rc.active = (spawnFlags & 1) != 0;
            rc.speed = rc.active ? (rc.initialSign * rc.maxSpeed) : 0.0f;
            lt.localQuat = initRot;
            lt.useLocalQuat = true;
            m_registry.emplace<RotatingComponent>(h, rc);
            break;
        }
        case SimEntityKind::FuncTracktrain: {
            TrackTrainComponent tc{};
            tc.targetName = std::string(src.FindString("target").value_or(""));
            tc.maxSpeed = std::max(0.0f, src.FindFloat("speed").value_or(100.0f));
            tc.speed = src.FindFloat("startspeed").value_or(0.0f);
            tc.height = src.FindFloat("height").value_or(0.0f);
            tc.orientationType = src.FindInt("orientationtype").value_or(1);
            if (tc.speed > 0.0f && tc.maxSpeed < tc.speed) {
                tc.maxSpeed = tc.speed;
            }
            m_registry.emplace<TrackTrainComponent>(h, std::move(tc));
            break;
        }
        case SimEntityKind::PathTrack: {
            m_registry.emplace<PathTrackComponent>(h);
            break;
        }
        case SimEntityKind::LogicTimer: {
            LogicTimerComponent tm{};
            tm.useRandom = src.FindInt("UseRandomTime").value_or(0) != 0;
            tm.refire = std::max(0.05f, src.FindFloat("RefireTime").value_or(1.0f));
            tm.lower = std::max(0.05f, src.FindFloat("LowerRandomBound").value_or(tm.refire));
            tm.upper = std::max(tm.lower, src.FindFloat("UpperRandomBound").value_or(tm.lower));
            tm.nextFireAt = tm.useRandom
                ? (tm.lower + (tm.upper - tm.lower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                : tm.refire;
            m_registry.emplace<LogicTimerComponent>(h, tm);
            break;
        }
        case SimEntityKind::LogicCase: {
            LogicCaseComponent lc{};
            for (uint32_t c = 1; c <= 16; ++c) {
                if (auto v = src.FindString(MakeCaseKeyName(c))) {
                    lc.values[c - 1u] = std::string(*v);
                }
            }
            m_registry.emplace<LogicCaseComponent>(h, std::move(lc));
            break;
        }
        case SimEntityKind::MathCounter: {
            MathCounterComponent mc{};
            mc.value = src.FindFloat("startvalue").value_or(0.0f);
            mc.minVal = src.FindFloat("min").value_or(0.0f);
            mc.maxVal = src.FindFloat("max").value_or(0.0f);
            m_registry.emplace<MathCounterComponent>(h, mc);
            break;
        }
        case SimEntityKind::PointTemplate: {
            PointTemplateComponent pt{};
            for (uint32_t t = 1; t <= 16; ++t) {
                if (auto v = src.FindString(MakeTemplateKeyName(t)); v && !v->empty()) {
                    pt.templateNames.emplace_back(*v);
                }
            }
            m_registry.emplace<PointTemplateComponent>(h, std::move(pt));
            break;
        }
        case SimEntityKind::PointViewcontrol: {
            CameraControlComponent cc{};
            cc.targetName = std::string(src.FindString("target").value_or(""));
            const float fov = src.FindFloat("fov").value_or(75.0f);
            cc.fov43 = (fov > 1.0f && fov < 170.0f) ? fov : 75.0f;
            if (m_activeCam == entt::null) {
                m_activeCam = h;
                cc.active = true;
                m_defaultFov43 = cc.fov43;
            }
            m_registry.emplace<CameraControlComponent>(h, std::move(cc));
            break;
        }
        case SimEntityKind::EnvZoom: {
            const float fov = src.FindFloat("FOV").value_or(75.0f);
            m_registry.emplace<ZoomControlComponent>(h, (fov > 1.0f && fov < 170.0f) ? fov : 75.0f);
            break;
        }
        case SimEntityKind::EnvFogController: {
            FogControllerComponent fc{};
            fc.enabled = src.FindInt("fogenable").value_or(0) != 0;
            fc.blend = src.FindInt("fogblend").value_or(0) != 0;
            fc.radial = src.FindInt("fogradial").value_or(0) != 0;
            if (auto col = src.FindVec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                fc.color = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.FindVec3("fogcolor")) {
                fc.color = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto col = src.FindVec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                fc.color2 = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.FindVec3("fogcolor2")) {
                fc.color2 = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto d = src.FindVec3("fogdir")) {
                const float len = glm::length(*d);
                if (len > 1e-4f) fc.dir = (*d) / len;
            }
            fc.start = src.FindFloat("fogstart").value_or(512.0f);
            fc.end = src.FindFloat("fogend").value_or(20000.0f);
            fc.maxDensity = std::clamp(src.FindFloat("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
            fc.farZ = src.FindFloat("farz").value_or(-1.0f);
            fc.lerpStartDist = fc.start;
            fc.lerpEndDist = fc.end;
            fc.lerpMaxDensity = fc.maxDensity;
            fc.lerpColor = fc.color;
            fc.lerpColor2 = fc.color2;
            fc.fromStartDist = fc.start;
            fc.fromEndDist = fc.end;
            fc.fromMaxDensity = fc.maxDensity;
            fc.fromColor = fc.color;
            fc.fromColor2 = fc.color2;
            fc.lerpDuration = std::max(0.0f, src.FindFloat("foglerptime").value_or(0.0f));
            const bool isMaster = (spawnFlags & 1) != 0;
            if (m_activeFog == entt::null || isMaster) {
                m_activeFog = h;
            }
            m_registry.emplace<FogControllerComponent>(h, fc);
            break;
        }
        case SimEntityKind::EnvTonemapController: {
            m_registry.emplace<TonemapControllerComponent>(h);
            if (m_activeTonemap == entt::null) {
                m_activeTonemap = h;
            }
            break;
        }
        case SimEntityKind::EnvSprite: {
            SpriteComponent sc{};
            if (auto col = src.FindVec3("rendercolor")) {
                sc.color = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            sc.alpha = std::clamp(static_cast<float>(src.FindInt("renderamt").value_or(255)) / 255.0f, 0.0f, 1.0f);
            sc.scale = std::max(0.01f, src.FindFloat("scale").value_or(1.0f));
            sc.renderMode = src.FindInt("rendermode").value_or(5);
            const bool startOn = (spawnFlags & 1) != 0;
            visible = (targetName.empty() || startOn) && sc.renderMode != 10 && sc.alpha > 0.0f;
            vis.visible = visible;
            vis.enabled = visible;
            m_registry.emplace<SpriteComponent>(h, sc);
            break;
        }
        case SimEntityKind::Npc: {
            NpcComponent npc{};
            const bool isFlyer = EqualsCI(className, "npc_cscanner") ||
                                 EqualsCI(className, "npc_crow") ||
                                 EqualsCI(className, "npc_pigeon") ||
                                 EqualsCI(className, "npc_seagull") ||
                                 EqualsCI(className, "npc_helicopter") ||
                                 EqualsCI(className, "npc_combinegunship");
            npc.hull = isFlyer ? NpcHullKind::Air : NpcHullKind::Ground;
            npc.walkSpeed = isFlyer ? 130.0f : 68.0f;
            npc.runSpeed = isFlyer ? 220.0f : 160.0f;
            npc.walkRefSpeed = npc.walkSpeed;
            npc.runRefSpeed = npc.runSpeed;
            npc.isTemplate = (spawnFlags & 2048) != 0;
            npc.hintGroup = std::string(src.FindString("hintgroup").value_or(""));
            npc.initialPathTarget = std::string(src.FindString("target").value_or(""));
            npc.lastProgressPos = origin;
            if (npc.isTemplate) {
                vis.visible = false;
            }
            m_registry.emplace<NpcComponent>(h, std::move(npc));
            break;
        }
        case SimEntityKind::NpcTemplateMaker: {
            NpcMakerComponent mk{};
            mk.templateName = std::string(src.FindString("TemplateName").value_or(""));
            mk.destinationGroup = std::string(src.FindString("DestinationGroup").value_or(""));
            mk.spawnFrequency = std::max(0.0f, src.FindFloat("SpawnFrequency").value_or(5.0f));
            mk.radius = std::max(0.0f, src.FindFloat("Radius").value_or(0.0f));
            mk.maxNpcCount = src.FindInt("MaxNPCCount").value_or(1);
            mk.maxLiveChildren = src.FindInt("MaxLiveChildren").value_or(5);
            mk.criterionVisibility = src.FindInt("CriterionVisibility").value_or(2);
            mk.criterionDistance = src.FindInt("CriterionDistance").value_or(2);
            mk.infiniteChildren = (spawnFlags & 16) != 0 || mk.maxNpcCount <= 0;
            mk.nextSpawnTime = (mk.spawnFrequency > 0.0f) ? 0.2 : 0.0;
            m_registry.emplace<NpcMakerComponent>(h, std::move(mk));
            break;
        }
        case SimEntityKind::InfoNpcSpawnDestination: {
            SpawnDestinationComponent sd{};
            sd.reuseDelay = std::max(0.0f, src.FindFloat("ReuseDelay").value_or(1.0f));
            m_registry.emplace<SpawnDestinationComponent>(h, sd);
            break;
        }
        case SimEntityKind::InfoNodeHint: {
            HintNodeComponent hn{};
            hn.nodeId = src.FindInt("nodeid").value_or(-1);
            hn.hintType = src.FindInt("hinttype").value_or(0);
            hn.hintActivity = std::string(src.FindString("hintactivity").value_or(""));
            hn.group = std::string(src.FindString("Group").value_or(""));
            hn.isAir = EqualsCI(className, "info_node_air_hint");
            hn.disabled = src.FindInt("StartHintDisabled").value_or(0) != 0;
            m_registry.emplace<HintNodeComponent>(h, std::move(hn));
            break;
        }
        case SimEntityKind::PathCorner: {
            PathCornerComponent pc{};
            pc.nextTarget = std::string(src.FindString("target").value_or(""));
            pc.wait = std::max(0.0f, src.FindFloat("wait").value_or(0.0f));
            pc.speed = std::max(0.0f, src.FindFloat("speed").value_or(0.0f));
            m_registry.emplace<PathCornerComponent>(h, std::move(pc));
            // Also attach PathTrackComponent so func_tracktrain targeting path_corner still works
            m_registry.emplace<PathTrackComponent>(h);
            break;
        }
        case SimEntityKind::ScriptedSequence: {
            ScriptedSequenceComponent ss{};
            ss.targetNpcName = std::string(src.FindString("m_iszEntity").value_or(""));
            ss.entryAnim = std::string(src.FindString("m_iszEntry").value_or(""));
            ss.playAnim = std::string(src.FindString("m_iszPlay").value_or(""));
            ss.postIdleAnim = std::string(src.FindString("m_iszPostIdle").value_or(""));
            ss.idleAnim = std::string(src.FindString("m_iszIdle").value_or(""));
            ss.moveTo = src.FindInt("m_fMoveTo").value_or(0);
            ss.repeat = std::max(0.0f, src.FindFloat("m_flRepeat").value_or(0.0f));
            ss.radius = std::max(0.0f, src.FindFloat("m_flRadius").value_or(0.0f));
            ss.repeatable = (spawnFlags & 4) != 0;
            ss.loopInPostIdle = (spawnFlags & 256) != 0;
            m_registry.emplace<ScriptedSequenceComponent>(h, std::move(ss));
            break;
        }
        case SimEntityKind::AiScriptedSchedule: {
            AiScriptedScheduleComponent sc{};
            sc.targetNpcName = std::string(src.FindString("m_iszEntity").value_or(""));
            sc.goalEntName = std::string(src.FindString("goalent").value_or(""));
            sc.schedule = src.FindInt("schedule").value_or(2);
            m_registry.emplace<AiScriptedScheduleComponent>(h, std::move(sc));
            break;
        }
        case SimEntityKind::AiGoalActBusy: {
            AiGoalActBusyComponent ab{};
            ab.actorName = std::string(src.FindString("actor").value_or(""));
            ab.searchRange = std::max(64.0f, src.FindFloat("busysearchrange").value_or(2048.0f));
            ab.active = src.FindInt("StartActive").value_or(0) != 0;
            m_registry.emplace<AiGoalActBusyComponent>(h, std::move(ab));
            break;
        }
        default:
            break;
        }

        if (!targetName.empty()) {
            m_targetIndex[ToLowerAscii(targetName)].push_back(h);
        }
        m_entityHandles[extId] = h;
    }

    // Mark any NPC referenced by npc_template_maker::TemplateName as a hidden template.
    {
        auto mkView = m_registry.view<const NpcMakerComponent>();
        for (auto [mh, mk] : mkView.each()) {
            if (mk.templateName.empty()) continue;
            const auto it = m_targetIndex.find(ToLowerAscii(mk.templateName));
            if (it == m_targetIndex.end()) continue;
            for (entt::entity th : it->second) {
                if (auto* npc = m_registry.try_get<NpcComponent>(th)) {
                    npc->isTemplate = true;
                    if (auto* tVis = m_registry.try_get<ecs::Visibility>(th)) {
                        tVis->visible = false;
                    }
                }
            }
        }
    }

    // Populate EnTT LightComponent + LightStyle for non-baked/toggleable/animated HL2 lights.
    for (const auto& ml : formats::ExtractMapLights(list)) {
        if (ml.bakedInLightmap) continue;
        const entt::entity handle = FindEntity(ml.entityIndex);
        if (handle == entt::null) continue;
        ecs::LightComponent lc{};
        lc.kind = static_cast<ecs::LightKind>(ml.kind);
        lc.linearColor = ml.linearColor;
        lc.intensity = ml.intensity;
        lc.radius = ml.radius;
        lc.constantAttn = ml.constantAttn;
        lc.linearAttn = ml.linearAttn;
        lc.quadraticAttn = ml.quadraticAttn;
        lc.stopDot = ml.stopDot;
        lc.stopDot2 = ml.stopDot2;
        lc.spotExponent = ml.spotExponent;
        lc.on = ml.startsOn;
        lc.flags = (ml.startsOn ? ecs::kLightFlagEnabled : 0u) | ecs::kLightFlagDynamic;
        m_registry.emplace_or_replace<ecs::LightComponent>(handle, lc);
        // Source light_spot 'pitch' overrides angles.x (positive=up vs QAngle positive=down).
        if (ml.kind == 1) {
            const glm::vec3 spotAngles = DirectionToQAngle(ml.dir);
            const glm::quat spotRot = QAngleToQuat(spotAngles);
            auto& lt = m_registry.get<ecs::LocalTransform>(handle);
            auto& wt = m_registry.get<ecs::WorldTransform>(handle);
            lt.angles = spotAngles;
            wt.angles = spotAngles;
            wt.rot = spotRot;
            wt.prevRot = spotRot;
        }
        ecs::LightStyle ls{};
        ls.styleIndex = ml.styleIndex;
        ls.customPattern = ml.customPattern;
        ls.currentMultiplier = ecs::EvaluateLightStyle(ls.styleIndex, ls.customPattern, 0.0);
        ls.prevEffectiveIntensity = lc.on ? (lc.intensity * ls.currentMultiplier) : 0.0f;
        m_registry.emplace_or_replace<ecs::LightStyle>(handle, ls);
    }

    // Apply optional model bounds to refine func_door travel distance.
    for (const auto& b : bounds) {
        const entt::entity h = FindEntity(b.entityId);
        if (h == entt::null) continue;
        m_registry.emplace_or_replace<ecs::LocalBounds>(h, ecs::LocalBounds{ b.localMins, b.localMaxs });
        auto* dc = m_registry.try_get<DoorComponent>(h);
        if (!dc || dc->isRotating) continue;
        const auto* io = m_registry.try_get<EntityIoComponent>(h);
        auto& lt = m_registry.get<ecs::LocalTransform>(h);
        auto& wt = m_registry.get<ecs::WorldTransform>(h);
        const float lip = FindProp(io, "lip").and_then(ParseFloat).value_or(0.0f);
        glm::vec3 moveDir = math::QAngleToBasis(
            FindProp(io, "movedir").and_then(ParseVec3).value_or(glm::vec3(0.0f))).forward;
        const float moveLen = glm::length(moveDir);
        if (moveLen > 1e-4f) moveDir /= moveLen;
        const glm::vec3 size = glm::max(b.localMaxs - b.localMins, glm::vec3(0.0f));
        const glm::vec3 localMoveDir = glm::conjugate(QAngleToQuat(lt.angles)) * moveDir;
        const float travel = std::max(0.0f, ComputeBoxExtentAlongDir(size, localMoveDir) - lip);
        dc->openPos = dc->closedPos + moveDir * travel;
        lt.origin = glm::mix(dc->closedPos, dc->openPos, dc->progress);
        wt.pos = lt.origin;
    }

    // Build reverse path_track links for func_tracktrain backward motion.
    auto ptView = m_registry.view<PathTrackComponent, const EntityIoComponent>();
    for (auto [trHandle, pt, io] : ptView.each()) {
        if (auto nextName = FindProp(&io, "target"); nextName && !nextName->empty()) {
            const entt::entity nextHandle = FindFirstHandleByTarget(*nextName);
            if (nextHandle != entt::null && nextHandle != trHandle) {
                if (auto* nextPt = m_registry.try_get<PathTrackComponent>(nextHandle); nextPt && nextPt->prevTrack == entt::null) {
                    nextPt->prevTrack = trHandle;
                }
            }
        }
    }

    // Resolve initial placement & track targets for func_tracktrain.
    auto trView = m_registry.view<TrackTrainComponent, ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, tc, lt, wt] : trView.each()) {
        if (tc.targetName.empty()) continue;
        const entt::entity trackH = FindFirstHandleByTarget(tc.targetName);
        if (trackH == entt::null) continue;
        const auto& trLt = m_registry.get<ecs::LocalTransform>(trackH);
        lt.origin = trLt.origin + glm::vec3(0.0f, 0.0f, tc.height);
        wt.pos = lt.origin;
        tc.currentTrack = trackH;
        const auto* trIo = m_registry.try_get<EntityIoComponent>(trackH);
        if (auto nextName = FindProp(trIo, "target"); nextName && !nextName->empty()) {
            tc.nextTrack = FindFirstHandleByTarget(*nextName);
        } else {
            tc.nextTrack = trackH;
        }
    }

    // Resolve initial parenting hierarchy.
    auto syncInitView = m_registry.view<const ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, lt, wt] : syncInitView.each()) {
        wt.pos = lt.origin;
        wt.angles = lt.angles;
        wt.rot = lt.useLocalQuat ? lt.localQuat : QAngleToQuat(lt.angles);
    }
    auto parentInitView = m_registry.view<const ecs::NameTag>();
    for (auto [h, tag] : parentInitView.each()) {
        if (tag.parentName.empty()) continue;
        const entt::entity pH = FindFirstHandleByTarget(tag.parentName);
        if (pH != entt::null && pH != h) {
            AttachParent(h, pH);
        }
    }
    ResolveHierarchy();

    // Schedule and immediately drain t=0 logic_auto OnMapSpawn events.
    auto autoView = m_registry.view<const ecs::EntityId, const EntityKindTag, const ecs::Visibility, EntityIoComponent>();
    for (auto [h, id, kind, vis, io] : autoView.each()) {
        if (kind.kind == SimEntityKind::LogicAuto && vis.enabled) {
            m_ioQueue.FireOutputList(0.0, id.value, id.value, io.outputs, "OnMapSpawn");
        }
    }
    uint32_t initProcessed = 0;
    DrainReadyEvents(initProcessed);
    ResolveHierarchy();

    auto prevSyncView = m_registry.view<ecs::WorldTransform>();
    for (auto [h, wt] : prevSyncView.each()) {
        wt.prevPos = wt.pos;
        wt.prevRot = wt.rot;
    }
    auto lInitView = m_registry.view<const ecs::LightComponent, ecs::LightStyle>();
    for (auto [h, lc, ls] : lInitView.each()) {
        ls.prevEffectiveIntensity = lc.on ? (lc.intensity * ls.currentMultiplier) : 0.0f;
    }

    UpdateCameraSnapshot();
    m_camera.prevOrigin = m_camera.currOrigin;
    m_camera.prevAngles = m_camera.currAngles;
    m_camera.prevFov43 = m_camera.currFov43;
    UpdateFogSnapshot();
    UpdateTonemapSnapshot();
}

void SimWorld::AttachParent(entt::entity childHandle, entt::entity parentHandle) {
    if (childHandle == entt::null || parentHandle == entt::null || childHandle == parentHandle) return;
    if (!m_registry.valid(childHandle) || !m_registry.valid(parentHandle)) return;

    // Cycle check: ensure child is not an ancestor of parentHandle.
    entt::entity cur = parentHandle;
    const size_t maxSteps = m_registry.storage<entt::entity>().size() + 1u;
    for (size_t guard = 0; guard < maxSteps && cur != entt::null; ++guard) {
        if (cur == childHandle) return;
        const auto* pl = m_registry.try_get<ecs::ParentLink>(cur);
        cur = pl ? pl->parent : entt::null;
    }

    // Ensure both parent and child world transforms reflect any mid-tick motion before computing offsets.
    m_hierarchyStamp += 2u;
    const uint32_t visiting = m_hierarchyStamp - 1u;
    const uint32_t done = m_hierarchyStamp;
    UpdateEntityWorldTransform(parentHandle, visiting, done);
    UpdateEntityWorldTransform(childHandle, visiting, done);

    const auto& pWt = m_registry.get<ecs::WorldTransform>(parentHandle);
    const auto& cWt = m_registry.get<ecs::WorldTransform>(childHandle);
    const uint32_t pExtId = m_registry.get<ecs::EntityId>(parentHandle).value;
    const glm::quat invParentRot = glm::conjugate(pWt.rot);

    ecs::ParentLink link{};
    link.parent = parentHandle;
    link.parentExternalId = pExtId;
    link.localPosOffset = invParentRot * (cWt.pos - pWt.pos);
    link.localRotOffset = glm::normalize(invParentRot * cWt.rot);
    m_registry.emplace_or_replace<ecs::ParentLink>(childHandle, link);
}

void SimWorld::UpdateEntityWorldTransform(entt::entity handle, uint32_t visitingStamp, uint32_t doneStamp) {
    if (handle == entt::null || !m_registry.valid(handle)) return;
    auto* visit = m_registry.try_get<HierarchyVisit>(handle);
    if (!visit || visit->stamp == doneStamp || visit->stamp == visitingStamp) return;

    visit->stamp = visitingStamp;
    auto& wt = m_registry.get<ecs::WorldTransform>(handle);
    if (const auto* pl = m_registry.try_get<ecs::ParentLink>(handle); pl && pl->parent != entt::null && m_registry.valid(pl->parent)) {
        UpdateEntityWorldTransform(pl->parent, visitingStamp, doneStamp);
        const auto& pWt = m_registry.get<ecs::WorldTransform>(pl->parent);
        wt.pos = pWt.pos + pWt.rot * pl->localPosOffset;
        wt.rot = glm::normalize(pWt.rot * pl->localRotOffset);
        wt.angles = QuatToQAngle(wt.rot);
    } else if (const auto* lt = m_registry.try_get<ecs::LocalTransform>(handle)) {
        wt.pos = lt->origin;
        wt.rot = lt->useLocalQuat ? glm::normalize(lt->localQuat) : QAngleToQuat(lt->angles);
        wt.angles = lt->useLocalQuat ? QuatToQAngle(wt.rot) : lt->angles;
    }
    visit->stamp = doneStamp;
}

void SimWorld::ResolveHierarchy() {
    m_hierarchyStamp += 2u;
    if (m_hierarchyStamp == 0u) {
        auto resetView = m_registry.view<HierarchyVisit>();
        for (auto [h, v] : resetView.each()) v.stamp = 0u;
        m_hierarchyStamp = 2u;
    }
    const uint32_t visiting = m_hierarchyStamp - 1u;
    const uint32_t done = m_hierarchyStamp;
    auto view = m_registry.view<ecs::WorldTransform, HierarchyVisit>();
    for (auto [h, wt, v] : view.each()) {
        UpdateEntityWorldTransform(h, visiting, done);
    }
}

void SimWorld::DispatchInput(
    std::string_view target,
    std::string_view input,
    std::string_view parameter,
    double delay,
    uint32_t activatorId,
    uint32_t callerId) {

    const double fireTime = m_simTime + std::max(0.0, delay);
    m_ioQueue.Schedule(fireTime, activatorId, callerId, std::string(target), std::string(input), std::string(parameter));
}

void SimWorld::ApplyInput(entt::entity handle, const SimIoEvent& ev) {
    if (handle == entt::null || !m_registry.valid(handle)) return;
    auto& vis = m_registry.get<ecs::Visibility>(handle);
    if (!vis.alive) return;
    if (const auto* npc = m_registry.try_get<NpcComponent>(handle); npc && npc->isTemplate) {
        return; // Template NPCs are blueprint-only and ignore runtime Entity I/O
    }

    const uint32_t entId = m_registry.get<ecs::EntityId>(handle).value;
    const SimEntityKind kind = m_registry.get<EntityKindTag>(handle).kind;
    auto* io = m_registry.try_get<EntityIoComponent>(handle);

    // Generic lifecycle & hierarchy inputs
    if (EqualsCI(ev.input, "Kill")) {
        if (m_registry.any_of<NpcComponent>(handle)) {
            DespawnNpc(handle);
        } else {
            vis.alive = false;
            vis.enabled = false;
            vis.visible = false;
        }
        if (m_activeCam == handle) m_activeCam = entt::null;
        if (m_activeZoom == handle) m_activeZoom = entt::null;
        return;
    }
    if (EqualsCI(ev.input, "Enable")) {
        vis.enabled = true;
        if (vis.renderTracked) vis.visible = true;
        if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
            cc->active = true;
            m_activeCam = handle;
        } else if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
            const float interval = tm->useRandom
                ? (tm->lower + (tm->upper - tm->lower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                : tm->refire;
            tm->nextFireAt = m_simTime + std::max(0.05f, interval);
        }
        return;
    }
    if (EqualsCI(ev.input, "Disable")) {
        vis.enabled = false;
        if (vis.renderTracked) vis.visible = false;
        if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
            cc->active = false;
            if (m_activeCam == handle) m_activeCam = entt::null;
        }
        return;
    }
    if (EqualsCI(ev.input, "Toggle") &&
        kind != SimEntityKind::FuncDoor &&
        kind != SimEntityKind::FuncDoorRotating) {
        if (vis.enabled) {
            vis.enabled = false;
            if (vis.renderTracked) vis.visible = false;
            if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
                cc->active = false;
                if (m_activeCam == handle) m_activeCam = entt::null;
            }
        } else {
            vis.enabled = true;
            if (vis.renderTracked) vis.visible = true;
            if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
                cc->active = true;
                m_activeCam = handle;
            } else if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
                const float interval = tm->useRandom
                    ? (tm->lower + (tm->upper - tm->lower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                    : tm->refire;
                tm->nextFireAt = m_simTime + std::max(0.05f, interval);
            }
        }
        return;
    }
    auto detachParent = [&]() {
        m_hierarchyStamp += 2u;
        UpdateEntityWorldTransform(handle, m_hierarchyStamp - 1u, m_hierarchyStamp);
        const auto& wt = m_registry.get<ecs::WorldTransform>(handle);
        auto& lt = m_registry.get<ecs::LocalTransform>(handle);
        m_registry.remove<ecs::ParentLink>(handle);
        lt.origin = wt.pos;
        lt.angles = wt.angles;
        if (lt.useLocalQuat) lt.localQuat = wt.rot;
    };
    if (EqualsCI(ev.input, "SetParent")) {
        if (ev.parameter.empty()) {
            detachParent();
        } else {
            const entt::entity pH = FindFirstHandleByTarget(ev.parameter);
            if (pH != entt::null) AttachParent(handle, pH);
        }
        return;
    }
    if (EqualsCI(ev.input, "ClearParent")) {
        detachParent();
        return;
    }
    if (EqualsCI(ev.input, "SetBodyGroup")) {
        if (auto bg = ParseInt(ev.parameter); bg && *bg >= 0) {
            vis.bodyGroup = static_cast<uint32_t>(*bg);
        }
        return;
    }

    switch (kind) {
    case SimEntityKind::LogicRelay:
        if (EqualsCI(ev.input, "Trigger") && vis.enabled && io) {
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnTrigger");
        }
        break;

    case SimEntityKind::LogicTimer:
        if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
            if (EqualsCI(ev.input, "FireTimer") && vis.enabled && io) {
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnTimer");
            } else if (EqualsCI(ev.input, "RefireTime")) {
                if (auto rf = ParseFloat(ev.parameter); rf && *rf >= 0.05f) {
                    tm->refire = *rf;
                }
            }
        }
        break;

    case SimEntityKind::LogicCase:
        if (auto* lc = m_registry.try_get<LogicCaseComponent>(handle); lc && io) {
            if (EqualsCI(ev.input, "InValue")) {
                bool matched = false;
                for (uint32_t c = 0; c < 16; ++c) {
                    if (!lc->values[c].empty() && EqualsCI(lc->values[c], ev.parameter)) {
                        m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, MakeCaseOutputName(c + 1u));
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnDefault");
                }
            } else if (EqualsCI(ev.input, "PickRandom") || EqualsCI(ev.input, "PickRandomShuffle")) {
                std::array<uint32_t, 16> valid{};
                uint32_t n = 0;
                const bool shuffle = EqualsCI(ev.input, "PickRandomShuffle");
                for (uint32_t c = 0; c < 16; ++c) {
                    const bool hasVal = !lc->values[c].empty();
                    const std::string outName = MakeCaseOutputName(c + 1u);
                    bool hasOut = false;
                    for (const auto& o : io->outputs) {
                        if (EqualsCI(o.outputName, outName) && o.timesToFire != 0) { hasOut = true; break; }
                    }
                    if (!hasVal && !hasOut) continue;
                    if (shuffle && (lc->shuffleMask & (1u << c)) != 0u) continue;
                    valid[n++] = c;
                }
                if (shuffle && n == 0u) {
                    lc->shuffleMask = 0u;
                    for (uint32_t c = 0; c < 16; ++c) {
                        const std::string outName = MakeCaseOutputName(c + 1u);
                        bool hasOut = false;
                        for (const auto& o : io->outputs) {
                            if (EqualsCI(o.outputName, outName) && o.timesToFire != 0) { hasOut = true; break; }
                        }
                        if (!lc->values[c].empty() || hasOut) valid[n++] = c;
                    }
                }
                if (n > 0u) {
                    const uint32_t picked = valid[NextRandom() % n];
                    if (shuffle) lc->shuffleMask |= (1u << picked);
                    m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, MakeCaseOutputName(picked + 1u));
                }
            }
        }
        break;

    case SimEntityKind::MathCounter:
        if (auto* mc = m_registry.try_get<MathCounterComponent>(handle); mc && io) {
            auto updateVal = [&](float newVal, bool fire) {
                const bool hasBounds = (mc->maxVal > mc->minVal);
                if (hasBounds) newVal = std::clamp(newVal, mc->minVal, mc->maxVal);
                mc->value = newVal;
                if (!fire) return;
                const std::string valStr = std::to_string(newVal);
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OutValue", valStr);
                if (hasBounds && newVal <= mc->minVal + 1e-4f) {
                    m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnHitMin");
                }
                if (hasBounds && newVal >= mc->maxVal - 1e-4f) {
                    m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnHitMax");
                }
            };
            if (EqualsCI(ev.input, "Add")) {
                updateVal(mc->value + ParseFloat(ev.parameter).value_or(0.0f), true);
            } else if (EqualsCI(ev.input, "Subtract")) {
                updateVal(mc->value - ParseFloat(ev.parameter).value_or(0.0f), true);
            } else if (EqualsCI(ev.input, "SetValue")) {
                updateVal(ParseFloat(ev.parameter).value_or(mc->value), true);
            } else if (EqualsCI(ev.input, "SetValueNoFire")) {
                updateVal(ParseFloat(ev.parameter).value_or(mc->value), false);
            } else if (EqualsCI(ev.input, "GetValue")) {
                const std::string valStr = std::to_string(mc->value);
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OutValue", valStr);
            }
        }
        break;

    case SimEntityKind::PointTemplate:
        if (EqualsCI(ev.input, "ForceSpawn")) {
            if (const auto* pt = m_registry.try_get<PointTemplateComponent>(handle)) {
                for (const auto& tName : pt->templateNames) {
                    const auto it = m_targetIndex.find(ToLowerAscii(tName));
                    if (it == m_targetIndex.end()) continue;
                    for (entt::entity tH : it->second) {
                        if (auto* tVis = m_registry.try_get<ecs::Visibility>(tH)) {
                            tVis->alive = true;
                            tVis->enabled = true;
                            if (tVis->renderTracked) tVis->visible = true;
                        }
                    }
                }
            }
            if (io) {
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, entId, io->outputs, "OnEntitySpawned");
            }
        }
        break;

    case SimEntityKind::EnvZoom:
        if (EqualsCI(ev.input, "Zoom")) {
            m_activeZoom = handle;
        } else if (EqualsCI(ev.input, "UnZoom")) {
            if (m_activeZoom == handle) m_activeZoom = entt::null;
        }
        break;

    case SimEntityKind::EnvFogController:
        if (auto* fc = m_registry.try_get<FogControllerComponent>(handle)) {
            if (EqualsCI(ev.input, "TurnOn")) {
                fc->enabled = true;
                m_activeFog = handle;
            } else if (EqualsCI(ev.input, "TurnOff")) {
                fc->enabled = false;
            } else if (EqualsCI(ev.input, "SetStartDist")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->start = *v; fc->lerpStartDist = *v; fc->lerpStartTime = -1.0; }
            } else if (EqualsCI(ev.input, "SetEndDist")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->end = *v; fc->lerpEndDist = *v; fc->lerpStartTime = -1.0; }
            } else if (EqualsCI(ev.input, "SetColor")) {
                if (auto c = ParseVec3(ev.parameter)) { fc->color = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); fc->lerpColor = fc->color; fc->lerpStartTime = -1.0; }
            } else if (EqualsCI(ev.input, "SetColorSecondary")) {
                if (auto c = ParseVec3(ev.parameter)) { fc->color2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); fc->lerpColor2 = fc->color2; fc->lerpStartTime = -1.0; }
            } else if (EqualsCI(ev.input, "SetMaxDensity")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->maxDensity = std::clamp(*v, 0.0f, 1.0f); fc->lerpMaxDensity = fc->maxDensity; fc->lerpStartTime = -1.0; }
            } else if (EqualsCI(ev.input, "SetFarZ")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->farZ = *v; }
            } else if (EqualsCI(ev.input, "SetStartDistLerpTo")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->lerpStartDist = *v; }
            } else if (EqualsCI(ev.input, "SetEndDistLerpTo")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->lerpEndDist = *v; }
            } else if (EqualsCI(ev.input, "SetColorLerpTo")) {
                if (auto c = ParseVec3(ev.parameter)) { fc->lerpColor = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); }
            } else if (EqualsCI(ev.input, "SetColorSecondaryLerpTo")) {
                if (auto c = ParseVec3(ev.parameter)) { fc->lerpColor2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); }
            } else if (EqualsCI(ev.input, "SetMaxDensityLerpTo")) {
                if (auto v = ParseFloat(ev.parameter)) { fc->lerpMaxDensity = std::clamp(*v, 0.0f, 1.0f); }
            } else if (EqualsCI(ev.input, "StartFogTransition")) {
                if (fc->lerpDuration > 1e-4f) {
                    fc->fromStartDist = fc->start;
                    fc->fromEndDist = fc->end;
                    fc->fromMaxDensity = fc->maxDensity;
                    fc->fromColor = fc->color;
                    fc->fromColor2 = fc->color2;
                    fc->lerpStartTime = m_simTime;
                } else {
                    fc->start = fc->lerpStartDist;
                    fc->end = fc->lerpEndDist;
                    fc->color = fc->lerpColor;
                    fc->color2 = fc->lerpColor2;
                    fc->maxDensity = fc->lerpMaxDensity;
                    fc->lerpStartTime = -1.0;
                }
            }
        }
        break;

    case SimEntityKind::EnvTonemapController:
        if (auto* tc = m_registry.try_get<TonemapControllerComponent>(handle)) {
            if (EqualsCI(ev.input, "SetAutoExposureMin")) {
                if (auto v = ParseFloat(ev.parameter); v && *v > 0.0f) { tc->autoExposureMin = std::clamp(*v, 0.01f, 32.0f); m_activeTonemap = handle; }
            } else if (EqualsCI(ev.input, "SetAutoExposureMax")) {
                if (auto v = ParseFloat(ev.parameter); v && *v > 0.0f) { tc->autoExposureMax = std::clamp(*v, 0.01f, 32.0f); m_activeTonemap = handle; }
            } else if (EqualsCI(ev.input, "SetTonemapRate")) {
                if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) { tc->tonemapRate = std::clamp(*v, 0.0f, 100.0f); m_activeTonemap = handle; }
            } else if (EqualsCI(ev.input, "SetBloomScale")) {
                if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) { tc->bloomScale = std::clamp(*v, 0.0f, 16.0f); m_activeTonemap = handle; }
            } else if (EqualsCI(ev.input, "UseDefaultAutoExposure")) {
                tc->autoExposureMin = 0.5f;
                tc->autoExposureMax = 2.0f;
                m_activeTonemap = handle;
            } else if (EqualsCI(ev.input, "UseDefaultBloomScale")) {
                tc->bloomScale = 1.0f;
                m_activeTonemap = handle;
            }
        }
        break;

    case SimEntityKind::EnvSprite:
        if (auto* sc = m_registry.try_get<SpriteComponent>(handle)) {
            if (EqualsCI(ev.input, "ShowSprite")) {
                vis.visible = true;
                vis.enabled = true;
            } else if (EqualsCI(ev.input, "HideSprite")) {
                vis.visible = false;
                vis.enabled = false;
            } else if (EqualsCI(ev.input, "ToggleSprite")) {
                vis.visible = !vis.visible;
                vis.enabled = vis.visible;
            } else if (EqualsCI(ev.input, "SetScale")) {
                if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) {
                    sc->scale = *v;
                }
            } else if (EqualsCI(ev.input, "Color")) {
                if (auto c = ParseVec3(ev.parameter)) {
                    sc->color = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                }
            } else if (EqualsCI(ev.input, "ColorRedValue")) {
                if (auto v = ParseFloat(ev.parameter)) sc->color.r = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (EqualsCI(ev.input, "ColorGreenValue")) {
                if (auto v = ParseFloat(ev.parameter)) sc->color.g = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (EqualsCI(ev.input, "ColorBlueValue")) {
                if (auto v = ParseFloat(ev.parameter)) sc->color.b = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (EqualsCI(ev.input, "Alpha")) {
                if (auto v = ParseFloat(ev.parameter)) sc->alpha = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            }
        }
        break;

    case SimEntityKind::Light: {
        auto* lc = m_registry.try_get<ecs::LightComponent>(handle);
        auto* ls = m_registry.try_get<ecs::LightStyle>(handle);
        if (!lc) break;
        if (EqualsCI(ev.input, "TurnOn")) {
            lc->on = true;
            lc->flags |= ecs::kLightFlagEnabled;
        } else if (EqualsCI(ev.input, "TurnOff")) {
            lc->on = false;
            lc->flags &= ~ecs::kLightFlagEnabled;
        } else if (EqualsCI(ev.input, "Toggle")) {
            lc->on = !lc->on;
            if (lc->on) lc->flags |= ecs::kLightFlagEnabled;
            else lc->flags &= ~ecs::kLightFlagEnabled;
        } else if (EqualsCI(ev.input, "SetLightStyle") && ls) {
            if (auto v = ParseInt(ev.parameter)) {
                ls->styleIndex = *v;
                ls->customPattern.clear();
            }
        } else if (EqualsCI(ev.input, "SetPattern") && ls) {
            ls->customPattern = std::string(ev.parameter);
        } else if (EqualsCI(ev.input, "Color")) {
            if (auto c = ParseVec3(ev.parameter)) {
                const glm::vec3 srgb = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                lc->linearColor = glm::pow(srgb, glm::vec3(2.2f));
            }
        } else if (EqualsCI(ev.input, "Brightness")) {
            if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) {
                lc->intensity = std::clamp(*v, 0.0f, 32.0f);
            }
        }
        break;
    }

    case SimEntityKind::FuncDoor:
    case SimEntityKind::FuncDoorRotating:
        if (auto* dc = m_registry.try_get<DoorComponent>(handle)) {
            if (EqualsCI(ev.input, "Lock")) {
                dc->locked = true;
            } else if (EqualsCI(ev.input, "Unlock")) {
                dc->locked = false;
            } else if (EqualsCI(ev.input, "Open") && !dc->locked) {
                dc->target = 1.0f;
                dc->autoCloseAt = -1.0;
            } else if (EqualsCI(ev.input, "Close") && !dc->locked) {
                dc->target = 0.0f;
                dc->autoCloseAt = -1.0;
            } else if (EqualsCI(ev.input, "Toggle") && !dc->locked) {
                dc->target = (dc->target > 0.5f) ? 0.0f : 1.0f;
                dc->autoCloseAt = -1.0;
            }
        }
        break;

    case SimEntityKind::FuncRotating:
        if (auto* rc = m_registry.try_get<RotatingComponent>(handle)) {
            if (EqualsCI(ev.input, "Start") || EqualsCI(ev.input, "StartForward")) {
                rc->active = true;
                rc->speed = rc->initialSign * rc->maxSpeed;
            } else if (EqualsCI(ev.input, "StartBackward")) {
                rc->active = true;
                rc->speed = -rc->initialSign * rc->maxSpeed;
            } else if (EqualsCI(ev.input, "Stop")) {
                rc->active = false;
                rc->speed = 0.0f;
            } else if (EqualsCI(ev.input, "Reverse")) {
                rc->speed = -rc->speed;
            } else if (EqualsCI(ev.input, "SetSpeed")) {
                const float ratio = ParseFloat(ev.parameter).value_or(1.0f);
                rc->speed = ratio * rc->maxSpeed;
                rc->active = std::abs(rc->speed) > 1e-4f;
            }
        }
        break;

    case SimEntityKind::FuncTracktrain:
        if (auto* tc = m_registry.try_get<TrackTrainComponent>(handle)) {
            if (EqualsCI(ev.input, "StartForward")) {
                tc->speed = std::max(1.0f, tc->maxSpeed);
            } else if (EqualsCI(ev.input, "StartBackward")) {
                tc->speed = -std::max(1.0f, tc->maxSpeed);
            } else if (EqualsCI(ev.input, "Stop")) {
                tc->speed = 0.0f;
            } else if (EqualsCI(ev.input, "Resume")) {
                tc->speed = (tc->speed >= 0.0f) ? tc->maxSpeed : -tc->maxSpeed;
            } else if (EqualsCI(ev.input, "SetSpeed")) {
                const float ratio = ParseFloat(ev.parameter).value_or(0.0f);
                tc->speed = ratio * tc->maxSpeed;
            } else if (EqualsCI(ev.input, "SetSpeedDir")) {
                tc->speed = ParseFloat(ev.parameter).value_or(tc->speed);
            } else if (EqualsCI(ev.input, "TeleportToPathTrack")) {
                const entt::entity trackH = FindFirstHandleByTarget(ev.parameter);
                if (trackH != entt::null) {
                    const auto& trWt = m_registry.get<ecs::WorldTransform>(trackH);
                    auto& lt = m_registry.get<ecs::LocalTransform>(handle);
                    auto& wt = m_registry.get<ecs::WorldTransform>(handle);
                    lt.origin = trWt.pos + glm::vec3(0.0f, 0.0f, tc->height);
                    tc->currentTrack = trackH;
                    const auto* trIo = m_registry.try_get<EntityIoComponent>(trackH);
                    if (auto nextName = FindProp(trIo, "target"); nextName && !nextName->empty()) {
                        tc->nextTrack = FindFirstHandleByTarget(*nextName);
                    } else {
                        tc->nextTrack = entt::null;
                    }
                    wt.pos = lt.origin;
                    wt.prevPos = lt.origin;
                    wt.rot = QAngleToQuat(lt.angles);
                    wt.prevRot = wt.rot;
                }
            }
        }
        break;

    case SimEntityKind::PropDynamic:
    case SimEntityKind::Npc:
        if (auto* ac = m_registry.try_get<AnimComponent>(handle);
            ac && ac->skeletonIndex < m_skeletons.size()) {
            const auto& skel = m_skeletons[ac->skeletonIndex];
            auto findSeq = [&](std::string_view name) -> int32_t {
                for (size_t i = 0; i < skel.sequences.size(); ++i) {
                    if (EqualsCI(skel.sequences[i].name, name)) return static_cast<int32_t>(i);
                }
                return -1;
            };
            if (EqualsCI(ev.input, "SetAnimation")) {
                const int32_t targetSeq = findSeq(ev.parameter);
                if (targetSeq >= 0) {
                    StartSequenceOnEntity(handle, *ac, targetSeq, true, ev.activatorId);
                }
            } else if (EqualsCI(ev.input, "SetAnimationNoReset")) {
                const int32_t targetSeq = findSeq(ev.parameter);
                if (targetSeq >= 0 && targetSeq != ac->seq) {
                    StartSequenceOnEntity(handle, *ac, targetSeq, false, ev.activatorId);
                }
            } else if (EqualsCI(ev.input, "SetDefaultAnimation")) {
                const int32_t targetSeq = findSeq(ev.parameter);
                if (targetSeq >= 0) {
                    ac->defaultSeq = targetSeq;
                }
            } else if (EqualsCI(ev.input, "SetPlaybackRate")) {
                if (auto rate = ParseFloat(ev.parameter); rate && std::isfinite(*rate)) {
                    ac->playbackRate = std::clamp(*rate, -10.0f, 10.0f);
                }
            } else if (EqualsCI(ev.input, "SetPoseParameter")) {
                const size_t sp = ev.parameter.find(' ');
                if (sp != std::string::npos) {
                    const std::string_view pName(ev.parameter.data(), sp);
                    const std::string_view pVal(ev.parameter.data() + sp + 1, ev.parameter.size() - sp - 1);
                    if (auto v = ParseFloat(pVal); v && std::isfinite(*v)) {
                        for (size_t p = 0; p < skel.poseParams.size() && p < kMaxAnimPoseParams; ++p) {
                            if (EqualsCI(skel.poseParams[p].name, pName)) {
                                const float lo = std::min(skel.poseParams[p].start, skel.poseParams[p].end);
                                const float hi = std::max(skel.poseParams[p].start, skel.poseParams[p].end);
                                ac->poseParams[p] = std::clamp(*v, lo, hi);
                                break;
                            }
                        }
                    }
                }
            }
        }
        break;

    case SimEntityKind::NpcTemplateMaker:
        if (auto* mk = m_registry.try_get<NpcMakerComponent>(handle)) {
            if (EqualsCI(ev.input, "Spawn")) {
                SpawnNpcFromMaker(handle, false, ev.activatorId);
            } else if (EqualsCI(ev.input, "ForceSpawn") || EqualsCI(ev.input, "ForceSpawnAtEntityOrigin")) {
                SpawnNpcFromMaker(handle, true, ev.activatorId);
            } else if (EqualsCI(ev.input, "SetMaxChildren")) {
                if (auto v = ParseInt(ev.parameter)) {
                    mk->maxNpcCount = *v;
                    mk->infiniteChildren = (*v <= 0);
                }
            } else if (EqualsCI(ev.input, "SetMaxLiveChildren")) {
                if (auto v = ParseInt(ev.parameter)) {
                    mk->maxLiveChildren = std::max(0, *v);
                }
            } else if (EqualsCI(ev.input, "SetSpawnFrequency")) {
                if (auto v = ParseFloat(ev.parameter)) {
                    mk->spawnFrequency = std::max(0.0f, *v);
                }
            }
        }
        break;

    case SimEntityKind::InfoNodeHint:
        if (auto* hn = m_registry.try_get<HintNodeComponent>(handle)) {
            if (EqualsCI(ev.input, "EnableHint")) {
                hn->disabled = false;
            } else if (EqualsCI(ev.input, "DisableHint")) {
                hn->disabled = true;
            }
        }
        break;

    case SimEntityKind::AiGoalActBusy:
        if (auto* ab = m_registry.try_get<AiGoalActBusyComponent>(handle)) {
            if (EqualsCI(ev.input, "Activate")) {
                ab->active = true;
            } else if (EqualsCI(ev.input, "Deactivate")) {
                ab->active = false;
            } else if (EqualsCI(ev.input, "ForceThisNPCToActBusy")) {
                // In Source Engine, ForceThisNPCToActBusy targets !activator and its parameter is the optional hint name.
                const entt::entity actH = FindEntity(ev.activatorId);
                if (actH != entt::null && m_registry.valid(actH)) {
                    const auto* cNpc = m_registry.try_get<NpcComponent>(actH);
                    const auto* cVis = m_registry.try_get<ecs::Visibility>(actH);
                    if (cNpc && !cNpc->isTemplate && cVis && cVis->alive) {
                        StartActBusyForNpc(handle, actH, ev.parameter);
                    }
                }
            } else if (EqualsCI(ev.input, "ForceNPCToActBusy")) {
                entt::entity npcH = entt::null;
                std::string_view hintParam;
                if (!ev.parameter.empty()) {
                    const size_t sp = ev.parameter.find(' ');
                    const std::string_view firstTok = (sp == std::string::npos)
                        ? std::string_view(ev.parameter)
                        : std::string_view(ev.parameter).substr(0, sp);
                    if (sp != std::string::npos) {
                        hintParam = std::string_view(ev.parameter).substr(sp + 1u);
                    }
                    const auto it = m_targetIndex.find(ToLowerAscii(firstTok));
                    if (it != m_targetIndex.end()) {
                        for (entt::entity cand : it->second) {
                            if (!m_registry.valid(cand)) continue;
                            const auto* cNpc = m_registry.try_get<NpcComponent>(cand);
                            const auto* cVis = m_registry.try_get<ecs::Visibility>(cand);
                            if (cNpc && !cNpc->isTemplate && cVis && cVis->alive) {
                                npcH = cand;
                                break;
                            }
                        }
                    }
                }
                if (npcH == entt::null) {
                    const entt::entity actH = FindEntity(ev.activatorId);
                    if (actH != entt::null && m_registry.valid(actH) && m_registry.any_of<NpcComponent>(actH)) {
                        npcH = actH;
                    }
                }
                if (npcH != entt::null) {
                    StartActBusyForNpc(handle, npcH, hintParam);
                }
            } else if (EqualsCI(ev.input, "ForceThisNPCToLeave")) {
                entt::entity npcH = entt::null;
                if (!ev.parameter.empty()) {
                    const auto it = m_targetIndex.find(ToLowerAscii(ev.parameter));
                    if (it != m_targetIndex.end()) {
                        for (entt::entity cand : it->second) {
                            if (!m_registry.valid(cand)) continue;
                            const auto* cNpc = m_registry.try_get<NpcComponent>(cand);
                            const auto* cVis = m_registry.try_get<ecs::Visibility>(cand);
                            if (cNpc && !cNpc->isTemplate && cVis && cVis->alive) {
                                npcH = cand;
                                break;
                            }
                        }
                    }
                }
                if (npcH == entt::null) {
                    const entt::entity actH = FindEntity(ev.activatorId);
                    if (actH != entt::null && m_registry.valid(actH) && m_registry.any_of<NpcComponent>(actH)) {
                        npcH = actH;
                    }
                }
                if (npcH != entt::null) {
                    StartActBusyLeaveForNpc(handle, npcH);
                }
            }
        }
        break;

    case SimEntityKind::ScriptedSequence:
        if (EqualsCI(ev.input, "BeginSequence")) {
            StartScriptedSequence(handle, false, ev.activatorId);
        } else if (EqualsCI(ev.input, "MoveToPosition")) {
            StartScriptedSequence(handle, true, ev.activatorId);
        } else if (EqualsCI(ev.input, "CancelSequence")) {
            CancelScriptedSequence(handle);
        }
        break;

    case SimEntityKind::AiScriptedSchedule:
        if (EqualsCI(ev.input, "StartSchedule")) {
            StartScriptedSchedule(handle, ev.activatorId);
        }
        break;

    default:
        break;
    }
}

void SimWorld::UpdateCameraSnapshot() {
    m_camera.prevOrigin = m_camera.currOrigin;
    m_camera.prevAngles = m_camera.currAngles;
    m_camera.prevFov43 = m_camera.currFov43;

    if (m_activeCam != entt::null && m_registry.valid(m_activeCam)) {
        const auto& wt = m_registry.get<ecs::WorldTransform>(m_activeCam);
        const auto& cc = m_registry.get<CameraControlComponent>(m_activeCam);
        m_camera.active = true;
        m_camera.currOrigin = wt.pos;
        m_camera.currAngles = wt.angles;
        if (!cc.targetName.empty()) {
            const entt::entity tH = FindFirstHandleByTarget(cc.targetName);
            if (tH != entt::null && m_registry.valid(tH)) {
                m_camera.currAngles = DirectionToQAngle(m_registry.get<ecs::WorldTransform>(tH).pos - wt.pos);
            }
        }
        m_camera.currFov43 = cc.fov43;
    } else {
        m_camera.active = false;
        m_camera.currFov43 = m_defaultFov43;
    }

    if (m_activeZoom != entt::null && m_registry.valid(m_activeZoom)) {
        m_camera.currFov43 = m_registry.get<ZoomControlComponent>(m_activeZoom).fov43;
    }
}

void SimWorld::UpdateFogSnapshot() {
    if (m_activeFog != entt::null && m_registry.valid(m_activeFog)) {
        const auto& f = m_registry.get<FogControllerComponent>(m_activeFog);
        m_fog = FogSnapshot{
            true, f.enabled, f.blend, f.radial,
            f.color, f.color2, f.dir,
            f.start, f.end, f.maxDensity, f.farZ
        };
    }
}

void SimWorld::UpdateTonemapSnapshot() {
    if (m_activeTonemap != entt::null && m_registry.valid(m_activeTonemap)) {
        const auto& t = m_registry.get<TonemapControllerComponent>(m_activeTonemap);
        m_tonemap = TonemapSnapshot{
            true, t.autoExposureMin, t.autoExposureMax, t.tonemapRate, t.bloomScale
        };
    }
}

void SimWorld::DrainReadyEvents(uint32_t& ioProcessed) {
    while (m_ioQueue.HasReady(m_simTime) && ioProcessed < kMaxEventsPerTick) {
        SimIoEvent ev = m_ioQueue.PopReady();
        ioProcessed += 1u;

        if (EqualsCI(ev.target, "!self") || EqualsCI(ev.target, "!caller")) {
            ApplyInput(FindEntity(ev.callerId), ev);
            continue;
        }
        if (EqualsCI(ev.target, "!activator")) {
            ApplyInput(FindEntity(ev.activatorId), ev);
            continue;
        }

        if (!ev.target.empty() && ev.target.back() == '*') {
            std::vector<entt::entity> matches;
            auto view = m_registry.view<const ecs::NameTag, const ecs::Visibility>();
            for (auto [h, tag, vis] : view.each()) {
                if (vis.alive && TargetNameMatches(ev.target, tag.targetName)) {
                    matches.push_back(h);
                }
            }
            for (entt::entity h : matches) {
                if (m_registry.valid(h) && m_registry.get<ecs::Visibility>(h).alive) {
                    ApplyInput(h, ev);
                }
            }
        } else {
            const auto it = m_targetIndex.find(ToLowerAscii(ev.target));
            if (it != m_targetIndex.end()) {
                const std::vector<entt::entity> targets = it->second;
                for (entt::entity h : targets) {
                    if (m_registry.valid(h) && m_registry.get<ecs::Visibility>(h).alive) {
                        ApplyInput(h, ev);
                    }
                }
            }
        }
    }
}

void SimWorld::RunTimerSystem() {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, LogicTimerComponent, EntityIoComponent>();
    for (auto [h, id, vis, tm, io] : view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        if (m_simTime + 1e-6 >= tm.nextFireAt) {
            m_ioQueue.FireOutputList(m_simTime, id.value, id.value, io.outputs, "OnTimer");
            const float interval = tm.useRandom
                ? (tm.lower + (tm.upper - tm.lower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                : tm.refire;
            tm.nextFireAt = m_simTime + std::max(0.05f, interval);
        }
    }
}

void SimWorld::RunDoorSystem(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, DoorComponent, ecs::LocalTransform, EntityIoComponent>();
    for (auto [h, id, vis, dc, lt, io] : view.each()) {
        if (!vis.alive) continue;
        if (dc.autoCloseAt >= 0.0 && m_simTime >= dc.autoCloseAt) {
            dc.target = 0.0f;
            dc.autoCloseAt = -1.0;
        }
        const float travel = dc.isRotating ? std::abs(dc.rotDistanceDeg) : glm::length(dc.openPos - dc.closedPos);
        if (travel <= 1e-3f || std::abs(dc.progress - dc.target) <= 1e-5f) continue;

        const float step = (dc.speed * fdt) / travel;
        if (dc.progress < dc.target) {
            dc.progress = std::min(dc.target, dc.progress + step);
            if (dc.progress >= 1.0f - 1e-5f) {
                m_ioQueue.FireOutputList(m_simTime, id.value, id.value, io.outputs, "OnFullyOpen");
                if (dc.wait > 0.0f) dc.autoCloseAt = m_simTime + dc.wait;
            }
        } else {
            dc.progress = std::max(dc.target, dc.progress - step);
            if (dc.progress <= 1e-5f) {
                m_ioQueue.FireOutputList(m_simTime, id.value, id.value, io.outputs, "OnFullyClosed");
            }
        }
        if (dc.isRotating) {
            const float angleRad = glm::radians(dc.rotDistanceDeg * dc.progress);
            lt.localQuat = glm::normalize(dc.closedRot * glm::angleAxis(angleRad, dc.rotAxisLocal));
            lt.angles = QuatToQAngle(lt.localQuat);
        } else {
            lt.origin = glm::mix(dc.closedPos, dc.openPos, dc.progress);
        }
    }
}

void SimWorld::RunRotatingSystem(float fdt) {
    auto view = m_registry.view<const ecs::Visibility, const RotatingComponent, ecs::LocalTransform>();
    for (auto [h, vis, rc, lt] : view.each()) {
        if (!vis.alive || !rc.active || std::abs(rc.speed) <= 1e-4f) continue;
        const float deltaRad = glm::radians(rc.speed * fdt);
        lt.localQuat = glm::normalize(lt.localQuat * glm::angleAxis(deltaRad, rc.axisLocal));
        lt.angles = QuatToQAngle(lt.localQuat);
    }
}

void SimWorld::RunTrackTrainSystem(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, TrackTrainComponent, ecs::LocalTransform>();
    for (auto [h, id, vis, tc, lt] : view.each()) {
        if (!vis.alive || std::abs(tc.speed) <= 1e-4f) continue;
        float rem = std::abs(tc.speed) * fdt;
        for (uint32_t hops = 0; hops < 4u && rem > 1e-4f; ++hops) {
            const bool forward = (tc.speed >= 0.0f);
            entt::entity goalH = entt::null;
            if (forward) {
                goalH = tc.nextTrack;
            } else if (tc.currentTrack != entt::null && m_registry.valid(tc.currentTrack)) {
                if (const auto* pt = m_registry.try_get<PathTrackComponent>(tc.currentTrack)) {
                    goalH = pt->prevTrack;
                }
            }
            if (goalH == entt::null || !m_registry.valid(goalH)) {
                tc.speed = 0.0f;
                break;
            }
            const auto& nodeLt = m_registry.get<ecs::LocalTransform>(goalH);
            const glm::vec3 goal = nodeLt.origin + glm::vec3(0.0f, 0.0f, tc.height);
            const glm::vec3 delta = goal - lt.origin;
            const float dist = glm::length(delta);
            if (dist <= rem) {
                lt.origin = goal;
                rem -= dist;
                if (tc.orientationType != 0 && dist > 1e-3f) {
                    lt.angles = DirectionToQAngle(forward ? (delta / dist) : (-delta / dist));
                }
                tc.currentTrack = goalH;
                const uint32_t nodeExtId = m_registry.get<ecs::EntityId>(goalH).value;
                auto* nodeIo = m_registry.try_get<EntityIoComponent>(goalH);
                if (nodeIo) {
                    m_ioQueue.FireOutputList(m_simTime, id.value, nodeExtId, nodeIo->outputs, "OnPass");
                }
                if (auto spd = FindProp(nodeIo, "speed").and_then(ParseFloat); spd && *spd > 0.0f) {
                    tc.speed = (tc.speed >= 0.0f ? 1.0f : -1.0f) * (*spd);
                }
                if (auto nextName = FindProp(nodeIo, "target"); nextName && !nextName->empty()) {
                    tc.nextTrack = FindFirstHandleByTarget(*nextName);
                } else {
                    tc.nextTrack = entt::null;
                    if (forward) {
                        tc.speed = 0.0f;
                        break;
                    }
                }
                const auto* nodePt = m_registry.try_get<PathTrackComponent>(goalH);
                if (!forward && (!nodePt || nodePt->prevTrack == entt::null)) {
                    tc.speed = 0.0f;
                    break;
                }
            } else {
                const glm::vec3 dir = delta / dist;
                lt.origin += dir * rem;
                if (tc.orientationType != 0) {
                    lt.angles = DirectionToQAngle(forward ? dir : -dir);
                }
                rem = 0.0f;
            }
        }
    }
}

void SimWorld::RunFogLerpSystem() {
    auto view = m_registry.view<const ecs::Visibility, FogControllerComponent>();
    for (auto [h, vis, fc] : view.each()) {
        if (!vis.alive || fc.lerpStartTime < 0.0 || fc.lerpDuration <= 1e-4f) continue;
        const float t = std::clamp(static_cast<float>((m_simTime - fc.lerpStartTime) / fc.lerpDuration), 0.0f, 1.0f);
        fc.start = glm::mix(fc.fromStartDist, fc.lerpStartDist, t);
        fc.end = glm::mix(fc.fromEndDist, fc.lerpEndDist, t);
        fc.maxDensity = glm::mix(fc.fromMaxDensity, fc.lerpMaxDensity, t);
        fc.color = glm::mix(fc.fromColor, fc.lerpColor, t);
        fc.color2 = glm::mix(fc.fromColor2, fc.lerpColor2, t);
        if (t >= 1.0f) fc.lerpStartTime = -1.0;
    }
}

void SimWorld::SetSkeletonData(
    std::span<const formats::ParsedSkeleton> skeletons,
    std::span<const EntitySkeletonBinding> bindings) {

    m_skeletons.clear();
    m_skeletons.reserve(skeletons.size());
    for (const auto& src : skeletons) {
        SimSkeletonMeta meta{};
        meta.sequences.reserve(src.sequences.size());
        for (size_t s = 0; s < src.sequences.size(); ++s) {
            SimSequenceMeta sm{};
            sm.name = src.sequences[s].name;
            sm.duration = src.SequenceDuration(static_cast<int32_t>(s));
            sm.fadeInTime = src.sequences[s].fadeInTime;
            sm.looping = src.SequenceIsLooping(static_cast<int32_t>(s));
            meta.sequences.push_back(std::move(sm));
        }
        meta.poseParams.reserve(src.poseParams.size());
        for (const auto& pp : src.poseParams) {
            SimPoseParamMeta pm{};
            pm.name = pp.name;
            pm.start = pp.start;
            pm.end = pp.end;
            meta.poseParams.push_back(std::move(pm));
        }
        m_skeletons.push_back(std::move(meta));
    }

    for (const auto& b : bindings) {
        if (b.skeletonIndex >= m_skeletons.size()) continue;
        const entt::entity h = FindEntity(b.entityId);
        if (h == entt::null) continue;
        const auto& skel = m_skeletons[b.skeletonIndex];

        AnimComponent ac{};
        ac.skeletonIndex = b.skeletonIndex;
        const int32_t seqCount = static_cast<int32_t>(skel.sequences.size());
        ac.defaultSeq = (seqCount > 0 && b.initialSequence >= 0 && b.initialSequence < seqCount)
            ? b.initialSequence
            : 0;
        ac.seq = ac.defaultSeq;
        ac.prevSeq = -1;
        ac.holdAnimation = b.holdAnimation;
        ac.randomAnimation = b.randomAnimation;
        ac.playbackRate = std::isfinite(b.playbackRate) ? b.playbackRate : 1.0f;
        ac.poseParamCount = static_cast<uint8_t>(std::min<size_t>(skel.poseParams.size(), kMaxAnimPoseParams));
        for (uint8_t p = 0; p < ac.poseParamCount; ++p) {
            const float lo = std::min(skel.poseParams[p].start, skel.poseParams[p].end);
            const float hi = std::max(skel.poseParams[p].start, skel.poseParams[p].end);
            ac.poseParams[p] = std::clamp(0.0f, lo, hi);
            ac.prevPoseParams[p] = ac.poseParams[p];
        }

        if (const auto* io = m_registry.try_get<EntityIoComponent>(h)) {
            if (auto minT = FindProp(io, "MinAnimTime")) {
                if (auto v = ParseFloat(*minT); v && *v > 0.0f) ac.minAnimTime = *v;
            }
            if (auto maxT = FindProp(io, "MaxAnimTime")) {
                if (auto v = ParseFloat(*maxT); v && *v >= ac.minAnimTime) ac.maxAnimTime = *v;
            }
        }
        if (ac.randomAnimation && seqCount > 1) {
            const float span = std::max(0.0f, ac.maxAnimTime - ac.minAnimTime);
            ac.nextRandomTime = m_simTime + ac.minAnimTime + span * (static_cast<float>(NextRandom()) / 4294967296.0f);
        }

        m_registry.emplace_or_replace<AnimComponent>(h, ac);
        if (auto* npc = m_registry.try_get<NpcComponent>(h)) {
            ResolveNpcSequences(h, *npc, ac);
        }
    }
}

void SimWorld::StartSequenceOnEntity(
    entt::entity handle,
    AnimComponent& ac,
    int32_t newSeq,
    bool resetCycle,
    uint32_t activatorId) {

    if (ac.skeletonIndex >= m_skeletons.size()) return;
    const auto& skel = m_skeletons[ac.skeletonIndex];
    if (newSeq < 0 || static_cast<size_t>(newSeq) >= skel.sequences.size()) return;

    const float fadeIn = skel.sequences[static_cast<size_t>(newSeq)].fadeInTime;
    if (newSeq != ac.seq && fadeIn > 1e-3f) {
        ac.prevSeq = ac.seq;
        ac.prevSeqCycle = ac.cycle;
        ac.prevSeqPrevCycle = ac.cycle;
        ac.blendWeight = 0.0f;
        ac.prevBlendWeight = 0.0f;
        ac.blendRate = 1.0f / fadeIn;
    } else {
        ac.prevSeq = -1;
        ac.blendWeight = 1.0f;
        ac.prevBlendWeight = 1.0f;
    }

    ac.seq = newSeq;
    if (resetCycle) {
        ac.cycle = 0.0f;
        ac.prevCycle = 0.0f;
    }
    ac.finished = false;

    if (auto* io = m_registry.try_get<EntityIoComponent>(handle)) {
        const uint32_t entId = m_registry.get<ecs::EntityId>(handle).value;
        m_ioQueue.FireOutputList(m_simTime, activatorId, entId, io->outputs, "OnAnimationBegun");
    }
}

void SimWorld::RunAnimSystem(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, AnimComponent>();
    for (auto [h, id, vis, ac] : view.each()) {
        if (!vis.alive || ac.skeletonIndex >= m_skeletons.size()) continue;
        const auto& skel = m_skeletons[ac.skeletonIndex];
        if (skel.sequences.empty()) continue;

        if (ac.seq < 0 || static_cast<size_t>(ac.seq) >= skel.sequences.size()) {
            ac.seq = 0;
        }
        const auto& seqMeta = skel.sequences[static_cast<size_t>(ac.seq)];

        // Advance current sequence cycle
        if (seqMeta.duration > 1e-4f && std::abs(ac.playbackRate) > 1e-5f) {
            const float deltaCycle = (ac.playbackRate * fdt) / seqMeta.duration;
            ac.cycle += deltaCycle;
            if (seqMeta.looping) {
                ac.cycle = std::fmod(ac.cycle, 1.0f);
                if (ac.cycle < 0.0f) ac.cycle += 1.0f;
            } else {
                if (ac.cycle >= 1.0f) {
                    ac.cycle = 1.0f;
                    if (!ac.finished) {
                        ac.finished = true;
                        if (auto* io = m_registry.try_get<EntityIoComponent>(h)) {
                            m_ioQueue.FireOutputList(m_simTime, id.value, id.value, io->outputs, "OnAnimationDone");
                        }
                        if (!ac.holdAnimation && ac.seq != ac.defaultSeq &&
                            ac.defaultSeq >= 0 && static_cast<size_t>(ac.defaultSeq) < skel.sequences.size()) {
                            StartSequenceOnEntity(h, ac, ac.defaultSeq, true, id.value);
                        }
                    }
                } else if (ac.cycle < 0.0f) {
                    ac.cycle = 0.0f;
                }
            }
        }

        // Advance crossfade blend & previous sequence cycle
        if (ac.prevSeq >= 0 && static_cast<size_t>(ac.prevSeq) < skel.sequences.size()) {
            const auto& prevMeta = skel.sequences[static_cast<size_t>(ac.prevSeq)];
            if (prevMeta.duration > 1e-4f && prevMeta.looping) {
                ac.prevSeqCycle = std::fmod(ac.prevSeqCycle + (ac.playbackRate * fdt) / prevMeta.duration, 1.0f);
                if (ac.prevSeqCycle < 0.0f) ac.prevSeqCycle += 1.0f;
            }
            ac.blendWeight = std::min(1.0f, ac.blendWeight + ac.blendRate * fdt);
            if (ac.blendWeight >= 0.9999f) {
                ac.blendWeight = 1.0f;
                ac.prevSeq = -1;
            }
        }

        // RandomAnimation periodic switching
        if (ac.randomAnimation && skel.sequences.size() > 1u && m_simTime >= ac.nextRandomTime) {
            const int32_t nextSeq = static_cast<int32_t>(NextRandom() % skel.sequences.size());
            StartSequenceOnEntity(h, ac, nextSeq, true, id.value);
            const float span = std::max(0.0f, ac.maxAnimTime - ac.minAnimTime);
            ac.nextRandomTime = m_simTime + ac.minAnimTime + span * (static_cast<float>(NextRandom()) / 4294967296.0f);
        }
    }
}

void SimWorld::Step(double dt) {
    if (dt <= 0.0) return;

    m_prevSimTime = m_simTime;
    m_simTime += dt;
    m_tickIndex += 1u;

    // 1. Save previous world transforms & light intensities for smooth Render-thread interpolation
    {
        auto wtView = m_registry.view<ecs::WorldTransform>();
        for (auto [handle, wt] : wtView.each()) {
            wt.prevPos = wt.pos;
            wt.prevRot = wt.rot;
        }
        auto lView = m_registry.view<const ecs::LightComponent, ecs::LightStyle>();
        for (auto [handle, lc, ls] : lView.each()) {
            ls.prevEffectiveIntensity = lc.on ? (lc.intensity * ls.currentMultiplier) : 0.0f;
        }
        auto aView = m_registry.view<AnimComponent>();
        for (auto [handle, ac] : aView.each()) {
            ac.prevCycle = ac.cycle;
            ac.prevSeqPrevCycle = ac.prevSeqCycle;
            ac.prevBlendWeight = ac.blendWeight;
            ac.prevPoseParams = ac.poseParams;
        }
    }

    // 2. Drain ready Entity I/O events
    uint32_t processed = 0;
    DrainReadyEvents(processed);

    // 3. Execute EnTT simulation systems in deterministic order
    const float fdt = static_cast<float>(dt);
    RunStressMotionSystem(dt);
    RunTimerSystem();
    RunDoorSystem(fdt);
    RunRotatingSystem(fdt);
    RunTrackTrainSystem(fdt);
    RunFogLerpSystem();
    RunNpcMakerSystem();
    RunActBusySystem();
    RunScriptedSequenceSystem();
    RunNpcNavigationSystem(fdt);
    RunAnimSystem(fdt);

    // 3b. Drain 0-delay outputs queued by timers/doors/tracks on this same tick
    DrainReadyEvents(processed);

    // 4. Resolve parent->child hierarchy, lightstyles, and snapshots directly from SimRegistry
    ResolveHierarchy();
    RunLightStyleSystem();
    UpdateCameraSnapshot();
    UpdateFogSnapshot();
    UpdateTonemapSnapshot();
}

void SimWorld::WriteSnapshot(SimSnapshot& outSnapshot) const {
    outSnapshot.prevSimTime = m_prevSimTime;
    outSnapshot.simTime = m_simTime;
    outSnapshot.tickIndex = m_tickIndex;
    outSnapshot.camera = m_camera;
    outSnapshot.fog = m_fog;
    outSnapshot.tonemap = m_tonemap;

    outSnapshot.transforms.clear();
    auto trView = m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const RenderTrackedTag>();
    for (auto [h, id, wt, vis] : trView.each()) {
        EntityRenderTransform dst{};
        dst.entityId = id.value;
        if (const auto* npc = m_registry.try_get<NpcComponent>(h)) {
            dst.templateEntityId = npc->templateEntityId;
        }
        dst.prevPos = wt.prevPos;
        dst.currPos = wt.pos;
        dst.prevRot = wt.prevRot;
        dst.currRot = wt.rot;
        dst.visible = vis.alive && vis.visible;
        dst.bodyGroup = vis.bodyGroup;
        outSnapshot.transforms.push_back(dst);
    }

    outSnapshot.sprites.clear();
    auto spView = m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const SpriteComponent>();
    for (auto [h, id, wt, vis, sp] : spView.each()) {
        SpriteSnapshot dst{};
        dst.entityId = id.value;
        dst.prevPos = wt.prevPos;
        dst.currPos = wt.pos;
        dst.color = sp.color;
        dst.alpha = sp.alpha;
        dst.scale = sp.scale;
        dst.visible = vis.alive && vis.visible && sp.renderMode != 10 && sp.alpha > 0.0f && sp.scale > 0.0f;
        dst.renderMode = sp.renderMode;
        outSnapshot.sprites.push_back(dst);
    }

    outSnapshot.lights.clear();
    auto lightView = m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::LightComponent, const ecs::LightStyle>();
    for (auto [handle, id, wt, lc, ls] : lightView.each()) {
        if (const auto* vis = m_registry.try_get<ecs::Visibility>(handle); vis && !vis->alive) {
            continue;
        }
        LightSnapshot dst{};
        dst.entityId = id.value;
        dst.kind = static_cast<uint8_t>(lc.kind);
        dst.flags = lc.on ? (lc.flags | ecs::kLightFlagEnabled) : (lc.flags & ~ecs::kLightFlagEnabled);
        dst.prevPos = wt.prevPos;
        dst.currPos = wt.pos;
        const glm::vec3 prevFwd = wt.prevRot * glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 currFwd = wt.rot * glm::vec3(1.0f, 0.0f, 0.0f);
        dst.prevDir = (glm::length(prevFwd) > 1e-4f) ? glm::normalize(prevFwd) : glm::vec3(0.0f, 0.0f, -1.0f);
        dst.currDir = (glm::length(currFwd) > 1e-4f) ? glm::normalize(currFwd) : glm::vec3(0.0f, 0.0f, -1.0f);
        dst.linearColor = lc.linearColor;
        const float effIntensity = lc.on ? (lc.intensity * ls.currentMultiplier) : 0.0f;
        dst.prevIntensity = ls.prevEffectiveIntensity;
        dst.currIntensity = effIntensity;
        dst.radius = lc.radius;
        dst.constantAttn = lc.constantAttn;
        dst.linearAttn = lc.linearAttn;
        dst.quadraticAttn = lc.quadraticAttn;
        dst.stopDot = lc.stopDot;
        dst.stopDot2 = lc.stopDot2;
        dst.spotExponent = lc.spotExponent;
        outSnapshot.lights.push_back(dst);
    }

    outSnapshot.anims.clear();
    auto animView = m_registry.view<const ecs::EntityId, const ecs::Visibility, const AnimComponent>();
    for (auto [handle, id, vis, ac] : animView.each()) {
        if (!vis.alive || ac.skeletonIndex >= m_skeletons.size()) continue;
        const auto& skel = m_skeletons[ac.skeletonIndex];
        AnimSnapshot dst{};
        dst.entityId = id.value;
        dst.skeletonIndex = ac.skeletonIndex;
        dst.seq = ac.seq;
        dst.prevSeq = ac.prevSeq;
        dst.prevCycle = ac.prevCycle;
        dst.currCycle = ac.cycle;
        dst.prevSeqPrevCycle = ac.prevSeqPrevCycle;
        dst.prevSeqCurrCycle = ac.prevSeqCycle;
        dst.prevBlendWeight = ac.prevBlendWeight;
        dst.currBlendWeight = ac.blendWeight;
        dst.prevPoseParams = ac.prevPoseParams;
        dst.currPoseParams = ac.poseParams;
        dst.poseParamCount = ac.poseParamCount;
        dst.looping = (ac.seq >= 0 && static_cast<size_t>(ac.seq) < skel.sequences.size())
            ? skel.sequences[static_cast<size_t>(ac.seq)].looping
            : false;
        dst.prevSeqLooping = (ac.prevSeq >= 0 && static_cast<size_t>(ac.prevSeq) < skel.sequences.size())
            ? skel.sequences[static_cast<size_t>(ac.prevSeq)].looping
            : false;
        outSnapshot.anims.push_back(dst);
    }
}

void SimWorld::RunLightStyleSystem() {
    auto view = m_registry.view<const ecs::LightComponent, ecs::LightStyle>();
    for (auto [handle, lc, ls] : view.each()) {
        if (const auto* orbit = m_registry.try_get<ecs::StressOrbitComponent>(handle); orbit && orbit->flicker) {
            const float wave = 0.65f + 0.35f * std::sin(static_cast<float>(m_simTime) * 6.5f + orbit->phase * 3.0f);
            ls.currentMultiplier = wave;
            continue;
        }
        ls.currentMultiplier = ecs::EvaluateLightStyle(ls.styleIndex, ls.customPattern, m_simTime);
        (void)lc;
    }
}

void SimWorld::RunStressMotionSystem(double dt) {
    (void)dt;
    auto view = m_registry.view<ecs::LocalTransform, ecs::WorldTransform, const ecs::StressOrbitComponent>();
    for (auto [handle, lt, wt, orbit] : view.each()) {
        const float angle = orbit.phase + static_cast<float>(m_simTime) * orbit.angularSpeed;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const glm::vec3 newPos = orbit.center + glm::vec3(
            c * orbit.orbitRadius,
            s * orbit.orbitRadius,
            std::sin(angle * 2.1f + orbit.phase) * orbit.verticalAmp);
        lt.origin = newPos;
        wt.pos = newPos;
        const glm::vec3 tangent(-s, c, -0.25f);
        const glm::quat q = QAngleToQuat(DirectionToQAngle(tangent));
        lt.localQuat = q;
        lt.useLocalQuat = true;
        wt.rot = q;
    }
}

void SimWorld::SpawnStressLights(uint32_t count, const glm::vec3& center) {
    const uint32_t clamped = std::min<uint32_t>(count, 1024u);
    for (uint32_t i = 0; i < clamped; ++i) {
        const float fi = static_cast<float>(i);
        const float ring = static_cast<float>(i % 8u);
        const float phase = fi * 0.6180339887f * 6.2831853f;
        const float radius = 90.0f + ring * 85.0f;
        const float height = 16.0f + static_cast<float>((i / 8u) % 5u) * 32.0f;

        const float h = std::fmod(fi * 0.6180339887f, 1.0f) * 6.0f;
        const float f = h - std::floor(h);
        glm::vec3 col(1.0f);
        const int seg = static_cast<int>(h) % 6;
        if (seg == 0) col = { 1.0f, f, 0.15f };
        else if (seg == 1) col = { 1.0f - f, 1.0f, 0.15f };
        else if (seg == 2) col = { 0.15f, 1.0f, f };
        else if (seg == 3) col = { 0.15f, 1.0f - f, 1.0f };
        else if (seg == 4) col = { f, 0.15f, 1.0f };
        else col = { 1.0f, 0.15f, 1.0f - f };

        const entt::entity e = m_registry.create();
        const uint32_t id = m_nextStressEntityId++;
        m_registry.emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, height);
        orbit.orbitRadius = radius;
        orbit.angularSpeed = ((i & 1u) ? 0.45f : -0.35f) + 0.08f * ring;
        orbit.verticalAmp = 18.0f + 6.0f * (ring * 0.5f);
        orbit.phase = phase;
        orbit.baseIntensity = 2.0f;
        orbit.flicker = (i % 4u) == 0u;
        m_registry.emplace<ecs::StressOrbitComponent>(e, orbit);

        const glm::vec3 initPos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 initTangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat initRot = QAngleToQuat(DirectionToQAngle(initTangent));
        m_registry.emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ initPos, glm::vec3(0.0f), initRot, true });
        m_registry.emplace<ecs::WorldTransform>(e, ecs::WorldTransform{ initPos, glm::vec3(0.0f), initPos, initRot, initRot, glm::mat4(1.0f) });
        m_registry.emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, false, 0u });
        m_registry.emplace<HierarchyVisit>(e);

        ecs::LightComponent lc{};
        lc.kind = (i % 5u == 0u) ? ecs::LightKind::Spot : ecs::LightKind::Point;
        lc.linearColor = glm::pow(col, glm::vec3(2.2f));
        lc.intensity = (lc.kind == ecs::LightKind::Spot) ? 2.5f : 1.5f;
        lc.radius = 220.0f;
        lc.constantAttn = 1.0f;
        lc.linearAttn = 0.01f;
        lc.quadraticAttn = 0.0002f;
        lc.stopDot = std::cos(glm::radians(22.0f));
        lc.stopDot2 = std::cos(glm::radians(38.0f));
        lc.spotExponent = 2.0f;
        lc.flags = ecs::kLightFlagEnabled | ecs::kLightFlagDynamic;
        lc.on = true;
        m_registry.emplace<ecs::LightComponent>(e, lc);
        m_registry.emplace<ecs::LightStyle>(e, ecs::LightStyle{ 0, {}, 1.0f, lc.intensity });
        m_entityHandles[id] = e;
    }
}

void SimWorld::SpawnStressEntities(uint32_t count, const glm::vec3& center) {
    const uint32_t clamped = std::min<uint32_t>(count, 4096u);
    for (uint32_t i = 0; i < clamped; ++i) {
        const float fi = static_cast<float>(i);
        const float phase = fi * 0.37f;
        const float radius = 64.0f + static_cast<float>(i % 16u) * 32.0f;
        const entt::entity e = m_registry.create();
        const uint32_t id = m_nextStressEntityId++;
        m_registry.emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, static_cast<float>(i % 6u) * 20.0f);
        orbit.orbitRadius = radius;
        orbit.angularSpeed = 0.5f + 0.05f * static_cast<float>(i % 7u);
        orbit.verticalAmp = 12.0f;
        orbit.phase = phase;
        m_registry.emplace<ecs::StressOrbitComponent>(e, orbit);
        const glm::vec3 initPos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 initTangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat initRot = QAngleToQuat(DirectionToQAngle(initTangent));
        m_registry.emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ initPos, glm::vec3(0.0f), initRot, true });
        m_registry.emplace<ecs::WorldTransform>(e, ecs::WorldTransform{ initPos, glm::vec3(0.0f), initPos, initRot, initRot, glm::mat4(1.0f) });
        m_registry.emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, true, 0u });
        m_registry.emplace<RenderTrackedTag>(e);
        m_registry.emplace<HierarchyVisit>(e);
        m_entityHandles[id] = e;
    }
}

} // namespace slw::sim
