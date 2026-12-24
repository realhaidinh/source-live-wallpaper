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

std::optional<std::string_view> FindProp(const SimEntityState& ent, std::string_view key) noexcept {
    for (const auto& p : ent.properties) {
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
    // Matches math::QAngleToBasis: Rz(yaw) * Ry(pitch) * Rx(roll)
    // m[0] = forward = (cp*cy, cp*sy, -sp)
    // m[1] = left    = (sr*sp*cy - cr*sy, sr*sp*sy + cr*cy, sr*cp)
    // m[2] = up      = (cr*sp*cy + sr*sy, cr*sp*sy - sr*cy, cr*cp)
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
    if (EqualsCI(cls, "path_track") || EqualsCI(cls, "path_corner")) return SimEntityKind::PathTrack;
    if (EqualsCI(cls, "func_brush")) return SimEntityKind::FuncBrush;
    if (EqualsCI(cls, "func_illusionary")) return SimEntityKind::FuncIllusionary;
    if (EqualsCI(cls, "func_door")) return SimEntityKind::FuncDoor;
    if (EqualsCI(cls, "func_door_rotating")) return SimEntityKind::FuncDoorRotating;
    if (EqualsCI(cls, "func_rotating")) return SimEntityKind::FuncRotating;
    if (EqualsCI(cls, "func_tracktrain")) return SimEntityKind::FuncTracktrain;
    if (EqualsCI(cls, "prop_dynamic") || EqualsCI(cls, "prop_dynamic_override")) return SimEntityKind::PropDynamic;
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
    // Column-major mat3 mapping Source local (+X, +Y, +Z) -> (forward, left, up)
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
    m_registry.clear();
    m_entityHandles.clear();
    m_entities.clear();
    m_renderTrackedIds.clear();
    m_spriteIds.clear();
    m_targetIndex.clear();
    m_ioQueue.Clear();
    m_prevSimTime = 0.0;
    m_simTime = 0.0;
    m_tickIndex = 0;
    m_camera = {};
    m_fog = {};
    m_tonemap = {};
    m_activeCamId = kInvalidEntityId;
    m_activeZoomId = kInvalidEntityId;
    m_activeFogId = kInvalidEntityId;
    m_activeTonemapId = kInvalidEntityId;
    m_defaultFov43 = 75.0f;
    m_nextStressEntityId = 1000000u;
}

uint32_t SimWorld::NextRandom() noexcept {
    // xorshift64*
    uint64_t x = m_rngState;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    m_rngState = x;
    return static_cast<uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32u);
}

uint32_t SimWorld::FindFirstEntityByTarget(std::string_view targetName) const noexcept {
    if (targetName.empty()) return kInvalidEntityId;
    const auto it = m_targetIndex.find(ToLowerAscii(targetName));
    if (it != m_targetIndex.end() && !it->second.empty()) {
        return it->second.front();
    }
    return kInvalidEntityId;
}

void SimWorld::Load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds) {
    Clear();

    m_entities.reserve(list.entities.size());
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& src = list.entities[i];
        SimEntityState st{};
        st.id = static_cast<uint32_t>(i);
        st.className = std::string(src.ClassName());
        st.targetName = std::string(src.TargetName());
        st.parentName = std::string(src.FindString("parentname").value_or(""));
        st.kind = ClassifyEntity(st.className);
        st.properties = src.properties;
        st.outputs = src.outputs;
        st.origin = src.Origin();
        st.angles = src.Angles();
        st.worldOrigin = st.origin;
        st.worldAngles = st.angles;
        st.prevWorldOrigin = st.origin;
        st.currWorldRot = QAngleToQuat(st.angles);
        st.prevWorldRot = st.currWorldRot;

        const bool startDisabled = src.FindInt("StartDisabled").value_or(0) != 0;
        const int32_t renderMode = src.FindInt("rendermode").value_or(0);
        const int32_t renderAmt = src.FindInt("renderamt").value_or(255);
        st.enabled = !startDisabled;
        st.visible = !startDisabled && renderMode != 10 && renderAmt > 0;
        st.renderTracked = IsRenderTrackedKind(st.kind);
        st.bodyGroup = static_cast<uint32_t>(std::max<int32_t>(0, src.FindInt("SetBodyGroup").value_or(
            src.FindInt("body").value_or(0))));

        const int32_t spawnFlags = src.FindInt("spawnflags").value_or(0);

        switch (st.kind) {
        case SimEntityKind::FuncDoor: {
            st.doorClosedPos = st.origin;
            st.doorSpeed = std::max(1.0f, src.FindFloat("speed").value_or(100.0f));
            st.doorWait = src.FindFloat("wait").value_or(-1.0f);
            const float lip = src.FindFloat("lip").value_or(0.0f);
            glm::vec3 moveDir = math::QAngleToBasis(src.FindVec3("movedir").value_or(glm::vec3(0.0f))).forward;
            const float moveLen = glm::length(moveDir);
            if (moveLen > 1e-4f) moveDir /= moveLen;
            st.doorOpenPos = st.doorClosedPos + moveDir * (100.0f - lip); // refined once bounds attached
            if ((spawnFlags & 1) != 0) {
                st.doorProgress = 1.0f;
                st.doorTarget = 1.0f;
            }
            break;
        }
        case SimEntityKind::FuncDoorRotating: {
            st.doorClosedRot = QAngleToQuat(st.angles);
            st.localQuat = st.doorClosedRot;
            st.useLocalQuat = true;
            st.doorRotDistanceDeg = src.FindFloat("distance").value_or(90.0f);
            st.doorSpeed = std::max(1.0f, src.FindFloat("speed").value_or(100.0f));
            st.doorWait = src.FindFloat("wait").value_or(-1.0f);
            glm::vec3 axis(0.0f, 0.0f, 1.0f); // Default Z-axis (yaw)
            if ((spawnFlags & 64) != 0) axis = glm::vec3(1.0f, 0.0f, 0.0f);      // X-axis (roll)
            else if ((spawnFlags & 128) != 0) axis = glm::vec3(0.0f, 1.0f, 0.0f); // Y-axis (pitch)
            if ((spawnFlags & 2) != 0) axis = -axis;                              // Reverse dir
            st.doorRotAxisLocal = axis;
            if ((spawnFlags & 1) != 0) {
                st.doorProgress = 1.0f;
                st.doorTarget = 1.0f;
                const glm::quat deltaQ = glm::angleAxis(glm::radians(st.doorRotDistanceDeg), st.doorRotAxisLocal);
                st.localQuat = glm::normalize(st.doorClosedRot * deltaQ);
                st.angles = QuatToQAngle(st.localQuat);
                st.worldAngles = st.angles;
                st.currWorldRot = st.localQuat;
            }
            break;
        }
        case SimEntityKind::FuncRotating: {
            st.rotMaxSpeed = std::max(0.0f, src.FindFloat("maxspeed").value_or(100.0f));
            st.rotAxisLocal = glm::vec3(0.0f, 0.0f, 1.0f); // Default Z-axis (yaw)
            if ((spawnFlags & 4) != 0) st.rotAxisLocal = glm::vec3(1.0f, 0.0f, 0.0f);      // X-axis (roll)
            else if ((spawnFlags & 8) != 0) st.rotAxisLocal = glm::vec3(0.0f, 1.0f, 0.0f); // Y-axis (pitch)
            st.rotInitialSign = ((spawnFlags & 2) != 0) ? -1.0f : 1.0f;
            st.rotActive = (spawnFlags & 1) != 0;
            st.rotSpeed = st.rotActive ? (st.rotInitialSign * st.rotMaxSpeed) : 0.0f;
            st.localQuat = QAngleToQuat(st.angles);
            st.useLocalQuat = true;
            break;
        }
        case SimEntityKind::FuncTracktrain: {
            st.trainTargetName = std::string(src.FindString("target").value_or(""));
            st.trainMaxSpeed = std::max(0.0f, src.FindFloat("speed").value_or(100.0f));
            st.trainSpeed = src.FindFloat("startspeed").value_or(0.0f);
            st.trainHeight = src.FindFloat("height").value_or(0.0f);
            st.trainOrientationType = src.FindInt("orientationtype").value_or(1);
            if (st.trainSpeed > 0.0f && st.trainMaxSpeed < st.trainSpeed) {
                st.trainMaxSpeed = st.trainSpeed;
            }
            break;
        }
        case SimEntityKind::LogicTimer: {
            st.timerUseRandom = src.FindInt("UseRandomTime").value_or(0) != 0;
            st.timerRefire = std::max(0.05f, src.FindFloat("RefireTime").value_or(1.0f));
            st.timerLower = std::max(0.05f, src.FindFloat("LowerRandomBound").value_or(st.timerRefire));
            st.timerUpper = std::max(st.timerLower, src.FindFloat("UpperRandomBound").value_or(st.timerLower));
            st.timerNextFireAt = st.timerUseRandom
                                     ? (st.timerLower + (st.timerUpper - st.timerLower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                                     : st.timerRefire;
            break;
        }
        case SimEntityKind::LogicCase: {
            for (uint32_t c = 1; c <= 16; ++c) {
                if (auto v = src.FindString(MakeCaseKeyName(c))) {
                    st.caseValues[c - 1u] = std::string(*v);
                }
            }
            break;
        }
        case SimEntityKind::MathCounter: {
            st.counterValue = src.FindFloat("startvalue").value_or(0.0f);
            st.counterMin = src.FindFloat("min").value_or(0.0f);
            st.counterMax = src.FindFloat("max").value_or(0.0f);
            break;
        }
        case SimEntityKind::PointTemplate: {
            for (uint32_t t = 1; t <= 16; ++t) {
                if (auto v = src.FindString(MakeTemplateKeyName(t)); v && !v->empty()) {
                    st.templateNames.emplace_back(*v);
                }
            }
            break;
        }
        case SimEntityKind::PointViewcontrol: {
            st.camTargetName = std::string(src.FindString("target").value_or(""));
            const float fov = src.FindFloat("fov").value_or(75.0f);
            st.camFov43 = (fov > 1.0f && fov < 170.0f) ? fov : 75.0f;
            if (m_activeCamId == kInvalidEntityId) {
                m_activeCamId = st.id;
                st.camActive = true;
                m_defaultFov43 = st.camFov43;
            }
            break;
        }
        case SimEntityKind::EnvZoom: {
            const float fov = src.FindFloat("FOV").value_or(75.0f);
            st.zoomFov43 = (fov > 1.0f && fov < 170.0f) ? fov : 75.0f;
            break;
        }
        case SimEntityKind::EnvFogController: {
            st.fogEnabled = src.FindInt("fogenable").value_or(0) != 0;
            st.fogBlend = src.FindInt("fogblend").value_or(0) != 0;
            st.fogRadial = src.FindInt("fogradial").value_or(0) != 0;
            if (auto col = src.FindVec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                st.fogColor = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.FindVec3("fogcolor")) {
                st.fogColor = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto col = src.FindVec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                st.fogColor2 = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.FindVec3("fogcolor2")) {
                st.fogColor2 = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto d = src.FindVec3("fogdir")) {
                const float len = glm::length(*d);
                if (len > 1e-4f) st.fogDir = (*d) / len;
            }
            st.fogStart = src.FindFloat("fogstart").value_or(512.0f);
            st.fogEnd = src.FindFloat("fogend").value_or(20000.0f);
            st.fogMaxDensity = std::clamp(src.FindFloat("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
            st.fogFarZ = src.FindFloat("farz").value_or(-1.0f);
            st.fogLerpStartDist = st.fogStart;
            st.fogLerpEndDist = st.fogEnd;
            st.fogLerpMaxDensity = st.fogMaxDensity;
            st.fogLerpColor = st.fogColor;
            st.fogLerpColor2 = st.fogColor2;
            st.fogFromStartDist = st.fogStart;
            st.fogFromEndDist = st.fogEnd;
            st.fogFromMaxDensity = st.fogMaxDensity;
            st.fogFromColor = st.fogColor;
            st.fogFromColor2 = st.fogColor2;
            st.fogLerpDuration = std::max(0.0f, src.FindFloat("foglerptime").value_or(0.0f));
            const bool isMaster = (spawnFlags & 1) != 0;
            if (m_activeFogId == kInvalidEntityId || isMaster) {
                m_activeFogId = st.id;
            }
            break;
        }
        case SimEntityKind::EnvTonemapController: {
            st.autoExposureMin = 0.5f;
            st.autoExposureMax = 2.0f;
            st.tonemapRate = 1.0f;
            st.bloomScale = 1.0f;
            if (m_activeTonemapId == kInvalidEntityId) {
                m_activeTonemapId = st.id;
            }
            break;
        }
        case SimEntityKind::EnvSprite: {
            if (auto col = src.FindVec3("rendercolor")) {
                st.spriteColor = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            st.spriteAlpha = std::clamp(static_cast<float>(src.FindInt("renderamt").value_or(255)) / 255.0f, 0.0f, 1.0f);
            st.spriteScale = std::max(0.01f, src.FindFloat("scale").value_or(1.0f));
            st.spriteRenderMode = src.FindInt("rendermode").value_or(5);
            // In Source CSprite::Spawn, unnamed sprites start ON even when spawnflags=0 (e.g. background05 glow06).
            const bool startOn = (spawnFlags & 1) != 0;
            st.visible = (st.targetName.empty() || startOn) && st.spriteRenderMode != 10 && st.spriteAlpha > 0.0f;
            st.enabled = st.visible;
            m_spriteIds.push_back(st.id);
            break;
        }
        default:
            break;
        }

        if (!st.targetName.empty()) {
            m_targetIndex[ToLowerAscii(st.targetName)].push_back(st.id);
        }
        if (st.renderTracked) {
            m_renderTrackedIds.push_back(st.id);
        }
        const entt::entity handle = m_registry.create();
        m_registry.emplace<ecs::EntityId>(handle, st.id);
        m_registry.emplace<ecs::LocalTransform>(handle, ecs::LocalTransform{ st.origin, st.angles, st.localQuat, st.useLocalQuat });
        m_registry.emplace<ecs::WorldTransform>(handle, ecs::WorldTransform{ st.worldOrigin, st.worldAngles, st.prevWorldOrigin, st.currWorldRot, st.prevWorldRot, glm::mat4(1.0f) });
        m_registry.emplace<ecs::Visibility>(handle, ecs::Visibility{ st.alive, st.enabled, st.visible, st.renderTracked, st.bodyGroup });
        m_entityHandles[st.id] = handle;
        m_entities.push_back(std::move(st));
    }

    // Populate EnTT LightComponent + LightStyle for non-baked/toggleable/animated HL2 lights.
    for (const auto& ml : formats::ExtractMapLights(list)) {
        if (ml.bakedInLightmap) continue;
        const auto hIt = m_entityHandles.find(ml.entityIndex);
        if (hIt == m_entityHandles.end()) continue;
        const entt::entity handle = hIt->second;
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
        if (ml.kind == 1 && static_cast<size_t>(ml.entityIndex) < m_entities.size()) {
            SimEntityState& lightEnt = m_entities[ml.entityIndex];
            lightEnt.angles = DirectionToQAngle(ml.dir);
            lightEnt.worldAngles = lightEnt.angles;
            lightEnt.currWorldRot = QAngleToQuat(lightEnt.angles);
            lightEnt.prevWorldRot = lightEnt.currWorldRot;
            if (auto* lt = m_registry.try_get<ecs::LocalTransform>(handle)) {
                lt->angles = lightEnt.angles;
            }
            if (auto* wt = m_registry.try_get<ecs::WorldTransform>(handle)) {
                wt->angles = lightEnt.worldAngles;
                wt->rot = lightEnt.currWorldRot;
                wt->prevRot = lightEnt.prevWorldRot;
            }
        }
        ecs::LightStyle ls{};
        ls.styleIndex = ml.styleIndex;
        ls.customPattern = ml.customPattern;
        ls.currentMultiplier = ecs::EvaluateLightStyle(ls.styleIndex, ls.customPattern, 0.0);
        m_registry.emplace_or_replace<ecs::LightStyle>(handle, ls);
    }

    // Apply optional model bounds to refine func_door travel distance (in local rotated space).
    for (const auto& b : bounds) {
        if (b.entityId >= m_entities.size()) continue;
        SimEntityState& ent = m_entities[b.entityId];
        ent.localMins = b.localMins;
        ent.localMaxs = b.localMaxs;
        if (ent.kind == SimEntityKind::FuncDoor) {
            const float lip = FindProp(ent, "lip").and_then(ParseFloat).value_or(0.0f);
            glm::vec3 moveDir = math::QAngleToBasis(
                FindProp(ent, "movedir").and_then(ParseVec3).value_or(glm::vec3(0.0f))).forward;
            const float moveLen = glm::length(moveDir);
            if (moveLen > 1e-4f) moveDir /= moveLen;
            const glm::vec3 size = glm::max(ent.localMaxs - ent.localMins, glm::vec3(0.0f));
            const glm::vec3 localMoveDir = glm::conjugate(QAngleToQuat(ent.angles)) * moveDir;
            const float travel = std::max(0.0f, ComputeBoxExtentAlongDir(size, localMoveDir) - lip);
            ent.doorOpenPos = ent.doorClosedPos + moveDir * travel;
            ent.origin = glm::mix(ent.doorClosedPos, ent.doorOpenPos, ent.doorProgress);
            ent.worldOrigin = ent.origin;
        }
    }

    // Build reverse path_track links for func_tracktrain backward motion.
    for (auto& tr : m_entities) {
        if (tr.kind != SimEntityKind::PathTrack) continue;
        if (auto nextName = FindProp(tr, "target"); nextName && !nextName->empty()) {
            const uint32_t nextId = FindFirstEntityByTarget(*nextName);
            if (nextId != kInvalidEntityId && nextId < m_entities.size() && nextId != tr.id) {
                if (m_entities[nextId].prevTrackId == kInvalidEntityId) {
                    m_entities[nextId].prevTrackId = tr.id;
                }
            }
        }
    }

    // Resolve initial placement & track targets for func_tracktrain.
    for (auto& ent : m_entities) {
        if (ent.kind == SimEntityKind::FuncTracktrain && !ent.trainTargetName.empty()) {
            const uint32_t trackId = FindFirstEntityByTarget(ent.trainTargetName);
            if (trackId != kInvalidEntityId) {
                const SimEntityState& tr = m_entities[trackId];
                ent.origin = tr.origin + glm::vec3(0.0f, 0.0f, ent.trainHeight);
                ent.worldOrigin = ent.origin;
                ent.trainCurrentTrackId = trackId;
                if (auto nextName = FindProp(tr, "target"); nextName && !nextName->empty()) {
                    ent.trainNextTrackId = FindFirstEntityByTarget(*nextName);
                } else {
                    ent.trainNextTrackId = trackId;
                }
            }
        }
    }

    // Resolve initial parenting hierarchy (attach using synced initial world poses).
    for (auto& ent : m_entities) {
        ent.worldOrigin = ent.origin;
        ent.worldAngles = ent.angles;
        ent.currWorldRot = ent.useLocalQuat ? ent.localQuat : QAngleToQuat(ent.angles);
    }
    for (auto& ent : m_entities) {
        if (!ent.parentName.empty()) {
            const uint32_t pId = FindFirstEntityByTarget(ent.parentName);
            if (pId != kInvalidEntityId && pId != ent.id) {
                AttachParent(ent, pId);
            }
        }
    }
    ResolveHierarchy();

    // Schedule and immediately drain t=0 logic_auto OnMapSpawn events so initial camera/zoom is exact.
    for (auto& ent : m_entities) {
        if (ent.kind == SimEntityKind::LogicAuto && ent.enabled) {
            m_ioQueue.FireOutputList(0.0, ent.id, ent.id, ent.outputs, "OnMapSpawn");
        }
    }
    uint32_t initProcessed = 0;
    DrainReadyEvents(initProcessed);
    ResolveHierarchy();

    for (auto& ent : m_entities) {
        ent.prevWorldOrigin = ent.worldOrigin;
        ent.prevWorldRot = ent.currWorldRot;
    }
    SyncEcsTransforms();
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
    }

    UpdateCameraSnapshot();
    m_camera.prevOrigin = m_camera.currOrigin;
    m_camera.prevAngles = m_camera.currAngles;
    m_camera.prevFov43 = m_camera.currFov43;

    // Sync initial fog and tonemap snapshots after t=0 logic_auto OnMapSpawn drained.
    if (m_activeFogId != kInvalidEntityId && m_activeFogId < m_entities.size()) {
        const SimEntityState& f = m_entities[m_activeFogId];
        m_fog = FogSnapshot{
            true, f.fogEnabled, f.fogBlend, f.fogRadial,
            f.fogColor, f.fogColor2, f.fogDir,
            f.fogStart, f.fogEnd, f.fogMaxDensity, f.fogFarZ
        };
    }
    if (m_activeTonemapId != kInvalidEntityId && m_activeTonemapId < m_entities.size()) {
        const SimEntityState& t = m_entities[m_activeTonemapId];
        m_tonemap = TonemapSnapshot{
            true, t.autoExposureMin, t.autoExposureMax, t.tonemapRate, t.bloomScale
        };
    }
}

void SimWorld::AttachParent(SimEntityState& child, uint32_t parentId) {
    if (parentId >= m_entities.size() || parentId == child.id) return;
    // Cycle check: ensure child is not an ancestor of parentId.
    uint32_t cur = parentId;
    for (size_t guard = 0; guard < m_entities.size() && cur != kInvalidEntityId; ++guard) {
        if (cur == child.id) return;
        cur = m_entities[cur].parentId;
    }
    // Ensure both parent and child world transforms reflect any mid-tick motion before computing offsets.
    std::vector<uint8_t> visitState(m_entities.size(), 0u);
    UpdateEntityWorldTransform(parentId, visitState);
    UpdateEntityWorldTransform(child.id, visitState);

    const SimEntityState& parent = m_entities[parentId];
    const glm::quat invParentRot = glm::conjugate(parent.currWorldRot);
    child.parentId = parentId;
    child.localPosOffset = invParentRot * (child.worldOrigin - parent.worldOrigin);
    child.localRotOffset = glm::normalize(invParentRot * child.currWorldRot);
}

void SimWorld::UpdateEntityWorldTransform(uint32_t idx, std::vector<uint8_t>& visitState) {
    if (idx >= m_entities.size()) return;
    if (visitState[idx] == 2u) return;
    if (visitState[idx] == 1u) return; // Cycle guard

    visitState[idx] = 1u;
    SimEntityState& ent = m_entities[idx];
    if (ent.parentId != kInvalidEntityId && ent.parentId < m_entities.size()) {
        UpdateEntityWorldTransform(ent.parentId, visitState);
        const SimEntityState& parent = m_entities[ent.parentId];
        ent.worldOrigin = parent.worldOrigin + parent.currWorldRot * ent.localPosOffset;
        ent.currWorldRot = glm::normalize(parent.currWorldRot * ent.localRotOffset);
        ent.worldAngles = QuatToQAngle(ent.currWorldRot);
    } else {
        ent.worldOrigin = ent.origin;
        ent.currWorldRot = ent.useLocalQuat ? glm::normalize(ent.localQuat) : QAngleToQuat(ent.angles);
        ent.worldAngles = ent.useLocalQuat ? QuatToQAngle(ent.currWorldRot) : ent.angles;
    }
    visitState[idx] = 2u;
}

void SimWorld::ResolveHierarchy() {
    std::vector<uint8_t> visitState(m_entities.size(), 0u);
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_entities.size()); ++i) {
        UpdateEntityWorldTransform(i, visitState);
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

void SimWorld::ApplyInput(SimEntityState& ent, const SimIoEvent& ev) {
    if (!ent.alive) return;

    // Generic lifecycle & hierarchy inputs
    if (EqualsCI(ev.input, "Kill")) {
        ent.alive = false;
        ent.enabled = false;
        ent.visible = false;
        if (m_activeCamId == ent.id) m_activeCamId = kInvalidEntityId;
        if (m_activeZoomId == ent.id) m_activeZoomId = kInvalidEntityId;
        return;
    }
    if (EqualsCI(ev.input, "Enable")) {
        ent.enabled = true;
        if (ent.renderTracked) ent.visible = true;
        if (ent.kind == SimEntityKind::PointViewcontrol) {
            ent.camActive = true;
            m_activeCamId = ent.id;
        } else if (ent.kind == SimEntityKind::LogicTimer) {
            const float interval = ent.timerUseRandom
                ? (ent.timerLower + (ent.timerUpper - ent.timerLower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                : ent.timerRefire;
            ent.timerNextFireAt = m_simTime + std::max(0.05f, interval);
        }
        return;
    }
    if (EqualsCI(ev.input, "Disable")) {
        ent.enabled = false;
        if (ent.renderTracked) ent.visible = false;
        if (ent.kind == SimEntityKind::PointViewcontrol) {
            ent.camActive = false;
            if (m_activeCamId == ent.id) m_activeCamId = kInvalidEntityId;
        }
        return;
    }
    if (EqualsCI(ev.input, "Toggle") &&
        ent.kind != SimEntityKind::FuncDoor &&
        ent.kind != SimEntityKind::FuncDoorRotating) {
        if (ent.enabled) {
            ent.enabled = false;
            if (ent.renderTracked) ent.visible = false;
            if (ent.kind == SimEntityKind::PointViewcontrol) {
                ent.camActive = false;
                if (m_activeCamId == ent.id) m_activeCamId = kInvalidEntityId;
            }
        } else {
            ent.enabled = true;
            if (ent.renderTracked) ent.visible = true;
            if (ent.kind == SimEntityKind::PointViewcontrol) {
                ent.camActive = true;
                m_activeCamId = ent.id;
            } else if (ent.kind == SimEntityKind::LogicTimer) {
                const float interval = ent.timerUseRandom
                    ? (ent.timerLower + (ent.timerUpper - ent.timerLower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                    : ent.timerRefire;
                ent.timerNextFireAt = m_simTime + std::max(0.05f, interval);
            }
        }
        return;
    }
    if (EqualsCI(ev.input, "SetParent")) {
        if (ev.parameter.empty()) {
            std::vector<uint8_t> visitState(m_entities.size(), 0u);
            UpdateEntityWorldTransform(ent.id, visitState);
            ent.parentId = kInvalidEntityId;
            ent.origin = ent.worldOrigin;
            ent.angles = ent.worldAngles;
            if (ent.useLocalQuat) ent.localQuat = ent.currWorldRot;
        } else {
            const uint32_t pId = FindFirstEntityByTarget(ev.parameter);
            if (pId != kInvalidEntityId) AttachParent(ent, pId);
        }
        return;
    }
    if (EqualsCI(ev.input, "ClearParent")) {
        std::vector<uint8_t> visitState(m_entities.size(), 0u);
        UpdateEntityWorldTransform(ent.id, visitState);
        ent.parentId = kInvalidEntityId;
        ent.origin = ent.worldOrigin;
        ent.angles = ent.worldAngles;
        if (ent.useLocalQuat) ent.localQuat = ent.currWorldRot;
        return;
    }
    if (EqualsCI(ev.input, "SetBodyGroup")) {
        if (auto bg = ParseInt(ev.parameter); bg && *bg >= 0) {
            ent.bodyGroup = static_cast<uint32_t>(*bg);
        }
        return;
    }

    switch (ent.kind) {
    case SimEntityKind::LogicRelay:
        if (EqualsCI(ev.input, "Trigger") && ent.enabled) {
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnTrigger");
        }
        break;

    case SimEntityKind::LogicTimer:
        if (EqualsCI(ev.input, "FireTimer") && ent.enabled) {
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnTimer");
        } else if (EqualsCI(ev.input, "RefireTime")) {
            if (auto rf = ParseFloat(ev.parameter); rf && *rf >= 0.05f) {
                ent.timerRefire = *rf;
            }
        }
        break;

    case SimEntityKind::LogicCase:
        if (EqualsCI(ev.input, "InValue")) {
            bool matched = false;
            for (uint32_t c = 0; c < 16; ++c) {
                if (!ent.caseValues[c].empty() && EqualsCI(ent.caseValues[c], ev.parameter)) {
                    m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, MakeCaseOutputName(c + 1u));
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnDefault");
            }
        } else if (EqualsCI(ev.input, "PickRandom") || EqualsCI(ev.input, "PickRandomShuffle")) {
            std::array<uint32_t, 16> valid{};
            uint32_t n = 0;
            const bool shuffle = EqualsCI(ev.input, "PickRandomShuffle");
            for (uint32_t c = 0; c < 16; ++c) {
                const bool hasVal = !ent.caseValues[c].empty();
                const std::string outName = MakeCaseOutputName(c + 1u);
                bool hasOut = false;
                for (const auto& o : ent.outputs) {
                    if (EqualsCI(o.outputName, outName) && o.timesToFire != 0) { hasOut = true; break; }
                }
                if (!hasVal && !hasOut) continue;
                if (shuffle && (ent.caseShuffleMask & (1u << c)) != 0u) continue;
                valid[n++] = c;
            }
            if (shuffle && n == 0u) {
                ent.caseShuffleMask = 0u;
                for (uint32_t c = 0; c < 16; ++c) {
                    const std::string outName = MakeCaseOutputName(c + 1u);
                    bool hasOut = false;
                    for (const auto& o : ent.outputs) {
                        if (EqualsCI(o.outputName, outName) && o.timesToFire != 0) { hasOut = true; break; }
                    }
                    if (!ent.caseValues[c].empty() || hasOut) valid[n++] = c;
                }
            }
            if (n > 0u) {
                const uint32_t picked = valid[NextRandom() % n];
                if (shuffle) ent.caseShuffleMask |= (1u << picked);
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, MakeCaseOutputName(picked + 1u));
            }
        }
        break;

    case SimEntityKind::MathCounter: {
        auto updateVal = [&](float newVal, bool fire) {
            const bool hasBounds = (ent.counterMax > ent.counterMin);
            if (hasBounds) newVal = std::clamp(newVal, ent.counterMin, ent.counterMax);
            ent.counterValue = newVal;
            if (!fire) return;
            const std::string valStr = std::to_string(newVal);
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OutValue", valStr);
            if (hasBounds && newVal <= ent.counterMin + 1e-4f) {
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnHitMin");
            }
            if (hasBounds && newVal >= ent.counterMax - 1e-4f) {
                m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnHitMax");
            }
        };
        if (EqualsCI(ev.input, "Add")) {
            updateVal(ent.counterValue + ParseFloat(ev.parameter).value_or(0.0f), true);
        } else if (EqualsCI(ev.input, "Subtract")) {
            updateVal(ent.counterValue - ParseFloat(ev.parameter).value_or(0.0f), true);
        } else if (EqualsCI(ev.input, "SetValue")) {
            updateVal(ParseFloat(ev.parameter).value_or(ent.counterValue), true);
        } else if (EqualsCI(ev.input, "SetValueNoFire")) {
            updateVal(ParseFloat(ev.parameter).value_or(ent.counterValue), false);
        } else if (EqualsCI(ev.input, "GetValue")) {
            const std::string valStr = std::to_string(ent.counterValue);
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OutValue", valStr);
        }
        break;
    }

    case SimEntityKind::PointTemplate:
        if (EqualsCI(ev.input, "ForceSpawn")) {
            for (const auto& tName : ent.templateNames) {
                const auto it = m_targetIndex.find(ToLowerAscii(tName));
                if (it == m_targetIndex.end()) continue;
                for (uint32_t tId : it->second) {
                    if (tId < m_entities.size()) {
                        m_entities[tId].alive = true;
                        m_entities[tId].enabled = true;
                        if (m_entities[tId].renderTracked) m_entities[tId].visible = true;
                    }
                }
            }
            m_ioQueue.FireOutputList(m_simTime, ev.activatorId, ent.id, ent.outputs, "OnEntitySpawned");
        }
        break;

    case SimEntityKind::EnvZoom:
        if (EqualsCI(ev.input, "Zoom")) {
            m_activeZoomId = ent.id;
        } else if (EqualsCI(ev.input, "UnZoom")) {
            if (m_activeZoomId == ent.id) m_activeZoomId = kInvalidEntityId;
        }
        break;

    case SimEntityKind::EnvFogController:
        if (EqualsCI(ev.input, "TurnOn")) {
            ent.fogEnabled = true;
            m_activeFogId = ent.id;
        } else if (EqualsCI(ev.input, "TurnOff")) {
            ent.fogEnabled = false;
        } else if (EqualsCI(ev.input, "SetStartDist")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogStart = *v; ent.fogLerpStartDist = *v; ent.fogLerpStartTime = -1.0; }
        } else if (EqualsCI(ev.input, "SetEndDist")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogEnd = *v; ent.fogLerpEndDist = *v; ent.fogLerpStartTime = -1.0; }
        } else if (EqualsCI(ev.input, "SetColor")) {
            if (auto c = ParseVec3(ev.parameter)) { ent.fogColor = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); ent.fogLerpColor = ent.fogColor; ent.fogLerpStartTime = -1.0; }
        } else if (EqualsCI(ev.input, "SetColorSecondary")) {
            if (auto c = ParseVec3(ev.parameter)) { ent.fogColor2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); ent.fogLerpColor2 = ent.fogColor2; ent.fogLerpStartTime = -1.0; }
        } else if (EqualsCI(ev.input, "SetMaxDensity")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogMaxDensity = std::clamp(*v, 0.0f, 1.0f); ent.fogLerpMaxDensity = ent.fogMaxDensity; ent.fogLerpStartTime = -1.0; }
        } else if (EqualsCI(ev.input, "SetFarZ")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogFarZ = *v; }
        } else if (EqualsCI(ev.input, "SetStartDistLerpTo")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogLerpStartDist = *v; }
        } else if (EqualsCI(ev.input, "SetEndDistLerpTo")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogLerpEndDist = *v; }
        } else if (EqualsCI(ev.input, "SetColorLerpTo")) {
            if (auto c = ParseVec3(ev.parameter)) { ent.fogLerpColor = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); }
        } else if (EqualsCI(ev.input, "SetColorSecondaryLerpTo")) {
            if (auto c = ParseVec3(ev.parameter)) { ent.fogLerpColor2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)); }
        } else if (EqualsCI(ev.input, "SetMaxDensityLerpTo")) {
            if (auto v = ParseFloat(ev.parameter)) { ent.fogLerpMaxDensity = std::clamp(*v, 0.0f, 1.0f); }
        } else if (EqualsCI(ev.input, "StartFogTransition")) {
            if (ent.fogLerpDuration > 1e-4f) {
                ent.fogFromStartDist = ent.fogStart;
                ent.fogFromEndDist = ent.fogEnd;
                ent.fogFromMaxDensity = ent.fogMaxDensity;
                ent.fogFromColor = ent.fogColor;
                ent.fogFromColor2 = ent.fogColor2;
                ent.fogLerpStartTime = m_simTime;
            } else {
                ent.fogStart = ent.fogLerpStartDist;
                ent.fogEnd = ent.fogLerpEndDist;
                ent.fogColor = ent.fogLerpColor;
                ent.fogColor2 = ent.fogLerpColor2;
                ent.fogMaxDensity = ent.fogLerpMaxDensity;
                ent.fogLerpStartTime = -1.0;
            }
        }
        break;

    case SimEntityKind::EnvTonemapController:
        if (EqualsCI(ev.input, "SetAutoExposureMin")) {
            if (auto v = ParseFloat(ev.parameter); v && *v > 0.0f) { ent.autoExposureMin = std::clamp(*v, 0.01f, 32.0f); m_activeTonemapId = ent.id; }
        } else if (EqualsCI(ev.input, "SetAutoExposureMax")) {
            if (auto v = ParseFloat(ev.parameter); v && *v > 0.0f) { ent.autoExposureMax = std::clamp(*v, 0.01f, 32.0f); m_activeTonemapId = ent.id; }
        } else if (EqualsCI(ev.input, "SetTonemapRate")) {
            if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) { ent.tonemapRate = std::clamp(*v, 0.0f, 100.0f); m_activeTonemapId = ent.id; }
        } else if (EqualsCI(ev.input, "SetBloomScale")) {
            if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) { ent.bloomScale = std::clamp(*v, 0.0f, 16.0f); m_activeTonemapId = ent.id; }
        } else if (EqualsCI(ev.input, "UseDefaultAutoExposure")) {
            ent.autoExposureMin = 0.5f;
            ent.autoExposureMax = 2.0f;
            m_activeTonemapId = ent.id;
        } else if (EqualsCI(ev.input, "UseDefaultBloomScale")) {
            ent.bloomScale = 1.0f;
            m_activeTonemapId = ent.id;
        }
        break;

    case SimEntityKind::EnvSprite:
        if (EqualsCI(ev.input, "ShowSprite")) {
            ent.visible = true;
            ent.enabled = true;
        } else if (EqualsCI(ev.input, "HideSprite")) {
            ent.visible = false;
            ent.enabled = false;
        } else if (EqualsCI(ev.input, "ToggleSprite")) {
            ent.visible = !ent.visible;
            ent.enabled = ent.visible;
        } else if (EqualsCI(ev.input, "SetScale")) {
            if (auto v = ParseFloat(ev.parameter); v && *v >= 0.0f) {
                ent.spriteScale = *v;
            }
        } else if (EqualsCI(ev.input, "Color")) {
            if (auto c = ParseVec3(ev.parameter)) {
                ent.spriteColor = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
        } else if (EqualsCI(ev.input, "ColorRedValue")) {
            if (auto v = ParseFloat(ev.parameter)) ent.spriteColor.r = std::clamp(*v / 255.0f, 0.0f, 1.0f);
        } else if (EqualsCI(ev.input, "ColorGreenValue")) {
            if (auto v = ParseFloat(ev.parameter)) ent.spriteColor.g = std::clamp(*v / 255.0f, 0.0f, 1.0f);
        } else if (EqualsCI(ev.input, "ColorBlueValue")) {
            if (auto v = ParseFloat(ev.parameter)) ent.spriteColor.b = std::clamp(*v / 255.0f, 0.0f, 1.0f);
        } else if (EqualsCI(ev.input, "Alpha")) {
            if (auto v = ParseFloat(ev.parameter)) ent.spriteAlpha = std::clamp(*v / 255.0f, 0.0f, 1.0f);
        }
        break;

    case SimEntityKind::Light: {
        const auto hIt = m_entityHandles.find(ent.id);
        if (hIt == m_entityHandles.end()) break;
        const entt::entity handle = hIt->second;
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
        if (EqualsCI(ev.input, "Lock")) {
            ent.doorLocked = true;
        } else if (EqualsCI(ev.input, "Unlock")) {
            ent.doorLocked = false;
        } else if (EqualsCI(ev.input, "Open") && !ent.doorLocked) {
            ent.doorTarget = 1.0f;
            ent.doorAutoCloseAt = -1.0;
        } else if (EqualsCI(ev.input, "Close") && !ent.doorLocked) {
            ent.doorTarget = 0.0f;
            ent.doorAutoCloseAt = -1.0;
        } else if (EqualsCI(ev.input, "Toggle") && !ent.doorLocked) {
            ent.doorTarget = (ent.doorTarget > 0.5f) ? 0.0f : 1.0f;
            ent.doorAutoCloseAt = -1.0;
        }
        break;

    case SimEntityKind::FuncRotating:
        if (EqualsCI(ev.input, "Start")) {
            ent.rotActive = true;
            ent.rotSpeed = ent.rotInitialSign * ent.rotMaxSpeed;
        } else if (EqualsCI(ev.input, "StartForward")) {
            ent.rotActive = true;
            ent.rotSpeed = ent.rotInitialSign * ent.rotMaxSpeed;
        } else if (EqualsCI(ev.input, "StartBackward")) {
            ent.rotActive = true;
            ent.rotSpeed = -ent.rotInitialSign * ent.rotMaxSpeed;
        } else if (EqualsCI(ev.input, "Stop")) {
            ent.rotActive = false;
            ent.rotSpeed = 0.0f;
        } else if (EqualsCI(ev.input, "Reverse")) {
            ent.rotSpeed = -ent.rotSpeed;
        } else if (EqualsCI(ev.input, "SetSpeed")) {
            const float ratio = ParseFloat(ev.parameter).value_or(1.0f);
            ent.rotSpeed = ratio * ent.rotMaxSpeed;
            ent.rotActive = std::abs(ent.rotSpeed) > 1e-4f;
        }
        break;

    case SimEntityKind::FuncTracktrain:
        if (EqualsCI(ev.input, "StartForward")) {
            ent.trainSpeed = std::max(1.0f, ent.trainMaxSpeed);
        } else if (EqualsCI(ev.input, "StartBackward")) {
            ent.trainSpeed = -std::max(1.0f, ent.trainMaxSpeed);
        } else if (EqualsCI(ev.input, "Stop")) {
            ent.trainSpeed = 0.0f;
        } else if (EqualsCI(ev.input, "Resume")) {
            ent.trainSpeed = (ent.trainSpeed >= 0.0f) ? ent.trainMaxSpeed : -ent.trainMaxSpeed;
        } else if (EqualsCI(ev.input, "SetSpeed")) {
            const float ratio = ParseFloat(ev.parameter).value_or(0.0f);
            ent.trainSpeed = ratio * ent.trainMaxSpeed;
        } else if (EqualsCI(ev.input, "SetSpeedDir")) {
            ent.trainSpeed = ParseFloat(ev.parameter).value_or(ent.trainSpeed);
        } else if (EqualsCI(ev.input, "TeleportToPathTrack")) {
            const uint32_t trackId = FindFirstEntityByTarget(ev.parameter);
            if (trackId != kInvalidEntityId) {
                ent.origin = m_entities[trackId].worldOrigin + glm::vec3(0.0f, 0.0f, ent.trainHeight);
                ent.trainCurrentTrackId = trackId;
                if (auto nextName = FindProp(m_entities[trackId], "target"); nextName && !nextName->empty()) {
                    ent.trainNextTrackId = FindFirstEntityByTarget(*nextName);
                } else {
                    ent.trainNextTrackId = kInvalidEntityId;
                }
                // Snap prev/curr world state immediately so teleport never interpolates across the map.
                ent.worldOrigin = ent.origin;
                ent.prevWorldOrigin = ent.origin;
                ent.currWorldRot = QAngleToQuat(ent.angles);
                ent.prevWorldRot = ent.currWorldRot;
            }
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

    if (m_activeCamId != kInvalidEntityId && m_activeCamId < m_entities.size()) {
        const SimEntityState& cam = m_entities[m_activeCamId];
        m_camera.active = true;
        m_camera.currOrigin = cam.worldOrigin;
        m_camera.currAngles = cam.worldAngles;
        if (!cam.camTargetName.empty()) {
            const uint32_t targetId = FindFirstEntityByTarget(cam.camTargetName);
            if (targetId != kInvalidEntityId && targetId < m_entities.size()) {
                m_camera.currAngles = DirectionToQAngle(m_entities[targetId].worldOrigin - cam.worldOrigin);
            }
        }
        m_camera.currFov43 = cam.camFov43;
    } else {
        m_camera.active = false;
        m_camera.currFov43 = m_defaultFov43;
    }

    if (m_activeZoomId != kInvalidEntityId && m_activeZoomId < m_entities.size()) {
        m_camera.currFov43 = m_entities[m_activeZoomId].zoomFov43;
    }
}

void SimWorld::DrainReadyEvents(uint32_t& ioProcessed) {
    while (m_ioQueue.HasReady(m_simTime) && ioProcessed < kMaxEventsPerTick) {
        SimIoEvent ev = m_ioQueue.PopReady();
        ioProcessed += 1u;

        if (EqualsCI(ev.target, "!self")) {
            if (ev.callerId < m_entities.size()) ApplyInput(m_entities[ev.callerId], ev);
            continue;
        }
        if (EqualsCI(ev.target, "!activator")) {
            if (ev.activatorId < m_entities.size()) ApplyInput(m_entities[ev.activatorId], ev);
            continue;
        }

        if (!ev.target.empty() && ev.target.back() == '*') {
            for (auto& ent : m_entities) {
                if (ent.alive && TargetNameMatches(ev.target, ent.targetName)) {
                    ApplyInput(ent, ev);
                }
            }
        } else {
            const auto it = m_targetIndex.find(ToLowerAscii(ev.target));
            if (it != m_targetIndex.end()) {
                for (uint32_t id : it->second) {
                    if (id < m_entities.size() && m_entities[id].alive) {
                        ApplyInput(m_entities[id], ev);
                    }
                }
            }
        }
    }
}

void SimWorld::Step(double dt) {
    if (dt <= 0.0) return;

    m_prevSimTime = m_simTime;
    m_simTime += dt;
    m_tickIndex += 1u;

    // 1. Save previous world transforms for smooth Render-thread interpolation
    for (auto& ent : m_entities) {
        ent.prevWorldOrigin = ent.worldOrigin;
        ent.prevWorldRot = ent.currWorldRot;
    }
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
    }

    // 2. Drain ready Entity I/O events (min-heap, FIFO tie-breaking, bounded per tick)
    uint32_t processed = 0;
    DrainReadyEvents(processed);

    // 2b. Advance EnTT stress orbit entities & lights
    RunStressMotionSystem(dt);

    // 3. Advance active entity behaviors (timers, doors, rotators, tracktrains)
    const float fdt = static_cast<float>(dt);
    for (auto& ent : m_entities) {
        if (!ent.alive) continue;

        switch (ent.kind) {
        case SimEntityKind::LogicTimer:
            if (ent.enabled && m_simTime + 1e-6 >= ent.timerNextFireAt) {
                m_ioQueue.FireOutputList(m_simTime, ent.id, ent.id, ent.outputs, "OnTimer");
                const float interval = ent.timerUseRandom
                    ? (ent.timerLower + (ent.timerUpper - ent.timerLower) * (static_cast<float>(NextRandom()) / 4294967296.0f))
                    : ent.timerRefire;
                ent.timerNextFireAt = m_simTime + std::max(0.05f, interval);
            }
            break;

        case SimEntityKind::FuncDoor: {
            if (ent.doorAutoCloseAt >= 0.0 && m_simTime >= ent.doorAutoCloseAt) {
                ent.doorTarget = 0.0f;
                ent.doorAutoCloseAt = -1.0;
            }
            const float travel = glm::length(ent.doorOpenPos - ent.doorClosedPos);
            if (travel > 1e-3f && std::abs(ent.doorProgress - ent.doorTarget) > 1e-5f) {
                const float step = (ent.doorSpeed * fdt) / travel;
                if (ent.doorProgress < ent.doorTarget) {
                    ent.doorProgress = std::min(ent.doorTarget, ent.doorProgress + step);
                    if (ent.doorProgress >= 1.0f - 1e-5f) {
                        m_ioQueue.FireOutputList(m_simTime, ent.id, ent.id, ent.outputs, "OnFullyOpen");
                        if (ent.doorWait > 0.0f) ent.doorAutoCloseAt = m_simTime + ent.doorWait;
                    }
                } else {
                    ent.doorProgress = std::max(ent.doorTarget, ent.doorProgress - step);
                    if (ent.doorProgress <= 1e-5f) {
                        m_ioQueue.FireOutputList(m_simTime, ent.id, ent.id, ent.outputs, "OnFullyClosed");
                    }
                }
                ent.origin = glm::mix(ent.doorClosedPos, ent.doorOpenPos, ent.doorProgress);
            }
            break;
        }

        case SimEntityKind::FuncDoorRotating: {
            if (ent.doorAutoCloseAt >= 0.0 && m_simTime >= ent.doorAutoCloseAt) {
                ent.doorTarget = 0.0f;
                ent.doorAutoCloseAt = -1.0;
            }
            const float travel = std::abs(ent.doorRotDistanceDeg);
            if (travel > 1e-3f && std::abs(ent.doorProgress - ent.doorTarget) > 1e-5f) {
                const float step = (ent.doorSpeed * fdt) / travel;
                if (ent.doorProgress < ent.doorTarget) {
                    ent.doorProgress = std::min(ent.doorTarget, ent.doorProgress + step);
                    if (ent.doorProgress >= 1.0f - 1e-5f) {
                        m_ioQueue.FireOutputList(m_simTime, ent.id, ent.id, ent.outputs, "OnFullyOpen");
                        if (ent.doorWait > 0.0f) ent.doorAutoCloseAt = m_simTime + ent.doorWait;
                    }
                } else {
                    ent.doorProgress = std::max(ent.doorTarget, ent.doorProgress - step);
                    if (ent.doorProgress <= 1e-5f) {
                        m_ioQueue.FireOutputList(m_simTime, ent.id, ent.id, ent.outputs, "OnFullyClosed");
                    }
                }
                const float angleRad = glm::radians(ent.doorRotDistanceDeg * ent.doorProgress);
                ent.localQuat = glm::normalize(ent.doorClosedRot * glm::angleAxis(angleRad, ent.doorRotAxisLocal));
                ent.angles = QuatToQAngle(ent.localQuat);
            }
            break;
        }

        case SimEntityKind::FuncRotating:
            if (ent.rotActive && std::abs(ent.rotSpeed) > 1e-4f) {
                const float deltaRad = glm::radians(ent.rotSpeed * fdt);
                ent.localQuat = glm::normalize(ent.localQuat * glm::angleAxis(deltaRad, ent.rotAxisLocal));
                ent.angles = QuatToQAngle(ent.localQuat);
            }
            break;

        case SimEntityKind::FuncTracktrain:
            if (std::abs(ent.trainSpeed) > 1e-4f) {
                float rem = std::abs(ent.trainSpeed) * fdt;
                for (uint32_t hops = 0; hops < 4u && rem > 1e-4f; ++hops) {
                    const bool forward = (ent.trainSpeed >= 0.0f);
                    uint32_t goalId = forward ? ent.trainNextTrackId :
                        ((ent.trainCurrentTrackId < m_entities.size()) ? m_entities[ent.trainCurrentTrackId].prevTrackId : kInvalidEntityId);
                    if (goalId == kInvalidEntityId || goalId >= m_entities.size()) {
                        ent.trainSpeed = 0.0f;
                        break;
                    }
                    SimEntityState& node = m_entities[goalId];
                    const glm::vec3 goal = node.origin + glm::vec3(0.0f, 0.0f, ent.trainHeight);
                    const glm::vec3 delta = goal - ent.origin;
                    const float dist = glm::length(delta);
                    if (dist <= rem) {
                        ent.origin = goal;
                        rem -= dist;
                        if (ent.trainOrientationType != 0 && dist > 1e-3f) {
                            const glm::vec3 orientDir = forward ? (delta / dist) : (-delta / dist);
                            ent.angles = DirectionToQAngle(orientDir);
                        }
                        ent.trainCurrentTrackId = goalId;
                        m_ioQueue.FireOutputList(m_simTime, ent.id, node.id, node.outputs, "OnPass");
                        if (auto spd = FindProp(node, "speed").and_then(ParseFloat); spd && *spd > 0.0f) {
                            ent.trainSpeed = (ent.trainSpeed >= 0.0f ? 1.0f : -1.0f) * (*spd);
                        }
                        if (auto nextName = FindProp(node, "target"); nextName && !nextName->empty()) {
                            ent.trainNextTrackId = FindFirstEntityByTarget(*nextName);
                        } else {
                            ent.trainNextTrackId = kInvalidEntityId;
                            if (forward) {
                                ent.trainSpeed = 0.0f;
                                break;
                            }
                        }
                        if (!forward && node.prevTrackId == kInvalidEntityId) {
                            ent.trainSpeed = 0.0f;
                            break;
                        }
                    } else {
                        const glm::vec3 dir = delta / dist;
                        ent.origin += dir * rem;
                        if (ent.trainOrientationType != 0) {
                            ent.angles = DirectionToQAngle(forward ? dir : -dir);
                        }
                        rem = 0.0f;
                    }
                }
            }
            break;

        case SimEntityKind::EnvFogController:
            if (ent.fogLerpStartTime >= 0.0 && ent.fogLerpDuration > 1e-4f) {
                const float t = std::clamp(static_cast<float>((m_simTime - ent.fogLerpStartTime) / ent.fogLerpDuration), 0.0f, 1.0f);
                ent.fogStart = glm::mix(ent.fogFromStartDist, ent.fogLerpStartDist, t);
                ent.fogEnd = glm::mix(ent.fogFromEndDist, ent.fogLerpEndDist, t);
                ent.fogMaxDensity = glm::mix(ent.fogFromMaxDensity, ent.fogLerpMaxDensity, t);
                ent.fogColor = glm::mix(ent.fogFromColor, ent.fogLerpColor, t);
                ent.fogColor2 = glm::mix(ent.fogFromColor2, ent.fogLerpColor2, t);
                if (t >= 1.0f) ent.fogLerpStartTime = -1.0;
            }
            break;

        default:
            break;
        }
    }

    // 3b. Drain 0-delay outputs queued by timers/doors/tracks on this same tick.
    DrainReadyEvents(processed);

    // 4. Resolve parent->child transform hierarchy, sync EnTT transforms, evaluate light styles, and update snapshots
    ResolveHierarchy();
    SyncEcsTransforms();
    RunLightStyleSystem();
    UpdateCameraSnapshot();
    if (m_activeFogId != kInvalidEntityId && m_activeFogId < m_entities.size()) {
        const SimEntityState& f = m_entities[m_activeFogId];
        m_fog = FogSnapshot{
            true, f.fogEnabled, f.fogBlend, f.fogRadial,
            f.fogColor, f.fogColor2, f.fogDir,
            f.fogStart, f.fogEnd, f.fogMaxDensity, f.fogFarZ
        };
    }
    if (m_activeTonemapId != kInvalidEntityId && m_activeTonemapId < m_entities.size()) {
        const SimEntityState& t = m_entities[m_activeTonemapId];
        m_tonemap = TonemapSnapshot{
            true, t.autoExposureMin, t.autoExposureMax, t.tonemapRate, t.bloomScale
        };
    }
}

void SimWorld::WriteSnapshot(SimSnapshot& outSnapshot) const {
    outSnapshot.prevSimTime = m_prevSimTime;
    outSnapshot.simTime = m_simTime;
    outSnapshot.tickIndex = m_tickIndex;
    outSnapshot.camera = m_camera;
    outSnapshot.fog = m_fog;
    outSnapshot.tonemap = m_tonemap;

    outSnapshot.transforms.resize(m_renderTrackedIds.size());
    for (size_t i = 0; i < m_renderTrackedIds.size(); ++i) {
        const SimEntityState& ent = m_entities[m_renderTrackedIds[i]];
        EntityRenderTransform& dst = outSnapshot.transforms[i];
        dst.entityId = ent.id;
        dst.prevPos = ent.prevWorldOrigin;
        dst.currPos = ent.worldOrigin;
        dst.prevRot = ent.prevWorldRot;
        dst.currRot = ent.currWorldRot;
        dst.visible = ent.alive && ent.visible;
        dst.bodyGroup = ent.bodyGroup;
    }

    outSnapshot.sprites.resize(m_spriteIds.size());
    for (size_t i = 0; i < m_spriteIds.size(); ++i) {
        const SimEntityState& ent = m_entities[m_spriteIds[i]];
        SpriteSnapshot& dst = outSnapshot.sprites[i];
        dst.entityId = ent.id;
        dst.prevPos = ent.prevWorldOrigin;
        dst.currPos = ent.worldOrigin;
        dst.color = ent.spriteColor;
        dst.alpha = ent.spriteAlpha;
        dst.scale = ent.spriteScale;
        dst.visible = ent.alive && ent.visible && ent.spriteRenderMode != 10 && ent.spriteAlpha > 0.0f && ent.spriteScale > 0.0f;
        dst.renderMode = ent.spriteRenderMode;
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
}

void SimWorld::SyncEcsTransforms() {
    for (const auto& ent : m_entities) {
        const auto hIt = m_entityHandles.find(ent.id);
        if (hIt == m_entityHandles.end()) continue;
        const entt::entity handle = hIt->second;
        if (auto* lt = m_registry.try_get<ecs::LocalTransform>(handle)) {
            lt->origin = ent.origin;
            lt->angles = ent.angles;
            lt->localQuat = ent.localQuat;
            lt->useLocalQuat = ent.useLocalQuat;
        }
        if (auto* wt = m_registry.try_get<ecs::WorldTransform>(handle)) {
            wt->pos = ent.worldOrigin;
            wt->angles = ent.worldAngles;
            wt->rot = ent.currWorldRot;
        }
        if (auto* vis = m_registry.try_get<ecs::Visibility>(handle)) {
            vis->alive = ent.alive;
            vis->enabled = ent.enabled;
            vis->visible = ent.visible;
            vis->bodyGroup = ent.bodyGroup;
        }
    }
}

void SimWorld::RunLightStyleSystem() {
    auto view = m_registry.view<ecs::LightComponent, ecs::LightStyle>();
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

        // Golden-ratio hue distribution for colorful stress testing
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
        m_registry.emplace<ecs::LightStyle>(e, ecs::LightStyle{ 0, {}, 1.0f });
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
        m_registry.emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, false, 0u });
        m_entityHandles[id] = e;
    }
}

} // namespace slw::sim
