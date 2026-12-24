#include "slw/formats/entity.hpp"

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>

namespace slw::formats {

namespace {

bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

bool StartsWithIgnoreCase(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    return EqualsIgnoreCase(s.substr(0, prefix.size()), prefix);
}

std::string_view TrimAscii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::optional<int32_t> ParseIntValue(std::string_view s) noexcept {
    s = TrimAscii(s);
    if (s.empty()) return std::nullopt;
    int32_t val = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), val);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) {
        return std::nullopt;
    }
    return val;
}

std::optional<float> ParseFloatValue(std::string_view s) noexcept {
    s = TrimAscii(s);
    if (s.empty()) return std::nullopt;
    // Use strtof on a small null-terminated copy for universal portability across libstdc++/MSVC.
    if (s.size() >= 64) return std::nullopt;
    char buf[64]{};
    std::copy(s.begin(), s.end(), buf);
    char* endPtr = nullptr;
    const float val = std::strtof(buf, &endPtr);
    if (endPtr == buf || *endPtr != '\0' || !std::isfinite(val)) {
        return std::nullopt;
    }
    return val;
}

std::optional<glm::vec3> ParseVec3Value(std::string_view s) noexcept {
    glm::vec3 out{ 0.0f };
    size_t pos = 0;
    for (int comp = 0; comp < 3; ++comp) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
        if (pos >= s.size()) return std::nullopt;
        const size_t start = pos;
        while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t') ++pos;
        auto f = ParseFloatValue(s.substr(start, pos - start));
        if (!f) return std::nullopt;
        out[comp] = *f;
    }
    return out;
}

std::optional<EntityOutput> TryParseEntityOutput(std::string_view key, std::string_view value) {
    char sep = '\0';
    if (value.find('\x1b') != std::string_view::npos) {
        sep = '\x1b';
    } else if ((StartsWithIgnoreCase(key, "on") || EqualsIgnoreCase(key, "OutValue")) &&
               value.find(',') != std::string_view::npos) {
        sep = ',';
    } else {
        return std::nullopt;
    }

    std::string_view parts[5]{};
    size_t partIdx = 0;
    size_t start = 0;
    for (size_t i = 0; i <= value.size(); ++i) {
        if (i == value.size() || value[i] == sep) {
            if (partIdx >= 5) {
                return std::nullopt;
            }
            parts[partIdx++] = value.substr(start, i - start);
            start = i + 1;
        }
    }

    if (partIdx != 5) {
        return std::nullopt;
    }

    const auto delayOpt = ParseFloatValue(parts[3]);
    const auto timesOpt = ParseIntValue(parts[4]);
    if (!delayOpt || !timesOpt) {
        if (sep == ',') {
            return std::nullopt;
        }
    }

    EntityOutput out{};
    out.outputName = std::string(key);
    out.target = std::string(parts[0]);
    out.input = std::string(parts[1]);
    out.parameter = std::string(parts[2]);
    out.delay = delayOpt.value_or(0.0f);
    out.timesToFire = timesOpt.value_or(-1);
    return out;
}

// Converts a direction vector in Source Z-up world space to QAngle (pitch, yaw, roll=0).
// Positive pitch looks DOWN (-Z), positive yaw turns LEFT (+Y).
glm::vec3 DirectionToSourceQAngle(const glm::vec3& dir) noexcept {
    const float horizLen = std::hypot(dir.x, dir.y);
    if (horizLen < 1e-6f && std::abs(dir.z) < 1e-6f) {
        return glm::vec3(0.0f);
    }
    const float yawDeg = glm::degrees(std::atan2(dir.y, dir.x));
    const float pitchDeg = glm::degrees(std::atan2(-dir.z, horizLen));
    return glm::vec3(pitchDeg, yawDeg, 0.0f);
}

bool IsNonRenderableBrushClass(std::string_view cls) noexcept {
    return StartsWithIgnoreCase(cls, "trigger_") ||
           StartsWithIgnoreCase(cls, "func_areaportal") ||
           StartsWithIgnoreCase(cls, "func_occluder") ||
           StartsWithIgnoreCase(cls, "func_clip") ||
           StartsWithIgnoreCase(cls, "func_viscluster") ||
           StartsWithIgnoreCase(cls, "func_ladder") ||
           StartsWithIgnoreCase(cls, "func_useableladder") ||
           EqualsIgnoreCase(cls, "func_nav_blocker") ||
           EqualsIgnoreCase(cls, "func_precipitation");
}

} // namespace

std::optional<std::string_view> Entity::FindString(std::string_view key) const noexcept {
    for (const auto& prop : properties) {
        if (EqualsIgnoreCase(prop.key, key)) {
            return std::string_view(prop.value);
        }
    }
    return std::nullopt;
}

std::optional<int32_t> Entity::FindInt(std::string_view key) const noexcept {
    auto s = FindString(key);
    return s ? ParseIntValue(*s) : std::nullopt;
}

std::optional<float> Entity::FindFloat(std::string_view key) const noexcept {
    auto s = FindString(key);
    return s ? ParseFloatValue(*s) : std::nullopt;
}

std::optional<glm::vec3> Entity::FindVec3(std::string_view key) const noexcept {
    auto s = FindString(key);
    return s ? ParseVec3Value(*s) : std::nullopt;
}

std::string_view Entity::ClassName() const noexcept {
    return FindString("classname").value_or(std::string_view{});
}

std::string_view Entity::TargetName() const noexcept {
    return FindString("targetname").value_or(std::string_view{});
}

std::string_view Entity::Model() const noexcept {
    return FindString("model").value_or(std::string_view{});
}

glm::vec3 Entity::Origin() const noexcept {
    return FindVec3("origin").value_or(glm::vec3(0.0f));
}

glm::vec3 Entity::Angles() const noexcept {
    return FindVec3("angles").value_or(glm::vec3(0.0f));
}

std::vector<const Entity*> EntityList::FindByClassName(std::string_view className) const {
    std::vector<const Entity*> out;
    for (const auto& ent : entities) {
        if (EqualsIgnoreCase(ent.ClassName(), className)) {
            out.push_back(&ent);
        }
    }
    return out;
}

const Entity* EntityList::FindByTargetName(std::string_view targetName) const noexcept {
    if (targetName.empty()) return nullptr;
    for (const auto& ent : entities) {
        if (EqualsIgnoreCase(ent.TargetName(), targetName)) {
            return &ent;
        }
    }
    return nullptr;
}

Result<EntityList> ParseEntityLump(std::string_view entityText) {
    // Strip trailing NUL bytes common in LUMP_ENTITIES
    while (!entityText.empty() && entityText.back() == '\0') {
        entityText.remove_suffix(1);
    }

    EntityList list{};
    size_t pos = 0;

    auto skipWsAndComments = [&]() {
        while (pos < entityText.size()) {
            const char c = entityText[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0') {
                ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < entityText.size() && entityText[pos + 1] == '/') {
                pos += 2;
                while (pos < entityText.size() && entityText[pos] != '\n') ++pos;
                continue;
            }
            break;
        }
    };

    auto readQuoted = [&](std::string& out) -> bool {
        skipWsAndComments();
        if (pos >= entityText.size() || entityText[pos] != '"') {
            return false;
        }
        ++pos; // consume opening quote
        const size_t start = pos;
        while (pos < entityText.size() && entityText[pos] != '"') {
            ++pos;
        }
        if (pos >= entityText.size()) {
            return false; // unterminated quote
        }
        out.assign(entityText.data() + start, pos - start);
        ++pos; // consume closing quote
        return true;
    };

    while (true) {
        skipWsAndComments();
        if (pos >= entityText.size()) {
            break;
        }
        if (entityText[pos] != '{') {
            return MakeError(
                ErrorCode::InvalidFormat,
                "Unexpected character '{}' in entity lump at offset {} (expected '{{')",
                entityText[pos],
                pos);
        }
        ++pos; // consume '{'

        Entity ent{};
        while (true) {
            skipWsAndComments();
            if (pos >= entityText.size()) {
                return MakeError(ErrorCode::InvalidFormat, "Unterminated entity block '{{' in entity lump");
            }
            if (entityText[pos] == '}') {
                ++pos;
                break;
            }

            std::string key;
            std::string value;
            if (!readQuoted(key)) {
                return MakeError(ErrorCode::InvalidFormat, "Expected quoted entity key at offset {}", pos);
            }
            if (!readQuoted(value)) {
                return MakeError(ErrorCode::InvalidFormat, "Expected quoted entity value for key '{}' at offset {}", key, pos);
            }

            if (auto parsedOut = TryParseEntityOutput(key, value)) {
                ent.outputs.push_back(std::move(*parsedOut));
            }
            ent.properties.push_back(EntityProperty{ std::move(key), std::move(value) });
        }

        list.entities.push_back(std::move(ent));
    }

    return list;
}

std::optional<ResolvedCamera> ResolveInitialCamera(const EntityList& list) noexcept {
    const Entity* camEnt = nullptr;
    for (const auto& ent : list.entities) {
        if (EqualsIgnoreCase(ent.ClassName(), "point_viewcontrol")) {
            camEnt = &ent;
            break;
        }
    }
    if (!camEnt) {
        for (const auto& ent : list.entities) {
            if (EqualsIgnoreCase(ent.ClassName(), "info_player_start")) {
                camEnt = &ent;
                break;
            }
        }
    }
    if (!camEnt) {
        return std::nullopt;
    }

    ResolvedCamera cam{};
    cam.origin = camEnt->Origin();
    cam.angles = camEnt->Angles();

    if (auto targetName = camEnt->FindString("target"); targetName && !targetName->empty()) {
        if (const Entity* targetEnt = list.FindByTargetName(*targetName)) {
            const glm::vec3 dir = targetEnt->Origin() - cam.origin;
            cam.angles = DirectionToSourceQAngle(dir);
            cam.hasTarget = true;
        }
    }

    if (auto fov = camEnt->FindFloat("fov"); fov && *fov > 1.0f && *fov < 170.0f) {
        cam.fov43 = *fov;
    }

    // Phase 0 S3 finding: HL2 background maps set camera FOV via OnMapSpawn -> env_zoom.Zoom.
    std::string_view zoomedTarget;
    for (const auto& ent : list.entities) {
        for (const auto& out : ent.outputs) {
            if (EqualsIgnoreCase(out.outputName, "OnMapSpawn") && EqualsIgnoreCase(out.input, "Zoom")) {
                zoomedTarget = out.target;
                break;
            }
        }
        if (!zoomedTarget.empty()) break;
    }

    const Entity* zoomEnt = nullptr;
    if (!zoomedTarget.empty()) {
        zoomEnt = list.FindByTargetName(zoomedTarget);
    }
    if (!zoomEnt) {
        for (const auto& ent : list.entities) {
            if (EqualsIgnoreCase(ent.ClassName(), "env_zoom")) {
                zoomEnt = &ent;
                break;
            }
        }
    }

    if (zoomEnt) {
        if (auto zoomFov = zoomEnt->FindFloat("FOV"); zoomFov && *zoomFov > 1.0f && *zoomFov < 170.0f) {
            cam.fov43 = *zoomFov;
            cam.fovFromEnvZoom = true;
        }
    }

    return cam;
}

std::optional<SkyCameraInfo> ExtractSkyCamera(const EntityList& list) noexcept {
    for (const auto& ent : list.entities) {
        if (!EqualsIgnoreCase(ent.ClassName(), "sky_camera")) {
            continue;
        }

        SkyCameraInfo sky{};
        sky.origin = ent.Origin();
        sky.scale = ent.FindFloat("scale").value_or(16.0f);
        if (sky.scale <= 0.0f) sky.scale = 16.0f;
        sky.fogEnabled = ent.FindInt("fogenable").value_or(0) != 0;
        sky.fogBlend = ent.FindInt("fogblend").value_or(0) != 0;
        sky.fogRadial = ent.FindInt("fogradial").value_or(0) != 0;
        if (auto col = ent.FindVec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            sky.fogColor = (*col) / 255.0f;
        } else if (auto col2 = ent.FindVec3("fogcolor")) {
            sky.fogColor = (*col2) / 255.0f;
        }
        if (auto col = ent.FindVec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            sky.fogColor2 = (*col) / 255.0f;
        } else if (auto col2 = ent.FindVec3("fogcolor2")) {
            sky.fogColor2 = (*col2) / 255.0f;
        }
        if (auto d = ent.FindVec3("fogdir")) {
            const float len = glm::length(*d);
            if (len > 1e-4f) sky.fogDir = (*d) / len;
        }
        sky.fogStart = ent.FindFloat("fogstart").value_or(0.0f);
        sky.fogEnd = ent.FindFloat("fogend").value_or(0.0f);
        sky.fogMaxDensity = std::clamp(ent.FindFloat("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
        return sky;
    }
    return std::nullopt;
}

std::optional<FogControllerInfo> ExtractFogController(const EntityList& list) noexcept {
    for (const auto& ent : list.entities) {
        if (!EqualsIgnoreCase(ent.ClassName(), "env_fog_controller")) {
            continue;
        }

        FogControllerInfo fog{};
        fog.enabled = ent.FindInt("fogenable").value_or(0) != 0;
        fog.blend = ent.FindInt("fogblend").value_or(0) != 0;
        fog.radial = ent.FindInt("fogradial").value_or(0) != 0;
        if (auto col = ent.FindVec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            fog.color = (*col) / 255.0f;
        } else if (auto col2 = ent.FindVec3("fogcolor")) {
            fog.color = (*col2) / 255.0f;
        }
        if (auto col = ent.FindVec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            fog.color2 = (*col) / 255.0f;
        } else if (auto col2 = ent.FindVec3("fogcolor2")) {
            fog.color2 = (*col2) / 255.0f;
        }
        if (auto d = ent.FindVec3("fogdir")) {
            const float len = glm::length(*d);
            if (len > 1e-4f) fog.dir = (*d) / len;
        }
        fog.start = ent.FindFloat("fogstart").value_or(512.0f);
        fog.end = ent.FindFloat("fogend").value_or(20000.0f);
        fog.maxDensity = std::clamp(ent.FindFloat("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
        fog.farZ = ent.FindFloat("farz").value_or(-1.0f);
        return fog;
    }
    return std::nullopt;
}

std::vector<glm::vec3> ExtractEnvCubemaps(const EntityList& list) {
    std::vector<glm::vec3> out;
    for (const auto& ent : list.entities) {
        if (EqualsIgnoreCase(ent.ClassName(), "env_cubemap")) {
            out.push_back(ent.Origin());
        }
    }
    return out;
}

std::vector<MapLightInfo> ExtractMapLights(const EntityList& list) {
    auto srgbToLinear = [](const glm::vec3& c) noexcept {
        return glm::pow(glm::clamp(c, glm::vec3(0.0f), glm::vec3(1.0f)), glm::vec3(2.2f));
    };
    auto parseLightColorBrightness = [&](std::string_view text, glm::vec3& outLinearCol, float& outIntensity) {
        float vals[4] = { 255.0f, 255.0f, 255.0f, 200.0f };
        size_t p = 0;
        for (int k = 0; k < 4; ++k) {
            while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == ',')) ++p;
            if (p >= text.size()) break;
            size_t end = p;
            while (end < text.size() && text[end] != ' ' && text[end] != '\t' && text[end] != ',') ++end;
            float parsed = 0.0f;
            auto [ptr, ec] = std::from_chars(text.data() + p, text.data() + end, parsed);
            if (ec == std::errc() && ptr != text.data() + p && std::isfinite(parsed)) {
                vals[k] = parsed;
            }
            p = end;
        }
        outLinearCol = srgbToLinear(glm::vec3(vals[0], vals[1], vals[2]) / 255.0f);
        outIntensity = std::max(0.0f, vals[3] / 255.0f);
    };
    auto computeLightRadius = [](float intensity, float c, float l, float q, float explicitDist) noexcept {
        if (explicitDist > 1.0f && std::isfinite(explicitDist)) {
            return std::clamp(explicitDist, 64.0f, 4096.0f);
        }
        constexpr float kCutoff = 0.01f;
        const float targetDenom = std::max(intensity / kCutoff, 1.0f);
        if (q > 1e-6f) {
            const float disc = l * l - 4.0f * q * (c - targetDenom);
            if (disc > 0.0f) {
                const float r = (-l + std::sqrt(disc)) / (2.0f * q);
                return std::clamp(r, 64.0f, 4096.0f);
            }
        } else if (l > 1e-6f) {
            const float r = (targetDenom - c) / l;
            return std::clamp(r, 64.0f, 4096.0f);
        }
        return 512.0f;
    };

    std::vector<MapLightInfo> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        const std::string_view cls = ent.ClassName();
        const bool isPoint = EqualsIgnoreCase(cls, "light");
        const bool isSpot = EqualsIgnoreCase(cls, "light_spot");
        const bool isDyn = EqualsIgnoreCase(cls, "light_dynamic");
        const bool isPointSpot = EqualsIgnoreCase(cls, "point_spotlight");
        if (!isPoint && !isSpot && !isDyn && !isPointSpot) {
            continue;
        }

        MapLightInfo info{};
        info.entityIndex = static_cast<uint32_t>(i);
        info.className = std::string(cls);
        info.targetName = std::string(ent.TargetName());
        info.origin = ent.Origin();
        info.styleIndex = ent.FindInt("style").value_or(0);
        if (auto pat = ent.FindString("pattern")) {
            info.customPattern = std::string(*pat);
        }
        const int32_t spawnFlags = ent.FindInt("spawnflags").value_or(0);
        // Source light/light_spot SF_LIGHT_START_OFF = 1; point_spotlight SF_START_ON = 1.
        if (isPointSpot) {
            info.startsOn = (spawnFlags & 1) != 0;
        } else {
            info.startsOn = (spawnFlags & 1) == 0;
        }

        // Color & intensity
        if (auto hdrLight = ent.FindString("_lightHDR"); hdrLight && !hdrLight->empty() && *hdrLight != "-1 -1 -1 1") {
            parseLightColorBrightness(*hdrLight, info.linearColor, info.intensity);
        } else if (auto lightStr = ent.FindString("_light")) {
            parseLightColorBrightness(*lightStr, info.linearColor, info.intensity);
        } else if (auto col = ent.FindVec3("rendercolor")) {
            info.linearColor = srgbToLinear((*col) / 255.0f);
            info.intensity = isDyn ? std::max(0.1f, ent.FindFloat("brightness").value_or(2.0f)) : 1.0f;
        }

        if (isDyn) {
            // light_dynamic brightness is an exponent-like scale (default 0..5); 0 means off.
            const float bright = ent.FindFloat("brightness").value_or(1.0f);
            if (bright > 0.0f && std::isfinite(bright)) {
                info.intensity = std::clamp(std::pow(2.0f, bright * 0.5f), 0.1f, 16.0f);
            } else {
                info.intensity = 0.0f;
            }
        }

        // Attenuation & radius (default quadratic=1 if all zero to prevent division by zero)
        info.constantAttn = std::max(0.0f, ent.FindFloat("_constant_attn").value_or(0.0f));
        info.linearAttn = std::max(0.0f, ent.FindFloat("_linear_attn").value_or(0.0f));
        info.quadraticAttn = std::max(0.0f, ent.FindFloat("_quadratic_attn").value_or(0.0f));
        if (info.constantAttn <= 1e-6f && info.linearAttn <= 1e-6f && info.quadraticAttn <= 1e-6f) {
            info.quadraticAttn = 1.0f;
        }

        float explicitDist = ent.FindFloat("_zero_percent_distance").value_or(0.0f);
        if (explicitDist <= 0.0f) explicitDist = ent.FindFloat("distance").value_or(0.0f);
        if (isPointSpot && explicitDist <= 0.0f) explicitDist = ent.FindFloat("spotlightlength").value_or(500.0f);
        info.radius = computeLightRadius(info.intensity, info.constantAttn, info.linearAttn, info.quadraticAttn, explicitDist);

        // Direction & cone angles for spotlights
        const float outerDeg = ent.FindFloat("_cone").value_or(isSpot ? 45.0f : (isPointSpot ? 35.0f : 0.0f));
        if (isSpot || isPointSpot || (isDyn && outerDeg > 0.0f && outerDeg < 180.0f)) {
            info.kind = 1; // Spot
            glm::vec3 angles = ent.Angles();
            if (auto pitchKey = ent.FindFloat("pitch")) {
                angles.x = -(*pitchKey); // Source light_spot 'pitch' is positive=up, QAngle pitch is positive=down
            }
            const float pRad = glm::radians(angles.x);
            const float yRad = glm::radians(angles.y);
            const glm::vec3 fwd(
                std::cos(pRad) * std::cos(yRad),
                std::cos(pRad) * std::sin(yRad),
                -std::sin(pRad));
            const float len = glm::length(fwd);
            info.dir = (len > 1e-4f) ? (fwd / len) : glm::vec3(0.0f, 0.0f, -1.0f);

            const float clampedOuter = std::clamp(outerDeg, 1.0f, 89.0f);
            const float rawInner = ent.FindFloat("_inner_cone").value_or(clampedOuter * 0.7f);
            const float clampedInner = std::clamp(rawInner, 0.5f, clampedOuter - 0.1f);
            info.stopDot = std::cos(glm::radians(clampedInner));
            info.stopDot2 = std::cos(glm::radians(clampedOuter));
            info.spotExponent = std::max(0.0f, ent.FindFloat("_exponent").value_or(1.0f));
        } else {
            info.kind = 0; // Point
        }

        // Unnamed style==0 light/light_spot entities are baked into BSP lightmaps & WorldLights.
        info.bakedInLightmap = (isPoint || isSpot) && info.styleIndex == 0 && info.targetName.empty();
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<StaticBrushEntity> CollectRenderableBrushEntities(const EntityList& list) {
    std::vector<StaticBrushEntity> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        const std::string_view cls = ent.ClassName();
        if (cls.empty() || EqualsIgnoreCase(cls, "worldspawn") || IsNonRenderableBrushClass(cls)) {
            continue;
        }

        const std::string_view model = ent.Model();
        if (model.size() < 2 || model.front() != '*') {
            continue;
        }
        const auto idxOpt = ParseIntValue(model.substr(1));
        if (!idxOpt || *idxOpt <= 0) {
            continue;
        }

        StaticBrushEntity brush{};
        brush.entityIndex = static_cast<uint32_t>(i);
        brush.className = std::string(cls);
        brush.targetName = std::string(ent.TargetName());
        brush.modelIndex = static_cast<uint32_t>(*idxOpt);
        brush.origin = ent.Origin();
        brush.angles = ent.Angles();
        brush.startDisabled = ent.FindInt("StartDisabled").value_or(0) != 0;
        brush.renderMode = ent.FindInt("rendermode").value_or(0);
        brush.renderAmt = ent.FindInt("renderamt").value_or(255);
        out.push_back(std::move(brush));
    }
    return out;
}

} // namespace slw::formats
