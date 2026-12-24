#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct EntityProperty {
    std::string key;
    std::string value;
};

struct EntityOutput {
    std::string outputName; // e.g. "OnMapSpawn"
    std::string target;
    std::string input;
    std::string parameter;
    float delay = 0.0f;
    int32_t timesToFire = -1; // -1 = infinite
};

struct Entity {
    std::vector<EntityProperty> properties;
    std::vector<EntityOutput> outputs;

    // Case-insensitive lookup for the first matching key.
    [[nodiscard]] std::optional<std::string_view> FindString(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<int32_t> FindInt(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<float> FindFloat(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<glm::vec3> FindVec3(std::string_view key) const noexcept;

    [[nodiscard]] std::string_view ClassName() const noexcept;
    [[nodiscard]] std::string_view TargetName() const noexcept;
    [[nodiscard]] std::string_view Model() const noexcept;
    [[nodiscard]] glm::vec3 Origin() const noexcept;
    [[nodiscard]] glm::vec3 Angles() const noexcept;
};

struct EntityList {
    std::vector<Entity> entities;

    // Returns all entities whose classname matches (case-insensitive).
    [[nodiscard]] std::vector<const Entity*> FindByClassName(std::string_view className) const;

    // Returns first entity whose targetname matches (case-insensitive), or nullptr.
    [[nodiscard]] const Entity* FindByTargetName(std::string_view targetName) const noexcept;
};

struct ResolvedCamera {
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov43 = 75.0f;      // Source 4:3 horizontal FOV in degrees (from env_zoom or point_viewcontrol)
    bool hasTarget = false;
    bool fovFromEnvZoom = false;
};

struct SkyCameraInfo {
    glm::vec3 origin{ 0.0f };
    float scale = 16.0f;
    bool fogEnabled = false;
    bool fogBlend = false;
    bool fogRadial = false;
    glm::vec3 fogColor{ 1.0f };
    glm::vec3 fogColor2{ 1.0f };
    glm::vec3 fogDir{ 1.0f, 0.0f, 0.0f };
    float fogStart = 0.0f;
    float fogEnd = 0.0f;
    float fogMaxDensity = 1.0f;
};

struct FogControllerInfo {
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
};

struct StaticBrushEntity {
    uint32_t entityIndex = 0; // Index into EntityList::entities (matches SimWorld entity ID)
    std::string className;
    std::string targetName;
    uint32_t modelIndex = 0; // Index into BspFile::models (>= 1)
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    bool startDisabled = false;
    int32_t renderMode = 0;
    int32_t renderAmt = 255;
};

// Parses BSP LUMP_ENTITIES text into structured entities and Entity I/O outputs.
// Handles both ESC (0x1B) and comma-delimited I/O output records.
[[nodiscard]] Result<EntityList> ParseEntityLump(std::string_view entityText);

// Resolves initial camera per Spec v3.1 Section 6.5 & Phase 0 S3 findings:
// - Reads first point_viewcontrol; if 'target' is set, computes QAngle looking at target entity.
// - Reads FOV from point_viewcontrol or env_zoom (when triggered via OnMapSpawn -> Zoom or present).
[[nodiscard]] std::optional<ResolvedCamera> ResolveInitialCamera(const EntityList& list) noexcept;

// Extracts 3D skybox parameters from sky_camera if present.
[[nodiscard]] std::optional<SkyCameraInfo> ExtractSkyCamera(const EntityList& list) noexcept;

// Extracts initial world fog parameters from env_fog_controller if present.
[[nodiscard]] std::optional<FogControllerInfo> ExtractFogController(const EntityList& list) noexcept;

// Extracts all env_cubemap world origins in declaration order.
[[nodiscard]] std::vector<glm::vec3> ExtractEnvCubemaps(const EntityList& list);

struct MapLightInfo {
    uint32_t entityIndex = 0; // Index into EntityList::entities
    std::string className;
    std::string targetName;
    uint8_t kind = 0; // 0 = Point, 1 = Spot, 2 = Directional
    glm::vec3 origin{ 0.0f };
    glm::vec3 dir{ 0.0f, 0.0f, -1.0f }; // Normalized direction FROM light (for Spot)
    glm::vec3 linearColor{ 1.0f };
    float intensity = 1.0f;
    float radius = 256.0f;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    float stopDot = 0.7071f;
    float stopDot2 = 0.5f;
    float spotExponent = 1.0f;
    int32_t styleIndex = 0;
    std::string customPattern;
    bool bakedInLightmap = false;
    bool startsOn = true;
};

// Extracts HL2 light entities (light, light_spot, light_dynamic, point_spotlight).
[[nodiscard]] std::vector<MapLightInfo> ExtractMapLights(const EntityList& list);

// Extracts brush entities referencing LUMP_MODELS (*1..*N).
// Excludes non-rendered volume classes (trigger_*, func_areaportal*, func_occluder, func_clip*).
[[nodiscard]] std::vector<StaticBrushEntity> CollectRenderableBrushEntities(const EntityList& list);

} // namespace slw::formats
