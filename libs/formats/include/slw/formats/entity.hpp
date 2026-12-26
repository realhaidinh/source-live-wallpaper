#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <array>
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
    std::string output_name; // e.g. "OnMapSpawn"
    std::string target;
    std::string input;
    std::string parameter;
    float delay = 0.0f;
    int32_t times_to_fire = -1; // -1 = infinite
};

struct Entity {
    std::vector<EntityProperty> properties;
    std::vector<EntityOutput> outputs;

    // Case-insensitive lookup for the first matching key.
    [[nodiscard]] std::optional<std::string_view> find_string(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<int32_t> find_int(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<float> find_float(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<glm::vec3> find_vec3(std::string_view key) const noexcept;

    [[nodiscard]] std::string_view class_name() const noexcept;
    [[nodiscard]] std::string_view target_name() const noexcept;
    [[nodiscard]] std::string_view model() const noexcept;
    [[nodiscard]] glm::vec3 origin() const noexcept;
    [[nodiscard]] glm::vec3 angles() const noexcept;
};

struct EntityList {
    std::vector<Entity> entities;

    // Returns all entities whose classname matches (case-insensitive).
    [[nodiscard]] std::vector<const Entity*> find_by_class_name(std::string_view class_name) const;

    // Returns first entity whose targetname matches (case-insensitive), or nullptr.
    [[nodiscard]] const Entity* find_by_target_name(std::string_view target_name) const noexcept;
};

struct ResolvedCamera {
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov43 = 75.0f;      // Source 4:3 horizontal FOV in degrees (from env_zoom or point_viewcontrol)
    bool has_target = false;
    bool fov_from_env_zoom = false;
};

struct MonitorCamera {
    uint32_t monitor_entity_index = 0;
    uint32_t camera_entity_index = 0;
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    float fov = 90.0f;
    uint32_t resolution = 256;
    bool start_disabled = false;
};

// Resolve func_monitor targets to point_camera entities in map order.
[[nodiscard]] std::vector<MonitorCamera> resolve_monitor_cameras(const EntityList& list);

struct SkyCameraInfo {
    glm::vec3 origin{ 0.0f };
    float scale = 16.0f;
    bool fog_enabled = false;
    bool fog_blend = false;
    bool fog_radial = false;
    glm::vec3 fog_color{ 1.0f };
    glm::vec3 fog_color2{ 1.0f };
    glm::vec3 fog_dir{ 1.0f, 0.0f, 0.0f };
    float fog_start = 0.0f;
    float fog_end = 0.0f;
    float fog_max_density = 1.0f;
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
    float max_density = 1.0f;
    float far_z = -1.0f;
};

struct StaticBrushEntity {
    uint32_t entity_index = 0; // Index into EntityList::entities (matches SimWorld entity ID)
    std::string class_name;
    std::string target_name;
    uint32_t model_index = 0; // Index into BspFile::models (>= 1)
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    bool start_disabled = false;
    int32_t render_mode = 0;
    int32_t render_amt = 255;
};

// Parses BSP LUMP_ENTITIES text into structured entities and Entity I/O outputs.
// Handles both ESC (0x1B) and comma-delimited I/O output records.
[[nodiscard]] Result<EntityList> parse_entity_lump(std::string_view entity_text);

// Resolves initial camera per Spec v3.1 Section 6.5 & Phase 0 S3 findings:
// - Reads first point_viewcontrol; if 'target' is set, computes QAngle looking at target entity.
// - Reads FOV from point_viewcontrol or env_zoom (when triggered via OnMapSpawn -> Zoom or present).
[[nodiscard]] std::optional<ResolvedCamera> resolve_initial_camera(const EntityList& list) noexcept;

// Extracts 3D skybox parameters from sky_camera if present.
[[nodiscard]] std::optional<SkyCameraInfo> extract_sky_camera(const EntityList& list) noexcept;

// Extracts initial world fog parameters from env_fog_controller if present.
[[nodiscard]] std::optional<FogControllerInfo> extract_fog_controller(const EntityList& list) noexcept;

// Extracts all env_cubemap world origins in declaration order.
[[nodiscard]] std::vector<glm::vec3> extract_env_cubemaps(const EntityList& list);

struct MapLightInfo {
    uint32_t entity_index = 0; // Index into EntityList::entities
    std::string class_name;
    std::string target_name;
    uint8_t kind = 0; // 0 = Point, 1 = Spot, 2 = Directional
    glm::vec3 origin{ 0.0f };
    glm::vec3 dir{ 0.0f, 0.0f, -1.0f }; // Normalized direction FROM light (for Spot)
    glm::vec3 linear_color{ 1.0f };
    float intensity = 1.0f;
    float radius = 256.0f;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    float stop_dot = 0.7071f;
    float stop_dot2 = 0.5f;
    float spot_exponent = 1.0f;
    int32_t style_index = 0;
    std::string custom_pattern;
    bool baked_in_lightmap = false;
    bool starts_on = true;
};

// Extracts HL2 light entities (light, light_spot, light_dynamic, point_spotlight).
[[nodiscard]] std::vector<MapLightInfo> extract_map_lights(const EntityList& list);

// Extracts brush entities referencing LUMP_MODELS (*1..*N).
// Excludes non-rendered volume classes (trigger_*, func_areaportal*, func_occluder, func_clip*).
[[nodiscard]] std::vector<StaticBrushEntity> collect_renderable_brush_entities(const EntityList& list);

inline constexpr uint32_t k_ambient_sf_play_everywhere = 1u;
inline constexpr uint32_t k_ambient_sf_start_silent = 16u;
inline constexpr uint32_t k_ambient_sf_is_not_looped = 32u;

struct AmbientGenericInfo {
    uint32_t entity_index = 0; // Index into EntityList::entities
    std::string target_name;
    std::string message; // Soundscript name or raw wave path
    std::string source_entity_name;
    glm::vec3 origin{ 0.0f };
    float radius = 1250.0f;
    float volume = 1.0f; // Normalized from Hammer 'health' (0..10 -> 0..1)
    float fade_in_secs = 0.0f;
    float fade_out_secs = 0.0f;
    float pitch = 100.0f;
    float pitch_start = 100.0f;
    uint32_t spawnflags = 0;
};

struct SoundscapeEntityInfo {
    uint32_t entity_index = 0; // Index into EntityList::entities
    std::string target_name;
    std::string soundscape_name;        // Resolved script name (even for env_soundscape_proxy)
    std::string main_soundscape_target; // Original MainSoundscapeName for proxies
    bool is_proxy = false;
    glm::vec3 origin{ 0.0f };
    float radius = 128.0f; // < 0 means infinite
    bool start_disabled = false;
    std::array<std::string, 8> position_targets{};
};

// Extracts all ambient_generic entities.
[[nodiscard]] std::vector<AmbientGenericInfo> extract_ambient_generics(const EntityList& list);

// Extracts env_soundscape and env_soundscape_proxy entities.
// Dereferences proxy MainSoundscapeName chains (depth <= 8), inherits unset position0..7 slots,
// and drops cyclic or dangling proxies with a warning.
[[nodiscard]] std::vector<SoundscapeEntityInfo> extract_soundscapes(const EntityList& list);

struct ColorCorrectionInfo {
    uint32_t entity_index = 0;
    std::string target_name;
    std::string filename; // Source .raw LUT path (if specified)
    glm::vec3 origin{ 0.0f };
    float min_falloff = 0.0f;
    float max_falloff = -1.0f; // < 0 = global
    float max_weight = 1.0f;
    bool start_disabled = false;
};

struct ProjectedTextureInfo {
    uint32_t entity_index = 0;
    std::string target_name;
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    float light_fov = 90.0f;
    float near_z = 4.0f;
    float far_z = 750.0f;
    glm::vec3 linear_color{ 1.0f };
    float intensity = 1.0f;
    std::string texture_name;
    bool enable_shadows = true;
    bool starts_on = true;
};

[[nodiscard]] std::vector<ColorCorrectionInfo> extract_color_corrections(const EntityList& list);
[[nodiscard]] std::vector<ProjectedTextureInfo> extract_projected_textures(const EntityList& list);

} // namespace slw::formats
