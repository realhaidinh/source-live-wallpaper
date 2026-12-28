#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

namespace slw {

// Mirrors slw::ecs::LightKind / SLW_LIGHT_* values without pulling EnTT/ecs into slw_core.
enum class OverrideLightKind : uint8_t {
    Point = 0,
    Spot = 1,
    Directional = 2,
};

struct ExtraLightOverride {
    OverrideLightKind kind = OverrideLightKind::Point;
    glm::vec3 origin{ 0.0f };
    glm::vec3 direction{ 0.0f, 0.0f, -1.0f };
    glm::vec3 color_srgb{ 1.0f };
    float intensity = 1.0f;
    float radius = 256.0f;
    float inner_cone_deg = 25.0f;
    float outer_cone_deg = 40.0f;
    bool casts_shadow = false;
};

struct MapVisualOverride {
    std::optional<glm::vec3> sun_dir_to_sun;
    std::optional<glm::vec3> sun_color_srgb;
    std::optional<float> sun_intensity;

    float volumetric_density = 0.00045f;
    float volumetric_anisotropy = 0.55f;
    float volumetric_max_distance = 4096.0f;
    float godray_strength = 0.6f;

    float shadow_bias = 0.0012f;
    uint32_t max_shadow_lights = 6u;
    float csm_max_distance = 3072.0f;

    bool enable_static_light_volumetrics = true;
    std::optional<float> bloom_scale;
    std::vector<ExtraLightOverride> extra_lights;
};

// Returns `<overrides_dir>/<stem>.toml` after sanitizing map_name.
// Returns an empty path if map_name is empty or contains traversal / absolute path segments.
[[nodiscard]] std::filesystem::path map_override_path(const std::filesystem::path& overrides_dir,
                                                      std::string_view map_name);

// Returns `<overrides_dir>/<game_id>/<stem>.toml` after sanitizing game_id and map_name.
// Returns an empty path if game_id or map_name is empty or contains invalid / traversal segments.
[[nodiscard]] std::filesystem::path map_override_path_for_game(const std::filesystem::path& overrides_dir,
                                                               std::string_view game_id, std::string_view map_name);

// Checks `<overrides_dir>/<game_id>/<stem>.toml` first, falling back to legacy flat
// `<overrides_dir>/<stem>.toml` ONLY when game_id is empty or "hl2" (case-insensitive).
// Returns an empty path if no override file exists or if game_id / map_name is invalid.
[[nodiscard]] std::filesystem::path resolve_map_override_path(const std::filesystem::path& overrides_dir,
                                                              std::string_view game_id, std::string_view map_name);

[[nodiscard]] Result<MapVisualOverride> parse_map_override(std::string_view toml_text);
[[nodiscard]] Result<std::optional<MapVisualOverride>> load_map_override_file(const std::filesystem::path& path);
[[nodiscard]] uint64_t hash_map_override(const MapVisualOverride& ov) noexcept;

} // namespace slw
