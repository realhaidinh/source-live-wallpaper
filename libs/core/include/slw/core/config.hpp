#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace slw {

struct CameraOverride {
    glm::vec3 origin{ 0.0f, 0.0f, 0.0f };
    glm::vec3 angles{ 0.0f, 0.0f, 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov = 75.0f;                    // Source 4:3 horizontal FOV in degrees
};

struct Config {
    std::filesystem::path game_dir;
    std::string map = "background05";
    uint32_t fps_cap = 30;
    float exposure = 1.0f;
    bool pause_on_battery = true;
    std::string monitor; // "" or "primary" = primary monitor; "all"/"span" = virtual desktop; or device name/index
    bool enable_disk_cache = true;
    std::filesystem::path cache_dir; // Empty = <exe_dir>/cache
    bool enable_head_tracking = true;
    bool enable_desktop_click = true;
    std::optional<CameraOverride> camera_override;
};

[[nodiscard]] Result<Config> parse_config(std::string_view toml_text);
[[nodiscard]] Result<Config> load_config_file(const std::filesystem::path& path);
[[nodiscard]] std::string serialize_config(const Config& cfg);
[[nodiscard]] VoidResult save_config_file(const std::filesystem::path& path, const Config& cfg);

} // namespace slw
