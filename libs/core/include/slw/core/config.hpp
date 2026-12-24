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
    std::filesystem::path gameDir;
    std::string map = "background05";
    uint32_t fpsCap = 30;
    float exposure = 1.0f;
    bool pauseOnBattery = true;
    std::optional<CameraOverride> cameraOverride;
};

[[nodiscard]] Result<Config> ParseConfig(std::string_view tomlText);
[[nodiscard]] Result<Config> LoadConfigFile(const std::filesystem::path& path);

} // namespace slw
