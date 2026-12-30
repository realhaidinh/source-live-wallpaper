#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace slw {

enum class RenderBackend : uint8_t {
    Vulkan = 0,
    DirectX12 = 1,
};

enum class QualityPreset : uint8_t {
    Low = 0,
    Medium = 1,
    High = 2,
    Custom = 3,
};

enum class ResolutionTarget : uint8_t {
    Native = 0,
    P1440 = 1,
    P1080 = 2,
    P900 = 3,
    P720 = 4,
};

enum class AntiAliasingMode : uint8_t {
    None = 0,
    Msaa2x = 1,
    Msaa4x = 2,
    EdgeAa = 3,
};

enum class TextureFilterMode : uint8_t {
    Bilinear = 0,
    Trilinear = 1,
    Aniso4x = 2,
    Aniso8x = 3,
    Aniso16x = 4,
};

enum class QualityLevel : uint8_t {
    Low = 0,
    Medium = 1,
    High = 2,
};

enum class WaterDetail : uint8_t {
    Simple = 0,
    ReflectWorld = 1,
    ReflectAll = 2,
    RayTraced = 3,
};

enum class WaterReflectionQuality : uint8_t {
    Medium = 0, // Half-resolution planar reflection target
    High = 1,   // Full-resolution planar reflection target
};

enum class ShadowQuality : uint8_t {
    Off = 0,
    Contact = 1,
    Dynamic = 2,
    High = 3,
    RtContact = 4,
};

enum class VolumetricQuality : uint8_t {
    Off = 0,
    ScreenSpace = 1,
    Froxel = 2,
};

enum class DdgiQuality : uint8_t {
    Off = 0,
    Low = 1,
    High = 2,
};

enum class ColorGradePreset : uint8_t {
    None = 0,
    WarmCinematic = 1,
    ColdTeal = 2,
    HighContrast = 3,
    VintageFilm = 4,
};

enum class AudioOutputMode : uint8_t {
    Headphones = 0,
    Speakers = 1,
};

enum class AcousticsQuality : uint8_t {
    Off = 0,
    Low = 1,
    High = 2,
};

struct GraphicsConfig {
    ResolutionTarget resolution = ResolutionTarget::Native;
    AntiAliasingMode anti_aliasing = AntiAliasingMode::Msaa4x;
    TextureFilterMode texture_filtering = TextureFilterMode::Aniso8x;
    QualityLevel model_detail = QualityLevel::High;
    QualityLevel lighting_detail = QualityLevel::High;
    WaterDetail water_detail = WaterDetail::ReflectAll;
    QualityLevel particle_detail = QualityLevel::High;
    WaterReflectionQuality water_reflection_quality = WaterReflectionQuality::High;
    ShadowQuality shadow_quality = ShadowQuality::Off;
    VolumetricQuality volumetric_quality = VolumetricQuality::Off;
    bool enable_bloom = false;
    bool rt_material_reflections = false;
    DdgiQuality ddgi_quality = DdgiQuality::Off;
    ColorGradePreset color_grade = ColorGradePreset::None;
    std::string lut_path; // Optional external .cube or Source .raw 3D LUT file
    float lut_strength = 0.8f;
    float vignette_strength = 0.0f;
    float rcas_strength = 0.25f;

    bool operator==(const GraphicsConfig&) const noexcept = default;
};

struct CameraOverride {
    glm::vec3 origin{ 0.0f, 0.0f, 0.0f };
    glm::vec3 angles{ 0.0f, 0.0f, 0.0f }; // Source QAngle: (pitch, yaw, roll) in degrees
    float fov = 75.0f;                    // Source 4:3 horizontal FOV in degrees
};

struct Config {
    std::string game; // "" = auto-detect / default ("hl2"), or portable game ID (e.g. "hl2", "bms")
    std::filesystem::path game_dir;
    std::string map = "background05";
    RenderBackend render_backend = RenderBackend::Vulkan;
    uint32_t fps_cap = 30;
    float exposure = 1.0f;
    bool pause_when_occluded = true;
    bool pause_on_battery = true;
    std::string monitor; // "" or "primary" = primary monitor; "all"/"span" = virtual desktop; or device name/index
    bool enable_disk_cache = true;
    std::filesystem::path cache_dir; // Empty = <exe_dir>/cache
    bool enable_audio = true;
    float audio_volume = 0.5f;
    bool auto_mute_other_audio = true;
    bool mute_when_paused = true;
    float audio_ambience_volume = 1.0f;
    float audio_music_volume = 0.8f;
    float audio_sfx_volume = 1.0f;
    float audio_dialogue_volume = 1.0f;
    AudioOutputMode audio_output_mode = AudioOutputMode::Headphones;
    AcousticsQuality audio_acoustics_quality = AcousticsQuality::High;
    std::optional<CameraOverride> camera_override;
    GraphicsConfig graphics{};
};

[[nodiscard]] GraphicsConfig graphics_preset_config(QualityPreset preset) noexcept;
[[nodiscard]] QualityPreset detect_graphics_preset(const GraphicsConfig& cfg) noexcept;
[[nodiscard]] std::pair<uint32_t, uint32_t> resolve_internal_resolution(uint32_t swapchain_w, uint32_t swapchain_h,
                                                                        ResolutionTarget target) noexcept;
[[nodiscard]] bool is_valid_graphics_config(const GraphicsConfig& cfg) noexcept;

[[nodiscard]] Result<Config> parse_config(std::string_view toml_text);
[[nodiscard]] Result<Config> load_config_file(const std::filesystem::path& path);
[[nodiscard]] std::string serialize_config(const Config& cfg);
[[nodiscard]] VoidResult save_config_file(const std::filesystem::path& path, const Config& cfg);

} // namespace slw
