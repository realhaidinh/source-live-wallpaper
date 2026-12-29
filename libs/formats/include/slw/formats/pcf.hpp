#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

enum class PcfEmitterKind : uint8_t {
    Unknown,
    Continuously,
    Instantaneously,
};

enum class PcfInitKind : uint8_t {
    Unknown,
    LifetimeRandom,
    RadiusRandom,
    AlphaRandom,
    ColorRandom,
    RotationRandom,
    RotationSpeedRandom,
    PositionWithinSphere,
    PositionWithinBox,
    VelocityRandom,
    SequenceRandom,
    PositionAlongPath,
    PositionOffset,
};

enum class PcfOpKind : uint8_t {
    Unknown,
    MovementBasic,
    AlphaFadeAndDecay,
    AlphaFadeInSimple,
    AlphaFadeOutSimple,
    AlphaFadeInRandom,
    AlphaFadeOutRandom,
    RadiusScale,
    ColorFade,
    RotationBasic,
    RotationSpinRoll,
    PositionLockToCp,
    LifespanDecay,
    SequenceLifetime,
    OscillateScalar,
    MovementMaxVelocity,
};

enum class PcfForceKind : uint8_t {
    Unknown,
    RandomForce,
    TwistAroundAxis,
    PullTowardsCp,
};

enum class PcfRendererKind : uint8_t {
    Unknown,
    AnimatedSprites,
    Trail,
    Rope,
};

struct PcfEmitter {
    PcfEmitterKind kind = PcfEmitterKind::Unknown;
    float emit_rate = 100.0f;
    int32_t num_to_emit = 100;
    float start_time = 0.0f;
    float duration = 0.0f;
};

struct PcfInitializer {
    PcfInitKind kind = PcfInitKind::Unknown;
    float min_f = 0.0f;
    float max_f = 0.0f;
    glm::vec3 min_v{ 0.0f };
    glm::vec3 max_v{ 0.0f };
    glm::vec4 color1{ 1.0f };
    glm::vec4 color2{ 1.0f };
    int32_t int_min = 0;
    int32_t int_max = 0;
    int32_t cp_index = 0;
    int32_t end_cp_index = 1;
    uint8_t local_space = 1;
    uint8_t scale_by_radius = 0;
};

struct PcfOperator {
    PcfOpKind kind = PcfOpKind::Unknown;
    glm::vec3 gravity{ 0.0f };
    float drag = 0.0f;
    float start_time = 0.0f;
    float end_time = 1.0f;
    float start_scale = 1.0f;
    float end_scale = 1.0f;
    glm::vec4 color_fade{ 1.0f };
    float spin_rate_deg = 0.0f;
    int32_t cp_index = 0;
    int32_t field_id = 0;
    float rate_min = 0.0f;
    float rate_max = 0.0f;
    float freq_min = 0.0f;
    float freq_max = 0.0f;
    float max_velocity = 0.0f;
};

struct PcfForce {
    PcfForceKind kind = PcfForceKind::Unknown;
    glm::vec3 min_force{ 0.0f };
    glm::vec3 max_force{ 0.0f };
    float amount = 0.0f;
    int32_t cp_index = 0;
};

struct PcfRenderer {
    PcfRendererKind kind = PcfRendererKind::Unknown;
    int32_t orientation_type = 0; // 0 = camera, 2 = world-aligned
    float animation_rate = 0.1f;
    float max_length = 2000.0f;
    float min_length = 0.0f;
    float radius_scale = 1.0f;
    int32_t subdivision_count = 3;
};

struct PcfChildRef {
    std::string name;
    float delay = 0.0f;
    bool end_cap = false;
};

struct PcfSystemDef {
    std::string name;
    std::string material;
    int32_t max_particles = 1000; // clamped [1, 4096]
    int32_t initial_particles = 0;
    glm::vec4 base_color{ 1.0f };
    float base_radius = 5.0f;
    glm::vec3 bbox_min{ -10.0f };
    glm::vec3 bbox_max{ 10.0f };
    bool view_model_effect = false;

    std::vector<PcfChildRef> children;
    std::vector<PcfEmitter> emitters;
    std::vector<PcfInitializer> initializers;
    std::vector<PcfOperator> operators;
    std::vector<PcfForce> forces;
    std::vector<PcfRenderer> renderers;
};

struct ParsedPcfFile {
    std::vector<PcfSystemDef> systems;
};

// Parses particles/particles_manifest.txt into ordered, normalized virtual .pcf paths
// (stripping leading '!' precache prefixes and normalizing backslashes to '/').
[[nodiscard]] Result<std::vector<std::string>> parse_particles_manifest(std::string_view text);

// Parses a binary DMX .pcf file (encoding binary 2..5, format pcf).
[[nodiscard]] Result<ParsedPcfFile> parse_pcf(std::span<const std::byte> data);

// Fast pre-scan of a binary DMX .pcf buffer's string table / element names without
// allocating or parsing attributes. Case-insensitive name matching.
[[nodiscard]] bool pcf_buffer_contains_any_name(std::span<const std::byte> data,
                                                std::span<const std::string> names) noexcept;

} // namespace slw::formats
