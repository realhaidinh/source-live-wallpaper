#pragma once

#include "slw/core/math.hpp"
#include "slw/physics/rope.hpp"

#include <glm/gtc/quaternion.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace slw::sim {

inline constexpr double k_sim_tick_rate_hz = 20.0;
inline constexpr double k_sim_dt = 1.0 / k_sim_tick_rate_hz; // 0.05 s (50 ms)

inline constexpr uint32_t k_max_anim_pose_params = 16u;
inline constexpr uint32_t k_max_sound_events_per_tick = 32u;

inline constexpr uint16_t k_particle_flag_additive = 1u << 0u;
inline constexpr uint16_t k_particle_flag_ribbon = 1u << 1u;
inline constexpr uint16_t k_particle_flag_world_aligned = 1u << 2u;
inline constexpr uint16_t k_particle_flag_sky3d = 1u << 3u;
inline constexpr uint32_t k_max_snapshot_particles = 8192u;

struct ParticleInstanceSnapshot {
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 curr_pos{ 0.0f };
    glm::vec3 prev_end{ 0.0f }; // ribbon end point or unit quad normal when world-aligned
    glm::vec3 curr_end{ 0.0f };
    glm::vec3 color{ 1.0f }; // linear RGB
    float prev_alpha = 1.0f;
    float curr_alpha = 1.0f;
    float prev_size = 1.0f;
    float curr_size = 1.0f;
    float prev_rot = 0.0f; // radians
    float curr_rot = 0.0f;
    glm::vec4 uv_rect{ 0.0f, 0.0f, 1.0f, 1.0f }; // (u0, v0, u1, v1)
    uint32_t material_index = UINT32_MAX;
    uint16_t frame_index = 0u;
    uint16_t flags = 0u;
};

enum class AudioCategory : uint8_t {
    Ambience = 0,
    Music = 1,
    NpcSfx = 2,
    Dialogue = 3,
};

// Fixed-size POD discrete sound event emitted by SimWorld (zero per-tick heap allocations).
struct SimSoundEvent {
    uint64_t event_seq = 0;
    uint32_t entity_id = 0;
    AudioCategory category = AudioCategory::NpcSfx;
    glm::vec3 pos{ 0.0f };
    float volume = 1.0f;
    float pitch = 100.0f;
    float soundlevel_db = 75.0f;
    bool is_footstep = false;
    bool is_left_foot = true;
    bool is_stop_entity = false;
    bool is_looping = false;
    std::array<char, 128> sound_name{};
    std::array<char, 32> surface_prop{};
};

// Normalized desktop cursor state for M11 NPC head tracking (portable, zero Win32 types).
struct CursorLookInput {
    bool active = false;
    glm::vec2 norm_pos{ 0.5f, 0.5f }; // [0, 1] x [0, 1], (0, 0) = top-left of wallpaper monitor
    float viewport_aspect = 16.0f / 9.0f;
};

// World-space acoustic/attention stimulus emitted by empty-desktop clicks or scripted triggers.
struct SoundStimulus {
    glm::vec3 world_pos{ 0.0f };
    float radius = 768.0f;
    float loudness = 1.0f;
};

// Per-entity rigid transform interpolated between previous and current 20 Hz sim ticks.
struct EntityRenderTransform {
    uint32_t entity_id = 0;
    uint32_t template_entity_id = UINT32_MAX; // Non-invalid for runtime-cloned NPCs (M10)
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 curr_pos{ 0.0f };
    glm::quat prev_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat curr_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    bool visible = true;
    uint32_t body_group = 0;
};

struct CameraSnapshot {
    glm::vec3 prev_origin{ 0.0f };
    glm::vec3 curr_origin{ 0.0f };
    glm::vec3 prev_angles{ 0.0f }; // Source QAngle (pitch, yaw, roll) in degrees
    glm::vec3 curr_angles{ 0.0f };
    float prev_fov43 = 75.0f;
    float curr_fov43 = 75.0f;
    bool active = false;
};

struct FogSnapshot {
    bool active = false;
    bool enabled = false;
    bool blend = false;
    bool radial = false;
    glm::vec3 color{ 0.7f, 0.75f, 0.8f };  // sRGB 0..1 from Hammer
    glm::vec3 color2{ 1.0f, 1.0f, 1.0f };  // sRGB 0..1 secondary directional color
    glm::vec3 dir{ 1.0f, 0.0f, 0.0f };
    float start = 512.0f;
    float end = 20000.0f;
    float max_density = 1.0f;
    float far_z = -1.0f;
};

struct TonemapSnapshot {
    bool active = false;
    float auto_exposure_min = 0.5f;
    float auto_exposure_max = 2.0f;
    float tonemap_rate = 1.0f;
    float bloom_scale = 1.0f;
};

// Helicopter rotor-wash water splash state interpolated between prev and curr 20 Hz sim ticks.
struct RotorWashSnapshot {
    bool active = false;
    uint32_t entity_id = 0;
    glm::vec3 prev_water_pos{ 0.0f };
    glm::vec3 curr_water_pos{ 0.0f };
    float prev_strength = 0.0f;
    float curr_strength = 0.0f;
    float radius = 220.0f;
    glm::vec2 velocity_xy{ 0.0f };
};

struct RopeAnchorSnapshot {
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 curr_pos{ 0.0f };
    glm::quat prev_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::quat curr_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 local_offset{ 0.0f };
};

struct RopeSnapshot {
    uint32_t entity_id = 0u;
    uint32_t node_count = 0u;
    bool visible = true;
    physics::RopePoints prev_points{};
    physics::RopePoints curr_points{};
    std::optional<RopeAnchorSnapshot> start_parent;
    std::optional<RopeAnchorSnapshot> end_parent;
};

struct SpriteSnapshot {
    uint32_t entity_id = 0;
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 curr_pos{ 0.0f };
    glm::vec3 color{ 1.0f }; // sRGB 0..1
    float alpha = 1.0f;
    float scale = 1.0f;
    bool visible = true;
    int32_t render_mode = 5;
};

struct LightSnapshot {
    uint32_t entity_id = 0;
    uint8_t kind = 0; // 0=Point, 1=Spot, 2=Directional
    uint32_t flags = 0;
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 curr_pos{ 0.0f };
    glm::vec3 prev_dir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 curr_dir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 linear_color{ 1.0f };
    float prev_intensity = 0.0f;
    float curr_intensity = 0.0f;
    float radius = 256.0f;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 1.0f;
    float stop_dot = 0.0f;
    float stop_dot2 = 0.0f;
    float spot_exponent = 1.0f;
};

// Per-entity skeletal animation state interpolated between prev and curr 20 Hz sim ticks
// (Spec v3.1 Section 8.2: snapshots carry AnimState, never bone matrices).
struct AnimSnapshot {
    uint32_t entity_id = 0;
    uint32_t skeleton_index = UINT32_MAX;
    int32_t seq = 0;
    int32_t prev_seq = -1;
    float prev_cycle = 0.0f;
    float curr_cycle = 0.0f;
    float prev_seq_prev_cycle = 0.0f;
    float prev_seq_curr_cycle = 0.0f;
    float prev_blend_weight = 1.0f;
    float curr_blend_weight = 1.0f;
    std::array<float, k_max_anim_pose_params> prev_pose_params{};
    std::array<float, k_max_anim_pose_params> curr_pose_params{};
    uint8_t pose_param_count = 0;
    bool looping = true;
    bool prev_seq_looping = true;
};

struct AmbientGenericSnapshot {
    uint32_t entity_id = 0;
    glm::vec3 pos{ 0.0f };
    float volume = 1.0f;
    float pitch = 100.0f;
    float fade_in_secs = 0.0f;
    float fade_out_secs = 0.0f;
    float radius = 1250.0f;
    uint32_t play_seq = 0;
    bool playing = false;
    bool is_global = false;
    bool is_looped = true;
};

struct SoundscapeSnapshot {
    int32_t entity_id = -1;
    bool active = false;
    std::array<glm::vec3, 8> positions{};
    uint8_t position_valid_mask = 0;
};

// Published from Sim thread -> Render thread via TripleBuffer<SimSnapshot>.
struct SimSnapshot {
    double prev_sim_time = 0.0;
    double sim_time = 0.0;
    double tick_time = 0.0; // Steady-clock time of sim_time's tick boundary, independent of delivery jitter
    uint64_t tick_index = 0;
    CameraSnapshot camera{};
    FogSnapshot fog{};
    TonemapSnapshot tonemap{};
    RotorWashSnapshot rotor_wash{};
    std::vector<RopeSnapshot> ropes;
    std::vector<EntityRenderTransform> transforms;
    std::vector<SpriteSnapshot> sprites;
    std::vector<ParticleInstanceSnapshot> particles;
    std::vector<LightSnapshot> lights;
    std::vector<AnimSnapshot> anims;
    std::vector<AmbientGenericSnapshot> ambient_generics;
    SoundscapeSnapshot soundscape{};
    std::vector<SimSoundEvent> sound_events;
};

// Converts Source QAngle (pitch, yaw, roll degrees, Rz(yaw) * Ry(pitch) * Rx(roll)) to unit quaternion.
[[nodiscard]] inline glm::quat qangle_to_quat(const glm::vec3& qangle_deg) noexcept {
    return math::qangle_to_quat(qangle_deg);
}

// Shortest-arc angle interpolation (degrees) for smooth camera yaw/pitch/roll blending.
[[nodiscard]] inline glm::vec3 lerp_qangle(const glm::vec3& a_deg, const glm::vec3& b_deg, float alpha) noexcept {
    return math::lerp_qangle(a_deg, b_deg, alpha);
}

// Computes interpolated model matrix (T * R) for a dynamic entity.
[[nodiscard]] glm::mat4 interpolate_transform_matrix(const EntityRenderTransform& t, float alpha) noexcept;
[[nodiscard]] physics::RopePose interpolate_rope(const RopeSnapshot& rope, float alpha) noexcept;

} // namespace slw::sim
