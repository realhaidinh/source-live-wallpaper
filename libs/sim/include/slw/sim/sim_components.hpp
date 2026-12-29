#pragma once

#include "slw/formats/entity.hpp"
#include "slw/physics/rope.hpp"
#include "slw/sim/sim_snapshot.hpp"

#include <entt/entity/entity.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slw::sim {

enum class SimEntityKind : uint8_t {
    Generic = 0,
    LogicAuto,
    LogicTimer,
    LogicRelay,
    LogicCase,
    MathCounter,
    PointTemplate,
    PointViewcontrol,
    InfoTarget,
    EnvZoom,
    EnvFogController,
    EnvTonemapController,
    EnvSprite,
    EnvPhysImpact,
    Light,
    PathTrack,
    FuncBrush,
    FuncIllusionary,
    FuncDoor,
    FuncDoorRotating,
    FuncRotating,
    FuncTracktrain,
    PropDynamic,
    PropPhysics,
    Npc,
    NpcTemplateMaker,
    InfoNpcSpawnDestination,
    InfoNodeHint,
    PathCorner,
    ScriptedSequence,
    AiScriptedSchedule,
    AiGoalActBusy,
    AmbientGeneric,
    EnvSoundscape,
    ChoreographedScene,
    PointTesla,
    EnvFire,
    EnvSteam,
    EnvSpark,
    InfoParticleSystem,
};

struct EntityKindTag {
    SimEntityKind kind = SimEntityKind::Generic;
};

struct EntityIoComponent {
    std::vector<formats::EntityProperty> properties;
    std::vector<formats::EntityOutput> outputs;
};

// Zero-size EnTT tag components for packed view iteration in write_snapshot().
struct RenderTrackedTag {};

struct RopeComponent {
    entt::entity end = entt::null;
    physics::Rope simulation;
};

// Per-entity memoization stamp for allocation-free resolve_hierarchy().
struct HierarchyVisit {
    uint32_t stamp = 0;
};

struct DoorComponent {
    glm::vec3 closed_pos{ 0.0f };
    glm::vec3 open_pos{ 0.0f };
    glm::quat closed_rot{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec3 rot_axis_local{ 0.0f, 0.0f, 1.0f };
    float rot_distance_deg = 90.0f;
    float progress = 0.0f; // 0 = closed, 1 = open
    float target = 0.0f;   // 0 or 1
    float speed = 100.0f;  // units/sec or deg/sec
    float wait = -1.0f;    // seconds before auto-close (<0 = never)
    double auto_close_at = -1.0;
    bool locked = false;
    bool is_rotating = false;
};

struct RotatingComponent {
    bool active = false;
    float speed = 0.0f; // signed deg/sec
    float max_speed = 100.0f;
    float initial_sign = 1.0f;
    glm::vec3 axis_local{ 0.0f, 0.0f, 1.0f };
};

struct PathTrackComponent {
    entt::entity prev_track = entt::null;
};

struct TrackTrainComponent {
    std::string target_name;
    float speed = 0.0f;
    float max_speed = 100.0f;
    float height = 0.0f;
    int32_t orientation_type = 1; // 0=none, 1=near path, 2=linear blend
    bool no_pitch = false;
    entt::entity current_track = entt::null;
    entt::entity next_track = entt::null;
};

struct LogicTimerComponent {
    bool use_random = false;
    float refire = 1.0f;
    float lower = 1.0f;
    float upper = 2.0f;
    double next_fire_at = 0.0;
};

struct LogicCaseComponent {
    std::array<std::string, 16> values{};
    uint32_t shuffle_mask = 0;
};

struct MathCounterComponent {
    float value = 0.0f;
    float min_val = 0.0f;
    float max_val = 0.0f;
};

struct PointTemplateComponent {
    std::vector<std::string> template_names;
    bool dont_remove = false;
};

struct CameraControlComponent {
    std::string target_name;
    float fov43 = 75.0f;
    bool active = false;
};

struct ZoomControlComponent {
    float fov43 = 75.0f;
};

struct FogControllerComponent {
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
    float lerp_start_dist = 512.0f;
    float lerp_end_dist = 20000.0f;
    float lerp_max_density = 1.0f;
    glm::vec3 lerp_color{ 0.7f, 0.75f, 0.8f };
    glm::vec3 lerp_color2{ 1.0f, 1.0f, 1.0f };
    float from_start_dist = 512.0f;
    float from_end_dist = 20000.0f;
    float from_max_density = 1.0f;
    glm::vec3 from_color{ 0.7f, 0.75f, 0.8f };
    glm::vec3 from_color2{ 1.0f, 1.0f, 1.0f };
    float lerp_duration = 0.0f;
    double lerp_start_time = -1.0;
};

struct TonemapControllerComponent {
    float auto_exposure_min = 0.5f;
    float auto_exposure_max = 2.0f;
    float tonemap_rate = 1.0f;
    float bloom_scale = 1.0f;
};

struct SpriteComponent {
    glm::vec3 color{ 1.0f };
    float alpha = 1.0f;
    float scale = 1.0f;
    int32_t render_mode = 5;
};

struct PhysImpactComponent {
    float magnitude = 6.0f;
    float distance = 256.0f;
    std::string target_name;
    int32_t spawn_flags = 0;
};

struct BuoyancyComponent {
    glm::vec3 home_pos{ 0.0f };
    glm::vec3 rest_angles{ 0.0f };
    glm::vec2 offset_xy{ 0.0f };
    glm::vec2 vel_xy{ 0.0f };
    float offset_z = 0.0f;
    float vel_z = 0.0f;
    float cur_pitch = 0.0f;
    float cur_roll = 0.0f;
    float vel_pitch = 0.0f;
    float vel_roll = 0.0f;
    float phase = 0.0f;
    float bob_amp = 1.6f;
    float tilt_amp = 4.5f;
};

struct AnimComponent {
    double next_random_time = 0.0;
    std::array<float, k_max_anim_pose_params> prev_pose_params{};
    std::array<float, k_max_anim_pose_params> pose_params{};
    uint32_t skeleton_index = UINT32_MAX;
    int32_t default_seq = 0;
    int32_t seq = 0;
    int32_t prev_seq = -1;
    float prev_cycle = 0.0f;
    float cycle = 0.0f;
    float prev_seq_prev_cycle = 0.0f;
    float prev_seq_cycle = 0.0f;
    float prev_blend_weight = 1.0f;
    float blend_weight = 1.0f;
    float blend_rate = 5.0f; // 1.0 / fade_in_time
    float playback_rate = 1.0f;
    float min_anim_time = 5.0f;
    float max_anim_time = 10.0f;
    uint8_t pose_param_count = 0;
    bool hold_animation = false;
    bool random_animation = false;
    bool finished = false;
};

enum class NpcHullKind : uint8_t {
    Ground = 0,
    Air = 1,
};

enum class NpcGoalKind : uint8_t {
    None = 0,
    ScriptedSequence = 1,
    ScriptedSchedule = 2,
    ActBusy = 3,
    ActBusyLeave = 4,
    PathCorner = 5,
    Ambient = 6,
    FlyAway = 7,
};

enum class AmbientFsmState : uint8_t {
    Idle = 0,
    ReserveHintNode = 1,
    MoveTo = 2,
    PerformHint = 3,
    InvestigateSound = 4,
};

enum class BirdState : uint8_t {
    IdleOnGround = 0,
    Takeoff = 1,
    Flying = 2,
    Landing = 3,
};

struct AntlionGrubComponent {
    double agitated_until = 0.0;
    std::array<int32_t, 3> idles{ -1, -1, -1 };
    int32_t awake = -1;
    std::size_t next_idle = 0;
};

struct BirdComponent {
    BirdState state = BirdState::IdleOnGround;
    double state_end_time = 0.0;
    glm::vec3 home_pos{ 0.0f };
    glm::vec3 takeoff_target{ 0.0f };
    glm::vec3 fly_velocity{ 0.0f };
    float cruise_speed = 210.0f;
    float current_bank_deg = 0.0f;
    float current_pitch_deg = 0.0f;
    bool scripted_fly_away = false;
    bool soaring = false;
    double next_flap_toggle_time = 0.0;
    int32_t eat_seq = -1;
    int32_t hop_seq = -1;
    int32_t takeoff_seq = -1;
    int32_t fly_seq = -1;
    int32_t soar_seq = -1;
    int32_t land_seq = -1;
    entt::entity flight_path_corner = entt::null;
    double last_vocal_time = -10.0;
};

struct NpcComponent {
    NpcHullKind hull = NpcHullKind::Ground;
    bool is_template = false;
    bool is_stationary = false; // e.g. npc_combine_camera, npc_turret_floor
    bool is_helicopter = false;
    bool sleeping = false; // sleepstate == 3 (waiting for Wake input)
    bool heli_use_path_track = false;
    entt::entity heli_last_track = entt::null;
    std::string heli_stop_track;
    float heli_bank_roll = 0.0f;
    float heli_pitch = 0.0f;
    uint32_t template_entity_id = UINT32_MAX;
    entt::entity owner_maker = entt::null;
    std::string hint_group;
    std::string initial_path_target;
    std::string configured_initial_path_target;
    glm::vec3 spawn_origin{ 0.0f };
    glm::vec3 spawn_angles{ 0.0f };

    float walk_speed = 68.0f;
    float run_speed = 160.0f;
    float walk_ref_speed = 68.0f;
    float run_ref_speed = 160.0f;
    float separation_radius = 30.0f;
    float collision_radius = 16.0f; // Source HULL_HUMAN half-width (32u min center-to-center)
    glm::vec3 velocity{ 0.0f };

    int32_t idle_seq = -1;
    int32_t walk_seq = -1;
    int32_t run_seq = -1;
    int32_t jump_start_seq = -1;
    int32_t jump_glide_seq = -1;
    int32_t jump_stop_seq = -1;

    NpcGoalKind goal_kind = NpcGoalKind::None;
    entt::entity goal_entity = entt::null;
    entt::entity reserved_hint = entt::null;
    bool running = false;

    std::vector<glm::vec3> waypoints;
    uint32_t waypoint_idx = 0;
    bool has_move_goal = false;
    glm::vec3 move_goal{ 0.0f };
    bool align_goal_yaw = false;
    float goal_yaw = 0.0f;

    float stuck_timer = 0.0f;
    glm::vec3 last_progress_pos{ 0.0f };
    double wait_until = 0.0;
    bool busy_active = false;
    double busy_finish_time = 0.0;
    uint8_t script_phase = 0; // 0=Idle, 1=MoveTo, 2=Entry, 3=Play, 4=PostIdle, 5=PreActionIdle
    bool grounded_once = false;

    // Scripted ballistic jump / chasm free-fall state (e.g. npc_antlion JumpAtTarget)
    bool jumping = false;
    bool falling = false;
    bool jump_glide_started = false;
    float jump_elapsed = 0.0f;
    float jump_duration = 0.0f;
    float jump_gravity = 600.0f;
    float jump_kill_z = -1.0e9f;
    glm::vec3 jump_velocity{ 0.0f };

    // M11 Ambient FSM & desktop interaction state
    AmbientFsmState ambient_state = AmbientFsmState::Idle;
    double ambient_timer = 0.0;
    bool has_look_override = false;
    glm::vec3 look_override_pos{ 0.0f };
    double look_override_until = 0.0;

    // Cached pose parameter indices for head/aim tracking (-1 = absent)
    int8_t head_yaw_param = -1;
    int8_t head_pitch_param = -1;
    int8_t body_yaw_param = -1;
    int8_t spine_yaw_param = -1;
    int8_t aim_yaw_param = -1;
    int8_t aim_pitch_param = -1;
    float head_yaw_cur = 0.0f;
    float head_pitch_cur = 0.0f;

    // Periodic / looping NPC AI ambient audio state (e.g. npc_cscanner FlyLoop + scan chirps)
    bool ambient_loop_started = false;
    double next_ambient_sound_time = 0.0;
};

struct NpcMakerComponent {
    std::string template_name;
    std::string destination_group;
    float spawn_frequency = 5.0f;
    float radius = 0.0f;
    int32_t max_npc_count = 1;
    int32_t max_live_children = 5;
    int32_t total_spawned = 0;
    int32_t live_children = 0;
    int32_t criterion_visibility = 2;
    int32_t criterion_distance = 2;
    double next_spawn_time = 0.0;
    bool infinite_children = false;
    bool all_spawned_fired = false;
};

struct SpawnDestinationComponent {
    float reuse_delay = 1.0f;
    double next_available_time = 0.0;
};

struct HintNodeComponent {
    int32_t node_id = -1;
    int32_t hint_type = 0; // 12 = ActBusy work position, 903 = NPC exit point
    std::string hint_activity;
    std::string group;
    bool is_air = false;
    bool disabled = false;
    entt::entity reserved_by = entt::null;
};

struct PathCornerComponent {
    std::string next_target;
    float wait = 0.0f;
    float speed = 0.0f;
};

struct ScriptedSequenceComponent {
    std::string target_npc_name;
    std::string entry_anim;
    std::string play_anim;
    std::string post_idle_anim;
    std::string idle_anim;
    int32_t move_to = 0; // 0=No, 1=Walk, 2=Run, 4=Instantaneous, 5=No-turn
    float repeat = 0.0f;
    float radius = 0.0f;
    bool repeatable = false;
    bool loop_in_post_idle = false;
    bool loop_action = false;
    bool disable_npc_collisions = false;
    bool spawn_pending = false;
    bool started = false;
    bool move_only = false;
    bool attached_to_parent = false;
    double phase_end_time = 0.0;
    entt::entity active_npc = entt::null;
};

struct AiScriptedScheduleComponent {
    std::string target_npc_name;
    std::string goal_ent_name;
    int32_t schedule = 2; // 1=Idle, 2=Walk to goal, 3=Run to goal, 4=Set goal
};

struct AiGoalActBusyComponent {
    std::string actor_name;
    float search_range = 2048.0f;
    bool active = false;
};

struct AmbientGenericComponent {
    entt::entity source_entity = entt::null;
    glm::vec3 resolved_pos{ 0.0f };
    float radius = 1250.0f;
    float volume = 1.0f;
    float pitch = 100.0f;
    float fade_in_secs = 0.0f;
    float fade_out_secs = 0.0f;
    float default_fade_in_secs = 0.0f;
    float default_fade_out_secs = 0.0f;
    uint32_t play_seq = 0;
    bool playing = false;
    bool is_global = false;
    bool is_looped = true;
};

struct SoundscapeComponent {
    float radius = 128.0f;
    std::array<entt::entity, 8> position_entities{ entt::null, entt::null, entt::null, entt::null,
                                                   entt::null, entt::null, entt::null, entt::null };
};

struct ChoreographedSceneComponent {
    std::string scene_file;
    std::array<std::string, 4> targets{};
    bool playing = false;
    bool paused = false;
    float elapsed = 0.0f;
    uint32_t next_event_idx = 0;
    uint32_t play_seq = 0;
};

struct EffectParticle {
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 pos{ 0.0f };
    glm::vec3 prev_vel{ 0.0f };
    glm::vec3 vel{ 0.0f };
    glm::vec3 color{ 1.0f };
    float prev_alpha = 0.0f;
    float alpha = 0.0f;
    float base_alpha = 1.0f;
    float prev_size = 1.0f;
    float size = 1.0f;
    float start_size = 1.0f;
    float end_size = 1.0f;
    float prev_rot = 0.0f;
    float rot = 0.0f;
    float rot_speed = 0.0f;
    float gravity = 0.0f;
    float drag = 0.0f;
    float trail_scale = 0.0f; // > 0 => ribbon stretched along -vel * trail_scale
    float age = 0.0f;
    float lifetime = 1.0f;
    uint32_t material_index = UINT32_MAX;
    uint16_t flags = 0u;
};

struct TeslaBolt {
    std::array<glm::vec3, 9> points{};
    uint8_t point_count = 0u;
    float thickness = 4.0f;
    float age = 0.0f;
    float lifetime = 0.3f;
};

struct PointTeslaComponent {
    float radius = 200.0f;
    glm::vec3 linear_color{ 1.0f };
    int32_t beam_count_min = 6;
    int32_t beam_count_max = 8;
    float thick_min = 4.0f;
    float thick_max = 5.0f;
    float lifetime_min = 0.3f;
    float lifetime_max = 0.3f;
    float interval_min = 0.5f;
    float interval_max = 2.0f;
    std::string sound_name;
    int32_t spawn_flags = 0;
    bool active = false;
    double next_spark_time = 0.0;
    uint32_t pending_sparks = 0u;
    std::vector<TeslaBolt> bolts;
};

struct EnvFireComponent {
    float fire_size = 64.0f;
    float fire_attack = 4.0f;
    float health = 30.0f;
    int32_t spawn_flags = 0; // bit 1=Infinite, 2=Smokeless, 4=StartOn, 8=StartFull, 32=Glow
    bool active = false;
    float growth_t = 0.0f;
    float remaining_health = 30.0f;
    float flame_accum = 0.0f;
    float ember_accum = 0.0f;
    float smoke_accum = 0.0f;
    float prev_light_intensity = 0.0f;
    float curr_light_intensity = 0.0f;
    float flicker_phase = 0.0f;
    std::vector<EffectParticle> particles;
};

struct EnvSteamComponent {
    float spread_speed = 15.0f;
    float speed = 120.0f;
    float start_size = 10.0f;
    float end_size = 25.0f;
    float rate = 26.0f;
    float jet_length = 80.0f;
    float roll_speed = 8.0f;
    glm::vec3 linear_color{ 1.0f };
    float render_alpha = 1.0f;
    bool active = false;
    float emit_accum = 0.0f;
    std::vector<EffectParticle> particles;
};

struct EnvSparkComponent {
    int32_t magnitude = 1; // 1=Small, 2=Medium, 5=Large, 8=Huge
    float trail_length = 1.0f;
    float max_delay = 1.0f;
    int32_t spawn_flags = 0; // bit 64=StartOn, 128=Glow, 256=Silent
    bool active = false;
    double next_spark_time = 0.0;
    uint32_t pending_bursts = 0u;
    std::vector<EffectParticle> particles;
};

struct PcfParticle {
    glm::vec3 prev_pos{ 0.0f };
    glm::vec3 pos{ 0.0f };
    glm::vec3 prev_vel{ 0.0f };
    glm::vec3 vel{ 0.0f };
    glm::vec3 initial_color{ 1.0f }; // linear RGB
    glm::vec3 color{ 1.0f };         // linear RGB
    float initial_alpha = 1.0f;
    float prev_alpha = 1.0f;
    float alpha = 1.0f;
    float initial_size = 5.0f;
    float prev_size = 5.0f;
    float size = 5.0f;
    float prev_rot = 0.0f;
    float rot = 0.0f;
    float rot_speed = 0.0f;
    float age = 0.0f;
    float lifetime = 1.0f;
    int32_t sequence_index = 0;
    uint16_t frame_index = 0u;
    float rand_seed = 0.5f; // Per-particle deterministic [0, 1) value for random fade/oscillation ops
};

struct PcfPendingChild {
    uint32_t binding_index = UINT32_MAX;
    float delay_remaining = 0.0f;
    uint8_t depth = 1u;
    bool end_cap = false;
    std::array<uint32_t, 9> ancestors{};
};

struct PcfRuntimeInstance {
    uint32_t binding_index = UINT32_MAX;
    uint8_t depth = 0u;
    std::array<uint32_t, 9> ancestors{};
    bool emitting = true;
    bool initial_emitted = false;
    float elapsed = 0.0f;
    std::vector<float> emitter_accum;
    std::vector<bool> emitter_fired;
    std::vector<PcfParticle> particles;
};

struct ParticleSystemComponent {
    std::string effect_name;
    std::array<std::string, 7> cpoint_names{};
    std::array<entt::entity, 7> cpoint_entities{ entt::null, entt::null, entt::null, entt::null,
                                                 entt::null, entt::null, entt::null };
    std::array<glm::vec3, 8> prev_cp_pos{};
    bool has_prev_cp_pos = false;
    bool active = false;
    bool pending_start = false;
    bool pending_end_cap = false;
    std::vector<PcfRuntimeInstance> instances;
    std::vector<PcfPendingChild> pending_children;
};

} // namespace slw::sim
