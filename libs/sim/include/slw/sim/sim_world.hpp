#pragma once

#include "slw/core/hash.hpp"
#include "slw/ecs/components.hpp"
#include "slw/formats/ain.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/pcf.hpp"
#include "slw/formats/vcd.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/physics/world.hpp"
#include "slw/sim/entity_io.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/nav_graph.hpp"
#include "slw/sim/sim_snapshot.hpp"

#include <entt/entity/fwd.hpp>
#include <glm/vec3.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::sim {

inline constexpr uint32_t k_max_events_per_tick = 256u;

struct EntityBounds {
    uint32_t entity_id = 0; // Matches external EntityList index
    glm::vec3 local_mins{ 0.0f };
    glm::vec3 local_maxs{ 0.0f };
};

using WaterSurfaceBox = physics::WaterSurface;

struct EntitySkeletonBinding {
    uint32_t entity_id = 0;
    uint32_t skeleton_index = UINT32_MAX;
    int32_t initial_sequence = 0;
    bool hold_animation = false;
    bool random_animation = false;
    float playback_rate = 1.0f;
};

struct EffectDefaults {
    uint32_t tesla_mat = UINT32_MAX;
    uint32_t fire_mat = UINT32_MAX;
    uint32_t steam_mat = UINT32_MAX;
    uint32_t spark_mat = UINT32_MAX;
};

struct EffectAmbientBinding {
    uint32_t entity_id = UINT32_MAX;
    glm::vec3 ambient_rgb{ 1.0f };
};

struct EffectMaterialBinding {
    uint32_t entity_id = UINT32_MAX;
    uint32_t material_index = UINT32_MAX;
};

struct PcfSystemBinding {
    formats::PcfSystemDef def;
    uint32_t material_index = UINT32_MAX;
    uint32_t frame_count = 1u;
    bool is_additive = false;
    std::vector<formats::VtfSheetSequence> sheet_sequences;
};

struct AnimComponent;
struct EnvSparkComponent;
struct NpcComponent;
struct PointTeslaComponent;

// Fixed 20 Hz deterministic Source Entity I/O & rigid-motion simulation world (pure EnTT SimRegistry).
class SimWorld {
public:
    SimWorld();
    ~SimWorld();
    SimWorld(SimWorld&&) = delete;
    SimWorld& operator=(SimWorld&&) = delete;
    SimWorld(const SimWorld&) = delete;
    SimWorld& operator=(const SimWorld&) = delete;

    void clear();

    // Loads BSP entities into SimRegistry, attaches optional brush bounds (keyed by entity index in list.entities),
    // builds parent hierarchy, and schedules logic_auto OnMapSpawn events at t = 0.
    void load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds = {},
              const formats::CollisionData& collision = {});
    [[nodiscard]] bool has_physics_body(uint32_t id) const { return m_physics.owns(id); }

    // Attaches lightweight skeleton sequence/pose-parameter metadata for animated prop_dynamic / NPC entities.
    void set_skeleton_data(std::span<const formats::ParsedSkeleton> skeletons,
                           std::span<const EntitySkeletonBinding> bindings);

    // Attaches M10 navigation nodegraph (.ain) and brush/displacement grounding BVH.
    void set_navigation_data(const formats::AinGraph& ain, NavCollisionBvh collision_bvh);

    // Attaches horizontal water surface bounds used for buoyant prop_physics bobbing/env_physimpact.
    void set_water_surfaces(std::vector<WaterSurfaceBox> surfaces);

    // Maps NavCollisionBvh GroundHit::surface_index -> lowercase $surfaceprop name (index 0 = "default").
    void set_surface_names(std::vector<std::string> surface_names);

    // Registers a pre-parsed .vcd/.bvcd scene timeline for logic_choreographed_scene playback.
    void register_choreographed_scene(std::string_view scene_path, formats::ParsedVcdScene scene);

    // Attaches resolved material indices and emitter ambient lighting for native Source effects.
    void set_effect_data(const EffectDefaults& defaults, std::span<const EffectAmbientBinding> ambients = {},
                         std::span<const EffectMaterialBinding> tesla_materials = {});

    // Attaches parsed binary .pcf particle system definitions and resolved material/sheet bindings.
    void set_pcf_data(std::span<const PcfSystemBinding> systems);

    // Sets particle detail budget (0=Low: 2048 / 0.35x, 1=Medium: 4096 / 0.7x, 2=High: 8192 / 1.0x).
    void set_particle_detail(uint8_t level) noexcept;

    // Advances simulation by exactly one fixed tick (dt defaults to k_sim_dt = 0.05 s).
    void step(double dt = k_sim_dt);

    // Manually triggers an Entity I/O input (used by tests & scripted events).
    void dispatch_input(std::string_view target, std::string_view input, std::string_view parameter = {},
                        double delay = 0.0, uint32_t activator_id = k_invalid_entity_id,
                        uint32_t caller_id = k_invalid_entity_id);

    // Writes the current interpolated-pair state into out_snapshot (reusing vector capacity).
    void write_snapshot(SimSnapshot& out_snapshot) const;

    // Stress / benchmark spawners into the EnTT SimRegistry.
    void spawn_stress_lights(uint32_t count, const glm::vec3& center);
    void spawn_stress_entities(uint32_t count, const glm::vec3& center);

    // M11 Desktop interaction: mouse cursor head tracking & empty-desktop click SoundStimulus.
    void set_cursor_look(const CursorLookInput& cursor) noexcept;
    void set_camera_override(bool active, const glm::vec3& origin, const glm::vec3& angles, float fov43) noexcept;
    void set_interaction_options(bool enable_head_tracking, bool enable_click_stimulus) noexcept;
    [[nodiscard]] bool unproject_screen_point(float norm_x, float norm_y, float aspect, glm::vec3& out_world_pos,
                                              float fallback_distance = 768.0f) const noexcept;
    void emit_sound_stimulus(const SoundStimulus& stimulus);
    bool handle_screen_click(float norm_x, float norm_y, float aspect);
    bool trigger_bird_fly_away(entt::entity npc_handle, std::string_view target_name = {},
                               const glm::vec3* away_from = nullptr);

    [[nodiscard]] glm::vec3 cursor_world_target() const noexcept { return m_cursor_world_target; }
    [[nodiscard]] bool has_cursor_world_target() const noexcept { return m_cursor_world_valid; }
    [[nodiscard]] uint64_t sound_stimulus_count() const noexcept { return m_sound_stimulus_count; }

    [[nodiscard]] double sim_time() const noexcept { return m_sim_time; }
    [[nodiscard]] uint64_t tick_index() const noexcept { return m_tick_index; }
    [[nodiscard]] entt::registry& registry() noexcept;
    [[nodiscard]] const entt::registry& registry() const noexcept;
    [[nodiscard]] entt::entity find_entity(uint32_t external_id) const noexcept;
    [[nodiscard]] entt::entity find_first_handle_by_target(std::string_view target_name) const noexcept;
    [[nodiscard]] uint32_t find_first_entity_by_target(std::string_view target_name) const noexcept;
    [[nodiscard]] size_t pending_event_count() const noexcept { return m_io_queue.size(); }
    [[nodiscard]] const NavGraph& navigation_graph() const noexcept { return m_nav_graph; }
    [[nodiscard]] const NavCollisionBvh& collision_bvh() const noexcept { return m_collision_bvh; }
    [[nodiscard]] uint32_t active_npc_count() const noexcept;

private:
    void emit_physics_outputs();
    void drain_ready_events(uint32_t& io_processed);
    void apply_input(entt::entity handle, const SimIoEvent& ev);
    void attach_parent(entt::entity child_handle, entt::entity parent_handle);
    void kill_entity(entt::entity handle);
    void kill_entity_hierarchy(entt::entity handle);
    uint32_t next_hierarchy_stamp();
    void update_entity_world_transform(entt::entity handle, uint32_t visiting_stamp, uint32_t done_stamp);
    void resolve_hierarchy();
    void run_timer_system();
    void run_door_system(float fdt);
    void run_rotating_system(float fdt);
    void run_track_train_system(float fdt);
    void run_buoyancy_system(float fdt);
    void run_fog_lerp_system();
    void run_anim_system(float fdt);
    void run_stress_motion_system(double dt);
    void run_light_style_system();
    uint32_t intern_light_style_pattern(std::string_view pattern);
    void run_npc_maker_system();
    void run_act_busy_system();
    void run_scripted_sequence_system();
    void run_ambient_fsm_system();
    void run_bird_system(float fdt);
    void run_npc_navigation_system(float fdt);
    void run_head_tracking_system(float fdt);
    void run_npc_ambient_audio_system();
    void run_choreographed_scene_system(float fdt);
    void run_effects_system(float fdt);
    void run_pcf_system(float fdt);
    void run_audio_system();
    [[nodiscard]] uint32_t find_pcf_binding(std::string_view name) const noexcept;
    [[nodiscard]] uint32_t effective_particle_cap() const noexcept;
    [[nodiscard]] float effective_particle_rate_scale() const noexcept;
    [[nodiscard]] glm::vec3 lookup_effect_ambient(uint32_t entity_id) const noexcept;
    [[nodiscard]] uint32_t lookup_tesla_material(uint32_t entity_id) const noexcept;
    [[nodiscard]] float next_random_unit() noexcept;
    void spawn_tesla_burst(uint32_t entity_id, const glm::vec3& origin, PointTeslaComponent& tesla);
    void spawn_spark_burst(uint32_t entity_id, const glm::vec3& origin, EnvSparkComponent& spark);
    bool emit_sound_event(SimSoundEvent ev);
    void emit_bird_vocal(entt::entity bird_handle, uint32_t* stimulus_burst_counter = nullptr);
    [[nodiscard]] bool compute_screen_ray(float norm_x, float norm_y, float aspect, glm::vec3& out_origin,
                                          glm::vec3& out_dir) const noexcept;
    void update_cursor_world_target() noexcept;
    void resolve_npc_sequences(entt::entity handle, NpcComponent& npc, const AnimComponent& ac);
    int32_t find_sequence_for_activity_or_name(uint32_t skeleton_index, std::string_view name_or_activity,
                                               int32_t fallback_seq) const;
    entt::entity spawn_npc_from_maker(entt::entity maker_handle, bool forced, uint32_t activator_id);
    void despawn_npc(entt::entity npc_handle);
    void release_npc_hint(entt::entity npc_handle);
    bool assign_npc_move_goal(entt::entity npc_handle, const glm::vec3& goal_pos, bool run, bool align_yaw,
                              float yaw_deg);
    bool start_helicopter_track(entt::entity npc_handle, entt::entity track_handle, bool clear_stop);
    bool advance_helicopter_track(entt::entity npc_handle, NpcComponent& npc, const ecs::EntityId& id);
    bool start_act_busy_for_npc(entt::entity goal_handle, entt::entity npc_handle,
                                std::string_view forced_hint_name = {});
    bool start_act_busy_leave_for_npc(entt::entity goal_handle, entt::entity npc_handle);
    bool start_scripted_sequence(entt::entity seq_handle, bool move_only, uint32_t activator_id);
    void cancel_scripted_sequence(entt::entity seq_handle);
    bool start_scripted_schedule(entt::entity sched_handle, uint32_t activator_id);
    bool start_npc_jump_at_target(entt::entity npc_handle, std::string_view target_name);
    void start_sequence_on_entity(entt::entity handle, AnimComponent& ac, int32_t new_seq, bool reset_cycle,
                                  uint32_t activator_id);
    void update_camera_snapshot();
    void initialize_ropes(const formats::EntityList& list);
    void run_rope_system(float dt);
    void update_fog_snapshot();
    void update_tonemap_snapshot();
    void seed_random(uint64_t seed) noexcept { m_rng_state = seed; }
    uint32_t next_random() noexcept;

    struct SimSequenceMeta {
        std::string name;
        std::string activity_name;
        float duration = 0.0f;
        float fade_in_time = 0.2f;
        bool looping = false;
        std::vector<formats::SequenceEvent> events;
    };
    struct SimPoseParamMeta {
        std::string name;
        float start = 0.0f;
        float end = 1.0f;
    };
    struct SimSkeletonMeta {
        std::vector<SimSequenceMeta> sequences;
        std::vector<SimPoseParamMeta> pose_params;
    };

    struct ActiveNpcPos {
        entt::entity handle = entt::null;
        glm::vec3 pos{ 0.0f };
        float radius = 30.0f;
        float collision_radius = 16.0f;
        float inv_mass = 1.0f;
    };

    static constexpr uint64_t k_default_rng_seed = 0x9E3779B97F4A7C15ull;

    std::vector<SimSkeletonMeta> m_skeletons;
    std::vector<WaterSurfaceBox> m_water_surfaces;
    physics::World m_physics;
    std::unique_ptr<entt::registry> m_registry;
    ecs::EntityHandleTable m_entity_handles;
    std::unordered_map<std::string, std::vector<entt::entity>, util::TransparentStringHash, std::equal_to<>>
        m_target_index;
    EntityIoQueue m_io_queue;

    // Reusable per-tick / per-event scratch buffers (zero steady-state heap allocations).
    mutable std::string m_scratch_lower;
    std::vector<std::string> m_light_style_patterns;
    std::vector<float> m_scratch_style_multipliers;
    std::vector<entt::entity> m_scratch_targets;
    std::vector<entt::entity> m_scratch_ready_makers;
    std::vector<entt::entity> m_scratch_matching_hints;
    std::vector<glm::vec3> m_scratch_exits;
    std::vector<std::pair<entt::entity, entt::entity>> m_scratch_actbusy_assign;
    std::vector<entt::entity> m_scratch_despawn;
    std::vector<entt::entity> m_scratch_dest_candidates;
    std::vector<ActiveNpcPos> m_scratch_ground_npcs;
    std::vector<int32_t> m_scratch_nav_nodes;

    double m_prev_sim_time = 0.0;
    double m_sim_time = 0.0;
    uint64_t m_tick_index = 0;
    uint32_t m_hierarchy_stamp = 0;

    CameraSnapshot m_camera{};
    FogSnapshot m_fog{};
    TonemapSnapshot m_tonemap{};
    SoundscapeSnapshot m_soundscape{};
    entt::entity m_active_cam = entt::null;
    entt::entity m_active_zoom = entt::null;
    entt::entity m_active_fog = entt::null;
    entt::entity m_active_tonemap = entt::null;
    float m_default_fov43 = 75.0f;
    uint32_t m_next_stress_entity_id = 0x80000000u;
    uint32_t m_next_dynamic_npc_id = 500000u;

    // M11 Interaction state
    CursorLookInput m_cursor_input{};
    bool m_has_camera_override = false;
    glm::vec3 m_camera_override_origin{ 0.0f };
    glm::vec3 m_camera_override_angles{ 0.0f };
    float m_camera_override_fov43 = 75.0f;
    bool m_enable_head_tracking = true;
    bool m_enable_click_stimulus = true;
    bool m_cursor_world_valid = false;
    glm::vec3 m_cursor_world_target{ 0.0f };
    glm::vec3 m_cursor_ray_origin{ 0.0f };
    glm::vec3 m_cursor_ray_dir{ 1.0f, 0.0f, 0.0f };
    uint64_t m_sound_stimulus_count = 0;

    NavGraph m_nav_graph;
    NavCollisionBvh m_collision_bvh;
    std::vector<std::string> m_surface_names;
    std::unordered_map<std::string, formats::ParsedVcdScene, util::TransparentStringHash, std::equal_to<>> m_vcd_scenes;
    std::vector<SimSoundEvent> m_sound_event_ring;
    uint64_t m_next_sound_event_seq = 1u;
    uint32_t m_sound_events_this_tick = 0u;
    bool m_alt_foot_toggle = false;
    double m_next_overwatch_pa_time = 0.0;

    EffectDefaults m_effect_defaults{};
    std::unordered_map<uint32_t, glm::vec3> m_effect_ambients;
    std::unordered_map<uint32_t, uint32_t> m_tesla_materials;
    std::vector<PcfSystemBinding> m_pcf_systems;
    std::unordered_map<std::string, uint32_t, util::TransparentStringHash, std::equal_to<>> m_pcf_name_to_index;
    uint8_t m_particle_detail = 2u;
    std::vector<ParticleInstanceSnapshot> m_effect_particles;

    uint64_t m_rng_state = k_default_rng_seed; // Deterministic xorshift64* seed
};

} // namespace slw::sim
