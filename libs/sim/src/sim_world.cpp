#include "sim_world_internal.hpp"

#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/ecs/light_style.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/mat3x3.hpp>
#include <glm/mat4x4.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace slw::sim {

namespace {

SimEntityKind classify_entity(std::string_view cls) noexcept {
    if (util::equals_ignore_case(cls, "logic_auto")) return SimEntityKind::LogicAuto;
    if (util::equals_ignore_case(cls, "logic_timer")) return SimEntityKind::LogicTimer;
    if (util::equals_ignore_case(cls, "logic_relay")) return SimEntityKind::LogicRelay;
    if (util::equals_ignore_case(cls, "logic_case")) return SimEntityKind::LogicCase;
    if (util::equals_ignore_case(cls, "math_counter")) return SimEntityKind::MathCounter;
    if (util::equals_ignore_case(cls, "point_template")) return SimEntityKind::PointTemplate;
    if (util::equals_ignore_case(cls, "point_viewcontrol")) return SimEntityKind::PointViewcontrol;
    if (util::equals_ignore_case(cls, "info_target")) return SimEntityKind::InfoTarget;
    if (util::equals_ignore_case(cls, "env_zoom")) return SimEntityKind::EnvZoom;
    if (util::equals_ignore_case(cls, "env_fog_controller")) return SimEntityKind::EnvFogController;
    if (util::equals_ignore_case(cls, "env_tonemap_controller")) return SimEntityKind::EnvTonemapController;
    if (util::equals_ignore_case(cls, "env_sprite")) return SimEntityKind::EnvSprite;
    if (util::equals_ignore_case(cls, "env_physimpact")) return SimEntityKind::EnvPhysImpact;
    if (util::equals_ignore_case(cls, "light") || util::equals_ignore_case(cls, "light_spot") ||
        util::equals_ignore_case(cls, "light_dynamic") || util::equals_ignore_case(cls, "point_spotlight") ||
        util::equals_ignore_case(cls, "newLight_Point") || util::equals_ignore_case(cls, "newLight_Spot")) {
        return SimEntityKind::Light;
    }
    if (util::equals_ignore_case(cls, "path_track")) return SimEntityKind::PathTrack;
    if (util::equals_ignore_case(cls, "path_corner")) return SimEntityKind::PathCorner;
    if (util::equals_ignore_case(cls, "func_physbox")) return SimEntityKind::PropPhysics;
    if (util::equals_ignore_case(cls, "func_brush")) return SimEntityKind::FuncBrush;
    if (util::equals_ignore_case(cls, "func_illusionary")) return SimEntityKind::FuncIllusionary;
    if (util::equals_ignore_case(cls, "func_door")) return SimEntityKind::FuncDoor;
    if (util::equals_ignore_case(cls, "func_door_rotating")) return SimEntityKind::FuncDoorRotating;
    if (util::equals_ignore_case(cls, "func_rotating")) return SimEntityKind::FuncRotating;
    if (util::equals_ignore_case(cls, "func_tracktrain")) return SimEntityKind::FuncTracktrain;
    if (util::equals_ignore_case(cls, "prop_dynamic") || util::equals_ignore_case(cls, "prop_dynamic_override")) {
        return SimEntityKind::PropDynamic;
    }
    if (util::equals_ignore_case(cls, "prop_physics") || util::equals_ignore_case(cls, "prop_physics_multiplayer") ||
        util::equals_ignore_case(cls, "prop_physics_override") ||
        util::equals_ignore_case(cls, "prop_physics_respawnable")) {
        return SimEntityKind::PropPhysics;
    }
    if (util::equals_ignore_case(cls, "npc_template_maker") || util::equals_ignore_case(cls, "npc_maker")) {
        return SimEntityKind::NpcTemplateMaker;
    }
    if (util::equals_ignore_case(cls, "info_npc_spawn_destination")) return SimEntityKind::InfoNpcSpawnDestination;
    if (util::equals_ignore_case(cls, "info_node_hint") || util::equals_ignore_case(cls, "info_node_air_hint")) {
        return SimEntityKind::InfoNodeHint;
    }
    if (util::equals_ignore_case(cls, "scripted_sequence")) return SimEntityKind::ScriptedSequence;
    if (util::equals_ignore_case(cls, "aiscripted_schedule")) return SimEntityKind::AiScriptedSchedule;
    if (util::equals_ignore_case(cls, "ai_goal_actbusy")) return SimEntityKind::AiGoalActBusy;
    if (util::equals_ignore_case(cls, "ambient_generic")) return SimEntityKind::AmbientGeneric;
    if (util::equals_ignore_case(cls, "env_soundscape") || util::equals_ignore_case(cls, "env_soundscape_proxy")) {
        return SimEntityKind::EnvSoundscape;
    }
    if (util::equals_ignore_case(cls, "logic_choreographed_scene")) {
        return SimEntityKind::ChoreographedScene;
    }
    if (util::equals_ignore_case(cls, "point_tesla")) return SimEntityKind::PointTesla;
    if (util::equals_ignore_case(cls, "env_fire")) return SimEntityKind::EnvFire;
    if (util::equals_ignore_case(cls, "env_steam")) return SimEntityKind::EnvSteam;
    if (util::equals_ignore_case(cls, "env_spark")) return SimEntityKind::EnvSpark;
    if (util::equals_ignore_case(cls, "info_particle_system")) return SimEntityKind::InfoParticleSystem;
    if ((cls.size() > 4u && util::starts_with_ignore_case(cls, "npc_") &&
         !util::equals_ignore_case(cls, "npc_heli_avoidsphere")) ||
        util::equals_ignore_case(cls, "generic_actor")) {
        return SimEntityKind::Npc;
    }
    return SimEntityKind::Generic;
}

bool is_render_tracked_kind(SimEntityKind k) noexcept {
    switch (k) {
    case SimEntityKind::FuncBrush:
    case SimEntityKind::FuncIllusionary:
    case SimEntityKind::FuncDoor:
    case SimEntityKind::FuncDoorRotating:
    case SimEntityKind::FuncRotating:
    case SimEntityKind::FuncTracktrain:
    case SimEntityKind::PropDynamic:
    case SimEntityKind::PropPhysics:
    case SimEntityKind::Npc:
        return true;
    default:
        return false;
    }
}

float compute_box_extent_along_dir(const glm::vec3& size, const glm::vec3& dir) noexcept {
    const glm::vec3 ad = glm::abs(dir);
    return ad.x * size.x + ad.y * size.y + ad.z * size.z;
}

} // namespace

glm::mat4 interpolate_transform_matrix(const EntityRenderTransform& t, float alpha) noexcept {
    const float a = std::clamp(alpha, 0.0f, 1.0f);
    const glm::vec3 pos = glm::mix(t.prev_pos, t.curr_pos, a);
    const glm::quat rot = glm::normalize(glm::slerp(t.prev_rot, t.curr_rot, a));
    glm::mat4 m = glm::mat4_cast(rot);
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

void SimWorld::clear() {
    m_skeletons.clear();
    m_physics.clear();
    m_registry.clear();
    m_entity_handles.clear();
    m_target_index.clear();
    m_io_queue.clear();
    m_prev_sim_time = 0.0;
    m_sim_time = 0.0;
    m_tick_index = 0;
    m_hierarchy_stamp = 0;
    m_camera = {};
    m_fog = {};
    m_tonemap = {};
    m_soundscape = {};
    m_active_cam = entt::null;
    m_active_zoom = entt::null;
    m_active_fog = entt::null;
    m_active_tonemap = entt::null;
    m_default_fov43 = 75.0f;
    m_next_stress_entity_id = 0x80000000u;
    m_next_dynamic_npc_id = 500000u;
    m_cursor_input = {};
    m_has_camera_override = false;
    m_camera_override_origin = glm::vec3(0.0f);
    m_camera_override_angles = glm::vec3(0.0f);
    m_camera_override_fov43 = 75.0f;
    m_enable_head_tracking = true;
    m_enable_click_stimulus = true;
    m_cursor_world_valid = false;
    m_cursor_world_target = glm::vec3(0.0f);
    m_cursor_ray_origin = glm::vec3(0.0f);
    m_cursor_ray_dir = glm::vec3(1.0f, 0.0f, 0.0f);
    m_sound_stimulus_count = 0;
    m_water_surfaces.clear();
    m_nav_graph.clear();
    m_collision_bvh.clear();
    m_surface_names.clear();
    m_vcd_scenes.clear();
    m_sound_event_ring.clear();
    m_next_sound_event_seq = 1u;
    m_sound_events_this_tick = 0u;
    m_alt_foot_toggle = false;
    m_next_overwatch_pa_time = 0.0;
    m_effect_defaults = {};
    m_effect_ambients.clear();
    m_tesla_materials.clear();
    m_pcf_systems.clear();
    m_pcf_name_to_index.clear();
    m_effect_particles.clear();
    m_scratch_lower.clear();
    m_light_style_patterns.clear();
    m_scratch_style_multipliers.clear();
    m_scratch_targets.clear();
    m_scratch_ready_makers.clear();
    m_scratch_matching_hints.clear();
    m_scratch_exits.clear();
    m_scratch_actbusy_assign.clear();
    m_scratch_despawn.clear();
    m_scratch_dest_candidates.clear();
    m_scratch_ground_npcs.clear();
    m_scratch_nav_nodes.clear();
    m_rng_state = k_default_rng_seed;
}

uint32_t SimWorld::next_random() noexcept {
    uint64_t x = m_rng_state;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    m_rng_state = x;
    return static_cast<uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32u);
}

entt::entity SimWorld::find_entity(uint32_t external_id) const noexcept {
    return m_entity_handles.find(external_id);
}

entt::entity SimWorld::find_first_handle_by_target(std::string_view target_name) const noexcept {
    if (target_name.empty()) return entt::null;
    m_scratch_lower.resize(target_name.size());
    for (size_t i = 0; i < target_name.size(); ++i) {
        m_scratch_lower[i] = util::to_lower_ascii_char(target_name[i]);
    }
    const auto it = m_target_index.find(m_scratch_lower);
    if (it != m_target_index.end() && !it->second.empty()) {
        return it->second.front();
    }
    return entt::null;
}

uint32_t SimWorld::find_first_entity_by_target(std::string_view target_name) const noexcept {
    const entt::entity h = find_first_handle_by_target(target_name);
    if (h == entt::null || !m_registry.valid(h)) return k_invalid_entity_id;
    const auto* id = m_registry.try_get<ecs::EntityId>(h);
    return id ? id->value : k_invalid_entity_id;
}

void SimWorld::load(const formats::EntityList& list, const std::vector<EntityBounds>& bounds,
                    const formats::CollisionData& collision) {
    clear();

    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& src = list.entities[i];
        const uint32_t ext_id = static_cast<uint32_t>(i);
        const std::string class_name(src.class_name());
        const std::string target_name(src.target_name());
        const std::string parent_name(src.find_string("parentname").value_or(""));
        const SimEntityKind kind = classify_entity(class_name);
        const glm::vec3 origin = src.origin();
        const glm::vec3 angles = src.angles();
        const glm::quat init_rot = qangle_to_quat(angles);

        const bool start_disabled = src.find_int("StartDisabled").value_or(0) != 0;
        const int32_t render_mode = src.find_int("rendermode").value_or(0);
        const int32_t render_amt = src.find_int("renderamt").value_or(255);
        const bool enabled = !start_disabled;
        bool visible = !start_disabled && render_mode != 10 && render_amt > 0;
        const bool render_tracked = is_render_tracked_kind(kind);
        const uint32_t body_group = static_cast<uint32_t>(
            std::max<int32_t>(0, src.find_int("SetBodyGroup").value_or(src.find_int("body").value_or(0))));
        const int32_t spawn_flags = src.find_int("spawnflags").value_or(0);

        const entt::entity h = m_registry.create();
        m_registry.emplace<ecs::EntityId>(h, ext_id);
        m_registry.emplace<ecs::NameTag>(h, ecs::NameTag{ class_name, target_name, parent_name });
        m_registry.emplace<EntityKindTag>(h, kind);
        m_registry.emplace<EntityIoComponent>(h, EntityIoComponent{ src.properties, src.outputs });
        m_registry.emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ origin, angles, init_rot, false });
        m_registry.emplace<ecs::WorldTransform>(h, ecs::WorldTransform{ origin, angles, origin, init_rot, init_rot });
        m_registry.emplace<ecs::Visibility>(h, ecs::Visibility{ true, enabled, visible, render_tracked, body_group });
        m_registry.emplace<HierarchyVisit>(h);
        if (render_tracked) {
            m_registry.emplace<RenderTrackedTag>(h);
        }

        auto& lt = m_registry.get<ecs::LocalTransform>(h);
        auto& wt = m_registry.get<ecs::WorldTransform>(h);
        auto& vis = m_registry.get<ecs::Visibility>(h);

        switch (kind) {
        case SimEntityKind::FuncDoor: {
            DoorComponent dc{};
            dc.closed_pos = origin;
            dc.speed = std::max(1.0f, src.find_float("speed").value_or(100.0f));
            dc.wait = src.find_float("wait").value_or(-1.0f);
            const float lip = src.find_float("lip").value_or(0.0f);
            glm::vec3 move_dir = math::qangle_to_basis(src.find_vec3("movedir").value_or(glm::vec3(0.0f))).forward;
            const float move_len = glm::length(move_dir);
            if (move_len > 1e-4f) move_dir /= move_len;
            dc.open_pos = dc.closed_pos + move_dir * (100.0f - lip); // refined once bounds attached
            if ((spawn_flags & 1) != 0) {
                dc.progress = 1.0f;
                dc.target = 1.0f;
            }
            m_registry.emplace<DoorComponent>(h, dc);
            break;
        }
        case SimEntityKind::FuncDoorRotating: {
            DoorComponent dc{};
            dc.is_rotating = true;
            dc.closed_rot = init_rot;
            lt.local_quat = init_rot;
            lt.use_local_quat = true;
            dc.rot_distance_deg = src.find_float("distance").value_or(90.0f);
            dc.speed = std::max(1.0f, src.find_float("speed").value_or(100.0f));
            dc.wait = src.find_float("wait").value_or(-1.0f);
            glm::vec3 axis(0.0f, 0.0f, 1.0f);
            if ((spawn_flags & 64) != 0)
                axis = glm::vec3(1.0f, 0.0f, 0.0f);
            else if ((spawn_flags & 128) != 0)
                axis = glm::vec3(0.0f, 1.0f, 0.0f);
            if ((spawn_flags & 2) != 0) axis = -axis;
            dc.rot_axis_local = axis;
            if ((spawn_flags & 1) != 0) {
                dc.progress = 1.0f;
                dc.target = 1.0f;
                const glm::quat delta_q = glm::angleAxis(glm::radians(dc.rot_distance_deg), dc.rot_axis_local);
                lt.local_quat = glm::normalize(dc.closed_rot * delta_q);
                lt.angles = math::quat_to_qangle(lt.local_quat);
                wt.angles = lt.angles;
                wt.rot = lt.local_quat;
            }
            m_registry.emplace<DoorComponent>(h, dc);
            break;
        }
        case SimEntityKind::FuncRotating: {
            RotatingComponent rc{};
            rc.max_speed = std::max(0.0f, src.find_float("maxspeed").value_or(100.0f));
            rc.axis_local = glm::vec3(0.0f, 0.0f, 1.0f);
            if ((spawn_flags & 4) != 0)
                rc.axis_local = glm::vec3(1.0f, 0.0f, 0.0f);
            else if ((spawn_flags & 8) != 0)
                rc.axis_local = glm::vec3(0.0f, 1.0f, 0.0f);
            rc.initial_sign = ((spawn_flags & 2) != 0) ? -1.0f : 1.0f;
            rc.active = (spawn_flags & 1) != 0;
            rc.speed = rc.active ? (rc.initial_sign * rc.max_speed) : 0.0f;
            lt.local_quat = init_rot;
            lt.use_local_quat = true;
            m_registry.emplace<RotatingComponent>(h, rc);
            break;
        }
        case SimEntityKind::FuncTracktrain: {
            TrackTrainComponent tc{};
            tc.target_name = std::string(src.find_string("target").value_or(""));
            // In Source Engine func_tracktrain, "startspeed" is m_flMaxSpeed and "speed" is initial m_flSpeed.
            const auto speed_kv = src.find_float("speed");
            const auto max_speed_kv = src.find_float("startspeed");
            tc.speed = speed_kv.value_or(0.0f);
            tc.max_speed = std::max(0.0f, max_speed_kv.value_or(speed_kv.value_or(100.0f)));
            tc.height = src.find_float("height").value_or(0.0f);
            tc.orientation_type = src.find_int("orientationtype").value_or(1);
            tc.no_pitch = (spawn_flags & 1) != 0;
            if (tc.speed > 0.0f && tc.max_speed < tc.speed) {
                tc.max_speed = tc.speed;
            }
            m_registry.emplace<TrackTrainComponent>(h, std::move(tc));
            break;
        }
        case SimEntityKind::PathTrack: {
            m_registry.emplace<PathTrackComponent>(h);
            break;
        }
        case SimEntityKind::LogicTimer: {
            LogicTimerComponent tm{};
            tm.use_random = src.find_int("UseRandomTime").value_or(0) != 0;
            tm.refire = std::max(0.05f, src.find_float("RefireTime").value_or(1.0f));
            tm.lower = std::max(0.05f, src.find_float("LowerRandomBound").value_or(tm.refire));
            tm.upper = std::max(tm.lower, src.find_float("UpperRandomBound").value_or(tm.lower));
            tm.next_fire_at =
                tm.use_random ? (tm.lower + (tm.upper - tm.lower) * (static_cast<float>(next_random()) / 4294967296.0f))
                              : tm.refire;
            m_registry.emplace<LogicTimerComponent>(h, tm);
            break;
        }
        case SimEntityKind::LogicCase: {
            LogicCaseComponent lc{};
            for (uint32_t c = 1; c <= 16; ++c) {
                if (auto v = src.find_string(make_indexed_name("Case", c))) {
                    lc.values[c - 1u] = std::string(*v);
                }
            }
            m_registry.emplace<LogicCaseComponent>(h, std::move(lc));
            break;
        }
        case SimEntityKind::MathCounter: {
            MathCounterComponent mc{};
            mc.value = src.find_float("startvalue").value_or(0.0f);
            mc.min_val = src.find_float("min").value_or(0.0f);
            mc.max_val = src.find_float("max").value_or(0.0f);
            m_registry.emplace<MathCounterComponent>(h, mc);
            break;
        }
        case SimEntityKind::PointTemplate: {
            PointTemplateComponent pt{};
            pt.dont_remove = (spawn_flags & 1) != 0; // SF_TEMPLATE_DONTREMOVE
            for (uint32_t t = 1; t <= 16; ++t) {
                if (auto v = src.find_string(make_indexed_name("Template", t)); v && !v->empty()) {
                    pt.template_names.emplace_back(*v);
                }
            }
            m_registry.emplace<PointTemplateComponent>(h, std::move(pt));
            break;
        }
        case SimEntityKind::PointViewcontrol: {
            CameraControlComponent cc{};
            cc.target_name = std::string(src.find_string("target").value_or(""));
            const float fov = src.find_float("fov").value_or(75.0f);
            cc.fov43 = (fov > 1.0f && fov < 170.0f) ? fov : 75.0f;
            if (m_active_cam == entt::null) {
                m_active_cam = h;
                cc.active = true;
                m_default_fov43 = cc.fov43;
            }
            m_registry.emplace<CameraControlComponent>(h, std::move(cc));
            break;
        }
        case SimEntityKind::EnvZoom: {
            const float fov = src.find_float("FOV").value_or(75.0f);
            m_registry.emplace<ZoomControlComponent>(h, (fov > 1.0f && fov < 170.0f) ? fov : 75.0f);
            break;
        }
        case SimEntityKind::EnvFogController: {
            FogControllerComponent fc{};
            fc.enabled = src.find_int("fogenable").value_or(0) != 0;
            fc.blend = src.find_int("fogblend").value_or(0) != 0;
            fc.radial = src.find_int("fogradial").value_or(0) != 0;
            if (auto col = src.find_vec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                fc.color = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.find_vec3("fogcolor")) {
                fc.color = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto col = src.find_vec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
                fc.color2 = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            } else if (auto col2 = src.find_vec3("fogcolor2")) {
                fc.color2 = glm::clamp((*col2) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            if (auto d = src.find_vec3("fogdir")) {
                const float len = glm::length(*d);
                if (len > 1e-4f) fc.dir = (*d) / len;
            }
            fc.start = src.find_float("fogstart").value_or(512.0f);
            fc.end = src.find_float("fogend").value_or(20000.0f);
            fc.max_density = std::clamp(src.find_float("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
            fc.far_z = src.find_float("farz").value_or(-1.0f);
            fc.lerp_start_dist = fc.start;
            fc.lerp_end_dist = fc.end;
            fc.lerp_max_density = fc.max_density;
            fc.lerp_color = fc.color;
            fc.lerp_color2 = fc.color2;
            fc.from_start_dist = fc.start;
            fc.from_end_dist = fc.end;
            fc.from_max_density = fc.max_density;
            fc.from_color = fc.color;
            fc.from_color2 = fc.color2;
            fc.lerp_duration = std::max(0.0f, src.find_float("foglerptime").value_or(0.0f));
            const bool is_master = (spawn_flags & 1) != 0;
            if (m_active_fog == entt::null || is_master) {
                m_active_fog = h;
            }
            m_registry.emplace<FogControllerComponent>(h, fc);
            break;
        }
        case SimEntityKind::EnvTonemapController: {
            m_registry.emplace<TonemapControllerComponent>(h);
            if (m_active_tonemap == entt::null) {
                m_active_tonemap = h;
            }
            break;
        }
        case SimEntityKind::EnvSprite: {
            SpriteComponent sc{};
            if (auto col = src.find_vec3("rendercolor")) {
                sc.color = glm::clamp((*col) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            sc.alpha = std::clamp(static_cast<float>(src.find_int("renderamt").value_or(255)) / 255.0f, 0.0f, 1.0f);
            sc.scale = std::max(0.01f, src.find_float("scale").value_or(1.0f));
            sc.render_mode = src.find_int("rendermode").value_or(5);
            const bool start_on = (spawn_flags & 1) != 0;
            visible = (target_name.empty() || start_on) && sc.render_mode != 10 && sc.alpha > 0.0f;
            vis.visible = visible;
            vis.enabled = visible;
            m_registry.emplace<SpriteComponent>(h, sc);
            break;
        }
        case SimEntityKind::EnvPhysImpact: {
            PhysImpactComponent pi{};
            const auto finite_float_or = [](const std::optional<float>& v, float fallback) noexcept {
                return (v && std::isfinite(*v)) ? *v : fallback;
            };
            pi.magnitude = std::clamp(finite_float_or(src.find_float("magnitude"), 6.0f), 0.0f, 1000.0f);
            pi.distance = std::clamp(finite_float_or(src.find_float("distance"), 256.0f), 1.0f, 4096.0f);
            pi.target_name = std::string(src.find_string("directionentityname").value_or(""));
            pi.spawn_flags = spawn_flags;
            m_registry.emplace<PhysImpactComponent>(h, std::move(pi));
            break;
        }
        case SimEntityKind::Npc: {
            NpcComponent npc{};
            const bool is_bird = util::equals_ignore_case(class_name, "npc_crow") ||
                                 util::equals_ignore_case(class_name, "npc_pigeon") ||
                                 util::equals_ignore_case(class_name, "npc_seagull");
            const bool is_heli = util::equals_ignore_case(class_name, "npc_helicopter") ||
                                 util::equals_ignore_case(class_name, "npc_apache");
            const bool is_flyer = is_bird || util::equals_ignore_case(class_name, "npc_cscanner") || is_heli ||
                                  util::equals_ignore_case(class_name, "npc_combinegunship") ||
                                  util::equals_ignore_case(class_name, "npc_protozoan");
            const bool is_antlion = util::equals_ignore_case(class_name, "npc_antlion");
            npc.hull = is_flyer ? NpcHullKind::Air : NpcHullKind::Ground;
            npc.is_helicopter = is_heli;
            npc.is_stationary = util::equals_ignore_case(class_name, "npc_combine_camera") ||
                                util::equals_ignore_case(class_name, "npc_turret_floor") ||
                                util::equals_ignore_case(class_name, "npc_antlion_grub") ||
                                util::equals_ignore_case(class_name, "npc_furniture") ||
                                util::equals_ignore_case(class_name, "npc_abrams");
            npc.walk_speed = is_heli ? 480.0f : (is_flyer ? 130.0f : (is_antlion ? 110.0f : 68.0f));
            npc.run_speed = is_heli ? 850.0f : (is_flyer ? 220.0f : (is_antlion ? 260.0f : 160.0f));
            npc.walk_ref_speed = npc.walk_speed;
            npc.run_ref_speed = npc.run_speed;
            if (util::equals_ignore_case(class_name, "npc_antlion_grub")) {
                npc.separation_radius = 0.0f;
                npc.collision_radius = 0.0f;
            } else if (util::equals_ignore_case(class_name, "npc_headcrab")) {
                npc.collision_radius = 10.0f;
            } else if (util::equals_ignore_case(class_name, "npc_strider")) {
                npc.collision_radius = 48.0f;
            } else if (util::equals_ignore_case(class_name, "npc_abrams")) {
                npc.collision_radius = 64.0f;
            }
            npc.is_template = (spawn_flags & 2048) != 0;
            npc.sleeping = src.find_int("sleepstate").value_or(0) == 3;
            npc.hint_group = std::string(src.find_string("hintgroup").value_or(""));
            npc.initial_path_target = std::string(src.find_string("target").value_or(""));
            npc.configured_initial_path_target = npc.initial_path_target;
            npc.spawn_origin = origin;
            npc.spawn_angles = angles;
            npc.last_progress_pos = origin;
            npc.ambient_timer = 1.5 + 3.0 * (static_cast<double>(next_random()) / 4294967296.0);
            if (npc.is_template) {
                vis.visible = false;
            }
            m_registry.emplace<NpcComponent>(h, std::move(npc));
            if (is_bird) {
                BirdComponent bc{};
                bc.home_pos = origin;
                bc.cruise_speed = util::equals_ignore_case(class_name, "npc_seagull") ? 220.0f : 200.0f;
                bc.state = BirdState::IdleOnGround;
                bc.state_end_time = 2.0 + 4.0 * (static_cast<double>(next_random()) / 4294967296.0);
                m_registry.emplace<BirdComponent>(h, bc);
            }
            // EP2 npc_antlion_grub emits a warm bioluminescent dynamic point light from its glowing abdomen (C_AntlionGrub dlight)
            if (!npc.is_template && util::equals_ignore_case(class_name, "npc_antlion_grub")) {
                m_registry.emplace<AntlionGrubComponent>(h);
                const entt::entity light_ent = m_registry.create();
                const uint32_t light_id = m_next_stress_entity_id++;
                const math::BasisVectors basis = math::qangle_to_basis(angles);
                const glm::vec3 light_pos = origin - basis.forward * 10.0f + basis.up * 10.0f;
                m_registry.emplace<ecs::EntityId>(light_ent, light_id);
                ecs::WorldTransform lwt{};
                lwt.prev_pos = light_pos;
                lwt.pos = light_pos;
                m_registry.emplace<ecs::WorldTransform>(light_ent, lwt);
                ecs::Visibility lvis{};
                lvis.visible = true;
                lvis.enabled = true;
                lvis.alive = true;
                m_registry.emplace<ecs::Visibility>(light_ent, lvis);
                ecs::LightComponent lc{};
                lc.kind = ecs::LightKind::Point;
                lc.linear_color = math::srgb_to_linear(glm::vec3(1.0f, 0.68f, 0.15f));
                lc.intensity = 1250.0f;
                lc.radius = 135.0f;
                lc.constant_attn = 140.0f;
                lc.linear_attn = 0.0f;
                lc.quadratic_attn = 1.0f;
                lc.on = true;
                lc.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic;
                m_registry.emplace<ecs::LightComponent>(light_ent, lc);
                m_registry.emplace<ecs::LightStyle>(
                    light_ent, ecs::LightStyle{ 0, ecs::k_invalid_light_style_pattern, 1.0f, lc.intensity });
                m_entity_handles.set(light_id, light_ent);
            }
            break;
        }
        case SimEntityKind::NpcTemplateMaker: {
            NpcMakerComponent mk{};
            mk.template_name = std::string(src.find_string("TemplateName").value_or(""));
            mk.destination_group = std::string(src.find_string("DestinationGroup").value_or(""));
            mk.spawn_frequency = src.find_float("SpawnFrequency").value_or(5.0f);
            mk.radius = std::max(0.0f, src.find_float("Radius").value_or(0.0f));
            mk.max_npc_count = src.find_int("MaxNPCCount").value_or(1);
            mk.max_live_children = src.find_int("MaxLiveChildren").value_or(5);
            mk.criterion_visibility = src.find_int("CriterionVisibility").value_or(2);
            mk.criterion_distance = src.find_int("CriterionDistance").value_or(2);
            mk.infinite_children = (spawn_flags & 16) != 0 || mk.max_npc_count <= 0;
            mk.next_spawn_time = (mk.spawn_frequency >= 0.0f) ? 0.2 : 0.0;
            m_registry.emplace<NpcMakerComponent>(h, std::move(mk));
            break;
        }
        case SimEntityKind::InfoNpcSpawnDestination: {
            SpawnDestinationComponent sd{};
            sd.reuse_delay = std::max(0.0f, src.find_float("ReuseDelay").value_or(1.0f));
            m_registry.emplace<SpawnDestinationComponent>(h, sd);
            break;
        }
        case SimEntityKind::InfoNodeHint: {
            HintNodeComponent hn{};
            hn.node_id = src.find_int("nodeid").value_or(-1);
            hn.hint_type = src.find_int("hinttype").value_or(0);
            hn.hint_activity = std::string(src.find_string("hintactivity").value_or(""));
            hn.group = std::string(src.find_string("Group").value_or(""));
            hn.is_air = util::equals_ignore_case(class_name, "info_node_air_hint");
            hn.disabled = src.find_int("StartHintDisabled").value_or(0) != 0;
            m_registry.emplace<HintNodeComponent>(h, std::move(hn));
            break;
        }
        case SimEntityKind::PathCorner: {
            PathCornerComponent pc{};
            pc.next_target = std::string(src.find_string("target").value_or(""));
            pc.wait = std::max(0.0f, src.find_float("wait").value_or(0.0f));
            pc.speed = std::max(0.0f, src.find_float("speed").value_or(0.0f));
            m_registry.emplace<PathCornerComponent>(h, std::move(pc));
            // Also attach PathTrackComponent so func_tracktrain targeting path_corner still works
            m_registry.emplace<PathTrackComponent>(h);
            break;
        }
        case SimEntityKind::ScriptedSequence: {
            ScriptedSequenceComponent ss{};
            ss.target_npc_name = std::string(src.find_string("m_iszEntity").value_or(""));
            ss.entry_anim = std::string(src.find_string("m_iszEntry").value_or(""));
            ss.play_anim = std::string(src.find_string("m_iszPlay").value_or(""));
            ss.post_idle_anim = std::string(src.find_string("m_iszPostIdle").value_or(""));
            ss.idle_anim = std::string(src.find_string("m_iszIdle").value_or(""));
            ss.move_to = src.find_int("m_fMoveTo").value_or(0);
            ss.repeat = std::max(0.0f, src.find_float("m_flRepeat").value_or(0.0f));
            ss.radius = std::max(0.0f, src.find_float("m_flRadius").value_or(0.0f));
            ss.repeatable = (spawn_flags & 4) != 0;
            ss.loop_in_post_idle = (spawn_flags & 256) != 0;
            ss.loop_action = src.find_int("m_bLoopActionSequence").value_or(0) != 0;
            ss.disable_npc_collisions = src.find_int("m_bDisableNPCCollisions").value_or(0) != 0;
            ss.spawn_pending = (spawn_flags & 16) != 0 || target_name.empty();
            m_registry.emplace<ScriptedSequenceComponent>(h, std::move(ss));
            break;
        }
        case SimEntityKind::AiScriptedSchedule: {
            AiScriptedScheduleComponent sc{};
            sc.target_npc_name = std::string(src.find_string("m_iszEntity").value_or(""));
            sc.goal_ent_name = std::string(src.find_string("goalent").value_or(""));
            sc.schedule = src.find_int("schedule").value_or(2);
            m_registry.emplace<AiScriptedScheduleComponent>(h, std::move(sc));
            break;
        }
        case SimEntityKind::AiGoalActBusy: {
            AiGoalActBusyComponent ab{};
            ab.actor_name = std::string(src.find_string("actor").value_or(""));
            ab.search_range = std::max(64.0f, src.find_float("busysearchrange").value_or(2048.0f));
            ab.active = src.find_int("StartActive").value_or(0) != 0;
            m_registry.emplace<AiGoalActBusyComponent>(h, std::move(ab));
            break;
        }
        case SimEntityKind::PointTesla: {
            PointTeslaComponent pt{};
            pt.radius = std::max(1.0f, src.find_float("m_flRadius").value_or(200.0f));
            if (const auto col = src.find_string("m_Color"); col && !col->empty()) {
                if (const auto rgb = math::parse_vec3_ascii(*col)) {
                    pt.linear_color = math::srgb_to_linear(glm::clamp(*rgb / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)));
                }
            }
            pt.beam_count_min = std::clamp(src.find_int("beamcount_min").value_or(6), 1, 32);
            pt.beam_count_max = std::clamp(src.find_int("beamcount_max").value_or(8), pt.beam_count_min, 32);
            pt.thick_min = std::max(0.5f, src.find_float("thick_min").value_or(4.0f));
            pt.thick_max = std::max(pt.thick_min, src.find_float("thick_max").value_or(5.0f));
            pt.lifetime_min = std::max(0.05f, src.find_float("lifetime_min").value_or(0.3f));
            pt.lifetime_max = std::max(pt.lifetime_min, src.find_float("lifetime_max").value_or(0.3f));
            pt.interval_min = std::max(0.05f, src.find_float("interval_min").value_or(0.5f));
            pt.interval_max = std::max(pt.interval_min, src.find_float("interval_max").value_or(2.0f));
            pt.sound_name = std::string(src.find_string("m_SoundName").value_or(""));
            pt.spawn_flags = spawn_flags;
            pt.active = false;
            m_registry.emplace<PointTeslaComponent>(h, std::move(pt));
            break;
        }
        case SimEntityKind::EnvFire: {
            EnvFireComponent ef{};
            ef.fire_size = std::max(4.0f, src.find_float("firesize").value_or(64.0f));
            ef.fire_attack = std::max(0.0f, src.find_float("fireattack").value_or(4.0f));
            ef.health = std::max(0.1f, src.find_float("health").value_or(30.0f));
            ef.remaining_health = ef.health;
            ef.spawn_flags = spawn_flags;
            ef.active = ((spawn_flags & 4) != 0) && !start_disabled;
            ef.growth_t = (ef.active && ((spawn_flags & 8) != 0 || ef.fire_attack <= 1e-3f)) ? 1.0f : 0.0f;
            ef.flicker_phase = static_cast<float>(util::fnv1a_32_update(2166136261u, ext_id) & 0xFFFFu) *
                               (6.2831853f / 65535.0f);
            m_registry.emplace<EnvFireComponent>(h, std::move(ef));
            break;
        }
        case SimEntityKind::EnvSteam: {
            EnvSteamComponent es{};
            es.spread_speed = std::max(0.0f, src.find_float("SpreadSpeed").value_or(15.0f));
            es.speed = std::max(1.0f, src.find_float("Speed").value_or(120.0f));
            es.start_size = std::max(0.5f, src.find_float("StartSize").value_or(10.0f));
            es.end_size = std::max(0.5f, src.find_float("EndSize").value_or(25.0f));
            es.rate = std::max(0.0f, src.find_float("Rate").value_or(26.0f));
            es.jet_length = std::max(0.0f, src.find_float("JetLength").value_or(80.0f));
            es.roll_speed = src.find_float("RollSpeed").value_or(8.0f);
            if (const auto col = src.find_string("rendercolor"); col && !col->empty()) {
                if (const auto rgb = math::parse_vec3_ascii(*col)) {
                    es.linear_color = math::srgb_to_linear(glm::clamp(*rgb / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f)));
                }
            }
            es.render_alpha = std::clamp(static_cast<float>(render_amt) / 255.0f, 0.0f, 1.0f);
            es.active = (src.find_int("InitialState").value_or(0) != 0) && !start_disabled;
            m_registry.emplace<EnvSteamComponent>(h, std::move(es));
            break;
        }
        case SimEntityKind::EnvSpark: {
            EnvSparkComponent sp{};
            sp.magnitude = std::clamp(src.find_int("Magnitude").value_or(1), 1, 8);
            sp.trail_length = std::clamp(src.find_float("TrailLength").value_or(1.0f), 1.0f, 3.0f);
            const float raw_delay = src.find_float("MaxDelay").value_or(0.0f);
            sp.max_delay = (raw_delay > 1e-3f) ? raw_delay : 1.0f;
            sp.spawn_flags = spawn_flags;
            sp.active = ((spawn_flags & 64) != 0) && !start_disabled;
            sp.next_spark_time = sp.active ? 0.0 : 0.0;
            m_registry.emplace<EnvSparkComponent>(h, std::move(sp));
            break;
        }
        case SimEntityKind::InfoParticleSystem: {
            ParticleSystemComponent ps{};
            ps.effect_name = std::string(src.find_string("effect_name").value_or(""));
            const bool start_active = src.find_int("start_active").value_or(0) != 0;
            ps.active = start_active && !start_disabled;
            ps.pending_start = ps.active;
            for (uint32_t c = 0; c < 7u; ++c) {
                const std::string key = "cpoint" + std::to_string(c + 1u);
                if (auto cp_name = src.find_string(key); cp_name && !cp_name->empty()) {
                    ps.cpoint_names[c] = std::string(*cp_name);
                }
            }
            m_registry.emplace<ParticleSystemComponent>(h, std::move(ps));
            break;
        }
        default:
            break;
        }

        if (!target_name.empty()) {
            m_target_index[util::to_lower_ascii(target_name)].push_back(h);
        }
        m_entity_handles.set(ext_id, h);
    }

    // Mark any NPC referenced by npc_template_maker::TemplateName as a hidden template.
    {
        auto mk_view = m_registry.view<const NpcMakerComponent>();
        for (auto [mh, mk] : mk_view.each()) {
            if (mk.template_name.empty()) continue;
            const auto it = m_target_index.find(util::to_lower_ascii(mk.template_name));
            if (it == m_target_index.end()) continue;
            for (entt::entity th : it->second) {
                if (auto* npc = m_registry.try_get<NpcComponent>(th)) {
                    npc->is_template = true;
                    if (auto* t_vis = m_registry.try_get<ecs::Visibility>(th)) {
                        t_vis->visible = false;
                    }
                }
            }
        }
    }

    // Hide NPCs referenced by point_template without SF_TEMPLATE_DONTREMOVE (1) until ForceSpawn fires.
    // Keep is_template == false so SF_TEMPLATE_PRESERVE_NAMES templates accept runtime inputs after spawning.
    {
        auto pt_view = m_registry.view<const PointTemplateComponent>();
        for (auto [ph, pt] : pt_view.each()) {
            if (pt.dont_remove) continue;
            for (const auto& t_name : pt.template_names) {
                const auto it = m_target_index.find(util::to_lower_ascii(t_name));
                if (it == m_target_index.end()) continue;
                for (entt::entity th : it->second) {
                    if (m_registry.any_of<NpcComponent>(th)) {
                        if (auto* t_vis = m_registry.try_get<ecs::Visibility>(th)) {
                            t_vis->alive = false;
                            t_vis->enabled = false;
                            t_vis->visible = false;
                        }
                    }
                }
            }
        }
    }

    // Populate EnTT LightComponent + LightStyle for non-baked/toggleable/animated HL2 lights.
    for (const auto& ml : formats::extract_map_lights(list)) {
        if (ml.baked_in_lightmap) continue;
        const entt::entity handle = find_entity(ml.entity_index);
        if (handle == entt::null) continue;
        ecs::LightComponent lc{};
        lc.kind = static_cast<ecs::LightKind>(ml.kind);
        lc.linear_color = ml.linear_color;
        lc.intensity = ml.intensity;
        lc.radius = ml.radius;
        lc.constant_attn = ml.constant_attn;
        lc.linear_attn = ml.linear_attn;
        lc.quadratic_attn = ml.quadratic_attn;
        lc.stop_dot = ml.stop_dot;
        lc.stop_dot2 = ml.stop_dot2;
        lc.spot_exponent = ml.spot_exponent;
        lc.on = ml.starts_on;
        lc.flags = (ml.starts_on ? ecs::k_light_flag_enabled : 0u) | ecs::k_light_flag_dynamic;
        if (util::equals_ignore_case(ml.class_name, "newLight_Spot")) {
            lc.flags |= ecs::spot_falloff_flags(ml.spot_exponent);
        }
        m_registry.emplace_or_replace<ecs::LightComponent>(handle, lc);
        // Source light_spot 'pitch' overrides angles.x (positive=up vs QAngle positive=down).
        if (ml.kind == 1) {
            const glm::vec3 spot_angles = math::direction_to_qangle(ml.dir);
            const glm::quat spot_rot = qangle_to_quat(spot_angles);
            auto& lt = m_registry.get<ecs::LocalTransform>(handle);
            auto& wt = m_registry.get<ecs::WorldTransform>(handle);
            lt.angles = spot_angles;
            wt.angles = spot_angles;
            wt.rot = spot_rot;
            wt.prev_rot = spot_rot;
        }
        ecs::LightStyle ls{};
        ls.style_index = ml.style_index;
        ls.custom_pattern_id = intern_light_style_pattern(ml.custom_pattern);
        ls.current_multiplier = ecs::evaluate_light_style(ls.style_index, ml.custom_pattern, 0.0);
        ls.prev_effective_intensity = lc.on ? (lc.intensity * ls.current_multiplier) : 0.0f;
        m_registry.emplace_or_replace<ecs::LightStyle>(handle, ls);
    }

    // Apply optional model bounds to refine func_door travel distance.
    for (const auto& b : bounds) {
        const entt::entity h = find_entity(b.entity_id);
        if (h == entt::null) continue;
        m_registry.emplace_or_replace<ecs::LocalBounds>(h, ecs::LocalBounds{ b.local_mins, b.local_maxs });
        auto* dc = m_registry.try_get<DoorComponent>(h);
        if (!dc || dc->is_rotating) continue;
        const auto* io = m_registry.try_get<EntityIoComponent>(h);
        auto& lt = m_registry.get<ecs::LocalTransform>(h);
        auto& wt = m_registry.get<ecs::WorldTransform>(h);
        const float lip = find_prop(io, "lip").and_then(util::parse_float).value_or(0.0f);
        glm::vec3 move_dir =
            math::qangle_to_basis(find_prop(io, "movedir").and_then(math::parse_vec3_ascii).value_or(glm::vec3(0.0f)))
                .forward;
        const float move_len = glm::length(move_dir);
        if (move_len > 1e-4f) move_dir /= move_len;
        const glm::vec3 size = glm::max(b.local_maxs - b.local_mins, glm::vec3(0.0f));
        const glm::vec3 local_move_dir = glm::conjugate(qangle_to_quat(lt.angles)) * move_dir;
        const float travel = std::max(0.0f, compute_box_extent_along_dir(size, local_move_dir) - lip);
        dc->open_pos = dc->closed_pos + move_dir * travel;
        lt.origin = glm::mix(dc->closed_pos, dc->open_pos, dc->progress);
        wt.pos = lt.origin;
    }

    // Resolve info_particle_system cpoint1..cpoint7 targetnames after m_target_index is populated.
    {
        auto ps_view = m_registry.view<ParticleSystemComponent>();
        for (auto [h, ps] : ps_view.each()) {
            for (size_t c = 0; c < 7u; ++c) {
                if (!ps.cpoint_names[c].empty()) {
                    ps.cpoint_entities[c] = find_first_handle_by_target(ps.cpoint_names[c]);
                }
            }
        }
    }

    // Build reverse path_track links for func_tracktrain backward motion.
    auto pt_view = m_registry.view<PathTrackComponent, const EntityIoComponent>();
    for (auto [tr_handle, pt, io] : pt_view.each()) {
        if (auto next_name = find_prop(&io, "target"); next_name && !next_name->empty()) {
            const entt::entity next_handle = find_first_handle_by_target(*next_name);
            if (next_handle != entt::null && next_handle != tr_handle) {
                if (auto* next_pt = m_registry.try_get<PathTrackComponent>(next_handle);
                    next_pt && next_pt->prev_track == entt::null) {
                    next_pt->prev_track = tr_handle;
                }
            }
        }
    }

    // Resolve initial parenting hierarchy at Hammer-authored positions BEFORE func_tracktrain snaps to its first
    // path_track, so parented children (e.g. Black Mesa pistons) inherit the initial track snap offset.
    auto sync_init_view = m_registry.view<const ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, lt, wt] : sync_init_view.each()) {
        wt.pos = lt.origin;
        wt.angles = lt.angles;
        wt.rot = lt.use_local_quat ? lt.local_quat : qangle_to_quat(lt.angles);
    }
    auto parent_init_view = m_registry.view<const ecs::NameTag>();
    for (auto [h, tag] : parent_init_view.each()) {
        if (tag.parent_name.empty()) continue;
        const entt::entity p_h = find_first_handle_by_target(tag.parent_name);
        if (p_h != entt::null && p_h != h) {
            attach_parent(h, p_h);
        }
    }

    // Resolve initial placement & track targets for func_tracktrain.
    auto tr_view = m_registry.view<TrackTrainComponent, ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, tc, lt, wt] : tr_view.each()) {
        if (tc.target_name.empty()) continue;
        const entt::entity track_h = find_first_handle_by_target(tc.target_name);
        if (track_h == entt::null) continue;
        const auto& tr_lt = m_registry.get<ecs::LocalTransform>(track_h);
        lt.origin = tr_lt.origin + glm::vec3(0.0f, 0.0f, tc.height);
        wt.pos = lt.origin;
        tc.current_track = track_h;
        const auto* tr_io = m_registry.try_get<EntityIoComponent>(track_h);
        if (auto next_name = find_prop(tr_io, "target"); next_name && !next_name->empty()) {
            tc.next_track = find_first_handle_by_target(*next_name);
        } else {
            tc.next_track = track_h;
        }
    }
    resolve_hierarchy();
    auto snap_prev_view = m_registry.view<ecs::WorldTransform>();
    for (auto [h, wt] : snap_prev_view.each()) {
        wt.prev_pos = wt.pos;
        wt.prev_rot = wt.rot;
    }

    // Map spawn inputs can enable, impulse or remove bodies before the first tick.
    m_physics.load(list, collision);
    // Schedule and immediately drain t=0 logic_auto OnMapSpawn events.
    auto auto_view =
        m_registry.view<const ecs::EntityId, const EntityKindTag, const ecs::Visibility, EntityIoComponent>();
    for (auto [h, id, kind, vis, io] : auto_view.each()) {
        if (kind.kind == SimEntityKind::LogicAuto && vis.enabled) {
            m_io_queue.fire_output_list(0.0, id.value, id.value, io.outputs, "OnMapSpawn");
        }
    }
    uint32_t init_processed = 0;
    drain_ready_events(init_processed);
    resolve_hierarchy();

    auto prev_sync_view = m_registry.view<ecs::WorldTransform>();
    for (auto [h, wt] : prev_sync_view.each()) {
        wt.prev_pos = wt.pos;
        wt.prev_rot = wt.rot;
    }
    auto l_init_view = m_registry.view<const ecs::LightComponent, ecs::LightStyle>();
    for (auto [h, lc, ls] : l_init_view.each()) {
        ls.prev_effective_intensity = lc.on ? (lc.intensity * ls.current_multiplier) : 0.0f;
    }

    update_camera_snapshot();
    m_camera.prev_origin = m_camera.curr_origin;
    m_camera.prev_angles = m_camera.curr_angles;
    m_camera.prev_fov43 = m_camera.curr_fov43;
    update_fog_snapshot();
    update_tonemap_snapshot();

    // Attach audio components after all entities & target indices are populated.
    for (const auto& info : formats::extract_ambient_generics(list)) {
        const entt::entity h = find_entity(info.entity_index);
        if (h == entt::null || !m_registry.valid(h)) continue;
        AmbientGenericComponent ag{};
        if (!info.source_entity_name.empty()) {
            ag.source_entity = find_first_handle_by_target(info.source_entity_name);
        }
        ag.resolved_pos = info.origin;
        ag.radius = info.radius;
        ag.volume = info.volume;
        ag.pitch = info.pitch_start;
        ag.default_fade_in_secs = info.fade_in_secs;
        ag.default_fade_out_secs = info.fade_out_secs;
        ag.fade_in_secs = info.fade_in_secs;
        ag.fade_out_secs = info.fade_out_secs;
        ag.is_global = (info.spawnflags & formats::k_ambient_sf_play_everywhere) != 0u;
        ag.is_looped = (info.spawnflags & formats::k_ambient_sf_is_not_looped) == 0u;
        ag.playing = (info.spawnflags & formats::k_ambient_sf_start_silent) == 0u;
        ag.play_seq = ag.playing ? 1u : 0u;
        m_registry.emplace_or_replace<AmbientGenericComponent>(h, ag);
    }
    for (const auto& info : formats::extract_soundscapes(list)) {
        const entt::entity h = find_entity(info.entity_index);
        if (h == entt::null || !m_registry.valid(h)) continue;
        SoundscapeComponent sc{};
        sc.radius = info.radius;
        for (size_t p = 0; p < 8; ++p) {
            if (!info.position_targets[p].empty()) {
                sc.position_entities[p] = find_first_handle_by_target(info.position_targets[p]);
            }
        }
        m_registry.emplace_or_replace<SoundscapeComponent>(h, sc);
    }
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& src = list.entities[i];
        if (!util::equals_ignore_case(src.class_name(), "logic_choreographed_scene")) continue;
        const entt::entity h = find_entity(static_cast<uint32_t>(i));
        if (h == entt::null || !m_registry.valid(h)) continue;
        ChoreographedSceneComponent cs{};
        if (auto sf = src.find_string("SceneFile")) {
            cs.scene_file = util::to_lower_ascii(util::trim_ascii(*sf));
            util::normalize_slashes_in_place(cs.scene_file);
        }
        if (auto t1 = src.find_string("target1")) cs.targets[0] = std::string(util::trim_ascii(*t1));
        if (auto t2 = src.find_string("target2")) cs.targets[1] = std::string(util::trim_ascii(*t2));
        if (auto t3 = src.find_string("target3")) cs.targets[2] = std::string(util::trim_ascii(*t3));
        if (auto t4 = src.find_string("target4")) cs.targets[3] = std::string(util::trim_ascii(*t4));
        m_registry.emplace_or_replace<ChoreographedSceneComponent>(h, std::move(cs));
    }
    initialize_ropes(list);
    run_audio_system();
}

void SimWorld::attach_parent(entt::entity child_handle, entt::entity parent_handle) {
    if (child_handle == entt::null || parent_handle == entt::null || child_handle == parent_handle) return;
    if (!m_registry.valid(child_handle) || !m_registry.valid(parent_handle)) return;

    // Cycle check: ensure child is not an ancestor of parent_handle.
    entt::entity cur = parent_handle;
    const size_t max_steps = m_registry.storage<entt::entity>().size() + 1u;
    for (size_t guard = 0; guard < max_steps && cur != entt::null; ++guard) {
        if (cur == child_handle) return;
        const auto* pl = m_registry.try_get<ecs::ParentLink>(cur);
        cur = pl ? pl->parent : entt::null;
    }

    // Ensure both parent and child world transforms reflect any mid-tick motion before computing offsets.
    const uint32_t done = next_hierarchy_stamp();
    const uint32_t visiting = done - 1u;
    update_entity_world_transform(parent_handle, visiting, done);
    update_entity_world_transform(child_handle, visiting, done);

    const auto& p_wt = m_registry.get<ecs::WorldTransform>(parent_handle);
    const auto& c_wt = m_registry.get<ecs::WorldTransform>(child_handle);
    const uint32_t p_ext_id = m_registry.get<ecs::EntityId>(parent_handle).value;
    const glm::quat inv_parent_rot = glm::conjugate(p_wt.rot);

    ecs::ParentLink link{};
    link.parent = parent_handle;
    link.parent_external_id = p_ext_id;
    link.local_pos_offset = inv_parent_rot * (c_wt.pos - p_wt.pos);
    link.local_rot_offset = glm::normalize(inv_parent_rot * c_wt.rot);
    m_registry.emplace_or_replace<ecs::ParentLink>(child_handle, link);
    m_physics.sync_parent({ m_registry.get<ecs::EntityId>(child_handle).value, c_wt.pos, c_wt.rot }, true);
}

void SimWorld::update_entity_world_transform(entt::entity handle, uint32_t visiting_stamp, uint32_t done_stamp) {
    if (handle == entt::null || !m_registry.valid(handle)) return;
    auto* visit = m_registry.try_get<HierarchyVisit>(handle);
    if (!visit || visit->stamp == done_stamp || visit->stamp == visiting_stamp) return;

    visit->stamp = visiting_stamp;
    auto& wt = m_registry.get<ecs::WorldTransform>(handle);
    if (const auto* pl = m_registry.try_get<ecs::ParentLink>(handle);
        pl && pl->parent != entt::null && m_registry.valid(pl->parent)) {
        update_entity_world_transform(pl->parent, visiting_stamp, done_stamp);
        const auto& p_wt = m_registry.get<ecs::WorldTransform>(pl->parent);
        wt.pos = p_wt.pos + p_wt.rot * pl->local_pos_offset;
        wt.rot = glm::normalize(p_wt.rot * pl->local_rot_offset);
        wt.angles = math::quat_to_qangle(wt.rot);
    } else if (const auto* lt = m_registry.try_get<ecs::LocalTransform>(handle)) {
        wt.pos = lt->origin;
        wt.rot = lt->use_local_quat ? glm::normalize(lt->local_quat) : qangle_to_quat(lt->angles);
        wt.angles = lt->use_local_quat ? math::quat_to_qangle(wt.rot) : lt->angles;
    }
    visit->stamp = done_stamp;
}

uint32_t SimWorld::next_hierarchy_stamp() {
    m_hierarchy_stamp += 2u;
    if (m_hierarchy_stamp == 0u) {
        auto reset_view = m_registry.view<HierarchyVisit>();
        for (auto [h, v] : reset_view.each()) {
            v.stamp = 0u;
        }
        m_hierarchy_stamp = 2u;
    }
    return m_hierarchy_stamp;
}

void SimWorld::kill_entity(entt::entity handle) {
    if (handle == entt::null || !m_registry.valid(handle)) return;
    auto* vis = m_registry.try_get<ecs::Visibility>(handle);
    if (!vis || !vis->alive) return;

    m_physics.input(m_registry.get<ecs::EntityId>(handle).value, "Kill");
    if (m_registry.any_of<ScriptedSequenceComponent>(handle)) {
        cancel_scripted_sequence(handle);
    }
    if (auto* ps = m_registry.try_get<ParticleSystemComponent>(handle)) {
        ps->active = false;
        ps->pending_start = false;
        ps->pending_end_cap = false;
        ps->instances.clear();
        ps->pending_children.clear();
    }

    if (m_registry.any_of<NpcComponent>(handle)) {
        despawn_npc(handle);
    } else {
        vis->alive = false;
        vis->enabled = false;
        vis->visible = false;
    }
    if (m_active_cam == handle) m_active_cam = entt::null;
    if (m_active_zoom == handle) m_active_zoom = entt::null;
    if (m_active_fog == handle) m_active_fog = entt::null;
    if (m_active_tonemap == handle) m_active_tonemap = entt::null;
}

void SimWorld::kill_entity_hierarchy(entt::entity root) {
    if (root == entt::null || !m_registry.valid(root)) return;
    std::vector<entt::entity> queue;
    queue.push_back(root);
    for (size_t idx = 0; idx < queue.size(); ++idx) {
        const entt::entity cur = queue[idx];
        auto pl_view = m_registry.view<const ecs::ParentLink, const ecs::Visibility>();
        for (auto [ch, pl, cvis] : pl_view.each()) {
            if (!cvis.alive || pl.parent != cur) continue;
            if (std::find(queue.begin(), queue.end(), ch) == queue.end()) {
                queue.push_back(ch);
            }
        }
    }
    // Kill children first (reverse BFS order) so parent references remain valid during cancel/despawn.
    for (size_t i = queue.size(); i > 0; --i) {
        kill_entity(queue[i - 1u]);
    }
}

void SimWorld::resolve_hierarchy() {
    const uint32_t done = next_hierarchy_stamp();
    const uint32_t visiting = done - 1u;
    auto view = m_registry.view<ecs::WorldTransform, HierarchyVisit>();
    for (auto [h, wt, v] : view.each()) {
        update_entity_world_transform(h, visiting, done);
    }
}

void SimWorld::step(double dt) {
    if (dt <= 0.0) return;

    m_prev_sim_time = m_sim_time;
    m_sim_time += dt;
    m_tick_index += 1u;
    m_sound_events_this_tick = 0u;

    // 1. Save previous world transforms & light intensities for smooth Render-thread interpolation
    {
        auto wt_view = m_registry.view<ecs::WorldTransform>();
        for (auto [handle, wt] : wt_view.each()) {
            wt.prev_pos = wt.pos;
            wt.prev_rot = wt.rot;
        }
        auto l_view = m_registry.view<const ecs::LightComponent, ecs::LightStyle>();
        for (auto [handle, lc, ls] : l_view.each()) {
            ls.prev_effective_intensity = lc.on ? (lc.intensity * ls.current_multiplier) : 0.0f;
        }
        auto a_view = m_registry.view<AnimComponent>();
        for (auto [handle, ac] : a_view.each()) {
            ac.prev_cycle = ac.cycle;
            ac.prev_seq_prev_cycle = ac.prev_seq_cycle;
            ac.prev_blend_weight = ac.blend_weight;
            if (ac.pose_param_count > 0u) {
                std::copy_n(ac.pose_params.data(), std::min<size_t>(ac.pose_param_count, ac.pose_params.size()),
                            ac.prev_pose_params.data());
            }
        }
    }

    // 2. Drain ready Entity I/O events
    uint32_t processed = 0;
    drain_ready_events(processed);

    // 3. Execute EnTT simulation systems in deterministic order
    const float fdt = static_cast<float>(dt);
    run_stress_motion_system(dt);
    run_timer_system();
    run_door_system(fdt);
    run_rotating_system(fdt);
    run_track_train_system(fdt);
    run_buoyancy_system(fdt);
    for (const auto& pose : m_physics.step(fdt, m_water_surfaces)) {
        auto h = find_entity(pose.entity);
        if (h == entt::null || m_registry.any_of<ecs::ParentLink>(h)) continue;
        auto& lt = m_registry.get<ecs::LocalTransform>(h);
        lt.origin = pose.position;
        lt.local_quat = pose.rotation;
        lt.use_local_quat = true;
    }
    emit_physics_outputs();
    run_fog_lerp_system();
    run_npc_maker_system();
    run_act_busy_system();
    run_scripted_sequence_system();
    run_ambient_fsm_system();
    run_bird_system(fdt);
    run_npc_navigation_system(fdt);
    run_head_tracking_system(fdt);
    run_anim_system(fdt);
    run_npc_ambient_audio_system();
    run_choreographed_scene_system(fdt);

    // 3b. Drain 0-delay outputs queued by timers/doors/tracks on this same tick
    drain_ready_events(processed);

    // 4. Resolve parent->child hierarchy, lightstyles, and snapshots directly from SimRegistry
    resolve_hierarchy();
    run_rope_system(fdt);
    run_effects_system(fdt);
    run_pcf_system(fdt);
    // Runtime SetParent transfers transform authority to the hierarchy until ClearParent.
    auto parented = m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::ParentLink>();
    for (auto [h, id, wt, link] : parented.each()) {
        m_physics.sync_parent({ id.value, wt.pos, wt.rot }, true);
    }
    run_light_style_system();
    update_camera_snapshot();
    update_fog_snapshot();
    update_tonemap_snapshot();
    update_cursor_world_target();
    run_audio_system();
}

void SimWorld::write_snapshot(SimSnapshot& out_snapshot) const {
    out_snapshot.prev_sim_time = m_prev_sim_time;
    out_snapshot.sim_time = m_sim_time;
    out_snapshot.tick_index = m_tick_index;
    out_snapshot.camera = m_camera;
    out_snapshot.fog = m_fog;
    out_snapshot.tonemap = m_tonemap;

    out_snapshot.ropes.clear();
    auto rope_parent = [&](entt::entity handle) -> std::optional<RopeAnchorSnapshot> {
        const auto* link = m_registry.try_get<ecs::ParentLink>(handle);
        if (!link || !m_registry.valid(link->parent)) return std::nullopt;
        const auto& parent = m_registry.get<ecs::WorldTransform>(link->parent);
        const auto& child = m_registry.get<ecs::WorldTransform>(handle);
        // A reparent on this tick has no matching previous attachment frame.
        if (glm::distance(parent.prev_pos + parent.prev_rot * link->local_pos_offset, child.prev_pos) > 1e-3f)
            return std::nullopt;
        return RopeAnchorSnapshot{ parent.prev_pos, parent.pos, parent.prev_rot, parent.rot, link->local_pos_offset };
    };
    auto rope_view = m_registry.view<const ecs::EntityId, const RopeComponent, const ecs::Visibility>();
    for (auto [handle, id, rope, vis] : rope_view.each()) {
        RopeSnapshot dst{};
        dst.entity_id = id.value;
        dst.node_count = rope.simulation.node_count();
        const auto* end_vis = m_registry.try_get<ecs::Visibility>(rope.end);
        dst.visible = vis.alive && vis.visible && end_vis && end_vis->alive;
        const auto previous = rope.simulation.previous_positions();
        const auto current = rope.simulation.positions();
        std::copy(previous.begin(), previous.end(), dst.prev_points.begin());
        std::copy(current.begin(), current.end(), dst.curr_points.begin());
        dst.start_parent = rope_parent(handle);
        if (m_registry.valid(rope.end)) dst.end_parent = rope_parent(rope.end);
        out_snapshot.ropes.push_back(dst);
    }

    out_snapshot.transforms.clear();
    auto tr_view =
        m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const RenderTrackedTag>();
    for (auto [h, id, wt, vis] : tr_view.each()) {
        EntityRenderTransform dst{};
        dst.entity_id = id.value;
        if (const auto* npc = m_registry.try_get<NpcComponent>(h)) {
            dst.template_entity_id = npc->template_entity_id;
        }
        dst.prev_pos = wt.prev_pos;
        dst.curr_pos = wt.pos;
        dst.prev_rot = wt.prev_rot;
        dst.curr_rot = wt.rot;
        dst.visible = vis.alive && vis.visible;
        dst.body_group = vis.body_group;
        out_snapshot.transforms.push_back(dst);
    }

    out_snapshot.sprites.clear();
    auto sp_view =
        m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const SpriteComponent>();
    for (auto [h, id, wt, vis, sp] : sp_view.each()) {
        SpriteSnapshot dst{};
        dst.entity_id = id.value;
        dst.prev_pos = wt.prev_pos;
        dst.curr_pos = wt.pos;
        dst.color = sp.color;
        dst.alpha = sp.alpha;
        dst.scale = sp.scale;
        dst.visible = vis.alive && vis.visible && sp.render_mode != 10 && sp.alpha > 0.0f && sp.scale > 0.0f;
        dst.render_mode = sp.render_mode;
        out_snapshot.sprites.push_back(dst);
    }

    const uint32_t particle_cap = effective_particle_cap();
    const size_t particle_count = std::min<size_t>(m_effect_particles.size(), particle_cap);
    out_snapshot.particles.assign(m_effect_particles.begin(),
                                  m_effect_particles.begin() + static_cast<std::ptrdiff_t>(particle_count));

    out_snapshot.lights.clear();
    auto light_view =
        m_registry
            .view<const ecs::EntityId, const ecs::WorldTransform, const ecs::LightComponent, const ecs::LightStyle>();
    for (auto [handle, id, wt, lc, ls] : light_view.each()) {
        if (const auto* vis = m_registry.try_get<ecs::Visibility>(handle); vis && !vis->alive) {
            continue;
        }
        LightSnapshot dst{};
        dst.entity_id = id.value;
        dst.kind = static_cast<uint8_t>(lc.kind);
        dst.flags = lc.on ? (lc.flags | ecs::k_light_flag_enabled) : (lc.flags & ~ecs::k_light_flag_enabled);
        dst.prev_pos = wt.prev_pos;
        dst.curr_pos = wt.pos;
        const glm::vec3 prev_fwd = wt.prev_rot * glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 curr_fwd = wt.rot * glm::vec3(1.0f, 0.0f, 0.0f);
        dst.prev_dir = (glm::length(prev_fwd) > 1e-4f) ? glm::normalize(prev_fwd) : glm::vec3(0.0f, 0.0f, -1.0f);
        dst.curr_dir = (glm::length(curr_fwd) > 1e-4f) ? glm::normalize(curr_fwd) : glm::vec3(0.0f, 0.0f, -1.0f);
        dst.linear_color = lc.linear_color;
        const float eff_intensity = lc.on ? (lc.intensity * ls.current_multiplier) : 0.0f;
        dst.prev_intensity = ls.prev_effective_intensity;
        dst.curr_intensity = eff_intensity;
        dst.radius = lc.radius;
        dst.constant_attn = lc.constant_attn;
        dst.linear_attn = lc.linear_attn;
        dst.quadratic_attn = lc.quadratic_attn;
        dst.stop_dot = lc.stop_dot;
        dst.stop_dot2 = lc.stop_dot2;
        dst.spot_exponent = lc.spot_exponent;
        out_snapshot.lights.push_back(dst);
    }

    // Dynamic flickering point lights emitted by active env_fire entities.
    {
        auto fire_view =
            m_registry
                .view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const EnvFireComponent>();
        const glm::vec3 fire_linear_color = math::srgb_to_linear(glm::vec3(1.0f, 0.55f, 0.16f));
        for (auto [handle, id, wt, vis, fire] : fire_view.each()) {
            if (!vis.alive) continue;
            if (fire.curr_light_intensity <= 0.0f && fire.prev_light_intensity <= 0.0f) continue;
            const glm::vec3 offset(0.0f, 0.0f, fire.fire_size * 0.45f);
            LightSnapshot dst{};
            dst.entity_id = id.value;
            dst.kind = static_cast<uint8_t>(ecs::LightKind::Point);
            dst.flags = (fire.curr_light_intensity > 0.0f ? ecs::k_light_flag_enabled : 0u) | ecs::k_light_flag_dynamic;
            dst.prev_pos = wt.prev_pos + offset;
            dst.curr_pos = wt.pos + offset;
            dst.linear_color = fire_linear_color;
            dst.prev_intensity = fire.prev_light_intensity;
            dst.curr_intensity = fire.curr_light_intensity;
            dst.radius = fire.fire_size * 3.5f;
            dst.constant_attn = 200.0f;
            dst.linear_attn = 0.0f;
            dst.quadratic_attn = 1.0f;
            out_snapshot.lights.push_back(dst);
        }
    }

    out_snapshot.anims.clear();
    auto anim_view = m_registry.view<const ecs::EntityId, const ecs::Visibility, const AnimComponent>();
    for (auto [handle, id, vis, ac] : anim_view.each()) {
        if (!vis.alive || ac.skeleton_index >= m_skeletons.size()) continue;
        const auto& skel = m_skeletons[ac.skeleton_index];
        AnimSnapshot dst{};
        dst.entity_id = id.value;
        dst.skeleton_index = ac.skeleton_index;
        dst.seq = ac.seq;
        dst.prev_seq = ac.prev_seq;
        dst.prev_cycle = ac.prev_cycle;
        dst.curr_cycle = ac.cycle;
        dst.prev_seq_prev_cycle = ac.prev_seq_prev_cycle;
        dst.prev_seq_curr_cycle = ac.prev_seq_cycle;
        dst.prev_blend_weight = ac.prev_blend_weight;
        dst.curr_blend_weight = ac.blend_weight;
        dst.prev_pose_params = ac.prev_pose_params;
        dst.curr_pose_params = ac.pose_params;
        dst.pose_param_count = ac.pose_param_count;
        dst.looping = (ac.seq >= 0 && static_cast<size_t>(ac.seq) < skel.sequences.size())
                          ? skel.sequences[static_cast<size_t>(ac.seq)].looping
                          : false;
        dst.prev_seq_looping = (ac.prev_seq >= 0 && static_cast<size_t>(ac.prev_seq) < skel.sequences.size())
                                   ? skel.sequences[static_cast<size_t>(ac.prev_seq)].looping
                                   : false;
        out_snapshot.anims.push_back(dst);
    }

    out_snapshot.ambient_generics.clear();
    auto ag_view = m_registry.view<const ecs::EntityId, const ecs::Visibility, const AmbientGenericComponent>();
    for (auto [handle, id, vis, ag] : ag_view.each()) {
        if (!vis.alive) continue;
        AmbientGenericSnapshot dst{};
        dst.entity_id = id.value;
        dst.pos = ag.resolved_pos;
        dst.volume = ag.volume;
        dst.pitch = ag.pitch;
        dst.fade_in_secs = ag.fade_in_secs;
        dst.fade_out_secs = ag.fade_out_secs;
        dst.radius = ag.radius;
        dst.play_seq = ag.play_seq;
        dst.playing = ag.playing;
        dst.is_global = ag.is_global;
        dst.is_looped = ag.is_looped;
        out_snapshot.ambient_generics.push_back(dst);
    }
    out_snapshot.soundscape = m_soundscape;
    out_snapshot.sound_events = m_sound_event_ring;

    // Export strongest active helicopter rotor-wash hit point over a WaterSurfaceBox.
    const RotorWashQuery wash = find_strongest_rotor_wash(m_registry, m_water_surfaces);
    out_snapshot.rotor_wash = {};
    if (wash.active) {
        out_snapshot.rotor_wash.active = true;
        out_snapshot.rotor_wash.entity_id = wash.entity_id;
        out_snapshot.rotor_wash.prev_water_pos = wash.prev_water_pos;
        out_snapshot.rotor_wash.curr_water_pos = wash.curr_water_pos;
        out_snapshot.rotor_wash.prev_strength = wash.prev_strength;
        out_snapshot.rotor_wash.curr_strength = wash.curr_strength;
        out_snapshot.rotor_wash.radius = wash.radius;
        out_snapshot.rotor_wash.velocity_xy = wash.velocity_xy;
    }
}

uint32_t SimWorld::intern_light_style_pattern(std::string_view pattern) {
    if (pattern.empty()) {
        return ecs::k_invalid_light_style_pattern;
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_light_style_patterns.size()); ++i) {
        if (m_light_style_patterns[i] == pattern) {
            return i;
        }
    }
    const uint32_t id = static_cast<uint32_t>(m_light_style_patterns.size());
    m_light_style_patterns.emplace_back(pattern);
    return id;
}

void SimWorld::run_light_style_system() {
    // Pre-evaluate built-in (0..11) and interned custom patterns once per tick.
    std::array<float, 12> builtin_mult{};
    for (int32_t i = 0; i < 12; ++i) {
        builtin_mult[static_cast<size_t>(i)] = ecs::evaluate_light_style(i, {}, m_sim_time);
    }
    m_scratch_style_multipliers.resize(m_light_style_patterns.size());
    for (size_t i = 0; i < m_light_style_patterns.size(); ++i) {
        m_scratch_style_multipliers[i] = ecs::evaluate_light_style(0, m_light_style_patterns[i], m_sim_time);
    }

    const float t = static_cast<float>(m_sim_time);
    auto view = m_registry.view<ecs::LightStyle>();
    for (auto [handle, ls] : view.each()) {
        if (const auto* orbit = m_registry.try_get<ecs::StressOrbitComponent>(handle); orbit && orbit->flicker) {
            ls.current_multiplier = 0.65f + 0.35f * std::sin(t * 6.5f + orbit->phase * 3.0f);
            continue;
        }
        if (ls.custom_pattern_id < m_scratch_style_multipliers.size()) {
            ls.current_multiplier = m_scratch_style_multipliers[ls.custom_pattern_id];
        } else if (ls.style_index >= 0 && ls.style_index < 12) {
            ls.current_multiplier = builtin_mult[static_cast<size_t>(ls.style_index)];
        } else {
            ls.current_multiplier = 1.0f;
        }
    }
}

void SimWorld::run_stress_motion_system(double dt) {
    (void)dt;
    // Constant pitch quaternion for tangent = (-sin(a), cos(a), -0.25f) with roll = 0.
    // Eliminates the per-entity direction_to_qangle -> qangle_to_quat Euler round-trip.
    constexpr float k_half_pi = 1.5707963267948966f;
    // pitch = asin(0.25 / sqrt(1.0625)) = 0.24497866312686414 rad
    constexpr float k_cp2 = 0.9925077030059216f; // cos(pitch / 2)
    constexpr float k_sp2 = 0.12218207510068808f; // sin(pitch / 2)
    const float t = static_cast<float>(m_sim_time);

    auto view = m_registry.view<ecs::LocalTransform, ecs::WorldTransform, const ecs::StressOrbitComponent>();
    for (auto [handle, lt, wt, orbit] : view.each()) {
        const float angle = orbit.phase + t * orbit.angular_speed;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float vz = std::sin(angle * 2.1f + orbit.phase) * orbit.vertical_amp;
        const glm::vec3 new_pos(orbit.center.x + c * orbit.orbit_radius, orbit.center.y + s * orbit.orbit_radius,
                                orbit.center.z + vz);
        lt.origin = new_pos;
        wt.pos = new_pos;

        // Exact Rz(angle + pi/2) * Ry(k_pitch_rad) unit quaternion (no atan2/asin/mat3/normalize).
        const float half_yaw = 0.5f * (angle + k_half_pi);
        const float cy2 = std::cos(half_yaw);
        const float sy2 = std::sin(half_yaw);
        const glm::quat q(k_cp2 * cy2, -k_sp2 * sy2, k_sp2 * cy2, k_cp2 * sy2);
        lt.local_quat = q;
        lt.use_local_quat = true;
        wt.rot = q;
    }
}

void SimWorld::spawn_stress_lights(uint32_t count, const glm::vec3& center) {
    const uint32_t clamped = std::min<uint32_t>(count, 1024u);
    for (uint32_t i = 0; i < clamped; ++i) {
        const float fi = static_cast<float>(i);
        const float ring = static_cast<float>(i % 8u);
        const float phase = fi * 0.6180339887f * 6.2831853f;
        const float radius = 90.0f + ring * 85.0f;
        const float height = 16.0f + static_cast<float>((i / 8u) % 5u) * 32.0f;

        const float h = std::fmod(fi * 0.6180339887f, 1.0f) * 6.0f;
        const float f = h - std::floor(h);
        glm::vec3 col(1.0f);
        const int seg = static_cast<int>(h) % 6;
        if (seg == 0)
            col = { 1.0f, f, 0.15f };
        else if (seg == 1)
            col = { 1.0f - f, 1.0f, 0.15f };
        else if (seg == 2)
            col = { 0.15f, 1.0f, f };
        else if (seg == 3)
            col = { 0.15f, 1.0f - f, 1.0f };
        else if (seg == 4)
            col = { f, 0.15f, 1.0f };
        else
            col = { 1.0f, 0.15f, 1.0f - f };

        const entt::entity e = m_registry.create();
        const uint32_t id = m_next_stress_entity_id++;
        m_registry.emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, height);
        orbit.orbit_radius = radius;
        orbit.angular_speed = ((i & 1u) ? 0.45f : -0.35f) + 0.08f * ring;
        orbit.vertical_amp = 18.0f + 6.0f * (ring * 0.5f);
        orbit.phase = phase;
        orbit.base_intensity = 2.0f;
        orbit.flicker = (i % 4u) == 0u;
        m_registry.emplace<ecs::StressOrbitComponent>(e, orbit);

        const glm::vec3 init_pos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 init_tangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat init_rot = qangle_to_quat(math::direction_to_qangle(init_tangent));
        m_registry.emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ init_pos, glm::vec3(0.0f), init_rot, true });
        m_registry.emplace<ecs::WorldTransform>(
            e, ecs::WorldTransform{ init_pos, glm::vec3(0.0f), init_pos, init_rot, init_rot });
        m_registry.emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, false, 0u });
        m_registry.emplace<HierarchyVisit>(e);

        ecs::LightComponent lc{};
        lc.kind = (i % 5u == 0u) ? ecs::LightKind::Spot : ecs::LightKind::Point;
        lc.linear_color = glm::pow(col, glm::vec3(2.2f));
        lc.intensity = (lc.kind == ecs::LightKind::Spot) ? 2.5f : 1.5f;
        lc.radius = 220.0f;
        lc.constant_attn = 1.0f;
        lc.linear_attn = 0.01f;
        lc.quadratic_attn = 0.0002f;
        lc.stop_dot = std::cos(glm::radians(22.0f));
        lc.stop_dot2 = std::cos(glm::radians(38.0f));
        lc.spot_exponent = 2.0f;
        lc.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic;
        lc.on = true;
        m_registry.emplace<ecs::LightComponent>(e, lc);
        m_registry.emplace<ecs::LightStyle>(
            e, ecs::LightStyle{ 0, ecs::k_invalid_light_style_pattern, 1.0f, lc.intensity });
        m_entity_handles.set(id, e);
    }
}

void SimWorld::spawn_stress_entities(uint32_t count, const glm::vec3& center) {
    const uint32_t clamped = std::min<uint32_t>(count, 4096u);
    for (uint32_t i = 0; i < clamped; ++i) {
        const float fi = static_cast<float>(i);
        const float phase = fi * 0.37f;
        const float radius = 64.0f + static_cast<float>(i % 16u) * 32.0f;
        const entt::entity e = m_registry.create();
        const uint32_t id = m_next_stress_entity_id++;
        m_registry.emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, static_cast<float>(i % 6u) * 20.0f);
        orbit.orbit_radius = radius;
        orbit.angular_speed = 0.5f + 0.05f * static_cast<float>(i % 7u);
        orbit.vertical_amp = 12.0f;
        orbit.phase = phase;
        m_registry.emplace<ecs::StressOrbitComponent>(e, orbit);
        const glm::vec3 init_pos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 init_tangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat init_rot = qangle_to_quat(math::direction_to_qangle(init_tangent));
        m_registry.emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ init_pos, glm::vec3(0.0f), init_rot, true });
        m_registry.emplace<ecs::WorldTransform>(
            e, ecs::WorldTransform{ init_pos, glm::vec3(0.0f), init_pos, init_rot, init_rot });
        m_registry.emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, true, 0u });
        m_registry.emplace<RenderTrackedTag>(e);
        m_registry.emplace<HierarchyVisit>(e);
        m_entity_handles.set(id, e);
    }
}

} // namespace slw::sim
