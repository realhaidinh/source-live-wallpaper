#include "slw/sim/sim_world.hpp"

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

std::optional<std::string_view> find_prop(const EntityIoComponent* io, std::string_view key) noexcept {
    if (!io) return std::nullopt;
    for (const auto& p : io->properties) {
        if (util::equals_ignore_case(p.key, key)) return std::string_view(p.value);
    }
    return std::nullopt;
}

std::string make_indexed_name(std::string_view prefix, uint32_t idx_1_based) {
    std::string out(prefix);
    if (idx_1_based < 10u) out.push_back('0');
    out += std::to_string(idx_1_based);
    return out;
}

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
        util::equals_ignore_case(cls, "light_dynamic") || util::equals_ignore_case(cls, "point_spotlight")) {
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
    if (util::equals_ignore_case(cls, "prop_physics") ||
        util::equals_ignore_case(cls, "prop_physics_multiplayer") ||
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
    if (cls.size() > 4u && util::starts_with_ignore_case(cls, "npc_") &&
        !util::equals_ignore_case(cls, "npc_heli_avoidsphere")) {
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
        m_registry.emplace<ecs::WorldTransform>(
            h, ecs::WorldTransform{ origin, angles, origin, init_rot, init_rot });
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
            tc.max_speed = std::max(0.0f, src.find_float("speed").value_or(100.0f));
            tc.speed = src.find_float("startspeed").value_or(0.0f);
            tc.height = src.find_float("height").value_or(0.0f);
            tc.orientation_type = src.find_int("orientationtype").value_or(1);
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
            const bool is_heli = util::equals_ignore_case(class_name, "npc_helicopter");
            const bool is_flyer = is_bird || util::equals_ignore_case(class_name, "npc_cscanner") || is_heli ||
                                  util::equals_ignore_case(class_name, "npc_combinegunship");
            const bool is_antlion = util::equals_ignore_case(class_name, "npc_antlion");
            npc.hull = is_flyer ? NpcHullKind::Air : NpcHullKind::Ground;
            npc.is_helicopter = is_heli;
            npc.is_stationary = util::equals_ignore_case(class_name, "npc_combine_camera") ||
                                util::equals_ignore_case(class_name, "npc_turret_floor") ||
                                util::equals_ignore_case(class_name, "npc_antlion_grub");
            npc.walk_speed = is_heli ? 480.0f : (is_flyer ? 130.0f : (is_antlion ? 110.0f : 68.0f));
            npc.run_speed = is_heli ? 850.0f : (is_flyer ? 220.0f : (is_antlion ? 260.0f : 160.0f));
            npc.walk_ref_speed = npc.walk_speed;
            npc.run_ref_speed = npc.run_speed;
            npc.is_template = (spawn_flags & 2048) != 0;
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

    // Resolve initial parenting hierarchy.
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
    resolve_hierarchy();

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

void SimWorld::dispatch_input(std::string_view target, std::string_view input, std::string_view parameter, double delay,
                              uint32_t activator_id, uint32_t caller_id) {

    const double fire_time = m_sim_time + std::max(0.0, delay);
    m_io_queue.schedule(fire_time, activator_id, caller_id, std::string(target), std::string(input),
                        std::string(parameter));
}

void SimWorld::apply_input(entt::entity handle, const SimIoEvent& ev) {
    if (handle == entt::null || !m_registry.valid(handle)) return;
    auto& vis = m_registry.get<ecs::Visibility>(handle);
    if (!vis.alive) return;
    if (const auto* npc = m_registry.try_get<NpcComponent>(handle); npc && npc->is_template) {
        return; // Template NPCs are blueprint-only and ignore runtime Entity I/O
    }

    const uint32_t ent_id = m_registry.get<ecs::EntityId>(handle).value;
    const SimEntityKind kind = m_registry.get<EntityKindTag>(handle).kind;
    auto* io = m_registry.try_get<EntityIoComponent>(handle);

    // Generic lifecycle & hierarchy inputs
    if (util::equals_ignore_case(ev.input, "Kill")) {
        kill_entity(handle);
        return;
    }
    if (util::equals_ignore_case(ev.input, "KillHierarchy")) {
        kill_entity_hierarchy(handle);
        return;
    }
    m_physics.input(ent_id, ev.input, ev.parameter);
    emit_physics_outputs();
    if (util::equals_ignore_case(ev.input, "Enable")) {
        vis.enabled = true;
        if (vis.render_tracked) vis.visible = true;
        if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
            cc->active = true;
            m_active_cam = handle;
        } else if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
            const float interval =
                tm->use_random
                    ? (tm->lower + (tm->upper - tm->lower) * (static_cast<float>(next_random()) / 4294967296.0f))
                    : tm->refire;
            tm->next_fire_at = m_sim_time + std::max(0.05f, interval);
        }
        return;
    }
    if (util::equals_ignore_case(ev.input, "Disable")) {
        vis.enabled = false;
        if (vis.render_tracked) vis.visible = false;
        if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
            cc->active = false;
            if (m_active_cam == handle) m_active_cam = entt::null;
        }
        return;
    }
    if (util::equals_ignore_case(ev.input, "Toggle") && kind != SimEntityKind::FuncDoor &&
        kind != SimEntityKind::FuncDoorRotating) {
        if (vis.enabled) {
            vis.enabled = false;
            if (vis.render_tracked) vis.visible = false;
            if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
                cc->active = false;
                if (m_active_cam == handle) m_active_cam = entt::null;
            }
        } else {
            vis.enabled = true;
            if (vis.render_tracked) vis.visible = true;
            if (auto* cc = m_registry.try_get<CameraControlComponent>(handle)) {
                cc->active = true;
                m_active_cam = handle;
            } else if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
                const float interval =
                    tm->use_random
                        ? (tm->lower + (tm->upper - tm->lower) * (static_cast<float>(next_random()) / 4294967296.0f))
                        : tm->refire;
                tm->next_fire_at = m_sim_time + std::max(0.05f, interval);
            }
        }
        return;
    }
    auto detach_parent = [&]() {
        const uint32_t done = next_hierarchy_stamp();
        update_entity_world_transform(handle, done - 1u, done);
        const auto& wt = m_registry.get<ecs::WorldTransform>(handle);
        auto& lt = m_registry.get<ecs::LocalTransform>(handle);
        m_registry.remove<ecs::ParentLink>(handle);
        m_physics.sync_parent({ ent_id, wt.pos, wt.rot }, false);
        lt.origin = wt.pos;
        lt.angles = wt.angles;
        if (lt.use_local_quat) lt.local_quat = wt.rot;
    };
    if (util::equals_ignore_case(ev.input, "SetParent")) {
        if (ev.parameter.empty()) {
            detach_parent();
        } else {
            const entt::entity p_h = find_first_handle_by_target(ev.parameter);
            if (p_h != entt::null) attach_parent(handle, p_h);
        }
        return;
    }
    if (util::equals_ignore_case(ev.input, "ClearParent")) {
        detach_parent();
        return;
    }
    if (util::equals_ignore_case(ev.input, "SetBodyGroup")) {
        if (auto bg = util::parse_int(ev.parameter); bg && *bg >= 0) {
            vis.body_group = static_cast<uint32_t>(*bg);
        }
        return;
    }

    switch (kind) {
    case SimEntityKind::LogicRelay:
        if (util::equals_ignore_case(ev.input, "Trigger") && vis.enabled && io) {
            m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnTrigger");
        }
        break;

    case SimEntityKind::LogicTimer:
        if (auto* tm = m_registry.try_get<LogicTimerComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "FireTimer") && vis.enabled && io) {
                m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnTimer");
            } else if (util::equals_ignore_case(ev.input, "RefireTime")) {
                if (auto rf = util::parse_float(ev.parameter); rf && *rf >= 0.05f) {
                    tm->refire = *rf;
                }
            }
        }
        break;

    case SimEntityKind::LogicCase:
        if (auto* lc = m_registry.try_get<LogicCaseComponent>(handle); lc && io) {
            if (util::equals_ignore_case(ev.input, "InValue")) {
                bool matched = false;
                for (uint32_t c = 0; c < 16; ++c) {
                    if (!lc->values[c].empty() && util::equals_ignore_case(lc->values[c], ev.parameter)) {
                        m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs,
                                                    make_indexed_name("OnCase", c + 1u));
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnDefault");
                }
            } else if (util::equals_ignore_case(ev.input, "PickRandom") ||
                       util::equals_ignore_case(ev.input, "PickRandomShuffle")) {
                std::array<uint32_t, 16> valid{};
                uint32_t n = 0;
                const bool shuffle = util::equals_ignore_case(ev.input, "PickRandomShuffle");
                for (uint32_t c = 0; c < 16; ++c) {
                    const bool has_val = !lc->values[c].empty();
                    const std::string out_name = make_indexed_name("OnCase", c + 1u);
                    bool has_out = false;
                    for (const auto& o : io->outputs) {
                        if (util::equals_ignore_case(o.output_name, out_name) && o.times_to_fire != 0) {
                            has_out = true;
                            break;
                        }
                    }
                    if (!has_val && !has_out) continue;
                    if (shuffle && (lc->shuffle_mask & (1u << c)) != 0u) continue;
                    valid[n++] = c;
                }
                if (shuffle && n == 0u) {
                    lc->shuffle_mask = 0u;
                    for (uint32_t c = 0; c < 16; ++c) {
                        const std::string out_name = make_indexed_name("OnCase", c + 1u);
                        bool has_out = false;
                        for (const auto& o : io->outputs) {
                            if (util::equals_ignore_case(o.output_name, out_name) && o.times_to_fire != 0) {
                                has_out = true;
                                break;
                            }
                        }
                        if (!lc->values[c].empty() || has_out) valid[n++] = c;
                    }
                }
                if (n > 0u) {
                    const uint32_t picked = valid[next_random() % n];
                    if (shuffle) lc->shuffle_mask |= (1u << picked);
                    m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs,
                                                make_indexed_name("OnCase", picked + 1u));
                }
            }
        }
        break;

    case SimEntityKind::MathCounter:
        if (auto* mc = m_registry.try_get<MathCounterComponent>(handle); mc && io) {
            auto update_val = [&](float new_val, bool fire) {
                const bool has_bounds = (mc->max_val > mc->min_val);
                if (has_bounds) new_val = std::clamp(new_val, mc->min_val, mc->max_val);
                mc->value = new_val;
                if (!fire) return;
                const std::string val_str = std::to_string(new_val);
                m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OutValue", val_str);
                if (has_bounds && new_val <= mc->min_val + 1e-4f) {
                    m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnHitMin");
                }
                if (has_bounds && new_val >= mc->max_val - 1e-4f) {
                    m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnHitMax");
                }
            };
            if (util::equals_ignore_case(ev.input, "Add")) {
                update_val(mc->value + util::parse_float(ev.parameter).value_or(0.0f), true);
            } else if (util::equals_ignore_case(ev.input, "Subtract")) {
                update_val(mc->value - util::parse_float(ev.parameter).value_or(0.0f), true);
            } else if (util::equals_ignore_case(ev.input, "SetValue")) {
                update_val(util::parse_float(ev.parameter).value_or(mc->value), true);
            } else if (util::equals_ignore_case(ev.input, "SetValueNoFire")) {
                update_val(util::parse_float(ev.parameter).value_or(mc->value), false);
            } else if (util::equals_ignore_case(ev.input, "GetValue")) {
                const std::string val_str = std::to_string(mc->value);
                m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OutValue", val_str);
            }
        }
        break;

    case SimEntityKind::PointTemplate:
        if (util::equals_ignore_case(ev.input, "ForceSpawn")) {
            if (const auto* pt = m_registry.try_get<PointTemplateComponent>(handle)) {
                for (const auto& t_name : pt->template_names) {
                    const auto it = m_target_index.find(util::to_lower_ascii(t_name));
                    if (it == m_target_index.end()) continue;
                    for (entt::entity t_h : it->second) {
                        if (auto* t_vis = m_registry.try_get<ecs::Visibility>(t_h)) {
                            t_vis->alive = true;
                            t_vis->enabled = true;
                            if (t_vis->render_tracked) t_vis->visible = true;
                        }
                        if (auto* t_npc = m_registry.try_get<NpcComponent>(t_h); t_npc && !t_npc->is_template) {
                            release_npc_hint(t_h);
                            t_npc->goal_kind = NpcGoalKind::None;
                            t_npc->goal_entity = entt::null;
                            t_npc->has_move_goal = false;
                            t_npc->waypoints.clear();
                            t_npc->waypoint_idx = 0u;
                            t_npc->velocity = glm::vec3(0.0f);
                            t_npc->align_goal_yaw = false;
                            t_npc->busy_active = false;
                            t_npc->wait_until = 0.0;
                            t_npc->stuck_timer = 0.0f;
                            t_npc->script_phase = 0u;
                            t_npc->jumping = false;
                            t_npc->falling = false;
                            t_npc->jump_glide_started = false;
                            t_npc->jump_elapsed = 0.0f;
                            t_npc->jump_velocity = glm::vec3(0.0f);
                            t_npc->ambient_state = AmbientFsmState::Idle;
                            t_npc->ambient_timer = m_sim_time + 4.5;
                            t_npc->initial_path_target = t_npc->configured_initial_path_target;
                            t_npc->running = false;
                            t_npc->heli_use_path_track = false;
                            t_npc->heli_last_track = entt::null;
                            t_npc->heli_stop_track.clear();
                            t_npc->heli_bank_roll = 0.0f;
                            t_npc->heli_pitch = 0.0f;
                            glm::vec3 spawn_pos = t_npc->spawn_origin;
                            t_npc->grounded_once = false;
                            if (t_npc->hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
                                if (auto hit = m_collision_bvh.trace_ground(spawn_pos, 48.0f, 192.0f)) {
                                    spawn_pos.z = hit->z;
                                    t_npc->grounded_once = true;
                                }
                            }
                            t_npc->last_progress_pos = spawn_pos;
                            const glm::quat spawn_rot = qangle_to_quat(t_npc->spawn_angles);
                            if (auto* t_lt = m_registry.try_get<ecs::LocalTransform>(t_h)) {
                                t_lt->origin = spawn_pos;
                                t_lt->angles = t_npc->spawn_angles;
                                t_lt->local_quat = spawn_rot;
                            }
                            if (auto* t_wt = m_registry.try_get<ecs::WorldTransform>(t_h)) {
                                t_wt->pos = spawn_pos;
                                t_wt->prev_pos = spawn_pos;
                                t_wt->angles = t_npc->spawn_angles;
                                t_wt->rot = spawn_rot;
                                t_wt->prev_rot = spawn_rot;
                            }
                            if (auto* t_ac = m_registry.try_get<AnimComponent>(t_h)) {
                                t_ac->seq = t_ac->default_seq;
                                t_ac->prev_seq = -1;
                                t_ac->cycle = 0.0f;
                                t_ac->prev_cycle = 0.0f;
                                t_ac->blend_weight = 1.0f;
                                t_ac->prev_blend_weight = 1.0f;
                                t_ac->playback_rate = 1.0f;
                                t_ac->hold_animation = false;
                                t_ac->finished = false;
                            }
                            if (auto* t_bird = m_registry.try_get<BirdComponent>(t_h)) {
                                t_bird->state = BirdState::IdleOnGround;
                                t_bird->home_pos = t_npc->spawn_origin;
                                t_bird->fly_velocity = glm::vec3(0.0f);
                                t_bird->current_bank_deg = 0.0f;
                                t_bird->current_pitch_deg = 0.0f;
                                t_bird->scripted_fly_away = false;
                                t_bird->flight_path_corner = entt::null;
                                t_bird->state_end_time = m_sim_time + 2.0;
                            }
                        }
                    }
                }
            }
            if (io) {
                m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnEntitySpawned");
            }
        }
        break;

    case SimEntityKind::EnvZoom:
        if (util::equals_ignore_case(ev.input, "Zoom")) {
            m_active_zoom = handle;
        } else if (util::equals_ignore_case(ev.input, "UnZoom")) {
            if (m_active_zoom == handle) m_active_zoom = entt::null;
        }
        break;

    case SimEntityKind::EnvFogController:
        if (auto* fc = m_registry.try_get<FogControllerComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "TurnOn")) {
                fc->enabled = true;
                m_active_fog = handle;
            } else if (util::equals_ignore_case(ev.input, "TurnOff")) {
                fc->enabled = false;
            } else if (util::equals_ignore_case(ev.input, "SetStartDist")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->start = *v;
                    fc->lerp_start_dist = *v;
                    fc->lerp_start_time = -1.0;
                }
            } else if (util::equals_ignore_case(ev.input, "SetEndDist")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->end = *v;
                    fc->lerp_end_dist = *v;
                    fc->lerp_start_time = -1.0;
                }
            } else if (util::equals_ignore_case(ev.input, "SetColor")) {
                if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                    fc->color = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                    fc->lerp_color = fc->color;
                    fc->lerp_start_time = -1.0;
                }
            } else if (util::equals_ignore_case(ev.input, "SetColorSecondary")) {
                if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                    fc->color2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                    fc->lerp_color2 = fc->color2;
                    fc->lerp_start_time = -1.0;
                }
            } else if (util::equals_ignore_case(ev.input, "SetMaxDensity")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->max_density = std::clamp(*v, 0.0f, 1.0f);
                    fc->lerp_max_density = fc->max_density;
                    fc->lerp_start_time = -1.0;
                }
            } else if (util::equals_ignore_case(ev.input, "SetFarZ")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->far_z = *v;
                }
            } else if (util::equals_ignore_case(ev.input, "SetStartDistLerpTo")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->lerp_start_dist = *v;
                }
            } else if (util::equals_ignore_case(ev.input, "SetEndDistLerpTo")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->lerp_end_dist = *v;
                }
            } else if (util::equals_ignore_case(ev.input, "SetColorLerpTo")) {
                if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                    fc->lerp_color = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                }
            } else if (util::equals_ignore_case(ev.input, "SetColorSecondaryLerpTo")) {
                if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                    fc->lerp_color2 = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                }
            } else if (util::equals_ignore_case(ev.input, "SetMaxDensityLerpTo")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    fc->lerp_max_density = std::clamp(*v, 0.0f, 1.0f);
                }
            } else if (util::equals_ignore_case(ev.input, "StartFogTransition")) {
                if (fc->lerp_duration > 1e-4f) {
                    fc->from_start_dist = fc->start;
                    fc->from_end_dist = fc->end;
                    fc->from_max_density = fc->max_density;
                    fc->from_color = fc->color;
                    fc->from_color2 = fc->color2;
                    fc->lerp_start_time = m_sim_time;
                } else {
                    fc->start = fc->lerp_start_dist;
                    fc->end = fc->lerp_end_dist;
                    fc->color = fc->lerp_color;
                    fc->color2 = fc->lerp_color2;
                    fc->max_density = fc->lerp_max_density;
                    fc->lerp_start_time = -1.0;
                }
            }
        }
        break;

    case SimEntityKind::EnvTonemapController:
        if (auto* tc = m_registry.try_get<TonemapControllerComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "SetAutoExposureMin")) {
                if (auto v = util::parse_float(ev.parameter); v && *v > 0.0f) {
                    tc->auto_exposure_min = std::clamp(*v, 0.01f, 32.0f);
                    m_active_tonemap = handle;
                }
            } else if (util::equals_ignore_case(ev.input, "SetAutoExposureMax")) {
                if (auto v = util::parse_float(ev.parameter); v && *v > 0.0f) {
                    tc->auto_exposure_max = std::clamp(*v, 0.01f, 32.0f);
                    m_active_tonemap = handle;
                }
            } else if (util::equals_ignore_case(ev.input, "SetTonemapRate")) {
                if (auto v = util::parse_float(ev.parameter); v && *v >= 0.0f) {
                    tc->tonemap_rate = std::clamp(*v, 0.0f, 100.0f);
                    m_active_tonemap = handle;
                }
            } else if (util::equals_ignore_case(ev.input, "SetBloomScale")) {
                if (auto v = util::parse_float(ev.parameter); v && *v >= 0.0f) {
                    tc->bloom_scale = std::clamp(*v, 0.0f, 16.0f);
                    m_active_tonemap = handle;
                }
            } else if (util::equals_ignore_case(ev.input, "UseDefaultAutoExposure")) {
                tc->auto_exposure_min = 0.5f;
                tc->auto_exposure_max = 2.0f;
                m_active_tonemap = handle;
            } else if (util::equals_ignore_case(ev.input, "UseDefaultBloomScale")) {
                tc->bloom_scale = 1.0f;
                m_active_tonemap = handle;
            }
        }
        break;

    case SimEntityKind::EnvSprite:
        if (auto* sc = m_registry.try_get<SpriteComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "ShowSprite")) {
                vis.visible = true;
                vis.enabled = true;
            } else if (util::equals_ignore_case(ev.input, "HideSprite")) {
                vis.visible = false;
                vis.enabled = false;
            } else if (util::equals_ignore_case(ev.input, "ToggleSprite")) {
                vis.visible = !vis.visible;
                vis.enabled = vis.visible;
            } else if (util::equals_ignore_case(ev.input, "SetScale")) {
                if (auto v = util::parse_float(ev.parameter); v && *v >= 0.0f) {
                    sc->scale = *v;
                }
            } else if (util::equals_ignore_case(ev.input, "Color")) {
                if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                    sc->color = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                }
            } else if (util::equals_ignore_case(ev.input, "ColorRedValue")) {
                if (auto v = util::parse_float(ev.parameter)) sc->color.r = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (util::equals_ignore_case(ev.input, "ColorGreenValue")) {
                if (auto v = util::parse_float(ev.parameter)) sc->color.g = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (util::equals_ignore_case(ev.input, "ColorBlueValue")) {
                if (auto v = util::parse_float(ev.parameter)) sc->color.b = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            } else if (util::equals_ignore_case(ev.input, "Alpha")) {
                if (auto v = util::parse_float(ev.parameter)) sc->alpha = std::clamp(*v / 255.0f, 0.0f, 1.0f);
            }
        }
        break;

    case SimEntityKind::Light: {
        auto* lc = m_registry.try_get<ecs::LightComponent>(handle);
        auto* ls = m_registry.try_get<ecs::LightStyle>(handle);
        if (!lc) break;
        if (util::equals_ignore_case(ev.input, "TurnOn")) {
            lc->on = true;
            lc->flags |= ecs::k_light_flag_enabled;
        } else if (util::equals_ignore_case(ev.input, "TurnOff")) {
            lc->on = false;
            lc->flags &= ~ecs::k_light_flag_enabled;
        } else if (util::equals_ignore_case(ev.input, "Toggle")) {
            lc->on = !lc->on;
            if (lc->on)
                lc->flags |= ecs::k_light_flag_enabled;
            else
                lc->flags &= ~ecs::k_light_flag_enabled;
        } else if (util::equals_ignore_case(ev.input, "SetLightStyle") && ls) {
            if (auto v = util::parse_int(ev.parameter)) {
                ls->style_index = *v;
                ls->custom_pattern_id = ecs::k_invalid_light_style_pattern;
            }
        } else if (util::equals_ignore_case(ev.input, "SetPattern") && ls) {
            ls->custom_pattern_id = intern_light_style_pattern(ev.parameter);
        } else if (util::equals_ignore_case(ev.input, "Color")) {
            if (auto c = math::parse_vec3_ascii(ev.parameter)) {
                const glm::vec3 srgb = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
                lc->linear_color = glm::pow(srgb, glm::vec3(2.2f));
            }
        } else if (util::equals_ignore_case(ev.input, "Brightness")) {
            if (auto v = util::parse_float(ev.parameter); v && *v >= 0.0f) {
                lc->intensity = std::clamp(*v, 0.0f, 32.0f);
            }
        }
        break;
    }

    case SimEntityKind::FuncDoor:
    case SimEntityKind::FuncDoorRotating:
        if (auto* dc = m_registry.try_get<DoorComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Lock")) {
                dc->locked = true;
            } else if (util::equals_ignore_case(ev.input, "Unlock")) {
                dc->locked = false;
            } else if (util::equals_ignore_case(ev.input, "Open") && !dc->locked) {
                dc->target = 1.0f;
                dc->auto_close_at = -1.0;
            } else if (util::equals_ignore_case(ev.input, "Close") && !dc->locked) {
                dc->target = 0.0f;
                dc->auto_close_at = -1.0;
            } else if (util::equals_ignore_case(ev.input, "Toggle") && !dc->locked) {
                dc->target = (dc->target > 0.5f) ? 0.0f : 1.0f;
                dc->auto_close_at = -1.0;
            }
        }
        break;

    case SimEntityKind::FuncRotating:
        if (auto* rc = m_registry.try_get<RotatingComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Start") || util::equals_ignore_case(ev.input, "StartForward")) {
                rc->active = true;
                rc->speed = rc->initial_sign * rc->max_speed;
            } else if (util::equals_ignore_case(ev.input, "StartBackward")) {
                rc->active = true;
                rc->speed = -rc->initial_sign * rc->max_speed;
            } else if (util::equals_ignore_case(ev.input, "Stop")) {
                rc->active = false;
                rc->speed = 0.0f;
            } else if (util::equals_ignore_case(ev.input, "Reverse")) {
                rc->speed = -rc->speed;
            } else if (util::equals_ignore_case(ev.input, "SetSpeed")) {
                const float ratio = util::parse_float(ev.parameter).value_or(1.0f);
                rc->speed = ratio * rc->max_speed;
                rc->active = std::abs(rc->speed) > 1e-4f;
            }
        }
        break;

    case SimEntityKind::FuncTracktrain:
        if (auto* tc = m_registry.try_get<TrackTrainComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "StartForward")) {
                tc->speed = std::max(1.0f, tc->max_speed);
            } else if (util::equals_ignore_case(ev.input, "StartBackward")) {
                tc->speed = -std::max(1.0f, tc->max_speed);
            } else if (util::equals_ignore_case(ev.input, "Stop")) {
                tc->speed = 0.0f;
            } else if (util::equals_ignore_case(ev.input, "Resume")) {
                tc->speed = (tc->speed >= 0.0f) ? tc->max_speed : -tc->max_speed;
            } else if (util::equals_ignore_case(ev.input, "SetSpeed")) {
                const float ratio = util::parse_float(ev.parameter).value_or(0.0f);
                tc->speed = ratio * tc->max_speed;
            } else if (util::equals_ignore_case(ev.input, "SetSpeedDir")) {
                tc->speed = util::parse_float(ev.parameter).value_or(tc->speed);
            } else if (util::equals_ignore_case(ev.input, "TeleportToPathTrack")) {
                const entt::entity track_h = find_first_handle_by_target(ev.parameter);
                if (track_h != entt::null) {
                    const auto& tr_wt = m_registry.get<ecs::WorldTransform>(track_h);
                    auto& lt = m_registry.get<ecs::LocalTransform>(handle);
                    auto& wt = m_registry.get<ecs::WorldTransform>(handle);
                    lt.origin = tr_wt.pos + glm::vec3(0.0f, 0.0f, tc->height);
                    tc->current_track = track_h;
                    const auto* tr_io = m_registry.try_get<EntityIoComponent>(track_h);
                    if (auto next_name = find_prop(tr_io, "target"); next_name && !next_name->empty()) {
                        tc->next_track = find_first_handle_by_target(*next_name);
                    } else {
                        tc->next_track = entt::null;
                    }
                    wt.pos = lt.origin;
                    wt.prev_pos = lt.origin;
                    wt.rot = qangle_to_quat(lt.angles);
                    wt.prev_rot = wt.rot;
                }
            }
        }
        break;

    case SimEntityKind::ChoreographedScene:
        if (auto* cs = m_registry.try_get<ChoreographedSceneComponent>(handle)) {
            const uint32_t ent_id = m_registry.get<ecs::EntityId>(handle).value;
            if (util::equals_ignore_case(ev.input, "Start")) {
                cs->playing = true;
                cs->paused = false;
                cs->elapsed = 0.0f;
                cs->next_event_idx = 0u;
                cs->play_seq += 1u;
                if (auto* io = m_registry.try_get<EntityIoComponent>(handle)) {
                    m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnStart");
                }
            } else if (util::equals_ignore_case(ev.input, "Pause")) {
                if (cs->playing) cs->paused = true;
            } else if (util::equals_ignore_case(ev.input, "Resume")) {
                if (cs->playing) cs->paused = false;
            } else if (util::equals_ignore_case(ev.input, "Cancel") ||
                       util::equals_ignore_case(ev.input, "CancelAtNextInterrupt")) {
                if (cs->playing) {
                    cs->playing = false;
                    cs->paused = false;
                    SimSoundEvent stop_ev{};
                    stop_ev.entity_id = ent_id;
                    stop_ev.category = AudioCategory::Dialogue;
                    stop_ev.is_stop_entity = true;
                    emit_sound_event(stop_ev);
                    if (auto* io = m_registry.try_get<EntityIoComponent>(handle)) {
                        m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnCanceled");
                    }
                }
            }
        }
        break;

    case SimEntityKind::AmbientGeneric:
        if (auto* ag = m_registry.try_get<AmbientGenericComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "PlaySound")) {
                ag->playing = true;
                ag->play_seq += 1u;
                ag->fade_in_secs = ag->default_fade_in_secs;
            } else if (util::equals_ignore_case(ev.input, "StopSound")) {
                ag->playing = false;
                ag->fade_out_secs = ag->default_fade_out_secs;
            } else if (util::equals_ignore_case(ev.input, "ToggleSound")) {
                if (ag->playing) {
                    ag->playing = false;
                    ag->fade_out_secs = ag->default_fade_out_secs;
                } else {
                    ag->playing = true;
                    ag->play_seq += 1u;
                    ag->fade_in_secs = ag->default_fade_in_secs;
                }
            } else if (util::equals_ignore_case(ev.input, "Volume")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    ag->volume = std::clamp(*v / 10.0f, 0.0f, 1.0f);
                }
            } else if (util::equals_ignore_case(ev.input, "Pitch")) {
                if (auto p = util::parse_float(ev.parameter)) {
                    ag->pitch = std::clamp(*p, 1.0f, 255.0f);
                }
            } else if (util::equals_ignore_case(ev.input, "FadeIn")) {
                ag->fade_in_secs = std::max(0.0f, util::parse_float(ev.parameter).value_or(ag->default_fade_in_secs));
                ag->playing = true;
                ag->play_seq += 1u;
            } else if (util::equals_ignore_case(ev.input, "FadeOut")) {
                ag->fade_out_secs = std::max(0.0f, util::parse_float(ev.parameter).value_or(ag->default_fade_out_secs));
                ag->playing = false;
            }
        }
        break;

    case SimEntityKind::PropDynamic:
    case SimEntityKind::PropPhysics:
    case SimEntityKind::Npc:
        if (kind == SimEntityKind::Npc) {
            if (util::equals_ignore_case(ev.input, "Agitate")) {
                if (auto* grub = m_registry.try_get<AntlionGrubComponent>(handle)) {
                    const float duration = util::parse_float(ev.parameter).value_or(0.0f);
                    if (std::isfinite(duration) && duration > 0.0f) {
                        grub->agitated_until = std::max(grub->agitated_until, m_sim_time + duration);
                    }
                }
                break;
            }
            if (util::equals_ignore_case(ev.input, "FlyAway")) {
                trigger_bird_fly_away(handle, ev.parameter, nullptr);
                break;
            }
            if (util::equals_ignore_case(ev.input, "JumpAtTarget")) {
                start_npc_jump_at_target(handle, ev.parameter);
                break;
            }
            if (auto* npc = m_registry.try_get<NpcComponent>(handle); npc && npc->is_helicopter && !npc->is_template) {
                if (util::equals_ignore_case(ev.input, "Activate")) {
                    break;
                }
                if (util::equals_ignore_case(ev.input, "MoveTopSpeed")) {
                    npc->running = true;
                    break;
                }
                if (util::equals_ignore_case(ev.input, "FlyToSpecificTrackViaPath")) {
                    if (npc->goal_kind == NpcGoalKind::PathCorner && !npc->heli_use_path_track) {
                        break;
                    }
                    npc->heli_stop_track = ev.parameter;
                    if (npc->goal_kind == NpcGoalKind::None) {
                        entt::entity start_pt = entt::null;
                        if (!npc->initial_path_target.empty()) {
                            start_pt = find_first_handle_by_target(npc->initial_path_target);
                            if (start_pt != entt::null) {
                                npc->initial_path_target.clear();
                            }
                        } else if (npc->heli_last_track != entt::null && m_registry.valid(npc->heli_last_track)) {
                            if (const auto* io = m_registry.try_get<EntityIoComponent>(npc->heli_last_track)) {
                                if (auto next_name = find_prop(io, "target");
                                    next_name && !next_name->empty()) {
                                    const entt::entity cand = find_first_handle_by_target(*next_name);
                                    if (cand != npc->heli_last_track) {
                                        start_pt = cand;
                                    }
                                }
                            }
                        }
                        if (start_pt != entt::null) {
                            start_helicopter_track(handle, start_pt, false);
                        }
                    } else {
                        npc->heli_use_path_track = true;
                    }
                    break;
                }
                if (util::equals_ignore_case(ev.input, "SetTrack")) {
                    const entt::entity pt_h = find_first_handle_by_target(ev.parameter);
                    start_helicopter_track(handle, pt_h, true);
                    break;
                }
            }
        }
        if (auto* ac = m_registry.try_get<AnimComponent>(handle); ac && ac->skeleton_index < m_skeletons.size()) {
            const auto& skel = m_skeletons[ac->skeleton_index];
            auto find_seq = [&](std::string_view name) -> int32_t {
                for (size_t i = 0; i < skel.sequences.size(); ++i) {
                    if (util::equals_ignore_case(skel.sequences[i].name, name)) return static_cast<int32_t>(i);
                }
                return -1;
            };
            if (util::equals_ignore_case(ev.input, "SetAnimation")) {
                const int32_t target_seq = find_seq(ev.parameter);
                if (target_seq >= 0) {
                    start_sequence_on_entity(handle, *ac, target_seq, true, ev.activator_id);
                }
            } else if (util::equals_ignore_case(ev.input, "SetAnimationNoReset")) {
                const int32_t target_seq = find_seq(ev.parameter);
                if (target_seq >= 0 && target_seq != ac->seq) {
                    start_sequence_on_entity(handle, *ac, target_seq, false, ev.activator_id);
                }
            } else if (util::equals_ignore_case(ev.input, "SetDefaultAnimation")) {
                const int32_t target_seq = find_seq(ev.parameter);
                if (target_seq >= 0) {
                    ac->default_seq = target_seq;
                }
            } else if (util::equals_ignore_case(ev.input, "SetPlaybackRate")) {
                if (auto rate = util::parse_float(ev.parameter); rate && std::isfinite(*rate)) {
                    ac->playback_rate = std::clamp(*rate, -10.0f, 10.0f);
                }
            } else if (util::equals_ignore_case(ev.input, "SetPoseParameter")) {
                const size_t sp = ev.parameter.find(' ');
                if (sp != std::string::npos) {
                    const std::string_view p_name(ev.parameter.data(), sp);
                    const std::string_view p_val(ev.parameter.data() + sp + 1, ev.parameter.size() - sp - 1);
                    if (auto v = util::parse_float(p_val); v && std::isfinite(*v)) {
                        for (size_t p = 0; p < skel.pose_params.size() && p < k_max_anim_pose_params; ++p) {
                            if (util::equals_ignore_case(skel.pose_params[p].name, p_name)) {
                                const float lo = std::min(skel.pose_params[p].start, skel.pose_params[p].end);
                                const float hi = std::max(skel.pose_params[p].start, skel.pose_params[p].end);
                                ac->pose_params[p] = std::clamp(*v, lo, hi);
                                break;
                            }
                        }
                    }
                }
            }
        }
        break;

    case SimEntityKind::EnvPhysImpact:
        if (util::equals_ignore_case(ev.input, "Impact")) {
            if (const auto* pi = m_registry.try_get<PhysImpactComponent>(handle)) {
                entt::entity tgt = entt::null;
                if (!pi->target_name.empty()) {
                    const entt::entity named = find_first_handle_by_target(pi->target_name);
                    if (named != entt::null && m_registry.valid(named)) {
                        const auto* t_vis = m_registry.try_get<ecs::Visibility>(named);
                        if (t_vis && t_vis->alive &&
                            (m_registry.any_of<BuoyancyComponent>(named) ||
                             m_physics.owns(m_registry.get<ecs::EntityId>(named).value))) {
                            tgt = named;
                        }
                    }
                    // Do not fall back to unrelated nearby props when target_name was explicitly specified.
                } else {
                    const auto& imp_wt = m_registry.get<ecs::WorldTransform>(handle);
                    if (m_physics.impact(imp_wt.pos, math::qangle_to_basis(imp_wt.angles).forward, pi->distance,
                                         pi->magnitude, pi->spawn_flags))
                        break;
                    float best_d2 = pi->distance * pi->distance;
                    auto b_view =
                        m_registry.view<const ecs::Visibility, const ecs::WorldTransform, const BuoyancyComponent>();
                    for (auto [bh, bvis, bwt, bc] : b_view.each()) {
                        (void)bc;
                        if (!bvis.alive) continue;
                        const glm::vec3 d = bwt.pos - imp_wt.pos;
                        const float d2 = glm::dot(d, d);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            tgt = bh;
                        }
                    }
                }
                if (tgt != entt::null && m_registry.valid(tgt)) {
                    const auto target_id = m_registry.get<ecs::EntityId>(tgt).value;
                    if (m_physics.owns(target_id)) {
                        auto delta = m_registry.get<ecs::WorldTransform>(tgt).pos -
                                     m_registry.get<ecs::WorldTransform>(handle).pos;
                        m_physics.impact(m_registry.get<ecs::WorldTransform>(handle).pos, delta, pi->distance,
                                         pi->magnitude, pi->spawn_flags);
                    } else if (auto* bc = m_registry.try_get<BuoyancyComponent>(tgt)) {
                        const float r1 = (static_cast<float>(next_random() & 0xFFFFu) / 32767.5f) - 1.0f;
                        const float r2 = (static_cast<float>(next_random() & 0xFFFFu) / 32767.5f) - 1.0f;
                        const float r3 = (static_cast<float>(next_random() & 0xFFFFu) / 32767.5f) - 1.0f;
                        const float strength = std::clamp(pi->magnitude * 0.65f, 0.5f, 18.0f);
                        bc->vel_z = std::clamp(bc->vel_z - strength * (0.5f + 0.5f * std::abs(r1)), -24.0f, 24.0f);
                        bc->vel_xy.x = std::clamp(bc->vel_xy.x + r2 * strength * 0.45f, -12.0f, 12.0f);
                        bc->vel_xy.y = std::clamp(bc->vel_xy.y + r3 * strength * 0.45f, -12.0f, 12.0f);
                        bc->vel_pitch = std::clamp(bc->vel_pitch + r2 * strength * 3.8f, -55.0f, 55.0f);
                        bc->vel_roll = std::clamp(bc->vel_roll + r3 * strength * 4.2f, -55.0f, 55.0f);
                    }
                }
            }
        }
        break;

    case SimEntityKind::NpcTemplateMaker:
        if (auto* mk = m_registry.try_get<NpcMakerComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Spawn")) {
                spawn_npc_from_maker(handle, false, ev.activator_id);
            } else if (util::equals_ignore_case(ev.input, "ForceSpawn") ||
                       util::equals_ignore_case(ev.input, "ForceSpawnAtEntityOrigin")) {
                spawn_npc_from_maker(handle, true, ev.activator_id);
            } else if (util::equals_ignore_case(ev.input, "SetMaxChildren")) {
                if (auto v = util::parse_int(ev.parameter)) {
                    mk->max_npc_count = *v;
                    mk->infinite_children = (*v <= 0);
                }
            } else if (util::equals_ignore_case(ev.input, "SetMaxLiveChildren")) {
                if (auto v = util::parse_int(ev.parameter)) {
                    mk->max_live_children = std::max(0, *v);
                }
            } else if (util::equals_ignore_case(ev.input, "SetSpawnFrequency")) {
                if (auto v = util::parse_float(ev.parameter)) {
                    mk->spawn_frequency = *v;
                }
            }
        }
        break;

    case SimEntityKind::InfoNodeHint:
        if (auto* hn = m_registry.try_get<HintNodeComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "EnableHint")) {
                hn->disabled = false;
            } else if (util::equals_ignore_case(ev.input, "DisableHint")) {
                hn->disabled = true;
            }
        }
        break;

    case SimEntityKind::AiGoalActBusy:
        if (auto* ab = m_registry.try_get<AiGoalActBusyComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Activate")) {
                ab->active = true;
            } else if (util::equals_ignore_case(ev.input, "Deactivate")) {
                ab->active = false;
            } else if (util::equals_ignore_case(ev.input, "ForceThisNPCToActBusy")) {
                // In Source Engine, ForceThisNPCToActBusy targets !activator and its parameter is the optional hint name.
                const entt::entity act_h = find_entity(ev.activator_id);
                if (act_h != entt::null && m_registry.valid(act_h)) {
                    const auto* c_npc = m_registry.try_get<NpcComponent>(act_h);
                    const auto* c_vis = m_registry.try_get<ecs::Visibility>(act_h);
                    if (c_npc && !c_npc->is_template && c_vis && c_vis->alive) {
                        start_act_busy_for_npc(handle, act_h, ev.parameter);
                    }
                }
            } else if (util::equals_ignore_case(ev.input, "ForceNPCToActBusy")) {
                entt::entity npc_h = entt::null;
                std::string_view hint_param;
                if (!ev.parameter.empty()) {
                    const size_t sp = ev.parameter.find(' ');
                    const std::string_view first_tok = (sp == std::string::npos)
                                                           ? std::string_view(ev.parameter)
                                                           : std::string_view(ev.parameter).substr(0, sp);
                    if (sp != std::string::npos) {
                        hint_param = std::string_view(ev.parameter).substr(sp + 1u);
                    }
                    const auto it = m_target_index.find(util::to_lower_ascii(first_tok));
                    if (it != m_target_index.end()) {
                        for (entt::entity cand : it->second) {
                            if (!m_registry.valid(cand)) continue;
                            const auto* c_npc = m_registry.try_get<NpcComponent>(cand);
                            const auto* c_vis = m_registry.try_get<ecs::Visibility>(cand);
                            if (c_npc && !c_npc->is_template && c_vis && c_vis->alive) {
                                npc_h = cand;
                                break;
                            }
                        }
                    }
                }
                if (npc_h == entt::null) {
                    const entt::entity act_h = find_entity(ev.activator_id);
                    if (act_h != entt::null && m_registry.valid(act_h) && m_registry.any_of<NpcComponent>(act_h)) {
                        npc_h = act_h;
                    }
                }
                if (npc_h != entt::null) {
                    start_act_busy_for_npc(handle, npc_h, hint_param);
                }
            } else if (util::equals_ignore_case(ev.input, "ForceThisNPCToLeave")) {
                entt::entity npc_h = entt::null;
                if (!ev.parameter.empty()) {
                    const auto it = m_target_index.find(util::to_lower_ascii(ev.parameter));
                    if (it != m_target_index.end()) {
                        for (entt::entity cand : it->second) {
                            if (!m_registry.valid(cand)) continue;
                            const auto* c_npc = m_registry.try_get<NpcComponent>(cand);
                            const auto* c_vis = m_registry.try_get<ecs::Visibility>(cand);
                            if (c_npc && !c_npc->is_template && c_vis && c_vis->alive) {
                                npc_h = cand;
                                break;
                            }
                        }
                    }
                }
                if (npc_h == entt::null) {
                    const entt::entity act_h = find_entity(ev.activator_id);
                    if (act_h != entt::null && m_registry.valid(act_h) && m_registry.any_of<NpcComponent>(act_h)) {
                        npc_h = act_h;
                    }
                }
                if (npc_h != entt::null) {
                    start_act_busy_leave_for_npc(handle, npc_h);
                }
            }
        }
        break;

    case SimEntityKind::ScriptedSequence:
        if (util::equals_ignore_case(ev.input, "BeginSequence")) {
            start_scripted_sequence(handle, false, ev.activator_id);
        } else if (util::equals_ignore_case(ev.input, "MoveToPosition")) {
            start_scripted_sequence(handle, true, ev.activator_id);
        } else if (util::equals_ignore_case(ev.input, "CancelSequence")) {
            cancel_scripted_sequence(handle);
        }
        break;

    case SimEntityKind::AiScriptedSchedule:
        if (util::equals_ignore_case(ev.input, "StartSchedule")) {
            start_scripted_schedule(handle, ev.activator_id);
        }
        break;

    default:
        break;
    }
}

void SimWorld::update_camera_snapshot() {
    m_camera.prev_origin = m_camera.curr_origin;
    m_camera.prev_angles = m_camera.curr_angles;
    m_camera.prev_fov43 = m_camera.curr_fov43;

    if (m_active_cam != entt::null && m_registry.valid(m_active_cam)) {
        const auto& wt = m_registry.get<ecs::WorldTransform>(m_active_cam);
        const auto& cc = m_registry.get<CameraControlComponent>(m_active_cam);
        m_camera.active = true;
        m_camera.curr_origin = wt.pos;
        m_camera.curr_angles = wt.angles;
        if (!cc.target_name.empty()) {
            const entt::entity t_h = find_first_handle_by_target(cc.target_name);
            if (t_h != entt::null && m_registry.valid(t_h)) {
                m_camera.curr_angles = math::direction_to_qangle(m_registry.get<ecs::WorldTransform>(t_h).pos - wt.pos);
            }
        }
        m_camera.curr_fov43 = cc.fov43;
    } else {
        m_camera.active = false;
        m_camera.curr_fov43 = m_default_fov43;
    }

    if (m_active_zoom != entt::null && m_registry.valid(m_active_zoom)) {
        m_camera.curr_fov43 = m_registry.get<ZoomControlComponent>(m_active_zoom).fov43;
    }
}

void SimWorld::update_fog_snapshot() {
    if (m_active_fog != entt::null && m_registry.valid(m_active_fog)) {
        const auto* vis = m_registry.try_get<ecs::Visibility>(m_active_fog);
        if (!vis || !vis->alive) {
            m_active_fog = entt::null;
            return;
        }
        const auto& f = m_registry.get<FogControllerComponent>(m_active_fog);
        m_fog = FogSnapshot{ true,  f.enabled, f.blend, f.radial,      f.color, f.color2,
                             f.dir, f.start,   f.end,   f.max_density, f.far_z };
    }
}

void SimWorld::update_tonemap_snapshot() {
    if (m_active_tonemap != entt::null && m_registry.valid(m_active_tonemap)) {
        const auto* vis = m_registry.try_get<ecs::Visibility>(m_active_tonemap);
        if (!vis || !vis->alive) {
            m_active_tonemap = entt::null;
            return;
        }
        const auto& t = m_registry.get<TonemapControllerComponent>(m_active_tonemap);
        m_tonemap = TonemapSnapshot{ true, t.auto_exposure_min, t.auto_exposure_max, t.tonemap_rate, t.bloom_scale };
    }
}

void SimWorld::emit_physics_outputs() {
    for (const auto& event : m_physics.take_outputs()) {
        const auto h = find_entity(event.entity);
        if (h == entt::null) continue;
        if (auto* io = m_registry.try_get<EntityIoComponent>(h))
            m_io_queue.fire_output_list(m_sim_time, event.entity, event.entity, io->outputs, event.name);
    }
}

void SimWorld::drain_ready_events(uint32_t& io_processed) {
    while (m_io_queue.has_ready(m_sim_time) && io_processed < k_max_events_per_tick) {
        SimIoEvent ev = m_io_queue.pop_ready();

        if (util::equals_ignore_case(ev.target, "!self") || util::equals_ignore_case(ev.target, "!caller")) {
            io_processed += 1u;
            apply_input(find_entity(ev.caller_id), ev);
            continue;
        }
        if (util::equals_ignore_case(ev.target, "!activator")) {
            io_processed += 1u;
            apply_input(find_entity(ev.activator_id), ev);
            continue;
        }

        if (!ev.target.empty() && ev.target.back() == '*') {
            m_scratch_targets.clear();
            auto view = m_registry.view<const ecs::NameTag, const ecs::Visibility>();
            for (auto [h, tag, vis] : view.each()) {
                if (vis.alive && target_name_matches(ev.target, tag.target_name)) {
                    m_scratch_targets.push_back(h);
                }
            }
            if (m_scratch_targets.empty()) {
                io_processed += 1u;
                continue;
            }
            for (entt::entity h : m_scratch_targets) {
                if (io_processed >= k_max_events_per_tick) break;
                if (m_registry.valid(h) && m_registry.get<ecs::Visibility>(h).alive) {
                    io_processed += 1u;
                    apply_input(h, ev);
                }
            }
        } else {
            m_scratch_lower.resize(ev.target.size());
            for (size_t i = 0; i < ev.target.size(); ++i) {
                m_scratch_lower[i] = util::to_lower_ascii_char(ev.target[i]);
            }
            const auto it = m_target_index.find(m_scratch_lower);
            if (it == m_target_index.end() || it->second.empty()) {
                io_processed += 1u;
                continue;
            }
            m_scratch_targets.assign(it->second.begin(), it->second.end());
            for (entt::entity h : m_scratch_targets) {
                if (io_processed >= k_max_events_per_tick) break;
                if (m_registry.valid(h) && m_registry.get<ecs::Visibility>(h).alive) {
                    io_processed += 1u;
                    apply_input(h, ev);
                }
            }
        }
    }
}

void SimWorld::run_timer_system() {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, LogicTimerComponent, EntityIoComponent>();
    for (auto [h, id, vis, tm, io] : view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        if (m_sim_time + 1e-6 >= tm.next_fire_at) {
            m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io.outputs, "OnTimer");
            const float interval =
                tm.use_random ? (tm.lower + (tm.upper - tm.lower) * (static_cast<float>(next_random()) / 4294967296.0f))
                              : tm.refire;
            tm.next_fire_at = m_sim_time + std::max(0.05f, interval);
        }
    }
}

void SimWorld::run_door_system(float fdt) {
    auto view =
        m_registry
            .view<const ecs::EntityId, const ecs::Visibility, DoorComponent, ecs::LocalTransform, EntityIoComponent>();
    for (auto [h, id, vis, dc, lt, io] : view.each()) {
        if (!vis.alive) continue;
        if (dc.auto_close_at >= 0.0 && m_sim_time >= dc.auto_close_at) {
            dc.target = 0.0f;
            dc.auto_close_at = -1.0;
        }
        const float travel = dc.is_rotating ? std::abs(dc.rot_distance_deg) : glm::length(dc.open_pos - dc.closed_pos);
        if (travel <= 1e-3f || std::abs(dc.progress - dc.target) <= 1e-5f) continue;

        const float step = (dc.speed * fdt) / travel;
        if (dc.progress < dc.target) {
            dc.progress = std::min(dc.target, dc.progress + step);
            if (dc.progress >= 1.0f - 1e-5f) {
                m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io.outputs, "OnFullyOpen");
                if (dc.wait > 0.0f) dc.auto_close_at = m_sim_time + dc.wait;
            }
        } else {
            dc.progress = std::max(dc.target, dc.progress - step);
            if (dc.progress <= 1e-5f) {
                m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io.outputs, "OnFullyClosed");
            }
        }
        if (dc.is_rotating) {
            const float angle_rad = glm::radians(dc.rot_distance_deg * dc.progress);
            lt.local_quat = glm::normalize(dc.closed_rot * glm::angleAxis(angle_rad, dc.rot_axis_local));
            lt.angles = math::quat_to_qangle(lt.local_quat);
        } else {
            lt.origin = glm::mix(dc.closed_pos, dc.open_pos, dc.progress);
        }
    }
}

void SimWorld::run_rotating_system(float fdt) {
    auto view = m_registry.view<const ecs::Visibility, const RotatingComponent, ecs::LocalTransform>();
    for (auto [h, vis, rc, lt] : view.each()) {
        if (!vis.alive || !rc.active || std::abs(rc.speed) <= 1e-4f) continue;
        const float delta_rad = glm::radians(rc.speed * fdt);
        lt.local_quat = glm::normalize(lt.local_quat * glm::angleAxis(delta_rad, rc.axis_local));
        lt.angles = math::quat_to_qangle(lt.local_quat);
    }
}

void SimWorld::run_track_train_system(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, TrackTrainComponent, ecs::LocalTransform>();
    for (auto [h, id, vis, tc, lt] : view.each()) {
        if (!vis.alive || std::abs(tc.speed) <= 1e-4f) continue;
        float rem = std::abs(tc.speed) * fdt;
        for (uint32_t hops = 0; hops < 4u && rem > 1e-4f; ++hops) {
            const bool forward = (tc.speed >= 0.0f);
            entt::entity goal_h = entt::null;
            if (forward) {
                goal_h = tc.next_track;
            } else if (tc.current_track != entt::null && m_registry.valid(tc.current_track)) {
                if (const auto* pt = m_registry.try_get<PathTrackComponent>(tc.current_track)) {
                    goal_h = pt->prev_track;
                }
            }
            if (goal_h == entt::null || !m_registry.valid(goal_h)) {
                tc.speed = 0.0f;
                break;
            }
            const auto& node_lt = m_registry.get<ecs::LocalTransform>(goal_h);
            const glm::vec3 goal = node_lt.origin + glm::vec3(0.0f, 0.0f, tc.height);
            const glm::vec3 delta = goal - lt.origin;
            const float dist = glm::length(delta);
            if (dist <= rem) {
                lt.origin = goal;
                rem -= dist;
                if (tc.orientation_type != 0 && dist > 1e-3f) {
                    lt.angles = math::direction_to_qangle(forward ? (delta / dist) : (-delta / dist));
                }
                tc.current_track = goal_h;
                const uint32_t node_ext_id = m_registry.get<ecs::EntityId>(goal_h).value;
                auto* node_io = m_registry.try_get<EntityIoComponent>(goal_h);
                if (node_io) {
                    m_io_queue.fire_output_list(m_sim_time, id.value, node_ext_id, node_io->outputs, "OnPass");
                }
                if (auto spd = find_prop(node_io, "speed").and_then(util::parse_float); spd && *spd > 0.0f) {
                    tc.speed = (tc.speed >= 0.0f ? 1.0f : -1.0f) * (*spd);
                }
                if (auto next_name = find_prop(node_io, "target"); next_name && !next_name->empty()) {
                    tc.next_track = find_first_handle_by_target(*next_name);
                } else {
                    tc.next_track = entt::null;
                    if (forward) {
                        tc.speed = 0.0f;
                        break;
                    }
                }
                const auto* node_pt = m_registry.try_get<PathTrackComponent>(goal_h);
                if (!forward && (!node_pt || node_pt->prev_track == entt::null)) {
                    tc.speed = 0.0f;
                    break;
                }
            } else {
                const glm::vec3 dir = delta / dist;
                lt.origin += dir * rem;
                if (tc.orientation_type != 0) {
                    lt.angles = math::direction_to_qangle(forward ? dir : -dir);
                }
                rem = 0.0f;
            }
        }
    }
}

void SimWorld::set_water_surfaces(std::vector<WaterSurfaceBox> surfaces) {
    m_water_surfaces = std::move(surfaces);
    if (m_water_surfaces.empty()) {
        m_registry.clear<BuoyancyComponent>();
        return;
    }

    auto view =
        m_registry.view<const ecs::EntityId, const ecs::NameTag, const EntityKindTag, const EntityIoComponent,
                        const ecs::WorldTransform, const ecs::Visibility>();
    for (auto [h, id, tag, kind_tag, io, wt, vis] : view.each()) {
        if (!vis.alive || m_physics.owns(id.value) || kind_tag.kind != SimEntityKind::PropPhysics) {
            m_registry.remove<BuoyancyComponent>(h);
            continue;
        }
        // Skip parented props so buoyancy does not fight parent hierarchy transforms.
        if (!tag.parent_name.empty() || m_registry.any_of<ecs::ParentLink>(h)) {
            m_registry.remove<BuoyancyComponent>(h);
            continue;
        }
        // Skip anchored props with SF_PHYSPROP_MOTIONDISABLED (bit 8).
        const auto sf_opt = find_prop(&io, "spawnflags");
        const int32_t sf = sf_opt ? util::parse_int(*sf_opt).value_or(0) : 0;
        if ((sf & 8) != 0) {
            m_registry.remove<BuoyancyComponent>(h);
            continue;
        }

        // Preserve original spawn home_pos/rest_angles across repeated set_water_surfaces() calls.
        const auto* existing_bc = m_registry.try_get<BuoyancyComponent>(h);
        const glm::vec3 check_pos = existing_bc ? existing_bc->home_pos : wt.pos;
        const glm::vec3 check_ang = existing_bc ? existing_bc->rest_angles : wt.angles;

        bool inside_water = false;
        for (const WaterSurfaceBox& ws : m_water_surfaces) {
            constexpr float k_margin = 4.0f;
            if (check_pos.x < ws.mins.x - k_margin || check_pos.x > ws.maxs.x + k_margin ||
                check_pos.y < ws.mins.y - k_margin || check_pos.y > ws.maxs.y + k_margin) {
                continue;
            }
            if (check_pos.z < ws.water_z - 64.0f || check_pos.z > ws.water_z + 24.0f) continue;
            inside_water = true;
            break;
        }

        if (!inside_water) {
            m_registry.remove<BuoyancyComponent>(h);
            continue;
        }
        if (existing_bc) continue;

        BuoyancyComponent bc{};
        bc.home_pos = check_pos;
        bc.rest_angles = check_ang;
        const uint32_t h_seed = util::fnv1a_32_update(2166136261u, id.value);
        bc.phase = (static_cast<float>(h_seed & 0xFFFFu) / 65535.0f) * 6.2831853f;
        const auto mdl_opt = find_prop(&io, "model");
        const bool is_crate =
            mdl_opt.has_value() && util::to_lower_ascii(*mdl_opt).find("crate") != std::string::npos;
        bc.bob_amp = is_crate ? 1.4f : 1.9f;
        bc.tilt_amp = is_crate ? 4.5f : 7.5f;
        m_registry.emplace<BuoyancyComponent>(h, bc);
    }
}

namespace {
// Shared rotor-wash helper used by both run_buoyancy_system() and write_snapshot().
constexpr float k_rotor_wash_max_alt = 1050.0f;
constexpr float k_rotor_wash_full_alt = 450.0f;
constexpr float k_rotor_wash_margin = 360.0f;

inline float eval_rotor_wash_strength(float alt) noexcept {
    if (alt < -16.0f || alt > k_rotor_wash_max_alt) return 0.0f;
    const float t = std::clamp((k_rotor_wash_max_alt - alt) / (k_rotor_wash_max_alt - k_rotor_wash_full_alt), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct RotorWashQuery {
    bool active = false;
    uint32_t entity_id = 0;
    glm::vec3 prev_water_pos{ 0.0f };
    glm::vec3 curr_water_pos{ 0.0f };
    float prev_strength = 0.0f;
    float curr_strength = 0.0f;
    float radius = 220.0f;
    glm::vec2 velocity_xy{ 0.0f };
};

RotorWashQuery find_strongest_rotor_wash(const entt::registry& registry,
                                         const std::vector<WaterSurfaceBox>& water_surfaces) {
    RotorWashQuery best{};
    if (water_surfaces.empty()) return best;
    auto heli_view =
        registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const NpcComponent>();
    for (auto [hh, id, hwt, hvis, npc] : heli_view.each()) {
        if (!hvis.alive || !hvis.visible || npc.is_template || !npc.is_helicopter) continue;
        for (const WaterSurfaceBox& ws : water_surfaces) {
            if (hwt.pos.x < ws.mins.x - k_rotor_wash_margin || hwt.pos.x > ws.maxs.x + k_rotor_wash_margin ||
                hwt.pos.y < ws.mins.y - k_rotor_wash_margin || hwt.pos.y > ws.maxs.y + k_rotor_wash_margin) {
                continue;
            }
            const float alt = hwt.pos.z - ws.water_z;
            const float s = eval_rotor_wash_strength(alt);
            if (s > best.curr_strength) {
                best.active = true;
                best.entity_id = id.value;
                best.prev_water_pos = glm::vec3(hwt.prev_pos.x, hwt.prev_pos.y, ws.water_z);
                best.curr_water_pos = glm::vec3(hwt.pos.x, hwt.pos.y, ws.water_z);
                best.prev_strength = eval_rotor_wash_strength(hwt.prev_pos.z - ws.water_z);
                best.curr_strength = s;
                best.radius = 220.0f + std::max(0.0f, alt) * 0.28f;
                best.velocity_xy = glm::vec2(npc.velocity.x, npc.velocity.y);
            }
        }
    }
    return best;
}
} // namespace

void SimWorld::run_buoyancy_system(float fdt) {
    if (!std::isfinite(fdt) || fdt <= 0.0f) return;
    // Substep spring integration (capped total dt) so large frame spikes never destabilize Euler.
    const float clamped_dt = std::min(fdt, 0.25f);
    constexpr float k_max_substep = 0.05f;
    const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(clamped_dt / k_max_substep)));
    const float h_dt = clamped_dt / static_cast<float>(substeps);

    // Gather strongest active helicopter rotor wash over water to push & rock floating props.
    const RotorWashQuery wash = find_strongest_rotor_wash(m_registry, m_water_surfaces);
    const bool has_wash = wash.active;
    const glm::vec3 wash_pos = wash.curr_water_pos;
    const float wash_strength = wash.curr_strength;
    const float wash_radius = wash.radius;
    if (has_wash) m_physics.rotor_wash(wash_pos, wash_radius, wash_strength, clamped_dt);

    const float t = static_cast<float>(m_sim_time);
    auto view = m_registry.view<const ecs::Visibility, BuoyancyComponent, ecs::LocalTransform>();
    for (auto [h, vis, bc, lt] : view.each()) {
        if (!vis.alive) continue;

        // Multi-frequency canal wave swell seeded deterministically per prop.
        const float p = bc.phase;
        const float target_z =
            bc.bob_amp * (0.65f * std::sin(t * 1.45f + p) + 0.35f * std::sin(t * 2.75f + p * 1.7f));
        const float target_pitch =
            bc.tilt_amp * (0.60f * std::sin(t * 1.15f + p * 1.3f) + 0.40f * std::cos(t * 2.15f + p * 0.7f));
        const float target_roll =
            bc.tilt_amp * (0.60f * std::cos(t * 1.30f + p * 0.9f) + 0.40f * std::sin(t * 2.35f + p * 1.5f));

        // Helicopter rotor downwash pushes floating props outward, bobs them, and rocks them with wave gusts.
        glm::vec2 wash_accel_xy{ 0.0f };
        float wash_accel_z = 0.0f;
        float wash_accel_pitch = 0.0f;
        float wash_accel_roll = 0.0f;
        if (has_wash && std::abs(bc.home_pos.z - wash_pos.z) < 96.0f) {
            const glm::vec2 to_prop = glm::vec2(bc.home_pos.x - wash_pos.x, bc.home_pos.y - wash_pos.y);
            const float dist = glm::length(to_prop);
            const float outer = wash_radius * 2.1f;
            if (dist < outer) {
                const float falloff = 1.0f - (dist / outer);
                const float w = falloff * falloff * wash_strength;
                const glm::vec2 dir = (dist > 1e-2f) ? (to_prop / dist) : glm::vec2(std::cos(p), std::sin(p));
                const float gust = 0.65f + 0.35f * std::sin(t * 9.5f + p * 2.3f - dist * 0.045f);
                const float wave_chop = std::sin(dist * 0.062f - t * 11.5f + p);
                wash_accel_xy = dir * (w * 115.0f * gust);
                wash_accel_z = w * (wave_chop * 42.0f - 10.0f * gust);
                wash_accel_pitch = dir.x * (w * 120.0f * gust) + wave_chop * w * 45.0f;
                wash_accel_roll = -dir.y * (w * 120.0f * gust) + std::cos(t * 8.2f + p) * w * 45.0f;
            }
        }

        // Underdamped spring return + impulse integration (substepped and bounded for 24h soaks).
        constexpr float k_spring_z = 16.0f;
        constexpr float k_damp_z = 5.2f;
        constexpr float k_spring_xy = 4.5f;
        constexpr float k_damp_xy = 3.6f;
        constexpr float k_spring_ang = 14.0f;
        constexpr float k_damp_ang = 4.2f;

        for (uint32_t s = 0; s < substeps; ++s) {
            bc.vel_z += ((target_z - bc.offset_z) * k_spring_z - bc.vel_z * k_damp_z + wash_accel_z) * h_dt;
            bc.vel_xy += ((-bc.offset_xy) * k_spring_xy - bc.vel_xy * k_damp_xy + wash_accel_xy) * h_dt;
            bc.vel_pitch +=
                ((target_pitch - bc.cur_pitch) * k_spring_ang - bc.vel_pitch * k_damp_ang + wash_accel_pitch) * h_dt;
            bc.vel_roll +=
                ((target_roll - bc.cur_roll) * k_spring_ang - bc.vel_roll * k_damp_ang + wash_accel_roll) * h_dt;

            bc.offset_z = std::clamp(bc.offset_z + bc.vel_z * h_dt, -10.0f, 10.0f);
            bc.offset_xy.x = std::clamp(bc.offset_xy.x + bc.vel_xy.x * h_dt, -24.0f, 24.0f);
            bc.offset_xy.y = std::clamp(bc.offset_xy.y + bc.vel_xy.y * h_dt, -24.0f, 24.0f);
            bc.cur_pitch = std::clamp(bc.cur_pitch + bc.vel_pitch * h_dt, -28.0f, 28.0f);
            bc.cur_roll = std::clamp(bc.cur_roll + bc.vel_roll * h_dt, -28.0f, 28.0f);
        }

        lt.origin = bc.home_pos + glm::vec3(bc.offset_xy.x, bc.offset_xy.y, bc.offset_z);
        lt.angles = bc.rest_angles + glm::vec3(bc.cur_pitch, 0.0f, bc.cur_roll);
        lt.local_quat = qangle_to_quat(lt.angles);
    }
}

void SimWorld::run_fog_lerp_system() {
    auto view = m_registry.view<const ecs::Visibility, FogControllerComponent>();
    for (auto [h, vis, fc] : view.each()) {
        if (!vis.alive || fc.lerp_start_time < 0.0 || fc.lerp_duration <= 1e-4f) continue;
        const float t =
            std::clamp(static_cast<float>((m_sim_time - fc.lerp_start_time) / fc.lerp_duration), 0.0f, 1.0f);
        fc.start = glm::mix(fc.from_start_dist, fc.lerp_start_dist, t);
        fc.end = glm::mix(fc.from_end_dist, fc.lerp_end_dist, t);
        fc.max_density = glm::mix(fc.from_max_density, fc.lerp_max_density, t);
        fc.color = glm::mix(fc.from_color, fc.lerp_color, t);
        fc.color2 = glm::mix(fc.from_color2, fc.lerp_color2, t);
        if (t >= 1.0f) fc.lerp_start_time = -1.0;
    }
}

void SimWorld::set_skeleton_data(std::span<const formats::ParsedSkeleton> skeletons,
                                 std::span<const EntitySkeletonBinding> bindings) {

    m_skeletons.clear();
    m_skeletons.reserve(skeletons.size());
    for (const auto& src : skeletons) {
        SimSkeletonMeta meta{};
        meta.sequences.reserve(src.sequences.size());
        for (size_t s = 0; s < src.sequences.size(); ++s) {
            SimSequenceMeta sm{};
            sm.name = src.sequences[s].name;
            sm.duration = src.sequence_duration(static_cast<int32_t>(s));
            sm.fade_in_time = src.sequences[s].fade_in_time;
            sm.looping = src.sequence_is_looping(static_cast<int32_t>(s));
            sm.events = src.sequences[s].events;
            meta.sequences.push_back(std::move(sm));
        }
        meta.pose_params.reserve(src.pose_params.size());
        for (const auto& pp : src.pose_params) {
            SimPoseParamMeta pm{};
            pm.name = pp.name;
            pm.start = pp.start;
            pm.end = pp.end;
            meta.pose_params.push_back(std::move(pm));
        }
        m_skeletons.push_back(std::move(meta));
    }

    for (const auto& b : bindings) {
        if (b.skeleton_index >= m_skeletons.size()) continue;
        const entt::entity h = find_entity(b.entity_id);
        if (h == entt::null) continue;
        const auto& skel = m_skeletons[b.skeleton_index];

        AnimComponent ac{};
        ac.skeleton_index = b.skeleton_index;
        const int32_t seq_count = static_cast<int32_t>(skel.sequences.size());
        ac.default_seq =
            (seq_count > 0 && b.initial_sequence >= 0 && b.initial_sequence < seq_count) ? b.initial_sequence : 0;
        ac.seq = ac.default_seq;
        ac.prev_seq = -1;
        ac.hold_animation = b.hold_animation;
        ac.random_animation = b.random_animation;
        ac.playback_rate = std::isfinite(b.playback_rate) ? b.playback_rate : 1.0f;
        ac.pose_param_count = static_cast<uint8_t>(std::min<size_t>(skel.pose_params.size(), k_max_anim_pose_params));
        for (uint8_t p = 0; p < ac.pose_param_count; ++p) {
            const float lo = std::min(skel.pose_params[p].start, skel.pose_params[p].end);
            const float hi = std::max(skel.pose_params[p].start, skel.pose_params[p].end);
            ac.pose_params[p] = std::clamp(0.0f, lo, hi);
            ac.prev_pose_params[p] = ac.pose_params[p];
        }

        if (const auto* io = m_registry.try_get<EntityIoComponent>(h)) {
            if (auto min_t = find_prop(io, "MinAnimTime")) {
                if (auto v = util::parse_float(*min_t); v && *v > 0.0f) ac.min_anim_time = *v;
            }
            if (auto max_t = find_prop(io, "MaxAnimTime")) {
                if (auto v = util::parse_float(*max_t); v && *v >= ac.min_anim_time) ac.max_anim_time = *v;
            }
        }
        if (ac.random_animation && seq_count > 1) {
            const float span = std::max(0.0f, ac.max_anim_time - ac.min_anim_time);
            ac.next_random_time =
                m_sim_time + ac.min_anim_time + span * (static_cast<float>(next_random()) / 4294967296.0f);
        }

        m_registry.emplace_or_replace<AnimComponent>(h, ac);
        if (auto* npc = m_registry.try_get<NpcComponent>(h)) {
            resolve_npc_sequences(h, *npc, ac);
        }
    }
}

void SimWorld::start_sequence_on_entity(entt::entity handle, AnimComponent& ac, int32_t new_seq, bool reset_cycle,
                                        uint32_t activator_id) {

    if (ac.skeleton_index >= m_skeletons.size()) return;
    const auto& skel = m_skeletons[ac.skeleton_index];
    if (new_seq < 0 || static_cast<size_t>(new_seq) >= skel.sequences.size()) return;

    const float fade_in = skel.sequences[static_cast<size_t>(new_seq)].fade_in_time;
    if (new_seq != ac.seq && fade_in > 1e-3f) {
        ac.prev_seq = ac.seq;
        ac.prev_seq_cycle = ac.cycle;
        ac.prev_seq_prev_cycle = ac.cycle;
        ac.blend_weight = 0.0f;
        ac.prev_blend_weight = 0.0f;
        ac.blend_rate = 1.0f / fade_in;
    } else {
        ac.prev_seq = -1;
        ac.blend_weight = 1.0f;
        ac.prev_blend_weight = 1.0f;
    }

    ac.seq = new_seq;
    if (reset_cycle) {
        ac.cycle = 0.0f;
        ac.prev_cycle = 0.0f;
    }
    ac.finished = false;

    if (auto* io = m_registry.try_get<EntityIoComponent>(handle)) {
        const uint32_t ent_id = m_registry.get<ecs::EntityId>(handle).value;
        m_io_queue.fire_output_list(m_sim_time, activator_id, ent_id, io->outputs, "OnAnimationBegun");
    }
}

void SimWorld::set_surface_names(std::vector<std::string> surface_names) {
    m_surface_names = std::move(surface_names);
}

void SimWorld::register_choreographed_scene(std::string_view scene_path, formats::ParsedVcdScene scene) {
    std::string key = util::to_lower_ascii(util::trim_ascii(scene_path));
    util::normalize_slashes_in_place(key);
    while (!key.empty() && key.front() == '/') key.erase(key.begin());
    if (key.empty()) return;
    m_vcd_scenes[key] = std::move(scene);
}

bool SimWorld::emit_sound_event(SimSoundEvent ev) {
    if (m_sound_events_this_tick >= k_max_sound_events_per_tick) {
        return false;
    }
    ev.event_seq = m_next_sound_event_seq++;
    m_sound_events_this_tick += 1u;
    constexpr size_t k_max_ring = 64u;
    if (m_sound_event_ring.size() >= k_max_ring) {
        m_sound_event_ring.erase(m_sound_event_ring.begin());
    }
    m_sound_event_ring.push_back(ev);
    return true;
}

void SimWorld::emit_bird_vocal(entt::entity bird_handle, uint32_t* stimulus_burst_counter) {
    if (bird_handle == entt::null || !m_registry.valid(bird_handle)) return;
    auto* bc = m_registry.try_get<BirdComponent>(bird_handle);
    const auto* id = m_registry.try_get<ecs::EntityId>(bird_handle);
    const auto* wt = m_registry.try_get<ecs::WorldTransform>(bird_handle);
    if (!bc || !id || !wt) return;
    if (m_sim_time - bc->last_vocal_time < 1.5) return;
    if (stimulus_burst_counter && *stimulus_burst_counter >= 3u) return;

    std::string_view sound_name = "NPC_Crow.Alert";
    if (const auto* names = m_registry.try_get<ecs::NameTag>(bird_handle)) {
        if (util::equals_ignore_case(names->class_name, "npc_pigeon")) {
            sound_name = "NPC_Pigeon.Idle";
        } else if (util::equals_ignore_case(names->class_name, "npc_seagull")) {
            sound_name = "NPC_Seagull.Pain";
        }
    }

    SimSoundEvent ev{};
    ev.entity_id = id->value;
    ev.category = AudioCategory::NpcSfx;
    ev.pos = wt->pos;
    ev.volume = 0.85f;
    ev.pitch = 95.0f + static_cast<float>(next_random() % 11u);
    ev.soundlevel_db = 75.0f;
    const size_t n = std::min(sound_name.size(), ev.sound_name.size() - 1u);
    std::memcpy(ev.sound_name.data(), sound_name.data(), n);
    ev.sound_name[n] = '\0';

    if (emit_sound_event(ev)) {
        bc->last_vocal_time = m_sim_time;
        if (stimulus_burst_counter) *stimulus_burst_counter += 1u;
    }
}

void SimWorld::run_npc_ambient_audio_system() {
    bool has_metropolice = false;
    glm::vec3 pa_pos(0.0f);

    auto view = m_registry.view<const ecs::EntityId, const ecs::NameTag, const ecs::WorldTransform,
                                const ecs::Visibility, NpcComponent>();
    for (auto [h, id, names, wt, vis, npc] : view.each()) {
        if (!vis.alive || !vis.visible || npc.is_template) {
            if (npc.is_helicopter) npc.ambient_loop_started = false;
            continue;
        }

        if (npc.is_helicopter) {
            if (!npc.ambient_loop_started && m_sound_events_this_tick + 2u <= k_max_sound_events_per_tick) {
                auto make_heli_loop = [&](std::string_view wav_path, float vol, float sl_db) {
                    SimSoundEvent ev{};
                    ev.entity_id = id.value;
                    ev.category = AudioCategory::NpcSfx;
                    ev.pos = wt.pos;
                    ev.volume = vol;
                    ev.pitch = 100.0f;
                    ev.soundlevel_db = sl_db;
                    ev.is_looping = true;
                    const size_t sn = std::min(wav_path.size(), ev.sound_name.size() - 1u);
                    std::memcpy(ev.sound_name.data(), wav_path.data(), sn);
                    ev.sound_name[sn] = '\0';
                    return ev;
                };
                const bool rotor_ok =
                    emit_sound_event(make_heli_loop("npc/attack_helicopter/aheli_rotor_loop1.wav", 0.90f, 120.0f));
                const bool wash_ok =
                    emit_sound_event(make_heli_loop("npc/attack_helicopter/aheli_wash_loop3.wav", 0.55f, 110.0f));
                if (rotor_ok && wash_ok) {
                    npc.ambient_loop_started = true;
                }
            }
            continue;
        }

        const bool is_scanner = util::equals_ignore_case(names.class_name, "npc_cscanner") ||
                                util::equals_ignore_case(names.class_name, "npc_clawscanner");
        if (is_scanner) {
            if (!npc.ambient_loop_started) {
                SimSoundEvent loop_ev{};
                loop_ev.entity_id = id.value;
                loop_ev.category = AudioCategory::NpcSfx;
                loop_ev.pos = wt.pos;
                loop_ev.volume = 0.75f;
                loop_ev.pitch = 100.0f;
                loop_ev.soundlevel_db = 80.0f;
                loop_ev.is_looping = true;
                constexpr std::string_view k_fly = "NPC_CScanner.FlyLoop";
                std::memcpy(loop_ev.sound_name.data(), k_fly.data(), k_fly.size());
                loop_ev.sound_name[k_fly.size()] = '\0';
                if (emit_sound_event(loop_ev)) {
                    npc.ambient_loop_started = true;
                    const double r = static_cast<double>(next_random()) / 4294967296.0;
                    npc.next_ambient_sound_time = m_sim_time + 1.5 + 3.5 * r;
                }
            }
            if (npc.ambient_loop_started && m_sim_time >= npc.next_ambient_sound_time) {
                const bool take_photo = (next_random() % 4u) == 0u;
                const std::string_view snd = take_photo ? "NPC_CScanner.TakePhoto" : "NPC_CScanner.Idle";
                SimSoundEvent chirp{};
                chirp.entity_id = id.value;
                chirp.category = AudioCategory::NpcSfx;
                chirp.pos = wt.pos;
                chirp.volume = take_photo ? 0.65f : 0.7f;
                chirp.pitch = 96.0f + static_cast<float>(next_random() % 9u);
                chirp.soundlevel_db = 75.0f;
                const size_t sn = std::min(snd.size(), chirp.sound_name.size() - 1u);
                std::memcpy(chirp.sound_name.data(), snd.data(), sn);
                chirp.sound_name[sn] = '\0';
                (void)emit_sound_event(chirp);
                const double r = static_cast<double>(next_random()) / 4294967296.0;
                npc.next_ambient_sound_time = m_sim_time + 4.0 + 6.0 * r;
            }
            continue;
        }

        if (util::equals_ignore_case(names.class_name, "npc_metropolice")) {
            if (!has_metropolice) {
                has_metropolice = true;
                pa_pos = wt.pos + glm::vec3(0.0f, 0.0f, 220.0f);
            }
            if (npc.next_ambient_sound_time <= 0.0) {
                const double r = static_cast<double>(next_random()) / 4294967296.0;
                npc.next_ambient_sound_time = m_sim_time + 5.0 + 8.0 * r;
            } else if (m_sim_time >= npc.next_ambient_sound_time) {
                constexpr std::string_view k_metro_lines[] = {
                    "npc_metropolice.customs.goleft",
                    "npc_metropolice.customs.goright",
                    "npc_metropolice.cupcop.intro",
                    "npc_metropolice.cupcop.goaway",
                    "npc_metropolice.warn",
                };
                const std::string_view line = k_metro_lines[next_random() % std::size(k_metro_lines)];
                SimSoundEvent radio_ev{};
                radio_ev.entity_id = id.value;
                radio_ev.category = AudioCategory::Dialogue;
                radio_ev.pos = wt.pos;
                radio_ev.volume = 0.7f;
                radio_ev.pitch = 100.0f;
                radio_ev.soundlevel_db = 80.0f;
                const size_t sn = std::min(line.size(), radio_ev.sound_name.size() - 1u);
                std::memcpy(radio_ev.sound_name.data(), line.data(), sn);
                radio_ev.sound_name[sn] = '\0';
                (void)emit_sound_event(radio_ev);
                const double r = static_cast<double>(next_random()) / 4294967296.0;
                npc.next_ambient_sound_time = m_sim_time + 14.0 + 12.0 * r;
            }
        }
    }

    // Periodic City 17 Overwatch PA broadcasts on maps with Civil Protection presence
    if (has_metropolice) {
        if (m_next_overwatch_pa_time <= 0.0) {
            const double r = static_cast<double>(next_random()) / 4294967296.0;
            m_next_overwatch_pa_time = m_sim_time + 4.0 + 4.0 * r;
        } else if (m_sim_time >= m_next_overwatch_pa_time) {
            // Prefer an explicit jumbotron/PA speaker target if present on the map
            const entt::entity spk_h = find_first_handle_by_target("speaker_breencast_jumbotron4");
            if (spk_h != entt::null && m_registry.valid(spk_h)) {
                if (const auto* swt = m_registry.try_get<ecs::WorldTransform>(spk_h)) {
                    pa_pos = swt->pos;
                }
            }
            constexpr std::string_view k_overwatch_lines[] = {
                "sound/npc/overwatch/cityvoice/f_trainstation_assemble_spkr.wav",
                "sound/npc/overwatch/cityvoice/f_trainstation_inform_spkr.wav",
                "sound/npc/overwatch/cityvoice/f_trainstation_offworldrelocation_spkr.wav",
                "sound/npc/overwatch/cityvoice/f_innactionisconspiracy_spkr.wav",
                "d1_trainstation.city_voice_misscount",
                "d1_trainstation.overwatch_scare_alyx_1",
            };
            const std::string_view pa_line = k_overwatch_lines[next_random() % std::size(k_overwatch_lines)];
            SimSoundEvent pa_ev{};
            pa_ev.entity_id = UINT32_MAX;
            pa_ev.category = AudioCategory::Dialogue;
            pa_ev.pos = pa_pos;
            pa_ev.volume = 0.55f;
            pa_ev.pitch = 100.0f;
            pa_ev.soundlevel_db = 0.0f; // SNDLVL_NONE: global outdoor PA (clips already have _spkr reverb baked in)
            const size_t sn = std::min(pa_line.size(), pa_ev.sound_name.size() - 1u);
            std::memcpy(pa_ev.sound_name.data(), pa_line.data(), sn);
            pa_ev.sound_name[sn] = '\0';
            (void)emit_sound_event(pa_ev);
            const double r = static_cast<double>(next_random()) / 4294967296.0;
            m_next_overwatch_pa_time = m_sim_time + 24.0 + 16.0 * r;
        }
    }
}

void SimWorld::run_choreographed_scene_system(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility,
                                ChoreographedSceneComponent>();
    for (auto [h, id, wt, vis, cs] : view.each()) {
        if (!vis.alive || !cs.playing || cs.paused) continue;

        auto it = m_vcd_scenes.find(cs.scene_file);
        if (it == m_vcd_scenes.end() && !cs.scene_file.starts_with("scenes/")) {
            it = m_vcd_scenes.find("scenes/" + cs.scene_file);
        }
        if (it == m_vcd_scenes.end()) {
            cs.playing = false;
            continue;
        }
        const formats::ParsedVcdScene& scene = it->second;
        cs.elapsed += fdt;

        while (cs.next_event_idx < scene.speak_events.size() &&
               scene.speak_events[cs.next_event_idx].start_time <= cs.elapsed) {
            const auto& sp = scene.speak_events[cs.next_event_idx++];
            glm::vec3 speak_pos = wt.pos;
            entt::entity speaker_h = entt::null;
            if (!sp.actor_name.empty()) {
                for (const auto& t : cs.targets) {
                    if (!t.empty() && util::equals_ignore_case(t, sp.actor_name)) {
                        speaker_h = find_first_handle_by_target(t);
                        break;
                    }
                }
                if (speaker_h == entt::null) {
                    speaker_h = find_first_handle_by_target(sp.actor_name);
                }
            }
            if (speaker_h == entt::null && !cs.targets[0].empty()) {
                speaker_h = find_first_handle_by_target(cs.targets[0]);
            }
            if (speaker_h != entt::null && m_registry.valid(speaker_h)) {
                if (const auto* swt = m_registry.try_get<ecs::WorldTransform>(speaker_h)) {
                    speak_pos = swt->pos;
                }
            }

            SimSoundEvent ev{};
            ev.entity_id = id.value;
            ev.category = AudioCategory::Dialogue;
            ev.pos = speak_pos;
            ev.volume = std::clamp(sp.volume, 0.0f, 1.0f);
            ev.pitch = static_cast<float>(std::clamp(sp.pitch, 10, 255));
            ev.soundlevel_db = 75.0f;
            const size_t n = std::min(sp.sound_name.size(), ev.sound_name.size() - 1u);
            std::memcpy(ev.sound_name.data(), sp.sound_name.data(), n);
            ev.sound_name[n] = '\0';
            emit_sound_event(ev);
        }

        if (cs.next_event_idx >= scene.speak_events.size() && cs.elapsed >= scene.duration) {
            cs.playing = false;
            if (auto* io = m_registry.try_get<EntityIoComponent>(h)) {
                m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io->outputs, "OnCompletion");
            }
        }
    }
}

void SimWorld::run_anim_system(float fdt) {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, AnimComponent>();
    for (auto [h, id, vis, ac] : view.each()) {
        if (!vis.alive || ac.skeleton_index >= m_skeletons.size()) continue;
        const auto& skel = m_skeletons[ac.skeleton_index];
        if (skel.sequences.empty()) continue;

        if (ac.seq < 0 || static_cast<size_t>(ac.seq) >= skel.sequences.size()) {
            ac.seq = 0;
        }
        const auto& seq_meta = skel.sequences[static_cast<size_t>(ac.seq)];

        // Advance current sequence cycle
        if (seq_meta.duration > 1e-4f && std::abs(ac.playback_rate) > 1e-5f) {
            const float prev_c = ac.cycle;
            const float delta_cycle = (ac.playback_rate * fdt) / seq_meta.duration;
            const float raw_new_c = prev_c + delta_cycle;
            bool wrapped = false;
            ac.cycle = raw_new_c;
            if (seq_meta.looping) {
                if (raw_new_c >= 1.0f) wrapped = true;
                ac.cycle = std::fmod(ac.cycle, 1.0f);
                if (ac.cycle < 0.0f) ac.cycle += 1.0f;
            } else {
                if (ac.cycle >= 1.0f) {
                    ac.cycle = 1.0f;
                } else if (ac.cycle < 0.0f) {
                    ac.cycle = 0.0f;
                }
            }

            // Detect MDL animation sound/footstep event crossings on forward playback
            if (delta_cycle > 0.0f && !seq_meta.events.empty()) {
                const auto* wt = m_registry.try_get<ecs::WorldTransform>(h);
                const glm::vec3 ev_pos = wt ? wt->pos : glm::vec3(0.0f);
                for (const auto& sev : seq_meta.events) {
                    const float ec = sev.cycle;
                    const bool crossed = wrapped
                                             ? ((ec > prev_c && ec <= 1.0f) || (ec >= 0.0f && ec <= ac.cycle))
                                             : ((ec > prev_c && ec <= ac.cycle) ||
                                                (prev_c == 0.0f && ac.cycle > 0.0f && ec == 0.0f));
                    if (!crossed) continue;

                    const bool is_left_run_foot = (sev.event == 6004);
                    const bool is_right_run_foot = (sev.event == 6005);
                    const bool is_left_walk_foot = (sev.event == 6006);
                    const bool is_right_walk_foot = (sev.event == 6007);
                    const bool is_left_foot = util::equals_ignore_case(sev.event_name, "AE_NPC_LEFTFOOT") ||
                                              sev.event == 2050 || is_left_run_foot || is_left_walk_foot;
                    const bool is_right_foot = util::equals_ignore_case(sev.event_name, "AE_NPC_RIGHTFOOT") ||
                                               sev.event == 2051 || is_right_run_foot || is_right_walk_foot;
                    const bool is_generic_foot = util::equals_ignore_case(sev.event_name, "AE_CL_FOOTSTEP") ||
                                                 util::equals_ignore_case(sev.event_name, "AE_SV_FOOTSTEP");
                    if (is_left_foot || is_right_foot || is_generic_foot) {
                        SimSoundEvent out_ev{};
                        out_ev.entity_id = id.value;
                        out_ev.category = AudioCategory::NpcSfx;
                        out_ev.pos = ev_pos;
                        out_ev.volume = 0.8f;
                        out_ev.soundlevel_db = 75.0f;
                        out_ev.is_footstep = true;
                        out_ev.is_left_foot =
                            is_left_foot ? true : (is_right_foot ? false : (m_alt_foot_toggle = !m_alt_foot_toggle));
                        if (!sev.options.empty()) {
                            const bool is_running_seq = (is_left_run_foot || is_right_run_foot) &&
                                                        util::starts_with_ignore_case(seq_meta.name, "run");
                            const std::string_view suffix =
                                is_running_seq ? (out_ev.is_left_foot ? ".RunFootstepLeft" : ".RunFootstepRight")
                                               : (out_ev.is_left_foot ? ".FootstepLeft" : ".FootstepRight");
                            std::string fallback_name;
                            fallback_name.reserve(sev.options.size() + suffix.size());
                            fallback_name.append(sev.options);
                            fallback_name.append(suffix);
                            const size_t fn = std::min(fallback_name.size(), out_ev.sound_name.size() - 1u);
                            std::memcpy(out_ev.sound_name.data(), fallback_name.data(), fn);
                            out_ev.sound_name[fn] = '\0';
                        }
                        std::string_view surf = "default";
                        if (!m_collision_bvh.empty()) {
                            if (auto ghit = m_collision_bvh.trace_ground(ev_pos, 32.0f, 96.0f)) {
                                if (ghit->surface_index < m_surface_names.size() &&
                                    !m_surface_names[ghit->surface_index].empty()) {
                                    surf = m_surface_names[ghit->surface_index];
                                }
                            }
                        }
                        const size_t sn = std::min(surf.size(), out_ev.surface_prop.size() - 1u);
                        std::memcpy(out_ev.surface_prop.data(), surf.data(), sn);
                        out_ev.surface_prop[sn] = '\0';
                        emit_sound_event(out_ev);
                        continue;
                    }

                    if (util::equals_ignore_case(sev.event_name, "AE_CROW_HOP") ||
                        util::equals_ignore_case(sev.event_name, "AE_CROW_TAKEOFF")) {
                        const std::string_view bird_snd =
                            util::equals_ignore_case(sev.event_name, "AE_CROW_HOP") ? "NPC_Crow.Hop" : "NPC_Crow.Flap";
                        SimSoundEvent out_ev{};
                        out_ev.entity_id = id.value;
                        out_ev.category = AudioCategory::NpcSfx;
                        out_ev.pos = ev_pos;
                        out_ev.volume = 0.7f;
                        out_ev.soundlevel_db = 70.0f;
                        const size_t sn = std::min(bird_snd.size(), out_ev.sound_name.size() - 1u);
                        std::memcpy(out_ev.sound_name.data(), bird_snd.data(), sn);
                        out_ev.sound_name[sn] = '\0';
                        emit_sound_event(out_ev);
                        continue;
                    }

                    const bool is_looping_play = util::equals_ignore_case(sev.event_name, "AE_CL_PLAYSOUND_LOOPING");
                    const bool is_play_sound = util::equals_ignore_case(sev.event_name, "AE_CL_PLAYSOUND") ||
                                               util::equals_ignore_case(sev.event_name, "AE_SV_PLAYSOUND") ||
                                               is_looping_play || sev.event == 5004 || sev.event == 1008 ||
                                               sev.event == 1004;
                    if (is_play_sound && !sev.options.empty()) {
                        SimSoundEvent out_ev{};
                        out_ev.entity_id = id.value;
                        out_ev.category = AudioCategory::NpcSfx;
                        out_ev.pos = ev_pos;
                        out_ev.volume = 0.85f;
                        out_ev.soundlevel_db = 75.0f;
                        out_ev.is_looping = is_looping_play;
                        const size_t sn = std::min(sev.options.size(), out_ev.sound_name.size() - 1u);
                        std::memcpy(out_ev.sound_name.data(), sev.options.data(), sn);
                        out_ev.sound_name[sn] = '\0';
                        emit_sound_event(out_ev);
                    }
                }
            }

            if (!seq_meta.looping && ac.cycle >= 1.0f && !ac.finished) {
                ac.finished = true;
                if (auto* io = m_registry.try_get<EntityIoComponent>(h)) {
                    m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io->outputs, "OnAnimationDone");
                }
                if (!ac.hold_animation && ac.seq != ac.default_seq && ac.default_seq >= 0 &&
                    static_cast<size_t>(ac.default_seq) < skel.sequences.size()) {
                    start_sequence_on_entity(h, ac, ac.default_seq, true, id.value);
                }
            }
        }

        // Advance crossfade blend & previous sequence cycle
        if (ac.prev_seq >= 0 && static_cast<size_t>(ac.prev_seq) < skel.sequences.size()) {
            const auto& prev_meta = skel.sequences[static_cast<size_t>(ac.prev_seq)];
            if (prev_meta.duration > 1e-4f && prev_meta.looping) {
                ac.prev_seq_cycle = std::fmod(ac.prev_seq_cycle + (ac.playback_rate * fdt) / prev_meta.duration, 1.0f);
                if (ac.prev_seq_cycle < 0.0f) ac.prev_seq_cycle += 1.0f;
            }
            ac.blend_weight = std::min(1.0f, ac.blend_weight + ac.blend_rate * fdt);
            if (ac.blend_weight >= 0.9999f) {
                ac.blend_weight = 1.0f;
                ac.prev_seq = -1;
            }
        }

        // RandomAnimation periodic switching
        if (ac.random_animation && skel.sequences.size() > 1u && m_sim_time >= ac.next_random_time) {
            const int32_t next_seq = static_cast<int32_t>(next_random() % skel.sequences.size());
            start_sequence_on_entity(h, ac, next_seq, true, id.value);
            const float span = std::max(0.0f, ac.max_anim_time - ac.min_anim_time);
            ac.next_random_time =
                m_sim_time + ac.min_anim_time + span * (static_cast<float>(next_random()) / 4294967296.0f);
        }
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
                std::copy_n(ac.pose_params.data(),
                            std::min<size_t>(ac.pose_param_count, ac.pose_params.size()),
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

void SimWorld::run_audio_system() {
    // 1. Update ambient_generic resolved world positions (following SourceEntityName safely)
    auto ag_view = m_registry.view<const ecs::WorldTransform, const ecs::Visibility, AmbientGenericComponent>();
    for (auto [h, wt, vis, ag] : ag_view.each()) {
        if (!vis.alive) continue;
        glm::vec3 pos = wt.pos;
        if (ag.source_entity != entt::null && m_registry.valid(ag.source_entity)) {
            const auto* src_vis = m_registry.try_get<ecs::Visibility>(ag.source_entity);
            const auto* src_wt = m_registry.try_get<ecs::WorldTransform>(ag.source_entity);
            if (src_vis && src_vis->alive && src_wt) {
                pos = src_wt->pos;
            }
        }
        ag.resolved_pos = pos;
    }

    // 2. Select active env_soundscape based on listener position, radius, and LOS preference
    const glm::vec3 listener_pos = m_has_camera_override ? m_camera_override_origin : m_camera.curr_origin;
    entt::entity best_los = entt::null;
    float best_los_dist = std::numeric_limits<float>::infinity();
    entt::entity best_any = entt::null;
    float best_any_dist = std::numeric_limits<float>::infinity();
    entt::entity sole_enabled = entt::null;
    uint32_t enabled_sc_count = 0u;

    auto sc_view =
        m_registry
            .view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const SoundscapeComponent>();
    for (auto [h, id, wt, vis, sc] : sc_view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        sole_enabled = h;
        enabled_sc_count += 1u;
        const float dist = glm::length(wt.pos - listener_pos);
        if (sc.radius >= 0.0f && dist > sc.radius) {
            continue;
        }
        if (dist < best_any_dist) {
            best_any_dist = dist;
            best_any = h;
        }
        bool has_los = true;
        if (!m_collision_bvh.empty() && dist > 1e-2f) {
            has_los = !m_collision_bvh.intersects_segment(listener_pos, wt.pos);
        }
        if (has_los && dist < best_los_dist) {
            best_los_dist = dist;
            best_los = h;
        }
    }

    // Fallback when a map has a single enabled env_soundscape whose radius narrowly misses point_viewcontrol
    // (e.g. ep2_background02: dist=300.05 vs radius=298.0).
    entt::entity chosen = (best_los != entt::null) ? best_los : best_any;
    if (chosen == entt::null && enabled_sc_count == 1u) {
        chosen = sole_enabled;
    }
    m_soundscape = {};
    if (chosen != entt::null && m_registry.valid(chosen)) {
        const auto& id = m_registry.get<ecs::EntityId>(chosen);
        const auto& sc = m_registry.get<SoundscapeComponent>(chosen);
        m_soundscape.entity_id = static_cast<int32_t>(id.value);
        m_soundscape.active = true;
        for (size_t p = 0; p < 8; ++p) {
            const entt::entity pe = sc.position_entities[p];
            if (pe != entt::null && m_registry.valid(pe)) {
                const auto* p_vis = m_registry.try_get<ecs::Visibility>(pe);
                const auto* p_wt = m_registry.try_get<ecs::WorldTransform>(pe);
                if (p_vis && p_vis->alive && p_wt) {
                    m_soundscape.positions[p] = p_wt->pos;
                    m_soundscape.position_valid_mask |= static_cast<uint8_t>(1u << p);
                }
            }
        }
    }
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
