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

        const entt::entity h = m_registry->create();
        m_registry->emplace<ecs::EntityId>(h, ext_id);
        m_registry->emplace<ecs::NameTag>(h, ecs::NameTag{ class_name, target_name, parent_name });
        m_registry->emplace<EntityKindTag>(h, kind);
        m_registry->emplace<EntityIoComponent>(h, EntityIoComponent{ src.properties, src.outputs });
        m_registry->emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ origin, angles, init_rot, false });
        m_registry->emplace<ecs::WorldTransform>(h, ecs::WorldTransform{ origin, angles, origin, init_rot, init_rot });
        m_registry->emplace<ecs::Visibility>(h, ecs::Visibility{ true, enabled, visible, render_tracked, body_group });
        m_registry->emplace<HierarchyVisit>(h);
        if (render_tracked) {
            m_registry->emplace<RenderTrackedTag>(h);
        }

        auto& lt = m_registry->get<ecs::LocalTransform>(h);
        auto& wt = m_registry->get<ecs::WorldTransform>(h);
        auto& vis = m_registry->get<ecs::Visibility>(h);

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
            m_registry->emplace<DoorComponent>(h, dc);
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
            m_registry->emplace<DoorComponent>(h, dc);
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
            m_registry->emplace<RotatingComponent>(h, rc);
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
            m_registry->emplace<TrackTrainComponent>(h, std::move(tc));
            break;
        }
        case SimEntityKind::PathTrack: {
            m_registry->emplace<PathTrackComponent>(h);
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
            m_registry->emplace<LogicTimerComponent>(h, tm);
            break;
        }
        case SimEntityKind::LogicCase: {
            LogicCaseComponent lc{};
            for (uint32_t c = 1; c <= 16; ++c) {
                if (auto v = src.find_string(make_indexed_name("Case", c))) {
                    lc.values[c - 1u] = std::string(*v);
                }
            }
            m_registry->emplace<LogicCaseComponent>(h, std::move(lc));
            break;
        }
        case SimEntityKind::MathCounter: {
            MathCounterComponent mc{};
            mc.value = src.find_float("startvalue").value_or(0.0f);
            mc.min_val = src.find_float("min").value_or(0.0f);
            mc.max_val = src.find_float("max").value_or(0.0f);
            m_registry->emplace<MathCounterComponent>(h, mc);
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
            m_registry->emplace<PointTemplateComponent>(h, std::move(pt));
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
            m_registry->emplace<CameraControlComponent>(h, std::move(cc));
            break;
        }
        case SimEntityKind::EnvZoom: {
            const float fov = src.find_float("FOV").value_or(75.0f);
            m_registry->emplace<ZoomControlComponent>(h, (fov > 1.0f && fov < 170.0f) ? fov : 75.0f);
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
            m_registry->emplace<FogControllerComponent>(h, fc);
            break;
        }
        case SimEntityKind::EnvTonemapController: {
            m_registry->emplace<TonemapControllerComponent>(h);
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
            m_registry->emplace<SpriteComponent>(h, sc);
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
            m_registry->emplace<PhysImpactComponent>(h, std::move(pi));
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
            m_registry->emplace<NpcComponent>(h, std::move(npc));
            if (is_bird) {
                BirdComponent bc{};
                bc.home_pos = origin;
                bc.cruise_speed = util::equals_ignore_case(class_name, "npc_seagull") ? 220.0f : 200.0f;
                bc.state = BirdState::IdleOnGround;
                bc.state_end_time = 2.0 + 4.0 * (static_cast<double>(next_random()) / 4294967296.0);
                m_registry->emplace<BirdComponent>(h, bc);
            }
            // EP2 npc_antlion_grub emits a warm bioluminescent dynamic point light from its glowing abdomen (C_AntlionGrub dlight)
            if (!npc.is_template && util::equals_ignore_case(class_name, "npc_antlion_grub")) {
                m_registry->emplace<AntlionGrubComponent>(h);
                const entt::entity light_ent = m_registry->create();
                const uint32_t light_id = m_next_stress_entity_id++;
                const math::BasisVectors basis = math::qangle_to_basis(angles);
                const glm::vec3 light_pos = origin - basis.forward * 10.0f + basis.up * 10.0f;
                m_registry->emplace<ecs::EntityId>(light_ent, light_id);
                ecs::WorldTransform lwt{};
                lwt.prev_pos = light_pos;
                lwt.pos = light_pos;
                m_registry->emplace<ecs::WorldTransform>(light_ent, lwt);
                ecs::Visibility lvis{};
                lvis.visible = true;
                lvis.enabled = true;
                lvis.alive = true;
                m_registry->emplace<ecs::Visibility>(light_ent, lvis);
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
                m_registry->emplace<ecs::LightComponent>(light_ent, lc);
                m_registry->emplace<ecs::LightStyle>(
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
            m_registry->emplace<NpcMakerComponent>(h, std::move(mk));
            break;
        }
        case SimEntityKind::InfoNpcSpawnDestination: {
            SpawnDestinationComponent sd{};
            sd.reuse_delay = std::max(0.0f, src.find_float("ReuseDelay").value_or(1.0f));
            m_registry->emplace<SpawnDestinationComponent>(h, sd);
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
            m_registry->emplace<HintNodeComponent>(h, std::move(hn));
            break;
        }
        case SimEntityKind::PathCorner: {
            PathCornerComponent pc{};
            pc.next_target = std::string(src.find_string("target").value_or(""));
            pc.wait = std::max(0.0f, src.find_float("wait").value_or(0.0f));
            pc.speed = std::max(0.0f, src.find_float("speed").value_or(0.0f));
            m_registry->emplace<PathCornerComponent>(h, std::move(pc));
            // Also attach PathTrackComponent so func_tracktrain targeting path_corner still works
            m_registry->emplace<PathTrackComponent>(h);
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
            m_registry->emplace<ScriptedSequenceComponent>(h, std::move(ss));
            break;
        }
        case SimEntityKind::AiScriptedSchedule: {
            AiScriptedScheduleComponent sc{};
            sc.target_npc_name = std::string(src.find_string("m_iszEntity").value_or(""));
            sc.goal_ent_name = std::string(src.find_string("goalent").value_or(""));
            sc.schedule = src.find_int("schedule").value_or(2);
            m_registry->emplace<AiScriptedScheduleComponent>(h, std::move(sc));
            break;
        }
        case SimEntityKind::AiGoalActBusy: {
            AiGoalActBusyComponent ab{};
            ab.actor_name = std::string(src.find_string("actor").value_or(""));
            ab.search_range = std::max(64.0f, src.find_float("busysearchrange").value_or(2048.0f));
            ab.active = src.find_int("StartActive").value_or(0) != 0;
            m_registry->emplace<AiGoalActBusyComponent>(h, std::move(ab));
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
            m_registry->emplace<PointTeslaComponent>(h, std::move(pt));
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
            m_registry->emplace<EnvFireComponent>(h, std::move(ef));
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
            m_registry->emplace<EnvSteamComponent>(h, std::move(es));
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
            m_registry->emplace<EnvSparkComponent>(h, std::move(sp));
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
            m_registry->emplace<ParticleSystemComponent>(h, std::move(ps));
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
        auto mk_view = m_registry->view<const NpcMakerComponent>();
        for (auto [mh, mk] : mk_view.each()) {
            if (mk.template_name.empty()) continue;
            const auto it = m_target_index.find(util::to_lower_ascii(mk.template_name));
            if (it == m_target_index.end()) continue;
            for (entt::entity th : it->second) {
                if (auto* npc = m_registry->try_get<NpcComponent>(th)) {
                    npc->is_template = true;
                    if (auto* t_vis = m_registry->try_get<ecs::Visibility>(th)) {
                        t_vis->visible = false;
                    }
                }
            }
        }
    }

    // Hide NPCs referenced by point_template without SF_TEMPLATE_DONTREMOVE (1) until ForceSpawn fires.
    // Keep is_template == false so SF_TEMPLATE_PRESERVE_NAMES templates accept runtime inputs after spawning.
    {
        auto pt_view = m_registry->view<const PointTemplateComponent>();
        for (auto [ph, pt] : pt_view.each()) {
            if (pt.dont_remove) continue;
            for (const auto& t_name : pt.template_names) {
                const auto it = m_target_index.find(util::to_lower_ascii(t_name));
                if (it == m_target_index.end()) continue;
                for (entt::entity th : it->second) {
                    if (m_registry->any_of<NpcComponent>(th)) {
                        if (auto* t_vis = m_registry->try_get<ecs::Visibility>(th)) {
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
        m_registry->emplace_or_replace<ecs::LightComponent>(handle, lc);
        // Source light_spot 'pitch' overrides angles.x (positive=up vs QAngle positive=down).
        if (ml.kind == 1) {
            const glm::vec3 spot_angles = math::direction_to_qangle(ml.dir);
            const glm::quat spot_rot = qangle_to_quat(spot_angles);
            auto& lt = m_registry->get<ecs::LocalTransform>(handle);
            auto& wt = m_registry->get<ecs::WorldTransform>(handle);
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
        m_registry->emplace_or_replace<ecs::LightStyle>(handle, ls);
    }

    // Apply optional model bounds to refine func_door travel distance.
    for (const auto& b : bounds) {
        const entt::entity h = find_entity(b.entity_id);
        if (h == entt::null) continue;
        m_registry->emplace_or_replace<ecs::LocalBounds>(h, ecs::LocalBounds{ b.local_mins, b.local_maxs });
        auto* dc = m_registry->try_get<DoorComponent>(h);
        if (!dc || dc->is_rotating) continue;
        const auto* io = m_registry->try_get<EntityIoComponent>(h);
        auto& lt = m_registry->get<ecs::LocalTransform>(h);
        auto& wt = m_registry->get<ecs::WorldTransform>(h);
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
        auto ps_view = m_registry->view<ParticleSystemComponent>();
        for (auto [h, ps] : ps_view.each()) {
            for (size_t c = 0; c < 7u; ++c) {
                if (!ps.cpoint_names[c].empty()) {
                    ps.cpoint_entities[c] = find_first_handle_by_target(ps.cpoint_names[c]);
                }
            }
        }
    }

    // Build reverse path_track links for func_tracktrain backward motion.
    auto pt_view = m_registry->view<PathTrackComponent, const EntityIoComponent>();
    for (auto [tr_handle, pt, io] : pt_view.each()) {
        if (auto next_name = find_prop(&io, "target"); next_name && !next_name->empty()) {
            const entt::entity next_handle = find_first_handle_by_target(*next_name);
            if (next_handle != entt::null && next_handle != tr_handle) {
                if (auto* next_pt = m_registry->try_get<PathTrackComponent>(next_handle);
                    next_pt && next_pt->prev_track == entt::null) {
                    next_pt->prev_track = tr_handle;
                }
            }
        }
    }

    // Resolve initial parenting hierarchy at Hammer-authored positions BEFORE func_tracktrain snaps to its first
    // path_track, so parented children (e.g. Black Mesa pistons) inherit the initial track snap offset.
    auto sync_init_view = m_registry->view<const ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, lt, wt] : sync_init_view.each()) {
        wt.pos = lt.origin;
        wt.angles = lt.angles;
        wt.rot = lt.use_local_quat ? lt.local_quat : qangle_to_quat(lt.angles);
    }
    auto parent_init_view = m_registry->view<const ecs::NameTag>();
    for (auto [h, tag] : parent_init_view.each()) {
        if (tag.parent_name.empty()) continue;
        const entt::entity p_h = find_first_handle_by_target(tag.parent_name);
        if (p_h != entt::null && p_h != h) {
            attach_parent(h, p_h);
        }
    }

    // Resolve initial placement & track targets for func_tracktrain.
    auto tr_view = m_registry->view<TrackTrainComponent, ecs::LocalTransform, ecs::WorldTransform>();
    for (auto [h, tc, lt, wt] : tr_view.each()) {
        if (tc.target_name.empty()) continue;
        const entt::entity track_h = find_first_handle_by_target(tc.target_name);
        if (track_h == entt::null) continue;
        const auto& tr_lt = m_registry->get<ecs::LocalTransform>(track_h);
        lt.origin = tr_lt.origin + glm::vec3(0.0f, 0.0f, tc.height);
        wt.pos = lt.origin;
        tc.current_track = track_h;
        const auto* tr_io = m_registry->try_get<EntityIoComponent>(track_h);
        if (auto next_name = find_prop(tr_io, "target"); next_name && !next_name->empty()) {
            tc.next_track = find_first_handle_by_target(*next_name);
        } else {
            tc.next_track = track_h;
        }
    }
    resolve_hierarchy();
    auto snap_prev_view = m_registry->view<ecs::WorldTransform>();
    for (auto [h, wt] : snap_prev_view.each()) {
        wt.prev_pos = wt.pos;
        wt.prev_rot = wt.rot;
    }

    // Map spawn inputs can enable, impulse or remove bodies before the first tick.
    m_physics.load(list, collision);

    // Build static-prop obstacle BVH from .phy convex hulls so ground NPCs avoid desks/furniture
    // without snapping onto furniture tops during floor grounding.
    {
        std::vector<glm::vec3> obs_pos;
        std::vector<uint32_t> obs_idx;
        auto push_box = [&](const glm::vec3& mn, const glm::vec3& mx) {
            const uint32_t base = static_cast<uint32_t>(obs_pos.size());
            obs_pos.push_back({ mn.x, mn.y, mn.z });
            obs_pos.push_back({ mx.x, mn.y, mn.z });
            obs_pos.push_back({ mx.x, mx.y, mn.z });
            obs_pos.push_back({ mn.x, mx.y, mn.z });
            obs_pos.push_back({ mn.x, mn.y, mx.z });
            obs_pos.push_back({ mx.x, mn.y, mx.z });
            obs_pos.push_back({ mx.x, mx.y, mx.z });
            obs_pos.push_back({ mn.x, mx.y, mx.z });
            constexpr uint32_t k_faces[36] = {
                0, 2, 1, 0, 3, 2, // -Z
                4, 5, 6, 4, 6, 7, // +Z
                0, 1, 5, 0, 5, 4, // -Y
                2, 3, 7, 2, 7, 6, // +Y
                0, 4, 7, 0, 7, 3, // -X
                1, 2, 6, 1, 6, 5, // +X
            };
            for (uint32_t f : k_faces)
                obs_idx.push_back(base + f);
        };
        for (size_t bi = 0; bi < collision.bodies.size(); ++bi) {
            const auto& body = collision.bodies[bi];
            if (body.entity_id != UINT32_MAX) continue;
            // Body 0 at origin (0,0,0) with zero angles is the world brush solid (already in m_collision_bvh).
            if (bi == 0u && glm::dot(body.origin, body.origin) < 1e-4f && glm::dot(body.angles, body.angles) < 1e-4f) {
                continue;
            }
            const glm::quat rot = qangle_to_quat(body.angles);
            const size_t h_end =
                std::min(collision.hulls.size(), static_cast<size_t>(body.solid.first) + body.solid.count);
            for (size_t hi = body.solid.first; hi < h_end; ++hi) {
                const auto& hull = collision.hulls[hi];
                if (hull.count < 4u) continue;
                const size_t p_end = std::min(collision.points.size(), static_cast<size_t>(hull.first) + hull.count);
                glm::vec3 mn(std::numeric_limits<float>::infinity());
                glm::vec3 mx(-std::numeric_limits<float>::infinity());
                for (size_t pi = hull.first; pi < p_end; ++pi) {
                    const glm::vec3 wp = body.origin + rot * collision.points[pi];
                    mn = glm::min(mn, wp);
                    mx = glm::max(mx, wp);
                }
                const glm::vec3 ext = mx - mn;
                if (ext.z < 12.0f || std::max(ext.x, ext.y) < 8.0f || std::max(ext.x, ext.y) > 512.0f) continue;
                push_box(mn, mx);
            }
        }
        if (!obs_idx.empty()) {
            m_obstacle_bvh.build(obs_pos, obs_idx);
        }
    }
    // Schedule and immediately drain t=0 logic_auto OnMapSpawn events.
    auto auto_view =
        m_registry->view<const ecs::EntityId, const EntityKindTag, const ecs::Visibility, EntityIoComponent>();
    for (auto [h, id, kind, vis, io] : auto_view.each()) {
        if (kind.kind == SimEntityKind::LogicAuto && vis.enabled) {
            m_io_queue.fire_output_list(0.0, id.value, id.value, io.outputs, "OnMapSpawn");
        }
    }
    uint32_t init_processed = 0;
    drain_ready_events(init_processed);
    resolve_hierarchy();

    auto prev_sync_view = m_registry->view<ecs::WorldTransform>();
    for (auto [h, wt] : prev_sync_view.each()) {
        wt.prev_pos = wt.pos;
        wt.prev_rot = wt.rot;
    }
    auto l_init_view = m_registry->view<const ecs::LightComponent, ecs::LightStyle>();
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
        if (h == entt::null || !m_registry->valid(h)) continue;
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
        m_registry->emplace_or_replace<AmbientGenericComponent>(h, ag);
    }
    for (const auto& info : formats::extract_soundscapes(list)) {
        const entt::entity h = find_entity(info.entity_index);
        if (h == entt::null || !m_registry->valid(h)) continue;
        SoundscapeComponent sc{};
        sc.radius = info.radius;
        for (size_t p = 0; p < 8; ++p) {
            if (!info.position_targets[p].empty()) {
                sc.position_entities[p] = find_first_handle_by_target(info.position_targets[p]);
            }
        }
        m_registry->emplace_or_replace<SoundscapeComponent>(h, sc);
    }
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& src = list.entities[i];
        if (!util::equals_ignore_case(src.class_name(), "logic_choreographed_scene")) continue;
        const entt::entity h = find_entity(static_cast<uint32_t>(i));
        if (h == entt::null || !m_registry->valid(h)) continue;
        ChoreographedSceneComponent cs{};
        if (auto sf = src.find_string("SceneFile")) {
            cs.scene_file = util::to_lower_ascii(util::trim_ascii(*sf));
            util::normalize_slashes_in_place(cs.scene_file);
        }
        if (auto t1 = src.find_string("target1")) cs.targets[0] = std::string(util::trim_ascii(*t1));
        if (auto t2 = src.find_string("target2")) cs.targets[1] = std::string(util::trim_ascii(*t2));
        if (auto t3 = src.find_string("target3")) cs.targets[2] = std::string(util::trim_ascii(*t3));
        if (auto t4 = src.find_string("target4")) cs.targets[3] = std::string(util::trim_ascii(*t4));
        m_registry->emplace_or_replace<ChoreographedSceneComponent>(h, std::move(cs));
    }
    initialize_ropes(list);
    run_audio_system();
}


} // namespace slw::sim
