#include "sim_world_internal.hpp"

#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace slw::sim {

void SimWorld::run_timer_system() {
    auto view = m_registry->view<const ecs::EntityId, const ecs::Visibility, LogicTimerComponent, EntityIoComponent>();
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
            ->view<const ecs::EntityId, const ecs::Visibility, DoorComponent, ecs::LocalTransform, EntityIoComponent>();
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
    auto view = m_registry->view<const ecs::Visibility, const RotatingComponent, ecs::LocalTransform>();
    for (auto [h, vis, rc, lt] : view.each()) {
        if (!vis.alive || !rc.active || std::abs(rc.speed) <= 1e-4f) continue;
        const float delta_rad = glm::radians(rc.speed * fdt);
        lt.local_quat = glm::normalize(lt.local_quat * glm::angleAxis(delta_rad, rc.axis_local));
        lt.angles = math::quat_to_qangle(lt.local_quat);
    }
}

void SimWorld::run_track_train_system(float fdt) {
    auto view = m_registry->view<const ecs::EntityId, const ecs::Visibility, TrackTrainComponent, ecs::LocalTransform>();
    for (auto [h, id, vis, tc, lt] : view.each()) {
        if (!vis.alive || std::abs(tc.speed) <= 1e-4f) continue;
        auto orient_to_path = [&](glm::vec3 direction) {
            if (tc.orientation_type == 0) return;
            if (tc.no_pitch) {
                direction.z = 0.0f;
                // Vertical lifts have no horizontal heading. Keep their authored yaw.
                if (glm::dot(direction, direction) <= 1e-6f) return;
                lt.angles.y = math::direction_to_qangle(direction).y;
            } else {
                lt.angles = math::direction_to_qangle(direction);
            }
        };
        float rem = std::abs(tc.speed) * fdt;
        for (uint32_t hops = 0; hops < 4u && rem > 1e-4f; ++hops) {
            const bool forward = (tc.speed >= 0.0f);
            entt::entity goal_h = entt::null;
            if (forward) {
                goal_h = tc.next_track;
            } else if (tc.current_track != entt::null && m_registry->valid(tc.current_track)) {
                if (const auto* pt = m_registry->try_get<PathTrackComponent>(tc.current_track)) {
                    goal_h = pt->prev_track;
                }
            }
            if (goal_h == entt::null || !m_registry->valid(goal_h)) {
                tc.speed = 0.0f;
                break;
            }
            const auto& node_lt = m_registry->get<ecs::LocalTransform>(goal_h);
            const glm::vec3 goal = node_lt.origin + glm::vec3(0.0f, 0.0f, tc.height);
            const glm::vec3 delta = goal - lt.origin;
            const float dist = glm::length(delta);
            if (dist <= rem) {
                lt.origin = goal;
                rem -= dist;
                if (dist > 1e-3f) orient_to_path(forward ? (delta / dist) : (-delta / dist));
                tc.current_track = goal_h;
                const uint32_t node_ext_id = m_registry->get<ecs::EntityId>(goal_h).value;
                auto* node_io = m_registry->try_get<EntityIoComponent>(goal_h);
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
                const auto* node_pt = m_registry->try_get<PathTrackComponent>(goal_h);
                if (!forward && (!node_pt || node_pt->prev_track == entt::null)) {
                    tc.speed = 0.0f;
                    break;
                }
            } else {
                const glm::vec3 dir = delta / dist;
                lt.origin += dir * rem;
                orient_to_path(forward ? dir : -dir);
                rem = 0.0f;
            }
        }
    }
}

void SimWorld::set_water_surfaces(std::vector<WaterSurfaceBox> surfaces) {
    m_water_surfaces = std::move(surfaces);
    if (m_water_surfaces.empty()) {
        m_registry->clear<BuoyancyComponent>();
        return;
    }

    auto view = m_registry->view<const ecs::EntityId, const ecs::NameTag, const EntityKindTag, const EntityIoComponent,
                                const ecs::WorldTransform, const ecs::Visibility>();
    for (auto [h, id, tag, kind_tag, io, wt, vis] : view.each()) {
        if (!vis.alive || m_physics.owns(id.value) || kind_tag.kind != SimEntityKind::PropPhysics) {
            m_registry->remove<BuoyancyComponent>(h);
            continue;
        }
        // Skip parented props so buoyancy does not fight parent hierarchy transforms.
        if (!tag.parent_name.empty() || m_registry->any_of<ecs::ParentLink>(h)) {
            m_registry->remove<BuoyancyComponent>(h);
            continue;
        }
        // Skip anchored props with SF_PHYSPROP_MOTIONDISABLED (bit 8).
        const auto sf_opt = find_prop(&io, "spawnflags");
        const int32_t sf = sf_opt ? util::parse_int(*sf_opt).value_or(0) : 0;
        if ((sf & 8) != 0) {
            m_registry->remove<BuoyancyComponent>(h);
            continue;
        }

        // Preserve original spawn home_pos/rest_angles across repeated set_water_surfaces() calls.
        const auto* existing_bc = m_registry->try_get<BuoyancyComponent>(h);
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
            m_registry->remove<BuoyancyComponent>(h);
            continue;
        }
        if (existing_bc) continue;

        BuoyancyComponent bc{};
        bc.home_pos = check_pos;
        bc.rest_angles = check_ang;
        const uint32_t h_seed = util::fnv1a_32_update(2166136261u, id.value);
        bc.phase = (static_cast<float>(h_seed & 0xFFFFu) / 65535.0f) * 6.2831853f;
        const auto mdl_opt = find_prop(&io, "model");
        const bool is_crate = mdl_opt.has_value() && util::to_lower_ascii(*mdl_opt).find("crate") != std::string::npos;
        bc.bob_amp = is_crate ? 1.4f : 1.9f;
        bc.tilt_amp = is_crate ? 4.5f : 7.5f;
        m_registry->emplace<BuoyancyComponent>(h, bc);
    }
}

namespace {
// Shared rotor-wash helper constants used by find_strongest_rotor_wash().
constexpr float k_rotor_wash_max_alt = 1050.0f;
constexpr float k_rotor_wash_full_alt = 450.0f;
constexpr float k_rotor_wash_margin = 360.0f;

inline float eval_rotor_wash_strength(float alt) noexcept {
    if (alt < -16.0f || alt > k_rotor_wash_max_alt) return 0.0f;
    const float t =
        std::clamp((k_rotor_wash_max_alt - alt) / (k_rotor_wash_max_alt - k_rotor_wash_full_alt), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
} // namespace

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

void SimWorld::run_buoyancy_system(float fdt) {
    if (!std::isfinite(fdt) || fdt <= 0.0f) return;
    // Substep spring integration (capped total dt) so large frame spikes never destabilize Euler.
    const float clamped_dt = std::min(fdt, 0.25f);
    constexpr float k_max_substep = 0.05f;
    const uint32_t substeps = std::max(1u, static_cast<uint32_t>(std::ceil(clamped_dt / k_max_substep)));
    const float h_dt = clamped_dt / static_cast<float>(substeps);

    // Gather strongest active helicopter rotor wash over water to push & rock floating props.
    const RotorWashQuery wash = find_strongest_rotor_wash(*m_registry, m_water_surfaces);
    const bool has_wash = wash.active;
    const glm::vec3 wash_pos = wash.curr_water_pos;
    const float wash_strength = wash.curr_strength;
    const float wash_radius = wash.radius;
    if (has_wash) m_physics.rotor_wash(wash_pos, wash_radius, wash_strength, clamped_dt);

    const float t = static_cast<float>(m_sim_time);
    auto view = m_registry->view<const ecs::Visibility, BuoyancyComponent, ecs::LocalTransform>();
    for (auto [h, vis, bc, lt] : view.each()) {
        if (!vis.alive) continue;

        // Multi-frequency canal wave swell seeded deterministically per prop.
        const float p = bc.phase;
        const float target_z = bc.bob_amp * (0.65f * std::sin(t * 1.45f + p) + 0.35f * std::sin(t * 2.75f + p * 1.7f));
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
    auto view = m_registry->view<const ecs::Visibility, FogControllerComponent>();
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
        meta.bones = src.bones;
        meta.attachments = src.attachments;
        meta.track_banks = src.track_banks;
        meta.anims = src.anims;
        meta.sequences.reserve(src.sequences.size());
        for (size_t s = 0; s < src.sequences.size(); ++s) {
            SimSequenceMeta sm{};
            sm.name = src.sequences[s].name;
            sm.activity_name = src.sequences[s].activity_name;
            sm.duration = src.sequence_duration(static_cast<int32_t>(s));
            sm.fade_in_time = src.sequences[s].fade_in_time;
            sm.primary_anim = src.sequences[s].anim_indices.empty() ? -1 : src.sequences[s].anim_indices[0];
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

        if (const auto* io = m_registry->try_get<EntityIoComponent>(h)) {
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

        m_registry->emplace_or_replace<AnimComponent>(h, ac);
        if (auto* npc = m_registry->try_get<NpcComponent>(h)) {
            resolve_npc_sequences(h, *npc, ac);
        }
    }

    // Resolve any SetParentAttachment inputs that fired during OnMapSpawn before skeletons were attached.
    bool any_pending_att = false;
    auto att_view = m_registry->view<ecs::ParentLink>();
    for (auto [h, pl] : att_view.each()) {
        if (!pl.pending_attachment.empty()) {
            const std::string att_name = pl.pending_attachment;
            const bool maintain = pl.pending_attachment_maintain_offset;
            set_parent_attachment(h, att_name, maintain);
            any_pending_att = true;
        }
    }
    if (any_pending_att) {
        resolve_hierarchy();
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

    if (auto* io = m_registry->try_get<EntityIoComponent>(handle)) {
        const uint32_t ent_id = m_registry->get<ecs::EntityId>(handle).value;
        m_io_queue.fire_output_list(m_sim_time, activator_id, ent_id, io->outputs, "OnAnimationBegun");
    }
}

void SimWorld::set_surface_names(std::vector<std::string> surface_names) {
    m_surface_names = std::move(surface_names);
}

void SimWorld::register_choreographed_scene(std::string_view scene_path, formats::ParsedVcdScene scene) {
    std::string key = util::to_lower_ascii(util::trim_ascii(scene_path));
    util::normalize_slashes_in_place(key);
    while (!key.empty() && key.front() == '/')
        key.erase(key.begin());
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
    if (bird_handle == entt::null || !m_registry->valid(bird_handle)) return;
    auto* bc = m_registry->try_get<BirdComponent>(bird_handle);
    const auto* id = m_registry->try_get<ecs::EntityId>(bird_handle);
    const auto* wt = m_registry->try_get<ecs::WorldTransform>(bird_handle);
    if (!bc || !id || !wt) return;
    if (m_sim_time - bc->last_vocal_time < 1.5) return;
    if (stimulus_burst_counter && *stimulus_burst_counter >= 3u) return;

    std::string_view sound_name = "NPC_Crow.Alert";
    if (const auto* names = m_registry->try_get<ecs::NameTag>(bird_handle)) {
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

    auto view = m_registry->view<const ecs::EntityId, const ecs::NameTag, const ecs::WorldTransform,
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
                    "npc_metropolice.customs.goleft", "npc_metropolice.customs.goright",
                    "npc_metropolice.cupcop.intro",   "npc_metropolice.cupcop.goaway",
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
            if (spk_h != entt::null && m_registry->valid(spk_h)) {
                if (const auto* swt = m_registry->try_get<ecs::WorldTransform>(spk_h)) {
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
    auto view =
        m_registry
            ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, ChoreographedSceneComponent>();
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
            if (speaker_h != entt::null && m_registry->valid(speaker_h)) {
                if (const auto* swt = m_registry->try_get<ecs::WorldTransform>(speaker_h)) {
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
            if (auto* io = m_registry->try_get<EntityIoComponent>(h)) {
                m_io_queue.fire_output_list(m_sim_time, id.value, id.value, io->outputs, "OnCompletion");
            }
        }
    }
}

void SimWorld::run_anim_system(float fdt) {
    auto view = m_registry->view<const ecs::EntityId, const ecs::Visibility, AnimComponent>();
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
                const auto* wt = m_registry->try_get<ecs::WorldTransform>(h);
                const glm::vec3 ev_pos = wt ? wt->pos : glm::vec3(0.0f);
                for (const auto& sev : seq_meta.events) {
                    const float ec = sev.cycle;
                    const bool crossed = wrapped ? ((ec > prev_c && ec <= 1.0f) || (ec >= 0.0f && ec <= ac.cycle))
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
                if (auto* io = m_registry->try_get<EntityIoComponent>(h)) {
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

void SimWorld::run_audio_system() {
    // 1. Update ambient_generic resolved world positions (following SourceEntityName safely)
    auto ag_view = m_registry->view<const ecs::WorldTransform, const ecs::Visibility, AmbientGenericComponent>();
    for (auto [h, wt, vis, ag] : ag_view.each()) {
        if (!vis.alive) continue;
        glm::vec3 pos = wt.pos;
        if (ag.source_entity != entt::null && m_registry->valid(ag.source_entity)) {
            const auto* src_vis = m_registry->try_get<ecs::Visibility>(ag.source_entity);
            const auto* src_wt = m_registry->try_get<ecs::WorldTransform>(ag.source_entity);
            if (src_vis && src_vis->alive && src_wt) {
                pos = src_wt->pos;
            }
        }
        ag.resolved_pos = pos;
    }

    // 2. Select active env_soundscape based on listener position, radius, and LOS preference
    const glm::vec3 listener_pos = m_camera.curr_origin;
    entt::entity best_los = entt::null;
    float best_los_dist = std::numeric_limits<float>::infinity();
    entt::entity best_any = entt::null;
    float best_any_dist = std::numeric_limits<float>::infinity();
    entt::entity sole_enabled = entt::null;
    uint32_t enabled_sc_count = 0u;

    auto sc_view =
        m_registry
            ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const SoundscapeComponent>();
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
    if (chosen != entt::null && m_registry->valid(chosen)) {
        const auto& id = m_registry->get<ecs::EntityId>(chosen);
        const auto& sc = m_registry->get<SoundscapeComponent>(chosen);
        m_soundscape.entity_id = static_cast<int32_t>(id.value);
        m_soundscape.active = true;
        for (size_t p = 0; p < 8; ++p) {
            const entt::entity pe = sc.position_entities[p];
            if (pe != entt::null && m_registry->valid(pe)) {
                const auto* p_vis = m_registry->try_get<ecs::Visibility>(pe);
                const auto* p_wt = m_registry->try_get<ecs::WorldTransform>(pe);
                if (p_vis && p_vis->alive && p_wt) {
                    m_soundscape.positions[p] = p_wt->pos;
                    m_soundscape.position_valid_mask |= static_cast<uint8_t>(1u << p);
                }
            }
        }
    }
}

} // namespace slw::sim
