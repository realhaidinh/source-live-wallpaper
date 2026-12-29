#include "sim_world_internal.hpp"

#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/ecs/light_style.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace slw::sim {

void SimWorld::dispatch_input(std::string_view target, std::string_view input, std::string_view parameter, double delay,
                              uint32_t activator_id, uint32_t caller_id) {

    const double fire_time = m_sim_time + std::max(0.0, delay);
    m_io_queue.schedule(fire_time, activator_id, caller_id, std::string(target), std::string(input),
                        std::string(parameter));
}

void SimWorld::apply_input(entt::entity handle, const SimIoEvent& ev) {
    if (handle == entt::null || !m_registry->valid(handle)) return;
    auto& vis = m_registry->get<ecs::Visibility>(handle);
    if (!vis.alive) return;
    if (const auto* npc = m_registry->try_get<NpcComponent>(handle); npc && npc->is_template) {
        return; // Template NPCs are blueprint-only and ignore runtime Entity I/O
    }

    const uint32_t ent_id = m_registry->get<ecs::EntityId>(handle).value;
    const SimEntityKind kind = m_registry->get<EntityKindTag>(handle).kind;
    auto* io = m_registry->try_get<EntityIoComponent>(handle);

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
        if (auto* cc = m_registry->try_get<CameraControlComponent>(handle)) {
            cc->active = true;
            m_active_cam = handle;
        } else if (auto* tm = m_registry->try_get<LogicTimerComponent>(handle)) {
            const float interval =
                tm->use_random
                    ? (tm->lower + (tm->upper - tm->lower) * (static_cast<float>(next_random()) / 4294967296.0f))
                    : tm->refire;
            tm->next_fire_at = m_sim_time + std::max(0.05f, interval);
        } else if (auto* ef = m_registry->try_get<EnvFireComponent>(handle)) {
            ef->active = true;
            if (ef->remaining_health <= 0.0f) ef->remaining_health = ef->health;
            if ((ef->spawn_flags & 8) != 0 || ef->fire_attack <= 1e-3f) ef->growth_t = 1.0f;
        } else if (auto* es = m_registry->try_get<EnvSteamComponent>(handle)) {
            es->active = true;
        } else if (auto* ps = m_registry->try_get<ParticleSystemComponent>(handle)) {
            ps->active = true;
            ps->pending_start = true;
        }
        return;
    }
    if (util::equals_ignore_case(ev.input, "Disable")) {
        vis.enabled = false;
        if (vis.render_tracked) vis.visible = false;
        if (auto* cc = m_registry->try_get<CameraControlComponent>(handle)) {
            cc->active = false;
            if (m_active_cam == handle) m_active_cam = entt::null;
        } else if (auto* ef = m_registry->try_get<EnvFireComponent>(handle)) {
            ef->active = false;
            ef->growth_t = 0.0f;
        } else if (auto* es = m_registry->try_get<EnvSteamComponent>(handle)) {
            es->active = false;
        } else if (auto* pt = m_registry->try_get<PointTeslaComponent>(handle)) {
            pt->active = false;
        } else if (auto* sp = m_registry->try_get<EnvSparkComponent>(handle)) {
            sp->active = false;
        } else if (auto* ps = m_registry->try_get<ParticleSystemComponent>(handle)) {
            ps->active = false;
            ps->pending_start = false;
            for (auto& inst : ps->instances) {
                inst.emitting = false;
            }
        }
        return;
    }
    if (util::equals_ignore_case(ev.input, "Toggle") && kind != SimEntityKind::FuncDoor &&
        kind != SimEntityKind::FuncDoorRotating) {
        if (vis.enabled) {
            vis.enabled = false;
            if (vis.render_tracked) vis.visible = false;
            if (auto* cc = m_registry->try_get<CameraControlComponent>(handle)) {
                cc->active = false;
                if (m_active_cam == handle) m_active_cam = entt::null;
            }
        } else {
            vis.enabled = true;
            if (vis.render_tracked) vis.visible = true;
            if (auto* cc = m_registry->try_get<CameraControlComponent>(handle)) {
                cc->active = true;
                m_active_cam = handle;
            } else if (auto* tm = m_registry->try_get<LogicTimerComponent>(handle)) {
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
        const auto& wt = m_registry->get<ecs::WorldTransform>(handle);
        auto& lt = m_registry->get<ecs::LocalTransform>(handle);
        m_registry->remove<ecs::ParentLink>(handle);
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
    if (util::equals_ignore_case(ev.input, "SetParentAttachment")) {
        set_parent_attachment(handle, ev.parameter, false);
        return;
    }
    if (util::equals_ignore_case(ev.input, "SetParentAttachmentMaintainOffset")) {
        set_parent_attachment(handle, ev.parameter, true);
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
        if (auto* tm = m_registry->try_get<LogicTimerComponent>(handle)) {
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
        if (auto* lc = m_registry->try_get<LogicCaseComponent>(handle); lc && io) {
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
        if (auto* mc = m_registry->try_get<MathCounterComponent>(handle); mc && io) {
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
            if (const auto* pt = m_registry->try_get<PointTemplateComponent>(handle)) {
                for (const auto& t_name : pt->template_names) {
                    const auto it = m_target_index.find(util::to_lower_ascii(t_name));
                    if (it == m_target_index.end()) continue;
                    for (entt::entity t_h : it->second) {
                        if (auto* t_vis = m_registry->try_get<ecs::Visibility>(t_h)) {
                            t_vis->alive = true;
                            t_vis->enabled = true;
                            if (t_vis->render_tracked) t_vis->visible = true;
                        }
                        if (auto* t_npc = m_registry->try_get<NpcComponent>(t_h); t_npc && !t_npc->is_template) {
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
                            if (auto* t_lt = m_registry->try_get<ecs::LocalTransform>(t_h)) {
                                t_lt->origin = spawn_pos;
                                t_lt->angles = t_npc->spawn_angles;
                                t_lt->local_quat = spawn_rot;
                            }
                            if (auto* t_wt = m_registry->try_get<ecs::WorldTransform>(t_h)) {
                                t_wt->pos = spawn_pos;
                                t_wt->prev_pos = spawn_pos;
                                t_wt->angles = t_npc->spawn_angles;
                                t_wt->rot = spawn_rot;
                                t_wt->prev_rot = spawn_rot;
                            }
                            if (auto* t_ac = m_registry->try_get<AnimComponent>(t_h)) {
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
                            if (auto* t_bird = m_registry->try_get<BirdComponent>(t_h)) {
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
        if (auto* fc = m_registry->try_get<FogControllerComponent>(handle)) {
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
        if (auto* tc = m_registry->try_get<TonemapControllerComponent>(handle)) {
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
        if (auto* sc = m_registry->try_get<SpriteComponent>(handle)) {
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
        auto* lc = m_registry->try_get<ecs::LightComponent>(handle);
        auto* ls = m_registry->try_get<ecs::LightStyle>(handle);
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
        if (auto* dc = m_registry->try_get<DoorComponent>(handle)) {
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
        if (auto* rc = m_registry->try_get<RotatingComponent>(handle)) {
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
        if (auto* tc = m_registry->try_get<TrackTrainComponent>(handle)) {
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
                    const auto& tr_wt = m_registry->get<ecs::WorldTransform>(track_h);
                    auto& lt = m_registry->get<ecs::LocalTransform>(handle);
                    auto& wt = m_registry->get<ecs::WorldTransform>(handle);
                    lt.origin = tr_wt.pos + glm::vec3(0.0f, 0.0f, tc->height);
                    tc->current_track = track_h;
                    const auto* tr_io = m_registry->try_get<EntityIoComponent>(track_h);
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
        if (auto* cs = m_registry->try_get<ChoreographedSceneComponent>(handle)) {
            const uint32_t ent_id = m_registry->get<ecs::EntityId>(handle).value;
            if (util::equals_ignore_case(ev.input, "Start")) {
                cs->playing = true;
                cs->paused = false;
                cs->elapsed = 0.0f;
                cs->next_event_idx = 0u;
                cs->play_seq += 1u;
                if (auto* io = m_registry->try_get<EntityIoComponent>(handle)) {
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
                    if (auto* io = m_registry->try_get<EntityIoComponent>(handle)) {
                        m_io_queue.fire_output_list(m_sim_time, ev.activator_id, ent_id, io->outputs, "OnCanceled");
                    }
                }
            }
        }
        break;

    case SimEntityKind::AmbientGeneric:
        if (auto* ag = m_registry->try_get<AmbientGenericComponent>(handle)) {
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
            if (util::equals_ignore_case(ev.input, "Wake")) {
                if (auto* npc = m_registry->try_get<NpcComponent>(handle)) {
                    npc->sleeping = false;
                }
                break;
            }
            if (util::equals_ignore_case(ev.input, "Agitate")) {
                if (auto* grub = m_registry->try_get<AntlionGrubComponent>(handle)) {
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
            if (auto* npc = m_registry->try_get<NpcComponent>(handle); npc && npc->is_helicopter && !npc->is_template) {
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
                        } else if (npc->heli_last_track != entt::null && m_registry->valid(npc->heli_last_track)) {
                            if (const auto* io = m_registry->try_get<EntityIoComponent>(npc->heli_last_track)) {
                                if (auto next_name = find_prop(io, "target"); next_name && !next_name->empty()) {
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
        if (auto* ac = m_registry->try_get<AnimComponent>(handle); ac && ac->skeleton_index < m_skeletons.size()) {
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
            if (const auto* pi = m_registry->try_get<PhysImpactComponent>(handle)) {
                entt::entity tgt = entt::null;
                if (!pi->target_name.empty()) {
                    const entt::entity named = find_first_handle_by_target(pi->target_name);
                    if (named != entt::null && m_registry->valid(named)) {
                        const auto* t_vis = m_registry->try_get<ecs::Visibility>(named);
                        if (t_vis && t_vis->alive &&
                            (m_registry->any_of<BuoyancyComponent>(named) ||
                             m_physics.owns(m_registry->get<ecs::EntityId>(named).value))) {
                            tgt = named;
                        }
                    }
                    // Do not fall back to unrelated nearby props when target_name was explicitly specified.
                } else {
                    const auto& imp_wt = m_registry->get<ecs::WorldTransform>(handle);
                    if (m_physics.impact(imp_wt.pos, math::qangle_to_basis(imp_wt.angles).forward, pi->distance,
                                         pi->magnitude, pi->spawn_flags))
                        break;
                    float best_d2 = pi->distance * pi->distance;
                    auto b_view =
                        m_registry->view<const ecs::Visibility, const ecs::WorldTransform, const BuoyancyComponent>();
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
                if (tgt != entt::null && m_registry->valid(tgt)) {
                    const auto target_id = m_registry->get<ecs::EntityId>(tgt).value;
                    if (m_physics.owns(target_id)) {
                        auto delta = m_registry->get<ecs::WorldTransform>(tgt).pos -
                                     m_registry->get<ecs::WorldTransform>(handle).pos;
                        m_physics.impact(m_registry->get<ecs::WorldTransform>(handle).pos, delta, pi->distance,
                                         pi->magnitude, pi->spawn_flags);
                    } else if (auto* bc = m_registry->try_get<BuoyancyComponent>(tgt)) {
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
        if (auto* mk = m_registry->try_get<NpcMakerComponent>(handle)) {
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
        if (auto* hn = m_registry->try_get<HintNodeComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "EnableHint")) {
                hn->disabled = false;
            } else if (util::equals_ignore_case(ev.input, "DisableHint")) {
                hn->disabled = true;
            }
        }
        break;

    case SimEntityKind::AiGoalActBusy:
        if (auto* ab = m_registry->try_get<AiGoalActBusyComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Activate")) {
                ab->active = true;
            } else if (util::equals_ignore_case(ev.input, "Deactivate")) {
                ab->active = false;
            } else if (util::equals_ignore_case(ev.input, "ForceThisNPCToActBusy")) {
                // In Source Engine, ForceThisNPCToActBusy targets !activator and its parameter is the optional hint name.
                const entt::entity act_h = find_entity(ev.activator_id);
                if (act_h != entt::null && m_registry->valid(act_h)) {
                    const auto* c_npc = m_registry->try_get<NpcComponent>(act_h);
                    const auto* c_vis = m_registry->try_get<ecs::Visibility>(act_h);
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
                            if (!m_registry->valid(cand)) continue;
                            const auto* c_npc = m_registry->try_get<NpcComponent>(cand);
                            const auto* c_vis = m_registry->try_get<ecs::Visibility>(cand);
                            if (c_npc && !c_npc->is_template && c_vis && c_vis->alive) {
                                npc_h = cand;
                                break;
                            }
                        }
                    }
                }
                if (npc_h == entt::null) {
                    const entt::entity act_h = find_entity(ev.activator_id);
                    if (act_h != entt::null && m_registry->valid(act_h) && m_registry->any_of<NpcComponent>(act_h)) {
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
                            if (!m_registry->valid(cand)) continue;
                            const auto* c_npc = m_registry->try_get<NpcComponent>(cand);
                            const auto* c_vis = m_registry->try_get<ecs::Visibility>(cand);
                            if (c_npc && !c_npc->is_template && c_vis && c_vis->alive) {
                                npc_h = cand;
                                break;
                            }
                        }
                    }
                }
                if (npc_h == entt::null) {
                    const entt::entity act_h = find_entity(ev.activator_id);
                    if (act_h != entt::null && m_registry->valid(act_h) && m_registry->any_of<NpcComponent>(act_h)) {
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

    case SimEntityKind::PointTesla:
        if (auto* pt = m_registry->try_get<PointTeslaComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "TurnOn")) {
                pt->active = true;
                pt->next_spark_time = m_sim_time;
            } else if (util::equals_ignore_case(ev.input, "TurnOff")) {
                pt->active = false;
            } else if (util::equals_ignore_case(ev.input, "DoSpark")) {
                pt->pending_sparks += 1u;
            }
        }
        break;

    case SimEntityKind::EnvFire:
        if (auto* ef = m_registry->try_get<EnvFireComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "StartFire")) {
                vis.enabled = true;
                ef->active = true;
                if (ef->remaining_health <= 0.0f) ef->remaining_health = ef->health;
                if ((ef->spawn_flags & 8) != 0 || ef->fire_attack <= 1e-3f) ef->growth_t = 1.0f;
            } else if (util::equals_ignore_case(ev.input, "Extinguish")) {
                ef->active = false;
                ef->growth_t = 0.0f;
            }
        }
        break;

    case SimEntityKind::EnvSteam:
        if (auto* es = m_registry->try_get<EnvSteamComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "TurnOn")) {
                vis.enabled = true;
                es->active = true;
            } else if (util::equals_ignore_case(ev.input, "TurnOff")) {
                es->active = false;
            } else if (util::equals_ignore_case(ev.input, "JetLength")) {
                if (auto jl = util::parse_float(ev.parameter); jl && *jl >= 0.0f) {
                    es->jet_length = *jl;
                }
            }
        }
        break;

    case SimEntityKind::EnvSpark:
        if (auto* sp = m_registry->try_get<EnvSparkComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "StartSpark")) {
                vis.enabled = true;
                sp->active = true;
                sp->next_spark_time = m_sim_time;
            } else if (util::equals_ignore_case(ev.input, "StopSpark")) {
                sp->active = false;
            } else if (util::equals_ignore_case(ev.input, "ToggleSpark")) {
                sp->active = !sp->active;
                if (sp->active) {
                    vis.enabled = true;
                    sp->next_spark_time = m_sim_time;
                }
            } else if (util::equals_ignore_case(ev.input, "SparkOnce")) {
                sp->pending_bursts += 1u;
            }
        }
        break;

    case SimEntityKind::InfoParticleSystem:
        if (auto* ps = m_registry->try_get<ParticleSystemComponent>(handle)) {
            if (util::equals_ignore_case(ev.input, "Start")) {
                vis.enabled = true;
                ps->active = true;
                ps->pending_start = true;
            } else if (util::equals_ignore_case(ev.input, "Stop")) {
                ps->active = false;
                ps->pending_start = false;
                bool any_emitting = false;
                for (auto& inst : ps->instances) {
                    if (inst.emitting) any_emitting = true;
                    inst.emitting = false;
                }
                if (any_emitting) {
                    ps->pending_end_cap = true;
                }
            }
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

    if (m_active_cam != entt::null && m_registry->valid(m_active_cam)) {
        const auto& wt = m_registry->get<ecs::WorldTransform>(m_active_cam);
        const auto& cc = m_registry->get<CameraControlComponent>(m_active_cam);
        m_camera.active = true;
        m_camera.curr_origin = wt.pos;
        m_camera.curr_angles = wt.angles;
        if (!cc.target_name.empty()) {
            const entt::entity t_h = find_first_handle_by_target(cc.target_name);
            if (t_h != entt::null && m_registry->valid(t_h)) {
                m_camera.curr_angles = math::direction_to_qangle(m_registry->get<ecs::WorldTransform>(t_h).pos - wt.pos);
            }
        }
        m_camera.curr_fov43 = cc.fov43;
    } else {
        m_camera.active = false;
        m_camera.curr_fov43 = m_default_fov43;
    }

    if (m_active_zoom != entt::null && m_registry->valid(m_active_zoom)) {
        m_camera.curr_fov43 = m_registry->get<ZoomControlComponent>(m_active_zoom).fov43;
    }
}

void SimWorld::update_fog_snapshot() {
    if (m_active_fog != entt::null && m_registry->valid(m_active_fog)) {
        const auto* vis = m_registry->try_get<ecs::Visibility>(m_active_fog);
        if (!vis || !vis->alive) {
            m_active_fog = entt::null;
            return;
        }
        const auto& f = m_registry->get<FogControllerComponent>(m_active_fog);
        m_fog = FogSnapshot{ true,  f.enabled, f.blend, f.radial,      f.color, f.color2,
                             f.dir, f.start,   f.end,   f.max_density, f.far_z };
    }
}

void SimWorld::update_tonemap_snapshot() {
    if (m_active_tonemap != entt::null && m_registry->valid(m_active_tonemap)) {
        const auto* vis = m_registry->try_get<ecs::Visibility>(m_active_tonemap);
        if (!vis || !vis->alive) {
            m_active_tonemap = entt::null;
            return;
        }
        const auto& t = m_registry->get<TonemapControllerComponent>(m_active_tonemap);
        m_tonemap = TonemapSnapshot{ true, t.auto_exposure_min, t.auto_exposure_max, t.tonemap_rate, t.bloom_scale };
    }
}

void SimWorld::emit_physics_outputs() {
    for (const auto& event : m_physics.take_outputs()) {
        const auto h = find_entity(event.entity);
        if (h == entt::null) continue;
        if (auto* io = m_registry->try_get<EntityIoComponent>(h))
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
            auto view = m_registry->view<const ecs::NameTag, const ecs::Visibility>();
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
                if (m_registry->valid(h) && m_registry->get<ecs::Visibility>(h).alive) {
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
                if (m_registry->valid(h) && m_registry->get<ecs::Visibility>(h).alive) {
                    io_processed += 1u;
                    apply_input(h, ev);
                }
            }
        }
    }
}

} // namespace slw::sim
