#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "sim_world_internal.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace slw::sim {

void SimWorld::set_navigation_data(const formats::AinGraph& ain, NavCollisionBvh collision_bvh) {
    m_nav_graph.load(ain);
    m_collision_bvh = std::move(collision_bvh);
    m_collision_bvh.prepare_ground_queries();

    // Immediately ground all alive non-template ground NPCs (and perched birds near a floor) so frame 0 has no clipping.
    if (!m_collision_bvh.empty()) {
        auto view = m_registry->view<NpcComponent, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility>();
        for (auto [h, npc, lt, wt, vis] : view.each()) {
            if (!vis.alive || npc.is_template) continue;
            // Grubs are placed against the cave surface with map-authored glow offsets.
            if (m_registry->any_of<AntlionGrubComponent>(h)) continue;
            if (npc.hull == NpcHullKind::Ground) {
                if (auto hit = m_collision_bvh.trace_ground(lt.origin, 32.0f, 128.0f)) {
                    lt.origin.z = hit->z;
                    wt.pos.z = hit->z;
                    wt.prev_pos.z = hit->z;
                    npc.spawn_origin.z = hit->z;
                    npc.grounded_once = true;
                }
            } else if (auto* bc = m_registry->try_get<BirdComponent>(h)) {
                if (auto hit = m_collision_bvh.trace_ground(lt.origin, 16.0f, 48.0f)) {
                    lt.origin.z = hit->z;
                    wt.pos.z = hit->z;
                    wt.prev_pos.z = hit->z;
                    npc.spawn_origin.z = hit->z;
                    bc->home_pos = lt.origin;
                    npc.grounded_once = true;
                }
            }
        }
    }
}

uint32_t SimWorld::active_npc_count() const noexcept {
    uint32_t count = 0;
    auto view = m_registry->view<const NpcComponent, const ecs::Visibility>();
    for (auto [h, npc, vis] : view.each()) {
        if (vis.alive && !npc.is_template) {
            count += 1u;
        }
    }
    return count;
}

int32_t SimWorld::find_sequence_for_activity_or_name(uint32_t skeleton_index, std::string_view name_or_activity,
                                                     int32_t fallback_seq) const {
    if (skeleton_index >= m_skeletons.size() || name_or_activity.empty()) {
        return fallback_seq;
    }
    const auto& seqs = m_skeletons[skeleton_index].sequences;
    auto find_exact = [&](std::string_view name) -> int32_t {
        for (size_t i = 0; i < seqs.size(); ++i) {
            if (util::equals_ignore_case(seqs[i].name, name)) return static_cast<int32_t>(i);
        }
        return -1;
    };

    if (const int32_t direct = find_exact(name_or_activity); direct >= 0) {
        return direct;
    }

    // Map common HL2 ACT_BUSY_* and scripted activity names to sequence names
    auto try_candidates = [&](std::initializer_list<std::string_view> names) -> int32_t {
        for (std::string_view n : names) {
            if (const int32_t idx = find_exact(n); idx >= 0) return idx;
        }
        return -1;
    };

    if (util::equals_ignore_case(name_or_activity, "ACT_BUSY_SIT_GROUND")) {
        if (int32_t s = try_candidates({ "sit_ground", "Sit_Ground", "d1_t02_Plaza_Sit01_Idle", "idle_subtle" });
            s >= 0) {
            return s;
        }
    } else if (util::equals_ignore_case(name_or_activity, "ACT_BUSY_SIT_CHAIR") ||
               util::equals_ignore_case(name_or_activity, "d1_t02_Plaza_Sit02")) {
        if (int32_t s = try_candidates(
                { "d1_t02_Plaza_Sit02", "d1_t02_Plaza_Sit01_Idle", "sit_chair", "sit_ground", "idle_subtle" });
            s >= 0) {
            return s;
        }
    } else if (util::equals_ignore_case(name_or_activity, "ACT_BUSY_LEAN_LEFT")) {
        if (int32_t s = try_candidates({ "Lean_Left", "lean_left", "idle_subtle", "Idle01" }); s >= 0) {
            return s;
        }
    } else if (util::equals_ignore_case(name_or_activity, "ACT_BUSY_LEAN_BACK")) {
        if (int32_t s = try_candidates({ "Lean_Back", "lean_back", "idle_subtle", "Idle01" }); s >= 0) {
            return s;
        }
    } else if (util::equals_ignore_case(name_or_activity, "ACT_BUSY_STAND") ||
               util::equals_ignore_case(name_or_activity, "ACT_BUSY_QUEUE")) {
        if (int32_t s = try_candidates({ "batonidle1", "batonidle2", "idle_subtle", "Idle01", "idle01", "idle1" });
            s >= 0) {
            return s;
        }
    }

    // Zero-allocation ASCII case-insensitive substring fallback (e.g. "sit", "lean", "idle")
    auto contains_ignore_case = [](std::string_view haystack, std::string_view needle) noexcept -> bool {
        if (needle.empty()) return true;
        if (needle.size() > haystack.size()) return false;
        const size_t limit = haystack.size() - needle.size();
        for (size_t i = 0; i <= limit; ++i) {
            bool match = true;
            for (size_t j = 0; j < needle.size(); ++j) {
                if (util::to_lower_ascii_char(haystack[i + j]) != util::to_lower_ascii_char(needle[j])) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    };
    for (size_t i = 0; i < seqs.size(); ++i) {
        if (contains_ignore_case(seqs[i].name, name_or_activity)) {
            return static_cast<int32_t>(i);
        }
    }

    return fallback_seq;
}

void SimWorld::resolve_npc_sequences(entt::entity handle, NpcComponent& npc, const AnimComponent& ac) {
    if (ac.skeleton_index >= m_skeletons.size()) return;
    const auto& skel = m_skeletons[ac.skeleton_index];
    const auto& seqs = skel.sequences;

    // Cache head/body/aim pose parameter indices for O(1) per-tick head tracking.
    npc.head_yaw_param = -1;
    npc.head_pitch_param = -1;
    npc.body_yaw_param = -1;
    npc.spine_yaw_param = -1;
    npc.aim_yaw_param = -1;
    npc.aim_pitch_param = -1;
    const size_t max_pp = std::min<size_t>(skel.pose_params.size(), k_max_anim_pose_params);
    for (size_t p = 0; p < max_pp; ++p) {
        const std::string_view pname = skel.pose_params[p].name;
        if (util::equals_ignore_case(pname, "head_yaw"))
            npc.head_yaw_param = static_cast<int8_t>(p);
        else if (util::equals_ignore_case(pname, "head_pitch"))
            npc.head_pitch_param = static_cast<int8_t>(p);
        else if (util::equals_ignore_case(pname, "body_yaw"))
            npc.body_yaw_param = static_cast<int8_t>(p);
        else if (util::equals_ignore_case(pname, "spine_yaw"))
            npc.spine_yaw_param = static_cast<int8_t>(p);
        else if (util::equals_ignore_case(pname, "aim_yaw"))
            npc.aim_yaw_param = static_cast<int8_t>(p);
        else if (util::equals_ignore_case(pname, "aim_pitch"))
            npc.aim_pitch_param = static_cast<int8_t>(p);
    }

    if (seqs.empty()) return;

    auto pick_first = [&](std::initializer_list<std::string_view> names) -> int32_t {
        for (std::string_view name : names) {
            for (size_t i = 0; i < seqs.size(); ++i) {
                if (util::equals_ignore_case(seqs[i].name, name)) return static_cast<int32_t>(i);
            }
        }
        return -1;
    };
    auto pick_activity = [&](std::initializer_list<std::string_view> acts) -> int32_t {
        for (std::string_view act : acts) {
            for (size_t i = 0; i < seqs.size(); ++i) {
                if (util::equals_ignore_case(seqs[i].activity_name, act)) return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    if (auto* bc = m_registry->try_get<BirdComponent>(handle)) {
        npc.idle_seq = pick_first({ "Idle01", "idle01", "idle", "Fly01", "Fly" });
        npc.walk_seq = pick_first({ "Walk", "walk", "Idle01" });
        npc.run_seq = pick_first({ "Run", "run", "Walk" });
        bc->eat_seq = pick_first({ "Eat_A", "Eat_B", "Idle01" });
        bc->hop_seq = pick_first({ "Hop", "Hop_B", "HopB", "Idle01" });
        bc->takeoff_seq = pick_first({ "Takeoff", "Fly01", "Fly" });
        bc->fly_seq = pick_first({ "Fly01", "Fly", "fly", "Soar" });
        bc->soar_seq = pick_first({ "Soar", "soar", "Fly01", "Fly" });
        bc->land_seq = pick_first({ "Land", "Land_b", "Idle01" });
    } else if (npc.hull == NpcHullKind::Air) {
        npc.idle_seq = pick_first({ "idle", "Idle01", "Fly01", "Fly", "fly", "hover", "idle01" });
        npc.walk_seq = pick_first({ "Fly01", "Fly", "fly", "idle", "Idle01", "hover" });
        npc.run_seq = pick_first({ "Fly01", "Fly", "fly", "idle", "Idle01", "hover" });
    } else {
        npc.idle_seq = pick_first({ "idle_subtle", "batonidle1", "Idle01", "idle01", "idle1", "Idle1", "idle" });
        if (npc.idle_seq < 0) npc.idle_seq = pick_activity({ "ACT_IDLE", "ACT_IDLE_RELAXED" });
        npc.walk_seq =
            pick_first({ "walk_all_Moderate", "walk_all", "Walk_all", "walk_all_holdbaton", "WalkN", "walk", "Walk" });
        if (npc.walk_seq < 0) npc.walk_seq = pick_activity({ "ACT_WALK", "ACT_WALK_AIM", "ACT_WALK_RELAXED" });
        npc.run_seq = pick_first({ "run_all", "Run_all", "run_all_holdbaton", "RunN", "Run1", "run1", "run", "Run" });
        if (npc.run_seq < 0) npc.run_seq = pick_activity({ "ACT_RUN", "ACT_RUN_AIM" });
    }

    if (npc.idle_seq < 0) npc.idle_seq = ac.default_seq;
    // Creatures without a dedicated walk sequence (e.g. headcrab Run1 / ACT_RUN) use their run cycle for locomotion.
    if (npc.walk_seq < 0 && npc.run_seq >= 0) npc.walk_seq = npc.run_seq;
    if (npc.walk_seq < 0) npc.walk_seq = npc.idle_seq;
    if (npc.run_seq < 0) npc.run_seq = npc.walk_seq;
    npc.jump_start_seq = pick_first({ "jump_start", "fly_in" });
    npc.jump_glide_seq = pick_first({ "jump_glide", "glide" });
    npc.jump_stop_seq = pick_first({ "jump_stop", "land" });
    if (auto* grub = m_registry->try_get<AntlionGrubComponent>(handle)) {
        grub->idles = { npc.idle_seq, pick_first({ "idle2" }), pick_first({ "idle3" }) };
        grub->awake = pick_first({ "awake" });
        grub->next_idle = m_registry->get<ecs::EntityId>(handle).value % grub->idles.size();
    }
}

void SimWorld::release_npc_hint(entt::entity npc_handle) {
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    if (!npc) return;
    npc->busy_active = false;
    if (npc->reserved_hint == entt::null) return;
    if (m_registry->valid(npc->reserved_hint)) {
        if (auto* hint = m_registry->try_get<HintNodeComponent>(npc->reserved_hint)) {
            if (hint->reserved_by == npc_handle) {
                hint->reserved_by = entt::null;
            }
        }
    }
    npc->reserved_hint = entt::null;
}

void SimWorld::despawn_npc(entt::entity npc_handle) {
    if (npc_handle == entt::null || !m_registry->valid(npc_handle)) return;
    release_npc_hint(npc_handle);

    auto* vis = m_registry->try_get<ecs::Visibility>(npc_handle);
    if (vis) {
        vis->alive = false;
        vis->enabled = false;
        vis->visible = false;
    }

    bool is_runtime_clone = false;
    if (auto* npc = m_registry->try_get<NpcComponent>(npc_handle)) {
        is_runtime_clone = (npc->template_entity_id != UINT32_MAX);
        if (npc->owner_maker != entt::null && m_registry->valid(npc->owner_maker)) {
            if (auto* maker = m_registry->try_get<NpcMakerComponent>(npc->owner_maker)) {
                maker->live_children = std::max(0, maker->live_children - 1);
                if (maker->all_spawned_fired && maker->live_children == 0) {
                    const auto* maker_vis = m_registry->try_get<ecs::Visibility>(npc->owner_maker);
                    if (maker_vis && maker_vis->alive) {
                        if (auto* maker_io = m_registry->try_get<EntityIoComponent>(npc->owner_maker)) {
                            const uint32_t maker_id = m_registry->get<ecs::EntityId>(npc->owner_maker).value;
                            const uint32_t npc_id = m_registry->get<ecs::EntityId>(npc_handle).value;
                            m_io_queue.fire_output_list(m_sim_time, npc_id, maker_id, maker_io->outputs,
                                                        "OnAllSpawnedDead");
                        }
                    }
                }
            }
        }
        npc->goal_kind = NpcGoalKind::None;
        npc->goal_entity = entt::null;
        npc->has_move_goal = false;
        npc->waypoints.clear();
    }

    // Reclaim runtime-cloned NPC entities to keep memory flat across multi-hour / 24h soaks.
    if (is_runtime_clone) {
        if (const auto* id = m_registry->try_get<ecs::EntityId>(npc_handle)) {
            m_entity_handles.erase(id->value);
        }
        if (const auto* tag = m_registry->try_get<ecs::NameTag>(npc_handle); tag && !tag->target_name.empty()) {
            m_scratch_lower.resize(tag->target_name.size());
            for (size_t i = 0; i < tag->target_name.size(); ++i) {
                m_scratch_lower[i] = util::to_lower_ascii_char(tag->target_name[i]);
            }
            const auto it = m_target_index.find(m_scratch_lower);
            if (it != m_target_index.end()) {
                auto& vec = it->second;
                vec.erase(std::remove(vec.begin(), vec.end(), npc_handle), vec.end());
                if (vec.empty()) {
                    m_target_index.erase(it);
                }
            }
        }
        m_registry->destroy(npc_handle);
    }
}

bool SimWorld::assign_npc_move_goal(entt::entity npc_handle, const glm::vec3& goal_pos, bool run, bool align_yaw,
                                    float yaw_deg) {
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    const auto* wt = m_registry->try_get<ecs::WorldTransform>(npc_handle);
    if (!npc || !wt) return false;

    const formats::AinHull hull =
        (npc->hull == NpcHullKind::Air) ? formats::AinHull::TinyCentered : formats::AinHull::Human;
    const uint8_t move_mask = (npc->hull == NpcHullKind::Air) ? formats::k_ain_move_fly : formats::k_ain_move_ground;

    npc->waypoints.clear();
    // Sparse AIN nodes can send a timed run past its path_corner and back.
    // Prefer a short direct approach only with clear sight and continuous footing.
    auto can_run_direct = [&]() {
        if (!run || npc->goal_kind != NpcGoalKind::PathCorner || npc->hull != NpcHullKind::Ground ||
            m_collision_bvh.empty())
            return false;
        const float distance = glm::distance(wt->pos, goal_pos);
        if (!(distance <= 512.0f)) return false;
        const glm::vec3 lift(0.0f, 0.0f, 32.0f);
        if (m_collision_bvh.intersects_segment(wt->pos + lift, goal_pos + lift)) return false;
        const int steps = std::max(1, static_cast<int>(std::ceil(distance / 12.0f)));
        float z = wt->pos.z;
        for (int i = 1; i <= steps; ++i) {
            auto sample = glm::mix(wt->pos, goal_pos, static_cast<float>(i) / static_cast<float>(steps));
            sample.z = z;
            const auto hit = m_collision_bvh.trace_ground(sample, 24.0f, 32.0f);
            if (!hit) return false;
            z = hit->z;
        }
        return std::abs(z - goal_pos.z) <= 32.0f;
    };
    if (can_run_direct()) {
        npc->waypoints.push_back(goal_pos);
    } else if (!m_nav_graph.find_path(wt->pos, goal_pos, hull, move_mask, npc->waypoints, true)) {
        return false;
    }
    npc->waypoint_idx = 0u;
    npc->has_move_goal = !npc->waypoints.empty();
    npc->move_goal = goal_pos;
    npc->running = run;
    npc->align_goal_yaw = align_yaw;
    npc->goal_yaw = yaw_deg;
    npc->stuck_timer = 0.0f;
    npc->last_progress_pos = wt->pos;
    return true;
}

bool SimWorld::start_helicopter_track(entt::entity npc_handle, entt::entity track_handle, bool clear_stop) {
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    const auto* lt = m_registry->try_get<ecs::LocalTransform>(npc_handle);
    if (!npc || !lt || !npc->is_helicopter) return false;
    if (track_handle == entt::null || !m_registry->valid(track_handle) ||
        !m_registry->try_get<PathTrackComponent>(track_handle)) {
        return false;
    }
    const auto& pt_wt = m_registry->get<ecs::WorldTransform>(track_handle);
    if (clear_stop) {
        npc->heli_stop_track.clear();
    }
    npc->heli_use_path_track = true;
    npc->heli_last_track = track_handle;
    npc->goal_kind = NpcGoalKind::PathCorner;
    npc->goal_entity = track_handle;
    npc->waypoints = { pt_wt.pos };
    npc->waypoint_idx = 0u;
    npc->has_move_goal = true;
    npc->move_goal = pt_wt.pos;
    npc->stuck_timer = 0.0f;
    npc->last_progress_pos = lt->origin;
    npc->initial_path_target.clear();
    return true;
}

bool SimWorld::advance_helicopter_track(entt::entity npc_handle, NpcComponent& npc, const ecs::EntityId& id) {
    const entt::entity cur_pt = npc.goal_entity;
    if (cur_pt == entt::null || !m_registry->valid(cur_pt)) {
        npc.goal_kind = NpcGoalKind::None;
        npc.goal_entity = entt::null;
        npc.heli_use_path_track = false;
        npc.heli_stop_track.clear();
        npc.has_move_goal = false;
        npc.velocity = glm::vec3(0.0f);
        return false;
    }

    npc.heli_last_track = cur_pt;
    if (auto* pt_io = m_registry->try_get<EntityIoComponent>(cur_pt)) {
        const uint32_t pt_id = m_registry->get<ecs::EntityId>(cur_pt).value;
        m_io_queue.fire_output_list(m_sim_time, id.value, pt_id, pt_io->outputs, "OnPass");
    }

    const auto* cur_tag = m_registry->try_get<ecs::NameTag>(cur_pt);
    const bool hit_stop = !npc.heli_stop_track.empty() && cur_tag &&
                          util::equals_ignore_case(cur_tag->target_name, npc.heli_stop_track);
    std::string_view next_target;
    if (!hit_stop) {
        if (const auto* io = m_registry->try_get<EntityIoComponent>(cur_pt)) {
            for (const auto& prop : io->properties) {
                if (util::equals_ignore_case(prop.key, "target")) {
                    next_target = prop.value;
                    break;
                }
            }
        }
    }

    const entt::entity next_pt = next_target.empty() ? entt::null : find_first_handle_by_target(next_target);
    if (next_pt != entt::null && next_pt != cur_pt && start_helicopter_track(npc_handle, next_pt, false)) {
        return true;
    }

    npc.goal_kind = NpcGoalKind::None;
    npc.goal_entity = entt::null;
    npc.heli_use_path_track = false;
    npc.heli_stop_track.clear();
    npc.has_move_goal = false;
    npc.velocity = glm::vec3(0.0f);
    npc.ambient_timer = std::max(npc.ambient_timer, m_sim_time + 2.0);
    return false;
}

entt::entity SimWorld::spawn_npc_from_maker(entt::entity maker_handle, bool forced, uint32_t activator_id) {
    (void)activator_id;
    if (maker_handle == entt::null || !m_registry->valid(maker_handle)) return entt::null;
    auto* maker = m_registry->try_get<NpcMakerComponent>(maker_handle);
    const auto* maker_vis = m_registry->try_get<ecs::Visibility>(maker_handle);
    if (!maker || !maker_vis || !maker_vis->alive) return entt::null;

    if (maker->max_live_children > 0 && maker->live_children >= maker->max_live_children) {
        return entt::null;
    }
    if (!forced && !maker->infinite_children && maker->max_npc_count > 0 &&
        maker->total_spawned >= maker->max_npc_count) {
        return entt::null;
    }

    // Locate template NPC entity (explicitly prefer NpcComponent::is_template == true)
    entt::entity tpl_handle = entt::null;
    if (!maker->template_name.empty()) {
        const auto it = m_target_index.find(util::to_lower_ascii(maker->template_name));
        if (it != m_target_index.end()) {
            for (entt::entity cand : it->second) {
                if (!m_registry->valid(cand)) continue;
                const auto* c_npc = m_registry->try_get<NpcComponent>(cand);
                if (!c_npc) continue;
                if (c_npc->is_template) {
                    tpl_handle = cand;
                    break;
                }
                if (tpl_handle == entt::null) {
                    tpl_handle = cand;
                }
            }
        }
    }
    if (tpl_handle == entt::null || !m_registry->valid(tpl_handle)) return entt::null;
    const auto* tpl_npc = m_registry->try_get<NpcComponent>(tpl_handle);
    if (!tpl_npc) return entt::null;

    // Choose spawn origin & angles (prefer info_npc_spawn_destination if DestinationGroup is set)
    const auto& maker_wt = m_registry->get<ecs::WorldTransform>(maker_handle);
    glm::vec3 spawn_pos = maker_wt.pos;
    glm::vec3 spawn_angles = maker_wt.angles;

    if (!maker->destination_group.empty()) {
        auto& candidates = m_scratch_dest_candidates;
        candidates.clear();
        entt::entity earliest_dest = entt::null;
        double earliest_avail = std::numeric_limits<double>::infinity();
        m_scratch_lower.resize(maker->destination_group.size());
        for (size_t i = 0; i < maker->destination_group.size(); ++i) {
            m_scratch_lower[i] = util::to_lower_ascii_char(maker->destination_group[i]);
        }
        const auto it = m_target_index.find(m_scratch_lower);
        if (it != m_target_index.end()) {
            for (entt::entity dh : it->second) {
                if (!m_registry->valid(dh)) continue;
                const auto* d_vis = m_registry->try_get<ecs::Visibility>(dh);
                const auto* dest = m_registry->try_get<SpawnDestinationComponent>(dh);
                if (!d_vis || !d_vis->alive || !d_vis->enabled || !dest) continue;
                if (dest->next_available_time < earliest_avail) {
                    earliest_avail = dest->next_available_time;
                    earliest_dest = dh;
                }
                if (m_sim_time >= dest->next_available_time) {
                    candidates.push_back(dh);
                }
            }
        }
        if (!candidates.empty()) {
            const entt::entity chosen = candidates[next_random() % candidates.size()];
            const auto& d_wt = m_registry->get<ecs::WorldTransform>(chosen);
            auto& dest = m_registry->get<SpawnDestinationComponent>(chosen);
            spawn_pos = d_wt.pos;
            spawn_angles = d_wt.angles;
            dest.next_available_time = m_sim_time + std::max(0.0f, dest.reuse_delay);
        } else if (earliest_dest != entt::null) {
            if (!forced) {
                // Defer periodic spawn until a destination comes off cooldown rather than spawning at logic origin.
                maker->next_spawn_time = std::max(m_sim_time + 0.5, earliest_avail);
                return entt::null;
            }
            const auto& d_wt = m_registry->get<ecs::WorldTransform>(earliest_dest);
            auto& dest = m_registry->get<SpawnDestinationComponent>(earliest_dest);
            spawn_pos = d_wt.pos;
            spawn_angles = d_wt.angles;
            dest.next_available_time = m_sim_time + std::max(0.0f, dest.reuse_delay);
        }
    }

    bool spawn_grounded = false;
    if (maker->radius > 1.0f && maker->destination_group.empty()) {
        const glm::vec3 base_pos = spawn_pos;
        if (tpl_npc->hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
            for (int attempt = 0; attempt < 8; ++attempt) {
                const float angle = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
                const float dist = std::sqrt(static_cast<float>(next_random()) / 4294967296.0f) * maker->radius;
                glm::vec3 cand(base_pos.x + std::cos(angle) * dist, base_pos.y + std::sin(angle) * dist, base_pos.z);
                if (auto hit = m_collision_bvh.trace_ground(cand, 48.0f, 192.0f)) {
                    cand.z = hit->z;
                    spawn_pos = cand;
                    spawn_grounded = true;
                    break;
                }
            }
            if (!spawn_grounded) {
                if (auto hit = m_collision_bvh.trace_ground(base_pos, 48.0f, 192.0f)) {
                    spawn_pos = glm::vec3(base_pos.x, base_pos.y, hit->z);
                    spawn_grounded = true;
                } else if (auto hit = m_collision_bvh.trace_ground(tpl_npc->spawn_origin, 48.0f, 192.0f)) {
                    spawn_pos = glm::vec3(tpl_npc->spawn_origin.x, tpl_npc->spawn_origin.y, hit->z);
                    spawn_grounded = true;
                }
            }
        } else {
            const float angle = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
            const float dist = std::sqrt(static_cast<float>(next_random()) / 4294967296.0f) * maker->radius;
            spawn_pos.x += std::cos(angle) * dist;
            spawn_pos.y += std::sin(angle) * dist;
        }
    }

    // Ground the spawn point on solid world geometry
    if (!spawn_grounded && tpl_npc->hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
        if (auto hit = m_collision_bvh.trace_ground(spawn_pos, 48.0f, 192.0f)) {
            spawn_pos.z = hit->z;
            spawn_grounded = true;
        }
    }

    // Allocate unique dynamic NPC ID in [500000u, 0x7FFFFFFFu), wrapping safely over multi-day soaks
    uint32_t new_ext_id = m_next_dynamic_npc_id;
    bool found_free_id = false;
    for (uint32_t probe = 0; probe < 1024u; ++probe) {
        if (m_next_dynamic_npc_id < 500000u || m_next_dynamic_npc_id >= 0x7FFFFFFFu) {
            m_next_dynamic_npc_id = 500000u;
        }
        new_ext_id = m_next_dynamic_npc_id++;
        if (m_entity_handles.find(new_ext_id) == entt::null) {
            found_free_id = true;
            break;
        }
    }
    if (!found_free_id) {
        return entt::null;
    }
    const uint32_t tpl_ext_id = m_registry->get<ecs::EntityId>(tpl_handle).value;
    const auto tpl_tag = m_registry->get<ecs::NameTag>(tpl_handle);
    const auto tpl_vis = m_registry->get<ecs::Visibility>(tpl_handle);
    const auto tpl_npc_copy = *tpl_npc;
    EntityIoComponent tpl_io_copy{};
    if (const auto* tpl_io = m_registry->try_get<EntityIoComponent>(tpl_handle)) {
        tpl_io_copy = *tpl_io;
    }

    const glm::quat spawn_rot = qangle_to_quat(spawn_angles);
    const entt::entity h = m_registry->create();
    m_registry->emplace<ecs::EntityId>(h, new_ext_id);
    m_registry->emplace<ecs::NameTag>(h, ecs::NameTag{ tpl_tag.class_name, tpl_tag.target_name, {} });
    m_registry->emplace<EntityKindTag>(h, SimEntityKind::Npc);
    m_registry->emplace<EntityIoComponent>(h, std::move(tpl_io_copy));
    m_registry->emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ spawn_pos, spawn_angles, spawn_rot, false });
    m_registry->emplace<ecs::WorldTransform>(
        h, ecs::WorldTransform{ spawn_pos, spawn_angles, spawn_pos, spawn_rot, spawn_rot });
    m_registry->emplace<ecs::Visibility>(h, ecs::Visibility{ true, true, true, true, tpl_vis.body_group });
    m_registry->emplace<RenderTrackedTag>(h);
    m_registry->emplace<HierarchyVisit>(h);

    NpcComponent npc = tpl_npc_copy;
    npc.is_template = false;
    npc.template_entity_id = tpl_ext_id;
    npc.owner_maker = maker_handle;
    npc.goal_kind = NpcGoalKind::None;
    npc.goal_entity = entt::null;
    npc.reserved_hint = entt::null;
    npc.has_move_goal = false;
    npc.waypoints.clear();
    npc.running = false;
    npc.heli_use_path_track = false;
    npc.heli_last_track = entt::null;
    npc.heli_stop_track.clear();
    npc.heli_bank_roll = 0.0f;
    npc.heli_pitch = 0.0f;
    npc.busy_active = false;
    npc.grounded_once = true;
    npc.spawn_origin = spawn_pos;
    npc.spawn_angles = spawn_angles;
    npc.last_progress_pos = spawn_pos;
    npc.ambient_state = AmbientFsmState::Idle;
    npc.ambient_timer = m_sim_time + 1.5 + 2.5 * (static_cast<double>(next_random()) / 4294967296.0);
    npc.has_look_override = false;
    npc.head_yaw_cur = 0.0f;
    npc.head_pitch_cur = 0.0f;
    m_registry->emplace<NpcComponent>(h, std::move(npc));
    if (const auto* tpl_bird = m_registry->try_get<BirdComponent>(tpl_handle)) {
        BirdComponent bc = *tpl_bird;
        bc.home_pos = spawn_pos;
        bc.state = BirdState::IdleOnGround;
        bc.state_end_time = m_sim_time + 2.0 + 3.0 * (static_cast<double>(next_random()) / 4294967296.0);
        bc.flight_path_corner = entt::null;
        m_registry->emplace<BirdComponent>(h, bc);
    }

    if (const auto* tpl_anim = m_registry->try_get<AnimComponent>(tpl_handle)) {
        AnimComponent ac = *tpl_anim;
        ac.cycle = static_cast<float>(next_random() % 1000u) / 1000.0f;
        ac.prev_cycle = ac.cycle;
        ac.prev_seq = -1;
        ac.blend_weight = 1.0f;
        ac.prev_blend_weight = 1.0f;
        m_registry->emplace<AnimComponent>(h, ac);
    }

    m_entity_handles.set(new_ext_id, h);
    if (!tpl_tag.target_name.empty()) {
        m_target_index[util::to_lower_ascii(tpl_tag.target_name)].push_back(h);
    }

    if (!maker->infinite_children) {
        maker->total_spawned += 1;
    }
    maker->live_children += 1;
    if (maker->spawn_frequency >= 0.0f) {
        maker->next_spawn_time = m_sim_time + std::max(0.5f, maker->spawn_frequency);
    }

    // Fire OnSpawnNPC with !activator = newly spawned NPC
    if (auto* maker_io = m_registry->try_get<EntityIoComponent>(maker_handle)) {
        const uint32_t maker_id = m_registry->get<ecs::EntityId>(maker_handle).value;
        m_io_queue.fire_output_list(m_sim_time, new_ext_id, maker_id, maker_io->outputs, "OnSpawnNPC");
        if (!maker->infinite_children && maker->max_npc_count > 0 && maker->total_spawned >= maker->max_npc_count &&
            !maker->all_spawned_fired) {
            maker->all_spawned_fired = true;
            m_io_queue.fire_output_list(m_sim_time, new_ext_id, maker_id, maker_io->outputs, "OnAllSpawned");
        }
    }

    return h;
}

void SimWorld::run_npc_maker_system() {
    auto& ready_makers = m_scratch_ready_makers;
    ready_makers.clear();
    auto view = m_registry->view<const ecs::Visibility, const NpcMakerComponent>();
    for (auto [h, vis, maker] : view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        if (maker.spawn_frequency < 0.0f) continue;
        if (m_sim_time < maker.next_spawn_time) continue;
        if (maker.max_live_children > 0 && maker.live_children >= maker.max_live_children) continue;
        if (!maker.infinite_children && maker.max_npc_count > 0 && maker.total_spawned >= maker.max_npc_count) {
            continue;
        }
        ready_makers.push_back(h);
    }

    for (entt::entity maker_h : ready_makers) {
        const uint32_t maker_id = m_registry->get<ecs::EntityId>(maker_h).value;
        spawn_npc_from_maker(maker_h, false, maker_id);
    }
}

bool SimWorld::start_act_busy_for_npc(entt::entity goal_handle, entt::entity npc_handle,
                                      std::string_view forced_hint_name) {
    if (goal_handle == entt::null || npc_handle == entt::null || !m_registry->valid(goal_handle) ||
        !m_registry->valid(npc_handle)) {
        return false;
    }
    const auto* goal = m_registry->try_get<AiGoalActBusyComponent>(goal_handle);
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    const auto* npc_wt = m_registry->try_get<ecs::WorldTransform>(npc_handle);
    if (!goal || !npc || !npc_wt || npc->is_template) return false;

    release_npc_hint(npc_handle);

    const float range_sq = goal->search_range * goal->search_range;
    auto& matching_hints = m_scratch_matching_hints;
    matching_hints.clear();
    auto hint_view =
        m_registry->view<const ecs::NameTag, const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
    for (auto [hh, h_tag, h_wt, h_vis, hint] : hint_view.each()) {
        if (!h_vis.alive || hint.disabled || hint.reserved_by != entt::null) continue;
        if (hint.is_air != (npc->hull == NpcHullKind::Air)) continue;

        if (!forced_hint_name.empty()) {
            if (!util::equals_ignore_case(h_tag.target_name, forced_hint_name)) continue;
        } else {
            // Standard ActBusy work position hint (HINT_WORLD_WORK_POSITION = 12)
            if (hint.hint_type != 12) continue;
            if (!npc->hint_group.empty()) {
                if (!util::equals_ignore_case(hint.group, npc->hint_group)) continue;
            } else if (!hint.group.empty()) {
                continue;
            }
        }

        const glm::vec3 d = h_wt.pos - npc_wt->pos;
        if (glm::dot(d, d) > range_sq) continue;
        matching_hints.push_back(hh);
    }

    if (matching_hints.empty()) {
        // Short backoff so idle NPCs do not rescan all hints every 20 Hz tick while saturated.
        npc->wait_until = m_sim_time + 1.0;
        return false;
    }

    // Pick a varied available hint so multiple citizens spread naturally across benches/spots
    const entt::entity chosen_hint = matching_hints[next_random() % matching_hints.size()];
    auto& hint = m_registry->get<HintNodeComponent>(chosen_hint);
    const auto& hint_wt = m_registry->get<ecs::WorldTransform>(chosen_hint);

    hint.reserved_by = npc_handle;
    npc->reserved_hint = chosen_hint;
    npc->goal_kind = NpcGoalKind::ActBusy;
    npc->goal_entity = goal_handle;
    npc->busy_active = false;

    glm::vec3 target_pos = hint_wt.pos;
    if (npc->hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
        if (auto hit = m_collision_bvh.trace_ground(target_pos, 32.0f, 128.0f)) {
            target_pos.z = hit->z;
        }
    }

    return assign_npc_move_goal(npc_handle, target_pos, false, true, hint_wt.angles.y);
}

bool SimWorld::start_act_busy_leave_for_npc(entt::entity goal_handle, entt::entity npc_handle) {
    if (goal_handle == entt::null || npc_handle == entt::null || !m_registry->valid(goal_handle) ||
        !m_registry->valid(npc_handle)) {
        return false;
    }
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    const auto* npc_wt = m_registry->try_get<ecs::WorldTransform>(npc_handle);
    if (!npc || !npc_wt || npc->is_template) return false;

    release_npc_hint(npc_handle);

    // Search for HINT_NPC_EXIT_POINT (903) nodes first
    auto& exits = m_scratch_exits;
    exits.clear();
    auto hint_view = m_registry->view<const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
    for (auto [hh, h_wt, h_vis, hint] : hint_view.each()) {
        if (!h_vis.alive || hint.disabled) continue;
        if (hint.hint_type == 903) {
            exits.push_back(h_wt.pos);
        }
    }
    // Fallback to info_npc_spawn_destination points
    if (exits.empty()) {
        auto dest_view =
            m_registry->view<const ecs::WorldTransform, const ecs::Visibility, const SpawnDestinationComponent>();
        for (auto [dh, d_wt, d_vis, dest] : dest_view.each()) {
            if (d_vis.alive) exits.push_back(d_wt.pos);
        }
    }
    if (exits.empty()) {
        // No exit node in map: finish leave immediately
        if (auto* goal_io = m_registry->try_get<EntityIoComponent>(goal_handle)) {
            const uint32_t npc_id = m_registry->get<ecs::EntityId>(npc_handle).value;
            const uint32_t goal_id = m_registry->get<ecs::EntityId>(goal_handle).value;
            m_io_queue.fire_output_list(m_sim_time, npc_id, goal_id, goal_io->outputs, "OnNPCLeft");
        }
        if (npc->owner_maker != entt::null) {
            despawn_npc(npc_handle);
        } else {
            npc->goal_kind = NpcGoalKind::None;
        }
        return true;
    }

    // Prefer an exit that is at least 128 units away so the NPC visibly walks out
    glm::vec3 chosen_exit = exits[next_random() % exits.size()];
    float best_dist_sq = -1.0f;
    for (const glm::vec3& e : exits) {
        const glm::vec3 d = e - npc_wt->pos;
        const float d2 = glm::dot(d, d);
        if (d2 > 128.0f * 128.0f && (best_dist_sq < 0.0f || d2 < best_dist_sq)) {
            best_dist_sq = d2;
            chosen_exit = e;
        }
    }

    npc->goal_kind = NpcGoalKind::ActBusyLeave;
    npc->goal_entity = goal_handle;
    npc->busy_active = false;
    return assign_npc_move_goal(npc_handle, chosen_exit, false, false, 0.0f);
}

void SimWorld::run_act_busy_system() {
    // 1. Assign idle actors for active ai_goal_actbusy controllers
    auto goal_view = m_registry->view<const ecs::Visibility, const AiGoalActBusyComponent>();
    auto& to_assign = m_scratch_actbusy_assign;
    to_assign.clear();
    for (auto [gh, g_vis, goal] : goal_view.each()) {
        if (!g_vis.alive || !goal.active || goal.actor_name.empty()) continue;
        auto npc_view = m_registry->view<const ecs::NameTag, const ecs::Visibility, const NpcComponent>();
        for (auto [nh, n_tag, n_vis, npc] : npc_view.each()) {
            if (!n_vis.alive || npc.is_template) continue;
            if (npc.goal_kind != NpcGoalKind::None) continue;
            if (m_sim_time < npc.wait_until) continue;
            if (target_name_matches(goal.actor_name, n_tag.target_name)) {
                to_assign.emplace_back(gh, nh);
            }
        }
    }
    for (const auto& [gh, nh] : to_assign) {
        start_act_busy_for_npc(gh, nh);
    }

    // 2. Progress NPCs executing ActBusy or ActBusyLeave
    auto& to_despawn = m_scratch_despawn;
    to_despawn.clear();
    auto npc_view = m_registry->view<const ecs::EntityId, const ecs::Visibility, NpcComponent>();
    for (auto [nh, id, vis, npc] : npc_view.each()) {
        if (!vis.alive || npc.is_template) continue;

        if (npc.goal_kind == NpcGoalKind::ActBusy) {
            if (!npc.has_move_goal && !npc.busy_active) {
                // Arrived at hint node: start busy animation & timer
                npc.busy_active = true;
                const float duration = 6.0f + 6.0f * (static_cast<float>(next_random()) / 4294967296.0f);
                npc.busy_finish_time = m_sim_time + duration;

                if (npc.reserved_hint != entt::null && m_registry->valid(npc.reserved_hint)) {
                    const auto& hint = m_registry->get<HintNodeComponent>(npc.reserved_hint);
                    if (auto* ac = m_registry->try_get<AnimComponent>(nh)) {
                        const int32_t busy_seq =
                            find_sequence_for_activity_or_name(ac->skeleton_index, hint.hint_activity, npc.idle_seq);
                        if (busy_seq >= 0) {
                            start_sequence_on_entity(nh, *ac, busy_seq, true, id.value);
                            ac->playback_rate = 1.0f;
                        }
                    }
                    if (auto* hint_io = m_registry->try_get<EntityIoComponent>(npc.reserved_hint)) {
                        const uint32_t hint_id = m_registry->get<ecs::EntityId>(npc.reserved_hint).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStartedUsing");
                    }
                }
                if (npc.goal_entity != entt::null && m_registry->valid(npc.goal_entity)) {
                    if (auto* goal_io = m_registry->try_get<EntityIoComponent>(npc.goal_entity)) {
                        const uint32_t goal_id = m_registry->get<ecs::EntityId>(npc.goal_entity).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, goal_id, goal_io->outputs,
                                                    "OnNPCStartedBusy");
                    }
                }
            } else if (npc.busy_active && m_sim_time >= npc.busy_finish_time) {
                // Finished busy period
                const entt::entity hint_h = npc.reserved_hint;
                const entt::entity goal_h = npc.goal_entity;
                if (hint_h != entt::null && m_registry->valid(hint_h)) {
                    if (auto* hint_io = m_registry->try_get<EntityIoComponent>(hint_h)) {
                        const uint32_t hint_id = m_registry->get<ecs::EntityId>(hint_h).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStoppedUsing");
                    }
                }
                release_npc_hint(nh);
                npc.goal_kind = NpcGoalKind::None;
                npc.goal_entity = entt::null;
                npc.wait_until = m_sim_time + 2.0;

                if (goal_h != entt::null && m_registry->valid(goal_h)) {
                    if (auto* goal_io = m_registry->try_get<EntityIoComponent>(goal_h)) {
                        const uint32_t goal_id = m_registry->get<ecs::EntityId>(goal_h).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, goal_id, goal_io->outputs,
                                                    "OnNPCFinishedBusy");
                    }
                }
            }
        } else if (npc.goal_kind == NpcGoalKind::ActBusyLeave) {
            if (!npc.has_move_goal) {
                const entt::entity goal_h = npc.goal_entity;
                npc.goal_kind = NpcGoalKind::None;
                npc.goal_entity = entt::null;
                if (goal_h != entt::null && m_registry->valid(goal_h)) {
                    if (auto* goal_io = m_registry->try_get<EntityIoComponent>(goal_h)) {
                        const uint32_t goal_id = m_registry->get<ecs::EntityId>(goal_h).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, goal_id, goal_io->outputs, "OnNPCLeft");
                    }
                }
                if (npc.owner_maker != entt::null) {
                    to_despawn.push_back(nh);
                }
            }
        }
    }

    for (entt::entity dh : to_despawn) {
        despawn_npc(dh);
    }
}

bool SimWorld::start_scripted_sequence(entt::entity seq_handle, bool move_only, uint32_t activator_id) {
    if (seq_handle == entt::null || !m_registry->valid(seq_handle)) return false;
    auto* ss = m_registry->try_get<ScriptedSequenceComponent>(seq_handle);
    const auto* ss_wt = m_registry->try_get<ecs::WorldTransform>(seq_handle);
    if (!ss || !ss_wt) return false;
    if (ss->started && !ss->repeatable) return false;

    if (m_registry->any_of<ecs::ParentLink>(seq_handle)) {
        const uint32_t done = next_hierarchy_stamp();
        update_entity_world_transform(seq_handle, done - 1u, done);
        ss_wt = m_registry->try_get<ecs::WorldTransform>(seq_handle);
    }

    // Locate target NPC (matching m_iszEntity, skipping templates)
    entt::entity npc_h = entt::null;
    if (!ss->target_npc_name.empty()) {
        const auto it = m_target_index.find(util::to_lower_ascii(ss->target_npc_name));
        if (it != m_target_index.end()) {
            for (entt::entity cand : it->second) {
                if (!m_registry->valid(cand)) continue;
                const auto* c_vis = m_registry->try_get<ecs::Visibility>(cand);
                const auto* c_npc = m_registry->try_get<NpcComponent>(cand);
                if (c_vis && c_vis->alive && c_npc && !c_npc->is_template) {
                    npc_h = cand;
                    break;
                }
            }
        }
    }
    if (npc_h == entt::null) return false;

    ss->spawn_pending = false;

    release_npc_hint(npc_h);
    auto& npc = m_registry->get<NpcComponent>(npc_h);
    if (npc.goal_kind == NpcGoalKind::ScriptedSequence && npc.goal_entity != entt::null &&
        npc.goal_entity != seq_handle && m_registry->valid(npc.goal_entity)) {
        if (auto* prev_ss = m_registry->try_get<ScriptedSequenceComponent>(npc.goal_entity);
            prev_ss && prev_ss->active_npc == npc_h) {
            if (prev_ss->attached_to_parent) {
                if (const auto* pl = m_registry->try_get<ecs::ParentLink>(npc_h);
                    pl && pl->parent == npc.goal_entity) {
                    if (auto* lt = m_registry->try_get<ecs::LocalTransform>(npc_h)) {
                        const auto& wt = m_registry->get<ecs::WorldTransform>(npc_h);
                        lt->origin = wt.pos;
                        lt->angles = wt.angles;
                        lt->local_quat = wt.rot;
                    }
                    m_registry->remove<ecs::ParentLink>(npc_h);
                }
                prev_ss->attached_to_parent = false;
            }
            prev_ss->active_npc = entt::null;
        }
    }
    auto& npc_lt = m_registry->get<ecs::LocalTransform>(npc_h);
    auto& npc_wt = m_registry->get<ecs::WorldTransform>(npc_h);

    if (!move_only) {
        ss->started = true;
    }
    ss->move_only = move_only;
    ss->phase_end_time = 0.0;
    ss->active_npc = npc_h;
    npc.sleeping = false;
    npc.goal_kind = NpcGoalKind::ScriptedSequence;
    npc.goal_entity = seq_handle;

    const bool hold_pre_action_idle = move_only && !ss->idle_anim.empty();

    if (ss->move_to == 4) {
        // Instantaneous teleport to sequence origin/angles
        npc_lt.origin = ss_wt->pos;
        npc_lt.angles = ss_wt->angles;
        npc_lt.local_quat = ss_wt->rot;
        npc_wt.pos = ss_wt->pos;
        npc_wt.prev_pos = ss_wt->pos;
        npc_wt.angles = ss_wt->angles;
        npc_wt.rot = ss_wt->rot;
        npc_wt.prev_rot = ss_wt->rot;
        npc.has_move_goal = false;
        if (hold_pre_action_idle) {
            npc.script_phase = 5u;
        } else if (move_only) {
            npc.script_phase = 0u;
            npc.goal_kind = NpcGoalKind::None;
            npc.goal_entity = entt::null;
            ss->active_npc = entt::null;
        } else {
            npc.script_phase = 2u;
        }
    } else if (ss->move_to == 1 || ss->move_to == 2 || (move_only && !hold_pre_action_idle)) {
        const bool run = (ss->move_to == 2);
        assign_npc_move_goal(npc_h, ss_wt->pos, run, ss->move_to != 5, ss_wt->angles.y);
        npc.script_phase = 1u;
    } else {
        // move_to == 0 (No) or 5 (No-turn): start immediately in place
        npc.has_move_goal = false;
        npc.align_goal_yaw = (ss->move_to != 5);
        npc.goal_yaw = ss_wt->angles.y;
        npc.script_phase = hold_pre_action_idle ? 5u : 2u;
    }

    if ((npc.script_phase == 2u || npc.script_phase == 5u) && m_registry->any_of<ecs::ParentLink>(seq_handle) &&
        !m_registry->any_of<ecs::ParentLink>(npc_h)) {
        attach_parent(npc_h, seq_handle);
        ss->attached_to_parent = true;
    }

    if (npc.script_phase == 2u) {
        // Immediately fire OnBeginSequence when no movement is required
        if (auto* ss_io = m_registry->try_get<EntityIoComponent>(seq_handle)) {
            const uint32_t ss_id = m_registry->get<ecs::EntityId>(seq_handle).value;
            m_io_queue.fire_output_list(m_sim_time, activator_id, ss_id, ss_io->outputs, "OnBeginSequence");
        }
    }
    return true;
}

void SimWorld::cancel_scripted_sequence(entt::entity seq_handle) {
    if (seq_handle == entt::null || !m_registry->valid(seq_handle)) return;
    auto* ss = m_registry->try_get<ScriptedSequenceComponent>(seq_handle);
    if (!ss) return;
    ss->spawn_pending = false;

    if (ss->active_npc != entt::null && m_registry->valid(ss->active_npc)) {
        if (ss->attached_to_parent) {
            if (const auto* pl = m_registry->try_get<ecs::ParentLink>(ss->active_npc); pl && pl->parent == seq_handle) {
                if (auto* lt = m_registry->try_get<ecs::LocalTransform>(ss->active_npc)) {
                    if (const auto* wt = m_registry->try_get<ecs::WorldTransform>(ss->active_npc)) {
                        lt->origin = wt->pos;
                        lt->angles = wt->angles;
                        lt->local_quat = wt->rot;
                    }
                }
                m_registry->remove<ecs::ParentLink>(ss->active_npc);
            }
            ss->attached_to_parent = false;
        }
        if (auto* ac = m_registry->try_get<AnimComponent>(ss->active_npc)) {
            ac->hold_animation = false;
        }
        if (auto* npc = m_registry->try_get<NpcComponent>(ss->active_npc)) {
            if (npc->goal_kind == NpcGoalKind::ScriptedSequence && npc->goal_entity == seq_handle) {
                npc->goal_kind = NpcGoalKind::None;
                npc->goal_entity = entt::null;
                npc->has_move_goal = false;
                npc->script_phase = 0u;
            }
        }
    }
    ss->active_npc = entt::null;
    ss->phase_end_time = 0.0;
    if (auto* ss_io = m_registry->try_get<EntityIoComponent>(seq_handle)) {
        const uint32_t ss_id = m_registry->get<ecs::EntityId>(seq_handle).value;
        m_io_queue.fire_output_list(m_sim_time, ss_id, ss_id, ss_io->outputs, "OnCancelSequence");
    }
}

void SimWorld::run_scripted_sequence_system() {
    auto view = m_registry->view<const ecs::EntityId, const ecs::Visibility, ScriptedSequenceComponent>();
    for (auto [sh, s_id, s_vis, ss] : view.each()) {
        if (s_vis.alive && ss.spawn_pending) {
            // A pre-action idle reserves the actor until BeginSequence is received.
            start_scripted_sequence(sh, !ss.idle_anim.empty(), s_id.value);
        }
        if (!s_vis.alive || ss.active_npc == entt::null || !m_registry->valid(ss.active_npc)) continue;

        auto detach_scripted_parent = [&](entt::entity seq_h, ScriptedSequenceComponent& seq, entt::entity npc_h) {
            if (!seq.attached_to_parent) return;
            if (const auto* pl = m_registry->try_get<ecs::ParentLink>(npc_h); pl && pl->parent == seq_h) {
                if (auto* lt = m_registry->try_get<ecs::LocalTransform>(npc_h)) {
                    const auto& wt = m_registry->get<ecs::WorldTransform>(npc_h);
                    lt->origin = wt.pos;
                    lt->angles = wt.angles;
                    lt->local_quat = wt.rot;
                }
                m_registry->remove<ecs::ParentLink>(npc_h);
            }
            seq.attached_to_parent = false;
        };

        const entt::entity nh = ss.active_npc;
        const auto* n_vis = m_registry->try_get<ecs::Visibility>(nh);
        auto* npc = m_registry->try_get<NpcComponent>(nh);
        if (!n_vis || !n_vis->alive || !npc || npc->goal_kind != NpcGoalKind::ScriptedSequence ||
            npc->goal_entity != sh) {
            detach_scripted_parent(sh, ss, nh);
            ss.active_npc = entt::null;
            continue;
        }

        auto* ac = m_registry->try_get<AnimComponent>(nh);
        const uint32_t npc_id = m_registry->get<ecs::EntityId>(nh).value;
        auto* ss_io = m_registry->try_get<EntityIoComponent>(sh);

        if (npc->script_phase == 1u) {
            // Waiting for MoveTo arrival
            if (!npc->has_move_goal) {
                if (m_registry->any_of<ecs::ParentLink>(sh)) {
                    const uint32_t done = next_hierarchy_stamp();
                    update_entity_world_transform(sh, done - 1u, done);
                }
                const auto& goal = m_registry->get<ecs::WorldTransform>(sh);
                auto& local = m_registry->get<ecs::LocalTransform>(nh);
                // Navigation accepts a radius around the goal; furniture interactions
                // need the exact authored position and facing before their first pose.
                if (glm::distance(local.origin, goal.pos) > 32.0f) {
                    cancel_scripted_sequence(sh);
                    continue;
                }
                local.origin = goal.pos;
                local.angles = goal.angles;
                local.local_quat = goal.rot;
                auto& world = m_registry->get<ecs::WorldTransform>(nh);
                world.pos = goal.pos;
                world.angles = goal.angles;
                world.rot = goal.rot;
                npc->align_goal_yaw = false;
                if (ss.move_only) {
                    if (!ss.idle_anim.empty()) {
                        npc->script_phase = 5u;
                        if (m_registry->any_of<ecs::ParentLink>(sh) && !m_registry->any_of<ecs::ParentLink>(nh)) {
                            attach_parent(nh, sh);
                            ss.attached_to_parent = true;
                        }
                    } else {
                        npc->goal_kind = NpcGoalKind::None;
                        npc->goal_entity = entt::null;
                        npc->script_phase = 0u;
                        ss.active_npc = entt::null;
                        continue;
                    }
                } else {
                    npc->script_phase = 2u;
                    if (m_registry->any_of<ecs::ParentLink>(sh) && !m_registry->any_of<ecs::ParentLink>(nh)) {
                        attach_parent(nh, sh);
                        ss.attached_to_parent = true;
                    }
                    if (ss_io) {
                        m_io_queue.fire_output_list(m_sim_time, npc_id, s_id.value, ss_io->outputs, "OnBeginSequence");
                    }
                }
            }
        }

        auto step_anim_phase = [&](std::string_view anim_name, bool hold_after) -> bool {
            if (anim_name.empty() || !ac) return true;
            const int32_t seq_idx = find_sequence_for_activity_or_name(ac->skeleton_index, anim_name, -1);
            if (seq_idx < 0) return true;

            bool is_looping = false;
            float dur = 0.0f;
            if (ac->skeleton_index < m_skeletons.size() &&
                static_cast<size_t>(seq_idx) < m_skeletons[ac->skeleton_index].sequences.size()) {
                const auto& meta = m_skeletons[ac->skeleton_index].sequences[static_cast<size_t>(seq_idx)];
                is_looping = meta.looping;
                dur = meta.duration;
            }
            if (ac->seq != seq_idx) {
                start_sequence_on_entity(nh, *ac, seq_idx, true, s_id.value);
                ac->playback_rate = 1.0f;
                ac->hold_animation = hold_after;
                ss.phase_end_time = 0.0;
            }
            if (is_looping || dur <= 1e-4f) {
                if (ss.phase_end_time <= 0.0) {
                    ss.phase_end_time = m_sim_time + std::max(dur, 2.0f);
                }
                return m_sim_time >= ss.phase_end_time;
            }
            return ac->finished;
        };

        if (npc->script_phase == 5u) {
            step_anim_phase(ss.idle_anim, true);
            if (ac && ac->finished) {
                ac->cycle = 0.0f;
                ac->finished = false;
            }
            continue;
        }

        if (npc->script_phase == 2u) {
            // Entry animation (optional)
            if (step_anim_phase(ss.entry_anim, true)) {
                ss.phase_end_time = 0.0;
                npc->script_phase = 3u;
            }
        }

        if (npc->script_phase == 3u) {
            // Play animation (optional)
            const bool complete = step_anim_phase(ss.play_anim, true);
            if (ss.loop_action && !ss.play_anim.empty()) {
                if (ac && ac->finished) {
                    ac->cycle = 0.0f;
                    ac->finished = false;
                }
            } else if (complete) {
                if (ss_io) {
                    m_io_queue.fire_output_list(m_sim_time, npc_id, s_id.value, ss_io->outputs, "OnEndSequence");
                }
                ss.phase_end_time = 0.0;
                npc->script_phase = 4u;
            }
        }

        if (npc->script_phase == 4u) {
            // PostIdle animation (optional)
            if (!ss.post_idle_anim.empty() && ac) {
                if (ss.loop_in_post_idle) {
                    const int32_t seq_idx =
                        find_sequence_for_activity_or_name(ac->skeleton_index, ss.post_idle_anim, -1);
                    if (seq_idx >= 0 && ac->seq != seq_idx) {
                        start_sequence_on_entity(nh, *ac, seq_idx, true, s_id.value);
                        ac->playback_rate = 1.0f;
                        ac->hold_animation = true;
                    }
                } else if (step_anim_phase(ss.post_idle_anim, false)) {
                    if (ss_io) {
                        m_io_queue.fire_output_list(m_sim_time, npc_id, s_id.value, ss_io->outputs,
                                                    "OnPostIdleEndSequence");
                    }
                    detach_scripted_parent(sh, ss, nh);
                    ac->hold_animation = false;
                    npc->goal_kind = NpcGoalKind::None;
                    npc->goal_entity = entt::null;
                    npc->script_phase = 0u;
                    ss.phase_end_time = 0.0;
                    ss.active_npc = entt::null;
                }
            } else {
                if (ss_io) {
                    m_io_queue.fire_output_list(m_sim_time, npc_id, s_id.value, ss_io->outputs,
                                                "OnPostIdleEndSequence");
                }
                detach_scripted_parent(sh, ss, nh);
                if (ac) ac->hold_animation = false;
                npc->goal_kind = NpcGoalKind::None;
                npc->goal_entity = entt::null;
                npc->script_phase = 0u;
                ss.phase_end_time = 0.0;
                ss.active_npc = entt::null;
            }
        }
    }
}

bool SimWorld::start_scripted_schedule(entt::entity sched_handle, uint32_t activator_id) {
    (void)activator_id;
    if (sched_handle == entt::null || !m_registry->valid(sched_handle)) return false;
    const auto* sc = m_registry->try_get<AiScriptedScheduleComponent>(sched_handle);
    if (!sc || sc->target_npc_name.empty()) return false;

    const entt::entity goal_ent =
        !sc->goal_ent_name.empty() ? find_first_handle_by_target(sc->goal_ent_name) : entt::null;

    bool any_started = false;
    auto npc_view = m_registry->view<const ecs::NameTag, const ecs::Visibility, NpcComponent>();
    for (auto [nh, tag, vis, npc] : npc_view.each()) {
        if (!vis.alive || npc.is_template) continue;
        if (!target_name_matches(sc->target_npc_name, tag.target_name)) continue;

        release_npc_hint(nh);
        if (sc->schedule == 1) {
            // Forced Idle
            npc.goal_kind = NpcGoalKind::None;
            npc.goal_entity = entt::null;
            npc.has_move_goal = false;
            npc.waypoints.clear();
            any_started = true;
        } else if (goal_ent != entt::null && m_registry->valid(goal_ent)) {
            const auto& g_wt = m_registry->get<ecs::WorldTransform>(goal_ent);
            const bool run = (sc->schedule == 3 || sc->schedule == 4);
            if (m_registry->try_get<PathCornerComponent>(goal_ent) != nullptr) {
                npc.goal_kind = NpcGoalKind::PathCorner;
                npc.goal_entity = goal_ent;
                assign_npc_move_goal(nh, g_wt.pos, run, false, 0.0f);
            } else {
                npc.goal_kind = NpcGoalKind::ScriptedSchedule;
                npc.goal_entity = sched_handle;
                assign_npc_move_goal(nh, g_wt.pos, run, false, 0.0f);
            }
            any_started = true;
        }
    }
    return any_started;
}

bool SimWorld::start_npc_jump_at_target(entt::entity npc_handle, std::string_view target_name) {
    if (npc_handle == entt::null || !m_registry->valid(npc_handle) || target_name.empty()) return false;
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    auto* lt = m_registry->try_get<ecs::LocalTransform>(npc_handle);
    const auto* vis = m_registry->try_get<ecs::Visibility>(npc_handle);
    if (!npc || !lt || !vis || !vis->alive || npc->is_template) return false;

    const entt::entity tgt = find_first_handle_by_target(target_name);
    if (tgt == entt::null || !m_registry->valid(tgt)) return false;
    const auto* tgt_wt = m_registry->try_get<ecs::WorldTransform>(tgt);
    if (!tgt_wt) return false;

    release_npc_hint(npc_handle);
    npc->goal_kind = NpcGoalKind::None;
    npc->goal_entity = entt::null;
    npc->has_move_goal = false;
    npc->waypoints.clear();
    npc->waypoint_idx = 0u;
    npc->busy_active = false;
    npc->align_goal_yaw = false;
    npc->velocity = glm::vec3(0.0f);
    npc->ambient_state = AmbientFsmState::Idle;

    const glm::vec3 start = lt->origin;
    const glm::vec3 target = tgt_wt->pos;
    const glm::vec3 delta = target - start;
    const float horiz = std::hypot(delta.x, delta.y);
    constexpr float k_jump_gravity = 600.0f; // HL2 sv_gravity
    const float apex_z = std::max(start.z, target.z) + std::clamp(horiz * 0.14f, 64.0f, 220.0f);
    const float vz0 = std::sqrt(2.0f * k_jump_gravity * std::max(1.0f, apex_z - start.z));
    const float t_up = vz0 / k_jump_gravity;
    const float t_down = std::sqrt(2.0f * std::max(1.0f, apex_z - target.z) / k_jump_gravity);
    const float total_t = std::max(0.25f, t_up + t_down);

    npc->jumping = true;
    npc->falling = false;
    npc->jump_glide_started = false;
    npc->jump_elapsed = 0.0f;
    npc->jump_duration = total_t;
    npc->jump_gravity = k_jump_gravity;
    npc->jump_kill_z = std::min(start.z, target.z) - 1200.0f;
    npc->jump_velocity = glm::vec3(delta.x / total_t, delta.y / total_t, vz0);

    if (horiz > 1.0f) {
        lt->angles.y = glm::degrees(std::atan2(delta.y, delta.x));
        lt->local_quat = qangle_to_quat(lt->angles);
    }

    if (auto* ac = m_registry->try_get<AnimComponent>(npc_handle)) {
        const uint32_t npc_id = m_registry->get<ecs::EntityId>(npc_handle).value;
        const int32_t start_seq = (npc->jump_start_seq >= 0) ? npc->jump_start_seq : npc->jump_glide_seq;
        if (start_seq >= 0) {
            start_sequence_on_entity(npc_handle, *ac, start_seq, true, npc_id);
            ac->hold_animation = true;
            ac->playback_rate = 1.0f;
        }
    }
    return true;
}

void SimWorld::run_npc_navigation_system(float fdt) {
    if (fdt <= 0.0f) return;

    auto npc_disables_collision = [&](entt::entity eh, const NpcComponent& n) -> bool {
        if (n.jumping || n.falling || m_registry->any_of<ecs::ParentLink>(eh) ||
            m_registry->any_of<AntlionGrubComponent>(eh)) {
            return true;
        }
        if (n.goal_kind == NpcGoalKind::ScriptedSequence && n.goal_entity != entt::null &&
            m_registry->valid(n.goal_entity)) {
            if (const auto* ss = m_registry->try_get<ScriptedSequenceComponent>(n.goal_entity);
                ss && ss->disable_npc_collisions) {
                return true;
            }
        }
        return false;
    };

    // Gather active ground NPC positions for fast local separation steering.
    auto& ground_npcs = m_scratch_ground_npcs;
    ground_npcs.clear();

    auto collect_view = m_registry->view<const ecs::LocalTransform, const ecs::Visibility, const NpcComponent>();
    for (auto [h, lt, vis, npc] : collect_view.each()) {
        if (vis.alive && !npc.is_template && npc.hull == NpcHullKind::Ground && !npc_disables_collision(h, npc)) {
            ground_npcs.push_back(ActiveNpcPos{ h, lt.origin, npc.separation_radius, npc.collision_radius, 1.0f });
        }
    }

    auto& to_despawn = m_scratch_despawn;
    to_despawn.clear();

    auto view =
        m_registry
            ->view<const ecs::EntityId, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility, NpcComponent>();
    for (auto [h, id, lt, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.is_template) continue;
        if (m_registry->any_of<BirdComponent>(h)) continue; // Driven by run_bird_system()

        auto* ac = m_registry->try_get<AnimComponent>(h);

        if (auto* grub = m_registry->try_get<AntlionGrubComponent>(h)) {
            if (!ac) continue;
            // The grub's idle and awake clips are all non-looping. Keep control
            // of completion here so the generic animation fallback cannot reset them.
            ac->hold_animation = true;
            if (grub->awake >= 0 && m_sim_time < grub->agitated_until) {
                if (ac->seq != grub->awake || ac->finished)
                    start_sequence_on_entity(h, *ac, grub->awake, true, id.value);
            } else if (ac->finished || ac->seq == grub->awake) {
                const int32_t idle = grub->idles[grub->next_idle];
                grub->next_idle = (grub->next_idle + 1) % grub->idles.size();
                start_sequence_on_entity(h, *ac, idle >= 0 ? idle : npc.idle_seq, true, id.value);
            }
            continue;
        }

        // Ballistic jump / free-fall (e.g. npc_antlion JumpAtTarget across or off cliffs)
        if (npc.jumping || npc.falling) {
            // Integrate to the exact target time before testing for ground.
            const float dt = npc.jumping ? std::min(fdt, npc.jump_duration - npc.jump_elapsed) : fdt;
            npc.jump_elapsed += dt;
            const float vz = std::max(npc.jump_velocity.z - npc.jump_gravity * dt, -1600.0f);
            lt.origin += npc.jump_velocity * dt;
            lt.origin.z += 0.5f * (vz - npc.jump_velocity.z) * dt;
            npc.jump_velocity.z = vz;

            const float horiz_speed = std::hypot(npc.jump_velocity.x, npc.jump_velocity.y);
            if (horiz_speed > 4.0f) {
                const float target_yaw = glm::degrees(std::atan2(npc.jump_velocity.y, npc.jump_velocity.x));
                lt.angles.y = math::move_yaw_toward(lt.angles.y, target_yaw, 360.0f * fdt);
                lt.local_quat = qangle_to_quat(lt.angles);
            }

            if (ac && npc.jump_glide_seq >= 0 && !npc.jump_glide_started && (npc.jump_start_seq < 0 || ac->finished)) {
                npc.jump_glide_started = true;
                start_sequence_on_entity(h, *ac, npc.jump_glide_seq, true, id.value);
                ac->hold_animation = true;
                ac->playback_rate = 1.0f;
            }

            bool landed = false;
            if (npc.jumping && npc.jump_elapsed >= npc.jump_duration) {
                if (!m_collision_bvh.empty()) {
                    if (auto hit = m_collision_bvh.trace_ground(lt.origin, 48.0f, 128.0f)) {
                        lt.origin.z = hit->z;
                        landed = true;
                    } else {
                        npc.jumping = false;
                        npc.falling = true;
                    }
                } else {
                    landed = true;
                }
            } else if (npc.falling) {
                if (!m_collision_bvh.empty() && npc.jump_velocity.z <= 0.0f) {
                    const float step_down = std::max(64.0f, -npc.jump_velocity.z * fdt + 32.0f);
                    if (auto hit = m_collision_bvh.trace_ground(lt.origin, 24.0f, step_down);
                        hit && lt.origin.z <= hit->z + 8.0f) {
                        lt.origin.z = hit->z;
                        landed = true;
                    }
                }
                if (!landed && lt.origin.z < npc.jump_kill_z) {
                    to_despawn.push_back(h);
                    continue;
                }
            }

            if (landed) {
                npc.jumping = false;
                npc.falling = false;
                npc.jump_glide_started = false;
                npc.jump_velocity = glm::vec3(0.0f);
                npc.velocity = glm::vec3(0.0f);
                npc.grounded_once = true;
                npc.ambient_state = AmbientFsmState::Idle;
                npc.ambient_timer = m_sim_time + 2.5;
                if (ac) {
                    ac->hold_animation = false;
                    if (npc.jump_stop_seq >= 0) {
                        start_sequence_on_entity(h, *ac, npc.jump_stop_seq, true, id.value);
                        ac->playback_rate = 1.0f;
                    } else if (npc.idle_seq >= 0) {
                        start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                        ac->playback_rate = 1.0f;
                    }
                }
            }

            if (!m_registry->any_of<ecs::ParentLink>(h)) {
                wt.pos = lt.origin;
                wt.angles = lt.angles;
                wt.rot = qangle_to_quat(lt.angles);
            }
            continue;
        }

        // Kick off initial path_corner / path_track patrol if configured via entity "target" keyvalue
        if (npc.goal_kind == NpcGoalKind::None && !npc.initial_path_target.empty()) {
            const entt::entity pc_h = find_first_handle_by_target(npc.initial_path_target);
            if (pc_h != entt::null && m_registry->valid(pc_h)) {
                if (m_registry->try_get<PathCornerComponent>(pc_h)) {
                    const auto& pc_wt = m_registry->get<ecs::WorldTransform>(pc_h);
                    npc.goal_kind = NpcGoalKind::PathCorner;
                    npc.goal_entity = pc_h;
                    npc.heli_use_path_track = false;
                    assign_npc_move_goal(h, pc_wt.pos, npc.running, false, 0.0f);
                } else if (npc.is_helicopter && m_registry->try_get<PathTrackComponent>(pc_h)) {
                    start_helicopter_track(h, pc_h, false);
                }
            }
            npc.initial_path_target.clear();
        }

        // Advance path_corner / path_track chain upon arrival
        if (npc.goal_kind == NpcGoalKind::PathCorner && !npc.has_move_goal && m_sim_time >= npc.wait_until) {
            if (npc.goal_entity != entt::null && m_registry->valid(npc.goal_entity)) {
                if (npc.heli_use_path_track) {
                    advance_helicopter_track(h, npc, id);
                } else {
                    const auto* pc = m_registry->try_get<PathCornerComponent>(npc.goal_entity);
                    if (auto* pc_io = m_registry->try_get<EntityIoComponent>(npc.goal_entity)) {
                        const uint32_t pc_id = m_registry->get<ecs::EntityId>(npc.goal_entity).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, pc_id, pc_io->outputs, "OnPass");
                    }
                    if (pc && !pc->next_target.empty()) {
                        const entt::entity next_pc = find_first_handle_by_target(pc->next_target);
                        if (next_pc != entt::null && m_registry->valid(next_pc)) {
                            npc.goal_entity = next_pc;
                            if (pc->speed > 1.0f) npc.walk_speed = pc->speed;
                            const auto& next_wt = m_registry->get<ecs::WorldTransform>(next_pc);
                            assign_npc_move_goal(h, next_wt.pos, npc.running, false, 0.0f);
                        } else {
                            npc.goal_kind = NpcGoalKind::None;
                            npc.goal_entity = entt::null;
                            npc.ambient_timer = std::max(npc.ambient_timer, m_sim_time + 2.0);
                        }
                    } else {
                        npc.goal_kind = NpcGoalKind::None;
                        npc.goal_entity = entt::null;
                        npc.ambient_timer = std::max(npc.ambient_timer, m_sim_time + 2.0);
                    }
                }
            }
        }

        auto finish_move_goal = [&](NpcComponent& n) {
            n.has_move_goal = false;
            n.velocity = glm::vec3(0.0f);
            if (n.goal_kind == NpcGoalKind::PathCorner && n.goal_entity != entt::null &&
                m_registry->valid(n.goal_entity)) {
                if (const auto* pc = m_registry->try_get<PathCornerComponent>(n.goal_entity); pc && pc->wait > 0.0f) {
                    n.wait_until = m_sim_time + pc->wait;
                }
            } else if (n.goal_kind == NpcGoalKind::ScriptedSchedule) {
                n.goal_kind = NpcGoalKind::None;
                n.goal_entity = entt::null;
            }
        };

        if (npc.has_move_goal && npc.waypoint_idx < npc.waypoints.size()) {
            const glm::vec3 target = npc.waypoints[npc.waypoint_idx];
            glm::vec3 delta = target - lt.origin;
            const float dist = (npc.hull == NpcHullKind::Air) ? glm::length(delta) : std::hypot(delta.x, delta.y);
            const float arrive_radius = npc.is_helicopter ? 128.0f : ((npc.hull == NpcHullKind::Air) ? 28.0f : 18.0f);

            if (dist <= arrive_radius) {
                npc.waypoint_idx += 1u;
                npc.stuck_timer = 0.0f;
                npc.last_progress_pos = lt.origin;
                if (npc.waypoint_idx >= npc.waypoints.size()) {
                    if (npc.is_helicopter && npc.heli_use_path_track) {
                        // Advance immediately to next path_track without zeroing velocity on intermediate corners.
                        advance_helicopter_track(h, npc, id);
                    } else {
                        finish_move_goal(npc);
                    }
                }
            } else {
                const float desired_speed = npc.running ? npc.run_speed : npc.walk_speed;
                glm::vec3 dir =
                    (npc.hull == NpcHullKind::Air) ? (delta / dist) : glm::vec3(delta.x / dist, delta.y / dist, 0.0f);

                glm::vec3 desired_vel = dir * desired_speed;

                // Local separation steering for ground NPCs (radial repulsion + right-hand sidestep)
                if (npc.hull == NpcHullKind::Ground && !npc_disables_collision(h, npc)) {
                    glm::vec3 sep(0.0f);
                    for (const ActiveNpcPos& other : ground_npcs) {
                        if (other.handle == h) continue;
                        const glm::vec3 diff = lt.origin - other.pos;
                        if (std::abs(diff.z) > 64.0f) continue;
                        const float d2 = diff.x * diff.x + diff.y * diff.y;
                        const float min_sep = npc.separation_radius + other.radius;
                        if (d2 < min_sep * min_sep) {
                            float nx = 0.0f;
                            float ny = 0.0f;
                            float d = 0.0f;
                            if (d2 > 1e-4f) {
                                d = std::sqrt(d2);
                                nx = diff.x / d;
                                ny = diff.y / d;
                            } else {
                                // Deterministic perpendicular tie-breaker for coincident positions
                                const float sign = (entt::to_integral(h) < entt::to_integral(other.handle)) ? 1.0f : -1.0f;
                                nx = dir.y * sign;
                                ny = -dir.x * sign;
                            }
                            const float strength = (min_sep - d) / min_sep;
                            const float radial = strength * (1.0f + strength) * desired_speed;
                            sep.x += nx * radial;
                            sep.y += ny * radial;

                            // Right-hand lateral sidestep when walking directly toward another NPC
                            const float approach = -(dir.x * nx + dir.y * ny);
                            if (approach > 0.25f) {
                                const float side = approach * strength * desired_speed * 0.9f;
                                sep.x += ny * side;
                                sep.y += -nx * side;
                            }
                        }
                    }
                    const float sep_len = std::hypot(sep.x, sep.y);
                    const float max_sep = desired_speed * 1.4f;
                    if (sep_len > max_sep && sep_len > 1e-4f) {
                        sep.x *= (max_sep / sep_len);
                        sep.y *= (max_sep / sep_len);
                    }
                    desired_vel.x += sep.x;
                    desired_vel.y += sep.y;
                    const float total_len = std::hypot(desired_vel.x, desired_vel.y);
                    if (total_len > desired_speed * 1.15f) {
                        desired_vel.x *= (desired_speed * 1.15f / total_len);
                        desired_vel.y *= (desired_speed * 1.15f / total_len);
                    }
                }

                // Smooth velocity blend to avoid sudden direction snaps
                const float vel_blend = npc.is_helicopter ? 2.8f : 8.0f;
                npc.velocity = glm::mix(npc.velocity, desired_vel, std::clamp(fdt * vel_blend, 0.0f, 1.0f));
                const glm::vec3 prev_origin = lt.origin;
                lt.origin += npc.velocity * fdt;

                // Grounding raycast against world brush/displacement BVH
                bool cliff_blocked = false;
                if (npc.hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
                    if (auto hit = m_collision_bvh.trace_ground(lt.origin, 32.0f, 128.0f)) {
                        lt.origin.z = hit->z;
                        npc.grounded_once = true;
                    } else if (npc.grounded_once) {
                        // Prevent ground NPCs from walking horizontally off cliffs into midair.
                        cliff_blocked = true;
                        lt.origin = prev_origin;
                        npc.velocity = glm::vec3(0.0f);
                        npc.has_move_goal = false;
                        npc.waypoints.clear();
                        if (npc.goal_kind == NpcGoalKind::PathCorner ||
                            npc.goal_kind == NpcGoalKind::ScriptedSchedule ||
                            npc.goal_kind == NpcGoalKind::Ambient) {
                            npc.goal_kind = NpcGoalKind::None;
                            npc.goal_entity = entt::null;
                            npc.ambient_state = AmbientFsmState::Idle;
                            npc.ambient_timer = m_sim_time + 2.0;
                        }
                        if (ac && npc.idle_seq >= 0 && ac->seq != npc.idle_seq) {
                            start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                            ac->playback_rate = 1.0f;
                        }
                    }
                }

                if (!cliff_blocked) {
                    // Smooth yaw rotation toward velocity
                    const float horiz_speed = std::hypot(npc.velocity.x, npc.velocity.y);
                    if (horiz_speed > 4.0f) {
                        const float target_yaw = glm::degrees(std::atan2(npc.velocity.y, npc.velocity.x));
                        const float prev_yaw = lt.angles.y;
                        const float max_yaw_rate = npc.is_helicopter ? 140.0f : 240.0f;
                        lt.angles.y = math::move_yaw_toward(lt.angles.y, target_yaw, max_yaw_rate * fdt);
                        if (npc.is_helicopter) {
                            const float yaw_delta = math::wrap_angle_deg(target_yaw - prev_yaw);
                            const float target_roll = std::clamp(-yaw_delta * 0.65f, -28.0f, 28.0f);
                            const float target_pitch = std::clamp(horiz_speed / 850.0f * 14.0f, 0.0f, 16.0f);
                            npc.heli_bank_roll =
                                glm::mix(npc.heli_bank_roll, target_roll, std::clamp(fdt * 3.5f, 0.0f, 1.0f));
                            npc.heli_pitch =
                                glm::mix(npc.heli_pitch, target_pitch, std::clamp(fdt * 3.5f, 0.0f, 1.0f));
                            lt.angles.x = npc.heli_pitch;
                            lt.angles.z = npc.heli_bank_roll;
                        }
                        lt.local_quat = qangle_to_quat(lt.angles);
                    } else if (npc.is_helicopter) {
                        const float damp = std::clamp(fdt * 3.5f, 0.0f, 1.0f);
                        npc.heli_bank_roll = glm::mix(npc.heli_bank_roll, 0.0f, damp);
                        npc.heli_pitch = glm::mix(npc.heli_pitch, 0.0f, damp);
                        lt.angles.x = npc.heli_pitch;
                        lt.angles.z = npc.heli_bank_roll;
                        lt.local_quat = qangle_to_quat(lt.angles);
                    }

                    // Drive walk/run sequence with speed-matched playback_rate (prevents foot sliding)
                    if (ac) {
                        if (npc.is_helicopter) {
                            // Keep helicopter idle/rotor sequence spinning at native speed
                            if (npc.idle_seq >= 0 && ac->seq != npc.idle_seq) {
                                start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                            }
                            ac->playback_rate = 1.0f;
                        } else {
                            const int32_t move_seq = npc.running ? npc.run_seq : npc.walk_seq;
                            if (move_seq >= 0 && ac->seq != move_seq) {
                                start_sequence_on_entity(h, *ac, move_seq, false, id.value);
                            }
                            const float actual_step_dist =
                                (npc.hull == NpcHullKind::Air)
                                    ? glm::distance(lt.origin, prev_origin)
                                    : std::hypot(lt.origin.x - prev_origin.x, lt.origin.y - prev_origin.y);
                            const float actual_speed = actual_step_dist / fdt;
                            const float ref_speed =
                                std::max(1.0f, npc.running ? npc.run_ref_speed : npc.walk_ref_speed);
                            ac->playback_rate = std::clamp(actual_speed / ref_speed, 0.45f, 1.75f);
                        }
                    }

                    // Stuck detection: guarantee no NPC stays stuck > 10 s (3D distance for Air NPCs)
                    const float prog_dist =
                        (npc.hull == NpcHullKind::Air)
                            ? glm::distance(lt.origin, npc.last_progress_pos)
                            : std::hypot(lt.origin.x - npc.last_progress_pos.x, lt.origin.y - npc.last_progress_pos.y);
                    if (prog_dist >= 10.0f) {
                        npc.last_progress_pos = lt.origin;
                        npc.stuck_timer = 0.0f;
                    } else {
                        npc.stuck_timer += fdt;
                        if (npc.stuck_timer >= 4.0f) {
                            // Advance past blocked waypoint or finish move goal
                            npc.stuck_timer = 0.0f;
                            npc.last_progress_pos = lt.origin;
                            npc.waypoint_idx += 1u;
                            if (npc.waypoint_idx >= npc.waypoints.size()) {
                                finish_move_goal(npc);
                            }
                        }
                    }
                }
            }
        } else {
            npc.velocity = glm::vec3(0.0f);
            if (npc.is_helicopter) {
                const float damp = std::clamp(fdt * 3.5f, 0.0f, 1.0f);
                npc.heli_bank_roll = glm::mix(npc.heli_bank_roll, 0.0f, damp);
                npc.heli_pitch = glm::mix(npc.heli_pitch, 0.0f, damp);
                lt.angles.x = npc.heli_pitch;
                lt.angles.z = npc.heli_bank_roll;
                lt.local_quat = qangle_to_quat(lt.angles);
            }
            const bool skip_ground_snap = m_registry->any_of<ecs::ParentLink>(h) ||
                                          (npc.goal_kind == NpcGoalKind::ScriptedSequence && npc.script_phase >= 2u);
            if (!skip_ground_snap && !npc.grounded_once && npc.hull == NpcHullKind::Ground &&
                !m_collision_bvh.empty()) {
                if (auto hit = m_collision_bvh.trace_ground(lt.origin, 28.0f, 128.0f)) {
                    lt.origin.z = hit->z;
                    npc.grounded_once = true;
                }
            }
            if (npc.align_goal_yaw) {
                lt.angles.y = math::move_yaw_toward(lt.angles.y, npc.goal_yaw, 240.0f * fdt);
                lt.local_quat = qangle_to_quat(lt.angles);
                if (std::abs(math::wrap_angle_deg(npc.goal_yaw - lt.angles.y)) < 1.0f) {
                    npc.align_goal_yaw = false;
                }
            }
            if (ac && !npc.busy_active && npc.goal_kind != NpcGoalKind::ScriptedSequence) {
                const bool landing = ac->seq == npc.jump_stop_seq && !ac->finished;
                if (!landing && npc.idle_seq >= 0 && ac->seq != npc.idle_seq) {
                    start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                }
                ac->playback_rate = 1.0f;
            }
        }

        // Sync world transform directly (NPCs are root entities unless parented)
        if (!m_registry->any_of<ecs::ParentLink>(h)) {
            wt.pos = lt.origin;
            wt.angles = lt.angles;
            wt.rot = qangle_to_quat(lt.angles);
        }
    }

    // Hard pairwise XY collision depenetration for ground NPCs so bodies never clip through each other.
    ground_npcs.clear();
    for (auto [h, id, lt, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.is_template || npc.hull != NpcHullKind::Ground) continue;
        if (m_registry->any_of<BirdComponent>(h) || npc_disables_collision(h, npc)) continue;
        const bool immovable = npc.is_stationary || npc.sleeping ||
                               (npc.goal_kind == NpcGoalKind::ScriptedSequence && npc.script_phase >= 2u);
        const float inv_mass = immovable ? 0.0f : (npc.has_move_goal ? 1.0f : 0.25f);
        ground_npcs.push_back(ActiveNpcPos{ h, lt.origin, npc.separation_radius, npc.collision_radius, inv_mass });
    }

    if (ground_npcs.size() >= 2u) {
        auto try_depenetrate = [&](ActiveNpcPos& entry, float dx, float dy) -> bool {
            if (entry.inv_mass <= 0.0f) return false;
            const float len = std::hypot(dx, dy);
            if (len <= 1e-5f) return true;
            glm::vec3 cand(entry.pos.x + dx, entry.pos.y + dy, entry.pos.z);
            const auto& npc = m_registry->get<NpcComponent>(entry.handle);
            if (!m_collision_bvh.empty()) {
                const glm::vec3 chest_start(entry.pos.x, entry.pos.y, entry.pos.z + 36.0f);
                const glm::vec3 chest_end(cand.x + (dx / len) * 8.0f, cand.y + (dy / len) * 8.0f, entry.pos.z + 36.0f);
                if (m_collision_bvh.intersects_segment(chest_start, chest_end)) {
                    return false;
                }
                if (auto hit = m_collision_bvh.trace_ground(cand, 32.0f, 128.0f)) {
                    cand.z = hit->z;
                } else if (npc.grounded_once) {
                    return false;
                }
            }
            entry.pos = cand;
            return true;
        };

        bool any_pushed = false;
        for (int iter = 0; iter < 2; ++iter) {
            bool iter_pushed = false;
            for (size_t i = 0; i < ground_npcs.size(); ++i) {
                for (size_t j = i + 1u; j < ground_npcs.size(); ++j) {
                    ActiveNpcPos& a = ground_npcs[i];
                    ActiveNpcPos& b = ground_npcs[j];
                    const float inv_sum = a.inv_mass + b.inv_mass;
                    if (inv_sum <= 0.0f) continue;
                    if (std::abs(a.pos.z - b.pos.z) > 64.0f) continue;

                    const float dx = a.pos.x - b.pos.x;
                    const float dy = a.pos.y - b.pos.y;
                    const float d2 = dx * dx + dy * dy;
                    const float min_dist = a.collision_radius + b.collision_radius;
                    if (d2 >= min_dist * min_dist) continue;

                    float nx = 1.0f;
                    float ny = 0.0f;
                    float d = 0.0f;
                    if (d2 > 1e-6f) {
                        d = std::sqrt(d2);
                        nx = dx / d;
                        ny = dy / d;
                    } else {
                        const uint32_t seed =
                            static_cast<uint32_t>(entt::to_integral(a.handle) * 2654435761u ^
                                                  entt::to_integral(b.handle) * 2246822519u);
                        const float ang = static_cast<float>(seed & 1023u) * (6.2831853f / 1024.0f);
                        nx = std::cos(ang);
                        ny = std::sin(ang);
                    }

                    const float overlap = min_dist - d;
                    const float share_a = overlap * (a.inv_mass / inv_sum);
                    const float share_b = overlap * (b.inv_mass / inv_sum);
                    const bool moved_a = (share_a > 0.0f) ? try_depenetrate(a, nx * share_a, ny * share_a) : false;
                    const bool moved_b = (share_b > 0.0f) ? try_depenetrate(b, -nx * share_b, -ny * share_b) : false;
                    if (!moved_a && share_a > 0.0f && b.inv_mass > 0.0f) {
                        try_depenetrate(b, -nx * share_a, -ny * share_a);
                    } else if (!moved_b && share_b > 0.0f && a.inv_mass > 0.0f) {
                        try_depenetrate(a, nx * share_b, ny * share_b);
                    }
                    iter_pushed = true;
                    any_pushed = true;
                }
            }
            if (!iter_pushed) break;
        }

        if (any_pushed) {
            for (const ActiveNpcPos& entry : ground_npcs) {
                if (entry.inv_mass <= 0.0f) continue;
                auto& lt = m_registry->get<ecs::LocalTransform>(entry.handle);
                auto& wt = m_registry->get<ecs::WorldTransform>(entry.handle);
                lt.origin = entry.pos;
                wt.pos = entry.pos;
            }
        }
    }

    for (entt::entity dh : to_despawn) {
        kill_entity(dh);
    }
}

void SimWorld::run_ambient_fsm_system() {
    auto view = m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, NpcComponent>();
    for (auto [h, id, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.is_template || npc.is_stationary || npc.is_helicopter || npc.sleeping) continue;
        if (npc.jumping || npc.falling) continue;
        if (m_registry->any_of<BirdComponent>(h)) continue;

        // Scripted goals (ScriptedSequence, ScriptedSchedule, ActBusy, ActBusyLeave, PathCorner, FlyAway)
        // always take priority over the Ambient FSM.
        if (npc.goal_kind != NpcGoalKind::None && npc.goal_kind != NpcGoalKind::Ambient) {
            npc.ambient_state = AmbientFsmState::Idle;
            continue;
        }
        if (!npc.initial_path_target.empty()) continue;

        // Respect short backoff timers (e.g. ai_goal_actbusy saturation backoff).
        if (npc.goal_kind == NpcGoalKind::None && m_sim_time < npc.wait_until) continue;

        switch (npc.ambient_state) {
        case AmbientFsmState::Idle:
            if (m_sim_time >= npc.ambient_timer) {
                npc.ambient_state = AmbientFsmState::ReserveHintNode;
            }
            break;

        case AmbientFsmState::ReserveHintNode: {
            // 1. Prefer available info_node_hint within search range (excluding exit nodes hinttype == 903)
            constexpr float k_ambient_search_sq = 1536.0f * 1536.0f;
            auto& matching_hints = m_scratch_matching_hints;
            matching_hints.clear();
            const bool want_air = (npc.hull == NpcHullKind::Air);

            auto hint_view =
                m_registry->view<const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
            for (auto [hh, h_wt, h_vis, hint] : hint_view.each()) {
                if (!h_vis.alive || hint.disabled || hint.reserved_by != entt::null) continue;
                if (hint.is_air != want_air) continue;
                if (hint.hint_type == 903) continue; // Exit point reserved for ActBusyLeave
                if (!npc.hint_group.empty()) {
                    if (!util::equals_ignore_case(hint.group, npc.hint_group)) continue;
                } else if (!hint.group.empty()) {
                    continue;
                }
                const glm::vec3 d = h_wt.pos - wt.pos;
                const float d2 = glm::dot(d, d);
                if (d2 > k_ambient_search_sq || d2 < 24.0f * 24.0f) continue;
                matching_hints.push_back(hh);
            }

            bool assigned = false;
            if (!matching_hints.empty()) {
                const entt::entity chosen = matching_hints[next_random() % matching_hints.size()];
                auto& hint = m_registry->get<HintNodeComponent>(chosen);
                const auto& hint_wt = m_registry->get<ecs::WorldTransform>(chosen);
                glm::vec3 target_pos = hint_wt.pos;
                if (npc.hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
                    if (auto hit = m_collision_bvh.trace_ground(target_pos, 32.0f, 128.0f)) {
                        target_pos.z = hit->z;
                    }
                }
                if (assign_npc_move_goal(h, target_pos, false, true, hint_wt.angles.y)) {
                    hint.reserved_by = h;
                    npc.reserved_hint = chosen;
                    npc.goal_kind = NpcGoalKind::Ambient;
                    npc.goal_entity = entt::null;
                    npc.busy_active = false;
                    npc.ambient_state = AmbientFsmState::MoveTo;
                    assigned = true;
                }
            }

            // 2. Fallback: wander to a nearby reachable .ain node if no unreserved hint is available
            if (!assigned && !m_nav_graph.empty()) {
                const formats::AinNodeType req_type =
                    want_air ? formats::AinNodeType::Air : formats::AinNodeType::Ground;
                const formats::AinHull ain_hull = want_air ? formats::AinHull::TinyCentered : formats::AinHull::Human;
                const uint8_t move_mask = want_air ? formats::k_ain_move_fly : formats::k_ain_move_ground;
                const int32_t start_node = m_nav_graph.find_nearest_node(wt.pos, req_type, 768.0f);
                if (start_node >= 0) {
                    const float max_wander_dist = want_air ? 2600.0f : 768.0f;
                    const float max_wander_d2 = max_wander_dist * max_wander_dist;
                    m_scratch_nav_nodes.clear();
                    const size_t n_count = m_nav_graph.node_count();
                    for (size_t i = 0; i < n_count; ++i) {
                        const int32_t idx = static_cast<int32_t>(i);
                        if (idx == start_node) continue;
                        const auto& nd = m_nav_graph.node(idx);
                        if (nd.type != req_type) continue;
                        const glm::vec3 d = nd.origin - wt.pos;
                        const float d2 = glm::dot(d, d);
                        if (d2 >= 128.0f * 128.0f && d2 <= max_wander_d2) {
                            m_scratch_nav_nodes.push_back(idx);
                        }
                    }
                    if (!m_scratch_nav_nodes.empty()) {
                        const int32_t dest_node = m_scratch_nav_nodes[next_random() % m_scratch_nav_nodes.size()];
                        npc.waypoints.clear();
                        if (m_nav_graph.find_path_nodes(start_node, dest_node, ain_hull, move_mask, npc.waypoints) &&
                            !npc.waypoints.empty()) {
                            npc.waypoint_idx = 0u;
                            npc.has_move_goal = true;
                            npc.move_goal = npc.waypoints.back();
                            npc.running = false;
                            npc.align_goal_yaw = false;
                            npc.stuck_timer = 0.0f;
                            npc.last_progress_pos = wt.pos;
                            npc.goal_kind = NpcGoalKind::Ambient;
                            npc.goal_entity = entt::null;
                            npc.busy_active = false;
                            npc.ambient_state = AmbientFsmState::MoveTo;
                            assigned = true;
                        }
                    }
                }
            }

            if (!assigned) {
                npc.ambient_state = AmbientFsmState::Idle;
                npc.ambient_timer = m_sim_time + 3.0 + 3.0 * (static_cast<double>(next_random()) / 4294967296.0);
            }
            break;
        }

        case AmbientFsmState::MoveTo:
            if (!npc.has_move_goal) {
                npc.ambient_state = AmbientFsmState::PerformHint;
                const bool has_hint = (npc.reserved_hint != entt::null && m_registry->valid(npc.reserved_hint));
                const double dur = has_hint ? (5.0 + 5.0 * (static_cast<double>(next_random()) / 4294967296.0))
                                            : (2.5 + 3.5 * (static_cast<double>(next_random()) / 4294967296.0));
                npc.ambient_timer = m_sim_time + dur;
                npc.busy_active = has_hint;

                if (has_hint) {
                    const auto& hint = m_registry->get<HintNodeComponent>(npc.reserved_hint);
                    if (auto* ac = m_registry->try_get<AnimComponent>(h)) {
                        const int32_t busy_seq =
                            find_sequence_for_activity_or_name(ac->skeleton_index, hint.hint_activity, npc.idle_seq);
                        if (busy_seq >= 0) {
                            start_sequence_on_entity(h, *ac, busy_seq, true, id.value);
                            ac->playback_rate = 1.0f;
                        }
                    }
                    if (auto* hint_io = m_registry->try_get<EntityIoComponent>(npc.reserved_hint)) {
                        const uint32_t hint_id = m_registry->get<ecs::EntityId>(npc.reserved_hint).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStartedUsing");
                    }
                }
            }
            break;

        case AmbientFsmState::PerformHint:
            if (m_sim_time >= npc.ambient_timer) {
                if (npc.reserved_hint != entt::null && m_registry->valid(npc.reserved_hint)) {
                    if (auto* hint_io = m_registry->try_get<EntityIoComponent>(npc.reserved_hint)) {
                        const uint32_t hint_id = m_registry->get<ecs::EntityId>(npc.reserved_hint).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStoppedUsing");
                    }
                }
                release_npc_hint(h);
                npc.busy_active = false;
                npc.goal_kind = NpcGoalKind::None;
                npc.goal_entity = entt::null;
                npc.ambient_state = AmbientFsmState::Idle;
                npc.ambient_timer = m_sim_time + 2.0 + 3.0 * (static_cast<double>(next_random()) / 4294967296.0);
            }
            break;

        case AmbientFsmState::InvestigateSound:
            if (!npc.has_move_goal && m_sim_time >= npc.ambient_timer) {
                npc.goal_kind = NpcGoalKind::None;
                npc.goal_entity = entt::null;
                npc.ambient_state = AmbientFsmState::Idle;
                npc.ambient_timer = m_sim_time + 1.5 + 2.5 * (static_cast<double>(next_random()) / 4294967296.0);
            }
            break;
        }
    }
}

bool SimWorld::trigger_bird_fly_away(entt::entity npc_handle, std::string_view target_name,
                                     const glm::vec3* away_from) {
    if (npc_handle == entt::null || !m_registry->valid(npc_handle)) return false;
    auto* npc = m_registry->try_get<NpcComponent>(npc_handle);
    auto* bc = m_registry->try_get<BirdComponent>(npc_handle);
    const auto* vis = m_registry->try_get<ecs::Visibility>(npc_handle);
    const auto* lt = m_registry->try_get<ecs::LocalTransform>(npc_handle);
    if (!npc || !bc || !vis || !vis->alive || npc->is_template || !lt) return false;

    emit_bird_vocal(npc_handle, nullptr);

    release_npc_hint(npc_handle);
    npc->goal_kind = NpcGoalKind::FlyAway;
    npc->goal_entity = entt::null;
    npc->waypoints.clear();
    npc->waypoint_idx = 0u;
    npc->has_move_goal = true;
    bc->flight_path_corner = entt::null;
    bc->scripted_fly_away = false;

    glm::vec3 escape_dir(1.0f, 0.0f, 0.0f);

    // 1. Optional target entity (path_corner chain or info_target / hint)
    if (!target_name.empty()) {
        const entt::entity tgt = find_first_handle_by_target(target_name);
        if (tgt != entt::null && m_registry->valid(tgt)) {
            const auto& tgt_wt = m_registry->get<ecs::WorldTransform>(tgt);
            npc->waypoints.push_back(tgt_wt.pos);
            if (m_registry->any_of<PathCornerComponent>(tgt)) {
                bc->flight_path_corner = tgt;
                bc->scripted_fly_away = true;
            }
            const glm::vec3 d = tgt_wt.pos - lt->origin;
            const float hlen = std::hypot(d.x, d.y);
            if (hlen > 1e-3f) escape_dir = glm::vec3(d.x / hlen, d.y / hlen, 0.0f);
        }
    }

    // 2. Unscripted / empty-parameter FlyAway: climb away from stimulus (or random heading) & circle back
    if (npc->waypoints.empty()) {
        if (away_from != nullptr) {
            const glm::vec3 d = lt->origin - *away_from;
            const float hlen = std::hypot(d.x, d.y);
            if (hlen > 1e-3f) {
                escape_dir = glm::vec3(d.x / hlen, d.y / hlen, 0.0f);
            } else {
                const float a = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
                escape_dir = glm::vec3(std::cos(a), std::sin(a), 0.0f);
            }
        } else {
            const float a = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
            escape_dir = glm::vec3(std::cos(a), std::sin(a), 0.0f);
        }
        const glm::vec3 side(-escape_dir.y, escape_dir.x, 0.0f);
        const float turn_sign = ((next_random() & 1u) != 0u) ? 1.0f : -1.0f;

        // Check if an info_node_air_hint exists nearby to guide scenic flight
        glm::vec3 air_anchor = lt->origin + escape_dir * 320.0f + side * (turn_sign * 180.0f) + glm::vec3(0, 0, 210);
        auto hint_view = m_registry->view<const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
        float best_d2 = 1536.0f * 1536.0f;
        for (auto [hh, h_wt, h_vis, hint] : hint_view.each()) {
            if (!h_vis.alive || hint.disabled || !hint.is_air) continue;
            const glm::vec3 diff = h_wt.pos - lt->origin;
            const float d2 = glm::dot(diff, diff);
            if (d2 > 140.0f * 140.0f && d2 < best_d2) {
                best_d2 = d2;
                air_anchor = h_wt.pos;
            }
        }

        npc->waypoints.push_back(lt->origin + escape_dir * 160.0f + glm::vec3(0.0f, 0.0f, 130.0f));
        npc->waypoints.push_back(air_anchor);
        npc->waypoints.push_back(bc->home_pos + side * (-turn_sign * 140.0f) + glm::vec3(0.0f, 0.0f, 120.0f));
        npc->waypoints.push_back(bc->home_pos + glm::vec3(0.0f, 0.0f, 40.0f));
    }

    const uint32_t bird_id = m_registry->get<ecs::EntityId>(npc_handle).value;
    auto* ac = m_registry->try_get<AnimComponent>(npc_handle);

    if (bc->state == BirdState::Flying) {
        // Already airborne: steer immediately onto the new flight path
        if (ac && bc->fly_seq >= 0 && ac->seq != bc->fly_seq) {
            start_sequence_on_entity(npc_handle, *ac, bc->fly_seq, false, bird_id);
        }
        bc->soaring = false;
        bc->next_flap_toggle_time = m_sim_time + 2.0;
        return true;
    }

    bc->state = BirdState::Takeoff;
    bc->takeoff_target = lt->origin + escape_dir * 42.0f + glm::vec3(0.0f, 0.0f, 56.0f);
    bc->fly_velocity = escape_dir * (bc->cruise_speed * 0.45f) + glm::vec3(0.0f, 0.0f, 70.0f);
    bc->state_end_time = m_sim_time + 0.65;
    bc->soaring = false;
    bc->next_flap_toggle_time = m_sim_time + 2.2;
    if (ac) {
        const int32_t seq = (bc->takeoff_seq >= 0) ? bc->takeoff_seq : bc->fly_seq;
        if (seq >= 0) {
            start_sequence_on_entity(npc_handle, *ac, seq, true, bird_id);
            ac->playback_rate = 1.25f;
        }
    }
    return true;
}

void SimWorld::run_bird_system(float fdt) {
    if (fdt <= 0.0f) return;

    auto view = m_registry->view<const ecs::EntityId, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility,
                                NpcComponent, BirdComponent>();
    for (auto [h, id, lt, wt, vis, npc, bc] : view.each()) {
        if (!vis.alive || npc.is_template) continue;
        auto* ac = m_registry->try_get<AnimComponent>(h);

        switch (bc.state) {
        case BirdState::IdleOnGround: {
            // Smoothly level pitch & roll on the ground
            bc.current_pitch_deg = glm::mix(bc.current_pitch_deg, 0.0f, std::clamp(fdt * 8.0f, 0.0f, 1.0f));
            bc.current_bank_deg = glm::mix(bc.current_bank_deg, 0.0f, std::clamp(fdt * 8.0f, 0.0f, 1.0f));
            lt.angles.x = bc.current_pitch_deg;
            lt.angles.z = bc.current_bank_deg;
            if (npc.align_goal_yaw) {
                lt.angles.y = math::move_yaw_toward(lt.angles.y, npc.goal_yaw, 180.0f * fdt);
                if (std::abs(math::wrap_angle_deg(npc.goal_yaw - lt.angles.y)) < 1.0f) {
                    npc.align_goal_yaw = false;
                }
            }
            lt.local_quat = qangle_to_quat(lt.angles);

            if (m_sim_time >= bc.state_end_time) {
                const uint32_t roll = next_random() % 100u;
                if (roll < 12u) {
                    // Occasional ambient takeoff & scenic circle flight
                    trigger_bird_fly_away(h, {}, nullptr);
                } else if (roll < 48u && ac && bc.eat_seq >= 0) {
                    start_sequence_on_entity(h, *ac, bc.eat_seq, true, id.value);
                    ac->playback_rate = 1.0f;
                    bc.state_end_time = m_sim_time + 2.5 + 2.5 * (static_cast<double>(next_random()) / 4294967296.0);
                } else if (roll < 68u && ac && bc.hop_seq >= 0) {
                    start_sequence_on_entity(h, *ac, bc.hop_seq, true, id.value);
                    ac->playback_rate = 1.0f;
                    npc.goal_yaw =
                        math::wrap_angle_deg(lt.angles.y + ((static_cast<float>(next_random() % 91u)) - 45.0f));
                    npc.align_goal_yaw = true;
                    bc.state_end_time = m_sim_time + 1.1 + 0.8 * (static_cast<double>(next_random()) / 4294967296.0);
                } else {
                    if (ac && npc.idle_seq >= 0 && ac->seq != npc.idle_seq) {
                        start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                        ac->playback_rate = 1.0f;
                    }
                    npc.goal_yaw =
                        math::wrap_angle_deg(lt.angles.y + ((static_cast<float>(next_random() % 121u)) - 60.0f));
                    npc.align_goal_yaw = true;
                    bc.state_end_time = m_sim_time + 2.5 + 3.5 * (static_cast<double>(next_random()) / 4294967296.0);
                }
            }
            // Periodic ambient bird idle vocalization (pigeon coos, crow caws, seagull calls)
            if (npc.next_ambient_sound_time <= 0.0) {
                const double r = static_cast<double>(next_random()) / 4294967296.0;
                npc.next_ambient_sound_time = m_sim_time + 1.5 + 3.5 * r;
            } else if (m_sim_time >= npc.next_ambient_sound_time) {
                std::string_view idle_snd = "NPC_Crow.Idle";
                if (const auto* names = m_registry->try_get<ecs::NameTag>(h)) {
                    if (util::equals_ignore_case(names->class_name, "npc_pigeon")) {
                        idle_snd = "NPC_Pigeon.Idle";
                    } else if (util::equals_ignore_case(names->class_name, "npc_seagull")) {
                        idle_snd = "NPC_Seagull.Idle";
                    }
                }
                SimSoundEvent b_ev{};
                b_ev.entity_id = id.value;
                b_ev.category = AudioCategory::NpcSfx;
                b_ev.pos = wt.pos;
                b_ev.volume = 0.7f;
                b_ev.pitch = 95.0f + static_cast<float>(next_random() % 11u);
                b_ev.soundlevel_db = 70.0f;
                const size_t sn = std::min(idle_snd.size(), b_ev.sound_name.size() - 1u);
                std::memcpy(b_ev.sound_name.data(), idle_snd.data(), sn);
                b_ev.sound_name[sn] = '\0';
                (void)emit_sound_event(b_ev);
                const double r = static_cast<double>(next_random()) / 4294967296.0;
                npc.next_ambient_sound_time = m_sim_time + 4.5 + 6.5 * r;
            }
            break;
        }

        case BirdState::Takeoff: {
            const glm::vec3 to_tgt = bc.takeoff_target - lt.origin;
            const float dist = glm::length(to_tgt);
            const glm::vec3 dir = (dist > 1e-3f) ? (to_tgt / dist) : glm::vec3(0.0f, 0.0f, 1.0f);
            const glm::vec3 desired_vel = dir * (bc.cruise_speed * 0.65f);
            bc.fly_velocity = glm::mix(bc.fly_velocity, desired_vel, std::clamp(fdt * 5.0f, 0.0f, 1.0f));
            lt.origin += bc.fly_velocity * fdt;

            const float hspeed = std::hypot(bc.fly_velocity.x, bc.fly_velocity.y);
            if (hspeed > 4.0f) {
                const float tgt_yaw = glm::degrees(std::atan2(bc.fly_velocity.y, bc.fly_velocity.x));
                lt.angles.y = math::move_yaw_toward(lt.angles.y, tgt_yaw, 260.0f * fdt);
            }
            bc.current_pitch_deg = glm::mix(bc.current_pitch_deg, -20.0f, std::clamp(fdt * 6.0f, 0.0f, 1.0f));
            bc.current_bank_deg = glm::mix(bc.current_bank_deg, 0.0f, std::clamp(fdt * 6.0f, 0.0f, 1.0f));
            lt.angles.x = bc.current_pitch_deg;
            lt.angles.z = bc.current_bank_deg;
            lt.local_quat = qangle_to_quat(lt.angles);

            if (m_sim_time >= bc.state_end_time || dist < 18.0f) {
                bc.state = BirdState::Flying;
                bc.soaring = false;
                bc.next_flap_toggle_time = m_sim_time + 1.8 + 1.5 * (static_cast<double>(next_random()) / 4294967296.0);
                if (ac && bc.fly_seq >= 0) {
                    start_sequence_on_entity(h, *ac, bc.fly_seq, true, id.value);
                    ac->playback_rate = 1.0f;
                }
            }
            break;
        }

        case BirdState::Flying: {
            if (npc.waypoint_idx >= npc.waypoints.size()) {
                // Finished current waypoint list: decide whether to land at home, return home, or soar in a loop.
                const bool home_has_ground =
                    !m_collision_bvh.empty() && m_collision_bvh.trace_ground(bc.home_pos, 32.0f, 96.0f).has_value();
                const float home_hdist = std::hypot(bc.home_pos.x - lt.origin.x, bc.home_pos.y - lt.origin.y);
                if (home_has_ground && home_hdist < 220.0f) {
                    bc.state = BirdState::Landing;
                    bc.state_end_time = m_sim_time + 2.5;
                    if (ac && bc.land_seq >= 0) {
                        start_sequence_on_entity(h, *ac, bc.land_seq, true, id.value);
                        ac->playback_rate = 1.0f;
                    }
                    break;
                }
                npc.waypoints.clear();
                npc.waypoint_idx = 0u;
                bc.scripted_fly_away = false;
                if (home_has_ground) {
                    // Return gently toward grounded home perch
                    npc.waypoints.push_back(bc.home_pos + glm::vec3(0.0f, 0.0f, 80.0f));
                } else {
                    // Aerial seabird with no ground perch below home_pos: soar in a wide scenic loop around home
                    constexpr float k_soar_r = 340.0f;
                    const float z0 = bc.home_pos.z + 60.0f;
                    npc.waypoints.push_back(bc.home_pos + glm::vec3(k_soar_r, 0.0f, 60.0f));
                    npc.waypoints.push_back(bc.home_pos + glm::vec3(0.0f, k_soar_r, 110.0f));
                    npc.waypoints.push_back(bc.home_pos + glm::vec3(-k_soar_r, 0.0f, 70.0f));
                    npc.waypoints.push_back(glm::vec3(bc.home_pos.x, bc.home_pos.y - k_soar_r, z0));
                }
            }

            const glm::vec3 target = npc.waypoints[npc.waypoint_idx];
            const glm::vec3 delta = target - lt.origin;
            const float dist = glm::length(delta);
            const float arrive_r = 42.0f;

            if (dist <= arrive_r) {
                // Advance path_corner chain in-place (bounded O(1) memory even for cyclic path_corner loops)
                if (bc.flight_path_corner != entt::null && m_registry->valid(bc.flight_path_corner)) {
                    const entt::entity cur_pc = bc.flight_path_corner;
                    if (auto* pc_io = m_registry->try_get<EntityIoComponent>(cur_pc)) {
                        const uint32_t pc_id = m_registry->get<ecs::EntityId>(cur_pc).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, pc_id, pc_io->outputs, "OnPass");
                    }
                    const auto* pc = m_registry->try_get<PathCornerComponent>(cur_pc);
                    if (pc && !pc->next_target.empty()) {
                        const entt::entity next_pc = find_first_handle_by_target(pc->next_target);
                        if (next_pc != entt::null && m_registry->valid(next_pc)) {
                            bc.flight_path_corner = next_pc;
                            if (pc->speed > 20.0f) bc.cruise_speed = pc->speed;
                            npc.waypoints.resize(1u);
                            npc.waypoints[0] = m_registry->get<ecs::WorldTransform>(next_pc).pos;
                            npc.waypoint_idx = 0u;
                            break;
                        }
                    }
                    bc.flight_path_corner = entt::null;
                }
                npc.waypoint_idx += 1u;
            } else {
                const glm::vec3 dir = delta / dist;
                const glm::vec3 desired_vel = dir * bc.cruise_speed;
                bc.fly_velocity = glm::mix(bc.fly_velocity, desired_vel, std::clamp(fdt * 3.5f, 0.0f, 1.0f));
                lt.origin += bc.fly_velocity * fdt;

                const float hspeed = std::hypot(bc.fly_velocity.x, bc.fly_velocity.y);
                float yaw_delta = 0.0f;
                if (hspeed > 4.0f) {
                    const float prev_yaw = lt.angles.y;
                    const float tgt_yaw = glm::degrees(std::atan2(bc.fly_velocity.y, bc.fly_velocity.x));
                    lt.angles.y = math::move_yaw_toward(lt.angles.y, tgt_yaw, 180.0f * fdt);
                    yaw_delta = math::wrap_angle_deg(lt.angles.y - prev_yaw) / fdt;
                }
                const float tgt_pitch =
                    std::clamp(glm::degrees(std::atan2(-bc.fly_velocity.z, std::max(1.0f, hspeed))), -30.0f, 30.0f);
                const float tgt_bank = std::clamp(-yaw_delta * 0.28f, -35.0f, 35.0f);
                bc.current_pitch_deg = glm::mix(bc.current_pitch_deg, tgt_pitch, std::clamp(fdt * 5.0f, 0.0f, 1.0f));
                bc.current_bank_deg = glm::mix(bc.current_bank_deg, tgt_bank, std::clamp(fdt * 5.0f, 0.0f, 1.0f));
                lt.angles.x = bc.current_pitch_deg;
                lt.angles.z = bc.current_bank_deg;
                lt.local_quat = qangle_to_quat(lt.angles);

                // Reset temporary startled flap boost once the burst window expires.
                if (ac && ac->playback_rate > 1.0f && m_sim_time >= bc.next_flap_toggle_time) {
                    ac->playback_rate = 1.0f;
                }

                // Alternate naturally between flapping (Fly) and gliding (Soar)
                if (ac && bc.fly_seq >= 0 && bc.soar_seq >= 0 && m_sim_time >= bc.next_flap_toggle_time) {
                    bc.soaring = (!bc.soaring && bc.fly_velocity.z <= 15.0f);
                    const int32_t want_seq = bc.soaring ? bc.soar_seq : bc.fly_seq;
                    if (ac->seq != want_seq) {
                        start_sequence_on_entity(h, *ac, want_seq, false, id.value);
                    }
                    ac->playback_rate = 1.0f;
                    bc.next_flap_toggle_time = m_sim_time + (bc.soaring ? 1.5 : 2.0) +
                                               1.5 * (static_cast<double>(next_random()) / 4294967296.0);
                }
            }
            break;
        }

        case BirdState::Landing: {
            glm::vec3 land_pos = bc.home_pos;
            if (!m_collision_bvh.empty()) {
                if (auto hit = m_collision_bvh.trace_ground(land_pos, 32.0f, 128.0f)) {
                    land_pos.z = hit->z;
                }
            }
            const glm::vec3 delta = land_pos - lt.origin;
            const float dist = glm::length(delta);
            if (dist <= 10.0f || m_sim_time >= bc.state_end_time) {
                lt.origin = land_pos;
                bc.fly_velocity = glm::vec3(0.0f);
                bc.current_pitch_deg = 0.0f;
                bc.current_bank_deg = 0.0f;
                lt.angles.x = 0.0f;
                lt.angles.z = 0.0f;
                lt.local_quat = qangle_to_quat(lt.angles);
                bc.state = BirdState::IdleOnGround;
                bc.state_end_time = m_sim_time + 3.0 + 4.0 * (static_cast<double>(next_random()) / 4294967296.0);
                npc.goal_kind = NpcGoalKind::None;
                npc.has_move_goal = false;
                npc.waypoints.clear();
                if (ac && npc.idle_seq >= 0) {
                    start_sequence_on_entity(h, *ac, npc.idle_seq, true, id.value);
                    ac->playback_rate = 1.0f;
                }
            } else {
                const glm::vec3 step_vel = (delta / dist) * std::min(bc.cruise_speed * 0.55f, dist / fdt);
                lt.origin += step_vel * fdt;
                const float hspeed = std::hypot(step_vel.x, step_vel.y);
                if (hspeed > 4.0f) {
                    const float tgt_yaw = glm::degrees(std::atan2(step_vel.y, step_vel.x));
                    lt.angles.y = math::move_yaw_toward(lt.angles.y, tgt_yaw, 180.0f * fdt);
                }
                bc.current_pitch_deg = glm::mix(bc.current_pitch_deg, 10.0f, std::clamp(fdt * 6.0f, 0.0f, 1.0f));
                bc.current_bank_deg = glm::mix(bc.current_bank_deg, 0.0f, std::clamp(fdt * 6.0f, 0.0f, 1.0f));
                lt.angles.x = bc.current_pitch_deg;
                lt.angles.z = bc.current_bank_deg;
                lt.local_quat = qangle_to_quat(lt.angles);
            }
            break;
        }
        }

        if (!m_registry->any_of<ecs::ParentLink>(h)) {
            wt.pos = lt.origin;
            wt.angles = lt.angles;
            wt.rot = qangle_to_quat(lt.angles);
        }
    }
}

void SimWorld::set_cursor_look(const CursorLookInput& cursor) noexcept {
    m_cursor_input = cursor;
    update_cursor_world_target();
}

void SimWorld::set_camera_override(bool active, const glm::vec3& origin, const glm::vec3& angles,
                                   float fov43) noexcept {
    m_has_camera_override = active;
    m_camera_override_origin = origin;
    m_camera_override_angles = angles;
    m_camera_override_fov43 = (fov43 > 1.0f && fov43 < 170.0f) ? fov43 : 75.0f;
    update_cursor_world_target();
}

void SimWorld::set_interaction_options(bool enable_head_tracking, bool enable_click_stimulus) noexcept {
    m_enable_head_tracking = enable_head_tracking;
    m_enable_click_stimulus = enable_click_stimulus;
    if (!m_enable_head_tracking) {
        m_cursor_world_valid = false;
    } else {
        update_cursor_world_target();
    }
}

bool SimWorld::compute_screen_ray(float norm_x, float norm_y, float aspect, glm::vec3& out_origin,
                                  glm::vec3& out_dir) const noexcept {
    glm::vec3 cam_origin{};
    glm::vec3 cam_angles{};
    float cam_fov43 = 75.0f;
    if (m_has_camera_override) {
        cam_origin = m_camera_override_origin;
        cam_angles = m_camera_override_angles;
        cam_fov43 = m_camera_override_fov43;
    } else if (m_camera.active) {
        cam_origin = m_camera.curr_origin;
        cam_angles = m_camera.curr_angles;
        cam_fov43 = m_camera.curr_fov43;
    } else {
        return false;
    }

    const float u = std::clamp(norm_x, 0.0f, 1.0f);
    const float v = std::clamp(norm_y, 0.0f, 1.0f);
    const float safe_aspect = (std::isfinite(aspect) && aspect > 0.1f) ? aspect : (16.0f / 9.0f);

    const auto basis = math::qangle_to_basis(cam_angles);
    const float v_fov = math::source_fov43_to_vertical_rad(cam_fov43);
    const float tan_half_v = std::tan(0.5f * v_fov);
    const float tan_half_h = tan_half_v * safe_aspect;

    // Source RH Z-up: right = -basis.left, up = +basis.up. Screen (0,0) = top-left.
    const float ndc_x = 2.0f * u - 1.0f;
    const float ndc_y = 1.0f - 2.0f * v;
    const glm::vec3 raw_dir = basis.forward + (-basis.left) * (ndc_x * tan_half_h) + basis.up * (ndc_y * tan_half_v);
    const float dir_len = glm::length(raw_dir);
    if (dir_len <= 1e-6f) return false;

    out_origin = cam_origin;
    out_dir = raw_dir / dir_len;
    return true;
}

bool SimWorld::unproject_screen_point(float norm_x, float norm_y, float aspect, glm::vec3& out_world_pos,
                                      float fallback_distance) const noexcept {
    glm::vec3 ray_origin{};
    glm::vec3 ray_dir{};
    if (!compute_screen_ray(norm_x, norm_y, aspect, ray_origin, ray_dir)) {
        return false;
    }

    if (!m_collision_bvh.empty()) {
        if (auto hit = m_collision_bvh.trace_segment(ray_origin, ray_origin + ray_dir * 8192.0f)) {
            out_world_pos = hit->point;
            return true;
        }
    }

    out_world_pos = ray_origin + ray_dir * std::max(64.0f, fallback_distance);
    return true;
}

void SimWorld::update_cursor_world_target() noexcept {
    if (!m_enable_head_tracking || !m_cursor_input.active) {
        m_cursor_world_valid = false;
        return;
    }
    if (!compute_screen_ray(m_cursor_input.norm_pos.x, m_cursor_input.norm_pos.y, m_cursor_input.viewport_aspect,
                            m_cursor_ray_origin, m_cursor_ray_dir)) {
        m_cursor_world_valid = false;
        return;
    }
    if (!m_collision_bvh.empty()) {
        if (auto hit =
                m_collision_bvh.trace_segment(m_cursor_ray_origin, m_cursor_ray_origin + m_cursor_ray_dir * 8192.0f)) {
            m_cursor_world_target = hit->point;
            m_cursor_world_valid = true;
            return;
        }
    }
    m_cursor_world_target = m_cursor_ray_origin + m_cursor_ray_dir * 768.0f;
    m_cursor_world_valid = true;
}

void SimWorld::run_head_tracking_system(float fdt) {
    if (fdt <= 0.0f) return;

    const float blend = 1.0f - std::exp(-7.0f * fdt);

    auto view = m_registry->view<const ecs::WorldTransform, const ecs::Visibility, NpcComponent, AnimComponent>();
    for (auto [h, wt, vis, npc, ac] : view.each()) {
        if (!vis.alive || npc.is_template || ac.skeleton_index >= m_skeletons.size()) continue;

        const bool has_head_pp = (npc.head_yaw_param >= 0 || npc.head_pitch_param >= 0);
        const bool has_aim_pp = (npc.aim_yaw_param >= 0 || npc.aim_pitch_param >= 0);
        if (!has_head_pp && !has_aim_pp) continue;

        // Expire temporary SoundStimulus look override
        if (npc.has_look_override && m_sim_time >= npc.look_override_until) {
            npc.has_look_override = false;
        }

        float target_yaw_deg = 0.0f;
        float target_pitch_deg = 0.0f;

        bool have_target = false;
        glm::vec3 target_world{ 0.0f };
        if (npc.has_look_override) {
            target_world = npc.look_override_pos;
            have_target = true;
        } else if (m_enable_head_tracking && m_cursor_world_valid) {
            target_world = m_cursor_world_target;
            have_target = true;
        }

        if (have_target) {
            const glm::vec3 eye_pos = wt.pos + glm::vec3(0.0f, 0.0f, npc.is_stationary ? 0.0f : 64.0f);
            glm::vec3 to_target = target_world - eye_pos;
            float dist_sq = glm::dot(to_target, to_target);
            if (dist_sq > 16.0f * 16.0f && dist_sq < 2560.0f * 2560.0f) {
                // Transform into NPC local space (+X forward, +Y left, +Z up)
                const glm::quat inv_rot = glm::conjugate(wt.rot);
                glm::vec3 local_dir = inv_rot * to_target;
                float rel_yaw = glm::degrees(std::atan2(local_dir.y, local_dir.x));

                // When tracking the desktop cursor (not a 3D click stimulus), if the cursor ray hits geometry
                // behind an NPC who is facing the camera, sample the cursor ray in front of the NPC so they
                // naturally follow the user's mouse cursor on the glass.
                if (!npc.has_look_override && std::abs(rel_yaw) > 105.0f) {
                    const float cam_dist = glm::distance(eye_pos, m_cursor_ray_origin);
                    if (cam_dist > 32.0f && cam_dist < 2560.0f) {
                        const glm::vec3 ray_front_pt =
                            m_cursor_ray_origin + m_cursor_ray_dir * std::min(cam_dist * 0.55f, 220.0f);
                        const glm::vec3 front_to_target = ray_front_pt - eye_pos;
                        if (glm::dot(front_to_target, front_to_target) > 16.0f * 16.0f) {
                            local_dir = inv_rot * front_to_target;
                            rel_yaw = glm::degrees(std::atan2(local_dir.y, local_dir.x));
                        }
                    }
                }

                // Only track targets within a natural forward viewing cone (+/-105 deg)
                if (std::abs(rel_yaw) <= 105.0f) {
                    const float horiz = std::hypot(local_dir.x, local_dir.y);
                    const float rel_pitch = glm::degrees(std::atan2(-local_dir.z, std::max(1.0f, horiz)));
                    target_yaw_deg = std::clamp(rel_yaw, -65.0f, 65.0f);
                    target_pitch_deg = std::clamp(rel_pitch, -35.0f, 25.0f);
                }
            }
        }

        if (!have_target && std::abs(npc.head_yaw_cur) <= 1e-3f && std::abs(npc.head_pitch_cur) <= 1e-3f) {
            if (npc.head_yaw_cur != 0.0f || npc.head_pitch_cur != 0.0f) {
                npc.head_yaw_cur = 0.0f;
                npc.head_pitch_cur = 0.0f;
            } else {
                continue; // Preserve manual SetPoseParameter I/O when head tracking is inactive & settled
            }
        }

        npc.head_yaw_cur = glm::mix(npc.head_yaw_cur, target_yaw_deg, blend);
        npc.head_pitch_cur = glm::mix(npc.head_pitch_cur, target_pitch_deg, blend);

        const auto& skel = m_skeletons[ac.skeleton_index];
        auto set_pp = [&](int8_t idx, float value) {
            if (idx < 0) return;
            const size_t u = static_cast<size_t>(idx);
            if (u >= ac.pose_param_count || u >= skel.pose_params.size()) return;
            const float lo = std::min(skel.pose_params[u].start, skel.pose_params[u].end);
            const float hi = std::max(skel.pose_params[u].start, skel.pose_params[u].end);
            ac.pose_params[u] = std::clamp(value, lo, hi);
        };

        if (has_head_pp) {
            set_pp(npc.head_yaw_param, npc.head_yaw_cur * 0.72f);
            set_pp(npc.spine_yaw_param, npc.head_yaw_cur * 0.18f);
            set_pp(npc.body_yaw_param, npc.head_yaw_cur * 0.10f);
            set_pp(npc.head_pitch_param, npc.head_pitch_cur);
        } else if (has_aim_pp) {
            set_pp(npc.aim_yaw_param, npc.head_yaw_cur * 0.85f);
            set_pp(npc.aim_pitch_param, npc.head_pitch_cur * 0.85f);
        }
    }
}

void SimWorld::emit_sound_stimulus(const SoundStimulus& stimulus) {
    if (!m_enable_click_stimulus) return;
    const float radius = std::clamp(stimulus.radius, 32.0f, 4096.0f);
    const float radius_sq = radius * radius;
    m_sound_stimulus_count += 1u;
    uint32_t bird_vocal_burst = 0u;

    auto view = m_registry->view<const ecs::WorldTransform, const ecs::Visibility, NpcComponent>();
    for (auto [h, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.is_template) continue;

        const glm::vec3 diff = stimulus.world_pos - wt.pos;
        const float dist_sq = glm::dot(diff, diff);
        if (dist_sq > radius_sq) continue;

        // 1. Birds startle and fly away from the click sound
        if (auto* bc = m_registry->try_get<BirdComponent>(h)) {
            if (bc->state == BirdState::IdleOnGround || bc->state == BirdState::Landing) {
                emit_bird_vocal(h, &bird_vocal_burst);
                // Suppress redundant vocal inside trigger_bird_fly_away when burst cap reached
                const double saved_vocal = bc->last_vocal_time;
                bc->last_vocal_time = m_sim_time;
                trigger_bird_fly_away(h, {}, &stimulus.world_pos);
                if (saved_vocal != m_sim_time && bird_vocal_burst >= 3u) {
                    bc->last_vocal_time = saved_vocal;
                }
            }
            continue;
        }

        // 2. All nearby NPCs (including stationary cameras) immediately look toward the sound
        npc.has_look_override = true;
        npc.look_override_pos = stimulus.world_pos;
        npc.look_override_until = m_sim_time + 3.5;

        // 3. Non-scripted ground NPCs turn toward / briefly investigate the sound
        if (!npc.is_stationary && npc.hull == NpcHullKind::Ground &&
            (npc.goal_kind == NpcGoalKind::None || npc.goal_kind == NpcGoalKind::Ambient)) {
            release_npc_hint(h);
            npc.busy_active = false;
            npc.goal_kind = NpcGoalKind::Ambient;
            npc.goal_entity = entt::null;
            npc.ambient_state = AmbientFsmState::InvestigateSound;
            npc.ambient_timer = m_sim_time + 3.0;

            const float hdist = std::hypot(diff.x, diff.y);
            const float look_yaw = (hdist > 1e-3f) ? glm::degrees(std::atan2(diff.y, diff.x)) : wt.angles.y;

            if (hdist > 96.0f && hdist < 480.0f) {
                // Walk partway toward the sound (stop ~72 units short so NPC doesn't stand on top of it)
                const glm::vec2 dir_xy(diff.x / hdist, diff.y / hdist);
                glm::vec3 inv_pos(stimulus.world_pos.x - dir_xy.x * 72.0f, stimulus.world_pos.y - dir_xy.y * 72.0f,
                                  wt.pos.z);
                if (!m_collision_bvh.empty()) {
                    if (auto hit = m_collision_bvh.trace_ground(inv_pos, 48.0f, 160.0f)) {
                        inv_pos.z = hit->z;
                    }
                }
                if (!assign_npc_move_goal(h, inv_pos, false, true, look_yaw)) {
                    npc.has_move_goal = false;
                    npc.align_goal_yaw = true;
                    npc.goal_yaw = look_yaw;
                }
            } else {
                npc.has_move_goal = false;
                npc.waypoints.clear();
                npc.align_goal_yaw = true;
                npc.goal_yaw = look_yaw;
            }
        }
    }
}

bool SimWorld::handle_screen_click(float norm_x, float norm_y, float aspect) {
    if (!m_enable_click_stimulus) return false;

    glm::vec3 ray_origin{};
    glm::vec3 ray_dir{};
    if (!compute_screen_ray(norm_x, norm_y, aspect, ray_origin, ray_dir)) {
        return false;
    }

    constexpr float k_max_click_ray_dist = 16384.0f;
    float max_bird_dist = k_max_click_ray_dist;
    glm::vec3 world_pos = ray_origin + ray_dir * 640.0f;
    if (!m_collision_bvh.empty()) {
        if (auto hit = m_collision_bvh.trace_segment(ray_origin, ray_origin + ray_dir * k_max_click_ray_dist)) {
            world_pos = hit->point;
            max_bird_dist = hit->t * k_max_click_ray_dist;
        }
    }

    // 1. Direct ray-vs-bird proximity test so clicking perched/distant/sky or already-flying birds works
    //    regardless of camera distance (many HL2 background birds sit 1,000-8,000 u from the camera).
    uint32_t direct_bird_hits = 0u;
    auto bird_view = m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility,
                                     NpcComponent, BirdComponent>();
    for (auto [h, id, wt, vis, npc, bc] : bird_view.each()) {
        if (!vis.alive || npc.is_template) continue;

        const glm::vec3 bird_center = wt.pos + glm::vec3(0.0f, 0.0f, 8.0f);
        const glm::vec3 to_bird = bird_center - ray_origin;
        const float proj_t = glm::dot(to_bird, ray_dir);
        if (proj_t <= 0.0f || proj_t > k_max_click_ray_dist) continue;
        // Skip birds clearly occluded behind solid world geometry (with small tolerance for ledge perches).
        if (proj_t > max_bird_dist + 32.0f) continue;

        const glm::vec3 closest_pt = ray_origin + ray_dir * proj_t;
        const glm::vec3 ray_to_bird = bird_center - closest_pt;
        const float perp_dist = glm::length(ray_to_bird);
        // ~2.0 deg half-angle cone (min 32 u) gives a consistent clickable target across distances.
        const float hit_radius = std::max(32.0f, proj_t * 0.035f);
        if (perp_dist > hit_radius) continue;

        direct_bird_hits += 1u;
        if (bc.state == BirdState::IdleOnGround || bc.state == BirdState::Landing) {
            trigger_bird_fly_away(h, {}, &closest_pt);
        } else {
            // Already airborne (Takeoff or Flying): apply an immediate startled evade burst away from the
            // click ray without destroying scripted path_corner loops.
            glm::vec3 away_xy(ray_to_bird.x, ray_to_bird.y, 0.0f);
            const float hlen = std::hypot(away_xy.x, away_xy.y);
            if (hlen > 1e-3f) {
                away_xy /= hlen;
            } else {
                const float a = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
                away_xy = glm::vec3(std::cos(a), std::sin(a), 0.0f);
            }
            bc.fly_velocity += away_xy * (bc.cruise_speed * 1.25f) + glm::vec3(0.0f, 0.0f, 110.0f);
            bc.soaring = false;
            bc.next_flap_toggle_time = m_sim_time + 2.0;
            if (auto* ac = m_registry->try_get<AnimComponent>(h)) {
                if (bc.fly_seq >= 0 && ac->seq != bc.fly_seq) {
                    start_sequence_on_entity(h, *ac, bc.fly_seq, false, id.value);
                }
                ac->playback_rate = 1.6f;
            }
        }
    }

    if (direct_bird_hits > 0u) {
        log::debug("Screen click ({:.3f}, {:.3f}) directly startled {} bird(s)", norm_x, norm_y, direct_bird_hits);
    }

    // 2. Classic 3D SoundStimulus for nearby grounded birds & humanoids around the world hit point.
    emit_sound_stimulus(SoundStimulus{ world_pos, 768.0f, 1.0f });
    return true;
}

} // namespace slw::sim
