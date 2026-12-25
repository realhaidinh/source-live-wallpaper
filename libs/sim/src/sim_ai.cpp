#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/sim/sim_world.hpp"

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

    // Immediately ground all alive non-template ground NPCs so frame 0 has no floor clipping.
    if (!m_collision_bvh.empty()) {
        auto view = m_registry.view<NpcComponent, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility>();
        for (auto [h, npc, lt, wt, vis] : view.each()) {
            if (!vis.alive || npc.is_template || npc.hull != NpcHullKind::Ground) continue;
            if (auto hit = m_collision_bvh.trace_ground(lt.origin, 32.0f, 128.0f)) {
                lt.origin.z = hit->z;
                wt.pos.z = hit->z;
                wt.prev_pos.z = hit->z;
                npc.grounded_once = true;
            }
        }
    }
}

uint32_t SimWorld::active_npc_count() const noexcept {
    uint32_t count = 0;
    auto view = m_registry.view<const NpcComponent, const ecs::Visibility>();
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
    (void)handle;
    if (ac.skeleton_index >= m_skeletons.size()) return;
    const auto& seqs = m_skeletons[ac.skeleton_index].sequences;
    if (seqs.empty()) return;

    auto pick_first = [&](std::initializer_list<std::string_view> names) -> int32_t {
        for (std::string_view name : names) {
            for (size_t i = 0; i < seqs.size(); ++i) {
                if (util::equals_ignore_case(seqs[i].name, name)) return static_cast<int32_t>(i);
            }
        }
        return -1;
    };

    if (npc.hull == NpcHullKind::Air) {
        npc.idle_seq = pick_first({ "idle", "Idle01", "Fly01", "fly", "hover", "idle01" });
        npc.walk_seq = pick_first({ "Fly01", "fly", "idle", "Idle01", "hover" });
        npc.run_seq = pick_first({ "Fly01", "fly", "idle", "Idle01", "hover" });
    } else {
        npc.idle_seq = pick_first({ "idle_subtle", "batonidle1", "Idle01", "idle01", "idle1", "Idle1", "idle" });
        npc.walk_seq =
            pick_first({ "walk_all_Moderate", "walk_all", "Walk_all", "walk_all_holdbaton", "WalkN", "walk", "Walk" });
        npc.run_seq = pick_first({ "run_all", "Run_all", "run_all_holdbaton", "RunN", "run", "Run" });
    }

    if (npc.idle_seq < 0) npc.idle_seq = ac.default_seq;
    if (npc.walk_seq < 0) npc.walk_seq = npc.idle_seq;
    if (npc.run_seq < 0) npc.run_seq = npc.walk_seq;
}

void SimWorld::release_npc_hint(entt::entity npc_handle) {
    auto* npc = m_registry.try_get<NpcComponent>(npc_handle);
    if (!npc || npc->reserved_hint == entt::null) return;
    if (m_registry.valid(npc->reserved_hint)) {
        if (auto* hint = m_registry.try_get<HintNodeComponent>(npc->reserved_hint)) {
            if (hint->reserved_by == npc_handle) {
                hint->reserved_by = entt::null;
            }
        }
    }
    npc->reserved_hint = entt::null;
    npc->busy_active = false;
}

void SimWorld::despawn_npc(entt::entity npc_handle) {
    if (npc_handle == entt::null || !m_registry.valid(npc_handle)) return;
    release_npc_hint(npc_handle);

    auto* vis = m_registry.try_get<ecs::Visibility>(npc_handle);
    if (vis) {
        vis->alive = false;
        vis->enabled = false;
        vis->visible = false;
    }

    bool is_runtime_clone = false;
    if (auto* npc = m_registry.try_get<NpcComponent>(npc_handle)) {
        is_runtime_clone = (npc->template_entity_id != UINT32_MAX);
        if (npc->owner_maker != entt::null && m_registry.valid(npc->owner_maker)) {
            if (auto* maker = m_registry.try_get<NpcMakerComponent>(npc->owner_maker)) {
                maker->live_children = std::max(0, maker->live_children - 1);
                if (maker->all_spawned_fired && maker->live_children == 0) {
                    const auto* maker_vis = m_registry.try_get<ecs::Visibility>(npc->owner_maker);
                    if (maker_vis && maker_vis->alive) {
                        if (auto* maker_io = m_registry.try_get<EntityIoComponent>(npc->owner_maker)) {
                            const uint32_t maker_id = m_registry.get<ecs::EntityId>(npc->owner_maker).value;
                            const uint32_t npc_id = m_registry.get<ecs::EntityId>(npc_handle).value;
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
        if (const auto* id = m_registry.try_get<ecs::EntityId>(npc_handle)) {
            m_entity_handles.erase(id->value);
        }
        if (const auto* tag = m_registry.try_get<ecs::NameTag>(npc_handle); tag && !tag->target_name.empty()) {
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
        m_registry.destroy(npc_handle);
    }
}

bool SimWorld::assign_npc_move_goal(entt::entity npc_handle, const glm::vec3& goal_pos, bool run, bool align_yaw,
                                    float yaw_deg) {
    auto* npc = m_registry.try_get<NpcComponent>(npc_handle);
    const auto* wt = m_registry.try_get<ecs::WorldTransform>(npc_handle);
    if (!npc || !wt) return false;

    const formats::AinHull hull =
        (npc->hull == NpcHullKind::Air) ? formats::AinHull::TinyCentered : formats::AinHull::Human;
    const uint8_t move_mask = (npc->hull == NpcHullKind::Air) ? formats::k_ain_move_fly : formats::k_ain_move_ground;

    npc->waypoints.clear();
    if (!m_nav_graph.find_path(wt->pos, goal_pos, hull, move_mask, npc->waypoints, true)) {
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

entt::entity SimWorld::spawn_npc_from_maker(entt::entity maker_handle, bool forced, uint32_t activator_id) {
    (void)activator_id;
    if (maker_handle == entt::null || !m_registry.valid(maker_handle)) return entt::null;
    auto* maker = m_registry.try_get<NpcMakerComponent>(maker_handle);
    const auto* maker_vis = m_registry.try_get<ecs::Visibility>(maker_handle);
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
                if (!m_registry.valid(cand)) continue;
                const auto* c_npc = m_registry.try_get<NpcComponent>(cand);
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
    if (tpl_handle == entt::null || !m_registry.valid(tpl_handle)) return entt::null;
    const auto* tpl_npc = m_registry.try_get<NpcComponent>(tpl_handle);
    if (!tpl_npc) return entt::null;

    // Choose spawn origin & angles (prefer info_npc_spawn_destination if DestinationGroup is set)
    const auto& maker_wt = m_registry.get<ecs::WorldTransform>(maker_handle);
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
                if (!m_registry.valid(dh)) continue;
                const auto* d_vis = m_registry.try_get<ecs::Visibility>(dh);
                const auto* dest = m_registry.try_get<SpawnDestinationComponent>(dh);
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
            const auto& d_wt = m_registry.get<ecs::WorldTransform>(chosen);
            auto& dest = m_registry.get<SpawnDestinationComponent>(chosen);
            spawn_pos = d_wt.pos;
            spawn_angles = d_wt.angles;
            dest.next_available_time = m_sim_time + std::max(0.0f, dest.reuse_delay);
        } else if (earliest_dest != entt::null) {
            if (!forced) {
                // Defer periodic spawn until a destination comes off cooldown rather than spawning at logic origin.
                maker->next_spawn_time = std::max(m_sim_time + 0.5, earliest_avail);
                return entt::null;
            }
            const auto& d_wt = m_registry.get<ecs::WorldTransform>(earliest_dest);
            auto& dest = m_registry.get<SpawnDestinationComponent>(earliest_dest);
            spawn_pos = d_wt.pos;
            spawn_angles = d_wt.angles;
            dest.next_available_time = m_sim_time + std::max(0.0f, dest.reuse_delay);
        }
    } else if (maker->radius > 1.0f) {
        const float angle = (static_cast<float>(next_random()) / 4294967296.0f) * 6.2831853f;
        const float dist = std::sqrt(static_cast<float>(next_random()) / 4294967296.0f) * maker->radius;
        spawn_pos.x += std::cos(angle) * dist;
        spawn_pos.y += std::sin(angle) * dist;
    }

    // Ground the spawn point on solid world geometry
    if (tpl_npc->hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
        if (auto hit = m_collision_bvh.trace_ground(spawn_pos, 48.0f, 192.0f)) {
            spawn_pos.z = hit->z;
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
        if (m_entity_handles.find(new_ext_id) == m_entity_handles.end()) {
            found_free_id = true;
            break;
        }
    }
    if (!found_free_id) {
        return entt::null;
    }
    const uint32_t tpl_ext_id = m_registry.get<ecs::EntityId>(tpl_handle).value;
    const auto tpl_tag = m_registry.get<ecs::NameTag>(tpl_handle);
    const auto tpl_vis = m_registry.get<ecs::Visibility>(tpl_handle);
    const auto tpl_npc_copy = *tpl_npc;
    EntityIoComponent tpl_io_copy{};
    if (const auto* tpl_io = m_registry.try_get<EntityIoComponent>(tpl_handle)) {
        tpl_io_copy = *tpl_io;
    }

    const glm::quat spawn_rot = qangle_to_quat(spawn_angles);
    const entt::entity h = m_registry.create();
    m_registry.emplace<ecs::EntityId>(h, new_ext_id);
    m_registry.emplace<ecs::NameTag>(h, ecs::NameTag{ tpl_tag.class_name, tpl_tag.target_name, {} });
    m_registry.emplace<EntityKindTag>(h, SimEntityKind::Npc);
    m_registry.emplace<EntityIoComponent>(h, std::move(tpl_io_copy));
    m_registry.emplace<ecs::LocalTransform>(h, ecs::LocalTransform{ spawn_pos, spawn_angles, spawn_rot, false });
    m_registry.emplace<ecs::WorldTransform>(
        h, ecs::WorldTransform{ spawn_pos, spawn_angles, spawn_pos, spawn_rot, spawn_rot, glm::mat4(1.0f) });
    m_registry.emplace<ecs::Visibility>(h, ecs::Visibility{ true, true, true, true, tpl_vis.body_group });
    m_registry.emplace<RenderTrackedTag>(h);
    m_registry.emplace<HierarchyVisit>(h);

    NpcComponent npc = tpl_npc_copy;
    npc.is_template = false;
    npc.template_entity_id = tpl_ext_id;
    npc.owner_maker = maker_handle;
    npc.goal_kind = NpcGoalKind::None;
    npc.goal_entity = entt::null;
    npc.reserved_hint = entt::null;
    npc.has_move_goal = false;
    npc.waypoints.clear();
    npc.busy_active = false;
    npc.grounded_once = true;
    npc.last_progress_pos = spawn_pos;
    m_registry.emplace<NpcComponent>(h, std::move(npc));

    if (const auto* tpl_anim = m_registry.try_get<AnimComponent>(tpl_handle)) {
        AnimComponent ac = *tpl_anim;
        ac.cycle = static_cast<float>(next_random() % 1000u) / 1000.0f;
        ac.prev_cycle = ac.cycle;
        ac.prev_seq = -1;
        ac.blend_weight = 1.0f;
        ac.prev_blend_weight = 1.0f;
        m_registry.emplace<AnimComponent>(h, ac);
    }

    m_entity_handles[new_ext_id] = h;
    if (!tpl_tag.target_name.empty()) {
        m_target_index[util::to_lower_ascii(tpl_tag.target_name)].push_back(h);
    }

    if (!maker->infinite_children) {
        maker->total_spawned += 1;
    }
    maker->live_children += 1;
    if (maker->spawn_frequency > 0.0f) {
        maker->next_spawn_time = m_sim_time + maker->spawn_frequency;
    }

    // Fire OnSpawnNPC with !activator = newly spawned NPC
    if (auto* maker_io = m_registry.try_get<EntityIoComponent>(maker_handle)) {
        const uint32_t maker_id = m_registry.get<ecs::EntityId>(maker_handle).value;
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
    auto view = m_registry.view<const ecs::Visibility, const NpcMakerComponent>();
    for (auto [h, vis, maker] : view.each()) {
        if (!vis.alive || !vis.enabled) continue;
        if (maker.spawn_frequency <= 0.0f) continue;
        if (m_sim_time < maker.next_spawn_time) continue;
        if (maker.max_live_children > 0 && maker.live_children >= maker.max_live_children) continue;
        if (!maker.infinite_children && maker.max_npc_count > 0 && maker.total_spawned >= maker.max_npc_count) {
            continue;
        }
        ready_makers.push_back(h);
    }

    for (entt::entity maker_h : ready_makers) {
        const uint32_t maker_id = m_registry.get<ecs::EntityId>(maker_h).value;
        spawn_npc_from_maker(maker_h, false, maker_id);
    }
}

bool SimWorld::start_act_busy_for_npc(entt::entity goal_handle, entt::entity npc_handle,
                                      std::string_view forced_hint_name) {
    if (goal_handle == entt::null || npc_handle == entt::null || !m_registry.valid(goal_handle) ||
        !m_registry.valid(npc_handle)) {
        return false;
    }
    const auto* goal = m_registry.try_get<AiGoalActBusyComponent>(goal_handle);
    auto* npc = m_registry.try_get<NpcComponent>(npc_handle);
    const auto* npc_wt = m_registry.try_get<ecs::WorldTransform>(npc_handle);
    if (!goal || !npc || !npc_wt || npc->is_template) return false;

    release_npc_hint(npc_handle);

    const float range_sq = goal->search_range * goal->search_range;
    auto& matching_hints = m_scratch_matching_hints;
    matching_hints.clear();
    auto hint_view =
        m_registry.view<const ecs::NameTag, const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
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
    auto& hint = m_registry.get<HintNodeComponent>(chosen_hint);
    const auto& hint_wt = m_registry.get<ecs::WorldTransform>(chosen_hint);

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
    if (goal_handle == entt::null || npc_handle == entt::null || !m_registry.valid(goal_handle) ||
        !m_registry.valid(npc_handle)) {
        return false;
    }
    auto* npc = m_registry.try_get<NpcComponent>(npc_handle);
    const auto* npc_wt = m_registry.try_get<ecs::WorldTransform>(npc_handle);
    if (!npc || !npc_wt || npc->is_template) return false;

    release_npc_hint(npc_handle);

    // Search for HINT_NPC_EXIT_POINT (903) nodes first
    auto& exits = m_scratch_exits;
    exits.clear();
    auto hint_view = m_registry.view<const ecs::WorldTransform, const ecs::Visibility, const HintNodeComponent>();
    for (auto [hh, h_wt, h_vis, hint] : hint_view.each()) {
        if (!h_vis.alive || hint.disabled) continue;
        if (hint.hint_type == 903) {
            exits.push_back(h_wt.pos);
        }
    }
    // Fallback to info_npc_spawn_destination points
    if (exits.empty()) {
        auto dest_view =
            m_registry.view<const ecs::WorldTransform, const ecs::Visibility, const SpawnDestinationComponent>();
        for (auto [dh, d_wt, d_vis, dest] : dest_view.each()) {
            if (d_vis.alive) exits.push_back(d_wt.pos);
        }
    }
    if (exits.empty()) {
        // No exit node in map: finish leave immediately
        if (auto* goal_io = m_registry.try_get<EntityIoComponent>(goal_handle)) {
            const uint32_t npc_id = m_registry.get<ecs::EntityId>(npc_handle).value;
            const uint32_t goal_id = m_registry.get<ecs::EntityId>(goal_handle).value;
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
    auto goal_view = m_registry.view<const ecs::Visibility, const AiGoalActBusyComponent>();
    auto& to_assign = m_scratch_actbusy_assign;
    to_assign.clear();
    for (auto [gh, g_vis, goal] : goal_view.each()) {
        if (!g_vis.alive || !goal.active || goal.actor_name.empty()) continue;
        auto npc_view = m_registry.view<const ecs::NameTag, const ecs::Visibility, const NpcComponent>();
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
    auto npc_view = m_registry.view<const ecs::EntityId, const ecs::Visibility, NpcComponent>();
    for (auto [nh, id, vis, npc] : npc_view.each()) {
        if (!vis.alive || npc.is_template) continue;

        if (npc.goal_kind == NpcGoalKind::ActBusy) {
            if (!npc.has_move_goal && !npc.busy_active) {
                // Arrived at hint node: start busy animation & timer
                npc.busy_active = true;
                const float duration = 6.0f + 6.0f * (static_cast<float>(next_random()) / 4294967296.0f);
                npc.busy_finish_time = m_sim_time + duration;

                if (npc.reserved_hint != entt::null && m_registry.valid(npc.reserved_hint)) {
                    const auto& hint = m_registry.get<HintNodeComponent>(npc.reserved_hint);
                    if (auto* ac = m_registry.try_get<AnimComponent>(nh)) {
                        const int32_t busy_seq =
                            find_sequence_for_activity_or_name(ac->skeleton_index, hint.hint_activity, npc.idle_seq);
                        if (busy_seq >= 0) {
                            start_sequence_on_entity(nh, *ac, busy_seq, true, id.value);
                            ac->playback_rate = 1.0f;
                        }
                    }
                    if (auto* hint_io = m_registry.try_get<EntityIoComponent>(npc.reserved_hint)) {
                        const uint32_t hint_id = m_registry.get<ecs::EntityId>(npc.reserved_hint).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStartedUsing");
                    }
                }
                if (npc.goal_entity != entt::null && m_registry.valid(npc.goal_entity)) {
                    if (auto* goal_io = m_registry.try_get<EntityIoComponent>(npc.goal_entity)) {
                        const uint32_t goal_id = m_registry.get<ecs::EntityId>(npc.goal_entity).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, goal_id, goal_io->outputs,
                                                    "OnNPCStartedBusy");
                    }
                }
            } else if (npc.busy_active && m_sim_time >= npc.busy_finish_time) {
                // Finished busy period
                const entt::entity hint_h = npc.reserved_hint;
                const entt::entity goal_h = npc.goal_entity;
                if (hint_h != entt::null && m_registry.valid(hint_h)) {
                    if (auto* hint_io = m_registry.try_get<EntityIoComponent>(hint_h)) {
                        const uint32_t hint_id = m_registry.get<ecs::EntityId>(hint_h).value;
                        m_io_queue.fire_output_list(m_sim_time, id.value, hint_id, hint_io->outputs,
                                                    "OnNPCStoppedUsing");
                    }
                }
                release_npc_hint(nh);
                npc.goal_kind = NpcGoalKind::None;
                npc.goal_entity = entt::null;
                npc.wait_until = m_sim_time + 2.0;

                if (goal_h != entt::null && m_registry.valid(goal_h)) {
                    if (auto* goal_io = m_registry.try_get<EntityIoComponent>(goal_h)) {
                        const uint32_t goal_id = m_registry.get<ecs::EntityId>(goal_h).value;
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
                if (goal_h != entt::null && m_registry.valid(goal_h)) {
                    if (auto* goal_io = m_registry.try_get<EntityIoComponent>(goal_h)) {
                        const uint32_t goal_id = m_registry.get<ecs::EntityId>(goal_h).value;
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
    if (seq_handle == entt::null || !m_registry.valid(seq_handle)) return false;
    auto* ss = m_registry.try_get<ScriptedSequenceComponent>(seq_handle);
    const auto* ss_wt = m_registry.try_get<ecs::WorldTransform>(seq_handle);
    if (!ss || !ss_wt) return false;
    if (ss->started && !ss->repeatable) return false;

    // Locate target NPC (matching m_iszEntity, skipping templates)
    entt::entity npc_h = entt::null;
    if (!ss->target_npc_name.empty()) {
        const auto it = m_target_index.find(util::to_lower_ascii(ss->target_npc_name));
        if (it != m_target_index.end()) {
            for (entt::entity cand : it->second) {
                if (!m_registry.valid(cand)) continue;
                const auto* c_vis = m_registry.try_get<ecs::Visibility>(cand);
                const auto* c_npc = m_registry.try_get<NpcComponent>(cand);
                if (c_vis && c_vis->alive && c_npc && !c_npc->is_template) {
                    npc_h = cand;
                    break;
                }
            }
        }
    }
    if (npc_h == entt::null) return false;

    release_npc_hint(npc_h);
    auto& npc = m_registry.get<NpcComponent>(npc_h);
    auto& npc_lt = m_registry.get<ecs::LocalTransform>(npc_h);
    auto& npc_wt = m_registry.get<ecs::WorldTransform>(npc_h);

    if (!move_only) {
        ss->started = true;
    }
    ss->move_only = move_only;
    ss->phase_end_time = 0.0;
    ss->active_npc = npc_h;
    npc.goal_kind = NpcGoalKind::ScriptedSequence;
    npc.goal_entity = seq_handle;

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
        npc.script_phase = move_only ? 0u : 2u;
        if (move_only) {
            npc.goal_kind = NpcGoalKind::None;
            npc.goal_entity = entt::null;
            ss->active_npc = entt::null;
        }
    } else if (ss->move_to == 1 || ss->move_to == 2 || move_only) {
        const bool run = (ss->move_to == 2);
        assign_npc_move_goal(npc_h, ss_wt->pos, run, ss->move_to != 5, ss_wt->angles.y);
        npc.script_phase = 1u;
    } else {
        // move_to == 0 (No) or 5 (No-turn): start immediately in place
        npc.has_move_goal = false;
        npc.align_goal_yaw = (ss->move_to != 5);
        npc.goal_yaw = ss_wt->angles.y;
        npc.script_phase = 2u;
    }

    if (npc.script_phase == 2u) {
        // Immediately fire OnBeginSequence when no movement is required
        if (auto* ss_io = m_registry.try_get<EntityIoComponent>(seq_handle)) {
            const uint32_t ss_id = m_registry.get<ecs::EntityId>(seq_handle).value;
            m_io_queue.fire_output_list(m_sim_time, activator_id, ss_id, ss_io->outputs, "OnBeginSequence");
        }
    }
    return true;
}

void SimWorld::cancel_scripted_sequence(entt::entity seq_handle) {
    if (seq_handle == entt::null || !m_registry.valid(seq_handle)) return;
    auto* ss = m_registry.try_get<ScriptedSequenceComponent>(seq_handle);
    if (!ss) return;

    if (ss->active_npc != entt::null && m_registry.valid(ss->active_npc)) {
        if (auto* ac = m_registry.try_get<AnimComponent>(ss->active_npc)) {
            ac->hold_animation = false;
        }
        if (auto* npc = m_registry.try_get<NpcComponent>(ss->active_npc)) {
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
    if (auto* ss_io = m_registry.try_get<EntityIoComponent>(seq_handle)) {
        const uint32_t ss_id = m_registry.get<ecs::EntityId>(seq_handle).value;
        m_io_queue.fire_output_list(m_sim_time, ss_id, ss_id, ss_io->outputs, "OnCancelSequence");
    }
}

void SimWorld::run_scripted_sequence_system() {
    auto view = m_registry.view<const ecs::EntityId, const ecs::Visibility, ScriptedSequenceComponent>();
    for (auto [sh, s_id, s_vis, ss] : view.each()) {
        if (!s_vis.alive || ss.active_npc == entt::null || !m_registry.valid(ss.active_npc)) continue;

        const entt::entity nh = ss.active_npc;
        const auto* n_vis = m_registry.try_get<ecs::Visibility>(nh);
        auto* npc = m_registry.try_get<NpcComponent>(nh);
        if (!n_vis || !n_vis->alive || !npc || npc->goal_kind != NpcGoalKind::ScriptedSequence ||
            npc->goal_entity != sh) {
            ss.active_npc = entt::null;
            continue;
        }

        auto* ac = m_registry.try_get<AnimComponent>(nh);
        const uint32_t npc_id = m_registry.get<ecs::EntityId>(nh).value;
        auto* ss_io = m_registry.try_get<EntityIoComponent>(sh);

        if (npc->script_phase == 1u) {
            // Waiting for MoveTo arrival
            if (!npc->has_move_goal) {
                if (ss.move_only) {
                    npc->goal_kind = NpcGoalKind::None;
                    npc->goal_entity = entt::null;
                    npc->script_phase = 0u;
                    ss.active_npc = entt::null;
                    continue;
                }
                npc->script_phase = 2u;
                if (ss_io) {
                    m_io_queue.fire_output_list(m_sim_time, npc_id, s_id.value, ss_io->outputs, "OnBeginSequence");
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

        if (npc->script_phase == 2u) {
            // Entry animation (optional)
            if (step_anim_phase(ss.entry_anim, true)) {
                ss.phase_end_time = 0.0;
                npc->script_phase = 3u;
            }
        }

        if (npc->script_phase == 3u) {
            // Play animation (optional)
            if (step_anim_phase(ss.play_anim, true)) {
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
    if (sched_handle == entt::null || !m_registry.valid(sched_handle)) return false;
    const auto* sc = m_registry.try_get<AiScriptedScheduleComponent>(sched_handle);
    if (!sc || sc->target_npc_name.empty()) return false;

    const entt::entity goal_ent =
        !sc->goal_ent_name.empty() ? find_first_handle_by_target(sc->goal_ent_name) : entt::null;

    bool any_started = false;
    auto npc_view = m_registry.view<const ecs::NameTag, const ecs::Visibility, NpcComponent>();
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
        } else if (goal_ent != entt::null && m_registry.valid(goal_ent)) {
            const auto& g_wt = m_registry.get<ecs::WorldTransform>(goal_ent);
            const bool run = (sc->schedule == 3);
            if (m_registry.try_get<PathCornerComponent>(goal_ent) != nullptr) {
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

void SimWorld::run_npc_navigation_system(float fdt) {
    if (fdt <= 0.0f) return;

    // Gather active ground NPC positions for fast local separation steering.
    auto& ground_npcs = m_scratch_ground_npcs;
    ground_npcs.clear();

    auto collect_view = m_registry.view<const ecs::LocalTransform, const ecs::Visibility, const NpcComponent>();
    for (auto [h, lt, vis, npc] : collect_view.each()) {
        if (vis.alive && !npc.is_template && npc.hull == NpcHullKind::Ground) {
            ground_npcs.push_back(ActiveNpcPos{ h, lt.origin, npc.separation_radius });
        }
    }

    auto view =
        m_registry
            .view<const ecs::EntityId, ecs::LocalTransform, ecs::WorldTransform, const ecs::Visibility, NpcComponent>();
    for (auto [h, id, lt, wt, vis, npc] : view.each()) {
        if (!vis.alive || npc.is_template) continue;

        // Kick off initial path_corner patrol if configured via entity "target" keyvalue
        if (npc.goal_kind == NpcGoalKind::None && !npc.initial_path_target.empty()) {
            const entt::entity pc_h = find_first_handle_by_target(npc.initial_path_target);
            if (pc_h != entt::null && m_registry.valid(pc_h) && m_registry.try_get<PathCornerComponent>(pc_h)) {
                const auto& pc_wt = m_registry.get<ecs::WorldTransform>(pc_h);
                npc.goal_kind = NpcGoalKind::PathCorner;
                npc.goal_entity = pc_h;
                assign_npc_move_goal(h, pc_wt.pos, false, false, 0.0f);
            }
            npc.initial_path_target.clear();
        }

        // Advance path_corner chain upon arrival
        if (npc.goal_kind == NpcGoalKind::PathCorner && !npc.has_move_goal && m_sim_time >= npc.wait_until) {
            if (npc.goal_entity != entt::null && m_registry.valid(npc.goal_entity)) {
                const auto* pc = m_registry.try_get<PathCornerComponent>(npc.goal_entity);
                if (auto* pc_io = m_registry.try_get<EntityIoComponent>(npc.goal_entity)) {
                    const uint32_t pc_id = m_registry.get<ecs::EntityId>(npc.goal_entity).value;
                    m_io_queue.fire_output_list(m_sim_time, id.value, pc_id, pc_io->outputs, "OnPass");
                }
                if (pc && !pc->next_target.empty()) {
                    const entt::entity next_pc = find_first_handle_by_target(pc->next_target);
                    if (next_pc != entt::null && m_registry.valid(next_pc)) {
                        npc.goal_entity = next_pc;
                        if (pc->speed > 1.0f) npc.walk_speed = pc->speed;
                        const auto& next_wt = m_registry.get<ecs::WorldTransform>(next_pc);
                        assign_npc_move_goal(h, next_wt.pos, npc.running, false, 0.0f);
                    } else {
                        npc.goal_kind = NpcGoalKind::None;
                        npc.goal_entity = entt::null;
                    }
                } else {
                    npc.goal_kind = NpcGoalKind::None;
                    npc.goal_entity = entt::null;
                }
            }
        }

        auto* ac = m_registry.try_get<AnimComponent>(h);

        auto finish_move_goal = [&](NpcComponent& n) {
            n.has_move_goal = false;
            n.velocity = glm::vec3(0.0f);
            if (n.goal_kind == NpcGoalKind::PathCorner && n.goal_entity != entt::null &&
                m_registry.valid(n.goal_entity)) {
                if (const auto* pc = m_registry.try_get<PathCornerComponent>(n.goal_entity); pc && pc->wait > 0.0f) {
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
            const float arrive_radius = (npc.hull == NpcHullKind::Air) ? 28.0f : 18.0f;

            if (dist <= arrive_radius) {
                npc.waypoint_idx += 1u;
                npc.stuck_timer = 0.0f;
                npc.last_progress_pos = lt.origin;
                if (npc.waypoint_idx >= npc.waypoints.size()) {
                    finish_move_goal(npc);
                }
            } else {
                const float desired_speed = npc.running ? npc.run_speed : npc.walk_speed;
                glm::vec3 dir =
                    (npc.hull == NpcHullKind::Air) ? (delta / dist) : glm::vec3(delta.x / dist, delta.y / dist, 0.0f);

                glm::vec3 desired_vel = dir * desired_speed;

                // Local separation steering for ground NPCs
                if (npc.hull == NpcHullKind::Ground) {
                    glm::vec3 sep(0.0f);
                    for (const ActiveNpcPos& other : ground_npcs) {
                        if (other.handle == h) continue;
                        const glm::vec3 diff = lt.origin - other.pos;
                        if (std::abs(diff.z) > 64.0f) continue;
                        const float d2 = diff.x * diff.x + diff.y * diff.y;
                        const float min_sep = npc.separation_radius + other.radius;
                        if (d2 > 1e-4f && d2 < min_sep * min_sep) {
                            const float d = std::sqrt(d2);
                            const float strength = (min_sep - d) / min_sep;
                            sep.x += (diff.x / d) * strength * desired_speed * 1.25f;
                            sep.y += (diff.y / d) * strength * desired_speed * 1.25f;
                        }
                    }
                    const float sep_len = std::hypot(sep.x, sep.y);
                    const float max_sep = desired_speed * 0.85f;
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
                npc.velocity = glm::mix(npc.velocity, desired_vel, std::clamp(fdt * 8.0f, 0.0f, 1.0f));
                const glm::vec3 prev_origin = lt.origin;
                lt.origin += npc.velocity * fdt;

                // Grounding raycast against world brush/displacement BVH
                if (npc.hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
                    if (auto hit = m_collision_bvh.trace_ground(lt.origin, 28.0f, 128.0f)) {
                        lt.origin.z = hit->z;
                        npc.grounded_once = true;
                    }
                }

                // Smooth yaw rotation toward velocity
                const float horiz_speed = std::hypot(npc.velocity.x, npc.velocity.y);
                if (horiz_speed > 4.0f) {
                    const float target_yaw = glm::degrees(std::atan2(npc.velocity.y, npc.velocity.x));
                    lt.angles.y = math::move_yaw_toward(lt.angles.y, target_yaw, 240.0f * fdt);
                    lt.local_quat = qangle_to_quat(lt.angles);
                }

                // Drive walk/run sequence with speed-matched playback_rate (prevents foot sliding)
                if (ac) {
                    const int32_t move_seq = npc.running ? npc.run_seq : npc.walk_seq;
                    if (move_seq >= 0 && ac->seq != move_seq) {
                        start_sequence_on_entity(h, *ac, move_seq, false, id.value);
                    }
                    const float actual_step_dist =
                        (npc.hull == NpcHullKind::Air)
                            ? glm::distance(lt.origin, prev_origin)
                            : std::hypot(lt.origin.x - prev_origin.x, lt.origin.y - prev_origin.y);
                    const float actual_speed = actual_step_dist / fdt;
                    const float ref_speed = std::max(1.0f, npc.running ? npc.run_ref_speed : npc.walk_ref_speed);
                    ac->playback_rate = std::clamp(actual_speed / ref_speed, 0.45f, 1.75f);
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
        } else {
            npc.velocity = glm::vec3(0.0f);
            if (!npc.grounded_once && npc.hull == NpcHullKind::Ground && !m_collision_bvh.empty()) {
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
                if (npc.idle_seq >= 0 && ac->seq != npc.idle_seq) {
                    start_sequence_on_entity(h, *ac, npc.idle_seq, false, id.value);
                }
                ac->playback_rate = 1.0f;
            }
        }

        // Sync world transform directly (NPCs are root entities unless parented)
        if (!m_registry.any_of<ecs::ParentLink>(h)) {
            wt.pos = lt.origin;
            wt.angles = lt.angles;
            wt.rot = qangle_to_quat(lt.angles);
        }
    }
}

} // namespace slw::sim
