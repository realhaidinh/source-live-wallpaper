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

SimWorld::SimWorld() : m_registry(std::make_unique<entt::registry>()) {}
SimWorld::~SimWorld() = default;

entt::registry& SimWorld::registry() noexcept {
    return *m_registry;
}

const entt::registry& SimWorld::registry() const noexcept {
    return *m_registry;
}

void SimWorld::clear() {
    m_skeletons.clear();
    m_physics.clear();
    m_registry->clear();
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
    m_water_surfaces.clear();
    m_nav_graph.clear();
    m_collision_bvh.clear();
    m_obstacle_bvh.clear();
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
    if (h == entt::null || !m_registry->valid(h)) return k_invalid_entity_id;
    const auto* id = m_registry->try_get<ecs::EntityId>(h);
    return id ? id->value : k_invalid_entity_id;
}


void SimWorld::attach_parent(entt::entity child_handle, entt::entity parent_handle) {
    if (child_handle == entt::null || parent_handle == entt::null || child_handle == parent_handle) return;
    if (!m_registry->valid(child_handle) || !m_registry->valid(parent_handle)) return;

    // Cycle check: ensure child is not an ancestor of parent_handle.
    entt::entity cur = parent_handle;
    const size_t max_steps = m_registry->storage<entt::entity>().size() + 1u;
    for (size_t guard = 0; guard < max_steps && cur != entt::null; ++guard) {
        if (cur == child_handle) return;
        const auto* pl = m_registry->try_get<ecs::ParentLink>(cur);
        cur = pl ? pl->parent : entt::null;
    }

    // Ensure both parent and child world transforms reflect any mid-tick motion before computing offsets.
    const uint32_t done = next_hierarchy_stamp();
    const uint32_t visiting = done - 1u;
    update_entity_world_transform(parent_handle, visiting, done);
    update_entity_world_transform(child_handle, visiting, done);

    const auto& p_wt = m_registry->get<ecs::WorldTransform>(parent_handle);
    const auto& c_wt = m_registry->get<ecs::WorldTransform>(child_handle);
    const uint32_t p_ext_id = m_registry->get<ecs::EntityId>(parent_handle).value;
    const glm::quat inv_parent_rot = glm::conjugate(p_wt.rot);

    ecs::ParentLink link{};
    link.parent = parent_handle;
    link.parent_external_id = p_ext_id;
    link.local_pos_offset = inv_parent_rot * (c_wt.pos - p_wt.pos);
    link.local_rot_offset = glm::normalize(inv_parent_rot * c_wt.rot);
    m_registry->emplace_or_replace<ecs::ParentLink>(child_handle, link);
    m_physics.sync_parent({ m_registry->get<ecs::EntityId>(child_handle).value, c_wt.pos, c_wt.rot }, true);
}

bool SimWorld::compute_parent_attachment_transform(entt::entity parent_handle, int32_t attachment_index,
                                                   glm::vec3& out_world_pos, glm::quat& out_world_rot) const {
    if (parent_handle == entt::null || !m_registry->valid(parent_handle) || attachment_index < 0) return false;
    const auto* p_wt = m_registry->try_get<ecs::WorldTransform>(parent_handle);
    const auto* p_ac = m_registry->try_get<AnimComponent>(parent_handle);
    if (!p_wt || !p_ac || p_ac->skeleton_index >= m_skeletons.size()) return false;

    const auto& skel = m_skeletons[p_ac->skeleton_index];
    if (static_cast<size_t>(attachment_index) >= skel.attachments.size()) return false;
    const auto& att = skel.attachments[static_cast<size_t>(attachment_index)];
    if (att.bone < 0 || static_cast<size_t>(att.bone) >= skel.bones.size()) {
        out_world_pos = p_wt->pos + p_wt->rot * att.local_pos;
        out_world_rot = att.world_align ? glm::quat(1, 0, 0, 0) : glm::normalize(p_wt->rot * att.local_rot);
        return true;
    }

    // Build ancestor chain from att.bone up to root (typically 6-10 bones).
    std::array<int32_t, 64> chain{};
    size_t chain_len = 0u;
    int32_t cur = att.bone;
    while (cur >= 0 && static_cast<size_t>(cur) < skel.bones.size() && chain_len < chain.size()) {
        chain[chain_len++] = cur;
        const int32_t parent = skel.bones[static_cast<size_t>(cur)].parent;
        if (parent == cur) break;
        cur = parent;
    }

    auto sample_bone_from_seq = [&](int32_t bone_idx, int32_t seq_idx, float cycle, glm::vec3& pos,
                                    glm::quat& rot) noexcept {
        const auto& bd = skel.bones[static_cast<size_t>(bone_idx)];
        pos = bd.pos;
        rot = bd.quat;
        if (seq_idx < 0 || static_cast<size_t>(seq_idx) >= skel.sequences.size()) return;
        const int32_t anim_idx = skel.sequences[static_cast<size_t>(seq_idx)].primary_anim;
        if (anim_idx < 0 || static_cast<size_t>(anim_idx) >= skel.anims.size()) return;
        const auto& clip = skel.anims[static_cast<size_t>(anim_idx)];
        if (clip.bank_index >= skel.track_banks.size()) return;
        const auto& binding = skel.track_banks[clip.bank_index];
        if (!binding.bank) return;
        const auto& bank = *binding.bank;
        const uint32_t n_frames = std::max<uint32_t>(1u, clip.num_frames);
        const bool looping = (clip.flags & formats::k_studio_looping) != 0u;
        float f_time = std::clamp(cycle, 0.0f, 1.0f) * static_cast<float>(looping ? n_frames : (n_frames - 1u));
        uint32_t f0 = static_cast<uint32_t>(std::floor(f_time));
        uint32_t f1 = f0 + 1u;
        float frac = f_time - static_cast<float>(f0);
        if (looping) {
            f0 %= n_frames;
            f1 %= n_frames;
        } else {
            f0 = std::min(f0, n_frames - 1u);
            f1 = std::min(f1, n_frames - 1u);
        }

        const size_t t_end = std::min(bank.tracks.size(), static_cast<size_t>(clip.first_track) + clip.track_count);
        for (size_t ti = clip.first_track; ti < t_end; ++ti) {
            const auto& tr = bank.tracks[ti];
            int32_t mapped_bone = static_cast<int32_t>(tr.bone_index);
            if (!binding.bone_remap.empty()) {
                if (tr.bone_index >= binding.bone_remap.size()) continue;
                mapped_bone = binding.bone_remap[tr.bone_index];
            }
            if (mapped_bone != bone_idx || tr.is_delta()) continue;

            if (tr.has_const_pos() && tr.pos_offset < bank.positions.size()) {
                pos = bank.positions[tr.pos_offset];
            } else if (tr.has_anim_pos() &&
                       static_cast<size_t>(tr.pos_offset) + std::max(f0, f1) < bank.positions.size()) {
                pos = glm::mix(bank.positions[tr.pos_offset + f0], bank.positions[tr.pos_offset + f1], frac);
            }
            if (tr.has_const_rot() && tr.rot_offset < bank.rotations.size()) {
                rot = formats::decode_packed_quat(bank.rotations[tr.rot_offset]);
            } else if (tr.has_anim_rot() &&
                       static_cast<size_t>(tr.rot_offset) + std::max(f0, f1) < bank.rotations.size()) {
                glm::quat q0 = formats::decode_packed_quat(bank.rotations[tr.rot_offset + f0]);
                glm::quat q1 = formats::decode_packed_quat(bank.rotations[tr.rot_offset + f1]);
                if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
                rot = glm::normalize(glm::mix(q0, q1, frac));
            }
            break;
        }
    };

    glm::vec3 model_pos(0.0f);
    glm::quat model_rot(1.0f, 0.0f, 0.0f, 0.0f);
    const bool has_blend = (p_ac->prev_seq >= 0 && p_ac->blend_weight < 0.9999f);
    const float w = std::clamp(p_ac->blend_weight, 0.0f, 1.0f);
    for (size_t i = chain_len; i > 0u; --i) {
        const int32_t b = chain[i - 1u];
        glm::vec3 lpos(0.0f);
        glm::quat lrot(1.0f, 0.0f, 0.0f, 0.0f);
        sample_bone_from_seq(b, p_ac->seq, p_ac->cycle, lpos, lrot);
        if (has_blend) {
            glm::vec3 ppos(0.0f);
            glm::quat prot(1.0f, 0.0f, 0.0f, 0.0f);
            sample_bone_from_seq(b, p_ac->prev_seq, p_ac->prev_seq_cycle, ppos, prot);
            lpos = glm::mix(ppos, lpos, w);
            if (glm::dot(prot, lrot) < 0.0f) lrot = -lrot;
            lrot = glm::normalize(glm::mix(prot, lrot, w));
        }
        model_pos = model_pos + model_rot * lpos;
        model_rot = glm::normalize(model_rot * lrot);
    }

    const glm::vec3 att_model_pos = model_pos + model_rot * att.local_pos;
    const glm::quat att_model_rot = glm::normalize(model_rot * att.local_rot);
    out_world_pos = p_wt->pos + p_wt->rot * att_model_pos;
    out_world_rot = att.world_align ? glm::quat(1, 0, 0, 0) : glm::normalize(p_wt->rot * att_model_rot);
    return true;
}

void SimWorld::set_parent_attachment(entt::entity child_handle, std::string_view attachment_name,
                                     bool maintain_offset) {
    if (child_handle == entt::null || !m_registry->valid(child_handle) || attachment_name.empty()) return;
    auto* pl = m_registry->try_get<ecs::ParentLink>(child_handle);
    if (!pl || pl->parent == entt::null || !m_registry->valid(pl->parent)) return;
    const auto* p_ac = m_registry->try_get<AnimComponent>(pl->parent);
    if (!p_ac || p_ac->skeleton_index >= m_skeletons.size()) {
        // Defer until set_skeleton_data() binds the parent's skeleton (e.g. OnMapSpawn delay=0).
        pl->pending_attachment = std::string(attachment_name);
        pl->pending_attachment_maintain_offset = maintain_offset;
        return;
    }

    const auto& skel = m_skeletons[p_ac->skeleton_index];
    int32_t att_idx = -1;
    for (size_t i = 0; i < skel.attachments.size(); ++i) {
        if (util::equals_ignore_case(skel.attachments[i].name, attachment_name)) {
            att_idx = static_cast<int32_t>(i);
            break;
        }
    }
    pl->pending_attachment.clear();
    if (att_idx < 0) return;

    const uint32_t done = next_hierarchy_stamp();
    const uint32_t visiting = done - 1u;
    update_entity_world_transform(pl->parent, visiting, done);
    update_entity_world_transform(child_handle, visiting, done);

    glm::vec3 att_pos(0.0f);
    glm::quat att_rot(1.0f, 0.0f, 0.0f, 0.0f);
    if (!compute_parent_attachment_transform(pl->parent, att_idx, att_pos, att_rot)) return;

    pl->parent_attachment = att_idx;
    auto& c_wt = m_registry->get<ecs::WorldTransform>(child_handle);
    if (maintain_offset) {
        const glm::quat inv_att_rot = glm::conjugate(att_rot);
        pl->local_pos_offset = inv_att_rot * (c_wt.pos - att_pos);
        pl->local_rot_offset = glm::normalize(inv_att_rot * c_wt.rot);
    } else {
        pl->local_pos_offset = glm::vec3(0.0f);
        pl->local_rot_offset = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        c_wt.pos = att_pos;
        c_wt.rot = att_rot;
        c_wt.prev_pos = att_pos;
        c_wt.prev_rot = att_rot;
        c_wt.angles = math::quat_to_qangle(att_rot);
    }
}

void SimWorld::update_entity_world_transform(entt::entity handle, uint32_t visiting_stamp, uint32_t done_stamp) {
    if (handle == entt::null || !m_registry->valid(handle)) return;
    auto* visit = m_registry->try_get<HierarchyVisit>(handle);
    if (!visit || visit->stamp == done_stamp || visit->stamp == visiting_stamp) return;

    visit->stamp = visiting_stamp;
    auto& wt = m_registry->get<ecs::WorldTransform>(handle);
    if (const auto* pl = m_registry->try_get<ecs::ParentLink>(handle);
        pl && pl->parent != entt::null && m_registry->valid(pl->parent)) {
        update_entity_world_transform(pl->parent, visiting_stamp, done_stamp);
        glm::vec3 base_pos(0.0f);
        glm::quat base_rot(1.0f, 0.0f, 0.0f, 0.0f);
        if (pl->parent_attachment >= 0 &&
            compute_parent_attachment_transform(pl->parent, pl->parent_attachment, base_pos, base_rot)) {
            wt.pos = base_pos + base_rot * pl->local_pos_offset;
            wt.rot = glm::normalize(base_rot * pl->local_rot_offset);
        } else {
            const auto& p_wt = m_registry->get<ecs::WorldTransform>(pl->parent);
            wt.pos = p_wt.pos + p_wt.rot * pl->local_pos_offset;
            wt.rot = glm::normalize(p_wt.rot * pl->local_rot_offset);
        }
        wt.angles = math::quat_to_qangle(wt.rot);
    } else if (const auto* lt = m_registry->try_get<ecs::LocalTransform>(handle)) {
        wt.pos = lt->origin;
        wt.rot = lt->use_local_quat ? glm::normalize(lt->local_quat) : qangle_to_quat(lt->angles);
        wt.angles = lt->use_local_quat ? math::quat_to_qangle(wt.rot) : lt->angles;
    }
    visit->stamp = done_stamp;
}

uint32_t SimWorld::next_hierarchy_stamp() {
    m_hierarchy_stamp += 2u;
    if (m_hierarchy_stamp == 0u) {
        auto reset_view = m_registry->view<HierarchyVisit>();
        for (auto [h, v] : reset_view.each()) {
            v.stamp = 0u;
        }
        m_hierarchy_stamp = 2u;
    }
    return m_hierarchy_stamp;
}

void SimWorld::kill_entity(entt::entity handle) {
    if (handle == entt::null || !m_registry->valid(handle)) return;
    auto* vis = m_registry->try_get<ecs::Visibility>(handle);
    if (!vis || !vis->alive) return;

    m_physics.input(m_registry->get<ecs::EntityId>(handle).value, "Kill");
    if (m_registry->any_of<ScriptedSequenceComponent>(handle)) {
        cancel_scripted_sequence(handle);
    }
    if (auto* ps = m_registry->try_get<ParticleSystemComponent>(handle)) {
        ps->active = false;
        ps->pending_start = false;
        ps->pending_end_cap = false;
        ps->instances.clear();
        ps->pending_children.clear();
    }

    if (m_registry->any_of<NpcComponent>(handle)) {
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
    if (root == entt::null || !m_registry->valid(root)) return;
    std::vector<entt::entity> queue;
    queue.push_back(root);
    for (size_t idx = 0; idx < queue.size(); ++idx) {
        const entt::entity cur = queue[idx];
        auto pl_view = m_registry->view<const ecs::ParentLink, const ecs::Visibility>();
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
    auto view = m_registry->view<ecs::WorldTransform, HierarchyVisit>();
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
        auto wt_view = m_registry->view<ecs::WorldTransform>();
        for (auto [handle, wt] : wt_view.each()) {
            wt.prev_pos = wt.pos;
            wt.prev_rot = wt.rot;
        }
        auto l_view = m_registry->view<const ecs::LightComponent, ecs::LightStyle>();
        for (auto [handle, lc, ls] : l_view.each()) {
            ls.prev_effective_intensity = lc.on ? (lc.intensity * ls.current_multiplier) : 0.0f;
        }
        auto a_view = m_registry->view<AnimComponent>();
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
        if (h == entt::null || m_registry->any_of<ecs::ParentLink>(h)) continue;
        auto& lt = m_registry->get<ecs::LocalTransform>(h);
        lt.origin = pose.position;
        lt.local_quat = pose.rotation;
        lt.use_local_quat = true;
    }
    emit_physics_outputs();
    run_fog_lerp_system();
    run_npc_maker_system();
    run_act_busy_system();
    run_scripted_sequence_system(fdt);
    drain_ready_events(processed);
    run_ambient_fsm_system();
    run_bird_system(fdt);
    run_npc_navigation_system(fdt);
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
    auto parented = m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::ParentLink>();
    for (auto [h, id, wt, link] : parented.each()) {
        m_physics.sync_parent({ id.value, wt.pos, wt.rot }, true);
    }
    run_light_style_system();
    update_camera_snapshot();
    update_fog_snapshot();
    update_tonemap_snapshot();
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
        const auto* link = m_registry->try_get<ecs::ParentLink>(handle);
        if (!link || !m_registry->valid(link->parent)) return std::nullopt;
        const auto& parent = m_registry->get<ecs::WorldTransform>(link->parent);
        const auto& child = m_registry->get<ecs::WorldTransform>(handle);
        // A reparent on this tick has no matching previous attachment frame.
        if (glm::distance(parent.prev_pos + parent.prev_rot * link->local_pos_offset, child.prev_pos) > 1e-3f)
            return std::nullopt;
        return RopeAnchorSnapshot{ parent.prev_pos, parent.pos, parent.prev_rot, parent.rot, link->local_pos_offset };
    };
    auto rope_view = m_registry->view<const ecs::EntityId, const RopeComponent, const ecs::Visibility>();
    for (auto [handle, id, rope, vis] : rope_view.each()) {
        RopeSnapshot dst{};
        dst.entity_id = id.value;
        dst.node_count = rope.simulation.node_count();
        const auto* end_vis = m_registry->try_get<ecs::Visibility>(rope.end);
        dst.visible = vis.alive && vis.visible && end_vis && end_vis->alive;
        const auto previous = rope.simulation.previous_positions();
        const auto current = rope.simulation.positions();
        std::copy(previous.begin(), previous.end(), dst.prev_points.begin());
        std::copy(current.begin(), current.end(), dst.curr_points.begin());
        dst.start_parent = rope_parent(handle);
        if (m_registry->valid(rope.end)) dst.end_parent = rope_parent(rope.end);
        out_snapshot.ropes.push_back(dst);
    }

    out_snapshot.transforms.clear();
    auto tr_view =
        m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const RenderTrackedTag>();
    for (auto [h, id, wt, vis] : tr_view.each()) {
        EntityRenderTransform dst{};
        dst.entity_id = id.value;
        if (const auto* npc = m_registry->try_get<NpcComponent>(h)) {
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
        m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const SpriteComponent>();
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
            ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::LightComponent, const ecs::LightStyle>();
    for (auto [handle, id, wt, lc, ls] : light_view.each()) {
        if (const auto* vis = m_registry->try_get<ecs::Visibility>(handle); vis && !vis->alive) {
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
                ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, const EnvFireComponent>();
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
    auto anim_view = m_registry->view<const ecs::EntityId, const ecs::Visibility, const AnimComponent>();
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
    auto ag_view = m_registry->view<const ecs::EntityId, const ecs::Visibility, const AmbientGenericComponent>();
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
    const RotorWashQuery wash = find_strongest_rotor_wash(*m_registry, m_water_surfaces);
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
    auto view = m_registry->view<ecs::LightStyle>();
    for (auto [handle, ls] : view.each()) {
        if (const auto* orbit = m_registry->try_get<ecs::StressOrbitComponent>(handle); orbit && orbit->flicker) {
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

    auto view = m_registry->view<ecs::LocalTransform, ecs::WorldTransform, const ecs::StressOrbitComponent>();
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

        const entt::entity e = m_registry->create();
        const uint32_t id = m_next_stress_entity_id++;
        m_registry->emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, height);
        orbit.orbit_radius = radius;
        orbit.angular_speed = ((i & 1u) ? 0.45f : -0.35f) + 0.08f * ring;
        orbit.vertical_amp = 18.0f + 6.0f * (ring * 0.5f);
        orbit.phase = phase;
        orbit.base_intensity = 2.0f;
        orbit.flicker = (i % 4u) == 0u;
        m_registry->emplace<ecs::StressOrbitComponent>(e, orbit);

        const glm::vec3 init_pos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 init_tangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat init_rot = qangle_to_quat(math::direction_to_qangle(init_tangent));
        m_registry->emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ init_pos, glm::vec3(0.0f), init_rot, true });
        m_registry->emplace<ecs::WorldTransform>(
            e, ecs::WorldTransform{ init_pos, glm::vec3(0.0f), init_pos, init_rot, init_rot });
        m_registry->emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, false, 0u });
        m_registry->emplace<HierarchyVisit>(e);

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
        m_registry->emplace<ecs::LightComponent>(e, lc);
        m_registry->emplace<ecs::LightStyle>(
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
        const entt::entity e = m_registry->create();
        const uint32_t id = m_next_stress_entity_id++;
        m_registry->emplace<ecs::EntityId>(e, id);
        ecs::StressOrbitComponent orbit{};
        orbit.center = center + glm::vec3(0.0f, 0.0f, static_cast<float>(i % 6u) * 20.0f);
        orbit.orbit_radius = radius;
        orbit.angular_speed = 0.5f + 0.05f * static_cast<float>(i % 7u);
        orbit.vertical_amp = 12.0f;
        orbit.phase = phase;
        m_registry->emplace<ecs::StressOrbitComponent>(e, orbit);
        const glm::vec3 init_pos = orbit.center + glm::vec3(std::cos(phase) * radius, std::sin(phase) * radius, 0.0f);
        const glm::vec3 init_tangent(-std::sin(phase), std::cos(phase), -0.25f);
        const glm::quat init_rot = qangle_to_quat(math::direction_to_qangle(init_tangent));
        m_registry->emplace<ecs::LocalTransform>(e, ecs::LocalTransform{ init_pos, glm::vec3(0.0f), init_rot, true });
        m_registry->emplace<ecs::WorldTransform>(
            e, ecs::WorldTransform{ init_pos, glm::vec3(0.0f), init_pos, init_rot, init_rot });
        m_registry->emplace<ecs::Visibility>(e, ecs::Visibility{ true, true, true, true, 0u });
        m_registry->emplace<RenderTrackedTag>(e);
        m_registry->emplace<HierarchyVisit>(e);
        m_entity_handles.set(id, e);
    }
}

} // namespace slw::sim
