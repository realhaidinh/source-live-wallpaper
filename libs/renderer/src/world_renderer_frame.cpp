#include "world_renderer_internal.hpp"
#include "shadow_cascade.hpp"

#include <limits>

namespace slw::renderer {

namespace {

thread_local WorkerPoseScratch t_worker_pose_scratch;

} // namespace

namespace {

glm::mat4 build_spot_shadow_matrix(const glm::vec3& origin, const glm::vec3& spot_dir, float radius,
                                   uint32_t packed_spot_dots) noexcept {
    const float stop_dot2 = scene::half_to_float(static_cast<uint16_t>((packed_spot_dots >> 16u) & 0xFFFFu));
    const float clamped_cos = std::clamp(stop_dot2, 0.1f, 0.995f);
    const float fov_rad = std::clamp(2.0f * std::acos(clamped_cos), glm::radians(15.0f), glm::radians(140.0f));
    const glm::vec3 dir_n = (glm::length(spot_dir) > 1e-4f) ? glm::normalize(spot_dir) : glm::vec3(0.0f, 0.0f, -1.0f);
    const glm::vec3 up_ref = (std::abs(dir_n.z) > 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    const float far_p = std::max(radius, 64.0f);
    const glm::mat4 view = glm::lookAtRH(origin, origin + dir_n * far_p, up_ref);
    const glm::mat4 proj = glm::perspectiveRH_ZO(fov_rad, 1.0f, 8.0f, far_p);
    return proj * view;
}

} // namespace

VoidResult WorldRenderer::record_frame(VkCommandBuffer cmd, const RenderTargetView& target, const CameraParams& camera,
                                       float exposure, std::span<const DynamicDrawTransform> dynamic_transforms,
                                       const FrameGpuQuery* gpu_query, const AtmosphereParams* atmosphere) {

    const auto t_rec_start = std::chrono::steady_clock::now();

    if (!m_impl || !m_impl->rhi || !m_impl->tonemap_pipe.is_valid()) {
        return make_error(ErrorCode::Internal, "WorldRenderer is not initialized");
    }
    if (cmd == VK_NULL_HANDLE || target.image == VK_NULL_HANDLE || target.view == VK_NULL_HANDLE || target.width == 0 ||
        target.height == 0) {
        return make_error(ErrorCode::InvalidFormat, "record_frame received an invalid command buffer or target");
    }
    if (m_impl->target_width == 0 || m_impl->target_height == 0) {
        return make_error(ErrorCode::Internal,
                          "Renderer targets are not allocated (0x0); call resize_targets() before record_frame()");
    }

    auto* rhi = m_impl->rhi;
    m_impl->draw_ring_slot = (m_impl->draw_ring_slot + 1u) % k_draw_ring_slots;
    m_impl->world_draw_cursor = 0u;
    m_impl->prop_draw_cursor = 0u;
    m_impl->indirect_cmd_cursor = 0u;
    m_impl->particle_instance_cursor = 0u;
    const uint32_t rw = m_impl->target_width;
    const uint32_t rh = m_impl->target_height;
    const bool use_msaa = (m_impl->active_samples != rhi::SampleCount::Count1);
    const GraphicsConfig& gfx = m_impl->graphics;
    const bool simple_water = (gfx.water_detail == WaterDetail::Simple);
    const bool ov_static_vol_early =
        m_impl->map_override ? m_impl->map_override->enable_static_light_volumetrics : true;
    const bool clustered_lights_enabled = (gfx.lighting_detail == QualityLevel::High) ||
                                          (gfx.volumetric_quality == VolumetricQuality::Froxel && ov_static_vol_early);

    const auto hdr_msaa = use_msaa ? rhi->get_vk_texture(m_impl->hdr_msaa_tex) : rhi::vk::VkTextureInfo{};
    const auto hdr_resolve = rhi->get_vk_texture(m_impl->hdr_resolve_tex);
    const auto depth_msaa = rhi->get_vk_texture(m_impl->depth_msaa_tex);
    if ((use_msaa && hdr_msaa.image == VK_NULL_HANDLE) || hdr_resolve.image == VK_NULL_HANDLE ||
        depth_msaa.image == VK_NULL_HANDLE) {
        return make_error(ErrorCode::Internal, "Renderer offscreen targets are not allocated");
    }

    const float aspect = static_cast<float>(rw) / static_cast<float>(rh);
    const math::BasisVectors basis = math::qangle_to_basis(camera.angles);
    const glm::mat4 world_view = glm::lookAtRH(camera.origin, camera.origin + basis.forward, basis.up);
    const glm::mat4 world_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, camera.z_near, camera.z_far);
    const glm::mat4 world_view_proj = world_proj * world_view;

    // Rotation-only matrix for 2D skybox
    const glm::mat4 sky2d_view = glm::lookAtRH(glm::vec3(0.0f), basis.forward, basis.up);
    const glm::mat4 sky2d_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, 0.1f, 10.0f);
    const glm::mat4 sky2d_view_proj = sky2d_proj * sky2d_view;

    // Optional 3D skybox matrix (scaled by sky_camera.scale)
    glm::mat4 sky3d_view(1.0f);
    glm::mat4 sky3d_proj(1.0f);
    glm::mat4 sky3d_view_proj(1.0f);
    glm::vec3 sky_cam_pos(0.0f);
    float sky_scale = 16.0f;
    scene::FrustumPlanes sky3d_frustum{};
    const scene::FrustumPlanes* sky3d_frustum_ptr = nullptr;
    if (m_impl->has_scene && m_impl->cull_scene.skybox_3d.has_value()) {
        const auto& sky3d = *m_impl->cull_scene.skybox_3d;
        sky_scale = (sky3d.scale > 1e-3f) ? sky3d.scale : 16.0f;
        sky_cam_pos = sky3d.origin + (camera.origin / sky_scale);
        sky3d_view = glm::lookAtRH(sky_cam_pos, sky_cam_pos + basis.forward, basis.up);
        sky3d_proj = math::make_perspective_vulkan_zo(camera.fov43, aspect, 1.0f, 16384.0f);
        sky3d_view_proj = sky3d_proj * sky3d_view;
        sky3d_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(sky3d_view_proj);
        sky3d_frustum_ptr = &sky3d_frustum;
    }

    const scene::FrustumPlanes world_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(world_view_proj);
    auto& vis = m_impl->scratch_vis;
    vis.sky3d_opaque.clear();
    vis.sky3d_alpha_test.clear();
    vis.sky3d_translucent.clear();
    vis.world_opaque.clear();
    vis.world_alpha_test.clear();
    vis.world_translucent.clear();
    auto& sky3d_water = m_impl->scratch_sky3d_water;
    auto& world_water = m_impl->scratch_world_water;
    auto& sky3d_sprites = m_impl->scratch_sky3d_sprites;
    auto& world_sprites = m_impl->scratch_world_sprites;
    auto& sky3d_prop_opaque = m_impl->scratch_sky3d_prop_opaque;
    auto& sky3d_prop_alpha_test = m_impl->scratch_sky3d_prop_alpha_test;
    auto& sky3d_prop_translucent = m_impl->scratch_sky3d_prop_translucent;
    auto& world_prop_opaque = m_impl->scratch_world_prop_opaque;
    auto& world_prop_alpha_test = m_impl->scratch_world_prop_alpha_test;
    auto& world_prop_translucent = m_impl->scratch_world_prop_translucent;
    sky3d_water.clear();
    world_water.clear();
    sky3d_sprites.clear();
    world_sprites.clear();
    sky3d_prop_opaque.clear();
    sky3d_prop_alpha_test.clear();
    sky3d_prop_translucent.clear();
    world_prop_opaque.clear();
    world_prop_alpha_test.clear();
    world_prop_translucent.clear();

    auto prop_culled_by_model_detail = [&](bool is_sky3d, bool is_dynamic, const glm::vec3& b_min,
                                           const glm::vec3& b_max) noexcept -> bool {
        if (gfx.model_detail == QualityLevel::High) return false;
        const glm::vec3 half_ext = 0.5f * (b_max - b_min);
        const float radius_sq = glm::dot(half_ext, half_ext);
        if (is_sky3d) {
            return (gfx.model_detail == QualityLevel::Low) && (radius_sq < (24.0f * 24.0f));
        }
        const glm::vec3 center = 0.5f * (b_min + b_max);
        const glm::vec3 delta = center - camera.origin;
        const float dist_sq = glm::dot(delta, delta);
        if (gfx.model_detail == QualityLevel::Low) {
            const float max_d =
                is_dynamic ? 3072.0f
                           : (radius_sq < (32.0f * 32.0f) ? 768.0f : (radius_sq < (96.0f * 96.0f) ? 2048.0f : 4096.0f));
            return dist_sq > max_d * max_d;
        }
        if (!is_dynamic) {
            if (radius_sq < (24.0f * 24.0f) && dist_sq > (1536.0f * 1536.0f)) return true;
            if (radius_sq < (64.0f * 64.0f) && dist_sq > (3072.0f * 3072.0f)) return true;
        }
        return false;
    };

    if (m_impl->has_scene) {
        const auto& cs = m_impl->cull_scene;
        const int32_t cam_cluster = camera.debug_no_pvs ? -1 : cs.find_cluster_for_point(camera.origin);
        const bool use_pvs = !camera.debug_no_pvs && cam_cluster >= 0 && !cs.visibility.is_empty();

        // Collect static world batches via SoA SIMD frustum culling (zero try_get/allocations per frame).
        auto& cull_bits = m_impl->scratch_cull_bits;
        if (cs.skybox_3d.has_value() && !camera.debug_no_sky3d && m_impl->static_sky3d_world_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_world_cull;
            soa.cull(sky3d_frustum_ptr, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 3u)
                    sky3d_water.push_back(ent);
                else if (kind == 0u)
                    vis.sky3d_opaque.push_back(ent);
                else if (kind == 1u)
                    vis.sky3d_alpha_test.push_back(ent);
                else
                    vis.sky3d_translucent.push_back(ent);
            });
        }
        if (m_impl->static_world_cull.size() > 0) {
            const auto& soa = m_impl->static_world_cull;
            soa.cull(&world_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const int32_t cl = soa.cluster[idx];
                if (use_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cl)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 3u)
                    world_water.push_back(ent);
                else if (kind == 0u)
                    vis.world_opaque.push_back(ent);
                else if (kind == 1u)
                    vis.world_alpha_test.push_back(ent);
                else
                    vis.world_translucent.push_back(ent);
            });
        }

        // Restore only previously modified dynamic entity components, then apply current SimWorld snapshot.
        for (entt::entity state_ent : m_impl->dirty_dynamic_entities) {
            auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(state_ent);
            const auto& def = m_impl->render_registry.get<DynamicEntityDefaultsComponent>(state_ent);
            st.active_model = def.default_model;
            st.active_pos = def.default_pos;
            st.active_quat = def.default_quat;
            st.active_visible = def.default_visible;
            st.active_body_group = def.default_body_group;
            st.dirty = false;
        }
        m_impl->dirty_dynamic_entities.clear();
        auto& rope_lookup = m_impl->scratch_rope_lookup;
        rope_lookup.clear();
        if (atmosphere) {
            for (const auto& rope : atmosphere->ropes) {
                if (rope.node_count < 2u || rope.node_count > physics::k_max_rope_nodes) continue;
                rope_lookup[rope.entity_id] = &rope;
                const auto state = m_impl->dynamic_entity_map.find(rope.entity_id);
                if (state == entt::null) continue;
                auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(state);
                if (!st.is_rope) continue;
                st.active_visible = rope.visible;
                st.dirty = true;
                m_impl->dirty_dynamic_entities.push_back(state);
            }
        }
        for (const auto& dt : dynamic_transforms) {
            entt::entity state_ent = m_impl->dynamic_entity_map.find(dt.entity_id);
            if (state_ent == entt::null) {
                // On-demand runtime NPC clone instantiation (M10 npc_template_maker):
                // reuses template's GPU skinned mesh batches & skeleton with zero extra VRAM.
                if (dt.visible && dt.template_entity_id != scene::k_invalid_index) {
                    const entt::entity tpl_state_ent = m_impl->dynamic_entity_map.find(dt.template_entity_id);
                    const auto tpl_batch_it = m_impl->template_prop_batches.find(dt.template_entity_id);
                    if (tpl_state_ent != entt::null && tpl_batch_it != m_impl->template_prop_batches.end()) {
                        const DynamicEntityStateComponent tpl_st =
                            m_impl->render_registry.get<DynamicEntityStateComponent>(tpl_state_ent);
                        const DynamicEntityDefaultsComponent tpl_def =
                            m_impl->render_registry.get<DynamicEntityDefaultsComponent>(tpl_state_ent);
                        const entt::entity clone_state = m_impl->render_registry.create();
                        DynamicEntityStateComponent cst = tpl_st;
                        cst.entity_id = dt.entity_id;
                        cst.active_visible = false;
                        cst.dirty = false;
                        DynamicEntityDefaultsComponent cdef = tpl_def;
                        cdef.default_visible = false;
                        m_impl->render_registry.emplace<DynamicEntityStateComponent>(clone_state, cst);
                        m_impl->render_registry.emplace<DynamicEntityDefaultsComponent>(clone_state, cdef);
                        m_impl->dynamic_entity_map.set(dt.entity_id, clone_state);
                        state_ent = clone_state;

                        auto& clone_vec = m_impl->dynamic_clone_batches[dt.entity_id];
                        clone_vec.reserve(tpl_batch_it->second.size());
                        for (entt::entity src_batch_ent : tpl_batch_it->second) {
                            if (!m_impl->render_registry.valid(src_batch_ent)) continue;
                            const auto src_pc = m_impl->render_registry.get<RenderPropBatchComponent>(src_batch_ent);
                            const auto src_cb = m_impl->render_registry.get<CullBoundsComponent>(src_batch_ent);
                            const auto* src_eye =
                                m_impl->render_registry.try_get<RenderPropEyeComponent>(src_batch_ent);
                            const entt::entity clone_batch = m_impl->render_registry.create();
                            m_impl->render_registry.emplace<RenderPropBatchComponent>(clone_batch, src_pc);
                            if (src_eye) {
                                m_impl->render_registry.emplace<RenderPropEyeComponent>(clone_batch, *src_eye);
                            }
                            m_impl->render_registry.emplace<CullBoundsComponent>(clone_batch, src_cb);
                            m_impl->render_registry.emplace<DynamicEntityLinkComponent>(clone_batch, clone_state);
                            clone_vec.push_back(clone_batch);
                        }
                    }
                }
            }
            if (state_ent == entt::null) continue;
            auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(state_ent);
            st.active_model = dt.model_matrix;
            st.active_visible = dt.visible;
            st.active_body_group = dt.body_group;
            if (dt.visible) {
                const glm::quat q = glm::quat_cast(glm::mat3(dt.model_matrix));
                const float q_len2 = glm::dot(q, q);
                const glm::quat q_norm =
                    (q_len2 > 1e-12f) ? (q * (1.0f / std::sqrt(q_len2))) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                st.active_pos = glm::vec3(dt.model_matrix[3]);
                st.active_quat = glm::vec4(q_norm.x, q_norm.y, q_norm.z, q_norm.w);
            }
            if (!st.dirty) {
                st.dirty = true;
                m_impl->dirty_dynamic_entities.push_back(state_ent);
            }
        }

        // Reclaim despawned runtime NPC clones so RenderRegistry stays bounded over 24h+ soaks.
        if (!m_impl->dynamic_clone_batches.empty()) {
            bool any_removed = false;
            for (auto cl_it = m_impl->dynamic_clone_batches.begin(); cl_it != m_impl->dynamic_clone_batches.end();) {
                const uint32_t clone_id = cl_it->first;
                const entt::entity st_ent = m_impl->dynamic_entity_map.find(clone_id);
                bool keep = false;
                if (st_ent != entt::null && m_impl->render_registry.valid(st_ent)) {
                    const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(st_ent);
                    keep = st.dirty && st.active_visible;
                }
                if (keep) {
                    ++cl_it;
                } else {
                    for (entt::entity b_ent : cl_it->second) {
                        if (m_impl->render_registry.valid(b_ent)) {
                            m_impl->render_registry.destroy(b_ent);
                        }
                    }
                    if (st_ent != entt::null) {
                        if (m_impl->render_registry.valid(st_ent)) {
                            m_impl->render_registry.destroy(st_ent);
                        }
                        m_impl->dynamic_entity_map.erase(clone_id);
                        any_removed = true;
                    }
                    cl_it = m_impl->dynamic_clone_batches.erase(cl_it);
                }
            }
            if (any_removed) {
                std::erase_if(m_impl->dirty_dynamic_entities,
                              [&](entt::entity e) { return !m_impl->render_registry.valid(e); });
            }
        }

        // Collect visible dynamic brush entity batches via pure EnTT RenderRegistry (world-space AABB culling)
        auto dyn_world_view =
            m_impl->render_registry
                .view<const RenderWorldBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, b, cb, link] : dyn_world_view.each()) {
            if (b.index_count == 0 || link.state_entity == entt::null) continue;
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            glm::vec3 w_min{}, w_max{};
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, w_min, w_max);
            if (cb.is_3d_skybox) {
                if (camera.debug_no_sky3d) continue;
                if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(w_min, w_max)) continue;
                if (b.is_water)
                    sky3d_water.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::Opaque)
                    vis.sky3d_opaque.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::AlphaTest)
                    vis.sky3d_alpha_test.push_back(ent);
                else
                    vis.sky3d_translucent.push_back(ent);
            } else {
                if (!world_frustum.intersects_aabb(w_min, w_max)) continue;
                if (b.is_water)
                    world_water.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::Opaque)
                    vis.world_opaque.push_back(ent);
                else if (b.pass_kind == scene::RenderPassKind::AlphaTest)
                    vis.world_alpha_test.push_back(ent);
                else
                    vis.world_translucent.push_back(ent);
            }
        }

        // Collect visible static prop batches via SoA SIMD frustum culling (no try_get<DynamicEntityLinkComponent>).
        if (!camera.debug_no_sky3d && m_impl->static_sky3d_prop_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_prop_cull;
            soa.cull(sky3d_frustum_ptr, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                if (prop_culled_by_model_detail(true, false, b_min, b_max)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 0u)
                    sky3d_prop_opaque.push_back(ent);
                else if (kind == 1u)
                    sky3d_prop_alpha_test.push_back(ent);
                else if (gfx.particle_detail != QualityLevel::Low)
                    sky3d_prop_translucent.push_back(ent);
            });
        }
        if (m_impl->static_prop_cull.size() > 0) {
            const auto& soa = m_impl->static_prop_cull;
            soa.cull(&world_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const int32_t cl = soa.cluster[idx];
                if (use_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cl)) return;
                const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                if (prop_culled_by_model_detail(false, false, b_min, b_max)) return;
                const entt::entity ent = soa.entities[idx];
                const uint8_t kind = soa.pass_kind[idx];
                if (kind == 0u)
                    world_prop_opaque.push_back(ent);
                else if (kind == 1u)
                    world_prop_alpha_test.push_back(ent);
                else
                    world_prop_translucent.push_back(ent);
            });
        }
        // Collect visible dynamic prop batches via dedicated DynamicEntityLinkComponent view.
        auto dyn_prop_view =
            m_impl->render_registry
                .view<const RenderPropBatchComponent, CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, pb, cb, link] : dyn_prop_view.each()) {
            if (pb.index_count == 0 || link.state_entity == entt::null) continue;
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            if (st.is_rope && st.skeleton_index < m_impl->skeletons.size()) {
                const auto& bones = m_impl->skeletons[st.skeleton_index].bones;
                const auto it = rope_lookup.find(st.entity_id);
                const physics::RopePose* rope = it == rope_lookup.end() ? nullptr : it->second;
                glm::vec3 low(std::numeric_limits<float>::max());
                glm::vec3 high(std::numeric_limits<float>::lowest());
                for (size_t i = 0u; i < bones.size(); ++i) {
                    const glm::vec3 point = rope && rope->node_count == bones.size() ? rope->points[i] : bones[i].pos;
                    low = glm::min(low, point);
                    high = glm::max(high, point);
                }
                // Width is clamped to 24 by the scene builder; pad by the maximum tube radius.
                cb.bounds_min = low - glm::vec3(12.0f);
                cb.bounds_max = high + glm::vec3(12.0f);
                cb.sort_center = (low + high) * 0.5f;
            }
            if (pb.body_part_index != scene::k_invalid_index && pb.body_part_model_count > 1u &&
                pb.body_part_base > 0u) {
                const uint32_t active_sub = (st.active_body_group / pb.body_part_base) % pb.body_part_model_count;
                if (active_sub != pb.sub_model_index) continue;
            }
            glm::vec3 b_min = cb.bounds_min;
            glm::vec3 b_max = cb.bounds_max;
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
            if (cb.is_3d_skybox) {
                if (camera.debug_no_sky3d || prop_culled_by_model_detail(true, true, b_min, b_max)) continue;
                if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(b_min, b_max)) continue;
                if (pb.pass_kind == scene::RenderPassKind::Opaque)
                    sky3d_prop_opaque.push_back(ent);
                else if (pb.pass_kind == scene::RenderPassKind::AlphaTest)
                    sky3d_prop_alpha_test.push_back(ent);
                else if (gfx.particle_detail != QualityLevel::Low)
                    sky3d_prop_translucent.push_back(ent);
            } else {
                if (prop_culled_by_model_detail(false, true, b_min, b_max)) continue;
                if (!world_frustum.intersects_aabb(b_min, b_max)) continue;
                if (pb.pass_kind == scene::RenderPassKind::Opaque)
                    world_prop_opaque.push_back(ent);
                else if (pb.pass_kind == scene::RenderPassKind::AlphaTest)
                    world_prop_alpha_test.push_back(ent);
                else
                    world_prop_translucent.push_back(ent);
            }
        }

        if (gfx.particle_detail == QualityLevel::Low) {
            vis.sky3d_translucent.clear();
        }

        // Update dynamic env_sprite states and collect visible sprites via pure EnTT RenderRegistry
        for (entt::entity sp_ent : m_impl->dirty_sprites) {
            auto& sc = m_impl->render_registry.get<RenderSpriteComponent>(sp_ent);
            sc.active_pos = sc.default_pos;
            sc.active_color = sc.default_color;
            sc.active_alpha = sc.default_alpha;
            sc.active_scale = sc.default_scale;
            sc.active_visible = sc.default_visible;
            sc.active_render_mode = sc.default_render_mode;
            sc.dirty = false;
        }
        m_impl->dirty_sprites.clear();
        if (atmosphere && !atmosphere->sprites.empty()) {
            for (const auto& ds : atmosphere->sprites) {
                const auto it = m_impl->sprite_entity_map.find(ds.entity_id);
                if (it == m_impl->sprite_entity_map.end()) continue;
                auto& sc = m_impl->render_registry.get<RenderSpriteComponent>(it->second);
                sc.active_pos = ds.world_pos;
                sc.active_color = ds.color;
                sc.active_alpha = ds.alpha;
                sc.active_scale = ds.scale;
                sc.active_visible = ds.visible;
                sc.active_render_mode = ds.render_mode;
                if (!sc.dirty) {
                    sc.dirty = true;
                    m_impl->dirty_sprites.push_back(it->second);
                }
            }
        }
        if (gfx.particle_detail != QualityLevel::Low) {
            auto sprite_view = m_impl->render_registry.view<const RenderSpriteComponent, const CullBoundsComponent>();
            for (auto [ent, sc, cb] : sprite_view.each()) {
                if (!sc.active_visible || sc.active_alpha <= 1e-4f || sc.active_scale <= 1e-4f) continue;
                const float rad = 0.5f * std::max(sc.base_width, sc.base_height) * sc.active_scale;
                const glm::vec3 s_min = sc.active_pos - glm::vec3(rad);
                const glm::vec3 s_max = sc.active_pos + glm::vec3(rad);
                if (cb.is_3d_skybox) {
                    if (camera.debug_no_sky3d) continue;
                    if (sky3d_frustum_ptr && !sky3d_frustum_ptr->intersects_aabb(s_min, s_max)) continue;
                    sky3d_sprites.push_back(ent);
                } else {
                    if (use_pvs && cb.cluster >= 0 && !cs.visibility.is_cluster_visible(cam_cluster, cb.cluster))
                        continue;
                    if (gfx.particle_detail == QualityLevel::Medium) {
                        const glm::vec3 delta = sc.active_pos - camera.origin;
                        if (glm::dot(delta, delta) > (2048.0f * 2048.0f)) continue;
                    }
                    if (!world_frustum.intersects_aabb(s_min, s_max)) continue;
                    world_sprites.push_back(ent);
                }
            }
        }
    }

    const bool has_sky3d_draws =
        !camera.debug_no_sky3d && m_impl->has_scene &&
        (!vis.sky3d_opaque.empty() || !vis.sky3d_alpha_test.empty() || !vis.sky3d_translucent.empty() ||
         !sky3d_water.empty() || !sky3d_sprites.empty() || !sky3d_prop_opaque.empty() ||
         !sky3d_prop_alpha_test.empty() || !sky3d_prop_translucent.empty());
    const float world_max_depth = has_sky3d_draws ? 0.899f : 1.0f;

    const auto hdr_refract =
        m_impl->hdr_refract_tex.is_valid() ? rhi->get_vk_texture(m_impl->hdr_refract_tex) : rhi::vk::VkTextureInfo{};
    const auto refl_color =
        m_impl->refl_color_tex.is_valid() ? rhi->get_vk_texture(m_impl->refl_color_tex) : rhi::vk::VkTextureInfo{};
    const auto refl_depth =
        m_impl->refl_depth_tex.is_valid() ? rhi->get_vk_texture(m_impl->refl_depth_tex) : rhi::vk::VkTextureInfo{};
    const bool has_water_draws = m_impl->has_scene && (!world_water.empty() || !sky3d_water.empty()) &&
                                 (simple_water || hdr_refract.image != VK_NULL_HANDLE);
    // Refract surfaces sample the opaque scene even when no Water batch is visible.
    auto has_refract = [&]<typename Batch>(const auto& entities) {
        return std::any_of(entities.begin(), entities.end(), [&](entt::entity e) {
            const auto idx = m_impl->render_registry.get<Batch>(e).material_index;
            return idx < m_impl->gpu_materials.size() &&
                   (m_impl->gpu_materials[idx].base_flags & k_mat_flag_refract) != 0u;
        });
    };
    const bool need_refraction =
        hdr_refract.image != VK_NULL_HANDLE &&
        ((has_water_draws && !simple_water) ||
         (m_impl->scene_has_refract &&
          (has_refract.operator()<RenderWorldBatchComponent>(vis.world_translucent) ||
           has_refract.operator()<RenderPropBatchComponent>(world_prop_translucent) ||
           (has_sky3d_draws && (has_refract.operator()<RenderWorldBatchComponent>(vis.sky3d_translucent) ||
                                has_refract.operator()<RenderPropBatchComponent>(sky3d_prop_translucent))))));

    // Phase 2: Pick single dominant horizontal above-water plane for planar reflection (skipped when WaterDetail::RayTraced is active on RT hardware).
    const bool skip_planar_for_rt = (gfx.water_detail == WaterDetail::RayTraced) && rhi->supports_ray_tracing() &&
                                    m_impl->rt_scene.has_valid_tlas();
    bool has_planar_refl = false;
    float dominant_plane_z = 0.0f;
    float best_water_area = 1.0f;
    if (has_water_draws && !simple_water && !skip_planar_for_rt && refl_color.image != VK_NULL_HANDLE &&
        refl_depth.image != VK_NULL_HANDLE && m_impl->vk_refl_world_cull_back_pipe != VK_NULL_HANDLE &&
        m_impl->vk_refl_world_no_cull_pipe != VK_NULL_HANDLE && m_impl->vk_refl_prop_cull_back_pipe != VK_NULL_HANDLE &&
        m_impl->vk_refl_prop_no_cull_pipe != VK_NULL_HANDLE && m_impl->vk_refl_skybox_pipe != VK_NULL_HANDLE) {
        for (entt::entity e : world_water) {
            const auto& b = m_impl->render_registry.get<RenderWorldBatchComponent>(e);
            if (!b.is_horizontal_water || b.water_approx_area <= best_water_area) continue;
            float plane_z = b.water_plane_z;
            if (const auto* link = m_impl->render_registry.try_get<DynamicEntityLinkComponent>(e);
                link && link->state_entity != entt::null) {
                plane_z += m_impl->render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_pos.z;
            }
            if (plane_z < camera.origin.z - 1.0f) {
                best_water_area = b.water_approx_area;
                dominant_plane_z = plane_z;
                has_planar_refl = true;
            }
        }
    }

    // Build exact mirrored view-projection matrices (worldView * reflectZ keeps screen X/Y aligned on z=planeZ)
    glm::mat4 refl_view_proj(1.0f);
    glm::mat4 refl_sky2d_view_proj(1.0f);
    glm::mat4 refl_sky3d_view_proj(1.0f);
    auto& refl_world_opaque = m_impl->scratch_refl_world_opaque;
    auto& refl_world_alpha_test = m_impl->scratch_refl_world_alpha_test;
    auto& refl_prop_opaque = m_impl->scratch_refl_prop_opaque;
    auto& refl_prop_alpha_test = m_impl->scratch_refl_prop_alpha_test;
    auto& refl_sky3d_opaque = m_impl->scratch_refl_sky3d_opaque;
    auto& refl_sky3d_alpha_test = m_impl->scratch_refl_sky3d_alpha_test;
    auto& refl_sky3d_prop_opaque = m_impl->scratch_refl_sky3d_prop_opaque;
    auto& refl_sky3d_prop_alpha_test = m_impl->scratch_refl_sky3d_prop_alpha_test;
    refl_world_opaque.clear();
    refl_world_alpha_test.clear();
    refl_prop_opaque.clear();
    refl_prop_alpha_test.clear();
    refl_sky3d_opaque.clear();
    refl_sky3d_alpha_test.clear();
    refl_sky3d_prop_opaque.clear();
    refl_sky3d_prop_alpha_test.clear();

    glm::vec3 refl_cam_pos(camera.origin);
    float refl_sky_plane_z = 0.0f;
    bool has_refl_sky_plane = false;
    if (has_planar_refl) {
        refl_cam_pos = glm::vec3(camera.origin.x, camera.origin.y, 2.0f * dominant_plane_z - camera.origin.z);
        const glm::mat4 refl_mat = make_reflect_z_matrix(dominant_plane_z);
        refl_view_proj = world_proj * (world_view * refl_mat);
        refl_sky2d_view_proj = sky2d_proj * (sky2d_view * make_reflect_z_matrix(0.0f));
        const scene::FrustumPlanes refl_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(refl_view_proj);

        const auto& cs = m_impl->cull_scene;
        // PVS-cull from the reflected camera cluster when inside valid BSP leaves; fall back to frustum if outside.
        const int32_t refl_cluster = camera.debug_no_pvs ? -1 : cs.find_cluster_for_point(refl_cam_pos);
        const bool use_refl_pvs = !camera.debug_no_pvs && refl_cluster >= 0 && !cs.visibility.is_empty();

        const bool has_sky3d = cs.skybox_3d.has_value() && !camera.debug_no_sky3d;
        scene::FrustumPlanes refl_sky3d_frustum{};
        if (has_sky3d) {
            refl_sky_plane_z = cs.skybox_3d->origin.z + (dominant_plane_z / sky_scale);
            has_refl_sky_plane = true;
            refl_sky3d_view_proj = sky3d_proj * (sky3d_view * make_reflect_z_matrix(refl_sky_plane_z));
            refl_sky3d_frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(refl_sky3d_view_proj);
        }

        // Cull static world batches for reflection pass via SoA SIMD frustum culling.
        auto& cull_bits = m_impl->scratch_cull_bits;
        if (has_sky3d && m_impl->static_sky3d_world_cull.size() > 0) {
            const auto& soa = m_impl->static_sky3d_world_cull;
            soa.cull(&refl_sky3d_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const uint8_t kind = soa.pass_kind[idx];
                if (kind > 1u || soa.bounds.max_z[idx] < refl_sky_plane_z - 2.0f) return;
                if (kind == 0u)
                    refl_sky3d_opaque.push_back(soa.entities[idx]);
                else
                    refl_sky3d_alpha_test.push_back(soa.entities[idx]);
            });
        }
        if (m_impl->static_world_cull.size() > 0) {
            const auto& soa = m_impl->static_world_cull;
            soa.cull(&refl_frustum, cull_bits);
            soa.for_each_visible(cull_bits, [&](size_t idx) {
                const uint8_t kind = soa.pass_kind[idx];
                if (kind > 1u || soa.bounds.max_z[idx] < dominant_plane_z - 2.0f) return;
                const int32_t cl = soa.cluster[idx];
                if (use_refl_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(refl_cluster, cl)) return;
                if (kind == 0u)
                    refl_world_opaque.push_back(soa.entities[idx]);
                else
                    refl_world_alpha_test.push_back(soa.entities[idx]);
            });
        }
        auto refl_dyn_world_view =
            m_impl->render_registry
                .view<const RenderWorldBatchComponent, const CullBoundsComponent, const DynamicEntityLinkComponent>();
        for (auto [ent, b, cb, link] : refl_dyn_world_view.each()) {
            if (b.index_count == 0 || b.is_water || b.pass_kind == scene::RenderPassKind::Translucent ||
                link.state_entity == entt::null) {
                continue;
            }
            const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
            if (!st.active_visible) continue;
            glm::vec3 b_min = cb.bounds_min;
            glm::vec3 b_max = cb.bounds_max;
            math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
            if (cb.is_3d_skybox) {
                if (!has_sky3d || !refl_sky3d_frustum.intersects_aabb(b_min, b_max)) continue;
                if (b_max.z < refl_sky_plane_z - 2.0f) continue;
                if (b.pass_kind == scene::RenderPassKind::Opaque)
                    refl_sky3d_opaque.push_back(ent);
                else
                    refl_sky3d_alpha_test.push_back(ent);
            } else {
                if (b_max.z < dominant_plane_z - 2.0f) continue;
                if (!refl_frustum.intersects_aabb(b_min, b_max)) continue;
                if (b.pass_kind == scene::RenderPassKind::Opaque)
                    refl_world_opaque.push_back(ent);
                else
                    refl_world_alpha_test.push_back(ent);
            }
        }
        if (gfx.water_detail == WaterDetail::ReflectAll ||
            (gfx.water_detail == WaterDetail::RayTraced && !rhi->supports_ray_tracing())) {
            if (has_sky3d && m_impl->static_sky3d_prop_cull.size() > 0) {
                const auto& soa = m_impl->static_sky3d_prop_cull;
                soa.cull(&refl_sky3d_frustum, cull_bits);
                soa.for_each_visible(cull_bits, [&](size_t idx) {
                    const uint8_t kind = soa.pass_kind[idx];
                    if (kind > 1u || soa.bounds.max_z[idx] < refl_sky_plane_z - 2.0f) return;
                    const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                    const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                    if (prop_culled_by_model_detail(true, false, b_min, b_max)) return;
                    if (kind == 0u)
                        refl_sky3d_prop_opaque.push_back(soa.entities[idx]);
                    else
                        refl_sky3d_prop_alpha_test.push_back(soa.entities[idx]);
                });
            }
            if (m_impl->static_prop_cull.size() > 0) {
                const auto& soa = m_impl->static_prop_cull;
                soa.cull(&refl_frustum, cull_bits);
                soa.for_each_visible(cull_bits, [&](size_t idx) {
                    const uint8_t kind = soa.pass_kind[idx];
                    if (kind > 1u || soa.bounds.max_z[idx] < dominant_plane_z - 2.0f) return;
                    const int32_t cl = soa.cluster[idx];
                    if (use_refl_pvs && cl >= 0 && !cs.visibility.is_cluster_visible(refl_cluster, cl)) return;
                    const glm::vec3 b_min(soa.bounds.min_x[idx], soa.bounds.min_y[idx], soa.bounds.min_z[idx]);
                    const glm::vec3 b_max(soa.bounds.max_x[idx], soa.bounds.max_y[idx], soa.bounds.max_z[idx]);
                    if (prop_culled_by_model_detail(false, false, b_min, b_max)) return;
                    if (kind == 0u)
                        refl_prop_opaque.push_back(soa.entities[idx]);
                    else
                        refl_prop_alpha_test.push_back(soa.entities[idx]);
                });
            }
            auto refl_dyn_prop_view =
                m_impl->render_registry.view<const RenderPropBatchComponent, const CullBoundsComponent,
                                             const DynamicEntityLinkComponent>();
            for (auto [ent, pb, cb, link] : refl_dyn_prop_view.each()) {
                if (pb.index_count == 0 || pb.pass_kind == scene::RenderPassKind::Translucent ||
                    link.state_entity == entt::null) {
                    continue;
                }
                const auto& st = m_impl->render_registry.get<DynamicEntityStateComponent>(link.state_entity);
                if (!st.active_visible) continue;
                if (pb.body_part_index != scene::k_invalid_index && pb.body_part_model_count > 1u &&
                    pb.body_part_base > 0u) {
                    const uint32_t active_sub = (st.active_body_group / pb.body_part_base) % pb.body_part_model_count;
                    if (active_sub != pb.sub_model_index) continue;
                }
                glm::vec3 b_min = cb.bounds_min;
                glm::vec3 b_max = cb.bounds_max;
                math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, b_min, b_max);
                if (cb.is_3d_skybox) {
                    if (!has_sky3d || prop_culled_by_model_detail(true, true, b_min, b_max) ||
                        !refl_sky3d_frustum.intersects_aabb(b_min, b_max))
                        continue;
                    if (b_max.z < refl_sky_plane_z - 2.0f) continue;
                    if (pb.pass_kind == scene::RenderPassKind::Opaque)
                        refl_sky3d_prop_opaque.push_back(ent);
                    else
                        refl_sky3d_prop_alpha_test.push_back(ent);
                } else {
                    if (b_max.z < dominant_plane_z - 2.0f) continue;
                    if (prop_culled_by_model_detail(false, true, b_min, b_max)) continue;
                    if (!refl_frustum.intersects_aabb(b_min, b_max)) continue;
                    if (pb.pass_kind == scene::RenderPassKind::Opaque)
                        refl_prop_opaque.push_back(ent);
                    else
                        refl_prop_alpha_test.push_back(ent);
                }
            }
        }
    }

    // Assemble GPU clustered light buffer:
    //   [0 .. nonBakedCount)             = dynamic non-baked point/spot lights (never truncated by >1024 baked lights)
    //   [nonBakedCount .. dirOffset)     = baked static point/spot lights (skipped immediately by world/water shaders)
    //   [dirOffset .. dirOffset+dirCnt)  = directional lights (evaluated globally)
    auto& gpu_lights = m_impl->scratch_gpu_lights;
    auto& dir_lights = m_impl->scratch_dir_lights;
    gpu_lights.clear();
    dir_lights.clear();
    std::vector<uint32_t> light_cookie_bindless;
    uint32_t non_baked_point_spot_count = 0u;
    if (m_impl->has_scene) {
        auto push_light = [&](const glm::vec3& pos, const glm::vec3& dir, const glm::vec3& linear_color,
                              float intensity, float radius, uint8_t kind, uint32_t flags, float c_attn, float l_attn,
                              float q_attn, float stop_dot, float stop_dot2, bool count_non_baked) {
            if ((flags & ecs::k_light_flag_enabled) == 0u || intensity <= 1e-5f) return;
            GpuLightDataGpu gl{};
            gl.position = (kind == k_light_type_directional) ? dir : pos;
            gl.radius = (kind == k_light_type_directional) ? 0.0f : radius;
            gl.color = linear_color * intensity;
            gl.type = static_cast<uint32_t>(kind);
            gl.spot_dir = dir;
            gl.flags = flags;
            gl.constant_attn = c_attn;
            gl.linear_attn = l_attn;
            gl.quadratic_attn = q_attn;
            gl.packed_spot_dots = pack_half2(stop_dot, stop_dot2);
            if (kind == k_light_type_directional) {
                if (dir_lights.size() < k_max_directional_lights) {
                    dir_lights.push_back(gl);
                }
            } else if (gpu_lights.size() < k_max_gpu_lights) {
                gpu_lights.push_back(gl);
                if (count_non_baked) {
                    non_baked_point_spot_count += 1u;
                }
            }
        };

        if (atmosphere && atmosphere->has_lights_override) {
            // Partition non-baked lights first so [0 .. non_baked_point_spot_count) is strictly non-baked.
            for (const auto& dl : atmosphere->lights) {
                if ((dl.flags & ecs::k_light_flag_baked_in_lightmap) != 0u) continue;
                push_light(dl.position, dl.direction, dl.linear_color, dl.intensity, dl.radius, dl.kind, dl.flags,
                           dl.constant_attn, dl.linear_attn, dl.quadratic_attn, dl.stop_dot, dl.stop_dot2, true);
            }
            for (const auto& dl : atmosphere->lights) {
                if ((dl.flags & ecs::k_light_flag_baked_in_lightmap) == 0u) continue;
                push_light(dl.position, dl.direction, dl.linear_color, dl.intensity, dl.radius, dl.kind, dl.flags,
                           dl.constant_attn, dl.linear_attn, dl.quadratic_attn, dl.stop_dot, dl.stop_dot2, false);
            }
        } else {
            auto dyn_light_view = m_impl->render_registry.view<const RenderLightComponent, const DynamicLightTag>();
            for (auto [ent, rl] : dyn_light_view.each()) {
                if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u) continue;
                if (rl.is_directional) {
                    if (dir_lights.size() < k_max_directional_lights) dir_lights.push_back(rl.gpu);
                } else if ((rl.gpu.flags & ecs::k_light_flag_baked_in_lightmap) == 0u &&
                           gpu_lights.size() < k_max_gpu_lights) {
                    gpu_lights.push_back(rl.gpu);
                    non_baked_point_spot_count += 1u;
                }
            }
            for (auto [ent, rl] : dyn_light_view.each()) {
                if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u || rl.is_directional) continue;
                if ((rl.gpu.flags & ecs::k_light_flag_baked_in_lightmap) != 0u &&
                    gpu_lights.size() < k_max_gpu_lights) {
                    gpu_lights.push_back(rl.gpu);
                }
            }
        }
        // Append env_projectedtexture spotlights BEFORE static_light_view to preserve [0 .. nonBakedCount) invariant.
        light_cookie_bindless.assign(gpu_lights.size(), 0xFFFFu);
        if (!m_impl->projected_textures.empty()) {
            for (const auto& pt : m_impl->projected_textures) {
                if (!pt.starts_on || pt.intensity <= 1e-4f || gpu_lights.size() >= k_max_gpu_lights) continue;
                GpuLightDataGpu gl{};
                gl.position = pt.origin;
                gl.radius = pt.range;
                gl.color = pt.linear_color * pt.intensity;
                gl.type = k_light_type_spot;
                gl.spot_dir = pt.direction;
                gl.flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic | ecs::k_light_flag_projected_tex;
                if (pt.enable_shadows) gl.flags |= ecs::k_light_flag_casts_shadow;
                gl.constant_attn = 0.0f;
                gl.linear_attn = 0.0f;
                gl.quadratic_attn = 1.0f;
                gl.packed_spot_dots = pack_half2(pt.cos_half_inner, pt.cos_half_outer);
                gpu_lights.push_back(gl);
                light_cookie_bindless.push_back(pt.cookie_bindless);
                non_baked_point_spot_count += 1u;
            }
        }
        // Inject optional per-map override extra_lights as non-baked dynamic lights (before static_light_view).
        if (m_impl->map_override.has_value()) {
            for (const auto& xl : m_impl->map_override->extra_lights) {
                const uint32_t kind = static_cast<uint32_t>(xl.kind);
                uint32_t flags = ecs::k_light_flag_enabled | ecs::k_light_flag_dynamic;
                if (xl.casts_shadow) flags |= ecs::k_light_flag_casts_shadow;
                const glm::vec3 dir =
                    (glm::length(xl.direction) > 1e-4f) ? glm::normalize(xl.direction) : glm::vec3(0.0f, 0.0f, -1.0f);
                const float stop_dot = std::cos(glm::radians(std::clamp(xl.inner_cone_deg, 0.0f, 89.0f)));
                const float stop_dot2 = std::cos(glm::radians(std::clamp(xl.outer_cone_deg, 0.0f, 90.0f)));
                const size_t before = gpu_lights.size();
                push_light(xl.origin, dir, math::srgb_to_linear(xl.color_srgb), xl.intensity, xl.radius,
                           static_cast<uint8_t>(kind), flags, 0.0f, 0.0f, 1.0f, stop_dot, stop_dot2, true);
                if (gpu_lights.size() > before) light_cookie_bindless.push_back(0xFFFFu);
            }
        }
        auto static_light_view = m_impl->render_registry.view<const RenderLightComponent, const StaticLightTag>();
        for (auto [ent, rl] : static_light_view.each()) {
            if (!rl.starts_on || (rl.gpu.flags & ecs::k_light_flag_enabled) == 0u) continue;
            if (rl.is_directional) {
                if (dir_lights.size() < k_max_directional_lights) dir_lights.push_back(rl.gpu);
            } else if (gpu_lights.size() < k_max_gpu_lights) {
                gpu_lights.push_back(rl.gpu);
                light_cookie_bindless.push_back(0xFFFFu);
            }
        }
    }
    if (!clustered_lights_enabled) {
        // Low / Medium Lighting: upload directional lights only (dirOffset = 0, nonBaked = 0)
        // so hero NPCs/props keep directional sunlight while skipping cluster_build & cluster_cull.
        gpu_lights.clear();
        non_baked_point_spot_count = 0u;
    }
    const uint32_t max_non_dir = k_max_gpu_lights - static_cast<uint32_t>(dir_lights.size());
    if (gpu_lights.size() > max_non_dir) {
        gpu_lights.resize(max_non_dir);
        non_baked_point_spot_count = std::min(non_baked_point_spot_count, max_non_dir);
    }
    const uint32_t dir_light_offset = static_cast<uint32_t>(gpu_lights.size());
    const uint32_t dir_light_count = static_cast<uint32_t>(dir_lights.size());
    for (const auto& dl : dir_lights) {
        gpu_lights.push_back(dl);
    }
    const uint32_t total_gpu_lights = static_cast<uint32_t>(gpu_lights.size());
    const bool debug_clusters = clustered_lights_enabled && atmosphere && atmosphere->debug_clusters;

    // Resolve active sun parameters (scene sun_light + optional per-map override).
    bool has_active_sun = false;
    glm::vec3 active_sun_dir(0.0f, 0.0f, 1.0f);
    glm::vec3 active_sun_color(1.0f, 0.96f, 0.9f);
    float active_sun_intensity = 0.0f;
    if (m_impl->has_scene && m_impl->cull_scene.sun_light.has_value()) {
        const auto& sun = *m_impl->cull_scene.sun_light;
        active_sun_dir = sun.dir_to_sun;
        active_sun_color = sun.linear_color;
        active_sun_intensity = sun.intensity;
        has_active_sun = (active_sun_intensity > 1e-4f);
    }
    if (m_impl->map_override.has_value()) {
        const auto& ov = *m_impl->map_override;
        if (ov.sun_dir_to_sun.has_value() && glm::length(*ov.sun_dir_to_sun) > 1e-4f) {
            active_sun_dir = glm::normalize(*ov.sun_dir_to_sun);
        }
        if (ov.sun_color_srgb.has_value()) {
            active_sun_color = math::srgb_to_linear(*ov.sun_color_srgb);
        }
        if (ov.sun_intensity.has_value()) {
            active_sun_intensity = *ov.sun_intensity;
            has_active_sun = (active_sun_intensity > 1e-4f);
        }
    }

    // Build shadow atlas slots (sun CSM + top-N deterministic local spot lights) BEFORE uploading fg & lights.
    const bool want_rt_contact = (gfx.shadow_quality == ShadowQuality::RtContact);
    const bool want_rt_water = (gfx.water_detail == WaterDetail::RayTraced);
    const bool want_rt_materials = gfx.rt_material_reflections;
    const bool want_rt_ddgi = (gfx.ddgi_quality != DdgiQuality::Off);
    const bool has_rt_hw = rhi->supports_ray_tracing();
    if ((want_rt_contact || want_rt_water || want_rt_materials || want_rt_ddgi) && !has_rt_hw &&
        !m_impl->rt_fallback_warned) {
        log::warn(
            "Hardware RT requested but GPU lacks VK_KHR_ray_tracing_pipeline; falling back to raster/planar/cubemap");
        m_impl->rt_fallback_warned = true;
    }
    const bool effective_rt_contact = want_rt_contact && has_rt_hw;
    const bool effective_ss_contact = (gfx.shadow_quality == ShadowQuality::Contact) || (want_rt_contact && !has_rt_hw);
    bool rt_contact_active =
        m_impl->has_scene && has_active_sun && effective_rt_contact && m_impl->rt_scene.has_valid_tlas();
    bool rt_materials_active = m_impl->has_scene && want_rt_materials && has_rt_hw && m_impl->rt_scene.has_valid_tlas();
    bool rt_water_active = m_impl->has_scene && m_impl->scene_has_water && !world_water.empty() && want_rt_water &&
                           has_rt_hw && m_impl->rt_scene.has_valid_tlas();
    const bool rt_half_res = (gfx.water_reflection_quality == WaterReflectionQuality::Medium);
    const auto [rt_refl_w, rt_refl_h] =
        rt_half_res ? rt_detail::compute_half_res_extent(rw, rh) : std::pair<uint32_t, uint32_t>{ rw, rh };

    const bool ddgi_latched_failed =
        m_impl->ddgi_failed_quality.has_value() && *m_impl->ddgi_failed_quality == gfx.ddgi_quality;
    if (want_rt_ddgi && has_rt_hw && !ddgi_latched_failed &&
        (!m_impl->ddgi_volume.is_ready() || !m_impl->rt_pipeline.is_initialized())) {
        rhi->wait_idle();
        if (auto dr = m_impl->ensure_ddgi_resources(); !dr) {
            m_impl->ddgi_failed_quality = gfx.ddgi_quality;
            log::warn("Failed to initialize DDGI resources ({}); disabling DDGI until quality or scene changes",
                      dr.error().message);
        }
    } else if (!want_rt_ddgi && m_impl->ddgi_volume.is_ready()) {
        rhi->wait_idle();
        (void)m_impl->ensure_ddgi_resources();
    }

    if (rt_contact_active || rt_materials_active || rt_water_active) {
        if (auto rr = m_impl->ensure_rt_resources(rw, rh, rt_refl_w, rt_refl_h, rt_materials_active); !rr) {
            log::warn("Failed to initialize RT pipeline resources ({}); disabling RT for this frame",
                      rr.error().message);
            rt_contact_active = false;
            rt_materials_active = false;
            rt_water_active = false;
        }
    } else if (m_impl->rt_targets_allocated) {
        rhi->wait_idle();
        m_impl->destroy_rt_resources(m_impl->ddgi_volume.is_ready());
    }

    const bool ddgi_active = m_impl->has_scene && want_rt_ddgi && has_rt_hw && m_impl->rt_scene.has_valid_tlas() &&
                             m_impl->rt_pipeline.is_initialized() && m_impl->ddgi_volume.is_ready();
    const bool contact_depth =
        m_impl->has_scene && has_active_sun && effective_ss_contact && m_impl->shadow_atlas_tex.is_valid();
    const bool use_shadow_atlas =
        m_impl->has_scene &&
        (gfx.shadow_quality == ShadowQuality::Dynamic || gfx.shadow_quality == ShadowQuality::High) &&
        m_impl->shadow_atlas_tex.is_valid() && m_impl->shadow_atlas_size > 0u;
    const float ov_shadow_bias = m_impl->map_override ? m_impl->map_override->shadow_bias : 0.0012f;
    const uint32_t ov_max_shadow_lights = m_impl->map_override ? m_impl->map_override->max_shadow_lights : 6u;
    const float ov_csm_max_dist = m_impl->map_override ? m_impl->map_override->csm_max_distance : 3072.0f;
    const uint32_t tile_size = use_shadow_atlas ? (m_impl->shadow_atlas_size / k_shadow_atlas_tiles_x) : 0u;
    const float atlas_inv = use_shadow_atlas ? (1.0f / static_cast<float>(m_impl->shadow_atlas_size)) : 0.0f;
    const float tile_uv = use_shadow_atlas ? (1.0f / static_cast<float>(k_shadow_atlas_tiles_x)) : 0.0f;

    auto& shadow_slots = m_impl->scratch_shadow_slots;
    shadow_slots.clear();
    uint32_t sun_cascade_count = 0u;
    uint32_t sun_cascade_slot_offset = 0u;
    glm::vec4 csm_splits(512.0f, 1536.0f, ov_csm_max_dist, ov_csm_max_dist);

    // Clear shadow slot indices on every GPU light first so stale/excess lights safely stay unshadowed.
    for (auto& gl : gpu_lights) {
        gl.flags = ecs::pack_light_shadow_slot(gl.flags, ecs::k_invalid_shadow_slot);
    }

    // Contact reuses the shadow pipelines and binding for a single camera-space depth image.
    if (contact_depth) {
        ShadowSlotDataGpu slot{};
        slot.light_view_proj = world_view_proj;
        slot.uv_rect = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
        slot.params = world_view_proj * glm::vec4(glm::normalize(active_sun_dir) * 56.0f, 0.0f);
        shadow_slots.push_back(slot);
    }
    if (use_shadow_atlas) {
        if (has_active_sun) {
            sun_cascade_count = (gfx.shadow_quality == ShadowQuality::High) ? 3u : 2u;
            sun_cascade_slot_offset = static_cast<uint32_t>(shadow_slots.size());
            const float near_d = std::max(camera.z_near, 4.0f);
            const float splits[4] = {
                near_d,
                (sun_cascade_count == 3u) ? std::min(400.0f, ov_csm_max_dist * 0.25f)
                                          : std::min(600.0f, ov_csm_max_dist * 0.30f),
                (sun_cascade_count == 3u) ? std::min(1200.0f, ov_csm_max_dist * 0.55f) : ov_csm_max_dist,
                ov_csm_max_dist,
            };
            csm_splits = glm::vec4(splits[1], splits[2], splits[3], ov_csm_max_dist);

            for (uint32_t c = 0; c < sun_cascade_count; ++c) {
                const uint32_t tile_idx = static_cast<uint32_t>(shadow_slots.size());
                const uint32_t tx = tile_idx % k_shadow_atlas_tiles_x;
                const uint32_t ty = tile_idx / k_shadow_atlas_tiles_x;
                ShadowSlotDataGpu slot{};
                slot.light_view_proj = detail::build_ortho_csm_matrix(
                    camera.origin, basis, aspect, camera.fov43, splits[c], splits[c + 1], active_sun_dir, tile_size);
                slot.uv_rect =
                    glm::vec4(static_cast<float>(tx) * tile_uv, static_cast<float>(ty) * tile_uv, tile_uv, tile_uv);
                slot.params = glm::vec4(ov_shadow_bias * (1.0f + 0.35f * static_cast<float>(c)),
                                        2.0f + static_cast<float>(c) * 2.0f, atlas_inv, 0.0f);
                shadow_slots.push_back(slot);
            }
        }

        // Lightmaps already contain static occlusion. Only moving casters affect BSP and VHV receivers.
        for (uint32_t c = 0; c < sun_cascade_count; ++c) {
            auto slot = shadow_slots[c];
            const auto idx = static_cast<uint32_t>(shadow_slots.size());
            slot.uv_rect.x = static_cast<float>(idx % k_shadow_atlas_tiles_x) * tile_uv;
            slot.uv_rect.y = static_cast<float>(idx / k_shadow_atlas_tiles_x) * tile_uv;
            // Baked receivers do not cast into these tiles. Use a smaller bias so feet stay grounded.
            slot.params.x *= 0.125f;
            slot.params.y *= 0.125f;
            slot.params.w = std::bit_cast<float>(k_shadow_flag_dynamic_only);
            shadow_slots.push_back(slot);
        }

        // Deterministic top-N selection for local shadow-casting spotlights (nearest + brightest score).
        const uint32_t remaining_tiles = (k_shadow_atlas_capacity > shadow_slots.size())
                                             ? (k_shadow_atlas_capacity - static_cast<uint32_t>(shadow_slots.size()))
                                             : 0u;
        const uint32_t local_budget = std::min(ov_max_shadow_lights, remaining_tiles);
        if (local_budget > 0u) {
            struct SpotCandidate {
                uint32_t light_idx = 0u;
                float score = 0.0f;
            };
            std::vector<SpotCandidate> cands;
            for (uint32_t i = 0; i < dir_light_offset; ++i) {
                const auto& gl = gpu_lights[i];
                if (gl.type != k_light_type_spot) continue;
                if ((gl.flags & ecs::k_light_flag_enabled) == 0u) continue;
                if ((gl.flags & ecs::k_light_flag_baked_in_lightmap) != 0u) continue;
                const bool is_proj = (gl.flags & ecs::k_light_flag_projected_tex) != 0u;
                const bool wants_shadow = (gl.flags & ecs::k_light_flag_casts_shadow) != 0u ||
                                          (!is_proj && (gl.flags & ecs::k_light_flag_dynamic) != 0u);
                if (!wants_shadow) continue;
                const float dist = std::max(glm::length(gl.position - camera.origin), 1.0f);
                const float luma = glm::dot(gl.color, glm::vec3(0.2126f, 0.7152f, 0.0722f));
                cands.push_back({ i, luma / (dist * dist) });
            }
            std::sort(cands.begin(), cands.end(), [](const SpotCandidate& a, const SpotCandidate& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.light_idx < b.light_idx;
            });
            const uint32_t take = std::min(local_budget, static_cast<uint32_t>(cands.size()));
            for (uint32_t k = 0; k < take; ++k) {
                const uint32_t li = cands[k].light_idx;
                const uint32_t slot_idx = static_cast<uint32_t>(shadow_slots.size());
                const uint32_t tx = slot_idx % k_shadow_atlas_tiles_x;
                const uint32_t ty = slot_idx / k_shadow_atlas_tiles_x;
                auto& gl = gpu_lights[li];
                gl.flags = ecs::pack_light_shadow_slot(gl.flags | ecs::k_light_flag_casts_shadow, slot_idx);

                ShadowSlotDataGpu slot{};
                slot.light_view_proj =
                    build_spot_shadow_matrix(gl.position, gl.spot_dir, gl.radius, gl.packed_spot_dots);
                slot.uv_rect =
                    glm::vec4(static_cast<float>(tx) * tile_uv, static_cast<float>(ty) * tile_uv, tile_uv, tile_uv);
                uint32_t slot_flags_and_cookie = (0xFFFFu << 16u);
                if (li < light_cookie_bindless.size()) {
                    slot_flags_and_cookie = (light_cookie_bindless[li] & 0xFFFFu) << 16u;
                }
                float packed_w = 0.0f;
                std::memcpy(&packed_w, &slot_flags_and_cookie, sizeof(float));
                slot.params = glm::vec4(ov_shadow_bias * 1.5f, 1.5f, atlas_inv, packed_w);
                shadow_slots.push_back(slot);
            }
        }
    }

    // Allocate non-shadow projection slots (16..31) for env_projectedtexture lights that did not receive
    // a shadow atlas tile (enableshadows 0, shadows Off, or atlas full) so cookie projection still works.
    if (m_impl->has_scene && !m_impl->projected_textures.empty()) {
        for (uint32_t i = 0; i < dir_light_offset; ++i) {
            auto& gl = gpu_lights[i];
            if ((gl.flags & ecs::k_light_flag_projected_tex) == 0u) continue;
            if (ecs::unpack_light_shadow_slot(gl.flags) != ecs::k_invalid_shadow_slot) continue;
            if (shadow_slots.size() < k_shadow_atlas_capacity) {
                shadow_slots.resize(k_shadow_atlas_capacity);
            }
            if (shadow_slots.size() >= k_max_shadow_slots) break;
            const uint32_t slot_idx = static_cast<uint32_t>(shadow_slots.size());
            gl.flags &= ~ecs::k_light_flag_casts_shadow;
            gl.flags = ecs::pack_light_shadow_slot(gl.flags, slot_idx);
            ShadowSlotDataGpu slot{};
            slot.light_view_proj = build_spot_shadow_matrix(gl.position, gl.spot_dir, gl.radius, gl.packed_spot_dots);
            slot.uv_rect = glm::vec4(0.0f);
            const uint32_t cookie_bits =
                ((i < light_cookie_bindless.size() ? light_cookie_bindless[i] : 0xFFFFu) & 0xFFFFu) << 16u;
            float packed_w = 0.0f;
            std::memcpy(&packed_w, &cookie_bits, sizeof(float));
            slot.params = glm::vec4(0.0f, 0.0f, 0.0f, packed_w);
            shadow_slots.push_back(slot);
        }
    }

    const float cluster_z_near = std::max(camera.z_near, 1e-3f);
    const float cluster_z_far = std::max(camera.z_far, cluster_z_near + 1.0f);
    const float cluster_z_scale = static_cast<float>(k_cluster_z) / std::log(cluster_z_far / cluster_z_near);
    const float cluster_z_bias = -cluster_z_scale * std::log(cluster_z_near);

    // Build and upload per-frame FrameGlobals uniform buffer (fog, sky fog, time, camera, viewport, planar refl, sun, clip, cluster)
    FrameGlobalsGpu fg{};
    const float frame_time = atmosphere ? atmosphere->time_seconds : 0.0f;
    m_impl->current_frame_time = static_cast<double>(frame_time);
    const float frame_dt = atmosphere ? atmosphere->delta_time_seconds : 0.016f;
    fg.cam_pos_and_time = glm::vec4(camera.origin, frame_time);
    fg.cam_forward_and_dt = glm::vec4(basis.forward, frame_dt);
    float froxel_max_depth_f = 0.0f;
    if (gfx.volumetric_quality == VolumetricQuality::Froxel && m_impl->froxel_max_depth_tex.is_valid()) {
        std::memcpy(&froxel_max_depth_f, &m_impl->froxel_max_depth_bindless, sizeof(froxel_max_depth_f));
    }
    fg.viewport_and_sky_scale =
        glm::vec4(static_cast<float>(rw), static_cast<float>(rh), sky_scale, froxel_max_depth_f);
    fg.sky_cam_pos_and_flags = glm::vec4(sky_cam_pos, 0.0f);

    if (atmosphere && atmosphere->has_fog_override) {
        const auto& f = atmosphere->fog;
        fg.fog_color_and_start = glm::vec4(math::srgb_to_linear(f.color), f.start);
        fg.fog_color2_and_end = glm::vec4(math::srgb_to_linear(f.color2), f.end);
        fg.fog_dir_and_max_density = glm::vec4(f.dir, f.max_density);
        fg.fog_flags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.far_z);
    } else if (m_impl->has_scene && m_impl->cull_scene.fog_controller.has_value()) {
        const auto& f = *m_impl->cull_scene.fog_controller;
        fg.fog_color_and_start = glm::vec4(math::srgb_to_linear(f.color), f.start);
        fg.fog_color2_and_end = glm::vec4(math::srgb_to_linear(f.color2), f.end);
        fg.fog_dir_and_max_density = glm::vec4(f.dir, f.max_density);
        fg.fog_flags = glm::vec4(f.enabled ? 1.0f : 0.0f, f.blend ? 1.0f : 0.0f, f.radial ? 1.0f : 0.0f, f.far_z);
    }
    if (m_impl->has_scene && m_impl->cull_scene.skybox_3d.has_value()) {
        const auto& s = *m_impl->cull_scene.skybox_3d;
        fg.sky_fog_color_and_start = glm::vec4(math::srgb_to_linear(s.fog_color), s.fog_start);
        fg.sky_fog_color2_and_end = glm::vec4(math::srgb_to_linear(s.fog_color2), s.fog_end);
        fg.sky_fog_dir_and_max_dens = glm::vec4(s.fog_dir, s.fog_max_density);
        fg.sky_fog_flags =
            glm::vec4(s.fog_enabled ? 1.0f : 0.0f, s.fog_blend ? 1.0f : 0.0f, s.fog_radial ? 1.0f : 0.0f, 0.0f);
    }
    if (gfx.particle_detail == QualityLevel::Low) {
        fg.fog_flags.y = 0.0f;
        fg.fog_flags.z = 0.0f;
        fg.sky_fog_flags.y = 0.0f;
        fg.sky_fog_flags.z = 0.0f;
    } else if (gfx.particle_detail == QualityLevel::Medium) {
        fg.fog_flags.z = 0.0f;
        fg.sky_fog_flags.z = 0.0f;
    }
    const bool use_auto_exposure = clustered_lights_enabled && atmosphere && atmosphere->tonemap.auto_exposure &&
                                   m_impl->has_scene && m_impl->vk_exposure_pipe != VK_NULL_HANDLE;
    const bool exposure_reset_now =
        use_auto_exposure && (m_impl->exposure_needs_reset || atmosphere->tonemap.reset_exposure);
    bool run_exposure_now = false;
    float exposure_step_dt = frame_dt;
    if (use_auto_exposure) {
        m_impl->exposure_accum_dt += frame_dt;
        if (exposure_reset_now || (m_impl->exposure_frame_counter % 3u) == 0u) {
            run_exposure_now = true;
            exposure_step_dt = m_impl->exposure_accum_dt;
            m_impl->exposure_accum_dt = 0.0f;
        }
        m_impl->exposure_frame_counter += 1u;
    }
    fg.cam_forward_and_dt = glm::vec4(basis.forward, run_exposure_now ? exposure_step_dt : frame_dt);
    if (atmosphere) {
        fg.tonemap_params = glm::vec4(atmosphere->tonemap.auto_exposure_min, atmosphere->tonemap.auto_exposure_max,
                                      atmosphere->tonemap.tonemap_rate, atmosphere->tonemap.bloom_scale);
    }
    fg.planar_refl_params = glm::vec4(dominant_plane_z, has_planar_refl ? 1.0f : 0.0f, refl_sky_plane_z, 0.0f);
    fg.planar_refl_meta = glm::uvec4(has_planar_refl ? m_impl->refl_color_bindless : 0u, 0u, 0u, 0u);
    fg.planar_refl_view_proj = refl_view_proj;
    if (has_active_sun) {
        fg.sun_dir_and_intensity = glm::vec4(active_sun_dir, active_sun_intensity);
        fg.sun_color_and_roughness = glm::vec4(active_sun_color, 0.038f);
    }
    fg.clip_plane = glm::vec4(0.0f, 0.0f, 1.0f, -dominant_plane_z + 1.0f);
    fg.sky_clip_plane =
        has_refl_sky_plane ? glm::vec4(0.0f, 0.0f, 1.0f, -refl_sky_plane_z + 1.0f) : glm::vec4(0.0f, 0.0f, 1.0f, 1e6f);
    fg.world_z_range = glm::vec4(camera.z_near, camera.z_far, world_max_depth, sky_scale);
    fg.refl_cam_pos_and_flags = glm::vec4(refl_cam_pos, 0.0f);
    fg.cluster_dims_and_counts = glm::uvec4(k_cluster_x, k_cluster_y, k_cluster_z, debug_clusters ? 1u : 0u);
    fg.cluster_z_params = glm::vec4(cluster_z_near, cluster_z_far, cluster_z_scale, cluster_z_bias);
    fg.light_counts_and_flags =
        glm::uvec4(total_gpu_lights, dir_light_count, dir_light_offset, non_baked_point_spot_count);

    // Volumetric / froxel / screen-space godray parameters & camera cut history reset detection.
    const float ov_vol_density = m_impl->map_override ? m_impl->map_override->volumetric_density : 0.00045f;
    const float ov_vol_aniso = m_impl->map_override ? m_impl->map_override->volumetric_anisotropy : 0.55f;
    const float ov_vol_max_dist = m_impl->map_override ? m_impl->map_override->volumetric_max_distance : 4096.0f;
    const float ov_godray_strength = m_impl->map_override ? m_impl->map_override->godray_strength : 0.6f;

    bool reset_froxel_now = m_impl->froxel_history_reset_pending || !m_impl->has_prev_frame_camera;
    bool static_cam_froxel = false;
    if (!reset_froxel_now) {
        const float cam_jump = glm::length(camera.origin - m_impl->prev_cam_origin);
        const float fwd_dot = glm::dot(basis.forward, m_impl->prev_cam_forward);
        if (cam_jump > 192.0f || fwd_dot < 0.7f) {
            reset_froxel_now = true;
        } else if (cam_jump < 1e-4f && fwd_dot > 0.999999f &&
                   std::memcmp(&world_view_proj, &m_impl->prev_world_view_proj, sizeof(glm::mat4)) == 0) {
            static_cam_froxel = true;
        }
    }
    if (!m_impl->rt_history_reset_pending &&
        (reset_froxel_now || glm::length(camera.origin - m_impl->rt_prev_cam_pos) > 128.0f)) {
        m_impl->rt_history_reset_pending = true;
    }
    m_impl->rt_prev_cam_pos = camera.origin;
    bool has_local_shadow_or_cookie = false;
    for (uint32_t i = 0; i < dir_light_offset; ++i) {
        if ((gpu_lights[i].flags & (ecs::k_light_flag_casts_shadow | ecs::k_light_flag_projected_tex)) != 0u) {
            has_local_shadow_or_cookie = true;
            break;
        }
    }
    const bool has_non_baked_dir = std::ranges::any_of(
        dir_lights, [](const auto& light) { return (light.flags & ecs::k_light_flag_baked_in_lightmap) == 0u; });
    m_impl->has_non_baked_dir_this_frame = has_non_baked_dir;
    m_impl->scratch_non_baked_spheres.clear();
    if (non_baked_point_spot_count > 0u && !has_non_baked_dir) {
        m_impl->scratch_non_baked_spheres.reserve(non_baked_point_spot_count);
        glm::vec3 umin(1e30f);
        glm::vec3 umax(-1e30f);
        for (uint32_t i = 0; i < non_baked_point_spot_count; ++i) {
            const auto& gl = gpu_lights[i];
            if ((gl.flags & ecs::k_light_flag_enabled) == 0u || gl.radius <= 0.0f) continue;
            m_impl->scratch_non_baked_spheres.emplace_back(gl.position, gl.radius * gl.radius);
            umin = glm::min(umin, gl.position - glm::vec3(gl.radius));
            umax = glm::max(umax, gl.position + glm::vec3(gl.radius));
        }
        m_impl->non_baked_union_min = umin;
        m_impl->non_baked_union_max = umax;
    }
    const bool ov_static_vol = m_impl->map_override ? m_impl->map_override->enable_static_light_volumetrics : true;
    const uint32_t cur_froxel_parity = m_impl->froxel_parity & 1u;
    const uint32_t meta_flags = (reset_froxel_now ? k_frame_meta_flag_reset_froxel : 0u) |
                                (contact_depth ? k_frame_meta_flag_contact_shadow : 0u) |
                                (rt_contact_active ? k_frame_meta_flag_rt_contact : 0u) |
                                (rt_materials_active ? k_frame_meta_flag_rt_reflect : 0u) |
                                (rt_water_active ? k_frame_meta_flag_rt_water : 0u) |
                                (rt_half_res ? k_frame_meta_flag_rt_half_res : 0u) |
                                ((m_impl->draw_ring_slot & 3u) << k_frame_meta_tlas_slot_shift) |
                                (ov_static_vol ? k_frame_meta_flag_static_vol : 0u) |
                                (cur_froxel_parity ? k_frame_meta_flag_froxel_parity : 0u) |
                                (static_cam_froxel ? k_frame_meta_flag_static_cam : 0u) |
                                (has_local_shadow_or_cookie ? k_frame_meta_flag_local_shadow_or_cookie : 0u) |
                                (has_non_baked_dir ? k_frame_meta_flag_has_nonbaked_dir : 0u);
    fg.volumetric_params = glm::vec4(ov_vol_density, ov_vol_aniso, ov_vol_max_dist, ov_godray_strength);
    fg.shadow_and_vol_meta = glm::uvec4(sun_cascade_count, sun_cascade_slot_offset,
                                        static_cast<uint32_t>(gfx.volumetric_quality), meta_flags);
    fg.csm_splits = csm_splits;
    fg.prev_view_proj = reset_froxel_now ? world_view_proj : m_impl->prev_world_view_proj;
    fg.inv_view_proj = glm::inverse(world_view_proj);
    const uint32_t rt_hist_curr = m_impl->rt_history_ping & 1u;
    const uint32_t rt_refl_out_bindless =
        rt_materials_active && m_impl->rt_denoiser_ready()
            ? rhi->get_bindless_index(m_impl->rt_refl_history_tex[rt_hist_curr])
            : (m_impl->rt_reflect_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_reflect_tex) : 0xFFFFFFFFu);
    fg.rt_tex_meta = glm::uvec4(
        m_impl->rt_contact_vis_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_contact_vis_tex) : 0xFFFFFFFFu,
        rt_refl_out_bindless,
        m_impl->rt_water_reflect_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_water_reflect_tex) : 0xFFFFFFFFu,
        m_impl->rt_opaque_depth_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_opaque_depth_tex) : 0xFFFFFFFFu);
    fg.rt_extra_meta = glm::uvec4(
        m_impl->rt_normal_mask_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_normal_mask_tex) : 0xFFFFFFFFu,
        m_impl->rt_water_depth_tex.is_valid() ? rhi->get_bindless_index(m_impl->rt_water_depth_tex) : 0xFFFFFFFFu,
        rt_refl_w, rt_refl_h);
    {
        uint32_t sky_faces[6]{};
        uint32_t sky_hdr_mode = 0u;
        float side_vscale = 1.0f;
        bool got_hdr = false;
        bool got_side = false;
        for (size_t i = 0; i < 6; ++i) {
            sky_faces[i] = m_impl->sky_face_present[i] ? m_impl->sky_face_bindless[i] : m_impl->white_fallback_bindless;
            if (m_impl->sky_face_present[i]) {
                if (!got_hdr) {
                    sky_hdr_mode = m_impl->sky_face_hdr_mode[i];
                    got_hdr = true;
                }
                if (!got_side && i != 1u && i != 5u) {
                    side_vscale = m_impl->sky_face_v_scale[i];
                    got_side = true;
                }
            }
        }
        uint32_t vscale_bits = 0x3F800000u;
        std::memcpy(&vscale_bits, &side_vscale, sizeof(uint32_t));
        fg.sky_face_tex_03 = glm::uvec4(sky_faces[0], sky_faces[1], sky_faces[2], sky_faces[3]);
        fg.sky_face_tex_45_and_hdr = glm::uvec4(sky_faces[4], sky_faces[5], sky_hdr_mode, vscale_bits);
    }
    {
        const glm::vec4 sun_clip = world_view_proj * glm::vec4(camera.origin + active_sun_dir * 4096.0f, 1.0f);
        const bool in_front = has_active_sun && (sun_clip.w > 1e-3f);
        glm::vec2 sun_uv(0.5f, 0.5f);
        if (in_front) {
            const glm::vec2 ndc = glm::vec2(sun_clip.x, sun_clip.y) / sun_clip.w;
            sun_uv = glm::vec2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        }
        fg.screen_godray_params =
            glm::vec4(sun_uv.x, sun_uv.y, in_front ? 1.0f : 0.0f, ov_godray_strength * active_sun_intensity);
    }
    if (ddgi_active) {
        m_impl->ddgi_volume.begin_frame(camera.origin, basis.forward);
        const DdgiGpuParams ddgi_p = m_impl->ddgi_volume.gpu_params();
        fg.ddgi_origin_and_spacing = glm::vec4(ddgi_p.world_origin, ddgi_p.spacing);
        fg.ddgi_dims_and_rays = glm::ivec4(ddgi_p.dims, static_cast<int32_t>(ddgi_p.rays_per_probe));
        fg.ddgi_scroll_and_flags = glm::ivec4(ddgi_p.scroll_offset, ddgi_p.active ? 1 : 0);
        fg.ddgi_tex_meta = glm::uvec4(ddgi_p.full_irr_tex_idx, ddgi_p.dyn_irr_tex_idx, ddgi_p.vis_tex_idx,
                                      ddgi_p.probe_data_tex_idx);
        fg.ddgi_params = glm::vec4(0.08f * ddgi_p.spacing, 0.25f * ddgi_p.spacing, 1.0f, ddgi_p.hysteresis);
    }
    // Only expose hdr_refract_bindless when Pass A will actually resolve & transition hdr_refract this frame.
    fg.post_meta = glm::uvec4(need_refraction ? m_impl->hdr_refract_bindless : 0xFFFFFFFFu, m_impl->lut_bindless,
                              m_impl->cubemap_probe_count, ddgi_active ? k_frame_meta_flag_ddgi : 0u);
    fg.color_grade_params = glm::vec4(gfx.lut_strength, gfx.vignette_strength, gfx.rcas_strength, m_impl->lut_size);
    if (atmosphere && atmosphere->rotor_wash.active && atmosphere->rotor_wash.strength > 1e-4f) {
        const auto& rw_state = atmosphere->rotor_wash;
        fg.rotor_wash_pos_and_radius = glm::vec4(rw_state.water_pos, rw_state.radius);
        fg.rotor_wash_params = glm::vec4(rw_state.strength, 0.0f, rw_state.velocity_xy.x, rw_state.velocity_xy.y);
    }
    m_impl->prev_world_view_proj = world_view_proj;
    m_impl->prev_cam_origin = camera.origin;
    m_impl->prev_cam_forward = basis.forward;
    m_impl->has_prev_frame_camera = true;
    m_impl->froxel_history_reset_pending = false;

    const VkPipelineStageFlags2 rt_stage_bit =
        has_rt_hw ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : VK_PIPELINE_STAGE_2_NONE;
    const VkBuffer fg_buf = rhi->get_vk_buffer(m_impl->frame_globals_buffer);
    if (fg_buf != VK_NULL_HANDLE) {
        // Cross-frame WAR guard: ensure previous in-flight frame finished reading FrameGlobals before update.
        VkBufferMemoryBarrier2 pre_b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        pre_b.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        pre_b.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_b.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        pre_b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre_b.buffer = fg_buf;
        pre_b.offset = 0;
        pre_b.size = sizeof(fg);
        VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        pre_dep.bufferMemoryBarrierCount = 1;
        pre_dep.pBufferMemoryBarriers = &pre_b;
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(fg), &fg);
        VkBufferMemoryBarrier2 b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        b.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
        b.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        b.buffer = fg_buf;
        b.offset = 0;
        b.size = sizeof(fg);
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // Update wrapped double-precision water UV offsets in WaterMaterials SSBO (only when frame has water).
    if (has_water_draws && m_impl->water_materials_buffer.is_valid() && !m_impl->cpu_water_materials.empty()) {
        const VkBuffer wm_buf = rhi->get_vk_buffer(m_impl->water_materials_buffer);
        if (wm_buf != VK_NULL_HANDLE) {
            const double t_sec = static_cast<double>(frame_time);
            m_impl->scratch_water_mats_gpu.resize(m_impl->cpu_water_materials.size());
            for (size_t i = 0; i < m_impl->cpu_water_materials.size(); ++i) {
                const auto& cwm = m_impl->cpu_water_materials[i];
                WaterMaterialGpu g = cwm.static_gpu;
                g.uv_offset0_and_offset1 =
                    glm::vec4(wrap_uv_offset(cwm.scroll1.x, t_sec), wrap_uv_offset(cwm.scroll1.y, t_sec),
                              wrap_uv_offset(cwm.scroll2.x, t_sec), wrap_uv_offset(cwm.scroll2.y, t_sec));
                if (cwm.normal_frame_bindless.size() > 1u && std::isfinite(cwm.normal_fps) && cwm.normal_fps > 0.0f) {
                    const uint32_t n_frames = static_cast<uint32_t>(cwm.normal_frame_bindless.size());
                    double f = std::fmod(t_sec * static_cast<double>(cwm.normal_fps), static_cast<double>(n_frames));
                    if (std::isfinite(f)) {
                        if (f < 0.0) f += static_cast<double>(n_frames);
                        const uint32_t i0 = static_cast<uint32_t>(f) % n_frames;
                        const uint32_t i1 = (i0 + 1u) % n_frames;
                        g.normal_tex_index = cwm.normal_frame_bindless[i0];
                        g.normal_tex_index_next = cwm.normal_frame_bindless[i1];
                        g.normal_frame_blend = static_cast<float>(f - std::floor(f));
                    }
                }
                m_impl->scratch_water_mats_gpu[i] = g;
            }
            const VkDeviceSize byte_size =
                static_cast<VkDeviceSize>(m_impl->scratch_water_mats_gpu.size()) * sizeof(WaterMaterialGpu);
            VkBufferMemoryBarrier2 pre_w{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_w.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_w.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            // vkCmdUpdateBuffer runs in CLEAR, including frames with no intervening shader readers.
            pre_w.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_w.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_w.buffer = wm_buf;
            pre_w.offset = 0;
            pre_w.size = byte_size;
            VkDependencyInfo pre_dep_w{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep_w.bufferMemoryBarrierCount = 1;
            pre_dep_w.pBufferMemoryBarriers = &pre_w;
            vkCmdPipelineBarrier2(cmd, &pre_dep_w);

            vkCmdUpdateBuffer(cmd, wm_buf, 0, byte_size, m_impl->scratch_water_mats_gpu.data());

            VkBufferMemoryBarrier2 post_w{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_w.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            post_w.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_w.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            post_w.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_w.buffer = wm_buf;
            post_w.offset = 0;
            post_w.size = byte_size;
            VkDependencyInfo post_dep_w{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            post_dep_w.bufferMemoryBarrierCount = 1;
            post_dep_w.pBufferMemoryBarriers = &post_w;
            vkCmdPipelineBarrier2(cmd, &post_dep_w);
        }
    }

    uint32_t draw_calls = 0;
    uint32_t pipe_binds = 0;
    uint32_t push_bytes = 0;
    const auto t_after_cull = std::chrono::steady_clock::now();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, gpu_query->pool, gpu_query->first_query, FrameGpuQuery::k_query_count);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 0u);
    }

    const VkDescriptorSet bindless_set = rhi->bindless_descriptor_set();
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();

    // Clustered forward compute pass: upload active lights, rebuild AABBs on projection change, cull per frame.
    // Also evaluate & write GPU skinning bone matrices (M9) into this frame's mapped ring slot (zero barriers).
    {
        if (m_impl->has_scene && !m_impl->skeletons.empty() && m_impl->bone_matrices_mapped != nullptr) {
            auto& anim_lookup = m_impl->scratch_anim_lookup;
            anim_lookup.clear();
            if (atmosphere && !atmosphere->anims.empty()) {
                for (const auto& a : atmosphere->anims) {
                    anim_lookup[a.entity_id] = &a;
                }
            }

            const uint32_t bone_slot_base = m_impl->draw_ring_slot * k_max_bone_matrices;
            scene::SkinMatrix3x4* slot_bones = m_impl->bone_matrices_mapped + bone_slot_base;
            uint32_t local_bone_cursor = 0u;
            slot_bones[local_bone_cursor++] = scene::SkinMatrix3x4{}; // Slot 0 = safe identity fallback

            auto& pose_jobs = m_impl->scratch_pose_jobs;
            pose_jobs.clear();

            auto st_view = m_impl->render_registry.view<DynamicEntityStateComponent>();
            for (auto [ent, st] : st_view.each()) {
                st.active_bone_offset = UINT32_MAX;
                if (!st.active_visible || st.skeleton_index >= m_impl->skeletons.size()) continue;
                const auto& skel = m_impl->skeletons[st.skeleton_index];
                if (skel.bones.empty()) continue;
                const uint32_t bone_count = static_cast<uint32_t>(skel.bones.size());
                if (local_bone_cursor + bone_count > k_max_bone_matrices) continue;

                if (st.is_rope) {
                    const auto it = m_impl->scratch_rope_lookup.find(st.entity_id);
                    if (it != m_impl->scratch_rope_lookup.end() && it->second->node_count == bone_count) {
                        scene::compute_rope_skin_matrices(skel, { it->second->points.data(), bone_count },
                                                          { slot_bones + local_bone_cursor, bone_count });
                        st.active_bone_offset = bone_slot_base + local_bone_cursor;
                        local_bone_cursor += bone_count;
                        continue;
                    }
                }

                PoseEvalJob job{};
                job.skeleton_index = st.skeleton_index;
                job.dst_bone_offset = local_bone_cursor;
                job.eval.sequence = m_impl->render_registry.get<DynamicEntityDefaultsComponent>(ent).default_sequence;
                job.eval.cycle = 0.0f;
                job.eval.prev_sequence = -1;
                job.eval.blend_weight = 1.0f;

                if (auto it = anim_lookup.find(st.entity_id); it != anim_lookup.end() && it->second) {
                    job.eval = it->second->eval;
                } else if (frame_time > 0.0f) {
                    const float dur = skel.sequence_duration(job.eval.sequence);
                    if (dur > 1e-4f) {
                        const bool loop = skel.sequence_is_looping(job.eval.sequence);
                        job.eval.cycle =
                            loop ? std::fmod(frame_time / dur, 1.0f) : std::clamp(frame_time / dur, 0.0f, 1.0f);
                    }
                }

                st.active_bone_offset = bone_slot_base + local_bone_cursor;
                local_bone_cursor += bone_count;
                pose_jobs.push_back(job);
            }

            const uint32_t job_count = static_cast<uint32_t>(pose_jobs.size());
            ThreadPool* pool = m_impl->thread_pool;
            if (pool != nullptr && !ThreadPool::is_current_thread_worker() && job_count >= k_parallel_pose_threshold) {
                const uint32_t workers = std::max(1u, pool->worker_count());
                const uint32_t grain = std::max(1u, (job_count + workers) / (workers + 1u));
                const auto& skeletons = m_impl->skeletons;
                pool->parallel_for(job_count, grain, JobPriority::High, [&](uint32_t begin, uint32_t end) {
                    auto& local_pose = t_worker_pose_scratch.pose;
                    auto& local_mats = t_worker_pose_scratch.skin_mats;
                    for (uint32_t i = begin; i < end; ++i) {
                        const PoseEvalJob& job = pose_jobs[i];
                        const auto& skel = skeletons[job.skeleton_index];
                        scene::evaluate_skeleton_skin_matrices(skel, job.eval, local_mats, &local_pose);
                        std::memcpy(slot_bones + job.dst_bone_offset, local_mats.data(),
                                    local_mats.size() * sizeof(scene::SkinMatrix3x4));
                    }
                });
            } else {
                for (uint32_t i = 0; i < job_count; ++i) {
                    const PoseEvalJob& job = pose_jobs[i];
                    const auto& skel = m_impl->skeletons[job.skeleton_index];
                    scene::evaluate_skeleton_skin_matrices(skel, job.eval, m_impl->scratch_entity_skin_mats,
                                                           &m_impl->scratch_pose);
                    std::memcpy(slot_bones + job.dst_bone_offset, m_impl->scratch_entity_skin_mats.data(),
                                m_impl->scratch_entity_skin_mats.size() * sizeof(scene::SkinMatrix3x4));
                }
            }
        }
    }

    {
        const VkBuffer l_buf = rhi->get_vk_buffer(m_impl->lights_buffer);
        const VkBuffer aabb_buf = rhi->get_vk_buffer(m_impl->cluster_aabb_buffer);
        const VkBuffer grid_buf = rhi->get_vk_buffer(m_impl->cluster_grid_buffer);
        const VkBuffer idx_buf = rhi->get_vk_buffer(m_impl->cluster_indices_buffer);

        if (total_gpu_lights > 0u && l_buf != VK_NULL_HANDLE) {
            const VkDeviceSize byte_size = static_cast<VkDeviceSize>(total_gpu_lights) * sizeof(GpuLightDataGpu);
            VkBufferMemoryBarrier2 pre_l{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_l.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit | VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_l.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_l.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_l.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_l.buffer = l_buf;
            pre_l.offset = 0;
            pre_l.size = byte_size;
            VkDependencyInfo pre_dep_l{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep_l.bufferMemoryBarrierCount = 1;
            pre_dep_l.pBufferMemoryBarriers = &pre_l;
            vkCmdPipelineBarrier2(cmd, &pre_dep_l);

            vkCmdUpdateBuffer(cmd, l_buf, 0, byte_size, gpu_lights.data());

            VkBufferMemoryBarrier2 post_l{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_l.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            post_l.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_l.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
            post_l.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_l.buffer = l_buf;
            post_l.offset = 0;
            post_l.size = byte_size;
            VkDependencyInfo post_dep_l{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            post_dep_l.bufferMemoryBarrierCount = 1;
            post_dep_l.pBufferMemoryBarriers = &post_l;
            vkCmdPipelineBarrier2(cmd, &post_dep_l);
        }

        const bool run_cluster_cull = clustered_lights_enabled && (dir_light_offset > 0u || debug_clusters) &&
                                      m_impl->vk_cluster_cull_pipe != VK_NULL_HANDLE && grid_buf != VK_NULL_HANDLE &&
                                      idx_buf != VK_NULL_HANDLE;
        const bool need_cluster_build =
            run_cluster_cull &&
            (m_impl->cluster_aabbs_dirty || rw != m_impl->last_cluster_width || rh != m_impl->last_cluster_height ||
             std::abs(camera.fov43 - m_impl->last_cluster_fov43) > 1e-4f ||
             std::abs(cluster_z_near - m_impl->last_cluster_z_near) > 1e-4f ||
             std::abs(cluster_z_far - m_impl->last_cluster_z_far) > 1e-4f);

        if (need_cluster_build && m_impl->vk_cluster_build_pipe != VK_NULL_HANDLE && aabb_buf != VK_NULL_HANDLE) {
            if (m_impl->cluster_buffers_initialized) {
                VkBufferMemoryBarrier2 pre_a{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                pre_a.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_a.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                pre_a.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_a.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                pre_a.buffer = aabb_buf;
                pre_a.offset = 0;
                pre_a.size = VK_WHOLE_SIZE;
                VkDependencyInfo dep_a{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_a.bufferMemoryBarrierCount = 1;
                dep_a.pBufferMemoryBarriers = &pre_a;
                vkCmdPipelineBarrier2(cmd, &dep_a);
            }

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_cluster_build_pipe);
            pipe_binds += 1u;

            ClusterBuildPushConstants cbpc{};
            cbpc.inv_proj = glm::inverse(world_proj);
            cbpc.z_near = cluster_z_near;
            cbpc.z_far = cluster_z_far;
            cbpc.screen_width = static_cast<float>(rw);
            cbpc.screen_height = static_cast<float>(rh);
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(cbpc), &cbpc);
            push_bytes += static_cast<uint32_t>(sizeof(cbpc));
            vkCmdDispatch(cmd, 1, 1, k_cluster_z);

            VkBufferMemoryBarrier2 post_a{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_a.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_a.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_a.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_a.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_a.buffer = aabb_buf;
            post_a.offset = 0;
            post_a.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep_post_a{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_a.bufferMemoryBarrierCount = 1;
            dep_post_a.pBufferMemoryBarriers = &post_a;
            vkCmdPipelineBarrier2(cmd, &dep_post_a);

            m_impl->last_cluster_width = rw;
            m_impl->last_cluster_height = rh;
            m_impl->last_cluster_fov43 = camera.fov43;
            m_impl->last_cluster_z_near = cluster_z_near;
            m_impl->last_cluster_z_far = cluster_z_far;
            m_impl->cluster_aabbs_dirty = false;
            m_impl->cluster_buffers_initialized = true;
        }

        if (run_cluster_cull) {
            // Reset slot 0 of compacted cluster index pool to 1 via vkCmdFillBuffer before compute dispatch.
            VkBufferMemoryBarrier2 pre_fill{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_fill.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_fill.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_fill.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_fill.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_fill.buffer = idx_buf;
            pre_fill.offset = 0;
            pre_fill.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep_pre_fill{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_fill.bufferMemoryBarrierCount = 1;
            dep_pre_fill.pBufferMemoryBarriers = &pre_fill;
            vkCmdPipelineBarrier2(cmd, &dep_pre_fill);

            vkCmdFillBuffer(cmd, idx_buf, 0, sizeof(uint32_t), 1u);

            VkBufferMemoryBarrier2 pre_c[2]{};
            for (int k = 0; k < 2; ++k) {
                pre_c[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                pre_c[k].srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                        ((k == 1) ? VK_PIPELINE_STAGE_2_CLEAR_BIT : 0ull);
                pre_c[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                         ((k == 1) ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0ull);
                pre_c[k].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                pre_c[k].dstAccessMask =
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | ((k == 1) ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : 0ull);
                pre_c[k].buffer = (k == 0) ? grid_buf : idx_buf;
                pre_c[k].offset = 0;
                pre_c[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo dep_pre_c{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_c.bufferMemoryBarrierCount = 2;
            dep_pre_c.pBufferMemoryBarriers = pre_c;
            vkCmdPipelineBarrier2(cmd, &dep_pre_c);

            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_impl->vk_cluster_cull_pipe);
            pipe_binds += 1u;

            ClusterCullPushConstants ccpc{};
            ccpc.view = world_view;
            ccpc.light_count = total_gpu_lights;
            ccpc.max_lights_per_cluster = k_max_lights_per_cluster;
            ccpc.cluster_count = k_cluster_count;
            ccpc.max_total_indices = k_cluster_index_pool_capacity;
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(ccpc), &ccpc);
            push_bytes += static_cast<uint32_t>(sizeof(ccpc));
            vkCmdDispatch(cmd, (k_cluster_count + k_cluster_cull_group_size - 1u) / k_cluster_cull_group_size, 1, 1);

            VkBufferMemoryBarrier2 post_c[2]{};
            for (int k = 0; k < 2; ++k) {
                post_c[k].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                post_c[k].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_c[k].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                post_c[k].dstStageMask =
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_c[k].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                post_c[k].buffer = (k == 0) ? grid_buf : idx_buf;
                post_c[k].offset = 0;
                post_c[k].size = VK_WHOLE_SIZE;
            }
            VkDependencyInfo dep_post_c{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_c.bufferMemoryBarrierCount = 2;
            dep_post_c.pBufferMemoryBarriers = post_c;
            vkCmdPipelineBarrier2(cmd, &dep_post_c);
        }
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 1u);
    }

    FrameRecordContext ctx{};
    ctx.cmd = cmd;
    ctx.target = &target;
    ctx.camera = &camera;
    ctx.gpu_query = gpu_query;
    ctx.atmosphere = atmosphere;
    ctx.exposure = exposure;
    ctx.dynamic_transforms = dynamic_transforms;
    ctx.rw = rw;
    ctx.rh = rh;
    ctx.use_msaa = use_msaa;
    ctx.simple_water = simple_water;
    ctx.hdr_msaa = hdr_msaa;
    ctx.hdr_resolve = hdr_resolve;
    ctx.depth_msaa = depth_msaa;
    ctx.hdr_refract = hdr_refract;
    ctx.refl_color = refl_color;
    ctx.refl_depth = refl_depth;
    ctx.basis = basis;
    ctx.world_view = world_view;
    ctx.world_proj = world_proj;
    ctx.world_view_proj = world_view_proj;
    ctx.sky2d_view_proj = sky2d_view_proj;
    ctx.sky3d_view_proj = sky3d_view_proj;
    ctx.sky_cam_pos = sky_cam_pos;
    ctx.has_sky3d_draws = has_sky3d_draws;
    ctx.world_max_depth = world_max_depth;
    ctx.has_water_draws = has_water_draws;
    ctx.need_refraction = need_refraction;
    ctx.has_planar_refl = has_planar_refl;
    ctx.dominant_plane_z = dominant_plane_z;
    ctx.refl_view_proj = refl_view_proj;
    ctx.refl_sky2d_view_proj = refl_sky2d_view_proj;
    ctx.refl_sky3d_view_proj = refl_sky3d_view_proj;
    ctx.refl_cam_pos = refl_cam_pos;
    ctx.non_baked_point_spot_count = non_baked_point_spot_count;
    ctx.dir_light_offset = dir_light_offset;
    ctx.total_gpu_lights = total_gpu_lights;
    ctx.debug_clusters = debug_clusters;
    ctx.rt_contact_active = rt_contact_active;
    ctx.rt_materials_active = rt_materials_active;
    ctx.rt_water_active = rt_water_active;
    ctx.rt_half_res = rt_half_res;
    ctx.ddgi_active = ddgi_active;
    ctx.ddgi_warmup_iters = 1u;
    ctx.rt_refl_w = rt_refl_w;
    ctx.rt_refl_h = rt_refl_h;
    ctx.contact_depth = contact_depth;
    ctx.use_shadow_atlas = use_shadow_atlas;
    ctx.tile_size = tile_size;
    ctx.sun_cascade_count = sun_cascade_count;
    ctx.fg = fg;
    ctx.frame_time = frame_time;
    ctx.frame_dt = frame_dt;
    ctx.use_auto_exposure = use_auto_exposure;
    ctx.exposure_reset_now = exposure_reset_now;
    ctx.run_exposure_now = run_exposure_now;
    ctx.has_local_shadow_or_cookie = has_local_shadow_or_cookie;
    ctx.has_non_baked_dir = has_non_baked_dir;
    ctx.cur_froxel_parity = cur_froxel_parity;
    ctx.rt_stage_bit = rt_stage_bit;
    ctx.fg_buf = fg_buf;
    ctx.bindless_set = bindless_set;
    ctx.layout = layout;
    ctx.draw_calls = draw_calls;
    ctx.pipe_binds = pipe_binds;
    ctx.push_bytes = push_bytes;

    m_impl->record_scene_passes(ctx);
    m_impl->record_post_passes(ctx);

    draw_calls = ctx.draw_calls;
    pipe_binds = ctx.pipe_binds;
    push_bytes = ctx.push_bytes;
    m_stats.cpu_shadow_ms = ctx.cpu_shadow_ms;
    const auto t_after_pass1 = ctx.t_after_pass1;
    const auto t_after_pass2 = ctx.t_after_pass2;
    const auto t_after_pass3 = ctx.t_after_pass3;

    m_stats.visible_world_opaque = static_cast<uint32_t>(vis.world_opaque.size());
    m_stats.visible_world_alpha_test = static_cast<uint32_t>(vis.world_alpha_test.size());
    m_stats.visible_world_translucent = static_cast<uint32_t>(vis.world_translucent.size());
    m_stats.visible_water = static_cast<uint32_t>(world_water.size() + sky3d_water.size());
    m_stats.visible_sprites = static_cast<uint32_t>(world_sprites.size() + sky3d_sprites.size());
    m_stats.visible_sky3d = static_cast<uint32_t>(
        vis.sky3d_opaque.size() + vis.sky3d_alpha_test.size() + vis.sky3d_translucent.size() + sky3d_water.size() +
        sky3d_sprites.size() + sky3d_prop_opaque.size() + sky3d_prop_alpha_test.size() + sky3d_prop_translucent.size());
    m_stats.visible_props =
        static_cast<uint32_t>(world_prop_opaque.size() + world_prop_alpha_test.size() + world_prop_translucent.size() +
                              sky3d_prop_opaque.size() + sky3d_prop_alpha_test.size() + sky3d_prop_translucent.size());
    m_stats.draw_calls = draw_calls;
    m_stats.pipeline_binds = pipe_binds;
    m_stats.push_constant_bytes = push_bytes;
    m_stats.cpu_cull_ms = std::chrono::duration<double, std::milli>(t_after_cull - t_rec_start).count();
    m_stats.cpu_pass1_ms = std::chrono::duration<double, std::milli>(t_after_pass1 - t_after_cull).count();
    m_stats.cpu_pass2_ms = std::chrono::duration<double, std::milli>(t_after_pass2 - t_after_pass1).count();
    m_stats.cpu_pass3_ms = std::chrono::duration<double, std::milli>(t_after_pass3 - t_after_pass2).count();
    m_stats.cpu_total_record_ms = std::chrono::duration<double, std::milli>(t_after_pass3 - t_rec_start).count();
    return {};
}

} // namespace slw::renderer
