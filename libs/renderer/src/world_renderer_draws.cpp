#include "world_renderer_internal.hpp"
#include "prop_tint.hpp"

namespace slw::renderer {

uint32_t WorldRenderer::Impl::alloc_world_draw(const WorldDrawDataGpu& wd) noexcept {
    if (!world_draws_mapped || world_draw_cursor >= k_max_world_draws_per_frame) {
        if (!draw_ring_overflow_warned) {
            draw_ring_overflow_warned = true;
            log::warn("World draw ring buffer capacity ({}) exceeded; excess draws skipped",
                      k_max_world_draws_per_frame);
        }
        return UINT32_MAX;
    }
    const uint32_t global_idx = draw_ring_slot * k_max_world_draws_per_frame + world_draw_cursor++;
    world_draws_mapped[global_idx] = wd;
    return global_idx;
}

uint32_t WorldRenderer::Impl::alloc_prop_draw(const PropDrawDataGpu& pd) noexcept {
    if (!prop_draws_mapped || prop_draw_cursor >= k_max_prop_draws_per_frame) {
        if (!draw_ring_overflow_warned) {
            draw_ring_overflow_warned = true;
            log::warn("Prop draw ring buffer capacity ({}) exceeded; excess draws skipped", k_max_prop_draws_per_frame);
        }
        return UINT32_MAX;
    }
    const uint32_t global_idx = draw_ring_slot * k_max_prop_draws_per_frame + prop_draw_cursor++;
    prop_draws_mapped[global_idx] = pd;
    return global_idx;
}

bool WorldRenderer::Impl::push_indirect_cmd(uint32_t cmd_index_count, uint32_t first_index, uint32_t first_instance,
                                            uint32_t& io_cmd_idx, int32_t vertex_offset) noexcept {
    if (!indirect_cmds_mapped || indirect_cmd_cursor >= k_max_indirect_cmds_per_frame) {
        if (!draw_ring_overflow_warned) {
            draw_ring_overflow_warned = true;
            log::warn("Indirect command ring buffer capacity ({}) exceeded; excess draws skipped",
                      k_max_indirect_cmds_per_frame);
        }
        return false;
    }
    io_cmd_idx = draw_ring_slot * k_max_indirect_cmds_per_frame + indirect_cmd_cursor++;
    VkDrawIndexedIndirectCommand& c = indirect_cmds_mapped[io_cmd_idx];
    c.indexCount = cmd_index_count;
    c.instanceCount = 1u;
    c.firstIndex = first_index;
    c.vertexOffset = vertex_offset;
    c.firstInstance = first_instance;
    return true;
}

void WorldRenderer::Impl::flush_indirect_run(VkCommandBuffer cmd, uint32_t run_start, uint32_t run_count,
                                             uint32_t& io_draw_calls) const noexcept {
    if (run_count == 0u) return;
    if (use_mdi && vk_indirect_cmds_buf != VK_NULL_HANDLE) {
        const VkDeviceSize offset = static_cast<VkDeviceSize>(run_start) * sizeof(VkDrawIndexedIndirectCommand);
        vkCmdDrawIndexedIndirect(cmd, vk_indirect_cmds_buf, offset, run_count,
                                 static_cast<uint32_t>(sizeof(VkDrawIndexedIndirectCommand)));
        io_draw_calls += 1u;
    } else {
        for (uint32_t i = 0; i < run_count; ++i) {
            const auto& c = indirect_cmds_mapped[run_start + i];
            vkCmdDrawIndexed(cmd, c.indexCount, c.instanceCount, c.firstIndex, c.vertexOffset, c.firstInstance);
        }
        io_draw_calls += run_count;
    }
}

uint32_t WorldRenderer::Impl::resolve_animated_base_tex(const GpuMaterial& mat) const noexcept {
    if (mat.base_frame_bindless.size() > 1u && std::isfinite(mat.base_tex_fps) && mat.base_tex_fps > 0.0f) {
        const uint32_t n_frames = static_cast<uint32_t>(mat.base_frame_bindless.size());
        double f = std::fmod(current_frame_time * static_cast<double>(mat.base_tex_fps), static_cast<double>(n_frames));
        if (std::isfinite(f)) {
            if (f < 0.0) f += static_cast<double>(n_frames);
            return mat.base_frame_bindless[static_cast<uint32_t>(f) % n_frames];
        }
    }
    return mat.base_tex_bindless;
}

WorldDrawDataGpu WorldRenderer::Impl::build_world_draw_data(const RenderWorldBatchComponent& batch,
                                                            const CullBoundsComponent& cb, const GpuMaterial& mat,
                                                            const CameraParams& camera) const noexcept {
    WorldDrawDataGpu wd{};
    wd.base_tex_index = resolve_animated_base_tex(mat);
    wd.base_tex2_index = mat.base_tex2_bindless;
    wd.lightmap_tex_index = camera.debug_no_lightmap ? white_fallback_bindless : lightmap_bindless;
    wd.flags = mat.base_flags;
    if (cb.is_3d_skybox) wd.flags |= k_mat_flag_sky3d;
    if (camera.debug_no_lightmap) wd.flags |= k_mat_flag_unlit;
    if (batch.is_displacement) wd.flags |= k_mat_flag_displacement;
    wd.tint_and_alpha = mat.tint_and_alpha;
    wd.alpha_test_ref = mat.alpha_test_ref;
    wd.bump_tex_index = mat.bump_tex_bindless;
    uint32_t env_cube_idx = mat.env_cubemap_bindless;
    if (batch.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
        env_cube_idx = batch.env_cubemap_bindless;
        wd.flags |= k_mat_flag_has_env_map;
    }
    if (graphics.lighting_detail == QualityLevel::Low) {
        wd.flags &= ~(k_mat_flag_has_bump | k_mat_flag_has_env_map);
    }
    wd.packed_env_indices = (env_cube_idx & 0xFFFFu) | ((mat.env_mask_bindless & 0xFFFFu) << 16u);
    wd.packed_env_tint_rg = mat.packed_env_tint_rg;
    wd.packed_env_tint_b_mod = mat.packed_env_tint_b_mod;
    wd.packed_base_scroll = mat.packed_base_scroll;
    wd.packed_tex2_scroll = mat.packed_tex2_scroll;
    wd.seamless_scale = mat.seamless_scale;
    wd.detail_tex_index = mat.detail_tex_bindless;
    wd.detail_scale = mat.detail_scale;
    wd.detail_blend_factor = mat.detail_blend_factor;
    wd.detail_blend_mode = mat.detail_blend_mode;
    const uint32_t cube2_idx = (batch.env_cubemap2_bindless != rhi::k_invalid_bindless_index)
                                   ? (batch.env_cubemap2_bindless & 0xFFFFu)
                                   : 0xFFFFu;
    wd.packed_env_cube2_and_blend =
        cube2_idx | (static_cast<uint32_t>(scene::float_to_half(batch.env_map_blend)) << 16u);
    wd.packed_env_fresnel_rg = mat.packed_env_fresnel_rg;
    wd.env_fresnel_exp = mat.env_fresnel_exp;
    wd.packed_env_contrast_sat = mat.packed_env_contrast_sat;
    wd.base_tex3_index = mat.base_tex3_bindless;
    wd.base_tex4_index = mat.base_tex4_bindless;
    if (graphics.lighting_detail != QualityLevel::Low) {
        wd.bump_tex2_index = mat.bump_tex2_bindless;
        wd.bump_tex3_index = mat.bump_tex3_bindless;
        wd.bump_tex4_index = mat.bump_tex4_bindless;
        wd.detail_blend_mode |= mat.bump_encodings << 24u;
    }
    wd.packed_uv_scale2 = mat.packed_uv_scale2;
    wd.packed_uv_scale3 = mat.packed_uv_scale3;
    wd.packed_uv_scale4 = mat.packed_uv_scale4;
    wd.roughness_tex_index = mat.roughness_tex_bindless;
    wd.base_roughness = mat.base_roughness;
    return wd;
}

bool WorldRenderer::Impl::build_prop_draw_data(entt::entity e, const RenderPropBatchComponent& pb,
                                               const CullBoundsComponent& cb, const GpuMaterial& mat,
                                               const CameraParams& camera, PropDrawDataGpu& out_pd) const noexcept {
    PropDrawDataGpu pd{};
    uint32_t max_bones = 0u;
    bool is_rope = false;
    if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
        link && link->state_entity != entt::null) {
        const auto& st = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
        is_rope = st.is_rope;
        pd.model_pos = st.active_pos;
        pd.model_quat = st.active_quat;
        if (pb.is_skinned) {
            if (st.active_bone_offset == UINT32_MAX) return false; // Palette overflow guard
            pd.bone_offset = st.active_bone_offset;
            if (st.skeleton_index < skeletons.size()) {
                max_bones = static_cast<uint32_t>(skeletons[st.skeleton_index].bones.size());
            }
        }
    }
    pd.base_tex_index = resolve_animated_base_tex(mat);
    pd.flags = mat.base_flags;
    pd.extra_flags = mat.prop_extra_flags;
    if (pb.is_skinned) pd.extra_flags |= k_prop_flag_is_skinned;
    if (cb.is_3d_skybox) pd.flags |= k_mat_flag_sky3d;
    if (camera.debug_no_lightmap) {
        pd.flags |= k_mat_flag_unlit;
    } else if (pb.use_vhv) {
        pd.flags |= k_mat_flag_prop_vhv;
    }
    uint32_t env_cube_idx = mat.env_cubemap_bindless;
    if (pb.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
        env_cube_idx = pb.env_cubemap_bindless;
        pd.flags |= k_mat_flag_has_env_map;
    }
    if (graphics.lighting_detail == QualityLevel::Low) {
        pd.flags &= ~(k_mat_flag_has_bump | k_mat_flag_has_env_map);
        pd.extra_flags &= ~(k_prop_flag_phong | k_prop_flag_rim_light);
    }
    pd.light_entry_index = pb.light_entry_index;
    pd.tint_and_alpha = prop_draw_tint(mat.tint_and_alpha, is_rope, (pd.flags & k_mat_flag_unlit) != 0u);
    pd.alpha_test_ref = mat.alpha_test_ref;
    pd.packed_env_indices = (env_cube_idx & 0xFFFFu) | ((mat.env_mask_bindless & 0xFFFFu) << 16u);
    const uint32_t cube2_idx =
        (pb.env_cubemap2_bindless != rhi::k_invalid_bindless_index) ? (pb.env_cubemap2_bindless & 0xFFFFu) : 0xFFFFu;
    pd.packed_env_cube2_and_blend = cube2_idx | (static_cast<uint32_t>(scene::float_to_half(pb.env_map_blend)) << 16u);
    pd.packed_env_fresnel_rg = mat.packed_env_fresnel_rg;
    pd.env_fresnel_exp = mat.env_fresnel_exp;
    pd.packed_base_scroll = mat.packed_base_scroll;
    pd.roughness_tex_index = mat.roughness_tex_bindless;
    pd.base_roughness = mat.base_roughness;

    const bool is_eye_mat = (mat.prop_extra_flags & (k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract)) != 0u;
    const bool is_teeth_mat = (mat.prop_extra_flags & k_prop_flag_shader_teeth) != 0u;
    const RenderPropEyeComponent* eye =
        (is_eye_mat || is_teeth_mat) ? render_registry.try_get<RenderPropEyeComponent>(e) : nullptr;
    const bool valid_eye_bone =
        pb.is_skinned && eye && eye->eye_bone_index >= 0 && static_cast<uint32_t>(eye->eye_bone_index) < max_bones;
    if (is_eye_mat && pb.has_eyeball_meta && eye && pb.pass_kind == scene::RenderPassKind::Opaque) {
        pd.bump_tex_index = mat.iris_tex_bindless;
        pd.phong_exp_tex_index = mat.cornea_tex_bindless;
        pd.detail_tex_index = mat.ambient_occl_tex_bindless;
        pd.phong_params = glm::vec4(eye->eye_origin_local, eye->eye_radius);
        pd.phong_fresnel_and_si_min = glm::vec4(eye->eye_up_local, eye->eye_iris_scale);
        pd.self_illum_tint_and_max = glm::vec4(eye->eye_forward_local, 0.0f);
        pd.env_tint_and_si_exp = glm::vec4(mat.ambient_occl_color, mat.dilation);
        pd.detail_scale = mat.parallax_strength;
        pd.detail_blend_factor = mat.cornea_bump_strength;
        pd.detail_blend_mode = valid_eye_bone ? static_cast<uint32_t>(eye->eye_bone_index) : 0xFFFFFFFFu;
    } else if (is_teeth_mat && pb.pass_kind == scene::RenderPassKind::Opaque) {
        // Default mouth openness (0.65) keeps parted teeth naturally shaded until facial flexes are driven.
        pd.bump_tex_index = mat.bump_tex_bindless;
        pd.phong_params = glm::vec4(mat.phong_params.x, mat.phong_params.y, 0.65f, 0.0f);
        pd.phong_fresnel_and_si_min = glm::vec4(eye ? eye->eye_forward_local : glm::vec3(0.0f, -1.0f, 0.0f), 0.0f);
        pd.detail_blend_mode = valid_eye_bone ? static_cast<uint32_t>(eye->eye_bone_index) : 0xFFFFFFFFu;
    } else {
        pd.extra_flags &= ~(k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract | k_prop_flag_shader_teeth);
        pd.bump_tex_index = mat.bump_tex_bindless;
        pd.phong_exp_tex_index = mat.phong_exp_bindless;
        pd.env_tint_and_si_exp = glm::vec4(mat.env_map_tint, mat.self_illum_fresnel_exp);
        pd.phong_params = mat.phong_params;
        pd.phong_fresnel_and_si_min = mat.phong_fresnel_and_si_min;
        pd.self_illum_tint_and_max = mat.self_illum_tint_and_max;
        pd.detail_tex_index = mat.detail_tex_bindless;
        pd.detail_scale = mat.detail_scale;
        pd.detail_blend_factor = mat.detail_blend_factor;
        pd.detail_blend_mode = mat.detail_blend_mode;
    }
    out_pd = pd;
    return true;
}

[[nodiscard]] bool WorldRenderer::Impl::batch_intersects_non_baked_local_lights(const glm::vec3& bmin,
                                                                                const glm::vec3& bmax) const noexcept {
    if (has_non_baked_dir_this_frame) return true;
    if (scratch_non_baked_spheres.empty()) return false;
    if (bmax.x < non_baked_union_min.x || bmin.x > non_baked_union_max.x || bmax.y < non_baked_union_min.y ||
        bmin.y > non_baked_union_max.y || bmax.z < non_baked_union_min.z || bmin.z > non_baked_union_max.z) {
        return false;
    }
    for (const glm::vec4& s : scratch_non_baked_spheres) {
        const float cx = std::clamp(s.x, bmin.x, bmax.x) - s.x;
        const float cy = std::clamp(s.y, bmin.y, bmax.y) - s.y;
        const float cz = std::clamp(s.z, bmin.z, bmax.z) - s.z;
        if ((cx * cx + cy * cy + cz * cz) <= s.w) return true;
    }
    return false;
}

void WorldRenderer::Impl::draw_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities,
                                          const glm::mat4& view_proj, const glm::vec3& sort_ref_pos,
                                          scene::RenderPassKind pass_kind, const CameraParams& camera,
                                          uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                                          WorldPass pass, bool /*use_rt_pipes*/) {
    const bool use_refl_pipes = pass == WorldPass::Reflection;

    if (batch_entities.empty()) return;

    const auto& link_pool_shared = render_registry.storage<DynamicEntityLinkComponent>();
    const auto& st_pool_shared = render_registry.storage<DynamicEntityStateComponent>();
    auto resolve_batch_pass = [&](entt::entity e, const CullBoundsComponent& cb) noexcept -> WorldPass {
        if (pass != WorldPass::SimpleLocal && pass != WorldPass::Full) return pass;
        if (cb.is_3d_skybox) return WorldPass::Baked;
        glm::vec3 bmin = cb.bounds_min;
        glm::vec3 bmax = cb.bounds_max;
        if (link_pool_shared.contains(e)) {
            const entt::entity st_ent = link_pool_shared.get(e).state_entity;
            if (st_ent != entt::null && st_pool_shared.contains(st_ent)) {
                math::transform_aabb(st_pool_shared.get(st_ent).active_model, cb.bounds_min, cb.bounds_max, bmin, bmax);
            }
        }
        return batch_intersects_non_baked_local_lights(bmin, bmax) ? pass : WorldPass::Baked;
    };

    // Sort opaque/alpha-test front-to-back within (is_dynamic, no_cull) so static draws coalesce
    // into a single vkCmdDrawIndexedIndirect call per pipeline with one viewProj push constant.
    if (pass_kind != scene::RenderPassKind::Translucent) {
        scratch_sort_keys.clear();
        scratch_sort_keys.reserve(batch_entities.size());
        const auto& cb_pool = render_registry.storage<CullBoundsComponent>();
        const auto& wb_pool = render_registry.storage<RenderWorldBatchComponent>();
        const auto& link_pool = render_registry.storage<DynamicEntityLinkComponent>();
        const auto& st_pool = render_registry.storage<DynamicEntityStateComponent>();
        constexpr uint32_t k_complex_world_mask =
            k_mat_flag_has_bump | k_mat_flag_has_env_map | k_mat_flag_has_detail | k_mat_flag_displacement |
            k_mat_flag_seamless | k_mat_flag_refract | k_mat_flag_unlit_two_tex | k_mat_flag_self_illum |
            k_mat_flag_4way_blend | k_mat_flag_decal_modulate | k_mat_flag_lightmapped_reflective |
            k_mat_flag_solid_energy;
        for (entt::entity e : batch_entities) {
            const auto& cb = cb_pool.get(e);
            const auto& wb = wb_pool.get(e);
            const uint32_t mat_idx = wb.material_index;
            const bool valid_mat = mat_idx < gpu_materials.size();
            const bool no_cull = camera.debug_no_cull || (valid_mat && gpu_materials[mat_idx].no_cull);
            const bool is_complex = use_refl_pipes || pass_kind != scene::RenderPassKind::Opaque || no_cull ||
                                    wb.is_displacement || wb.env_cubemap_bindless != rhi::k_invalid_bindless_index ||
                                    !valid_mat || ((gpu_materials[mat_idx].base_flags & k_complex_world_mask) != 0u);
            glm::vec3 sc = cb.sort_center;
            bool is_dynamic = false;
            if (link_pool.contains(e)) {
                const entt::entity st_ent = link_pool.get(e).state_entity;
                if (st_ent != entt::null && st_pool.contains(st_ent)) {
                    sc = glm::vec3(st_pool.get(st_ent).active_model * glm::vec4(sc, 1.0f));
                    is_dynamic = true;
                }
            }
            const glm::vec3 d = sc - sort_ref_pos;
            const WorldPass eff_pass = (pass_kind == scene::RenderPassKind::Opaque) ? resolve_batch_pass(e, cb) : pass;
            const uint32_t is_lit = (eff_pass != WorldPass::Baked) ? 1u : 0u;
            const uint32_t sort_flags = (is_dynamic ? 8u : 0u) | (no_cull ? 4u : 0u) | (is_complex ? 2u : 0u) | is_lit;
            scratch_sort_keys.push_back(SortDrawKey{ glm::dot(d, d), sort_flags, e });
        }
        std::sort(scratch_sort_keys.begin(), scratch_sort_keys.end(), [](const SortDrawKey& a, const SortDrawKey& b) {
            if (a.no_cull != b.no_cull) return a.no_cull < b.no_cull;
            if (a.dist_sq != b.dist_sq) return a.dist_sq < b.dist_sq;
            return entt::to_integral(a.entity) < entt::to_integral(b.entity);
        });
        for (size_t i = 0; i < scratch_sort_keys.size(); ++i) {
            batch_entities[i] = scratch_sort_keys[i].entity;
        }
    }

    VkPipeline active_pipe = VK_NULL_HANDLE;
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    const VkShaderStageFlags k_push_stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    uint32_t run_start = 0u;
    uint32_t run_count = 0u;
    bool static_mvp_pushed = false;

    for (entt::entity e : batch_entities) {
        const auto& batch = render_registry.get<RenderWorldBatchComponent>(e);
        const auto& cb = render_registry.get<CullBoundsComponent>(e);
        if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
        const GpuMaterial& mat = gpu_materials[batch.material_index];

        const auto draw_data = build_world_draw_data(batch, cb, mat, camera);
        const bool force_no_cull = mat.no_cull || camera.debug_no_cull;
        VkPipeline desired_pipe = VK_NULL_HANDLE;
        if (pass == WorldPass::Monitor) {
            desired_pipe = vk_monitor_world_pipe;
        } else if (use_refl_pipes) {
            desired_pipe = force_no_cull ? vk_refl_world_no_cull_pipe : vk_refl_world_cull_back_pipe;
        } else if (pass_kind == scene::RenderPassKind::Opaque) {
            constexpr uint32_t k_complex_world_mask =
                k_mat_flag_has_bump | k_mat_flag_has_env_map | k_mat_flag_has_detail | k_mat_flag_displacement |
                k_mat_flag_seamless | k_mat_flag_refract | k_mat_flag_unlit_two_tex | k_mat_flag_self_illum |
                k_mat_flag_4way_blend | k_mat_flag_decal_modulate | k_mat_flag_lightmapped_reflective |
                k_mat_flag_solid_energy;
            const bool use_simple = !force_no_cull && !batch.is_displacement &&
                                    batch.env_cubemap_bindless == rhi::k_invalid_bindless_index &&
                                    ((mat.base_flags & k_complex_world_mask) == 0u) &&
                                    vk_world_simple_opaque_cull_back_pipe != VK_NULL_HANDLE;
            const WorldPass batch_pass = resolve_batch_pass(e, cb);
            if (force_no_cull) {
                desired_pipe = vk_world_opaque_no_cull_pipe;
            } else if (use_simple) {
                if (batch_pass == WorldPass::Baked) {
                    desired_pipe = vk_world_simple_baked_opaque_cull_back_pipe;
                } else if (batch_pass == WorldPass::SimpleLocal) {
                    desired_pipe = vk_world_simple_local_opaque_cull_back_pipe;
                } else {
                    desired_pipe = vk_world_simple_opaque_cull_back_pipe;
                }
            } else if ((mat.base_flags & (k_mat_flag_seamless | k_mat_flag_refract)) != 0u) {
                desired_pipe = vk_world_opaque_cull_back_pipe;
            } else if (batch_pass == WorldPass::Baked) {
                // Match SLW_WORLD_TERRAIN against the effective flags, including debug and quality overrides.
                const auto flags = draw_data.flags;
                const bool terrain = (flags & ~k_mat_flag_has_base2) == (k_mat_flag_displacement | k_mat_flag_has_bump);
                desired_pipe = terrain ? vk_world_terrain_opaque_cull_back_pipe : vk_world_baked_opaque_cull_back_pipe;
            } else if (batch_pass == WorldPass::SimpleLocal) {
                const auto flags = draw_data.flags;
                const bool terrain = (flags & ~k_mat_flag_has_base2) == (k_mat_flag_displacement | k_mat_flag_has_bump);
                desired_pipe =
                    terrain ? vk_world_local_terrain_opaque_cull_back_pipe : vk_world_local_opaque_cull_back_pipe;
            } else {
                desired_pipe = vk_world_opaque_cull_back_pipe;
            }
        } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
            desired_pipe = force_no_cull ? vk_world_alpha_test_no_cull_pipe : vk_world_alpha_test_cull_back_pipe;
        } else {
            desired_pipe = mat.decal_modulate
                               ? vk_world_decal_modulate_pipe
                               : (mat.additive ? (force_no_cull ? vk_world_additive_no_cull_pipe
                                                                : vk_world_additive_cull_back_pipe)
                                               : (force_no_cull ? vk_world_translucent_no_cull_pipe
                                                                : vk_world_translucent_cull_back_pipe));
        }
        if (desired_pipe == VK_NULL_HANDLE) continue;

        const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
        const bool is_dynamic = (link && link->state_entity != entt::null);

        const uint32_t draw_idx = alloc_world_draw(draw_data);
        if (draw_idx == UINT32_MAX) break;

        if (desired_pipe != active_pipe) {
            flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
            run_count = 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired_pipe);
            active_pipe = desired_pipe;
            io_pipe_binds += 1u;
        }

        if (is_dynamic) {
            flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
            run_count = 0u;
            const WorldPushConstants pc{
                view_proj * render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model
            };
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
            io_push_bytes += static_cast<uint32_t>(sizeof(pc));
            static_mvp_pushed = false;
            vkCmdDrawIndexed(cmd, batch.index_count, 1u, batch.first_index, 0, draw_idx);
            io_draw_calls += 1u;
        } else {
            if (!static_mvp_pushed) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                const WorldPushConstants pc{ view_proj };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                static_mvp_pushed = true;
            }
            uint32_t cmd_idx = 0u;
            if (!push_indirect_cmd(batch.index_count, batch.first_index, draw_idx, cmd_idx)) break;
            if (run_count == 0u) run_start = cmd_idx;
            run_count += 1u;
        }
    }
    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
}

void WorldRenderer::Impl::draw_prop_batch_list(VkCommandBuffer cmd, std::vector<entt::entity>& batch_entities,
                                               VkBuffer prop_vb, VkBuffer prop_ib, VkBuffer skinned_vb,
                                               VkBuffer skinned_ib, const glm::mat4& view_proj,
                                               const glm::vec3& sort_ref_pos, scene::RenderPassKind pass_kind,
                                               const CameraParams& camera, uint32_t& io_draw_calls,
                                               uint32_t& io_pipe_binds, uint32_t& io_push_bytes, bool use_refl_pipes,
                                               PropLighting lighting, bool monitor_pass, bool /*use_rt_pipes*/) {

    if (batch_entities.empty()) return;
    const bool simple_lighting = lighting != PropLighting::Full;

    if (pass_kind != scene::RenderPassKind::Translucent) {
        scratch_sort_keys.clear();
        scratch_sort_keys.reserve(batch_entities.size());
        const auto& cb_pool = render_registry.storage<CullBoundsComponent>();
        const auto& pb_pool = render_registry.storage<RenderPropBatchComponent>();
        const auto& link_pool = render_registry.storage<DynamicEntityLinkComponent>();
        const auto& st_pool = render_registry.storage<DynamicEntityStateComponent>();
        for (entt::entity e : batch_entities) {
            const auto& cb = cb_pool.get(e);
            const auto& pb = pb_pool.get(e);
            const uint32_t mat_idx = pb.material_index;
            const bool no_cull =
                camera.debug_no_cull || (mat_idx < gpu_materials.size() && gpu_materials[mat_idx].no_cull);
            glm::vec3 sc = cb.sort_center;
            if (link_pool.contains(e)) {
                const entt::entity st_ent = link_pool.get(e).state_entity;
                if (st_ent != entt::null && st_pool.contains(st_ent)) {
                    sc = glm::vec3(st_pool.get(st_ent).active_model * glm::vec4(sc, 1.0f));
                }
            }
            const glm::vec3 d = sc - sort_ref_pos;
            const bool valid_mat = mat_idx < gpu_materials.size();
            const uint32_t extra = valid_mat ? gpu_materials[mat_idx].prop_extra_flags : 0u;
            const bool special_eye_teeth =
                pass_kind == scene::RenderPassKind::Opaque &&
                (((extra & k_prop_flag_shader_teeth) != 0u) ||
                 (pb.has_eyeball_meta && ((extra & (k_prop_flag_shader_eyes | k_prop_flag_shader_eye_refract)) != 0u)));
            const bool is_simple = !use_refl_pipes && !pb.is_skinned && !special_eye_teeth && simple_lighting &&
                                   ((extra & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u);
            const uint32_t sort_key_flags =
                (pb.is_skinned ? 8u : 0u) | (special_eye_teeth ? 4u : 0u) | (no_cull ? 2u : 0u) | (is_simple ? 0u : 1u);
            scratch_sort_keys.push_back(SortDrawKey{ glm::dot(d, d), sort_key_flags, e });
        }
        std::sort(scratch_sort_keys.begin(), scratch_sort_keys.end(), [](const SortDrawKey& a, const SortDrawKey& b) {
            if (a.no_cull != b.no_cull) return a.no_cull < b.no_cull;
            if (a.dist_sq != b.dist_sq) return a.dist_sq < b.dist_sq;
            return entt::to_integral(a.entity) < entt::to_integral(b.entity);
        });
        for (size_t i = 0; i < scratch_sort_keys.size(); ++i) {
            batch_entities[i] = scratch_sort_keys[i].entity;
        }
    }

    int active_geo = -1; // 0 = static prop, 1 = skinned prop
    VkPipeline active_pipe = VK_NULL_HANDLE;
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    const VkDeviceSize vb_offset = 0;
    const VkShaderStageFlags k_push_stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    bool mvp_pushed = false;
    uint32_t run_start = 0u;
    uint32_t run_count = 0u;

    for (entt::entity e : batch_entities) {
        const auto& pb = render_registry.get<RenderPropBatchComponent>(e);
        const auto& cb = render_registry.get<CullBoundsComponent>(e);
        if (pb.index_count == 0 || pb.material_index >= gpu_materials.size()) continue;
        const GpuMaterial& mat = gpu_materials[pb.material_index];

        const int want_geo = pb.is_skinned ? 1 : 0;
        if (want_geo == 1) {
            if (skinned_vb == VK_NULL_HANDLE || skinned_ib == VK_NULL_HANDLE) continue;
        } else {
            if (prop_vb == VK_NULL_HANDLE || prop_ib == VK_NULL_HANDLE) continue;
        }

        const bool force_no_cull = mat.no_cull || camera.debug_no_cull;
        VkPipeline desired_pipe = VK_NULL_HANDLE;
        const bool is_teeth = (mat.prop_extra_flags & k_prop_flag_shader_teeth) != 0u;
        const bool is_eyes = pb.has_eyeball_meta && (mat.prop_extra_flags & k_prop_flag_shader_eyes) != 0u;
        const bool is_eye_refract =
            pb.has_eyeball_meta && (mat.prop_extra_flags & k_prop_flag_shader_eye_refract) != 0u;
        if (monitor_pass) {
            if (pass_kind == scene::RenderPassKind::Opaque && (is_teeth || is_eyes || is_eye_refract)) {
                const size_t kind = is_eye_refract ? 2u : (is_eyes ? 1u : 0u);
                desired_pipe = vk_monitor_special_prop_pipe[kind][pb.is_skinned ? 1u : 0u];
            } else {
                desired_pipe = pb.is_skinned ? vk_monitor_skinned_prop_pipe : vk_monitor_prop_pipe;
            }
        } else if (pass_kind == scene::RenderPassKind::Opaque && (is_teeth || is_eyes || is_eye_refract)) {
            if (use_refl_pipes) {
                if (is_eye_refract) {
                    desired_pipe = pb.is_skinned
                                       ? (force_no_cull ? vk_refl_eye_refract_skinned_no_cull_pipe
                                                        : vk_refl_eye_refract_skinned_pipe)
                                       : (force_no_cull ? vk_refl_eye_refract_no_cull_pipe : vk_refl_eye_refract_pipe);
                } else if (is_eyes) {
                    desired_pipe = pb.is_skinned
                                       ? (force_no_cull ? vk_refl_eyes_skinned_no_cull_pipe : vk_refl_eyes_skinned_pipe)
                                       : (force_no_cull ? vk_refl_eyes_no_cull_pipe : vk_refl_eyes_pipe);
                } else {
                    desired_pipe = pb.is_skinned ? (force_no_cull ? vk_refl_teeth_skinned_no_cull_pipe
                                                                  : vk_refl_teeth_skinned_pipe)
                                                 : (force_no_cull ? vk_refl_teeth_no_cull_pipe : vk_refl_teeth_pipe);
                }
            } else {
                if (is_eye_refract) {
                    desired_pipe = pb.is_skinned ? (force_no_cull ? vk_eye_refract_skinned_opaque_no_cull_pipe
                                                                  : vk_eye_refract_skinned_opaque_pipe)
                                                 : (force_no_cull ? vk_eye_refract_opaque_no_cull_pipe
                                                                  : vk_eye_refract_opaque_pipe);
                } else if (is_eyes) {
                    desired_pipe = pb.is_skinned ? (force_no_cull ? vk_eyes_skinned_opaque_no_cull_pipe
                                                                  : vk_eyes_skinned_opaque_pipe)
                                                 : (force_no_cull ? vk_eyes_opaque_no_cull_pipe : vk_eyes_opaque_pipe);
                } else {
                    desired_pipe =
                        pb.is_skinned
                            ? (force_no_cull ? vk_teeth_skinned_opaque_no_cull_pipe : vk_teeth_skinned_opaque_pipe)
                            : (force_no_cull ? vk_teeth_opaque_no_cull_pipe : vk_teeth_opaque_pipe);
                }
            }
        } else if (pb.is_skinned) {
            if (use_refl_pipes) {
                desired_pipe = force_no_cull ? vk_refl_skinned_prop_no_cull_pipe : vk_refl_skinned_prop_cull_back_pipe;
            } else if (pass_kind == scene::RenderPassKind::Opaque) {
                desired_pipe =
                    force_no_cull ? vk_skinned_prop_opaque_no_cull_pipe : vk_skinned_prop_opaque_cull_back_pipe;
            } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
                desired_pipe =
                    force_no_cull ? vk_skinned_prop_alpha_test_no_cull_pipe : vk_skinned_prop_alpha_test_cull_back_pipe;
            } else {
                desired_pipe = mat.decal_modulate
                                   ? vk_skinned_prop_decal_modulate_pipe
                                   : (mat.additive ? vk_skinned_prop_additive_pipe : vk_skinned_prop_translucent_pipe);
            }
        } else {
            if (use_refl_pipes) {
                desired_pipe = force_no_cull ? vk_refl_prop_no_cull_pipe : vk_refl_prop_cull_back_pipe;
            } else if (pass_kind == scene::RenderPassKind::Opaque) {
                const bool use_simple =
                    simple_lighting &&
                    (mat.prop_extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light | k_prop_flag_chemical_slime)) ==
                        0u;
                desired_pipe = use_simple
                                   ? (force_no_cull ? vk_prop_simple_no_cull_pipe : vk_prop_simple_cull_back_pipe)
                                   : (force_no_cull ? vk_prop_opaque_no_cull_pipe : vk_prop_opaque_cull_back_pipe);
            } else if (pass_kind == scene::RenderPassKind::AlphaTest) {
                const bool use_simple =
                    simple_lighting &&
                    (mat.prop_extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light | k_prop_flag_chemical_slime)) ==
                        0u;
                desired_pipe =
                    use_simple ? (force_no_cull ? vk_prop_simple_alpha_test_no_cull_pipe
                                                : vk_prop_simple_alpha_test_cull_back_pipe)
                               : (force_no_cull ? vk_prop_alpha_test_no_cull_pipe : vk_prop_alpha_test_cull_back_pipe);
            } else {
                desired_pipe = mat.decal_modulate
                                   ? vk_prop_decal_modulate_pipe
                                   : (mat.additive ? vk_prop_additive_pipe : vk_prop_translucent_pipe);
            }
        }
        if (desired_pipe == VK_NULL_HANDLE) continue;

        PropDrawDataGpu pd{};
        if (!build_prop_draw_data(e, pb, cb, mat, camera, pd)) continue;
        constexpr uint32_t k_required_baked_flags = k_mat_flag_alpha_test | k_mat_flag_prop_vhv;
        constexpr uint32_t k_incompatible_baked_flags =
            k_mat_flag_unlit | k_mat_flag_sky3d | k_mat_flag_has_detail | k_mat_flag_has_env_map | k_mat_flag_refract;
        // Static batches have world-space bounds. Retain clustered lighting wherever a local light can reach.
        if (lighting == PropLighting::BakedCoverage && !pb.is_skinned &&
            (pd.flags & (k_required_baked_flags | k_incompatible_baked_flags)) == k_required_baked_flags &&
            (pd.extra_flags & (k_prop_flag_phong | k_prop_flag_rim_light)) == 0u &&
            !render_registry.all_of<DynamicEntityLinkComponent>(e) &&
            !batch_intersects_non_baked_local_lights(cb.bounds_min, cb.bounds_max)) {
            desired_pipe = vk_prop_baked_coverage_pipes[force_no_cull ? 1u : 0u];
        }
        const uint32_t draw_idx = alloc_prop_draw(pd);
        if (draw_idx == UINT32_MAX) break;

        if (active_geo != want_geo || desired_pipe != active_pipe) {
            flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
            run_count = 0u;
            if (active_geo != want_geo) {
                if (want_geo == 1) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &skinned_vb, &vb_offset);
                    vkCmdBindIndexBuffer(cmd, skinned_ib, 0, skinned_index_type);
                } else {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &prop_vb, &vb_offset);
                    vkCmdBindIndexBuffer(cmd, prop_ib, 0, prop_index_type);
                }
                active_geo = want_geo;
            }
            if (desired_pipe != active_pipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired_pipe);
                active_pipe = desired_pipe;
                io_pipe_binds += 1u;
            }
        }

        if (!mvp_pushed) {
            const PropPushConstants pc{ view_proj };
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
            io_push_bytes += static_cast<uint32_t>(sizeof(pc));
            mvp_pushed = true;
        }

        uint32_t cmd_idx = 0u;
        if (!push_indirect_cmd(pb.index_count, pb.first_index, draw_idx, cmd_idx, pb.vertex_offset)) break;
        if (run_count == 0u) run_start = cmd_idx;
        run_count += 1u;
    }
    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
}

void WorldRenderer::Impl::draw_translucent_interleaved(
    VkCommandBuffer cmd, const std::vector<entt::entity>& world_list, const std::vector<entt::entity>& prop_list,
    VkBuffer world_vb, VkBuffer world_ib, VkBuffer prop_vb, VkBuffer prop_ib, VkBuffer skinned_vb, VkBuffer skinned_ib,
    const glm::vec3& ref_pos, const glm::mat4& view_proj, const CameraParams& camera, uint32_t& io_draw_calls,
    uint32_t& io_pipe_binds, uint32_t& io_push_bytes, bool monitor_pass) {

    auto& items = scratch_translucent_items;
    items.clear();
    const bool can_world = (world_vb != VK_NULL_HANDLE && world_ib != VK_NULL_HANDLE);
    const bool can_prop = (prop_vb != VK_NULL_HANDLE && prop_ib != VK_NULL_HANDLE) ||
                          (skinned_vb != VK_NULL_HANDLE && skinned_ib != VK_NULL_HANDLE);
    items.reserve((can_world ? world_list.size() : 0u) + (can_prop ? prop_list.size() : 0u));
    auto push_sort_item = [&](entt::entity e, bool is_prop) {
        const auto& cb = render_registry.get<CullBoundsComponent>(e);
        glm::vec3 sc = cb.sort_center;
        if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
            link && link->state_entity != entt::null) {
            sc = glm::vec3(render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model *
                           glm::vec4(sc, 1.0f));
        }
        const glm::vec3 d = sc - ref_pos;
        items.push_back(TranslucentDrawItem{ glm::dot(d, d), e, is_prop });
    };
    if (can_world) {
        for (entt::entity e : world_list)
            push_sort_item(e, false);
    }
    if (can_prop) {
        for (entt::entity e : prop_list)
            push_sort_item(e, true);
    }
    if (items.empty()) return;

    std::sort(items.begin(), items.end(),
              [](const TranslucentDrawItem& a, const TranslucentDrawItem& b) { return a.dist_sq > b.dist_sq; });

    int active_geo = -1; // 0=world, 1=prop, 2=skinned
    VkPipeline active_pipe = VK_NULL_HANDLE;
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    const VkDeviceSize vb_offset = 0;
    const VkShaderStageFlags k_push_stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    bool static_mvp_pushed = false;
    uint32_t run_start = 0u;
    uint32_t run_count = 0u;

    for (const auto& item : items) {
        const auto& cb = render_registry.get<CullBoundsComponent>(item.entity);
        if (!item.is_prop) {
            const auto& batch = render_registry.get<RenderWorldBatchComponent>(item.entity);
            if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[batch.material_index];
            const bool force_no_cull = mat.no_cull || camera.debug_no_cull;
            VkPipeline pipe;
            if (monitor_pass) {
                const size_t blend = mat.additive ? 1u : 0u;
                pipe = mat.decal_modulate ? vk_monitor_world_translucent_pipe[2]
                       : force_no_cull    ? vk_monitor_world_translucent_pipe[blend]
                                          : vk_monitor_world_translucent_cull_back_pipe[blend];
            } else {
                pipe = mat.decal_modulate
                           ? vk_world_decal_modulate_pipe
                           : (mat.additive
                                  ? (force_no_cull ? vk_world_additive_no_cull_pipe : vk_world_additive_cull_back_pipe)
                                  : (force_no_cull ? vk_world_translucent_no_cull_pipe
                                                   : vk_world_translucent_cull_back_pipe));
            }
            if (pipe == VK_NULL_HANDLE) continue;

            const uint32_t draw_idx = alloc_world_draw(build_world_draw_data(batch, cb, mat, camera));
            if (draw_idx == UINT32_MAX) break;

            if (active_geo != 0 || pipe != active_pipe) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                if (active_geo != 0) {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &world_vb, &vb_offset);
                    vkCmdBindIndexBuffer(cmd, world_ib, 0, world_index_type);
                    active_geo = 0;
                }
                if (pipe != active_pipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    active_pipe = pipe;
                    io_pipe_binds += 1u;
                }
            }

            const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(item.entity);
            if (link && link->state_entity != entt::null) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                const WorldPushConstants pc{
                    view_proj * render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model
                };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                static_mvp_pushed = false;
                vkCmdDrawIndexed(cmd, batch.index_count, 1u, batch.first_index, 0, draw_idx);
                io_draw_calls += 1u;
            } else {
                if (!static_mvp_pushed) {
                    const WorldPushConstants pc{ view_proj };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                    io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                    static_mvp_pushed = true;
                }
                uint32_t cmd_idx = 0u;
                if (!push_indirect_cmd(batch.index_count, batch.first_index, draw_idx, cmd_idx)) break;
                if (run_count == 0u) run_start = cmd_idx;
                run_count += 1u;
            }
        } else {
            const auto& pb = render_registry.get<RenderPropBatchComponent>(item.entity);
            if (pb.index_count == 0 || pb.material_index >= gpu_materials.size()) continue;
            const GpuMaterial& mat = gpu_materials[pb.material_index];
            const int want_geo = pb.is_skinned ? 2 : 1;
            if (want_geo == 2) {
                if (skinned_vb == VK_NULL_HANDLE || skinned_ib == VK_NULL_HANDLE) continue;
            } else {
                if (prop_vb == VK_NULL_HANDLE || prop_ib == VK_NULL_HANDLE) continue;
            }
            const size_t mon_blend_idx = mat.decal_modulate ? 2u : (mat.additive ? 1u : 0u);
            const VkPipeline pipe =
                monitor_pass
                    ? (pb.is_skinned ? vk_monitor_skinned_translucent_pipe[mon_blend_idx]
                                     : vk_monitor_prop_translucent_pipe[mon_blend_idx])
                    : (pb.is_skinned
                           ? (mat.decal_modulate
                                  ? vk_skinned_prop_decal_modulate_pipe
                                  : (mat.additive ? vk_skinned_prop_additive_pipe : vk_skinned_prop_translucent_pipe))
                           : (mat.decal_modulate
                                  ? vk_prop_decal_modulate_pipe
                                  : (mat.additive ? vk_prop_additive_pipe : vk_prop_translucent_pipe)));
            if (pipe == VK_NULL_HANDLE) continue;

            PropDrawDataGpu pd{};
            if (!build_prop_draw_data(item.entity, pb, cb, mat, camera, pd)) continue;
            const uint32_t draw_idx = alloc_prop_draw(pd);
            if (draw_idx == UINT32_MAX) break;

            if (active_geo != want_geo || pipe != active_pipe) {
                flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
                run_count = 0u;
                if (active_geo != want_geo) {
                    if (want_geo == 2) {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &skinned_vb, &vb_offset);
                        vkCmdBindIndexBuffer(cmd, skinned_ib, 0, skinned_index_type);
                    } else {
                        vkCmdBindVertexBuffers(cmd, 0, 1, &prop_vb, &vb_offset);
                        vkCmdBindIndexBuffer(cmd, prop_ib, 0, prop_index_type);
                    }
                    active_geo = want_geo;
                }
                if (pipe != active_pipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    active_pipe = pipe;
                    io_pipe_binds += 1u;
                }
            }
            if (!static_mvp_pushed) {
                const PropPushConstants pc{ view_proj };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(pc), &pc);
                io_push_bytes += static_cast<uint32_t>(sizeof(pc));
                static_mvp_pushed = true;
            }
            uint32_t cmd_idx = 0u;
            if (!push_indirect_cmd(pb.index_count, pb.first_index, draw_idx, cmd_idx, pb.vertex_offset)) break;
            if (run_count == 0u) run_start = cmd_idx;
            run_count += 1u;
        }
    }
    flush_indirect_run(cmd, run_start, run_count, io_draw_calls);
}

void WorldRenderer::Impl::draw_water_list(VkCommandBuffer cmd, std::vector<entt::entity>& water_list, VkBuffer world_vb,
                                          VkBuffer world_ib, const glm::mat4& view_proj, const glm::vec3& sort_ref_pos,
                                          uint32_t refract_tex_bindless, uint32_t depth_1x_tex_bindless,
                                          bool has_depth_tex, bool simple_water, bool no_sun_glint, bool depth_only,
                                          uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes,
                                          VkPipeline pipe_override) {

    const VkPipeline active_pipe =
        (pipe_override != VK_NULL_HANDLE) ? pipe_override : (depth_only ? vk_water_depth_only_pipe : vk_water_pipe);
    if (water_list.empty() || active_pipe == VK_NULL_HANDLE || world_vb == VK_NULL_HANDLE ||
        world_ib == VK_NULL_HANDLE) {
        return;
    }
    if (!depth_only && water_list.size() > 1u) {
        std::sort(water_list.begin(), water_list.end(), [&](entt::entity a, entt::entity b) {
            auto center_of = [&](entt::entity e) -> glm::vec3 {
                const auto& cb = render_registry.get<CullBoundsComponent>(e);
                if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                    link && link->state_entity != entt::null) {
                    return glm::vec3(render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model *
                                     glm::vec4(cb.sort_center, 1.0f));
                }
                return cb.sort_center;
            };
            const glm::vec3 da = center_of(a) - sort_ref_pos;
            const glm::vec3 db = center_of(b) - sort_ref_pos;
            return glm::dot(da, da) > glm::dot(db, db);
        });
    }
    const VkDeviceSize vb_offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &world_vb, &vb_offset);
    vkCmdBindIndexBuffer(cmd, world_ib, 0, water_index_type);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, active_pipe);
    io_pipe_binds += 1u;

    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    for (entt::entity e : water_list) {
        const auto& batch = render_registry.get<RenderWorldBatchComponent>(e);
        const auto& cb = render_registry.get<CullBoundsComponent>(e);
        if (batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
        const GpuMaterial& mat = gpu_materials[batch.material_index];

        WaterPushConstants pc{};
        pc.view_proj = view_proj;
        glm::vec3 model_pos(0.0f);
        glm::vec4 model_quat(0.0f, 0.0f, 0.0f, 1.0f);
        if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
            link && link->state_entity != entt::null) {
            const auto& st = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
            model_pos = st.active_pos;
            model_quat = st.active_quat;
        }
        uint32_t env_cube_idx = mat.env_cubemap_bindless;
        uint32_t draw_flags = (mat.base_flags & k_mat_flag_has_env_map);
        if (batch.env_cubemap_bindless != rhi::k_invalid_bindless_index) {
            env_cube_idx = batch.env_cubemap_bindless;
            draw_flags |= k_mat_flag_has_env_map;
        }
        if (cb.is_3d_skybox) draw_flags |= k_mat_flag_sky3d;
        if (has_depth_tex && !cb.is_3d_skybox && !simple_water) draw_flags |= k_mat_flag_has_depth_tex;
        if (simple_water) draw_flags |= k_mat_flag_water_simple;
        if (no_sun_glint) draw_flags |= k_mat_flag_water_no_sun_glint;

        pc.model_pos = model_pos;
        pc.water_mat_index = mat.water_mat_index;
        pc.model_quat = model_quat;
        pc.cubemap_index = env_cube_idx;
        pc.refract_tex_index = refract_tex_bindless;
        pc.depth_tex_index = depth_1x_tex_bindless;
        pc.draw_flags = draw_flags;

        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
        io_push_bytes += static_cast<uint32_t>(sizeof(pc));
        vkCmdDrawIndexed(cmd, batch.index_count, 1, batch.first_index, 0, 0);
        io_draw_calls += 1u;
    }
}

void WorldRenderer::Impl::draw_sprite_list(VkCommandBuffer cmd, std::vector<entt::entity>& sprite_entities,
                                           const glm::mat4& view_proj, const glm::vec3& cam_pos,
                                           const glm::vec3& cam_right, const glm::vec3& cam_up, float sim_time,
                                           uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes) {

    if (sprite_entities.empty()) return;
    std::sort(sprite_entities.begin(), sprite_entities.end(), [&](entt::entity a, entt::entity b) {
        const glm::vec3 da = render_registry.get<RenderSpriteComponent>(a).active_pos - cam_pos;
        const glm::vec3 db = render_registry.get<RenderSpriteComponent>(b).active_pos - cam_pos;
        return glm::dot(da, da) > glm::dot(db, db);
    });

    VkPipeline active_pipe = VK_NULL_HANDLE;
    const VkPipelineLayout layout = rhi->shared_pipeline_layout();
    for (entt::entity e : sprite_entities) {
        const auto& sp = render_registry.get<RenderSpriteComponent>(e);
        const auto& cb = render_registry.get<CullBoundsComponent>(e);
        if (!sp.active_visible || sp.material_index >= gpu_materials.size()) continue;
        const GpuMaterial& mat = gpu_materials[sp.material_index];

        const bool is_additive =
            mat.additive || sp.active_render_mode == 3 || sp.active_render_mode == 5 || sp.active_render_mode == 9;
        const VkPipeline desired = is_additive ? vk_sprite_additive_pipe : vk_sprite_alpha_pipe;
        if (desired == VK_NULL_HANDLE) continue;
        if (desired != active_pipe) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, desired);
            active_pipe = desired;
            io_pipe_binds += 1u;
        }

        const float half_w = 0.5f * sp.base_width * sp.active_scale;
        const float half_h = 0.5f * sp.base_height * sp.active_scale;
        const glm::vec3 lin_color = math::srgb_to_linear(sp.active_color) * sp.hdr_color_scale;

        glm::vec3 pos = sp.active_pos;
        if (sp.drift_amplitude > 0.0f && sp.drift_speed > 0.0f) {
            pos += sp.drift_dir * (std::sin(sim_time * sp.drift_speed + sp.drift_phase) * sp.drift_amplitude);
        }
        glm::vec3 sp_right = cam_right;
        glm::vec3 sp_up = cam_up;
        if (sp.rotation_speed != 0.0f || sp.drift_phase != 0.0f) {
            const float ang = glm::radians(sp.rotation_speed * sim_time) + sp.drift_phase;
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            sp_right = cam_right * ca + cam_up * sa;
            sp_up = -cam_right * sa + cam_up * ca;
        }

        SpritePushConstants pc{};
        pc.view_proj = view_proj;
        pc.center_and_scale = glm::vec4(pos, half_w);
        pc.cam_right_and_height = glm::vec4(sp_right, half_h);
        const uint32_t packed_flags = (is_additive ? 1u : 0u) | (cb.is_3d_skybox ? 2u : 0u);
        const uint32_t packed = (mat.base_tex_bindless & 0xFFFFu) | (packed_flags << 16u);
        float packed_as_float = 0.0f;
        std::memcpy(&packed_as_float, &packed, sizeof(float));
        pc.cam_up_and_tex_flags = glm::vec4(sp_up, packed_as_float);
        pc.tint_and_alpha = glm::vec4(lin_color, sp.active_alpha);

        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(pc), &pc);
        io_push_bytes += static_cast<uint32_t>(sizeof(pc));
        vkCmdDraw(cmd, 6, 1, 0, 0);
        io_draw_calls += 1u;
    }
}

} // namespace slw::renderer
