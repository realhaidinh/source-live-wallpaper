#include "world_renderer_internal.hpp"
#include "monitor_light_culling.hpp"
#include "shadow_cascade.hpp"

namespace slw::renderer {

void WorldRenderer::Impl::record_scene_passes(FrameRecordContext& ctx) {
    rhi::ICommandList& cmd = *ctx.cmd;
    const CameraParams& camera = *ctx.camera;
    const FrameGpuQuery* gpu_query = ctx.gpu_query;
    const AtmosphereParams* atmosphere = ctx.atmosphere;
    const std::span<const DynamicDrawTransform> dynamic_transforms = ctx.dynamic_transforms;
    const uint32_t rw = ctx.rw;
    const uint32_t rh = ctx.rh;
    const bool use_msaa = ctx.use_msaa;
    const GraphicsConfig& gfx = graphics;
    const bool simple_water = ctx.simple_water;
    const auto& basis = ctx.basis;
    const auto& world_view = ctx.world_view;
    const auto& world_proj = ctx.world_proj;
    const auto& world_view_proj = ctx.world_view_proj;
    const auto& sky2d_view_proj = ctx.sky2d_view_proj;
    const auto& sky3d_view_proj = ctx.sky3d_view_proj;
    const auto& sky_cam_pos = ctx.sky_cam_pos;
    auto& vis = scratch_vis;
    auto& sky3d_water = scratch_sky3d_water;
    auto& world_water = scratch_world_water;
    auto& sky3d_sprites = scratch_sky3d_sprites;
    auto& world_sprites = scratch_world_sprites;
    auto& sky3d_prop_opaque = scratch_sky3d_prop_opaque;
    auto& sky3d_prop_alpha_test = scratch_sky3d_prop_alpha_test;
    auto& sky3d_prop_translucent = scratch_sky3d_prop_translucent;
    auto& world_prop_opaque = scratch_world_prop_opaque;
    auto& world_prop_alpha_test = scratch_world_prop_alpha_test;
    auto& world_prop_translucent = scratch_world_prop_translucent;
    const bool has_sky3d_draws = ctx.has_sky3d_draws;
    const float world_max_depth = ctx.world_max_depth;
    const bool has_water_draws = ctx.has_water_draws;
    const bool need_refraction = ctx.need_refraction;
    const bool split_translucency = has_water_draws || need_refraction;
    const bool has_planar_refl = ctx.has_planar_refl;
    const float dominant_plane_z = ctx.dominant_plane_z;
    const auto& refl_view_proj = ctx.refl_view_proj;
    const auto& refl_sky2d_view_proj = ctx.refl_sky2d_view_proj;
    const auto& refl_sky3d_view_proj = ctx.refl_sky3d_view_proj;
    auto& refl_world_opaque = scratch_refl_world_opaque;
    auto& refl_world_alpha_test = scratch_refl_world_alpha_test;
    auto& refl_prop_opaque = scratch_refl_prop_opaque;
    auto& refl_prop_alpha_test = scratch_refl_prop_alpha_test;
    auto& refl_sky3d_opaque = scratch_refl_sky3d_opaque;
    auto& refl_sky3d_alpha_test = scratch_refl_sky3d_alpha_test;
    auto& refl_sky3d_prop_opaque = scratch_refl_sky3d_prop_opaque;
    auto& refl_sky3d_prop_alpha_test = scratch_refl_sky3d_prop_alpha_test;
    const auto& refl_cam_pos = ctx.refl_cam_pos;
    auto& gpu_lights = scratch_gpu_lights;
    const uint32_t non_baked_point_spot_count = ctx.non_baked_point_spot_count;
    const uint32_t dir_light_offset = ctx.dir_light_offset;
    const uint32_t total_gpu_lights = ctx.total_gpu_lights;
    const bool debug_clusters = ctx.debug_clusters;
    bool& rt_contact_active = ctx.rt_contact_active;
    bool& rt_materials_active = ctx.rt_materials_active;
    bool& rt_water_active = ctx.rt_water_active;
    const bool rt_half_res = ctx.rt_half_res;
    bool& ddgi_active = ctx.ddgi_active;
    const uint32_t rt_refl_w = ctx.rt_refl_w;
    const uint32_t rt_refl_h = ctx.rt_refl_h;
    const bool contact_depth = ctx.contact_depth;
    const bool use_shadow_atlas = ctx.use_shadow_atlas;
    const uint32_t tile_size = ctx.tile_size;
    auto& shadow_slots = scratch_shadow_slots;
    const uint32_t sun_cascade_count = ctx.sun_cascade_count;
    auto& fg = ctx.fg;
    const float frame_time = ctx.frame_time;
    const float frame_dt = ctx.frame_dt;
    const bool has_local_shadow_or_cookie = ctx.has_local_shadow_or_cookie;
    const bool has_non_baked_dir = ctx.has_non_baked_dir;
    const uint64_t rt_stage_bit = ctx.rt_stage_bit;
    uint32_t& draw_calls = ctx.draw_calls;
    uint32_t& pipe_binds = ctx.pipe_binds;
    uint32_t& push_bytes = ctx.push_bytes;

    constexpr uint32_t k_push_stages =
        rhi::k_shader_stage_vertex | rhi::k_shader_stage_fragment | rhi::k_shader_stage_compute;

    // -----------------------------------------------------------------------
    // Pass 0: Dynamic Shadow Atlas (Sun CSM + Top-N Local Spot Lights)
    // -----------------------------------------------------------------------
    const auto shadow_start = gpu_query ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!shadow_slots.empty() && shadow_slots_buffer.is_valid()) {
        const uint64_t sh_bytes = static_cast<uint64_t>(shadow_slots.size()) * sizeof(ShadowSlotDataGpu);
        if (sh_bytes > 0u) {
            rhi::BufferBarrier pre_s{};
            pre_s.buffer = shadow_slots_buffer;
            pre_s.offset = 0u;
            pre_s.size = sh_bytes;
            pre_s.src_stage = rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader |
                              rt_stage_bit | rhi::k_stage_clear;
            pre_s.src_access = rhi::k_access_shader_storage_read | rhi::k_access_transfer_write;
            pre_s.dst_stage = rhi::k_stage_clear;
            pre_s.dst_access = rhi::k_access_transfer_write;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&pre_s, 1u), {} });

            cmd.update_buffer(shadow_slots_buffer, 0u, sh_bytes, shadow_slots.data());

            rhi::BufferBarrier post_s{};
            post_s.buffer = shadow_slots_buffer;
            post_s.offset = 0u;
            post_s.size = sh_bytes;
            post_s.src_stage = rhi::k_stage_clear;
            post_s.src_access = rhi::k_access_transfer_write;
            post_s.dst_stage =
                rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader | rt_stage_bit;
            post_s.dst_access = rhi::k_access_shader_storage_read;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&post_s, 1u), {} });
        }
    }

    if ((use_shadow_atlas || contact_depth) && !shadow_slots.empty() && shadow_slots_buffer.is_valid()) {
        const uint32_t atlas_tile_count =
            contact_depth ? 1u : std::min(static_cast<uint32_t>(shadow_slots.size()), k_shadow_atlas_capacity);

        // Compute content hash to skip redundant static shadow atlas re-rasterization on stationary frames.
        uint64_t sh_hash = 14695981039346656037ull;
        auto hash_bytes = [&](const void* ptr, size_t n) {
            sh_hash = util::fnv1a_64_update(sh_hash, std::span<const std::byte>(static_cast<const std::byte*>(ptr), n));
        };
        hash_bytes(&shadow_atlas_size, sizeof(shadow_atlas_size));
        hash_bytes(&tile_size, sizeof(tile_size));
        hash_bytes(&atlas_tile_count, sizeof(atlas_tile_count));
        for (uint32_t s_idx = 0; s_idx < atlas_tile_count; ++s_idx) {
            hash_bytes(&shadow_slots[s_idx].light_view_proj, sizeof(shadow_slots[s_idx].light_view_proj));
            hash_bytes(&shadow_slots[s_idx].uv_rect, sizeof(shadow_slots[s_idx].uv_rect));
        }
        const uint32_t dyn_count = static_cast<uint32_t>(dynamic_transforms.size());
        hash_bytes(&dyn_count, sizeof(dyn_count));
        for (const auto& dt : dynamic_transforms) {
            hash_bytes(&dt.entity_id, sizeof(dt.entity_id));
            hash_bytes(&dt.visible, sizeof(dt.visible));
            hash_bytes(&dt.body_group, sizeof(dt.body_group));
            hash_bytes(&dt.model_matrix, sizeof(dt.model_matrix));
        }
        const uint32_t anim_count = atmosphere ? static_cast<uint32_t>(atmosphere->anims.size()) : 0u;
        hash_bytes(&anim_count, sizeof(anim_count));
        if (atmosphere) {
            for (const auto& a : atmosphere->anims) {
                hash_bytes(&a.entity_id, sizeof(a.entity_id));
                hash_bytes(&a.eval, sizeof(a.eval));
            }
        }
        const bool shadow_atlas_dirty = !shadow_atlas_initialized || (sh_hash != last_shadow_hash);

        if (shadow_atlas_dirty) {
            scratch_sw_at.clear();
            scratch_sw_dyn.clear();
            scratch_sp_opq.clear();
            scratch_sp_at.clear();
            scratch_ssk_opq.clear();
            scratch_ssk_at.clear();

            // Static opaque BSP geometry needs no material data. Cutouts still use this frame's draw ring.
            for (const auto ent : static_shadow_cutouts) {
                const auto& b = render_registry.get<RenderWorldBatchComponent>(ent);
                const auto& cb = render_registry.get<CullBoundsComponent>(ent);
                const auto& mat = gpu_materials[b.material_index];
                Impl::ShadowCasterCmd sc{};
                sc.index_count = b.index_count;
                sc.first_index = b.first_index;
                sc.bounds_min = cb.bounds_min;
                sc.bounds_max = cb.bounds_max;
                sc.draw_idx = alloc_world_draw(build_world_draw_data(b, cb, mat, camera));
                if (sc.draw_idx != UINT32_MAX) scratch_sw_at.push_back(sc);
            }
            auto brushes = render_registry.view<const RenderWorldBatchComponent, const CullBoundsComponent,
                                                const DynamicEntityLinkComponent>();
            for (auto [ent, b, cb, link] : brushes.each()) {
                if (cb.is_3d_skybox || b.is_water || b.pass_kind == scene::RenderPassKind::Translucent ||
                    b.index_count == 0 || b.material_index >= gpu_materials.size() || link.state_entity == entt::null)
                    continue;
                const auto& st = render_registry.get<DynamicEntityStateComponent>(link.state_entity);
                if (!st.active_visible) continue;
                Impl::ShadowCasterCmd sc{};
                sc.index_count = b.index_count;
                sc.first_index = b.first_index;
                sc.alpha_test = b.pass_kind == scene::RenderPassKind::AlphaTest;
                sc.model = st.active_model;
                math::transform_aabb(sc.model, cb.bounds_min, cb.bounds_max, sc.bounds_min, sc.bounds_max);
                if (sc.alpha_test) {
                    const auto& mat = gpu_materials[b.material_index];
                    sc.draw_idx = alloc_world_draw(build_world_draw_data(b, cb, mat, camera));
                    if (sc.draw_idx == UINT32_MAX) continue;
                }
                scratch_sw_dyn.push_back(sc);
            }

            uint32_t identity_draw = UINT32_MAX;
            auto prop_view = render_registry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
            for (auto [ent, pb, cb] : prop_view.each()) {
                if (cb.is_3d_skybox || pb.index_count == 0 || pb.material_index >= gpu_materials.size()) {
                    continue;
                }
                if (pb.pass_kind == scene::RenderPassKind::Translucent) continue;
                Impl::ShadowCasterCmd sc{};
                sc.index_count = pb.index_count;
                sc.first_index = pb.first_index;
                sc.vertex_offset = pb.vertex_offset;
                sc.alpha_test = pb.pass_kind == scene::RenderPassKind::AlphaTest;
                const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(ent);
                sc.dynamic = pb.is_skinned || link != nullptr;
                // shadow.hlsl only reads transform, bone offset and cutout data.
                PropDrawDataGpu pd{};
                if (link && link->state_entity != entt::null) {
                    const auto& st = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                    if (pb.is_skinned && st.active_bone_offset == UINT32_MAX) continue;
                    pd.bone_offset = st.active_bone_offset;
                    pd.model_pos = st.active_pos;
                    pd.model_quat = st.active_quat;
                    math::transform_aabb(st.active_model, cb.bounds_min, cb.bounds_max, sc.bounds_min, sc.bounds_max);
                } else {
                    sc.bounds_min = cb.bounds_min;
                    sc.bounds_max = cb.bounds_max;
                }
                if (sc.alpha_test) {
                    const auto& mat = gpu_materials[pb.material_index];
                    pd.base_tex_index = mat.base_tex_bindless;
                    pd.alpha_test_ref = mat.alpha_test_ref;
                }
                if (!sc.dynamic && !sc.alpha_test) {
                    if (identity_draw == UINT32_MAX) identity_draw = alloc_prop_draw(pd);
                    sc.draw_idx = identity_draw;
                } else {
                    sc.draw_idx = alloc_prop_draw(pd);
                }
                if (sc.draw_idx == UINT32_MAX) break;
                if (pb.is_skinned) {
                    (sc.alpha_test ? scratch_ssk_at : scratch_ssk_opq).push_back(sc);
                } else {
                    (sc.alpha_test ? scratch_sp_at : scratch_sp_opq).push_back(sc);
                }
            }

            cmd.transition_image(
                shadow_atlas_tex, rhi::k_image_aspect_depth,
                shadow_atlas_initialized ? rhi::ImageLayout::DepthReadOnly : rhi::ImageLayout::Undefined,
                rhi::ImageLayout::DepthAttachment,
                shadow_atlas_initialized ? (rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader)
                                         : rhi::k_stage_none,
                shadow_atlas_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                rhi::k_access_depth_stencil_attachment_read | rhi::k_access_depth_stencil_attachment_write);

            rhi::RenderingAttachment depth_att{};
            depth_att.texture = shadow_atlas_tex;
            depth_att.layout = rhi::ImageLayout::DepthAttachment;
            depth_att.load_op = rhi::LoadOp::Clear;
            depth_att.store_op = rhi::StoreOp::Store;
            depth_att.clear_depth = 1.0f;

            rhi::RenderingInfo sri{};
            sri.render_area = { 0, 0, shadow_atlas_size, shadow_atlas_height };
            sri.depth_attachment = &depth_att;

            cmd.begin_rendering(sri);
            cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

            auto draw_static_world = [&](uint32_t s_idx, const scene::FrustumPlanes& tile_frustum) {
                auto& tile = static_shadow_tiles[s_idx];
                if (!tile.valid || tile.view_proj != shadow_slots[s_idx].light_view_proj) {
                    tile.draws.clear();
                    tile.view_proj = shadow_slots[s_idx].light_view_proj;
                    tile.valid = true;
                    for (const auto& range : static_shadow_world) {
                        if (!tile_frustum.intersects_aabb(range.bounds_min, range.bounds_max)) continue;
                        if (!tile.draws.empty()) {
                            auto& prev = tile.draws.back();
                            if (detail::can_merge_shadow_ranges(prev.first_index, prev.index_count, range.first_index,
                                                                range.index_count)) {
                                prev.index_count += range.index_count;
                                continue;
                            }
                        }
                        tile.draws.push_back({ range.index_count, 1u, range.first_index, 0, 0u });
                    }
                }
                if (!tile.draws.empty()) {
                    cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, shadow_world_pipe);
                    ++pipe_binds;
                    const auto start = draw_ring_slot * k_max_indirect_cmds_per_frame + indirect_cmd_cursor;
                    const auto count = static_cast<uint32_t>(tile.draws.size());
                    if (indirect_cmds_mapped && count <= k_max_indirect_cmds_per_frame - indirect_cmd_cursor) {
                        std::memcpy(indirect_cmds_mapped + start, tile.draws.data(),
                                    count * sizeof(rhi::DrawIndexedIndirectCommand));
                        indirect_cmd_cursor += count;
                        flush_indirect_run(cmd, start, count, draw_calls);
                    } else {
                        for (const auto& draw : tile.draws) {
                            cmd.draw_indexed(draw.index_count, 1u, draw.first_index, 0, 0u);
                            ++draw_calls;
                        }
                    }
                }
            };

            bool dynamic_only = false;
            auto emit_mdi_shadow_bucket = [&](const std::vector<Impl::ShadowCasterCmd>& bucket,
                                              rhi::PipelineHandle pipe, const scene::FrustumPlanes& frustum) {
                if (bucket.empty() || !pipe.is_valid()) return;
                uint32_t run_start = 0u;
                uint32_t run_count = 0u;
                for (const auto& sc : bucket) {
                    if (dynamic_only && !sc.dynamic) continue;
                    if (!frustum.intersects_aabb(sc.bounds_min, sc.bounds_max)) continue;
                    uint32_t cmd_idx = 0u;
                    if (!push_indirect_cmd(sc.index_count, sc.first_index, sc.draw_idx, cmd_idx, sc.vertex_offset))
                        break;
                    if (run_count == 0u) run_start = cmd_idx;
                    run_count += 1u;
                }
                if (run_count > 0u) {
                    cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, pipe);
                    pipe_binds += 1u;
                    flush_indirect_run(cmd, run_start, run_count, draw_calls);
                }
            };

            for (uint32_t s_idx = 0; s_idx < atlas_tile_count; ++s_idx) {
                if (shadow_slots[s_idx].uv_rect.z <= 0.0f) continue;
                const uint32_t tx = (s_idx % k_shadow_atlas_tiles_x) * tile_size;
                const uint32_t ty = (s_idx / k_shadow_atlas_tiles_x) * tile_size;
                dynamic_only = !contact_depth && (std::bit_cast<uint32_t>(shadow_slots[s_idx].params.w) &
                                                  k_shadow_flag_dynamic_only) != 0u;
                const uint32_t width = contact_depth ? rw : tile_size;
                const uint32_t height = contact_depth ? rh : tile_size;
                cmd.set_viewport(rhi::Viewport{ static_cast<float>(tx), static_cast<float>(ty + height),
                                                static_cast<float>(width), -static_cast<float>(height), 0.0f, 1.0f });
                cmd.set_scissor(rhi::Rect2D{ static_cast<int32_t>(tx), static_cast<int32_t>(ty), width, height });

                const scene::FrustumPlanes tile_frustum =
                    scene::FrustumPlanes::from_view_proj_vulkan_zo(shadow_slots[s_idx].light_view_proj);
                const ShadowPushConstants base_pc{ shadow_slots[s_idx].light_view_proj };
                cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(base_pc), &base_pc);
                push_bytes += static_cast<uint32_t>(sizeof(base_pc));

                // 1. World casters (MDI for static world, direct for dynamic brush entities)
                if (vertex_buffer.is_valid() && index_buffer.is_valid() &&
                    ((!dynamic_only && (!static_shadow_world.empty() || !scratch_sw_at.empty())) ||
                     !scratch_sw_dyn.empty())) {
                    cmd.bind_vertex_buffer(0u, vertex_buffer, 0u);
                    cmd.bind_index_buffer(index_buffer, 0u, world_index_type);

                    if (!dynamic_only) {
                        draw_static_world(s_idx, tile_frustum);
                        emit_mdi_shadow_bucket(scratch_sw_at, shadow_world_at_pipe, tile_frustum);
                    }

                    if (!scratch_sw_dyn.empty()) {
                        rhi::PipelineHandle active{};
                        bool pushed_dyn = false;
                        for (const auto& sc : scratch_sw_dyn) {
                            if (!tile_frustum.intersects_aabb(sc.bounds_min, sc.bounds_max)) continue;
                            rhi::PipelineHandle want = sc.alpha_test ? shadow_world_at_pipe : shadow_world_pipe;
                            if (!want.is_valid()) continue;
                            if (want != active) {
                                cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, want);
                                active = want;
                                pipe_binds += 1u;
                            }
                            const ShadowPushConstants dpc{ shadow_slots[s_idx].light_view_proj * sc.model };
                            cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(dpc), &dpc);
                            push_bytes += static_cast<uint32_t>(sizeof(dpc));
                            pushed_dyn = true;
                            cmd.draw_indexed(sc.index_count, 1u, sc.first_index, 0, sc.draw_idx);
                            draw_calls += 1u;
                        }
                        if (pushed_dyn) {
                            cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(base_pc),
                                               &base_pc);
                            push_bytes += static_cast<uint32_t>(sizeof(base_pc));
                        }
                    }
                }

                // 2. Static prop casters (MDI)
                if (prop_vertex_buffer.is_valid() && prop_index_buffer.is_valid() &&
                    (!scratch_sp_opq.empty() || !scratch_sp_at.empty())) {
                    cmd.bind_vertex_buffer(0u, prop_vertex_buffer, 0u);
                    cmd.bind_index_buffer(prop_index_buffer, 0u, prop_index_type);
                    emit_mdi_shadow_bucket(scratch_sp_opq, shadow_prop_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(scratch_sp_at, shadow_prop_at_pipe, tile_frustum);
                }

                // 3. Skinned prop casters (MDI)
                if (skinned_vertex_buffer.is_valid() && skinned_index_buffer.is_valid() &&
                    (!scratch_ssk_opq.empty() || !scratch_ssk_at.empty())) {
                    cmd.bind_vertex_buffer(0u, skinned_vertex_buffer, 0u);
                    cmd.bind_index_buffer(skinned_index_buffer, 0u, skinned_index_type);
                    emit_mdi_shadow_bucket(scratch_ssk_opq, shadow_prop_skinned_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(scratch_ssk_at, shadow_prop_skinned_at_pipe, tile_frustum);
                }
            }
            cmd.end_rendering();

            cmd.transition_image(shadow_atlas_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthAttachment,
                                 rhi::ImageLayout::DepthReadOnly,
                                 rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                                 rhi::k_access_depth_stencil_attachment_write,
                                 rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader,
                                 rhi::k_access_shader_sampled_read);
            shadow_atlas_initialized = true;
            last_shadow_hash = sh_hash;
        }
    }

    bool rt_tlas_ready = false;
    if (rt_contact_active || rt_materials_active || rt_water_active || ddgi_active) {
        scratch_rt_brushes.clear();
        scratch_rt_props.clear();
        scratch_rt_skinned.clear();
        auto dyn_view = render_registry.view<DynamicEntityStateComponent>();
        for (entt::entity de : dyn_view) {
            const auto& st = dyn_view.get<DynamicEntityStateComponent>(de);
            if (st.entity_id == scene::k_invalid_index) continue;
            const glm::quat q(st.active_quat.w, st.active_quat.x, st.active_quat.y, st.active_quat.z);
            scratch_rt_brushes.push_back(RtDynamicBrushFrameState{
                .entity_id = st.entity_id,
                .model_matrix = st.active_model,
                .visible = st.active_visible,
            });
            scratch_rt_props.push_back(RtDynamicPropFrameState{
                .entity_id = st.entity_id,
                .model_pos = st.active_pos,
                .model_quat = q,
                .body_group = st.active_body_group,
                .visible = st.active_visible,
            });
            if (st.skeleton_index != scene::k_invalid_index && st.active_bone_offset != UINT32_MAX) {
                scratch_rt_skinned.push_back(RtSkinnedFrameState{
                    .entity_id = st.entity_id,
                    .model_pos = st.active_pos,
                    .model_quat = q,
                    .bone_offset = st.active_bone_offset,
                    .body_group = st.active_body_group,
                    .visible = st.active_visible,
                });
            }
        }
        RtFrameUpdateInput rt_frame{};
        rt_frame.dynamic_brushes = scratch_rt_brushes;
        rt_frame.dynamic_props = scratch_rt_props;
        rt_frame.skinned_entities = scratch_rt_skinned;
        rt_tlas_ready = rt_scene.record_frame_update(cmd, draw_ring_slot, rt_frame);
        if (!rt_tlas_ready) {
            rt_contact_active = false;
            rt_materials_active = false;
            rt_water_active = false;
            ddgi_active = false;
            rt_history_reset_pending = true;
            // Clear stale SLW_FRAME_META_RT_* and DDGI bits in GPU FrameGlobals so shaders never sample untraced targets.
            if (frame_globals_buffer.is_valid()) {
                fg.shadow_and_vol_meta.w &=
                    ~(k_frame_meta_flag_rt_contact | k_frame_meta_flag_rt_reflect | k_frame_meta_flag_rt_water);
                fg.post_meta.w &= ~k_frame_meta_flag_ddgi;
                rhi::BufferBarrier pre_clr{};
                pre_clr.buffer = frame_globals_buffer;
                pre_clr.offset = 0u;
                pre_clr.size = sizeof(fg);
                pre_clr.src_stage = rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader |
                                    rhi::k_stage_compute_shader | rt_stage_bit | rhi::k_stage_clear;
                pre_clr.src_access = rhi::k_access_uniform_read | rhi::k_access_transfer_write;
                pre_clr.dst_stage = rhi::k_stage_clear;
                pre_clr.dst_access = rhi::k_access_transfer_write;
                cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&pre_clr, 1u), {} });

                cmd.update_buffer(frame_globals_buffer, 0u, sizeof(fg), &fg);

                rhi::BufferBarrier post_clr{};
                post_clr.buffer = frame_globals_buffer;
                post_clr.offset = 0u;
                post_clr.size = sizeof(fg);
                post_clr.src_stage = rhi::k_stage_clear;
                post_clr.src_access = rhi::k_access_transfer_write;
                post_clr.dst_stage = rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader |
                                     rhi::k_stage_compute_shader | rt_stage_bit;
                post_clr.dst_access = rhi::k_access_uniform_read;
                cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&post_clr, 1u), {} });
            }
        }
    }

    // DDGI probe trace + irradiance/visibility/relocation compute passes (runs right after TLAS update, before Pass A).
    if (rt_tlas_ready && ddgi_active) {
        ddgi_volume.record_update(cmd, rt_pipeline, draw_ring_slot, rt_scene.has_sky3d_tlas(), ctx.ddgi_warmup_iters);
    }

    // Opaque 1x RT prepass (Depth + Normal/ReflectMask) + ray tracing dispatch for
    // RT Contact Shadows and Opaque Material Reflections.
    const auto write_rt_ts = [&](uint32_t offset) {
        if (gpu_query && gpu_query->pool.is_valid()) {
            cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + offset);
        }
    };
    bool wrote_rt_sub_ts = false;
    if (rt_tlas_ready && (rt_contact_active || rt_materials_active) && rt_targets_allocated) {
        write_rt_ts(12u);

        constexpr uint64_t rt_prepass_read_stages =
            rhi::k_stage_ray_tracing_shader | rhi::k_stage_compute_shader | rhi::k_stage_fragment_shader;
        constexpr uint64_t depth_test_stages = rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests;
        cmd.transition_image(rt_opaque_depth_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::DepthAttachment, rt_prepass_read_stages | depth_test_stages,
                             rhi::k_access_depth_stencil_attachment_write, depth_test_stages,
                             rhi::k_access_depth_stencil_attachment_read |
                                 rhi::k_access_depth_stencil_attachment_write);
        cmd.transition_image(rt_normal_mask_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             rt_prepass_read_stages | rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write);

        rhi::RenderingAttachment color_att{};
        color_att.texture = rt_normal_mask_tex;
        color_att.layout = rhi::ImageLayout::ColorAttachment;
        color_att.load_op = rhi::LoadOp::Clear;
        color_att.store_op = rhi::StoreOp::Store;
        color_att.clear_color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

        rhi::RenderingAttachment depth_att{};
        depth_att.texture = rt_opaque_depth_tex;
        depth_att.layout = rhi::ImageLayout::DepthAttachment;
        depth_att.load_op = rhi::LoadOp::Clear;
        depth_att.store_op = rhi::StoreOp::Store;
        depth_att.clear_depth = 1.0f;

        rhi::RenderingInfo ri{};
        ri.render_area = { 0, 0, rw, rh };
        ri.color_attachments = std::span(&color_att, 1u);
        ri.depth_attachment = &depth_att;

        cmd.begin_rendering(ri);
        cmd.set_negative_y_viewport_and_scissor(rw, rh);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

        const bool rt_has_props = (prop_vertex_buffer.is_valid() && prop_index_buffer.is_valid()) ||
                                  (skinned_vertex_buffer.is_valid() && skinned_index_buffer.is_valid());

        // Draw opaque & alpha-test world brushes
        if (vertex_buffer.is_valid() && index_buffer.is_valid()) {
            cmd.bind_vertex_buffer(0u, vertex_buffer, 0u);
            cmd.bind_index_buffer(index_buffer, 0u, world_index_type);
            rhi::PipelineHandle cur_pipe{};
            auto draw_world_prepass = [&](std::span<const entt::entity> list) {
                for (entt::entity e : list) {
                    const auto& b = render_registry.get<RenderWorldBatchComponent>(e);
                    const auto& cb = render_registry.get<CullBoundsComponent>(e);
                    if (b.material_index >= gpu_materials.size()) continue;
                    const auto& mat = gpu_materials[b.material_index];
                    const uint32_t didx = alloc_world_draw(build_world_draw_data(b, cb, mat, camera));
                    if (didx == UINT32_MAX) break;
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const rhi::PipelineHandle p = no_cull ? rt_prepass_world_nocull_pipe : rt_prepass_world_cull_pipe;
                    if (p != cur_pipe) {
                        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, p);
                        cur_pipe = p;
                    }
                    glm::mat4 mvp = world_view_proj;
                    if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                        link && link->state_entity != entt::null) {
                        mvp = world_view_proj *
                              render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model;
                    }
                    const WorldPushConstants pc{ mvp };
                    cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(pc), &pc);
                    cmd.draw_indexed(b.index_count, 1u, b.first_index, 0, didx);
                }
            };
            draw_world_prepass(vis.world_opaque);
            draw_world_prepass(vis.world_alpha_test);
        }

        // Draw opaque & alpha-test rigid & skinned props
        if (rt_has_props) {
            const PropPushConstants pc{ world_view_proj };
            cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(pc), &pc);
            rhi::PipelineHandle cur_pipe{};
            bool bound_skinned = false;
            bool bound_any = false;
            auto draw_prop_prepass = [&](std::span<const entt::entity> list) {
                for (entt::entity e : list) {
                    const auto& pb = render_registry.get<RenderPropBatchComponent>(e);
                    const auto& cb = render_registry.get<CullBoundsComponent>(e);
                    if (pb.material_index >= gpu_materials.size()) continue;
                    const auto& mat = gpu_materials[pb.material_index];
                    PropDrawDataGpu pd{};
                    if (!build_prop_draw_data(e, pb, cb, mat, camera, pd)) continue;
                    const uint32_t didx = alloc_prop_draw(pd);
                    if (didx == UINT32_MAX) break;
                    if (!bound_any || bound_skinned != pb.is_skinned) {
                        const rhi::BufferHandle v = pb.is_skinned ? skinned_vertex_buffer : prop_vertex_buffer;
                        const rhi::BufferHandle idx_b = pb.is_skinned ? skinned_index_buffer : prop_index_buffer;
                        if (!v.is_valid() || !idx_b.is_valid()) continue;
                        cmd.bind_vertex_buffer(0u, v, 0u);
                        cmd.bind_index_buffer(idx_b, 0u, pb.is_skinned ? skinned_index_type : prop_index_type);
                        bound_skinned = pb.is_skinned;
                        bound_any = true;
                    }
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const rhi::PipelineHandle p =
                        pb.is_skinned ? (no_cull ? rt_prepass_skinned_nocull_pipe : rt_prepass_skinned_cull_pipe)
                                      : (no_cull ? rt_prepass_prop_nocull_pipe : rt_prepass_prop_cull_pipe);
                    if (p != cur_pipe) {
                        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, p);
                        cur_pipe = p;
                    }
                    cmd.draw_indexed(pb.index_count, 1u, pb.first_index, pb.vertex_offset, didx);
                }
            };
            draw_prop_prepass(world_prop_opaque);
            draw_prop_prepass(world_prop_alpha_test);
        }
        cmd.end_rendering();

        cmd.transition_image(rt_opaque_depth_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthAttachment,
                             rhi::ImageLayout::DepthReadOnly, depth_test_stages,
                             rhi::k_access_depth_stencil_attachment_write, rt_prepass_read_stages,
                             rhi::k_access_shader_sampled_read);
        cmd.transition_image(rt_normal_mask_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rt_prepass_read_stages,
                             rhi::k_access_shader_sampled_read);

        const uint32_t rt_depth_idx = rhi->get_bindless_index(rt_opaque_depth_tex);
        const uint32_t rt_norm_idx = rhi->get_bindless_index(rt_normal_mask_tex);

        if (rt_contact_active) {
            cmd.transition_image(rt_contact_vis_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                                 rhi::ImageLayout::General, rhi::k_stage_none, rhi::k_access_none,
                                 rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write);

            RtTracePushConstantsGpu pc{};
            pc.trace_width = rw;
            pc.trace_height = rh;
            pc.full_width = rw;
            pc.full_height = rh;
            pc.depth_tex_idx = rt_depth_idx;
            pc.normal_mask_tex_idx = rt_norm_idx;
            pc.out_rw_slot = 3u;
            pc.tlas_slot = draw_ring_slot;
            pc.flags = 0u;
            pc.max_reflect_dist = 56.0f;
            pc.z_near = camera.z_near;
            pc.z_far = camera.z_far;
            rt_pipeline.cmd_trace_contact_shadow(cmd, rw, rh, pc);

            cmd.transition_image(rt_contact_vis_tex, rhi::k_image_aspect_color, rhi::ImageLayout::General,
                                 rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_ray_tracing_shader,
                                 rhi::k_access_shader_storage_write, rhi::k_stage_fragment_shader,
                                 rhi::k_access_shader_sampled_read);
        }

        if (rt_materials_active) {
            write_rt_ts(13u);
            const bool use_inline_rq = rt_reflect_opaque_cs_pipe.is_valid();
            const uint64_t trace_stage =
                use_inline_rq ? rhi::k_stage_compute_shader : rhi::k_stage_ray_tracing_shader;
            cmd.transition_image(rt_reflect_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                                 rhi::ImageLayout::General, rt_prepass_read_stages, rhi::k_access_shader_storage_write,
                                 trace_stage, rhi::k_access_shader_storage_write);
            cmd.transition_image(rt_reflect_hit_dist_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                                 rhi::ImageLayout::General, rt_prepass_read_stages, rhi::k_access_shader_storage_write,
                                 trace_stage, rhi::k_access_shader_storage_write);

            RtTracePushConstantsGpu pc{};
            pc.trace_width = rt_refl_w;
            pc.trace_height = rt_refl_h;
            pc.full_width = rw;
            pc.full_height = rh;
            pc.depth_tex_idx = rt_depth_idx;
            pc.normal_mask_tex_idx = rt_norm_idx;
            pc.out_rw_slot = 6u;
            pc.tlas_slot = draw_ring_slot;
            pc.flags = (rt_scene.has_sky3d_tlas() ? k_rt_trace_flag_has_sky3d : 0u) |
                       (rt_half_res ? k_rt_trace_flag_half_res : 0u);
            pc.max_reflect_dist = 8192.0f;
            pc.z_near = camera.z_near;
            pc.z_far = camera.z_far;
            pc.frame_index = rt_frame_index++;
            pc.hit_dist_rw_slot = 4u;
            if (use_inline_rq) {
                cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
                cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, rt_reflect_opaque_cs_pipe);
                ++pipe_binds;
                cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(pc), &pc);
                push_bytes += sizeof(pc);
                cmd.dispatch((rt_refl_w + 7u) / 8u, (rt_refl_h + 7u) / 8u, 1u);
            } else {
                rt_pipeline.cmd_trace_opaque_reflect(cmd, rt_refl_w, rt_refl_h, pc);
            }
            write_rt_ts(14u);

            cmd.transition_image(rt_reflect_tex, rhi::k_image_aspect_color, rhi::ImageLayout::General,
                                 rhi::ImageLayout::ShaderReadOnly, trace_stage, rhi::k_access_shader_storage_write,
                                 rhi::k_stage_compute_shader | rhi::k_stage_fragment_shader,
                                 rhi::k_access_shader_sampled_read);
            cmd.transition_image(rt_reflect_hit_dist_tex, rhi::k_image_aspect_color, rhi::ImageLayout::General,
                                 rhi::ImageLayout::ShaderReadOnly, trace_stage, rhi::k_access_shader_storage_write,
                                 rhi::k_stage_compute_shader | rhi::k_stage_fragment_shader,
                                 rhi::k_access_shader_sampled_read);

            if (rt_denoiser_ready()) {
                const uint32_t curr = rt_history_ping;
                const uint32_t prev = curr ^ 1u;
                const bool reset = rt_history_reset_pending || !rt_history_initialized[prev];
                constexpr uint64_t compute = rhi::k_stage_compute_shader;
                constexpr uint64_t composite = compute | rhi::k_stage_fragment_shader;
                const auto transition_to_write = [&](rhi::TextureHandle tex, bool initialized, uint64_t readers) {
                    cmd.transition_image(tex, rhi::k_image_aspect_color,
                                         initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                                         rhi::ImageLayout::General, initialized ? readers : rhi::k_stage_none,
                                         rhi::k_access_none, compute, rhi::k_access_shader_storage_write);
                };
                const auto transition_to_read = [&](rhi::TextureHandle tex, uint64_t readers) {
                    cmd.transition_image(tex, rhi::k_image_aspect_color, rhi::ImageLayout::General,
                                         rhi::ImageLayout::ShaderReadOnly, compute, rhi::k_access_shader_storage_write,
                                         readers, rhi::k_access_shader_sampled_read);
                };

                const rhi::TextureHandle moments = rt_refl_moments_tex[curr];
                const rhi::TextureHandle normal_rough = rt_prev_normal_rough_tex[curr];
                const rhi::TextureHandle linear_depth = rt_prev_depth_tex[curr];
                const rhi::TextureHandle history_curr = rt_refl_history_tex[curr];
                struct FilterTarget {
                    rhi::TextureHandle texture;
                    uint32_t bindless_index;
                    uint32_t rw_slot;
                };
                FilterTarget atrous_ping{ rt_refl_atrous_ping_tex, rhi->get_bindless_index(rt_refl_atrous_ping_tex),
                                          k_rt_rw_slot_refl_atrous_ping };
                FilterTarget atrous_pong{ rt_reflect_tex, rhi->get_bindless_index(rt_reflect_tex), 6u };

                transition_to_write(history_curr, rt_history_initialized[curr], compute);
                for (rhi::TextureHandle snapshot : { moments, normal_rough, linear_depth }) {
                    transition_to_write(snapshot, rt_history_initialized[curr], compute);
                }

                const uint32_t groups_x = (rt_refl_w + 7u) / 8u;
                const uint32_t groups_y = (rt_refl_h + 7u) / 8u;

                RtDenoisePushConstantsGpu dpc{};
                dpc.trace_width = rt_refl_w;
                dpc.trace_height = rt_refl_h;
                dpc.full_width = rw;
                dpc.full_height = rh;
                dpc.raw_refl_tex_idx = rhi->get_bindless_index(rt_reflect_tex);
                dpc.hit_dist_tex_idx = rhi->get_bindless_index(rt_reflect_hit_dist_tex);
                dpc.depth_tex_idx = rt_depth_idx;
                dpc.normal_mask_tex_idx = rt_norm_idx;
                dpc.prev_history_tex_idx =
                    reset ? dpc.raw_refl_tex_idx : rhi->get_bindless_index(rt_refl_history_tex[prev]);
                dpc.prev_moments_tex_idx =
                    reset ? dpc.raw_refl_tex_idx : rhi->get_bindless_index(rt_refl_moments_tex[prev]);
                dpc.prev_depth_tex_idx = reset ? rt_depth_idx : rhi->get_bindless_index(rt_prev_depth_tex[prev]);
                dpc.prev_normal_rough_tex_idx =
                    reset ? rt_norm_idx : rhi->get_bindless_index(rt_prev_normal_rough_tex[prev]);
                dpc.out_history_rw_slot = k_rt_rw_slot_refl_history_0 + curr;
                dpc.out_moments_rw_slot = k_rt_rw_slot_refl_moments_0 + curr;
                dpc.out_prev_normal_rough_rw_slot = k_rt_rw_slot_prev_normal_rough_0 + curr;
                dpc.out_prev_depth_rw_slot = k_rt_rw_float_slot_prev_depth_0 + curr;
                dpc.flags =
                    (reset ? k_rt_denoise_flag_reset_history : 0u) | (rt_half_res ? k_rt_denoise_flag_half_res : 0u);
                dpc.z_near = camera.z_near;
                dpc.z_far = camera.z_far;

                const auto dispatch_filter = [&] {
                    cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(dpc), &dpc);
                    push_bytes += sizeof(dpc);
                    cmd.dispatch(groups_x, groups_y, 1u);
                };
                cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
                cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, rt_denoise_temporal_pipe);
                ++pipe_binds;
                dispatch_filter();
                write_rt_ts(15u);

                transition_to_read(history_curr, compute);
                for (rhi::TextureHandle snapshot : { moments, normal_rough, linear_depth }) {
                    transition_to_read(snapshot, compute);
                }

                cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, rt_denoise_atrous_pipe);
                ++pipe_binds;
                dpc.prev_moments_tex_idx = rhi->get_bindless_index(moments);
                dpc.normal_mask_tex_idx = rhi->get_bindless_index(normal_rough);
                dpc.depth_tex_idx = rhi->get_bindless_index(linear_depth);
                FilterTarget src{ history_curr, rhi->get_bindless_index(history_curr),
                                  k_rt_rw_slot_refl_history_0 + curr };
                FilterTarget dst = atrous_ping;
                FilterTarget scratch = atrous_pong;
                for (const uint32_t step : { 1u, 2u, 4u }) {
                    const bool dst_initialized = (step == 1u) ? rt_atrous_ping_initialized : true;
                    const uint64_t dst_prev_readers = (step == 1u) ? composite : compute;
                    transition_to_write(dst.texture, dst_initialized, dst_prev_readers);
                    dpc.raw_refl_tex_idx = src.bindless_index;
                    dpc.out_history_rw_slot = dst.rw_slot;
                    dpc.step_size = step;
                    dispatch_filter();
                    transition_to_read(dst.texture, step == 4u ? composite : compute);
                    src = dst;
                    dst = scratch;
                    scratch = src;
                }
                write_rt_ts(16u);
                wrote_rt_sub_ts = true;

                rt_history_initialized[curr] = true;
                rt_atrous_ping_initialized = true;
                rt_history_reset_pending = false;
                rt_history_ping = prev;
            } else {
                write_rt_ts(15u);
                write_rt_ts(16u);
                wrote_rt_sub_ts = true;
            }
        } else {
            write_rt_ts(13u);
            write_rt_ts(14u);
            write_rt_ts(15u);
            write_rt_ts(16u);
            wrote_rt_sub_ts = true;
            rt_history_reset_pending = true;
        }
    }
    if (!wrote_rt_sub_ts) {
        write_rt_ts(12u);
        write_rt_ts(13u);
        write_rt_ts(14u);
        write_rt_ts(15u);
        write_rt_ts(16u);
    }

    // Water RT prepass (wave-perturbed normal + depth) + RayGenWaterReflect dispatch (when WaterDetail::RayTraced).
    if (rt_tlas_ready && rt_water_active && !world_water.empty() && rt_targets_allocated &&
        rt_water_prepass_pipe.is_valid()) {
        cmd.transition_image(rt_water_depth_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::DepthAttachment, rhi::k_stage_none, rhi::k_access_none,
                             rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                             rhi::k_access_depth_stencil_attachment_read |
                                 rhi::k_access_depth_stencil_attachment_write);
        cmd.transition_image(rt_water_normal_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment, rhi::k_stage_none, rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);

        rhi::RenderingAttachment wcolor_att{};
        wcolor_att.texture = rt_water_normal_tex;
        wcolor_att.layout = rhi::ImageLayout::ColorAttachment;
        wcolor_att.load_op = rhi::LoadOp::Clear;
        wcolor_att.store_op = rhi::StoreOp::Store;
        wcolor_att.clear_color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

        rhi::RenderingAttachment wdepth_att{};
        wdepth_att.texture = rt_water_depth_tex;
        wdepth_att.layout = rhi::ImageLayout::DepthAttachment;
        wdepth_att.load_op = rhi::LoadOp::Clear;
        wdepth_att.store_op = rhi::StoreOp::Store;
        wdepth_att.clear_depth = 1.0f;

        rhi::RenderingInfo wri{};
        wri.render_area = { 0, 0, rt_refl_w, rt_refl_h };
        wri.color_attachments = std::span(&wcolor_att, 1u);
        wri.depth_attachment = &wdepth_att;

        cmd.begin_rendering(wri);
        cmd.set_negative_y_viewport_and_scissor(rt_refl_w, rt_refl_h);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        uint32_t w_draws = 0u, w_pipes = 0u, w_push = 0u;
        draw_water_list(cmd, world_water, water_vertex_buffer, water_index_buffer, world_view_proj, camera.origin, 0u,
                        0u, false, false, true, false, w_draws, w_pipes, w_push, rt_water_prepass_pipe);
        cmd.end_rendering();

        cmd.transition_image(rt_water_depth_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthAttachment,
                             rhi::ImageLayout::DepthReadOnly,
                             rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                             rhi::k_access_depth_stencil_attachment_write,
                             rhi::k_stage_ray_tracing_shader | rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
        cmd.transition_image(rt_water_normal_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_ray_tracing_shader,
                             rhi::k_access_shader_sampled_read);
        cmd.transition_image(rt_water_reflect_tex, rhi::k_image_aspect_color, rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::General, rhi::k_stage_none, rhi::k_access_none,
                             rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write);

        RtTracePushConstantsGpu wpc{};
        wpc.trace_width = rt_refl_w;
        wpc.trace_height = rt_refl_h;
        wpc.full_width = rw;
        wpc.full_height = rh;
        wpc.depth_tex_idx = rhi->get_bindless_index(rt_water_depth_tex);
        wpc.normal_mask_tex_idx = rhi->get_bindless_index(rt_water_normal_tex);
        wpc.out_rw_slot = 7u;
        wpc.tlas_slot = draw_ring_slot;
        wpc.flags = (rt_scene.has_sky3d_tlas() ? k_rt_trace_flag_has_sky3d : 0u) |
                    (rt_half_res ? k_rt_trace_flag_half_res : 0u);
        wpc.max_reflect_dist = 8192.0f;
        wpc.z_near = camera.z_near;
        wpc.z_far = camera.z_far;
        rt_pipeline.cmd_trace_water_reflect(cmd, rt_refl_w, rt_refl_h, wpc);

        cmd.transition_image(rt_water_reflect_tex, rhi::k_image_aspect_color, rhi::ImageLayout::General,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_ray_tracing_shader,
                             rhi::k_access_shader_storage_write, rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
    }

    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 2u);
    }

    ctx.cpu_shadow_ms =
        gpu_query ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shadow_start).count()
                  : 0.0;

    // Prepare attachments
    if (use_msaa) {
        cmd.transition_image(hdr_msaa_tex, rhi::k_image_aspect_color,
                             hdr_msaa_initialized ? rhi::ImageLayout::ColorAttachment : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                             hdr_msaa_initialized ? rhi::k_access_color_attachment_write : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
        hdr_msaa_initialized = true;
    }

    {
        uint64_t src_depth_stage = rhi::k_stage_none;
        uint64_t src_depth_access = rhi::k_access_none;
        if (depth_msaa_layout == rhi::ImageLayout::DepthAttachment) {
            src_depth_stage = rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests;
            src_depth_access = rhi::k_access_depth_stencil_attachment_write;
        } else if (depth_msaa_layout == rhi::ImageLayout::DepthReadOnly) {
            src_depth_stage = rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests |
                              rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader;
            src_depth_access = rhi::k_access_depth_stencil_attachment_read | rhi::k_access_shader_sampled_read;
        }
        cmd.transition_image(depth_msaa_tex, rhi::k_image_aspect_depth, depth_msaa_layout,
                             rhi::ImageLayout::DepthAttachment, src_depth_stage, src_depth_access,
                             rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                             rhi::k_access_depth_stencil_attachment_read |
                                 rhi::k_access_depth_stencil_attachment_write);
        depth_msaa_layout = rhi::ImageLayout::DepthAttachment;
    }

    cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color,
                         hdr_resolve_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                         rhi::ImageLayout::ColorAttachment,
                         hdr_resolve_initialized ? (rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader)
                                                 : rhi::k_stage_none,
                         hdr_resolve_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                         rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
    hdr_resolve_initialized = true;

    if (need_refraction && use_msaa) {
        cmd.transition_image(hdr_refract_tex, rhi::k_image_aspect_color,
                             hdr_refract_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             hdr_refract_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                             hdr_refract_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
        hdr_refract_initialized = true;
    }

    const rhi::BufferHandle vb = vertex_buffer;
    const rhi::BufferHandle ib = index_buffer;
    const rhi::BufferHandle wvb = water_vertex_buffer;
    const rhi::BufferHandle wib = water_index_buffer;
    const rhi::BufferHandle pvb = prop_vertex_buffer;
    const rhi::BufferHandle pib = prop_index_buffer;
    const rhi::BufferHandle svb = skinned_vertex_buffer;
    const rhi::BufferHandle sib = skinned_index_buffer;
    const bool has_any_prop_geo = (pvb.is_valid() && pib.is_valid()) || (svb.is_valid() && sib.is_valid());

    glm::vec3 sky_ref = sky_cam_pos;
    if (!has_scene || !cull_scene.skybox_3d.has_value()) {
        sky_ref = camera.origin;
    }
    const glm::vec3 cam_right = -basis.left;
    const glm::vec3 cam_up = basis.up;

    auto set_viewport_sized = [&](uint32_t w, uint32_t h, float min_depth, float max_depth) {
        cmd.set_viewport(rhi::Viewport{ 0.0f, static_cast<float>(h), static_cast<float>(w), -static_cast<float>(h),
                                        min_depth, max_depth });
    };

    auto set_depth_range_viewport = [&](float min_depth, float max_depth) {
        set_viewport_sized(rw, rh, min_depth, max_depth);
    };

    auto draw_sky2d_with = [&](const glm::mat4& vp_mat, uint32_t w, uint32_t h, rhi::PipelineHandle pipe) {
        if (!has_scene || !pipe.is_valid()) return;
        set_viewport_sized(w, h, 0.0f, 1.0f);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, pipe);
        pipe_binds += 1u;
        for (uint32_t face = 0; face < 6u; ++face) {
            if (!sky_face_present[face]) continue;
            SkyPushConstants spc{};
            spc.view_proj = vp_mat;
            spc.face_tex_index = sky_face_bindless[face];
            spc.face_index = face;
            spc.hdr_mode = sky_face_hdr_mode[face];
            spc.v_scale = sky_face_v_scale[face];
            cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(spc), &spc);
            push_bytes += static_cast<uint32_t>(sizeof(spc));
            cmd.draw(6u, 1u, 0u, 0u);
            draw_calls += 1u;
        }
    };

    const rhi::QueryPoolHandle statistics = gpu_query ? gpu_query->statistics : rhi::QueryPoolHandle{};
    if (statistics.is_valid()) {
        cmd.reset_query_pool(statistics, 0u, FrameGpuQuery::k_statistics_count);
        cmd.begin_query(statistics, 0u);
    }
    if (monitor_color_tex.is_valid() && monitor_depth_tex.is_valid() && !monitor_cameras.empty()) {
        const auto& feed = monitor_cameras.front();
        const auto feed_basis = math::qangle_to_basis(feed.angles);
        const auto feed_view = glm::lookAtRH(feed.origin, feed.origin + feed_basis.forward, feed_basis.up);
        const auto feed_projection = math::make_perspective_vulkan_zo(feed.fov, 1.0f, 4.0f, 16384.0f);
        const auto feed_vp = feed_projection * feed_view;
        const auto frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(feed_vp);
        auto update_feed_globals = [&](const FrameGlobalsGpu& globals) {
            rhi::BufferBarrier barrier{};
            barrier.buffer = frame_globals_buffer;
            barrier.offset = 0u;
            barrier.size = sizeof(globals);
            barrier.src_stage = rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader |
                                rt_stage_bit | rhi::k_stage_clear;
            barrier.src_access = rhi::k_access_uniform_read | rhi::k_access_transfer_write;
            barrier.dst_stage = rhi::k_stage_clear;
            barrier.dst_access = rhi::k_access_transfer_write;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&barrier, 1u), {} });
            cmd.update_buffer(frame_globals_buffer, 0u, sizeof(globals), &globals);
            barrier.src_stage = rhi::k_stage_clear;
            barrier.src_access = rhi::k_access_transfer_write;
            barrier.dst_stage = rhi::k_stage_vertex_shader | rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader |
                                rt_stage_bit;
            barrier.dst_access = rhi::k_access_uniform_read;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&barrier, 1u), {} });
        };
        FrameGlobalsGpu feed_globals = fg;
        feed_globals.cam_pos_and_time = glm::vec4(feed.origin, frame_time);
        feed_globals.cam_forward_and_dt = glm::vec4(feed_basis.forward, frame_dt);
        feed_globals.viewport_and_sky_scale.x = static_cast<float>(feed.resolution);
        feed_globals.viewport_and_sky_scale.y = static_cast<float>(feed.resolution);
        feed_globals.shadow_and_vol_meta.x = 0u;
        feed_globals.fog_flags.x = 0.0f;
        std::array<uint32_t, k_max_gpu_lights> feed_light_indices{};
        uint32_t feed_light_count = 0;
        for (uint32_t i = 0; i < total_gpu_lights; ++i) {
            const auto& light = gpu_lights[i];
            if (!detail::monitor_light_may_contribute(frustum, light.position, light.radius, i >= dir_light_offset))
                continue;
            feed_light_indices[feed_light_count++] = i;
        }
        feed_globals.shadow_and_vol_meta.y = feed_light_count;
        if (feed_light_count > 0u) {
            const uint64_t offset = static_cast<uint64_t>(k_cluster_index_pool_capacity) * sizeof(uint32_t);
            const uint64_t size = static_cast<uint64_t>(feed_light_count) * sizeof(uint32_t);
            rhi::BufferBarrier barrier{};
            barrier.buffer = cluster_indices_buffer;
            barrier.offset = offset;
            barrier.size = size;
            barrier.src_stage = rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader | rhi::k_stage_clear;
            barrier.src_access = rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write |
                                 rhi::k_access_transfer_write;
            barrier.dst_stage = rhi::k_stage_clear;
            barrier.dst_access = rhi::k_access_transfer_write;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&barrier, 1u), {} });
            cmd.update_buffer(cluster_indices_buffer, offset, size, feed_light_indices.data());
            barrier.src_stage = rhi::k_stage_clear;
            barrier.src_access = rhi::k_access_transfer_write;
            barrier.dst_stage = rhi::k_stage_fragment_shader;
            barrier.dst_access = rhi::k_access_shader_storage_read;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&barrier, 1u), {} });
        }
        update_feed_globals(feed_globals);
        auto& feed_world = scratch_monitor_world;
        auto& feed_props = scratch_monitor_props;
        auto& feed_world_translucent = scratch_monitor_translucent_world;
        auto& feed_props_translucent = scratch_monitor_translucent_props;
        feed_world.clear();
        feed_props.clear();
        feed_world_translucent.clear();
        feed_props_translucent.clear();
        auto world_batches = render_registry.view<const RenderWorldBatchComponent, const CullBoundsComponent>();
        for (auto [entity, batch, bounds] : world_batches.each()) {
            if (bounds.is_3d_skybox || batch.is_water || batch.index_count == 0 ||
                batch.material_index >= gpu_materials.size())
                continue;
            const auto& material = gpu_materials[batch.material_index];
            if ((material.base_flags & (k_mat_flag_world_monitor | k_mat_flag_refract)) != 0u) continue;
            glm::vec3 bmin = bounds.bounds_min, bmax = bounds.bounds_max;
            if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(entity)) {
                if (link->state_entity == entt::null) continue;
                const auto& state = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                if (!state.active_visible) continue;
                math::transform_aabb(state.active_model, bounds.bounds_min, bounds.bounds_max, bmin, bmax);
            }
            if (frustum.intersects_aabb(bmin, bmax)) {
                (batch.pass_kind == scene::RenderPassKind::Translucent ? feed_world_translucent : feed_world)
                    .push_back(entity);
            }
        }
        auto prop_batches = render_registry.view<const RenderPropBatchComponent, const CullBoundsComponent>();
        for (auto [entity, batch, bounds] : prop_batches.each()) {
            if (bounds.is_3d_skybox || batch.index_count == 0 || batch.material_index >= gpu_materials.size()) continue;
            if ((gpu_materials[batch.material_index].base_flags & k_mat_flag_refract) != 0u) continue;
            glm::vec3 bmin = bounds.bounds_min, bmax = bounds.bounds_max;
            if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(entity)) {
                if (link->state_entity == entt::null) continue;
                const auto& state = render_registry.get<DynamicEntityStateComponent>(link->state_entity);
                if (!state.active_visible) continue;
                if (batch.body_part_index != scene::k_invalid_index && batch.body_part_model_count > 1u &&
                    batch.body_part_base > 0u &&
                    (state.active_body_group / batch.body_part_base) % batch.body_part_model_count !=
                        batch.sub_model_index)
                    continue;
                math::transform_aabb(state.active_model, bounds.bounds_min, bounds.bounds_max, bmin, bmax);
            }
            if (frustum.intersects_aabb(bmin, bmax)) {
                (batch.pass_kind == scene::RenderPassKind::Translucent ? feed_props_translucent : feed_props)
                    .push_back(entity);
            }
        }
        cmd.transition_image(monitor_color_tex, rhi::k_image_aspect_color,
                             monitor_color_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             monitor_color_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                             monitor_color_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
        cmd.transition_image(
            monitor_depth_tex, rhi::k_image_aspect_depth,
            monitor_depth_initialized ? rhi::ImageLayout::DepthAttachment : rhi::ImageLayout::Undefined,
            rhi::ImageLayout::DepthAttachment,
            monitor_depth_initialized ? (rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests)
                                      : rhi::k_stage_none,
            monitor_depth_initialized ? rhi::k_access_depth_stencil_attachment_write : rhi::k_access_none,
            rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
            rhi::k_access_depth_stencil_attachment_read | rhi::k_access_depth_stencil_attachment_write);
        monitor_color_initialized = true;
        monitor_depth_initialized = true;

        rhi::RenderingAttachment ca{};
        ca.texture = monitor_color_tex;
        ca.layout = rhi::ImageLayout::ColorAttachment;
        ca.load_op = rhi::LoadOp::Clear;
        ca.store_op = rhi::StoreOp::Store;
        ca.clear_color = { { 0.0f, 0.0f, 0.0f, 1.0f } };

        rhi::RenderingAttachment da{};
        da.texture = monitor_depth_tex;
        da.layout = rhi::ImageLayout::DepthAttachment;
        da.load_op = rhi::LoadOp::Clear;
        da.store_op = rhi::StoreOp::DontCare;
        da.clear_depth = 1.0f;

        rhi::RenderingInfo info{};
        info.render_area = { 0, 0, feed.resolution, feed.resolution };
        info.color_attachments = std::span(&ca, 1u);
        info.depth_attachment = &da;

        cmd.begin_rendering(info);
        cmd.set_scissor(rhi::Rect2D{ 0, 0, feed.resolution, feed.resolution });
        set_viewport_sized(feed.resolution, feed.resolution, 0.0f, 1.0f);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        if (vb.is_valid() && ib.is_valid()) {
            cmd.bind_vertex_buffer(0u, vb, 0u);
            cmd.bind_index_buffer(ib, 0u, world_index_type);
            draw_batch_list(cmd, feed_world, feed_vp, feed.origin, scene::RenderPassKind::Opaque, camera, draw_calls,
                            pipe_binds, push_bytes, WorldPass::Monitor);
        }
        draw_prop_batch_list(cmd, feed_props, pvb, pib, svb, sib, feed_vp, feed.origin, scene::RenderPassKind::Opaque,
                             camera, draw_calls, pipe_binds, push_bytes, false, PropLighting::Full, true);
        draw_translucent_interleaved(cmd, feed_world_translucent, feed_props_translucent, vb, ib, pvb, pib, svb, sib,
                                     feed.origin, feed_vp, camera, draw_calls, pipe_binds, push_bytes, true);
        cmd.end_rendering();
        update_feed_globals(fg);
        cmd.transition_image(monitor_color_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
    }
    // Phase 2: 1x planar reflection pass (before Pass A, clipped above dominantPlaneZ)
    if (has_planar_refl) {
        cmd.transition_image(refl_color_tex, rhi::k_image_aspect_color,
                             refl_color_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             refl_color_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                             refl_color_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
        refl_color_initialized = true;

        cmd.transition_image(refl_depth_tex, rhi::k_image_aspect_depth,
                             refl_depth_initialized ? rhi::ImageLayout::DepthAttachment : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::DepthAttachment,
                             rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                             refl_depth_initialized ? rhi::k_access_depth_stencil_attachment_write : rhi::k_access_none,
                             rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                             rhi::k_access_depth_stencil_attachment_read |
                                 rhi::k_access_depth_stencil_attachment_write);
        refl_depth_initialized = true;

        rhi::RenderingAttachment r_color_att{};
        r_color_att.texture = refl_color_tex;
        r_color_att.layout = rhi::ImageLayout::ColorAttachment;
        r_color_att.load_op = (has_scene && sky_is_complete) ? rhi::LoadOp::DontCare : rhi::LoadOp::Clear;
        r_color_att.store_op = rhi::StoreOp::Store;
        r_color_att.clear_color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        rhi::RenderingAttachment r_depth_att{};
        r_depth_att.texture = refl_depth_tex;
        r_depth_att.layout = rhi::ImageLayout::DepthAttachment;
        r_depth_att.load_op = rhi::LoadOp::Clear;
        r_depth_att.store_op = rhi::StoreOp::DontCare;
        r_depth_att.clear_depth = 1.0f;

        rhi::RenderingInfo r_ri{};
        r_ri.render_area = { 0, 0, refl_width, refl_height };
        r_ri.color_attachments = std::span(&r_color_att, 1u);
        r_ri.depth_attachment = &r_depth_att;

        cmd.begin_rendering(r_ri);
        rhi::Rect2D r_sc{ 0, 0, refl_width, refl_height };
        if (camera.origin.z - dominant_plane_z > 2.1f && fg.rotor_wash_params.x <= 0.0f) {
            const float up_z = world_view[2][1] / world_proj[1][1];
            const float min_z = -world_view[2][2] - std::abs(world_view[2][0] / world_proj[0][0]);
            if (up_z > 0.001f) {
                const float top = 0.5f * (1.0f + min_z / up_z) - 0.04f;
                const float height = static_cast<float>(refl_height);
                const auto skip = static_cast<int32_t>(std::clamp(top * height - 2.0f, 0.0f, height - 1.0f));
                r_sc.y = skip;
                r_sc.height -= static_cast<uint32_t>(skip);
            }
        }
        cmd.set_scissor(r_sc);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

        set_viewport_sized(refl_width, refl_height, 0.0f, world_max_depth);
        if (vb.is_valid() && ib.is_valid() && (!refl_world_opaque.empty() || !refl_world_alpha_test.empty())) {
            cmd.bind_vertex_buffer(0u, vb, 0u);
            cmd.bind_index_buffer(ib, 0u, world_index_type);
            draw_batch_list(cmd, refl_world_opaque, refl_view_proj, refl_cam_pos, scene::RenderPassKind::Opaque, camera,
                            draw_calls, pipe_binds, push_bytes, WorldPass::Reflection);
            draw_batch_list(cmd, refl_world_alpha_test, refl_view_proj, refl_cam_pos, scene::RenderPassKind::AlphaTest,
                            camera, draw_calls, pipe_binds, push_bytes, WorldPass::Reflection);
        }
        if (has_any_prop_geo && (!refl_prop_opaque.empty() || !refl_prop_alpha_test.empty())) {
            draw_prop_batch_list(cmd, refl_prop_opaque, pvb, pib, svb, sib, refl_view_proj, refl_cam_pos,
                                 scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes, true);
            draw_prop_batch_list(cmd, refl_prop_alpha_test, pvb, pib, svb, sib, refl_view_proj, refl_cam_pos,
                                 scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes, true);
        }

        if (has_sky3d_draws && (!refl_sky3d_opaque.empty() || !refl_sky3d_alpha_test.empty() ||
                                !refl_sky3d_prop_opaque.empty() || !refl_sky3d_prop_alpha_test.empty())) {
            set_viewport_sized(refl_width, refl_height, 0.900f, 0.999f);
            if (vb.is_valid() && ib.is_valid() && (!refl_sky3d_opaque.empty() || !refl_sky3d_alpha_test.empty())) {
                cmd.bind_vertex_buffer(0u, vb, 0u);
                cmd.bind_index_buffer(ib, 0u, world_index_type);
                draw_batch_list(cmd, refl_sky3d_opaque, refl_sky3d_view_proj, sky_ref, scene::RenderPassKind::Opaque,
                                camera, draw_calls, pipe_binds, push_bytes, WorldPass::Reflection);
                draw_batch_list(cmd, refl_sky3d_alpha_test, refl_sky3d_view_proj, sky_ref,
                                scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                WorldPass::Reflection);
            }
            if (has_any_prop_geo && (!refl_sky3d_prop_opaque.empty() || !refl_sky3d_prop_alpha_test.empty())) {
                draw_prop_batch_list(cmd, refl_sky3d_prop_opaque, pvb, pib, svb, sib, refl_sky3d_view_proj, sky_ref,
                                     scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes, true);
                draw_prop_batch_list(cmd, refl_sky3d_prop_alpha_test, pvb, pib, svb, sib, refl_sky3d_view_proj, sky_ref,
                                     scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                     true);
            }
        }

        draw_sky2d_with(refl_sky2d_view_proj, refl_width, refl_height, refl_skybox_pipe);
        cmd.end_rendering();

        cmd.transition_image(refl_color_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
    }
    if (statistics.is_valid()) cmd.end_query(statistics, 0u);
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 3u);
    }

    const rhi::PipelineHandle godray_pipe = use_msaa ? godray_screen_pipe : godray_screen_1x_pipe;
    const bool run_screen_godrays =
        has_scene && gfx.volumetric_quality == VolumetricQuality::ScreenSpace && fg.screen_godray_params.z > 0.5f &&
        fg.screen_godray_params.w > 1e-4f &&
        (use_msaa ? rhi->supports_sampled_depth(active_samples) : depth_1x_bindless != 0u) && godray_tex.is_valid() &&
        godray_pipe.is_valid() && godray_composite_pipe.is_valid();
    const bool need_post_depth =
        run_screen_godrays || (has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel);
    std::chrono::steady_clock::time_point t_after_pass1{};
    std::chrono::steady_clock::time_point t_after_pass2{};
    {
        // Pass A: Opaque + AlphaTest + 3D Skybox + 2D Skybox.
        rhi::RenderingAttachment color_att{};
        color_att.texture = use_msaa ? hdr_msaa_tex : hdr_resolve_tex;
        color_att.layout = rhi::ImageLayout::ColorAttachment;
        if (use_msaa) {
            if (!split_translucency) {
                color_att.resolve_mode = rhi::ResolveMode::Average;
                color_att.resolve_texture = hdr_resolve_tex;
                color_att.resolve_layout = rhi::ImageLayout::ColorAttachment;
                color_att.store_op = rhi::StoreOp::DontCare;
            } else if (need_refraction) {
                color_att.resolve_mode = rhi::ResolveMode::Average;
                color_att.resolve_texture = hdr_refract_tex;
                color_att.resolve_layout = rhi::ImageLayout::ColorAttachment;
                color_att.store_op = rhi::StoreOp::Store;
            } else {
                color_att.resolve_mode = rhi::ResolveMode::None;
                color_att.store_op = rhi::StoreOp::Store;
            }
        } else {
            color_att.resolve_mode = rhi::ResolveMode::None;
            color_att.store_op = rhi::StoreOp::Store;
        }
        color_att.load_op = (has_scene && sky_is_complete) ? rhi::LoadOp::DontCare : rhi::LoadOp::Clear;
        color_att.clear_color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        const bool need_post_depth_store = split_translucency || need_post_depth;
        rhi::RenderingAttachment depth_att{};
        depth_att.texture = depth_msaa_tex;
        depth_att.layout = rhi::ImageLayout::DepthAttachment;
        depth_att.load_op = rhi::LoadOp::Clear;
        depth_att.store_op = need_post_depth_store ? rhi::StoreOp::Store : rhi::StoreOp::DontCare;
        depth_att.clear_depth = 1.0f;

        rhi::RenderingInfo ri{};
        ri.render_area = { 0, 0, rw, rh };
        ri.color_attachments = std::span(&color_att, 1u);
        ri.depth_attachment = &depth_att;

        cmd.begin_rendering(ri);
        cmd.set_scissor(rhi::Rect2D{ 0, 0, rw, rh });
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

        set_depth_range_viewport(0.0f, world_max_depth);
        const bool simple_prop_lighting = !has_local_shadow_or_cookie && sun_cascade_count == 0u;
        const auto prop_lighting = simple_prop_lighting ? PropLighting::Simple : PropLighting::Full;
        if (statistics.is_valid()) cmd.begin_query(statistics, 1u);
        if (has_scene && has_any_prop_geo && !world_prop_opaque.empty()) {
            draw_prop_batch_list(cmd, world_prop_opaque, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                 scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes, false,
                                 prop_lighting, false, rt_contact_active);
        }
        if (statistics.is_valid()) {
            cmd.end_query(statistics, 1u);
            cmd.begin_query(statistics, 2u);
        }
        if (has_scene) {
            if (vb.is_valid() && ib.is_valid()) {
                cmd.bind_vertex_buffer(0u, vb, 0u);
                cmd.bind_index_buffer(ib, 0u, world_index_type);
                const bool baked_only = (non_baked_point_spot_count == 0u) && !has_non_baked_dir;
                const auto world_pass = baked_only
                                            ? WorldPass::Baked
                                            : (has_local_shadow_or_cookie ? WorldPass::Full : WorldPass::SimpleLocal);
                draw_batch_list(cmd, vis.world_opaque, world_view_proj, camera.origin, scene::RenderPassKind::Opaque,
                                camera, draw_calls, pipe_binds, push_bytes, world_pass, rt_contact_active);
                draw_batch_list(cmd, vis.world_alpha_test, world_view_proj, camera.origin,
                                scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes,
                                WorldPass::Full, rt_contact_active);
            }
        }
        if (statistics.is_valid()) {
            cmd.end_query(statistics, 2u);
            cmd.begin_query(statistics, 3u);
        }
        if (has_scene && has_any_prop_geo && !world_prop_alpha_test.empty()) {
            const bool baked_coverage = use_msaa && simple_prop_lighting && !contact_depth && !rt_contact_active &&
                                        !has_non_baked_dir && !debug_clusters && !ddgi_active;
            const auto alpha_lighting = baked_coverage ? PropLighting::BakedCoverage : prop_lighting;
            draw_prop_batch_list(cmd, world_prop_alpha_test, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                 scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes, false,
                                 alpha_lighting, false, rt_contact_active);
        }

        if (statistics.is_valid()) cmd.end_query(statistics, 3u);
        t_after_pass1 = std::chrono::steady_clock::now();
        if (gpu_query && gpu_query->pool.is_valid()) {
            cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 4u);
        }

        // 2. 3D Skybox Opaque + AlphaTest in [0.900, 0.999]
        if (has_sky3d_draws) {
            set_depth_range_viewport(0.900f, 0.999f);
            if (vb.is_valid() && ib.is_valid() && (!vis.sky3d_opaque.empty() || !vis.sky3d_alpha_test.empty())) {
                cmd.bind_vertex_buffer(0u, vb, 0u);
                cmd.bind_index_buffer(ib, 0u, world_index_type);
                draw_batch_list(cmd, vis.sky3d_opaque, sky3d_view_proj, sky_ref, scene::RenderPassKind::Opaque, camera,
                                draw_calls, pipe_binds, push_bytes, WorldPass::Baked);
                draw_batch_list(cmd, vis.sky3d_alpha_test, sky3d_view_proj, sky_ref, scene::RenderPassKind::AlphaTest,
                                camera, draw_calls, pipe_binds, push_bytes);
            }
            if (has_any_prop_geo && (!sky3d_prop_opaque.empty() || !sky3d_prop_alpha_test.empty())) {
                draw_prop_batch_list(cmd, sky3d_prop_opaque, pvb, pib, svb, sib, sky3d_view_proj, sky_ref,
                                     scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes);
                draw_prop_batch_list(cmd, sky3d_prop_alpha_test, pvb, pib, svb, sib, sky3d_view_proj, sky_ref,
                                     scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes);
            }
        }

        // 3. 2D Skybox at z=1.0
        draw_sky2d_with(sky2d_view_proj, rw, rh, skybox_pipe);

        if (gpu_query && gpu_query->pool.is_valid()) {
            cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 5u);
        }

        if (!split_translucency) {
            if (has_sky3d_draws && (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty())) {
                set_depth_range_viewport(0.900f, 0.999f);
                draw_translucent_interleaved(cmd, vis.sky3d_translucent, sky3d_prop_translucent, vb, ib, pvb, pib, svb,
                                             sib, sky_ref, sky3d_view_proj, camera, draw_calls, pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && !sky3d_sprites.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                draw_sprite_list(cmd, sky3d_sprites, sky3d_view_proj, sky_ref, cam_right, cam_up, frame_time,
                                 draw_calls, pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && atmosphere && !atmosphere->particles.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                upload_and_draw_particles(cmd, atmosphere->particles, true, sky3d_view_proj, sky_ref, cam_right, cam_up,
                                          draw_calls, pipe_binds, push_bytes);
            }
            if (has_scene && (!vis.world_translucent.empty() || !world_prop_translucent.empty())) {
                set_depth_range_viewport(0.0f, world_max_depth);
                draw_translucent_interleaved(cmd, vis.world_translucent, world_prop_translucent, vb, ib, pvb, pib, svb,
                                             sib, camera.origin, world_view_proj, camera, draw_calls, pipe_binds,
                                             push_bytes);
            }
            if (has_scene && !world_sprites.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                draw_sprite_list(cmd, world_sprites, world_view_proj, camera.origin, cam_right, cam_up, frame_time,
                                 draw_calls, pipe_binds, push_bytes);
            }
            if (has_scene && atmosphere && !atmosphere->particles.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                upload_and_draw_particles(cmd, atmosphere->particles, false, world_view_proj, camera.origin, cam_right,
                                          cam_up, draw_calls, pipe_binds, push_bytes);
            }
        }

        if (gpu_query && gpu_query->pool.is_valid()) {
            cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 6u);
        }

        cmd.end_rendering();
    }
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 7u);
    }

    // Pass B (only when Water or Refract is visible)
    if (split_translucency) {
        const bool has_particles = (atmosphere != nullptr && !atmosphere->particles.empty());
        const bool has_post_water_draws =
            (has_sky3d_draws &&
             (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty() || !sky3d_sprites.empty())) ||
            !vis.world_translucent.empty() || !world_prop_translucent.empty() || !world_sprites.empty() || has_particles;
        const bool can_sample_depth = !simple_water && rhi->supports_sampled_depth(active_samples);
        const bool no_sun_glint = (gfx.lighting_detail == QualityLevel::Low);
        const uint32_t active_refract_idx = need_refraction ? hdr_refract_bindless : white_fallback_bindless;
        const uint32_t active_depth_1x_idx = (!use_msaa && can_sample_depth) ? depth_1x_bindless : 0u;
        const rhi::TextureHandle active_color_tex = use_msaa ? hdr_msaa_tex : hdr_resolve_tex;

        if (need_refraction) {
            if (use_msaa) {
                cmd.transition_image(hdr_refract_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                                     rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                                     rhi::k_access_color_attachment_write, rhi::k_stage_fragment_shader,
                                     rhi::k_access_shader_sampled_read);
                cmd.transition_image(hdr_msaa_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                                     rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                                     rhi::k_access_color_attachment_write, rhi::k_stage_color_attachment_output,
                                     rhi::k_access_color_attachment_read | rhi::k_access_color_attachment_write);
            } else {
                cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                                     rhi::ImageLayout::TransferSrc, rhi::k_stage_color_attachment_output,
                                     rhi::k_access_color_attachment_write, rhi::k_stage_copy,
                                     rhi::k_access_transfer_read);
                cmd.transition_image(hdr_refract_tex, rhi::k_image_aspect_color,
                                     hdr_refract_initialized ? rhi::ImageLayout::ShaderReadOnly
                                                             : rhi::ImageLayout::Undefined,
                                     rhi::ImageLayout::TransferDst,
                                     hdr_refract_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                                     hdr_refract_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                                     rhi::k_stage_copy, rhi::k_access_transfer_write);
                hdr_refract_initialized = true;

                rhi::ImageCopyRegion copy_region{};
                copy_region.width = rw;
                copy_region.height = rh;
                copy_region.depth = 1u;
                copy_region.layer_count = 1u;
                copy_region.aspect = rhi::k_image_aspect_color;
                cmd.copy_image(hdr_resolve_tex, rhi::ImageLayout::TransferSrc, hdr_refract_tex,
                               rhi::ImageLayout::TransferDst, copy_region);

                cmd.transition_image(hdr_refract_tex, rhi::k_image_aspect_color, rhi::ImageLayout::TransferDst,
                                     rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_copy, rhi::k_access_transfer_write,
                                     rhi::k_stage_fragment_shader, rhi::k_access_shader_sampled_read);
                cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color, rhi::ImageLayout::TransferSrc,
                                     rhi::ImageLayout::ColorAttachment, rhi::k_stage_copy, rhi::k_access_transfer_read,
                                     rhi::k_stage_color_attachment_output,
                                     rhi::k_access_color_attachment_read | rhi::k_access_color_attachment_write);
            }
        } else {
            cmd.transition_image(active_color_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                                 rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                                 rhi::k_access_color_attachment_write, rhi::k_stage_color_attachment_output,
                                 rhi::k_access_color_attachment_read | rhi::k_access_color_attachment_write);
        }

        cmd.transition_image(
            depth_msaa_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthAttachment,
            rhi::ImageLayout::DepthReadOnly, rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
            rhi::k_access_depth_stencil_attachment_write,
            rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests |
                ((can_sample_depth || need_post_depth) ? rhi::k_stage_fragment_shader : rhi::k_stage_none) |
                (need_post_depth ? rhi::k_stage_compute_shader : rhi::k_stage_none),
            rhi::k_access_depth_stencil_attachment_read |
                ((can_sample_depth || need_post_depth) ? rhi::k_access_shader_sampled_read : rhi::k_access_none));
        depth_msaa_layout = rhi::ImageLayout::DepthReadOnly;

        auto compute_pass_b_rect = [&]() -> rhi::Rect2D {
            const rhi::Rect2D full_rect{ 0, 0, rw, rh };
            float min_x = static_cast<float>(rw);
            float min_y = static_cast<float>(rh);
            float max_x = 0.0f;
            float max_y = 0.0f;
            bool overflow_near = false;

            auto expand_aabb = [&](const glm::vec3& bmin, const glm::vec3& bmax, const glm::mat4& vp, float z_near_w) {
                if (overflow_near) return;
                const glm::vec3 corners[8] = {
                    { bmin.x, bmin.y, bmin.z }, { bmax.x, bmin.y, bmin.z }, { bmin.x, bmax.y, bmin.z },
                    { bmax.x, bmax.y, bmin.z }, { bmin.x, bmin.y, bmax.z }, { bmax.x, bmin.y, bmax.z },
                    { bmin.x, bmax.y, bmax.z }, { bmax.x, bmax.y, bmax.z },
                };
                for (const auto& c : corners) {
                    const glm::vec4 clip = vp * glm::vec4(c, 1.0f);
                    if (clip.w <= z_near_w + 1e-3f) {
                        overflow_near = true;
                        return;
                    }
                    const float ndc_x = clip.x / clip.w;
                    const float ndc_y = clip.y / clip.w;
                    const float px = (ndc_x * 0.5f + 0.5f) * static_cast<float>(rw);
                    const float py = (-ndc_y * 0.5f + 0.5f) * static_cast<float>(rh);
                    min_x = std::min(min_x, px);
                    min_y = std::min(min_y, py);
                    max_x = std::max(max_x, px);
                    max_y = std::max(max_y, py);
                }
            };

            auto expand_ent = [&](entt::entity e, const glm::mat4& vp, float z_near_w) {
                const auto& cb = render_registry.get<CullBoundsComponent>(e);
                glm::vec3 bmin = cb.bounds_min;
                glm::vec3 bmax = cb.bounds_max;
                if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                    link && link->state_entity != entt::null) {
                    math::transform_aabb(
                        render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model,
                        cb.bounds_min, cb.bounds_max, bmin, bmax);
                }
                expand_aabb(bmin, bmax, vp, z_near_w);
            };

            auto expand_sprites = [&](const std::vector<entt::entity>& list, const glm::mat4& vp, float z_near_w) {
                for (entt::entity e : list) {
                    const auto& sc = render_registry.get<RenderSpriteComponent>(e);
                    const float base_rad = 0.5f * std::max(sc.base_width, sc.base_height) * sc.active_scale;
                    const float rad = base_rad * 1.42f + std::max(0.0f, sc.drift_amplitude);
                    expand_aabb(sc.active_pos - glm::vec3(rad), sc.active_pos + glm::vec3(rad), vp, z_near_w);
                }
            };

            for (entt::entity e : world_water)
                expand_ent(e, world_view_proj, camera.z_near);
            for (entt::entity e : vis.world_translucent)
                expand_ent(e, world_view_proj, camera.z_near);
            for (entt::entity e : world_prop_translucent)
                expand_ent(e, world_view_proj, camera.z_near);
            expand_sprites(world_sprites, world_view_proj, camera.z_near);
            if (has_sky3d_draws) {
                for (entt::entity e : sky3d_water)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                for (entt::entity e : vis.sky3d_translucent)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                for (entt::entity e : sky3d_prop_translucent)
                    expand_ent(e, sky3d_view_proj, 1.0f);
                expand_sprites(sky3d_sprites, sky3d_view_proj, 1.0f);
            }
            if (has_particles) {
                for (const DynamicParticleState& p : atmosphere->particles) {
                    const bool p_sky3d = (p.flags & k_particle_render_flag_sky3d) != 0u;
                    if (p_sky3d && !has_sky3d_draws) continue;
                    const glm::mat4& vp = p_sky3d ? sky3d_view_proj : world_view_proj;
                    const float zn = p_sky3d ? 1.0f : camera.z_near;
                    const float rad = std::max(0.0f, p.size) * 1.42f;
                    glm::vec3 pmin = p.pos - glm::vec3(rad);
                    glm::vec3 pmax = p.pos + glm::vec3(rad);
                    if ((p.flags & k_particle_render_flag_ribbon) != 0u) {
                        pmin = glm::min(pmin, p.end - glm::vec3(rad));
                        pmax = glm::max(pmax, p.end + glm::vec3(rad));
                    }
                    expand_aabb(pmin, pmax, vp, zn);
                }
            }

            if (overflow_near || max_x <= min_x || max_y <= min_y) {
                return full_rect;
            }
            const int32_t x0 =
                std::clamp(static_cast<int32_t>(std::floor((min_x - 4.0f) / 16.0f)) * 16, 0, static_cast<int32_t>(rw));
            const int32_t y0 =
                std::clamp(static_cast<int32_t>(std::floor((min_y - 4.0f) / 16.0f)) * 16, 0, static_cast<int32_t>(rh));
            const int32_t x1 =
                std::clamp(static_cast<int32_t>(std::ceil((max_x + 4.0f) / 16.0f)) * 16, x0, static_cast<int32_t>(rw));
            const int32_t y1 =
                std::clamp(static_cast<int32_t>(std::ceil((max_y + 4.0f) / 16.0f)) * 16, y0, static_cast<int32_t>(rh));
            const uint32_t w = static_cast<uint32_t>(std::max(0, x1 - x0));
            const uint32_t h = static_cast<uint32_t>(std::max(0, y1 - y0));
            if (w == 0u || h == 0u ||
                (static_cast<uint64_t>(w) * h * 100ull) > (static_cast<uint64_t>(rw) * rh * 85ull)) {
                return full_rect;
            }
            return rhi::Rect2D{ x0, y0, w, h };
        };
        const rhi::Rect2D pass_b_sc = compute_pass_b_rect();
        const rhi::Rect2D full_sc{ 0, 0, rw, rh };

        // Pass B1: Water surface shading
        if (has_water_draws) {
            const bool b1_resolves = (use_msaa && !has_post_water_draws);
            rhi::RenderingAttachment color_att{};
            color_att.texture = active_color_tex;
            color_att.layout = rhi::ImageLayout::ColorAttachment;
            if (b1_resolves) {
                color_att.resolve_mode = rhi::ResolveMode::Average;
                color_att.resolve_texture = hdr_resolve_tex;
                color_att.resolve_layout = rhi::ImageLayout::ColorAttachment;
                color_att.store_op = rhi::StoreOp::DontCare;
            } else {
                color_att.resolve_mode = rhi::ResolveMode::None;
                color_att.store_op = rhi::StoreOp::Store;
            }
            color_att.load_op = rhi::LoadOp::Load;

            rhi::RenderingAttachment depth_att{};
            depth_att.texture = depth_msaa_tex;
            depth_att.layout = rhi::ImageLayout::DepthReadOnly;
            depth_att.load_op = rhi::LoadOp::Load;
            depth_att.store_op = rhi::StoreOp::None;

            rhi::RenderingInfo ri{};
            ri.render_area = b1_resolves ? full_sc : pass_b_sc;
            ri.color_attachments = std::span(&color_att, 1u);
            ri.depth_attachment = &depth_att;

            cmd.begin_rendering(ri);
            cmd.set_scissor(pass_b_sc);
            cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

            if (has_sky3d_draws && !sky3d_water.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                draw_water_list(cmd, sky3d_water, wvb, wib, sky3d_view_proj, sky_ref, active_refract_idx, 0u, false,
                                simple_water, no_sun_glint, false, draw_calls, pipe_binds, push_bytes);
            }
            if (!world_water.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, active_refract_idx,
                                active_depth_1x_idx, can_sample_depth, simple_water, no_sun_glint, false, draw_calls,
                                pipe_binds, push_bytes);
            }
            cmd.end_rendering();
        }

        if (has_post_water_draws) {
            cmd.transition_image(
                depth_msaa_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthReadOnly,
                rhi::ImageLayout::DepthAttachment,
                rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests |
                    (can_sample_depth ? rhi::k_stage_fragment_shader : rhi::k_stage_none),
                rhi::k_access_depth_stencil_attachment_read |
                    (can_sample_depth ? rhi::k_access_shader_sampled_read : rhi::k_access_none),
                rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                rhi::k_access_depth_stencil_attachment_read | rhi::k_access_depth_stencil_attachment_write);
            depth_msaa_layout = rhi::ImageLayout::DepthAttachment;

            // Pass B2: Depth-only water stamp
            if (has_water_draws && water_depth_only_pipe.is_valid()) {
                rhi::RenderingAttachment d_stamp{};
                d_stamp.texture = depth_msaa_tex;
                d_stamp.layout = rhi::ImageLayout::DepthAttachment;
                d_stamp.load_op = rhi::LoadOp::Load;
                d_stamp.store_op = rhi::StoreOp::Store;

                rhi::RenderingInfo d_ri{};
                d_ri.render_area = pass_b_sc;
                d_ri.depth_attachment = &d_stamp;

                cmd.begin_rendering(d_ri);
                cmd.set_scissor(pass_b_sc);
                if (has_sky3d_draws && !sky3d_water.empty()) {
                    set_depth_range_viewport(0.900f, 0.999f);
                    draw_water_list(cmd, sky3d_water, wvb, wib, sky3d_view_proj, sky_ref, 0u, 0u, false, false, false,
                                    true, draw_calls, pipe_binds, push_bytes);
                }
                if (!world_water.empty()) {
                    set_depth_range_viewport(0.0f, world_max_depth);
                    draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, 0u, 0u, false, false,
                                    false, true, draw_calls, pipe_binds, push_bytes);
                }
                cmd.end_rendering();
            }

            cmd.transition_image(active_color_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                                 rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                                 rhi::k_access_color_attachment_write, rhi::k_stage_color_attachment_output,
                                 rhi::k_access_color_attachment_read | rhi::k_access_color_attachment_write);
            cmd.transition_image(depth_msaa_tex, rhi::k_image_aspect_depth, rhi::ImageLayout::DepthAttachment,
                                 rhi::ImageLayout::DepthAttachment,
                                 rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                                 rhi::k_access_depth_stencil_attachment_write,
                                 rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests,
                                 rhi::k_access_depth_stencil_attachment_read);

            // Pass B3: Translucent + sprites + final resolve into hdrResolve
            rhi::RenderingAttachment color_att{};
            color_att.texture = active_color_tex;
            color_att.layout = rhi::ImageLayout::ColorAttachment;
            if (use_msaa) {
                color_att.resolve_mode = rhi::ResolveMode::Average;
                color_att.resolve_texture = hdr_resolve_tex;
                color_att.resolve_layout = rhi::ImageLayout::ColorAttachment;
                color_att.store_op = rhi::StoreOp::DontCare;
            } else {
                color_att.resolve_mode = rhi::ResolveMode::None;
                color_att.store_op = rhi::StoreOp::Store;
            }
            color_att.load_op = rhi::LoadOp::Load;

            rhi::RenderingAttachment depth_att{};
            depth_att.texture = depth_msaa_tex;
            depth_att.layout = rhi::ImageLayout::DepthAttachment;
            depth_att.load_op = rhi::LoadOp::Load;
            depth_att.store_op = need_post_depth ? rhi::StoreOp::Store : rhi::StoreOp::DontCare;

            rhi::RenderingInfo ri{};
            ri.render_area = use_msaa ? full_sc : pass_b_sc;
            ri.color_attachments = std::span(&color_att, 1u);
            ri.depth_attachment = &depth_att;

            cmd.begin_rendering(ri);
            cmd.set_scissor(pass_b_sc);
            cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);

            if (has_sky3d_draws && (!vis.sky3d_translucent.empty() || !sky3d_prop_translucent.empty())) {
                set_depth_range_viewport(0.900f, 0.999f);
                draw_translucent_interleaved(cmd, vis.sky3d_translucent, sky3d_prop_translucent, vb, ib, pvb, pib, svb,
                                             sib, sky_ref, sky3d_view_proj, camera, draw_calls, pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && !sky3d_sprites.empty()) {
                set_depth_range_viewport(0.900f, 0.999f);
                draw_sprite_list(cmd, sky3d_sprites, sky3d_view_proj, sky_ref, cam_right, cam_up, frame_time,
                                 draw_calls, pipe_binds, push_bytes);
            }
            if (has_sky3d_draws && has_particles) {
                set_depth_range_viewport(0.900f, 0.999f);
                upload_and_draw_particles(cmd, atmosphere->particles, true, sky3d_view_proj, sky_ref, cam_right, cam_up,
                                          draw_calls, pipe_binds, push_bytes);
            }
            if (!vis.world_translucent.empty() || !world_prop_translucent.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                draw_translucent_interleaved(cmd, vis.world_translucent, world_prop_translucent, vb, ib, pvb, pib, svb,
                                             sib, camera.origin, world_view_proj, camera, draw_calls, pipe_binds,
                                             push_bytes);
            }
            if (!world_sprites.empty()) {
                set_depth_range_viewport(0.0f, world_max_depth);
                draw_sprite_list(cmd, world_sprites, world_view_proj, camera.origin, cam_right, cam_up, frame_time,
                                 draw_calls, pipe_binds, push_bytes);
            }
            if (has_particles) {
                set_depth_range_viewport(0.0f, world_max_depth);
                upload_and_draw_particles(cmd, atmosphere->particles, false, world_view_proj, camera.origin, cam_right,
                                          cam_up, draw_calls, pipe_binds, push_bytes);
            }
            cmd.end_rendering();
        }
    }

    t_after_pass2 = std::chrono::steady_clock::now();
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 8u);
    }

    ctx.godray_pipe = godray_pipe;
    ctx.run_screen_godrays = run_screen_godrays;
    ctx.t_after_pass1 = t_after_pass1;
    ctx.t_after_pass2 = t_after_pass2;
}

} // namespace slw::renderer
