#include "world_renderer_internal.hpp"
#include "monitor_light_culling.hpp"
#include "shadow_cascade.hpp"

namespace slw::renderer {

void WorldRenderer::Impl::record_scene_passes(FrameRecordContext& ctx) {
    VkCommandBuffer cmd = ctx.cmd;
    const CameraParams& camera = *ctx.camera;
    const FrameGpuQuery* gpu_query = ctx.gpu_query;
    const AtmosphereParams* atmosphere = ctx.atmosphere;
    const std::span<const DynamicDrawTransform> dynamic_transforms = ctx.dynamic_transforms;
    const uint32_t rw = ctx.rw;
    const uint32_t rh = ctx.rh;
    const bool use_msaa = ctx.use_msaa;
    const GraphicsConfig& gfx = graphics;
    const bool simple_water = ctx.simple_water;
    const auto& hdr_msaa = ctx.hdr_msaa;
    const auto& hdr_resolve = ctx.hdr_resolve;
    const auto& depth_msaa = ctx.depth_msaa;
    const auto& hdr_refract = ctx.hdr_refract;
    const auto& refl_color = ctx.refl_color;
    const auto& refl_depth = ctx.refl_depth;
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
    const VkPipelineStageFlags2 rt_stage_bit = ctx.rt_stage_bit;
    const VkBuffer fg_buf = ctx.fg_buf;
    const VkDescriptorSet bindless_set = ctx.bindless_set;
    const VkPipelineLayout layout = ctx.layout;
    uint32_t& draw_calls = ctx.draw_calls;
    uint32_t& pipe_binds = ctx.pipe_binds;
    uint32_t& push_bytes = ctx.push_bytes;

    // -----------------------------------------------------------------------
    // Pass 0: Dynamic Shadow Atlas (Sun CSM + Top-N Local Spot Lights)
    // -----------------------------------------------------------------------
    const auto shadow_start = gpu_query ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!shadow_slots.empty() && shadow_slots_buffer.is_valid()) {
        const VkBuffer sh_buf = rhi->get_vk_buffer(shadow_slots_buffer);
        const VkDeviceSize sh_bytes = static_cast<VkDeviceSize>(shadow_slots.size()) * sizeof(ShadowSlotDataGpu);
        if (sh_buf != VK_NULL_HANDLE && sh_bytes > 0) {
            VkBufferMemoryBarrier2 pre_s{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_s.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit | VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_s.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_s.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            pre_s.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            pre_s.buffer = sh_buf;
            pre_s.offset = 0;
            pre_s.size = sh_bytes;
            VkDependencyInfo dep_pre_s{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_pre_s.bufferMemoryBarrierCount = 1;
            dep_pre_s.pBufferMemoryBarriers = &pre_s;
            vkCmdPipelineBarrier2(cmd, &dep_pre_s);

            vkCmdUpdateBuffer(cmd, sh_buf, 0, sh_bytes, shadow_slots.data());

            VkBufferMemoryBarrier2 post_s{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            post_s.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            post_s.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            post_s.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
            post_s.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            post_s.buffer = sh_buf;
            post_s.offset = 0;
            post_s.size = sh_bytes;
            VkDependencyInfo dep_post_s{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_post_s.bufferMemoryBarrierCount = 1;
            dep_post_s.pBufferMemoryBarriers = &post_s;
            vkCmdPipelineBarrier2(cmd, &dep_post_s);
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

            const auto sa = rhi->get_vk_texture(shadow_atlas_tex);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, sa.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                shadow_atlas_initialized ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                shadow_atlas_initialized
                    ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
                    : VK_PIPELINE_STAGE_2_NONE,
                shadow_atlas_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = sa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth_att.clearValue.depthStencil = { 1.0f, 0u };

            VkRenderingInfo sri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            sri.renderArea = { { 0, 0 }, { shadow_atlas_size, shadow_atlas_height } };
            sri.layerCount = 1u;
            sri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &sri);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
            const VkShaderStageFlags k_push_stages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

            auto draw_static_world = [&](uint32_t s_idx, const scene::FrustumPlanes& tile_frustum) {
                // Shadow visibility is defined by the light, independently of camera PVS.
                auto& tile = static_shadow_tiles[s_idx];
                if (!tile.valid || tile.view_proj != shadow_slots[s_idx].light_view_proj) {
                    tile.draws.clear();
                    tile.view_proj = shadow_slots[s_idx].light_view_proj;
                    tile.valid = true;
                    for (const auto& range : static_shadow_world) {
                        if (!tile_frustum.intersects_aabb(range.bounds_min, range.bounds_max)) continue;
                        if (!tile.draws.empty()) {
                            auto& prev = tile.draws.back();
                            if (detail::can_merge_shadow_ranges(prev.firstIndex, prev.indexCount, range.first_index,
                                                                range.index_count)) {
                                prev.indexCount += range.index_count;
                                continue;
                            }
                        }
                        tile.draws.push_back({ range.index_count, 1u, range.first_index, 0, 0u });
                    }
                }
                if (!tile.draws.empty()) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_shadow_world_pipe);
                    ++pipe_binds;
                    const auto start = draw_ring_slot * k_max_indirect_cmds_per_frame + indirect_cmd_cursor;
                    const auto count = static_cast<uint32_t>(tile.draws.size());
                    if (indirect_cmds_mapped && count <= k_max_indirect_cmds_per_frame - indirect_cmd_cursor) {
                        std::memcpy(indirect_cmds_mapped + start, tile.draws.data(),
                                    count * sizeof(VkDrawIndexedIndirectCommand));
                        indirect_cmd_cursor += count;
                        flush_indirect_run(cmd, start, count, draw_calls);
                    } else {
                        for (const auto& draw : tile.draws) {
                            vkCmdDrawIndexed(cmd, draw.indexCount, 1u, draw.firstIndex, 0, 0);
                            ++draw_calls;
                        }
                    }
                }
            };

            bool dynamic_only = false;
            auto emit_mdi_shadow_bucket = [&](const std::vector<Impl::ShadowCasterCmd>& bucket, VkPipeline pipe,
                                              const scene::FrustumPlanes& frustum) {
                if (bucket.empty() || pipe == VK_NULL_HANDLE) return;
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
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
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
                VkViewport svp{};
                svp.x = static_cast<float>(tx);
                svp.y = static_cast<float>(ty + height);
                svp.width = static_cast<float>(width);
                svp.height = -static_cast<float>(height);
                svp.minDepth = 0.0f;
                svp.maxDepth = 1.0f;
                vkCmdSetViewport(cmd, 0, 1, &svp);

                VkRect2D ssc{};
                ssc.offset = { static_cast<int32_t>(tx), static_cast<int32_t>(ty) };
                ssc.extent = { width, height };
                vkCmdSetScissor(cmd, 0, 1, &ssc);

                const scene::FrustumPlanes tile_frustum =
                    scene::FrustumPlanes::from_view_proj_vulkan_zo(shadow_slots[s_idx].light_view_proj);
                const ShadowPushConstants base_pc{ shadow_slots[s_idx].light_view_proj };
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(base_pc), &base_pc);
                push_bytes += static_cast<uint32_t>(sizeof(base_pc));

                // 1. World casters (MDI for static world, direct for dynamic brush entities)
                if (vertex_buffer.is_valid() && index_buffer.is_valid() &&
                    ((!dynamic_only && (!static_shadow_world.empty() || !scratch_sw_at.empty())) ||
                     !scratch_sw_dyn.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);

                    if (!dynamic_only) {
                        draw_static_world(s_idx, tile_frustum);
                        emit_mdi_shadow_bucket(scratch_sw_at, vk_shadow_world_at_pipe, tile_frustum);
                    }

                    if (!scratch_sw_dyn.empty()) {
                        VkPipeline active = VK_NULL_HANDLE;
                        bool pushed_dyn = false;
                        for (const auto& sc : scratch_sw_dyn) {
                            if (!tile_frustum.intersects_aabb(sc.bounds_min, sc.bounds_max)) continue;
                            VkPipeline want = sc.alpha_test ? vk_shadow_world_at_pipe : vk_shadow_world_pipe;
                            if (want == VK_NULL_HANDLE) continue;
                            if (want != active) {
                                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                                active = want;
                                pipe_binds += 1u;
                            }
                            const ShadowPushConstants dpc{ shadow_slots[s_idx].light_view_proj * sc.model };
                            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(dpc), &dpc);
                            push_bytes += static_cast<uint32_t>(sizeof(dpc));
                            pushed_dyn = true;
                            vkCmdDrawIndexed(cmd, sc.index_count, 1u, sc.first_index, 0, sc.draw_idx);
                            draw_calls += 1u;
                        }
                        if (pushed_dyn) {
                            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(base_pc), &base_pc);
                            push_bytes += static_cast<uint32_t>(sizeof(base_pc));
                        }
                    }
                }

                // 2. Static prop casters (MDI)
                if (prop_vertex_buffer.is_valid() && prop_index_buffer.is_valid() &&
                    (!scratch_sp_opq.empty() || !scratch_sp_at.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(prop_vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(prop_index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, prop_index_type);
                    emit_mdi_shadow_bucket(scratch_sp_opq, vk_shadow_prop_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(scratch_sp_at, vk_shadow_prop_at_pipe, tile_frustum);
                }

                // 3. Skinned prop casters (MDI)
                if (skinned_vertex_buffer.is_valid() && skinned_index_buffer.is_valid() &&
                    (!scratch_ssk_opq.empty() || !scratch_ssk_at.empty())) {
                    const VkBuffer vb = rhi->get_vk_buffer(skinned_vertex_buffer);
                    const VkBuffer ib = rhi->get_vk_buffer(skinned_index_buffer);
                    const VkDeviceSize vb_off = 0;
                    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
                    vkCmdBindIndexBuffer(cmd, ib, 0, skinned_index_type);
                    emit_mdi_shadow_bucket(scratch_ssk_opq, vk_shadow_prop_skinned_pipe, tile_frustum);
                    emit_mdi_shadow_bucket(scratch_ssk_at, vk_shadow_prop_skinned_at_pipe, tile_frustum);
                }
            }
            vkCmdEndRendering(cmd);

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, sa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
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
            if (fg_buf != VK_NULL_HANDLE) {
                fg.shadow_and_vol_meta.w &=
                    ~(k_frame_meta_flag_rt_contact | k_frame_meta_flag_rt_reflect | k_frame_meta_flag_rt_water);
                fg.post_meta.w &= ~k_frame_meta_flag_ddgi;
                VkBufferMemoryBarrier2 pre_clr{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                pre_clr.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit |
                                       VK_PIPELINE_STAGE_2_CLEAR_BIT;
                pre_clr.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                pre_clr.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                pre_clr.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                pre_clr.buffer = fg_buf;
                pre_clr.offset = 0;
                pre_clr.size = sizeof(fg);
                VkDependencyInfo dep_pre{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_pre.bufferMemoryBarrierCount = 1;
                dep_pre.pBufferMemoryBarriers = &pre_clr;
                vkCmdPipelineBarrier2(cmd, &dep_pre);

                vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(fg), &fg);

                VkBufferMemoryBarrier2 post_clr{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                post_clr.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                post_clr.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                post_clr.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
                post_clr.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
                post_clr.buffer = fg_buf;
                post_clr.offset = 0;
                post_clr.size = sizeof(fg);
                VkDependencyInfo dep_post{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep_post.bufferMemoryBarrierCount = 1;
                dep_post.pBufferMemoryBarriers = &post_clr;
                vkCmdPipelineBarrier2(cmd, &dep_post);
            }
        }
    }

    // DDGI probe trace + irradiance/visibility/relocation compute passes (runs right after TLAS update, before Pass A).
    if (rt_tlas_ready && ddgi_active) {
        ddgi_volume.record_update(cmd, rt_pipeline, draw_ring_slot, rt_scene.has_sky3d_tlas(), ctx.ddgi_warmup_iters);
    }

    // Opaque 1x RT prepass (Depth + Normal/ReflectMask) + VK_KHR_ray_tracing_pipeline dispatch for
    // RT Contact Shadows and Opaque Material Reflections.
    const auto write_rt_ts = [&](uint32_t offset) {
        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + offset);
        }
    };
    bool wrote_rt_sub_ts = false;
    if (rt_tlas_ready && (rt_contact_active || rt_materials_active) && rt_targets_allocated) {
        write_rt_ts(12u);
        const auto rt_depth_info = rhi->get_vk_texture(rt_opaque_depth_tex);
        const auto rt_norm_info = rhi->get_vk_texture(rt_normal_mask_tex);
        const auto rt_vis_info = rhi->get_vk_texture(rt_contact_vis_tex);
        const auto rt_refl_info = rhi->get_vk_texture(rt_reflect_tex);
        const auto rt_refl_hit_dist_info = rhi->get_vk_texture(rt_reflect_hit_dist_tex);

        constexpr VkPipelineStageFlags2 rt_prepass_read_stages = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                                                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        constexpr VkPipelineStageFlags2 depth_test_stages =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_depth_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, rt_prepass_read_stages | depth_test_stages,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depth_test_stages,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_norm_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            rt_prepass_read_stages | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = rt_norm_info.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color_att.clearValue.color.float32[0] = 0.0f;
        color_att.clearValue.color.float32[1] = 0.0f;
        color_att.clearValue.color.float32[2] = 0.0f;
        color_att.clearValue.color.float32[3] = 0.0f;

        VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depth_att.imageView = rt_depth_info.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { rw, rh } };
        ri.layerCount = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments = &color_att;
        ri.pDepthAttachment = &depth_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rw, rh);
        const VkDescriptorSet set0 = rhi->bindless_descriptor_set();
        const VkPipelineLayout layout = rhi->shared_pipeline_layout();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0u, 1u, &set0, 0u, nullptr);
        constexpr VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        const VkBuffer rt_vb = rhi->get_vk_buffer(vertex_buffer);
        const VkBuffer rt_ib = rhi->get_vk_buffer(index_buffer);
        const VkBuffer rt_pvb = rhi->get_vk_buffer(prop_vertex_buffer);
        const VkBuffer rt_pib = rhi->get_vk_buffer(prop_index_buffer);
        const VkBuffer rt_svb = rhi->get_vk_buffer(skinned_vertex_buffer);
        const VkBuffer rt_sib = rhi->get_vk_buffer(skinned_index_buffer);
        const bool rt_has_props = (rt_pvb != VK_NULL_HANDLE && rt_pib != VK_NULL_HANDLE) ||
                                  (rt_svb != VK_NULL_HANDLE && rt_sib != VK_NULL_HANDLE);

        // Draw opaque & alpha-test world brushes
        if (rt_vb != VK_NULL_HANDLE && rt_ib != VK_NULL_HANDLE) {
            const VkDeviceSize vb_off = 0;
            vkCmdBindVertexBuffers(cmd, 0u, 1u, &rt_vb, &vb_off);
            vkCmdBindIndexBuffer(cmd, rt_ib, 0u, world_index_type);
            VkPipeline cur_pipe = VK_NULL_HANDLE;
            auto draw_world_prepass = [&](std::span<const entt::entity> list) {
                for (entt::entity e : list) {
                    const auto& b = render_registry.get<RenderWorldBatchComponent>(e);
                    const auto& cb = render_registry.get<CullBoundsComponent>(e);
                    if (b.material_index >= gpu_materials.size()) continue;
                    const auto& mat = gpu_materials[b.material_index];
                    const uint32_t didx = alloc_world_draw(build_world_draw_data(b, cb, mat, camera));
                    if (didx == UINT32_MAX) break;
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const VkPipeline p = no_cull ? vk_rt_prepass_world_nocull_pipe : vk_rt_prepass_world_cull_pipe;
                    if (p != cur_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                        cur_pipe = p;
                    }
                    glm::mat4 mvp = world_view_proj;
                    if (const auto* link = render_registry.try_get<DynamicEntityLinkComponent>(e);
                        link && link->state_entity != entt::null) {
                        mvp = world_view_proj *
                              render_registry.get<DynamicEntityStateComponent>(link->state_entity).active_model;
                    }
                    const WorldPushConstants pc{ mvp };
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cmd, b.index_count, 1u, b.first_index, 0, didx);
                }
            };
            draw_world_prepass(vis.world_opaque);
            draw_world_prepass(vis.world_alpha_test);
        }

        // Draw opaque & alpha-test rigid & skinned props
        if (rt_has_props) {
            const PropPushConstants pc{ world_view_proj };
            vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(pc), &pc);
            VkPipeline cur_pipe = VK_NULL_HANDLE;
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
                        const VkBuffer v = pb.is_skinned ? rt_svb : rt_pvb;
                        const VkBuffer idx_b = pb.is_skinned ? rt_sib : rt_pib;
                        if (v == VK_NULL_HANDLE || idx_b == VK_NULL_HANDLE) continue;
                        const VkDeviceSize vb_off = 0;
                        vkCmdBindVertexBuffers(cmd, 0u, 1u, &v, &vb_off);
                        vkCmdBindIndexBuffer(cmd, idx_b, 0u, pb.is_skinned ? skinned_index_type : prop_index_type);
                        bound_skinned = pb.is_skinned;
                        bound_any = true;
                    }
                    const bool no_cull = mat.no_cull || camera.debug_no_cull;
                    const VkPipeline p =
                        pb.is_skinned ? (no_cull ? vk_rt_prepass_skinned_nocull_pipe : vk_rt_prepass_skinned_cull_pipe)
                                      : (no_cull ? vk_rt_prepass_prop_nocull_pipe : vk_rt_prepass_prop_cull_pipe);
                    if (p != cur_pipe) {
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                        cur_pipe = p;
                    }
                    vkCmdDrawIndexed(cmd, pb.index_count, 1u, pb.first_index, pb.vertex_offset, didx);
                }
            };
            draw_prop_prepass(world_prop_opaque);
            draw_prop_prepass(world_prop_alpha_test);
        }
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_depth_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, depth_test_stages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            rt_prepass_read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_norm_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, rt_prepass_read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        const uint32_t rt_depth_idx = rhi->get_bindless_index(rt_opaque_depth_tex);
        const uint32_t rt_norm_idx = rhi->get_bindless_index(rt_normal_mask_tex);

        if (rt_contact_active) {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_vis_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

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

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_vis_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }

        if (rt_materials_active) {
            write_rt_ts(13u);
            const bool use_inline_rq = (vk_rt_reflect_opaque_cs_pipe != VK_NULL_HANDLE);
            const VkPipelineStageFlags2 trace_stage =
                use_inline_rq ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                rt_prepass_read_stages, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, trace_stage,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_hit_dist_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, rt_prepass_read_stages, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, trace_stage,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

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
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set0, 0u, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_rt_reflect_opaque_cs_pipe);
                ++pipe_binds;
                vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(pc), &pc);
                push_bytes += sizeof(pc);
                vkCmdDispatch(cmd, (rt_refl_w + 7u) / 8u, (rt_refl_h + 7u) / 8u, 1u);
            } else {
                rt_pipeline.cmd_trace_opaque_reflect(cmd, rt_refl_w, rt_refl_h, pc);
            }
            write_rt_ts(14u);

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, trace_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, rt_refl_hit_dist_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, trace_stage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            if (rt_denoiser_ready()) {
                const uint32_t curr = rt_history_ping;
                const uint32_t prev = curr ^ 1u;
                const bool reset = rt_history_reset_pending || !rt_history_initialized[prev];
                constexpr auto compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                constexpr auto composite = compute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                const auto transition_to_write = [&](VkImage img, bool initialized, VkPipelineStageFlags2 readers) {
                    rhi::vk::VkDeviceContext::cmd_transition_image(
                        cmd, img, VK_IMAGE_ASPECT_COLOR_BIT,
                        initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_GENERAL, initialized ? readers : VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                };
                const auto transition_to_read = [&](VkImage img, VkPipelineStageFlags2 readers) {
                    rhi::vk::VkDeviceContext::cmd_transition_image(
                        cmd, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                };

                const auto moments = rhi->get_vk_texture(rt_refl_moments_tex[curr]);
                const auto normal_rough = rhi->get_vk_texture(rt_prev_normal_rough_tex[curr]);
                const auto linear_depth = rhi->get_vk_texture(rt_prev_depth_tex[curr]);
                const auto history_curr = rhi->get_vk_texture(rt_refl_history_tex[curr]);
                struct FilterTarget {
                    rhi::vk::VkTextureInfo texture;
                    uint32_t rw_slot;
                };
                FilterTarget atrous_ping{ rhi->get_vk_texture(rt_refl_atrous_ping_tex), k_rt_rw_slot_refl_atrous_ping };
                FilterTarget atrous_pong{ rt_refl_info, 6u };

                // Keep temporal history clean (pre-A-trous) to prevent runaway spatial blur and
                // firefly diffusion across frames. A-trous ping-pongs into atrous_ping/rt_reflect_tex.
                transition_to_write(history_curr.image, rt_history_initialized[curr], compute);
                for (const auto& snapshot : { moments, normal_rough, linear_depth }) {
                    transition_to_write(snapshot.image, rt_history_initialized[curr], compute);
                }

                const uint32_t groups_x = (rt_refl_w + 7u) / 8u;
                const uint32_t groups_y = (rt_refl_h + 7u) / 8u;

                RtDenoisePushConstantsGpu dpc{};
                dpc.trace_width = rt_refl_w;
                dpc.trace_height = rt_refl_h;
                dpc.full_width = rw;
                dpc.full_height = rh;
                dpc.raw_refl_tex_idx = rt_refl_info.bindless_index;
                dpc.hit_dist_tex_idx = rt_refl_hit_dist_info.bindless_index;
                dpc.depth_tex_idx = rt_depth_idx;
                dpc.normal_mask_tex_idx = rt_norm_idx;
                // On reset, even the unused previous indices point to valid sampled layouts.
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
                    vkCmdPushConstants(cmd, layout, k_push_stages, 0u, sizeof(dpc), &dpc);
                    push_bytes += sizeof(dpc);
                    vkCmdDispatch(cmd, groups_x, groups_y, 1u);
                };
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set0, 0u, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_rt_denoise_temporal_pipe);
                ++pipe_binds;
                dispatch_filter();
                write_rt_ts(15u);

                transition_to_read(history_curr.image, compute);
                for (const auto& snapshot : { moments, normal_rough, linear_depth }) {
                    transition_to_read(snapshot.image, compute);
                }

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_rt_denoise_atrous_pipe);
                ++pipe_binds;
                dpc.prev_moments_tex_idx = moments.bindless_index;
                dpc.normal_mask_tex_idx = normal_rough.bindless_index;
                dpc.depth_tex_idx = linear_depth.bindless_index;
                // Step 1: history[curr] -> atrous_ping
                // Step 2: atrous_ping   -> rt_reflect_tex (scratch, dead after temporal pass)
                // Step 4: rt_reflect_tex -> atrous_ping (final composite output)
                FilterTarget src{ history_curr, k_rt_rw_slot_refl_history_0 + curr };
                FilterTarget dst = atrous_ping;
                FilterTarget scratch = atrous_pong;
                for (const uint32_t step : { 1u, 2u, 4u }) {
                    const bool dst_initialized = (step == 1u) ? rt_atrous_ping_initialized : true;
                    const VkPipelineStageFlags2 dst_prev_readers = (step == 1u) ? composite : compute;
                    transition_to_write(dst.texture.image, dst_initialized, dst_prev_readers);
                    dpc.raw_refl_tex_idx = src.texture.bindless_index;
                    dpc.out_history_rw_slot = dst.rw_slot;
                    dpc.step_size = step;
                    dispatch_filter();
                    transition_to_read(dst.texture.image, step == 4u ? composite : compute);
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
        vk_rt_water_prepass_pipe != VK_NULL_HANDLE) {
        const auto rt_wd_info = rhi->get_vk_texture(rt_water_depth_tex);
        const auto rt_wn_info = rhi->get_vk_texture(rt_water_normal_tex);
        const auto rt_wr_info = rhi->get_vk_texture(rt_water_reflect_tex);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wd_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wn_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo wcolor_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        wcolor_att.imageView = rt_wn_info.view;
        wcolor_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        wcolor_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        wcolor_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        wcolor_att.clearValue.color.float32[0] = 0.0f;
        wcolor_att.clearValue.color.float32[1] = 0.0f;
        wcolor_att.clearValue.color.float32[2] = 0.0f;
        wcolor_att.clearValue.color.float32[3] = 0.0f;

        VkRenderingAttachmentInfo wdepth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        wdepth_att.imageView = rt_wd_info.view;
        wdepth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        wdepth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        wdepth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        wdepth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo wri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        wri.renderArea = { { 0, 0 }, { rt_refl_w, rt_refl_h } };
        wri.layerCount = 1u;
        wri.colorAttachmentCount = 1u;
        wri.pColorAttachments = &wcolor_att;
        wri.pDepthAttachment = &wdepth_att;

        vkCmdBeginRendering(cmd, &wri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rt_refl_w, rt_refl_h);
        const VkDescriptorSet set0 = rhi->bindless_descriptor_set();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rhi->shared_pipeline_layout(), 0u, 1u, &set0, 0u,
                                nullptr);
        const VkBuffer wvb = rhi->get_vk_buffer(water_vertex_buffer);
        const VkBuffer wib = rhi->get_vk_buffer(water_index_buffer);
        uint32_t w_draws = 0u, w_pipes = 0u, w_push = 0u;
        draw_water_list(cmd, world_water, wvb, wib, world_view_proj, camera.origin, 0u, 0u, false, false, true, false,
                        w_draws, w_pipes, w_push, vk_rt_water_prepass_pipe);
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wd_info.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wn_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wr_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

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

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, rt_wr_info.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 2u);
    }

    ctx.cpu_shadow_ms =
        gpu_query ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shadow_start).count()
                  : 0.0;

    // Prepare attachments
    if (use_msaa) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_msaa.image, VK_IMAGE_ASPECT_COLOR_BIT,
            hdr_msaa_initialized ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            hdr_msaa_initialized ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        hdr_msaa_initialized = true;
    }

    {
        VkPipelineStageFlags2 src_depth_stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 src_depth_access = 0;
        if (depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) {
            src_depth_stage =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            src_depth_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        } else if (depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
            src_depth_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            src_depth_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        }
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, depth_msaa_layout,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, src_depth_stage, src_depth_access,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    }

    rhi::vk::VkDeviceContext::cmd_transition_image(
        cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT,
        hdr_resolve_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        hdr_resolve_initialized ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
                                : VK_PIPELINE_STAGE_2_NONE,
        hdr_resolve_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    hdr_resolve_initialized = true;

    if (need_refraction && use_msaa) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT,
            hdr_refract_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            hdr_refract_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            hdr_refract_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        hdr_refract_initialized = true;
    }

    const VkBuffer vb = rhi->get_vk_buffer(vertex_buffer);
    const VkBuffer ib = rhi->get_vk_buffer(index_buffer);
    const VkBuffer wvb = rhi->get_vk_buffer(water_vertex_buffer);
    const VkBuffer wib = rhi->get_vk_buffer(water_index_buffer);
    const VkBuffer pvb = rhi->get_vk_buffer(prop_vertex_buffer);
    const VkBuffer pib = rhi->get_vk_buffer(prop_index_buffer);
    const VkBuffer svb = rhi->get_vk_buffer(skinned_vertex_buffer);
    const VkBuffer sib = rhi->get_vk_buffer(skinned_index_buffer);
    const bool has_any_prop_geo =
        (pvb != VK_NULL_HANDLE && pib != VK_NULL_HANDLE) || (svb != VK_NULL_HANDLE && sib != VK_NULL_HANDLE);

    glm::vec3 sky_ref = sky_cam_pos;
    if (!has_scene || !cull_scene.skybox_3d.has_value()) {
        sky_ref = camera.origin;
    }
    const glm::vec3 cam_right = -basis.left;
    const glm::vec3 cam_up = basis.up;

    auto set_viewport_sized = [&](uint32_t w, uint32_t h, float minDepth, float maxDepth) {
        VkViewport vp{};
        vp.x = 0.0f;
        vp.y = static_cast<float>(h);
        vp.width = static_cast<float>(w);
        vp.height = -static_cast<float>(h);
        vp.minDepth = minDepth;
        vp.maxDepth = maxDepth;
        vkCmdSetViewport(cmd, 0, 1, &vp);
    };

    auto set_depth_range_viewport = [&](float minDepth, float maxDepth) {
        set_viewport_sized(rw, rh, minDepth, maxDepth);
    };

    auto draw_sky2d_with = [&](const glm::mat4& vp_mat, uint32_t w, uint32_t h, VkPipeline pipe) {
        if (!has_scene || pipe == VK_NULL_HANDLE) return;
        set_viewport_sized(w, h, 0.0f, 1.0f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        pipe_binds += 1u;
        for (uint32_t face = 0; face < 6u; ++face) {
            if (!sky_face_present[face]) continue;
            SkyPushConstants spc{};
            spc.view_proj = vp_mat;
            spc.face_tex_index = sky_face_bindless[face];
            spc.face_index = face;
            spc.hdr_mode = sky_face_hdr_mode[face];
            spc.v_scale = sky_face_v_scale[face];
            vkCmdPushConstants(cmd, layout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(spc), &spc);
            push_bytes += static_cast<uint32_t>(sizeof(spc));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            draw_calls += 1u;
        }
    };

    const VkQueryPool statistics = gpu_query ? gpu_query->statistics : VK_NULL_HANDLE;
    if (statistics) {
        vkCmdResetQueryPool(cmd, statistics, 0, FrameGpuQuery::k_statistics_count);
        vkCmdBeginQuery(cmd, statistics, 0, 0);
    }
    if (monitor_color_tex.is_valid() && monitor_depth_tex.is_valid() && !monitor_cameras.empty()) {
        const auto& feed = monitor_cameras.front();
        const auto color = rhi->get_vk_texture(monitor_color_tex);
        const auto depth = rhi->get_vk_texture(monitor_depth_tex);
        const auto feed_basis = math::qangle_to_basis(feed.angles);
        const auto feed_view = glm::lookAtRH(feed.origin, feed.origin + feed_basis.forward, feed_basis.up);
        const auto feed_projection = math::make_perspective_vulkan_zo(feed.fov, 1.0f, 4.0f, 16384.0f);
        const auto feed_vp = feed_projection * feed_view;
        const auto frustum = scene::FrustumPlanes::from_view_proj_vulkan_zo(feed_vp);
        auto update_feed_globals = [&](const FrameGlobalsGpu& globals) {
            VkBufferMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit |
                                   VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.buffer = fg_buf;
            barrier.size = sizeof(globals);
            VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdUpdateBuffer(cmd, fg_buf, 0, sizeof(globals), &globals);
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | rt_stage_bit;
            barrier.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
            vkCmdPipelineBarrier2(cmd, &dependency);
        };
        FrameGlobalsGpu feed_globals = fg;
        feed_globals.cam_pos_and_time = glm::vec4(feed.origin, frame_time);
        feed_globals.cam_forward_and_dt = glm::vec4(feed_basis.forward, frame_dt);
        feed_globals.viewport_and_sky_scale.x = static_cast<float>(feed.resolution);
        feed_globals.viewport_and_sky_scale.y = static_cast<float>(feed.resolution);
        // The monitor shaders evaluate the shared lights directly. Main-view sun cascades
        // cannot be used for the camera's independent view.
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
            const VkBuffer index_buffer = rhi->get_vk_buffer(cluster_indices_buffer);
            const VkDeviceSize offset = static_cast<VkDeviceSize>(k_cluster_index_pool_capacity) * sizeof(uint32_t);
            const VkDeviceSize size = static_cast<VkDeviceSize>(feed_light_count) * sizeof(uint32_t);
            VkBufferMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.buffer = index_buffer;
            barrier.offset = offset;
            barrier.size = size;
            VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dependency.bufferMemoryBarrierCount = 1;
            dependency.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdUpdateBuffer(cmd, index_buffer, offset, size, feed_light_indices.data());
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            vkCmdPipelineBarrier2(cmd, &dependency);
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
            // The feed cannot sample itself or the main view's refraction target while rendering.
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
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT,
            monitor_color_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            monitor_color_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            monitor_color_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            monitor_depth_initialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            monitor_depth_initialized
                ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                : VK_PIPELINE_STAGE_2_NONE,
            monitor_depth_initialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        monitor_color_initialized = true;
        monitor_depth_initialized = true;
        VkRenderingAttachmentInfo ca{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        ca.imageView = color.view;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkRenderingAttachmentInfo da{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        da.imageView = depth.view;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        da.clearValue.depthStencil = { 1.0f, 0u };
        VkRenderingInfo info{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        info.renderArea = { { 0, 0 }, { feed.resolution, feed.resolution } };
        info.layerCount = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &ca;
        info.pDepthAttachment = &da;
        vkCmdBeginRendering(cmd, &info);
        const VkRect2D scissor{ { 0, 0 }, { feed.resolution, feed.resolution } };
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        set_viewport_sized(feed.resolution, feed.resolution, 0.0f, 1.0f);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
            vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);
            draw_batch_list(cmd, feed_world, feed_vp, feed.origin, scene::RenderPassKind::Opaque, camera, draw_calls,
                            pipe_binds, push_bytes, WorldPass::Monitor);
        }
        draw_prop_batch_list(cmd, feed_props, pvb, pib, svb, sib, feed_vp, feed.origin, scene::RenderPassKind::Opaque,
                             camera, draw_calls, pipe_binds, push_bytes, false, PropLighting::Full, true);
        draw_translucent_interleaved(cmd, feed_world_translucent, feed_props_translucent, vb, ib, pvb, pib, svb, sib,
                                     feed.origin, feed_vp, camera, draw_calls, pipe_binds, push_bytes, true);
        vkCmdEndRendering(cmd);
        update_feed_globals(fg);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, color.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    // Phase 2: 1x planar reflection pass (before Pass A, clipped above dominantPlaneZ)
    if (has_planar_refl) {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_color.image, VK_IMAGE_ASPECT_COLOR_BIT,
            refl_color_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            refl_color_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            refl_color_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        refl_color_initialized = true;

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
            refl_depth_initialized ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            refl_depth_initialized ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        refl_depth_initialized = true;

        VkRenderingAttachmentInfo r_color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        r_color_att.imageView = refl_color.view;
        r_color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        r_color_att.loadOp =
            (has_scene && sky_is_complete) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_CLEAR;
        r_color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        r_color_att.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        VkRenderingAttachmentInfo r_depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        r_depth_att.imageView = refl_depth.view;
        r_depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        r_depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        r_depth_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        r_depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo r_ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        r_ri.renderArea = { { 0, 0 }, { refl_width, refl_height } };
        r_ri.layerCount = 1;
        r_ri.colorAttachmentCount = 1;
        r_ri.pColorAttachments = &r_color_att;
        r_ri.pDepthAttachment = &r_depth_att;

        vkCmdBeginRendering(cmd, &r_ri);
        VkRect2D r_sc{ { 0, 0 }, { refl_width, refl_height } };
        // Only upward rays from the mirrored eye can reach water within the shader's +/-2 unit band.
        // In the unmirrored view these are downward rays. Bound the horizon across both screen edges,
        // accounting for roll, and keep the full target for rotor wash or a near-plane crossing.
        if (camera.origin.z - dominant_plane_z > 2.1f && fg.rotor_wash_params.x <= 0.0f) {
            const float up_z = world_view[2][1] / world_proj[1][1];
            const float min_z = -world_view[2][2] - std::abs(world_view[2][0] / world_proj[0][0]);
            if (up_z > 0.001f) {
                // water.hlsl clamps the vertical wave offset to 0.038 UV. Leave room for bilinear filtering.
                const float top = 0.5f * (1.0f + min_z / up_z) - 0.04f;
                const float height = static_cast<float>(refl_height);
                const auto skip = static_cast<int32_t>(std::clamp(top * height - 2.0f, 0.0f, height - 1.0f));
                r_sc.offset.y = skip;
                r_sc.extent.height -= static_cast<uint32_t>(skip);
            }
        }
        vkCmdSetScissor(cmd, 0, 1, &r_sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

        set_viewport_sized(refl_width, refl_height, 0.0f, world_max_depth);
        if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
            (!refl_world_opaque.empty() || !refl_world_alpha_test.empty())) {
            const VkDeviceSize vb_offset = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
            vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);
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
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!refl_sky3d_opaque.empty() || !refl_sky3d_alpha_test.empty())) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);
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

        draw_sky2d_with(refl_sky2d_view_proj, refl_width, refl_height, vk_refl_skybox_pipe);
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, refl_color.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (statistics) vkCmdEndQuery(cmd, statistics, 0);
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 3u);
    }

    const VkPipeline godray_pipe = use_msaa ? vk_godray_screen_pipe : vk_godray_screen_1x_pipe;
    const bool run_screen_godrays =
        has_scene && gfx.volumetric_quality == VolumetricQuality::ScreenSpace && fg.screen_godray_params.z > 0.5f &&
        fg.screen_godray_params.w > 1e-4f &&
        (use_msaa ? rhi->supports_sampled_depth(active_samples) : depth_1x_bindless != 0u) && godray_tex.is_valid() &&
        godray_pipe != VK_NULL_HANDLE && vk_godray_composite_pipe != VK_NULL_HANDLE;
    const bool need_post_depth =
        run_screen_godrays || (has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel);
    std::chrono::steady_clock::time_point t_after_pass1{};
    std::chrono::steady_clock::time_point t_after_pass2{};
    {
        // Pass A: Opaque + AlphaTest + 3D Skybox + 2D Skybox.
        // When MSAA is active and water needs refraction, Pass A resolves into hdrRefractTex;
        // when 1x AA is active, Pass A renders directly into hdrResolveTex (and copies to hdrRefractTex if needed).
        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = use_msaa ? hdr_msaa.view : hdr_resolve.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        if (use_msaa) {
            if (!split_translucency) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else if (need_refraction) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_refract.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
        } else {
            color_att.resolveMode = VK_RESOLVE_MODE_NONE;
            color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        }
        color_att.loadOp =
            (has_scene && sky_is_complete) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_att.clearValue.color = { { 0.04f, 0.06f, 0.10f, 1.0f } };

        const bool need_post_depth_store = split_translucency || need_post_depth;
        VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        depth_att.imageView = depth_msaa.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = need_post_depth_store ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth_att.clearValue.depthStencil = { 1.0f, 0u };

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { rw, rh } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;
        ri.pDepthAttachment = &depth_att;

        vkCmdBeginRendering(cmd, &ri);
        VkRect2D sc{ { 0, 0 }, { rw, rh } };
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

        // 1. Main Opaque Props -> World Opaque + AlphaTest -> Alpha-Tested Props (maximizes Early-Z occlusion)
        set_depth_range_viewport(0.0f, world_max_depth);
        const bool simple_prop_lighting = !has_local_shadow_or_cookie && sun_cascade_count == 0u;
        const auto prop_lighting = simple_prop_lighting ? PropLighting::Simple : PropLighting::Full;
        if (statistics) vkCmdBeginQuery(cmd, statistics, 1, 0);
        if (has_scene && has_any_prop_geo && !world_prop_opaque.empty()) {
            draw_prop_batch_list(cmd, world_prop_opaque, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                 scene::RenderPassKind::Opaque, camera, draw_calls, pipe_binds, push_bytes, false,
                                 prop_lighting, false, rt_contact_active);
        }
        if (statistics) {
            vkCmdEndQuery(cmd, statistics, 1);
            vkCmdBeginQuery(cmd, statistics, 2, 0);
        }
        if (has_scene) {
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);
                // Match EvalClusteredWorldDiffuse, including directional lights outside the cluster grid.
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
        if (statistics) {
            vkCmdEndQuery(cmd, statistics, 2);
            vkCmdBeginQuery(cmd, statistics, 3, 0);
        }
        if (has_scene && has_any_prop_geo && !world_prop_alpha_test.empty()) {
            const bool baked_coverage = use_msaa && simple_prop_lighting && !contact_depth && !rt_contact_active &&
                                        !has_non_baked_dir && !debug_clusters && !ddgi_active;
            const auto alpha_lighting = baked_coverage ? PropLighting::BakedCoverage : prop_lighting;
            draw_prop_batch_list(cmd, world_prop_alpha_test, pvb, pib, svb, sib, world_view_proj, camera.origin,
                                 scene::RenderPassKind::AlphaTest, camera, draw_calls, pipe_binds, push_bytes, false,
                                 alpha_lighting, false, rt_contact_active);
        }

        if (statistics) vkCmdEndQuery(cmd, statistics, 3);
        t_after_pass1 = std::chrono::steady_clock::now();
        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 4u);
        }

        // 2. 3D Skybox Opaque + AlphaTest in [0.900, 0.999]
        if (has_sky3d_draws) {
            set_depth_range_viewport(0.900f, 0.999f);
            if (vb != VK_NULL_HANDLE && ib != VK_NULL_HANDLE &&
                (!vis.sky3d_opaque.empty() || !vis.sky3d_alpha_test.empty())) {
                const VkDeviceSize vb_offset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
                vkCmdBindIndexBuffer(cmd, ib, 0, world_index_type);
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
        draw_sky2d_with(sky2d_view_proj, rw, rh, vk_skybox_pipe);

        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 5u);
        }

        if (!split_translucency) {
            // Single-pass path: draw translucent + sprites directly before resolving into hdrResolveTex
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

        if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                                 gpu_query->first_query + 6u);
        }

        vkCmdEndRendering(cmd);
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 7u);
    }

    // Optional Pass B (only when Water or Refract is visible): sample hdrRefractTex, draw water + translucent + sprites, resolve to hdrResolveTex.
    // Pass B (only when Water or Refract is visible):
    //   B1: Render water (back-to-front) with depthMsaa in DEPTH_READ_ONLY_OPTIMAL + STORE_OP_NONE
    //       so water.hlsl reads Texture2DMS<float> directly (zero SAMPLE_ZERO resolve cost).
    //   B2 (only if translucent/sprites follow): Depth-only stamp of water into depthMsaa so
    //       behind-water translucents and sprites remain properly occluded.
    //   B3 (only if translucent/sprites follow): Render translucent/sprites and resolve to hdrResolve.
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
        const VkImage active_color_img = use_msaa ? hdr_msaa.image : hdr_resolve.image;
        const VkImageView active_color_view = use_msaa ? hdr_msaa.view : hdr_resolve.view;

        if (need_refraction) {
            if (use_msaa) {
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_msaa.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            } else {
                // 1x AA path: copy Pass A opaque color from hdr_resolve -> hdr_refract so water can sample safely.
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT,
                    hdr_refract_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    hdr_refract_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
                    hdr_refract_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT);
                hdr_refract_initialized = true;

                VkImageCopy copy_region{};
                copy_region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                copy_region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                copy_region.extent = { rw, rh, 1u };
                vkCmdCopyImage(cmd, hdr_resolve.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, hdr_refract.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_refract.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            }
        } else {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, active_color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        }

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                ((can_sample_depth || need_post_depth) ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : 0) |
                (need_post_depth ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : 0),
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                ((can_sample_depth || need_post_depth) ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0));
        depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

        // Compute conservative screen-space scissor bounds for Pass B1/B2/B3 (tile-aligned to 16x16).
        // When a pass performs an MSAA resolve into hdr_resolve, keep renderArea full-screen so
        // untouched upper-screen pixels are still resolved from Pass A; scissor restricts shading/writes.
        auto compute_pass_b_rect = [&]() -> VkRect2D {
            const VkRect2D full_rect{ { 0, 0 }, { rw, rh } };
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
                    // Vulkan negative-height viewport: +Y clip maps to y=0 (top).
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
            return VkRect2D{ { x0, y0 }, { w, h } };
        };
        const VkRect2D pass_b_sc = compute_pass_b_rect();
        const VkRect2D full_sc{ { 0, 0 }, { rw, rh } };

        // Pass B1: Water surface shading
        if (has_water_draws) {
            const bool b1_resolves = (use_msaa && !has_post_water_draws);
            VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color_att.imageView = active_color_view;
            color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (b1_resolves) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = depth_msaa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = b1_resolves ? full_sc : pass_b_sc;
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color_att;
            ri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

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
            vkCmdEndRendering(cmd);
        }

        if (has_post_water_draws) {
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                    (can_sample_depth ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE),
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    (can_sample_depth ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0),
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
            depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

            // Pass B2: Depth-only water stamp (ensures behind-water translucents/sprites are occluded)
            if (has_water_draws && vk_water_depth_only_pipe != VK_NULL_HANDLE) {
                VkRenderingAttachmentInfo d_stamp{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
                d_stamp.imageView = depth_msaa.view;
                d_stamp.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                d_stamp.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                d_stamp.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo d_ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
                d_ri.renderArea = pass_b_sc;
                d_ri.layerCount = 1;
                d_ri.colorAttachmentCount = 0;
                d_ri.pDepthAttachment = &d_stamp;

                vkCmdBeginRendering(cmd, &d_ri);
                vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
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
                vkCmdEndRendering(cmd);
            }

            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, active_color_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

            // Pass B3: Translucent + sprites + final resolve into hdrResolve
            VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            color_att.imageView = active_color_view;
            color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            if (use_msaa) {
                color_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
                color_att.resolveImageView = hdr_resolve.view;
                color_att.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            } else {
                color_att.resolveMode = VK_RESOLVE_MODE_NONE;
                color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

            VkRenderingAttachmentInfo depth_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
            depth_att.imageView = depth_msaa.view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth_att.storeOp = need_post_depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;

            VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
            ri.renderArea = use_msaa ? full_sc : pass_b_sc;
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &color_att;
            ri.pDepthAttachment = &depth_att;

            vkCmdBeginRendering(cmd, &ri);
            vkCmdSetScissor(cmd, 0, 1, &pass_b_sc);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);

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
            vkCmdEndRendering(cmd);
        }
    }

    t_after_pass2 = std::chrono::steady_clock::now();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 8u);
    }

    ctx.godray_pipe = godray_pipe;
    ctx.run_screen_godrays = run_screen_godrays;
    ctx.t_after_pass1 = t_after_pass1;
    ctx.t_after_pass2 = t_after_pass2;
}

} // namespace slw::renderer
