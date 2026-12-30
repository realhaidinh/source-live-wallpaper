#include "world_renderer_internal.hpp"

namespace slw::renderer {

void WorldRenderer::Impl::record_post_passes(FrameRecordContext& ctx) {
    rhi::ICommandList& cmd = *ctx.cmd;
    const RenderTargetView& target = *ctx.target;
    const float exposure = ctx.exposure;
    const FrameGpuQuery* gpu_query = ctx.gpu_query;
    const AtmosphereParams* atmosphere = ctx.atmosphere;
    const uint32_t rw = ctx.rw;
    const uint32_t rh = ctx.rh;
    const bool use_msaa = ctx.use_msaa;
    const GraphicsConfig& gfx = graphics;
    const bool use_auto_exposure = ctx.use_auto_exposure;
    const bool exposure_reset_now = ctx.exposure_reset_now;
    const bool run_exposure_now = ctx.run_exposure_now;
    const uint32_t cur_froxel_parity = ctx.cur_froxel_parity;
    const rhi::PipelineHandle godray_pipe = ctx.godray_pipe;
    const bool run_screen_godrays = ctx.run_screen_godrays;
    uint32_t& draw_calls = ctx.draw_calls;
    uint32_t& pipe_binds = ctx.pipe_binds;
    uint32_t& push_bytes = ctx.push_bytes;

    constexpr uint32_t k_push_stages =
        rhi::k_shader_stage_vertex | rhi::k_shader_stage_fragment | rhi::k_shader_stage_compute;

    // Transition resolved HDR texture for sampling in exposure compute / tonemap passes
    cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                         rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                         rhi::k_access_color_attachment_write,
                         rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader,
                         rhi::k_access_shader_sampled_read);

    // Optional Pass 2b: Auto-exposure compute pass (env_tonemap_controller, cadenced every 3rd frame)
    if (run_exposure_now) {
        if (exposure_buffer.is_valid()) {
            rhi::BufferBarrier pre_eb{};
            pre_eb.buffer = exposure_buffer;
            pre_eb.src_stage = rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader;
            pre_eb.src_access = rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write;
            pre_eb.dst_stage = rhi::k_stage_compute_shader;
            pre_eb.dst_access = rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&pre_eb, 1u), {} });
        }

        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, exposure_pipe);
        pipe_binds += 1u;
        ExposurePushConstants epc{};
        epc.hdr_texture_index = hdr_resolve_bindless;
        epc.reset = exposure_reset_now ? 1u : 0u;
        epc.key_value = atmosphere->tonemap.key_value;
        exposure_needs_reset = false;
        cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(epc), &epc);
        push_bytes += static_cast<uint32_t>(sizeof(epc));
        cmd.dispatch(1u, 1u, 1u);

        if (exposure_buffer.is_valid()) {
            rhi::BufferBarrier eb{};
            eb.buffer = exposure_buffer;
            eb.src_stage = rhi::k_stage_compute_shader;
            eb.src_access = rhi::k_access_shader_storage_write;
            eb.dst_stage = rhi::k_stage_fragment_shader;
            eb.dst_access = rhi::k_access_shader_storage_read;
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, std::span(&eb, 1u), {} });
        }
    }

    // Pass 2b.1: Transition depth for froxel volumetrics and screen-space godrays
    //            + Single-Pass Exact Conservative 160x90 Froxel Max-Depth Tile Reduction
    const bool run_froxel_vol = has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel &&
                                froxel_scatter_a.is_valid() && froxel_scatter_b.is_valid() &&
                                froxel_integrated_tex.is_valid() && froxel_inject_pipe.is_valid() &&
                                froxel_integrate_pipe.is_valid();

    if ((run_froxel_vol || run_screen_godrays) && depth_msaa_layout != rhi::ImageLayout::DepthReadOnly) {
        const uint64_t src_st = (depth_msaa_layout == rhi::ImageLayout::DepthAttachment)
                                    ? (rhi::k_stage_early_fragment_tests | rhi::k_stage_late_fragment_tests)
                                    : rhi::k_stage_none;
        const uint64_t src_ac = (depth_msaa_layout == rhi::ImageLayout::DepthAttachment)
                                    ? rhi::k_access_depth_stencil_attachment_write
                                    : rhi::k_access_none;
        cmd.transition_image(depth_msaa_tex, rhi::k_image_aspect_depth, depth_msaa_layout,
                             rhi::ImageLayout::DepthReadOnly, src_st, src_ac,
                             rhi::k_stage_compute_shader | rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
        depth_msaa_layout = rhi::ImageLayout::DepthReadOnly;
    }

    const bool write_froxel_max = run_froxel_vol && froxel_max_depth_tex.is_valid();
    const bool write_linear_1x = use_msaa && run_froxel_vol && linear_depth_1x_tex.is_valid();
    bool has_linear_depth_1x_this_frame = false;

    if ((write_froxel_max || write_linear_1x) &&
        (use_msaa ? depth_froxel_max_pipe.is_valid()
                  : (depth_froxel_max_1x_pipe.is_valid() && depth_1x_bindless != 0u))) {
        std::array<rhi::ImageBarrier, 2> pre_d{};
        uint32_t pre_cnt = 0u;
        if (write_froxel_max) {
            pre_d[pre_cnt].texture = froxel_max_depth_tex;
            pre_d[pre_cnt].src_stage =
                froxel_max_depth_initialized ? rhi::k_stage_compute_shader : rhi::k_stage_none;
            pre_d[pre_cnt].src_access =
                froxel_max_depth_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none;
            pre_d[pre_cnt].dst_stage = rhi::k_stage_compute_shader;
            pre_d[pre_cnt].dst_access = rhi::k_access_shader_storage_write;
            pre_d[pre_cnt].old_layout =
                froxel_max_depth_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined;
            pre_d[pre_cnt].new_layout = rhi::ImageLayout::General;
            ++pre_cnt;
        }
        if (write_linear_1x) {
            pre_d[pre_cnt].texture = linear_depth_1x_tex;
            pre_d[pre_cnt].src_stage =
                linear_depth_1x_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none;
            pre_d[pre_cnt].src_access =
                linear_depth_1x_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none;
            pre_d[pre_cnt].dst_stage = rhi::k_stage_compute_shader;
            pre_d[pre_cnt].dst_access = rhi::k_access_shader_storage_write;
            pre_d[pre_cnt].old_layout =
                linear_depth_1x_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined;
            pre_d[pre_cnt].new_layout = rhi::ImageLayout::General;
            ++pre_cnt;
        }
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, std::span(pre_d.data(), pre_cnt) });

        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute,
                          use_msaa ? depth_froxel_max_pipe : depth_froxel_max_1x_pipe);
        pipe_binds += 1u;
        DepthPyramidPushConstants dpc{};
        dpc.src_depth_tex_index = use_msaa ? 0u : depth_1x_bindless;
        dpc.out_froxel_max_depth_slot = 2u;
        dpc.full_width = rw;
        dpc.full_height = rh;
        dpc.out_linear_depth_slot = 1u;
        dpc.flags =
            (write_froxel_max ? k_depth_pyr_write_froxel : 0u) | (write_linear_1x ? k_depth_pyr_write_linear : 0u);
        cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(dpc), &dpc);
        push_bytes += static_cast<uint32_t>(sizeof(dpc));
        cmd.dispatch(k_froxel_x, k_froxel_y, 1u);

        std::array<rhi::ImageBarrier, 2> post_d{};
        uint32_t post_cnt = 0u;
        if (write_froxel_max) {
            post_d[post_cnt].texture = froxel_max_depth_tex;
            post_d[post_cnt].src_stage = rhi::k_stage_compute_shader;
            post_d[post_cnt].src_access = rhi::k_access_shader_storage_write;
            post_d[post_cnt].dst_stage = rhi::k_stage_compute_shader;
            post_d[post_cnt].dst_access = rhi::k_access_shader_sampled_read;
            post_d[post_cnt].old_layout = rhi::ImageLayout::General;
            post_d[post_cnt].new_layout = rhi::ImageLayout::ShaderReadOnly;
            ++post_cnt;
            froxel_max_depth_initialized = true;
        }
        if (write_linear_1x) {
            post_d[post_cnt].texture = linear_depth_1x_tex;
            post_d[post_cnt].src_stage = rhi::k_stage_compute_shader;
            post_d[post_cnt].src_access = rhi::k_access_shader_storage_write;
            post_d[post_cnt].dst_stage = rhi::k_stage_fragment_shader;
            post_d[post_cnt].dst_access = rhi::k_access_shader_sampled_read;
            post_d[post_cnt].old_layout = rhi::ImageLayout::General;
            post_d[post_cnt].new_layout = rhi::ImageLayout::ShaderReadOnly;
            ++post_cnt;
            linear_depth_1x_initialized = true;
            has_linear_depth_1x_this_frame = true;
        }
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, std::span(post_d.data(), post_cnt) });
    }

    // Pass 2b.5: Volumetric Lighting (Froxel 3D Scattering OR Screen-Space Godrays)
    const bool active_froxel_fused = run_froxel_vol && (use_msaa || depth_1x_bindless != 0u);
    if (run_froxel_vol) {
        const rhi::TextureHandle f_cur = (cur_froxel_parity == 0u) ? froxel_scatter_a : froxel_scatter_b;
        const rhi::TextureHandle f_hist = (cur_froxel_parity == 0u) ? froxel_scatter_b : froxel_scatter_a;

        std::array<rhi::ImageBarrier, 3> pre_f{};
        uint32_t pre_f_cnt = 0u;
        pre_f[pre_f_cnt].texture = f_cur;
        pre_f[pre_f_cnt].src_stage = froxel_textures_initialized ? rhi::k_stage_compute_shader : rhi::k_stage_none;
        pre_f[pre_f_cnt].src_access =
            froxel_textures_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none;
        pre_f[pre_f_cnt].dst_stage = rhi::k_stage_compute_shader;
        pre_f[pre_f_cnt].dst_access = rhi::k_access_shader_storage_write;
        pre_f[pre_f_cnt].old_layout =
            froxel_textures_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined;
        pre_f[pre_f_cnt].new_layout = rhi::ImageLayout::General;
        ++pre_f_cnt;

        pre_f[pre_f_cnt] = pre_f[0];
        pre_f[pre_f_cnt].src_stage = froxel_textures_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none;
        pre_f[pre_f_cnt].texture = froxel_integrated_tex;
        ++pre_f_cnt;

        if (!froxel_textures_initialized) {
            pre_f[pre_f_cnt].texture = f_hist;
            pre_f[pre_f_cnt].src_stage = rhi::k_stage_none;
            pre_f[pre_f_cnt].src_access = rhi::k_access_none;
            pre_f[pre_f_cnt].dst_stage = rhi::k_stage_compute_shader;
            pre_f[pre_f_cnt].dst_access = rhi::k_access_shader_sampled_read;
            pre_f[pre_f_cnt].old_layout = rhi::ImageLayout::Undefined;
            pre_f[pre_f_cnt].new_layout = rhi::ImageLayout::ShaderReadOnly;
            ++pre_f_cnt;
        }
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, std::span(pre_f.data(), pre_f_cnt) });

        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, froxel_inject_pipe);
        pipe_binds += 1u;
        cmd.dispatch((k_froxel_x + 7u) / 8u, (k_froxel_y + 3u) / 4u, 1u);

        std::array<rhi::ImageBarrier, 2> post_f{};
        post_f[0].texture = f_cur;
        post_f[0].src_stage = rhi::k_stage_compute_shader;
        post_f[0].src_access = rhi::k_access_shader_storage_write;
        post_f[0].dst_stage = rhi::k_stage_compute_shader;
        post_f[0].dst_access = rhi::k_access_shader_sampled_read;
        post_f[0].old_layout = rhi::ImageLayout::General;
        post_f[0].new_layout = rhi::ImageLayout::ShaderReadOnly;

        post_f[1] = post_f[0];
        post_f[1].dst_stage = rhi::k_stage_fragment_shader;
        post_f[1].texture = froxel_integrated_tex;

        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, post_f });
        froxel_textures_initialized = true;
        froxel_parity ^= 1u;
    } else if (run_screen_godrays) {
        cmd.transition_image(godray_tex, rhi::k_image_aspect_color,
                             godray_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             godray_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                             godray_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);

        rhi::RenderingAttachment gatt{};
        gatt.texture = godray_tex;
        gatt.layout = rhi::ImageLayout::ColorAttachment;
        gatt.load_op = rhi::LoadOp::DontCare;
        gatt.store_op = rhi::StoreOp::Store;

        rhi::RenderingInfo gri{};
        gri.render_area = { 0, 0, godray_width, godray_height };
        gri.color_attachments = std::span(&gatt, 1u);

        cmd.begin_rendering(gri);
        cmd.set_negative_y_viewport_and_scissor(godray_width, godray_height);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, godray_pipe);
        pipe_binds += 1u;
        TonemapPushConstants gpc{};
        gpc.hdr_texture_index = hdr_resolve_bindless;
        gpc.depth_tex_index = use_msaa ? 0u : depth_1x_bindless;
        cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(gpc), &gpc);
        push_bytes += static_cast<uint32_t>(sizeof(gpc));
        cmd.draw(3u, 1u, 0u, 0u);
        draw_calls += 1u;
        cmd.end_rendering();

        cmd.transition_image(godray_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);
        godray_initialized = true;

        cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ShaderReadOnly,
                             rhi::ImageLayout::ColorAttachment,
                             rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader,
                             rhi::k_access_shader_sampled_read, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_read | rhi::k_access_color_attachment_write);

        rhi::RenderingAttachment catt{};
        catt.texture = hdr_resolve_tex;
        catt.layout = rhi::ImageLayout::ColorAttachment;
        catt.load_op = rhi::LoadOp::Load;
        catt.store_op = rhi::StoreOp::Store;

        rhi::RenderingInfo cri{};
        cri.render_area = { 0, 0, rw, rh };
        cri.color_attachments = std::span(&catt, 1u);

        cmd.begin_rendering(cri);
        cmd.set_negative_y_viewport_and_scissor(rw, rh);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, godray_composite_pipe);
        pipe_binds += 1u;
        BloomPushConstants bpc{};
        bpc.src_texture_index = godray_bindless;
        bpc.inv_src_size = { 1.0f / static_cast<float>(godray_width), 1.0f / static_cast<float>(godray_height) };
        bpc.knee = 1.0f;
        bpc.filter_radius = 1.0f;
        cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(bpc), &bpc);
        push_bytes += static_cast<uint32_t>(sizeof(bpc));
        cmd.draw(3u, 1u, 0u, 0u);
        draw_calls += 1u;
        cmd.end_rendering();

        cmd.transition_image(hdr_resolve_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write,
                             rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader,
                             rhi::k_access_shader_sampled_read);
    }

    // Pass 2c: 5-Level Compute HDR Bloom Pyramid (zero graphics render passes)
    const float raw_bloom_scale = (map_override && map_override->bloom_scale.has_value())
                                      ? *map_override->bloom_scale
                                      : (atmosphere ? std::max(0.0f, atmosphere->tonemap.bloom_scale) : 1.0f);
    const bool bloom_has_spd = bloom_spd_cs_pipe.is_valid();
    const bool bloom_has_legacy = (bloom_prefilter_cs_pipe.is_valid() && bloom_downsample_cs_pipe.is_valid());
    const bool use_bloom = has_scene && gfx.enable_bloom && raw_bloom_scale > 1e-3f &&
                           (bloom_has_spd || bloom_has_legacy) && bloom_upsample_cs_pipe.is_valid() &&
                           bloom_tex[0].is_valid();
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 9u);
    }
    if (use_bloom) {
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);

        std::array<rhi::ImageBarrier, k_bloom_mip_count> init_bars{};
        for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
            init_bars[i].texture = bloom_tex[i];
            init_bars[i].src_stage =
                bloom_initialized ? (rhi::k_stage_fragment_shader | rhi::k_stage_compute_shader) : rhi::k_stage_none;
            init_bars[i].src_access = bloom_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none;
            init_bars[i].dst_stage = rhi::k_stage_compute_shader;
            init_bars[i].dst_access = rhi::k_access_shader_storage_write;
            init_bars[i].old_layout = rhi::ImageLayout::Undefined;
            init_bars[i].new_layout = rhi::ImageLayout::General;
        }
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, init_bars });

        auto to_sampled = [&](uint32_t mip, uint64_t dst_stage) {
            cmd.transition_image(bloom_tex[mip], rhi::k_image_aspect_color, rhi::ImageLayout::General,
                                 rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_compute_shader,
                                 rhi::k_access_shader_storage_write, dst_stage, rhi::k_access_shader_sampled_read);
        };

        const bool used_spd = bloom_spd_cs_pipe.is_valid();
        if (used_spd) {
            cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, bloom_spd_cs_pipe);
            pipe_binds += 1u;
            BloomPushConstants bpc{};
            bpc.src_texture_index = hdr_resolve_bindless;
            bpc.exposure = exposure;
            bpc.mode = use_auto_exposure ? 2u : 0u;
            bpc.threshold = 0.85f;
            bpc.inv_src_size = { 1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh) };
            bpc.knee = 0.45f;
            bpc.filter_radius = 1.0f;
            bpc.dst_width = bloom_width[0];
            bpc.dst_height = bloom_height[0];
            cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            cmd.dispatch((bpc.dst_width + 15u) / 16u, (bpc.dst_height + 15u) / 16u, 1u);

            std::array<rhi::ImageBarrier, k_bloom_mip_count> post_spd{};
            for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
                post_spd[i].texture = bloom_tex[i];
                post_spd[i].src_stage = rhi::k_stage_compute_shader;
                post_spd[i].src_access = rhi::k_access_shader_storage_write;
                post_spd[i].dst_stage = rhi::k_stage_compute_shader;
                if (i == k_bloom_mip_count - 1u) {
                    post_spd[i].dst_access = rhi::k_access_shader_sampled_read;
                    post_spd[i].old_layout = rhi::ImageLayout::General;
                    post_spd[i].new_layout = rhi::ImageLayout::ShaderReadOnly;
                } else {
                    post_spd[i].dst_access = rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write;
                    post_spd[i].old_layout = rhi::ImageLayout::General;
                    post_spd[i].new_layout = rhi::ImageLayout::General;
                }
            }
            cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, post_spd });
        } else {
            cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, bloom_prefilter_cs_pipe);
            pipe_binds += 1u;
            {
                BloomPushConstants bpc{};
                bpc.src_texture_index = hdr_resolve_bindless;
                bpc.exposure = exposure;
                bpc.mode = use_auto_exposure ? 2u : 0u;
                bpc.threshold = 0.85f;
                bpc.inv_src_size = { 1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh) };
                bpc.knee = 0.45f;
                bpc.filter_radius = 1.0f;
                bpc.dst_rw_slot = 0u;
                bpc.dst_width = bloom_width[0];
                bpc.dst_height = bloom_height[0];
                cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                cmd.dispatch((bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            }
            to_sampled(0u, rhi::k_stage_compute_shader);

            cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, bloom_downsample_cs_pipe);
            pipe_binds += 1u;
            for (uint32_t i = 1u; i < k_bloom_mip_count; ++i) {
                BloomPushConstants bpc{};
                bpc.src_texture_index = bloom_bindless[i - 1u];
                bpc.inv_src_size = { 1.0f / static_cast<float>(bloom_width[i - 1u]),
                                     1.0f / static_cast<float>(bloom_height[i - 1u]) };
                bpc.dst_rw_slot = i;
                bpc.dst_width = bloom_width[i];
                bpc.dst_height = bloom_height[i];
                cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                cmd.dispatch((bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
                to_sampled(i, rhi::k_stage_compute_shader);
            }
        }

        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, bloom_upsample_cs_pipe);
        pipe_binds += 1u;
        for (int i = static_cast<int>(k_bloom_mip_count) - 2; i >= 0; --i) {
            const uint32_t dst_mip = static_cast<uint32_t>(i);
            const uint32_t src_mip = dst_mip + 1u;
            if (!used_spd) {
                cmd.transition_image(bloom_tex[dst_mip], rhi::k_image_aspect_color, rhi::ImageLayout::ShaderReadOnly,
                                     rhi::ImageLayout::General, rhi::k_stage_compute_shader,
                                     rhi::k_access_shader_sampled_read, rhi::k_stage_compute_shader,
                                     rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write);
            }

            BloomPushConstants bpc{};
            bpc.src_texture_index = bloom_bindless[src_mip];
            bpc.inv_src_size = { 1.0f / static_cast<float>(bloom_width[src_mip]),
                                 1.0f / static_cast<float>(bloom_height[src_mip]) };
            bpc.knee = 0.72f;
            bpc.filter_radius = 1.25f;
            bpc.dst_rw_slot = dst_mip;
            bpc.dst_width = bloom_width[dst_mip];
            bpc.dst_height = bloom_height[dst_mip];
            cmd.push_constants(rhi::PipelineBindPoint::Compute, k_push_stages, 0u, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            cmd.dispatch((bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            to_sampled(dst_mip, (dst_mip == 0u) ? rhi::k_stage_fragment_shader : rhi::k_stage_compute_shader);
        }
        bloom_initialized = true;
    }
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 10u);
    }

    // Pass 3: Source Neutral-Toe Tonemap + Bloom -> Swapchain (or Post-AA target)
    const float bloom_strength = use_bloom ? (0.30f * std::min(raw_bloom_scale, 3.0f)) : 0.0f;
    const bool use_post_aa = (gfx.anti_aliasing == AntiAliasingMode::EdgeAa) && post_aa_pipe.is_valid() &&
                             post_aa_tex.is_valid() && post_aa_width == target.width && post_aa_height == target.height;
    if (use_post_aa) {
        cmd.transition_image(post_aa_tex, rhi::k_image_aspect_color,
                             post_aa_initialized ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined,
                             rhi::ImageLayout::ColorAttachment,
                             post_aa_initialized ? rhi::k_stage_fragment_shader : rhi::k_stage_none,
                             post_aa_initialized ? rhi::k_access_shader_sampled_read : rhi::k_access_none,
                             rhi::k_stage_color_attachment_output, rhi::k_access_color_attachment_write);
        post_aa_initialized = true;

        rhi::RenderingAttachment color_att{};
        color_att.texture = post_aa_tex;
        color_att.layout = rhi::ImageLayout::ColorAttachment;
        color_att.load_op = rhi::LoadOp::DontCare;
        color_att.store_op = rhi::StoreOp::Store;

        rhi::RenderingInfo ri{};
        ri.render_area = { 0, 0, target.width, target.height };
        ri.color_attachments = std::span(&color_att, 1u);

        cmd.begin_rendering(ri);
        cmd.set_negative_y_viewport_and_scissor(target.width, target.height);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, use_msaa ? tonemap_pipe : tonemap_1x_pipe);
        pipe_binds += 1u;

        const bool ss_x = (rw > target.width);
        const bool ss_y = (rh > target.height);
        TonemapPushConstants tpc{};
        tpc.hdr_texture_index = hdr_resolve_bindless;
        tpc.exposure = exposure;
        tpc.mode = !has_scene ? 1u : (use_auto_exposure ? 2u : 0u);
        tpc.flags = ((ss_x || ss_y) ? k_tonemap_flag_supersample : 0u) | k_tonemap_flag_write_luma |
                    (use_bloom ? k_tonemap_flag_bloom : 0u) | (active_froxel_fused ? k_tonemap_flag_froxel_vol : 0u) |
                    (has_linear_depth_1x_this_frame ? k_tonemap_flag_linear_depth : 0u);
        tpc.inv_src_size = { ss_x ? (1.0f / static_cast<float>(rw)) : 0.0f,
                             ss_y ? (1.0f / static_cast<float>(rh)) : 0.0f };
        tpc.bloom_texture_index = use_bloom ? bloom_bindless[0] : 0u;
        tpc.bloom_strength = bloom_strength;
        tpc.lut_texture_index = lut_bindless;
        tpc.lut_size = lut_size;
        tpc.lut_strength = gfx.lut_strength;
        tpc.vignette_strength = gfx.vignette_strength;
        tpc.depth_tex_index =
            has_linear_depth_1x_this_frame ? linear_depth_1x_bindless : (use_msaa ? 0u : depth_1x_bindless);
        cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        cmd.draw(3u, 1u, 0u, 0u);
        draw_calls += 1u;
        cmd.end_rendering();

        cmd.transition_image(post_aa_tex, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                             rhi::ImageLayout::ShaderReadOnly, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write, rhi::k_stage_fragment_shader,
                             rhi::k_access_shader_sampled_read);

        cmd.transition_image(target.texture, rhi::k_image_aspect_color, target.initial_layout,
                             rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                             rhi::k_access_none, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write);

        color_att.texture = target.texture;
        cmd.begin_rendering(ri);
        cmd.set_negative_y_viewport_and_scissor(target.width, target.height);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, post_aa_pipe);
        pipe_binds += 1u;

        TonemapPushConstants apc{};
        apc.hdr_texture_index = post_aa_bindless;
        apc.inv_src_size = { 1.0f / static_cast<float>(target.width), 1.0f / static_cast<float>(target.height) };
        cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(apc), &apc);
        push_bytes += static_cast<uint32_t>(sizeof(apc));
        cmd.draw(3u, 1u, 0u, 0u);
        draw_calls += 1u;
        cmd.end_rendering();
    } else {
        cmd.transition_image(target.texture, rhi::k_image_aspect_color, target.initial_layout,
                             rhi::ImageLayout::ColorAttachment, rhi::k_stage_color_attachment_output,
                             rhi::k_access_none, rhi::k_stage_color_attachment_output,
                             rhi::k_access_color_attachment_write);

        rhi::RenderingAttachment color_att{};
        color_att.texture = target.texture;
        color_att.layout = rhi::ImageLayout::ColorAttachment;
        color_att.load_op = rhi::LoadOp::DontCare;
        color_att.store_op = rhi::StoreOp::Store;

        rhi::RenderingInfo ri{};
        ri.render_area = { 0, 0, target.width, target.height };
        ri.color_attachments = std::span(&color_att, 1u);

        cmd.begin_rendering(ri);
        cmd.set_negative_y_viewport_and_scissor(target.width, target.height);
        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Graphics);
        cmd.bind_pipeline(rhi::PipelineBindPoint::Graphics, use_msaa ? tonemap_pipe : tonemap_1x_pipe);
        pipe_binds += 1u;

        const bool ss_x = (rw > target.width);
        const bool ss_y = (rh > target.height);
        TonemapPushConstants tpc{};
        tpc.hdr_texture_index = hdr_resolve_bindless;
        tpc.exposure = exposure;
        tpc.mode = !has_scene ? 1u : (use_auto_exposure ? 2u : 0u);
        tpc.flags = ((ss_x || ss_y) ? k_tonemap_flag_supersample : 0u) | (use_bloom ? k_tonemap_flag_bloom : 0u) |
                    (active_froxel_fused ? k_tonemap_flag_froxel_vol : 0u) |
                    (has_linear_depth_1x_this_frame ? k_tonemap_flag_linear_depth : 0u);
        tpc.inv_src_size = { ss_x ? (1.0f / static_cast<float>(rw)) : 0.0f,
                             ss_y ? (1.0f / static_cast<float>(rh)) : 0.0f };
        tpc.bloom_texture_index = use_bloom ? bloom_bindless[0] : 0u;
        tpc.bloom_strength = bloom_strength;
        tpc.lut_texture_index = lut_bindless;
        tpc.lut_size = lut_size;
        tpc.lut_strength = gfx.lut_strength;
        tpc.vignette_strength = gfx.vignette_strength;
        tpc.depth_tex_index =
            has_linear_depth_1x_this_frame ? linear_depth_1x_bindless : (use_msaa ? 0u : depth_1x_bindless);
        cmd.push_constants(rhi::PipelineBindPoint::Graphics, k_push_stages, 0u, sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        cmd.draw(3u, 1u, 0u, 0u);
        draw_calls += 1u;

        cmd.end_rendering();
    }
    if (gpu_query && gpu_query->pool.is_valid()) {
        cmd.write_timestamp(rhi::k_stage_bottom_of_pipe, gpu_query->pool, gpu_query->first_query + 11u);
    }
    const auto t_after_pass3 = std::chrono::steady_clock::now();

    cmd.transition_image(target.texture, rhi::k_image_aspect_color, rhi::ImageLayout::ColorAttachment,
                         target.final_layout, rhi::k_stage_color_attachment_output,
                         rhi::k_access_color_attachment_write, rhi::k_stage_none, rhi::k_access_none);

    ctx.t_after_pass3 = t_after_pass3;
}

} // namespace slw::renderer
