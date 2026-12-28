#include "world_renderer_internal.hpp"

namespace slw::renderer {

void WorldRenderer::Impl::record_post_passes(FrameRecordContext& ctx) {
    VkCommandBuffer cmd = ctx.cmd;
    const RenderTargetView& target = *ctx.target;
    const float exposure = ctx.exposure;
    const FrameGpuQuery* gpu_query = ctx.gpu_query;
    const AtmosphereParams* atmosphere = ctx.atmosphere;
    const uint32_t rw = ctx.rw;
    const uint32_t rh = ctx.rh;
    const bool use_msaa = ctx.use_msaa;
    const GraphicsConfig& gfx = graphics;
    const auto& hdr_resolve = ctx.hdr_resolve;
    const auto& depth_msaa = ctx.depth_msaa;
    const bool use_auto_exposure = ctx.use_auto_exposure;
    const bool exposure_reset_now = ctx.exposure_reset_now;
    const bool run_exposure_now = ctx.run_exposure_now;
    const uint32_t cur_froxel_parity = ctx.cur_froxel_parity;
    const VkDescriptorSet bindless_set = ctx.bindless_set;
    const VkPipelineLayout layout = ctx.layout;
    const VkPipeline godray_pipe = ctx.godray_pipe;
    const bool run_screen_godrays = ctx.run_screen_godrays;
    uint32_t& draw_calls = ctx.draw_calls;
    uint32_t& pipe_binds = ctx.pipe_binds;
    uint32_t& push_bytes = ctx.push_bytes;

    // Transition resolved HDR texture for sampling in exposure compute / tonemap passes
    rhi::vk::VkDeviceContext::cmd_transition_image(
        cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Optional Pass 2b: Auto-exposure compute pass (env_tonemap_controller, cadenced every 3rd frame)
    if (run_exposure_now) {
        const VkBuffer exp_buf = rhi->get_vk_buffer(exposure_buffer);
        if (exp_buf != VK_NULL_HANDLE) {
            // Cross-frame WAR/WAW guard: previous in-flight frame's compute write and tonemap read must finish.
            VkBufferMemoryBarrier2 pre_eb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            pre_eb.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_eb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_eb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_eb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_eb.buffer = exp_buf;
            pre_eb.offset = 0;
            pre_eb.size = VK_WHOLE_SIZE;
            VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            pre_dep.bufferMemoryBarrierCount = 1;
            pre_dep.pBufferMemoryBarriers = &pre_eb;
            vkCmdPipelineBarrier2(cmd, &pre_dep);
        }

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_exposure_pipe);
        pipe_binds += 1u;
        ExposurePushConstants epc{};
        epc.hdr_texture_index = hdr_resolve_bindless;
        epc.reset = exposure_reset_now ? 1u : 0u;
        epc.key_value = atmosphere->tonemap.key_value;
        exposure_needs_reset = false;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(epc), &epc);
        push_bytes += static_cast<uint32_t>(sizeof(epc));
        vkCmdDispatch(cmd, 1, 1, 1);

        if (exp_buf != VK_NULL_HANDLE) {
            VkBufferMemoryBarrier2 eb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            eb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            eb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            eb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            eb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            eb.buffer = exp_buf;
            eb.offset = 0;
            eb.size = VK_WHOLE_SIZE;
            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers = &eb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    // -----------------------------------------------------------------------
    // -----------------------------------------------------------------------
    // Pass 2b.1: Transition depth for froxel volumetrics and screen-space godrays
    //            + Single-Pass Exact Conservative 160x90 Froxel Max-Depth Tile Reduction
    // -----------------------------------------------------------------------
    const bool run_froxel_vol = has_scene && gfx.volumetric_quality == VolumetricQuality::Froxel &&
                                froxel_scatter_a.is_valid() && froxel_scatter_b.is_valid() &&
                                froxel_integrated_tex.is_valid() && vk_froxel_inject_pipe != VK_NULL_HANDLE &&
                                vk_froxel_integrate_pipe != VK_NULL_HANDLE;

    if ((run_froxel_vol || run_screen_godrays) && depth_msaa_layout != VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL) {
        const VkPipelineStageFlags2 src_st =
            (depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                ? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
                : VK_PIPELINE_STAGE_2_NONE;
        const VkAccessFlags2 src_ac = (depth_msaa_layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
                                          ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                                          : 0;
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, depth_msaa.image, VK_IMAGE_ASPECT_DEPTH_BIT, depth_msaa_layout,
            VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, src_st, src_ac,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        depth_msaa_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    }

    const bool write_froxel_max = run_froxel_vol && froxel_max_depth_tex.is_valid();
    const bool write_linear_1x = use_msaa && run_froxel_vol && linear_depth_1x_tex.is_valid();
    bool has_linear_depth_1x_this_frame = false;

    if ((write_froxel_max || write_linear_1x) &&
        (use_msaa ? (vk_depth_froxel_max_pipe != VK_NULL_HANDLE)
                  : (vk_depth_froxel_max_1x_pipe != VK_NULL_HANDLE && depth_1x_bindless != 0u))) {
        VkImageMemoryBarrier2 pre_d[2]{};
        uint32_t pre_cnt = 0u;
        if (write_froxel_max) {
            const auto fmd = rhi->get_vk_texture(froxel_max_depth_tex);
            pre_d[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_d[pre_cnt].srcStageMask =
                froxel_max_depth_initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
            pre_d[pre_cnt].srcAccessMask = froxel_max_depth_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            pre_d[pre_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_d[pre_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_d[pre_cnt].oldLayout =
                froxel_max_depth_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            pre_d[pre_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            pre_d[pre_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].image = fmd.image;
            pre_d[pre_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_cnt;
        }
        if (write_linear_1x) {
            // Only fragment shaders (tonemap.hlsl) sample linear_depth_1x_tex today; add COMPUTE_SHADER_BIT if reused in compute.
            const auto ld = rhi->get_vk_texture(linear_depth_1x_tex);
            pre_d[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_d[pre_cnt].srcStageMask =
                linear_depth_1x_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
            pre_d[pre_cnt].srcAccessMask = linear_depth_1x_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            pre_d[pre_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_d[pre_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            pre_d[pre_cnt].oldLayout =
                linear_depth_1x_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
            pre_d[pre_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            pre_d[pre_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_d[pre_cnt].image = ld.image;
            pre_d[pre_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_cnt;
        }
        VkDependencyInfo pre_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        pre_dep.imageMemoryBarrierCount = pre_cnt;
        pre_dep.pImageMemoryBarriers = pre_d;
        vkCmdPipelineBarrier2(cmd, &pre_dep);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_msaa ? vk_depth_froxel_max_pipe : vk_depth_froxel_max_1x_pipe);
        pipe_binds += 1u;
        DepthPyramidPushConstants dpc{};
        dpc.src_depth_tex_index = use_msaa ? 0u : depth_1x_bindless;
        dpc.out_froxel_max_depth_slot = 2u;
        dpc.full_width = rw;
        dpc.full_height = rh;
        dpc.out_linear_depth_slot = 1u;
        dpc.flags =
            (write_froxel_max ? k_depth_pyr_write_froxel : 0u) | (write_linear_1x ? k_depth_pyr_write_linear : 0u);
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(dpc), &dpc);
        push_bytes += static_cast<uint32_t>(sizeof(dpc));
        vkCmdDispatch(cmd, k_froxel_x, k_froxel_y, 1u);

        VkImageMemoryBarrier2 post_d[2]{};
        uint32_t post_cnt = 0u;
        if (write_froxel_max) {
            const auto fmd = rhi->get_vk_texture(froxel_max_depth_tex);
            post_d[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post_d[post_cnt].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_d[post_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            post_d[post_cnt].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            post_d[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post_d[post_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].image = fmd.image;
            post_d[post_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++post_cnt;
            froxel_max_depth_initialized = true;
        }
        if (write_linear_1x) {
            // Only fragment shaders (tonemap.hlsl) sample linear_depth_1x_tex today; add COMPUTE_SHADER_BIT if reused in compute.
            const auto ld = rhi->get_vk_texture(linear_depth_1x_tex);
            post_d[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            post_d[post_cnt].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            post_d[post_cnt].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            post_d[post_cnt].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            post_d[post_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            post_d[post_cnt].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            post_d[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post_d[post_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post_d[post_cnt].image = ld.image;
            post_d[post_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++post_cnt;
            linear_depth_1x_initialized = true;
            has_linear_depth_1x_this_frame = true;
        }
        VkDependencyInfo post_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        post_dep.imageMemoryBarrierCount = post_cnt;
        post_dep.pImageMemoryBarriers = post_d;
        vkCmdPipelineBarrier2(cmd, &post_dep);
    }

    // -----------------------------------------------------------------------
    // Pass 2b.5: Volumetric Lighting (Froxel 3D Scattering OR Screen-Space Godrays)
    // -----------------------------------------------------------------------
    const bool active_froxel_fused = run_froxel_vol && (use_msaa || depth_1x_bindless != 0u);
    if (run_froxel_vol) {
        const auto f_scat_a = rhi->get_vk_texture(froxel_scatter_a);
        const auto f_scat_b = rhi->get_vk_texture(froxel_scatter_b);
        const auto f_int = rhi->get_vk_texture(froxel_integrated_tex);
        const auto& f_cur = (cur_froxel_parity == 0u) ? f_scat_a : f_scat_b;
        const auto& f_hist = (cur_froxel_parity == 0u) ? f_scat_b : f_scat_a;

        // 1. Fused single-pass froxel injection + temporal reprojection + exact Beer-Lambert integration.
        //    Transition active scatter + integrated -> GENERAL in one batched barrier.
        VkImageMemoryBarrier2 pre_f[3]{};
        uint32_t pre_f_cnt = 0u;
        pre_f[pre_f_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre_f[pre_f_cnt].srcStageMask =
            froxel_textures_initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        pre_f[pre_f_cnt].srcAccessMask = froxel_textures_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
        pre_f[pre_f_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre_f[pre_f_cnt].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pre_f[pre_f_cnt].oldLayout =
            froxel_textures_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        pre_f[pre_f_cnt].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        pre_f[pre_f_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_f[pre_f_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre_f[pre_f_cnt].image = f_cur.image;
        pre_f[pre_f_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        ++pre_f_cnt;

        pre_f[pre_f_cnt] = pre_f[0];
        pre_f[pre_f_cnt].srcStageMask =
            froxel_textures_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        pre_f[pre_f_cnt].image = f_int.image;
        ++pre_f_cnt;

        if (!froxel_textures_initialized) {
            pre_f[pre_f_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            pre_f[pre_f_cnt].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
            pre_f[pre_f_cnt].srcAccessMask = 0;
            pre_f[pre_f_cnt].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            pre_f[pre_f_cnt].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            pre_f[pre_f_cnt].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre_f[pre_f_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            pre_f[pre_f_cnt].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_f[pre_f_cnt].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre_f[pre_f_cnt].image = f_hist.image;
            pre_f[pre_f_cnt].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            ++pre_f_cnt;
        }
        VkDependencyInfo dep_pre_f{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_pre_f.imageMemoryBarrierCount = pre_f_cnt;
        dep_pre_f.pImageMemoryBarriers = pre_f;
        vkCmdPipelineBarrier2(cmd, &dep_pre_f);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_froxel_inject_pipe);
        pipe_binds += 1u;
        vkCmdDispatch(cmd, (k_froxel_x + 7u) / 8u, (k_froxel_y + 3u) / 4u, 1u);

        // 2. Transition active scatter (next frame's history) & integrated volume -> SHADER_READ_ONLY_OPTIMAL in one barrier.
        VkImageMemoryBarrier2 post_f[2]{};
        post_f[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        post_f[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_f[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        post_f[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        post_f[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        post_f[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        post_f[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_f[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_f[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post_f[0].image = f_cur.image;
        post_f[0].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

        post_f[1] = post_f[0];
        post_f[1].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        post_f[1].image = f_int.image;

        VkDependencyInfo dep_post_f{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_post_f.imageMemoryBarrierCount = 2u;
        dep_post_f.pImageMemoryBarriers = post_f;
        vkCmdPipelineBarrier2(cmd, &dep_post_f);
        froxel_textures_initialized = true;
        froxel_parity ^= 1u;

        // 4. Composite is fused directly into Pass 3 Tonemap reading scene depth at full native resolution.
    } else if (run_screen_godrays) {
        const auto gt = rhi->get_vk_texture(godray_tex);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, gt.image, VK_IMAGE_ASPECT_COLOR_BIT,
            godray_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            godray_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            godray_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo gatt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        gatt.imageView = gt.view;
        gatt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        gatt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        gatt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo gri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        gri.renderArea = { { 0, 0 }, { godray_width, godray_height } };
        gri.layerCount = 1u;
        gri.colorAttachmentCount = 1u;
        gri.pColorAttachments = &gatt;

        vkCmdBeginRendering(cmd, &gri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, godray_width, godray_height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, godray_pipe);
        pipe_binds += 1u;
        TonemapPushConstants gpc{};
        gpc.hdr_texture_index = hdr_resolve_bindless;
        gpc.depth_tex_index = use_msaa ? 0u : depth_1x_bindless;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(gpc), &gpc);
        push_bytes += static_cast<uint32_t>(sizeof(gpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, gt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        godray_initialized = true;

        // Additive composite half-res godray_tex -> hdr_resolve_tex via tent upsample
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo catt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        catt.imageView = hdr_resolve.view;
        catt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        catt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        catt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo cri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        cri.renderArea = { { 0, 0 }, { rw, rh } };
        cri.layerCount = 1u;
        cri.colorAttachmentCount = 1u;
        cri.pColorAttachments = &catt;

        vkCmdBeginRendering(cmd, &cri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, rw, rh);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_godray_composite_pipe);
        pipe_binds += 1u;
        BloomPushConstants bpc{};
        bpc.src_texture_index = godray_bindless;
        bpc.inv_src_size = { 1.0f / static_cast<float>(godray_width), 1.0f / static_cast<float>(godray_height) };
        bpc.knee = 1.0f;
        bpc.filter_radius = 1.0f;
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(bpc), &bpc);
        push_bytes += static_cast<uint32_t>(sizeof(bpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, hdr_resolve.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // -----------------------------------------------------------------------
    // Pass 2c: 5-Level Compute HDR Bloom Pyramid (zero graphics render passes)
    // -----------------------------------------------------------------------
    const float raw_bloom_scale = (map_override && map_override->bloom_scale.has_value())
                                      ? *map_override->bloom_scale
                                      : (atmosphere ? std::max(0.0f, atmosphere->tonemap.bloom_scale) : 1.0f);
    const bool bloom_has_spd = (vk_bloom_spd_cs_pipe != VK_NULL_HANDLE);
    const bool bloom_has_legacy =
        (vk_bloom_prefilter_cs_pipe != VK_NULL_HANDLE && vk_bloom_downsample_cs_pipe != VK_NULL_HANDLE);
    const bool use_bloom = has_scene && gfx.enable_bloom && raw_bloom_scale > 1e-3f &&
                           (bloom_has_spd || bloom_has_legacy) && vk_bloom_upsample_cs_pipe != VK_NULL_HANDLE &&
                           bloom_tex[0].is_valid();
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool, gpu_query->first_query + 9u);
    }
    if (use_bloom) {
        const VkShaderStageFlags k_push_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &bindless_set, 0, nullptr);

        // Transition all 5 bloom mips -> GENERAL in a single batched barrier
        std::array<VkImageMemoryBarrier2, k_bloom_mip_count> init_bars{};
        for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
            const auto bt = rhi->get_vk_texture(bloom_tex[i]);
            init_bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            init_bars[i].srcStageMask =
                bloom_initialized ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
                                  : VK_PIPELINE_STAGE_2_NONE;
            init_bars[i].srcAccessMask = bloom_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0;
            init_bars[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            init_bars[i].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            init_bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            init_bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            init_bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            init_bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            init_bars[i].image = bt.image;
            init_bars[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        }
        VkDependencyInfo dep_init{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep_init.imageMemoryBarrierCount = k_bloom_mip_count;
        dep_init.pImageMemoryBarriers = init_bars.data();
        vkCmdPipelineBarrier2(cmd, &dep_init);

        auto to_sampled = [&](uint32_t mip, VkPipelineStageFlags2 dst_stage) {
            const auto bt = rhi->get_vk_texture(bloom_tex[mip]);
            rhi::vk::VkDeviceContext::cmd_transition_image(
                cmd, bt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        };

        const bool used_spd = (vk_bloom_spd_cs_pipe != VK_NULL_HANDLE);
        if (used_spd) {
            // 1+2. Fused single-pass 16x16 LDS prefilter + downsample producing mips 0..4 in 1 dispatch
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_bloom_spd_cs_pipe);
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
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            vkCmdDispatch(cmd, (bpc.dst_width + 15u) / 16u, (bpc.dst_height + 15u) / 16u, 1u);

            // Batch transition: mips 0..3 stay GENERAL for in-place upsample RMW; mip 4 transitions to SAMPLED.
            std::array<VkImageMemoryBarrier2, k_bloom_mip_count> post_spd{};
            for (uint32_t i = 0u; i < k_bloom_mip_count; ++i) {
                const auto bt = rhi->get_vk_texture(bloom_tex[i]);
                post_spd[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                post_spd[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                post_spd[i].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                post_spd[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                if (i == k_bloom_mip_count - 1u) {
                    post_spd[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    post_spd[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    post_spd[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                } else {
                    post_spd[i].dstAccessMask =
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    post_spd[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                    post_spd[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                }
                post_spd[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post_spd[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                post_spd[i].image = bt.image;
                post_spd[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
            }
            VkDependencyInfo dep_spd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep_spd.imageMemoryBarrierCount = k_bloom_mip_count;
            dep_spd.pImageMemoryBarriers = post_spd.data();
            vkCmdPipelineBarrier2(cmd, &dep_spd);
        } else {
            // 1. Prefilter: hdrResolveTex -> bloom[0]
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_bloom_prefilter_cs_pipe);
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
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            }
            to_sampled(0u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

            // 2. Downsample chain: bloom[i-1] -> bloom[i]
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_bloom_downsample_cs_pipe);
            pipe_binds += 1u;
            for (uint32_t i = 1u; i < k_bloom_mip_count; ++i) {
                BloomPushConstants bpc{};
                bpc.src_texture_index = bloom_bindless[i - 1u];
                bpc.inv_src_size = { 1.0f / static_cast<float>(bloom_width[i - 1u]),
                                     1.0f / static_cast<float>(bloom_height[i - 1u]) };
                bpc.dst_rw_slot = i;
                bpc.dst_width = bloom_width[i];
                bpc.dst_height = bloom_height[i];
                vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
                push_bytes += static_cast<uint32_t>(sizeof(bpc));
                vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
                to_sampled(i, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            }
        }

        // 3. In-place additive tent upsample chain: bloom[i+1] -> bloom[i]
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk_bloom_upsample_cs_pipe);
        pipe_binds += 1u;
        for (int i = static_cast<int>(k_bloom_mip_count) - 2; i >= 0; --i) {
            const uint32_t dst_mip = static_cast<uint32_t>(i);
            const uint32_t src_mip = dst_mip + 1u;
            if (!used_spd) {
                const auto bt = rhi->get_vk_texture(bloom_tex[dst_mip]);
                rhi::vk::VkDeviceContext::cmd_transition_image(
                    cmd, bt.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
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
            vkCmdPushConstants(cmd, layout, k_push_stages, 0, sizeof(bpc), &bpc);
            push_bytes += static_cast<uint32_t>(sizeof(bpc));
            vkCmdDispatch(cmd, (bpc.dst_width + 7u) / 8u, (bpc.dst_height + 7u) / 8u, 1u);
            to_sampled(dst_mip, (dst_mip == 0u) ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
        bloom_initialized = true;
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                             gpu_query->first_query + 10u);
    }

    // -----------------------------------------------------------------------
    // Pass 3: Source Neutral-Toe Tonemap + Bloom -> Swapchain (or Post-AA target)
    // -----------------------------------------------------------------------
    const float bloom_strength = use_bloom ? (0.30f * std::min(raw_bloom_scale, 3.0f)) : 0.0f;
    const bool use_post_aa = (gfx.anti_aliasing == AntiAliasingMode::EdgeAa) && (vk_post_aa_pipe != VK_NULL_HANDLE) &&
                             post_aa_tex.is_valid() && post_aa_width == target.width && post_aa_height == target.height;
    if (use_post_aa) {
        const auto paa = rhi->get_vk_texture(post_aa_tex);
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, paa.image, VK_IMAGE_ASPECT_COLOR_BIT,
            post_aa_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            post_aa_initialized ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            post_aa_initialized ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        post_aa_initialized = true;

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = paa.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, use_msaa ? vk_tonemap_pipe : vk_tonemap_1x_pipe);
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
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, paa.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT, target.initial_layout,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        color_att.imageView = target.view;
        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_post_aa_pipe);
        pipe_binds += 1u;

        TonemapPushConstants apc{};
        apc.hdr_texture_index = post_aa_bindless;
        apc.inv_src_size = { 1.0f / static_cast<float>(target.width), 1.0f / static_cast<float>(target.height) };
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(apc), &apc);
        push_bytes += static_cast<uint32_t>(sizeof(apc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;
        vkCmdEndRendering(cmd);
    } else {
        rhi::vk::VkDeviceContext::cmd_transition_image(
            cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT, target.initial_layout,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo color_att{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        color_att.imageView = target.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        ri.renderArea = { { 0, 0 }, { target.width, target.height } };
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;

        vkCmdBeginRendering(cmd, &ri);
        rhi::vk::VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(cmd, target.width, target.height);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bindless_set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, use_msaa ? vk_tonemap_pipe : vk_tonemap_1x_pipe);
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
        vkCmdPushConstants(cmd, layout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(tpc), &tpc);
        push_bytes += static_cast<uint32_t>(sizeof(tpc));
        vkCmdDraw(cmd, 3, 1, 0, 0);
        draw_calls += 1u;

        vkCmdEndRendering(cmd);
    }
    if (gpu_query && gpu_query->pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, gpu_query->pool,
                             gpu_query->first_query + 11u);
    }
    const auto t_after_pass3 = std::chrono::steady_clock::now();

    rhi::vk::VkDeviceContext::cmd_transition_image(cmd, target.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, target.final_layout,
                                                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_NONE, 0);

    ctx.t_after_pass3 = t_after_pass3;
}

} // namespace slw::renderer
