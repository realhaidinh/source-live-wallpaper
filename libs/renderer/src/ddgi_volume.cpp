#include "ddgi_volume.hpp"

#include "rt_pipeline.hpp"

#include <array>
#include <string_view>

namespace slw::renderer {

namespace {

VkImageMemoryBarrier2 make_ddgi_image_barrier(VkImage image, VkImageLayout old_layout, VkImageLayout new_layout,
                                              VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                              VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    VkImageMemoryBarrier2 b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    return b;
}

} // namespace

DdgiVolume::~DdgiVolume() {
    shutdown();
}

VoidResult DdgiVolume::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir) {
    shutdown();
    m_rhi = &rhi;
    m_shader_dir = shader_dir;

    if (!rhi.supports_ray_tracing()) {
        return {};
    }

    auto load_cs = [&](std::string_view filename, std::string_view debug_name, rhi::PipelineHandle& out_handle,
                       VkPipeline& out_vk) -> VoidResult {
        auto spv = rhi::vk::load_spirv_file(shader_dir / filename);
        if (!spv) {
            return std::unexpected(spv.error());
        }
        rhi::ComputePipelineDesc desc{};
        desc.compute_spirv = *spv;
        desc.debug_name = debug_name;
        auto pipe = rhi.create_compute_pipeline(desc);
        if (!pipe) {
            return std::unexpected(pipe.error());
        }
        out_handle = *pipe;
        out_vk = rhi.get_vk_pipeline(out_handle);
        return {};
    };

    if (auto r = load_cs("ddgi_update_irradiance_cs.spv", "ddgi_update_irradiance_cs", m_irr_pipe, m_vk_irr_pipe); !r) {
        shutdown();
        return r;
    }
    if (auto r = load_cs("ddgi_update_visibility_cs.spv", "ddgi_update_visibility_cs", m_vis_pipe, m_vk_vis_pipe); !r) {
        shutdown();
        return r;
    }
    if (auto r = load_cs("ddgi_relocate_classify_cs.spv", "ddgi_relocate_classify_cs", m_reloc_pipe, m_vk_reloc_pipe);
        !r) {
        shutdown();
        return r;
    }
    return {};
}

VoidResult DdgiVolume::ensure_resources(DdgiQuality quality) {
    if (quality == DdgiQuality::Off) {
        release_resources();
        return {};
    }
    if (m_resources_allocated && m_quality == quality) {
        return {};
    }
    if (!m_rhi) {
        return make_error(ErrorCode::Internal, "DdgiVolume::ensure_resources called before initialize()");
    }

    release_resources();

    const ddgi_detail::DdgiTierSpec spec = ddgi_detail::get_tier_spec(quality);
    const uint32_t dim_x = static_cast<uint32_t>(spec.dims.x);
    const uint32_t dim_y = static_cast<uint32_t>(spec.dims.y);
    const uint32_t dim_z = static_cast<uint32_t>(spec.dims.z);
    const uint32_t total_probes = dim_x * dim_y * dim_z;
    const uint32_t atlas_cols = dim_x * dim_z;
    const uint32_t atlas_rows = dim_y;

    constexpr uint32_t k_ddgi_tex_usage =
        rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;

    auto create_ddgi_tex = [&](uint32_t width, uint32_t height, rhi::TextureFormat format, std::string_view debug_name,
                               rhi::TextureHandle& out_handle) -> VoidResult {
        rhi::TextureDesc desc{};
        desc.width = width;
        desc.height = height;
        desc.format = format;
        desc.usage = k_ddgi_tex_usage;
        desc.register_bindless = true;
        desc.debug_name = debug_name;
        auto res = m_rhi->create_texture(desc);
        if (!res) {
            return std::unexpected(res.error());
        }
        out_handle = *res;
        return {};
    };

    const rhi::TextureFormat vis_format = m_rhi->supports_format_as_storage_image(rhi::TextureFormat::Rg16Float)
                                              ? rhi::TextureFormat::Rg16Float
                                              : rhi::TextureFormat::Rgba16Float;

    if (auto r = create_ddgi_tex(spec.rays_per_probe, total_probes, rhi::TextureFormat::Rgba16Float, "ddgi_ray_hit_a",
                                 m_ray_hit_a_tex);
        !r) {
        release_resources();
        return r;
    }
    if (auto r = create_ddgi_tex(spec.rays_per_probe, total_probes, rhi::TextureFormat::Rgba16Float, "ddgi_ray_hit_b",
                                 m_ray_hit_b_tex);
        !r) {
        release_resources();
        return r;
    }
    if (auto r = create_ddgi_tex(atlas_cols * ddgi_detail::k_ddgi_irr_tile_size,
                                 atlas_rows * ddgi_detail::k_ddgi_irr_tile_size, rhi::TextureFormat::Rgba16Float,
                                 "ddgi_full_irradiance", m_full_irr_tex);
        !r) {
        release_resources();
        return r;
    }
    if (auto r = create_ddgi_tex(atlas_cols * ddgi_detail::k_ddgi_irr_tile_size,
                                 atlas_rows * ddgi_detail::k_ddgi_irr_tile_size, rhi::TextureFormat::Rgba16Float,
                                 "ddgi_dyn_irradiance", m_dyn_irr_tex);
        !r) {
        release_resources();
        return r;
    }
    if (auto r =
            create_ddgi_tex(atlas_cols * ddgi_detail::k_ddgi_vis_tile_size,
                            atlas_rows * ddgi_detail::k_ddgi_vis_tile_size, vis_format, "ddgi_visibility", m_vis_tex);
        !r) {
        release_resources();
        return r;
    }
    if (auto r = create_ddgi_tex(atlas_cols, atlas_rows, rhi::TextureFormat::Rgba16Float, "ddgi_probe_data",
                                 m_probe_data_tex);
        !r) {
        release_resources();
        return r;
    }

    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_ray_hit_a, m_ray_hit_a_tex);
    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_ray_hit_b, m_ray_hit_b_tex);
    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_full_irr, m_full_irr_tex);
    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_dyn_irr, m_dyn_irr_tex);
    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_visibility, m_vis_tex);
    m_rhi->bind_global_rw_texture_2d(ddgi_detail::k_ddgi_rw_slot_probe_data, m_probe_data_tex);

    m_full_irr_bindless_idx = m_rhi->get_bindless_index(m_full_irr_tex);
    m_dyn_irr_bindless_idx = m_rhi->get_bindless_index(m_dyn_irr_tex);
    m_vis_bindless_idx = m_rhi->get_bindless_index(m_vis_tex);
    m_probe_data_bindless_idx = m_rhi->get_bindless_index(m_probe_data_tex);

    m_quality = quality;
    m_spec = spec;
    m_resources_allocated = true;
    m_textures_initialized_layout = false;
    reset_volume();
    return {};
}

void DdgiVolume::release_resources() {
    auto destroy_tex = [&](rhi::TextureHandle& tex) {
        if (tex.is_valid() && m_rhi) {
            m_rhi->destroy_texture(tex);
        }
        tex = {};
    };

    destroy_tex(m_ray_hit_a_tex);
    destroy_tex(m_ray_hit_b_tex);
    destroy_tex(m_full_irr_tex);
    destroy_tex(m_dyn_irr_tex);
    destroy_tex(m_vis_tex);
    destroy_tex(m_probe_data_tex);

    m_full_irr_bindless_idx = 0u;
    m_dyn_irr_bindless_idx = 0u;
    m_vis_bindless_idx = 0u;
    m_probe_data_bindless_idx = 0u;
    m_resources_allocated = false;
    m_textures_initialized_layout = false;
    m_quality = DdgiQuality::Off;
}

void DdgiVolume::shutdown() {
    release_resources();
    if (m_rhi) {
        auto destroy_pipe = [&](rhi::PipelineHandle& handle, VkPipeline& vk_pipe) {
            if (handle.is_valid()) {
                m_rhi->destroy_pipeline(handle);
                handle = {};
            }
            vk_pipe = VK_NULL_HANDLE;
        };
        destroy_pipe(m_irr_pipe, m_vk_irr_pipe);
        destroy_pipe(m_vis_pipe, m_vk_vis_pipe);
        destroy_pipe(m_reloc_pipe, m_vk_reloc_pipe);
    }
    m_rhi = nullptr;
    m_shader_dir.clear();
}

void DdgiVolume::reset_volume() noexcept {
    m_has_origin = false;
    m_force_full_reset = true;
    m_current_frame_full_reset = true;
    m_grid_origin = glm::ivec3{ 0, 0, 0 };
    m_scroll_offset = glm::ivec3{ 0, 0, 0 };
    m_last_reset_delta = glm::ivec3{ 0, 0, 0 };
    m_frames_since_reset = 0u;
    m_frame_index = 0u;
    m_hysteresis = 0.0f;
}

void DdgiVolume::begin_frame(const glm::vec3& cam_pos, const glm::vec3& cam_forward) noexcept {
    if (!is_ready()) {
        return;
    }

    const glm::ivec3 new_origin =
        ddgi_detail::compute_snapped_origin(cam_pos, cam_forward, m_spec.dims, m_spec.spacing);

    if (!m_has_origin || m_force_full_reset) {
        m_grid_origin = new_origin;
        m_scroll_offset = glm::ivec3{ 0, 0, 0 };
        m_last_reset_delta = glm::ivec3{ 0, 0, 0 };
        m_current_frame_full_reset = true;
        m_force_full_reset = false;
        m_has_origin = true;
        m_frames_since_reset = 0u;
    } else {
        const ddgi_detail::DdgiScrollResult scroll =
            ddgi_detail::compute_scroll_update(m_grid_origin, m_scroll_offset, new_origin, m_spec.dims);
        m_grid_origin = new_origin;
        m_scroll_offset = scroll.new_scroll_offset;
        m_last_reset_delta = scroll.reset_delta;
        if (scroll.full_reset) {
            m_current_frame_full_reset = true;
            m_frames_since_reset = 0u;
        } else {
            m_current_frame_full_reset = false;
            if (m_frames_since_reset < 16u) {
                ++m_frames_since_reset;
            }
        }
    }

    m_hysteresis = ddgi_detail::compute_warmup_hysteresis(m_frames_since_reset);
    ++m_frame_index;
}

void DdgiVolume::record_update(VkCommandBuffer cmd, const RtPipeline& rt_pipeline, uint32_t tlas_slot, bool has_sky3d,
                               uint32_t warmup_iterations) {
    if (!is_ready() || !m_rhi || cmd == VK_NULL_HANDLE || !rt_pipeline.is_initialized() ||
        m_vk_irr_pipe == VK_NULL_HANDLE || m_vk_vis_pipe == VK_NULL_HANDLE || m_vk_reloc_pipe == VK_NULL_HANDLE) {
        return;
    }

    const VkImage ray_hit_a_img = m_rhi->get_vk_texture(m_ray_hit_a_tex).image;
    const VkImage ray_hit_b_img = m_rhi->get_vk_texture(m_ray_hit_b_tex).image;
    const VkImage full_irr_img = m_rhi->get_vk_texture(m_full_irr_tex).image;
    const VkImage dyn_irr_img = m_rhi->get_vk_texture(m_dyn_irr_tex).image;
    const VkImage vis_img = m_rhi->get_vk_texture(m_vis_tex).image;
    const VkImage probe_data_img = m_rhi->get_vk_texture(m_probe_data_tex).image;

    const uint32_t dim_x = static_cast<uint32_t>(m_spec.dims.x);
    const uint32_t dim_y = static_cast<uint32_t>(m_spec.dims.y);
    const uint32_t dim_z = static_cast<uint32_t>(m_spec.dims.z);
    const uint32_t atlas_cols = dim_x * dim_z;
    const uint32_t total_probes = atlas_cols * dim_y;
    const uint32_t iterations = std::max(1u, warmup_iterations);
    const float max_ray_dist = std::max(m_spec.spacing * 16.0f, 1024.0f);

    const VkDescriptorSet set0 = m_rhi->bindless_descriptor_set();
    const VkPipelineLayout compute_layout = m_rhi->shared_pipeline_layout();
    constexpr VkShaderStageFlags k_shared_pc_stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    for (uint32_t iter = 0u; iter < iterations; ++iter) {
        // 1. Prepare Ray-Hit A & B for RT storage writes (UNDEFINED -> GENERAL on first use,
        //    or WAR barrier from previous compute reads on subsequent uses).
        //    The 4 sampled atlases remain in SHADER_READ_ONLY_OPTIMAL during RT trace so
        //    RayGenDdgi (probe_data) and ClosestHitDdgi* (prev dyn_irr/vis/probe_data) can sample them safely.
        const VkImageLayout ray_old_layout =
            m_textures_initialized_layout ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
        const VkPipelineStageFlags2 ray_src_stage =
            m_textures_initialized_layout ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE;
        const VkAccessFlags2 ray_src_access =
            m_textures_initialized_layout ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : VK_ACCESS_2_NONE;

        const std::array<VkImageMemoryBarrier2, 2> pre_trace_barriers = {
            make_ddgi_image_barrier(ray_hit_a_img, ray_old_layout, VK_IMAGE_LAYOUT_GENERAL, ray_src_stage,
                                    ray_src_access, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
            make_ddgi_image_barrier(ray_hit_b_img, ray_old_layout, VK_IMAGE_LAYOUT_GENERAL, ray_src_stage,
                                    ray_src_access, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
        };
        VkDependencyInfo pre_trace_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        pre_trace_dep.imageMemoryBarrierCount = static_cast<uint32_t>(pre_trace_barriers.size());
        pre_trace_dep.pImageMemoryBarriers = pre_trace_barriers.data();
        vkCmdPipelineBarrier2(cmd, &pre_trace_dep);

        // Build shared random rotation rows so RT trace and compute updates generate identical ray directions.
        const glm::mat3 rot = ddgi_detail::build_probe_random_rotation(m_frame_index);
        const glm::vec3 rot_row0(rot[0][0], rot[1][0], rot[2][0]);
        const glm::vec3 rot_row1(rot[0][1], rot[1][1], rot[2][1]);
        const glm::vec3 rot_row2(rot[0][2], rot[1][2], rot[2][2]);

        const bool effective_full_reset = m_current_frame_full_reset || !m_textures_initialized_layout;

        uint32_t trace_flags = 0u;
        if (has_sky3d) {
            trace_flags |= k_ddgi_trace_flag_has_sky3d;
        }
        if (!effective_full_reset) {
            trace_flags |= k_ddgi_trace_flag_has_prev_dyn_atlas;
        }
        if (effective_full_reset) {
            trace_flags |= k_ddgi_trace_flag_full_reset;
        }

        // 2. Trace DDGI probe rays via VK_KHR_ray_tracing_pipeline.
        DdgiTracePushConstantsGpu trace_pc{};
        trace_pc.rot_row0 = glm::vec4(rot_row0, max_ray_dist);
        trace_pc.rot_row1 = glm::vec4(rot_row1, 0.0f);
        trace_pc.rot_row2 = glm::vec4(rot_row2, 0.0f);
        trace_pc.rw_slots_and_flags =
            glm::uvec4(ddgi_detail::k_ddgi_rw_slot_ray_hit_a, ddgi_detail::k_ddgi_rw_slot_ray_hit_b,
                       m_probe_data_bindless_idx, trace_flags);
        trace_pc.tlas_and_frame = glm::uvec4(tlas_slot, m_frame_index, m_spec.rays_per_probe, total_probes);
        trace_pc.reset_delta_and_pad = glm::ivec4(m_last_reset_delta, 0);

        rt_pipeline.cmd_trace_ddgi(cmd, m_spec.rays_per_probe, total_probes, trace_pc);

        // 3. Sync2 barrier:
        //    - Ray-Hit A & B: RT_SHADER (STORAGE_WRITE) -> COMPUTE (STORAGE_READ)
        //    - 4 sampled atlases: UNDEFINED or SHADER_READ_ONLY_OPTIMAL -> GENERAL for compute read/write
        const VkImageLayout atlas_old_layout =
            m_textures_initialized_layout ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        const VkPipelineStageFlags2 atlas_src_stage =
            m_textures_initialized_layout
                ? (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR)
                : VK_PIPELINE_STAGE_2_NONE;
        const VkAccessFlags2 atlas_src_access =
            m_textures_initialized_layout ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_NONE;
        constexpr VkAccessFlags2 k_cs_rw_access =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

        const std::array<VkImageMemoryBarrier2, 6> trace_to_cs_barriers = {
            make_ddgi_image_barrier(ray_hit_a_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
            make_ddgi_image_barrier(ray_hit_b_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                                    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
            make_ddgi_image_barrier(full_irr_img, atlas_old_layout, VK_IMAGE_LAYOUT_GENERAL, atlas_src_stage,
                                    atlas_src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, k_cs_rw_access),
            make_ddgi_image_barrier(dyn_irr_img, atlas_old_layout, VK_IMAGE_LAYOUT_GENERAL, atlas_src_stage,
                                    atlas_src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, k_cs_rw_access),
            make_ddgi_image_barrier(vis_img, atlas_old_layout, VK_IMAGE_LAYOUT_GENERAL, atlas_src_stage,
                                    atlas_src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, k_cs_rw_access),
            make_ddgi_image_barrier(probe_data_img, atlas_old_layout, VK_IMAGE_LAYOUT_GENERAL, atlas_src_stage,
                                    atlas_src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, k_cs_rw_access),
        };
        VkDependencyInfo trace_to_cs_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        trace_to_cs_dep.imageMemoryBarrierCount = static_cast<uint32_t>(trace_to_cs_barriers.size());
        trace_to_cs_dep.pImageMemoryBarriers = trace_to_cs_barriers.data();
        vkCmdPipelineBarrier2(cmd, &trace_to_cs_dep);

        // 4. Dispatch irradiance, visibility, and relocation/classification compute passes.
        //    All three read Ray-Hit A/B and write disjoint atlases (slots 10..13), so no inter-dispatch barrier is needed.
        DdgiUpdatePushConstantsGpu update_pc{};
        update_pc.reset_delta_and_full = glm::ivec4(m_last_reset_delta, effective_full_reset ? 1 : 0);
        update_pc.rw_slots_a = glm::uvec4(ddgi_detail::k_ddgi_rw_slot_ray_hit_a, ddgi_detail::k_ddgi_rw_slot_ray_hit_b,
                                          ddgi_detail::k_ddgi_rw_slot_full_irr, ddgi_detail::k_ddgi_rw_slot_dyn_irr);
        update_pc.rw_slots_b = glm::uvec4(ddgi_detail::k_ddgi_rw_slot_visibility,
                                          ddgi_detail::k_ddgi_rw_slot_probe_data, m_frame_index, 0u);
        update_pc.rot_row0 = glm::vec4(rot_row0, effective_full_reset ? 0.0f : m_hysteresis);
        update_pc.rot_row1 = glm::vec4(rot_row1, max_ray_dist);
        update_pc.rot_row2 = glm::vec4(rot_row2, m_spec.spacing);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout, 0u, 1u, &set0, 0u, nullptr);
        vkCmdPushConstants(cmd, compute_layout, k_shared_pc_stages, 0u, sizeof(update_pc), &update_pc);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_vk_irr_pipe);
        vkCmdDispatch(cmd, atlas_cols, dim_y, 1u);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_vk_vis_pipe);
        vkCmdDispatch(cmd, atlas_cols, dim_y, 1u);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_vk_reloc_pipe);
        vkCmdDispatch(cmd, (total_probes + 63u) / 64u, 1u, 1u);

        // 5. Sync2 barrier: transition the 4 sampled atlases GENERAL -> SHADER_READ_ONLY_OPTIMAL
        //    for fragment shading and next-frame/next-iteration RT multi-bounce sampling.
        constexpr VkPipelineStageFlags2 k_read_dst_stage =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        const std::array<VkImageMemoryBarrier2, 4> cs_to_read_barriers = {
            make_ddgi_image_barrier(full_irr_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    k_read_dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_ddgi_image_barrier(dyn_irr_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    k_read_dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_ddgi_image_barrier(vis_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    k_read_dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
            make_ddgi_image_barrier(probe_data_img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    k_read_dst_stage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        };
        VkDependencyInfo cs_to_read_dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        cs_to_read_dep.imageMemoryBarrierCount = static_cast<uint32_t>(cs_to_read_barriers.size());
        cs_to_read_dep.pImageMemoryBarriers = cs_to_read_barriers.data();
        vkCmdPipelineBarrier2(cmd, &cs_to_read_dep);

        // 6. Mark layout initialized and clear one-shot reset state; advance frame/warmup state for extra iterations.
        m_textures_initialized_layout = true;
        m_current_frame_full_reset = false;
        m_last_reset_delta = glm::ivec3{ 0, 0, 0 };
        if (iter + 1u < iterations) {
            ++m_frame_index;
            if (m_frames_since_reset < 16u) {
                ++m_frames_since_reset;
            }
            m_hysteresis = ddgi_detail::compute_warmup_hysteresis(m_frames_since_reset);
        }
    }
}

DdgiGpuParams DdgiVolume::gpu_params() const noexcept {
    DdgiGpuParams params{};
    params.world_origin = glm::vec3(m_grid_origin) * m_spec.spacing;
    params.spacing = m_spec.spacing;
    params.dims = m_spec.dims;
    params.rays_per_probe = m_spec.rays_per_probe;
    params.scroll_offset = m_scroll_offset;
    params.full_irr_tex_idx = m_full_irr_bindless_idx;
    params.dyn_irr_tex_idx = m_dyn_irr_bindless_idx;
    params.vis_tex_idx = m_vis_bindless_idx;
    params.probe_data_tex_idx = m_probe_data_bindless_idx;
    params.hysteresis = m_hysteresis;
    params.active = is_ready();
    return params;
}

} // namespace slw::renderer
