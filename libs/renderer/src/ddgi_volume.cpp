#include "ddgi_volume.hpp"

#include "rt_pipeline.hpp"

#include <array>
#include <string_view>

namespace slw::renderer {

namespace {

rhi::ImageBarrier make_ddgi_image_barrier(rhi::TextureHandle texture, rhi::ImageLayout old_layout,
                                          rhi::ImageLayout new_layout, uint64_t src_stage, uint64_t src_access,
                                          uint64_t dst_stage, uint64_t dst_access) noexcept {
    rhi::ImageBarrier b{};
    b.texture = texture;
    b.aspect = rhi::k_image_aspect_color;
    b.old_layout = old_layout;
    b.new_layout = new_layout;
    b.src_stage = src_stage;
    b.src_access = src_access;
    b.dst_stage = dst_stage;
    b.dst_access = dst_access;
    return b;
}

} // namespace

DdgiVolume::~DdgiVolume() {
    shutdown();
}

VoidResult DdgiVolume::initialize(rhi::IDevice& rhi, const std::filesystem::path& shader_dir) {
    shutdown();
    m_rhi = &rhi;
    m_shader_dir = shader_dir;

    if (!rhi.supports_ray_tracing()) {
        return {};
    }

    auto load_cs = [&](std::string_view filename, std::string_view debug_name,
                       rhi::PipelineHandle& out_handle) -> VoidResult {
        auto spv = rhi::load_spirv_file(shader_dir / filename);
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
        return {};
    };

    if (auto r = load_cs("ddgi_update_irradiance_cs.spv", "ddgi_update_irradiance_cs", m_irr_pipe); !r) {
        shutdown();
        return r;
    }
    if (auto r = load_cs("ddgi_update_visibility_cs.spv", "ddgi_update_visibility_cs", m_vis_pipe); !r) {
        shutdown();
        return r;
    }
    if (auto r = load_cs("ddgi_relocate_classify_cs.spv", "ddgi_relocate_classify_cs", m_reloc_pipe); !r) {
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
        auto destroy_pipe = [&](rhi::PipelineHandle& handle) {
            if (handle.is_valid()) {
                m_rhi->destroy_pipeline(handle);
                handle = {};
            }
        };
        destroy_pipe(m_irr_pipe);
        destroy_pipe(m_vis_pipe);
        destroy_pipe(m_reloc_pipe);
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

void DdgiVolume::record_update(rhi::ICommandList& cmd, const RtPipeline& rt_pipeline, uint32_t tlas_slot,
                               bool has_sky3d, uint32_t warmup_iterations) {
    if (!is_ready() || !m_rhi || !rt_pipeline.is_initialized() || !m_irr_pipe.is_valid() || !m_vis_pipe.is_valid() ||
        !m_reloc_pipe.is_valid()) {
        return;
    }

    const uint32_t dim_x = static_cast<uint32_t>(m_spec.dims.x);
    const uint32_t dim_y = static_cast<uint32_t>(m_spec.dims.y);
    const uint32_t dim_z = static_cast<uint32_t>(m_spec.dims.z);
    const uint32_t atlas_cols = dim_x * dim_z;
    const uint32_t total_probes = atlas_cols * dim_y;
    const uint32_t iterations = std::max(1u, warmup_iterations);
    const float max_ray_dist = std::max(m_spec.spacing * 16.0f, 1024.0f);

    constexpr uint32_t k_shared_pc_stages =
        rhi::k_shader_stage_vertex | rhi::k_shader_stage_fragment | rhi::k_shader_stage_compute;

    for (uint32_t iter = 0u; iter < iterations; ++iter) {
        const rhi::ImageLayout ray_old_layout =
            m_textures_initialized_layout ? rhi::ImageLayout::General : rhi::ImageLayout::Undefined;
        const uint64_t ray_src_stage = m_textures_initialized_layout ? rhi::k_stage_compute_shader : rhi::k_stage_none;
        const uint64_t ray_src_access =
            m_textures_initialized_layout ? rhi::k_access_shader_storage_read : rhi::k_access_none;

        const std::array<rhi::ImageBarrier, 2> pre_trace_barriers = {
            make_ddgi_image_barrier(m_ray_hit_a_tex, ray_old_layout, rhi::ImageLayout::General, ray_src_stage,
                                    ray_src_access, rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write),
            make_ddgi_image_barrier(m_ray_hit_b_tex, ray_old_layout, rhi::ImageLayout::General, ray_src_stage,
                                    ray_src_access, rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write),
        };
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, pre_trace_barriers });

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

        const rhi::ImageLayout atlas_old_layout =
            m_textures_initialized_layout ? rhi::ImageLayout::ShaderReadOnly : rhi::ImageLayout::Undefined;
        const uint64_t atlas_src_stage =
            m_textures_initialized_layout ? (rhi::k_stage_fragment_shader | rhi::k_stage_ray_tracing_shader)
                                          : rhi::k_stage_none;
        const uint64_t atlas_src_access =
            m_textures_initialized_layout ? rhi::k_access_shader_sampled_read : rhi::k_access_none;
        constexpr uint64_t k_cs_rw_access = rhi::k_access_shader_storage_read | rhi::k_access_shader_storage_write;

        const std::array<rhi::ImageBarrier, 6> trace_to_cs_barriers = {
            make_ddgi_image_barrier(m_ray_hit_a_tex, rhi::ImageLayout::General, rhi::ImageLayout::General,
                                    rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_read),
            make_ddgi_image_barrier(m_ray_hit_b_tex, rhi::ImageLayout::General, rhi::ImageLayout::General,
                                    rhi::k_stage_ray_tracing_shader, rhi::k_access_shader_storage_write,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_read),
            make_ddgi_image_barrier(m_full_irr_tex, atlas_old_layout, rhi::ImageLayout::General, atlas_src_stage,
                                    atlas_src_access, rhi::k_stage_compute_shader, k_cs_rw_access),
            make_ddgi_image_barrier(m_dyn_irr_tex, atlas_old_layout, rhi::ImageLayout::General, atlas_src_stage,
                                    atlas_src_access, rhi::k_stage_compute_shader, k_cs_rw_access),
            make_ddgi_image_barrier(m_vis_tex, atlas_old_layout, rhi::ImageLayout::General, atlas_src_stage,
                                    atlas_src_access, rhi::k_stage_compute_shader, k_cs_rw_access),
            make_ddgi_image_barrier(m_probe_data_tex, atlas_old_layout, rhi::ImageLayout::General, atlas_src_stage,
                                    atlas_src_access, rhi::k_stage_compute_shader, k_cs_rw_access),
        };
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, trace_to_cs_barriers });

        DdgiUpdatePushConstantsGpu update_pc{};
        update_pc.reset_delta_and_full = glm::ivec4(m_last_reset_delta, effective_full_reset ? 1 : 0);
        update_pc.rw_slots_a = glm::uvec4(ddgi_detail::k_ddgi_rw_slot_ray_hit_a, ddgi_detail::k_ddgi_rw_slot_ray_hit_b,
                                          ddgi_detail::k_ddgi_rw_slot_full_irr, ddgi_detail::k_ddgi_rw_slot_dyn_irr);
        update_pc.rw_slots_b = glm::uvec4(ddgi_detail::k_ddgi_rw_slot_visibility,
                                          ddgi_detail::k_ddgi_rw_slot_probe_data, m_frame_index, 0u);
        update_pc.rot_row0 = glm::vec4(rot_row0, effective_full_reset ? 0.0f : m_hysteresis);
        update_pc.rot_row1 = glm::vec4(rot_row1, max_ray_dist);
        update_pc.rot_row2 = glm::vec4(rot_row2, m_spec.spacing);

        cmd.bind_global_descriptors(rhi::PipelineBindPoint::Compute);
        cmd.push_constants(rhi::PipelineBindPoint::Compute, k_shared_pc_stages, 0u, sizeof(update_pc), &update_pc);

        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, m_irr_pipe);
        cmd.dispatch(atlas_cols, dim_y, 1u);

        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, m_vis_pipe);
        cmd.dispatch(atlas_cols, dim_y, 1u);

        cmd.bind_pipeline(rhi::PipelineBindPoint::Compute, m_reloc_pipe);
        cmd.dispatch((total_probes + 63u) / 64u, 1u, 1u);

        constexpr uint64_t k_read_dst_stage = rhi::k_stage_fragment_shader | rhi::k_stage_ray_tracing_shader;
        const std::array<rhi::ImageBarrier, 4> cs_to_read_barriers = {
            make_ddgi_image_barrier(m_full_irr_tex, rhi::ImageLayout::General, rhi::ImageLayout::ShaderReadOnly,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_write, k_read_dst_stage,
                                    rhi::k_access_shader_sampled_read),
            make_ddgi_image_barrier(m_dyn_irr_tex, rhi::ImageLayout::General, rhi::ImageLayout::ShaderReadOnly,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_write, k_read_dst_stage,
                                    rhi::k_access_shader_sampled_read),
            make_ddgi_image_barrier(m_vis_tex, rhi::ImageLayout::General, rhi::ImageLayout::ShaderReadOnly,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_write, k_read_dst_stage,
                                    rhi::k_access_shader_sampled_read),
            make_ddgi_image_barrier(m_probe_data_tex, rhi::ImageLayout::General, rhi::ImageLayout::ShaderReadOnly,
                                    rhi::k_stage_compute_shader, rhi::k_access_shader_storage_write, k_read_dst_stage,
                                    rhi::k_access_shader_sampled_read),
        };
        cmd.pipeline_barrier(rhi::BarrierBatch{ {}, {}, cs_to_read_barriers });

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
