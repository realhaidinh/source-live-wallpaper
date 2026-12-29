#include "ddgi_volume.hpp"

#include <string_view>

namespace slw::renderer {

DdgiVolume::~DdgiVolume() {
    shutdown();
}

VoidResult DdgiVolume::initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir) {
    m_rhi = &rhi;
    m_shader_dir = shader_dir;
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
            ++m_frames_since_reset;
        }
    }

    m_hysteresis = ddgi_detail::compute_warmup_hysteresis(m_frames_since_reset);
    ++m_frame_index;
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
