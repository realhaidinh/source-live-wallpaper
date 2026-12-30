#include "world_renderer_internal.hpp"

#include <fstream>
#include <sstream>

namespace slw::renderer {

// Builds a 2D-unwrapped 3D LUT strip ((size * size) x size RGBA8Unorm) from either:
//  - an external .cube file,
//  - an external Source .raw 32^3 RGB8 file, or
//  - a built-in procedural ColorGradePreset (size = 16).
bool build_lut_strip_rgba8(ColorGradePreset preset, const std::string& external_path,
                           const std::vector<uint8_t>& vfs_cc_raw, std::vector<uint8_t>& out_rgba8,
                           uint32_t& out_size) {
    out_rgba8.clear();
    out_size = 0u;

    auto pack_entry = [&](uint32_t size, uint32_t r, uint32_t g, uint32_t b, glm::vec3 rgb) {
        const size_t x = static_cast<size_t>(b) * size + r;
        const size_t y = g;
        const size_t stride = static_cast<size_t>(size) * size;
        const size_t idx = (y * stride + x) * 4u;
        const float cr = std::isfinite(rgb.r) ? std::clamp(rgb.r, 0.0f, 1.0f) : 0.0f;
        const float cg = std::isfinite(rgb.g) ? std::clamp(rgb.g, 0.0f, 1.0f) : 0.0f;
        const float cb = std::isfinite(rgb.b) ? std::clamp(rgb.b, 0.0f, 1.0f) : 0.0f;
        out_rgba8[idx + 0u] = static_cast<uint8_t>(cr * 255.0f + 0.5f);
        out_rgba8[idx + 1u] = static_cast<uint8_t>(cg * 255.0f + 0.5f);
        out_rgba8[idx + 2u] = static_cast<uint8_t>(cb * 255.0f + 0.5f);
        out_rgba8[idx + 3u] = 255u;
    };

    auto load_raw_bytes = [&](std::span<const uint8_t> raw) -> bool {
        constexpr uint32_t k_raw_sz = 32u;
        constexpr size_t k_raw_bytes = k_raw_sz * k_raw_sz * k_raw_sz * 3u;
        if (raw.size() != k_raw_bytes) return false;
        out_size = k_raw_sz;
        out_rgba8.resize(static_cast<size_t>(k_raw_sz) * k_raw_sz * k_raw_sz * 4u, 255u);
        for (uint32_t b = 0; b < k_raw_sz; ++b) {
            for (uint32_t g = 0; g < k_raw_sz; ++g) {
                for (uint32_t r = 0; r < k_raw_sz; ++r) {
                    const size_t si = ((static_cast<size_t>(b) * k_raw_sz + g) * k_raw_sz + r) * 3u;
                    pack_entry(k_raw_sz, r, g, b, glm::vec3(raw[si], raw[si + 1u], raw[si + 2u]) / 255.0f);
                }
            }
        }
        return true;
    };

    if (!external_path.empty()) {
        std::ifstream ifs(external_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            log::warn("Unable to open external LUT file '{}'; falling back to preset", external_path);
        } else {
            const std::streamoff file_sz = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            const std::string lower = util::to_lower_ascii(external_path);
            if (lower.ends_with(".raw")) {
                constexpr size_t k_raw_bytes = 32u * 32u * 32u * 3u;
                if (file_sz != static_cast<std::streamoff>(k_raw_bytes)) {
                    log::warn("External .raw LUT '{}' has invalid size {} (expected {}); falling back to preset",
                              external_path, file_sz, k_raw_bytes);
                } else {
                    std::vector<uint8_t> raw(k_raw_bytes);
                    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(k_raw_bytes));
                    if (ifs.gcount() == static_cast<std::streamsize>(k_raw_bytes) && load_raw_bytes(raw)) {
                        return true;
                    }
                    log::warn("Failed reading external .raw LUT '{}'", external_path);
                }
            } else {
                // Parse Adobe .cube 3D LUT with hard caps on lines/entries and exact size validation.
                constexpr size_t k_max_cube_lines = 500000u;
                constexpr size_t k_max_cube_entries = 64u * 64u * 64u;
                std::string line;
                uint32_t lut_sz = 0u;
                size_t line_count = 0u;
                bool parse_ok = true;
                std::vector<glm::vec3> entries;
                while (std::getline(ifs, line)) {
                    if (++line_count > k_max_cube_lines) {
                        log::warn("External .cube LUT '{}' exceeded max line limit ({})", external_path,
                                  k_max_cube_lines);
                        parse_ok = false;
                        break;
                    }
                    const std::string_view sv = util::trim_ascii(line);
                    if (sv.empty() || sv[0] == '#') continue;
                    if (util::starts_with_ignore_case(sv, "LUT_3D_SIZE")) {
                        std::istringstream ls{ std::string(sv.substr(11)) };
                        uint32_t n = 0u;
                        ls >> n;
                        if (n < 2u || n > 64u) {
                            log::warn("External .cube LUT '{}' has invalid LUT_3D_SIZE {}", external_path, n);
                            parse_ok = false;
                            break;
                        }
                        lut_sz = n;
                        entries.reserve(static_cast<size_t>(n) * n * n);
                        continue;
                    }
                    if (sv[0] == '-' || (sv[0] >= '0' && sv[0] <= '9') || sv[0] == '.') {
                        if (entries.size() >= k_max_cube_entries) {
                            log::warn("External .cube LUT '{}' exceeded max entry count ({})", external_path,
                                      k_max_cube_entries);
                            parse_ok = false;
                            break;
                        }
                        std::istringstream ls{ std::string(sv) };
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        if (!(ls >> r >> g >> b) || !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                            log::warn("External .cube LUT '{}' contains invalid/non-finite entry at line {}",
                                      external_path, line_count);
                            parse_ok = false;
                            break;
                        }
                        entries.emplace_back(r, g, b);
                    }
                }
                const size_t expected = static_cast<size_t>(lut_sz) * lut_sz * lut_sz;
                if (parse_ok && lut_sz >= 2u && entries.size() == expected) {
                    out_size = lut_sz;
                    out_rgba8.resize(expected * 4u, 255u);
                    size_t idx = 0u;
                    for (uint32_t b = 0; b < lut_sz; ++b) {
                        for (uint32_t g = 0; g < lut_sz; ++g) {
                            for (uint32_t r = 0; r < lut_sz; ++r) {
                                pack_entry(lut_sz, r, g, b, entries[idx++]);
                            }
                        }
                    }
                    return true;
                }
                if (parse_ok) {
                    log::warn("External .cube LUT '{}' entry count mismatch (got {}, expected {})", external_path,
                              entries.size(), expected);
                }
            }
        }
    }

    if (preset == ColorGradePreset::None && !vfs_cc_raw.empty()) {
        if (load_raw_bytes(vfs_cc_raw)) {
            return true;
        }
    }

    if (preset == ColorGradePreset::None) {
        return false;
    }

    constexpr uint32_t k_proc_sz = 16u;
    out_size = k_proc_sz;
    out_rgba8.resize(static_cast<size_t>(k_proc_sz) * k_proc_sz * k_proc_sz * 4u, 255u);
    const float inv = 1.0f / static_cast<float>(k_proc_sz - 1u);
    for (uint32_t b = 0; b < k_proc_sz; ++b) {
        for (uint32_t g = 0; g < k_proc_sz; ++g) {
            for (uint32_t r = 0; r < k_proc_sz; ++r) {
                glm::vec3 c(static_cast<float>(r) * inv, static_cast<float>(g) * inv, static_cast<float>(b) * inv);
                const float lum = glm::dot(c, glm::vec3(0.2126f, 0.7152f, 0.0722f));
                switch (preset) {
                case ColorGradePreset::WarmCinematic: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.25f);
                    c = glm::mix(c * glm::vec3(0.95f, 0.99f, 1.06f), c * glm::vec3(1.08f, 1.01f, 0.90f), lum);
                    c = glm::mix(glm::vec3(lum), c, 1.08f);
                    break;
                }
                case ColorGradePreset::ColdTeal: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.22f);
                    c = glm::mix(c * glm::vec3(0.88f, 0.98f, 1.08f), c * glm::vec3(1.02f, 1.01f, 0.98f), lum);
                    c = glm::mix(glm::vec3(lum), c, 0.92f);
                    break;
                }
                case ColorGradePreset::HighContrast: {
                    const glm::vec3 s_curve = c * c * (3.0f - 2.0f * c);
                    c = glm::mix(c, s_curve, 0.55f);
                    c = glm::mix(glm::vec3(lum), c, 1.12f);
                    break;
                }
                case ColorGradePreset::VintageFilm: {
                    c = c * 0.92f + glm::vec3(0.045f, 0.040f, 0.032f);
                    c *= glm::vec3(1.06f, 1.01f, 0.92f);
                    c = glm::mix(glm::vec3(lum), c, 0.85f);
                    break;
                }
                case ColorGradePreset::None:
                    break;
                }
                pack_entry(k_proc_sz, r, g, b, c);
            }
        }
    }
    return true;
}

VoidResult WorldRenderer::Impl::ensure_water_targets() {
    if (!rhi || target_width == 0 || target_height == 0) return {};

    if (!hdr_refract_tex.is_valid()) {
        rhi::TextureDesc td{};
        td.width = target_width;
        td.height = target_height;
        td.format = hdr_format;
        td.samples = rhi::SampleCount::Count1;
        td.usage =
            rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
        td.register_bindless = true;
        auto r = rhi->create_texture(td);
        if (!r) return std::unexpected(r.error());
        hdr_refract_tex = *r;
        hdr_refract_bindless = rhi->get_bindless_index(*r);
        if (hdr_refract_bindless == rhi::k_invalid_bindless_index) {
            rhi->destroy_texture(hdr_refract_tex);
            hdr_refract_tex = {};
            return make_error(ErrorCode::RhiError, "HDR refraction target missing bindless slot");
        }
        hdr_refract_initialized = false;
    }

    const uint32_t rw = (graphics.water_reflection_quality == WaterReflectionQuality::High)
                            ? target_width
                            : std::max(1u, target_width / 2u);
    const uint32_t rh = (graphics.water_reflection_quality == WaterReflectionQuality::High)
                            ? target_height
                            : std::max(1u, target_height / 2u);
    if (refl_width != rw || refl_height != rh) {
        if (refl_color_tex.is_valid()) {
            rhi->destroy_texture(refl_color_tex);
            refl_color_tex = {};
            refl_color_bindless = 0;
            refl_color_initialized = false;
        }
        if (refl_depth_tex.is_valid()) {
            rhi->destroy_texture(refl_depth_tex);
            refl_depth_tex = {};
            refl_depth_initialized = false;
        }
    }
    if (!refl_color_tex.is_valid()) {
        rhi::TextureDesc td{};
        td.width = rw;
        td.height = rh;
        td.format = hdr_format;
        td.samples = rhi::SampleCount::Count1;
        td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
        td.register_bindless = true;
        auto r = rhi->create_texture(td);
        if (!r) return std::unexpected(r.error());
        refl_color_tex = *r;
        refl_color_bindless = rhi->get_bindless_index(*r);
        if (refl_color_bindless == rhi::k_invalid_bindless_index) {
            rhi->destroy_texture(refl_color_tex);
            refl_color_tex = {};
            return make_error(ErrorCode::RhiError, "Planar reflection color target missing bindless slot");
        }
        refl_color_initialized = false;
    }
    if (!refl_depth_tex.is_valid()) {
        rhi::TextureDesc td{};
        td.width = rw;
        td.height = rh;
        td.format = rhi::TextureFormat::D32Float;
        td.samples = rhi::SampleCount::Count1;
        td.usage = rhi::k_texture_usage_depth_attachment;
        td.register_bindless = false;
        auto r = rhi->create_texture(td);
        if (!r) return std::unexpected(r.error());
        refl_depth_tex = *r;
        refl_depth_initialized = false;
    }
    refl_width = rw;
    refl_height = rh;
    return {};
}

void WorldRenderer::Impl::destroy_water_targets() {
    if (!rhi) return;
    if (hdr_refract_tex.is_valid()) {
        rhi->destroy_texture(hdr_refract_tex);
        hdr_refract_tex = {};
    }
    if (refl_color_tex.is_valid()) {
        rhi->destroy_texture(refl_color_tex);
        refl_color_tex = {};
    }
    if (refl_depth_tex.is_valid()) {
        rhi->destroy_texture(refl_depth_tex);
        refl_depth_tex = {};
    }
    hdr_refract_bindless = 0;
    refl_color_bindless = 0;
    refl_width = 0;
    refl_height = 0;
    hdr_refract_initialized = false;
    refl_color_initialized = false;
    refl_depth_initialized = false;
}

VoidResult WorldRenderer::Impl::create_monitor_targets(uint32_t resolution) {
    rhi::TextureDesc color{};
    color.width = resolution;
    color.height = resolution;
    color.format = hdr_format;
    color.samples = rhi::SampleCount::Count1;
    color.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
    color.register_bindless = true;
    auto color_result = rhi->create_texture(color);
    if (!color_result) return std::unexpected(color_result.error());
    monitor_color_tex = *color_result;
    monitor_color_bindless = rhi->get_bindless_index(monitor_color_tex);
    if (monitor_color_bindless == rhi::k_invalid_bindless_index) {
        return make_error(ErrorCode::RhiError, "Monitor color target missing bindless slot");
    }
    rhi::TextureDesc depth{};
    depth.width = resolution;
    depth.height = resolution;
    depth.format = rhi::TextureFormat::D32Float;
    depth.samples = rhi::SampleCount::Count1;
    depth.usage = rhi::k_texture_usage_depth_attachment;
    auto depth_result = rhi->create_texture(depth);
    if (!depth_result) return std::unexpected(depth_result.error());
    monitor_depth_tex = *depth_result;
    return {};
}

VoidResult WorldRenderer::Impl::ensure_post_aa_target(uint32_t w, uint32_t h) {
    if (!rhi || w == 0 || h == 0) return {};
    if (post_aa_tex.is_valid() && post_aa_width == w && post_aa_height == h) return {};
    if (post_aa_tex.is_valid()) {
        rhi->wait_idle();
        rhi->destroy_texture(post_aa_tex);
        post_aa_tex = {};
    }
    rhi::TextureDesc td{};
    td.width = w;
    td.height = h;
    td.format = rhi->swapchain_format();
    td.samples = rhi::SampleCount::Count1;
    td.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
    td.register_bindless = true;
    auto r = rhi->create_texture(td);
    if (!r) return std::unexpected(r.error());
    post_aa_tex = *r;
    post_aa_bindless = rhi->get_bindless_index(*r);
    if (post_aa_bindless == rhi::k_invalid_bindless_index) {
        rhi->destroy_texture(post_aa_tex);
        post_aa_tex = {};
        return make_error(ErrorCode::RhiError, "Post-AA target missing bindless slot");
    }
    post_aa_width = w;
    post_aa_height = h;
    post_aa_initialized = false;
    return {};
}

void WorldRenderer::Impl::destroy_post_aa_target() {
    if (!rhi) return;
    if (post_aa_tex.is_valid()) {
        rhi->destroy_texture(post_aa_tex);
        post_aa_tex = {};
    }
    post_aa_bindless = 0;
    post_aa_width = 0;
    post_aa_height = 0;
    post_aa_initialized = false;
}

void WorldRenderer::Impl::destroy_shadow_resources() {
    if (!rhi) return;
    if (shadow_atlas_tex.is_valid()) {
        rhi->destroy_texture(shadow_atlas_tex);
        shadow_atlas_tex = {};
    }
    shadow_atlas_size = shadow_atlas_height = 0u;
    shadow_atlas_initialized = false;
    last_shadow_hash = 0u;
}

VoidResult WorldRenderer::Impl::ensure_shadow_resources() {
    if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    const bool rt_contact = (graphics.shadow_quality == ShadowQuality::RtContact) && rhi->supports_ray_tracing();
    const bool contact = (graphics.shadow_quality == ShadowQuality::Contact) ||
                         (graphics.shadow_quality == ShadowQuality::RtContact && !rhi->supports_ray_tracing());
    if (graphics.shadow_quality == ShadowQuality::Off || rt_contact || (contact && (!target_width || !target_height))) {
        destroy_shadow_resources();
        return {};
    }
    const uint32_t want_size =
        contact ? target_width : (graphics.shadow_quality == ShadowQuality::High ? 4096u : 2048u);
    const uint32_t want_height = contact ? target_height : want_size;
    if (shadow_atlas_tex.is_valid() && shadow_atlas_size == want_size && shadow_atlas_height == want_height) {
        return {};
    }
    destroy_shadow_resources();

    rhi::TextureDesc sd{};
    sd.width = want_size;
    sd.height = want_height;
    sd.format = rhi::TextureFormat::D32Float;
    sd.samples = rhi::SampleCount::Count1;
    sd.usage = rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled;
    sd.register_bindless = false;
    auto sr = rhi->create_texture(sd);
    if (!sr) return std::unexpected(sr.error());
    shadow_atlas_tex = *sr;
    shadow_atlas_size = want_size;
    shadow_atlas_height = want_height;
    shadow_atlas_initialized = false;
    last_shadow_hash = 0u;
    rhi->bind_global_shadow_resources(shadow_slots_buffer, shadow_atlas_tex);
    return {};
}

void WorldRenderer::Impl::destroy_volumetric_resources() {
    if (!rhi) return;
    if (froxel_scatter_a.is_valid()) {
        rhi->destroy_texture(froxel_scatter_a);
        froxel_scatter_a = {};
    }
    if (froxel_scatter_b.is_valid()) {
        rhi->destroy_texture(froxel_scatter_b);
        froxel_scatter_b = {};
    }
    if (froxel_integrated_tex.is_valid()) {
        rhi->destroy_texture(froxel_integrated_tex);
        froxel_integrated_tex = {};
    }
    froxel_textures_initialized = false;
    froxel_history_reset_pending = true;
    if (godray_tex.is_valid()) {
        rhi->destroy_texture(godray_tex);
        godray_tex = {};
    }
    godray_bindless = 0u;
    godray_width = 0u;
    godray_height = 0u;
    godray_initialized = false;
}

VoidResult WorldRenderer::Impl::ensure_volumetric_resources(uint32_t width, uint32_t height) {
    if (!rhi) return make_error(ErrorCode::Internal, "WorldRenderer not initialized");
    if (graphics.volumetric_quality == VolumetricQuality::Froxel) {
        if (!froxel_scatter_a.is_valid()) {
            const rhi::TextureFormat scatter_fmt =
                rhi->supports_format_as_storage_image(rhi::TextureFormat::B10G11R11Float)
                    ? rhi::TextureFormat::B10G11R11Float
                    : rhi::TextureFormat::Rgba16Float;

            rhi::TextureDesc sd{};
            sd.width = k_froxel_x;
            sd.height = k_froxel_y;
            sd.depth = k_froxel_z;
            sd.is_3d = true;
            sd.format = scatter_fmt;
            sd.samples = rhi::SampleCount::Count1;
            sd.usage = rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled;
            sd.register_bindless = false;
            auto sa_res = rhi->create_texture(sd);
            if (!sa_res) return std::unexpected(sa_res.error());
            auto sb_res = rhi->create_texture(sd);
            if (!sb_res) {
                rhi->destroy_texture(*sa_res);
                return std::unexpected(sb_res.error());
            }

            rhi::TextureDesc id_desc = sd;
            id_desc.format = rhi::TextureFormat::Rgba16Float;
            auto int_res = rhi->create_texture(id_desc);
            if (!int_res) {
                rhi->destroy_texture(*sa_res);
                rhi->destroy_texture(*sb_res);
                return std::unexpected(int_res.error());
            }
            froxel_scatter_a = *sa_res;
            froxel_scatter_b = *sb_res;
            froxel_integrated_tex = *int_res;
            froxel_textures_initialized = false;
            froxel_parity = 0u;
            froxel_history_reset_pending = true;
            // Bind scatter_a/scatter_b ping-pong pair to 17 (RW[2]) & 20 (sampled[2]), integrated to 18/19.
            rhi->bind_global_froxel_textures(froxel_scatter_a, froxel_scatter_b, froxel_integrated_tex);
        }
        if (godray_tex.is_valid()) {
            rhi->destroy_texture(godray_tex);
            godray_tex = {};
            godray_bindless = 0u;
            godray_width = 0u;
            godray_height = 0u;
            godray_initialized = false;
        }
    } else if (graphics.volumetric_quality == VolumetricQuality::ScreenSpace) {
        if (froxel_scatter_a.is_valid()) {
            destroy_volumetric_resources();
        }
        const uint32_t gw = std::max(1u, width / 2u);
        const uint32_t gh = std::max(1u, height / 2u);
        if (!godray_tex.is_valid() || godray_width != gw || godray_height != gh) {
            if (godray_tex.is_valid()) {
                rhi->destroy_texture(godray_tex);
                godray_tex = {};
            }
            rhi::TextureDesc gd{};
            gd.width = gw;
            gd.height = gh;
            gd.format = rhi::TextureFormat::Rgba16Float;
            gd.samples = rhi::SampleCount::Count1;
            gd.usage = rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled;
            gd.register_bindless = true;
            auto gr = rhi->create_texture(gd);
            if (!gr) return std::unexpected(gr.error());
            godray_tex = *gr;
            godray_bindless = rhi->get_bindless_index(*gr);
            godray_width = gw;
            godray_height = gh;
            godray_initialized = false;
        }
    } else {
        destroy_volumetric_resources();
    }
    return {};
}

void WorldRenderer::Impl::destroy_targets() {
    if (!rhi) return;
    destroy_post_aa_target();
    if (hdr_msaa_tex.is_valid()) {
        rhi->destroy_texture(hdr_msaa_tex);
        hdr_msaa_tex = {};
    }
    if (hdr_resolve_tex.is_valid()) {
        rhi->destroy_texture(hdr_resolve_tex);
        hdr_resolve_tex = {};
    }
    if (depth_msaa_tex.is_valid()) {
        rhi->destroy_texture(depth_msaa_tex);
        depth_msaa_tex = {};
    }
    for (uint32_t i = 0; i < k_bloom_mip_count; ++i) {
        if (bloom_tex[i].is_valid()) {
            rhi->destroy_texture(bloom_tex[i]);
            bloom_tex[i] = {};
        }
        bloom_bindless[i] = 0;
        bloom_width[i] = 0;
        bloom_height[i] = 0;
    }
    bloom_initialized = false;
    if (froxel_max_depth_tex.is_valid()) {
        rhi->destroy_texture(froxel_max_depth_tex);
        froxel_max_depth_tex = {};
    }
    froxel_max_depth_bindless = 0u;
    froxel_max_depth_initialized = false;
    if (linear_depth_1x_tex.is_valid()) {
        rhi->destroy_texture(linear_depth_1x_tex);
        linear_depth_1x_tex = {};
    }
    linear_depth_1x_bindless = 0u;
    linear_depth_1x_initialized = false;
    destroy_water_targets();
    target_width = 0;
    target_height = 0;
    hdr_resolve_bindless = 0;
    depth_1x_bindless = 0;
    hdr_resolve_initialized = false;
    hdr_msaa_initialized = false;
    depth_msaa_layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void WorldRenderer::Impl::destroy_scene_resources() {
    if (!rhi) return;
    rhi->wait_idle();
    if (monitor_color_tex.is_valid()) rhi->destroy_texture(monitor_color_tex);
    if (monitor_depth_tex.is_valid()) rhi->destroy_texture(monitor_depth_tex);
    monitor_color_tex = {};
    monitor_depth_tex = {};
    monitor_color_bindless = rhi::k_invalid_bindless_index;
    monitor_color_initialized = false;
    monitor_depth_initialized = false;
    monitor_cameras.clear();
    last_shadow_hash = 0u;
    rt_scene.unload_scene();
    for (auto& t : scene_textures) {
        if (t.is_valid()) rhi->destroy_texture(t);
    }
    scene_textures.clear();
    for (auto& t : extra_anim_frame_textures) {
        if (t.is_valid()) rhi->destroy_texture(t);
    }
    extra_anim_frame_textures.clear();
    if (lightmap_tex.is_valid()) {
        rhi->destroy_texture(lightmap_tex);
        lightmap_tex = {};
    }
    if (vertex_buffer.is_valid()) {
        rhi->destroy_buffer(vertex_buffer);
        vertex_buffer = {};
    }
    if (index_buffer.is_valid()) {
        rhi->destroy_buffer(index_buffer);
        index_buffer = {};
    }
    if (water_vertex_buffer.is_valid()) {
        rhi->destroy_buffer(water_vertex_buffer);
        water_vertex_buffer = {};
    }
    if (water_index_buffer.is_valid()) {
        rhi->destroy_buffer(water_index_buffer);
        water_index_buffer = {};
    }
    if (prop_vertex_buffer.is_valid()) {
        rhi->destroy_buffer(prop_vertex_buffer);
        prop_vertex_buffer = {};
    }
    if (prop_index_buffer.is_valid()) {
        rhi->destroy_buffer(prop_index_buffer);
        prop_index_buffer = {};
    }
    if (skinned_vertex_buffer.is_valid()) {
        rhi->destroy_buffer(skinned_vertex_buffer);
        skinned_vertex_buffer = {};
    }
    if (skinned_index_buffer.is_valid()) {
        rhi->destroy_buffer(skinned_index_buffer);
        skinned_index_buffer = {};
    }
    skeletons.clear();
    scratch_bone_matrices.clear();
    scratch_pose.clear();
    scratch_entity_skin_mats.clear();
    scratch_anim_lookup.clear();
    if (prop_light_buffer.is_valid()) {
        rhi->destroy_buffer(prop_light_buffer);
        prop_light_buffer = {};
    }
    if (dummy_prop_light_buffer.is_valid()) {
        rhi->bind_global_storage_buffer(dummy_prop_light_buffer);
    }
    if (water_materials_buffer.is_valid()) {
        rhi->destroy_buffer(water_materials_buffer);
        water_materials_buffer = {};
    }
    if (dummy_water_mat_buffer.is_valid()) {
        rhi->bind_global_water_materials_buffer(dummy_water_mat_buffer);
    }
    cpu_water_materials.clear();
    scratch_water_mats_gpu.clear();
    dynamic_entity_map.clear();
    template_prop_batches.clear();
    dynamic_clone_batches.clear();
    dirty_dynamic_entities.clear();
    sprite_entity_map.clear();
    dirty_sprites.clear();
    destroy_water_targets();
    scene_has_water = false;
    scene_has_refract = false;
    cubemap_probe_count = 0u;
    projected_textures.clear();
    scene_cc_raw_lut.clear();
    if (dummy_cubemap_probes_buffer.is_valid()) {
        rhi->bind_global_cubemap_probes_buffer(dummy_cubemap_probes_buffer);
    }
    if (cubemap_probes_buffer.is_valid()) {
        rhi->destroy_buffer(cubemap_probes_buffer);
        cubemap_probes_buffer = {};
    }
    exposure_needs_reset = true;
    gpu_materials.clear();
    sky_face_bindless.fill(white_fallback_bindless);
    sky_face_present.fill(false);
    sky_face_hdr_mode.fill(0u);
    sky_face_v_scale.fill(1.0f);
    sky_is_hdr = false;
    sky_is_complete = false;
    lightmap_bindless = white_fallback_bindless;
    index_count = 0;
    has_scene = false;
    cull_scene = {};
    render_registry.clear();
    static_shadow_world.clear();
    static_shadow_cutouts.clear();
    for (auto& tile : static_shadow_tiles)
        tile.valid = false;
    static_world_cull.clear();
    static_sky3d_world_cull.clear();
    static_prop_cull.clear();
    static_sky3d_prop_cull.clear();
    scratch_cull_bits.clear();
    scratch_gpu_lights.clear();
    scratch_dir_lights.clear();
    scratch_vis.sky3d_opaque.clear();
    scratch_vis.sky3d_alpha_test.clear();
    scratch_vis.sky3d_translucent.clear();
    scratch_vis.world_opaque.clear();
    scratch_vis.world_alpha_test.clear();
    scratch_vis.world_translucent.clear();
    scratch_sky3d_water.clear();
    scratch_world_water.clear();
    scratch_sky3d_sprites.clear();
    scratch_world_sprites.clear();
    scratch_sky3d_prop_opaque.clear();
    scratch_sky3d_prop_alpha_test.clear();
    scratch_sky3d_prop_translucent.clear();
    scratch_world_prop_opaque.clear();
    scratch_world_prop_alpha_test.clear();
    scratch_world_prop_translucent.clear();
    scratch_refl_world_opaque.clear();
    scratch_refl_world_alpha_test.clear();
    scratch_refl_prop_opaque.clear();
    scratch_refl_prop_alpha_test.clear();
    scratch_refl_sky3d_opaque.clear();
    scratch_refl_sky3d_alpha_test.clear();
    scratch_refl_sky3d_prop_opaque.clear();
    scratch_refl_sky3d_prop_alpha_test.clear();
    scratch_translucent_items.clear();
    scratch_sort_keys.clear();
}

VoidResult WorldRenderer::Impl::recreate_targets_locked(uint32_t width, uint32_t height) {
    if (!rhi || width == 0 || height == 0) return {};
    destroy_targets();

    const bool use_msaa = (active_samples != rhi::SampleCount::Count1);
    if (use_msaa) {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = hdr_format;
        td.samples = active_samples;
        td.usage = rhi::k_texture_usage_color_attachment;
        td.register_bindless = false;
        auto r = rhi->create_texture(td);
        if (!r) {
            destroy_targets();
            return std::unexpected(r.error());
        }
        hdr_msaa_tex = *r;
    }

    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = hdr_format;
        td.samples = rhi::SampleCount::Count1;
        td.usage =
            rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_src;
        td.register_bindless = true;
        auto r = rhi->create_texture(td);
        if (!r) {
            destroy_targets();
            return std::unexpected(r.error());
        }
        hdr_resolve_tex = *r;
        hdr_resolve_bindless = rhi->get_bindless_index(*r);
        if (hdr_resolve_bindless == rhi::k_invalid_bindless_index) {
            destroy_targets();
            return make_error(ErrorCode::RhiError, "HDR resolve target missing bindless slot");
        }
    }

    const bool sampled_depth = rhi->supports_sampled_depth(active_samples);
    {
        rhi::TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = rhi::TextureFormat::D32Float;
        td.samples = active_samples;
        td.usage = rhi::k_texture_usage_depth_attachment | (sampled_depth ? rhi::k_texture_usage_sampled : 0u);
        td.register_bindless = (!use_msaa && sampled_depth);
        auto r = rhi->create_texture(td);
        if (!r) {
            destroy_targets();
            return std::unexpected(r.error());
        }
        depth_msaa_tex = *r;
        if (!use_msaa && sampled_depth) {
            depth_1x_bindless = rhi->get_bindless_index(*r);
            if (depth_1x_bindless == rhi::k_invalid_bindless_index) {
                destroy_targets();
                return make_error(ErrorCode::RhiError, "1x depth target missing bindless slot");
            }
        }
    }

    target_width = width;
    target_height = height;
    if (auto sr = ensure_shadow_resources(); !sr) {
        destroy_targets();
        return sr;
    }
    hdr_resolve_initialized = false;
    hdr_refract_initialized = false;
    hdr_msaa_initialized = false;
    depth_msaa_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    exposure_needs_reset = true;

    // Allocate 5-level half-resolution HDR bloom pyramid (B10G11R11Float when supported as storage image = 2x less bandwidth).
    // Align mip 0 dimensions up to 16 so single-pass 16x16 LDS downsample (bloom_spd_cs) produces exact 2x mips 0..4.
    const rhi::TextureFormat bloom_fmt = rhi->supports_format_as_storage_image(rhi::TextureFormat::B10G11R11Float)
                                             ? rhi::TextureFormat::B10G11R11Float
                                             : rhi::TextureFormat::Rgba16Float;
    auto align_up_16 = [](uint32_t v) noexcept -> uint32_t {
        return (v + 15u) & ~15u;
    };
    uint32_t bw = align_up_16(std::max(1u, width / 2u));
    uint32_t bh = align_up_16(std::max(1u, height / 2u));
    for (uint32_t i = 0; i < k_bloom_mip_count; ++i) {
        rhi::TextureDesc btd{};
        btd.width = bw;
        btd.height = bh;
        btd.format = bloom_fmt;
        btd.samples = rhi::SampleCount::Count1;
        btd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
        btd.register_bindless = true;
        auto br = rhi->create_texture(btd);
        if (!br) {
            destroy_targets();
            return std::unexpected(br.error());
        }
        bloom_tex[i] = *br;
        bloom_bindless[i] = rhi->get_bindless_index(*br);
        if (bloom_bindless[i] == rhi::k_invalid_bindless_index) {
            destroy_targets();
            return make_error(ErrorCode::RhiError, "Bloom mip {} target missing bindless slot", i);
        }
        rhi->bind_global_rw_texture_2d(i, *br);
        bloom_width[i] = bw;
        bloom_height[i] = bh;
        bw = std::max(1u, bw / 2u);
        bh = std::max(1u, bh / 2u);
    }
    bloom_initialized = false;

    // Allocate 160x90 conservative froxel max-depth tile buffer (57 KB R32Float, zero full/half depth copies)
    {
        rhi::TextureDesc fmd{};
        fmd.width = k_froxel_x;
        fmd.height = k_froxel_y;
        fmd.format = rhi::TextureFormat::R32Float;
        fmd.samples = rhi::SampleCount::Count1;
        fmd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
        fmd.register_bindless = true;
        auto fm_res = rhi->create_texture(fmd);
        if (!fm_res) {
            destroy_targets();
            return std::unexpected(fm_res.error());
        }
        froxel_max_depth_tex = *fm_res;
        froxel_max_depth_bindless = rhi->get_bindless_index(*fm_res);
        froxel_max_depth_initialized = false;
        rhi->bind_global_rw_texture_2d_float(2u, froxel_max_depth_tex);
    }
    if (use_msaa) {
        rhi::TextureDesc ldd{};
        ldd.width = width;
        ldd.height = height;
        ldd.format = rhi::TextureFormat::R32Float;
        ldd.samples = rhi::SampleCount::Count1;
        ldd.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_storage;
        ldd.register_bindless = true;
        auto ld_res = rhi->create_texture(ldd);
        if (!ld_res) {
            destroy_targets();
            return std::unexpected(ld_res.error());
        }
        linear_depth_1x_tex = *ld_res;
        linear_depth_1x_bindless = rhi->get_bindless_index(*ld_res);
        if (linear_depth_1x_bindless == rhi::k_invalid_bindless_index) {
            destroy_targets();
            return make_error(ErrorCode::RhiError, "1x linear depth target missing bindless slot");
        }
        linear_depth_1x_initialized = false;
        rhi->bind_global_rw_texture_2d_float(1u, linear_depth_1x_tex);
    }
    froxel_history_reset_pending = true;
    if (auto vr = ensure_volumetric_resources(width, height); !vr) {
        destroy_targets();
        return vr;
    }
    if (scene_has_water || scene_has_refract) {
        if (auto rr = ensure_water_targets(); !rr) {
            destroy_targets();
            return rr;
        }
    }
    if (use_msaa && sampled_depth) {
        rhi->bind_global_depth_msaa(depth_msaa_tex);
    }
    return {};
}

namespace {
VoidResult make_rt_texture(rhi::vk::VkDeviceContext& rhi, uint32_t width, uint32_t height, rhi::TextureFormat format,
                           uint32_t usage, rhi::TextureHandle& target) {
    rhi::TextureDesc desc{};
    desc.width = width;
    desc.height = height;
    desc.format = format;
    desc.usage = usage;
    desc.register_bindless = true;
    auto result = rhi.create_texture(desc);
    if (!result) return std::unexpected(result.error());
    target = *result;
    return {};
}
} // namespace

void WorldRenderer::Impl::destroy_rt_denoiser() {
    auto destroy_texture = [&](rhi::TextureHandle& texture) {
        if (texture.is_valid()) {
            rhi->destroy_texture(texture);
            texture = {};
        }
    };
    for (uint32_t i = 0; i < rt_refl_history_tex.size(); ++i) {
        destroy_texture(rt_refl_history_tex[i]);
        destroy_texture(rt_refl_moments_tex[i]);
        destroy_texture(rt_prev_normal_rough_tex[i]);
        destroy_texture(rt_prev_depth_tex[i]);
    }
    destroy_texture(rt_refl_atrous_ping_tex);
    if (rt_denoise_temporal_pipe.is_valid()) rhi->destroy_pipeline(rt_denoise_temporal_pipe);
    if (rt_denoise_atrous_pipe.is_valid()) rhi->destroy_pipeline(rt_denoise_atrous_pipe);
    if (rt_reflect_opaque_cs_pipe.is_valid()) rhi->destroy_pipeline(rt_reflect_opaque_cs_pipe);
    rt_denoise_temporal_pipe = {};
    rt_denoise_atrous_pipe = {};
    rt_reflect_opaque_cs_pipe = {};
    vk_rt_denoise_temporal_pipe = VK_NULL_HANDLE;
    vk_rt_denoise_atrous_pipe = VK_NULL_HANDLE;
    vk_rt_reflect_opaque_cs_pipe = VK_NULL_HANDLE;
    rt_history_ping = 0u;
    rt_history_reset_pending = true;
    rt_history_initialized = {};
    rt_atrous_ping_initialized = false;
    rt_denoiser_allocation_failed = false;
}

VoidResult WorldRenderer::Impl::create_rt_denoiser() {
    const auto make_pipeline = [&](std::string_view filename, rhi::PipelineHandle& target) -> VoidResult {
        auto spv = rhi::vk::load_spirv_file(rt_shader_dir / filename);
        if (!spv) return std::unexpected(spv.error());
        rhi::ComputePipelineDesc desc{};
        desc.compute_spirv = *spv;
        desc.debug_name = filename;
        auto result = rhi->create_compute_pipeline(desc);
        if (!result) return std::unexpected(result.error());
        target = *result;
        return {};
    };
    if (auto result = make_pipeline("rt_denoise_temporal_cs.spv", rt_denoise_temporal_pipe); !result) return result;
    if (auto result = make_pipeline("rt_denoise_atrous_cs.spv", rt_denoise_atrous_pipe); !result) return result;
    if (rhi->supports_ray_query()) {
        if (auto result = make_pipeline("rt_reflect_opaque_cs.spv", rt_reflect_opaque_cs_pipe); result) {
            vk_rt_reflect_opaque_cs_pipe = rhi->get_vk_pipeline(rt_reflect_opaque_cs_pipe);
        } else {
            log::warn("Inline RayQuery opaque reflection pipeline unavailable ({}); using RT pipeline fallback",
                      result.error().message);
        }
    }

    constexpr uint32_t usage = rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled;
    for (auto* texture : { &rt_refl_history_tex[0], &rt_refl_history_tex[1], &rt_refl_moments_tex[0],
                           &rt_refl_moments_tex[1], &rt_refl_atrous_ping_tex }) {
        if (auto result = make_rt_texture(*rhi, rt_refl_w, rt_refl_h, rhi::TextureFormat::Rgba16Float, usage, *texture);
            !result) {
            return result;
        }
    }
    for (auto& texture : rt_prev_normal_rough_tex) {
        if (auto result = make_rt_texture(*rhi, rt_refl_w, rt_refl_h, rhi::TextureFormat::Rgba8Unorm, usage, texture);
            !result) {
            return result;
        }
    }
    for (auto& texture : rt_prev_depth_tex) {
        if (auto result = make_rt_texture(*rhi, rt_refl_w, rt_refl_h, rhi::TextureFormat::R16Float, usage, texture);
            !result) {
            return result;
        }
    }

    for (uint32_t i = 0; i < rt_refl_history_tex.size(); ++i) {
        rhi->bind_global_rw_texture_2d(k_rt_rw_slot_refl_history_0 + i, rt_refl_history_tex[i]);
        rhi->bind_global_rw_texture_2d(k_rt_rw_slot_refl_moments_0 + i, rt_refl_moments_tex[i]);
        rhi->bind_global_rw_texture_2d(k_rt_rw_slot_prev_normal_rough_0 + i, rt_prev_normal_rough_tex[i]);
        rhi->bind_global_rw_texture_2d_float(k_rt_rw_float_slot_prev_depth_0 + i, rt_prev_depth_tex[i]);
    }
    rhi->bind_global_rw_texture_2d(k_rt_rw_slot_refl_atrous_ping, rt_refl_atrous_ping_tex);
    vk_rt_denoise_temporal_pipe = rhi->get_vk_pipeline(rt_denoise_temporal_pipe);
    vk_rt_denoise_atrous_pipe = rhi->get_vk_pipeline(rt_denoise_atrous_pipe);
    return {};
}

void WorldRenderer::Impl::update_rt_denoiser(bool wanted) {
    if (!wanted) {
        if (rt_denoiser_ready()) {
            rhi->wait_idle();
            destroy_rt_denoiser();
        }
        rt_denoiser_allocation_failed = false;
    } else if (!rt_denoiser_ready() && !rt_denoiser_allocation_failed) {
        rhi->wait_idle();
        if (auto result = create_rt_denoiser(); !result) {
            destroy_rt_denoiser();
            rt_denoiser_allocation_failed = true;
            log::warn("Failed to initialize the RT reflection denoiser ({}); using raw reflections",
                      result.error().message);
        }
    }
}

void WorldRenderer::Impl::destroy_rt_resources(bool keep_pipeline) {
    if (!rhi) return;
    auto kill_tex = [&](rhi::TextureHandle& t) {
        if (t.is_valid()) {
            rhi->destroy_texture(t);
            t = {};
        }
    };
    auto kill_pipe = [&](rhi::PipelineHandle& p, VkPipeline& raw) {
        if (p.is_valid()) {
            rhi->destroy_pipeline(p);
            p = {};
        }
        raw = VK_NULL_HANDLE;
    };
    kill_tex(rt_opaque_depth_tex);
    kill_tex(rt_normal_mask_tex);
    kill_tex(rt_contact_vis_tex);
    kill_tex(rt_reflect_tex);
    kill_tex(rt_reflect_hit_dist_tex);
    kill_tex(rt_water_depth_tex);
    kill_tex(rt_water_normal_tex);
    kill_tex(rt_water_reflect_tex);
    kill_pipe(rt_prepass_world_cull_pipe, vk_rt_prepass_world_cull_pipe);
    kill_pipe(rt_prepass_world_nocull_pipe, vk_rt_prepass_world_nocull_pipe);
    kill_pipe(rt_prepass_prop_cull_pipe, vk_rt_prepass_prop_cull_pipe);
    kill_pipe(rt_prepass_prop_nocull_pipe, vk_rt_prepass_prop_nocull_pipe);
    kill_pipe(rt_prepass_skinned_cull_pipe, vk_rt_prepass_skinned_cull_pipe);
    kill_pipe(rt_prepass_skinned_nocull_pipe, vk_rt_prepass_skinned_nocull_pipe);
    kill_pipe(rt_water_prepass_pipe, vk_rt_water_prepass_pipe);
    destroy_rt_denoiser();
    if (!keep_pipeline && !ddgi_volume.is_ready()) {
        rt_pipeline.shutdown();
    }
    rt_targets_w = 0u;
    rt_targets_h = 0u;
    rt_refl_w = 0u;
    rt_refl_h = 0u;
    rt_targets_allocated = false;
}

VoidResult WorldRenderer::Impl::ensure_ddgi_resources() {
    if (!rhi || !rhi->supports_ray_tracing()) {
        return {};
    }
    if (graphics.ddgi_quality == DdgiQuality::Off) {
        ddgi_volume.release_resources();
        if (!rt_targets_allocated && rt_pipeline.is_initialized()) {
            rt_pipeline.shutdown();
        }
        return {};
    }
    if (!rt_pipeline.is_initialized()) {
        if (auto r = rt_pipeline.initialize(*rhi, rt_shader_dir); !r) {
            return r;
        }
    }
    return ddgi_volume.ensure_resources(graphics.ddgi_quality);
}

VoidResult WorldRenderer::Impl::ensure_rt_resources(uint32_t full_w, uint32_t full_h, uint32_t refl_w, uint32_t refl_h,
                                                    bool want_denoiser) {
    if (!rhi || !rhi->supports_ray_tracing() || full_w == 0u || full_h == 0u || refl_w == 0u || refl_h == 0u) {
        return {};
    }
    if (rt_targets_allocated && rt_targets_w == full_w && rt_targets_h == full_h && rt_refl_w == refl_w &&
        rt_refl_h == refl_h && rt_pipeline.is_initialized()) {
        update_rt_denoiser(want_denoiser);
        return {};
    }
    rhi->wait_idle();
    destroy_rt_resources(true);

    if (!rt_pipeline.is_initialized()) {
        if (auto r = rt_pipeline.initialize(*rhi, rt_shader_dir); !r) {
            return r;
        }
    }

    const std::vector<rhi::VertexBindingDesc> world_bindings = { { 0, sizeof(GpuWorldVertex) } };
    const std::vector<rhi::VertexAttributeDesc> world_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, oct_normal)), rhi::VertexFormat::Uint1 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, lightmap_uv)), rhi::VertexFormat::Unorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWorldVertex, packed_blend_weights)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> prop_bindings = { { 0, sizeof(GpuPropVertex) } };
    const std::vector<rhi::VertexAttributeDesc> prop_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuPropVertex, rgb9e5_color)), rhi::VertexFormat::Uint1 },
    };
    const std::vector<rhi::VertexBindingDesc> skinned_bindings = { { 0, sizeof(GpuSkinnedVertex) } };
    const std::vector<rhi::VertexAttributeDesc> skinned_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_weights)), rhi::VertexFormat::Unorm8x4 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuSkinnedVertex, bone_indices)), rhi::VertexFormat::Uint8x4 },
    };

    auto make_prepass = [&](std::span<const std::byte> vs, std::span<const std::byte> ps,
                            const std::vector<rhi::VertexBindingDesc>& vb,
                            const std::vector<rhi::VertexAttributeDesc>& va, rhi::CullMode cull,
                            rhi::PipelineHandle& dst_h, VkPipeline& dst_vk) -> VoidResult {
        rhi::GraphicsPipelineDesc d{};
        d.vertex_spirv = vs;
        d.fragment_spirv = ps;
        d.vertex_bindings = vb;
        d.vertex_attributes = va;
        d.color_format = rhi::TextureFormat::Rgba16Float;
        d.depth_format = rhi::TextureFormat::D32Float;
        d.samples = rhi::SampleCount::Count1;
        d.cull_mode = cull;
        d.front_face_ccw = true;
        d.depth_test_enable = true;
        d.depth_write_enable = true;
        d.depth_compare = rhi::DepthCompare::LessEqual;
        d.blend_mode = rhi::BlendMode::Opaque;
        auto res = rhi->create_graphics_pipeline(d);
        if (!res) return std::unexpected(res.error());
        dst_h = *res;
        dst_vk = rhi->get_vk_pipeline(*res);
        return {};
    };

    if (auto r = make_prepass(rt_prepass_world_vs_spv, rt_prepass_world_ps_spv, world_bindings, world_attrs,
                              rhi::CullMode::Back, rt_prepass_world_cull_pipe, vk_rt_prepass_world_cull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_prepass(rt_prepass_world_vs_spv, rt_prepass_world_ps_spv, world_bindings, world_attrs,
                              rhi::CullMode::None, rt_prepass_world_nocull_pipe, vk_rt_prepass_world_nocull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_prepass(rt_prepass_prop_vs_spv, rt_prepass_prop_ps_spv, prop_bindings, prop_attrs,
                              rhi::CullMode::Back, rt_prepass_prop_cull_pipe, vk_rt_prepass_prop_cull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_prepass(rt_prepass_prop_vs_spv, rt_prepass_prop_ps_spv, prop_bindings, prop_attrs,
                              rhi::CullMode::None, rt_prepass_prop_nocull_pipe, vk_rt_prepass_prop_nocull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_prepass(rt_prepass_prop_skinned_vs_spv, rt_prepass_prop_ps_spv, skinned_bindings, skinned_attrs,
                              rhi::CullMode::Back, rt_prepass_skinned_cull_pipe, vk_rt_prepass_skinned_cull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_prepass(rt_prepass_prop_skinned_vs_spv, rt_prepass_prop_ps_spv, skinned_bindings, skinned_attrs,
                              rhi::CullMode::None, rt_prepass_skinned_nocull_pipe, vk_rt_prepass_skinned_nocull_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }
    const std::vector<rhi::VertexBindingDesc> water_bindings = { { 0, sizeof(GpuWaterVertex) } };
    const std::vector<rhi::VertexAttributeDesc> water_attrs = {
        { 0, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, position)), rhi::VertexFormat::Float3 },
        { 1, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_normal)), rhi::VertexFormat::Snorm16x2 },
        { 2, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, base_uv)), rhi::VertexFormat::Float2 },
        { 3, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, oct_tangent)), rhi::VertexFormat::Snorm16x2 },
        { 4, 0, static_cast<uint32_t>(offsetof(GpuWaterVertex, tangent_sign)), rhi::VertexFormat::Float1 },
    };
    if (auto r = make_prepass(water_vs_spv, rt_water_prepass_ps_spv, water_bindings, water_attrs, rhi::CullMode::None,
                              rt_water_prepass_pipe, vk_rt_water_prepass_pipe);
        !r) {
        destroy_rt_resources();
        return r;
    }

    if (auto r =
            make_rt_texture(*rhi, full_w, full_h, rhi::TextureFormat::D32Float,
                            rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled, rt_opaque_depth_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r =
            make_rt_texture(*rhi, full_w, full_h, rhi::TextureFormat::Rgba16Float,
                            rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled, rt_normal_mask_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_rt_texture(*rhi, full_w, full_h, rhi::TextureFormat::R16Float,
                                 rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_contact_vis_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_rt_texture(*rhi, refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                                 rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_reflect_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_rt_texture(*rhi, refl_w, refl_h, rhi::TextureFormat::R16Float,
                                 rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_reflect_hit_dist_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r =
            make_rt_texture(*rhi, refl_w, refl_h, rhi::TextureFormat::D32Float,
                            rhi::k_texture_usage_depth_attachment | rhi::k_texture_usage_sampled, rt_water_depth_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r =
            make_rt_texture(*rhi, refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                            rhi::k_texture_usage_color_attachment | rhi::k_texture_usage_sampled, rt_water_normal_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }
    if (auto r = make_rt_texture(*rhi, refl_w, refl_h, rhi::TextureFormat::Rgba16Float,
                                 rhi::k_texture_usage_storage | rhi::k_texture_usage_sampled, rt_water_reflect_tex);
        !r) {
        destroy_rt_resources();
        return r;
    }

    rhi->bind_global_rw_texture_2d_float(3u, rt_contact_vis_tex);
    rhi->bind_global_rw_texture_2d_float(4u, rt_reflect_hit_dist_tex);
    rhi->bind_global_rw_texture_2d(6u, rt_reflect_tex);
    rhi->bind_global_rw_texture_2d(7u, rt_water_reflect_tex);

    rt_targets_w = full_w;
    rt_targets_h = full_h;
    rt_refl_w = refl_w;
    rt_refl_h = refl_h;
    rt_targets_allocated = true;
    update_rt_denoiser(want_denoiser);
    return {};
}

void WorldRenderer::Impl::ensure_lut_texture() {
    if (!rhi) return;
    const ColorGradePreset want_preset = graphics.color_grade;
    const std::string& want_path = graphics.lut_path;
    const bool has_vfs_raw = !scene_cc_raw_lut.empty();
    if (lut_cached_preset == want_preset && lut_cached_path == want_path && lut_cached_has_vfs_raw == has_vfs_raw &&
        (lut_tex.is_valid() || (want_preset == ColorGradePreset::None && want_path.empty() && !has_vfs_raw))) {
        return;
    }
    if (lut_tex.is_valid()) {
        rhi->destroy_texture(lut_tex);
        lut_tex = {};
        lut_bindless = 0xFFFFFFFFu;
        lut_size = 0.0f;
    }
    lut_cached_preset = want_preset;
    lut_cached_path = want_path;
    lut_cached_has_vfs_raw = has_vfs_raw;

    std::vector<uint8_t> rgba8;
    uint32_t sz = 0u;
    if (!build_lut_strip_rgba8(want_preset, want_path, scene_cc_raw_lut, rgba8, sz) || sz < 2u) {
        return;
    }
    rhi::TextureDesc td{};
    td.width = sz * sz;
    td.height = sz;
    td.mip_levels = 1u;
    td.array_layers = 1u;
    td.format = rhi::TextureFormat::Rgba8Unorm;
    td.usage = rhi::k_texture_usage_sampled | rhi::k_texture_usage_transfer_dst;
    rhi::TextureSubresourceUpload up{};
    up.mip_level = 0u;
    up.array_layer = 0u;
    up.width = td.width;
    up.height = td.height;
    up.data = std::as_bytes(std::span<const uint8_t>(rgba8));
    if (auto res = rhi->create_texture(td, std::span<const rhi::TextureSubresourceUpload>(&up, 1))) {
        const uint32_t bidx = rhi->get_bindless_index(*res);
        if (bidx != rhi::k_invalid_bindless_index) {
            lut_tex = *res;
            lut_bindless = bidx;
            lut_size = static_cast<float>(sz);
            log::info("Loaded 3D color-grading LUT ({}^3, preset={}, path='{}')", sz,
                      static_cast<uint32_t>(want_preset), want_path);
        } else {
            rhi->destroy_texture(*res);
        }
    }
}

} // namespace slw::renderer
