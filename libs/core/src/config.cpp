#include "slw/core/config.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/string_util.hpp"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#define TOML_HEADER_ONLY 0
#include <toml++/toml.hpp>

#include <cmath>
#include <fstream>
#include <sstream>

namespace slw {

namespace {

Result<glm::vec3> parse_vec3(const toml::array* arr, std::string_view field_name) {
    if (!arr || arr->size() != 3) {
        return make_error(ErrorCode::ConfigError, "Field '{}' must be an array of 3 numbers", field_name);
    }
    glm::vec3 out{};
    for (size_t i = 0; i < 3; ++i) {
        auto v = (*arr)[i].value<double>();
        if (!v.has_value()) {
            return make_error(ErrorCode::ConfigError, "Field '{}[{}]' must be numeric", field_name, i);
        }
        out[static_cast<glm::length_t>(i)] = static_cast<float>(*v);
    }
    return out;
}

Result<ResolutionTarget> parse_resolution_target(std::string_view v) {
    if (util::equals_ignore_case(v, "native")) return ResolutionTarget::Native;
    if (util::equals_ignore_case(v, "1440p")) return ResolutionTarget::P1440;
    if (util::equals_ignore_case(v, "1080p")) return ResolutionTarget::P1080;
    if (util::equals_ignore_case(v, "900p")) return ResolutionTarget::P900;
    if (util::equals_ignore_case(v, "720p")) return ResolutionTarget::P720;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.resolution '{}'", v);
}

std::string_view to_toml_string(ResolutionTarget v) noexcept {
    switch (v) {
    case ResolutionTarget::Native:
        return "native";
    case ResolutionTarget::P1440:
        return "1440p";
    case ResolutionTarget::P1080:
        return "1080p";
    case ResolutionTarget::P900:
        return "900p";
    case ResolutionTarget::P720:
        return "720p";
    }
    return "native";
}

Result<AntiAliasingMode> parse_anti_aliasing(std::string_view v) {
    if (util::equals_ignore_case(v, "none")) return AntiAliasingMode::None;
    if (util::equals_ignore_case(v, "msaa2x")) return AntiAliasingMode::Msaa2x;
    if (util::equals_ignore_case(v, "msaa4x")) return AntiAliasingMode::Msaa4x;
    if (util::equals_ignore_case(v, "edge_aa")) return AntiAliasingMode::EdgeAa;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.anti_aliasing '{}'", v);
}

std::string_view to_toml_string(AntiAliasingMode v) noexcept {
    switch (v) {
    case AntiAliasingMode::None:
        return "none";
    case AntiAliasingMode::Msaa2x:
        return "msaa2x";
    case AntiAliasingMode::Msaa4x:
        return "msaa4x";
    case AntiAliasingMode::EdgeAa:
        return "edge_aa";
    }
    return "msaa4x";
}

Result<TextureFilterMode> parse_texture_filter(std::string_view v) {
    if (util::equals_ignore_case(v, "bilinear")) return TextureFilterMode::Bilinear;
    if (util::equals_ignore_case(v, "trilinear")) return TextureFilterMode::Trilinear;
    if (util::equals_ignore_case(v, "aniso4x")) return TextureFilterMode::Aniso4x;
    if (util::equals_ignore_case(v, "aniso8x")) return TextureFilterMode::Aniso8x;
    if (util::equals_ignore_case(v, "aniso16x")) return TextureFilterMode::Aniso16x;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.texture_filtering '{}'", v);
}

std::string_view to_toml_string(TextureFilterMode v) noexcept {
    switch (v) {
    case TextureFilterMode::Bilinear:
        return "bilinear";
    case TextureFilterMode::Trilinear:
        return "trilinear";
    case TextureFilterMode::Aniso4x:
        return "aniso4x";
    case TextureFilterMode::Aniso8x:
        return "aniso8x";
    case TextureFilterMode::Aniso16x:
        return "aniso16x";
    }
    return "aniso8x";
}

Result<QualityLevel> parse_quality_level(std::string_view v, std::string_view field_name) {
    if (util::equals_ignore_case(v, "low")) return QualityLevel::Low;
    if (util::equals_ignore_case(v, "medium")) return QualityLevel::Medium;
    if (util::equals_ignore_case(v, "high")) return QualityLevel::High;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.{} '{}'", field_name, v);
}

std::string_view to_toml_string(QualityLevel v) noexcept {
    switch (v) {
    case QualityLevel::Low:
        return "low";
    case QualityLevel::Medium:
        return "medium";
    case QualityLevel::High:
        return "high";
    }
    return "high";
}

Result<WaterDetail> parse_water_detail(std::string_view v) {
    if (util::equals_ignore_case(v, "simple")) return WaterDetail::Simple;
    if (util::equals_ignore_case(v, "reflect_world")) return WaterDetail::ReflectWorld;
    if (util::equals_ignore_case(v, "reflect_all")) return WaterDetail::ReflectAll;
    if (util::equals_ignore_case(v, "ray_traced")) return WaterDetail::RayTraced;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.water_detail '{}'", v);
}

std::string_view to_toml_string(WaterDetail v) noexcept {
    switch (v) {
    case WaterDetail::Simple:
        return "simple";
    case WaterDetail::ReflectWorld:
        return "reflect_world";
    case WaterDetail::ReflectAll:
        return "reflect_all";
    case WaterDetail::RayTraced:
        return "ray_traced";
    }
    return "reflect_all";
}

Result<WaterReflectionQuality> parse_water_reflection_quality(std::string_view v) {
    if (util::equals_ignore_case(v, "medium")) return WaterReflectionQuality::Medium;
    if (util::equals_ignore_case(v, "high")) return WaterReflectionQuality::High;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.water_reflection_quality '{}'", v);
}

std::string_view to_toml_string(WaterReflectionQuality v) noexcept {
    switch (v) {
    case WaterReflectionQuality::Medium:
        return "medium";
    case WaterReflectionQuality::High:
        return "high";
    }
    return "high";
}

Result<ShadowQuality> parse_shadow_quality(std::string_view v) {
    if (util::equals_ignore_case(v, "off")) return ShadowQuality::Off;
    if (util::equals_ignore_case(v, "contact")) return ShadowQuality::Contact;
    if (util::equals_ignore_case(v, "dynamic")) return ShadowQuality::Dynamic;
    if (util::equals_ignore_case(v, "high")) return ShadowQuality::High;
    if (util::equals_ignore_case(v, "rt_contact")) return ShadowQuality::RtContact;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.shadows '{}'", v);
}

std::string_view to_toml_string(ShadowQuality v) noexcept {
    switch (v) {
    case ShadowQuality::Off:
        return "off";
    case ShadowQuality::Contact:
        return "contact";
    case ShadowQuality::Dynamic:
        return "dynamic";
    case ShadowQuality::High:
        return "high";
    case ShadowQuality::RtContact:
        return "rt_contact";
    }
    return "off";
}

Result<VolumetricQuality> parse_volumetric_quality(std::string_view v) {
    if (util::equals_ignore_case(v, "off")) return VolumetricQuality::Off;
    if (util::equals_ignore_case(v, "screen_space")) return VolumetricQuality::ScreenSpace;
    if (util::equals_ignore_case(v, "froxel")) return VolumetricQuality::Froxel;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.volumetrics '{}'", v);
}

std::string_view to_toml_string(VolumetricQuality v) noexcept {
    switch (v) {
    case VolumetricQuality::Off:
        return "off";
    case VolumetricQuality::ScreenSpace:
        return "screen_space";
    case VolumetricQuality::Froxel:
        return "froxel";
    }
    return "off";
}

Result<DdgiQuality> parse_ddgi_quality(std::string_view v) {
    if (util::equals_ignore_case(v, "off")) return DdgiQuality::Off;
    if (util::equals_ignore_case(v, "low")) return DdgiQuality::Low;
    if (util::equals_ignore_case(v, "high")) return DdgiQuality::High;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.ddgi_quality '{}'", v);
}

std::string_view to_toml_string(DdgiQuality v) noexcept {
    switch (v) {
    case DdgiQuality::Off:
        return "off";
    case DdgiQuality::Low:
        return "low";
    case DdgiQuality::High:
        return "high";
    }
    return "off";
}

Result<ColorGradePreset> parse_color_grade_preset(std::string_view v) {
    if (util::equals_ignore_case(v, "none")) return ColorGradePreset::None;
    if (util::equals_ignore_case(v, "warm_cinematic")) return ColorGradePreset::WarmCinematic;
    if (util::equals_ignore_case(v, "cold_teal")) return ColorGradePreset::ColdTeal;
    if (util::equals_ignore_case(v, "high_contrast")) return ColorGradePreset::HighContrast;
    if (util::equals_ignore_case(v, "vintage_film")) return ColorGradePreset::VintageFilm;
    return make_error(ErrorCode::ConfigError, "Invalid graphics.color_grade '{}'", v);
}

std::string_view to_toml_string(ColorGradePreset v) noexcept {
    switch (v) {
    case ColorGradePreset::None:
        return "none";
    case ColorGradePreset::WarmCinematic:
        return "warm_cinematic";
    case ColorGradePreset::ColdTeal:
        return "cold_teal";
    case ColorGradePreset::HighContrast:
        return "high_contrast";
    case ColorGradePreset::VintageFilm:
        return "vintage_film";
    }
    return "none";
}

Result<AudioOutputMode> parse_audio_output_mode(std::string_view v) {
    if (util::equals_ignore_case(v, "headphones")) return AudioOutputMode::Headphones;
    if (util::equals_ignore_case(v, "speakers")) return AudioOutputMode::Speakers;
    return make_error(ErrorCode::ConfigError, "Invalid audio_output_mode '{}'", v);
}

std::string_view to_toml_string(AudioOutputMode v) noexcept {
    switch (v) {
    case AudioOutputMode::Headphones:
        return "headphones";
    case AudioOutputMode::Speakers:
        return "speakers";
    }
    return "headphones";
}

Result<RenderBackend> parse_render_backend(std::string_view v) {
    if (util::equals_ignore_case(v, "vulkan") || util::equals_ignore_case(v, "vk")) return RenderBackend::Vulkan;
    if (util::equals_ignore_case(v, "dx12") || util::equals_ignore_case(v, "d3d12") ||
        util::equals_ignore_case(v, "directx12")) {
        return RenderBackend::DirectX12;
    }
    return make_error(ErrorCode::ConfigError, "Invalid render_backend '{}' (expected 'vulkan' or 'dx12')", v);
}

std::string_view to_toml_string(RenderBackend v) noexcept {
    switch (v) {
    case RenderBackend::Vulkan:
        return "vulkan";
    case RenderBackend::DirectX12:
        return "dx12";
    }
    return "vulkan";
}

Result<AcousticsQuality> parse_acoustics_quality(std::string_view v) {
    if (util::equals_ignore_case(v, "off")) return AcousticsQuality::Off;
    if (util::equals_ignore_case(v, "low")) return AcousticsQuality::Low;
    if (util::equals_ignore_case(v, "high")) return AcousticsQuality::High;
    return make_error(ErrorCode::ConfigError, "Invalid audio_acoustics_quality '{}'", v);
}

std::string_view to_toml_string(AcousticsQuality v) noexcept {
    switch (v) {
    case AcousticsQuality::Off:
        return "off";
    case AcousticsQuality::Low:
        return "low";
    case AcousticsQuality::High:
        return "high";
    }
    return "high";
}

} // namespace

GraphicsConfig graphics_preset_config(QualityPreset preset) noexcept {
    switch (preset) {
    case QualityPreset::Low:
        return GraphicsConfig{
            ResolutionTarget::P720,
            AntiAliasingMode::None,
            TextureFilterMode::Bilinear,
            QualityLevel::Low,
            QualityLevel::Low,
            WaterDetail::Simple,
            QualityLevel::Low,
            WaterReflectionQuality::Medium,
            ShadowQuality::Off,
            VolumetricQuality::Off,
            false,
        };
    case QualityPreset::Medium:
        return GraphicsConfig{
            ResolutionTarget::P900,
            AntiAliasingMode::Msaa2x,
            TextureFilterMode::Aniso4x,
            QualityLevel::Medium,
            QualityLevel::Medium,
            WaterDetail::ReflectWorld,
            QualityLevel::Medium,
            WaterReflectionQuality::Medium,
            ShadowQuality::Off,
            VolumetricQuality::Off,
            false,
        };
    case QualityPreset::High:
    case QualityPreset::Custom:
        return GraphicsConfig{};
    }
    return GraphicsConfig{};
}

QualityPreset detect_graphics_preset(const GraphicsConfig& cfg) noexcept {
    if (cfg == graphics_preset_config(QualityPreset::Low)) return QualityPreset::Low;
    if (cfg == graphics_preset_config(QualityPreset::Medium)) return QualityPreset::Medium;
    if (cfg == graphics_preset_config(QualityPreset::High)) return QualityPreset::High;
    return QualityPreset::Custom;
}

std::pair<uint32_t, uint32_t> resolve_internal_resolution(uint32_t swapchain_w, uint32_t swapchain_h,
                                                          ResolutionTarget target) noexcept {
    switch (target) {
    case ResolutionTarget::Native:
        return { swapchain_w, swapchain_h };
    case ResolutionTarget::P1440:
        return { 2560u, 1440u };
    case ResolutionTarget::P1080:
        return { 1920u, 1080u };
    case ResolutionTarget::P900:
        return { 1600u, 900u };
    case ResolutionTarget::P720:
        return { 1280u, 720u };
    }
    return { swapchain_w, swapchain_h };
}

bool is_valid_graphics_config(const GraphicsConfig& cfg) noexcept {
    return static_cast<uint8_t>(cfg.resolution) <= static_cast<uint8_t>(ResolutionTarget::P720) &&
           static_cast<uint8_t>(cfg.anti_aliasing) <= static_cast<uint8_t>(AntiAliasingMode::EdgeAa) &&
           static_cast<uint8_t>(cfg.texture_filtering) <= static_cast<uint8_t>(TextureFilterMode::Aniso16x) &&
           static_cast<uint8_t>(cfg.model_detail) <= static_cast<uint8_t>(QualityLevel::High) &&
           static_cast<uint8_t>(cfg.lighting_detail) <= static_cast<uint8_t>(QualityLevel::High) &&
           static_cast<uint8_t>(cfg.water_detail) <= static_cast<uint8_t>(WaterDetail::RayTraced) &&
           static_cast<uint8_t>(cfg.particle_detail) <= static_cast<uint8_t>(QualityLevel::High) &&
           static_cast<uint8_t>(cfg.water_reflection_quality) <= static_cast<uint8_t>(WaterReflectionQuality::High) &&
           static_cast<uint8_t>(cfg.shadow_quality) <= static_cast<uint8_t>(ShadowQuality::RtContact) &&
           static_cast<uint8_t>(cfg.volumetric_quality) <= static_cast<uint8_t>(VolumetricQuality::Froxel) &&
           static_cast<uint8_t>(cfg.ddgi_quality) <= static_cast<uint8_t>(DdgiQuality::High);
}

Result<Config> parse_config(std::string_view toml_text) {
    toml::parse_result parsed = toml::parse(toml_text);
    if (!parsed) {
        return make_error(ErrorCode::ConfigError, "TOML parse error: {}", parsed.error().description());
    }

    const toml::table& tbl = parsed.table();
    Config cfg{};

    if (const toml::node* game_node = tbl.get("game")) {
        auto sv = game_node->value<std::string_view>();
        if (!sv) {
            return make_error(ErrorCode::ConfigError, "'game' must be a string");
        }
        cfg.game = util::to_lower_ascii(util::trim_ascii(*sv));
    }

    if (auto game_dir = tbl["game_dir"].value<std::string_view>()) {
        cfg.game_dir = std::filesystem::path(*game_dir);
    }

    if (auto map = tbl["map"].value<std::string_view>()) {
        if (map->empty()) {
            return make_error(ErrorCode::ConfigError, "'map' cannot be empty");
        }
        cfg.map = std::string(*map);
    }

    if (const toml::node* rb_node = tbl.get("render_backend")) {
        auto sv = rb_node->value<std::string_view>();
        if (!sv) {
            return make_error(ErrorCode::ConfigError, "'render_backend' must be a string");
        }
        auto parsed_rb = parse_render_backend(*sv);
        if (!parsed_rb) return std::unexpected(parsed_rb.error());
        cfg.render_backend = *parsed_rb;
    }

    if (auto fps = tbl["fps_cap"].value<int64_t>()) {
        if (*fps != 0 && *fps != 30 && *fps != 60) {
            return make_error(ErrorCode::ConfigError, "'fps_cap' must be 0 (uncapped), 30, or 60 (got {})", *fps);
        }
        cfg.fps_cap = static_cast<uint32_t>(*fps);
    }

    if (auto exp = tbl["exposure"].value<double>()) {
        if (*exp <= 0.0 || *exp > 32.0) {
            return make_error(ErrorCode::ConfigError, "'exposure' must be in (0, 32]");
        }
        cfg.exposure = static_cast<float>(*exp);
    }

    if (const toml::node* pwo_node = tbl.get("pause_when_occluded")) {
        auto pwo = pwo_node->value_exact<bool>();
        if (!pwo) {
            return make_error(ErrorCode::ConfigError, "'pause_when_occluded' must be a boolean");
        }
        cfg.pause_when_occluded = *pwo;
    }

    if (auto pob = tbl["pause_on_battery"].value<bool>()) {
        cfg.pause_on_battery = *pob;
    }

    if (auto mon = tbl["monitor"].value<std::string_view>()) {
        cfg.monitor = std::string(*mon);
    }

    if (auto cache_enabled = tbl["enable_disk_cache"].value<bool>()) {
        cfg.enable_disk_cache = *cache_enabled;
    }

    if (auto cache_dir = tbl["cache_dir"].value<std::string_view>()) {
        cfg.cache_dir = std::filesystem::path(*cache_dir);
    }

    if (auto en_audio = tbl["enable_audio"].value<bool>()) {
        cfg.enable_audio = *en_audio;
    }

    if (const toml::node* vol_node = tbl.get("audio_volume")) {
        auto vol = vol_node->value<double>();
        if (!vol || !std::isfinite(*vol) || *vol < 0.0 || *vol > 1.0) {
            return make_error(ErrorCode::ConfigError, "'audio_volume' must be a finite number in [0.0, 1.0]");
        }
        cfg.audio_volume = static_cast<float>(*vol);
    }

    if (auto auto_mute = tbl["auto_mute_other_audio"].value<bool>()) {
        cfg.auto_mute_other_audio = *auto_mute;
    }

    if (auto mute_paused = tbl["mute_when_paused"].value<bool>()) {
        cfg.mute_when_paused = *mute_paused;
    }

    auto parse_root_unit_float = [&](std::string_view key, float& out_val) -> VoidResult {
        const toml::node* n = tbl.get(key);
        if (!n) return {};
        auto v = n->value<double>();
        if (!v || !std::isfinite(*v) || *v < 0.0 || *v > 1.0) {
            return make_error(ErrorCode::ConfigError, "'{}' must be a finite number in [0.0, 1.0]", key);
        }
        out_val = static_cast<float>(*v);
        return {};
    };
    if (auto r = parse_root_unit_float("audio_ambience_volume", cfg.audio_ambience_volume); !r)
        return std::unexpected(r.error());
    if (auto r = parse_root_unit_float("audio_music_volume", cfg.audio_music_volume); !r)
        return std::unexpected(r.error());
    if (auto r = parse_root_unit_float("audio_sfx_volume", cfg.audio_sfx_volume); !r) return std::unexpected(r.error());
    if (auto r = parse_root_unit_float("audio_dialogue_volume", cfg.audio_dialogue_volume); !r)
        return std::unexpected(r.error());

    if (const toml::node* out_mode_node = tbl.get("audio_output_mode")) {
        auto sv = out_mode_node->value<std::string_view>();
        if (!sv) {
            return make_error(ErrorCode::ConfigError, "'audio_output_mode' must be a string");
        }
        auto parsed_mode = parse_audio_output_mode(*sv);
        if (!parsed_mode) return std::unexpected(parsed_mode.error());
        cfg.audio_output_mode = *parsed_mode;
    }

    if (const toml::node* acq_node = tbl.get("audio_acoustics_quality")) {
        auto sv = acq_node->value<std::string_view>();
        if (!sv) {
            return make_error(ErrorCode::ConfigError, "'audio_acoustics_quality' must be a string");
        }
        auto parsed_acq = parse_acoustics_quality(*sv);
        if (!parsed_acq) return std::unexpected(parsed_acq.error());
        cfg.audio_acoustics_quality = *parsed_acq;
    }

    if (const toml::table* cam_tbl = tbl["camera_override"].as_table()) {
        CameraOverride cam{};
        auto origin = parse_vec3((*cam_tbl)["origin"].as_array(), "camera_override.origin");
        if (!origin) return std::unexpected(origin.error());
        cam.origin = *origin;

        auto angles = parse_vec3((*cam_tbl)["angles"].as_array(), "camera_override.angles");
        if (!angles) return std::unexpected(angles.error());
        cam.angles = *angles;

        if (auto fov = (*cam_tbl)["fov"].value<double>()) {
            if (*fov < 20.0 || *fov > 130.0) {
                return make_error(ErrorCode::ConfigError, "'camera_override.fov' must be in [20, 130]");
            }
            cam.fov = static_cast<float>(*fov);
        }
        cfg.camera_override = cam;
    }

    if (const toml::node* gfx_node = tbl.get("graphics")) {
        const toml::table* gfx_tbl = gfx_node->as_table();
        if (!gfx_tbl) {
            return make_error(ErrorCode::ConfigError, "'graphics' must be a TOML table");
        }
        auto get_str = [&](std::string_view key) -> Result<std::optional<std::string_view>> {
            const toml::node* n = gfx_tbl->get(key);
            if (!n) return std::optional<std::string_view>{ std::nullopt };
            auto sv = n->value<std::string_view>();
            if (!sv) {
                return make_error(ErrorCode::ConfigError, "Field 'graphics.{}' must be a string", key);
            }
            return sv;
        };

        if (auto res = get_str("resolution"); !res) {
            return std::unexpected(res.error());
        } else if (*res) {
            auto r = parse_resolution_target(**res);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.resolution = *r;
        }
        if (auto aa = get_str("anti_aliasing"); !aa) {
            return std::unexpected(aa.error());
        } else if (*aa) {
            auto r = parse_anti_aliasing(**aa);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.anti_aliasing = *r;
        }
        if (auto tf = get_str("texture_filtering"); !tf) {
            return std::unexpected(tf.error());
        } else if (*tf) {
            auto r = parse_texture_filter(**tf);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.texture_filtering = *r;
        }
        if (auto md = get_str("model_detail"); !md) {
            return std::unexpected(md.error());
        } else if (*md) {
            auto r = parse_quality_level(**md, "model_detail");
            if (!r) return std::unexpected(r.error());
            cfg.graphics.model_detail = *r;
        }
        if (auto ld = get_str("lighting_detail"); !ld) {
            return std::unexpected(ld.error());
        } else if (*ld) {
            auto r = parse_quality_level(**ld, "lighting_detail");
            if (!r) return std::unexpected(r.error());
            cfg.graphics.lighting_detail = *r;
        }
        if (auto wd = get_str("water_detail"); !wd) {
            return std::unexpected(wd.error());
        } else if (*wd) {
            auto r = parse_water_detail(**wd);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.water_detail = *r;
        }
        if (auto pd = get_str("particle_detail"); !pd) {
            return std::unexpected(pd.error());
        } else if (*pd) {
            auto r = parse_quality_level(**pd, "particle_detail");
            if (!r) return std::unexpected(r.error());
            cfg.graphics.particle_detail = *r;
        }
        if (auto wrq = get_str("water_reflection_quality"); !wrq) {
            return std::unexpected(wrq.error());
        } else if (*wrq) {
            auto r = parse_water_reflection_quality(**wrq);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.water_reflection_quality = *r;
        }
        if (auto sq = get_str("shadows"); !sq) {
            return std::unexpected(sq.error());
        } else if (*sq) {
            auto r = parse_shadow_quality(**sq);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.shadow_quality = *r;
        }
        if (auto vq = get_str("volumetrics"); !vq) {
            return std::unexpected(vq.error());
        } else if (*vq) {
            auto r = parse_volumetric_quality(**vq);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.volumetric_quality = *r;
        }
        if (const toml::node* bloom_node = gfx_tbl->get("bloom")) {
            auto b = bloom_node->value_exact<bool>();
            if (!b) {
                return make_error(ErrorCode::ConfigError, "Field 'graphics.bloom' must be a boolean");
            }
            cfg.graphics.enable_bloom = *b;
        }
        if (const toml::node* rt_mat_node = gfx_tbl->get("rt_material_reflections")) {
            auto b = rt_mat_node->value_exact<bool>();
            if (!b) {
                return make_error(ErrorCode::ConfigError, "Field 'graphics.rt_material_reflections' must be a boolean");
            }
            cfg.graphics.rt_material_reflections = *b;
        }
        if (auto dq = get_str("ddgi_quality"); !dq) {
            return std::unexpected(dq.error());
        } else if (*dq) {
            auto r = parse_ddgi_quality(**dq);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.ddgi_quality = *r;
        }
        if (auto cg = get_str("color_grade"); !cg) {
            return std::unexpected(cg.error());
        } else if (*cg) {
            auto r = parse_color_grade_preset(**cg);
            if (!r) return std::unexpected(r.error());
            cfg.graphics.color_grade = *r;
        }
        if (auto lp = get_str("lut_path"); !lp) {
            return std::unexpected(lp.error());
        } else if (*lp) {
            cfg.graphics.lut_path = std::string(**lp);
        }
        auto parse_unit_float = [&](std::string_view key, float& out_val) -> VoidResult {
            const toml::node* n = gfx_tbl->get(key);
            if (!n) return {};
            auto v = n->value<double>();
            if (!v || !std::isfinite(*v) || *v < 0.0 || *v > 1.0) {
                return make_error(ErrorCode::ConfigError, "Field 'graphics.{}' must be a finite number in [0, 1]", key);
            }
            out_val = static_cast<float>(*v);
            return {};
        };
        if (auto r = parse_unit_float("lut_strength", cfg.graphics.lut_strength); !r) return std::unexpected(r.error());
        if (auto r = parse_unit_float("vignette_strength", cfg.graphics.vignette_strength); !r)
            return std::unexpected(r.error());
        if (auto r = parse_unit_float("rcas_strength", cfg.graphics.rcas_strength); !r)
            return std::unexpected(r.error());
    }

    return cfg;
}

Result<Config> load_config_file(const std::filesystem::path& path) {
    auto text = util::read_text_file(path);
    if (!text) {
        return make_error(ErrorCode::IoError, "Unable to open config file: {}", path.string());
    }
    return parse_config(*text);
}

std::string serialize_config(const Config& cfg) {
    toml::table root;
    root.insert("game", cfg.game);
    root.insert("game_dir", cfg.game_dir.generic_string());
    root.insert("map", cfg.map);
    root.insert("render_backend", to_toml_string(cfg.render_backend));
    const int64_t out_fps_cap = (cfg.fps_cap == 0u || cfg.fps_cap == 60u) ? static_cast<int64_t>(cfg.fps_cap) : 30;
    root.insert("fps_cap", out_fps_cap);
    root.insert("exposure", static_cast<double>(cfg.exposure));
    root.insert("pause_when_occluded", cfg.pause_when_occluded);
    root.insert("pause_on_battery", cfg.pause_on_battery);
    root.insert("monitor", cfg.monitor);
    root.insert("enable_disk_cache", cfg.enable_disk_cache);
    root.insert("enable_audio", cfg.enable_audio);
    root.insert("audio_volume", static_cast<double>(cfg.audio_volume));
    root.insert("auto_mute_other_audio", cfg.auto_mute_other_audio);
    root.insert("mute_when_paused", cfg.mute_when_paused);
    root.insert("audio_ambience_volume", static_cast<double>(cfg.audio_ambience_volume));
    root.insert("audio_music_volume", static_cast<double>(cfg.audio_music_volume));
    root.insert("audio_sfx_volume", static_cast<double>(cfg.audio_sfx_volume));
    root.insert("audio_dialogue_volume", static_cast<double>(cfg.audio_dialogue_volume));
    root.insert("audio_output_mode", to_toml_string(cfg.audio_output_mode));
    root.insert("audio_acoustics_quality", to_toml_string(cfg.audio_acoustics_quality));
    if (!cfg.cache_dir.empty()) {
        root.insert("cache_dir", cfg.cache_dir.generic_string());
    }

    if (cfg.camera_override.has_value()) {
        toml::table cam_tbl;
        toml::array origin_arr;
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.x));
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.y));
        origin_arr.push_back(static_cast<double>(cfg.camera_override->origin.z));
        cam_tbl.insert("origin", std::move(origin_arr));

        toml::array angles_arr;
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.x));
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.y));
        angles_arr.push_back(static_cast<double>(cfg.camera_override->angles.z));
        cam_tbl.insert("angles", std::move(angles_arr));

        cam_tbl.insert("fov", static_cast<double>(cfg.camera_override->fov));
        root.insert("camera_override", std::move(cam_tbl));
    }

    {
        toml::table gfx_tbl;
        gfx_tbl.insert("resolution", to_toml_string(cfg.graphics.resolution));
        gfx_tbl.insert("anti_aliasing", to_toml_string(cfg.graphics.anti_aliasing));
        gfx_tbl.insert("texture_filtering", to_toml_string(cfg.graphics.texture_filtering));
        gfx_tbl.insert("model_detail", to_toml_string(cfg.graphics.model_detail));
        gfx_tbl.insert("lighting_detail", to_toml_string(cfg.graphics.lighting_detail));
        gfx_tbl.insert("water_detail", to_toml_string(cfg.graphics.water_detail));
        gfx_tbl.insert("particle_detail", to_toml_string(cfg.graphics.particle_detail));
        gfx_tbl.insert("water_reflection_quality", to_toml_string(cfg.graphics.water_reflection_quality));
        gfx_tbl.insert("shadows", to_toml_string(cfg.graphics.shadow_quality));
        gfx_tbl.insert("volumetrics", to_toml_string(cfg.graphics.volumetric_quality));
        gfx_tbl.insert("bloom", cfg.graphics.enable_bloom);
        gfx_tbl.insert("rt_material_reflections", cfg.graphics.rt_material_reflections);
        gfx_tbl.insert("ddgi_quality", to_toml_string(cfg.graphics.ddgi_quality));
        gfx_tbl.insert("color_grade", to_toml_string(cfg.graphics.color_grade));
        if (!cfg.graphics.lut_path.empty()) {
            gfx_tbl.insert("lut_path", cfg.graphics.lut_path);
        }
        gfx_tbl.insert("lut_strength", static_cast<double>(cfg.graphics.lut_strength));
        gfx_tbl.insert("vignette_strength", static_cast<double>(cfg.graphics.vignette_strength));
        gfx_tbl.insert("rcas_strength", static_cast<double>(cfg.graphics.rcas_strength));
        root.insert("graphics", std::move(gfx_tbl));
    }

    std::ostringstream ss;
    ss << "# Source Live Wallpaper Engine configuration\n\n";
    ss << root << "\n";
    return ss.str();
}

VoidResult save_config_file(const std::filesystem::path& path, const Config& cfg) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return make_error(ErrorCode::IoError, "Unable to create config directory '{}': {}",
                              path.parent_path().string(), ec.message());
        }
    }

    const std::string text = serialize_config(cfg);
    const std::filesystem::path tmp_path = path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return make_error(ErrorCode::IoError, "Unable to open temp config file for write: {}", tmp_path.string());
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return make_error(ErrorCode::IoError, "Failed while writing temp config file: {}", tmp_path.string());
        }
    }

    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        // Windows rename may fail if target exists on some filesystems; fall back to copy+remove.
        std::error_code ec2;
        std::filesystem::copy_file(tmp_path, path, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmp_path, ec);
        if (ec2) {
            return make_error(ErrorCode::IoError, "Unable to commit config file '{}': {}", path.string(),
                              ec2.message());
        }
    }
    return {};
}

} // namespace slw
